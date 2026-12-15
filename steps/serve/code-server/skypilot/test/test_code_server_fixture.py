# SPDX-License-Identifier: Apache-2.0

"""The cluster fixture stays consistent with the step contract.

Renders the code-server target through the template's validation, checks the
serve -> consume -> teardown wiring, and runs the consumer's probe against a stub
and, when an Open-Instruct checkout is available (OPEN_INSTRUCT_CHECKOUT, or
/opt/open-instruct in the image), against the real server.
"""

import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from libgbtest.step_templates import expanded_step_template

from gbserver.utils.template import fill_template

_HERE = Path(__file__).resolve().parent
_SRC = _HERE.parent / "src"
_BUILD = yaml.safe_load(
    (_HERE.parent / "test-data/slurm-templated/build.yaml").read_text()
)
_SPEC = yaml.safe_load(
    (_HERE.parent / "test-data/slurm-templated/buildtest.yaml").read_text()
)
_TARGETS = _BUILD["granite.build"]["targets"]
_TEMPLATE = expanded_step_template(_HERE.parent / "step-template.yaml")
_RUN = _TEMPLATE["environment_configs"]["Skypilot"]["launchers"]["code_server"][
    "config"
]["run"]
_DEFAULTS = _TEMPLATE["config"]["code_server_config"]


def _step(name):
    (step,) = _TARGETS[name]["steps"]
    return step


def test_the_targets_and_the_spec_agree():
    assert set(_TARGETS) == set(_SPEC["targets"])
    assert [t["target_name"] for t in _SPEC["target_expectations"]] == list(_TARGETS)


def test_the_server_renders_through_validation():
    step = _step("code-server")
    assert step["step_uri"] == "space://steps/serve/code-server"
    config = step["config"]
    assert set(config["code_server_config"]) <= set(_DEFAULTS)
    ctx = {
        "config": {
            "code_server_config": dict(_DEFAULTS, **config["code_server_config"]),
            "launcher_config": config["launcher_config"],
        },
        "bindings": {},
    }
    assert "./src/code_server.sh" in fill_template(_RUN, ctx, strict=True)


def test_the_server_declares_the_step_outputs():
    outs = _TARGETS["code-server"]["outputs"]
    assert set(outs) == set(_TEMPLATE["outputs"]["optional"])
    assert all(o["uri"].startswith("mem://") for o in outs.values())
    assert "inputs" not in _TARGETS["code-server"]


def test_the_wiring():
    assert _TARGETS["probe"]["inputs"]["code"] == {"binding": "code-server.code_url"}
    assert _TARGETS["probe"]["inputs"]["code_token_file"] == {
        "binding": "code-server.code_token_file"
    }
    td = _TARGETS["teardown"]
    assert td["inputs"]["results"] == {"binding": "probe.results"}
    assert td["inputs"]["code_cluster"] == {"binding": "code-server.cluster_name"}
    (step,) = td["steps"]
    assert step["step_uri"] == "space://steps/skypilot-teardown"
    assert step["config"]["teardown_config"]["cluster_names"] == [
        "{{ bindings.code_cluster.binding.state }}"
    ]


def _probe_program() -> str:
    command = _step("probe")["config"]["command_config"]["command"]
    m = re.search(r"<<'PROBE'\n(.*?)\nPROBE\n", command, re.S)
    assert m, "no PROBE heredoc in the probe command"
    return m[1]


def _probe(url, out, token_file):
    return subprocess.run(
        [sys.executable, "-c", _probe_program(), url, str(out), str(token_file)],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


@pytest.fixture
def stub():
    """A stand-in server: answers each probe request with a canned result.

    Like the real one, it refuses every request but GET /health without the token
    (``srv.token``); ``srv.open`` turns that off, to check the probe notices.
    """

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"status": "healthy"})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not self.server.open and (
                self.headers.get("Authorization") != f"Bearer {self.server.token}"
            ):
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path == "/test_program_stdio":
                res = [1, 0]
            elif "environ" in req["program"]:
                res = [self.server.env_result]
            else:
                res = [int("== 3" in t or "== 0" in t) for t in req["tests"]]
            self._send({"results": res, "runtimes": [0.0] * len(res)})

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.env_result = 1
    srv.token = "s3cret"
    srv.open = False
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def token_file(tmp_path):
    t = tmp_path / "code-server.token"
    t.write_text("s3cret\n")
    return t


def test_the_probe_against_a_stub(stub, tmp_path, token_file):
    _, url = stub
    p = _probe(url, tmp_path / "r.json", token_file)
    assert p.returncode == 0, p.stderr
    assert json.loads((tmp_path / "r.json").read_text()) == {
        "pass": [1, 1],
        "fail": [0],
        "stdio": [1, 0],
        "env": [1],
    }


def test_the_probe_fails_when_the_environment_leaks(stub, tmp_path, token_file):
    srv, url = stub
    srv.env_result = 0
    p = _probe(url, tmp_path / "r.json", token_file)
    assert p.returncode != 0
    assert "expected" in p.stderr
    assert not (tmp_path / "r.json").exists()


def test_the_probe_fails_when_the_server_is_open(stub, tmp_path, token_file):
    srv, url = stub
    srv.open = True
    p = _probe(url, tmp_path / "r.json", token_file)
    assert p.returncode != 0
    assert "a request without the token was served" in p.stdout + p.stderr


def test_the_probe_fails_with_the_wrong_token(stub, tmp_path):
    _, url = stub
    wrong = tmp_path / "wrong.token"
    wrong.write_text("other\n")
    p = _probe(url, tmp_path / "r.json", wrong)
    assert p.returncode != 0
    assert "401" in p.stderr


def _checkout():
    for d in (os.environ.get("OPEN_INSTRUCT_CHECKOUT"), "/opt/open-instruct"):
        if d and (Path(d) / "open_instruct/code_utils/api.py").is_file():
            return d
    return None


@pytest.mark.skipif(_checkout() is None, reason="no Open-Instruct checkout")
def test_the_probe_against_the_real_server(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    with socket.socket() as s:
        s.bind(("", 0))
        port = s.getsockname()[1]
    env = dict(
        os.environ,
        SERVICE_PYTHON=sys.executable,
        CODE_SERVER_PYTHON=sys.executable,
        OPEN_INSTRUCT_HOME=_checkout(),
        TMPDIR=str(tmp_path),
        GB_BUILD_WORKDIR=str(tmp_path / "work"),
        HF_TOKEN="hf_secret",
        SKYPILOT_TASK_ID="t",
    )
    cmd = ["bash", str(_SRC / "service.sh"), "--name", "code-server"]
    cmd += ["--url-id", "code_url", "--port", str(port), "--health-poll", "1", "--"]
    cmd += ["bash", str(_SRC / "code_server.sh"), "--host", "@ADDR@"]
    cmd += ["--port", "@PORT@", "--workers", "2"]
    proc = subprocess.Popen(
        cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    try:
        url = None
        deadline = time.time() + 60
        while url is None and time.time() < deadline:
            line = proc.stdout.readline()
            if line.startswith("GB_ARTIFACT_ID:code_url "):
                url = line.split("GB_ARTIFACT_STATE:", 1)[1].strip()
        assert url, "no URL published"
        p = _probe(url, tmp_path / "r.json", tmp_path / "work" / "code-server.token")
        assert p.returncode == 0, p.stdout + p.stderr
    finally:
        proc.terminate()
        proc.wait(timeout=60)
