# SPDX-License-Identifier: Apache-2.0

"""The cluster fixture stays consistent with the step contract.

Renders the rm-server target through the template's validation, checks the
serve -> consume -> teardown wiring, and runs the consumer's probe against a
local stand-in for the reward model, so the fixture cannot drift without a fast
test failing.
"""

import json
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml
from libgbtest.step_templates import expanded_step_template

from gbserver.utils.template import fill_template

_HERE = Path(__file__).resolve().parent
_BUILD = yaml.safe_load(
    (_HERE.parent / "test-data/slurm-templated/build.yaml").read_text()
)
_SPEC = yaml.safe_load(
    (_HERE.parent / "test-data/slurm-templated/buildtest.yaml").read_text()
)
_TARGETS = _BUILD["granite.build"]["targets"]
_TEMPLATE = expanded_step_template(_HERE.parent / "step-template.yaml")
_RUN = _TEMPLATE["environment_configs"]["Skypilot"]["launchers"]["rm_server"]["config"][
    "run"
]
_DEFAULTS = _TEMPLATE["config"]["rm_server_config"]


def _step(name):
    (step,) = _TARGETS[name]["steps"]
    return step


def test_the_targets_and_the_spec_agree():
    assert set(_TARGETS) == set(_SPEC["targets"])
    assert [t["target_name"] for t in _SPEC["target_expectations"]] == list(_TARGETS)


def test_the_server_renders_through_validation():
    config = _step("rm-server")["config"]
    assert _step("rm-server")["step_uri"] == "space://steps/serve/rm-server"
    assert set(config["rm_server_config"]) <= set(_DEFAULTS)
    ctx = {
        "config": {
            "rm_server_config": dict(_DEFAULTS, **config["rm_server_config"]),
            "launcher_config": config["launcher_config"],
        },
        "bindings": {"model": {"binding": {"path": "/staged/model"}}},
    }
    assert "./src/service.sh" in fill_template(_RUN, ctx, strict=True)


def test_the_server_declares_the_step_outputs():
    outs = _TARGETS["rm-server"]["outputs"]
    assert set(outs) == set(_TEMPLATE["outputs"]["optional"])
    assert all(o["uri"].startswith("mem://") for o in outs.values())
    assert set(_TARGETS["rm-server"]["inputs"]) == set(_TEMPLATE["inputs"]["required"])


def test_the_wiring():
    assert _TARGETS["probe"]["inputs"]["rm"] == {"binding": "rm-server.rm_url"}
    assert _TARGETS["probe"]["inputs"]["rm_token_file"] == {
        "binding": "rm-server.rm_token_file"
    }
    td = _TARGETS["teardown"]
    assert td["inputs"]["scores"] == {"binding": "probe.scores"}
    assert td["inputs"]["rm_cluster"] == {"binding": "rm-server.cluster_name"}
    (step,) = td["steps"]
    assert step["step_uri"] == "space://steps/skypilot-teardown"
    assert step["config"]["teardown_config"]["cluster_names"] == [
        "{{ bindings.rm_cluster.binding.state }}"
    ]


def _probe_program() -> str:
    command = _step("probe")["config"]["command_config"]["command"]
    m = re.search(r"<<'PROBE'\n(.*?)\nPROBE\n", command, re.S)
    assert m, "no PROBE heredoc in the probe command"
    return m[1]


@pytest.fixture
def stub_rm():
    """A stand-in reward model: scores a reply of '4' above anything else.

    Like the real one, it refuses /get_scores without the token (``srv.token``);
    ``srv.open`` turns that off, to check the probe notices.
    """
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj):
            body = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send({"status": "ok", "model": "stub"})

        def do_POST(self):
            chats = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if (
                not self.server.open
                and self.headers.get("Authorization") != f"Bearer {self.server.token}"
            ):
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            seen.append(chats)
            self._send(
                {
                    "scores": [
                        (
                            self.server.good
                            if c[-1]["content"] == "4"
                            else self.server.bad
                        )
                        for c in chats["chats"]
                    ]
                }
            )

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    srv.good, srv.bad = 2.5, -1.0
    srv.token, srv.open = "s3cret", False
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv, f"http://127.0.0.1:{srv.server_address[1]}", seen
    srv.shutdown()


@pytest.fixture
def token_file(tmp_path):
    t = tmp_path / "rm-server.token"
    t.write_text("s3cret\n")
    return t


def _probe(url, out, token_file):
    return subprocess.run(
        [sys.executable, "-c", _probe_program(), url, str(out), str(token_file)],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_the_probe_scores_through_the_url(stub_rm, tmp_path, token_file):
    srv, url, seen = stub_rm
    p = _probe(url, tmp_path / "s.json", token_file)
    assert p.returncode == 0, p.stderr
    assert "refused without the token" in p.stdout
    assert json.loads((tmp_path / "s.json").read_text()) == {"scores": [2.5, -1.0]}
    (body,) = seen  # the refused request is not scored
    assert [c[-1]["role"] for c in body["chats"]] == ["assistant", "assistant"]


def test_the_probe_fails_when_the_server_is_open(stub_rm, tmp_path, token_file):
    srv, url, _ = stub_rm
    srv.open = True
    p = _probe(url, tmp_path / "s.json", token_file)
    assert p.returncode != 0
    assert "a request without the token was served" in p.stderr


def test_the_probe_fails_when_the_rm_ranks_wrong(stub_rm, tmp_path, token_file):
    srv, url, _ = stub_rm
    srv.good, srv.bad = -1.0, 2.5
    p = _probe(url, tmp_path / "s.json", token_file)
    assert p.returncode != 0
    assert "ranked 2+2=5 over 2+2=4" in p.stderr
    assert not (tmp_path / "s.json").exists()
