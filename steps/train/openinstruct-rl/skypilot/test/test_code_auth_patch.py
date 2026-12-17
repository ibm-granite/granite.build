# SPDX-License-Identifier: Apache-2.0

"""The build-time patch patches/code_auth.py.

The stand-in keeps, verbatim, the lines of the pinned ground_truth_utils.py
(open-instruct 26de9960) the patch anchors on: `import os`, the CodeVerifier class
line, the `apply_perf_penalty` line of its __init__, and the request's `headers=`
line, inside a trimmed CodeVerifier that posts the way upstream's does. The patched
verifier then talks to a local server that checks the bearer token.
test_grpo_flags_in_image.py checks the real, patched file in the image.
"""

import asyncio
import dataclasses
import http.server
import importlib.util
import json
import pathlib
import subprocess
import sys
import threading

import pytest

_PATCH = pathlib.Path(__file__).resolve().parents[1] / "patches" / "code_auth.py"

_GTU = """import asyncio
import dataclasses
import os

import requests


@dataclasses.dataclass
class CodeVerifierConfig:
    code_api_url: str
    code_max_execution_time: float
    code_pass_rate_reward_threshold: float
    code_apply_perf_penalty: bool


class VerifierFunction:
    pass


class CodeVerifier(VerifierFunction):
    def __init__(self, verifier_config: CodeVerifierConfig) -> None:
        self.verifier_config = verifier_config
        self.pass_rate_reward_threshold = verifier_config.code_pass_rate_reward_threshold
        self.apply_perf_penalty = verifier_config.code_apply_perf_penalty

    async def async_call(self, prediction, label):
        payload = {"program": prediction, "tests": label, "max_execution_time": 1.0}
        try:
            session = requests.Session()

            def make_request():
                response = session.post(
                    self.verifier_config.code_api_url,
                    json=payload,
                    headers={"Content-Type": "application/json"},
                    timeout=30,
                )
                response.raise_for_status()
                return response.json()

            result = await asyncio.to_thread(make_request)
            passes = result["results"]
            return sum(passes) / len(passes) if passes else 0.0
        except Exception:
            return 0.0
"""


def _load_patch():
    spec = importlib.util.spec_from_file_location("code_auth", _PATCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def gtu(tmp_path, monkeypatch):
    path = tmp_path / "ground_truth_utils.py"
    path.write_text(_GTU)
    _load_patch().patch(path)
    monkeypatch.syspath_prepend(str(tmp_path))
    sys.modules.pop("ground_truth_utils", None)
    import ground_truth_utils  # noqa: PLC0415

    yield ground_truth_utils
    sys.modules.pop("ground_truth_utils", None)


@pytest.fixture
def server():
    seen = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            seen.append(self.headers.get("Authorization"))
            ok = self.headers.get("Authorization") == "Bearer s3cret"
            body = json.dumps({"results": [1, 1]} if ok else {"detail": "no"}).encode()
            self.send_response(200 if ok else 401)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/test_program", seen
    srv.shutdown()


def _verifier(gtu, url):
    cfg = gtu.CodeVerifierConfig(url, 1.0, 0.0, False)
    return gtu.CodeVerifier(cfg)


def _score(v):
    return asyncio.run(v.async_call("def f(): pass", ["assert True"]))


def test_the_token_is_sent(gtu, server, tmp_path, monkeypatch):
    url, seen = server
    tok = tmp_path / "token"
    tok.write_text("s3cret\n")
    monkeypatch.setenv("CODE_API_TOKEN_FILE", str(tok))
    assert _score(_verifier(gtu, url)) == 1.0
    assert seen == ["Bearer s3cret"]


def test_no_variable_no_header(gtu, server, monkeypatch):
    url, seen = server
    monkeypatch.delenv("CODE_API_TOKEN_FILE", raising=False)
    # Upstream's behaviour, kept: a refused request scores 0.
    assert _score(_verifier(gtu, url)) == 0.0
    assert seen == [None]


def test_a_wrong_token_is_refused(gtu, server, tmp_path, monkeypatch):
    url, _ = server
    tok = tmp_path / "token"
    tok.write_text("other")
    monkeypatch.setenv("CODE_API_TOKEN_FILE", str(tok))
    assert _score(_verifier(gtu, url)) == 0.0


def test_a_missing_token_file_fails_at_construction(gtu, tmp_path, monkeypatch):
    monkeypatch.setenv("CODE_API_TOKEN_FILE", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="cannot read the code server's token file"):
        _verifier(gtu, "http://x/test_program")


def test_an_empty_token_file_fails_at_construction(gtu, tmp_path, monkeypatch):
    tok = tmp_path / "token"
    tok.write_text("  \n")
    monkeypatch.setenv("CODE_API_TOKEN_FILE", str(tok))
    with pytest.raises(RuntimeError, match="token file .* is empty"):
        _verifier(gtu, "http://x/test_program")


def _run_patch(path):
    return subprocess.run(
        [sys.executable, str(_PATCH), str(path)],
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize(
    "drop, name",
    [
        ("class CodeVerifier(VerifierFunction):\n", "CodeVerifier class"),
        (
            "        self.apply_perf_penalty = verifier_config.code_apply_perf_penalty\n",
            "CodeVerifier.__init__",
        ),
        (
            '                    headers={"Content-Type": "application/json"},\n',
            "CodeVerifier request headers",
        ),
    ],
)
def test_a_missing_anchor_fails_the_build(tmp_path, drop, name):
    path = tmp_path / "gtu.py"
    path.write_text(_GTU.replace(drop, ""))
    p = _run_patch(path)
    assert p.returncode == 1
    assert f"({name}) not found exactly once" in p.stderr


def test_applied_twice_fails_the_build(tmp_path):
    path = tmp_path / "gtu.py"
    path.write_text(_GTU)
    assert _run_patch(path).returncode == 0
    p = _run_patch(path)
    assert p.returncode == 1
    assert "already applied" in p.stderr


def test_a_lost_import_fails_the_build(tmp_path):
    path = tmp_path / "gtu.py"
    path.write_text(_GTU.replace("import os\n", ""))
    p = _run_patch(path)
    assert p.returncode == 1
    assert "needs `import os`" in p.stderr


def test_the_patch_keeps_a_dataclass_config(gtu):
    # The patch touches only CodeVerifier; the config is unchanged.
    assert [f.name for f in dataclasses.fields(gtu.CodeVerifierConfig)] == [
        "code_api_url",
        "code_max_execution_time",
        "code_pass_rate_reward_threshold",
        "code_apply_perf_penalty",
    ]
