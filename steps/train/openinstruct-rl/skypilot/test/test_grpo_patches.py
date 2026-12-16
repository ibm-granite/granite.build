# SPDX-License-Identifier: Apache-2.0

"""The build-time patches: grpo_no_abbrev.py and rm_reward.py.

The upstream stand-ins keep the pinned lines each patch anchors on
(open-instruct 26de9960): grpo_fast.py's `__main__` parser call with a minimal
HfArgumentParser, and ground_truth_utils.py's imports, VerifierConfig,
VerificationResult, VerifierFunction and build_all_verifiers, verbatim where the
patch relies on them. The reward-model verifiers are then exercised against a
local HTTP server. test_grpo_flags_in_image.py checks the real, patched files in
the image.
"""

import dataclasses
import http.server
import importlib.util
import json
import pathlib
import subprocess
import sys
import threading

import pytest

_PATCHES = pathlib.Path(__file__).resolve().parents[1] / "patches"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _PATCHES / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ---- grpo_no_abbrev ---------------------------------------------------------------

_GRPO_MAIN = """import argparse
import json


class ArgumentParserPlus(argparse.ArgumentParser):
    def __init__(self, dataclass_types, **kwargs):
        super().__init__(**kwargs)
        self.add_argument("--learning_rate")
        self.add_argument("--output_dir")

    def parse_args_into_dataclasses(self):
        namespace, remaining_args = self.parse_known_args()
        if remaining_args:
            raise ValueError(f"Some specified arguments are not used by the HfArgumentParser: {remaining_args}")
        return vars(namespace), None


if __name__ == "__main__":
    parser = ArgumentParserPlus(
        (
            grpo_utils.GRPOExperimentConfig,
            TokenizerConfig,
            ModelConfig,
            data_loader_lib.StreamingDataLoaderConfig,
            data_loader_lib.VLLMConfig,
            EnvsConfig,
        )
    )
    parser.set_defaults(exp_name="grpo", warmup_ratio=0.0, max_grad_norm=1.0, per_device_train_batch_size=1)
    args, _ = parser.parse_args_into_dataclasses()
    print(json.dumps(args))
"""

_PRELUDE = (
    "import types\n"
    "grpo_utils = data_loader_lib = types.SimpleNamespace("
    "GRPOExperimentConfig=None, StreamingDataLoaderConfig=None, VLLMConfig=None)\n"
    "TokenizerConfig = ModelConfig = EnvsConfig = None\n"
)


def _run_main(path, *argv):
    script = path.with_name("run_" + path.name)
    script.write_text(_PRELUDE + path.read_text())
    return subprocess.run(
        [sys.executable, str(script), *argv],
        capture_output=True,
        text=True,
        check=False,
    )


class TestNoAbbrev:
    def test_upstream_accepts_a_prefix(self, tmp_path):
        p = tmp_path / "grpo_fast.py"
        p.write_text(_GRPO_MAIN)
        proc = _run_main(p, "--learning_rat", "1e-6")
        assert json.loads(proc.stdout)["learning_rate"] == "1e-6"

    def test_patched_refuses_a_prefix(self, tmp_path):
        p = tmp_path / "grpo_fast.py"
        p.write_text(_GRPO_MAIN)
        _load("grpo_no_abbrev").patch(p)
        assert "allow_abbrev=False" in p.read_text()
        proc = _run_main(p, "--learning_rat", "1e-6")
        assert proc.returncode != 0
        assert "--learning_rat" in proc.stderr
        ok = _run_main(p, "--learning_rate", "1e-6")
        assert json.loads(ok.stdout)["learning_rate"] == "1e-6"

    def test_missing_anchor_fails_the_build(self, tmp_path):
        p = tmp_path / "grpo_fast.py"
        p.write_text(_GRPO_MAIN.replace("EnvsConfig,\n", "EnvsConfig, Extra,\n"))
        with pytest.raises(SystemExit, match="not found exactly once"):
            _load("grpo_no_abbrev").patch(p)


# ---- rm_reward --------------------------------------------------------------------

_GTU = '''"""ground_truth_utils stand-in (open-instruct 26de9960)."""

import ast
import asyncio
import dataclasses
import json
import logging
import os
from abc import ABC, abstractmethod
from typing import Any

import requests

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class VerifierConfig:
    @classmethod
    def from_args(cls, *arg_sources) -> "VerifierConfig":
        verifier_fields = {f.name for f in dataclasses.fields(cls)}
        matching_kwargs = {}
        for source in arg_sources:
            if source is None:
                continue
            for field_name in verifier_fields:
                if hasattr(source, field_name):
                    matching_kwargs[field_name] = getattr(source, field_name)
        return cls(**matching_kwargs)


@dataclasses.dataclass
class VerificationResult:
    score: float
    cost: float = 0.0
    reasoning: str | None = None


class VerifierFunction(ABC):
    def __init__(self, name: str, weight: float = 1.0, verifier_config: VerifierConfig | None = None) -> None:
        self.name = name
        self.weight = weight
        self.verifier_config = verifier_config

    @classmethod
    def get_config_class(cls) -> type:
        return VerifierConfig

    @abstractmethod
    def __call__(self, tokenized_prediction, prediction, label, query=None, rollout_state=None):
        """Score."""


def build_all_verifiers(args, streaming_config=None) -> dict[str, VerifierFunction]:
    verifiers: dict[str, VerifierFunction] = {}
    for subclass in VerifierFunction.__subclasses__():
        verifier_config = subclass.get_config_class().from_args(args, streaming_config)
        instance = subclass(verifier_config)
        verifiers[instance.name.lower()] = instance
    return verifiers
'''


@pytest.fixture(scope="module")
def gtu(tmp_path_factory):
    """The patched stand-in, imported."""
    pytest.importorskip("requests")
    p = tmp_path_factory.mktemp("oi") / "ground_truth_utils.py"
    p.write_text(_GTU)
    _load("rm_reward").patch(p)
    spec = importlib.util.spec_from_file_location("gtu_patched", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _RM(http.server.BaseHTTPRequestHandler):
    """A reward model: the score is the reply's length; FAIL_NEXT 500s first."""

    requests: list = []
    auth: list = []
    fail_next = 0
    answer = None

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        type(self).requests.append((self.path, body))
        type(self).auth.append(self.headers.get("Authorization"))
        if type(self).fail_next:
            type(self).fail_next -= 1
            self.send_response(500)
            self.end_headers()
            return
        scores = type(self).answer or [
            float(len(c[-1]["content"])) for c in body["chats"]
        ]
        data = json.dumps({"scores": scores}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


@pytest.fixture
def rm(monkeypatch):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RM)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    _RM.requests, _RM.auth, _RM.fail_next, _RM.answer = [], [], 0, None
    monkeypatch.delenv("RM_API_TOKEN_FILE", raising=False)
    monkeypatch.setenv("RM_API_URL", f"http://127.0.0.1:{server.server_port}/")
    monkeypatch.setenv("RM_API_RETRIES", "3")
    yield _RM
    server.shutdown()


@dataclasses.dataclass
class _Streaming:
    verification_reward: float = 10.0


class TestRmReward:
    def test_registered_with_the_scale_undone(self, gtu):
        v = gtu.build_all_verifiers(object(), _Streaming(verification_reward=10.0))
        assert v["general_rm"].weight == pytest.approx(0.1)
        assert v["general_identity_rm"].weight == pytest.approx(0.1)
        # reward = verification_reward * score * weight = score
        assert 10.0 * 7.0 * v["general_rm"].weight == pytest.approx(7.0)

    def test_zero_scale(self, gtu):
        v = gtu.build_all_verifiers(object(), _Streaming(verification_reward=0.0))
        assert v["general_rm"].weight == 1.0

    def test_general_score(self, gtu, rm):
        v = gtu.build_all_verifiers(object(), _Streaming())["general_rm"]
        prompt = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
        result = v([], "abcd", json.dumps({"messages": prompt}))
        assert result.score == 4.0
        path, body = rm.requests[-1]
        assert path == "/get_scores"
        assert body == {"chats": [prompt + [{"role": "assistant", "content": "abcd"}]]}

    def test_label_in_a_one_item_list(self, gtu, rm):
        v = gtu.build_all_verifiers(object(), _Streaming())["general_rm"]
        label = [json.dumps({"messages": [{"role": "user", "content": "q"}]})]
        assert v([], "ab", label).score == 2.0

    def test_identity_bonus(self, gtu, rm):
        v = gtu.build_all_verifiers(object(), _Streaming())["general_identity_rm"]
        label = json.dumps(
            {
                "messages": [
                    {"role": "system", "content": "id"},
                    {"role": "user", "content": "who?"},
                ],
                "keywords": ["ibm", "granite", "international business machine"],
                "keyword_bonus": 2,
            }
        )
        reply = "I am Granite, made by IBM."
        assert v([], reply, label).score == pytest.approx(len(reply) + 2 * 2 / 3)

    def test_retried_then_scored(self, gtu, rm, monkeypatch):
        monkeypatch.setattr(gtu._rm_time, "sleep", lambda s: None)
        rm.fail_next = 2
        v = gtu.build_all_verifiers(object(), _Streaming())["general_rm"]
        assert (
            v(
                [], "abc", json.dumps({"messages": [{"role": "user", "content": "q"}]})
            ).score
            == 3.0
        )
        assert len(rm.requests) == 3

    @pytest.mark.parametrize("answer", [None, [1.0, 2.0], [float("nan")]])
    def test_failure_raises_never_zero(self, gtu, rm, monkeypatch, answer):
        monkeypatch.setattr(gtu._rm_time, "sleep", lambda s: None)
        if answer is None:
            rm.fail_next = 99
        else:
            rm.answer = answer
        v = gtu.build_all_verifiers(object(), _Streaming())["general_rm"]
        with pytest.raises(RuntimeError, match="failed 3 times"):
            v([], "abc", json.dumps({"messages": [{"role": "user", "content": "q"}]}))

    def test_no_token_file_sends_no_header(self, gtu, rm):
        v = gtu.build_all_verifiers(object(), _Streaming())["general_rm"]
        v([], "ab", json.dumps({"messages": [{"role": "user", "content": "q"}]}))
        assert rm.auth == [None]

    @pytest.mark.parametrize("name", ["general_rm", "general_identity_rm"])
    def test_token_sent(self, gtu, rm, monkeypatch, tmp_path, name):
        tok = tmp_path / "rm-server.token"
        tok.write_text("s3cret\n")
        monkeypatch.setenv("RM_API_TOKEN_FILE", str(tok))
        v = gtu.build_all_verifiers(object(), _Streaming())[name]
        v([], "ab", json.dumps({"messages": [{"role": "user", "content": "q"}]}))
        assert rm.auth == ["Bearer s3cret"]

    @pytest.mark.parametrize("content", [None, "", "\n"])
    def test_bad_token_file_fails_at_build(self, gtu, monkeypatch, tmp_path, content):
        tok = tmp_path / "rm-server.token"
        if content is not None:
            tok.write_text(content)
        monkeypatch.setenv("RM_API_TOKEN_FILE", str(tok))
        with pytest.raises(RuntimeError, match="token file"):
            gtu.build_all_verifiers(object(), _Streaming())

    def test_no_url_raises(self, gtu, monkeypatch):
        monkeypatch.delenv("RM_API_URL", raising=False)
        v = gtu.build_all_verifiers(object(), _Streaming())["general_rm"]
        with pytest.raises(RuntimeError, match="RM_API_URL is not set"):
            v([], "abc", json.dumps({"messages": []}))

    @pytest.mark.parametrize("label", ["{}", '{"messages": "q"}', "[1, 2]"])
    def test_bad_label(self, gtu, label):
        v = gtu.build_all_verifiers(object(), _Streaming())["general_rm"]
        with pytest.raises(ValueError, match="messages list"):
            v([], "abc", label)

    def test_missing_anchor_fails_the_build(self, tmp_path):
        p = tmp_path / "g.py"
        p.write_text(_GTU.replace("def build_all_verifiers(", "def build_verifiers("))
        with pytest.raises(SystemExit, match="anchor not found"):
            _load("rm_reward").patch(p)

    def test_applied_twice_fails_the_build(self, tmp_path):
        p = tmp_path / "g.py"
        p.write_text(_GTU)
        _load("rm_reward").patch(p)
        with pytest.raises(SystemExit, match="already defines"):
            _load("rm_reward").patch(p)

    def test_lost_import_fails_the_build(self, tmp_path):
        p = tmp_path / "g.py"
        p.write_text(_GTU.replace("import requests\n", ""))
        with pytest.raises(SystemExit, match="no longer has 'import requests'"):
            _load("rm_reward").patch(p)


def test_chat_template_patch_is_the_sft_steps():
    sft = (
        _PATCHES.parents[2]
        / "openinstruct-sft"
        / "skypilot"
        / "patches"
        / "chat_template_file.py"
    )
    assert (_PATCHES / "chat_template_file.py").read_bytes() == sft.read_bytes()
