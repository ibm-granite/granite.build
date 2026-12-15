# SPDX-License-Identifier: Apache-2.0

"""Unit tests for src/openinstruct_rl_guard.sh: the staged paths and bound URLs."""

import pathlib
import subprocess

import pytest

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[1] / "src" / "openinstruct_rl_guard.sh"
)


@pytest.fixture
def base(tmp_path):
    d = tmp_path / "base"
    d.mkdir()
    (d / "config.json").write_text("{}")
    return d


def _guard(*argv):
    return subprocess.run(
        ["bash", str(_SCRIPT), *argv], capture_output=True, text=True, check=False
    )


def test_ok(base, tmp_path):
    (tmp_path / "t.jinja").write_text("x")
    proc = _guard(
        "--base-model",
        str(base),
        "--dataset",
        str(base),
        "--chat-template",
        str(tmp_path / "t.jinja"),
        "--rm-url",
        "http://10.0.0.5:8000",
        "--code-url",
        "https://code:1234",
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "argv,shown",
    [
        ([], "no base model"),
        (["--base-model", "/nope"], "is not a directory"),
        (["--base-model", "{{ bindings.base.binding.path }}"], "unrendered Jinja"),
        (["--dataset", "/nope"], "does not exist"),
        (["--chat-template", "/nope.jinja"], "is not a file"),
        (["--rm-url", "/http:/host:8000"], "is not an http(s) URL"),
        (["--code-url", "{{ bindings.code_url.binding.state }}"], "unrendered Jinja"),
        (["--rm-url", "http://"], "is not an http(s) URL"),
        (["--bogus", "x"], "unknown option"),
    ],
)
def test_refusals(base, argv, shown):
    if "--base-model" not in argv and argv[:1] != []:
        argv = ["--base-model", str(base), *argv]
    proc = _guard(*argv)
    assert proc.returncode == 1
    assert shown in proc.stderr


def test_not_a_model_dir(tmp_path):
    proc = _guard("--base-model", str(tmp_path))
    assert proc.returncode == 1 and "no config.json" in proc.stderr
