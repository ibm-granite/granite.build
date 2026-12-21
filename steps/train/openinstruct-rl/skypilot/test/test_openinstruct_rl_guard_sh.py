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


@pytest.fixture
def token(tmp_path):
    t = tmp_path / "code-server.token"
    t.write_text("s3cret\n")
    t.chmod(0o600)
    return t


@pytest.fixture
def rm_token(tmp_path):
    t = tmp_path / "rm-server.token"
    t.write_text("s3cret\n")
    t.chmod(0o600)
    return t


def test_ok(base, tmp_path, token, rm_token):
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
        "--rm-token-file",
        str(rm_token),
        "--code-url",
        "https://code:1234",
        "--code-token-file",
        str(token),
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
        (["--chat-template", "t.jinja"], "is not an absolute path"),
        (
            ["--rm-url", "/http:/host:8000", "--rm-token-file", "TOK"],
            "is not an http(s) URL",
        ),
        (["--code-url", "{{ bindings.code_url.binding.state }}"], "unrendered Jinja"),
        (["--rm-url", "http://", "--rm-token-file", "TOK"], "is not an http(s) URL"),
        (["--bogus", "x"], "unknown option"),
    ],
)
def test_refusals(base, rm_token, argv, shown):
    argv = [str(rm_token) if a == "TOK" else a for a in argv]
    if "--base-model" not in argv and argv[:1] != []:
        argv = ["--base-model", str(base), *argv]
    proc = _guard(*argv)
    assert proc.returncode == 1
    assert shown in proc.stderr


@pytest.mark.parametrize(
    "argv,shown",
    [
        (["--code-url", "http://c:1234"], "code_url is set but code_token_file is not"),
        (["--code-token-file", "TOKEN"], "code_token_file is set but code_url is not"),
        (
            ["--code-url", "http://c:1234", "--code-token-file", "rel/token"],
            "is not an absolute path",
        ),
        (
            ["--code-url", "http://c:1234", "--code-token-file", "/nope/token"],
            "is not a file on this node",
        ),
        (
            ["--code-url", "http://c:1234", "--code-token-file", "EMPTY"],
            "is empty",
        ),
        (
            ["--code-url", "http://c:1234", "--code-token-file", "{{ x }}"],
            "unrendered Jinja",
        ),
    ],
)
def test_token_file_refusals(base, token, tmp_path, argv, shown):
    empty = tmp_path / "empty.token"
    empty.write_text("")
    argv = [{"TOKEN": str(token), "EMPTY": str(empty)}.get(a, a) for a in argv]
    proc = _guard("--base-model", str(base), *argv)
    assert proc.returncode == 1
    assert shown in proc.stderr


def test_not_a_model_dir(tmp_path):
    proc = _guard("--base-model", str(tmp_path))
    assert proc.returncode == 1 and "no config.json" in proc.stderr


@pytest.mark.parametrize(
    "argv,shown",
    [
        (["--rm-url", "http://r:8000"], "rm_url is set but rm_token_file is not"),
        (["--rm-token-file", "TOKEN"], "rm_token_file is set but rm_url is not"),
        (
            ["--rm-url", "http://r:8000", "--rm-token-file", "rel/token"],
            "is not an absolute path",
        ),
        (
            ["--rm-url", "http://r:8000", "--rm-token-file", "/nope/token"],
            "is not a file on this node",
        ),
        (["--rm-url", "http://r:8000", "--rm-token-file", "EMPTY"], "is empty"),
    ],
)
def test_rm_token_file_refusals(base, rm_token, tmp_path, argv, shown):
    empty = tmp_path / "empty.token"
    empty.write_text("")
    argv = [{"TOKEN": str(rm_token), "EMPTY": str(empty)}.get(a, a) for a in argv]
    proc = _guard("--base-model", str(base), *argv)
    assert proc.returncode == 1
    assert shown in proc.stderr
