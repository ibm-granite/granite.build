# SPDX-License-Identifier: Apache-2.0

"""Behaviour tests for src/rm_server.sh, the reward model server's token wrapper.

The interpreter is a fake that records the server's argv and the token file it was
handed (the token-generating `-c` call goes to the real interpreter). Serving a
real reward model is the build test's job.
"""

import os
import pathlib
import signal
import subprocess
import sys
import time

import pytest

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
_WRAPPER = _SRC / "rm_server.sh"

_FAKE = """#!/usr/bin/env bash
if [ "${1:-}" = -c ]; then exec "@REALPY@" "$@"; fi
{ printf 'ARGV'; printf ' %s' "$@"; echo; } > "@REC@"
case "@MODE@" in
  exit) exit @RC@ ;;
  hold) sleep 60 & s=$!; trap 'kill $s; echo TERM >> "@REC@"; exit 0' TERM; wait $s ;;
esac
"""


def _make_fake(tmp_path, mode="exit", rc=0):
    rec = tmp_path / "rec.txt"
    py = tmp_path / "bin" / "python"
    py.parent.mkdir(exist_ok=True)
    text = _FAKE.replace("@REC@", str(rec)).replace("@MODE@", mode)
    text = text.replace("@REALPY@", sys.executable).replace("@RC@", str(rc))
    py.write_text(text)
    py.chmod(0o755)
    return py, rec


@pytest.fixture
def app(tmp_path):
    a = tmp_path / "rm_server.py"
    a.write_text("")
    return a


def _env(py, **extra):
    work = py.parent.parent / "work"
    work.mkdir(exist_ok=True)
    return dict(
        os.environ, GB_BUILD_WORKDIR=str(work), RM_SERVER_PYTHON=str(py), **extra
    )


def _args(app, *opts):
    return ["bash", str(_WRAPPER), "--app", str(app), *opts]


def _token_marker(stdout):
    (line,) = [
        ln
        for ln in stdout.splitlines()
        if ln.startswith("GB_ARTIFACT_ID:rm_token_file ")
    ]
    return line.split("GB_ARTIFACT_STATE:", 1)[1]


def _hold(app, tmp_path, *opts):
    """Start the wrapper on a holding fake; return (proc, rec) once it serves."""
    py, rec = _make_fake(tmp_path, mode="hold")
    proc = subprocess.Popen(
        _args(app, *opts),
        env=_env(py),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    deadline = time.time() + 10
    while not rec.exists() and time.time() < deadline:
        time.sleep(0.1)
    time.sleep(0.3)
    return proc, rec


def test_the_server_gets_the_token_file_then_its_args(app, tmp_path):
    proc, rec = _hold(app, tmp_path, "--", "--model", "/m", "--port", "8000")
    try:
        token_file = tmp_path / "work" / "rm-server.token"
        assert token_file.stat().st_mode & 0o777 == 0o600
        token = token_file.read_text()
        assert token.endswith("\n") and len(token.strip()) >= 40
        argv = rec.read_text().splitlines()[0].split(" ")[1:]
        assert argv == [
            str(app),
            "--token-file",
            str(token_file),
            "--model",
            "/m",
            "--port",
            "8000",
        ]
        proc.terminate()
        out, err = proc.communicate(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
    # The path is published, the token never printed.
    assert _token_marker(out) == str(token_file)
    assert token.strip() not in out + err
    # Removed when the server ends.
    assert not token_file.exists()


@pytest.mark.parametrize("sig, rc", [(signal.SIGTERM, 143), (signal.SIGINT, 130)])
def test_a_signal_reaches_the_server_and_the_token_goes(app, tmp_path, sig, rc):
    proc, rec = _hold(app, tmp_path)
    try:
        proc.send_signal(sig)
        proc.communicate(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == rc
    assert rec.read_text().splitlines()[-1] == "TERM"
    assert not (tmp_path / "work" / "rm-server.token").exists()


def test_the_server_exit_code_is_kept_and_the_token_goes(app, tmp_path):
    py, _ = _make_fake(tmp_path, rc=3)
    p = subprocess.run(
        _args(app), env=_env(py), capture_output=True, text=True, check=False
    )
    assert p.returncode == 3
    assert _token_marker(p.stdout) == str(tmp_path / "work" / "rm-server.token")
    assert not (tmp_path / "work" / "rm-server.token").exists()


def test_a_given_token_dir(app, tmp_path):
    py, _ = _make_fake(tmp_path)
    d = tmp_path / "shared dir"
    p = subprocess.run(
        _args(app, "--token-dir", str(d)),
        env=_env(py),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0, p.stderr
    assert _token_marker(p.stdout) == str(d / "rm-server.token")
    assert d.is_dir() and not (d / "rm-server.token").exists()


def test_an_empty_token_dir_is_the_default(app, tmp_path):
    py, _ = _make_fake(tmp_path)
    p = subprocess.run(
        _args(app, "--token-dir", ""),
        env=_env(py),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0, p.stderr
    assert _token_marker(p.stdout) == str(tmp_path / "work" / "rm-server.token")


@pytest.mark.parametrize(
    "opts, env_over, shown",
    [
        ((), {"GB_BUILD_WORKDIR": ""}, "no token directory"),
        (("--token-dir", "rel"), {}, "--token-dir must be an absolute path"),
        (("--bogus", "x"), {}, "unknown option"),
    ],
)
def test_refusals(app, tmp_path, opts, env_over, shown):
    py, rec = _make_fake(tmp_path)
    p = subprocess.run(
        _args(app, *opts),
        env=_env(py) | env_over,
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 1
    assert shown in p.stderr
    assert not rec.exists()


def test_a_missing_app(tmp_path):
    py, rec = _make_fake(tmp_path)
    p = subprocess.run(
        _args(tmp_path / "nope.py"),
        env=_env(py),
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 1
    assert "is not a file" in p.stderr
    assert not rec.exists()
