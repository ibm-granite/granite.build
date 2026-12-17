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
  # Ignores the first TERM for a while, as a server finishing a request might.
  slow) sleep 60 & s=$!; trap 'kill $s; echo TERM >> "@REC@"; sleep 3; exit 0' TERM; wait $s ;;
esac
"""


def _make_fake(tmp_path, mode="exit", rc=0):
    rec = tmp_path / "rec.txt"
    py = tmp_path / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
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


def _token_files(d):
    return sorted(d.glob("rm-server.*.token"))


def _hold(app, tmp_path, *opts, mode="hold"):
    """Start the wrapper on a holding fake; return (proc, rec) once it serves."""
    py, rec = _make_fake(tmp_path, mode=mode)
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
        (token_file,) = _token_files(tmp_path / "work")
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
    assert not _token_files(tmp_path / "work")


def test_the_server_exit_code_is_kept_and_the_token_goes(app, tmp_path):
    py, _ = _make_fake(tmp_path, rc=3)
    p = subprocess.run(
        _args(app), env=_env(py), capture_output=True, text=True, check=False
    )
    assert p.returncode == 3
    path = pathlib.Path(_token_marker(p.stdout))
    assert path.parent == tmp_path / "work"
    assert not _token_files(tmp_path / "work")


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
    assert pathlib.Path(_token_marker(p.stdout)).parent == d
    assert d.is_dir() and not _token_files(d)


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
    assert pathlib.Path(_token_marker(p.stdout)).parent == tmp_path / "work"


def test_two_servers_in_one_token_dir_keep_their_own_tokens(app, tmp_path):
    first, _ = _hold(app, tmp_path / "a")
    second, _ = _hold(app, tmp_path / "b")
    try:
        work_a, work_b = tmp_path / "a" / "work", tmp_path / "b" / "work"
        assert len(_token_files(work_a)) == 1
        # Both in one directory, as two rm-server targets of one build are.
        env = _env(_make_fake(tmp_path / "c", mode="hold")[0])
        third = subprocess.Popen(
            _args(app, "--token-dir", str(work_a)),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            deadline = time.time() + 10
            while len(_token_files(work_a)) < 2 and time.time() < deadline:
                time.sleep(0.1)
            one, two = _token_files(work_a)
            assert one.read_text() != two.read_text()
        finally:
            third.terminate()
            third.communicate(timeout=15)
        # The first server's token outlives the other's start and stop.
        assert len(_token_files(work_a)) == 1
        assert _token_files(work_b)
    finally:
        for proc in (first, second):
            proc.terminate()
            proc.communicate(timeout=15)


def test_the_token_goes_at_term_not_after_the_server(app, tmp_path):
    # service.sh KILLs the group if the server outlasts its grace, and a KILLed
    # wrapper cannot clean up, so the token must go before the server ends.
    proc, rec = _hold(app, tmp_path, mode="slow")
    try:
        assert _token_files(tmp_path / "work")
        proc.terminate()
        deadline = time.time() + 2
        while _token_files(tmp_path / "work") and time.time() < deadline:
            time.sleep(0.05)
        assert not _token_files(tmp_path / "work")
        assert proc.poll() is None  # the server is still finishing
        proc.communicate(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 143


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
