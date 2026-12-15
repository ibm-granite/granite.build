# SPDX-License-Identifier: Apache-2.0

"""Behaviour tests for src/code_server.sh, the code server's launch wrapper.

Most cases swap the interpreter for a fake that records its argv, environment,
cwd and address-space limit. One case runs the real upstream server through
service.sh and code_server.sh; it needs an Open-Instruct checkout (set
OPEN_INSTRUCT_CHECKOUT, or run in the image at /opt/open-instruct) and fastapi +
uvicorn in this interpreter, and skips otherwise.
"""

import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import time
import urllib.request

import pytest

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
_WRAPPER = _SRC / "code_server.sh"

_FAKE = """#!/usr/bin/env bash
{
  printf 'ARGV'; printf ' %s' "$@"; echo
  echo "CWD $(pwd)"
  echo "ULIMIT $(ulimit -v)"
  env | sort | sed 's/^/ENV /'
} > "@REC@"
# The mode is baked in: code_server.sh empties the environment, so the fake cannot
# read it from there.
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
    py.write_text(text.replace("@RC@", str(rc)))
    py.chmod(0o755)
    return py


@pytest.fixture
def fake(tmp_path):
    rec = tmp_path / "rec.txt"
    py = _make_fake(tmp_path)
    app = tmp_path / "oi"
    (app / "open_instruct" / "code_utils").mkdir(parents=True)
    (app / "open_instruct" / "code_utils" / "api.py").write_text("")
    return py, rec, app


def _env(py, **extra):
    return dict(
        os.environ,
        CODE_SERVER_PYTHON=str(py),
        TMPDIR=str(py.parent.parent),
        HF_TOKEN="hf_secret",
        AWS_SECRET_ACCESS_KEY="aws_secret",
        **extra,
    )


def _args(app, *opts):
    return [
        "bash",
        str(_WRAPPER),
        "--host",
        "10.0.0.7",
        "--port",
        "1234",
        "--app-dir",
        str(app),
        *opts,
    ]


def _record(rec):
    lines = rec.read_text().splitlines()
    argv = lines[0].split(" ")[1:]
    env = dict(ln[4:].split("=", 1) for ln in lines if ln.startswith("ENV "))
    cwd = next(ln[4:] for ln in lines if ln.startswith("CWD "))
    ulimit = next(ln[7:] for ln in lines if ln.startswith("ULIMIT "))
    return argv, env, cwd, ulimit


def test_the_uvicorn_command(fake):
    py, rec, app = fake
    p = subprocess.run(
        _args(app, "--workers", "3"),
        env=_env(py),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p.returncode == 0, p.stderr
    argv, _, _, _ = _record(rec)
    assert argv == [
        "-m",
        "uvicorn",
        "open_instruct.code_utils.api:app",
        "--app-dir",
        str(app),
        "--host",
        "10.0.0.7",
        "--port",
        "1234",
        "--workers",
        "3",
    ]
    assert "code-server: 3 workers" in p.stdout


def test_workers_0_is_nproc(fake):
    py, rec, app = fake
    subprocess.run(
        _args(app), env=_env(py), capture_output=True, timeout=30, check=True
    )
    argv, _, _, _ = _record(rec)
    nproc = subprocess.run(["nproc"], capture_output=True, text=True).stdout.strip()
    assert argv[argv.index("--workers") + 1] == nproc


def test_the_environment_is_emptied(fake):
    py, rec, app = fake
    subprocess.run(
        _args(app), env=_env(py), capture_output=True, timeout=30, check=True
    )
    _, env, cwd, _ = _record(rec)
    assert "HF_TOKEN" not in env and "AWS_SECRET_ACCESS_KEY" not in env
    assert set(env) <= {
        "PATH",
        "HOME",
        "TMPDIR",
        "LANG",
        "PYTHONUNBUFFERED",
        "PYTHONDONTWRITEBYTECODE",
        "PWD",
        "SHLVL",
        "_",
        "OLDPWD",
    }, env
    assert env["PATH"].split(":")[0] == str(py.parent)
    # A fresh scratch dir is cwd (the server's test cache goes under it), HOME and
    # TMPDIR.
    assert env["HOME"] == env["TMPDIR"] == cwd
    assert pathlib.Path(cwd).name.startswith("code-server-")


def test_a_scratch_dir_it_made_is_removed(fake):
    py, rec, app = fake
    subprocess.run(
        _args(app), env=_env(py), capture_output=True, timeout=30, check=True
    )
    _, _, cwd, _ = _record(rec)
    assert not pathlib.Path(cwd).exists()


def test_a_given_scratch_dir_is_kept(fake, tmp_path):
    py, rec, app = fake
    scratch = tmp_path / "given"
    subprocess.run(
        _args(app, "--scratch", str(scratch)),
        env=_env(py),
        capture_output=True,
        timeout=30,
        check=True,
    )
    _, _, cwd, _ = _record(rec)
    assert cwd == str(scratch) and scratch.is_dir()


@pytest.mark.parametrize("mb, expected", [("2048", str(2048 * 1024)), ("0", None)])
def test_the_address_space_cap(fake, mb, expected):
    py, rec, app = fake
    p = subprocess.run(
        _args(app, "--memory-mb", mb),
        env=_env(py),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    _, _, _, ulimit = _record(rec)
    if expected is None:
        assert "uncapped" in p.stdout
        assert (
            ulimit
            == subprocess.run(
                ["bash", "-c", "ulimit -v"], capture_output=True, text=True
            ).stdout.strip()
        )
    else:
        assert ulimit == expected
        assert "capped at 2048 MiB per process" in p.stdout


def test_the_server_status_is_passed_on(fake, tmp_path):
    _, _, app = fake
    py = _make_fake(tmp_path, rc=4)
    p = subprocess.run(
        _args(app),
        env=_env(py),
        capture_output=True,
        timeout=30,
        check=False,
    )
    assert p.returncode == 4


@pytest.mark.parametrize("sig, rc", [(signal.SIGTERM, 143), (signal.SIGINT, 130)])
def test_a_signal_reaches_the_server_and_scratch_goes(fake, tmp_path, sig, rc):
    _, rec, app = fake
    py = _make_fake(tmp_path, mode="hold")
    proc = subprocess.Popen(
        _args(app),
        env=_env(py),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 10
        while not rec.exists() and time.time() < deadline:
            time.sleep(0.1)
        time.sleep(0.3)
        proc.send_signal(sig)
        proc.communicate(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == rc
    _, _, cwd, _ = _record(rec)
    # Either signal reaches the server as TERM.
    assert rec.read_text().splitlines()[-1] == "TERM"
    assert not pathlib.Path(cwd).exists()


@pytest.mark.parametrize(
    "opts, message",
    [
        (["--port", "x"], "--port must be a number"),
        (["--workers", "-1"], "--workers must be a whole number"),
        (["--memory-mb", "4G"], "--memory-mb must be a whole number of MiB"),
        (["--bogus", "1"], "unknown option '--bogus'"),
    ],
)
def test_refused(fake, opts, message):
    py, _, app = fake
    p = subprocess.run(
        _args(app, *opts),
        env=_env(py),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p.returncode == 1
    assert message in p.stderr


def test_no_host(fake):
    py, _, app = fake
    p = subprocess.run(
        ["bash", str(_WRAPPER), "--port", "1", "--app-dir", str(app)],
        env=_env(py),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p.returncode == 1
    assert "--host is required" in p.stderr


def test_not_an_open_instruct_checkout(fake, tmp_path):
    py, _, _ = fake
    p = subprocess.run(
        _args(tmp_path / "nowhere"),
        env=_env(py),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p.returncode == 1
    assert "no open_instruct/code_utils/api.py under" in p.stderr


def _checkout():
    for d in (os.environ.get("OPEN_INSTRUCT_CHECKOUT"), "/opt/open-instruct"):
        if d and (pathlib.Path(d) / "open_instruct/code_utils/api.py").is_file():
            return d
    return None


def _post(url, body):
    req = urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


@pytest.mark.skipif(_checkout() is None, reason="no Open-Instruct checkout")
def test_the_real_server_end_to_end(tmp_path):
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
        HF_TOKEN="hf_secret",
    )
    proc = subprocess.Popen(
        [
            "bash",
            str(_SRC / "service.sh"),
            "--name",
            "code-server",
            "--url-id",
            "code_url",
            "--port",
            str(port),
            "--health-poll",
            "1",
            "--",
            "bash",
            str(_WRAPPER),
            "--host",
            "@ADDR@",
            "--port",
            "@PORT@",
            "--workers",
            "2",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        url = None
        deadline = time.time() + 60
        while url is None and time.time() < deadline:
            line = proc.stdout.readline()
            if line.startswith("GB_ARTIFACT_ID:code_url "):
                url = line.split("GB_ARTIFACT_STATE:", 1)[1].strip()
        assert url, "no URL published"
        add = {"program": "def add(a, b):\n    return a + b", "max_execution_time": 2}
        r = _post(url + "/test_program", dict(add, tests=["assert add(1, 2) == 3"]))
        assert r["results"] == [1]
        r = _post(url + "/test_program", dict(add, tests=["assert add(1, 2) == 4"]))
        assert r["results"] == [0]
        stdio = {
            "program": "import sys\nfor l in sys.stdin.read().split():\n"
            "    print(int(l) + 1)",
            "tests": [
                {"input": "1\n", "output": "2\n"},
                {"input": "5\n", "output": "7\n"},
            ],
            "max_execution_time": 2,
        }
        assert _post(url + "/test_program_stdio", stdio)["results"] == [1, 0]
        # The blocklist is a substring match, so this program runs; it must not
        # see the job's tokens.
        peek = {
            "program": 'env = __import__("o" + "s").environ',
            "tests": ['assert "HF_TOKEN" not in env'],
            "max_execution_time": 2,
        }
        assert _post(url + "/test_program", peek)["results"] == [1]
        proc.terminate()
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 143
    # The scratch dir the wrapper made under TMPDIR is gone.
    assert not list(tmp_path.glob("code-server-*"))
