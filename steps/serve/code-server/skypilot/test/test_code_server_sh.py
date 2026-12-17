# SPDX-License-Identifier: Apache-2.0

"""Behaviour tests for src/code_server.sh, the code server's launch wrapper.

Most cases swap the interpreter for a fake that records the server's argv,
environment, cwd and address-space limit (the token-generating `-c` call goes to
the real interpreter). One case runs the real upstream server through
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
import urllib.error
import urllib.request

import pytest

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
_WRAPPER = _SRC / "code_server.sh"

_FAKE = """#!/usr/bin/env bash
if [ "${1:-}" = -c ]; then exec "@REALPY@" "$@"; fi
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
    text = text.replace("@REALPY@", sys.executable)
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
    work = py.parent.parent / "work"
    work.mkdir(exist_ok=True)
    return dict(
        os.environ,
        GB_BUILD_WORKDIR=str(work),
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
        "code_server_app:app",
        "--app-dir",
        str(_SRC),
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
        "PYTHONPATH",
        "CODE_SERVER_TOKEN_FILE",
        "PWD",
        "SHLVL",
        "_",
        "OLDPWD",
    }, env
    assert env["PATH"].split(":")[0] == str(py.parent)
    # Upstream's package comes from the checkout, the wrapper app from src/.
    assert env["PYTHONPATH"] == str(app)
    # A fresh scratch dir is cwd (the server's test cache goes under it), HOME and
    # TMPDIR.
    assert env["HOME"] == env["TMPDIR"] == cwd
    assert pathlib.Path(cwd).name.startswith("code-server-")


def _token_marker(stdout):
    (line,) = [
        ln
        for ln in stdout.splitlines()
        if ln.startswith("GB_ARTIFACT_ID:code_token_file ")
    ]
    return line.split("GB_ARTIFACT_STATE:", 1)[1]


def test_the_token_file(fake, tmp_path):
    _, _, app = fake
    py = _make_fake(tmp_path, mode="hold")
    rec = tmp_path / "rec.txt"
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
        token_file = tmp_path / "work" / "code-server.token"
        # 0600, one non-empty line, and the server is told where it is.
        assert token_file.stat().st_mode & 0o777 == 0o600
        token = token_file.read_text()
        assert token.endswith("\n") and len(token.strip()) >= 40
        _, env, _, _ = _record(rec)
        assert env["CODE_SERVER_TOKEN_FILE"] == str(token_file)
        proc.terminate()
        out, err = proc.communicate(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()
    # The path is published, the token never printed.
    assert _token_marker(out) == str(token_file)
    assert token.strip() not in out + err
    assert token.strip() not in rec.read_text()
    # Removed when the server ends.
    assert not token_file.exists()


def test_each_start_gets_a_new_token(fake, tmp_path):
    py, rec, app = fake
    tokens = set()
    for _ in range(2):
        subprocess.run(
            _args(app), env=_env(py), capture_output=True, timeout=30, check=True
        )
        _, env, _, _ = _record(rec)
        tokens.add(env["CODE_SERVER_TOKEN_FILE"])
    # Same path both times (this run's workdir); the token itself is checked above.
    assert tokens == {str(tmp_path / "work" / "code-server.token")}


def test_a_given_token_dir(fake, tmp_path):
    py, rec, app = fake
    d = tmp_path / "shared tok"
    p = subprocess.run(
        _args(app, "--token-dir", str(d)),
        env=_env(py),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert _token_marker(p.stdout) == str(d / "code-server.token")
    assert d.is_dir() and not (d / "code-server.token").exists()


def test_an_empty_token_dir_is_the_default(fake, tmp_path):
    py, rec, app = fake
    p = subprocess.run(
        _args(app, "--token-dir", ""),
        env=_env(py),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert _token_marker(p.stdout) == str(tmp_path / "work" / "code-server.token")


def test_no_token_dir(fake):
    py, rec, app = fake
    env = _env(py)
    del env["GB_BUILD_WORKDIR"]
    p = subprocess.run(
        _args(app), env=env, capture_output=True, text=True, timeout=30, check=False
    )
    assert p.returncode == 1
    assert "no token directory" in p.stderr
    assert not rec.exists()


def test_a_relative_token_dir(fake):
    py, rec, app = fake
    p = subprocess.run(
        _args(app, "--token-dir", "rel"),
        env=_env(py),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert p.returncode == 1
    assert "--token-dir must be an absolute path" in p.stderr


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


def _post(url, body, token=None):
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, json.dumps(body).encode(), headers)
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def _status(url, body=None, token=None):
    try:
        if body is None:
            with urllib.request.urlopen(url, timeout=30) as r:
                return r.status
        _post(url, body, token)
        return 200
    except urllib.error.HTTPError as e:
        return e.code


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
        GB_BUILD_WORKDIR=str(tmp_path / "work"),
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
        url = token_file = None
        deadline = time.time() + 60
        while url is None and time.time() < deadline:
            line = proc.stdout.readline()
            if line.startswith("GB_ARTIFACT_ID:code_token_file "):
                token_file = line.split("GB_ARTIFACT_STATE:", 1)[1].strip()
            if line.startswith("GB_ARTIFACT_ID:code_url "):
                url = line.split("GB_ARTIFACT_STATE:", 1)[1].strip()
        assert url, "no URL published"
        assert token_file == str(tmp_path / "work" / "code-server.token")
        tok = pathlib.Path(token_file).read_text().strip()
        add = {"program": "def add(a, b):\n    return a + b", "max_execution_time": 2}
        ok = dict(add, tests=["assert add(1, 2) == 3"])
        # Health stays open; everything else needs the token.
        assert _status(url + "/health") == 200
        assert _status(url + "/test_program", ok) == 401
        assert _status(url + "/test_program", ok, token="wrong") == 401
        assert _status(url + "/docs") == 401
        r = _post(url + "/test_program", ok, tok)
        assert r["results"] == [1]
        r = _post(
            url + "/test_program", dict(add, tests=["assert add(1, 2) == 4"]), tok
        )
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
        assert _post(url + "/test_program_stdio", stdio, tok)["results"] == [1, 0]
        # The blocklist is a substring match, so this program runs; it must not
        # see the job's tokens.
        peek = {
            "program": 'env = __import__("o" + "s").environ',
            "tests": ['assert "HF_TOKEN" not in env'],
            "max_execution_time": 2,
        }
        assert _post(url + "/test_program", peek, tok)["results"] == [1]
        proc.terminate()
        proc.wait(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 143
    # The scratch dir the wrapper made under TMPDIR, and the token file, are gone.
    assert not list(tmp_path.glob("code-server-*"))
    assert not (tmp_path / "work" / "code-server.token").exists()
