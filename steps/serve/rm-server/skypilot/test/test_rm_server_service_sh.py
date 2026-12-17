# SPDX-License-Identifier: Apache-2.0

"""Behaviour tests for src/service.sh, the SERVICE lifecycle.

The server is python's http.server, so the health probe and the URL are real; every
case runs in a few seconds. The script must publish the URL only once the server
answers, and every way out of the hold must exit non-zero.
"""

import os
import pathlib
import signal
import socket
import subprocess
import sys
import time

import pytest

_SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "src" / "service.sh"
_SERVE = [sys.executable, "-m", "http.server", "@PORT@", "--bind", "@ADDR@"]


def _port() -> int:
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _env():
    return dict(
        os.environ,
        SERVICE_PYTHON=sys.executable,
        GB_SKYPILOT_CLUSTER_NAME="gb-cluster-1",
    )


def _args(port, *opts, server=None):
    return [
        "bash",
        str(_SCRIPT),
        "--name",
        "svc",
        "--url-id",
        "rm_url",
        "--port",
        str(port),
        "--health-path",
        "/",
        "--health-poll",
        "1",
        "--stop-poll",
        "1",
        *opts,
        "--",
        *(server or _SERVE),
    ]


def _run(port, *opts, server=None, timeout=60):
    return subprocess.run(
        _args(port, *opts, server=server),
        capture_output=True,
        text=True,
        env=_env(),
        timeout=timeout,
        check=False,
    )


def _markers(out):
    return [ln for ln in out.splitlines() if ln.startswith("GB_ARTIFACT_ID:")]


def _url(out):
    (line,) = [m for m in _markers(out) if m.startswith("GB_ARTIFACT_ID:rm_url ")]
    return line.split("GB_ARTIFACT_STATE:", 1)[1]


class TestPublish:
    def test_lifetime_cap_ends_a_healthy_server_non_zero(self):
        port = _port()
        p = _run(port, "--max-lifetime", "2")
        assert p.returncode != 0
        assert "lifetime cap of 2s reached" in p.stderr
        # cluster_name first, then the URL only after health, each on its own line.
        markers = _markers(p.stdout)
        assert markers[0] == (
            "GB_ARTIFACT_ID:cluster_name GB_ARTIFACT_STATE:gb-cluster-1"
        )
        url = _url(p.stdout)
        assert url.startswith("http://") and url.endswith(f":{port}")
        lines = p.stdout.splitlines()
        healthy = next(i for i, ln in enumerate(lines) if "svc: healthy after" in ln)
        assert lines.index(markers[1]) == healthy + 1

    def test_the_url_answers_while_held(self, tmp_path):
        port = _port()
        stop = tmp_path / "stop"
        proc = subprocess.Popen(
            _args(port, "--stop-file", str(stop)),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_env(),
        )
        try:
            url = None
            deadline = time.time() + 30
            while url is None and time.time() < deadline:
                line = proc.stdout.readline()
                if line.startswith("GB_ARTIFACT_ID:rm_url "):
                    url = line.split("GB_ARTIFACT_STATE:", 1)[1].strip()
            assert url, "no URL published"
            import urllib.request

            with urllib.request.urlopen(url + "/", timeout=5) as r:
                assert r.status == 200
            stop.write_text("trainer finished\n")
            rc = proc.wait(timeout=30)
        finally:
            if proc.poll() is None:
                proc.kill()
        assert rc != 0
        assert "the stop file appeared (trainer finished)" in proc.stderr.read()


class TestFailures:
    def test_a_server_that_dies_before_health_publishes_nothing(self):
        p = _run(_port(), server=["bash", "-c", "exit 7"])
        assert p.returncode == 1
        assert "the server exited with 7 before answering /" in p.stderr
        assert _markers(p.stdout) == [
            "GB_ARTIFACT_ID:cluster_name GB_ARTIFACT_STATE:gb-cluster-1"
        ]

    def test_health_timeout(self):
        p = _run(_port(), "--health-timeout", "2", server=["sleep", "60"])
        assert p.returncode == 1
        assert "did not answer / within 2s" in p.stderr
        assert len(_markers(p.stdout)) == 1

    def test_health_timeout_kills_a_server_that_ignores_term(self, tmp_path):
        # A model load stuck in native code ignores TERM; the GPU must still be freed.
        pid = tmp_path / "pid"
        server = [
            "bash",
            "-c",
            f'trap "" TERM; echo $$ > {pid}; while :; do sleep 1; done',
        ]
        env = dict(_env(), SERVICE_KILL_GRACE="1")
        p = subprocess.run(
            _args(_port(), "--health-timeout", "2", server=server),
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
        assert p.returncode == 1
        assert "did not answer / within 2s" in p.stderr
        time.sleep(0.5)
        assert not pathlib.Path(f"/proc/{pid.read_text().strip()}").exists()

    def test_the_lifetime_cap_kills_a_server_that_ignores_term(self, tmp_path):
        pid = tmp_path / "pid"
        server = [
            "bash",
            "-c",
            f'echo $$ > {pid}; trap "" TERM; '
            f'{sys.executable} -m http.server "$1" --bind "$2" & wait',
            "x",
            "@PORT@",
            "@ADDR@",
        ]
        env = dict(_env(), SERVICE_KILL_GRACE="1")
        p = subprocess.run(
            _args(_port(), "--max-lifetime", "2", server=server),
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
        assert p.returncode != 0
        assert "lifetime cap of 2s reached" in p.stderr
        time.sleep(0.5)
        assert not pathlib.Path(f"/proc/{pid.read_text().strip()}").exists()

    # The leader (a wrapper, like rm_server.sh) exits on TERM at once, so the main
    # shell's wait returns while a watchdog is still in stop_server's grace loop;
    # its child ignores TERM, so only the group KILL ends it.
    @staticmethod
    def _wrapper_with_a_stubborn_child(pid):
        return [
            "bash",
            "-c",
            f'(trap "" TERM; exec {sys.executable} -m http.server "$1" --bind "$2") & '
            f"echo $! > {pid}; wait",
            "x",
            "@PORT@",
            "@ADDR@",
        ]

    @staticmethod
    def _gone(pid, within=5.0):
        proc = pathlib.Path(f"/proc/{pid.read_text().strip()}")
        deadline = time.monotonic() + within
        while proc.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        return not proc.exists()

    def test_the_lifetime_cap_kills_a_child_that_ignores_term(self, tmp_path):
        pid = tmp_path / "pid"
        env = dict(_env(), SERVICE_KILL_GRACE="2")
        p = subprocess.run(
            _args(
                _port(),
                "--max-lifetime",
                "2",
                server=self._wrapper_with_a_stubborn_child(pid),
            ),
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
        assert p.returncode != 0
        assert "lifetime cap of 2s reached" in p.stderr
        assert self._gone(pid, within=0.5)

    def test_the_stop_file_kills_a_child_that_ignores_term(self, tmp_path):
        pid, stop = tmp_path / "pid", tmp_path / "stop"
        env = dict(_env(), SERVICE_KILL_GRACE="2")
        proc = subprocess.Popen(
            _args(
                _port(),
                "--stop-file",
                str(stop),
                "--stop-poll",
                "1",
                server=self._wrapper_with_a_stubborn_child(pid),
            ),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            for line in proc.stdout:
                if "holding the allocation" in line:
                    break
            stop.write_text("done\n")
            _, err = proc.communicate(timeout=60)
        finally:
            proc.kill()
        assert proc.returncode != 0
        assert "the stop file appeared (done)" in err
        assert self._gone(pid, within=0.5)

    def test_a_leader_that_exits_while_held_takes_its_group(self, tmp_path):
        pid = tmp_path / "pid"
        server = [
            "bash",
            "-c",
            f'{sys.executable} -m http.server "$1" --bind "$2" & '
            f"echo $! > {pid}; sleep 3; exit 0",
            "x",
            "@PORT@",
            "@ADDR@",
        ]
        p = _run(_port(), server=server)
        assert p.returncode != 0
        assert "the server exited (rc=0)" in p.stderr
        assert "GB_ARTIFACT_STATE:http://" in p.stdout
        assert self._gone(pid, within=0.5)

    def test_a_leader_that_exits_before_health_takes_its_group(self, tmp_path):
        pid = tmp_path / "pid"
        server = ["bash", "-c", f"sleep 300 & echo $! > {pid}; exit 3"]
        p = _run(_port(), server=server)
        assert p.returncode != 0
        assert "the server exited with 3 before answering" in p.stderr
        assert self._gone(pid, within=0.5)

    def test_no_temporary_files_are_left(self, tmp_path):
        env = dict(_env(), TMPDIR=str(tmp_path))
        p = subprocess.run(
            _args(_port(), "--max-lifetime", "1"),
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
        assert "lifetime cap of 1s reached" in p.stderr
        assert list(tmp_path.iterdir()) == []

    @pytest.mark.parametrize(
        "hosts, want",
        [
            ("127.0.1.1 {h}\n10.1.2.3 {h}.cluster {h}\n", "10.1.2.3"),
            ("::1 {h}\n10.9.9.9 {h}\n", "10.9.9.9"),
        ],
    )
    def test_a_loopback_hosts_entry_is_skipped(self, tmp_path, hosts, want):
        f = tmp_path / "hosts"
        f.write_text(hosts.format(h=socket.gethostname()))
        env = dict(_env(), SERVICE_HOSTS_FILE=str(f))
        p = subprocess.run(
            _args(_port(), "--health-timeout", "1", server=["sleep", "30"]),
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )
        assert f"svc: serving on {want}:" in p.stdout

    def test_a_server_that_dies_while_held_fails(self):
        # Answers health once (http.server), then the wrapper kills it.
        port = _port()
        server = [
            "bash",
            "-c",
            f'{sys.executable} -m http.server "$1" --bind "$2" & s=$!;'
            " sleep 4; kill $s; exit 3",
            "x",
            "@PORT@",
            "@ADDR@",
        ]
        p = _run(port, server=server)
        assert p.returncode == 3
        assert "the server exited (rc=3) before the teardown target" in p.stderr
        assert _url(p.stdout)

    def test_a_stale_stop_file_is_removed_before_publishing(self, tmp_path):
        stop = tmp_path / "stop"
        stop.write_text("left by an earlier attempt")
        p = _run(_port(), "--stop-file", str(stop), "--max-lifetime", "3")
        assert "removing the stale stop file" in p.stdout
        assert "lifetime cap of 3s reached" in p.stderr
        assert not stop.exists()

    @pytest.mark.parametrize("sig, rc", [(signal.SIGTERM, 143), (signal.SIGINT, 130)])
    def test_a_signal_stops_the_server(self, sig, rc):
        port = _port()
        proc = subprocess.Popen(
            _args(port),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_env(),
        )
        try:
            deadline = time.time() + 30
            while time.time() < deadline:
                if "holding the allocation" in proc.stdout.readline():
                    break
            proc.send_signal(sig)
            out, err = proc.communicate(timeout=15)
        finally:
            if proc.poll() is None:
                proc.kill()
        assert proc.returncode == rc
        assert f"received {sig.name}" in err
        # The server went with it: the port is free again (SO_REUSEADDR, as the
        # server itself binds: the health probe's closed connection is in TIME_WAIT).
        with socket.socket() as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            for _ in range(20):
                try:
                    s.bind(("", port))
                    break
                except OSError:
                    time.sleep(0.25)
            else:
                pytest.fail("the server outlived the signal")

    def test_a_signal_during_the_load_stops_the_server_too(self, tmp_path):
        pidfile = tmp_path / "pid"
        server = ["bash", "-c", f"echo $$ > {pidfile}; exec sleep 60"]
        proc = subprocess.Popen(
            _args(_port(), server=server),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=_env(),
        )
        try:
            deadline = time.time() + 10
            while not pidfile.exists() and time.time() < deadline:
                time.sleep(0.1)
            time.sleep(0.5)
            proc.terminate()
            proc.communicate(timeout=15)
        finally:
            if proc.poll() is None:
                proc.kill()
        assert proc.returncode == 143
        pid = int(pidfile.read_text())
        for _ in range(20):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.25)
        else:
            os.kill(pid, signal.SIGKILL)
            pytest.fail("the server outlived a TERM sent during its load")


class TestArguments:
    @pytest.mark.parametrize(
        "opts, message",
        [
            (["--url-id", "Bad-Id"], "--url-id must be a lowercase identifier"),
            (["--port", "x"], "--port must be a number"),
            (["--port", "70000"], "--port must be 1-65535"),
            (["--health-poll", "0"], "--health-poll must be a positive number"),
            (["--health-timeout", ""], "--health-timeout must be a positive number"),
            (["--max-lifetime", "-1"], "--max-lifetime must be a whole number"),
            (["--health-path", "health"], "--health-path must start with /"),
            (["--bogus", "1"], "unknown option '--bogus'"),
        ],
    )
    def test_refused(self, opts, message):
        # A later option wins, so each case overrides one of _args' defaults.
        p = subprocess.run(
            [*_args(_port())[: -len(_SERVE) - 1], *opts, "--", *_SERVE],
            capture_output=True,
            text=True,
            env=_env(),
            timeout=10,
            check=False,
        )
        assert p.returncode == 1
        assert message in p.stderr
        assert _markers(p.stdout) == []

    def test_no_server_command(self):
        p = subprocess.run(
            ["bash", str(_SCRIPT), "--url-id", "u", "--port", "1", "--"],
            capture_output=True,
            text=True,
            env=_env(),
            timeout=10,
            check=False,
        )
        assert p.returncode == 1
        assert "no server command after --" in p.stderr

    def test_the_url_id_is_required(self):
        p = subprocess.run(
            ["bash", str(_SCRIPT), "--port", "1", "--", "true"],
            capture_output=True,
            text=True,
            env=_env(),
            timeout=10,
            check=False,
        )
        assert p.returncode == 1
        assert "--url-id is required" in p.stderr
