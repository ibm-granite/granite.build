# SPDX-License-Identifier: Apache-2.0

"""Lifecycle tests for ``gb server`` against a fake server.

The fake keeps the real ``gbserver standalone --service-dir`` contract (takes the
pid lock, records its state, stamps ``stopped_at`` on SIGTERM, answers the ready
probe) without booting gbserver, so start/stop/restart/crash run in seconds.
"""

import os
import signal
import socket
import sys
import textwrap
import threading
import time

import pytest

from gbcli.services import service_server as svc
from gbcommon.utils import server_service as ss

FAKE_SERVER = textwrap.dedent("""
    import http.server, os, signal, sys
    from gbcommon.utils import server_service as ss

    port, root, mode = int(sys.argv[1]), sys.argv[2], sys.argv[3]
    if mode == "fail":
        print("boom: startup failed", flush=True)
        sys.exit(1)
    paths = ss.ServicePaths.resolve(root)
    lock = ss.acquire_server_lock(paths)
    ss.record_started(paths, port=port, host="127.0.0.1",
                      url=f"http://127.0.0.1:{port}", cwd=os.getcwd())

    class Ready(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/api/v1/deployment-config" else 404)
            self.end_headers()
        def log_message(self, *a):
            pass

    def on_term(*_):
        if mode == "ignore-term":
            return
        ss.mark_stopped(paths, os.getpid())
        lock.release()
        os._exit(0)

    signal.signal(signal.SIGTERM, on_term)
    print("fake server up", flush=True)
    http.server.HTTPServer(("127.0.0.1", port), Ready).serve_forever()
    """)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def paths(tmp_path):
    return ss.ServicePaths.resolve(tmp_path / "server")


@pytest.fixture
def fake(tmp_path, monkeypatch, paths):
    """Make ``start`` launch the fake; ``fake.mode`` picks its behavior."""
    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER)

    class Fake:
        mode = "ok"

    def command(port, host, space_dir, service_paths):
        return [
            sys.executable,
            str(script),
            str(port),
            str(service_paths.root),
            Fake.mode,
        ]

    monkeypatch.setattr(svc, "_command", command)
    # Nothing answers on the default port, so `status` reports no unmanaged server.
    monkeypatch.setenv("GBSERVER_PORT", str(_free_port()))
    yield Fake
    pid = ss.running_pid(paths)
    if pid:
        os.killpg(pid, signal.SIGKILL)


def test_start_status_stop(fake, paths):
    port = _free_port()
    result = svc.start(port=port, paths=paths, timeout=20)
    st = result.status
    assert not result.already_running
    assert st.state == "running" and st.ready and st.exit_code == svc.EXIT_RUNNING
    assert st.url == f"http://127.0.0.1:{port}"
    assert st.pid == ss.read_state(paths)["pid"]
    # Detached into its own session/process group.
    assert os.getpgid(st.pid) == st.pid
    assert "fake server up" in paths.log_file.read_text()

    again = svc.start(port=port, paths=paths, timeout=20)
    assert again.already_running and again.status.pid == st.pid

    stopped = svc.stop(paths=paths, timeout=10)
    assert stopped.was_running and stopped.pid == st.pid and not stopped.killed
    after = svc.status(paths)
    assert after.state == "stopped" and after.exit_code == svc.EXIT_STOPPED
    assert after.info["stopped_at"]

    assert not svc.stop(paths=paths).was_running


def test_crash_reads_as_dead_and_start_recovers(fake, paths):
    st = svc.start(port=_free_port(), paths=paths, timeout=20).status
    os.kill(st.pid, signal.SIGKILL)
    deadline = time.monotonic() + 10
    while ss.running_pid(paths) is not None and time.monotonic() < deadline:
        time.sleep(0.1)
    dead = svc.status(paths)
    assert dead.state == "dead" and dead.exit_code == svc.EXIT_DEAD
    assert dead.info["pid"] == st.pid

    restarted = svc.start(port=_free_port(), paths=paths, timeout=20).status
    assert restarted.state == "running" and restarted.pid != st.pid


def test_stop_kills_a_server_that_ignores_sigterm(fake, paths):
    fake.mode = "ignore-term"
    st = svc.start(port=_free_port(), paths=paths, timeout=20).status
    result = svc.stop(paths=paths, timeout=0.5)
    assert result.killed and result.pid == st.pid
    assert ss.read_state(paths)["killed"] is True
    assert svc.status(paths).state == "stopped"


def test_restart_reuses_the_last_port(fake, paths):
    port = _free_port()
    first = svc.start(port=port, paths=paths, timeout=20).status
    second = svc.restart(paths=paths, start_timeout=20, stop_timeout=10).status
    assert second.pid != first.pid
    assert second.url == f"http://127.0.0.1:{port}" and second.ready


def test_restart_starts_a_server_that_never_ran(fake, paths):
    port = _free_port()
    st = svc.restart(port=port, paths=paths, start_timeout=20).status
    assert st.state == "running" and st.url.endswith(f":{port}")


def test_startup_failure_raises_with_log_tail(fake, paths):
    fake.mode = "fail"
    with pytest.raises(svc.ServerError) as e:
        svc.start(port=_free_port(), paths=paths, timeout=20)
    assert "exit code 1" in str(e.value)
    assert "boom: startup failed" in e.value.log_tail


def test_busy_port_is_refused_before_launch(fake, paths):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(svc.ServerError, match="in use by another process"):
            svc.start(port=s.getsockname()[1], paths=paths, timeout=20)
    assert not paths.log_file.exists()


def test_listener_on_all_interfaces_is_refused(fake, paths):
    with socket.socket() as s:
        s.bind(("0.0.0.0", 0))
        s.listen()
        with pytest.raises(svc.ServerError, match="in use"):
            svc.start(port=s.getsockname()[1], paths=paths, timeout=20)


def test_concurrent_starts_launch_one_server(fake, paths):
    port = _free_port()
    results = []

    def run():
        results.append(svc.start(port=port, paths=paths, timeout=30))

    threads = [threading.Thread(target=run) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len({r.status.pid for r in results}) == 1
    assert sum(not r.already_running for r in results) == 1


def test_each_start_rotates_the_log(fake, paths):
    for _ in range(3):
        svc.start(port=_free_port(), paths=paths, timeout=20)
        svc.stop(paths=paths, timeout=10)
    log = paths.log_file
    assert log.exists()
    assert log.with_name(log.name + ".1").exists()
    assert log.with_name(log.name + ".2").exists()
    assert oct(log.stat().st_mode & 0o777) == oct(0o600)


def test_rotation_keeps_a_bounded_number_of_backups(paths):
    paths.ensure()
    for i in range(svc.LOG_BACKUPS + 3):
        paths.log_file.write_text(f"run {i}\n")
        svc._rotate_logs(paths)
    backups = sorted(p.name for p in paths.log_dir.iterdir())
    assert len(backups) == svc.LOG_BACKUPS
    assert (
        paths.log_dir / "gbserver.log.1"
    ).read_text() == f"run {svc.LOG_BACKUPS + 2}\n"


def test_tail_reads_the_last_lines(tmp_path):
    log = tmp_path / "x.log"
    log.write_text("".join(f"line {i}\n" for i in range(20000)))
    assert svc.tail(log, 2) == "line 19998\nline 19999\n"
    assert svc.tail(log, 0) == ""
    assert svc.tail(tmp_path / "missing.log", 5) == ""


def test_follow_continues_across_rotation(tmp_path):
    log = tmp_path / "x.log"
    log.write_text("old 1\nold 2\n")
    lines = svc.follow(log, 1, interval=0.01)
    assert next(lines) == "old 2\n"
    with open(log, "a") as f:
        f.write("new 1\n")
    assert next(lines) == "new 1\n"
    os.replace(log, tmp_path / "x.log.1")
    log.write_text("fresh 1\n")
    assert next(lines) == "fresh 1\n"
    lines.close()
