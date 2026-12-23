# SPDX-License-Identifier: Apache-2.0

"""Lifecycle tests for ``gb server`` against a fake server (see libgbtest)."""

import os
import signal
import socket
import threading
import time

import pytest
from libgbtest.fake_gbserver import GB_SERVER_XDIST_GROUP
from libgbtest.fake_gbserver import FakeReadyServer as _Gbserver
from libgbtest.fake_gbserver import free_port as _free_port
from libgbtest.fake_gbserver import install_fake, kill_tracked
from libgbtest.fake_gbserver import occupy as _occupy

from gbcli.services import service_server as svc
from gbcommon.utils import server_service as ss

pytestmark = GB_SERVER_XDIST_GROUP


@pytest.fixture
def paths(tmp_path):
    return ss.ServicePaths.resolve(tmp_path / "server")


@pytest.fixture
def fake(tmp_path, monkeypatch, paths):
    """Make ``start`` launch the fake; ``fake.mode`` picks its behavior."""
    yield install_fake(monkeypatch, tmp_path, svc)
    kill_tracked(paths)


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
        with pytest.raises(svc.ServerError, match="in use"):
            svc.start(port=s.getsockname()[1], paths=paths, timeout=20)
    assert not paths.log_file.exists()


def test_listener_on_all_interfaces_is_refused(fake, paths):
    with socket.socket() as s:
        s.bind(("0.0.0.0", 0))
        s.listen()
        with pytest.raises(svc.ServerError, match="in use"):
            svc.start(port=s.getsockname()[1], paths=paths, timeout=20)


def test_no_port_gets_one_from_the_os(fake, paths):
    st = svc.start(paths=paths, timeout=20).status
    assert st.ready and st.url.startswith("http://127.0.0.1:")
    launch = ss.read_launch(paths)
    assert launch["port_auto"] is True and st.url.endswith(f":{launch['port']}")
    assert launch["pid"] == st.pid


def test_gbserver_port_env_counts_as_asked_for(fake, paths, monkeypatch):
    monkeypatch.setenv("GBSERVER_PORT", str(svc.DEFAULT_PORT))
    with _occupy(svc.DEFAULT_PORT):
        with pytest.raises(svc.ServerError, match="in use; set GBSERVER_PORT"):
            svc.start(paths=paths, timeout=20)


@pytest.mark.parametrize("asked", [True, False])
def test_only_availability_decides_the_port(fake, paths, asked):
    # A gbserver on the port may be another user's: busy is all that counts.
    other = _Gbserver(svc.DEFAULT_PORT)
    try:
        if asked:
            with pytest.raises(svc.ServerError, match="in use; pass another --port"):
                svc.start(port=svc.DEFAULT_PORT, paths=paths, timeout=20)
        else:
            st = svc.start(paths=paths, timeout=20).status
            assert st.ready and not st.url.endswith(f":{svc.DEFAULT_PORT}")
    finally:
        other.close()


def test_restart_retries_a_picked_port_then_picks_again(fake, paths):
    first = svc.start(paths=paths, timeout=20).status
    again = svc.restart(paths=paths, start_timeout=20, stop_timeout=10).status
    assert again.url == first.url
    svc.stop(paths=paths, timeout=10)
    with _occupy(int(first.url.rsplit(":", 1)[1])):
        moved = svc.restart(paths=paths, start_timeout=20, stop_timeout=10).status
    assert moved.ready and moved.url != first.url


def test_restart_follows_a_newer_hand_run_server(fake, paths):
    svc.start(paths=paths, timeout=20)
    svc.stop(paths=paths, timeout=10)
    # As if `gbserver standalone --service-dir --port P` ran by hand since.
    hand_port = _free_port()
    ss.write_state(paths, {"pid": 1, "port": hand_port, "stopped_at": "x"})
    st = svc.restart(paths=paths, start_timeout=20, stop_timeout=10).status
    assert st.url.endswith(f":{hand_port}")


def test_restart_requires_an_asked_for_port_again(fake, paths):
    port = _free_port()
    svc.start(port=port, paths=paths, timeout=20)
    svc.stop(paths=paths, timeout=10)
    assert ss.read_launch(paths)["port_auto"] is False
    with _occupy(port):
        with pytest.raises(svc.ServerError, match="in use"):
            svc.restart(paths=paths, start_timeout=20, stop_timeout=10)


def test_restart_to_a_busy_port_keeps_the_server_running(fake, paths):
    st = svc.start(port=_free_port(), paths=paths, timeout=20).status
    with _occupy(svc.DEFAULT_PORT):
        with pytest.raises(svc.ServerError, match="in use"):
            svc.restart(port=svc.DEFAULT_PORT, paths=paths, start_timeout=20)
    after = svc.status(paths)
    assert after.state == "running" and after.pid == st.pid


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


def test_each_start_appends_to_the_log(fake, paths):
    for _ in range(3):
        svc.start(port=_free_port(), paths=paths, timeout=20)
        svc.stop(paths=paths, timeout=10)
    text = paths.log_file.read_text()
    assert text.count("fake server up") == 3
    assert text.count("=== ") == 3
    assert [p.name for p in paths.log_dir.iterdir()] == ["gbserver.log"]
    assert oct(paths.log_file.stat().st_mode & 0o777) == oct(0o600)


def test_log_rolls_over_at_start_only_when_large(fake, paths, monkeypatch):
    svc.start(port=_free_port(), paths=paths, timeout=20)
    svc.stop(paths=paths, timeout=10)
    size_mb = (paths.log_file.stat().st_size + 1) / (1024 * 1024)
    monkeypatch.setenv(svc.ENV_VAR_LOG_ROLLOVER_MB, str(size_mb))
    svc.start(port=_free_port(), paths=paths, timeout=20)  # still under: appended
    svc.stop(paths=paths, timeout=10)
    assert paths.log_file.read_text().count("fake server up") == 2
    svc.start(port=_free_port(), paths=paths, timeout=20)  # over: rolled first
    svc.stop(paths=paths, timeout=10)
    assert paths.log_file.read_text().count("fake server up") == 1
    rolled = paths.log_file.with_name("gbserver.log.1")
    assert rolled.read_text().count("fake server up") == 2


def test_rotation_keeps_a_bounded_number_of_backups(paths):
    paths.ensure()
    for i in range(svc.LOG_BACKUPS + 3):
        paths.log_file.write_text(f"run {i}\n")
        svc._rotate_logs(paths, max_bytes=1, backups=svc.LOG_BACKUPS)
    backups = sorted(p.name for p in paths.log_dir.iterdir())
    assert len(backups) == svc.LOG_BACKUPS
    assert (
        paths.log_dir / "gbserver.log.1"
    ).read_text() == f"run {svc.LOG_BACKUPS + 2}\n"


def test_lowering_backups_drops_the_extra_rolled_files(paths):
    paths.ensure()
    for i in range(5):
        paths.log_file.write_text(f"run {i}\n")
        svc._rotate_logs(paths, max_bytes=1, backups=5)
    paths.log_file.write_text("run 5\n")
    svc._rotate_logs(paths, max_bytes=1, backups=2)
    names = sorted(p.name for p in paths.log_dir.iterdir())
    assert names == ["gbserver.log.1", "gbserver.log.2"]
    assert (paths.log_dir / "gbserver.log.1").read_text() == "run 5\n"


def test_zero_backups_never_rolls_over(paths):
    paths.ensure()
    paths.log_file.write_text("x" * 100)
    svc._rotate_logs(paths, max_bytes=1, backups=0)
    assert [p.name for p in paths.log_dir.iterdir()] == ["gbserver.log"]


def test_log_limits_from_env(monkeypatch):
    monkeypatch.delenv(svc.ENV_VAR_LOG_ROLLOVER_MB, raising=False)
    monkeypatch.delenv(svc.ENV_VAR_LOG_BACKUPS, raising=False)
    assert svc.log_limits() == (50 * 1024 * 1024, 5)
    monkeypatch.setenv(svc.ENV_VAR_LOG_ROLLOVER_MB, "0.5")
    monkeypatch.setenv(svc.ENV_VAR_LOG_BACKUPS, "2")
    assert svc.log_limits() == (512 * 1024, 2)


@pytest.mark.parametrize(
    "name,value",
    [
        ("GB_SERVER_LOG_ROLLOVER_MB", "0"),
        ("GB_SERVER_LOG_ROLLOVER_MB", "big"),
        ("GB_SERVER_LOG_ROLLOVER_MB", "inf"),
        ("GB_SERVER_LOG_ROLLOVER_MB", "nan"),
        ("GB_SERVER_LOG_ROLLOVER_MB", "1e400"),
        ("GB_SERVER_LOG_BACKUPS", "-1"),
        ("GB_SERVER_LOG_BACKUPS", "many"),
    ],
)
def test_bad_log_limits_fail_the_start_before_launch(
    fake, paths, monkeypatch, name, value
):
    monkeypatch.setenv(name, value)
    with pytest.raises(svc.ServerError, match=name):
        svc.start(port=_free_port(), paths=paths, timeout=20)
    assert not paths.log_file.exists()


def test_log_size_warning(paths, monkeypatch):
    monkeypatch.delenv(svc.ENV_VAR_LOG_BACKUPS, raising=False)
    monkeypatch.setenv(svc.ENV_VAR_LOG_ROLLOVER_MB, "0.001")  # ~1 KiB
    assert svc.log_size_warning(paths) is None  # no log yet
    paths.ensure()
    paths.log_file.write_text("x" * 100)
    assert svc.log_size_warning(paths) is None
    paths.log_file.write_text("x" * 4096)
    warning = svc.log_size_warning(paths)
    assert "GB_SERVER_LOG_ROLLOVER_MB" in warning and "restart" in warning
    assert svc.status(paths, probe=False).to_dict()["log_bytes"] == 4096
    monkeypatch.setenv(svc.ENV_VAR_LOG_BACKUPS, "0")  # never rolls over: no nag
    assert svc.log_size_warning(paths) is None
    monkeypatch.setenv(svc.ENV_VAR_LOG_BACKUPS, "many")
    assert "GB_SERVER_LOG_BACKUPS" in svc.log_size_warning(paths)


def test_start_waits_for_the_state_not_just_the_lock(fake, paths):
    fake.mode = "slow-state"
    st = svc.start(port=_free_port(), paths=paths, timeout=20).status
    assert st.url and st.ready


def test_small_log_still_drops_extra_rolled_files(paths):
    paths.ensure()
    for i in range(1, 6):
        (paths.log_dir / f"gbserver.log.{i}").write_text(f"old {i}\n")
    paths.log_file.write_text("small\n")
    svc._rotate_logs(paths, max_bytes=10**6, backups=2)
    names = sorted(p.name for p in paths.log_dir.iterdir())
    assert names == ["gbserver.log", "gbserver.log.1", "gbserver.log.2"]
    # 0 never rolls: it leaves the rolled files alone too.
    svc._rotate_logs(paths, max_bytes=10**6, backups=0)
    assert len(list(paths.log_dir.iterdir())) == 3


def test_restart_rereads_gbserver_port(fake, paths, monkeypatch):
    first, second = svc.DEFAULT_PORT + 1, svc.DEFAULT_PORT + 2
    monkeypatch.setenv("GBSERVER_PORT", str(first))
    assert svc.start(paths=paths, timeout=20).status.url.endswith(f":{first}")
    assert ss.read_launch(paths)["port_env"] is True
    monkeypatch.setenv("GBSERVER_PORT", str(second))
    st = svc.restart(paths=paths, start_timeout=20, stop_timeout=10).status
    assert st.url.endswith(f":{second}")
    monkeypatch.delenv("GBSERVER_PORT")
    st = svc.restart(paths=paths, start_timeout=20, stop_timeout=10).status
    assert st.url.endswith(f":{second}")  # unset: re-picked, last port first


@pytest.mark.parametrize("value", ["auto", "0", "70000"])
def test_bad_gbserver_port_is_a_clear_error(monkeypatch, value):
    monkeypatch.setenv("GBSERVER_PORT", value)
    with pytest.raises(svc.ServerError, match="GBSERVER_PORT"):
        svc.default_port()


def test_ipv6_host_is_refused(fake, paths):
    with pytest.raises(svc.ServerError, match="IPv4"):
        svc.start(host="::", paths=paths, timeout=20)


def test_status_command_reports_a_bad_gbserver_port(monkeypatch, tmp_path):
    from click.testing import CliRunner

    from gbcli.commands.command_server import cli

    monkeypatch.setenv("GB_SERVER_DIR", str(tmp_path / "server"))
    monkeypatch.setenv("GBSERVER_PORT", "auto")
    result = CliRunner().invoke(cli, ["status"])
    assert result.exit_code == 1
    assert "GBSERVER_PORT='auto'" in result.output
    assert "Traceback" not in result.output


def test_stop_of_another_users_server_is_a_clear_error(paths, monkeypatch):
    monkeypatch.setattr(svc, "running_pid", lambda _paths: 4242)

    def deny(pid, sig):
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setattr(svc.os, "kill", deny)
    with pytest.raises(svc.ServerError, match="another user"):
        svc.stop(paths=paths)


def test_lock_timeout_kills_the_launched_server(fake, paths):
    fake.mode = "no-lock"
    with pytest.raises(svc.ServerError, match="did not start") as e:
        svc.start(port=_free_port(), paths=paths, timeout=2)
    pid = int(str(e.value).split("pid ")[1].split(")")[0])
    deadline = time.monotonic() + 5
    while svc._alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not svc._alive(pid)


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


def test_follow_starts_over_after_truncation(tmp_path):
    log = tmp_path / "x.log"
    log.write_text("old 1\nold 2\n")
    lines = svc.follow(log, 1, interval=0.01)
    assert next(lines) == "old 2\n"
    with open(log, "r+") as f:
        f.truncate(0)
        f.write("after\n")
    assert next(lines) == "after\n"
    lines.close()
