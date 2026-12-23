#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the ``gb server`` on-disk contract (pid lock + state file)."""

import os
import subprocess
import sys
import textwrap

import pytest

from gbcommon.utils import server_service as ss


@pytest.fixture
def paths(tmp_path):
    return ss.ServicePaths.resolve(tmp_path / "server")


def test_server_dir_defaults_under_home_and_env_overrides(monkeypatch, tmp_path):
    monkeypatch.delenv(ss.ENV_VAR_GB_SERVER_DIR, raising=False)
    monkeypatch.setenv("GB_HOME_DIR", str(tmp_path / "home"))
    assert ss.get_server_dir() == tmp_path / "home" / "server"
    monkeypatch.setenv(ss.ENV_VAR_GB_SERVER_DIR, str(tmp_path / "elsewhere"))
    assert ss.get_server_dir() == tmp_path / "elsewhere"


def test_no_pid_file_means_not_running(paths):
    assert ss.running_pid(paths) is None


def test_lock_held_reports_pid_and_release_frees_it(paths):
    lock = ss.acquire_server_lock(paths)
    try:
        assert ss.running_pid(paths) == os.getpid()
        assert oct(paths.root.stat().st_mode & 0o777) == oct(0o700)
    finally:
        lock.release()
    assert ss.running_pid(paths) is None
    # Truncated, not unlinked: the next server locks the same inode.
    assert paths.pid_file.exists()
    assert paths.pid_file.read_text() == ""


def test_stale_pid_without_lock_is_not_running(paths):
    paths.ensure()
    paths.pid_file.write_text(f"{os.getpid()}\n")
    assert ss.running_pid(paths) is None


def test_second_holder_is_refused(paths):
    # flock is per open file description, so a second process is the real test.
    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            textwrap.dedent(f"""
                import sys, time
                from gbcommon.utils import server_service as ss
                ss.acquire_server_lock(ss.ServicePaths.resolve({str(paths.root)!r}))
                print("locked", flush=True)
                time.sleep(60)
                """),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout.readline().strip() == "locked"
        assert ss.running_pid(paths) == holder.pid
        with pytest.raises(ss.AlreadyRunning) as e:
            ss.acquire_server_lock(paths, wait=0.2)
        assert e.value.pid == holder.pid
    finally:
        holder.kill()
        holder.wait()
    # The kernel dropped the dead holder's lock.
    assert ss.running_pid(paths) is None
    ss.acquire_server_lock(paths, wait=0).release()


def test_state_round_trip_and_mark_stopped(paths):
    ss.record_started(paths, port=1234)
    state = ss.read_state(paths)
    assert state["pid"] == os.getpid() and state["port"] == 1234
    assert "stopped_at" not in state
    assert oct(paths.state_file.stat().st_mode & 0o777) == oct(0o600)

    # Another pid's stop doesn't touch this server's state.
    ss.mark_stopped(paths, os.getpid() + 1)
    assert "stopped_at" not in ss.read_state(paths)

    ss.mark_stopped(paths, os.getpid(), killed=True)
    state = ss.read_state(paths)
    assert state["stopped_at"] and state["killed"] is True


def test_unreadable_state_reads_as_none(paths):
    paths.ensure()
    paths.state_file.write_text("{not json")
    assert ss.read_state(paths) is None


def test_tracked_server_url_only_while_the_lock_is_held(paths):
    assert ss.tracked_server_url(paths) is None
    lock = ss.acquire_server_lock(paths)
    try:
        # --host only binds: clients here use 127.0.0.1 and the port.
        ss.record_started(paths, port=8093, url="http://myhost.lan:8093")
        assert ss.tracked_server_url(paths) == "http://127.0.0.1:8093"
        # A state left by another pid isn't this server's.
        ss.write_state(paths, {"pid": os.getpid() + 1, "port": 1})
        assert ss.tracked_server_url(paths) is None
    finally:
        lock.release()
    ss.record_started(paths, port=8093)
    assert ss.tracked_server_url(paths) is None


def test_launch_round_trip(paths):
    assert ss.read_launch(paths) is None
    ss.write_launch(paths, {"port": 8081, "port_auto": True})
    assert ss.read_launch(paths) == {"port": 8081, "port_auto": True}
    assert oct(paths.launch_file.stat().st_mode & 0o777) == oct(0o600)
