# SPDX-License-Identifier: Apache-2.0

"""gbmcp's gbserver_* tools drive the same tracked server as `gb server`."""

import json

import pytest
from libgbtest.fake_gbserver import (
    GB_SERVER_XDIST_GROUP,
    FakeReadyServer,
    install_fake,
    kill_tracked,
    occupy,
)

from gbcli.services import service_server as svc
from gbcli.utils import context as ctxmod
from gbcommon.utils import server_service as ss

lifecycle = pytest.importorskip("gbmcp.tools.gbserver.lifecycle")


pytestmark = GB_SERVER_XDIST_GROUP


@pytest.fixture
def paths(tmp_path, monkeypatch):
    monkeypatch.setenv("GB_SERVER_DIR", str(tmp_path / "server"))
    return ss.ServicePaths.resolve()


@pytest.fixture
def fake(tmp_path, monkeypatch, paths):
    fake = install_fake(monkeypatch, tmp_path, svc)
    # `local`'s fallback port follows the fake's free base, not a real 8080.
    monkeypatch.setattr(ctxmod, "DEFAULT_LOCAL_PORT", svc.DEFAULT_PORT)
    yield fake
    kill_tracked(paths)


def _call(tool):
    return json.loads(tool())


def test_start_status_stop_share_the_tracked_server(fake, paths):
    assert _call(lifecycle.gbserver_status)["ready"] is False

    started = _call(lifecycle.gbserver_start)
    assert started["started"] and started["ready"]
    assert started["url"].startswith("http://127.0.0.1:")
    # The same server `gb server status` sees.
    assert svc.status(paths).pid == started["pid"]

    st = _call(lifecycle.gbserver_status)
    assert st["ready"] and st["tracked"] and st["pid"] == started["pid"]
    assert st["url"] == started["url"]

    again = _call(lifecycle.gbserver_start)
    assert again["already_running"] and again["tracked"]

    stopped = _call(lifecycle.gbserver_stop)
    assert stopped["stopped"] and stopped["pid"] == started["pid"]
    assert svc.status(paths).state == "stopped"
    assert _call(lifecycle.gbserver_stop)["was_running"] is False


def test_tools_find_a_server_gb_server_started(fake, paths):
    started = svc.start(paths=paths, timeout=20).status  # as `gb server start`
    st = _call(lifecycle.gbserver_status)
    assert st["url"] == started.url and st["tracked"] and st["ready"]


def test_unpinned_start_ignores_an_untracked_server(fake, paths):
    # On the fallback port: may be another user's, so start our own instead.
    other = FakeReadyServer(svc.DEFAULT_PORT)
    try:
        st = _call(lifecycle.gbserver_status)
        assert st["ready"] and not st["tracked"] and "isn't tracked" in st["note"]
        assert "gbserver_start starts your own" in st["note"]
        assert _call(lifecycle.gbserver_stop)["was_running"] is False
        start = _call(lifecycle.gbserver_start)
        assert start["started"] and start["url"] != st["url"]
        assert _call(lifecycle.gbserver_status)["tracked"]
    finally:
        other.close()


def test_pinned_start_uses_the_server_on_its_port(fake, paths, monkeypatch):
    other = FakeReadyServer(svc.DEFAULT_PORT)
    monkeypatch.setenv("GBSERVER_PORT", str(svc.DEFAULT_PORT))
    try:
        start = _call(lifecycle.gbserver_start)
        assert start["already_running"] and not start["tracked"]
        stop = _call(lifecycle.gbserver_stop)
        assert stop["stopped"] is False and "isn't tracked" in stop["error"]
    finally:
        other.close()


def test_pinned_port_ignores_a_tracked_server_elsewhere(fake, paths, monkeypatch):
    started = _call(lifecycle.gbserver_start)
    pinned = svc.DEFAULT_PORT + 2
    monkeypatch.setenv("GBSERVER_PORT", str(pinned))
    st = _call(lifecycle.gbserver_status)
    assert st["url"] == f"http://127.0.0.1:{pinned}" and not st["ready"]
    assert "pins this MCP server" in st["note"]
    assert "pins this MCP server" in _call(lifecycle.gbserver_start)["error"]
    stop = _call(lifecycle.gbserver_stop)
    assert stop["was_running"] is False and "left running" in stop["note"]
    assert svc.status(paths).pid == started["pid"]


def test_startup_failure_returns_the_log_tail(fake, paths):
    fake.mode = "fail"
    result = _call(lifecycle.gbserver_start)
    assert result["started"] is False and "exit code 1" in result["error"]
    assert "boom: startup failed" in result["log_tail"]


def test_slow_state_write_is_not_a_false_pin_error(fake, paths, monkeypatch):
    fake.mode = "slow-state"
    monkeypatch.setenv("GBSERVER_PORT", str(svc.DEFAULT_PORT))
    result = _call(lifecycle.gbserver_start)
    assert result["ready"] and "error" not in result


@pytest.mark.parametrize("tool", ["gbserver_status", "gbserver_start", "gbserver_stop"])
def test_bad_gbserver_port_returns_error_json(fake, monkeypatch, tool):
    monkeypatch.setenv("GBSERVER_PORT", "auto")
    result = _call(getattr(lifecycle, tool))
    assert "GBSERVER_PORT='auto'" in result["error"]


def test_unwritable_server_dir_returns_error_json(fake, tmp_path, monkeypatch):
    locked = tmp_path / "ro"
    locked.mkdir(mode=0o500)
    monkeypatch.setenv("GB_SERVER_DIR", str(locked / "server"))
    try:
        result = _call(lifecycle.gbserver_start)
    finally:
        locked.chmod(0o700)
    assert result["ready"] is False and "error" in result


def test_tracked_match_is_by_port():
    from types import SimpleNamespace

    st = SimpleNamespace(state="running", url="http://localhost:9000")
    assert lifecycle._tracked_here(st, "http://127.0.0.1:9000")
    assert not lifecycle._tracked_here(st, "http://127.0.0.1:9001")
    assert not lifecycle._tracked_here(
        SimpleNamespace(state="stopped", url=st.url), "http://127.0.0.1:9000"
    )
