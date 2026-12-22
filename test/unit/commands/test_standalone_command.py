#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Tests for the gbserver standalone command."""

import os
import socket
import threading
import time
from pathlib import Path
from unittest.mock import patch

import click
import httpx
import pytest
from libgbtest.utils import AbstractIsolatedSqliteStorageTest

TEST_DATA_DIR = Path(__file__).parent.parent.parent.parent / "test-data"
STANDALONE_SPACE_DIR = TEST_DATA_DIR / "e2e" / "standalone" / "standalone-quickstart"


def _find_free_port() -> int:
    """Find a free TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TestStandaloneCommand(AbstractIsolatedSqliteStorageTest):
    """Tests for the gbserver standalone CLI command.

    Based on AbstractIsolatedSqliteStorageTest so the standalone server registers its
    space into this test's own prefixed SQLite tables in a private temp GB_HOME_DIR,
    never into shared ``gb_spaces`` left cached by an earlier test.
    """

    _gb_home_prefix = "gb_standalone_cmd_"

    def test_command_is_discoverable(self):
        """Verify the standalone command file is auto-discovered by the CLI."""
        from gbserver.cli import GraniteBuildServerCLI

        cli_group = GraniteBuildServerCLI(name="gbserver")
        commands = cli_group.list_commands(ctx=None)
        assert (
            "standalone" in commands
        ), f"'standalone' not found in discovered commands: {commands}"

    def test_standalone_starts_and_serves_api(self):
        """Start the standalone server in a background thread and verify the REST API responds."""
        # Environment vars MUST be set before importing _run_standalone
        # because root_api imports trigger storage initialization at module level.
        env = {
            "GBSERVER_METADATA_STORAGE": "sqlite",
            "GBSERVER_DEFAULT_BUILDRUNNER_TYPE": "thread",
            "GBSERVER_AUTH_MODE": "apikey",
            "GBSERVER_API_KEY": "",
        }

        port = _find_free_port()
        started_event = threading.Event()

        def on_started():
            started_event.set()

        with patch.dict(os.environ, env):
            from gbserver.commands.command_standalone import _run_standalone

            server_holder: dict = {}

            thread = threading.Thread(
                target=_run_standalone,
                kwargs={
                    "port": port,
                    "space_dir": str(STANDALONE_SPACE_DIR),
                    "on_started": on_started,
                    "on_server_created": lambda s: server_holder.__setitem__(
                        "server", s
                    ),
                },
                daemon=True,
                name="test-standalone-server",
            )
            thread.start()

            try:
                # Wait for server startup (up to 30 seconds)
                assert started_event.wait(
                    timeout=30
                ), "Standalone server did not start within 30 seconds"

                # Retry until uvicorn is fully accepting connections.
                last_err = None
                for _ in range(20):
                    try:
                        response = httpx.get(
                            f"http://127.0.0.1:{port}/api/v1", timeout=2
                        )
                        assert (
                            response.status_code == 200
                        ), f"Expected 200, got {response.status_code}: {response.text}"
                        data = response.json()
                        assert (
                            "message" in data
                        ), f"Response missing 'message' key: {data}"
                        last_err = None
                        break
                    except httpx.ConnectError as e:
                        last_err = e
                        time.sleep(0.25)
                if last_err is not None:
                    pytest.fail(
                        f"Could not connect to standalone server on port {port}: {last_err}"
                    )
            finally:
                # Stop the server so its BuildWatcher thread is stopped rather than
                # left polling global storage for the rest of the test session
                # (the daemon flag prevents a hang, but a live watcher could still
                # pick up builds submitted by later tests on this worker).
                server = server_holder.get("server")
                if server is not None:
                    server.should_exit = True
                thread.join(timeout=15)
                # Fail loudly if it didn't stop: teardown_method then resets the
                # singleton and restores GB_HOME_DIR, so a still-running BuildWatcher
                # would rebuild unprefixed storage in the real ~/.granite.build.
                assert (
                    not thread.is_alive()
                ), "standalone server thread did not stop within 15s"


class TestStandaloneServiceDir:
    """``--service-dir``: the server holds the `gb server` lock while it serves."""

    def _invoke(self, tmp_path, serve):
        # main(), not CliRunner: under pytest's capture CliRunner's streams can be
        # closed before it reads them.
        from gbserver.commands import command_standalone

        with patch.object(command_standalone, "_serve", serve):
            return command_standalone.cli.main(
                [
                    "--port",
                    "1234",
                    "--space-dir",
                    str(STANDALONE_SPACE_DIR),
                    "--service-dir",
                    str(tmp_path / "server"),
                ],
                prog_name="standalone",
                standalone_mode=False,
            )

    def test_holds_lock_while_serving_and_records_stop(self, tmp_path):
        from gbcommon.utils import server_service as ss

        paths = ss.ServicePaths.resolve(tmp_path / "server")
        seen = {}

        def serve(port, host, space_dir):
            seen["pid"] = ss.running_pid(paths)
            seen["state"] = ss.read_state(paths)

        self._invoke(tmp_path, serve)
        assert seen["pid"] == os.getpid()
        state = seen["state"]
        assert state["port"] == 1234 and state["url"] == "http://127.0.0.1:1234"
        assert state["space_dir"] == str(STANDALONE_SPACE_DIR)
        assert "stopped_at" not in state
        # Exiting releases the lock and stamps the stop.
        assert ss.running_pid(paths) is None
        assert ss.read_state(paths)["stopped_at"]

    def test_sigterm_handler_covers_startup_and_is_restored(self, tmp_path):
        import signal

        from gbcommon.utils import server_service as ss
        from gbserver.commands.command_standalone import _exit_on_signal

        before = signal.getsignal(signal.SIGTERM)
        real_acquire = ss.acquire_server_lock
        seen = {}

        def acquire(paths):
            seen["handler"] = signal.getsignal(signal.SIGTERM)
            return real_acquire(paths)

        with patch.object(ss, "acquire_server_lock", acquire):
            self._invoke(tmp_path, lambda *a: None)
        assert seen["handler"] is _exit_on_signal
        assert signal.getsignal(signal.SIGTERM) is before

    def test_refuses_when_another_server_holds_the_lock(self, tmp_path):
        from gbcommon.utils import server_service as ss

        paths = ss.ServicePaths.resolve(tmp_path / "server")

        def serve(*_):
            pytest.fail("must not serve while another server holds the lock")

        with patch.object(ss, "acquire_server_lock", side_effect=ss.AlreadyRunning(42)):
            with pytest.raises(click.ClickException, match="already running.*42"):
                self._invoke(tmp_path, serve)
        assert ss.read_state(paths) is None


def test_sigterm_exits_through_cleanup():
    """uvicorn re-raises SIGTERM after shutdown; it must unwind, not kill."""
    from gbserver.commands.command_standalone import _exit_on_signal

    with pytest.raises(SystemExit) as e:
        _exit_on_signal(15, None)
    assert e.value.code == 143


def test_serve_exports_the_served_port(monkeypatch):
    """web_ui_url and friends read GBSERVER_PORT; it must be the served port."""
    from gbserver.commands import command_standalone

    monkeypatch.setenv("GBSERVER_PORT", "8080")  # restored after the test
    seen = {}
    monkeypatch.setattr(
        command_standalone,
        "_run_standalone",
        lambda **kw: seen.update(port=os.environ["GBSERVER_PORT"]),
    )
    command_standalone._serve(18093, "127.0.0.1", "/nowhere")
    assert seen["port"] == "18093"
