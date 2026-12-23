#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Standalone mode: REST API + BuildWatcher in one process."""

import os
import shutil
import signal
import socket
import subprocess
import threading
import time
from typing import Callable, Optional
from urllib.parse import urlparse

import click
import uvicorn

from gbserver.commands.command_rest_server import _configure_analytics_env
from gbserver.commands.utils import check_and_init_for_standalone
from gbserver.types.constants import (
    CONFIGURATIONS_STANDALONE_SPACE_SUBPATH,
    ENV_VAR_CONFIGURATIONS_DIR,
    find_configurations_root,
)
from gbserver.types.context import CliEnvironment, pass_environment
from gbserver.utils.logger import get_logger

logger = get_logger(__name__)


def _default_space_dir() -> str:
    """Resolve the default standalone space directory from the packaged
    configurations tree, raising a clear error if it cannot be found."""
    configurations_root = find_configurations_root()
    if configurations_root is None:
        raise click.UsageError(
            "Could not locate the packaged 'configurations/' directory. Pass "
            "--space-dir explicitly (a directory containing a space.yaml), or "
            f"set {ENV_VAR_CONFIGURATIONS_DIR} to a configurations/ tree."
        )
    return str(configurations_root / CONFIGURATIONS_STANDALONE_SPACE_SUBPATH)


def _start_nats_server(
    space_dir: str,
    port: int = 4222,
    nats_url: str = "nats://localhost:4222",
) -> "subprocess.Popen | None":
    """Start an embedded nats-server with JetStream enabled.

    Returns the subprocess handle, or None if nats-server is not found.
    """
    binary = shutil.which("nats-server")
    if binary is None:
        logger.warning(
            "nats-server not found on PATH; NATS messaging disabled. "
            "Install from https://nats.io/download/"
        )
        return None

    # Parse port from nats_url if provided
    parsed = urlparse(nats_url)
    if parsed.port:
        port = parsed.port

    data_dir = os.path.join(space_dir, ".gbserver", "nats-data")
    os.makedirs(data_dir, exist_ok=True)

    cmd = [binary, "-js", "-sd", data_dir, "-p", str(port), "-a", "127.0.0.1"]
    logger.info("Starting embedded nats-server: %s", " ".join(cmd))
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    if not _wait_for_nats(nats_url, timeout=10):
        logger.error("nats-server failed to start within 10 seconds")
        proc.terminate()
        proc.wait(timeout=5)
        return None

    logger.info("Embedded nats-server ready on port %d (pid=%d)", port, proc.pid)
    return proc


def _wait_for_nats(nats_url: str, timeout: int = 10) -> bool:
    """Wait for nats-server to accept connections."""
    parsed = urlparse(nats_url)
    host = parsed.hostname or "localhost"
    port = parsed.port or 4222

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1):
                return True
        except OSError:
            time.sleep(0.2)
    return False


def _stop_nats_server(proc: "subprocess.Popen | None") -> None:
    """Stop the embedded nats-server subprocess."""
    if proc is None:
        return
    if proc.poll() is None:
        logger.info("Stopping embedded nats-server (pid=%d)", proc.pid)
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
    logger.info("Embedded nats-server stopped")


def _exit_on_signal(signum: int, _frame) -> None:
    raise SystemExit(128 + signum)


def _run_standalone(
    port: int,
    space_dir: str,
    host: str = "127.0.0.1",
    on_started: Optional[Callable[[], None]] = None,
    on_server_created: Optional[Callable[["uvicorn.Server"], None]] = None,
) -> None:
    """Core standalone logic — usable from tests via *on_started* callback.

    1. Apply standalone-friendly env var defaults.
    2. Register the "standalone" space in SQLite storage.
    3. Start a BuildWatcher in a background daemon thread.
    4. Start the REST API via uvicorn (single worker, in-process).

    Args:
        port: TCP port for the REST API.
        space_dir: Path to the space directory (contains space.yaml, environments/, steps/).
        host: Bind address for the REST API (default: 127.0.0.1).
        on_started: Optional callback fired once the uvicorn server has finished startup.
        on_server_created: Optional callback fired with the ``uvicorn.Server`` as
            soon as it is constructed (before ``server.run()``).  Tests that run
            this function in a background thread use it to capture the server and
            later set ``server.should_exit = True`` for a graceful shutdown, which
            lets the ``finally`` below stop the BuildWatcher instead of leaking it.
    """
    # 1. Force standalone mode; not optional when running the standalone command.
    os.environ["GBSERVER_MODE"] = "standalone"
    os.environ.setdefault("GBSERVER_DEPLOYMENT_NAME", "STANDALONE")

    logger.info(
        "Starting gbserver standalone on %s:%d with space-dir %s", host, port, space_dir
    )

    # Apply standalone env defaults, reload constants, migrate any legacy db,
    # install the SQLite storage factory + standalone space access manager, and
    # register the standalone space (+ legacy aliases). Extracted to
    # commands.utils so it can be reused and unit-tested.
    check_and_init_for_standalone(space_dir)

    # 2.5. Start embedded nats-server if configured.
    from gbserver.types.constants import GBSERVER_NATS_EMBEDDED, GBSERVER_NATS_URL

    nats_proc = None
    if GBSERVER_NATS_EMBEDDED:
        nats_proc = _start_nats_server(space_dir, nats_url=GBSERVER_NATS_URL)

    # 3. Start a BuildWatcher in a background daemon thread.
    #    check_and_init_for_standalone() set GBSERVER_DEFAULT_BUILDRUNNER_TYPE to
    #    "thread", and BuildWatcherConfig reads it at instantiation, so the watcher
    #    uses the thread runner here (no k8s) without any explicit override.
    from gbserver.buildwatcher.buildwatcher import BuildWatcher

    build_watcher = BuildWatcher(
        config_path=None,
        watch_for_config_changes=False,
        gh_token="",
    )

    watcher_thread = threading.Thread(
        target=build_watcher.start_and_wait,
        name="standalone-build-watcher",
        daemon=True,
    )
    watcher_thread.start()
    logger.info("BuildWatcher started in background thread")

    # Start the lineage-indexer (fills gb_lineage_index from gb_targets). A failure
    # here is logged, never fatal: lineage must not keep the API from starting.
    lineage_indexer = None
    try:
        from gbserver.lineage.indexer import create_indexer, resolve_indexer_source

        lineage_indexer = create_indexer(resolve_indexer_source())
        if lineage_indexer is not None:
            lineage_indexer.start()
            logger.info("lineage-indexer started in background thread")
    except Exception:
        logger.exception("Failed to start the lineage-indexer; lineage is not indexed")

    # 4. Default the analytics service's env vars (if gb_ui_backend is installed).
    _configure_analytics_env(host=host, port=port)

    # 5. Start the REST API via uvicorn.
    #    Force the "asyncio" event loop (not uvloop) to avoid subprocess-in-thread
    #    issues on macOS: uvloop's SIGCHLD handling doesn't work in non-main threads,
    #    causing BuildRunner's process.communicate() to hang indefinitely.
    config = uvicorn.Config(
        "gbserver.api.root_api:root_api",
        port=port,
        host=host,
        workers=1,
        log_config=None,
        loop="asyncio",
    )
    server = uvicorn.Server(config)

    if on_server_created:
        on_server_created(server)

    if on_started:
        original_startup = server.startup

        async def _startup_with_callback(*args, **kwargs):
            await original_startup(*args, **kwargs)
            on_started()

        server.startup = _startup_with_callback  # type: ignore[assignment]

    # uvicorn re-raises SIGTERM after its graceful shutdown; under the default
    # handler that kills the process before the cleanup below.
    if threading.current_thread() is threading.main_thread():
        signal.signal(signal.SIGTERM, _exit_on_signal)

    try:
        logger.info("Starting REST server")
        server.run()
    finally:
        build_watcher.stop()
        if lineage_indexer is not None:
            lineage_indexer.stop()
        _stop_nats_server(nats_proc)
        logger.warning("Standalone server stopped!")


@click.command()
@click.option(
    "--port",
    default=8080,
    type=int,
    help="Port for the REST API server.",
)
@click.option(
    "--host",
    default="127.0.0.1",
    help="Bind address (use 0.0.0.0 for all interfaces).",
)
@click.option(
    "--space-dir",
    default=None,
    type=click.Path(exists=True, file_okay=False, dir_okay=True),
    help="Path to the space directory (a directory containing a space.yaml).  "
    "Defaults to the packaged standalone space (configurations/spaces/local), "
    "discovered relative to the install or the current repo checkout.  Set "
    "GBSERVER_CONFIGURATIONS_DIR to point discovery at a different "
    "configurations/ tree.",
)
@click.option(
    "--service-dir",
    default=None,
    type=click.Path(file_okay=False, dir_okay=True),
    help="Run as the `gb server` service tracked in this directory (pid lock and "
    "state); fails if another server holds it. Set by `gb server start`.",
)
@pass_environment
def cli(
    ctx: CliEnvironment,
    port: int,
    host: str,
    space_dir: Optional[str],
    service_dir: Optional[str],
):
    """Run gbserver standalone -- REST API + BuildWatcher in one process."""
    space_dir_option = space_dir
    if space_dir is None:
        space_dir = _default_space_dir()
    logger.info("Using space directory: %s", space_dir)

    if service_dir is None:
        _serve(port, host, space_dir)
        return

    # Lazy: needs fcntl (POSIX only).
    from gbcommon.utils import server_service

    paths = server_service.ServicePaths.resolve(service_dir)
    # From the start, so a stop during startup still records stopped_at.
    on_main = threading.current_thread() is threading.main_thread()
    previous = signal.signal(signal.SIGTERM, _exit_on_signal) if on_main else None
    try:
        lock = server_service.acquire_server_lock(paths)
    except server_service.AlreadyRunning as e:
        if on_main:
            signal.signal(signal.SIGTERM, previous)
        raise click.ClickException(str(e))
    try:
        server_service.record_started(
            paths,
            port=port,
            host=host,
            url=f"http://{_browse_host(host)}:{port}",
            space_dir=space_dir,
            # As asked (None: packaged default), for restart.
            space_dir_option=space_dir_option,
            cwd=os.getcwd(),
            version=_version(),
        )
        _serve(port, host, space_dir)
    finally:
        server_service.mark_stopped(paths, os.getpid())
        lock.release()
        if on_main:
            signal.signal(signal.SIGTERM, previous)


def _browse_host(host: str) -> str:
    return "127.0.0.1" if host == "0.0.0.0" else host


def _version() -> Optional[str]:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("granite.build")
    except PackageNotFoundError:
        return None


def _serve(port: int, host: str, space_dir: str) -> None:
    # web_ui_url reads GBSERVER_PORT: make it the port actually served.
    os.environ["GBSERVER_PORT"] = str(port)

    def _log_ready():
        # Bold just the URL, matching Uvicorn's own "Uvicorn running on <bold-url>"
        # startup banner so this line carries the same visual weight.
        url = f"http://{_browse_host(host)}:{port}"
        logger.info("Frontend + API available at \x1b[1m%s\x1b[0m", url)

    _run_standalone(port=port, host=host, space_dir=space_dir, on_started=_log_ready)
