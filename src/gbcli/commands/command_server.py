# SPDX-License-Identifier: Apache-2.0

"""`gb server`: manage a background standalone gbserver (see service_server)."""

import json
import os
import sys
from typing import Optional

import click


def _service():
    # Lazy: it needs fcntl, so without it only `gb server` fails, not `gb --help`.
    try:
        from gbcli.services import service_server
    except ImportError as e:
        click.echo(f"❌ Error: `gb server` isn't supported here: {e}", err=True)
        sys.exit(1)
    return service_server


def _fail(message: str, log_tail: str = "") -> None:
    click.echo(f"❌ Error: {message}", err=True)
    if log_tail:
        click.echo("--- last lines of the server log ---", err=True)
        click.echo(log_tail.rstrip("\n"), err=True)
    sys.exit(1)


def _context_line(url: Optional[str]) -> None:
    """Say whether the `local` context reaches this server."""
    if not url:
        return
    env_port = os.environ.get("GBSERVER_PORT")
    if env_port and not url.endswith(f":{env_port}"):
        click.echo(
            f"   Note: GBSERVER_PORT={env_port} points the `local` context at port "
            f"{env_port}, not this server; unset it to use this one."
        )
    else:
        click.echo("   Context: `local` uses this server")


def _report_started(result, wait: bool) -> None:
    st = result.status
    if result.already_running:
        click.echo(f"gbserver is already running (pid {st.pid}) at {st.url}")
    elif st.ready:
        click.echo(f"✅ gbserver started (pid {st.pid}) at {st.url}")
    elif wait:
        click.echo(
            f"⚠️  gbserver (pid {st.pid}) is running but not answering at {st.url} "
            "yet; check `gb server status` or `gb server logs`."
        )
    else:
        click.echo(f"gbserver starting (pid {st.pid}) at {st.url}")
    click.echo(f"   Logs: {st.paths.log_file}")
    _context_line(st.url)


def _start_options(f):
    f = click.option(
        "--timeout",
        default=60.0,
        show_default=True,
        type=float,
        help="Seconds to wait for the server to become ready.",
    )(f)
    f = click.option(
        "--wait/--no-wait",
        default=True,
        show_default=True,
        help="Wait until the server answers HTTP.",
    )(f)
    return f


@click.group("server")
def cli():
    """Run a local standalone gbserver in the background.

    A gbserver standalone owned by you, tracked in GB_SERVER_DIR (default:
    ~/.granite.build/server) with its logs under logs/. One per directory; it
    runs until `gb server stop` or a reboot.
    """


@cli.command("start")
@click.option(
    "--port",
    type=int,
    default=None,
    help="Port for the REST API and dashboard; refused if busy. Default: "
    "$GBSERVER_PORT, else the last start's if free, else one the OS picks (the "
    "`local` context finds it either way).",
)
@click.option(
    "--host",
    default="127.0.0.1",
    show_default=True,
    help="Bind address: 127.0.0.1 for this machine only, 0.0.0.0 for other "
    "machines too. Local clients always use 127.0.0.1.",
)
@click.option(
    "--space-dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True),
    default=None,
    help="Space directory to serve (default: the packaged standalone space).",
)
@_start_options
def start(port, host, space_dir, wait, timeout):
    """Start the server unless it is already running.

    It runs in this directory and environment (GBSERVER_*, HF_TOKEN, ...), like
    `gbserver standalone` run here. The log is appended; a start rolls it to
    gbserver.log.1 once over GB_SERVER_LOG_ROLLOVER_MB (default 50), keeping
    GB_SERVER_LOG_BACKUPS files (default 5; 0 never rolls).
    """
    svc = _service()
    try:
        result = svc.start(
            port=port, host=host, space_dir=space_dir, wait=wait, timeout=timeout
        )
    except svc.ServerError as e:
        _fail(str(e), e.log_tail)
    _report_started(result, wait)


@cli.command("stop")
@click.option(
    "--timeout",
    default=30.0,
    show_default=True,
    type=float,
    help="Seconds to wait after SIGTERM before SIGKILL.",
)
def stop(timeout):
    """Stop the server (SIGTERM, then SIGKILL after --timeout)."""
    svc = _service()
    try:
        result = svc.stop(timeout=timeout)
        unmanaged = None if result.was_running else svc.status().unmanaged_url
    except svc.ServerError as e:
        _fail(str(e))
    if not result.was_running:
        click.echo("gbserver is not running.")
        if unmanaged:
            click.echo(
                f"   A gbserver not tracked here (started by hand, or another user's) "
                f"answers at {unmanaged}."
            )
    elif result.killed:
        click.echo(
            f"⚠️  gbserver (pid {result.pid}) didn't stop within {timeout:g}s of "
            "SIGTERM; killed it."
        )
    else:
        click.echo(f"✅ gbserver (pid {result.pid}) stopped.")


@cli.command("restart")
@click.option("--port", type=int, default=None, help="Override the last start's port.")
@click.option("--host", default=None, help="Override the last start's bind address.")
@click.option(
    "--space-dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True),
    default=None,
    help="Override the last start's space directory.",
)
@click.option(
    "--stop-timeout",
    default=30.0,
    show_default=True,
    type=float,
    help="Seconds to wait after SIGTERM before SIGKILL.",
)
@_start_options
def restart(port, host, space_dir, stop_timeout, wait, timeout):
    """Stop the server if running, then start it as it was last started.

    Reuses the last start's host, space directory and working directory, with
    this shell's environment. An asked-for port is required again; a picked one
    is retried, then re-picked. Starts it if it never ran.
    """
    svc = _service()
    try:
        result = svc.restart(
            port=port,
            host=host,
            space_dir=space_dir,
            wait=wait,
            start_timeout=timeout,
            stop_timeout=stop_timeout,
        )
    except svc.ServerError as e:
        _fail(str(e), e.log_tail)
    _report_started(result, wait)


@cli.command("status")
@click.option(
    "--format",
    "fmt",
    default="simple",
    type=click.Choice(["simple", "json"]),
    help="Output format.",
)
def status(fmt):
    """Show whether the server is running.

    Exits 0 if running, 1 if it died without being stopped, 3 if stopped.
    """
    svc = _service()
    try:
        st = svc.status()
    except svc.ServerError as e:
        _fail(str(e))
    if fmt == "json":
        click.echo(json.dumps(st.to_dict(), indent=2))
        sys.exit(st.exit_code)
    info = st.info
    if st.state == "running":
        ready = "ready" if st.ready else "not answering yet"
        click.echo(f"● gbserver is running (pid {st.pid})")
        click.echo(f"   URL:     {st.url or '?'} ({ready})")
        click.echo(f"   Since:   {svc.format_since(info.get('started_at'))}")
    elif st.state == "dead":
        click.echo(f"× gbserver died without being stopped (was pid {info.get('pid')})")
        click.echo(f"   Started: {svc.format_since(info.get('started_at'))}")
    else:
        click.echo("○ gbserver is not running")
        if info.get("stopped_at"):
            click.echo(f"   Stopped: {svc.format_since(info.get('stopped_at'))}")
    if info.get("space_dir"):
        click.echo(f"   Space:   {info['space_dir']}")
    if info.get("version"):
        click.echo(f"   Version: {info['version']}")
    click.echo(f"   Dir:     {st.paths.root}")
    click.echo(f"   Log:     {st.paths.log_file}")
    warning = svc.log_size_warning(st.paths)
    if warning:
        click.echo(f"   ⚠️  Log: {warning}")
    if st.state == "running":
        _context_line(st.url)
    if st.state == "dead":
        log_tail = svc.tail(st.paths.log_file, 10)
        if log_tail:
            click.echo("--- last lines of the server log ---")
            click.echo(log_tail.rstrip("\n"))
    if st.unmanaged_url:
        click.echo(
            "   Note: a gbserver not tracked here (started by hand, or another "
            f"user's) answers at {st.unmanaged_url}."
        )
    sys.exit(st.exit_code)


@cli.command("logs")
@click.option(
    "--lines", "-n", default=50, show_default=True, help="Lines to show from the end."
)
@click.option(
    "--follow",
    "-f",
    is_flag=True,
    help="Keep printing lines as they're written, across restarts.",
)
def logs(lines, follow):
    """Show the end of the server log (all runs, appended)."""
    svc = _service()
    log_file = svc.ServicePaths.resolve().log_file
    if not follow:
        if not os.path.exists(log_file):
            _fail(f"no server log at {log_file}; has `gb server start` run?")
        click.echo(svc.tail(log_file, lines), nl=False)
        return
    try:
        for line in svc.follow(log_file, lines):
            click.echo(line, nl=False)
    except KeyboardInterrupt:
        pass
