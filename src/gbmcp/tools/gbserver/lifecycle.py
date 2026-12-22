# SPDX-License-Identifier: Apache-2.0

"""MCP tools for the local gbserver the build tools call.

They drive the same tracked server as ``gb server``, at the ``local`` context's
URL: ``$GBSERVER_PORT`` (Agent Chat sets its own), else the tracked server, else 8080.
"""

import functools
import json
import os
from typing import Any, Callable, Dict, Optional
from urllib.parse import urlparse

from fastmcp.tools import tool

from gbcli.utils.context import local_server_url

START_TIMEOUT_S = 60.0
LOG_TAIL_LINES = 40


def _svc():
    from gbcli.services import service_server

    return service_server


def _port(url: Optional[str]) -> Optional[int]:
    return urlparse(url).port if url else None


def _tracked_here(st, url: str) -> bool:
    # By port: `local` always says 127.0.0.1, a tracked server may record its host.
    return st.state == "running" and _port(st.url) == _port(url)


def _json_errors(fn: Callable[[], str]) -> Callable[[], str]:
    """Return a bad setting or OS failure as error JSON, not a raw tool error."""

    @functools.wraps(fn)
    def wrapper() -> str:
        try:
            return fn()
        except (_svc().ServerError, OSError) as e:
            return _dump({"ready": False, "error": str(e)})

    return wrapper


def _pinned() -> bool:
    return bool(os.environ.get("GBSERVER_PORT"))


def _dump(result: Dict[str, Any]) -> str:
    return json.dumps(result, indent=2)


def _untracked_note(url: str) -> str:
    return (
        f"The gbserver at {url} isn't tracked by `gb server` (started by hand, or "
        "by an older gbmcp), so gbserver_stop can't stop it; stop it where it was "
        "started."
    )


@tool(description="Check whether the local gbserver backend is running and reachable.")
@_json_errors
def gbserver_status() -> str:
    """Report the target server's url, readiness and tracking as JSON."""
    svc = _svc()
    svc.default_port()  # a bad GBSERVER_PORT fails here, clearly
    url = local_server_url()
    st = svc.status()
    tracked = _tracked_here(st, url)
    ready = st.ready if tracked else svc.is_ready(url)
    result: Dict[str, Any] = {
        "url": url,
        "port": _port(url),
        "ready": ready,
        "tracked": tracked,
        "pid": st.pid if tracked else None,
        "log_file": str(st.paths.log_file),
    }
    if st.state == "running" and not tracked:
        result["note"] = (
            f"A tracked gbserver runs at {st.url}, but GBSERVER_PORT pins this MCP "
            f"server to {url}; relaunch the MCP server without GBSERVER_PORT to use it."
        )
    elif ready and not tracked:
        result["note"] = _untracked_note(url)
    elif not ready and st.state == "dead":
        result["note"] = "The last tracked gbserver died without being stopped."
        result["log_tail"] = svc.tail(st.paths.log_file, LOG_TAIL_LINES)
    warning = svc.log_size_warning(st.paths)
    if warning:
        result["log_warning"] = warning
    return _dump(result)


@tool(description="Start the local gbserver backend if not running; waits until ready.")
@_json_errors
def gbserver_start() -> str:
    """Idempotently start the tracked server; JSON with its url, or error + log tail."""
    svc = _svc()
    svc.default_port()  # a bad GBSERVER_PORT fails here, clearly
    url = local_server_url()
    if svc.is_ready(url):
        st = svc.status(probe=False)
        tracked = _tracked_here(st, url)
        result: Dict[str, Any] = {
            "already_running": True,
            "ready": True,
            "url": url,
            "tracked": tracked,
        }
        if not tracked:
            result["note"] = _untracked_note(url)
        return _dump(result)
    try:
        # GBSERVER_PORT, if set, is asked for exactly; else a port is picked.
        started = svc.start(
            space_dir=os.environ.get("GBSERVER_SPACE_DIR") or None,
            timeout=START_TIMEOUT_S,
        )
    except svc.ServerError as e:
        result = {"started": False, "ready": False, "error": str(e)}
        if e.log_tail:
            result["log_tail"] = e.log_tail
        return _dump(result)
    st = started.status
    result = {
        "started": not started.already_running,
        "already_running": started.already_running,
        "ready": st.ready,
        "url": st.url,
        "pid": st.pid,
        "log_file": str(st.paths.log_file),
    }
    if _pinned() and _port(st.url) != _port(url):
        result["error"] = (
            f"A tracked gbserver already runs at {st.url}, but GBSERVER_PORT pins this "
            f"MCP server to {url}; relaunch the MCP server without GBSERVER_PORT to "
            "use it."
        )
    elif not st.ready:
        result["note"] = "Started but not answering yet; check gbserver_status."
        result["log_tail"] = svc.tail(st.paths.log_file, LOG_TAIL_LINES)
    return _dump(result)


@tool(description="Stop the local gbserver backend (idempotent).")
@_json_errors
def gbserver_stop() -> str:
    """Stop the tracked server this MCP server targets. Returns JSON."""
    svc = _svc()
    svc.default_port()  # a bad GBSERVER_PORT fails here, clearly
    url = local_server_url()
    st = svc.status(probe=False)
    if _tracked_here(st, url):
        try:
            stopped = svc.stop()
        except svc.ServerError as e:
            return _dump({"was_running": True, "stopped": False, "error": str(e)})
        return _dump(
            {
                "was_running": True,
                "stopped": True,
                "pid": stopped.pid,
                "killed": stopped.killed,
                "url": url,
            }
        )
    if svc.is_ready(url):
        return _dump(
            {
                "was_running": True,
                "stopped": False,
                "url": url,
                "error": _untracked_note(url),
            }
        )
    result: Dict[str, Any] = {"was_running": False, "url": url}
    if st.state == "running":
        result["note"] = (
            f"A tracked gbserver runs at {st.url}, but GBSERVER_PORT pins this MCP "
            f"server to {url}, so it was left running."
        )
    return _dump(result)
