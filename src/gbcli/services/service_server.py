# SPDX-License-Identifier: Apache-2.0

"""``gb server``: run ``gbserver standalone`` as a per-user background service.

The server is a plain user process, detached into its own session, so it
outlives the ``gb`` that started it. It tracks itself in the service dir (see
``gbcommon.utils.server_service``): ``start`` launches it with ``--service-dir``
and waits for it to take the pid lock and answer HTTP; ``stop`` signals the lock
holder. Only the lock holder is ever signalled, so a stale pid is never killed.
"""

import fcntl
import os
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import IO, Any, Dict, Iterator, List, Optional, Tuple

from gbcommon.utils.server_service import (
    ServicePaths,
    mark_stopped,
    read_launch,
    read_state,
    running_pid,
    write_launch,
)

DEFAULT_PORT = 8080
# With no port asked for, `start` takes the first free one from DEFAULT_PORT on.
AUTO_PORT_TRIES = 20
DEFAULT_HOST = "127.0.0.1"
START_TIMEOUT_S = 60.0
STOP_TIMEOUT_S = 30.0
KILL_WAIT_S = 5.0
PROBE_TIMEOUT_S = 2.0
# The log is appended across starts; a start rolls it over once it's this big,
# keeping this many rolled files (.1 is the newest). 0 backups: never roll over.
# Only a start checks the size: a running server's log can grow past it.
ENV_VAR_LOG_ROLLOVER_MB = "GB_SERVER_LOG_ROLLOVER_MB"
ENV_VAR_LOG_BACKUPS = "GB_SERVER_LOG_BACKUPS"
LOG_ROTATE_BYTES = 50 * 1024 * 1024
LOG_BACKUPS = 5
_POLL_S = 0.2

# Unauthenticated and gbserver-specific, so a foreign server on the port fails it.
READY_PATH = "/api/v1/deployment-config"

# LSB `status` exit codes.
EXIT_RUNNING = 0
EXIT_DEAD = 1
EXIT_STOPPED = 3


class ServerError(RuntimeError):
    """A start/stop that couldn't be carried out; the message says why."""

    def __init__(self, message: str, log_tail: str = ""):
        super().__init__(message)
        self.log_tail = log_tail


def default_port() -> int:
    """``$GBSERVER_PORT``, else 8080: where an untracked local server would be."""
    return int(os.environ.get("GBSERVER_PORT") or DEFAULT_PORT)


def _connect_host(host: str) -> str:
    return "127.0.0.1" if host == "0.0.0.0" else host


def url_for(host: str, port: int) -> str:
    return f"http://{_connect_host(host)}:{port}"


def is_ready(url: str, timeout: float = PROBE_TIMEOUT_S) -> bool:
    """True if a gbserver answers at ``url``."""
    import requests

    try:
        return requests.get(f"{url}{READY_PATH}", timeout=timeout).status_code == 200
    except requests.RequestException:
        return False


@dataclass
class Status:
    """``state`` is ``running``, ``stopped``, or ``dead`` (died without stopping)."""

    state: str
    paths: ServicePaths
    pid: Optional[int] = None
    info: Dict[str, Any] = field(default_factory=dict)
    ready: bool = False
    # A gbserver answering on the default port that this service doesn't track.
    unmanaged_url: Optional[str] = None

    @property
    def url(self) -> Optional[str]:
        return self.info.get("url")

    @property
    def exit_code(self) -> int:
        return {"running": EXIT_RUNNING, "dead": EXIT_DEAD}.get(
            self.state, EXIT_STOPPED
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "state": self.state,
            "pid": self.pid,
            "ready": self.ready,
            "url": self.url if self.state == "running" else None,
            "service_dir": str(self.paths.root),
            "log_file": str(self.paths.log_file),
            "log_bytes": log_size(self.paths),
            "unmanaged_url": self.unmanaged_url,
            "last": self.info or None,
        }


def status(paths: Optional[ServicePaths] = None, probe: bool = True) -> Status:
    paths = paths or ServicePaths.resolve()
    pid = running_pid(paths)
    info = read_state(paths) or {}
    if pid is not None:
        # A server between locking and writing its state still shows the old one.
        if info.get("pid") != pid:
            info = {}
        st = Status("running", paths, pid=pid or None, info=info)
        st.ready = bool(probe and st.url and is_ready(st.url))
        return st
    st = Status("dead" if info and not info.get("stopped_at") else "stopped", paths)
    st.info = info
    if probe:
        url = url_for(DEFAULT_HOST, default_port())
        if is_ready(url):
            st.unmanaged_url = url
    return st


class _StartLock:
    """Serializes ``start`` calls, so two never launch side by side."""

    def __init__(self, paths: ServicePaths, timeout: float):
        self.paths, self.timeout, self.fd = paths, timeout, -1

    def __enter__(self) -> "_StartLock":
        self.paths.ensure()
        self.fd = os.open(self.paths.start_lock, os.O_RDWR | os.O_CREAT, 0o600)
        deadline = time.monotonic() + self.timeout
        while True:
            try:
                fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return self
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    os.close(self.fd)
                    raise ServerError(
                        "another `gb server start` is still running"
                    ) from None
                time.sleep(_POLL_S)

    def __exit__(self, *exc: Any) -> None:
        os.close(self.fd)


def _port_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        # Like uvicorn, so a TIME_WAIT left by a just-stopped server isn't "busy".
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return False
    # BSD/macOS let that bind succeed beside a listener on 0.0.0.0; catch it.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(PROBE_TIMEOUT_S)
        return s.connect_ex((_connect_host(host), port)) != 0


def log_size(paths: ServicePaths) -> Optional[int]:
    try:
        return paths.log_file.stat().st_size
    except FileNotFoundError:
        return None


def log_size_warning(paths: ServicePaths) -> Optional[str]:
    """Why the log needs attention, if it does.

    The rollover threshold only applies at a start, so a long-running server's
    log grows past it; say so, and how to deal with it.
    """
    try:
        max_bytes, backups = log_limits()
    except ServerError as e:
        return str(e)
    size = log_size(paths)
    if not backups or size is None or size < max_bytes:
        return None
    mib = 1024 * 1024
    return (
        f"the log is {size / mib:.0f} MiB, over {ENV_VAR_LOG_ROLLOVER_MB} "
        f"({max_bytes / mib:g} MiB), which applies only at a start: `gb server "
        "restart` rolls it over, or truncate it (safe while the server runs)."
    )


def log_limits() -> Tuple[int, int]:
    """``(max_bytes, backups)`` from the environment, else the defaults.

    Raises:
        ServerError: a set value isn't a positive size or a count >= 0.
    """
    max_bytes, backups = LOG_ROTATE_BYTES, LOG_BACKUPS
    raw = os.environ.get(ENV_VAR_LOG_ROLLOVER_MB)
    if raw:
        try:
            max_bytes = int(float(raw) * 1024 * 1024)
        except ValueError:
            max_bytes = 0
        if max_bytes <= 0:
            raise ServerError(
                f"{ENV_VAR_LOG_ROLLOVER_MB}={raw!r}: expected a size in MiB > 0"
            )
    raw = os.environ.get(ENV_VAR_LOG_BACKUPS)
    if raw:
        try:
            backups = int(raw)
        except ValueError:
            backups = -1
        if backups < 0:
            raise ServerError(f"{ENV_VAR_LOG_BACKUPS}={raw!r}: expected a count >= 0")
    return max_bytes, backups


def _rotate_logs(paths: ServicePaths, max_bytes: int, backups: int) -> None:
    """Roll the log to ``.1`` (``.1`` to ``.2``, ...) if it's over ``max_bytes``.

    Only at a start, while no server writes it, so a plain rename is safe on
    any OS. Below the size it's left alone, so frequent restarts keep history.
    Rolled files past ``backups`` (left by a larger earlier setting) are removed.
    """
    log = paths.log_file
    if backups == 0:
        return
    try:
        if log.stat().st_size < max_bytes:
            return
    except FileNotFoundError:
        return
    for older in log.parent.glob(f"{log.name}.*"):
        suffix = older.name[len(log.name) + 1 :]
        if suffix.isdigit() and int(suffix) >= backups:
            older.unlink()
    for i in range(backups - 1, 0, -1):
        older = log.with_name(f"{log.name}.{i}")
        if older.exists():
            os.replace(older, log.with_name(f"{log.name}.{i + 1}"))
    os.replace(log, log.with_name(f"{log.name}.1"))


def _untracked_gbserver(port: int) -> "ServerError":
    return ServerError(
        f"port {port} is held by a gbserver that `gb server` doesn't track "
        "(started by hand or by gbmcp). Stop it there first: a second server would "
        "probably share its database."
    )


def _pick_port(host: str, port: Optional[int], prefer: Optional[int] = None) -> int:
    """The port to start on.

    An asked-for ``port`` is used or refused, never swapped. Without one, take
    ``prefer`` (the last start's), else the first free port from DEFAULT_PORT.
    A busy port held by an untracked gbserver is always refused.
    """
    if port is not None:
        if _port_free(host, port):
            return port
        if is_ready(url_for(host, port)):
            raise _untracked_gbserver(port)
        raise ServerError(
            f"port {port} is in use by another process; pass another --port, "
            "or leave it out to have one picked"
        )
    candidates = list(range(DEFAULT_PORT, DEFAULT_PORT + AUTO_PORT_TRIES))
    if prefer is not None:
        candidates = [prefer] + [p for p in candidates if p != prefer]
    for p in candidates:
        if _port_free(host, p):
            return p
        if is_ready(url_for(host, p)):
            raise _untracked_gbserver(p)
    raise ServerError(
        f"ports {DEFAULT_PORT}-{DEFAULT_PORT + AUTO_PORT_TRIES - 1} are all in use; "
        "pass --port"
    )


def _last_lines(f: IO[bytes], lines: int) -> List[bytes]:
    """The last ``lines`` lines of ``f``, read from the end; leaves ``f`` at EOF."""
    end = f.seek(0, os.SEEK_END)
    if lines <= 0:
        return []
    pos, data = end, b""
    while pos > 0 and data.count(b"\n") <= lines:
        step = min(8192, pos)
        pos -= step
        f.seek(pos)
        data = f.read(step) + data
    f.seek(end)
    return data.splitlines(keepends=True)[-lines:]


def tail(path: os.PathLike, lines: int) -> str:
    try:
        with open(path, "rb") as f:
            return b"".join(_last_lines(f, lines)).decode(errors="replace")
    except FileNotFoundError:
        return ""


def _command(port: int, host: str, space_dir: Optional[str], paths: ServicePaths):
    # `-m gbserver` runs the gbserver of this same install, whatever is on PATH.
    cmd = [sys.executable, "-m", "gbserver", "standalone"]
    cmd += ["--port", str(port), "--host", host, "--service-dir", str(paths.root)]
    if space_dir:
        cmd += ["--space-dir", space_dir]
    return cmd


@dataclass
class StartResult:
    status: Status
    already_running: bool = False


def start(
    port: Optional[int] = None,
    host: str = DEFAULT_HOST,
    space_dir: Optional[str] = None,
    wait: bool = True,
    timeout: float = START_TIMEOUT_S,
    cwd: Optional[str] = None,
    paths: Optional[ServicePaths] = None,
    prefer_port: Optional[int] = None,
) -> StartResult:
    """Launch the server unless it already runs.

    ``port`` (else ``$GBSERVER_PORT``) is used as asked or refused if busy; with
    neither, a free port is picked, ``prefer_port`` first. Returns once the
    server holds the lock and, with ``wait``, answers HTTP. A server still
    starting after ``timeout`` is left running.

    Raises:
        ServerError: no usable port, or the server exited during startup.
    """
    paths = paths or ServicePaths.resolve()
    if port is None and os.environ.get("GBSERVER_PORT"):
        port = default_port()
    if space_dir:
        space_dir = os.path.abspath(space_dir)
    cwd = os.path.abspath(cwd or os.getcwd())
    log_limits()  # a bad setting fails before anything is touched
    with _StartLock(paths, timeout=timeout):
        current = status(paths, probe=False)
        if current.state == "running":
            current.ready = bool(current.url and is_ready(current.url))
            return StartResult(current, already_running=True)
        chosen = _pick_port(host, port, prefer_port)
        write_launch(
            paths,
            {
                "port": chosen,
                "port_auto": port is None,
                "host": host,
                "space_dir": space_dir,
                "cwd": cwd,
            },
        )
        _rotate_logs(paths, *log_limits())
        cmd = _command(chosen, host, space_dir, paths)
        log_fd = os.open(paths.log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(log_fd, "ab") as log:
            # Appended, so earlier runs stay; this line marks where this one starts.
            log.write(f"=== {datetime.now().isoformat()} {' '.join(cmd)}\n".encode())
            log.flush()
            # A new session detaches the server from this terminal (no SIGHUP or
            # Ctrl-C reaches it) and makes it a process-group leader, so `stop`
            # can reach its children too. The child keeps its own log fd.
            proc = subprocess.Popen(  # pylint: disable=consider-using-with
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                cwd=cwd,
                start_new_session=True,
                close_fds=True,
            )
        deadline = time.monotonic() + timeout
        # Hold the start lock until the server holds its own, so a racing start
        # sees it running.
        while running_pid(paths) != proc.pid:
            _check_alive(proc, paths)
            if time.monotonic() >= deadline:
                raise ServerError(
                    f"gbserver (pid {proc.pid}) did not start within {timeout:.0f}s",
                    tail(paths.log_file, 40),
                )
            time.sleep(_POLL_S)
    st = status(paths, probe=False)
    while wait and st.url and not is_ready(st.url):
        _check_alive(proc, paths)
        if time.monotonic() >= deadline:
            break
        time.sleep(_POLL_S * 2.5)
    st.ready = bool(st.url and is_ready(st.url))
    return StartResult(st)


def _check_alive(proc: subprocess.Popen, paths: ServicePaths) -> None:
    code = proc.poll()
    if code is not None:
        raise ServerError(
            f"gbserver exited during startup (exit code {code})",
            tail(paths.log_file, 40),
        )


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _wait_released(paths: ServicePaths, pid: int, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while running_pid(paths) is not None and _alive(pid):
        if time.monotonic() >= deadline:
            return False
        time.sleep(_POLL_S)
    return True


@dataclass
class StopResult:
    was_running: bool
    pid: Optional[int] = None
    killed: bool = False


def stop(
    timeout: float = STOP_TIMEOUT_S, paths: Optional[ServicePaths] = None
) -> StopResult:
    """SIGTERM the server; SIGKILL its process group if it outlives ``timeout``.

    Raises:
        ServerError: it couldn't be stopped, or its pid isn't known.
    """
    paths = paths or ServicePaths.resolve()
    pid = running_pid(paths)
    if pid is None:
        return StopResult(was_running=False)
    if not pid:
        raise ServerError("the server holds the lock but its pid file is empty")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    if _wait_released(paths, pid, timeout):
        return StopResult(was_running=True, pid=pid)
    _kill(pid)
    if not _wait_released(paths, pid, KILL_WAIT_S):
        raise ServerError(f"gbserver (pid {pid}) survived SIGKILL")
    mark_stopped(paths, pid, killed=True)
    return StopResult(was_running=True, pid=pid, killed=True)


def _kill(pid: int) -> None:
    try:
        # `start` makes the server its group's leader; kill its children with it.
        # A server started by hand with --service-dir shares its shell's group.
        if os.getpgid(pid) == pid:
            os.killpg(pid, signal.SIGKILL)
        else:
            os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def restart(
    port: Optional[int] = None,
    host: Optional[str] = None,
    space_dir: Optional[str] = None,
    wait: bool = True,
    start_timeout: float = START_TIMEOUT_S,
    stop_timeout: float = STOP_TIMEOUT_S,
    paths: Optional[ServicePaths] = None,
) -> StartResult:
    """Stop the server if running, then start it as the last start asked.

    A port the last start was given is asked for again; a port it picked is
    tried first, else another is picked. Options given here override; with no
    last start this is ``start``.
    """
    paths = paths or ServicePaths.resolve()
    # launch.json is what `gb server start` asked; gbserver.json covers a server
    # started by hand with --service-dir.
    last = read_launch(paths) or read_state(paths) or {}
    # gbserver.json's space_dir is resolved; space_dir_option is what was asked.
    last_space_dir = last.get("space_dir_option", last.get("space_dir"))
    prefer = None
    if port is None and last.get("port") is not None:
        if last.get("port_auto"):
            prefer = last["port"]
        else:
            port = last["port"]
    last_cwd = last.get("cwd")
    new_host = host or last.get("host") or DEFAULT_HOST
    current = status(paths, probe=False)
    if (
        port is not None
        and current.state == "running"
        and not (current.url or "").endswith(f":{port}")
    ):
        # A port other than the running server's: refuse it busy before stopping,
        # so a bad --port doesn't leave nothing running.
        _pick_port(new_host, port)
    stop(timeout=stop_timeout, paths=paths)
    return start(
        port=port,
        host=new_host,
        space_dir=space_dir or last_space_dir,
        wait=wait,
        timeout=start_timeout,
        cwd=last_cwd if last_cwd and os.path.isdir(last_cwd) else None,
        paths=paths,
        prefer_port=prefer,
    )


def follow(path: os.PathLike, lines: int, interval: float = 0.5) -> Iterator[str]:
    """Yield the last ``lines`` lines of ``path``, then lines as they're appended.

    Like ``tail -F``: waits for the file to appear, reopens it if it is replaced,
    and starts over if it is truncated (e.g. by an external ``copytruncate``).
    """

    def _open() -> Optional[IO[bytes]]:
        try:
            return open(path, "rb")
        except FileNotFoundError:
            return None

    f = _open()
    if f is not None:
        for line in _last_lines(f, lines):
            yield line.decode(errors="replace")
    try:
        while True:
            if f is None:
                f = _open()
                if f is None:
                    time.sleep(interval)
                    continue
            line = f.readline()
            if line:
                yield line.decode(errors="replace")
                continue
            try:
                if os.fstat(f.fileno()).st_size < f.tell():
                    f.seek(0)
                    continue
            except OSError:
                pass
            try:
                rotated = os.stat(path).st_ino != os.fstat(f.fileno()).st_ino
            except FileNotFoundError:
                rotated = True
            if rotated:
                for line in f.readlines():
                    yield line.decode(errors="replace")
                f.close()
                f = None
                continue
            time.sleep(interval)
    finally:
        if f is not None:
            f.close()


def format_since(started_at: Optional[str]) -> str:
    if not started_at:
        return ""
    try:
        start_time = datetime.fromisoformat(started_at)
    except ValueError:
        return started_at
    secs = int((datetime.now(start_time.tzinfo) - start_time).total_seconds())
    parts: List[str] = []
    for unit, size in (("d", 86400), ("h", 3600), ("m", 60)):
        if secs >= size:
            parts.append(f"{secs // size}{unit}")
            secs %= size
    local = start_time.astimezone().strftime("%Y-%m-%d %H:%M:%S")
    return f"{local} ({' '.join(parts) or f'{secs}s'} ago)"
