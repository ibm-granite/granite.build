# SPDX-License-Identifier: Apache-2.0

"""``gb server``: ``gbserver standalone`` as a per-user background service.

The server is a user process in its own session, tracked via
``gbcommon.utils.server_service``. Only the lock holder is ever signalled, so a
stale pid is never killed.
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
    local_url,
    mark_stopped,
    read_launch,
    read_state,
    running_pid,
    write_launch,
)

# A hand-run `gbserver standalone`'s default port, where an untracked one would be.
DEFAULT_PORT = 8080
DEFAULT_HOST = "127.0.0.1"
START_TIMEOUT_S = 60.0
STOP_TIMEOUT_S = 30.0
KILL_WAIT_S = 5.0
PROBE_TIMEOUT_S = 2.0
# Checked only at start (a running server's log can outgrow it); 0 backups: never roll.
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
    """``$GBSERVER_PORT``, else 8080.

    Raises:
        ServerError: GBSERVER_PORT isn't a port number.
    """
    raw = os.environ.get("GBSERVER_PORT")
    if not raw:
        return DEFAULT_PORT
    if not raw.isdigit() or not 0 < int(raw) < 65536:
        raise ServerError(f"GBSERVER_PORT={raw!r}: expected a port number")
    return int(raw)


def _connect_host(host: str) -> str:
    return "127.0.0.1" if host == "0.0.0.0" else host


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
    # A gbserver not tracked here (hand-run, or another user's) on the default port.
    unmanaged_url: Optional[str] = None

    @property
    def url(self) -> Optional[str]:
        port = self.info.get("port")
        return local_url(port) if port else None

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
        # Locked but state not written yet: don't show the previous server's.
        if info.get("pid") != pid:
            info = {}
        st = Status("running", paths, pid=pid or None, info=info)
        st.ready = bool(probe and st.url and is_ready(st.url))
        return st
    st = Status("dead" if info and not info.get("stopped_at") else "stopped", paths)
    st.info = info
    if probe:
        url = local_url(default_port())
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
    """A warning when the log has outgrown the at-start rollover threshold."""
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
        except (ValueError, OverflowError):  # nan, inf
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
    """Roll the log to ``.1`` (``.1`` to ``.2``, ...) if over ``max_bytes``.

    Runs at start, when nothing writes the log, so a rename is safe on any OS.
    Rolled files past ``backups`` (from a larger earlier setting) are removed.
    """
    log = paths.log_file
    if backups == 0:  # never rolls: leave existing rolled files alone
        return
    for older in log.parent.glob(f"{log.name}.*"):
        suffix = older.name[len(log.name) + 1 :]
        if suffix.isdigit() and int(suffix) > backups:
            older.unlink()
    try:
        if log.stat().st_size < max_bytes:
            return
    except FileNotFoundError:
        return
    for i in range(backups - 1, 0, -1):
        older = log.with_name(f"{log.name}.{i}")
        if older.exists():
            os.replace(older, log.with_name(f"{log.name}.{i + 1}"))
    os.replace(log, log.with_name(f"{log.name}.1"))


def _os_port(host: str) -> int:
    """A free port the OS picks (there's a small window before the server binds)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return s.getsockname()[1]


def _pick_port(
    host: str,
    port: Optional[int],
    prefer: Optional[int] = None,
    port_env: bool = False,
) -> int:
    """An asked-for ``port`` if free; else ``prefer`` if free; else one the OS picks.

    Only availability counts: a busy port may be another user's server.
    """
    if port is not None:
        if _port_free(host, port):
            return port
        fix = (
            "set GBSERVER_PORT to another port, or unset it to have one picked"
            if port_env
            else "pass another --port, or leave it out to have one picked"
        )
        raise ServerError(f"port {port} is in use; {fix}")
    if prefer is not None and _port_free(host, prefer):
        return prefer
    return _os_port(host)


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

    ``port`` (else ``$GBSERVER_PORT``) is used or refused; with neither, one is
    picked, ``prefer_port`` first. Returns once the server holds the lock and,
    with ``wait``, answers HTTP; one still starting at ``timeout`` is left running.

    Raises:
        ServerError: no usable port, or the server exited during startup.
    """
    paths = paths or ServicePaths.resolve()
    if ":" in host:
        raise ServerError(f"--host {host}: only IPv4 addresses and hostnames work")
    port_env = port is None and bool(os.environ.get("GBSERVER_PORT"))
    if port_env:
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
        chosen = _pick_port(host, port, prefer_port, port_env=port_env)
        write_launch(
            paths,
            {
                "port": chosen,
                "port_auto": port is None,
                # From GBSERVER_PORT: restart re-reads the environment.
                "port_env": port_env,
                "host": host,
                "space_dir": space_dir,
                "cwd": cwd,
            },
        )
        _rotate_logs(paths, *log_limits())
        cmd = _command(chosen, host, space_dir, paths)
        log_fd = os.open(paths.log_file, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(log_fd, "ab") as log:
            # Marks where this run starts in the appended log.
            log.write(f"=== {datetime.now().isoformat()} {' '.join(cmd)}\n".encode())
            log.flush()
            # Own session: no SIGHUP/Ctrl-C from this terminal, and a process
            # group `stop` can kill.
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
        # Keep the start lock until the server holds its lock and has written its
        # state, so a racing start, and the status below, see this server.
        while not _owns(paths, proc.pid):
            _check_alive(proc, paths)
            if time.monotonic() >= deadline:
                _kill(proc.pid)  # not tracked yet: don't leave it behind
                try:
                    proc.wait(timeout=KILL_WAIT_S)
                except subprocess.TimeoutExpired:
                    pass
                raise ServerError(
                    f"gbserver (pid {proc.pid}) did not start within {timeout:.0f}s",
                    tail(paths.log_file, 40),
                )
            time.sleep(_POLL_S)
        # Ties this launch record to the server it started (see restart).
        write_launch(paths, {**(read_launch(paths) or {}), "pid": proc.pid})
    st = status(paths, probe=False)
    while wait and st.url and not is_ready(st.url):
        _check_alive(proc, paths)
        if time.monotonic() >= deadline:
            break
        time.sleep(_POLL_S * 2.5)
    st.ready = bool(st.url and is_ready(st.url))
    return StartResult(st)


def _owns(paths: ServicePaths, pid: int) -> bool:
    return running_pid(paths) == pid and (read_state(paths) or {}).get("pid") == pid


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
    except PermissionError:
        raise ServerError(
            f"gbserver (pid {pid}) belongs to another user; it can't be stopped here"
        ) from None
    if _wait_released(paths, pid, timeout):
        return StopResult(was_running=True, pid=pid)
    _kill(pid)
    if not _wait_released(paths, pid, KILL_WAIT_S):
        raise ServerError(f"gbserver (pid {pid}) survived SIGKILL")
    mark_stopped(paths, pid, killed=True)
    return StopResult(was_running=True, pid=pid, killed=True)


def _kill(pid: int) -> None:
    try:
        # Kill the group `start` created; a hand-run server shares its shell's.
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
    """Stop if running, then start as the last start asked; options override.

    An asked-for port is required again; a picked one is retried, then re-picked.
    """
    paths = paths or ServicePaths.resolve()
    launch, state = read_launch(paths), read_state(paths)
    # launch.json unless a server it didn't start (hand-run --service-dir) ran since.
    use_launch = launch and (not state or launch.get("pid") in (None, state.get("pid")))
    last = (launch if use_launch else state) or {}
    # space_dir_option is what was asked; space_dir is resolved.
    last_space_dir = last.get("space_dir_option", last.get("space_dir"))
    prefer = None
    if port is None and last.get("port") is not None:
        if last.get("port_auto") or last.get("port_env"):
            # A GBSERVER_PORT now set is asked for by start; else re-pick.
            prefer = last["port"]
        else:
            port = last["port"]
    last_cwd = last.get("cwd")
    new_host = host or last.get("host") or DEFAULT_HOST
    running_port = (state or {}).get("port") or (launch or {}).get("port")
    if port is not None and port != running_port and running_pid(paths) is not None:
        # Refuse a busy new port before stopping, so restart can't leave nothing up.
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
    """Like ``tail -n lines -F``: survives the file appearing, rotating or truncating."""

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
