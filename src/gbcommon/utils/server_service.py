# SPDX-License-Identifier: Apache-2.0

"""On-disk contract for the ``gb server`` service: one tracked ``gbserver standalone``.

Layout under the service dir (``GB_SERVER_DIR``, default ``$GB_HOME_DIR/server``)::

    gbserver.pid        pid of the running server, which holds an exclusive
                        flock on this file for its whole lifetime
    gbserver.json       what the running (or last) server runs with, as the
                        server itself recorded it
    launch.json         what the last ``gb server start`` asked for (e.g.
                        whether it picked the port); ``restart`` repeats it
    start.lock          serializes concurrent ``gb server start`` calls
    logs/gbserver.log   the server's stdout/stderr, appended across starts
                        and rolled to ``.1``, ``.2``, ... at a start once large
                        (GB_SERVER_LOG_ROLLOVER_MB, GB_SERVER_LOG_BACKUPS)

Liveness is the flock, not the pid: the kernel drops it when the process dies, so
a crash never leaves a stale "running" server and a recycled pid is never taken
for it. The pid file is truncated, never unlinked, on exit: unlinking a locked
file would let the next server lock a fresh inode under the same name while a
reader still holds the old one.

flock is advisory and node-local; keep the service dir on a local filesystem.

``gbserver standalone --service-dir`` uses the server half (``acquire_server_lock``,
``record_started``, ``mark_stopped``); ``gb server`` and the CLI's ``local``
context (``tracked_server_url``) use the rest.
"""

import fcntl
import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

from gbcommon.types.constants import get_gb_home_dir

ENV_VAR_GB_SERVER_DIR = "GB_SERVER_DIR"

PID_FILE = "gbserver.pid"
STATE_FILE = "gbserver.json"
LAUNCH_FILE = "launch.json"
START_LOCK_FILE = "start.lock"
LOG_DIR = "logs"
LOG_FILE = "gbserver.log"

# How long the server retries the lock before concluding another one holds it.
# A `gb server status` probe takes the lock for microseconds; retrying keeps that
# probe from failing a concurrent start.
ACQUIRE_WAIT_S = 3.0
_POLL_S = 0.05


def get_server_dir() -> Path:
    """The service dir, read from ``GB_SERVER_DIR`` at call time."""
    explicit = os.getenv(ENV_VAR_GB_SERVER_DIR)
    if explicit:
        return Path(os.path.expanduser(explicit)).absolute()
    return Path(get_gb_home_dir()).absolute() / "server"


@dataclass(frozen=True)
class ServicePaths:
    root: Path

    @classmethod
    def resolve(cls, root: Union[str, os.PathLike, None] = None) -> "ServicePaths":
        return cls(Path(root).absolute() if root else get_server_dir())

    @property
    def pid_file(self) -> Path:
        return self.root / PID_FILE

    @property
    def state_file(self) -> Path:
        return self.root / STATE_FILE

    @property
    def launch_file(self) -> Path:
        return self.root / LAUNCH_FILE

    @property
    def start_lock(self) -> Path:
        return self.root / START_LOCK_FILE

    @property
    def log_dir(self) -> Path:
        return self.root / LOG_DIR

    @property
    def log_file(self) -> Path:
        return self.log_dir / LOG_FILE

    def ensure(self) -> None:
        """Create the dirs, private to the user (the log can carry secrets)."""
        for d in (self.root, self.log_dir):
            d.mkdir(mode=0o700, parents=True, exist_ok=True)


class AlreadyRunning(RuntimeError):
    def __init__(self, pid: Optional[int]):
        self.pid = pid
        super().__init__(
            f"a gbserver is already running for this service dir (pid {pid or '?'})"
        )


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _read_pid(path: Path) -> Optional[int]:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None


def running_pid(paths: ServicePaths) -> Optional[int]:
    """The running server's pid, or None if no server holds the lock.

    Returns 0 when the lock is held but the pid isn't readable (a server that
    hasn't finished writing it).
    """
    try:
        fd = os.open(paths.pid_file, os.O_RDONLY)
    except FileNotFoundError:
        return None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
            return None
    finally:
        os.close(fd)
    # Held: the holder writes its pid right after locking, so give it a moment.
    deadline = time.monotonic() + 1.0
    while True:
        pid = _read_pid(paths.pid_file)
        if pid or time.monotonic() >= deadline:
            return pid or 0
        time.sleep(_POLL_S)


class ServerLock:
    """The lock a running server holds; ``release`` it on exit."""

    def __init__(self, paths: ServicePaths, fd: int):
        self.paths = paths
        self._fd: Optional[int] = fd

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            os.ftruncate(self._fd, 0)
        finally:
            os.close(self._fd)  # closing drops the flock
            self._fd = None


def acquire_server_lock(
    paths: ServicePaths, wait: float = ACQUIRE_WAIT_S
) -> ServerLock:
    """Take the server lock for this process and record its pid.

    Raises:
        AlreadyRunning: another process holds the lock.
    """
    paths.ensure()
    # os.open fds are non-inheritable, so build subprocesses don't keep the lock.
    fd = os.open(paths.pid_file, os.O_RDWR | os.O_CREAT, 0o600)
    deadline = time.monotonic() + wait
    while True:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if time.monotonic() >= deadline:
                os.close(fd)
                raise AlreadyRunning(_read_pid(paths.pid_file)) from None
            time.sleep(_POLL_S)
    os.ftruncate(fd, 0)
    os.write(fd, f"{os.getpid()}\n".encode())
    os.fsync(fd)
    return ServerLock(paths, fd)


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(paths: ServicePaths, path: Path, data: Dict[str, Any]) -> None:
    """Replace ``path`` atomically, so a reader never sees half of it."""
    paths.ensure()
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def read_state(paths: ServicePaths) -> Optional[Dict[str, Any]]:
    return _read_json(paths.state_file)


def write_state(paths: ServicePaths, state: Dict[str, Any]) -> None:
    _write_json(paths, paths.state_file, state)


def read_launch(paths: ServicePaths) -> Optional[Dict[str, Any]]:
    return _read_json(paths.launch_file)


def write_launch(paths: ServicePaths, launch: Dict[str, Any]) -> None:
    _write_json(paths, paths.launch_file, launch)


def tracked_server_url(paths: Optional[ServicePaths] = None) -> Optional[str]:
    """The URL of the tracked server, if one is running; no network call."""
    paths = paths or ServicePaths.resolve()
    pid = running_pid(paths)
    if not pid:
        return None
    state = read_state(paths) or {}
    return state.get("url") if state.get("pid") == pid else None


def record_started(paths: ServicePaths, **fields: Any) -> None:
    """Write this process's state as the running server."""
    write_state(paths, {"pid": os.getpid(), "started_at": _now(), **fields})


def mark_stopped(paths: ServicePaths, pid: int, **fields: Any) -> None:
    """Stamp ``stopped_at`` on the state, if it still describes ``pid``.

    A state without ``stopped_at`` whose lock is free is a server that died
    without stopping (see ``gb server status``).
    """
    state = read_state(paths)
    if not state or state.get("pid") != pid or state.get("stopped_at"):
        return
    state.update(stopped_at=_now(), **fields)
    write_state(paths, state)
