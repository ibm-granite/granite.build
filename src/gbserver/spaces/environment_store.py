# SPDX-License-Identifier: Apache-2.0

"""Read and edit the file tree of a space that environments are stored in.

Two space backends can be edited in place, chosen by ``StoredSpace.get_space_uri()``:

* ``file:///abs/dir``: the space directory itself (standalone ``--space-dir``,
  or a server-local directory). Edits are made directly, serialized by an
  exclusive lock on the directory.
* ``db://spaces/<name>``: the space snapshot zipped into the ``gb_spaces`` row
  (``gbserver.spaces.db_space``). Edits are made on an unpacked copy that is
  re-zipped and stored back, guarded by an optimistic compare of the archive.

A git-backed space is not editable: its environments are committed to its repo.
"""

import datetime
import fcntl
import hashlib
import io
import os
import threading
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, Optional
from urllib.parse import urlparse

from gbserver.build.space import _space_dir_from_uri
from gbserver.spaces.db_space import (
    SNAPSHOT_MAX_ENTRIES,
    SNAPSHOT_MAX_UNCOMPRESSED_BYTES,
    is_db_uri,
    new_unpack_dir,
    parse_db_uri,
)
from gbserver.storage.stored_space import StoredSpace
from gbserver.utils.archive import create_archive_bytes, extract_archive
from gbserver.utils.logger import get_logger

logger = get_logger(__name__)

# In-process locks, by key: a file:// space's directory (flock is per open file
# description, so threads of one process also need a lock of their own), or a
# db-backed space's name.
_SPACE_LOCKS: Dict[str, threading.Lock] = {}
_SPACE_LOCKS_GUARD = threading.Lock()


class SpaceTreeError(ValueError):
    """The space's files cannot be read or edited.

    The message names the space only (no server paths); safe for clients.
    """


class UnsupportedSpaceBackend(SpaceTreeError):
    """The space is stored where environments cannot be edited (git, hf, ...)."""


class SpaceEditConflict(Exception):
    """The db-backed space changed while it was being edited."""


@contextmanager
def read_space_tree(row: StoredSpace) -> Iterator[Path]:
    """For the block, the space's directory (read-only use).

    Args:
        row: The space's gb_spaces row.

    Yields:
        The directory holding the space (its ``space.yaml`` and
        ``environments/``). For a db-backed space, an unpacked copy removed on
        exit.

    Raises:
        UnsupportedSpaceBackend: The space is neither file:// nor db://.
        SpaceTreeError: A file:// space's directory is missing, or a db-backed
            space has no usable snapshot.
    """
    uri = row.get_space_uri()
    if is_db_uri(uri):
        with new_unpack_dir() as tmp:
            yield _unpack_space(row, Path(tmp))
        return
    yield _file_space_dir(row)


@contextmanager
def edit_space_tree(row: StoredSpace, dry_run: bool = False) -> Iterator[Path]:
    """For the block, the space's directory to edit; changes persist on exit.

    A file:// space is edited directly under an exclusive lock. A db-backed
    space is edited on an unpacked copy, re-zipped and stored on a clean exit
    (unless ``dry_run``) if the stored snapshot is unchanged meanwhile.

    Args:
        row: The space's gb_spaces row, as read before the edit.
        dry_run: Discard the changes of a db-backed space. A file:// caller
            must not change anything itself in a dry run.

    Yields:
        The directory holding the space.

    Raises:
        UnsupportedSpaceBackend: The space is neither file:// nor db://.
        SpaceEditConflict: The db-backed snapshot changed during the edit.
        SpaceTreeError: A file:// space's directory is missing, or a db-backed
            space has no usable snapshot.
    """
    if is_db_uri(row.get_space_uri()):
        with _edit_db_space(row, dry_run) as root:
            yield root
        return
    space_dir = _file_space_dir(row)
    with _file_space_lock(space_dir):
        yield space_dir


def _file_space_dir(row: StoredSpace) -> Path:
    """The local directory of a file:// space.

    Raises:
        UnsupportedSpaceBackend: The space is not a local file:// directory.
        SpaceTreeError: The directory does not exist.
    """
    uri = row.get_space_uri()
    space_dir = _space_dir_from_uri(uri)
    if space_dir is None:
        raise UnsupportedSpaceBackend(_unsupported_message(row.name, uri))
    if not space_dir.is_dir():
        raise SpaceTreeError(f"space {row.name!r}: its directory does not exist")
    return space_dir


def _unsupported_message(space_name: str, uri: str) -> str:
    """Why a space's environments cannot be edited, for its URI's scheme.

    Args:
        space_name: The space.
        uri: Where it is loaded from.

    Returns:
        A client-safe message (the scheme only, not the URI).
    """
    scheme = urlparse(uri).scheme
    if scheme.startswith("git") or scheme in ("ssh", "https", "http"):
        return (
            f"space {space_name!r} is stored in a git repository; environments in"
            " git-backed spaces must be committed to the space repository"
        )
    where = f"{scheme}://" if scheme else "a relative path"
    return (
        f"space {space_name!r} is stored at {where}; environments can only be"
        " changed in a space stored in a local directory (file://) or in the"
        " database (db://)"
    )


def _thread_lock(key: str) -> threading.Lock:
    """The in-process lock for ``key`` (made on first use)."""
    with _SPACE_LOCKS_GUARD:
        return _SPACE_LOCKS.setdefault(key, threading.Lock())


@contextmanager
def _file_space_lock(space_dir: Path) -> Iterator[None]:
    """Hold an exclusive lock on a file:// space for the block.

    Locks the directory itself (flock), so no lock file is added to the space;
    an in-process lock covers threads of this server.
    """
    key = str(space_dir.resolve())
    with _thread_lock(key):
        fd = os.open(key, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            os.close(fd)  # closing releases the flock


def _unpack_space(row: StoredSpace, tmp: Path) -> Path:
    """Unpack a db-backed space's own snapshot under ``tmp``.

    Returns:
        The space directory: the snapshot root, or its ``#subdirectory``.

    Raises:
        SpaceTreeError: The row has no snapshot, it is not a zip or over the
            snapshot limits, or the subdirectory escapes it.
    """
    if row.space is None or not row.space.archive:
        raise SpaceTreeError(f"space {row.name!r} has no space snapshot")
    root = (tmp / "space").resolve()
    try:
        extracted = extract_archive(
            row.space.load_archive(),
            root,
            archive_format="zip",
            max_entries=SNAPSHOT_MAX_ENTRIES,
            max_uncompressed_bytes=SNAPSHOT_MAX_UNCOMPRESSED_BYTES,
        )
    except ValueError as e:  # over the entry / size limits, or unsafe
        logger.warning("space %s snapshot not unpacked: %s", row.name, e)
        raise SpaceTreeError(
            f"space {row.name!r} snapshot cannot be unpacked (over the snapshot"
            " limits, or unsafe)"
        ) from e
    if not extracted:
        raise SpaceTreeError(f"space {row.name!r} snapshot is not a zip")
    subdirectory = parse_db_uri(row.get_space_uri()).subdirectory
    path = (root / subdirectory).resolve() if subdirectory else root
    if path != root and root not in path.parents:
        raise SpaceTreeError(f"space {row.name!r}: subdirectory escapes the snapshot")
    return path


@contextmanager
def _edit_db_space(row: StoredSpace, dry_run: bool) -> Iterator[Path]:
    """Edit a db-backed space's snapshot on an unpacked copy (see edit_space_tree).

    Raises:
        SpaceTreeError: The snapshot cannot be unpacked, or the edit would
            take it over the snapshot limits.
        SpaceEditConflict: The stored snapshot changed during the edit.
    """
    before = _archive_digest(row)
    with new_unpack_dir() as tmp:
        space_dir = _unpack_space(row, Path(tmp))
        yield space_dir
        if dry_run:
            return
        archive = create_archive_bytes(
            dir=Path(tmp) / "space", output_path=Path(tmp) / "archive", format="zip"
        )
    _check_snapshot_size(row.name, archive)
    _store_db_snapshot(row, archive, before)


def _check_snapshot_size(space_name: str, archive: bytes) -> None:
    """Refuse an edited snapshot unpacking would refuse (as space-snapshot does).

    Args:
        space_name: The space, for messages.
        archive: The edited snapshot zip.

    Raises:
        SpaceTreeError: Over SNAPSHOT_MAX_ENTRIES entries or
            SNAPSHOT_MAX_UNCOMPRESSED_BYTES uncompressed.
    """
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        infos = zf.infolist()
    total = sum(i.file_size for i in infos)
    if len(infos) > SNAPSHOT_MAX_ENTRIES or total > SNAPSHOT_MAX_UNCOMPRESSED_BYTES:
        raise SpaceTreeError(
            f"space {space_name!r}: the change would take its snapshot over the"
            f" limits ({SNAPSHOT_MAX_ENTRIES} entries,"
            f" {SNAPSHOT_MAX_UNCOMPRESSED_BYTES} bytes)"
        )


def _store_db_snapshot(row: StoredSpace, archive: bytes, before: str) -> None:
    """Store an edited snapshot if the stored one still matches ``before``.

    The compare and the update hold the space's in-process lock, so two edits
    in this server cannot both pass the compare (the later one retries). The
    storage layer has no conditional update, so edits from two server
    processes at the same moment can still race; db-backed spaces are edited
    rarely, by space admins.

    Args:
        row: The row the edit started from.
        archive: The edited snapshot zip.
        before: ``_archive_digest`` of ``row`` when the edit started.

    Raises:
        SpaceEditConflict: The row is gone or its snapshot changed.
    """
    # Local import: singleton storage pulls in the storage backends.
    from gbserver.storage.singleton_storage import get_admin_storage

    storage = get_admin_storage().space_storage
    with _thread_lock(f"db:{row.name}"):
        current = storage.get_by_name(row.name)
        if (
            current is None
            or current.space is None
            or _archive_digest(current) != before
        ):
            raise SpaceEditConflict(f"space {row.name!r} changed during the edit")
        current.space.save_archive(archive)
        current.space.modified_time = datetime.datetime.now(datetime.timezone.utc)
        storage.update(current)


def _archive_digest(row: Optional[StoredSpace]) -> str:
    """sha256 of a row's space snapshot archive.

    Args:
        row: A gb_spaces row, or None.

    Returns:
        The hex digest (of the empty string when there is no archive).
    """
    archive = row.space.archive if row is not None and row.space else None
    return hashlib.sha256((archive or "").encode("utf-8")).hexdigest()
