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
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, Optional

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

# In-process serialization of edits to a file:// space (flock is per open file
# description, so threads of one process also need a lock of their own).
_FILE_SPACE_LOCKS: dict = {}
_FILE_SPACE_LOCKS_GUARD = threading.Lock()


class SpaceTreeError(ValueError):
    """The space's files cannot be read or edited.

    The message names the space only (no server paths); safe for clients.
    """


class UnsupportedSpaceBackend(SpaceTreeError):
    """The space is stored where environments cannot be edited (e.g. git)."""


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
    """
    space_dir = _space_dir_from_uri(row.get_space_uri())
    if space_dir is None:
        raise UnsupportedSpaceBackend(
            f"space {row.name!r} is stored in a git repository; environments in"
            " git-backed spaces must be committed to the space repository"
        )
    if not space_dir.is_dir():
        raise SpaceTreeError(f"space {row.name!r}: its directory does not exist")
    return space_dir


@contextmanager
def _file_space_lock(space_dir: Path) -> Iterator[None]:
    """Hold an exclusive lock on a file:// space for the block.

    Locks the directory itself (flock), so no lock file is added to the space;
    an in-process lock covers threads of this server.
    """
    key = str(space_dir.resolve())
    with _FILE_SPACE_LOCKS_GUARD:
        thread_lock = _FILE_SPACE_LOCKS.setdefault(key, threading.Lock())
    with thread_lock:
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
        SpaceTreeError: The row has no snapshot, it is not a zip, or the
            subdirectory escapes it.
    """
    if row.space is None or not row.space.archive:
        raise SpaceTreeError(f"space {row.name!r} has no space snapshot")
    root = (tmp / "space").resolve()
    if not extract_archive(
        row.space.load_archive(),
        root,
        archive_format="zip",
        max_entries=SNAPSHOT_MAX_ENTRIES,
        max_uncompressed_bytes=SNAPSHOT_MAX_UNCOMPRESSED_BYTES,
    ):
        raise SpaceTreeError(f"space {row.name!r} snapshot is not a zip")
    subdirectory = parse_db_uri(row.get_space_uri()).subdirectory
    path = (root / subdirectory).resolve() if subdirectory else root
    if path != root and root not in path.parents:
        raise SpaceTreeError(f"space {row.name!r}: subdirectory escapes the snapshot")
    return path


@contextmanager
def _edit_db_space(row: StoredSpace, dry_run: bool) -> Iterator[Path]:
    """Edit a db-backed space's snapshot on an unpacked copy (see edit_space_tree)."""
    before = _archive_digest(row)
    with new_unpack_dir() as tmp:
        space_dir = _unpack_space(row, Path(tmp))
        yield space_dir
        if dry_run:
            return
        archive = create_archive_bytes(
            dir=Path(tmp) / "space", output_path=Path(tmp) / "archive", format="zip"
        )
    _store_db_snapshot(row, archive, before)


def _store_db_snapshot(row: StoredSpace, archive: bytes, before: str) -> None:
    """Store an edited snapshot if the stored one still matches ``before``.

    Raises:
        SpaceEditConflict: The row is gone or its snapshot changed.
    """
    # Local import: singleton storage pulls in the storage backends.
    from gbserver.storage.singleton_storage import get_admin_storage

    storage = get_admin_storage().space_storage
    current = storage.get_by_name(row.name)
    if current is None or current.space is None or _archive_digest(current) != before:
        raise SpaceEditConflict(f"space {row.name!r} changed during the edit")
    current.space.save_archive(archive)
    current.space.modified_time = datetime.datetime.now(datetime.timezone.utc)
    storage.update(current)


def _archive_digest(row: Optional[StoredSpace]) -> str:
    """sha256 of a row's space snapshot archive (empty string when none)."""
    archive = row.space.archive if row is not None and row.space else None
    return hashlib.sha256((archive or "").encode("utf-8")).hexdigest()
