# SPDX-License-Identifier: Apache-2.0

"""Create, remove, list and describe the compute environments of a space.

An environment is the ``environments/<path>/environment.yaml`` of a space; its
identity is ``<path>`` (``space://environments/<path>``), not the yaml
``name:``. A space also inherits environments from its ``space.yaml``
``base_uris``; the first base with ``environments/<path>`` wins.

Only the space's own environments are created or removed (through
``gbserver.spaces.environment_store``); inherited ones are read-only. Messages
in the exceptions raised here name environment paths and spaces only, never
server file-system paths, so callers may return them to clients.
"""

import glob
import os
import re
import shutil
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Tuple
from urllib.parse import unquote, urlparse

import yaml
from pydantic import ValidationError

from gbserver.build.space import SPACE_YAML, _resolve_one_base_uri
from gbserver.spaces.db_space import is_db_uri, new_unpack_dir
from gbserver.spaces.environment_store import (
    SpaceEditConflict,
    SpaceTreeError,
    edit_space_tree,
    read_space_tree,
)
from gbserver.storage.stored_space import StoredSpace
from gbserver.types.environmentconfig import ENVIRONMENT_FILENAME, EnvironmentConfig
from gbserver.types.spaceconfig import SpaceConfig
from gbserver.utils.logger import get_logger

logger = get_logger(__name__)

ENVIRONMENTS_DIR = "environments"
URI_PREFIX = f"space://{ENVIRONMENTS_DIR}/"
SOURCE_SPACE = "space"
# Cap on an uploaded environment.yaml.
MAX_ENVIRONMENT_BYTES = 256 * 1024
# A path segment: no leading '.', so no '.', '..' or hidden directories (which
# scan_environments' glob would not see).
_SEGMENT = re.compile(r"[A-Za-z0-9_-][A-Za-z0-9._-]*")


class EnvironmentPathError(ValueError):
    """An environment path is malformed or would make resolution ambiguous."""


class EnvironmentContentError(ValueError):
    """Uploaded environment content is not a valid environment."""


class EnvironmentNotFound(LookupError):
    """No such environment in the space."""


class EnvironmentConflict(Exception):
    """The change collides with an existing environment, or raced another edit."""


@dataclass
class EnvironmentInfo:
    """One environment visible in a space."""

    path: str
    name: Optional[str]
    type: Optional[str]
    subtype: Optional[str]
    # SOURCE_SPACE, or "base:<i>" for space.yaml base_uris[i].
    source: str
    # A higher-priority source has the same path.
    shadowed: bool = False


@dataclass
class EnvironmentChange:
    """The outcome of a create or remove."""

    path: str
    uri: str
    replaced: bool = False
    dry_run: bool = False
    warnings: List[str] = field(default_factory=list)


@dataclass
class _Source:
    """A directory environments are read from: the space, or one of its bases."""

    label: str
    root: Path


def normalize_env_path(env_path: str) -> str:
    """Validate an environment path; accept a ``space://environments/`` URI too.

    Args:
        env_path: e.g. ``skypilot/aws/my-cluster``.

    Returns:
        The path without surrounding slashes.

    Raises:
        EnvironmentPathError: Empty, a segment starting with ``.`` (so
            ``.``, ``..`` and hidden directories), or characters outside
            ``[A-Za-z0-9._-]`` in a segment.
    """
    path = env_path.strip()
    if path.startswith(URI_PREFIX):
        path = path[len(URI_PREFIX) :]
    path = path.strip("/")
    segments = path.split("/") if path else []
    if not segments or not all(_SEGMENT.fullmatch(s) for s in segments):
        raise EnvironmentPathError(
            f"invalid environment path {env_path!r}: use '/'-separated segments of"
            " letters, digits, '.', '_' and '-', not starting with '.'"
        )
    return path


def parse_environment(content: str, source: str) -> EnvironmentConfig:
    """Parse and validate ``environment.yaml`` content.

    Args:
        content: The yaml text.
        source: What it is, for messages (e.g. "environment 'a/b'").

    Returns:
        The validated config.

    Raises:
        EnvironmentContentError: Too large, not yaml, not a mapping, or not a
            valid environment.
    """
    if len(content.encode("utf-8")) > MAX_ENVIRONMENT_BYTES:
        raise EnvironmentContentError(
            f"{source}: larger than {MAX_ENVIRONMENT_BYTES} bytes"
        )
    try:
        data = yaml.safe_load(content)
    except yaml.YAMLError as e:
        raise EnvironmentContentError(f"{source}: not valid yaml") from e
    if not isinstance(data, dict):
        raise EnvironmentContentError(
            f"{source}: an environment must be a yaml mapping"
        )
    try:
        return EnvironmentConfig.model_validate(data)
    except ValidationError as e:
        errors = "; ".join(
            f"{'.'.join(str(p) for p in err['loc']) or '<root>'}: {err['msg']}"
            for err in e.errors()
        )
        raise EnvironmentContentError(
            f"{source}: not a valid environment: {errors}"
        ) from e


def scan_environments(root: Path) -> List[str]:
    """Paths of the environments under ``root/environments``, sorted.

    Args:
        root: A space (or base) directory.

    Returns:
        Each ``<path>`` with an ``environments/<path>/environment.yaml``; none
        when there is no ``environments/`` directory.
    """
    env_root = root / ENVIRONMENTS_DIR
    if not env_root.is_dir():
        return []
    files = glob.glob(str(env_root / "**" / ENVIRONMENT_FILENAME), recursive=True)
    return sorted(Path(f).parent.relative_to(env_root).as_posix() for f in files)


def _env_file(root: Path, env_path: str) -> Path:
    """``root/environments/<env_path>/environment.yaml``, contained in ``root``.

    Raises:
        EnvironmentPathError: The path resolves outside the space (a symlink).
    """
    env_root = (root / ENVIRONMENTS_DIR).resolve()
    target = (env_root / env_path / ENVIRONMENT_FILENAME).resolve()
    if env_root not in target.parents:
        raise EnvironmentPathError(f"environment path {env_path!r} leaves the space")
    return target


def _is_nested(a: str, b: str) -> bool:
    """True if one environment path is a strict ancestor of the other."""
    return a != b and (a.startswith(b + "/") or b.startswith(a + "/"))


def _read_info(root: Path, env_path: str, source: str) -> EnvironmentInfo:
    """Describe one environment from its yaml.

    Args:
        root: The space (or base) directory holding it.
        env_path: Its path.
        source: Its source label (SOURCE_SPACE or ``base:<i>``).

    Returns:
        Its info; ``name``/``type``/``subtype`` are None when the file is
        unreadable or not a mapping (listing never fails on one bad file).
    """
    try:
        data = yaml.safe_load(_env_file(root, env_path).read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError, EnvironmentPathError):
        data = None
    data = data if isinstance(data, dict) else {}
    return EnvironmentInfo(
        path=env_path,
        name=data.get("name"),
        type=data.get("type"),
        subtype=data.get("subtype"),
        source=source,
    )


def _base_roots(
    row: StoredSpace, space_dir: Path, unpack_dir: Callable[[], Path]
) -> Tuple[List[_Source], List[str]]:
    """The space's local ``base_uris`` (file:// or db://), in priority order.

    Args:
        row: The space's row.
        space_dir: The space's directory (anchors relative base_uris).
        unpack_dir: Lazily makes a private dir for db:// base snapshots.

    Returns:
        The scannable bases, and the base_uris entries not scanned (remote
        schemes such as git, or entries that fail to resolve).

    Raises:
        SpaceTreeError: The space's space.yaml is not valid.
    """
    config = _space_config(space_dir, row.name)
    sources: List[_Source] = []
    skipped: List[str] = []
    space_uri = row.get_space_uri()
    db_name = row.name if is_db_uri(space_uri) else None
    for i, entry in enumerate((config.base_uris or []) if config else []):
        try:
            resolved = _resolve_one_base_uri(
                entry, space_dir, space_dir.as_uri(), db_name, row, unpack_dir
            )
        except ValueError as e:
            logger.warning("base_uris[%d] of space %s not scanned: %s", i, row.name, e)
            skipped.append(entry)
            continue
        parsed = urlparse(resolved)
        if parsed.scheme != "file":
            skipped.append(entry)
            continue
        # as_uri() percent-encodes (e.g. a db space's quoted dir name).
        root = Path(unquote(parsed.netloc + parsed.path))
        sources.append(_Source(label=f"base:{i}", root=root))
    return sources, skipped


def _space_config(space_dir: Path, space_name: str) -> Optional[SpaceConfig]:
    """The space's space.yaml (top level, else the first found), or None.

    Args:
        space_dir: The space directory.
        space_name: The space, for messages.

    Raises:
        SpaceTreeError: The space.yaml cannot be read or is not valid.
    """
    top = space_dir / SPACE_YAML
    found = (
        [str(top)]
        if top.is_file()
        else glob.glob(str(space_dir / "**" / SPACE_YAML), recursive=True)
    )
    if not found:
        return None
    try:
        return SpaceConfig.from_yaml(Path(found[0]))
    except (OSError, yaml.YAMLError, ValidationError) as e:
        logger.warning("space.yaml of space %s not readable: %s", space_name, e)
        raise SpaceTreeError(
            f"space {space_name!r}: its space.yaml is not valid"
        ) from e


def _check_collisions(
    root: Path, env_path: str, config: EnvironmentConfig, force: bool
) -> bool:
    """Apply the create rules against the space's own environments.

    Returns:
        True if ``env_path`` already exists (and ``force`` allows replacing it).

    Raises:
        EnvironmentPathError: ``env_path`` nests inside or above another
            environment of the space.
        EnvironmentConflict: It exists and not ``force``, or another
            environment of the space has the same yaml ``name:``.
    """
    own = scan_environments(root)
    nested = [p for p in own if _is_nested(p, env_path)]
    if nested:
        raise EnvironmentPathError(
            f"environment path {env_path!r} nests with existing environment"
            f" {nested[0]!r}; environments cannot contain one another"
        )
    exists = env_path in own
    if exists and not force:
        raise EnvironmentConflict(
            f"environment {env_path!r} already exists in the space (use force to replace it)"
        )
    for other in own:
        if (
            other != env_path
            and _read_info(root, other, SOURCE_SPACE).name == config.name
        ):
            raise EnvironmentConflict(
                f"environment {other!r} in the space already has the name {config.name!r}"
            )
    return exists


def _base_warnings(env_path: str, bases: List[_Source]) -> List[str]:
    """Warn about base environments at ``env_path``; refuse hiding a base one.

    Raises:
        EnvironmentPathError: ``env_path`` is inside a base environment's
            directory, which would hide that environment.
    """
    warnings: List[str] = []
    for base in bases:
        for other in scan_environments(base.root):
            if other == env_path:
                warnings.append(
                    f"environment {env_path!r} overrides the one inherited from {base.label}"
                )
            elif env_path.startswith(other + "/"):
                raise EnvironmentPathError(
                    f"environment path {env_path!r} is inside inherited environment"
                    f" {other!r} ({base.label}), which it would hide"
                )
    return warnings


def create_environment(
    row: StoredSpace,
    env_path: str,
    content: str,
    force: bool = False,
    dry_run: bool = False,
) -> EnvironmentChange:
    """Create (or with ``force`` replace) ``environments/<env_path>`` in a space.

    Args:
        row: The space's gb_spaces row.
        env_path: The environment path (or ``space://environments/...`` URI).
        content: The environment.yaml content.
        force: Replace an environment already at ``env_path``.
        dry_run: Run every check, change nothing.

    Returns:
        What was (or in a dry run, would be) done, with warnings.

    Raises:
        EnvironmentPathError, EnvironmentContentError, EnvironmentConflict:
            See normalize_env_path, parse_environment, _check_collisions.
        UnsupportedSpaceBackend: The space is neither file:// nor db:// (e.g. git).
    """
    path = normalize_env_path(env_path)
    config = parse_environment(content, f"environment {path!r}")
    return _retry_on_edit_conflict(
        row,
        lambda current: _create_in_tree(current, path, config, content, force, dry_run),
    )


def _create_in_tree(
    row: StoredSpace,
    path: str,
    config: EnvironmentConfig,
    content: str,
    force: bool,
    dry_run: bool,
) -> EnvironmentChange:
    """One attempt of create_environment, inside an edit of the space tree."""
    with ExitStack() as stack:
        root = stack.enter_context(edit_space_tree(row, dry_run=dry_run))
        unpack = _lazy_unpack_dir(stack)

        def base_warnings(env_path: str) -> List[str]:
            bases, _ = _base_roots(row, root, unpack)
            return _base_warnings(env_path, bases)

        change = create_in_dir(
            root, path, content, force, dry_run, before_write=base_warnings
        )
    return change


def create_in_dir(
    root: Path,
    env_path: str,
    content: str,
    force: bool = False,
    dry_run: bool = False,
    uri_prefix: str = URI_PREFIX,
    before_write: Optional[Callable[[str], List[str]]] = None,
) -> EnvironmentChange:
    """Create (or with ``force`` replace) ``root/environments/<env_path>``.

    The create rules for one directory holding an ``environments/`` tree: a
    space's own directory (gbserver), or a GB home's assets
    (``gb environment create --local``).

    Args:
        root: The directory whose ``environments/`` gets the environment.
        env_path: The environment path (or ``space://environments/...`` URI).
        content: The environment.yaml content.
        force: Replace an environment already at ``env_path``.
        dry_run: Run every check, write nothing.
        uri_prefix: How the result is referenced, before its path
            (``space://environments/`` in a space).
        before_write: More checks before the write, given the normalized path;
            returns warnings (and may raise to refuse).

    Returns:
        What was (or would be) done.

    Raises:
        EnvironmentPathError, EnvironmentContentError, EnvironmentConflict:
            See normalize_env_path, parse_environment, _check_collisions.
    """
    path = normalize_env_path(env_path)
    config = parse_environment(content, f"environment {path!r}")
    replaced = _check_collisions(root, path, config, force)
    change = EnvironmentChange(
        path=path, uri=uri_prefix + path, replaced=replaced, dry_run=dry_run
    )
    if before_write is not None:
        change.warnings = before_write(path)
    if not dry_run:
        _write_env_file(_env_file(root, path), content)
    return change


def remove_environment(
    row: StoredSpace, env_path: str, recursive: bool = False, dry_run: bool = False
) -> EnvironmentChange:
    """Remove ``environments/<env_path>`` from a space.

    Args:
        row: The space's gb_spaces row.
        env_path: The environment path (or ``space://environments/...`` URI).
        recursive: Also remove the environment directory's other files (e.g.
            environment-scoped ``steps/``).
        dry_run: Run every check, change nothing.

    Returns:
        What was (or would be) done; warns when an inherited environment
        takes over the path.

    Raises:
        EnvironmentPathError: Malformed path.
        EnvironmentNotFound: The space itself has no such environment.
        EnvironmentConflict: The directory has other files and not
            ``recursive``, or holds another environment (even with
            ``recursive``: it is never removed along with this one).
        UnsupportedSpaceBackend: The space is neither file:// nor db:// (e.g. git).
    """
    path = normalize_env_path(env_path)
    return _retry_on_edit_conflict(
        row, lambda current: _remove_in_tree(current, path, recursive, dry_run)
    )


def _remove_in_tree(
    row: StoredSpace, path: str, recursive: bool, dry_run: bool
) -> EnvironmentChange:
    """One attempt of remove_environment, inside an edit of the space tree."""
    with ExitStack() as stack:
        root = stack.enter_context(edit_space_tree(row, dry_run=dry_run))
        env_file = _env_file(root, path)
        own = scan_environments(root)
        if path not in own:
            raise EnvironmentNotFound(
                f"environment {path!r} is not in the space itself"
            )
        inner = [p for p in own if p.startswith(path + "/")]
        if inner:
            raise EnvironmentConflict(
                f"environment {path!r} contains environment {inner[0]!r}; remove"
                " that first"
            )
        others = [
            p for p in env_file.parent.rglob("*") if p != env_file and p.is_file()
        ]
        if others and not recursive:
            raise EnvironmentConflict(
                f"environment {path!r} has other files (e.g. steps/); use recursive to remove them"
            )
        bases, _ = _base_roots(row, root, _lazy_unpack_dir(stack))
        change = EnvironmentChange(path=path, uri=URI_PREFIX + path, dry_run=dry_run)
        change.warnings = [
            f"{URI_PREFIX + path} now resolves to the environment inherited from {b.label}"
            for b in bases
            if path in scan_environments(b.root)
        ][:1]
        if not dry_run:
            _delete_env(root, env_file, recursive)
    return change


def list_environments(
    row: StoredSpace, include_inherited: bool = False
) -> Tuple[List[EnvironmentInfo], List[str]]:
    """List a space's environments.

    Args:
        row: The space's gb_spaces row.
        include_inherited: Also list environments of its local base_uris,
            marking those a higher-priority source shadows.

    Returns:
        The environments (space first, then each base in priority order), and
        the base_uris entries that were not scanned (remote schemes).

    Raises:
        UnsupportedSpaceBackend: The space is neither file:// nor db:// (e.g. git).
    """
    with ExitStack() as stack:
        root = stack.enter_context(read_space_tree(row))
        sources = [_Source(label=SOURCE_SPACE, root=root)]
        skipped: List[str] = []
        if include_inherited:
            bases, skipped = _base_roots(row, root, _lazy_unpack_dir(stack))
            sources += bases
        infos = _collect(sources)
    return infos, skipped


def _collect(sources: List[_Source]) -> List[EnvironmentInfo]:
    """EnvironmentInfo for every environment of each source.

    Args:
        sources: The space and its bases, in priority order.

    Returns:
        One entry per environment per source, ``shadowed`` when an earlier
        source has the same path.
    """
    seen: set = set()
    infos: List[EnvironmentInfo] = []
    for source in sources:
        for path in scan_environments(source.root):
            info = _read_info(source.root, path, source.label)
            info.shadowed = path in seen
            seen.add(path)
            infos.append(info)
    return infos


def describe_environment(row: StoredSpace, env_path: str) -> Tuple[str, str]:
    """The environment.yaml a space resolves ``env_path`` to.

    Args:
        row: The space's gb_spaces row.
        env_path: The environment path (or ``space://environments/...`` URI).

    Returns:
        The content, and its source (SOURCE_SPACE or ``base:<i>``).

    Raises:
        EnvironmentPathError: Malformed path.
        EnvironmentNotFound: Neither the space nor a local base has it.
        UnsupportedSpaceBackend: The space is neither file:// nor db:// (e.g. git).
    """
    path = normalize_env_path(env_path)
    with ExitStack() as stack:
        root = stack.enter_context(read_space_tree(row))
        bases, _ = _base_roots(row, root, _lazy_unpack_dir(stack))
        for source in [_Source(label=SOURCE_SPACE, root=root), *bases]:
            if path in scan_environments(source.root):
                content = _env_file(source.root, path).read_text(encoding="utf-8")
                return content, source.label
    raise EnvironmentNotFound(f"environment {path!r} not found in the space")


def _lazy_unpack_dir(stack: ExitStack) -> Callable[[], Path]:
    """A callable making (once) a private temp dir removed when ``stack`` closes."""
    made: List[Path] = []

    def get() -> Path:
        if not made:
            made.append(Path(stack.enter_context(new_unpack_dir())))
        return made[0]

    return get


def _retry_on_edit_conflict(
    row: StoredSpace, attempt: Callable[[StoredSpace], EnvironmentChange]
) -> EnvironmentChange:
    """Run an edit; on a concurrent db snapshot change, re-read the row and retry once.

    Raises:
        EnvironmentConflict: The snapshot changed again on the retry.
    """
    try:
        return attempt(row)
    except SpaceEditConflict:
        logger.info("space %s changed during an environment edit; retrying", row.name)
    # Local import: singleton storage pulls in the storage backends.
    from gbserver.storage.singleton_storage import get_admin_storage

    current = get_admin_storage().space_storage.get_by_name(row.name)
    if current is None:
        raise EnvironmentNotFound(f"space {row.name!r} no longer exists")
    try:
        return attempt(current)
    except SpaceEditConflict as e:
        raise EnvironmentConflict(
            f"space {row.name!r} is being changed concurrently; try again"
        ) from e


def _write_env_file(target: Path, content: str) -> None:
    """Write an environment.yaml atomically, owner-only (0600; new dirs 0700)."""
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=".environment-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        os.chmod(tmp, 0o600)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _delete_env(root: Path, env_file: Path, recursive: bool) -> None:
    """Delete an environment: its directory if ``recursive``, else its yaml,
    then any directories left empty up to (not including) ``environments/``.

    Args:
        root: The space directory.
        env_file: The environment's environment.yaml (inside ``root``).
        recursive: Remove the whole environment directory.
    """
    env_root = (root / ENVIRONMENTS_DIR).resolve()
    env_dir = env_file.parent
    if recursive:
        shutil.rmtree(env_dir)
    else:
        env_file.unlink()
    parent = env_dir.parent if recursive else env_dir
    while parent != env_root and parent.is_dir() and not any(parent.iterdir()):
        parent.rmdir()
        parent = parent.parent
