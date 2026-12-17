# SPDX-License-Identifier: Apache-2.0

"""Service layer for ``gb environment`` (compute environments in a space)."""

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence

import yaml
from pydantic import ValidationError
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import Timeout

from gbcli.utils.context import server_connection_hint
from gbcli.utils.gbconstants import ENVIRONMENT_PARAMETERS_FILE
from gbcli.utils.gbserver import (
    delete_space_environment,
    get_space_environment,
    list_space_environments,
    put_space_environment,
)
from gbcli.utils.gbserver_errors import GBServerHTTPError
from gbcli.utils.generateutil import GenerateError, render_template_file
from gbcli.utils.spaceutil import resolve_space
from gbcommon.types.constants import get_gb_home_dir
from gbserver.types.environmentconfig import EnvironmentConfig


def validate_environment_yaml(text: str, source: str) -> EnvironmentConfig:
    """Parse and validate ``environment.yaml`` content.

    Args:
        text: The yaml content.
        source: Where it came from, for messages.

    Returns:
        The validated config.

    Raises:
        GenerateError: The content is not yaml, not a mapping, or not a valid
            environment.
    """
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as e:
        raise GenerateError(f"{source}: not valid yaml: {e}") from e
    if not isinstance(data, dict):
        raise GenerateError(f"{source}: an environment must be a yaml mapping")
    try:
        return EnvironmentConfig.model_validate(data)
    except ValidationError as e:
        raise GenerateError(f"{source}: not a valid environment: {e}") from e


def environment_generate(
    filename: str,
    param_files: Optional[Sequence[str]] = None,
    params: Optional[Sequence[str]] = None,
) -> str:
    """Render an environment.yaml from a template and validate it.

    The implicit base parameters layer is ``environment-parameters.yaml`` next
    to the template; then ``param_files`` in order, then ``params``.

    The library form of ``gb environment generate``: callers such as test
    helpers can render in-process, with no CLI, server or version check.
    Writing the result is up to them (see ``generateutil.write_generated``).

    Args:
        filename: The environment template (any file name).
        param_files: Explicit parameters files.
        params: ``key=value`` overrides (dot notation nests).

    Returns:
        The rendered, validated environment.yaml text.

    Raises:
        GenerateError: Rendering failed or the result is not a valid
            environment.
    """
    text = render_template_file(
        filename, ENVIRONMENT_PARAMETERS_FILE, param_files, params
    )
    validate_environment_yaml(text, f"{filename} (rendered)")
    return text


class EnvironmentServiceError(Exception):
    """A ``gb environment`` space operation failed; the message is user-facing."""


URI_PREFIX = "space://environments/"


def _env_path(env_path: str) -> str:
    """The environment path, accepting a ``space://environments/...`` URI.

    The server validates it; this only maps the URI form and trims slashes.
    """
    path = env_path.strip()
    if path.startswith(URI_PREFIX):
        path = path[len(URI_PREFIX) :]
    return path.strip("/")


def _space_name(token: str, space: Optional[str]) -> str:
    """The name of ``space`` (the default space when None).

    Raises:
        EnvironmentServiceError: The space is not known.
    """
    space_info = resolve_space(token, space)
    if not space_info:
        raise EnvironmentServiceError(f"space {space or '(default)'!r} not found")
    return space_info["name"]


def _call(request: Callable[[], Any]) -> Any:
    """Run a gbserver call, turning its failures into EnvironmentServiceError.

    Args:
        request: The call (no arguments).

    Returns:
        Its result.

    Raises:
        EnvironmentServiceError: gbserver answered 4xx/5xx, could not be
            reached, or didn't respond in time.
    """
    try:
        return request()
    except GBServerHTTPError as e:
        raise EnvironmentServiceError(
            f"gbserver returned {e.status_code}: {e.detail}"
        ) from e
    except RequestsConnectionError as e:
        # Before Timeout: ConnectTimeout is both, and is a failure to connect.
        raise EnvironmentServiceError(
            f"gbserver connection error. {server_connection_hint()}"
        ) from e
    except Timeout as e:
        raise EnvironmentServiceError(
            f"gbserver didn't respond in time. {server_connection_hint()}"
        ) from e


def _read_text(filename: str) -> str:
    """Read a UTF-8 text file.

    Args:
        filename: The file.

    Returns:
        Its content.

    Raises:
        GenerateError: It cannot be read or is not UTF-8 text.
    """
    try:
        return Path(filename).read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise GenerateError(f"{filename}: not UTF-8 text") from e
    except OSError as e:
        raise GenerateError(f"{filename}: cannot read: {e.strerror or e}") from e


def environment_create(
    token: str,
    filename: str,
    env_path: str,
    space: Optional[str] = None,
    force: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Create (or with ``force`` replace) an environment in a space from a file.

    The ``--remote`` target: through gbserver, into any registered space.

    Args:
        token: The user's gbserver token.
        filename: The environment.yaml to upload (any file name).
        env_path: Where in the space: ``environments/<env_path>``.
        space: The space; the default space when None.
        force: Replace an environment already at ``env_path``.
        dry_run: Have the server run every check and change nothing.

    Returns:
        The server's answer: ``path``, ``uri``, ``replaced``, ``dry_run``,
        ``warnings``.

    Raises:
        GenerateError: The file cannot be read, is not UTF-8, or is not a
            valid environment.
        EnvironmentServiceError: The space is unknown or gbserver refused.
    """
    content = _read_text(filename)
    validate_environment_yaml(content, filename)
    return create_remote_content(token, content, env_path, space, force, dry_run)


def create_remote_content(
    token: str,
    content: str,
    env_path: str,
    space: Optional[str] = None,
    force: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """environment_create for content already read and validated.

    Args:
        token: The user's gbserver token.
        content: The environment.yaml text.
        env_path: Where in the space.
        space: The space; the default space when None.
        force: Replace an environment already at ``env_path``.
        dry_run: Have the server run every check and change nothing.

    Returns:
        The server's answer (as environment_create's).

    Raises:
        EnvironmentServiceError: The space is unknown or gbserver refused.
    """
    space_name = _space_name(token, space)
    return _call(
        lambda: put_space_environment(
            token, space_name, _env_path(env_path), content, force, dry_run
        )
    )


# Where `--local` environments go: the GB home's assets, read through the
# file://$GB_HOME/configurations/assets base that local spaces list. Under
# home/, so they are space://home/environments/<path> and never shadow (or are
# shadowed by) a shipped space://environments/<path>.
HOME_URI_PREFIX = "space://home/environments/"


def home_envs_root() -> Path:
    """``$GB_HOME/configurations/assets/home``, with the GB home made absolute.

    Its ``environments/<path>/`` dirs are ``space://home/environments/<path>``
    (the same path test/libgbtest/templated_envs.py checks).
    """
    home = os.path.abspath(os.path.expanduser(get_gb_home_dir()))
    return Path(home) / "configurations" / "assets" / "home"


def environment_create_local(
    filename: str, env_path: str, force: bool = False, dry_run: bool = False
) -> Dict[str, Any]:
    """Create (or with ``force`` replace) an environment in the GB home's assets.

    The ``--local`` target: written directly (mode 600), with no server, as
    ``space://home/environments/<env_path>`` for every local space that lists
    ``file://$GB_HOME/configurations/assets``. The rules are the server's
    (path in use, duplicate ``name:``, nesting).

    Args:
        filename: The environment.yaml (any file name).
        env_path: Where: ``home/environments/<env_path>``.
        force: Replace an environment already at ``env_path``.
        dry_run: Run every check, write nothing.

    Returns:
        ``path``, ``uri``, ``replaced``, ``dry_run``, ``warnings``.

    Raises:
        GenerateError: The file cannot be read or is not UTF-8.
        EnvironmentServiceError: The path, content or a collision is refused.
    """
    return create_local_content(_read_text(filename), env_path, force, dry_run)


def create_local_content(
    content: str, env_path: str, force: bool = False, dry_run: bool = False
) -> Dict[str, Any]:
    """environment_create_local for content already read.

    Args:
        content: The environment.yaml text.
        env_path: Where: ``home/environments/<env_path>``.
        force: Replace an environment already at ``env_path``.
        dry_run: Run every check, write nothing.

    Returns:
        As environment_create_local.

    Raises:
        EnvironmentServiceError: The path, content or a collision is refused.
    """
    # Local import: gbserver's space modules pull in the build machinery,
    # which only this command needs.
    from gbserver.spaces import space_environments as rules

    path = env_path.strip()
    if path.startswith(HOME_URI_PREFIX):
        path = path[len(HOME_URI_PREFIX) :]
    try:
        change = rules.create_in_dir(
            home_envs_root(), path, content, force, dry_run, HOME_URI_PREFIX
        )
    except (
        rules.EnvironmentPathError,
        rules.EnvironmentContentError,
        rules.EnvironmentConflict,
    ) as e:
        raise EnvironmentServiceError(str(e)) from e
    return asdict(change)


def environment_remove(
    token: str,
    env_path: str,
    space: Optional[str] = None,
    recursive: bool = False,
    dry_run: bool = False,
) -> Dict[str, Any]:
    """Remove an environment from a space.

    Args:
        token: The user's gbserver token.
        env_path: The environment path in the space.
        space: The space; the default space when None.
        recursive: Also remove the environment directory's other files.
        dry_run: Have the server run every check and change nothing.

    Returns:
        The server's answer (as environment_create's).

    Raises:
        EnvironmentServiceError: The space is unknown or gbserver refused.
    """
    space_name = _space_name(token, space)
    return _call(
        lambda: delete_space_environment(
            token, space_name, _env_path(env_path), recursive, dry_run
        )
    )


def environment_list(
    token: str, space: Optional[str] = None, include_inherited: bool = False
) -> Dict[str, Any]:
    """List a space's environments.

    Args:
        token: The user's gbserver token.
        space: The space; the default space when None.
        include_inherited: Also list environments inherited from base_uris.

    Returns:
        ``environments`` (each ``path``, ``name``, ``type``, ``subtype``,
        ``source``, ``shadowed``) and ``unscanned_base_uris``.

    Raises:
        EnvironmentServiceError: The space is unknown or gbserver refused.
    """
    space_name = _space_name(token, space)
    return _call(lambda: list_space_environments(token, space_name, include_inherited))


def environment_describe(
    token: str, env_path: str, space: Optional[str] = None
) -> Dict[str, Any]:
    """The environment.yaml a space resolves ``env_path`` to.

    Args:
        token: The user's gbserver token.
        env_path: The environment path (or ``space://environments/...`` URI).
        space: The space; the default space when None.

    Returns:
        ``path``, ``source`` (``space`` or ``base:<i>``) and ``content``.

    Raises:
        EnvironmentServiceError: The space is unknown or gbserver refused.
    """
    space_name = _space_name(token, space)
    return _call(lambda: get_space_environment(token, space_name, _env_path(env_path)))
