#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""
The space.
"""

import glob
import os
import shutil
import tempfile
import traceback
from pathlib import Path
from typing import Callable, Dict, List, Optional, Self, Union
from urllib.parse import urlparse

from gbcommon.types.constants import get_gb_home_dir
from gbcommon.uri.space import SpaceURI
from gbcommon.uri.uri import URI
from gbserver.asset.assetstore import Assetstore
from gbserver.spaces.db_space import (
    is_db_uri,
    new_unpack_dir,
    parse_db_uri,
    resolve_db_uri,
)
from gbserver.spacesecretmanager.spacesecretmanager import SpaceSecretManager
from gbserver.storage.stored_space import StoredSpace
from gbserver.types.constants import GBSERVER_PROCEED_WITHOUT_SECRETS, is_debug_mode
from gbserver.types.spaceconfig import SpaceConfig
from gbserver.utils.logger import get_logger
from gbserver.utils.utils import write_local_secrets_file

logger = get_logger(__name__)

SPACE_YAML = "space.yaml"


def _resolve_base_uris(base_uris: List[str], space: "Space") -> List[str]:
    """Resolve relative file:// base_uris against the space's source directory.

    Non-file URIs pass through unchanged; absolute ``file://`` URIs too, but only
    in a local space.  Relative ``file://`` URIs and bare relative paths are
    resolved against the directory implied by ``space_uri`` and returned as
    absolute ``file://`` URIs.

    Args:
        base_uris: The base_uris list from a SpaceConfig.
        space: The space being loaded. Its ``uristr`` anchors relative paths;
            ``db://`` entries may only name its ``db_space_name`` row.

    Returns:
        A new list with relative entries resolved to absolute file:// URIs.

    Raises:
        ValueError: A ``file://`` URI or bare path appears in ``base_uris``
            while the space URI is not a local ``file://`` URI.
    """
    space_dir = _space_dir_from_uri(space.uristr)
    resolved = [
        _resolve_one_base_uri(
            b,
            space_dir,
            space.uristr,
            space.db_space_name,
            space.db_row,
            space.unpack_dir,
        )
        for b in base_uris
    ]
    for base_uri in resolved:
        _warn_if_pre_886_home_base(base_uri, space.uristr)
    return resolved


PRE_886_HOME_BASE_PARTS = ("local-space", "overlay")
"""The last two parts of the GB home's assets base before #886
(``$GB_HOME/local-space/overlay``), which is no longer written."""


def _warn_if_pre_886_home_base(base_uri: str, space_uri: str) -> None:
    """Log a warning when a resolved base_uri is the pre-#886 GB home overlay.

    A space kept outside this repo may still list ``file://$GB_HOME/local-space/overlay``.
    The setup scripts now write to ``$GB_HOME/configurations/assets`` and move an old
    overlay there, so that base is missing and silently skipped, and its environments are
    reported only later, as not found. The warning names the fix.

    Args:
        base_uri: A resolved entry of the space's base_uris.
        space_uri: The space's URI, for the message.
    """
    parsed = urlparse(base_uri)
    if parsed.scheme not in ("", "file"):
        return
    path = Path((parsed.netloc or "") + (parsed.path or ""))
    if path.parts[-2:] != PRE_886_HOME_BASE_PARTS:
        return
    logger.warning(
        "space %s lists the base %s, the GB home layout before #886, which is no longer"
        " written: change it to file://$GB_HOME/configurations/assets (see"
        " configurations/templates/environments/README.md, 'Moving an existing home')",
        space_uri,
        base_uri,
    )


def _space_dir_from_uri(space_uri: str) -> Optional[Path]:
    """Return the on-disk directory implied by a space URI, or None.

    Returns None when the URI is not a local file:// URI (e.g. a git URI),
    in which case relative base_uri resolution is skipped.
    """
    parsed = urlparse(space_uri)
    if parsed.scheme not in ("", "file"):
        return None
    path_str = (parsed.netloc or "") + (parsed.path or "")
    if not path_str:
        return None
    p = Path(path_str)
    if not p.is_absolute():
        return None
    return p


GB_HOME_TOKEN = "$GB_HOME"
"""A ``file://`` base_uri may start with this token: ``file://$GB_HOME/...`` names a
directory under the GB home (``$GB_HOME_DIR``, or ``~/.granite.build``), e.g. the
developer's templated environments in ``$GB_HOME/configurations/assets``. It is the
only token expanded; nothing else in a base_uri is."""


def is_gb_home_base_uri(base_uri: str) -> bool:
    """Whether a base_uri is ``file://$GB_HOME`` or starts with ``file://$GB_HOME/``.

    Args:
        base_uri: A single entry from ``SpaceConfig.base_uris``.

    Returns:
        True for an entry the ``$GB_HOME`` token expansion applies to.
    """
    prefix = f"file://{GB_HOME_TOKEN}"
    return base_uri.startswith(prefix) and base_uri[len(prefix) :][:1] in ("", "/")


def _expand_gb_home(base_uri: str, space_uri: str, local: bool) -> str:
    """Expand a leading ``$GB_HOME`` in a ``file://`` base_uri to the GB home dir.

    Only for a local space, one loaded from a ``file://`` directory: ``$GB_HOME``
    names the home of whoever reads the space. For any other space (git- or
    db-backed) that reader may be a shared gbserver, and the token would name the
    *server's* home (its space secrets and its database), outside the space.

    Args:
        base_uri: A single entry from ``SpaceConfig.base_uris``.
        space_uri: The space's URI, for the error message.
        local: Whether the space is local: a ``file://`` space, not db-backed.

    Returns:
        ``file://<gb home>/...`` for ``file://$GB_HOME`` or ``file://$GB_HOME/...``,
        with the GB home made absolute (against the current directory when
        ``GB_HOME_DIR`` is relative); any other entry unchanged.

    Raises:
        ValueError: The entry uses the token in a space that isn't local.
    """
    if not is_gb_home_base_uri(base_uri):
        return base_uri
    if not local:
        raise ValueError(
            f"base_uri {base_uri!r} of space {space_uri!r}: the {GB_HOME_TOKEN}"
            " token is only for local spaces (a file:// directory, not a git- or"
            " db-backed space)"
        )
    rest = base_uri[len(f"file://{GB_HOME_TOKEN}") :]
    # Absolute even when GB_HOME_DIR is relative (or starts with ~): a relative
    # home would give file://<rel>, which reads as host <rel>, not a path.
    home = os.path.abspath(os.path.expanduser(get_gb_home_dir()))
    return f"file://{home}{rest}"


def _resolve_one_base_uri(
    base_uri: str,
    space_dir: Optional[Path],
    space_uri: str,
    db_space_name: Optional[str] = None,
    db_row: Optional[StoredSpace] = None,
    unpack_dir: Optional[Callable[[], Path]] = None,
) -> str:
    """Resolve a single base_uri entry.

    ``db://`` URIs are unpacked and returned as ``file://``.  A leading
    ``file://$GB_HOME`` is expanded to the GB home dir (see ``GB_HOME_TOKEN``).
    Other non-file URIs are returned unchanged.  An absolute ``file://`` URI or
    bare path is allowed only in a local space: a git- or db-backed space may be
    read by a shared gbserver, where it would name a server-host path (e.g. its
    secrets and database).  Relative file:// URIs and bare relative paths are
    resolved against ``space_dir``; when that is None (e.g. a ``git://`` space)
    they have no anchor and a ``ValueError`` naming the entry and space is raised.

    Args:
        base_uri: A single entry from ``SpaceConfig.base_uris``.
        space_dir: The on-disk directory implied by the space URI, or None
            when the space URI is non-local.
        space_uri: The space URI string, included in error messages so the
            caller can identify which space rejected the entry.

    Raises:
        ValueError: ``base_uri`` is a ``file://`` URI or bare path of a space
            that isn't local, or escapes a db-backed space's snapshot.
    """
    if is_db_uri(base_uri):
        # A db-backed space's base_uris[i] snapshot (db://spaces/<n>/base_uri_<i>).
        # Only its own row: another space's is not supported (and would bypass
        # that space's access).
        if parse_db_uri(base_uri).space_name != db_space_name:
            raise ValueError(
                f"base_uri {base_uri!r} names another space's snapshot, which is"
                f" not supported; a space ({space_uri!r}) uses only its own"
            )
        if unpack_dir is None:
            raise ValueError(f"base_uri {base_uri!r} needs a db-backed space")
        # The space's own row, if already loaded (resolve_db_uri checks it).
        return resolve_db_uri(base_uri, unpack_dir(), row=db_row).file_uri
    local = space_dir is not None and db_space_name is None
    base_uri = _expand_gb_home(base_uri, space_uri, local)
    parsed = urlparse(base_uri)
    if parsed.scheme and parsed.scheme != "file":
        return base_uri
    if parsed.scheme == "file":
        path_str = (parsed.netloc or "") + (parsed.path or "")
    else:
        path_str = base_uri
    p = Path(path_str)
    # An empty path is the host root too: file: + etc/x joins as file:///etc/x.
    if not path_str or p.is_absolute():
        if not local:
            raise ValueError(
                f"base_uri {base_uri!r} of space {space_uri!r} names a host path,"
                " which only a local (file://) space may; ship it in the space"
                " repo or name its repo as a git base_uri"
            )
        return f"file://{p}" if path_str else base_uri
    if space_dir is None:
        raise ValueError(
            f"Cannot resolve relative base_uri {base_uri!r} for non-local "
            f"space URI {space_uri!r}: relative file:// or bare-path "
            f"base_uris require a local file:// space URI as their anchor. "
            f"Use a non-file scheme (git://, hf://, etc.) instead."
        )
    resolved = (space_dir / p).resolve()
    if db_space_name is not None and not resolved.is_relative_to(space_dir.resolve()):
        # space_dir is an unpacked snapshot: its neighbours in the cache root are
        # other spaces' snapshots.
        raise ValueError(
            f"base_uri {base_uri!r} of db-backed space {space_uri!r} escapes its"
            " snapshot"
        )
    return f"file://{resolved}"


class Space:
    """A space provides the context for a build."""

    def __init__(
        self: Self,
        uri: Union[URI, str],
        username: Optional[str] = None,
        force_fetch: bool = False,
        identity_uri: Optional[str] = None,
        stored_space: Optional[StoredSpace] = None,
    ):
        """Create the instance.

        Args:
            uri: Where to pull the space definitions from. A ``db://spaces/...``
                URI is served from the snapshot stored in gb_spaces.
            username: The user whose secrets are merged in.
            force_fetch: Re-pull even if cached.
            identity_uri: The space's repo identity, used for secret lookup and
                space-match checks. Defaults to ``uri``, or for a db:// URI to
                the snapshot's source repo.
            stored_space: The already-loaded gb_spaces row a db:// ``uri``
                names, reused for it and its db:// base_uris instead of
                re-reading the row. Ignored for any other URI, or a row it
                doesn't name.
        """
        self.uristr = URI.get_uristr(uri)
        # The gb_spaces row the space is served from (db://), else None.
        self.db_space_name: Optional[str] = None
        # Only while constructing: it carries every archive.
        self.db_row = stored_space
        # Its db:// snapshots, unpacked here; removed with the Space. They must
        # outlive construction: base_uris are read lazily during the build.
        self._unpack_dir: Optional["tempfile.TemporaryDirectory[str]"] = None
        if is_db_uri(self.uristr):
            self.db_space_name = parse_db_uri(self.uristr).space_name
            resolved = resolve_db_uri(self.uristr, self.unpack_dir(), row=self.db_row)
            logger.info("db space %s unpacked at %s", self.uristr, resolved.file_uri)
            self.uristr = uri = resolved.file_uri
            identity_uri = identity_uri or resolved.identity_uri
        self.identity_uri = identity_uri or self.uristr
        self.secrets = {}
        uriobj = URI.get_uri(uri=uri, default_scheme="file")
        # A fresh, private checkout dir we own. pull() copies the space into it
        # (FileURI.pull -> sync_or_copy copies a local space folder in; git/hf/etc.
        # clone in), so it is always a throwaway copy under a new mkdtemp root,
        # never the caller's original files. We delete exactly this dir below.
        tmppath = Path(tempfile.mkdtemp())
        try:
            uriobj.pull(dest=tmppath, force=force_fetch)
            space_yamls = glob.glob(str(tmppath / "**" / SPACE_YAML), recursive=True)
            builtins_uri = (Path(__file__).parent.parent / "builtins").as_uri()
            base_uris = [self.uristr]
            if space_yamls is None or len(space_yamls) == 0:
                raise ValueError(f"No '{SPACE_YAML}' found at path: {tmppath}")
            self.space_config: SpaceConfig = SpaceConfig.from_yaml(Path(space_yamls[0]))
            if self.space_config is not None:
                if self.space_config.base_uris is not None:
                    base_uris = base_uris + _resolve_base_uris(
                        self.space_config.base_uris, self
                    )
                URI.set_space_config(self.space_config)
            # Builtins last: the fallback for any asset the space and its
            # base_uris don't ship, so a listed base can override one.
            base_uris.append(builtins_uri)
            self.secrets = self._fetch_secrets(username=username)

            SpaceURI.set_baseuris(base_uris=base_uris, space_secrets=self.secrets)
            Assetstore.load_assetstores_from_dir(tmppath, secrets=self.secrets)
        finally:
            # Nothing reads the checkout after construction: space.yaml is parsed
            # out, base_uris resolve against the original space URI (not this copy),
            # and assetstores load into config objects that keep no path back here.
            # On the long-lived rest-server (one Space per request) this checkout
            # would otherwise leak and fill ephemeral storage (see issue #300), so
            # remove it before returning. tmppath is always the fresh mkdtemp dir
            # we own and pull() only ever copies/clones *into* it, so deleting it
            # never touches the caller's originals. Retained only in debug mode
            # for inspection, mirroring Step. (If a future pull() ever symlinked
            # the source in rather than copying, this would need a guard — no
            # current pull does.)
            if not is_debug_mode():
                shutil.rmtree(tmppath, ignore_errors=True)
            self.db_row = None

    def unpack_dir(self: Self) -> Path:
        """This space's private dir for its unpacked db:// snapshots."""
        if self._unpack_dir is None:
            self._unpack_dir = new_unpack_dir()
        return Path(self._unpack_dir.name)

    def get_secrets(self: Self) -> Dict[str, str]:
        """Returns the cached secrets for the space."""
        return self.secrets

    def _is_first_local_sync(self) -> bool:
        """Returns true if this is the first local sync from remote to local secrets
        for bootstrapping"""

        sm = self.space_config.secret_manager

        # if type is not local, no notion of syncing remote to local -> return False
        if sm.type != "local":
            return False

        # Remote sync must be explicitly enabled. Check this before requiring
        # secrets_dir: without remote sync there is nothing to sync into, and the
        # local manager resolves its own default dir (<gb_home>/space_secrets) when
        # secrets_dir is omitted (the standalone `config: {}` case).
        if not sm.config.get("do_remote_sync", False):
            return False

        # secrets_dir is only required to locate the local file to sync into.
        assert (
            "secrets_dir" in sm.config
        ), "Local secret manager requires 'secrets_dir' in config when do_remote_sync is set"

        # Validate remote sync config
        assert (
            "remote_sync_config" in sm.config
        ), "'do_remote_sync' is true but 'remote_sync_config' is missing"

        remote_cfg = sm.config["remote_sync_config"]

        assert "type" in remote_cfg, "'remote_sync_config' must define 'type'"

        assert "config" in remote_cfg, "'remote_sync_config' must define 'config'"

        assert (
            "service_url" in remote_cfg["config"]
        ), "'remote_sync_config.config' must define 'service_url'"

        # gets the path to the secrets file
        secrets_dir = (
            Path(self.space_config.secret_manager.config["secrets_dir"])
            .expanduser()
            .resolve()
        )

        return not secrets_dir.exists() or secrets_dir.stat().st_size == 0

    def _fetch_user_secrets(self: Self, username: str) -> Dict[str, str]:
        """Fetch per-user secrets via the configured UserSecretManager.

        User secrets are an additive enrichment on top of the already-resolved
        space secrets, so a failure here (e.g. the configured user-secret backend
        is unavailable — such as the IBM backend without the IBM SDK installed)
        degrades to "no user secrets" and lets the build proceed with the space
        secrets, rather than aborting the whole build. Failures are logged.
        """
        import os

        from gbserver.types.constants import ENV_VAR_USER_SECRET_MANAGER

        backend = os.getenv(ENV_VAR_USER_SECRET_MANAGER, "(default)")
        try:
            from gbserver.usersecretmanager.factory import get_user_secret_manager

            user_secrets = get_user_secret_manager().get_user_secrets(username) or {}
            logger.info(
                "fetched %d user secrets for user %s", len(user_secrets), username
            )
            return user_secrets
        except Exception as e:
            logger.warning(
                "could not fetch user secrets for %s via backend '%s' (%s); "
                "proceeding with space secrets only",
                username,
                backend,
                e,
            )
            return {}

    def _fetch_secrets(self: Self, username: Optional[str] = None) -> Dict[str, str]:
        logger.info("_fetch_secrets start")

        sm_cfg = self.space_config.secret_manager.config

        # By default, setting sync to False
        do_sync = False

        # Checks if this is the first local sync i.e. local secrets path does not exists + assertion checks,
        #  - if yes, then we sync all the remote ibmcloud secrets to the
        #  local secrets file (`secrets_dir`) to start off with.

        if self._is_first_local_sync():
            logger.info(
                "First local secrets sync detected; bootstrapping from ibmcloud"
            )
            do_sync = True

        # If not the first local sync, i.e. secrets file exists, then fetch whether user
        # wants to do the remote sync
        elif sm_cfg.get("do_remote_sync", False):
            logger.info("Not the first local sync for bootstrapping")
            do_sync = sm_cfg.get("do_remote_sync", False)
            logger.info(
                "==== Flag to remote_sync is set to = %s, proceeding with a remote sync ====;",
                do_sync,
            )

        else:
            logger.warning(
                f"=== Remote sync is set to {do_sync}, proceeding without a remote sync ==="
            )

        # If sync is enabled -> execute the sync operation from remote to local secrets manager

        if do_sync:
            remote_cfg = sm_cfg["remote_sync_config"]
            remote_type = remote_cfg["type"]
            remote_config = remote_cfg["config"]

            logger.info(f"==== Remote secrets type: {remote_type} ====")

            remote_secrets_manager: SpaceSecretManager = (
                SpaceSecretManager.get_spacesecretmanager(
                    secret_manager_type=remote_type,
                    uri=self.identity_uri,
                    **remote_config,
                )
            )
            # returns secrets with payload, secret group and the labels in the required format
            remote_secrets = remote_secrets_manager.get_secrets_with_groups(  # type: ignore[attr-defined]
                username=username
            )
            logger.info(
                f"======== Fetched {len(remote_secrets)} secrets from remote for sync ========"
            )
            secrets_file = Path(sm_cfg["secrets_dir"])

            write_local_secrets_file(
                secrets_file=secrets_file,
                space_name=self.space_config.name,
                secrets=remote_secrets,
            )

        try:
            self.secret_manager: SpaceSecretManager = (
                SpaceSecretManager.get_spacesecretmanager(
                    secret_manager_type=self.space_config.secret_manager.type,
                    uri=self.identity_uri,
                    space_name=self.space_config.name,
                    **self.space_config.secret_manager.config,
                )
            )

            logger.info("created a secret_manager: %s", self.secret_manager)
            secrets = self.secret_manager.get_secrets(username=username)
            if secrets is None:
                if not GBSERVER_PROCEED_WITHOUT_SECRETS:
                    raise ValueError("secrets is None")
                secrets = {}
            # Merge per-user secrets via the configured UserSecretManager so that
            # builds get user secrets regardless of the space backend (env/local
            # in standalone, ibmcloud in cloud). User secrets take priority over
            # space secrets, matching the prior ibmcloud merge semantics.
            if username is not None:
                user_secrets = self._fetch_user_secrets(username)
                secrets = {**secrets, **user_secrets}
            logger.info(
                "fetched %d secrets using the secret manager: %s",
                len(secrets),
                self.secret_manager,
            )
            return secrets
        except Exception as e:
            logger.error(traceback.format_exc())
            if GBSERVER_PROCEED_WITHOUT_SECRETS:
                logger.error(
                    "failed to instantiate the secret manager: %s . Continuing without secrets.",
                    e,
                )
            else:
                raise ValueError(
                    "failed to instantiate the secret manager and fetch secrets"
                ) from e
            return {}
