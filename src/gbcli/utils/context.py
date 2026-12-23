# SPDX-License-Identifier: Apache-2.0

"""CLI contexts: which gbserver deployment a command talks to, kubectl-style.

A context is a named server URL plus the identity used there. Saved contexts
live in ``~/.gbcli/config`` under ``[contexts.<name>]`` (with ``current-context``
at the top level); their credentials live under ``[contexts.<name>]`` in
``credentials``.

Selection, highest first: ``--context``, ``GB_CONTEXT``, ``GBSERVER_HOST``
(ephemeral), the deprecated ``GB_ENVIRONMENT``, ``current-context``, implicit
``local``. ``GB_ENVIRONMENT`` picks the one saved context whose deployment has
that name (``STANDALONE``: ``local``), with a warning.
"""

import contextvars
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

from gbcli.utils.gbconstants import SERVER_CONNECTION_HINT
from gbcommon.types.constants import DEFAULT_GH_DOMAIN
from gbcommon.types.deploymentconfig import (
    DEPLOYMENT_CONFIG_PATH,
    SCHEMA_VERSION,
    AuthInfo,
    DeploymentConfig,
    DeploymentInfo,
    SpacesInfo,
)

logger = logging.getLogger(__name__)

LOCAL_CONTEXT = "local"
# A saved `local` with this (and no server) keeps following the tracked server.
FOLLOW_LOCAL_KEY = "follow_tracked_server"
CONFIG_VERSION = 2
ENV_VAR_CONTEXT = "GB_CONTEXT"

# Where a context comes from (internal to this module).
_FROM_CONFIG = "config"  # saved in ~/.gbcli/config
_BUILTIN = "builtin"  # `local`, written only once logged in to
_FROM_HOST_ENV = "env"  # GBSERVER_HOST, never written

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_FETCH_TIMEOUT_S = 10


class ContextError(Exception):
    """A context can't be selected or used; the message says what to run."""


DEFAULT_LOCAL_PORT = 8080


def local_server_url() -> str:
    """``local``'s URL: ``$GBSERVER_PORT``, else the tracked ``gb server``, else 8080."""
    port = os.environ.get("GBSERVER_PORT")
    if port:
        return f"http://127.0.0.1:{port}"
    return _tracked_server_url() or f"http://127.0.0.1:{DEFAULT_LOCAL_PORT}"


def _tracked_server_url() -> Optional[str]:
    try:
        # Needs fcntl (POSIX only); elsewhere there's no `gb server`.
        from gbcommon.utils.server_service import tracked_server_url
    except ImportError:
        return None
    try:
        return tracked_server_url()
    except OSError as e:
        logger.debug("Can't read the gb server state: %s", e)
        return None


def validate_context_name(name: str) -> str:
    if not _NAME_RE.match(name or ""):
        raise ContextError(
            f"Invalid context name '{name}': use lowercase letters, digits, '-' and '_'."
        )
    return name


def check_local_name(name: str, server: str) -> None:
    """``local`` names only a server on this machine (gbmcp pins it)."""
    if name == LOCAL_CONTEXT and urlparse(server).hostname not in _LOOPBACK_HOSTS:
        raise ContextError(
            f"The context name '{LOCAL_CONTEXT}' is reserved for a server on this "
            f"machine, not {server}; pick another name with --context."
        )


def normalize_server_url(url: str, allow_http: bool = False) -> str:
    """``https://host[:port]`` without a trailing ``/`` or ``/api/v1``.

    Plain ``http`` is accepted only for loopback hosts, unless ``allow_http``.
    """
    url = (url or "").strip().rstrip("/")
    if url.endswith("/api/v1"):
        url = url[: -len("/api/v1")]
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ContextError(f"Invalid server URL '{url}': expected https://<host>.")
    if (
        parsed.scheme == "http"
        and not allow_http
        and parsed.hostname not in _LOOPBACK_HOSTS
    ):
        raise ContextError(
            f"Refusing plain http for '{parsed.hostname}': use https:// "
            "(http is allowed only for localhost)."
        )
    return url


# --- legacy ~/.gbcli and GB_ENVIRONMENT ----------------------------------------

_LEGACY_ENV_ALIASES = {
    "LOCAL": "STANDALONE",
    "PRODUCTION": "PROD",
    "DEVELOPMENT": "DEV",
}


def _legacy_env_name(raw: Optional[str]) -> Optional[str]:
    """The deprecated ``GB_ENVIRONMENT`` value, upper-cased with aliases resolved."""
    if not raw:
        return None
    value = raw.strip().upper()
    return _LEGACY_ENV_ALIASES.get(value, value)


def standalone_fallback_config() -> DeploymentConfig:
    """What the implicit local context assumes while no local server answers."""
    return DeploymentConfig(
        deployment=DeploymentInfo(name="standalone", mode="standalone"),
        auth=AuthInfo(
            providers=["apikey"], default_provider="apikey", requires_token=False
        ),
        default_space="standalone",
        spaces=SpacesInfo(source="server"),
    )


def legacy_server_url(env: str) -> Optional[str]:
    """The server URL a legacy env name stood for: a ``gbcli.context_presets`` entry."""
    preset = load_context_presets().get(env.lower())
    return normalize_server_url(preset) if preset else None


def legacy_env_for_server(server: str) -> Optional[str]:
    """The preset name whose server URL is ``server``, upper-cased, if any."""
    for name, url in load_context_presets().items():
        if normalize_server_url(url) == server:
            return name.upper()
    return None


def load_context_presets() -> Dict[str, str]:
    """Context name -> server URL from ``gbcli.context_presets`` plugins.

    An entry point resolves to a dict, or a callable returning one.
    """
    from gbcommon.plugins import GROUP_CLI_CONTEXT_PRESETS, iter_entry_point_objects

    presets: Dict[str, str] = {}
    for name, obj in iter_entry_point_objects(GROUP_CLI_CONTEXT_PRESETS):
        try:
            value = obj() if callable(obj) else obj
            presets.update({str(k).lower(): str(v) for k, v in dict(value).items()})
        except Exception as e:  # a broken plugin must not break the CLI
            logger.warning("Ignoring context presets from '%s': %s", name, e)
    return presets


# --- storage -----------------------------------------------------------------


def _config():
    from gbcli.utils.gbcredentials import GBConfig

    return GBConfig()


def saved_contexts(cfg=None) -> Dict[str, Dict[str, Any]]:
    cfg = cfg if cfg is not None else _config()
    contexts = cfg.data.get("contexts")
    return contexts if isinstance(contexts, dict) else {}


def current_context_name(cfg=None) -> Optional[str]:
    cfg = cfg if cfg is not None else _config()
    name = cfg.data.get("current-context")
    return name if isinstance(name, str) and name else None


def set_current_context(name: Optional[str]) -> None:
    def apply(cfg):
        if name is None:
            cfg.data.pop("current-context", None)
        else:
            if name != LOCAL_CONTEXT and name not in saved_contexts(cfg):
                raise ContextError(f"No context named '{name}'.")
            cfg.data["current-context"] = name

    _config().update(apply)


def save_context(
    name: str,
    server: str,
    deployment_config: Optional[DeploymentConfig] = None,
    legacy_env: Optional[str] = None,
    source: str = "server",
    follows_local: bool = False,
) -> None:
    """Save a context; ``follows_local`` saves ``local`` without pinning its URL."""
    validate_context_name(name)
    if not follows_local:
        check_local_name(name, server)

    def apply(cfg):
        contexts = cfg.data.setdefault("contexts", {})
        entry = contexts.setdefault(name, {})
        if follows_local:
            entry.pop("server", None)
            entry.pop("deployment_config", None)
            entry[FOLLOW_LOCAL_KEY] = True
            entry.setdefault("created_at", _now())
            cfg.data.setdefault("config_version", CONFIG_VERSION)
            return
        if entry.get("server") not in (None, server):
            raise ContextError(
                f"Context '{name}' already points at {entry['server']}; "
                "pick another name with --context."
            )
        entry["server"] = server
        entry.pop(FOLLOW_LOCAL_KEY, None)
        entry.setdefault("created_at", _now())
        if legacy_env:
            entry["legacy_env"] = legacy_env
        if deployment_config is not None:
            entry["deployment_config"] = _dump_config(deployment_config, source)
        cfg.data.setdefault("config_version", CONFIG_VERSION)

    _config().update(apply)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _dump_config(config: DeploymentConfig, source: str = "server") -> Dict[str, Any]:
    data = config.model_dump(exclude_none=True)
    data["fetched_at"] = _now()
    data["source"] = source
    return data


# --- the context object --------------------------------------------------------


@dataclass
class Context:
    name: str
    server: str
    origin: str
    legacy_env: Optional[str] = None
    """The pre-context env whose space settings this context took over."""
    _config: Optional[DeploymentConfig] = field(default=None, repr=False)
    config_source: Optional[str] = None
    """``server`` when ``config`` came from the server, else a fallback."""
    pending: bool = False
    """Not saved yet: a login saves it on success (see ``login_target``)."""
    follows_local: bool = False
    """``local`` resolving to the tracked server: URL and config aren't cached."""

    def api(self, path: str) -> str:
        return f"{self.server}/api/v1/{path}/"

    @property
    def is_saved(self) -> bool:
        return self.origin == _FROM_CONFIG and not self.pending

    @property
    def raw_config(self) -> DeploymentConfig:
        """The server's config as cached (no client overrides).

        Resolved once and kept; a standalone fallback lasts until the next
        command (see ``forget_fallback_configs``).
        """
        if self._config is None:
            self._config = self._resolve_config()
        return self._config

    def forget_fallback(self) -> None:
        """Drop a standalone fallback so the next read tries the server again."""
        if self.config_source == "fallback":
            self._config, self.config_source = None, None

    @property
    def config(self) -> DeploymentConfig:
        """The config commands use: the server's, with client overrides applied."""
        return _with_client_overrides(self.raw_config)

    def _resolve_config(self) -> DeploymentConfig:
        if self.is_saved and not self.follows_local:
            cached = saved_contexts().get(self.name, {}).get("deployment_config")
            if isinstance(cached, dict) and cached.get("schema_version", 0) <= (
                SCHEMA_VERSION
            ):
                try:
                    config = DeploymentConfig.model_validate(cached)
                    self.config_source = cached.get("source", "server")
                    return config
                except ValueError:
                    pass  # unreadable cache: refetch
        return self.refresh(persist=self.is_saved)

    def refresh(self, persist: bool = True) -> DeploymentConfig:
        """Fetch the server's deployment config, falling back where allowed."""
        source = "server"
        try:
            config = fetch_deployment_config(self.server)
        except ContextError:
            if self.origin != _BUILTIN and not self.follows_local:
                raise
            # No local server running: behave as standalone.
            config, source = standalone_fallback_config(), "fallback"
        if persist and self.is_saved and not self.follows_local:
            name = self.name

            def apply(cfg):
                entry = saved_contexts(cfg).get(name)
                if entry is not None:
                    entry["deployment_config"] = _dump_config(config, source)

            _config().update(apply)
        self._config = config
        self.config_source = source
        return config


# Client-side env overrides of advertised values, applied on read, never cached.
_CLIENT_OVERRIDES = {
    "GB_WEB_UI_URL": ("web_ui_url",),
    "GBCLI_ASSETS_REPO_URL": ("spaces", "assets_repo"),
}


def _with_client_overrides(config: DeploymentConfig) -> DeploymentConfig:
    data = None
    for env, path in _CLIENT_OVERRIDES.items():
        value = os.environ.get(env)
        if not value:
            continue
        data = data if data is not None else config.model_dump()
        node = data
        for key in path[:-1]:
            node = node.setdefault(key, {})
        node[path[-1]] = value
    return config if data is None else DeploymentConfig.model_validate(data)


def fetch_deployment_config(server: str) -> DeploymentConfig:
    import requests

    url = f"{server}/api/v1/{DEPLOYMENT_CONFIG_PATH}"
    try:
        response = requests.get(url, timeout=_FETCH_TIMEOUT_S)
    except requests.RequestException as e:
        raise ContextError(f"Can't reach gbserver at {server}: {e}")
    if response.status_code != 200:
        raise ContextError(
            f"{server} did not return a deployment config (HTTP {response.status_code});"
            " is it a gbserver?"
        )
    try:
        return DeploymentConfig.model_validate(response.json())
    except ValueError as e:
        raise ContextError(f"Unreadable deployment config from {server}: {e}")


# --- selection -----------------------------------------------------------------

_override_name: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "gb_context_name", default=None
)
_override_ctx: contextvars.ContextVar[Optional[Context]] = contextvars.ContextVar(
    "gb_context_obj", default=None
)
# Keyed on the selection inputs only: a long-lived process (gbmcp, which pins
# `local`) doesn't see `gb config use-context` run elsewhere.
_cache: Dict[tuple, Context] = {}
_warned_gb_environment = False


def set_cli_context(name: Optional[str]) -> None:
    """Record ``--context`` (root or subcommand). Two different values is an error."""
    if not name:
        return
    current = _override_name.get()
    if current and current != name:
        raise ContextError(f"Conflicting --context values: '{current}' and '{name}'.")
    _override_name.set(name)


def reset_cli_context() -> None:
    """Start of each command: forget ``--context`` and standalone fallbacks.

    Matters in-process (tests, gbmcp): each command tries the local server
    once, then keeps what it got until it ends.
    """
    _override_name.set(None)
    _override_ctx.set(None)
    forget_fallback_configs()


def forget_fallback_configs() -> None:
    """Make the cached contexts' standalone fallbacks retry the server."""
    for ctx in list(_cache.values()):
        ctx.forget_fallback()


def use_context_object(ctx: Optional[Context]):
    """Make ``ctx`` the active context (e.g. a not-yet-saved one during login)."""
    return _override_ctx.set(ctx)


def reset_context_object(token) -> None:
    _override_ctx.reset(token)


def reset_cache() -> None:
    """Forget resolved contexts (tests; after config changes)."""
    _cache.clear()


def follow_local_server() -> None:
    """Forget resolved contexts if ``local`` moved (e.g. a restart onto a new port).

    For long-lived processes (gbmcp); costs a lock check and a small file read.
    """
    url = local_server_url()
    if any(c.follows_local and c.server != url for c in _cache.values()):
        reset_cache()


def _warn_gb_environment(message: str) -> None:
    global _warned_gb_environment
    if not _warned_gb_environment:
        _warned_gb_environment = True
        print(f"Warning: {message}", file=sys.stderr)


def _legacy_names(entry: Dict[str, Any]) -> Set[str]:
    """The env names a saved context answers to.

    Its cached deployment name (``gb config get-contexts``) and, if migrated,
    the legacy env it came from, so a match doesn't change once the context
    fetches its config.

    Args:
        entry: The context's ``[contexts.<name>]`` entry.

    Returns:
        The names, upper-cased with aliases resolved.
    """
    deployment = (entry.get("deployment_config") or {}).get("deployment") or {}
    raw = (deployment.get("name"), entry.get("legacy_env"))
    return {_legacy_env_name(name) for name in raw if name}


def _for_legacy_env(legacy: str, cfg) -> Context:
    """The context the deprecated ``GB_ENVIRONMENT`` selects.

    ``STANDALONE`` selects ``local``; any other value selects the one saved
    context with that deployment name. Deployment names are the servers' own,
    so they may collide; anything but exactly one match fails (a transition
    aid, not a selector).

    Args:
        legacy: ``GB_ENVIRONMENT``, upper-cased with aliases resolved.
        cfg: The loaded ``~/.gbcli/config``.

    Returns:
        The selected context.

    Raises:
        ContextError: No unique match.
    """
    raw = os.environ["GB_ENVIRONMENT"]
    if legacy == "STANDALONE":
        _warn_gb_environment(
            f"GB_ENVIRONMENT={raw} is deprecated (standalone is the default); unset it."
        )
        return _named(LOCAL_CONTEXT, cfg)
    matches = sorted(
        name
        for name, entry in saved_contexts(cfg).items()
        if legacy in _legacy_names(entry)
    )
    if len(matches) == 1:
        name = matches[0]
        _warn_gb_environment(
            f"GB_ENVIRONMENT={raw} is deprecated; using context '{name}'. "
            f"Use --context {name} or GB_CONTEXT={name} instead."
        )
        return _named(name, cfg)
    raise ContextError(
        f"GB_ENVIRONMENT={raw} is no longer supported; unset it and use "
        "--context <name> or GB_CONTEXT=<name> (see 'gb config get-contexts'), "
        "or 'gb auth login --server=<url>'."
    )


def _named(name: str, cfg) -> Context:
    entry = saved_contexts(cfg).get(name)
    if entry and entry.get("server"):
        check_local_name(name, entry["server"])
        return Context(
            name=name,
            server=entry["server"],
            origin=_FROM_CONFIG,
            legacy_env=entry.get("legacy_env"),
        )
    if name == LOCAL_CONTEXT:
        saved = bool(entry and entry.get(FOLLOW_LOCAL_KEY))
        return Context(
            name=LOCAL_CONTEXT,
            server=local_server_url(),
            origin=_FROM_CONFIG if saved else _BUILTIN,
            legacy_env=(entry or {}).get("legacy_env"),
            follows_local=True,
        )
    known = sorted({LOCAL_CONTEXT, *saved_contexts(cfg)})
    raise ContextError(
        f"No context named '{name}'. Known: {', '.join(known)}. "
        "Add one with 'gb auth login --server=<url> --context <name>'."
    )


def _for_server(server: str, cfg) -> Context:
    for name, entry in saved_contexts(cfg).items():
        if entry.get("server") == server:
            return _named(name, cfg)
    return Context(
        name=urlparse(server).hostname or server, server=server, origin=_FROM_HOST_ENV
    )


def _select() -> Context:
    from gbcli.utils.config_migration import (
        legacy_shared_server_user,
        migrate_if_needed,
    )

    migrate_if_needed()
    cfg = _config()

    name = _override_name.get() or os.environ.get(ENV_VAR_CONTEXT)
    if name:
        return _named(name, cfg)

    host = os.environ.get("GBSERVER_HOST")
    if host:
        # Taken as given, as before contexts: nothing is saved for it.
        return _for_server(normalize_server_url(host, allow_http=True), cfg)

    legacy = _legacy_env_name(os.environ.get("GB_ENVIRONMENT"))
    if legacy:
        return _for_legacy_env(legacy, cfg)

    current = current_context_name(cfg)
    if current:
        return _named(current, cfg)
    if legacy_shared_server_user(cfg):
        raise ContextError(
            "This ~/.gbcli was set up by an older gb for a server whose address this "
            "version doesn't know.\n"
            "   Run: gb auth login --server=https://<your gbserver>   "
            "(your space settings will be carried over)\n"
            f"   For a local standalone server instead: gb config use-context {LOCAL_CONTEXT}"
        )
    return _named(LOCAL_CONTEXT, cfg)


def active_context() -> Context:
    """The context this command uses (cached per selection inputs)."""
    obj = _override_ctx.get()
    if obj is not None:
        return obj
    key = (
        _override_name.get(),
        os.environ.get(ENV_VAR_CONTEXT),
        os.environ.get("GBSERVER_HOST"),
        os.environ.get("GB_ENVIRONMENT"),
        os.environ.get("GB_CONFIG"),
        os.environ.get("GBSERVER_PORT"),
        os.environ.get("GB_SERVER_DIR"),
        os.environ.get("GB_HOME_DIR"),
    )
    ctx = _cache.get(key)
    if ctx is None:
        ctx = _cache[key] = _select()
    return ctx


def active_context_or_exit() -> Context:
    """``active_context()`` for command code: a ContextError exits with its message."""
    try:
        return active_context()
    except ContextError as e:
        sys.exit(f"❌ Error: {e}")


# --- credentials layout ----------------------------------------------------------


@dataclass(frozen=True)
class CredentialSections:
    """Where the active context's credentials live in ``~/.gbcli/credentials``."""

    provider_section: str
    provider_key: str
    sso: str
    apikey: str


LEGACY_CREDENTIAL_SECTIONS = CredentialSections(
    provider_section="user",
    provider_key="default_provider",
    sso="user.sso",
    apikey="user.gbserver",
)


def credential_sections(ctx: Optional[Context] = None) -> CredentialSections:
    """Saved contexts use ``[contexts.<name>]``; others the legacy ``[user]`` sections.

    GitHub tokens stay keyed by GitHub domain for every context.
    """
    try:
        ctx = ctx or active_context()
    except ContextError:
        return LEGACY_CREDENTIAL_SECTIONS
    if ctx.origin == _FROM_CONFIG:
        base = f"contexts.{ctx.name}"
        return CredentialSections(
            provider_section=base,
            provider_key="provider",
            sso=f"{base}.sso",
            apikey=f"{base}.gbserver",
        )
    return LEGACY_CREDENTIAL_SECTIONS


def cli_config() -> DeploymentConfig:
    """The active context's deployment config: everything deployment-dependent,
    including capabilities (``requires_token``, ``api_key_only``, ...)."""
    return active_context_or_exit().config


def spaces_section(ctx: Optional[Context] = None) -> str:
    """The ``config`` section caching the context's spaces; "" for none."""
    ctx = ctx or active_context_or_exit()
    if ctx.origin == _FROM_CONFIG:
        return f"contexts.{ctx.name}.spaces"
    if ctx.origin == _FROM_HOST_ENV:  # GBSERVER_HOST: cached per host
        return f"ephemeral.{re.sub(r'[^a-z0-9_-]+', '-', ctx.name.lower())}.spaces"
    return ""


def profiles_section(ctx: Optional[Context] = None) -> str:
    section = spaces_section(ctx)
    return f"{section}.profiles" if section else ""


def github_domain() -> str:
    """The deployment's GitHub host, else ``DEFAULT_GH_DOMAIN``. Never exits."""
    try:
        domain = active_context().config.auth.github_domain
    except ContextError:
        domain = None
    return domain or DEFAULT_GH_DOMAIN


# Server endpoints of the active context. Deployment-dependent values come from
# cli_config(); these are the server's own address.


def server_url() -> str:
    return active_context_or_exit().server


def server_api(name: str) -> str:
    """``<server>/api/v1/<name>/``, e.g. ``server_api("builds")``."""
    return active_context_or_exit().api(name)


def server_connection_hint() -> str:
    """What to check when the active context's server can't be reached. Never exits.

    Names the server (and, for a saved context, how to view it), since ``--context``,
    ``GB_CONTEXT`` or ``GBSERVER_HOST`` can select a server other than the current
    context's. Falls back to ``SERVER_CONNECTION_HINT`` when no context resolves.
    """
    try:
        ctx = active_context()
    except (ContextError, OSError, SystemExit):  # e.g. an unreadable ~/.gbcli/config
        return SERVER_CONNECTION_HINT
    if ctx.is_saved:
        return (
            f"Check that the server at {ctx.server} (context '{ctx.name}') is running "
            f"and reachable; 'gb config view {ctx.name}' shows its settings."
        )
    return f"Check that the server at {ctx.server} is running and reachable."


# --- managing contexts (used by services/service_context.py) --------------------


def login_target(server: Optional[str] = None, name: Optional[str] = None) -> Context:
    """The context a login authenticates.

    With ``server``, a new context for it (``pending`` until the login saves it).
    Without, the active one; the built-in ``local`` comes back ``pending`` too,
    since logging in to it saves it.
    """
    if not server:
        if name:
            set_cli_context(name)
        current = active_context()
        if current.origin != _BUILTIN:
            return current
        local = Context(
            LOCAL_CONTEXT,
            current.server,
            _FROM_CONFIG,
            _config=current.raw_config,
            follows_local=True,
        )
        local.config_source, local.pending = current.config_source, True
        return local

    server = normalize_server_url(server)
    config = fetch_deployment_config(server)
    name = name or _default_name(config.deployment.name, server)
    validate_context_name(name)
    check_local_name(name, server)
    existing = saved_contexts().get(name)
    if existing and existing.get("server") != server:
        raise ContextError(
            f"Context '{name}' already points at {existing.get('server')}; "
            "choose another name with --context."
        )
    ctx = Context(name, server, _FROM_CONFIG, _config=config)
    ctx.config_source, ctx.pending = "server", True
    return ctx


def _default_name(deployment_name: Optional[str], server: str) -> str:
    raw = (deployment_name or urlparse(server).hostname or "").lower()
    return re.sub(r"[^a-z0-9_-]+", "-", raw).strip("-") or "default"


def save_pending(ctx: Context) -> None:
    """Save a ``pending`` context (after a successful login)."""
    save_context(
        ctx.name,
        ctx.server,
        ctx.raw_config,
        legacy_env=ctx.legacy_env,
        source=ctx.config_source or "server",
        follows_local=ctx.follows_local,
    )
    ctx.pending = False
    reset_cache()


def _credentials_file():
    from gbcli.utils.cli_config import get_local_gb_config
    from gbcli.utils.gbcredentials import GBTomlConfig

    # GBTomlConfig: rewrites whole context entries, independent of the active one.
    return GBTomlConfig(os.path.join(get_local_gb_config(), "credentials"))


def list_contexts() -> List[Dict[str, Any]]:
    """One row per context, the built-in local one included."""
    contexts = saved_contexts()
    current = current_context_name() or LOCAL_CONTEXT
    creds = _credentials_file().data.get("contexts", {})
    names = sorted(contexts)
    if LOCAL_CONTEXT not in contexts:
        names.insert(0, LOCAL_CONTEXT)
    rows = []
    for name in names:
        entry = contexts.get(name, {})
        deployment = (entry.get("deployment_config") or {}).get("deployment", {})
        rows.append(
            {
                "current": name == current,
                "name": name,
                "server": entry.get("server"),
                "deployment": deployment.get("name", ""),
                "provider": (creds.get(name) or {}).get("provider", ""),
            }
        )
    return rows


def rename_context(old: str, new: str) -> None:
    """Rename a saved context; its credentials and space cache move with it."""
    validate_context_name(new)
    contexts = saved_contexts()
    if old not in contexts:
        raise ContextError(f"No saved context named '{old}'.")
    if new in contexts:
        raise ContextError(f"A context named '{new}' already exists.")
    if contexts[old].get(FOLLOW_LOCAL_KEY):
        raise ContextError(f"'{old}' follows the local gbserver; it can't be renamed.")
    check_local_name(new, contexts[old].get("server", ""))

    def move(c):
        entries = c.data.get("contexts", {})
        if old in entries:
            entries[new] = entries.pop(old)
        if c.data.get("current-context") == old:
            c.data["current-context"] = new

    _config().update(move)
    _credentials_file().update(move)
    reset_cache()


def delete_context(name: str) -> None:
    """Remove a saved context, its credentials and its space cache."""
    if name not in saved_contexts():
        raise ContextError(f"No saved context named '{name}'.")

    def drop(c):
        c.data.get("contexts", {}).pop(name, None)
        if c.data.get("current-context") == name:
            c.data.pop("current-context")

    _config().update(drop)
    _credentials_file().update(drop)
    reset_cache()


def _named_or_active(name: Optional[str]) -> Context:
    if name:
        if name != LOCAL_CONTEXT and name not in saved_contexts():
            raise ContextError(f"No context named '{name}'.")
        set_cli_context(name)
    return active_context()


def describe_context(name: Optional[str] = None) -> Dict[str, Any]:
    """The context's server and cached deployment config."""
    ctx = _named_or_active(name)
    entry = saved_contexts().get(ctx.name, {})
    doc: Dict[str, Any] = {
        "name": ctx.name,
        "server": ctx.server,
        "deployment_config": ctx.raw_config.model_dump(exclude_none=True),
    }
    for key in ("fetched_at", "source"):
        if key in (entry.get("deployment_config") or {}):
            doc[key] = entry["deployment_config"][key]
    return doc


def refresh_context(name: Optional[str] = None) -> Optional[Context]:
    """Fetch the context's deployment config again; None if it isn't cached."""
    ctx = _named_or_active(name)
    if not ctx.is_saved:
        return None
    ctx.refresh(persist=True)
    return ctx
