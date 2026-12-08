# SPDX-License-Identifier: Apache-2.0

"""CLI contexts: which gbserver deployment a command talks to, kubectl-style.

A context is a named server URL plus the identity used there. Saved contexts
live in ``~/.gbcli/config`` under ``[contexts.<name>]`` (with ``current-context``
at the top level); their credentials live under ``[contexts.<name>]`` in
``credentials``.

Selection, highest first: ``--context``, ``GB_CONTEXT``, ``GBSERVER_HOST``
(ephemeral), deprecated ``GB_ENVIRONMENT``, ``current-context``, implicit
``local``.
"""

import contextvars
import logging
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from urllib.parse import urlparse

from gbcommon.types.constants import DEFAULT_GH_DOMAIN
from gbcommon.types.deploymentconfig import (
    DEPLOYMENT_CONFIG_PATH,
    SCHEMA_VERSION,
    AuthInfo,
    Capabilities,
    DeploymentConfig,
    DeploymentInfo,
    HuggingFaceInfo,
    LakehouseInfo,
    LoggingInfo,
    SpacesInfo,
)

logger = logging.getLogger(__name__)

LOCAL_CONTEXT = "local"
CONFIG_VERSION = 2
ENV_VAR_CONTEXT = "GB_CONTEXT"

KIND_SAVED = "saved"
KIND_IMPLICIT = "implicit"  # `local`, never written until logged in to
KIND_EPHEMERAL = "ephemeral"  # GBSERVER_HOST / GB_ENVIRONMENT, never written

_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
_LOOPBACK_HOSTS = {"localhost", "127.0.0.1", "::1"}
_FETCH_TIMEOUT_S = 10


class ContextError(Exception):
    """A context can't be selected or used; the message says what to run."""


def local_server_url() -> str:
    return f"http://127.0.0.1:{os.environ.get('GBSERVER_PORT', '8080')}"


def validate_context_name(name: str) -> str:
    if not _NAME_RE.match(name or ""):
        raise ContextError(
            f"Invalid context name '{name}': use lowercase letters, digits, '-' and '_'."
        )
    return name


def normalize_server_url(url: str) -> str:
    """``https://host[:port]`` without a trailing ``/`` or ``/api/v1``.

    Plain ``http`` is accepted only for loopback hosts.
    """
    url = (url or "").strip().rstrip("/")
    if url.endswith("/api/v1"):
        url = url[: -len("/api/v1")]
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ContextError(f"Invalid server URL '{url}': expected https://<host>.")
    if parsed.scheme == "http" and parsed.hostname not in _LOOPBACK_HOSTS:
        raise ContextError(
            f"Refusing plain http for '{parsed.hostname}': use https:// "
            "(http is allowed only for localhost)."
        )
    return url


# --- legacy GB_ENVIRONMENT table (transitional: removed with the tables) -----


def _legacy_env_name(raw: Optional[str]) -> Optional[str]:
    from gbcommon.types.gbenvconfig import gb_env_normalize

    try:
        return gb_env_normalize(raw, "Environment variable GB_ENVIRONMENT")
    except ValueError as e:
        raise ContextError(str(e))


def config_from_legacy(env: str) -> DeploymentConfig:
    """The deployment config the legacy table implies for ``env``."""
    from gbcommon.types.gbenvconfig import gb_environment_config

    legacy = gb_environment_config(env)
    standalone = env == "STANDALONE"
    flags = legacy.feature_flags
    return DeploymentConfig(
        deployment=DeploymentInfo(
            name=env.lower(), mode="standalone" if standalone else "deployed"
        ),
        auth=AuthInfo(
            providers=["apikey"] if standalone else ["github", "sso"],
            default_provider="apikey" if standalone else "github",
            github_domain=None if standalone else DEFAULT_GH_DOMAIN,
            requires_token=not standalone,
        ),
        web_ui_url=legacy.web_ui_url or None,
        default_space=legacy.default_space or None,
        spaces=SpacesInfo(
            config_branch=legacy.space_config_branch_name or None,
            assets_branch=legacy.branch_assets or None,
            source="server" if standalone else "github",
        ),
        lakehouse=(
            LakehouseInfo(environment=legacy.lakehouse_environment)
            if legacy.lakehouse_environment
            else None
        ),
        huggingface=HuggingFaceInfo(
            organization=legacy.hf_organization or None,
            enterprise_organizations=legacy.hf_enterprise_organizations,
        ),
        logging=LoggingInfo(application_name=legacy.server_log_application_name),
        capabilities=Capabilities(
            build_update=flags.get("gbserver_build_update"),
            build_events=flags.get("gbserver_build_events"),
            artifact_filter=flags.get("gbserver_artifact_filter"),
        ),
    )


def legacy_server_url(env: str) -> Optional[str]:
    """The server URL for a legacy env: a preset of that name, else the table."""
    preset = load_context_presets().get(env.lower())
    if preset:
        return normalize_server_url(preset)
    from gbcommon.types.gbenvconfig import gb_environment_config

    try:
        host = gb_environment_config(env).gbserver_host
    except ValueError:
        return None
    return normalize_server_url(host) if host else None


def legacy_env_for_server(server: str) -> Optional[str]:
    """The legacy env whose server URL is ``server``, if any."""
    for env in ("PROD", "STAGING", "DEV"):
        if legacy_server_url(env) == server:
            return env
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
) -> None:
    validate_context_name(name)

    def apply(cfg):
        contexts = cfg.data.setdefault("contexts", {})
        entry = contexts.setdefault(name, {})
        if entry.get("server") not in (None, server):
            raise ContextError(
                f"Context '{name}' already points at {entry['server']}; "
                "pick another name with --context."
            )
        entry["server"] = server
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
    data["source"] = source  # "legacy" when derived from the table
    return data


# --- the context object --------------------------------------------------------


@dataclass
class Context:
    name: str
    server: str
    kind: str
    legacy_env: Optional[str] = None
    """Transitional: the table entry used when the server has no deployment-config."""
    _config: Optional[DeploymentConfig] = field(default=None, repr=False)
    config_source: Optional[str] = None
    """``server`` when ``config`` came from the server, ``legacy`` for a fallback."""

    def api(self, path: str) -> str:
        return f"{self.server}/api/v1/{path}/"

    @property
    def is_persisted(self) -> bool:
        return self.kind == KIND_SAVED

    @property
    def config(self) -> DeploymentConfig:
        if self._config is None:
            self._config = self._resolve_config()
        return self._config

    @property
    def is_standalone(self) -> bool:
        return self.config.is_standalone

    @property
    def web_ui_url(self) -> str:
        return os.environ.get("GB_WEB_UI_URL") or self.config.web_ui_url or ""

    def _resolve_config(self) -> DeploymentConfig:
        if self.is_persisted:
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
        return self.refresh(persist=self.is_persisted)

    def refresh(self, persist: bool = True) -> DeploymentConfig:
        """Fetch the server's deployment config, falling back where allowed."""
        source = "server"
        try:
            config = fetch_deployment_config(self.server)
        except ContextError:
            if self.legacy_env:
                config, source = config_from_legacy(self.legacy_env), "legacy"
            elif self.kind == KIND_IMPLICIT:
                # No local server running: behave as standalone.
                config, source = config_from_legacy("STANDALONE"), "legacy"
            else:
                raise
        if persist and self.is_persisted:
            name = self.name

            def apply(cfg):
                entry = saved_contexts(cfg).get(name)
                if entry is not None:
                    entry["deployment_config"] = _dump_config(config, source)

            _config().update(apply)
        self._config, self.config_source = config, source
        return config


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
    """Forget ``--context`` (start of each invocation; matters in-process)."""
    _override_name.set(None)
    _override_ctx.set(None)


def use_context_object(ctx: Optional[Context]):
    """Make ``ctx`` the active context (e.g. a not-yet-saved one during login)."""
    return _override_ctx.set(ctx)


def reset_context_object(token) -> None:
    _override_ctx.reset(token)


def reset_cache() -> None:
    """Forget resolved contexts (tests; after config changes)."""
    _cache.clear()


def _warn_gb_environment(legacy: str) -> None:
    global _warned_gb_environment
    if _warned_gb_environment:
        return
    _warned_gb_environment = True
    if legacy == "STANDALONE":
        hint = "it is no longer needed (standalone is the default); unset it."
    else:
        name = legacy.lower()
        hint = f"use --context {name} or GB_CONTEXT={name} instead."
    print(f"Warning: GB_ENVIRONMENT is deprecated; {hint}", file=sys.stderr)


def _named(name: str, cfg) -> Context:
    entry = saved_contexts(cfg).get(name)
    if entry and entry.get("server"):
        return Context(
            name=name,
            server=entry["server"],
            kind=KIND_SAVED,
            legacy_env=entry.get("legacy_env"),
        )
    if name == LOCAL_CONTEXT:
        return Context(
            name=LOCAL_CONTEXT, server=local_server_url(), kind=KIND_IMPLICIT
        )
    known = sorted({LOCAL_CONTEXT, *saved_contexts(cfg)})
    raise ContextError(
        f"No context named '{name}'. Known: {', '.join(known)}. "
        "Add one with 'gb auth login --server=<url> --context <name>'."
    )


def _for_server(server: str, legacy_env: Optional[str], cfg) -> Context:
    for name, entry in saved_contexts(cfg).items():
        if entry.get("server") == server:
            return _named(name, cfg)
    return Context(
        name=urlparse(server).hostname or server,
        server=server,
        kind=KIND_EPHEMERAL,
        legacy_env=legacy_env,
    )


def _select() -> Context:
    from gbcli.utils.config_migration import (
        legacy_deployed_user,
        migrate_if_needed,
    )

    migrate_if_needed()
    cfg = _config()

    name = _override_name.get() or os.environ.get(ENV_VAR_CONTEXT)
    if name:
        return _named(name, cfg)

    raw_legacy = os.environ.get("GB_ENVIRONMENT")
    legacy = _legacy_env_name(raw_legacy) if raw_legacy else None

    host = os.environ.get("GBSERVER_HOST")
    if host:
        return _for_server(normalize_server_url(host), legacy or "PROD", cfg)

    if legacy:
        _warn_gb_environment(legacy)
        if legacy == "STANDALONE":
            return _named(LOCAL_CONTEXT, cfg)
        if legacy.lower() in saved_contexts(cfg):
            return _named(legacy.lower(), cfg)
        server = legacy_server_url(legacy)
        if not server:
            raise ContextError(
                f"GB_ENVIRONMENT={raw_legacy} no longer selects a server. Run "
                f"'gb auth login --server=<url> --context {legacy.lower()}'."
            )
        return Context(
            name=legacy.lower(), server=server, kind=KIND_EPHEMERAL, legacy_env=legacy
        )

    current = current_context_name(cfg)
    if current:
        return _named(current, cfg)
    if legacy_deployed_user(cfg):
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
    if ctx.kind == KIND_SAVED:
        base = f"contexts.{ctx.name}"
        return CredentialSections(
            provider_section=base,
            provider_key="provider",
            sso=f"{base}.sso",
            apikey=f"{base}.gbserver",
        )
    return LEGACY_CREDENTIAL_SECTIONS


# Capabilities of the active context's server. Prefer these over the mode.


def is_standalone_context() -> bool:
    """Whether the server runs in standalone mode (cloud-only features absent)."""
    return active_context_or_exit().is_standalone


def requires_token() -> bool:
    """Whether requests need a user token; unknown means yes."""
    return cli_config().auth.requires_token is not False


def spaces_from_server() -> bool:
    """Spaces come from the server on every call (no local cache, no profiles)."""
    return cli_config().spaces.source == "server"


def api_key_only() -> bool:
    """The server takes only API keys, so there is no GitHub/SSO identity."""
    return cli_config().auth.providers == ["apikey"]


def has_github() -> bool:
    """The deployment uses GitHub (templates, version tags, space repos)."""
    auth = cli_config().auth
    return bool(auth.github_domain) or "github" in auth.providers


def cli_config() -> DeploymentConfig:
    """The active context's deployment config."""
    return active_context_or_exit().config


def spaces_section(ctx: Optional[Context] = None) -> str:
    """The ``config`` section caching the context's spaces; "" for none."""
    ctx = ctx or active_context_or_exit()
    if ctx.kind == KIND_SAVED:
        return f"contexts.{ctx.name}.spaces"
    if ctx.legacy_env:  # transitional: the legacy per-env section
        from gbcommon.types.gbenvconfig import gb_environment_config

        return gb_environment_config(ctx.legacy_env).config_spaces
    return ""


def profiles_section(ctx: Optional[Context] = None) -> str:
    section = spaces_section(ctx)
    return f"{section}.profiles" if section else ""
