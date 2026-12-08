# SPDX-License-Identifier: Apache-2.0

"""Managing contexts: logging in to a server, and the `gb config` operations.

Commands call these and only print; context internals (kinds, storage, the
active-context override) stay in ``gbcli.utils.context``.
"""

import os
import re
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional
from urllib.parse import urlparse

from gbcli.utils import context as ctxmod
from gbcli.utils.cli_config import get_local_gb_config
from gbcli.utils.context import (
    KIND_IMPLICIT,
    KIND_SAVED,
    LOCAL_CONTEXT,
    Context,
    ContextError,
)
from gbcli.utils.gbcredentials import GBConfig, GBTomlConfig

# --- login ----------------------------------------------------------------------


@dataclass
class LoginTarget:
    """The context a login authenticates, and what to do with it afterwards."""

    context: Context
    save: bool
    """Save the context on success (a new server, or the implicit local one)."""
    switch: bool
    """Make it the current context on success (``--server``)."""


def prepare_login(server: Optional[str], context_name: Optional[str]) -> LoginTarget:
    """Resolve the context to log in to; ``server`` adds a new one."""
    if not server:
        if context_name:
            ctxmod.set_cli_context(context_name)
        current = ctxmod.active_context()
        if current.kind != KIND_IMPLICIT:
            return LoginTarget(current, save=False, switch=False)
        # Logging in to the implicit local context saves it.
        local = Context(
            LOCAL_CONTEXT, current.server, KIND_SAVED, _config=current.raw_config
        )
        local.config_source = current.config_source
        return LoginTarget(local, save=True, switch=False)

    server = ctxmod.normalize_server_url(server)
    config = ctxmod.fetch_deployment_config(server)
    name = context_name or _default_context_name(config.deployment.name, server)
    ctxmod.validate_context_name(name)
    existing = ctxmod.saved_contexts().get(name)
    if existing and existing.get("server") != server:
        raise ContextError(
            f"Context '{name}' already points at {existing.get('server')}; "
            "choose another name with --context."
        )
    target = Context(name, server, KIND_SAVED, _config=config)
    target.config_source = "server"
    return LoginTarget(target, save=True, switch=True)


def choose_provider(target: LoginTarget, requested: Optional[str]) -> str:
    """``requested`` (``github``/``sso``/``apikey``), else the server's preferred one.

    Only a server-provided list is authoritative (a fallback config is a guess).
    """
    config = target.context.config
    chosen = requested or config.auth.default_provider or "github"
    offered = config.auth.providers
    if target.context.config_source == "server" and offered and chosen not in offered:
        raise ContextError(
            f"{target.context.server} does not accept '{chosen}' login; it offers: "
            f"{', '.join(offered)}."
        )
    return chosen


@contextmanager
def logging_in(target: LoginTarget) -> Iterator[None]:
    """Make ``target`` the active context while a login flow runs."""
    token = ctxmod.use_context_object(target.context)
    try:
        yield
    finally:
        ctxmod.reset_context_object(token)


def finish_login(target: LoginTarget) -> List[str]:
    """Save and switch to the context after a successful login; returns messages."""
    from gbcli.utils.config_migration import adopt_legacy_sections

    messages: List[str] = []
    if not target.save:
        return messages
    ctx = target.context
    ctxmod.save_context(
        ctx.name,
        ctx.server,
        ctx.raw_config,
        legacy_env=ctx.legacy_env,
        source=ctx.config_source or "server",
    )
    if adopt_legacy_sections(ctx.name, ctx.raw_config.deployment.name):
        messages.append("Carried over your space settings from the previous gb setup.")
    if target.switch or ctxmod.current_context_name() is None:
        ctxmod.set_current_context(ctx.name)
        messages.append(f'Switched to context "{ctx.name}".')
    ctxmod.reset_cache()
    return messages


def _default_context_name(deployment_name: Optional[str], server: str) -> str:
    raw = (deployment_name or urlparse(server).hostname or "").lower()
    return re.sub(r"[^a-z0-9_-]+", "-", raw).strip("-") or "default"


# --- gb config ----------------------------------------------------------------------


def ensure_migrated() -> None:
    from gbcli.utils.config_migration import migrate_if_needed

    migrate_if_needed()


def saved_context_names() -> List[str]:
    return sorted(ctxmod.saved_contexts())


def current_context() -> str:
    return ctxmod.current_context_name() or LOCAL_CONTEXT


def list_contexts() -> List[Dict[str, Any]]:
    """One row per context (the implicit local one included)."""
    contexts = ctxmod.saved_contexts()
    current = current_context()
    creds = _credentials().data.get("contexts", {})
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


def use_context(name: str) -> None:
    ctxmod.set_current_context(name)
    ctxmod.reset_cache()


def rename_context(old: str, new: str) -> None:
    """Rename a saved context; its credentials and space cache move with it."""
    ctxmod.validate_context_name(new)
    contexts = ctxmod.saved_contexts()
    if old not in contexts:
        raise ContextError(f"No saved context named '{old}'.")
    if new in contexts:
        raise ContextError(f"A context named '{new}' already exists.")

    def move(c):
        entries = c.data.get("contexts", {})
        if old in entries:
            entries[new] = entries.pop(old)
        if c.data.get("current-context") == old:
            c.data["current-context"] = new

    GBConfig().update(move)
    _credentials().update(move)
    ctxmod.reset_cache()


def delete_context(name: str) -> None:
    """Remove a saved context, its credentials and its space cache."""
    if name not in ctxmod.saved_contexts():
        raise ContextError(f"No saved context named '{name}'.")

    def drop(c):
        c.data.get("contexts", {}).pop(name, None)
        if c.data.get("current-context") == name:
            c.data.pop("current-context")

    GBConfig().update(drop)
    _credentials().update(drop)
    ctxmod.reset_cache()


def describe_context(name: Optional[str]) -> Dict[str, Any]:
    """The context's server and cached deployment config."""
    ctx = _resolve(name)
    entry = ctxmod.saved_contexts().get(ctx.name, {})
    doc: Dict[str, Any] = {
        "name": ctx.name,
        "server": ctx.server,
        "deployment_config": ctx.raw_config.model_dump(exclude_none=True),
    }
    for key in ("fetched_at", "source"):
        if key in (entry.get("deployment_config") or {}):
            doc[key] = entry["deployment_config"][key]
    return doc


def refresh_context(name: Optional[str]) -> Optional[Context]:
    """Fetch the context's deployment config again; None for the implicit local one."""
    ctx = _resolve(name)
    if ctx.kind == KIND_IMPLICIT:
        return None
    ctx.refresh(persist=True)
    return ctx


def _resolve(name: Optional[str]) -> Context:
    if name:
        if name != LOCAL_CONTEXT and name not in ctxmod.saved_contexts():
            raise ContextError(f"No context named '{name}'.")
        ctxmod.set_cli_context(name)
    return ctxmod.active_context()


def _credentials() -> GBTomlConfig:
    # GBTomlConfig: rewrites whole context entries, independent of the active one.
    return GBTomlConfig(os.path.join(get_local_gb_config(), "credentials"))
