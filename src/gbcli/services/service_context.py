# SPDX-License-Identifier: Apache-2.0

"""Logging in to a server, and the `gb config` operations, for the commands.

Commands call these and only print. How contexts are stored and where they come
from stays in ``gbcli.utils.context``.
"""

from contextlib import contextmanager
from typing import Any, Dict, Iterator, List, Optional

from gbcli.utils import context as ctxmod
from gbcli.utils.context import Context, ContextError

# --- login ----------------------------------------------------------------------


def prepare_login(server: Optional[str], context_name: Optional[str]) -> Context:
    """The context to log in to; ``server`` adds a new one."""
    return ctxmod.login_target(server, context_name)


def choose_provider(target: Context, requested: Optional[str]) -> str:
    """``requested`` (``github``/``sso``/``apikey``), else the server's preferred one.

    Only a server-provided list is authoritative (a fallback config is a guess).
    """
    config = target.config
    chosen = requested or config.auth.default_provider or "github"
    offered = config.auth.providers
    if target.config_source == "server" and offered and chosen not in offered:
        raise ContextError(
            f"{target.server} does not accept '{chosen}' login; it offers: "
            f"{', '.join(offered)}."
        )
    return chosen


@contextmanager
def logging_in(target: Context) -> Iterator[None]:
    """Make ``target`` the active context while a login flow runs."""
    token = ctxmod.use_context_object(target)
    try:
        yield
    finally:
        ctxmod.reset_context_object(token)


def finish_login(target: Context, switch: bool) -> List[str]:
    """After a successful login: save a new context and switch to it; returns messages."""
    from gbcli.utils.config_migration import adopt_legacy_sections

    messages: List[str] = []
    if not target.pending:
        return messages
    ctxmod.save_pending(target)
    if adopt_legacy_sections(target.name, target.raw_config.deployment.name):
        messages.append("Carried over your space settings from the previous gb setup.")
    if switch or ctxmod.current_context_name() is None:
        ctxmod.set_current_context(target.name)
        messages.append(f'Switched to context "{target.name}".')
    return messages


# --- gb config ----------------------------------------------------------------------


def ensure_migrated() -> None:
    from gbcli.utils.config_migration import migrate_if_needed

    migrate_if_needed()


def saved_context_names() -> List[str]:
    return sorted(ctxmod.saved_contexts())


def current_context() -> str:
    return ctxmod.current_context_name() or ctxmod.LOCAL_CONTEXT


def list_contexts() -> List[Dict[str, Any]]:
    return ctxmod.list_contexts()


def use_context(name: str) -> None:
    ctxmod.set_current_context(name)
    ctxmod.reset_cache()


def rename_context(old: str, new: str) -> None:
    ctxmod.rename_context(old, new)


def delete_context(name: str) -> None:
    ctxmod.delete_context(name)


def describe_context(name: Optional[str]) -> Dict[str, Any]:
    return ctxmod.describe_context(name)


def refresh_context(name: Optional[str]) -> Optional[Context]:
    return ctxmod.refresh_context(name)
