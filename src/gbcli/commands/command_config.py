# SPDX-License-Identifier: Apache-2.0

"""`gb config`: list, select and manage contexts (kubectl-style)."""

import os

import click
import yaml
from tabulate import tabulate

from gbcli.utils.cli_config import get_local_gb_config
from gbcli.utils.context import (
    KIND_IMPLICIT,
    LOCAL_CONTEXT,
    ContextError,
    active_context,
    current_context_name,
    reset_cache,
    saved_contexts,
    set_current_context,
    validate_context_name,
)
from gbcli.utils.gbcredentials import GBConfig, GBTomlConfig


def _fail(e: Exception):
    click.echo(f"❌ Error: {e}", err=True)
    raise SystemExit(1)


def _credentials():
    # GBTomlConfig: rewrites whole context entries, independent of the active one.
    return GBTomlConfig(os.path.join(get_local_gb_config(), "credentials"))


def _require(name: str):
    if name != LOCAL_CONTEXT and name not in saved_contexts():
        _fail(ContextError(f"No context named '{name}'."))


@click.group("config")
def cli():
    """Manage contexts: which gbserver each command talks to."""
    from gbcli.utils.config_migration import migrate_if_needed

    migrate_if_needed()


@cli.command("get-contexts")
def get_contexts():
    """List contexts; '*' marks the current one."""
    contexts = saved_contexts()
    current = current_context_name() or LOCAL_CONTEXT
    creds = _credentials().data.get("contexts", {})
    rows = []
    names = sorted(contexts)
    if LOCAL_CONTEXT not in contexts:
        names.insert(0, LOCAL_CONTEXT)
    for name in names:
        entry = contexts.get(name, {})
        deployment = (entry.get("deployment_config") or {}).get("deployment", {})
        rows.append(
            [
                "*" if name == current else "",
                name,
                entry.get("server", "(implicit) local gbserver"),
                deployment.get("name", ""),
                (creds.get(name) or {}).get("provider", ""),
            ]
        )
    click.echo(
        tabulate(rows, headers=["CURRENT", "NAME", "SERVER", "DEPLOYMENT", "PROVIDER"])
    )


@cli.command("current-context")
def current_context():
    """Print the current context's name."""
    click.echo(current_context_name() or LOCAL_CONTEXT)


@cli.command("use-context")
@click.argument("name")
def use_context(name):
    """Make NAME the current context."""
    try:
        set_current_context(name)
    except ContextError as e:
        _fail(e)
    reset_cache()
    click.echo(f'Switched to context "{name}".')


@cli.command("rename-context")
@click.argument("old")
@click.argument("new")
def rename_context(old, new):
    """Rename a saved context; its credentials and space cache move with it."""
    try:
        validate_context_name(new)
    except ContextError as e:
        _fail(e)

    def move(c):
        contexts = c.data.get("contexts", {})
        if old in contexts:
            contexts[new] = contexts.pop(old)
        if c.data.get("current-context") == old:
            c.data["current-context"] = new

    contexts = saved_contexts()
    if old not in contexts:
        _fail(ContextError(f"No saved context named '{old}'."))
    if new in contexts:
        _fail(ContextError(f"A context named '{new}' already exists."))
    GBConfig().update(move)
    _credentials().update(move)
    reset_cache()
    click.echo(f'Renamed context "{old}" to "{new}".')


@cli.command("delete-context")
@click.argument("name")
def delete_context(name):
    """Remove a saved context, its credentials and its space cache."""
    if name not in saved_contexts():
        _fail(ContextError(f"No saved context named '{name}'."))

    def drop(c):
        c.data.get("contexts", {}).pop(name, None)
        if c.data.get("current-context") == name:
            c.data.pop("current-context")

    GBConfig().update(drop)
    _credentials().update(drop)
    reset_cache()
    click.echo(f'Deleted context "{name}".')


@cli.command("view")
@click.argument("name", required=False)
def view(name):
    """Show a context's server and cached deployment config."""
    if name:
        _require(name)
    try:
        ctx = _resolve(name)
        entry = saved_contexts().get(ctx.name, {})
        doc = {
            "name": ctx.name,
            "server": ctx.server,
            "deployment_config": ctx.config.model_dump(exclude_none=True),
        }
        for key in ("fetched_at", "source"):
            if key in (entry.get("deployment_config") or {}):
                doc[key] = entry["deployment_config"][key]
    except ContextError as e:
        _fail(e)
    click.echo(yaml.safe_dump(doc, sort_keys=False).rstrip())


@cli.command("refresh")
@click.argument("name", required=False)
def refresh(name):
    """Fetch a context's deployment config from its server again."""
    if name:
        _require(name)
    try:
        ctx = _resolve(name)
        if ctx.kind == KIND_IMPLICIT:
            click.echo(
                "The implicit local context is never cached; nothing to refresh."
            )
            return
        ctx.refresh(persist=True)
    except ContextError as e:
        _fail(e)
    click.echo(f'Refreshed context "{ctx.name}" from {ctx.server}.')


def _resolve(name):
    from gbcli.utils.context import set_cli_context

    if name:
        set_cli_context(name)
    return active_context()
