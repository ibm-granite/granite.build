# SPDX-License-Identifier: Apache-2.0

"""`gb config`: list, select and manage contexts (kubectl-style)."""

import copy

import click
import yaml
from tabulate import tabulate

from gbcli.services import service_context
from gbcli.utils.context import ContextError


def _fail(e: Exception):
    click.echo(f"❌ Error: {e}", err=True)
    raise SystemExit(1)


@click.group("config")
def cli():
    """Manage contexts: which gbserver each command talks to."""
    service_context.ensure_migrated()


@cli.command("get-contexts")
def get_contexts():
    """List contexts (alias: list); '*' marks the current one."""
    rows = [
        [
            "*" if row["current"] else "",
            row["name"],
            row["server"] or "(implicit) local gbserver",
            row["deployment"],
            row["provider"],
        ]
        for row in service_context.list_contexts()
    ]
    click.echo(
        tabulate(rows, headers=["CURRENT", "NAME", "SERVER", "DEPLOYMENT", "PROVIDER"])
    )


@cli.command("current-context")
def current_context():
    """Print the current context's name (alias: status)."""
    click.echo(service_context.current_context())


def _alias(command: click.Command, name: str) -> None:
    """Register ``command`` under ``name`` too, hidden from --help.

    Args:
        command: The command to alias.
        name: The alias.
    """
    alias = copy.copy(command)
    alias.hidden = True
    cli.add_command(alias, name)


# `list` and `status` match the other gb groups; the kubectl-style names stay.
_alias(get_contexts, "list")
_alias(current_context, "status")


@cli.command("use-context")
@click.argument("name")
def use_context(name):
    """Make NAME the current context."""
    try:
        service_context.use_context(name)
    except ContextError as e:
        _fail(e)
    click.echo(f'Switched to context "{name}".')


@cli.command("rename-context")
@click.argument("old")
@click.argument("new")
def rename_context(old, new):
    """Rename a saved context; its credentials and space cache move with it."""
    try:
        service_context.rename_context(old, new)
    except ContextError as e:
        _fail(e)
    click.echo(f'Renamed context "{old}" to "{new}".')


@cli.command("delete-context")
@click.argument("name")
def delete_context(name):
    """Remove a saved context, its credentials and its space cache."""
    try:
        service_context.delete_context(name)
    except ContextError as e:
        _fail(e)
    click.echo(f'Deleted context "{name}".')


@cli.command("view")
@click.argument("name", required=False)
def view(name):
    """Show a context's server and cached deployment config."""
    try:
        doc = service_context.describe_context(name)
    except ContextError as e:
        _fail(e)
    click.echo(yaml.safe_dump(doc, sort_keys=False).rstrip())


@cli.command("refresh")
@click.argument("name", required=False)
def refresh(name):
    """Fetch a context's deployment config from its server again."""
    try:
        ctx = service_context.refresh_context(name)
    except ContextError as e:
        _fail(e)
    if ctx is None:
        click.echo(
            "This context isn't saved (the implicit local one, or GBSERVER_HOST), "
            "so there is nothing to refresh."
        )
    else:
        click.echo(f'Refreshed context "{ctx.name}" from {ctx.server}.')
