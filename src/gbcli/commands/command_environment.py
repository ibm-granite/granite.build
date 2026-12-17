# SPDX-License-Identifier: Apache-2.0

"""``gb environment``: generate compute environment files and manage them in a space.

"Environment" here is a *compute* environment (an ``environment.yaml`` that
builds reference by ``environment_uri``), not the gb deployment mode
(``GB_ENVIRONMENT``).

``generate`` runs locally. ``create``, ``remove``, ``list`` and ``describe``
go through gbserver and support spaces stored in a directory (``file://``) or
in the gb_spaces table (``db://``); a git-backed space's environments are
committed to its repository instead.
"""

import json
from typing import Any, Dict, List

import click

from gbcli.client.client import GBClient
from gbcli.commands.common_options import common_options, enforce_version_check
from gbcli.services.service_environment import EnvironmentServiceError
from gbcli.utils.context import cli_config
from gbcli.utils.gbcredentials import get_user_token
from gbcli.utils.generateutil import GenerateError, write_generated
from gbcli.utils.utils import render_plain, render_pretty

_PATH_HELP = (
    "Environment path in the space, e.g. skypilot/aws/my-cluster"
    " (stored at environments/<path>/environment.yaml); a"
    " space://environments/... URI is accepted too."
)


def _space_option(f):
    """``--space``: the space (default space when omitted).

    Args:
        f: The command function.

    Returns:
        It, with the option added.
    """
    return click.option(
        "--space",
        default=None,
        help="Space name. Uses the default space if not specified.",
    )(f)


def _action_format_option(f):
    """``--format simple|json`` for commands that change something.

    Args:
        f: The command function.

    Returns:
        It, with the option added.
    """
    return click.option(
        "--format",
        "out_format",
        default="simple",
        type=click.Choice(["simple", "json"], case_sensitive=True),
        help="Output format: simple (default), json",
    )(f)


@click.group("environment")
@click.pass_context
def cli(ctx):
    """Work with compute environments (environment.yaml)."""


@cli.command()
@click.pass_context
@click.option(
    "--filename",
    "-f",
    "--template",
    "-t",
    "filename",
    required=True,
    type=click.Path(exists=True, readable=True, dir_okay=False),
    help="Environment template: a yaml file with $${NAME} parameter placeholders (any file name). -t/--template is an alias.",
)
@click.option(
    "--param-file",
    "param_files",
    multiple=True,
    type=click.Path(exists=True, readable=True, dir_okay=False),
    help="Parameters file layered over the template's environment-parameters.yaml; repeat to add layers, later ones win.",
)
@click.option(
    "--param",
    "params",
    multiple=True,
    help="Parameter override ('name=value', dot notation nests); applied last. Repeat for more.",
)
@click.option(
    "--output",
    "-o",
    type=click.Path(dir_okay=False),
    help="Write the environment.yaml here (mode 600) instead of stdout.",
)
@click.option(
    "--overwrite", is_flag=True, default=False, help="Replace an existing --output."
)
@click.option(
    "--create",
    "create_in_space",
    is_flag=True,
    default=False,
    help="Then create the written --output in a space at --path (as 'gb environment create').",
)
@click.option("--path", "env_path", default=None, help=f"With --create: {_PATH_HELP}")
@_space_option
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="With --create: replace an environment already at --path.",
)
@_action_format_option
@common_options
def generate(
    ctx,
    filename: str,
    param_files: tuple,
    params: tuple,
    output: str,
    overwrite: bool,
    create_in_space: bool,
    env_path: str,
    space: str,
    force: bool,
    out_format: str,
    skip_version_check: bool,
    quiet: bool,
):
    """Render an environment.yaml from a template and parameters.

    Runs locally (no server or login needed). The result is validated as an
    environment. Without --output it is written verbatim to stdout; messages
    go to stderr. With --create, the written file is then created in a space.
    """
    _check_create_options(ctx, create_in_space, output, env_path, space, force)
    try:
        text = GBClient.Environment("").generate(filename, param_files, params)
        if output:
            write_generated(text, output, [filename, *param_files], overwrite)
    except GenerateError as e:
        _fail(ctx, str(e))
    if create_in_space:
        _create(
            ctx,
            output,
            env_path,
            space,
            force,
            False,
            out_format,
            quiet,
            skip_version_check,
        )
        return
    _echo_generated(text, output, out_format, quiet)


@cli.command()
@click.pass_context
@click.option(
    "--filename",
    "-f",
    required=True,
    type=click.Path(exists=True, readable=True, dir_okay=False),
    help="The environment.yaml to add (any file name).",
)
@click.option("--path", "env_path", required=True, help=_PATH_HELP)
@_space_option
@click.option(
    "--force",
    is_flag=True,
    default=False,
    help="Replace an environment already at --path.",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Run every check on the server; change nothing.",
)
@_action_format_option
@common_options
def create(
    ctx,
    filename: str,
    env_path: str,
    space: str,
    force: bool,
    dry_run: bool,
    out_format: str,
    skip_version_check: bool,
    quiet: bool,
):
    """Create an environment in a space from an environment.yaml file.

    Fails if --path is already used in the space (unless --force), if another
    environment of the space has the same name, or if --path would nest with
    another environment. Overriding an inherited (base_uris) environment at
    the same path is allowed, with a warning.
    """
    _create(
        ctx,
        filename,
        env_path,
        space,
        force,
        dry_run,
        out_format,
        quiet,
        skip_version_check,
    )


@cli.command()
@click.pass_context
@click.option("--path", "env_path", required=True, help=_PATH_HELP)
@_space_option
@click.option(
    "--recursive",
    is_flag=True,
    default=False,
    help="Also remove the environment directory's other files (e.g. environment-scoped steps/).",
)
@click.option(
    "--yes", "-y", is_flag=True, default=False, help="Do not ask for confirmation."
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Run every check on the server; change nothing.",
)
@_action_format_option
@common_options
def remove(
    ctx,
    env_path: str,
    space: str,
    recursive: bool,
    yes: bool,
    dry_run: bool,
    out_format: str,
    skip_version_check: bool,
    quiet: bool,
):
    """Remove an environment from a space.

    Only the space's own environments can be removed; inherited (base_uris)
    ones are not owned by the space.
    """
    _version_check(ctx, skip_version_check)
    if not (yes or dry_run):
        click.confirm(
            f"Remove environment {env_path!r} from the space?", abort=True, err=True
        )
    try:
        result = GBClient.Environment(get_user_token()).remove(
            env_path, space, recursive, dry_run
        )
    except EnvironmentServiceError as e:
        _fail(ctx, str(e))
    _echo_change(result, "removed", out_format, quiet)


@cli.command("list")
@click.pass_context
@_space_option
@click.option(
    "--all",
    "include_inherited",
    is_flag=True,
    default=False,
    help="Also list environments inherited from the space's base_uris.",
)
@click.option(
    "--format",
    "out_format",
    default="plain",
    type=click.Choice(["plain", "pretty", "json"], case_sensitive=True),
    help="Output format: plain (default, borderless), pretty (bordered), json",
)
@common_options
def list_environments(
    ctx,
    space: str,
    include_inherited: bool,
    out_format: str,
    skip_version_check: bool,
    quiet: bool,
):
    """List the environments of a space."""
    _version_check(ctx, skip_version_check)
    try:
        result = GBClient.Environment(get_user_token()).list(space, include_inherited)
    except EnvironmentServiceError as e:
        _fail(ctx, str(e))
    if out_format == "json":
        click.echo(json.dumps(result))
        return
    _echo_environment_table(result, include_inherited, out_format)


@cli.command()
@click.pass_context
@click.option("--path", "env_path", required=True, help=_PATH_HELP)
@_space_option
@click.option(
    "--format",
    "out_format",
    default="yaml",
    type=click.Choice(["yaml", "json"], case_sensitive=True),
    help="Output format: yaml (default: the environment.yaml), json",
)
@common_options
def describe(
    ctx,
    env_path: str,
    space: str,
    out_format: str,
    skip_version_check: bool,
    quiet: bool,
):
    """Show the environment.yaml a space resolves --path to, and where it comes from."""
    _version_check(ctx, skip_version_check)
    try:
        result = GBClient.Environment(get_user_token()).describe(env_path, space)
    except EnvironmentServiceError as e:
        _fail(ctx, str(e))
    if out_format == "json":
        click.echo(json.dumps(result))
        return
    if not quiet:
        click.echo(f"# {result.get('path')} (from {result.get('source')})", err=True)
    click.echo(result.get("content", ""), nl=False)


def _create(
    ctx,
    filename,
    env_path,
    space,
    force,
    dry_run,
    out_format,
    quiet,
    skip_version_check,
) -> None:
    """Run ``gb environment create`` (shared with ``generate --create``).

    Args:
        ctx: The click context (exited with 1 on failure).
        filename: The environment.yaml to upload.
        env_path: Where in the space.
        space: The space, or None for the default.
        force: Replace an environment already at ``env_path``.
        dry_run: Check only.
        out_format: ``simple`` or ``json``.
        quiet: Print only the URI.
        skip_version_check: Skip the client version gate.
    """
    _version_check(ctx, skip_version_check)
    try:
        result = GBClient.Environment(get_user_token()).create(
            filename, env_path, space, force, dry_run
        )
    except (EnvironmentServiceError, GenerateError) as e:
        _fail(ctx, str(e))
    _echo_change(
        result, "replaced" if result.get("replaced") else "created", out_format, quiet
    )


def _check_create_options(ctx, create_in_space, output, env_path, space, force) -> None:
    """Exit 1 on ``generate`` options that do not fit together.

    ``--create`` needs ``--output`` (the file it uploads) and ``--path``;
    ``--path``, ``--space`` and ``--force`` only mean something with ``--create``.

    Args:
        ctx: The click context.
        create_in_space: ``--create``.
        output: ``--output``.
        env_path: ``--path``.
        space: ``--space``.
        force: ``--force``.
    """
    if create_in_space and not (output and env_path):
        _fail(ctx, "--create needs --output (the file to upload) and --path")
    given = [
        name
        for name, value in (
            ("--path", env_path),
            ("--space", space),
            ("--force", force),
        )
        if value
    ]
    if given and not create_in_space:
        _fail(ctx, f"{', '.join(given)}: only used with --create")


def _version_check(ctx, skip_version_check: bool) -> None:
    """The version gate of gbserver-backed commands, as `gb build start` runs it:
    only for a GitHub-backed server (skipped in standalone).

    Args:
        ctx: The click context (exited on a mandatory upgrade).
        skip_version_check: Skip the gate.
    """
    if cli_config().has_github:
        enforce_version_check(ctx, skip_version_check)


def _fail(ctx, message: str) -> None:
    """Report an error on stderr and exit 1.

    Args:
        ctx: The click context.
        message: The error, shown after "❌".
    """
    click.echo(f"❌ {message}", err=True)
    ctx.exit(1)


def _echo_change(
    result: Dict[str, Any], verb: str, out_format: str, quiet: bool
) -> None:
    """Report a create/remove: warnings on stderr, then the outcome.

    Args:
        result: The server's answer (``uri``, ``dry_run``, ``warnings``, ...).
        verb: What was done, e.g. "created".
        out_format: ``simple`` or ``json``.
        quiet: Only print the environment URI (simple format).
    """
    if out_format == "json":
        click.echo(json.dumps(result))
        return
    for warning in result.get("warnings") or []:
        click.echo(f"⚠️  {warning}", err=True)
    uri = result.get("uri", "")
    if quiet:
        click.echo(uri)
    elif result.get("dry_run"):
        click.echo(f"✅ dry run: {uri} would be {verb}; nothing changed")
    else:
        click.echo(f"✅ {verb} {uri}")


def _echo_environment_table(
    result: Dict[str, Any], include_inherited: bool, out_format: str
) -> None:
    """Print ``gb environment list`` as a plain or pretty table.

    Args:
        result: The server's answer (``environments``, ``unscanned_base_uris``).
        include_inherited: Add the SOURCE and SHADOWED columns.
        out_format: ``plain`` or ``pretty``.
    """
    headers = ["PATH", "NAME", "TYPE", "SUBTYPE"]
    if include_inherited:
        headers += ["SOURCE", "SHADOWED"]
    rows: List[List[Any]] = []
    for env in result.get("environments", []):
        row = [
            env.get("path"),
            env.get("name") or "",
            env.get("type") or "",
            env.get("subtype") or "",
        ]
        if include_inherited:
            row += [env.get("source"), "yes" if env.get("shadowed") else ""]
        rows.append(row)
    if out_format == "pretty":
        render_pretty(rows, headers)
    else:
        click.echo(render_plain(rows, headers))
    for entry in result.get("unscanned_base_uris") or []:
        click.echo(f"⚠️  base_uri not scanned (remote): {entry}", err=True)


def _echo_generated(text: str, output: str, out_format: str, quiet: bool) -> None:
    """Report a generated environment: its content, or where it was written.

    Args:
        text: The generated environment.yaml.
        output: Where it was written, or None/empty for stdout.
        out_format: ``simple`` or ``json``.
        quiet: Suppress the "wrote" note.
    """
    if out_format == "json":
        payload = {"output": output} if output else {"environment": text}
        click.echo(json.dumps(payload))
    elif not output:
        click.echo(text, nl=False)
    elif not quiet:
        click.echo(f"✅ wrote {output}", err=True)
