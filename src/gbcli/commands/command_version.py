# SPDX-License-Identifier: Apache-2.0

import json
import sys
from typing import Dict

import click

from gbcli.client.client import GBClient
from gbcli.commands.command_auth import str_exc_chain
from gbcli.commands.common_options import context_option
from gbcli.utils import versionutil
from gbcli.utils.context import active_context_or_exit, server_connection_hint
from gbcli.utils.gbcredentials import get_user_token
from gbcli.utils.gbserver_errors import relogin_hint
from gbcli.utils.versionutil import get_current_version


def _version_error_message(callback_args: Dict) -> str:
    """The message `gb version` shows for an "error" event from make_gbserver_call.

    Branches on ``kind`` rather than on the reason's text (see make_gbserver_call).
    """
    kind = callback_args.get("kind")
    reason = callback_args.get("reason") or ""
    if kind == "auth":
        return f"The server rejected your credentials. {relogin_hint()}"
    if kind == "connection":
        return f"Unable to connect to the server. {server_connection_hint()}"
    # A timeout, or the server answered with an error: say what happened rather
    # than blaming the connection.
    return reason or "The server request failed."


@click.command()
@context_option
@click.pass_context
@click.option(
    "--check-updates",
    is_flag=True,
    default=False,
    help="Perform version check.",
)
@click.option(
    "--client",
    is_flag=True,
    default=False,
    help="Display only the client version.",
)
@click.option(
    "--format",
    default="simple",
    type=click.Choice(["simple", "json"], case_sensitive=True),
    help="Response format: simple (default), json",
)
@click.option(
    "--quiet",
    "-q",
    is_flag=True,
    default=False,
    help="Enables quiet mode.",
)
def cli(ctx, check_updates, client, format, quiet):
    """Show client version"""

    if format == "json":
        quiet = True

    erase_sequence = "\r\033[K"

    if check_updates:
        result = versionutil.evaluate_version_status()
        if result.status is versionutil.VersionStatus.BELOW_FLOOR:
            # Below the min-supported floor: mandatory upgrade, non-zero exit.
            click.echo(result.message, err=True)
            ctx.exit(1)  # Exit with a non-zero status
        elif result.status is versionutil.VersionStatus.OUTDATED_WARN:
            # A newer version exists but we're still supported: notify, exit 0.
            click.echo(result.message, err=True)
        elif result.status is versionutil.VersionStatus.UNKNOWN:
            # The check couldn't complete (offline, rate-limited, unparseable version).
            # An explicit --check-updates shouldn't claim "up to date" when it verified
            # nothing; say so on stderr and still exit 0 (best-effort, not a failure).
            click.echo(
                f"Could not verify whether {get_current_version('granite.build')} is the "
                "latest version (version check unavailable).",
                err=True,
            )
        else:
            click.echo(
                f"The current client version ({get_current_version('granite.build')}) is up to date."
            )
    else:
        client_version = get_current_version("granite.build")
        gbserver_version = None

        if not client:

            def echo_callback(callback_event: str, callback_args: Dict):
                if callback_event == "error":
                    click.echo(
                        f"{erase_sequence}{_version_error_message(callback_args)}",
                        err=True,
                    )
                    sys.exit(1)  # Exit with a non-zero status
                elif callback_event == "fetching_server_version":
                    click.echo("Fetching server version...", nl=False)
                else:
                    pass  # Ignore unknown events

            try:
                version_client = GBClient.Version(get_user_token())

                gbserver_version = version_client.get_gbserver_version(
                    quiet, callback=echo_callback
                )
            except Exception as e:
                click.echo(str_exc_chain(e), err=True)
                ctx.exit(1)  # Exit with a non-zero status

        if format == "simple":
            click.echo(f"{erase_sequence}Client Version: {client_version}")
            if gbserver_version:
                click.echo(
                    f"Server Version: {active_context_or_exit().name} @{gbserver_version}"
                )
        else:
            client_version_scheme = client_version.split(".")
            version_obj = {
                "clientVersion": {
                    "major": client_version_scheme[0],
                    "minor": client_version_scheme[1],
                    "patch": client_version_scheme[2],
                }
            }
            if gbserver_version:
                version_obj["serverVersion"] = {"gitCommit": gbserver_version}

            click.echo(json.dumps(version_obj, indent=4))
