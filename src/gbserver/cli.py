#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""The entrypoint and CLI interface root command."""

import importlib
import os
import traceback
from pathlib import Path
from typing import List, Optional, Self

import click

from gbserver.storage import singleton_storage
from gbserver.types.constants import (
    CONTEXT_SETTINGS,
    DEFAULT_DIR_PERMS,
    DEFAULT_LOG_LEVEL,
    ENV_VAR_GBSERVER_ADMIN_TABLE_PREFIX,
    GBSERVER_LOG_RECORD_MAX_CHARS,
)
from gbserver.types.context import CliEnvironment, pass_environment
from gbserver.utils.logger import configure_logging, get_logger
from gbserver.utils.unwrap_errors import escape_for_one_record

logger = get_logger(__name__)


class GraniteBuildServerCLI(click.Group):
    """
    The root command class.
    This find the other sub-commands dynamically.
    """

    def list_commands(self: Self, ctx: click.Context) -> List[str]:
        rv = []
        command_folder = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "commands")
        )
        for filename in os.listdir(command_folder):
            if filename.endswith(".py") and filename.startswith("command_"):
                cmd = filename[8:-3]
                cmd = cmd.replace("_", "-")
                rv.append(cmd)
        rv.sort()
        return rv

    def get_command(
        self: Self, ctx: click.Context, cmd_name: str
    ) -> Optional[click.Command]:
        try:
            cmd_name = cmd_name.replace("-", "_")
            mod = importlib.import_module(f"gbserver.commands.command_{cmd_name}")
        except ImportError as e:
            logger.error(
                "%s",
                escape_for_one_record(
                    traceback.format_exc(), GBSERVER_LOG_RECORD_MAX_CHARS
                ),
            )
            logger.error(e)
            return None
        return mod.cli


# Long-running server components: they run only in a deployment or under
# `gbserver standalone` (which passes the mode down), so a missing mode is a
# misconfiguration, not a request for standalone. Not rest-server-worker: it
# only re-runs this init in each REST worker, which inherits rest-server's env.
_SERVER_COMPONENTS = {
    "rest-server",
    "build-watch",
    "build-runner",
    "lineage-watch",
    "lineage-indexer",
}


def _require_explicit_mode() -> None:
    """Refuse to start a server component whose mode nothing names."""
    ctx = click.get_current_context()
    if ctx.invoked_subcommand not in _SERVER_COMPONENTS or "--help" in ctx.args:
        return
    from gbserver.types.deployment import mode_is_explicit

    if not mode_is_explicit():
        raise click.UsageError(
            f"'gbserver {ctx.invoked_subcommand}' needs an explicit mode: set "
            "GBSERVER_MODE=shared (or standalone), or use 'gbserver standalone'."
        )


def _require_shared_settings() -> None:
    """Refuse to run a shared server on standalone defaults (e.g. the SQL schema),
    and warn about the expected settings it leaves at them."""
    subcommand = click.get_current_context().invoked_subcommand
    if subcommand == "standalone":
        return  # it forces standalone mode itself
    from gbserver.types import constants
    from gbserver.types.deployment import (
        defaulted_shared_settings,
        missing_shared_settings,
    )

    missing = missing_shared_settings(constants.DEPLOYMENT_SETTINGS)
    if missing:
        raise click.UsageError(
            f"Shared mode requires {', '.join(missing)} (env var, or a "
            "GBSERVER_DEPLOYMENT_CONFIG file)."
        )
    if subcommand in _SERVER_COMPONENTS:  # not for one-off admin commands
        defaulted = defaulted_shared_settings(constants.DEPLOYMENT_SETTINGS)
        for name, value in defaulted.items():
            logger.warning("Shared mode: %s is unset; using %r.", name, value)


@click.command(cls=GraniteBuildServerCLI, context_settings=CONTEXT_SETTINGS)
@click.option(
    "--log-level",
    default=DEFAULT_LOG_LEVEL.lower(),
    type=click.Choice(["debug", "info", "warning", "error", "critical"]),
    help="Set the logging level",
)
@click.option(
    "--log-file",
    default="",
    type=str,
    help="Path to a file where logs will be saved.",
)
@click.option(
    "--gb-admin-table-prefix",
    default=None,
    type=str,
    help="A common prefix to use for the admin table names - used primarily for testing.",
)
@click.option(
    "--server-runtime-config",
    type=click.Path(exists=True, file_okay=True, dir_okay=False, path_type=Path),
    help="Path to a server runtime config file",
)
@pass_environment
def gbserver(
    ctx: CliEnvironment,
    log_level: str,
    log_file: str,
    gb_admin_table_prefix: str,
    server_runtime_config: Optional[Path],
):
    """Granite.Build command line interface."""
    # NOTE: The server_runtime_config flag here is a placeholder to avoid click parsing errors.
    # We process server_runtime_config earlier in the gbserverenvconfig.py
    ctx.log_level = log_level.lower()
    if log_file != "":
        ctx.log_path = Path(log_file).resolve()
        ctx.log_path.parent.mkdir(mode=DEFAULT_DIR_PERMS, parents=True, exist_ok=True)
    configure_logging(
        level=ctx.log_level,
        log_file=str(ctx.log_path) if ctx.log_path is not None else None,
    )

    # Install low-level transport retries (aiohttp DNS + kubernetes_asyncio
    # requests) so build runs survive transient connection blips in our
    # clusters without per-call-site retry logic. Idempotent; runs before any
    # subcommand issues request traffic.
    from gbserver.resilience.transport_retry import install_transport_retries

    install_transport_retries()

    # Process-level standalone setup (env defaults -> constants reload -> sqlite
    # storage factory -> standalone space access manager). Click invokes this root
    # group callback before any subcommand, so a single call here covers all
    # current and future commands. No-op outside STANDALONE; idempotent within it.
    # command_standalone makes its own call with the space_dir it alone knows.
    from gbserver.commands.utils import check_and_init_for_standalone
    from gbserver.types.deployment import warn_legacy_gb_environment

    warn_legacy_gb_environment()
    _require_explicit_mode()  # before any standalone setup
    check_and_init_for_standalone()
    _require_shared_settings()

    if gb_admin_table_prefix is not None:
        logger.warning(
            "Global admin table name prefix set to '%s'!!!", gb_admin_table_prefix
        )
        # The environment variable is passed to a child process
        os.environ[ENV_VAR_GBSERVER_ADMIN_TABLE_PREFIX] = gb_admin_table_prefix
        singleton_storage.set_storage_prefix(gb_admin_table_prefix)
