#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0


import os
import traceback
from pathlib import Path
from typing import List, Optional

import click

from gbserver.asset.assetstore import Assetstore
from gbserver.buildwatcher.buildwatcher import BuildWatcher
from gbserver.types import constants
from gbserver.types.constants import ENV_VAR_DEFAULT_GITHUB_TOKEN, GBSERVER_GITHUB_TOKEN
from gbserver.types.context import CliEnvironment, pass_environment
from gbserver.utils.logger import get_logger

logger = get_logger(__name__)


def job_runner_problems() -> List[str]:
    """What keeps job build runners from launching; checked before watching."""
    problems = []
    if not constants.BUILDRUNNERJOB_IMAGE_OVERRIDE:
        problems.append(
            "no build-runner image: set GBSERVER_BUILDRUNNERJOB_IMAGE_OVERRIDE "
            "or GBSERVER_IMAGE_REPOSITORY"
        )
    template = Path(constants.DEPLOYMENT_SETTINGS.buildwatcher_deployment_yaml)
    if not template.resolve().is_file():
        problems.append(
            f"no build-runner template at '{template.resolve()}' "
            "(GBSERVER_BUILDWATCHER_DEPLOYMENT_YAML)"
        )
    return problems


@click.command()
@click.option(
    "--gh-token",
    default=GBSERVER_GITHUB_TOKEN,
    type=str,
    show_default=False,
    help=f"Set the token to use with GitHub. If not provided we will skip GitHub monitoring. Default is defined by {ENV_VAR_DEFAULT_GITHUB_TOKEN} env var.",
)
@click.option(
    "--config",
    required=False,
    type=click.Path(path_type=Path, exists=True, file_okay=True, dir_okay=False),
    default=None,
    help="Path to a config file.",
)
@click.option(
    "--watch/--no-watch",
    required=False,
    type=bool,
    default=True,
    help="Whether to watch the config file for changes.",
)
@click.option(
    "--asset_stores_dir",
    type=click.Path(exists=True),
    help="Path to asset stores config dir",
)
@pass_environment
def cli(
    ctx: CliEnvironment,
    gh_token: str,
    config: Optional[Path],
    watch: bool,
    asset_stores_dir: Path,
):
    """Start the pending build watcher/monitor."""
    if asset_stores_dir:
        logger.info("loading assets from path: %s", asset_stores_dir)
        Assetstore.load_assetstores_from_dir(Path(asset_stores_dir))
    build_watcher: Optional[BuildWatcher] = None
    try:
        logger.info("Starting build monitor")
        build_watcher = BuildWatcher(
            config_path=config,
            watch_for_config_changes=watch,
            gh_token=gh_token,
        )
        if build_watcher.config.buildrunner_type == "job":
            problems = job_runner_problems()
            if problems:
                raise click.UsageError("; ".join(problems))
        # Lineage recording runs in its own `gbserver lineage-watch` process/pod
        # (single-writer), not here — see command_lineage_watch.py.
        build_watcher.start_and_wait()
    except click.UsageError:
        raise
    except Exception as e:
        logger.error(traceback.format_exc())
        logger.error(f"Build monitor exception from start_and_wait(): {e}")
    finally:
        logger.warning("Build monitor stopped!")
        if build_watcher is not None:
            build_watcher.stop()
