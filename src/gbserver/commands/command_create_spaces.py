#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0


from pathlib import Path
from typing import List, Optional, cast

import click
import yaml
from pydantic import BaseModel

from gbserver.spaces.db_space import check_own_space_uri, is_db_uri
from gbserver.spaces.local_secrets_isolation import check_local_secrets_collision
from gbserver.spaces.repo_identity import same_repo
from gbserver.storage import singleton_storage
from gbserver.storage.stored_space import StoredSpace
from gbserver.types.constants import (
    GB_ENVIRONMENT,
    PUBLIC_SPACE_GIT_URI,
    PUBLIC_SPACE_NAME,
)
from gbserver.types.context import CliEnvironment, pass_environment
from gbserver.utils.logger import get_logger

logger = get_logger(__name__)

predefined_spaces = [
    StoredSpace(
        name=PUBLIC_SPACE_NAME,
        git_repo_uri=PUBLIC_SPACE_GIT_URI,
    ),
]


def _check_db_specs(spaces: List[StoredSpace]) -> None:
    """Refuse db:// specs that can't be served, before anything is changed.

    A db-backed space is served from its own snapshot, which only
    ``gbserver space-snapshot`` creates: the space_uri must name the row
    itself, and the row must have a snapshot.

    Raises:
        click.ClickException: For the first spec that can't be served.
    """
    for space in spaces:
        if not is_db_uri(space.space_uri):
            continue
        try:
            check_own_space_uri(space)
        except ValueError as e:
            raise click.ClickException(str(e)) from e
        if space.space is None or not space.space.archive:
            raise click.ClickException(
                f"space {space.name!r} has space_uri {space.space_uri} but no"
                " snapshot to serve; create it with `gbserver space-snapshot"
                f" --space-name {space.name}`"
            )


def _check_local_secrets_collisions(
    storage, spaces: List[StoredSpace], clear: bool = False
) -> None:
    """Refuse spaces that would share another space's default local secrets.

    Each space is checked against the spaces that stay registered (minus any
    being re-created under the same name) and the ones accepted before it here.

    Args:
        storage: The admin space storage.
        spaces: The spaces about to be added.

    Raises:
        LocalSecretsCollisionError: See check_local_secrets_collision().
    """
    names = {s.name for s in spaces}
    accepted = (
        []
        if clear
        else [
            s
            for s in cast(List[StoredSpace], storage.get_by_uuid(None) or [])
            if s.name not in names
        ]
    )
    for space in spaces:
        check_local_secrets_collision(space, accepted)
        accepted.append(space)


def _warn_on_resource_group_names(spaces: List[StoredSpace]) -> None:
    """Warn about a spec name the server won't use its id for.

    A spec's ``hf_default_resource_group_name`` is stored as given: the server
    uses the spec's id only while that name is the default group's name as the
    server derives it, and otherwise resolves the group again. Only warns,
    since this process's resource group suffix may not be the server's.

    Args:
        spaces: The spaces about to be added.
    """
    from gbcommon.uri.hf import HfURI

    for space in spaces:
        name = space.hf_default_resource_group_name
        derived = HfURI.space_name_to_resource_group_name(space.name)
        if space.hf_default_resource_group_id and name and name != derived:
            logger.warning(
                "Space '%s': hf_default_resource_group_name '%s' isn't the default "
                "group '%s' derived here; a server deriving the same won't use "
                "hf_default_resource_group_id.",
                space.name,
                name,
                derived,
            )


def _keep_db_snapshots(storage, spaces: List[StoredSpace]) -> List[StoredSpace]:
    """Carry registered rows' space_uri and snapshots over to specs re-creating them.

    A spec for the same repo (e.g. the predefined public space,
    PUBLIC_SPACE_GIT_URI) keeps a db-served row's space_uri and snapshots
    unless it sets its own, so re-running create-spaces neither moves the space
    back to git nor reaches git. Read before --clear/--replace drop the rows.

    Args:
        storage: The admin space storage.
        spaces: The spaces about to be added.

    Returns:
        The specs, with space_uri and snapshots carried over where they apply.
    """
    result = []
    for space in spaces:
        existing = storage.get_by_name(space.name)
        if (
            existing is not None
            and existing.space_uri
            and same_repo(existing.git_repo_uri, space.git_repo_uri)
        ):
            logger.info(
                "space %s is served from %s; keeping it", space.name, existing.space_uri
            )
            space = space.model_copy(
                update={
                    "space_uri": space.space_uri or existing.space_uri,
                    "space": space.space or existing.space,
                    "base_uris": space.base_uris or existing.base_uris,
                }
            )
        result.append(space)
    return result


class CLICreateSpacesConfig(BaseModel):
    spaces: List[StoredSpace]


@click.command()
@click.option(
    "--clear",
    is_flag=True,
    help="If set, clear the spaces table before adding the spaces",
)
@click.option("--force", is_flag=True, help="Force clearing of PROD tables")
@click.option(
    "--replace",
    is_flag=True,
    help="Replace by deleting the space if it already exists.",
)
@click.option(
    "--spaces-path",
    required=False,
    default=None,
    type=click.Path(path_type=Path, exists=True, file_okay=True, dir_okay=False),
    help="Path to YAML file defining the spaces to create",
)
@pass_environment
def cli(
    ctx: CliEnvironment,
    clear: bool,
    force: bool,
    replace: bool,
    spaces_path: Optional[Path],
):
    """Create the fixed/predefined spaces"""
    logger.info(
        "running with clear: %s force: %s replace: %s spaces: %s",
        clear,
        force,
        replace,
        spaces_path,
    )
    spaces_to_create = predefined_spaces
    if spaces_path is not None:
        assert spaces_path.is_file(), f"{spaces_path} is not a file"
        with open(spaces_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        space_config = CLICreateSpacesConfig.model_validate(data)
        logger.debug("space_config: %s", space_config)
        spaces_to_create = space_config.spaces

    logger.info("spaces to create: %s", spaces_to_create)

    storage = singleton_storage.get_admin_storage().space_storage
    _warn_on_resource_group_names(spaces_to_create)
    spaces_to_create = _keep_db_snapshots(storage, spaces_to_create)
    # Before --clear/--replace delete anything, so a refusal never leaves the
    # table emptied. PROD without --force keeps its rows: check against them.
    will_clear = clear and (force or GB_ENVIRONMENT.lower() != "prod")
    _check_db_specs(spaces_to_create)
    _check_local_secrets_collisions(storage, spaces_to_create, will_clear)
    if clear:
        if will_clear:
            logger.info("Deleting the space table")
            storage.delete_table()
        else:
            logger.info(
                "Skipped clearing of PROD space table.  Use --force to override"
            )

    logger.info("Check for existing spaces")
    for space in spaces_to_create:
        record = storage.get_by_name(space.name)
        if record is not None:
            if replace:
                logger.info("Removing pre-existing space %s", space.name)
                storage.delete(record.uuid)
            else:
                logger.info("Skipped clearing of pre-existing space %s", space.name)

    logger.info("Create all the spaces")
    storage.add(spaces_to_create)

    # Do this first so logging happens before the table below
    all_spaces = cast(List[StoredSpace], storage.get_by_uuid(None))

    fmt = "{:15s} {:s}"
    print("\n")
    print(fmt.format("Space", "Git Repo"))
    for space in all_spaces:
        assert isinstance(space, StoredSpace), "Not a StoredSpace"
        print(fmt.format(space.name, space.git_repo_uri))
