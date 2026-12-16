#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Where a ``/files/{environment}/{folder}`` folder lives, and who may read it.

That is the site's convention, so a ``FolderResolver`` plugin supplies it,
registered in ``gbserver.environment_files_resolvers`` under the environment's name
(``GBSERVER_FILES_ENVIRONMENT``)::

    [project.entry-points."gbserver.environment_files_resolvers"]
    my-cluster = "my_package.files:MyClusterFolderResolver"

Without one, the base ``FolderResolver`` resolves nothing: every folder is
the uniform 404.
"""

from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Dict, Optional, Set, Type

from gbcommon.plugins import (
    GROUP_ENVIRONMENT_FILES_RESOLVERS,
    PluginRegistrar,
    keys_by_name,
    rebuild_registry,
)
from gbserver.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class FolderLocation:
    """A resolved folder.

    * ``base`` — ``root`` must stay under it, also after symlinks resolve.
    * ``root`` — the folder; request paths are relative to it.
    * ``group`` — the POSIX group whose members may read it.
    """

    base: PurePosixPath
    root: PurePosixPath
    group: str


class FolderResolver:
    """Maps a folder name to its ``FolderLocation``; this base maps none.

    Subclasses are constructed with no arguments. ``resolve`` runs on every
    request, before authorization, with a name that passed the API's charset
    check: keep it cheap and don't touch the environment. Return ``None`` for a
    folder the environment doesn't serve; callers see the same 404 as for a
    non-member.
    """

    def resolve(  # pylint: disable=unused-argument
        self, environment: str, folder: str
    ) -> Optional[FolderLocation]:
        return None


# Environment name -> resolver class, filled from the entry-point group.
folder_resolver_types: Dict[str, Type[FolderResolver]] = {}
_loaded = False
# Environments already warned about having no resolver.
_warned_unresolved: Set[str] = set()


def load_folder_resolvers(force: bool = False) -> None:
    """Fill ``folder_resolver_types`` from the plugins, once unless ``force``."""
    global _loaded  # pylint: disable=global-statement
    if _loaded and not force:
        return
    registrar = PluginRegistrar(
        folder_resolver_types, "files folder resolver", keys_by_name
    )
    rebuild_registry(
        folder_resolver_types,
        lambda: registrar.discover(GROUP_ENVIRONMENT_FILES_RESOLVERS, FolderResolver),
    )
    _loaded = True


def get_folder_resolver(environment: str) -> FolderResolver:
    """The resolver registered for ``environment``, else the base one."""
    load_folder_resolvers()
    cls = folder_resolver_types.get(environment) or folder_resolver_types.get(
        environment.lower()
    )
    if cls is None:
        # Every request is the uniform 404, so tell the operator why, once.
        if environment not in _warned_unresolved:
            _warned_unresolved.add(environment)
            logger.warning(
                "no %s plugin is registered for /files environment %r; "
                "no folder resolves",
                GROUP_ENVIRONMENT_FILES_RESOLVERS,
                environment,
            )
        cls = FolderResolver
    return cls()


__all__ = [
    "FolderLocation",
    "FolderResolver",
    "folder_resolver_types",
    "get_folder_resolver",
    "load_folder_resolvers",
]
