# SPDX-License-Identifier: Apache-2.0

import logging
import os
import shutil

from gbcli.utils.cli_config import (
    get_local_build_cache,
    get_local_gb_config,
)
from gbcli.utils.gh_auth import get_user
from gbcli.utils.gh_clone import get_forks
from gbcli.utils.spaceutil import resolve_space
from gbcli.utils.utils import remove_suffix

logger = logging.getLogger(__name__)


def remove_config():
    """
    locate config - remove if it exists
    """
    config_path = os.path.abspath(os.path.join(get_local_gb_config(), "config"))
    if os.path.exists(config_path):
        os.remove(config_path)
        return str(config_path)
    else:
        return str(config_path)


def remove_credentials():
    """
    locate credential - remove if it exists
    """
    credentials_path = os.path.abspath(
        os.path.join(get_local_gb_config(), "credentials")
    )
    if os.path.exists(credentials_path):
        os.remove(credentials_path)
        return str(credentials_path)
    else:
        return str(credentials_path)


def remove_legacy() -> list:
    """Drop pre-context sections that a context has already copied.

    Keeps ``user.github*``: GitHub tokens are still read from there. Returns the
    removed section names; raises ValueError when migration hasn't run.
    """
    from gbcli.utils.config_migration import LEGACY_SPACE_SECTIONS
    from gbcli.utils.gbcredentials import GBConfig, GBTomlConfig

    removed = []
    cfg = GBConfig()
    if not cfg.data.get("config_version"):
        raise ValueError(
            "this config has not been migrated to contexts yet; run any gb command first"
        )
    contexts = cfg.data.get("contexts", {})
    copied = {e.get("legacy_env") for e in contexts.values() if e.get("spaces")}

    def drop_spaces(c):
        for env, path in LEGACY_SPACE_SECTIONS.items():
            if env not in copied:
                continue
            parent = c.data
            for key in path[:-1]:
                parent = parent.get(key) if isinstance(parent, dict) else None
            if isinstance(parent, dict) and parent.pop(path[-1], None) is not None:
                removed.append(".".join(path))
        for root in ("gb", "staging", "dev"):  # prune emptied parents
            node = c.data.get(root)
            if isinstance(node, dict) and not any(node.values()):
                c.data.pop(root)

    cfg.update(drop_spaces)

    def drop_credentials(c):
        user = c.data.get("user")
        has_contexts = any(
            isinstance(v, dict) and v.get("provider")
            for v in c.data.get("contexts", {}).values()
        )
        if not isinstance(user, dict) or not has_contexts:
            return
        for key in ("sso", "gbserver", "default_provider"):
            if user.pop(key, None) is not None:
                removed.append(f"user.{key}")

    credentials_path = os.path.join(get_local_gb_config(), "credentials")
    if os.path.isfile(credentials_path):
        GBTomlConfig(credentials_path).update(drop_credentials)
    return removed


def remove_local_cache():
    """
    locate local cache - remove if it exists
    """

    cache_path = get_local_build_cache()
    if cache_path.is_dir():
        # future TODO: do not ignore errors, handle and communicate to the user
        shutil.rmtree(cache_path, ignore_errors=True)
        return str(cache_path)
    else:
        # return f"Error: Local cache at '{cache_path}' does not exist or is not a folder"
        # It's okay to treat the case when the path doesn't exist as a success
        return str(cache_path)


def remove_user_fork_from_default(github_token: str, callback=None):
    """
    find user repository forked from default space
    """
    user_name = get_user(github_token).login
    global_space = resolve_space(github_token, "default", callback=callback)
    space_repo = global_space.get("git_repo_uri")
    if not space_repo:
        return f"Error: Space 'default' not found in available spaces."

    space_org, space_name = space_repo.split("/")[3:]
    space_name = remove_suffix(space_name, ".git")

    fork_name = None
    space_forks, next_page = get_forks(github_token, space_org, space_name)
    while next_page != None and next_page.get("url") != None:
        next_page_forks, next_page = get_forks(
            github_token,
            space_org,
            space_name,
            next_page_url=next_page.get("url"),
        )
        space_forks = space_forks + next_page_forks

    for fork in space_forks:
        if fork["owner"]["login"] == user_name:
            fork_name = fork["full_name"]

    if not fork_name:
        return f"Error: No forks found for default space '{space_name}' that were created by you"

    return fork_name
