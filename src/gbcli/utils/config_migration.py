# SPDX-License-Identifier: Apache-2.0

"""One-time migration of a pre-context ``~/.gbcli`` into contexts.

Runs offline, once per config dir (marked by ``config_version``). Legacy
sections are *copied*, never moved, so an older gb keeps working on the same
files; ``gb cleanup --legacy`` removes them later.
"""

import copy
import os
import sys
from typing import Dict, List, Optional

# Legacy space-cache section per legacy env (GBEnvConfig.config_spaces).
LEGACY_SPACE_SECTIONS: Dict[str, List[str]] = {
    "PROD": ["gb", "spaces"],
    "STAGING": ["staging", "gb", "spaces"],
    "DEV": ["dev", "gb", "spaces"],
}
LEGACY_CONFIG_ROOTS = ("gb", "staging", "dev")


def _dig(data: dict, path: List[str]) -> Optional[dict]:
    node: object = data
    for key in path:
        node = node.get(key) if isinstance(node, dict) else None
    return node if isinstance(node, dict) else None


def _credentials():
    from gbcli.utils.cli_config import get_local_gb_config
    from gbcli.utils.gbcredentials import GBTomlConfig

    # GBTomlConfig, not GBCredentials: the latter resolves the active context.
    return GBTomlConfig(os.path.join(get_local_gb_config(), "credentials"))


def legacy_space_envs(cfg_data: dict) -> List[str]:
    return [env for env, path in LEGACY_SPACE_SECTIONS.items() if _dig(cfg_data, path)]


def legacy_deployed_user(cfg=None) -> bool:
    """Whether a pre-context gb used a deployed (non-standalone) server here."""
    from gbcli.utils.gbcredentials import GBConfig

    cfg = cfg if cfg is not None else GBConfig()
    if cfg.data.get("config_version"):
        return False
    if legacy_space_envs(cfg.data):
        return True
    try:
        user = _credentials().data.get("user")
    except Exception:  # unreadable credentials: nothing to migrate from
        return False
    if not isinstance(user, dict):
        return False
    return any(k in user for k in ("github", "github_com", "sso")) or user.get(
        "default_provider"
    ) in ("github", "sso")


def _normalize_profiles(spaces: dict) -> dict:
    profiles = spaces.get("profiles")
    if isinstance(profiles, dict):  # pre-array form
        spaces["profiles"] = [{"name": "default", "profile": profiles}]
    return spaces


def migrate_if_needed() -> List[str]:
    """Create contexts from legacy sections once; returns the names created."""
    from gbcli.utils.context import (
        CONFIG_VERSION,
        ContextError,
        _legacy_env_name,
        _now,
        legacy_server_url,
    )
    from gbcli.utils.gbcredentials import GBConfig

    cfg = GBConfig()
    if cfg.data.get("config_version") or not legacy_deployed_user(cfg):
        return []

    try:
        selected = _legacy_env_name(os.environ.get("GB_ENVIRONMENT"))
    except ContextError:
        selected = None
    envs = legacy_space_envs(cfg.data)
    if selected in LEGACY_SPACE_SECTIONS and selected not in envs:
        envs.append(selected)
    if not envs:
        envs = ["PROD"]  # credentials only: the old default deployment
    servers = {env: legacy_server_url(env) for env in envs}
    envs = [env for env in envs if servers[env]]
    if not envs:
        return []  # no URL source: selection fails closed with a login hint

    if selected in envs:
        current = selected
    else:
        current = "PROD" if "PROD" in envs else envs[0]

    def apply_config(c):
        contexts = c.data.setdefault("contexts", {})
        for env in envs:
            entry = contexts.setdefault(env.lower(), {})
            entry.setdefault("server", servers[env])
            entry.setdefault("created_at", _now())
            entry["legacy_env"] = env
            spaces = _dig(c.data, LEGACY_SPACE_SECTIONS[env])
            if spaces and "spaces" not in entry:
                entry["spaces"] = _normalize_profiles(copy.deepcopy(spaces))
        c.data.setdefault("current-context", current.lower())
        c.data["config_version"] = CONFIG_VERSION

    cfg.update(apply_config)

    def apply_credentials(c):
        user = c.data.get("user")
        if not isinstance(user, dict):
            return
        target = c.data.setdefault("contexts", {}).setdefault(current.lower(), {})
        target.setdefault("provider", user.get("default_provider") or "github")
        for sub, legacy_key in (("sso", "sso"), ("gbserver", "gbserver")):
            if isinstance(user.get(legacy_key), dict) and sub not in target:
                target[sub] = copy.deepcopy(user[legacy_key])

    try:
        _credentials().update(apply_credentials)
    except Exception as e:  # contexts exist; the user can log in again
        print(f"Warning: could not migrate credentials: {e}", file=sys.stderr)

    names = [env.lower() for env in envs]
    labels = [f"{n} (current)" if n == current.lower() else n for n in names]
    print(
        f"Migrated ~/.gbcli/config to contexts: {', '.join(labels)}. Old entries were "
        "kept for older gb versions; remove them with 'gb cleanup --legacy'.",
        file=sys.stderr,
    )
    return names


def adopt_legacy_sections(context_name: str, deployment_name: Optional[str]) -> bool:
    """Carry the legacy space cache/profiles matching the server's deployment name
    into ``context_name``, unless another context already took them.

    For a login to a server the one-time migration couldn't place (no URL source).
    Returns whether anything was adopted.
    """
    from gbcli.utils.gbcredentials import GBConfig

    env = (deployment_name or "").upper()
    if env not in LEGACY_SPACE_SECTIONS:
        return False
    adopted = []

    def apply(c):
        contexts = c.data.get("contexts", {})
        spaces = _dig(c.data, LEGACY_SPACE_SECTIONS[env])
        entry = contexts.get(context_name)
        taken = any(e.get("legacy_env") == env for e in contexts.values())
        if spaces and entry is not None and not taken and "spaces" not in entry:
            entry["spaces"] = _normalize_profiles(copy.deepcopy(spaces))
            entry["legacy_env"] = env
            adopted.append(env)

    cfg = GBConfig()
    if _dig(cfg.data, LEGACY_SPACE_SECTIONS[env]):
        cfg.update(apply)
    return bool(adopted)
