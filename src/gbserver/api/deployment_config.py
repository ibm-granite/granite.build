#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""``GET /api/v1/deployment-config``: this deployment's public configuration.

Unauthenticated (a client needs the auth providers before it can log in), so it
carries nothing secret.
"""

from functools import lru_cache
from typing import List, Optional

import yaml

from gbcommon.types.constants import DEFAULT_GH_DOMAIN
from gbcommon.types.deploymentconfig import (
    AuthInfo,
    Capabilities,
    DeploymentConfig,
    DeploymentInfo,
    HuggingFaceInfo,
    LakehouseInfo,
    LoggingInfo,
    ServerInfo,
    SpacesInfo,
)
from gbserver.api.auth_providers import get_auth_mode
from gbserver.types.deployment import (
    MODE_SHARED,
    MODE_STANDALONE,
    GBServerDeploymentSettings,
    is_standalone_server,
)

# GBSERVER_AUTH_MODE -> client login flows, preferred first.
_PROVIDERS_BY_AUTH_MODE = {
    "apikey": ["apikey"],
    "github": ["github"],
    "oidc": ["sso"],
    "multi": ["sso", "github"],
}


def build_deployment_config(
    settings: GBServerDeploymentSettings,
    auth_mode: str,
    standalone: bool,
    lakehouse_environment: Optional[str],
    git_commit: str = "",
    version: Optional[str] = None,
) -> DeploymentConfig:
    providers: List[str] = _PROVIDERS_BY_AUTH_MODE.get(auth_mode, [])
    return DeploymentConfig(
        deployment=DeploymentInfo(
            name=settings.deployment_name,
            mode=MODE_STANDALONE if standalone else MODE_SHARED,
        ),
        server=ServerInfo(version=version, git_commit=git_commit or None),
        auth=AuthInfo(
            providers=providers,
            default_provider=providers[0] if providers else None,
            github_domain=None if standalone else DEFAULT_GH_DOMAIN,
            requires_token=not standalone,
        ),
        web_ui_url=settings.web_ui_url or None,
        default_space=settings.default_space or None,
        spaces=SpacesInfo(
            config_branch=settings.space_config_branch_name or None,
            assets_branch=settings.branch_assets or None,
            assets_repo=settings.assets_repo_url or None,
            source="server" if standalone else "github",
        ),
        lakehouse=(
            LakehouseInfo(environment=lakehouse_environment)
            if lakehouse_environment
            else None
        ),
        huggingface=HuggingFaceInfo(
            organization=settings.hf_organization or None,
            enterprise_organizations=_enterprise_organizations(settings, standalone),
        ),
        logging=LoggingInfo(application_name=settings.server_log_application_name),
        capabilities=Capabilities(
            build_update=settings.build_update,
            build_events=settings.build_events,
        ),
    )


def _enterprise_organizations(
    settings: GBServerDeploymentSettings, standalone: bool
) -> Optional[List[str]]:
    """The HF orgs the CLI treats as Enterprise (None: every org).

    The setting wins. Otherwise a standalone server advertises its bundled hf
    store's list, the one its own pushes use.
    """
    if "hf_enterprise_organizations" in settings.model_fields_set:
        return settings.hf_enterprise_organizations
    return _bundled_enterprise_organizations() if standalone else None


@lru_cache(maxsize=1)
def _bundled_enterprise_organizations() -> Optional[List[str]]:
    """``config.enterprise_organizations`` of the bundled hf asset store."""
    from gbserver.types.constants import find_configurations_root

    root = find_configurations_root()
    path = root / "assets" / "assetstores" / "hf" / "store.yaml" if root else None
    if path is None or not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        config = (yaml.safe_load(f) or {}).get("config") or {}
    orgs = config.get("enterprise_organizations")
    return [str(o) for o in orgs] if isinstance(orgs, list) else None


def current_deployment_config() -> DeploymentConfig:
    """The document for this process, from the live settings and auth mode."""
    from gbserver.types import constants

    return build_deployment_config(
        constants.DEPLOYMENT_SETTINGS,
        auth_mode=get_auth_mode(),
        standalone=is_standalone_server(),
        lakehouse_environment=constants.LAKEHOUSE_ENVIRONMENT,
        git_commit=constants.GBSERVER_GIT_COMMIT,
    )
