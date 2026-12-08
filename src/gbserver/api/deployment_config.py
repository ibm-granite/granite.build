#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""``GET /api/v1/deployment-config``: this deployment's public configuration.

Unauthenticated (a client needs the auth providers before it can log in), so it
carries nothing secret.
"""

from typing import List, Optional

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
    MODE_DEPLOYED,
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
            mode=MODE_STANDALONE if standalone else MODE_DEPLOYED,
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
            enterprise_organizations=settings.hf_enterprise_organizations,
        ),
        logging=LoggingInfo(application_name=settings.server_log_application_name),
        capabilities=Capabilities(
            build_update=settings.build_update,
            build_events=settings.build_events,
            artifact_filter=settings.artifact_filter,
        ),
    )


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
