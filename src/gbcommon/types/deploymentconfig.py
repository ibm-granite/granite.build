#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""The deployment's public configuration, served at ``/api/v1/deployment-config``.

Shared by gbserver (which builds it) and gbcli (which caches it per context).
Every field is optional and unknown keys are ignored, so a cache written by
another gb version still loads; TOML drops ``None``, so missing means unset.
"""

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1
DEPLOYMENT_CONFIG_PATH = "deployment-config"


class _Section(BaseModel):
    model_config = ConfigDict(extra="ignore")


class DeploymentInfo(_Section):
    name: Optional[str] = None
    mode: Optional[str] = None
    """``standalone`` or ``deployed``."""


class ServerInfo(_Section):
    version: Optional[str] = None
    git_commit: Optional[str] = None


class AuthInfo(_Section):
    providers: List[str] = Field(default_factory=list)
    """Login flows the server accepts: ``github``, ``sso``, ``apikey``."""
    default_provider: Optional[str] = None
    github_domain: Optional[str] = None
    requires_token: Optional[bool] = None
    """Whether requests need a user token (standalone accepts none from localhost)."""


class SpacesInfo(_Section):
    config_branch: Optional[str] = None
    assets_branch: Optional[str] = None
    assets_repo: Optional[str] = None
    """The repo the CLI lists templates and steps from."""
    source: Optional[str] = None
    """``github`` (cached from the space repos) or ``server`` (always fetched)."""


class LakehouseInfo(_Section):
    """Transitional: removed with Lakehouse support."""

    environment: Optional[str] = None


class HuggingFaceInfo(_Section):
    organization: Optional[str] = None
    enterprise_organizations: Optional[List[str]] = None
    """None means every organization is treated as Enterprise."""


class LoggingInfo(_Section):
    application_name: Optional[str] = None


class Capabilities(_Section):
    build_update: Optional[bool] = None
    build_events: Optional[bool] = None
    artifact_filter: Optional[bool] = None


class DeploymentConfig(_Section):
    schema_version: int = SCHEMA_VERSION
    deployment: DeploymentInfo = Field(default_factory=DeploymentInfo)
    server: ServerInfo = Field(default_factory=ServerInfo)
    auth: AuthInfo = Field(default_factory=AuthInfo)
    web_ui_url: Optional[str] = None
    default_space: Optional[str] = None
    spaces: SpacesInfo = Field(default_factory=SpacesInfo)
    lakehouse: Optional[LakehouseInfo] = None
    huggingface: HuggingFaceInfo = Field(default_factory=HuggingFaceInfo)
    logging: LoggingInfo = Field(default_factory=LoggingInfo)
    capabilities: Capabilities = Field(default_factory=Capabilities)

    # Capabilities derived from the fields above; call sites ask these rather
    # than whether the server is standalone.

    @property
    def is_standalone(self) -> bool:
        """Standalone server: cloud-only features are absent."""
        return self.deployment.mode == "standalone"

    @property
    def requires_token(self) -> bool:
        """Requests need a user token; unknown means yes."""
        return self.auth.requires_token is not False

    @property
    def spaces_from_server(self) -> bool:
        """Spaces come from the server on every call (no local cache or profiles)."""
        return self.spaces.source == "server"

    @property
    def api_key_only(self) -> bool:
        """Only API keys are accepted, so there is no GitHub/SSO identity."""
        return self.auth.providers == ["apikey"]

    @property
    def has_github(self) -> bool:
        """The deployment uses GitHub (templates, version tags, space repos)."""
        return bool(self.auth.github_domain) or "github" in self.auth.providers

    @property
    def lakehouse_environment(self) -> str:
        """Transitional: removed with Lakehouse support."""
        return (self.lakehouse.environment if self.lakehouse else None) or ""
