#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Deployment settings: what one gbserver installation is configured with.

Resolved, lowest to highest precedence, from:

1. built-in standalone-safe defaults (``GBServerDeploymentSettings`` field defaults);
2. the legacy ``GB_ENVIRONMENT`` table entry (transitional, see ``legacy_defaults``);
3. a YAML file named by ``GBSERVER_DEPLOYMENT_CONFIG`` (keys are field names);
4. the ``GBSERVER_*`` env vars in ``ENV_VARS``.

Field names match the legacy ``GBEnvConfig`` ones where both exist, so a
``--server-runtime-config`` file is also a valid deployment config file.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict

from gbcommon.types import gbenvconfig
from gbcommon.types.gbenvconfig import GBEnvConfig, parse_boolean

ENV_VAR_DEPLOYMENT_CONFIG = "GBSERVER_DEPLOYMENT_CONFIG"
ENV_VAR_MODE = "GBSERVER_MODE"

MODE_STANDALONE = "standalone"
MODE_DEPLOYED = "deployed"
_MODES = (MODE_STANDALONE, MODE_DEPLOYED)

ServerMode = Literal["standalone", "deployed"]


class GBServerDeploymentSettings(BaseModel):
    """Per-deployment server settings. Defaults are for a local standalone server."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    deployment_name: str = "standalone"
    """A label for this deployment (display, ``{{ gb_environment }}``); drives no behavior."""

    mode: ServerMode = "standalone"

    space_config_branch_name: str = "main"
    """The branch in a space repo holding steps, assetstores, etc."""

    branch_assets: str = ""
    """The branch the CLI reads step/template assets from."""

    default_space: str = "standalone"

    web_ui_url: str = ""
    """The web UI base URL used in build links; empty when there is none."""

    dashboard_instance: str = ""

    public_space_git_uri: str = ""

    buildwatcher_deployment_yaml: str = ""
    """The runner job template, for the k8s job build runner."""

    default_pod_namespace: str = "default"
    """The k8s namespace build runner jobs go to."""

    default_sql_schema: str = "standalone"

    server_log_application_name: str = "gbserver-standalone"

    hf_organization: str = ""

    hf_enterprise_organizations: Optional[List[str]] = None
    """HF organizations that use Enterprise resource groups; None means all."""

    image_repository: str = ""
    """The gbserver image without tag, for runner jobs and built-in steps."""

    user_secret_group: str = "_gbuser-STANDALONE"
    """The secret-manager group holding per-user secrets."""

    require_prod_safe_artifacts: bool = False
    """Reject artifact registrations whose URI is not production-safe."""

    # Capabilities advertised to clients (they gate which APIs the CLI uses).
    build_update: bool = True
    build_events: bool = True
    artifact_filter: bool = False


# Field -> env var. Existing variable names are kept where one already existed.
ENV_VARS: Dict[str, str] = {
    "deployment_name": "GBSERVER_DEPLOYMENT_NAME",
    "mode": ENV_VAR_MODE,
    "space_config_branch_name": "GBSERVER_SPACE_CONFIG_BRANCH_NAME",
    "branch_assets": "GBSERVER_BRANCH_ASSETS",
    "default_space": "GBSERVER_DEFAULT_SPACE",
    "web_ui_url": "GBSERVER_WEB_UI_URL",
    "dashboard_instance": "GBSERVER_DASHBOARD_INSTANCE",
    "public_space_git_uri": "GBSERVER_PUBLIC_SPACE_GIT_URI",
    "buildwatcher_deployment_yaml": "GBSERVER_BUILDWATCHER_DEPLOYMENT_YAML",
    "default_pod_namespace": "GBSERVER_BUILDRUNNERJOB_NAMESPACE",
    "default_sql_schema": "GBSERVER_SQL_SCHEMA",
    "server_log_application_name": "GBSERVER_LOG_APPLICATION_NAME",
    "hf_organization": "GBSERVER_HF_ORGANIZATION",
    "hf_enterprise_organizations": "GBSERVER_HF_ENTERPRISE_ORGANIZATIONS",
    "image_repository": "GBSERVER_IMAGE_REPOSITORY",
    "user_secret_group": "GBSERVER_USER_SECRET_GROUP",
    "require_prod_safe_artifacts": "GBSERVER_REQUIRE_PROD_SAFE_ARTIFACTS",
    "build_update": "GBSERVER_BUILD_UPDATE",
    "build_events": "GBSERVER_BUILD_EVENTS",
    "artifact_filter": "GBSERVER_ARTIFACT_FILTER",
}

_BOOL_FIELDS = {
    "require_prod_safe_artifacts",
    "build_update",
    "build_events",
    "artifact_filter",
}


def _parse_mode(value: str, source: str) -> str:
    mode = value.strip().lower()
    if mode not in _MODES:
        raise ValueError(f"{source}: expected one of {list(_MODES)}, got {value!r}")
    return mode


def is_standalone_server() -> bool:
    """True when this gbserver process runs in standalone mode.

    Read live (not cached) because ``gbserver standalone`` establishes the mode
    after import. ``GBSERVER_MODE`` wins; without it, the legacy
    ``GB_ENVIRONMENT=STANDALONE`` still selects standalone.
    """
    raw = os.environ.get(ENV_VAR_MODE)
    if raw:
        return _parse_mode(raw, ENV_VAR_MODE) == MODE_STANDALONE
    return gbenvconfig.is_standalone()


def legacy_defaults(legacy: GBEnvConfig) -> Dict[str, Any]:
    """Settings values implied by a legacy ``GB_ENVIRONMENT`` table entry.

    Transitional: lets deployments that only set ``GB_ENVIRONMENT`` keep their
    values until each one is configured explicitly.
    """
    env = legacy.env
    standalone = env == "STANDALONE"
    values: Dict[str, Any] = {
        "deployment_name": env,
        "mode": MODE_STANDALONE if standalone else MODE_DEPLOYED,
        "user_secret_group": f"_gbuser-{env}",
        "require_prod_safe_artifacts": env == "PROD",
        "image_repository": f"us.icr.io/cil15-shared-registry/gb-{env.lower()}/gbserver",
    }
    for cap in ("build_update", "build_events", "artifact_filter"):
        if f"gbserver_{cap}" in legacy.feature_flags:
            values[cap] = legacy.feature_flags[f"gbserver_{cap}"]
    for field in GBServerDeploymentSettings.model_fields:
        if field in GBEnvConfig.model_fields:
            values[field] = getattr(legacy, field)
    return values


def _env_values(environ) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    for field, name in ENV_VARS.items():
        raw = environ.get(name)
        if raw is None:
            continue
        if field == "mode":
            values[field] = _parse_mode(raw, name)
        elif field in _BOOL_FIELDS:
            values[field] = parse_boolean(raw)
        elif field == "hf_enterprise_organizations":
            raw = raw.strip()
            # A JSON list, or comma-separated names.
            values[field] = (
                json.loads(raw)
                if raw.startswith("[")
                else [x.strip() for x in raw.split(",") if x.strip()]
            )
        else:
            values[field] = raw
    return values


def _yaml_values(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{ENV_VAR_DEPLOYMENT_CONFIG}: no such file: '{path}'")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{ENV_VAR_DEPLOYMENT_CONFIG}: '{path}' is not a mapping")
    return data


def load_deployment_settings(
    legacy: Optional[GBEnvConfig] = None, environ=None
) -> GBServerDeploymentSettings:
    """Resolve the settings from defaults, the legacy entry, the YAML file and env."""
    environ = os.environ if environ is None else environ
    values: Dict[str, Any] = {}
    if legacy is not None:
        values.update(legacy_defaults(legacy))
    config_path = environ.get(ENV_VAR_DEPLOYMENT_CONFIG)
    if config_path:
        values.update(_yaml_values(Path(config_path)))
    values.update(_env_values(environ))
    return GBServerDeploymentSettings.model_validate(values)
