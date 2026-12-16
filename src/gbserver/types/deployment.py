#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Deployment settings: what one gbserver installation is configured with.

Resolved, lowest to highest precedence, from:

1. built-in standalone-safe defaults (``GBServerDeploymentSettings`` field defaults);
2. a YAML file named by ``GBSERVER_DEPLOYMENT_CONFIG`` (keys are field names);
3. ``GBSERVER_DEPLOYMENT_CONFIG_JSON``: settings forwarded to build runner pods;
4. the ``GBSERVER_*`` env vars in ``ENV_VARS``.

The deprecated ``GB_ENVIRONMENT`` only supplies the deployment name and mode,
when those are unset, plus what the old names implied: ``PROD`` requires
prod-safe artifacts, ``STAGING``/``DEV`` suffix HF resource groups.
"""

import functools
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, field_validator

from gbcommon.utils.env import parse_boolean

logger = logging.getLogger(__name__)

ENV_VAR_DEPLOYMENT_CONFIG = "GBSERVER_DEPLOYMENT_CONFIG"
ENV_VAR_DEPLOYMENT_CONFIG_JSON = "GBSERVER_DEPLOYMENT_CONFIG_JSON"
ENV_VAR_MODE = "GBSERVER_MODE"

MODE_STANDALONE = "standalone"
MODE_SHARED = "shared"
_MODES = (MODE_STANDALONE, MODE_SHARED)

ServerMode = Literal["standalone", "shared"]

# One path segment: it names environments/<name> in the public space config repo.
_ENV_NAME = re.compile(r"[A-Za-z0-9._-]+")
# A k8s Secret name (DNS-1123 subdomain); it is rendered into the runner job.
_K8S_NAME = re.compile(r"[a-z0-9]([-a-z0-9.]{0,251}[a-z0-9])?")
# An image repository without tag or digest: [host[:port]/]path, no ':' after the host.
_IMAGE_REPOSITORY = re.compile(r"[A-Za-z0-9.-]+(:[0-9]+)?(/[a-z0-9._-]+)+|[a-z0-9._-]+")


class GBServerDeploymentSettings(BaseModel):
    """Per-deployment server settings. Defaults are for a local standalone server."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    deployment_name: str = "standalone"
    """A label for this deployment (display, ``{{ gb_environment }}``)."""

    mode: ServerMode = "standalone"

    space_config_branch_name: str = "main"
    """The branch in a space repo holding steps, assetstores, etc."""

    branch_assets: str = ""
    """The branch the CLI reads step/template assets from."""

    assets_repo_url: str = ""
    """The repo the CLI lists templates and steps from."""

    default_space: str = "standalone"

    web_ui_url: str = ""
    """The web UI base URL used in build links; standalone defaults to its own."""

    dashboard_instance: str = ""

    public_space_git_uri: str = ""

    buildwatcher_deployment_yaml: str = "k8s/dep-build-runner.yaml"
    """The runner job template, for the k8s job build runner (relative paths:
    the working directory, ``/app`` in the image)."""

    default_pod_namespace: str = "default"
    """The k8s namespace build runner jobs go to."""

    default_sql_schema: str = "standalone"

    server_log_application_name: str = "gbserver-standalone"

    hf_organization: str = ""

    hf_enterprise_organizations: Optional[List[str]] = None
    """HF organizations that use Enterprise resource groups; None means all.
    When set it overrides the hf asset store's store.yaml list for the server's
    own pushes as well as the CLI advertisement. Unset, a standalone server
    advertises (and pushes by) its bundled hf store's list."""

    hf_resource_group_suffix: str = ""
    """Appended to space resource-group names (``gbspace-<space>-<suffix>``)."""

    image_repository: str = ""
    """The gbserver image without tag, for runner jobs and built-in steps. The
    monitoring sidecar's image is its sibling: the same parent, ``gb-sidecar-monitoring``."""

    image_pull_secrets: List[str] = []
    """The k8s pull secrets for the gbserver image in build-runner jobs."""

    user_secret_group: str = ""
    """The secret-manager group holding per-user secrets (default from the name)."""

    require_prod_safe_artifacts: bool = False
    """Reject artifact registrations whose URI is not production-safe."""

    files_environment: str = ""
    """The LSF environment the ``/files`` API serves (``environments/<name>`` in
    the public space config repo); unset disables the API."""

    files_base: str = "/proj"
    """The base directory holding ``/files`` folders on that environment."""

    files_space_name: str = "public"
    """The space whose secrets hold the SSH key the ``/files`` API logs in with."""

    # Capabilities advertised to clients (they gate which APIs the CLI uses).
    build_update: bool = True
    build_events: bool = True

    @field_validator("files_environment")
    @classmethod
    def _check_files_environment(cls, value: str) -> str:
        if value and (not _ENV_NAME.fullmatch(value) or value in (".", "..")):
            raise ValueError(
                f"files_environment {value!r} must be one path segment of "
                "letters, digits, '.', '_' or '-'"
            )
        return value

    @field_validator("image_pull_secrets")
    @classmethod
    def _check_image_pull_secrets(cls, value: List[str]) -> List[str]:
        bad = [x for x in value if not _K8S_NAME.fullmatch(x)]
        if bad:
            raise ValueError(
                f"image_pull_secrets (GBSERVER_IMAGE_PULL_SECRETS) {bad!r}: each must be "
                "a k8s Secret name "
                "(lowercase letters, digits, '-' and '.')"
            )
        return value

    @field_validator("image_repository")
    @classmethod
    def _check_image_repository(cls, value: str) -> str:
        if value and not _IMAGE_REPOSITORY.fullmatch(value):
            raise ValueError(
                f"image_repository (GBSERVER_IMAGE_REPOSITORY) {value!r} must be an image "
                "repository without "
                "tag or digest, e.g. quay.io/my-org/gbserver (the tag is "
                "GBSERVER_IMAGE_TAG)"
            )
        return value


def effective_hf_enterprise_organizations(
    settings: Optional["GBServerDeploymentSettings"],
    store_organizations: Optional[List[str]],
) -> Optional[List[str]]:
    """The Enterprise HF org list in force: the setting wins over ``store.yaml``.

    An explicitly set ``hf_enterprise_organizations`` (present in the settings'
    ``model_fields_set``, i.e. named by ``GBSERVER_HF_ENTERPRISE_ORGANIZATIONS``
    or a deployment config file) wins — including an explicit empty list, which
    means *no* org is Enterprise. When unset, *store_organizations* applies as
    given; ``None`` there means every org is Enterprise (the pre-split
    behavior).

    Both the server-side push path (:meth:`Hfstore.get_enterprise_organizations`)
    and the ``/deployment-config`` advertisement
    (``gbserver.api.deployment_config._enterprise_organizations``) resolve
    through here, so the two can never disagree about the precedence.

    Args:
        settings: The deployment settings to consult (``None``: treat the
            setting as unset).
        store_organizations: The hf asset store's ``store.yaml`` list
            (``config.enterprise_organizations``), or ``None`` when absent.

    Returns:
        The org names in force, or ``None`` when every org is Enterprise.
    """
    if (
        settings is not None
        and "hf_enterprise_organizations" in settings.model_fields_set
    ):
        return settings.hf_enterprise_organizations
    return store_organizations


# Field -> env var. Existing variable names are kept where one already existed.
ENV_VARS: Dict[str, str] = {
    "deployment_name": "GBSERVER_DEPLOYMENT_NAME",
    "mode": ENV_VAR_MODE,
    "space_config_branch_name": "GBSERVER_SPACE_CONFIG_BRANCH_NAME",
    "branch_assets": "GBSERVER_BRANCH_ASSETS",
    "assets_repo_url": "GBSERVER_ASSETS_REPO_URL",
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
    "hf_resource_group_suffix": "GBSERVER_HF_RESOURCE_GROUP_SUFFIX",
    "image_repository": "GBSERVER_IMAGE_REPOSITORY",
    "image_pull_secrets": "GBSERVER_IMAGE_PULL_SECRETS",
    "user_secret_group": "GBSERVER_USER_SECRET_GROUP",
    "require_prod_safe_artifacts": "GBSERVER_REQUIRE_PROD_SAFE_ARTIFACTS",
    "files_environment": "GBSERVER_FILES_ENVIRONMENT",
    "files_base": "GBSERVER_FILES_BASE",
    "files_space_name": "GBSERVER_FILES_SPACE_NAME",
    "build_update": "GBSERVER_BUILD_UPDATE",
    "build_events": "GBSERVER_BUILD_EVENTS",
}
YAML_ONLY_FIELDS: set = set()

# Env value: a JSON list, or comma-separated names.
_LIST_FIELDS = {"hf_enterprise_organizations", "image_pull_secrets"}

_BOOL_FIELDS = {
    "require_prod_safe_artifacts",
    "build_update",
    "build_events",
}

# A shared server must not silently use these standalone defaults.
REQUIRED_WHEN_SHARED = ("deployment_name", "default_sql_schema")
# A shared server usually sets these too; left unset, it warns.
EXPECTED_WHEN_SHARED = (
    "image_repository",
    "default_pod_namespace",
    "server_log_application_name",
    "public_space_git_uri",
    "web_ui_url",
    "dashboard_instance",
)

_warned_gb_environment = False
# The GB_ENVIRONMENT value the process settings took a name/mode from; warned
# about by the gbserver command (warn_legacy_gb_environment), not on import,
# since the gb CLI imports these settings too and warns on its own.
_legacy_in_use: Optional[str] = None


def _parse_mode(value: str, source: str) -> str:
    mode = value.strip().lower()
    if mode not in _MODES:
        raise ValueError(f"{source}: expected one of {list(_MODES)}, got {value!r}")
    return mode


def legacy_gb_environment(environ=None) -> Optional[str]:
    """The deprecated ``GB_ENVIRONMENT``, upper-cased (``LOCAL`` -> ``STANDALONE``)."""
    return _legacy_name(
        (os.environ if environ is None else environ).get("GB_ENVIRONMENT")
    )


def _legacy_name(raw: Any) -> Optional[str]:
    if not raw or not str(raw).strip():
        return None
    value = str(raw).strip().upper()
    aliases = {"LOCAL": "STANDALONE", "PRODUCTION": "PROD", "DEVELOPMENT": "DEV"}
    return aliases.get(value, value)


def _legacy_mode(legacy: str) -> str:
    return MODE_STANDALONE if legacy == "STANDALONE" else MODE_SHARED


def warn_legacy_gb_environment() -> None:
    """Warn once if the process settings came from the deprecated GB_ENVIRONMENT."""
    global _warned_gb_environment
    if _legacy_in_use and not _warned_gb_environment:
        _warned_gb_environment = True
        logger.warning(
            "GB_ENVIRONMENT=%s is deprecated; set %s / %s (or the deployment config "
            "file) instead.",
            _legacy_in_use,
            ENV_VAR_MODE,
            ENV_VARS["deployment_name"],
        )


def is_standalone_server() -> bool:
    """True when this gbserver process runs in standalone mode.

    Same precedence as ``load_deployment_settings``: ``GBSERVER_MODE``, the YAML
    file or forwarded JSON (a runner pod's only source), the deprecated
    ``GB_ENVIRONMENT``, else standalone. Env is read live, since ``gbserver
    standalone`` sets ``GBSERVER_MODE`` after import.
    """
    raw = os.environ.get(ENV_VAR_MODE, "").strip()
    if raw:
        return _parse_mode(raw, ENV_VAR_MODE) == MODE_STANDALONE
    mode = _configured_mode(
        os.environ.get(ENV_VAR_DEPLOYMENT_CONFIG),
        os.environ.get(ENV_VAR_DEPLOYMENT_CONFIG_JSON),
    )
    if mode:
        return mode == MODE_STANDALONE
    legacy = legacy_gb_environment()
    return legacy is None or legacy == "STANDALONE"


def _file_values(
    config_path: Optional[str], forwarded: Optional[str]
) -> Dict[str, Any]:
    """Settings from the YAML file, then the forwarded JSON over it."""
    values: Dict[str, Any] = {}
    if config_path:
        values.update(_yaml_values(Path(config_path)))
    if forwarded:
        values.update(json.loads(forwarded))
    return values


@functools.lru_cache(maxsize=8)
def _configured_mode(config_path: Optional[str], forwarded: Optional[str]) -> str:
    """``mode`` from the file or forwarded JSON ("" if unset); cached per source.

    An old runtime-config file's ``env`` key counts like ``GB_ENVIRONMENT``.
    """
    values = _file_values(config_path, forwarded)
    if values.get("mode"):
        return _parse_mode(str(values["mode"]), "mode")
    legacy = _legacy_name(values.get("env"))
    return _legacy_mode(legacy) if legacy else ""


def mode_is_explicit() -> bool:
    """Whether any source names the mode (else it is standalone by default)."""
    return bool(
        os.environ.get(ENV_VAR_MODE, "").strip()
        or _configured_mode(
            os.environ.get(ENV_VAR_DEPLOYMENT_CONFIG),
            os.environ.get(ENV_VAR_DEPLOYMENT_CONFIG_JSON),
        )
        or legacy_gb_environment()
    )


def _env_values(environ) -> Dict[str, Any]:
    values: Dict[str, Any] = {}
    for field, name in ENV_VARS.items():
        raw = environ.get(name)
        if raw is None or not raw.strip():
            continue  # blank counts as unset (e.g. an empty placeholder in a secret)
        if field == "mode":
            values[field] = _parse_mode(raw, name)
        elif field in _BOOL_FIELDS:
            values[field] = parse_boolean(raw)
        elif field in _LIST_FIELDS:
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


def load_deployment_settings(environ=None) -> GBServerDeploymentSettings:
    """Resolve the settings from defaults, the YAML file and env."""
    global _legacy_in_use
    is_process_env = environ is None
    environ = os.environ if environ is None else environ
    values = _file_values(
        environ.get(ENV_VAR_DEPLOYMENT_CONFIG),
        environ.get(ENV_VAR_DEPLOYMENT_CONFIG_JSON),
    )
    values.update(_env_values(environ))

    legacy = legacy_gb_environment(environ) or _legacy_name(values.get("env"))
    applies = bool(legacy) and ("deployment_name" not in values or "mode" not in values)
    if is_process_env:
        _legacy_in_use = legacy if applies else None
    if applies:
        values.setdefault("deployment_name", legacy)
        values.setdefault("mode", _legacy_mode(legacy))
    # What the legacy names implied before these settings existed.
    if legacy == "PROD":
        values.setdefault("require_prod_safe_artifacts", True)
    elif legacy in ("STAGING", "DEV"):
        values.setdefault("hf_resource_group_suffix", legacy.lower())

    # Defaults that follow from other settings.
    name = values.get("deployment_name", "standalone")
    values.setdefault("user_secret_group", f"_gbuser-{name.upper()}")
    if values.get("mode", MODE_STANDALONE) == MODE_STANDALONE:
        port = environ.get("GBSERVER_PORT", "8080")
        values.setdefault("web_ui_url", f"http://localhost:{port}/dashboard")
    return GBServerDeploymentSettings.model_validate(values)


def forwarded_settings_env(settings: GBServerDeploymentSettings) -> Dict[str, str]:
    """The env var that carries ``settings`` to a build runner pod."""
    data = settings.model_dump(include=settings.model_fields_set)
    # The runner template quotes values with '...'; keep them free of quotes.
    text = json.dumps(data, sort_keys=True).replace("'", "\\u0027")
    return {ENV_VAR_DEPLOYMENT_CONFIG_JSON: text}


def defaulted_shared_settings(settings: GBServerDeploymentSettings) -> Dict[str, Any]:
    """Env var -> standalone default a shared server is left on (empty when standalone)."""
    if settings.mode != MODE_SHARED:
        return {}
    return {
        ENV_VARS[f]: getattr(settings, f)
        for f in EXPECTED_WHEN_SHARED
        if f not in settings.model_fields_set
    }


def missing_shared_settings(settings: GBServerDeploymentSettings) -> List[str]:
    """Env vars a shared server must set but didn't (empty when standalone)."""
    if settings.mode != MODE_SHARED:
        return []
    return [
        ENV_VARS[f] for f in REQUIRED_WHEN_SHARED if f not in settings.model_fields_set
    ]
