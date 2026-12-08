#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Server deployment settings: legacy parity, precedence, YAML file, mode."""

import pytest

from gbcommon.types.gbenvconfig import gb_environment_config
from gbserver.types.deployment import (
    ENV_VARS,
    GBServerDeploymentSettings,
    is_standalone_server,
    load_deployment_settings,
)

pytestmark = pytest.mark.standalone

LEGACY_ENVS = ["PROD", "STAGING", "DEV", "STANDALONE"]


@pytest.mark.parametrize("env", LEGACY_ENVS)
def test_legacy_entry_parity(env):
    """With nothing else set, every shared field equals today's table value."""
    legacy = gb_environment_config(env)
    settings = load_deployment_settings(legacy, environ={})
    shared = set(GBServerDeploymentSettings.model_fields) & set(
        type(legacy).model_fields
    )
    assert shared, "expected overlapping field names"
    for field in shared:
        assert getattr(settings, field) == getattr(legacy, field), field
    assert settings.deployment_name == env
    assert settings.mode == ("standalone" if env == "STANDALONE" else "deployed")
    assert settings.user_secret_group == f"_gbuser-{env}"
    assert settings.require_prod_safe_artifacts is (env == "PROD")
    assert settings.image_repository.endswith(f"/gb-{env.lower()}/gbserver")


def test_defaults_are_standalone_without_legacy():
    s = load_deployment_settings(None, environ={})
    assert s.mode == "standalone"
    assert s.default_sql_schema == "standalone"
    assert s.web_ui_url == ""
    assert s.require_prod_safe_artifacts is False


def test_every_field_has_an_env_var():
    assert set(ENV_VARS) == set(GBServerDeploymentSettings.model_fields)
    assert all(name.startswith("GBSERVER_") for name in ENV_VARS.values())


def test_precedence_env_over_yaml_over_legacy(tmp_path):
    cfg = tmp_path / "deployment.yaml"
    cfg.write_text(
        "default_sql_schema: from_yaml\n"
        "web_ui_url: https://ui.example.com\n"
        "env: IGNORED\n"  # legacy-only key, ignored
        "hf_enterprise_organizations: [a, b]\n"
    )
    environ = {
        "GBSERVER_DEPLOYMENT_CONFIG": str(cfg),
        "GBSERVER_SQL_SCHEMA": "from_env",
        "GBSERVER_REQUIRE_PROD_SAFE_ARTIFACTS": "false",
    }
    s = load_deployment_settings(gb_environment_config("PROD"), environ=environ)
    assert s.default_sql_schema == "from_env"
    assert s.web_ui_url == "https://ui.example.com"
    assert s.hf_enterprise_organizations == ["a", "b"]
    assert s.require_prod_safe_artifacts is False  # env overrides the PROD default
    assert s.deployment_name == "PROD"  # still from legacy


@pytest.mark.parametrize(
    "raw,expected", [('["x","y"]', ["x", "y"]), ("x, y,", ["x", "y"])]
)
def test_list_env_forms(raw, expected):
    s = load_deployment_settings(
        None, environ={"GBSERVER_HF_ENTERPRISE_ORGANIZATIONS": raw}
    )
    assert s.hf_enterprise_organizations == expected


def test_missing_yaml_file_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_deployment_settings(
            None, environ={"GBSERVER_DEPLOYMENT_CONFIG": str(tmp_path / "nope.yaml")}
        )


def test_invalid_mode_fails():
    with pytest.raises(ValueError):
        load_deployment_settings(None, environ={"GBSERVER_MODE": "prod"})


def test_is_standalone_server(monkeypatch):
    monkeypatch.setenv("GBSERVER_MODE", "Deployed")
    monkeypatch.setenv("GB_ENVIRONMENT", "STANDALONE")
    assert is_standalone_server() is False  # GBSERVER_MODE wins
    monkeypatch.setenv("GBSERVER_MODE", "standalone")
    monkeypatch.setenv("GB_ENVIRONMENT", "DEV")
    assert is_standalone_server() is True
    monkeypatch.delenv("GBSERVER_MODE")
    assert is_standalone_server() is False  # legacy fallback
    monkeypatch.setenv("GB_ENVIRONMENT", "STANDALONE")
    assert is_standalone_server() is True


def test_runtime_config_file_doubles_as_deployment_config(tmp_path, monkeypatch):
    """A --server-runtime-config file (GBEnvConfig keys) resolves as deployment settings."""
    cfg = tmp_path / "runtime.yaml"
    cfg.write_text(
        "env: CUSTOM\nlakehouse_environment: ''\ndefault_pod_namespace: ns1\n"
        "default_sql_schema: schema1\nspace_config_branch_name: cfg\n"
    )
    s = load_deployment_settings(None, environ={"GBSERVER_DEPLOYMENT_CONFIG": str(cfg)})
    assert (s.default_pod_namespace, s.default_sql_schema) == ("ns1", "schema1")
    assert s.space_config_branch_name == "cfg"
