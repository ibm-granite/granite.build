#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Server deployment settings: defaults, precedence, legacy env name, forwarding."""

import json

import pytest

from gbserver.types.deployment import (
    ENV_VARS,
    YAML_ONLY_FIELDS,
    GBServerDeploymentSettings,
    defaulted_shared_settings,
    forwarded_settings_env,
    is_standalone_server,
    load_deployment_settings,
    missing_shared_settings,
)

pytestmark = pytest.mark.standalone


def test_defaults_are_standalone():
    s = load_deployment_settings(environ={})
    assert (s.mode, s.deployment_name) == ("standalone", "standalone")
    assert s.default_sql_schema == "standalone"
    assert s.web_ui_url == "http://localhost:8080/dashboard"
    assert s.user_secret_group == "_gbuser-STANDALONE"
    assert s.image_repository == "" and s.hf_organization == ""
    assert s.require_prod_safe_artifacts is False
    assert missing_shared_settings(s) == []


@pytest.mark.parametrize("name", ["", "lsf-cluster", "site_1.gpu"])
def test_files_environment_accepts_one_segment(name):
    s = load_deployment_settings(environ={"GBSERVER_FILES_ENVIRONMENT": name})
    assert s.files_environment == name


@pytest.mark.parametrize("name", [".", "..", "a/b", "a b", "env%2F"])
def test_files_environment_rejects_other_values(name):
    with pytest.raises(ValueError, match="files_environment"):
        load_deployment_settings(environ={"GBSERVER_FILES_ENVIRONMENT": name})


def test_every_field_has_an_env_var_or_is_yaml_only():
    fields = set(GBServerDeploymentSettings.model_fields)
    assert set(ENV_VARS) | YAML_ONLY_FIELDS == fields
    assert all(name.startswith("GBSERVER_") for name in ENV_VARS.values())


def test_precedence_env_over_forwarded_over_yaml(tmp_path):
    cfg = tmp_path / "deployment.yaml"
    cfg.write_text(
        "default_sql_schema: from_yaml\n"
        "web_ui_url: https://ui.example.com\n"
        # Retired Lakehouse keys: unknown keys are ignored, so old files still load.
        "public_space_lh_subnamespace: public_x\n"
        "lakehouse_environment: IGNORED\n"
        "hf_enterprise_organizations: [a, b]\n"
    )
    environ = {
        "GBSERVER_DEPLOYMENT_CONFIG": str(cfg),
        "GBSERVER_DEPLOYMENT_CONFIG_JSON": json.dumps(
            {"web_ui_url": "https://forwarded.example.com", "default_space": "fwd"}
        ),
        "GBSERVER_SQL_SCHEMA": "from_env",
        "GBSERVER_DEFAULT_SPACE": "env",
    }
    s = load_deployment_settings(environ=environ)
    assert s.default_sql_schema == "from_env"
    assert s.web_ui_url == "https://forwarded.example.com"
    assert s.default_space == "env"
    assert s.hf_enterprise_organizations == ["a", "b"]


@pytest.mark.parametrize(
    "raw,expected", [('["x","y"]', ["x", "y"]), ("x, y,", ["x", "y"])]
)
def test_list_env_forms(raw, expected):
    s = load_deployment_settings(environ={"GBSERVER_HF_ENTERPRISE_ORGANIZATIONS": raw})
    assert s.hf_enterprise_organizations == expected


@pytest.mark.parametrize(
    "raw,expected", [('["s1","s2"]', ["s1", "s2"]), ("s1, s2,", ["s1", "s2"])]
)
def test_image_pull_secrets_env_forms(raw, expected):
    s = load_deployment_settings(environ={"GBSERVER_IMAGE_PULL_SECRETS": raw})
    assert s.image_pull_secrets == expected


def test_image_settings_default_to_unset():
    """No registry is built in: the images and pull secrets come from the deployment."""
    s = load_deployment_settings(environ={})
    assert s.image_repository == ""
    assert s.image_pull_secrets == []


def test_missing_yaml_file_fails(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_deployment_settings(
            environ={"GBSERVER_DEPLOYMENT_CONFIG": str(tmp_path / "nope.yaml")}
        )


def test_invalid_mode_fails():
    with pytest.raises(ValueError):
        load_deployment_settings(environ={"GBSERVER_MODE": "prod"})


class TestLegacyGbEnvironment:
    """GB_ENVIRONMENT supplies the name and mode, and what the old names implied
    (PROD's artifact guard, STAGING/DEV's HF suffix); nothing from a table."""

    @pytest.mark.parametrize(
        "raw,name,mode",
        [
            ("PROD", "PROD", "shared"),
            ("production", "PROD", "shared"),
            ("dev", "DEV", "shared"),
            ("local", "STANDALONE", "standalone"),
        ],
    )
    def test_maps_to_name_and_mode(self, raw, name, mode):
        s = load_deployment_settings(environ={"GB_ENVIRONMENT": raw})
        assert (s.deployment_name, s.mode) == (name, mode)
        assert s.default_sql_schema == "standalone"  # no table values

    @pytest.mark.parametrize("raw,required", [("PROD", True), ("DEV", False)])
    def test_prod_requires_prod_safe_artifacts(self, raw, required):
        s = load_deployment_settings(environ={"GB_ENVIRONMENT": raw})
        assert s.require_prod_safe_artifacts is required
        s = load_deployment_settings(
            environ={
                "GB_ENVIRONMENT": raw,
                "GBSERVER_REQUIRE_PROD_SAFE_ARTIFACTS": "false",
            }
        )
        assert s.require_prod_safe_artifacts is False  # explicit setting wins

    @pytest.mark.parametrize(
        "raw,suffix", [("STAGING", "staging"), ("dev", "dev"), ("PROD", "")]
    )
    def test_staging_and_dev_suffix_hf_resource_groups(self, raw, suffix):
        s = load_deployment_settings(environ={"GB_ENVIRONMENT": raw})
        assert s.hf_resource_group_suffix == suffix
        s = load_deployment_settings(
            environ={"GB_ENVIRONMENT": raw, "GBSERVER_HF_RESOURCE_GROUP_SUFFIX": "x"}
        )
        assert s.hf_resource_group_suffix == "x"  # explicit setting wins

    def test_explicit_settings_win(self):
        s = load_deployment_settings(
            environ={
                "GB_ENVIRONMENT": "PROD",
                "GBSERVER_DEPLOYMENT_NAME": "team-a",
                "GBSERVER_MODE": "standalone",
            }
        )
        assert (s.deployment_name, s.mode) == ("team-a", "standalone")

    def test_shared_without_schema_is_reported(self):
        s = load_deployment_settings(environ={"GB_ENVIRONMENT": "PROD"})
        assert missing_shared_settings(s) == ["GBSERVER_SQL_SCHEMA"]  # name from env
        s = load_deployment_settings(environ={"GBSERVER_MODE": "shared"})
        assert missing_shared_settings(s) == [
            "GBSERVER_DEPLOYMENT_NAME",
            "GBSERVER_SQL_SCHEMA",
        ]
        ok = load_deployment_settings(
            environ={"GB_ENVIRONMENT": "PROD", "GBSERVER_SQL_SCHEMA": "s"}
        )
        assert missing_shared_settings(ok) == []


def test_shared_reports_expected_settings_left_at_defaults():
    base = {"GBSERVER_MODE": "shared", "GBSERVER_DEPLOYMENT_NAME": "a"}
    defaulted = defaulted_shared_settings(load_deployment_settings(environ=base))
    assert defaulted["GBSERVER_BUILDRUNNERJOB_NAMESPACE"] == "default"
    assert defaulted["GBSERVER_IMAGE_REPOSITORY"] == ""
    s = load_deployment_settings(
        environ={**base, "GBSERVER_BUILDRUNNERJOB_NAMESPACE": "ns"}
    )
    assert "GBSERVER_BUILDRUNNERJOB_NAMESPACE" not in defaulted_shared_settings(s)
    assert defaulted_shared_settings(load_deployment_settings(environ={})) == {}


def test_is_standalone_server(monkeypatch):
    monkeypatch.setenv("GBSERVER_MODE", "Shared")
    monkeypatch.setenv("GB_ENVIRONMENT", "STANDALONE")
    assert is_standalone_server() is False  # GBSERVER_MODE wins
    monkeypatch.setenv("GBSERVER_MODE", "standalone")
    monkeypatch.setenv("GB_ENVIRONMENT", "DEV")
    assert is_standalone_server() is True
    monkeypatch.delenv("GBSERVER_MODE")
    assert is_standalone_server() is False  # legacy fallback
    monkeypatch.delenv("GB_ENVIRONMENT")
    assert is_standalone_server() is True  # the default
    monkeypatch.setenv("GB_ENVIRONMENT", "local")
    assert is_standalone_server() is True


def test_is_standalone_server_reads_forwarded_and_file_mode(monkeypatch, tmp_path):
    """A runner pod has only the forwarded JSON; it must not fall back to standalone."""
    for name in ("GBSERVER_MODE", "GB_ENVIRONMENT", "GBSERVER_DEPLOYMENT_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    env = forwarded_settings_env(
        load_deployment_settings(
            environ={"GBSERVER_MODE": "shared", "GBSERVER_SQL_SCHEMA": "s"}
        )
    )
    monkeypatch.setenv(*next(iter(env.items())))
    assert is_standalone_server() is False
    monkeypatch.setenv("GB_ENVIRONMENT", "STANDALONE")
    assert is_standalone_server() is False  # file/JSON mode beats GB_ENVIRONMENT
    monkeypatch.delenv("GBSERVER_DEPLOYMENT_CONFIG_JSON")
    cfg = tmp_path / "deployment.yaml"
    cfg.write_text("mode: shared\n")
    monkeypatch.setenv("GBSERVER_DEPLOYMENT_CONFIG", str(cfg))
    assert is_standalone_server() is False


def test_forwarded_settings_round_trip():
    """A runner pod given the forwarded env resolves the same explicit settings."""
    server = load_deployment_settings(
        environ={
            "GBSERVER_MODE": "shared",
            "GBSERVER_DEPLOYMENT_NAME": "it's-a-name",  # quote is escaped
            "GBSERVER_SQL_SCHEMA": "s",
            "GBSERVER_HF_ENTERPRISE_ORGANIZATIONS": "a,b",
            # The runner renders the steps' sidecar image from it.
            "GBSERVER_IMAGE_REPOSITORY": "reg.example/ns/gbserver",
            "GBSERVER_IMAGE_PULL_SECRETS": "s1,s2",
        }
    )
    env = forwarded_settings_env(server)
    assert "'" not in next(iter(env.values()))
    runner = load_deployment_settings(environ=env)
    assert runner == server


def test_runtime_config_file_doubles_as_deployment_config(tmp_path):
    """An old --server-runtime-config file (GBEnvConfig keys) still resolves."""
    cfg = tmp_path / "runtime.yaml"
    cfg.write_text(
        "env: CUSTOM\nlakehouse_environment: ''\ndefault_pod_namespace: ns1\n"
        "default_sql_schema: schema1\nspace_config_branch_name: cfg\n"
    )
    s = load_deployment_settings(environ={"GBSERVER_DEPLOYMENT_CONFIG": str(cfg)})
    assert (s.default_pod_namespace, s.default_sql_schema) == ("ns1", "schema1")
    assert s.space_config_branch_name == "cfg"
    assert (s.deployment_name, s.mode) == ("CUSTOM", "shared")  # `env` key, as before


def test_gb_environment_warning_is_left_to_the_gbserver_command(monkeypatch):
    """Loading the settings doesn't warn: the gb CLI loads them too and warns itself."""
    from unittest.mock import patch

    from gbserver.types import deployment

    monkeypatch.setenv("GB_ENVIRONMENT", "STAGING")
    for name in ("GBSERVER_MODE", "GBSERVER_DEPLOYMENT_NAME"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(deployment, "_legacy_in_use", None)
    monkeypatch.setattr(deployment, "_warned_gb_environment", False)
    with patch.object(deployment, "logger") as log:
        load_deployment_settings()
        log.warning.assert_not_called()
        deployment.warn_legacy_gb_environment()
        deployment.warn_legacy_gb_environment()
    log.warning.assert_called_once()
    assert log.warning.call_args.args[1] == "STAGING"


@pytest.mark.parametrize(
    "repo",
    [
        "quay.io/my-org/gbserver",
        "localhost:5000/gbserver",
        "registry.example.com/a/gb-dev/gbserver",
        "127.0.0.1:5000/ns/gbserver",
        "my-org/gbserver",  # Docker Hub
        "gbserver",
    ],
)
def test_image_repository_accepts_repositories(repo):
    s = load_deployment_settings(environ={"GBSERVER_IMAGE_REPOSITORY": repo})
    assert s.image_repository == repo


@pytest.mark.parametrize(
    "repo",
    [
        "quay.io/my-org/gbserver:t1",  # the tag is GBSERVER_IMAGE_TAG
        "quay.io/my-org/gbserver@sha256:abc",
        "quay.io/my-org/",
        "quay.io/My-Org/gbserver",  # repository paths are lowercase
        'quay.io/my-org/x"y',
    ],
)
def test_image_repository_rejects_tags_and_bad_values(repo):
    with pytest.raises(
        ValueError, match=r"GBSERVER_IMAGE_REPOSITORY.*without tag or digest"
    ):
        load_deployment_settings(environ={"GBSERVER_IMAGE_REPOSITORY": repo})


@pytest.mark.parametrize("raw", ["Bad_Name", "x'y", "-lead"])
def test_image_pull_secrets_must_be_k8s_names(raw):
    with pytest.raises(
        ValueError, match=r"GBSERVER_IMAGE_PULL_SECRETS.*k8s Secret name"
    ):
        load_deployment_settings(environ={"GBSERVER_IMAGE_PULL_SECRETS": raw})
