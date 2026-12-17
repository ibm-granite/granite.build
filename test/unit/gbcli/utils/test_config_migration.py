#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Migration of a pre-context ~/.gbcli, and coexistence with an older gb."""

from unittest.mock import patch

import pytest
import toml

from gbcli.utils import context as ctxmod
from gbcli.utils.config_migration import legacy_shared_server_user, migrate_if_needed
from gbcli.utils.gbcredentials import GBConfig

pytestmark = pytest.mark.standalone

LEGACY_PROD_STAGING = """
[gb.spaces]
expiration_timestamp = 1.0
[[gb.spaces.spaces]]
name = "public"
[gb.spaces.profiles]
default = "public"
[staging.gb.spaces]
expiration_timestamp = 1.0
[[staging.gb.spaces.spaces]]
name = "public"
"""
SSO_CREDENTIALS = """
[user]
default_provider = "sso"
[user.sso]
id_token = "tok"
login = "u"
email = "u@example.com"
[user.github]
token = "gh"
login = "u"
email = "u@example.com"
"""
URLS = {"PROD": "https://prod.example.com", "STAGING": "https://staging.example.com"}


@pytest.fixture(autouse=True)
def gbdir(monkeypatch, tmp_path):
    for name in ("GBSERVER_HOST", "GB_CONTEXT", "GB_ENVIRONMENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GB_CONFIG", str(tmp_path))
    with patch.object(
        ctxmod, "legacy_server_url", side_effect=lambda env: URLS.get(env)
    ):
        yield tmp_path


def _write(gbdir, config=None, credentials=None):
    if config is not None:
        (gbdir / "config").write_text(config)
    if credentials is not None:
        (gbdir / "credentials").write_text(credentials)


def test_prod_and_staging_spaces_with_sso(gbdir, capsys):
    _write(gbdir, LEGACY_PROD_STAGING, SSO_CREDENTIALS)
    assert migrate_if_needed() == ["prod", "staging"]
    cfg = toml.load(gbdir / "config")
    assert cfg["current-context"] == "prod" and cfg["config_version"] == 2
    prod = cfg["contexts"]["prod"]
    assert (prod["server"], prod["legacy_env"]) == (URLS["PROD"], "PROD")
    # Profiles normalized from the pre-array form; legacy sections kept.
    assert prod["spaces"]["profiles"] == [
        {"name": "default", "profile": {"default": "public"}}
    ]
    assert "gb" in cfg and "staging" in cfg
    creds = toml.load(gbdir / "credentials")
    assert creds["contexts"]["prod"] == {
        "provider": "sso",
        "sso": {"id_token": "tok", "login": "u", "email": "u@example.com"},
    }
    assert "staging" not in creds["contexts"]  # an SSO token is per server
    assert "user" in creds  # kept for older gb
    assert "Old entries were kept" in capsys.readouterr().err


def test_gb_environment_selects_the_current_context(gbdir, monkeypatch):
    _write(gbdir, LEGACY_PROD_STAGING, SSO_CREDENTIALS)
    monkeypatch.setenv("GB_ENVIRONMENT", "staging")
    migrate_if_needed()
    assert toml.load(gbdir / "config")["current-context"] == "staging"
    assert "sso" in toml.load(gbdir / "credentials")["contexts"]["staging"]


def test_credentials_only_user_gets_prod(gbdir):
    _write(gbdir, credentials='[user.github]\ntoken = "gh"\nlogin = "u"\nemail = "e"\n')
    assert migrate_if_needed() == ["prod"]
    assert toml.load(gbdir / "credentials")["contexts"]["prod"]["provider"] == "github"


@pytest.mark.parametrize(
    "credentials",
    [None, '[user]\ndefault_provider = "apikey"\n[user.gbserver]\napi_key = "k"\n'],
)
def test_standalone_or_new_user_is_left_alone(gbdir, credentials):
    _write(gbdir, credentials=credentials)
    assert not legacy_shared_server_user()
    assert migrate_if_needed() == []
    assert not (gbdir / "config").exists()


def test_runs_once(gbdir):
    _write(gbdir, LEGACY_PROD_STAGING, SSO_CREDENTIALS)
    migrate_if_needed()
    assert migrate_if_needed() == []
    assert not legacy_shared_server_user()  # migrated: never fails closed afterwards


def test_no_url_source_writes_nothing(gbdir):
    _write(gbdir, LEGACY_PROD_STAGING)
    with patch.object(ctxmod, "legacy_server_url", return_value=None):
        assert migrate_if_needed() == []
    assert "contexts" not in toml.load(gbdir / "config")


def test_migrated_context_is_selected_and_reads_the_copied_cache(gbdir):
    _write(gbdir, LEGACY_PROD_STAGING, SSO_CREDENTIALS)
    ctxmod.reset_cache()
    ctx = ctxmod.active_context()
    assert (ctx.name, ctx.is_saved) == ("prod", True)
    assert ctxmod.spaces_section() == "contexts.prod.spaces"
    assert GBConfig().get("spaces", ctxmod.spaces_section()) == [{"name": "public"}]


def test_older_gb_round_trip_keeps_the_new_keys(gbdir):
    """An older gb load-modify-dumps the whole file; contexts must survive."""
    _write(gbdir, LEGACY_PROD_STAGING, SSO_CREDENTIALS)
    migrate_if_needed()
    data = toml.load(gbdir / "config")
    data["gb"]["spaces"]["expiration_timestamp"] = 2.0  # what the old gb writes
    (gbdir / "config").write_text(toml.dumps(data))
    after = toml.load(gbdir / "config")
    assert after["contexts"] == data["contexts"]
    assert after["current-context"] == "prod"
