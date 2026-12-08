#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""`gb config`, `gb auth login --server`, `--context` and `gb cleanup --legacy`."""

from unittest.mock import patch

import pytest
import toml
from click.testing import CliRunner

from gbcli.cli import gbcli
from gbcli.utils import context as ctxmod
from gbcommon.types.deploymentconfig import AuthInfo, DeploymentConfig, DeploymentInfo

pytestmark = pytest.mark.standalone

SERVER = "https://gb.example.com"


@pytest.fixture(autouse=True)
def gbdir(monkeypatch, tmp_path):
    for name in ("GBSERVER_HOST", "GB_CONTEXT", "GB_ENVIRONMENT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GB_CONFIG", str(tmp_path))
    return tmp_path


def _apikey_server(name="Team-A"):
    return DeploymentConfig(
        deployment=DeploymentInfo(name=name, mode="standalone"),
        auth=AuthInfo(
            providers=["apikey"], default_provider="apikey", requires_token=False
        ),
    )


def _run(*args, input=None):
    return CliRunner().invoke(gbcli, list(args), input=input)


def _login(*extra, config=None):
    with patch.object(
        ctxmod, "fetch_deployment_config", return_value=config or _apikey_server()
    ):
        return _run(
            "auth", "login", "--server", SERVER + "/", *extra, input="alice\nk\nk\n"
        )


class TestLoginServer:
    def test_creates_and_switches_to_the_context(self, gbdir):
        result = _login()
        assert result.exit_code == 0, result.output
        assert (
            'Switched to context "team-a"' in result.output
        )  # server's name, sanitized
        cfg = toml.load(gbdir / "config")
        assert cfg["current-context"] == "team-a"
        assert cfg["contexts"]["team-a"]["server"] == SERVER
        creds = toml.load(gbdir / "credentials")["contexts"]["team-a"]
        assert creds == {
            "provider": "apikey",
            "gbserver": {"api_key": "k", "login": "alice"},
        }

    def test_explicit_name(self, gbdir):
        assert _login("--context", "mine").exit_code == 0
        assert "mine" in toml.load(gbdir / "config")["contexts"]

    def test_name_bound_to_another_server_is_refused(self, gbdir):
        ctxmod.save_context("team-a", "https://other.example.com")
        result = _login()
        assert result.exit_code != 0 and "already points" in result.output
        assert toml.load(gbdir / "config").get("current-context") is None

    def test_provider_the_server_does_not_offer_is_refused(self):
        result = _login("--sso")
        assert result.exit_code != 0 and "does not accept 'sso'" in result.output

    def test_failed_login_saves_nothing(self, gbdir):
        with patch(
            "gbcli.client.GBClient.Auth.login_gbserver", side_effect=RuntimeError("no")
        ):
            result = _login()
        assert result.exit_code != 0
        assert not (gbdir / "config").exists()

    def test_gbserver_flag_is_a_deprecated_alias(self):
        result = _login("--gbserver")
        assert result.exit_code == 0 and "--gbserver is deprecated" in result.output


class TestConfigCommands:
    def test_fresh_install_lists_local(self):
        result = _run("config", "get-contexts")
        assert result.exit_code == 0 and "local" in result.output
        assert _run("config", "current-context").output.strip() == "local"

    def test_use_rename_delete(self, gbdir):
        ctxmod.save_context("a", SERVER)
        assert _run("config", "use-context", "a").exit_code == 0
        assert _run("config", "current-context").output.strip() == "a"
        assert _run("config", "use-context", "nope").exit_code != 0

        (gbdir / "credentials").write_text('[contexts.a]\nprovider = "github"\n')
        assert _run("config", "rename-context", "a", "b").exit_code == 0
        assert _run("config", "current-context").output.strip() == "b"
        assert "b" in toml.load(gbdir / "credentials")["contexts"]

        assert _run("config", "delete-context", "b").exit_code == 0
        assert toml.load(gbdir / "credentials")["contexts"] == {}
        assert _run("config", "current-context").output.strip() == "local"

    def test_view_and_refresh(self, gbdir):
        ctxmod.save_context("a", SERVER)
        with patch.object(
            ctxmod, "fetch_deployment_config", return_value=_apikey_server()
        ):
            assert _run("config", "refresh", "a").exit_code == 0
        view = _run("config", "view", "a")
        assert (
            view.exit_code == 0
            and "Team-A" in view.output
            and "source: server" in view.output
        )


def test_context_flag_on_a_subcommand(gbdir):
    ctxmod.save_context("a", SERVER, _apikey_server())
    with patch("gbcli.services.service_version.get_server_version") as version:
        version.return_value = {"git_commit": "abc"}
        result = _run("version", "--context", "a")
    assert result.exit_code == 0, result.output
    assert version.call_args.args[1] == SERVER


def test_cleanup_legacy(gbdir):
    (gbdir / "config").write_text("[gb.spaces]\nexpiration_timestamp = 1.0\n")
    (gbdir / "credentials").write_text(
        '[user]\ndefault_provider = "sso"\n[user.sso]\nid_token = "t"\n'
        '[user.github]\ntoken = "gh"\n'
    )
    # Not migrated yet: refuse.
    assert _run("cleanup", "--legacy", "--skip-version-check").exit_code != 0
    with patch.object(ctxmod, "legacy_server_url", return_value=SERVER):
        _run("config", "get-contexts")  # any command migrates
    result = _run("cleanup", "--legacy", "--skip-version-check")
    assert result.exit_code == 0, result.output
    assert "gb" not in toml.load(gbdir / "config")
    user = toml.load(gbdir / "credentials")["user"]
    assert user == {"github": {"token": "gh"}}  # GitHub tokens are still read here


def test_cleanup_config_asks_before_deleting_contexts(gbdir):
    ctxmod.save_context("a", SERVER)
    result = _run("cleanup", "--config", "--skip-version-check", input="n\n")
    assert (gbdir / "config").exists() and "deletes contexts: a" in result.output
    assert _run("cleanup", "--config", "--yes", "--skip-version-check").exit_code == 0
    assert not (gbdir / "config").exists()
