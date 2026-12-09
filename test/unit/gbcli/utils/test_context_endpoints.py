#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Server URLs and advertised values: resolved per call from the active context.

``GBSERVER_HOST`` and ``GB_WEB_UI_URL`` still retarget the client (CLI and
GBClient) at an external deployment; no module reload is needed any more.
"""

import pytest

from gbcli.utils import context

pytestmark = pytest.mark.standalone

EXTERNAL_HOST = "https://gbserver.external.example.com"
EXTERNAL_WEB_UI = "https://dashboard.external.example.com"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ("GBSERVER_HOST", "GB_WEB_UI_URL", "GB_CONTEXT", "GB_ENVIRONMENT"):
        monkeypatch.delenv(name, raising=False)


class TestGbserverHostOverride:
    def test_override_wins_when_set(self, monkeypatch):
        monkeypatch.setenv("GBSERVER_HOST", EXTERNAL_HOST)
        assert context.server_url() == EXTERNAL_HOST

    def test_derived_api_urls_use_the_override(self, monkeypatch):
        monkeypatch.setenv("GBSERVER_HOST", EXTERNAL_HOST + "/api/v1/")
        assert context.server_api("builds") == f"{EXTERNAL_HOST}/api/v1/builds/"
        assert context.server_api("artifacts") == f"{EXTERNAL_HOST}/api/v1/artifacts/"
        assert context.server_api("secrets") == f"{EXTERNAL_HOST}/api/v1/secrets/"
        assert context.server_api("spaces") == f"{EXTERNAL_HOST}/api/v1/spaces/"
        assert context.server_api("lineage") == f"{EXTERNAL_HOST}/api/v1/lineage/"
        assert context.server_api("logs") == f"{EXTERNAL_HOST}/api/v1/logs/"

    def test_unset_means_the_implicit_local_server(self, monkeypatch):
        monkeypatch.setenv("GBSERVER_PORT", "18080")
        assert context.server_url() == "http://127.0.0.1:18080"

    @pytest.mark.parametrize("gb_env", ["PROD", "STANDALONE"])
    def test_host_override_ignores_gb_environment(self, monkeypatch, gb_env):
        from gbcommon.types.deploymentconfig import DeploymentConfig

        monkeypatch.setattr(
            context, "fetch_deployment_config", lambda server: DeploymentConfig()
        )
        monkeypatch.setenv("GB_ENVIRONMENT", gb_env)
        monkeypatch.setenv("GBSERVER_HOST", EXTERNAL_HOST)
        monkeypatch.setenv("GB_WEB_UI_URL", EXTERNAL_WEB_UI)
        assert context.server_url() == EXTERNAL_HOST
        assert context.cli_config().web_ui_url == EXTERNAL_WEB_UI


class TestWebUiUrl:
    def test_override_wins_when_set(self, monkeypatch):
        monkeypatch.setenv("GB_WEB_UI_URL", EXTERNAL_WEB_UI)
        assert context.cli_config().web_ui_url == EXTERNAL_WEB_UI

    def test_falls_back_to_the_deployment_config(self):
        from gbcommon.types.deploymentconfig import DeploymentConfig

        cfg = DeploymentConfig(web_ui_url="https://ui.example.com")
        context.save_context("a", "https://a.example.com", cfg)
        context.set_current_context("a")
        context.reset_cache()
        assert context.cli_config().web_ui_url == "https://ui.example.com"

    def test_build_links_follow_the_active_context(self, monkeypatch):
        from gbcli.utils import utils

        monkeypatch.setenv("GB_WEB_UI_URL", EXTERNAL_WEB_UI)
        assert utils.get_build_lineage_url("b-123") == f"{EXTERNAL_WEB_UI}/builds/b-123"

    def test_no_build_link_without_a_web_ui(self, monkeypatch):
        from gbcli.utils import utils
        from gbcommon.types.deploymentconfig import DeploymentConfig

        monkeypatch.setattr(context, "cli_config", lambda: DeploymentConfig())
        monkeypatch.setattr(utils, "cli_config", lambda: DeploymentConfig())
        assert utils.get_build_lineage_url("b-123") == ""


class TestAssetsRepo:
    def _deployment(self, assets_repo):
        from gbcommon.types.deploymentconfig import DeploymentConfig, SpacesInfo

        cfg = DeploymentConfig(spaces=SpacesInfo(assets_repo=assets_repo))
        context.save_context("a", "https://a.example.com", cfg)
        context.set_current_context("a")
        context.reset_cache()

    def test_advertised_by_the_server(self, monkeypatch):
        monkeypatch.delenv("GBCLI_ASSETS_REPO_URL", raising=False)
        self._deployment("https://git.example.com/org/assets.git")
        assert (
            context.cli_config().spaces.assets_repo
            == "https://git.example.com/org/assets.git"
        )

    def test_client_override_wins(self, monkeypatch):
        monkeypatch.setenv("GBCLI_ASSETS_REPO_URL", "https://other.example.com/x.git")
        self._deployment("https://git.example.com/org/assets.git")
        assert (
            context.cli_config().spaces.assets_repo == "https://other.example.com/x.git"
        )

    def test_none_without_either(self, monkeypatch):
        monkeypatch.delenv("GBCLI_ASSETS_REPO_URL", raising=False)
        self._deployment(None)
        assert not context.cli_config().spaces.assets_repo
