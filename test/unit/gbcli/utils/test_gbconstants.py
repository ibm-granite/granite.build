#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""gbcli server URLs: resolved per call from the active context.

``GBSERVER_HOST`` and ``GB_WEB_UI_URL`` still retarget the client (CLI and
GBClient) at an external deployment; no module reload is needed any more.
"""

import pytest

from gbcli.utils import context, gbconstants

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
        assert gbconstants.gbserver_instance() == EXTERNAL_HOST

    def test_derived_api_urls_use_the_override(self, monkeypatch):
        monkeypatch.setenv("GBSERVER_HOST", EXTERNAL_HOST + "/api/v1/")
        assert gbconstants.gbserver_build_api() == f"{EXTERNAL_HOST}/api/v1/builds/"
        assert (
            gbconstants.gbserver_artifact_api() == f"{EXTERNAL_HOST}/api/v1/artifacts/"
        )
        assert gbconstants.gbserver_secrets_api() == f"{EXTERNAL_HOST}/api/v1/secrets/"
        assert gbconstants.gbserver_spaces_api() == f"{EXTERNAL_HOST}/api/v1/spaces/"
        assert gbconstants.gbserver_lineage_api() == f"{EXTERNAL_HOST}/api/v1/lineage/"
        assert gbconstants.gbserver_logs_api() == f"{EXTERNAL_HOST}/api/v1/logs/"

    def test_unset_means_the_implicit_local_server(self, monkeypatch):
        monkeypatch.setenv("GBSERVER_PORT", "18080")
        assert gbconstants.gbserver_instance() == "http://127.0.0.1:18080"

    @pytest.mark.parametrize("gb_env", ["PROD", "STANDALONE"])
    def test_host_override_ignores_gb_environment(self, monkeypatch, gb_env):
        monkeypatch.setenv("GB_ENVIRONMENT", gb_env)
        monkeypatch.setenv("GBSERVER_HOST", EXTERNAL_HOST)
        monkeypatch.setenv("GB_WEB_UI_URL", EXTERNAL_WEB_UI)
        assert gbconstants.gbserver_instance() == EXTERNAL_HOST
        assert gbconstants.web_ui_url() == EXTERNAL_WEB_UI


class TestWebUiUrl:
    def test_override_wins_when_set(self, monkeypatch):
        monkeypatch.setenv("GB_WEB_UI_URL", EXTERNAL_WEB_UI)
        assert gbconstants.web_ui_url() == EXTERNAL_WEB_UI

    def test_falls_back_to_the_deployment_config(self):
        from gbcommon.types.deploymentconfig import DeploymentConfig

        cfg = DeploymentConfig(web_ui_url="https://ui.example.com")
        context.save_context("a", "https://a.example.com", cfg)
        context.set_current_context("a")
        context.reset_cache()
        assert gbconstants.web_ui_url() == "https://ui.example.com"

    def test_build_links_follow_the_active_context(self, monkeypatch):
        from gbcli.utils import utils

        monkeypatch.setenv("GB_WEB_UI_URL", EXTERNAL_WEB_UI)
        assert utils.get_build_lineage_url("b-123") == f"{EXTERNAL_WEB_UI}/builds/b-123"


def test_old_constant_names_still_resolve_with_a_warning(monkeypatch):
    monkeypatch.setenv("GBSERVER_HOST", EXTERNAL_HOST)
    with pytest.warns(DeprecationWarning, match="gbserver_build_api"):
        assert gbconstants.GBSERVER_BUILD_API == f"{EXTERNAL_HOST}/api/v1/builds/"
    with pytest.raises(AttributeError):
        gbconstants.NOT_A_CONSTANT
