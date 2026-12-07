# SPDX-License-Identifier: Apache-2.0

"""Tests for the build status/lineage link (issue #260)."""

import pytest

import gbserver.types.constants as gb_constants
from gbcommon.types.gbenvconfig import gb_environment_config
from gbserver.utils.utils import get_build_status_link

BUILD_ID = "f0d202bd-6341-4bef-a62d-032ae81a71fb"


@pytest.fixture(autouse=True)
def _no_web_ui_url_override(monkeypatch):
    monkeypatch.delenv("GB_WEB_UI_URL", raising=False)


@pytest.mark.parametrize("env", ["PROD", "STAGING", "DEV"])
def test_deployed_envs_use_their_dashboard(monkeypatch, env):
    config = gb_environment_config(env)
    monkeypatch.setattr(gb_constants, "GB_ENVIRONMENT_CONFIG", config)
    assert get_build_status_link(BUILD_ID) == f"{config.web_ui_url}/builds/{BUILD_ID}"


def test_link_follows_constants_reload(monkeypatch):
    """The config is read at call time, so a reload to STANDALONE is honoured."""
    monkeypatch.setattr(
        gb_constants, "GB_ENVIRONMENT_CONFIG", gb_environment_config("PROD")
    )
    monkeypatch.setattr(
        gb_constants, "GB_ENVIRONMENT_CONFIG", gb_environment_config("STANDALONE")
    )
    link = get_build_status_link(BUILD_ID)
    assert link == f"http://localhost:8080/dashboard/builds/{BUILD_ID}"
    assert "llm-build-prod" not in link


def test_web_ui_url_env_overrides_config(monkeypatch):
    monkeypatch.setattr(
        gb_constants, "GB_ENVIRONMENT_CONFIG", gb_environment_config("STANDALONE")
    )
    monkeypatch.setenv("GB_WEB_UI_URL", "http://127.0.0.1:9123/dashboard")
    assert (
        get_build_status_link(BUILD_ID)
        == f"http://127.0.0.1:9123/dashboard/builds/{BUILD_ID}"
    )
