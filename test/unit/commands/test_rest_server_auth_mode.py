#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Startup checks of GBSERVER_AUTH_MODE in the REST server command."""

import os
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from gbserver.commands.command_rest_server import cli


@pytest.mark.parametrize("mode", ["githb", "not-a-mode"])
def test_unknown_auth_mode_refuses_to_start(mode):
    """A misspelled or unknown mode is an error, not a fallback to github."""
    with (
        patch.dict(os.environ, {"GBSERVER_AUTH_MODE": mode}),
        patch(
            "gbserver.commands.command_rest_server._configure_analytics_env"
        ) as start,
    ):
        result = CliRunner().invoke(cli, [])

    assert result.exit_code == 1
    start.assert_not_called()


_OIDC_REQUIRED = {
    "GBSERVER_OIDC_ISSUER": "https://idp.example.com",
    "GBSERVER_OIDC_CLIENT_ID": "id",
    "GBSERVER_OIDC_CLIENT_SECRET": "secret",
    "GBSERVER_OIDC_CALLBACK_URL": "https://gbserver.example.com/api/v1/auth/callback",
}


@pytest.mark.parametrize("missing", sorted(_OIDC_REQUIRED))
def test_oidc_mode_requires_settings(monkeypatch, missing):
    for var, value in _OIDC_REQUIRED.items():
        monkeypatch.setenv(var, value)
    monkeypatch.delenv(missing)
    monkeypatch.setenv("GBSERVER_AUTH_MODE", "oidc")
    with patch(
        "gbserver.commands.command_rest_server._configure_analytics_env"
    ) as start:
        result = CliRunner().invoke(cli, [])

    assert result.exit_code == 1
    start.assert_not_called()
