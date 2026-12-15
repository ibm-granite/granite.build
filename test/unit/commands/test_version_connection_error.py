#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""`gb version` errors: an unreachable server gets the neutral connection hint;
a server that answers with an error gets what it returned."""

from unittest.mock import patch

import requests
from click.testing import CliRunner

from gbcli.commands.command_version import cli as version_cli
from gbcli.utils.gbconstants import SERVER_CONNECTION_HINT
from gbcli.utils.gbserver_errors import GBServerHTTPError


@patch("gbcli.commands.command_version.get_user_token", return_value="token")
@patch("gbcli.services.service_version.server_url", return_value="http://x")
@patch(
    "gbcli.services.service_version.get_server_version",
    side_effect=requests.exceptions.ConnectionError("refused"),
)
def test_unreachable_server_prints_the_hint(_mock_get, _mock_url, _mock_token):
    result = CliRunner().invoke(version_cli, [])
    assert result.exit_code == 1, result.output
    assert f"Unable to connect to the server. {SERVER_CONNECTION_HINT}" in result.output
    assert "VPN" not in result.output


@patch("gbcli.commands.command_version.get_user_token", return_value="token")
@patch("gbcli.services.service_version.server_url", return_value="http://x")
@patch(
    "gbcli.services.service_version.get_server_version",
    side_effect=GBServerHTTPError(500, "Internal Server Error"),
)
def test_server_error_is_not_reported_as_a_connection_failure(
    _mock_get, _mock_url, _mock_token
):
    result = CliRunner().invoke(version_cli, [])
    assert result.exit_code == 1, result.output
    assert "gbserver returned '500 Internal Server Error'." in result.output
    assert "Unable to connect" not in result.output


def test_hint_names_a_command_that_shows_the_server():
    assert "VPN" not in SERVER_CONNECTION_HINT
    assert "'gb config view'" in SERVER_CONNECTION_HINT
