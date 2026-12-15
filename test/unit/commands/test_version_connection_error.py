#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""`gb version` against an unreachable server prints the neutral hint and exits 1."""

from unittest.mock import patch

from click.testing import CliRunner

from gbcli.commands.command_version import cli as version_cli
from gbcli.utils.gbconstants import SERVER_CONNECTION_HINT


def _fail_like_an_unreachable_server(_quiet, callback):
    callback("error", {"reason": "Connection refused"})


@patch("gbcli.commands.command_version.get_user_token", return_value="token")
@patch("gbcli.commands.command_version.GBClient")
def test_unreachable_server_prints_the_hint(mock_client, _mock_token):
    mock_client.Version.return_value.get_gbserver_version.side_effect = (
        _fail_like_an_unreachable_server
    )
    result = CliRunner().invoke(version_cli, [])
    assert result.exit_code == 1, result.output
    assert f"Unable to connect to the server. {SERVER_CONNECTION_HINT}" in result.output
    assert "VPN" not in result.output


def test_hint_names_a_real_command():
    assert "VPN" not in SERVER_CONNECTION_HINT
    assert "`gb config current-context`" in SERVER_CONNECTION_HINT
