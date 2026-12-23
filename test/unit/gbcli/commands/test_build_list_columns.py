#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""`gb build list` prints each header over its own values (#1070)."""

from unittest.mock import MagicMock, patch

import pytest
from click.testing import CliRunner

from gbcli.commands.command_build import cli as build_cli

_BUILD = {
    "build_id": "00000000-0000-0000-0000-000000000000",
    "name": "example-build",
    "description": "an example",
    "user": "user@example.com",
    "space_name": "public",
    "tags": ["smoke"],
    "status": "Cancelled",
    "start_time": "2026-01-01T00:00:00Z",
}

_KEY_OF = {
    "BUILD_ID": "build_id",
    "NAME": "name",
    "DESCRIPTION": "description",
    "USER": "user",
    "SPACE_NAME": "space_name",
    "TAGS": "tags",
    "STATUS": "status",
}


@pytest.mark.parametrize("all_spaces", [False, True], ids=["one-space", "all-spaces"])
@pytest.mark.parametrize("all_users", [False, True], ids=["mine", "all-users"])
@pytest.mark.parametrize("wide", [False, True], ids=["narrow", "wide"])
def test_each_header_sits_over_its_own_values(all_spaces, all_users, wide):
    args = ["list", "--show-all", "--skip-version-check"]
    args += ["--all-spaces"] if all_spaces else []
    args += ["--all"] if all_users else []
    args += ["--wide"] if wide else []

    client = MagicMock()
    client.Build.return_value.build_list.return_value = {
        "items": [dict(_BUILD)],
        "count": 1,
    }
    client.Space.return_value.list_spaces.return_value = [{"name": "public"}]
    with (
        patch("gbcli.commands.command_build.GBClient", client),
        patch("gbcli.commands.command_build.get_user_token", return_value="token"),
        patch("gbcli.commands.command_build.enforce_version_check"),
        patch("gbcli.commands.command_build.render_plain", return_value="") as render,
    ):
        result = CliRunner().invoke(build_cli, args)

    assert result.exit_code == 0, result.output
    rows, headers = render.call_args.args
    assert ("USER" in headers) is all_users
    assert ("SPACE_NAME" in headers) is all_spaces
    assert ("DESCRIPTION" in headers) is wide
    assert headers[-1] == "START_TIME"
    assert len(rows) == 1 and len(rows[0]) == len(headers)
    for header, value in zip(headers[:-1], rows[0][:-1]):
        assert value == _BUILD[_KEY_OF[header]], header
