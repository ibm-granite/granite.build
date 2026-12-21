#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""`gb cleanup` removes local files without a login; only --space-repo-fork needs one."""

from unittest.mock import patch

import pytest
from click.testing import CliRunner

from gbcli.cli import gbcli

pytestmark = pytest.mark.standalone


@pytest.fixture
def gb_config(monkeypatch, tmp_path):
    config_dir = tmp_path / "gbcli"
    config_dir.mkdir()
    monkeypatch.setenv("GB_CONFIG", str(config_dir))
    monkeypatch.delenv("GB_ENVIRONMENT", raising=False)  # default: GitHub provider
    return config_dir


def test_cleanup_config_works_logged_out(gb_config):
    # An unparsable config is exactly the case the error message sends here.
    (gb_config / "config").write_text("not = [valid toml")
    result = CliRunner().invoke(gbcli, ["cleanup", "--config", "--skip-version-check"])
    assert result.exit_code == 0, result.output
    assert "successfully removed" in result.output
    assert not (gb_config / "config").exists()


def test_token_only_fetched_for_space_repo_fork(gb_config):
    with patch(
        "gbcli.commands.command_cleanup.get_user_token", return_value="t"
    ) as token:
        CliRunner().invoke(gbcli, ["cleanup", "--config", "--skip-version-check"])
        token.assert_not_called()
        with (
            patch(
                "gbcli.client.client.remove_user_fork_from_default", return_value="o/r"
            ),
            # Keep it off the "Open the browser?" path.
            patch(
                "gbcli.commands.command_cleanup.check_runnable_browser",
                return_value=False,
            ),
        ):
            CliRunner().invoke(
                gbcli, ["cleanup", "--space-repo-fork", "--skip-version-check"]
            )
        token.assert_called_once()
