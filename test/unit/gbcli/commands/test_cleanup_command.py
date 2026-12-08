#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""`gb cleanup` removes local files without a login; only --space-repo-fork needs one."""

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


def test_space_repo_fork_still_requires_login(gb_config):
    result = CliRunner().invoke(
        gbcli, ["cleanup", "--space-repo-fork", "--skip-version-check"]
    )
    assert result.exit_code != 0
    assert "not logged in" in result.output.lower()
