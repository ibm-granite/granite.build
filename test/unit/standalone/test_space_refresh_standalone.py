#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""``gb space list --refresh`` is blocked in standalone mode.

In standalone mode spaces are always fetched fresh from the local gbserver and the local
cache/profile that ``--refresh`` repopulates is never used (writing it would also corrupt
~/.gbcli/config). The flag should warn and exit non-zero instead.
"""

import importlib
from unittest.mock import PropertyMock, patch

from click.testing import CliRunner

from gbcommon.types.deploymentconfig import DeploymentConfig

# Assert against result.output (combined stdout+stderr): CliRunner mixes the streams by
# default on Click 8.1.x, where accessing result.stderr raises.
WARNING_FRAGMENT = "'--refresh' is currently not supported in standalone mode"


def _space_cli():
    module = importlib.import_module("gbcli.commands.command_space")
    return module.cli


class TestSpaceRefreshStandalone:
    def test_refresh_blocked_in_standalone(self):
        """`space list --all --refresh` should warn and exit non-zero in standalone."""
        runner = CliRunner()
        result = runner.invoke(
            _space_cli(),
            ["list", "--all", "--refresh", "--skip-version-check"],
            env={"GBSERVER_MODE": "standalone"},
        )

        assert result.exit_code != 0, (
            f"'space list --all --refresh' should exit non-zero in standalone mode, "
            f"got {result.exit_code}"
        )
        assert (
            WARNING_FRAGMENT in result.output
        ), f"expected --refresh standalone warning, got: {result.output!r}"

    def test_refresh_not_blocked_outside_standalone(self):
        """Outside standalone the --refresh guard must not fire (no warning)."""
        runner = CliRunner()
        # The command may fail later (no gbserver/credentials), but it must not emit the
        # standalone --refresh warning.
        with patch.object(
            DeploymentConfig,
            "spaces_from_server",
            new_callable=PropertyMock,
            return_value=False,
        ):
            result = runner.invoke(
                _space_cli(), ["list", "--all", "--refresh", "--skip-version-check"]
            )

        assert WARNING_FRAGMENT not in result.output, (
            f"--refresh standalone warning should not appear outside standalone mode, "
            f"got: {result.output!r}"
        )
