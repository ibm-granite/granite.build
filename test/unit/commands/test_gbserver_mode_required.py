# SPDX-License-Identifier: Apache-2.0

"""Server components refuse to start unless the mode is explicit."""

import pytest
from click.testing import CliRunner

from gbserver.cli import gbserver

pytestmark = pytest.mark.standalone

_NO_MODE = {
    "GBSERVER_MODE": None,
    "GB_ENVIRONMENT": None,
    "GBSERVER_DEPLOYMENT_CONFIG": None,
    "GBSERVER_DEPLOYMENT_CONFIG_JSON": None,
}


@pytest.mark.parametrize("component", ["rest-server", "build-watch", "build-runner"])
def test_component_without_a_mode_is_refused(component):
    result = CliRunner().invoke(gbserver, [component], env=_NO_MODE)
    assert result.exit_code == 2
    assert "needs an explicit mode" in result.output


class _Reached(Exception):
    pass


@pytest.mark.parametrize(
    "env",
    [
        {"GBSERVER_MODE": "shared"},
        {"GBSERVER_MODE": "standalone"},
        {"GB_ENVIRONMENT": "DEV"},
        {"GBSERVER_DEPLOYMENT_CONFIG_JSON": '{"mode": "shared"}'},
    ],
)
def test_explicit_mode_passes_the_mode_check(monkeypatch, env):
    """Stops at the next init step (stubbed), so nothing actually starts."""
    from gbserver.commands import utils

    def reached():
        raise _Reached()

    monkeypatch.setattr(utils, "check_and_init_for_standalone", reached)
    result = CliRunner().invoke(gbserver, ["rest-server"], env={**_NO_MODE, **env})
    assert isinstance(result.exception, _Reached), result.output
