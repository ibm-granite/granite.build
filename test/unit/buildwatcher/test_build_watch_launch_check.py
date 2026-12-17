# SPDX-License-Identifier: Apache-2.0

"""build-watch with job runners refuses to start without a runner image or template."""

from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from gbserver.commands import command_build_watch
from gbserver.types import constants
from gbserver.types.deployment import GBServerDeploymentSettings

pytestmark = pytest.mark.standalone


def _settings(template):
    return GBServerDeploymentSettings(buildwatcher_deployment_yaml=str(template))


def test_bundled_template_and_an_image_are_launchable(monkeypatch):
    monkeypatch.setattr(constants, "BUILDRUNNERJOB_IMAGE_OVERRIDE", "r/gbserver:t")
    monkeypatch.setattr(constants, "DEPLOYMENT_SETTINGS", GBServerDeploymentSettings())
    assert (
        command_build_watch.job_runner_problems() == []
    )  # default: the bundled template


def test_missing_image_and_template_are_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(constants, "BUILDRUNNERJOB_IMAGE_OVERRIDE", "")
    monkeypatch.setattr(
        constants, "DEPLOYMENT_SETTINGS", _settings(tmp_path / "none.yaml")
    )
    problems = command_build_watch.job_runner_problems()
    assert len(problems) == 2
    assert "build-runner image" in problems[0] and "none.yaml" in problems[1]


class _Watcher:
    started = False

    def __init__(self, runner_type):
        self.config = SimpleNamespace(buildrunner_type=runner_type)

    def start_and_wait(self):
        _Watcher.started = True

    def stop(self):
        pass


@pytest.mark.parametrize("runner_type,refused", [("job", True), ("thread", False)])
def test_build_watch_refuses_to_start(monkeypatch, runner_type, refused):
    _Watcher.started = False
    monkeypatch.setattr(
        command_build_watch, "BuildWatcher", lambda **_: _Watcher(runner_type)
    )
    monkeypatch.setattr(
        command_build_watch, "job_runner_problems", lambda: ["no image"]
    )
    result = CliRunner().invoke(command_build_watch.cli, [])
    assert (result.exit_code == 2) is refused
    assert _Watcher.started is not refused
