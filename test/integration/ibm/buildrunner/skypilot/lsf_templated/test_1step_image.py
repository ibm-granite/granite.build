# SPDX-License-Identifier: Apache-2.0

"""Containerized command-step target on BlueVela LSF (via Skypilot).

Runs a single `command` step whose `command_config.image` is set, so the command
executes INSIDE a container. On LSF this goes through enroot (the bluevela
environment's cloud_config.lsf.cluster_configs.bluevela.enroot section), which is
the LSF equivalent of slurm's Pyxis. The non-containerized command path is
covered by test_2target.py; this test is the only coverage for the enroot image
path.

env:// (env_local) I/O is a shared-FS no-op, so the test drives the command step
end-to-end without HF credentials or real pushes.

The fixture's build.yaml and buildtest.yaml live in the directory returned by
_get_yaml_spec_dir below.
"""

from pathlib import Path

import pytest
from libgbtest.buildrunner.buildtest import (
    AbstractYamlBuildRunnerTest,
    get_test_data_dir_for,
)
from libgbtest.constants import extended_testing_only
from libgbtest.templated_envs import requires_templated_env

pytestmark = pytest.mark.ibm


@extended_testing_only
@pytest.mark.xdist_group(name="buildtest_bv")
# No separate container-support probe gate (unlike slurm's
# _slurm_cluster_supports_containers): enroot is declared enabled: true on the
# bluevela environment, so the cluster is expected to support containers.
#
# Runs on space://home/environments/skypilot-lsf, rendered into the GB home's assets by
# `make templated-envs` from the developer's skypilot-lsf.yaml parameter file;
# skipped until then, and on SPS CI/CD hosts (requires_templated_env).
@requires_templated_env("skypilot-lsf")
class TestSkypilotLsfTemplated1StepImage(AbstractYamlBuildRunnerTest):
    """Single command step running inside a container (enroot) on BlueVela LSF."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__) / "1step-image"
