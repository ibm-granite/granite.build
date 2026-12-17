# SPDX-License-Identifier: Apache-2.0

"""Command-step target on a native LSF cluster (``type: Lsf``) with real hf:// I/O.

Runs a single builtin ``command`` step (``builtins/steps/lsf/command``, submitted with
bsub) against ``space://home/environments/lsf``: the developer's rendering of
``configurations/templates/environments/lsf/``. The test skips, saying to run
``make templated-envs``, until that environment is rendered, and on SPS CI/CD hosts.

The target's hf:// input and output make buildrunner queue an hfpull before and an
hfpush after the command (step_count 3). The output is pushed to a Hugging Face
dataset repo, so this test REQUIRES HF_TOKEN with write access and is
@extended_testing_only. The space secret the environment's ``login_node_ssh_key``
names must hold the cluster's SSH private key.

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
from libgbtest.hfpush import HfPushCleanupMixin
from libgbtest.live_env import requires_env
from libgbtest.templated_envs import requires_templated_env

pytestmark = pytest.mark.templated_cluster


@extended_testing_only
@pytest.mark.xdist_group(name="buildtest_lsf")
@requires_templated_env("lsf")
@requires_env("HF_TOKEN")
# above buildtest.yaml's timeout_minutes (30); pyproject's global 1200s would kill it first
@pytest.mark.timeout(2100)
class TestLsf1Step(HfPushCleanupMixin, AbstractYamlBuildRunnerTest):
    """Single command step on native LSF, real hf:// I/O."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__) / "1step"
