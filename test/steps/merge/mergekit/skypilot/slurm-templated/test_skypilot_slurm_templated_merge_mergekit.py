# SPDX-License-Identifier: Apache-2.0

"""mergekit on slurm-templated: reaching SUCCESS proves a slerp merge of two public
models runs on your SLURM cluster, and its metadata matches the local SLURM test's.

Runs on the templated ``skypilot-slurm`` environment, which ``make templated-envs``
renders from your parameter file. Extended suite only, marked ``templated_cluster``. Skipped until
that environment is rendered, and in SPS CI (``requires_templated_env``). The space
must hold the SSH key secret your parameter file's ``SSH_KEY_SECRET`` names. The step
resolves from your source. Fixtures live in the test-data/ dir mirroring this file
(get_test_data_dir_for), so the pairing holds in both test modes.
"""

from pathlib import Path

import pytest
from libgbtest.buildrunner.buildtest import (
    AbstractYamlBuildRunnerTest,
    get_test_data_dir_for,
)
from libgbtest.constants import extended_testing_only
from libgbtest.templated_envs import requires_templated_env

pytestmark = [pytest.mark.skypilot_integration, pytest.mark.templated_cluster]


@extended_testing_only
# No xdist_group: skypilot_integration already serializes it, and another group is a
# UsageError under --dist=loadgroup.
@requires_templated_env("skypilot-slurm")
class TestSkypilotSlurmTemplatedMergeMergekit(AbstractYamlBuildRunnerTest):
    """mergekit step, end to end on slurm-templated."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(2100)  # above buildtest.yaml's timeout_minutes (30)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
