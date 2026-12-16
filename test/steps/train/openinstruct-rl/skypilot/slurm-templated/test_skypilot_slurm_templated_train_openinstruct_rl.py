# SPDX-License-Identifier: Apache-2.0

"""openinstruct-rl end to end on a SLURM site (two GPUs).

SUCCESS proves the SLURM path: hfpull steps stage the base model and the bound
dataset onto shared storage, the image runs under Pyxis from the shared .sqsh
cache, the step converts the dataset, grpo_fast trains with one learner and one
vLLM engine, and the `model` artifact, two mid-run rungs and the
open_instruct_commit metadata are recorded.

**Real cluster.** Extended-suite only, marked ``templated_cluster``, and skipped until
``make templated-envs`` has rendered the ``skypilot-slurm`` environment, and
in CI. The environment authenticates with the space secret its parameter
file's ``SSH_KEY_SECRET`` names, so the space this test runs in must hold that
secret.
The image comes from the environment's shared .sqsh cache (slurm_image_cache,
#560): a cold cache imports it once in a CPU job before the GPU job starts.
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
# No xdist_group: skypilot_integration already puts it in the serialized
# "skypilot" group, and under --dist=loadgroup any other group is a UsageError.
@requires_templated_env("skypilot-slurm")
class TestSkypilotSlurmTemplatedTrainOpeninstructRl(AbstractYamlBuildRunnerTest):
    """openinstruct-rl step: two-GPU GRPO end to end on SLURM."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(14700)  # above buildtest.yaml's timeout_minutes (240)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
