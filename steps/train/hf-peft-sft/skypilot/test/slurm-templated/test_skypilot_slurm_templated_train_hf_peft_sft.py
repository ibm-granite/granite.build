# SPDX-License-Identifier: Apache-2.0

"""hf-peft-sft end to end on a SLURM site (GPU partition, two H200s per target).

SUCCESS proves the SLURM path for the two sharded modes: LoRA under FSDP on a
bound dataset and QLoRA under DeepSpeed ZeRO-3, ClearML offline. hfpull steps
stage the inputs onto shared storage, the image runs under Pyxis from the shared
.sqsh cache, and each `adapter` artifact plus the method/peft_version metadata
are recorded.

A templated cluster reached through the local space, so marked `templated_cluster`. Skips until
``make templated-envs`` has rendered the ``skypilot-slurm`` environment, and
in CI/CD. The environment authenticates with the space secret its parameter
file's ``SSH_KEY_SECRET`` names (``CLUSTER_SSH_PRIVATE_KEY`` in the example
parameters), so the space this test runs in must hold that secret.
The image comes from the environment's shared .sqsh cache
(slurm_image_cache): a cold cache imports it once in a CPU job before the
GPU job starts.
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
class TestSkypilotSlurmTemplatedTrainHfPeftSft(AbstractYamlBuildRunnerTest):
    """hf-peft-sft step: sharded LoRA/QLoRA SFT end to end on a SLURM site."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(18300)  # above buildtest.yaml's timeout_minutes (300)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
