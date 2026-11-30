# SPDX-License-Identifier: Apache-2.0

"""openinstruct-sft end to end on a SLURM cluster (GPU partition, one GPU).

SUCCESS proves the SLURM path: hfpull steps stage the base model and the bound
dataset onto the shared filesystem, the image runs under Pyxis from the shared
.sqsh cache, finetune.py trains with ClearML on (offline mode) and plain
accelerate, and the `model` artifact plus the open_instruct_commit metadata are
recorded.

**Real cluster.** Extended-suite only. The environment is ``file:site-env``: the
shared SLURM template (recipes/environments/skypilot-slurm.template.yaml)
rendered with your site file by ``make -C steps/train/openinstruct-sft/skypilot
test-env SITE=<site file>``, which renders the published copy under
test-data/steps/ too. Skips until it is rendered and the local space holds the
SSH key secret it names (the site file's ``SSH_KEY_SECRET``; ``gb secret create
<name> --from-file <private key>``), and in SPS CI/CD. The image comes from the
environment's shared .sqsh cache (slurm_image_cache, #560): a cold cache imports
it once in a CPU job before the GPU job starts.
"""

import os
from pathlib import Path

import pytest
from libgbtest.buildrunner.buildtest import (
    AbstractYamlBuildRunnerTest,
    get_test_data_dir_for,
)
from libgbtest.constants import extended_testing_only
from libgbtest.site_env import site_env_skip

pytestmark = pytest.mark.skypilot_integration


@extended_testing_only
# No xdist_group: skypilot_integration already puts it in the serialized
# "skypilot" group, and under --dist=loadgroup any other group is a UsageError.
@site_env_skip(__file__)
@pytest.mark.skipif(
    os.environ.get("RUNNING_IN_CICD", "False").lower() == "true",
    reason="No site file or cluster SSH key on SPS CI/CD hosts",
)
class TestSkypilotSlurmSiteTrainOpeninstructSft(AbstractYamlBuildRunnerTest):
    """openinstruct-sft step: single-GPU SFT end to end on a SLURM cluster."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding build.yaml, buildtest.yaml and site-env/."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(14700)  # above buildtest.yaml's timeout_minutes (240)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
