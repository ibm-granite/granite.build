# SPDX-License-Identifier: Apache-2.0

"""NeMo-RL SFT end to end on skypilot/slurm against a real SLURM GPU node.

The SLURM counterpart of ``test/aws-sft``: the same short SFT run on a tiny base
model, on the site environment's GPU partition (``file:site-env``). Reaching
SUCCESS proves the step's SLURM path: the base model is staged by a separate
hfpull step onto the shared filesystem, the NeMo-RL image runs as a Pyxis/enroot
container from the environment's shared ``.sqsh`` image cache (#560),
``examples/run_sft.py`` trains, ``convert_dcp_to_hf.py`` produces a non-empty HF
dir, and the ``model`` artifact is registered from the step's marker.

**Real cluster.** Extended-suite only. The environment is ``file:site-env``: the
shared SLURM template (recipes/environments/skypilot-slurm.template.yaml)
rendered with your site file by ``make -C steps/train/nemo-rl/skypilot test-env
SITE=<site file>``, which renders the published copy under test-data/steps/ too.
Skips until it is rendered and the local space holds the SSH key secret it names
(the site file's ``SSH_KEY_SECRET``; ``gb secret create <name> --from-file
<private key>``), and in SPS CI/CD.

Fixtures (build.yaml/buildtest.yaml) live in the ``test-data/`` dir mirroring this
file, resolved by the repo's ``test/`` <-> ``test-data/`` helper so the pairing
holds in both test modes (see steps/README.md).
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
class TestSkypilotSlurmNemoRlSft(AbstractYamlBuildRunnerTest):
    """nemo-rl step: single-node SFT end to end on a SLURM cluster (GPU partition)."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding build.yaml, buildtest.yaml and site-env/."""
        return get_test_data_dir_for(__file__)
