# SPDX-License-Identifier: Apache-2.0

"""NeMo-RL SFT end to end on skypilot/slurm against a SLURM site (real GPU node).

The SLURM counterpart of ``test/aws-sft``: the same short SFT run on a tiny base
model, on the site's GPU partition via
``space://home/environments/skypilot-slurm``. Reaching SUCCESS proves the
step's SLURM path: the base model is staged by a separate hfpull step onto the
shared /proj filesystem, the NeMo-RL image runs as a Pyxis/enroot container from
the environment's shared ``.sqsh`` image cache (#560), ``examples/run_sft.py``
trains, ``convert_dcp_to_hf.py`` produces a non-empty HF dir, and the ``model``
artifact is registered from the step's marker.

**Real cluster — never runs by accident.** It is extended-suite only, marked
``templated_cluster`` (it needs a templated cluster), and skips until
``make templated-envs`` has rendered the ``skypilot-slurm`` environment, and
in CI. The environment authenticates with the space secret its parameter
file's ``SSH_KEY_SECRET`` names (``CLUSTER_SSH_PRIVATE_KEY`` in the example
parameters), so the space this test runs in must hold that secret.

Fixtures (build.yaml/buildtest.yaml) live in the ``test-data/`` dir mirroring this
file, resolved by the repo's ``test/`` <-> ``test-data/`` helper so the pairing
holds in both test modes (see steps/README.md).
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
@requires_templated_env("skypilot-slurm")
class TestSkypilotSlurmNemoRlSft(AbstractYamlBuildRunnerTest):
    """nemo-rl step: single-node SFT end to end on a SLURM site (GPU partition)."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)
