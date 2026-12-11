# SPDX-License-Identifier: Apache-2.0

"""NeMo-RL SFT end to end on skypilot/slurm against IBM BlueVela (real GPU node).

The SLURM counterpart of ``test/aws-sft``: the same short SFT run on a tiny base
model, on BlueVela's gpu-mid partition via
``space://home/environments/skypilot-slurm``. Reaching SUCCESS proves the
step's SLURM path: the base model is staged by a separate hfpull step onto the
shared /proj filesystem, the NeMo-RL image runs as a Pyxis/enroot container from
the environment's shared ``.sqsh`` image cache (#560), ``examples/run_sft.py`` trains, ``convert_dcp_to_hf.py``
produces a non-empty HF dir, and the ``model`` artifact is registered from the
step's marker.

**Real cluster — never runs by accident.** It is extended-suite only, marked
``ibm`` (it needs IBM infrastructure), and skips unless
``~/.ssh/ibm-bluevela.key`` exists on the host — the key the shared
environment's ``BV_SSH_PRIVATE_KEY`` space secret is created from
(``gb secret create BV_SSH_PRIVATE_KEY --from-file ~/.ssh/ibm-bluevela.key``);
the environment resolves the secret, never an on-host path, so the space this
test runs in must hold that secret. It also skips in CI, which has no key
on the host.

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

pytestmark = [pytest.mark.skypilot_integration, pytest.mark.ibm]


@extended_testing_only
@requires_templated_env("skypilot-slurm")
class TestSkypilotSlurmNemoRlSft(AbstractYamlBuildRunnerTest):
    """nemo-rl step: single-node SFT end to end on BlueVela SLURM (gpu-mid)."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(5700)  # above buildtest.yaml's timeout_minutes (90)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
