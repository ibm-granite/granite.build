# SPDX-License-Identifier: Apache-2.0

"""Integration test: Skypilot/BlueVela-SLURM file_mounts copies a step-relative dir into a container.

The BlueVela SLURM sibling of the bluevela-LSF ``test_filemount`` and the local
Docker ``test_skypilot_filemount`` tests. The target runs a custom step (defined
in a co-located test space) that declares a ``file_mounts`` key copying the
``payload/`` directory shipped next to its ``step.yaml`` onto the cluster. The
command runs INSIDE a container image (``command_config.image`` is set, so
image_id resolves to ``docker:<image>``), which on SLURM goes through the Pyxis
SPANK plugin BlueVela provides. The step's ``run`` command asserts the payload
directory is present *inside the container* (failing the step, and thus the
build, if it is missing), exercising both the Skypilot launcher's relative-source
resolution against the step.yaml dir AND the enroot/Pyxis container bind-mount of
the per-run workdir on the BlueVela SLURM path.

The co-located test space chains to ``configurations/assets`` for
``assetstores/hf`` and to the developer's GB home assets
(``file://$GB_HOME/configurations/assets``) for the templated
``space://home/environments/skypilot-slurm`` environment; the builtin
``monitors/skypilot`` is auto-resolved. It uses the ``local`` secret manager, so
the SSH key secret the environment's ``IdentityKey`` names (the parameter file's
``SSH_KEY_SECRET``) must be defined for this space
(``filemount-slurm-templated-test``) — see the note in its space.yaml. (An internal
copy of this test, in granite.build.internal, keeps the remote gb-test space and
the ``ibmcloud`` secret manager.)

Runs against the real BlueVela SLURM cluster (like the sibling bluevela build
tests): no local cluster probe. Skipped until `make templated-envs` has rendered
space://home/environments/skypilot-slurm, and on CI/CD hosts
(``requires_templated_env``).

The fixture's build.yaml, buildtest.yaml, and test space live in the directory
returned by _get_yaml_spec_dir below.
"""

from pathlib import Path

import pytest
from libgbtest.buildrunner.buildtest import (
    AbstractYamlBuildRunnerTest,
    get_test_data_dir_for,
)
from libgbtest.constants import extended_testing_only
from libgbtest.templated_envs import requires_templated_env
from libgbtest.xdist_groups import SKYPILOT_XDIST_GROUP

pytestmark = pytest.mark.templated_cluster


# Real-infra build test (launches a BlueVela SLURM job via Skypilot) — only run
# in the extended suite (make extended-tests), in the serialized "skypilot"
# xdist group (SkyPilot tests share one ~/.sky/config.yaml), and skipped
# until the skypilot-slurm environment is rendered, or in CI/CD.
@extended_testing_only
@SKYPILOT_XDIST_GROUP
@requires_templated_env("skypilot-slurm")
# above buildtest.yaml's timeout_minutes (30); pyproject's global 1200s would kill it first
@pytest.mark.timeout(2100)
class TestSkypilotSlurmTemplatedFileMount(AbstractYamlBuildRunnerTest):
    """Custom step copies a step-relative dir via file_mounts into a container on BlueVela SLURM."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__) / "filemount"
