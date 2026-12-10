# SPDX-License-Identifier: Apache-2.0

"""Integration test: Skypilot/BlueVela-LSF file_mounts copies a step-relative dir.

The BlueVela (LSF-over-Skypilot) sibling of the slurm ``test_skypilot_filemount``
test. The target runs a custom step (defined in a co-located test space) that
declares a ``file_mounts`` key copying the ``payload/`` directory shipped next to
its ``step.yaml`` onto the cluster. The step's ``run`` command asserts the
directory is present (failing the step, and thus the build, if it is missing),
exercising the Skypilot launcher's relative-source resolution against the
step.yaml dir on the LSF/bluevela path.

The ``file_mounts`` relative-source resolution is cloud-agnostic (same
``Skypilot`` environment class / ``type: skypilot`` launcher as slurm), so this
gives coverage that the feature works when the underlying cloud is BlueVela LSF.

Runs against the real BlueVela cluster (like the sibling bluevela build tests):
no local cluster probe. It runs on space://home/environments/skypilot-lsf, which
``make templated-envs`` renders into the GB home's assets from the developer's
skypilot-lsf.yaml parameter file; until then, and on SPS CI/CD hosts, it is skipped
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

pytestmark = pytest.mark.ibm


# Real-infra build test (launches a BlueVela LSF job via Skypilot) — only run in
# the extended suite (make extended-tests), grouped with the other bluevela build
# tests so they don't launch concurrent jobs, and skipped in SPS CI/CD until the
# shared spaces carry a bluevela environment.yaml with the SSH-key secret ref.
@extended_testing_only
@pytest.mark.xdist_group(name="buildtest_bv")
@requires_templated_env("skypilot-lsf")
class TestSkypilotLsfTemplatedFileMount(AbstractYamlBuildRunnerTest):
    """Custom step copies a step-relative dir via file_mounts on BlueVela LSF."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__) / "filemount"
