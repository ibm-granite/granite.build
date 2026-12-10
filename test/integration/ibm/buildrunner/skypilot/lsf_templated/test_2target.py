# SPDX-License-Identifier: Apache-2.0

"""Two bash-step targets on BlueVela LSF (via Skypilot).

`first` runs the generic `bash` step to echo an output file onto the shared
filesystem and register it as artifact `out1`; `second` binds `first.out1` as an
input, reads it, and registers its own output `out2`. This exercises cross-target
output -> input binding over the env_local (shared-FS) assetstore on BlueVela.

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
from libgbtest.templated_envs import requires_templated_env

pytestmark = pytest.mark.ibm


@extended_testing_only
@pytest.mark.xdist_group(name="buildtest_bv")
# Runs on space://home/environments/skypilot-lsf, rendered into the GB home's assets by
# `make templated-envs` from the developer's skypilot-lsf.yaml parameter file;
# skipped until then, and on SPS CI/CD hosts (requires_templated_env).
@requires_templated_env("skypilot-lsf")
class TestSkypilotLsfTemplated2Target(AbstractYamlBuildRunnerTest):
    """Two bash-step targets on BlueVela LSF; target 2 binds target 1's output."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__) / "2target"
