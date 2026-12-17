# SPDX-License-Identifier: Apache-2.0

"""YAML-driven equivalent of TestBuildRunner1StepLocal.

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
from libgbtest.hfpush import HfPushCleanupMixin

# These run the Bash environment in-process, which refuses to start outside
# STANDALONE; the test suite may run as a shared server.
pytestmark = [
    pytest.mark.standalone,
    pytest.mark.usefixtures("allow_bash_environment"),
]


# Extended/nightly test: the fixture performs a REAL HuggingFace pull + push
# (using the CI HF_TOKEN secret), so it can't run in the fast/mock suites — it is
# excluded from quick-tests via this marker and runs under `make extended-tests`.
# The push goes to GBTEST_HF_PUSH_ORG (required; the test skips without it).
@extended_testing_only
@pytest.mark.xdist_group(name="buildtest_local")
class TestBuildRunner1StepLocal(HfPushCleanupMixin, AbstractYamlBuildRunnerTest):
    """Local build flow exercising env:// and hf:// input + output on Bash."""

    def _get_yaml_spec_dir(self) -> Path:
        return get_test_data_dir_for(__file__) / "1step"
