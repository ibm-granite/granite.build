#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Integration test: the tbench eval step runs end to end on BlueVela SLURM (Skypilot).

Runs terminal-bench-2.1 on the shared ``space://home/environments/skypilot-slurm``
with granite-4.2-3b served by vLLM inside the job (small LIMIT, phase all):
the Terminal-Bench harness inside the family image, the enroot-sandboxed task containers, and the results.json.

The step comes from the Space ``make space`` renders (``space_uri:
../../space``), i.e. from your local source.

Run it with::

    make -C steps/eval/tbench/skypilot test TESTS=test/slurm-templated

**Real cluster.** Extended-suite only, marked ``templated_cluster``, and skipped unless the
BlueVela key for the ``granitebuild`` functional ID is at the path the
environment names. Also skipped in CI, which has no key on the host.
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
class TestSkypilotSlurmTemplatedEvalTbench(AbstractYamlBuildRunnerTest):
    """The tbench step runs terminal-bench-2.1 end to end on BlueVela SLURM."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(3900)  # above buildtest.yaml's timeout_minutes (60)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
