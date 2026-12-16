#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Integration test: the officeqa eval step runs end to end on a SLURM site (Skypilot).

Runs the recipes' two-target shape on the shared
``space://home/environments/skypilot-slurm``: officeqa-pro generates on
the family's GPU image (granite-4.2-3b served by vLLM, answering from
gold-page contexts built out of a synthetic parsed corpus) and scores on its
CPU image, bound by the granite_generation artifact. The dataset is the
synthetic one shipped beside this fixture (invented questions and parsed
pages, license-clean by construction; no gated upstream data): a trusted
local root, so the run needs no HF gate and no token while the context
build, the model path, the CSV re-scoring and the reward port all run for
real. One build test covers both family images.

The step comes from the Space ``make space`` renders (``space_uri:
../../space``), i.e. from your local source.

Run it with::

    make -C steps/eval/officeqa/skypilot test TESTS=test/slurm-templated

**Real cluster.** Extended-suite only, marked ``templated_cluster``, and skipped until
``make templated-envs`` has rendered the ``skypilot-slurm`` environment, and
in CI. The environment authenticates with the space secret its parameter
file's ``SSH_KEY_SECRET`` names (``CLUSTER_SSH_PRIVATE_KEY`` in the example
parameters), so the space this test runs in must hold that secret.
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
class TestSkypilotSlurmTemplatedEvalOfficeqa(AbstractYamlBuildRunnerTest):
    """The officeqa step runs officeqa-pro end to end on a SLURM site."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(3900)  # above buildtest.yaml's timeout_minutes (60)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
