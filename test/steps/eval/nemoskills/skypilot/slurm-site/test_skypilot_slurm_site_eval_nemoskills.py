#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Integration test: the nemoskills eval step runs end to end on a SLURM cluster (Skypilot).

Runs the recipes' two-target shape on the site environment
(``file:site-env``): math-500 generates on the
family's GPU image and scores on its CPU image, bound by the
granite_generation artifact, using the model-free ``answers=gold`` mode (the
gold server answers every problem with its reference solution), so one
build test covers both family images end to end with no model, no GPU-bound
target and no secrets. The gold answers score 1.0.

The step comes from the Space ``make space`` renders (``space_uri:
../../space``), i.e. from your local source.

Run it with::

    make -C steps/eval/nemoskills/skypilot test-env SITE=<site file>
    GB_ENVIRONMENT=STANDALONE make -C steps/eval/nemoskills/skypilot test TESTS=test/slurm-site

**Real cluster.** Extended-suite only. The environment is ``file:site-env``: the
shared SLURM template (recipes/environments/skypilot-slurm.template.yaml) rendered
with your site file by ``make -C steps/eval/nemoskills/skypilot test-env SITE=<site
file>``, which renders the published copy under test-data/steps/ too. Skips until it
is rendered and the local space holds the SSH key secret it names (the site file's
``SSH_KEY_SECRET``; ``gb secret create <name> --from-file <private key>``), and in
SPS CI/CD.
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
class TestSkypilotSlurmSiteEvalNemoskills(AbstractYamlBuildRunnerTest):
    """nemoskills's gold mode runs math-500 end to end on a SLURM cluster."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding build.yaml, buildtest.yaml and site-env/."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(3900)  # above buildtest.yaml's timeout_minutes (60)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
