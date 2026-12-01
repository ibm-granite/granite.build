#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Integration test: the byoc step runs end to end on a SLURM cluster (Skypilot).

The step comes from the Space ``make space`` renders (``space_uri: ../../space``),
i.e. from your local source. Run it with::

    make -C steps/aux/byoc/skypilot test-env SITE=<site file>
    GB_ENVIRONMENT=STANDALONE make -C steps/aux/byoc/skypilot test TESTS=test/slurm-site

**Real cluster.** Extended-suite only. The environment is ``file:site-env``: the
shared SLURM template (recipes/environments/skypilot-slurm.template.yaml)
rendered with your site file by ``make -C steps/aux/byoc/skypilot test-env
SITE=<site file>``, which renders the published copy under test-data/steps/ too.
Skips until it is rendered and the local space holds the SSH key secret it names
(the site file's ``SSH_KEY_SECRET``; ``gb secret create <name> --from-file
<private key>``), and in SPS CI/CD.

A committed custom ``environment.yaml`` next to a build.yaml
(``environment_uri: file:.``) is the other kind of fixture environment; see
"Custom test environments" in steps/README.md. ``file:`` URIs themselves are
covered offline by ``test/unit/build/test_relative_file_uris.py``.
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
class TestSkypilotSlurmSiteByoc(AbstractYamlBuildRunnerTest):
    """byoc clones a public repo and runs a command end to end on a SLURM cluster."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding build.yaml, buildtest.yaml and site-env/."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(2100)  # above buildtest.yaml's timeout_minutes (30)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
