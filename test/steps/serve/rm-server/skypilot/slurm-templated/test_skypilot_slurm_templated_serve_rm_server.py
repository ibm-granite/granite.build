# SPDX-License-Identifier: Apache-2.0

"""rm-server end to end on a SLURM site: serve, consume, tear down.

SUCCESS proves the SERVICE lifecycle: an hfpull stages a public reward model,
rm_server.py serves it from the openinstruct-rl image on one GPU, the rm_url
binding is published only after /health answers, a CPU consumer in another
allocation scores two replies through it (and the RM must rank the right one
higher), and the teardown target downs the server's cluster.

**Real cluster.** Extended-suite only, marked ``templated_cluster``, and skipped until
``make templated-envs`` has rendered the ``skypilot-slurm`` environment, and
in CI. The environment authenticates with the space secret its parameter
file's ``SSH_KEY_SECRET`` names, so the space this test runs in must hold that
secret.
Needs the openinstruct-rl image published at the tag in step-template.yaml's
image_id.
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
class TestSkypilotSlurmTemplatedServeRmServer(AbstractYamlBuildRunnerTest):
    """rm-server step: a reward-model SERVICE, a consumer and its teardown."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(11100)  # above buildtest.yaml's timeout_minutes (180)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
