#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Integration test: the byoc step runs end to end on a SLURM site (Skypilot).

Runs on the templated ``space://home/environments/skypilot-slurm``, rendered by
``make templated-envs``. The step comes from the Space ``make space`` renders
(``space_uri: ../../space``), i.e. from your local source.

To test environment changes, copy your rendered environment next to the fixture's
``build.yaml`` (``test-data/slurm-templated/``), edit it, and switch the build to
``environment_uri: file:.``, which always means the build's own directory. Don't
commit the copy: it holds your site's values. See "Custom test environments" in
steps/README.md. ``file:.`` itself is covered offline by
``test/unit/build/test_relative_file_uris.py``.

Run it with::

    make -C steps/aux/byoc/skypilot test TESTS=test/slurm-templated

**Real cluster.** Extended-suite only, marked ``templated_cluster``. Skipped until
``make templated-envs`` has rendered the ``skypilot-slurm`` environment, and in
CI (``requires_templated_env``). The environment names its SSH key as a space
secret (its parameter file's ``SSH_KEY_SECRET``; ``CLUSTER_SSH_PRIVATE_KEY`` in
the example parameters, created with
``gb secret create CLUSTER_SSH_PRIVATE_KEY --from-file ~/.ssh/<cluster>.key``), so the
space this test runs in must hold that secret.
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
class TestSkypilotSlurmTemplatedByoc(AbstractYamlBuildRunnerTest):
    """byoc clones a public repo and runs a command end to end on a SLURM site."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(2100)  # above buildtest.yaml's timeout_minutes (30)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
