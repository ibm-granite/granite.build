# SPDX-License-Identifier: Apache-2.0

"""Integration test: logit-distill runs multi-node end to end on SkyPilot SLURM.

A step-level test, living beside the logit-distill step's Makefile in a
per-cluster subdir (``steps/train/distill/logit-distill/skypilot/test/slurm-templated/``)
with its fixtures in the matching ``test-data/slurm-templated/``. It is one of
the step's two ``ibm``-marked build tests (the other, ``test/lsf/``, is kept as
work in progress and cannot run today) and the Makefile defaults
``STEP_PYTEST_MARK_EXPR ?= not ibm``, so a plain ``make test``
stays offline; run it from the step directory with::

    make -C steps/train/distill/logit-distill/skypilot test STEP_PYTEST_MARK_EXPR=

Clearing the marker selects the LSF sibling too; that one skips unless
``GB_STEP_BLUEVELA_BUILD=1`` is set and the BlueVela login node answers over
SSH, so it cannot submit a cluster job as a side effect.

``make test`` depends on ``make space``, so the git-ignored ``space/`` directory
the fixture's ``space_uri`` points at is always rendered first; this test does no
rendering of its own. ``make publish-step`` copies this file verbatim to
``test/steps/train/distill/logit-distill/skypilot/slurm-templated/``; there,
``get_test_data_dir_for`` resolves the fixtures from the parallel
``test-data/steps/`` tree and the buildtest.yaml ``space_uri`` points at
``configurations/spaces/local`` — the published step, not the step's rendered
``space/``.

What it proves that the unit tests cannot. The renderer and template tests cover
the config contract offline; only a real run shows that the two nodes each got
their own rank, that the config rendered inside the container, and that rank 0
alone registered the checkpoint. The fixture asks for ``num_nodes: 2`` with a
small model pair so it costs minutes rather than hours.

It runs on the SLURM cluster via the templated skypilot-slurm environment.
"""

from pathlib import Path

import pytest
from libgbtest.buildrunner.buildtest import (
    AbstractYamlBuildRunnerTest,
    get_test_data_dir_for,
)
from libgbtest.constants import extended_testing_only
from libgbtest.templated_envs import requires_templated_env

pytestmark = [pytest.mark.skypilot_integration, pytest.mark.ibm]


@extended_testing_only
@requires_templated_env("skypilot-slurm")
class TestSkypilotSlurmTemplatedDistillGold(AbstractYamlBuildRunnerTest):
    """logit-distill step: 2-node distillation end to end on the SLURM cluster."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(11100)  # above buildtest.yaml's timeout_minutes (180)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
