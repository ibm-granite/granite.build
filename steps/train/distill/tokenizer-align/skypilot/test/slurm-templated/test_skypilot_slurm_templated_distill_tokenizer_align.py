# SPDX-License-Identifier: Apache-2.0

"""Integration test: tokenizer-align runs end to end on SkyPilot SLURM.

A step-level test, living beside the tokenizer-align step's Makefile in a
per-cluster subdir (``steps/train/distill/tokenizer-align/skypilot/test/slurm-templated/``)
with its fixtures in the matching ``test-data/slurm-templated/``. It is one of
the step's two ``ibm``-marked build tests (the other, ``test/lsf/``, is kept as
work in progress and cannot run today) and the Makefile defaults
``STEP_PYTEST_MARK_EXPR ?= not ibm``, so a plain ``make test`` stays offline;
run it from the step directory with::

    make -C steps/train/distill/tokenizer-align/skypilot test STEP_PYTEST_MARK_EXPR=

``make test`` depends on ``make space``, so the git-ignored ``space/`` directory
the fixture's ``space_uri`` points at is always rendered first; this test does no
rendering of its own. ``make publish-step`` copies this file verbatim to
``test/steps/train/distill/tokenizer-align/skypilot/slurm-templated/``; there,
``get_test_data_dir_for`` resolves the fixtures from the parallel
``test-data/steps/`` tree and the buildtest.yaml ``space_uri`` points at
``configurations/spaces/local`` — the published step, not the step's rendered
``space/``.

What it proves that the unit tests cannot. The renderer and template tests cover
the config contract offline; only a real run shows that the shared distillation
package delivered from the image, the two overlays built, the student retagged,
the pre_tokenizer post-condition asserted, and three artifacts registered — the
count is the point, since an undeclared output is dropped silently. The fixture
pairs a same-family granite-4.0 teacher and student, so it runs with
``require_chatml: false``. Its ``align_config.chat_template`` is the
``granite_4_role_generation.jinja`` template already in the repo
(``steps/train/distill/tokenizer-align/skypilot/test-data/``), delivered at
launch via a ``file_mounts`` entry: the harness resolves a
``__GBTEST_REPO_ROOT__`` placeholder in the fixture's build.yaml to the
checkout's absolute path (``libgbtest.fixture_render``), and the SkyPilot
launcher mounts it — on STANDALONE, as on the cluster, an absolute
``file://`` source is allowed. The destination is the relative
``gbtest/chat_template.jinja`` (remapped by ``_remap_relative_dest`` into
``$GB_BUILD_WORKDIR``, visible inside the container), which
``align_config.chat_template`` names. With a template installed the
post-condition's ChatML half is not the teacher-marker check (skipped under
``REQUIRE_CHATML=false``) but stage [4/4], which derives the masking contract
from the template and fails the step if it cannot — see ``run-align.sh``.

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
class TestSkypilotSlurmTemplatedDistillTokenizerAlign(AbstractYamlBuildRunnerTest):
    """tokenizer-align step: tokenizer retag end to end on the SLURM cluster."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(7500)  # above buildtest.yaml's timeout_minutes (120)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
