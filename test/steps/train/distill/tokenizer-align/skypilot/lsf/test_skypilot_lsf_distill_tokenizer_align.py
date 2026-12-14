#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Integration test: tokenizer-align runs end to end on Skypilot/LSF.

Work in progress — kept alongside the SLURM build test (``test/slurm-templated/``),
which is the tested path. SkyPilot-LSF support was removed from the SkyPilot
environment in #942 and no LSF cluster is available, so this test cannot run today
(it skips unless a ``skypilot-lsf`` templated environment is rendered).

A **step-level** test, living beside the step's Makefile in a per-cluster subdir
(``steps/train/distill/tokenizer-align/skypilot/test/lsf/``) with its fixtures in the
matching ``test-data/lsf/``. Run it from the step directory::

    GB_STEP_BLUEVELA_BUILD=1 make -C steps/train/distill/tokenizer-align/skypilot test STEP_PYTEST_MARK_EXPR=

``make test`` depends on ``make space``, so the git-ignored ``space/`` directory the
fixture's ``space_uri`` points at is always rendered first; this test does no
rendering of its own.

What it proves that the offline tests cannot. test_step_template.py covers the config
contract, the flag surface and the artifact declarations without a cluster. Only a
real run shows that the shared distillation package was actually delivered from the
/proj checkout and imported inside the container, that the overlay builder's
``tokenizer_class`` pin fired against a real Granite directory, that the retagged
student passed its ChatML post-condition, and that **all three** artifacts registered
-- the count being the point, since an output the template failed to declare is
dropped by the resolver with no error anywhere.

Cheap by construction: one node, no GPU, a 1B raw base student and a 3B teacher. An
overlay is tokenizer files only, so a larger teacher would buy nothing here.
"""

import os
import subprocess
from pathlib import Path

import pytest
from libgbtest.buildrunner.buildtest import (
    AbstractYamlBuildRunnerTest,
    get_test_data_dir_for,
)
from libgbtest.constants import extended_testing_only
from libgbtest.templated_envs import requires_templated_env

pytestmark = pytest.mark.ibm

# Environment defaults, mirroring
# configurations/templates/environments/skypilot-lsf/environment.yaml.
_BV_HOST = os.environ.get("BV_SSH_HOST", "login4.bluevela.rmf.ibm.com")
_BV_USER = os.environ.get("BV_SSH_USER", "granitebuild")
_BV_KEY = os.environ.get("BV_SSH_KEY", "~/.ssh/ibm-bluevela.key")

# Opt-in switch for the cluster run. `make test` in the step directory invokes
# pytest with `STEP_PYTEST_MARK_EXPR ?= not ibm`, which deselects the `ibm`-marked
# SLURM and LSF build tests (`test/slurm-templated/` and `test/lsf/`), so without
# this a routine `make test` would not submit a real job. With the marker
# overridden and this opt-in, the LSF job would be submitted to a shared
# cluster — costly to other users and easy to abandon half-scheduled. The
# offline tests (test_step_template.py, plus the ported test_build_overlay.py
# when a checkout is present) cover the step's contracts and always run; this
# one is deliberate and needs both:
#
#     GB_STEP_BLUEVELA_BUILD=1 make -C steps/train/distill/tokenizer-align/skypilot test STEP_PYTEST_MARK_EXPR=
#
# The repository suites gate it by marker instead (`-m "not ibm"`), so this does
# not change how CI selects it.
_OPT_IN = "GB_STEP_BLUEVELA_BUILD"


def _opted_in() -> bool:
    """Whether the operator asked for the cluster run."""
    return os.environ.get(_OPT_IN, "").lower() in ("1", "true", "yes")


def _bluevela_reachable() -> bool:
    """Whether the BlueVela login node answers over SSH.

    Probed only when opted in, so the common case costs no network round trip at
    collection time.

    This gate is not optional politeness: without it a plain ``make test`` in
    this step directory submits a real LSF job, and an interrupted run
    leaves it PEND-ing on a shared cluster holding an allocation nobody awaits.

    ``IdentitiesOnly=yes`` matters — an agent holding several keys otherwise
    exhausts the server's auth attempts before offering the right one, and the
    resulting "Too many authentication failures" reads as an outage rather than a
    client-side problem.
    """
    if not _opted_in():
        return False
    key = os.path.expanduser(_BV_KEY)
    if not os.path.exists(key):
        return False
    try:
        result = subprocess.run(
            [
                "ssh",
                "-i",
                key,
                "-o",
                "BatchMode=yes",
                "-o",
                "IdentitiesOnly=yes",
                "-o",
                "StrictHostKeyChecking=no",
                "-o",
                "ConnectTimeout=10",
                f"{_BV_USER}@{_BV_HOST}",
                "command -v bsub",
            ],
            capture_output=True,
            timeout=25,
            check=False,
        )
        return result.returncode == 0
    except (subprocess.TimeoutExpired, OSError):
        return False


# Real-infra build on a shared cluster: extended suite only.
@extended_testing_only
# Serialize with the other BlueVela build tests: they share one SSH auth path to the
# login node, and a shared account's concurrent submissions are the thing most likely
# to make a run look like an outage.
@pytest.mark.xdist_group(name="buildtest_bv")
@requires_templated_env("skypilot-lsf")
# Never submit a cluster job as a side effect of running the step's tests.
@pytest.mark.skipif(
    not _opted_in(),
    reason=f"Set {_OPT_IN}=1 to run the real BlueVela build "
    "(the offline tests cover the step's contracts without a cluster)",
)
# And do not try from a machine that cannot reach the cluster.
@pytest.mark.skipif(
    not _bluevela_reachable(),
    reason="BlueVela login node not reachable over SSH (needs "
    f"{_BV_KEY} and network access to {_BV_HOST})",
)
class TestSkypilotLsfDistillTokenizerAlign(AbstractYamlBuildRunnerTest):
    """tokenizer-align step: tokenizer retag end to end on BlueVela LSF."""

    @pytest.mark.timeout(3900)  # above buildtest.yaml's timeout_minutes (60)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()

    def _get_yaml_spec_dir(self) -> Path:
        # Fixtures resolve through the repo's test/ <-> test-data/ helper, which
        # keys off the first `test/` segment so this works from both homes of the
        # file (see steps/README.md, "Two test modes"):
        #   Mode 1 (authoring)  steps/train/distill/tokenizer-align/skypilot/test/lsf/
        #       -> steps/train/distill/tokenizer-align/skypilot/test-data/lsf/   (co-located)
        #   Mode 2 (published)  test/steps/train/distill/tokenizer-align/skypilot/lsf/
        #       -> test-data/steps/train/distill/tokenizer-align/skypilot/lsf/   (parallel tree)
        return get_test_data_dir_for(__file__)
