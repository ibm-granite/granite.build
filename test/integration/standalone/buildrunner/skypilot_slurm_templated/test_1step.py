# SPDX-License-Identifier: Apache-2.0

"""Containerized command-step target on a templated SLURM site (via Skypilot) with real hf:// I/O.

Runs a single `command` step against the rendered `skypilot-slurm` template
(space://home/environments/skypilot-slurm, resolved through this repo's public space
— see the naming note in docs/environments/skypilot-slurm.md), which reaches the
site's SLURM login nodes over SSH and submits to its CPU partition: the step's
`zone: "{{ environment.variables.CPU_PARTITION }}"` overrides the environment's
default GPU partition. The command runs INSIDE a container image
(`command_config.image` is set, so image_id resolves to docker:<image>), which on
SLURM requires the Pyxis SPANK plugin on the site (unlike the bare-host local Docker
fixture under test/integration/standalone/.../skypilot_slurm).

The target declares real hf:// input and output alongside an env:// no-op pair, so
buildrunner auto-queues an hfpull before and an hfpush after the command
(step_count 3: hfpull, command, hfpush; the env:// pull/push add no steps). Because
the hf:// output is pushed to a dataset repo in GBTEST_HF_PUSH_ORG (required; the
test skips without it), this test REQUIRES HF_TOKEN with write access and is
@extended_testing_only.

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
from libgbtest.live_env import requires_env
from libgbtest.templated_envs import requires_templated_env
from libgbtest.xdist_groups import SKYPILOT_XDIST_GROUP

pytestmark = pytest.mark.templated_cluster

# NOTE: to validate SSH auth against a freshly edited key/credential, set
# GBTEST_SKY_SSH_RESET=true in gbserver's environment before running — SkyPilot
# otherwise reuses a persisted SSH ControlMaster socket keyed on
# (host, port, user), not the key, masking an edited cluster_ssh_config for the
# ControlPersist window. This is intentionally NOT an autouse fixture: the
# socket clear globs the whole per-user root (/tmp/skypilot_ssh_<hash>/*/*), so
# forcing it on every run could yank the ControlMaster socket of another
# skypilot build on this machine: a concurrent pytest run or a developer's own
# build. Leave it unset for normal runs (the key is unchanged); set it manually
# only when testing a credential change.


@extended_testing_only
@SKYPILOT_XDIST_GROUP
@requires_templated_env("skypilot-slurm")
@requires_env("HF_TOKEN")
# above buildtest.yaml's timeout_minutes (45) plus teardown; pyproject's global 1200s
# would kill it first
@pytest.mark.timeout(3000)
class TestSkypilotSlurmTemplated1Step(HfPushCleanupMixin, AbstractYamlBuildRunnerTest):
    """Single containerized command step on the site's SLURM (cpu partition), real hf:// I/O."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__) / "1step"
