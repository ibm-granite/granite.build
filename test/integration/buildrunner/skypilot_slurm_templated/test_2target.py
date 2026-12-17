# SPDX-License-Identifier: Apache-2.0

"""Two bash-step targets on the site's SLURM (via Skypilot) with hf:// I/O.

`first` runs the generic `command` step against the site's SLURM
environment (space://home/environments/skypilot-slurm, resolved through this repo's
public space — see the naming note in docs/environments/skypilot-slurm.md): it pulls an hf://
dataset input, writes a real output file on the allocated compute node, and
registers it as artifact `out1` — which is pushed to an hf:// dataset repo.
`second` binds `first.out1` as an input (so buildrunner hf-pulls first's output),
reads the bound path, and registers its own hf:// output `out2`. This exercises
cross-target output -> input binding over REAL HuggingFace pulls/pushes. Both
targets run INSIDE a container image (`command_config.image` set → image_id
docker:<image>), the SLURM containerized path that needs the Pyxis SPANK plugin
the site provides.

Because the hf:// URIs drive live HuggingFace pulls/pushes (real files, real
uploads to GBTEST_HF_PUSH_ORG — required, the test skips without it), this is
@extended_testing_only and needs HF_TOKEN with write access to the output repos.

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
# above buildtest.yaml's timeout_minutes (45); pyproject's global 1200s would kill it first
@pytest.mark.timeout(3000)
class TestSkypilotSlurmTemplated2Target(
    HfPushCleanupMixin, AbstractYamlBuildRunnerTest
):
    """Two hf:// command targets on the site's SLURM; target 2 binds target 1's output."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__) / "2target"
