# SPDX-License-Identifier: Apache-2.0

"""The shared `dpk` step on the site's SLURM (via Skypilot), running a real transform.

Runs the `dpk` step's ``pii_redactor`` transform against the site's SLURM
environment (space://home/environments/skypilot-slurm), which reaches
the site's SLURM login node (login1) over SSH and submits to its CPU
partition (the environment's ``config.steps.dpk`` default, CPU_PARTITION,
in place of its GPU partition). This is the real-cluster
counterpart of the step's own local fixture at
``steps/data/dpk/skypilot/test/slurm-pii`` (Docker SLURM) and of its
``test/aws-pii`` (EC2): same step, same transform, same two derivations —

* module — ``transform: pii_redactor`` → ``python -m dpk_pii_redactor.runtime``
* pip    — → ``data-prep-toolkit-transforms[pii-redactor]==<dpk_version>``

so what this fixture adds is the CLUSTER, not the transform.

Both assets resolve through this repo's local space, as for the sibling fixtures:
the templated ``space://home/environments/skypilot-slurm`` environment, from the
developer's GB home assets, and the published ``space://steps/data/dpk`` step. (An internal copy of this test, in granite.build.internal, keeps the remote
gb-test space.) The step admits this env
because its ``environment_configs`` declares ``Skypilot`` with no ``subtypes:``
restriction.

**No container, so no Pyxis.** The sibling ``test_1step.py`` / ``test_2target.py``
set ``command_config.image`` and therefore exercise the site's Pyxis SPANK plugin.
This target sets no ``dpk_config.dpk_image``, so DPK pip-installs onto the bare
launcher node. A failure here alongside a passing 1step points at the step or DPK,
not at containerization.

**Read-only HF.** The hf:// input is pulled (its own step on slurm — the pull is
not inline as it is on aws) and the output is a terminal ``env://``, so buildrunner
queues an hfpull and NO hfpush. Unlike 1step/2target, which push to an
ibm-research dataset repo, this needs only a READ-scoped HF_TOKEN.

**It is slow.** The ``[pii-redactor]`` extra resolves to 125 packages including
torch, flair, and presidio, and the transform downloads a flair NER model on first
use; the fixture allows 60 minutes, where the sibling SLURM-site fixtures use 20-30.

The fixture's build.yaml and buildtest.yaml live in the directory returned by
_get_yaml_spec_dir below.

REQUIRES the Slurm file-mount wrap-exemption fix in ``gbserver/utils/sky_patches.py``
(green on the site's SLURM 2026-09-28). Without it the test fails in SkyPilot's
file-mount stage, before the transform runs::

    sudo: a password is required
    srun: error: p1-r08-n1: task 0: Exited with exit code 1
    Failed to create symlinks. The target destination may already exist.

Why, because it applies to any bare-host step that ships files, not just dpk:

1. The dpk step ships its scripts via ``file_mounts: {src: src}``, a RELATIVE
   destination that gbserver's ``_remap_relative_dest`` (environment/skypilot.py)
   rewrites onto the shared ``${build_workdir}/src`` — an absolute ``/proj/...``
   path on the site.
2. SkyPilot's ``_execute_file_mounts`` sudo-symlink-wraps every absolute
   destination not under ``~/``/``/tmp/`` unless the runner's
   ``get_unwrapped_mount_prefixes()`` exempts it. On SLURM every runner command is
   ``srun``'d to the compute node, so on the bare path that wrap's ``sudo mkdir``
   runs as ``granitebuild``, which has no passwordless sudo.
3. The fix gives ``SlurmCommandRunner`` the exemption ``LsfCommandRunner`` already
   had, rooted at the SLURM ``workdir`` (``cloud_config.slurm.cluster_configs.
   <cluster>.workdir`` in the skypilot-slurm env, an ancestor of
   ``shared_workdir``).

A containerized step never hit this — its file_mounts run as root inside the
enroot container, where SkyPilot aliases ``sudo`` away — which is why the sibling
image-mode fixtures, and ``test_dpk_tok_image.py``, passed without the fix.

**Memory is requested explicitly.** The site enforces per-job memory. Before #657,
gbserver dropped ``compute_config.total_memory_per_node`` on slurm, so the job got
SkyPilot's 1 GB per CPU (2 CPUs / 2G) and was OOM-killed loading
``flair/ner-english-large``. The floor now applies on the site, and the build's
explicit ``launcher_config.resources.memory`` wins either way.
"""

from pathlib import Path

import pytest
from libgbtest.buildrunner.buildtest import (
    AbstractYamlBuildRunnerTest,
    get_test_data_dir_for,
)
from libgbtest.constants import extended_testing_only
from libgbtest.live_env import requires_env
from libgbtest.templated_envs import requires_templated_env
from libgbtest.xdist_groups import SKYPILOT_XDIST_GROUP

pytestmark = pytest.mark.templated_cluster

# NOTE: to validate SSH auth against a freshly edited key/credential, set
# GBTEST_SKY_SSH_RESET=true in gbserver's environment before running — SkyPilot
# otherwise reuses a persisted SSH ControlMaster socket keyed on
# (host, port, user), not the key, masking an edited cluster_ssh_config for the
# ControlPersist window. Intentionally NOT an autouse fixture; see the longer
# note in test_1step.py for why forcing it on every run is unsafe on a shared machine.


@extended_testing_only
# SkyPilot tests share one ~/.sky/config.yaml, so this one joins the serialized
# "skypilot" group (see libgbtest.xdist_groups).
@SKYPILOT_XDIST_GROUP
@requires_templated_env("skypilot-slurm")
@requires_env("HF_TOKEN")
class TestDPKSlurmTemplated(AbstractYamlBuildRunnerTest):
    """dpk step running pii_redactor on the site's SLURM (cpu partition), bare launcher node."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__) / "dpk-pii"

    @pytest.mark.timeout(
        3900
    )  # above buildtest.yaml's timeout_minutes (60); pyproject's global 1200s would kill it first
    def test_runner(self):
        super().test_runner()
