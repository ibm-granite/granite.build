# SPDX-License-Identifier: Apache-2.0

"""DPK tokenization on the site's SLURM in IMAGE MODE (containerized Pyxis path).

Runs the shared `dpk` step's ``tokenization2arrow`` transform against the site
SLURM environment (space://home/environments/skypilot-slurm, cpu partition)
with ``dpk_config.dpk_image`` set to a prebaked DPK image the tester provides
(``GBTEST_DPK_TOKENIZATION_IMAGE``; see below). This is the real-cluster counterpart of the step's own local fixture at
``steps/data/dpk/skypilot/test/slurm-tok`` — same transform, same args, same derivations;
what differs is the environment and the image.

**First image-mode coverage anywhere.** The dpk README records that ``dpk_image`` was
"exercised only by render tests", because image mode needs the Pyxis SPANK plugin that
``make slurm-setup``'s local Docker cluster does not install. The site provides Pyxis
(proven by the sibling ``test_1step.py``), so this fixture closes that gap.

**Complementary to the pii fixture, not a replacement.** The two dpk fixtures here
cover the two SLURM execution paths, which fail differently:

* ``test_dpk_pii.py`` — bare path. Its ``file_mounts`` run on the host as
  the cluster user, so it needs the file-mount wrap-exemption fix in
  ``gbserver/utils/sky_patches.py``. Do not "fix" a regression there by containerizing it.
* this test — containerized path. Its ``file_mounts`` run as root inside the enroot
  container, where SkyPilot aliases ``sudo`` away, so it passes with or without that
  fix.

**What image mode changes.** ``dpk_version`` is ignored and the venv + ``uv pip
install`` are skipped entirely, so the image must already provide DPK; the build
therefore omits ``dpk_version`` and ``pip_index_url`` rather than setting values that
would not be used. ``file_mounts`` still happens (only the install is skipped), so
``./src`` is still staged and ``bash ./src/dpk_run.sh`` still drives the run — which
is precisely why this fixture also exercises the containerized file_mounts path.

**The image.** granite.build publishes none for this test. Build the Dockerfile
beside this fixture's build.yaml, push it to a registry the cluster's nodes can pull
from, and set ``GBTEST_DPK_TOKENIZATION_IMAGE`` to it; the test skips when it is
unset (see ``libgbtest/dpk_image.py`` for the commands). The fixture names the image
with a placeholder that the test fills in before the build runs.

**The image must provide PUBLIC DPK.** The step runs ``python -m
dpk_<transform>.runtime``, public DPK's layout. The Dockerfile installs public
``data-prep-toolkit-transforms[tokenization2arrow]==1.1.8``; an image built from a
non-public DPK ships ``tokenization2arrow_transform_python`` instead, whose module
name does not match, and fails with "No module named 'dpk_tokenization2arrow'".

**Credentials.** granite.build supplies no registry credentials on this path
(SkyPilot's ``_docker_login_config`` is not wired into ``provision/slurm``, and the
pull happens at provision time). A public registry needs none; a private one works
only if the nodes' enroot already holds credentials for it, so a registry auth
error is fixed cluster-side. A ``ResourcesUnavailableError`` instead most likely means the image is
not Debian/apt-based (SkyPilot bootstraps its in-container SSH shim with
``apt-get``); confirm with ``sacct -j <job_id> --format=JobID,State,ExitCode,Reason``.

**Troubleshooting a ``Usage:: command not found`` / exit 127 before "Job started".**
That is SkyPilot's own container command, not this step: an API server started from
an older SkyPilot generates ``$(which env ...)``, which an exported host ``which``
function poisons inside the container. Check ``sky api info`` reports the version this
checkout pins; ``sky api stop`` and restart it from this checkout's venv if not.

The input dataset is public, so unlike the sibling 1step/2target fixtures this needs
no HF_TOKEN at all.

The fixture's build.yaml and buildtest.yaml live in the directory returned by
_get_yaml_spec_dir below.
"""

import os
import tempfile
from pathlib import Path
from typing import Self

import pytest
from libgbtest.buildrunner.buildtest import (
    AbstractYamlBuildRunnerTest,
    BuildTestSpecification,
    get_test_data_dir_for,
)
from libgbtest.constants import extended_testing_only
from libgbtest.dpk_image import (
    dpk_tokenization_image,
    fill_expected_image,
    render_image_build_yaml,
    skip_reason,
)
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
@pytest.mark.skipif(dpk_tokenization_image(os.environ) is None, reason=skip_reason())
class TestDPKImageSlurmTemplated(AbstractYamlBuildRunnerTest):
    """dpk step in image mode: tokenization2arrow from a prebaked image on the site's SLURM."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__) / "dpk-tok-image"

    def _image(self: Self) -> str:
        """The image to run (the class skips when it is unset)."""
        image = dpk_tokenization_image(os.environ)
        assert image, skip_reason()
        return image

    def _get_test_specification(self: Self) -> BuildTestSpecification:
        """The spec, with the image filled into its expected step config."""
        return fill_expected_image(super()._get_test_specification(), self._image())

    def _run_yaml_spec(self: Self, test_key: str, test_cancel: bool) -> None:
        """Run the build from a copy of build.yaml with the image filled in."""
        with tempfile.TemporaryDirectory(prefix="gbtest-dpk-image-") as tmp:
            build_yaml = render_image_build_yaml(
                self._get_yaml_spec_dir() / "build.yaml", Path(tmp), self._image()
            )
            self._build_yaml_override = str(build_yaml)
            try:
                super()._run_yaml_spec(test_key, test_cancel)
            finally:
                del self._build_yaml_override

    @pytest.mark.timeout(
        3000
    )  # above buildtest.yaml's timeout_minutes (45); pyproject's global 1200s would kill it first
    def test_runner(self):
        super().test_runner()
