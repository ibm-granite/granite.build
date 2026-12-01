# SPDX-License-Identifier: Apache-2.0

"""eval/unitxt on a GPU SLURM cluster, on one GPU.

The GPU counterpart of ``../slurm-cpu``: the same card
(``cards.mmlu_pro.engineering``, 10 instances), but a real granite model
(``ibm-granite/granite-4.2-3b``, bound as the target's ``model`` input) that
unitxt's hf mode runs on the GPU (``device=cuda``) with PyPI's default CUDA build
of torch. Ten instances make the score noisy; reaching SUCCESS proves:

* the ``hf://`` model input is pulled onto the cluster's shared filesystem and its
  path reaches ``--model_args pretrained=...``;
* setup installs the CUDA torch build, then unitxt and ``hf_packages``, on the bare
  GPU node;
* ``unitxt-evaluate --model hf`` runs the model on the GPU (torch fails with
  ``device=cuda`` if the job has no usable GPU);
* the output directory is registered as ``results``, and the queued hfpush uploads
  it. :class:`libgbtest.hfpush.HfPushCleanupMixin` names that dataset per run,
  checks it landed on the Hub, and deletes it afterwards.

It uses the step's local space and the site environment (``file:site-env``), so the
step resolves from this source tree. It also needs an ``HF_TOKEN`` that can write
``GBTEST_HF_PUSH_ORG`` (default ibm-research).

**Real cluster.** Extended-suite only. The environment is ``file:site-env``: the
shared SLURM template (recipes/environments/skypilot-slurm.template.yaml) rendered
with your site file by ``make -C steps/eval/unitxt/skypilot test-env SITE=<site
file>``, which renders the published copy under test-data/steps/ too. Skips until it
is rendered and the local space holds the SSH key secret it names (the site file's
``SSH_KEY_SECRET``; ``gb secret create <name> --from-file <private key>``), and in
SPS CI/CD.

Run it with::

    make -C steps/eval/unitxt/skypilot test-env SITE=<site file>
    GB_ENVIRONMENT=STANDALONE make -C steps/eval/unitxt/skypilot test TESTS=test/slurm-site

The fixture's build.yaml and buildtest.yaml live in the directory returned by
``_get_yaml_spec_dir`` below.
"""

import os
from pathlib import Path

import pytest
from libgbtest.buildrunner.buildtest import (
    AbstractYamlBuildRunnerTest,
    get_test_data_dir_for,
)
from libgbtest.constants import extended_testing_only
from libgbtest.hfpush import HfPushCleanupMixin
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
class TestSkypilotSlurmSiteUnitxtGpu(HfPushCleanupMixin, AbstractYamlBuildRunnerTest):
    """eval/unitxt step: hf mode on one GPU against a bound hf:// model input."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)

    # buildtest.yaml's timeout_minutes is 45, above pytest's global 1200s cap
    # (pyproject.toml), so give the runner 45 minutes plus 5 of headroom.
    @pytest.mark.timeout(45 * 60 + 300)
    def test_runner(self):
        super().test_runner()
