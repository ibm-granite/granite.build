# SPDX-License-Identifier: Apache-2.0

"""PII redaction on skypilot/aws (real EC2), through the same `dpk` step.

The aws counterpart of ``test/slurm-pii/test_skypilot_slurm_dpk_pii.py`` and the
generality proof on aws: the sibling ``aws-tok`` already shows tokenization working
on EC2, and this runs an unrelated DPK transform — ``pii_redactor``, which shares no
code, flags, or dependencies with tokenization — with the ONLY differences living in
the build.yaml (``transform``, ``args``, artifact names). ``step-template.yaml`` is
untouched, so reaching SUCCESS demonstrates the module and pip-extra derivations hold
for a second transform on aws:

* module — ``transform: pii_redactor`` -> ``python -m dpk_pii_redactor.runtime``
* pip    — -> ``data-prep-toolkit-transforms[pii-redactor]==<dpk_version>``

**This is the slow one.** The ``[pii-redactor]`` extra resolves to ~125 packages
(torch, flair, presidio) and the transform downloads a flair NER model on first use,
so the fixture allows a generous timeout. Sequential (no ``runtime_num_processors``):
each worker would load its own flair + presidio, so a pool multiplies peak memory;
the parallel path is covered by ``aws-tok``.

Runs on the rendered ``skypilot-aws`` template,
``space://home/environments/skypilot-aws``, in its plain-EC2 form (hf:// pulls
inline, so the fixture's ``step_count`` counts no hfpull step). It skips until
``make templated-envs`` renders it from your ``<dir>/skypilot-aws.yaml`` with
``EFS_FILE_SYSTEM_ID`` empty, and in CI; it also needs AWS credentials.

**Real EC2 — never runs by accident.** Extended-suite only AND skips unless AWS
credentials are present (:func:`gbserver.environment.skypilot.aws_credentials_present`).
The ``hf://`` input is public, so no HF_TOKEN is needed.
"""

from pathlib import Path

import pytest
from libgbtest.buildrunner.buildtest import (
    AbstractYamlBuildRunnerTest,
    get_test_data_dir_for,
)
from libgbtest.constants import extended_testing_only
from libgbtest.templated_envs import AWS_EC2, aws_form_is, requires_templated_env

from gbserver.environment.skypilot import aws_credentials_present

pytestmark = [pytest.mark.skypilot_integration, pytest.mark.templated_cluster]


@extended_testing_only
@pytest.mark.skipif(
    not aws_credentials_present(),
    reason=(
        "AWS credentials not in environment "
        "(set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY or AWS_PROFILE)"
    ),
)
@requires_templated_env("skypilot-aws", check=aws_form_is(AWS_EC2))
class TestSkypilotAwsDpkPii(AbstractYamlBuildRunnerTest):
    """dpk step, second transform on aws: pii_redactor with no step change."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)
