# SPDX-License-Identifier: Apache-2.0

"""DPK tokenization with in-step validation on skypilot-aws (real EC2).

The aws counterpart of ``test/slurm-tok/test_skypilot_slurm_dpk_tok.py``. Same
single target — ``transform: tokenization2arrow`` with ``validate: true`` — proven
on a real EC2 instance instead of the local Docker SLURM cluster. Only the
environment and the gates differ; the step (``space://steps/data/dpk``) and the
transform config are the same, so reaching SUCCESS proves the derivations and the
in-step validator hook hold on aws too.

Runs on the rendered ``skypilot-aws`` template,
``space://home/environments/skypilot-aws``, in its plain-EC2 form (hf:// pulls
inline, so the fixture's ``step_count`` counts no hfpull step). It skips until
``make templated-envs`` renders it from your ``<dir>/skypilot-aws.yaml`` with
``EFS_FILE_SYSTEM_ID`` empty, and in CI; it also needs AWS credentials.

**Real EC2 — never runs by accident.** It is extended-suite only AND skips unless
AWS credentials are present (:func:`gbserver.environment.skypilot.aws_credentials_present`),
so no instance is provisioned without credentials explicitly exported. The ``hf://``
input is public, so no HF_TOKEN is needed — the launcher's inline ``hf download`` runs
anonymously.

Fixtures (build.yaml/buildtest.yaml) live in the ``test-data/`` dir mirroring this
file, resolved by the repo's ``test/`` <-> ``test-data/`` helper so the pairing holds
in both test modes (see steps/README.md).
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
class TestSkypilotAwsDpkTok(AbstractYamlBuildRunnerTest):
    """dpk step: tokenization with in-step validation, end to end on aws (EC2)."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)
