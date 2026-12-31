# SPDX-License-Identifier: Apache-2.0

"""fms-hf-tuning end to end on skypilot/aws (real EC2, one A10G per target).

SUCCESS proves the aws path for full fine-tuning and aLoRA: the quay.io image
pulls, the inline `hf download` stages SmolLM2-135M-Instruct, each method trains
3 steps with fms-hf-tuning (flash-attn on Ampere), and each `model` artifact
plus the peft_method/fms_hf_tuning_version metadata are recorded.

Runs on the rendered ``skypilot-aws`` template,
``space://home/environments/skypilot-aws``, in its plain-EC2 form (hf:// pulls
inline, so the fixture's ``step_count`` counts no hfpull step). It skips until
``make templated-envs`` renders it from your ``<dir>/skypilot-aws.yaml`` with
``EFS_FILE_SYSTEM_ID`` empty, and in CI; it also needs AWS credentials.

Real EC2 (costs money): extended AND skipped unless AWS credentials are in the
environment. The image must already be published (README.md, "Publishing the
image"). Two launches in one process: run pytest with -s (steps/README.md).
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
    reason="AWS credentials not in environment (set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY or AWS_PROFILE)",
)
@requires_templated_env("skypilot-aws", check=aws_form_is(AWS_EC2))
class TestSkypilotAwsTrainFmsHfTuning(AbstractYamlBuildRunnerTest):
    """fms-hf-tuning step: full fine-tuning and aLoRA end to end on aws (EC2)."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__)

    @pytest.mark.timeout(7500)  # above buildtest.yaml's timeout_minutes (120)
    def test_runner(self):
        """Run the happy-path build with room for the buildtest timeout."""
        super().test_runner()
