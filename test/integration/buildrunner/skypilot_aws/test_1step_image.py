# SPDX-License-Identifier: Apache-2.0

"""Containerized command-step target on AWS EC2 (via SkyPilot).

Runs a single ``command`` step whose ``command_config.image`` is set, so the
command executes INSIDE a Docker container on the provisioned EC2 instance:
SkyPilot on AWS renders ``image_id`` to ``docker:<image>`` and runs it with
Docker on the VM.

``env://`` (env_local) I/O is a no-op, so the test drives the command step
end-to-end without HF/S3 credentials — the simplest "does AWS + SkyPilot work"
smoke test.

Runs on the rendered ``skypilot-aws`` template,
``space://home/environments/skypilot-aws``, in its plain-EC2 form. It skips until
``make templated-envs`` renders it from your ``<dir>/skypilot-aws.yaml`` with
``EFS_FILE_SYSTEM_ID`` empty, and in CI; it also needs AWS credentials and
SkyPilot, and is gated on AWS credentials being present.

Prerequisites to actually run (locally, in the extended suite):
  1. AWS credentials configured (env vars or ``~/.aws/credentials``).
  2. SkyPilot installed and ``sky check aws`` passing.
  3. quay.io reachable from the launched instance (public image, no auth).
  4. ``make templated-envs ENV_PARAMS_DIR=<dir>`` run with a
     ``<dir>/skypilot-aws.yaml`` whose ``EFS_FILE_SYSTEM_ID`` is empty.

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
from libgbtest.templated_envs import AWS_EC2, aws_form_is, requires_templated_env


def _aws_credentials_available() -> bool:
    """True if AWS credentials look configured (env vars or ~/.aws/credentials)."""
    if os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"):
        return True
    return (Path.home() / ".aws" / "credentials").is_file()


# Real-infra build test, on the rendered skypilot-aws template's plain-EC2 form
# (SkyPilot provisions an EC2 instance) — only run in the extended suite (make
# extended-tests), not the fast quick-tests suite. The skypilot_integration group
# serializes concurrent AWS provisions so they don't race on SkyPilot's local state.
@extended_testing_only
@pytest.mark.skypilot_integration
@pytest.mark.templated_cluster
@pytest.mark.skipif(
    not _aws_credentials_available(),
    reason="AWS credentials not configured (set AWS_ACCESS_KEY_ID/"
    "AWS_SECRET_ACCESS_KEY or provide ~/.aws/credentials); SkyPilot cannot "
    "provision an EC2 instance. Also requires `sky check aws` to pass.",
)
@requires_templated_env("skypilot-aws", check=aws_form_is(AWS_EC2))
class TestSkypilotAws1StepImage(AbstractYamlBuildRunnerTest):
    """Single command step running inside a Docker image on AWS EC2 via SkyPilot."""

    def _get_yaml_spec_dir(self) -> Path:
        """Return the fixture dir holding this test's build.yaml and buildtest.yaml."""
        return get_test_data_dir_for(__file__) / "1step-image"
