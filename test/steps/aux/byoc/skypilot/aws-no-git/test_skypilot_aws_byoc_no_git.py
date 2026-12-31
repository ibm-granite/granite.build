#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Integration test: byoc runs in an image without git on Skypilot/aws (#529).

The ``aws`` test's build, run in ``pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime``
instead of on the bare EC2 instance. That image has no git, and byoc clones the
repo before ``setup_command`` runs, so before #529 the step failed at setup with
``bash: git: command not found`` (build ``cb7a2e33``). byoc now installs git
before the clone (from conda-forge here, since the image has conda), and puts it
on ``PATH`` in ``run`` too. SUCCESS, plus the ``commit_hash`` that ``run`` records
with ``git rev-parse``, proves both.

Run it like the ``aws`` test, with AWS credentials exported::

    make -C steps/aux/byoc/skypilot test TESTS=test/aws-no-git

Runs on the rendered ``skypilot-aws`` template,
``space://home/environments/skypilot-aws``, in its plain-EC2 form. It skips until
``make templated-envs`` renders it from your ``<dir>/skypilot-aws.yaml`` with
``EFS_FILE_SYSTEM_ID`` empty, and in CI; it also needs AWS credentials.

Real EC2, so it is in the extended suite only and skips unless AWS credentials
are in the environment (:func:`gbserver.environment.skypilot.aws_credentials_present`).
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
class TestSkypilotAwsByocNoGit(AbstractYamlBuildRunnerTest):
    """byoc installs git, clones and runs in an image without git, on aws (EC2)."""

    def _get_yaml_spec_dir(self) -> Path:
        # Mode 1: steps/aux/byoc/skypilot/test-data/aws-no-git/
        # Mode 2: test-data/steps/aux/byoc/skypilot/aws-no-git/
        return get_test_data_dir_for(__file__)
