#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Integration test: the eval-example step runs end to end on Skypilot/aws (real EC2).

This is a **step-level** test: it lives beside the eval-example step's Makefile in a
per-cluster subdir (``steps/eval/eval-example/skypilot/test/aws/``), with its fixtures in the
matching ``test-data/aws/``, and is developed and run independently of the
repository's central test suite (it is not in ``testpaths``). Run it via
``make test`` with the repo-root ``.venv`` activated and AWS credentials
exported::

    make -C steps/eval/eval-example/skypilot test

``make test`` depends on ``make space`` (and ``make image``), so the git-ignored
``space/`` directory that the ``buildtest.yaml``'s ``space_uri`` points at is
always rendered before pytest runs — this test therefore assumes the Space
already exists and does no rendering of its own. The step is consumed from that
generated Space by the stable ``space://steps/eval/eval-example`` URI; the monitors
resolve through ``space.yaml``'s ``base_uris`` chain to ``configurations/assets``.

Runs on the rendered ``skypilot-aws`` template,
``space://home/environments/skypilot-aws``, in its plain-EC2 form. It skips until
``make templated-envs`` renders it from your ``<dir>/skypilot-aws.yaml`` with
``EFS_FILE_SYSTEM_ID`` empty, and in CI; it also needs AWS credentials.

Exercises the custom-image ``eval-example`` step as a real build on a cloud backend: the
container runs ``eval.sh``, which writes a stub ``results.json`` (HF-free —
nothing is downloaded) that the step registers as a single ``env://`` output
artifact.

**Custom image — must be PUBLISHED first.** A SkyPilot EC2 node **pulls** the
eval image from its registry by the reference frozen into the step's
``image_id`` (``docker:${IMAGE_REF}``). So this test can only pass once that
image has been pushed to a **public/pullable** registry — build and publish it
first with a real ``REGISTRY`` (``make image publish-image REGISTRY=...``); the
committed default is the ``quay.io/your-org`` placeholder, which will not pull.

**Real EC2 — never runs by accident.** It is in the extended suite only AND
skips unless boto3's credential env vars are present (see
:func:`gbserver.environment.skypilot.aws_credentials_present`), so no instance
is ever provisioned without credentials explicitly exported into the
environment.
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


# Real-infra build test (provisions a real EC2 instance via Skypilot): only run
# in the extended suite, only when AWS credentials are present, and only on the
# rendered skypilot-aws template in its plain-EC2 form.
@extended_testing_only
@pytest.mark.skipif(
    not aws_credentials_present(),
    reason=(
        "AWS credentials not in environment "
        "(set AWS_ACCESS_KEY_ID/AWS_SECRET_ACCESS_KEY or AWS_PROFILE)"
    ),
)
@requires_templated_env("skypilot-aws", check=aws_form_is(AWS_EC2))
class TestSkypilotAwsEval(AbstractYamlBuildRunnerTest):
    """The eval-example step runs its published image end to end on aws (EC2)."""

    def _get_yaml_spec_dir(self) -> Path:
        # Fixtures (build.yaml/buildtest.yaml) live in the test-data/ dir that
        # mirrors this file, resolved by the repo's test/ ↔ test-data/ helper:
        #   steps/eval/eval-example/skypilot/test/aws/
        #       -> steps/eval/eval-example/skypilot/test-data/aws/  (co-located)
        # This step is not publishable (STEP_PUBLISHABLE := false), so there is
        # no Mode-2 copy under test/steps/ (see steps/README.md, "Two test
        # modes"). The Space is rendered and the image built by `make test`
        # (its `space`/`image` prerequisites) before this test runs.
        return get_test_data_dir_for(__file__)
