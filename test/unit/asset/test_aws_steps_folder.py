# SPDX-License-Identifier: Apache-2.0

"""The steps under configurations/assets/environments/skypilot/aws/steps/ serve AWS only.

That folder held the committed skypilot/aws environment until #931 replaced it with
the skypilot-aws template (space://home/environments/skypilot-aws). Without an
environment.yaml beside it, its steps/ is a shared folder (docs/environments/
step-resolution.md), so each step must say itself, with `subtypes: [aws]`, that it
serves Skypilot/aws environments only. Otherwise a SLURM or Kubernetes build asking
for space://steps/hello or space://steps/openinstruct-sft would get the AWS copy.
"""

import pathlib
from typing import List

import pytest
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
AWS_STEPS_DIR = (
    REPO_ROOT
    / "configurations"
    / "assets"
    / "environments"
    / "skypilot"
    / "aws"
    / "steps"
)


def aws_step_yamls() -> List[pathlib.Path]:
    """Every step.yaml directly under AWS_STEPS_DIR/<name>/."""
    return sorted(AWS_STEPS_DIR.glob("*/step.yaml"))


def test_the_folder_still_has_its_steps():
    """The scan below is not empty."""
    assert len(aws_step_yamls()) == 12


@pytest.mark.parametrize("step_yaml", aws_step_yamls(), ids=lambda p: p.parent.name)
def test_each_step_serves_skypilot_aws_only(step_yaml: pathlib.Path):
    configs = yaml.safe_load(step_yaml.read_text(encoding="utf-8"))[
        "environment_configs"
    ]
    assert set(configs) == {"Skypilot"}, step_yaml
    assert configs["Skypilot"].get("subtypes") == ["aws"], step_yaml
