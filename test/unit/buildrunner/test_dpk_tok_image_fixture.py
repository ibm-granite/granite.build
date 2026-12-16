# SPDX-License-Identifier: Apache-2.0

"""The dpk-tok-image build test takes its image from GBTEST_DPK_TOKENIZATION_IMAGE
(test_dpk_tok_image.py): the fixture names no registry, and the test fills it in."""

from pathlib import Path

import pytest
import yaml
from integration.standalone.buildrunner.skypilot_slurm_templated import (
    test_dpk_tok_image as dpk,
)
from libgbtest import fixture_render
from libgbtest.buildrunner import fixture_placeholder
from libgbtest.buildrunner.buildtest import BuildTestSpecification

FIXTURE = (
    Path(__file__).resolve().parents[3]
    / "test-data/integration/standalone/buildrunner/skypilot_slurm_templated/dpk-tok-image"
)
IMAGE = "registry.example.com/team/dpk-tokenization:dpk-1.1.8"


def _dpk_config(build: dict) -> dict:
    """The dpk step's dpk_config in a loaded build.yaml."""
    (step,) = build["granite.build"]["targets"]["tokenize"]["steps"]
    return step["config"]["dpk_config"]


@pytest.mark.parametrize(
    "environ, expected",
    [
        ({}, None),
        ({dpk.ENV_VAR_GBTEST_DPK_TOKENIZATION_IMAGE: ""}, None),
        ({dpk.ENV_VAR_GBTEST_DPK_TOKENIZATION_IMAGE: "  "}, None),
        ({dpk.ENV_VAR_GBTEST_DPK_TOKENIZATION_IMAGE: f" {IMAGE} "}, IMAGE),
    ],
)
def test_image_comes_from_the_env_var(environ, expected):
    """Unset or blank means no image (the test skips); otherwise it's trimmed."""
    assert dpk.dpk_tokenization_image(environ) == expected


def test_skip_reason_says_how_to_provide_one():
    """The skip names the variable and the Dockerfile to build."""
    reason = dpk.skip_reason()
    assert dpk.ENV_VAR_GBTEST_DPK_TOKENIZATION_IMAGE in reason
    assert "Dockerfile" in reason


def test_fixture_names_no_registry():
    """The fixture carries the placeholder, not a registry (#986)."""
    for name in ("build.yaml", "buildtest.yaml"):
        text = (FIXTURE / name).read_text(encoding="utf-8")
        assert dpk.IMAGE_PLACEHOLDER in text, name
        # The private registry host and namespace #986 removed, split in two so
        # this file doesn't match the issue's own `grep` for them.
        for leak in ("icr" ".io", "cil" "15"):
            assert leak not in text, (name, leak)


def test_unfilled_fixture_is_refused_before_launch():
    """Run without the test class (as the gbtest CLI does), the fixture stops early."""
    assert fixture_render.unfilled_placeholders(FIXTURE / "build.yaml") == [
        dpk.IMAGE_PLACEHOLDER
    ]


def test_rendered_build_yaml_runs_the_given_image(tmp_path):
    """The rendered copy names the image where the step reads it, and only there."""
    rendered = fixture_placeholder.render_placeholder_build_yaml(
        FIXTURE / "build.yaml", tmp_path, dpk.IMAGE_PLACEHOLDER, IMAGE
    )
    text = rendered.read_text(encoding="utf-8")
    assert dpk.IMAGE_PLACEHOLDER not in text
    assert _dpk_config(yaml.safe_load(text))["dpk_image"] == IMAGE
    assert fixture_render.unfilled_placeholders(rendered) == []


def test_expected_step_config_gets_the_image():
    """The spec's expected dpk_image is the one the build ran."""
    spec = BuildTestSpecification.from_yaml(FIXTURE / "buildtest.yaml")
    filled = fixture_placeholder.replace_placeholder_in_expected_configs(
        spec, dpk.IMAGE_PLACEHOLDER, IMAGE
    )
    (target,) = filled.target_expectations
    (step,) = target.expected_steps
    assert step.config["dpk_config"]["dpk_image"] == IMAGE
    assert step.config["dpk_config"]["transform"] == "tokenization2arrow"
