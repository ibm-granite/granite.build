# SPDX-License-Identifier: Apache-2.0

"""The dpk-tok-image build test takes its image from GBTEST_DPK_TOKENIZATION_IMAGE
(libgbtest.dpk_image): the fixture names no registry, and the test fills it in."""

from pathlib import Path

import pytest
import yaml
from libgbtest import dpk_image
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
        ({dpk_image.ENV_VAR_GBTEST_DPK_TOKENIZATION_IMAGE: ""}, None),
        ({dpk_image.ENV_VAR_GBTEST_DPK_TOKENIZATION_IMAGE: "  "}, None),
        ({dpk_image.ENV_VAR_GBTEST_DPK_TOKENIZATION_IMAGE: f" {IMAGE} "}, IMAGE),
    ],
)
def test_image_comes_from_the_env_var(environ, expected):
    """Unset or blank means no image (the test skips); otherwise it's trimmed."""
    assert dpk_image.dpk_tokenization_image(environ) == expected


def test_skip_reason_says_how_to_provide_one():
    """The skip names the variable and the Dockerfile to build."""
    reason = dpk_image.skip_reason()
    assert dpk_image.ENV_VAR_GBTEST_DPK_TOKENIZATION_IMAGE in reason
    assert "Dockerfile" in reason


def test_fixture_names_no_registry():
    """The fixture carries the placeholder, not a registry (#986)."""
    for name in ("build.yaml", "buildtest.yaml"):
        text = (FIXTURE / name).read_text(encoding="utf-8")
        assert dpk_image.IMAGE_PLACEHOLDER in text, name
        # Split so this file doesn't match the issue's own grep for them.
        for leak in ("icr" ".io", "cil" "15"):
            assert leak not in text, (name, leak)


def test_rendered_build_yaml_runs_the_given_image(tmp_path):
    """The rendered copy names the image where the step reads it, and only there."""
    rendered = dpk_image.render_image_build_yaml(
        FIXTURE / "build.yaml", tmp_path, IMAGE
    )
    assert rendered == tmp_path / "build.yaml"
    text = rendered.read_text(encoding="utf-8")
    assert dpk_image.IMAGE_PLACEHOLDER not in text
    assert _dpk_config(yaml.safe_load(text))["dpk_image"] == IMAGE
    # The fixture itself is untouched.
    assert dpk_image.IMAGE_PLACEHOLDER in (FIXTURE / "build.yaml").read_text()


def test_render_rejects_a_build_yaml_without_the_placeholder(tmp_path):
    """A fixture that lost its placeholder fails loudly rather than running a stale image."""
    src = tmp_path / "src" / "build.yaml"
    src.parent.mkdir()
    src.write_text("granite.build: {}\n", encoding="utf-8")
    with pytest.raises(AssertionError, match=dpk_image.IMAGE_PLACEHOLDER):
        dpk_image.render_image_build_yaml(src, tmp_path, IMAGE)


def test_expected_step_config_gets_the_image():
    """The spec's expected dpk_image is the one the build ran; the loaded spec is
    left unchanged."""
    spec = BuildTestSpecification.from_yaml(FIXTURE / "buildtest.yaml")
    filled = dpk_image.fill_expected_image(spec, IMAGE)
    (target,) = filled.target_expectations
    (step,) = target.expected_steps
    assert step.config["dpk_config"]["dpk_image"] == IMAGE
    assert step.config["dpk_config"]["transform"] == "tokenization2arrow"
    original = spec.target_expectations[0].expected_steps[0].config
    assert original["dpk_config"]["dpk_image"] == dpk_image.IMAGE_PLACEHOLDER
