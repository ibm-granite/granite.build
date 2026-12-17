# SPDX-License-Identifier: Apache-2.0

"""libgbtest.buildrunner.fixture_placeholder: a test class fills its own fixture
placeholder in build.yaml and in the expected step configs."""

from pathlib import Path

import pytest
from libgbtest.buildrunner import fixture_placeholder
from libgbtest.buildrunner.buildtest import BuildTestSpecification

PLACEHOLDER = "__GBTEST_EXAMPLE_VALUE__"
VALUE = "registry.example.com/team/image:1.0"

BUILD_YAML = f"""\
granite.build:
  name: example
  targets:
    t:
      environment_uri: space://home/environments/example
      steps:
        - step_uri: space://steps/example
          config:
            image: {PLACEHOLDER}
"""

BUILDTEST_YAML = f"""\
tests: [runner]
space_uri: file:///tmp/space
targets: [t]
target_expectations:
  - target_name: t
    step_count: 1
    input_artifact_count: 0
    output_artifact_count: 0
    expected_steps:
      - step_uri: space://steps/example
        config:
            image: {PLACEHOLDER}
            nested:
              list: ["{PLACEHOLDER}", 3, "plain"]
              {PLACEHOLDER}: key-left-alone
"""


class _FakeTest:
    """The one attribute build_yaml_override reads from the running test."""

    def __init__(self, spec_dir: Path):
        self._spec_dir = spec_dir

    def _get_yaml_spec_dir(self) -> Path:
        return self._spec_dir


def _write_fixture(tmp_path: Path) -> Path:
    """A fixture dir holding build.yaml and buildtest.yaml."""
    fixture = tmp_path / "fixture"
    fixture.mkdir()
    (fixture / "build.yaml").write_text(BUILD_YAML, encoding="utf-8")
    (fixture / "buildtest.yaml").write_text(BUILDTEST_YAML, encoding="utf-8")
    return fixture


def test_render_fills_the_placeholder_and_leaves_the_fixture(tmp_path):
    """The copy has the value; the fixture still has the placeholder."""
    fixture = _write_fixture(tmp_path)
    out = tmp_path / "out"
    out.mkdir()
    rendered = fixture_placeholder.render_placeholder_build_yaml(
        fixture / "build.yaml", out, PLACEHOLDER, VALUE
    )
    assert rendered == out / "build.yaml"
    text = rendered.read_text(encoding="utf-8")
    assert PLACEHOLDER not in text
    assert f"image: {VALUE}" in text
    assert PLACEHOLDER in (fixture / "build.yaml").read_text(encoding="utf-8")


def test_render_rejects_a_build_yaml_without_the_placeholder(tmp_path):
    """A fixture that lost its placeholder fails loudly instead of running unfilled."""
    src = tmp_path / "build.yaml"
    src.write_text("granite.build: {}\n", encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(AssertionError, match=PLACEHOLDER):
        fixture_placeholder.render_placeholder_build_yaml(src, out, PLACEHOLDER, VALUE)


def test_override_points_at_the_rendered_copy_then_is_removed(tmp_path):
    """Inside the block the override names the filled copy; after it, both are gone."""
    test = _FakeTest(_write_fixture(tmp_path))
    with fixture_placeholder.build_yaml_override(test, PLACEHOLDER, VALUE) as rendered:
        assert test._build_yaml_override == str(rendered)
        assert VALUE in rendered.read_text(encoding="utf-8")
    assert not hasattr(test, "_build_yaml_override")
    assert not rendered.exists()


def test_override_is_removed_when_the_build_raises(tmp_path):
    """A failing build doesn't leave the override set for the next test."""
    test = _FakeTest(_write_fixture(tmp_path))
    with pytest.raises(RuntimeError, match="build failed"):
        with fixture_placeholder.build_yaml_override(
            test, PLACEHOLDER, VALUE
        ) as rendered:
            raise RuntimeError("build failed")
    assert not hasattr(test, "_build_yaml_override")
    assert not rendered.exists()


def test_an_existing_override_is_rendered_from_and_restored(tmp_path):
    """Stacked on another override (a mixin's, or the gbtest runner's --build-yaml),
    it fills that file, keeps the other one's work, and puts it back afterwards."""
    test = _FakeTest(_write_fixture(tmp_path))
    outer = tmp_path / "outer" / "build.yaml"
    outer.parent.mkdir()
    outer.write_text(
        BUILD_YAML.replace("name: example", "name: filled-by-outer"), encoding="utf-8"
    )
    test._build_yaml_override = str(outer)
    with fixture_placeholder.build_yaml_override(test, PLACEHOLDER, VALUE) as rendered:
        text = rendered.read_text(encoding="utf-8")
        assert "name: filled-by-outer" in text
        assert f"image: {VALUE}" in text
        assert test._build_yaml_override == str(rendered)
    assert test._build_yaml_override == str(outer)
    assert PLACEHOLDER in outer.read_text(encoding="utf-8")


def test_a_buildtest_yaml_naming_another_build_file_is_rendered_from_it(tmp_path):
    """The source is the build_yaml buildtest.yaml names, not always build.yaml."""
    fixture = _write_fixture(tmp_path)
    (fixture / "other-build.yaml").write_text(
        BUILD_YAML.replace("name: example", "name: other"), encoding="utf-8"
    )
    spec_path = fixture / "buildtest.yaml"
    spec_path.write_text(
        "build_yaml: other-build.yaml\n" + spec_path.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    test = _FakeTest(fixture)
    with fixture_placeholder.build_yaml_override(test, PLACEHOLDER, VALUE) as rendered:
        assert rendered.name == "other-build.yaml"
        assert "name: other" in rendered.read_text(encoding="utf-8")


def test_expected_configs_are_filled_in_a_copy(tmp_path):
    """Strings in nested dicts and lists are filled; keys, non-strings and the loaded
    spec are left as they were."""
    spec = BuildTestSpecification.from_yaml(_write_fixture(tmp_path) / "buildtest.yaml")
    filled = fixture_placeholder.replace_placeholder_in_expected_configs(
        spec, PLACEHOLDER, VALUE
    )
    config = filled.target_expectations[0].expected_steps[0].config
    assert config["image"] == VALUE
    assert config["nested"]["list"] == [VALUE, 3, "plain"]
    assert config["nested"][PLACEHOLDER] == "key-left-alone"
    original = spec.target_expectations[0].expected_steps[0].config
    assert original["image"] == PLACEHOLDER
