# SPDX-License-Identifier: Apache-2.0

"""Unit tests for libgbtest.fixture_render placeholder rendering."""

import pathlib

import pytest
from libgbtest import fixture_render

_BUILD = """\
granite.build:
  targets:
    align:
      steps:
        - step_uri: space://steps/train/distill/tokenizer-align
          config:
            file_mounts:
              gbtest/chat_template.jinja: \\
                __GBTEST_REPO_ROOT__/steps/train/distill/tokenizer-align/skypilot/test-data/granite_4_role_generation.jinja
            align_config:
              chat_template: gbtest/chat_template.jinja
              require_chatml: false
"""


def _write(tmp_path, text: str):
    src = tmp_path / "src" / "build.yaml"
    src.parent.mkdir(parents=True)
    src.write_text(text)
    out = tmp_path / "out"
    out.mkdir()
    return src, out


def test_default_repo_root(tmp_path, monkeypatch):
    monkeypatch.delenv(fixture_render.ENV_VAR_GBTEST_REPO_ROOT, raising=False)
    src, out = _write(tmp_path, _BUILD)
    dest = fixture_render.render_repo_root_build_yaml(src, out)
    text = dest.read_text()
    assert fixture_render.REPO_ROOT_PLACEHOLDER not in text
    assert str(fixture_render.repo_root()) in text
    assert dest.parent == out
    assert "granite_4_role_generation.jinja" in text


def test_env_override(tmp_path, monkeypatch):
    """``GBTEST_REPO_ROOT`` wins when set."""
    monkeypatch.setenv(fixture_render.ENV_VAR_GBTEST_REPO_ROOT, "/tmp/my-root")
    src, out = _write(tmp_path, _BUILD)
    dest = fixture_render.render_repo_root_build_yaml(src, out)
    assert (
        "/tmp/my-root/steps/train/distill/tokenizer-align/skypilot/test-data/granite_4_role_generation.jinja"
        in dest.read_text()
    )


def test_no_placeholder_is_unchanged(tmp_path):
    text = "granite.build:\n  name: plain\n"
    src, out = _write(tmp_path, text)
    dest = fixture_render.render_repo_root_build_yaml(src, out)
    assert dest.read_text() == text


def test_the_only_granite_4_template_is_the_one_named(tmp_path):
    """The repo-root replacement points at the one template every fixture mounts."""
    monkeypatch = pytest.MonkeyPatch()
    try:
        # Do not set the env var — default to this repo.
        src = (
            pathlib.Path(fixture_render.repo_root())
            / "steps/train/distill/tokenizer-align/skypilot/test-data/granite_4_role_generation.jinja"
        )
        assert (
            src.is_file()
        ), f"the granite_4 template fixture names {src} does not exist"
    finally:
        monkeypatch.undo()


def test_destination_is_relative_so_the_mount_lands_in_the_workdir(
    tmp_path, monkeypatch
):
    """Fixture must name a relative destination (remapped into $GB_BUILD_WORKDIR)."""
    monkeypatch.delenv(fixture_render.ENV_VAR_GBTEST_REPO_ROOT, raising=False)
    src, out = _write(tmp_path, _BUILD)
    dest = fixture_render.render_repo_root_build_yaml(src, out)
    import yaml

    data = yaml.safe_load(dest.read_text())
    steps = data["granite.build"]["targets"]["align"]["steps"]
    mount_keys = list(next(iter(steps))["config"]["file_mounts"].keys())
    assert not any(k.startswith("/") for k in mount_keys), mount_keys
    # The in-container chat_template must equal the mount destination (the one place the file is).
    assert steps[0]["config"]["align_config"]["chat_template"] in mount_keys
