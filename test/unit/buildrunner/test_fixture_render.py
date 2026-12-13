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
              gbtest/chat_template.jinja: __GBTEST_REPO_ROOT__/steps/train/distill/tokenizer-align/skypilot/test-data/granite_4_role_generation.jinja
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


def test_the_only_granite_4_template_is_the_one_named(monkeypatch):
    """The repo-root replacement points at the one template every fixture mounts."""
    monkeypatch.delenv(fixture_render.ENV_VAR_GBTEST_REPO_ROOT, raising=False)
    src = (
        pathlib.Path(fixture_render.repo_root())
        / "steps/train/distill/tokenizer-align/skypilot/test-data/granite_4_role_generation.jinja"
    )
    assert (
        src.is_file()
    ), f"the granite_4 template {src} named by the fixtures does not exist"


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


def test_maybe_render_no_placeholder_path_unchanged(tmp_path, monkeypatch):
    """When no placeholder is present the helper returns the original path."""
    monkeypatch.delenv(fixture_render.ENV_VAR_GBTEST_REPO_ROOT, raising=False)
    text = "granite.build:\n  name: plain\n"
    src = tmp_path / "build.yaml"
    src.write_text(text)
    rendered, tmp = fixture_render.maybe_render_repo_root_build_yaml(src)
    assert rendered == src
    assert tmp is None
    # The caller must not have created a temp dir.
    assert rendered.read_text() == text


def test_maybe_render_env_override(tmp_path, monkeypatch):
    """``GBTEST_REPO_ROOT`` override is honored by the helper used in buildtest.py."""
    monkeypatch.setenv(fixture_render.ENV_VAR_GBTEST_REPO_ROOT, "/tmp/my-root")
    src = tmp_path / "build.yaml"
    src.write_text(_BUILD)
    rendered, tmp = fixture_render.maybe_render_repo_root_build_yaml(src)
    try:
        assert fixture_render.REPO_ROOT_PLACEHOLDER not in rendered.read_text()
        assert (
            "/tmp/my-root/steps/train/distill/tokenizer-align/skypilot/test-data/granite_4_role_generation.jinja"
            in rendered.read_text()
        )
        assert rendered != src
    finally:
        if tmp is not None:
            tmp.cleanup()


def test_maybe_render_real_fixture_outside_libgbtest(tmp_path, monkeypatch):
    """Real SLURM fixture outside test/libgbtest/ is rendered and mount exists."""
    monkeypatch.delenv(fixture_render.ENV_VAR_GBTEST_REPO_ROOT, raising=False)
    # One of the six real fixtures (step-local, not under test/libgbtest/).
    fixture = (
        pathlib.Path(fixture_render.repo_root())
        / "steps/train/distill/tokenizer-align/skypilot/test-data/slurm-templated/build.yaml"
    )
    assert fixture.is_file(), f"fixture not found: {fixture}"
    rendered, tmp = fixture_render.maybe_render_repo_root_build_yaml(fixture)
    try:
        text = rendered.read_text()
        assert fixture_render.REPO_ROOT_PLACEHOLDER not in text
        import yaml

        data = yaml.safe_load(text)
        # Find the file_mounts source (absolute after rendering).
        for target in data["granite.build"]["targets"].values():
            for step in target.get("steps", []):
                mounts = (step.get("config") or {}).get("file_mounts") or {}
                for dest, src in mounts.items():
                    assert not src.startswith("__GBTEST_REPO_ROOT__"), src
                    assert pathlib.Path(src).is_file(), f"mount source missing: {src}"
                    # Destination is relative (remapped into $GB_BUILD_WORKDIR).
                    assert not dest.startswith("/"), dest
    finally:
        if tmp is not None:
            tmp.cleanup()


def test_maybe_render_preserves_sibling_for_relative_resolution(tmp_path, monkeypatch):
    """A build.yaml with siblings keeps them next to the rendered copy."""
    monkeypatch.delenv(fixture_render.ENV_VAR_GBTEST_REPO_ROOT, raising=False)
    src_dir = tmp_path / "orig"
    src_dir.mkdir()
    src = src_dir / "build.yaml"
    src.write_text(_BUILD)
    # Sibling that a relative file:// URI could name.
    sibling = src_dir / "environment.yaml"
    sibling.write_text("name: env\n")
    rendered, tmp = fixture_render.maybe_render_repo_root_build_yaml(src)
    try:
        assert rendered.parent != src_dir
        # Sibling was copied so relative file:// URIs resolve identically.
        assert (rendered.parent / "environment.yaml").is_file()
        assert (rendered.parent / "environment.yaml").read_text() == "name: env\n"
    finally:
        if tmp is not None:
            tmp.cleanup()
