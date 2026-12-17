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
        # Find the file_mounts source (absolute after rendering). Count the mounts
        # checked so the loop cannot pass vacuously: if the fixture stops defining
        # file_mounts, or the step/target layout changes, the test must fail rather
        # than silently check nothing.
        checked = 0
        for target in data["granite.build"]["targets"].values():
            for step in target.get("steps", []):
                mounts = (step.get("config") or {}).get("file_mounts") or {}
                for dest, src in mounts.items():
                    assert not src.startswith("__GBTEST_REPO_ROOT__"), src
                    assert pathlib.Path(src).is_file(), f"mount source missing: {src}"
                    # Destination is relative (remapped into $GB_BUILD_WORKDIR).
                    assert not dest.startswith("/"), dest
                    checked += 1
        assert checked, "fixture has no file_mounts to verify"
    finally:
        if tmp is not None:
            tmp.cleanup()


def test_repo_root_discovered_from_the_fixture_path(tmp_path, monkeypatch):
    """A non-editable install: the checkout is found from the fixture's own path.

    ``libgbtest`` is packaged into the wheel, so this module's location can be
    ``site-packages`` rather than a checkout; the root must then come from the
    fixture being rendered, not from where the module happens to live.
    """
    monkeypatch.delenv(fixture_render.ENV_VAR_GBTEST_REPO_ROOT, raising=False)
    repo = tmp_path / "checkout"
    (repo / "steps").mkdir(parents=True)
    (repo / "pyproject.toml").write_text("# fake checkout\n")
    fixture_dir = repo / "steps" / "demo" / "skypilot" / "test-data" / "slurm-templated"
    fixture_dir.mkdir(parents=True)
    src = fixture_dir / "build.yaml"
    src.write_text(_BUILD)
    out = tmp_path / "out"
    out.mkdir()
    dest = fixture_render.render_repo_root_build_yaml(src, out)
    text = dest.read_text()
    assert fixture_render.REPO_ROOT_PLACEHOLDER not in text
    assert f"{repo}/steps/train/distill/tokenizer-align" in text
    # Still resolved from the fixture path when the module itself sits in
    # site-packages (not a checkout).
    site_packages = tmp_path / "site-packages" / "lib" / "python3.12"
    site_packages.mkdir(parents=True)
    monkeypatch.setattr(
        fixture_render, "__file__", str(site_packages / "fixture_render.py")
    )
    assert fixture_render.repo_root(src) == str(repo)


def test_repo_root_requires_both_checkout_markers(tmp_path, monkeypatch):
    """A directory with only ``steps/`` (e.g. ``test-data/``) is not a repo root."""
    monkeypatch.delenv(fixture_render.ENV_VAR_GBTEST_REPO_ROOT, raising=False)
    steps_only = tmp_path / "steps-only"
    (steps_only / "steps").mkdir(parents=True)
    assert fixture_render._find_repo_root(steps_only) is None


def test_repo_root_without_a_checkout_names_the_override(tmp_path, monkeypatch):
    """No checkout anywhere: fail early with the GBTEST_REPO_ROOT hint.

    A fixture outside any checkout, rendered while this module also sits outside
    one (site-packages), must raise here rather than render a path that only
    fails later as a launcher "mount source missing".
    """
    monkeypatch.delenv(fixture_render.ENV_VAR_GBTEST_REPO_ROOT, raising=False)
    site_packages = tmp_path / "site-packages" / "lib" / "python3.12"
    site_packages.mkdir(parents=True)
    monkeypatch.setattr(
        fixture_render, "__file__", str(site_packages / "fixture_render.py")
    )
    src, out = _write(tmp_path / "plain", _BUILD)
    with pytest.raises(RuntimeError, match=fixture_render.ENV_VAR_GBTEST_REPO_ROOT):
        fixture_render.render_repo_root_build_yaml(src, out)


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


# --- check_no_unfilled_placeholders: refuse a placeholder left for a test class ---


def _write_build_yaml(tmp_path: pathlib.Path, text: str) -> pathlib.Path:
    path = tmp_path / "build.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_unfilled_placeholders_in_values_and_keys_are_found(tmp_path):
    """Placeholders in values (inside longer strings too) and in keys, sorted, once each."""
    path = _write_build_yaml(
        tmp_path,
        "a: __GBTEST_B_VALUE__\n"
        "b: [x, 'hf://datasets/__GBTEST_A_ORG__/repo']\n"
        "__GBTEST_C_KEY__: 1\n"
        "d: __GBTEST_B_VALUE__\n",
    )
    assert fixture_render.unfilled_placeholders(path) == [
        "__GBTEST_A_ORG__",
        "__GBTEST_B_VALUE__",
        "__GBTEST_C_KEY__",
    ]


def test_comments_and_lowercase_lookalikes_are_not_placeholders(tmp_path):
    """A fixture may mention a placeholder in a comment; only __GBTEST_<UPPER>__ counts."""
    path = _write_build_yaml(
        tmp_path,
        "# fills __GBTEST_DPK_TOKENIZATION_IMAGE__ from the env\n"
        "a: __gbtest_lower__\n"
        "b: GBTEST_NO_UNDERSCORES\n",
    )
    assert fixture_render.unfilled_placeholders(path) == []
    fixture_render.check_no_unfilled_placeholders(path)


def test_missing_or_invalid_build_yaml_is_left_to_build_creation(tmp_path):
    """Neither raises here: build creation reports them with its own error."""
    missing = tmp_path / "nope.yaml"
    assert fixture_render.unfilled_placeholders(missing) == []
    invalid = _write_build_yaml(tmp_path, "a: [__GBTEST_X__\n")
    assert fixture_render.unfilled_placeholders(invalid) == []
    fixture_render.check_no_unfilled_placeholders(invalid)


def test_check_names_the_placeholder_and_where_to_look(tmp_path):
    """The error names the file and placeholder and points at the docs."""
    path = _write_build_yaml(tmp_path, "image: __GBTEST_DPK_TOKENIZATION_IMAGE__\n")
    with pytest.raises(ValueError) as err:
        fixture_render.check_no_unfilled_placeholders(path)
    message = str(err.value)
    assert str(path) in message
    assert "__GBTEST_DPK_TOKENIZATION_IMAGE__" in message
    assert "gbtest CLI" in message
    assert "build-test-fixture-placeholders" in message


def test_every_class_filled_placeholder_fixture_is_caught():
    """The repo's own fixtures with hf-push, S3 or image placeholders are all refused
    unfilled, so the gbtest CLI stops before launch on each of them."""
    root = pathlib.Path(fixture_render.repo_root())
    candidates = [
        *(root / "test-data").glob("**/build.yaml"),
        *(root / "steps").glob("**/test-data/**/build.yaml"),
    ]
    caught = {
        p: fixture_render.unfilled_placeholders(p)
        for p in candidates
        if fixture_render.unfilled_placeholders(p)
    }
    names = {name for found in caught.values() for name in found}
    # One of each kind the test classes fill: hf-push, S3 and the dpk image.
    assert {
        "__GBTEST_HF_PUSH_ORG__",
        "__GBTEST_S3_RUN__",
        "__GBTEST_DPK_TOKENIZATION_IMAGE__",
    } <= names, names


def test_the_harness_refuses_before_creating_the_build(tmp_path, monkeypatch):
    """_run_build_test runs the check before it sets up the space or creates the
    build, so an unfilled fixture never reaches the cluster."""
    from libgbtest.buildrunner import buildtest

    path = _write_build_yaml(tmp_path, "image: __GBTEST_EXAMPLE__\n")
    reached = []

    class _Spec:
        build_yaml = str(path)

    def _fail(*_args, **_kwargs):
        reached.append(True)
        raise AssertionError("got past the check")

    monkeypatch.setattr(buildtest.StoredBuild, "create", _fail)
    test = object.__new__(buildtest.AbstractBuildTest)
    monkeypatch.setattr(test, "_check_and_setup_space", _fail, raising=False)
    with pytest.raises(ValueError, match="__GBTEST_EXAMPLE__"):
        buildtest.AbstractBuildTest._run_build_test(test, None, _Spec())
    assert not reached
