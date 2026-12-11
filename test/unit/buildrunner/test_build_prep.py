# SPDX-License-Identifier: Apache-2.0

"""buildtest.yaml gating fields and path expansion, and build_prep.

Covers the BuildTestSpecification fields a fixture without a pytest wrapper uses
(requires, markers, ...), ``${VAR}`` expansion in its paths, and
prepare_build_dir, which builds the directory the build runner archives when the
build.yaml's text must change (the hf:// push names).
"""

import base64
from pathlib import Path

import pytest
from libgbtest.buildrunner import build_prep
from libgbtest.buildrunner.build_prep import prepare_build_dir, spec_skip_reason
from libgbtest.buildrunner.buildtest import BuildTestSpecification
from pydantic import ValidationError

_EXPECT = (
    "target_expectations:\n"
    "  - target_name: t\n"
    "    step_count: 1\n"
    "    input_artifact_count: 0\n"
    "    output_artifact_count: 0\n"
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _fixture(tmp_path: Path) -> Path:
    """A fixture dir: build.yaml, an environment, a data dir and a buildtest.yaml."""
    fx = tmp_path / "fx"
    _write(fx / "build.yaml", "granite.build: {}\n")
    _write(fx / "environment.yaml", "type: skypilot\n")
    _write(fx / "data" / "rows.csv", "a,b\n")
    _write(fx / "buildtest.yaml", _EXPECT + "space_uri: .\n")
    return fx


def _snapshot(root: Path) -> dict:
    return {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }


# ---- spec fields -------------------------------------------------------------


def test_unknown_field_fails_at_load(tmp_path):
    _write(tmp_path / "buildtest.yaml", _EXPECT + "space_uri: .\nmarker: [x]\n")
    with pytest.raises(ValidationError, match="marker"):
        BuildTestSpecification.from_yaml(tmp_path / "buildtest.yaml")


def test_unknown_requires_field_fails_at_load(tmp_path):
    _write(
        tmp_path / "buildtest.yaml",
        _EXPECT + "space_uri: .\nrequires: {secret: [K]}\n",
    )
    with pytest.raises(ValidationError, match="secret"):
        BuildTestSpecification.from_yaml(tmp_path / "buildtest.yaml")


def test_defaults_change_nothing(tmp_path):
    _write(tmp_path / "buildtest.yaml", _EXPECT + "space_uri: .\n")
    spec = BuildTestSpecification.from_yaml(tmp_path / "buildtest.yaml")
    assert (spec.hf_push_cleanup, spec.markers, spec.extended_only) == (
        False,
        [],
        False,
    )
    assert spec.requires.model_dump() == {
        "secrets": [],
        "env": [],
        "not_in_cicd": False,
    }


def test_paths_expand_env_vars_and_resolve(tmp_path, monkeypatch):
    monkeypatch.setenv("GB_CHECKOUT", str(tmp_path / "gb"))
    _write(
        tmp_path / "t" / "buildtest.yaml",
        _EXPECT
        + "build_yaml: ${GB_CHECKOUT}/fx/build.yaml\n"
        + "space_uri: $GB_CHECKOUT/configurations/spaces/local\n",
    )
    spec = BuildTestSpecification.from_yaml(tmp_path / "t" / "buildtest.yaml")
    assert spec.build_yaml == str(tmp_path / "gb" / "fx" / "build.yaml")
    assert spec.space_uri == f"file://{tmp_path / 'gb'}/configurations/spaces/local"


def test_an_unset_env_var_is_an_error(tmp_path, monkeypatch):
    monkeypatch.delenv("NOPE_NOT_SET", raising=False)
    _write(
        tmp_path / "buildtest.yaml",
        _EXPECT + "space_uri: ${NOPE_NOT_SET}/space\n",
    )
    with pytest.raises(ValueError, match="NOPE_NOT_SET is not set"):
        BuildTestSpecification.from_yaml(tmp_path / "buildtest.yaml")


# ---- preparation -------------------------------------------------------------


def test_no_hooks_runs_the_fixture_as_is(tmp_path):
    fx = _fixture(tmp_path)
    spec = BuildTestSpecification.from_yaml(fx / "buildtest.yaml")
    work = tmp_path / "work"
    work.mkdir()
    assert prepare_build_dir(spec, work) == fx / "build.yaml"
    assert not any(work.iterdir())


def test_hooks_rewrite_a_copy_that_keeps_the_siblings(tmp_path):
    fx = _fixture(tmp_path)
    before = _snapshot(fx)
    spec = BuildTestSpecification.from_yaml(fx / "buildtest.yaml")
    work = tmp_path / "work"
    work.mkdir()
    built = prepare_build_dir(spec, work, [lambda text: text + "# hooked\n"])
    assert built.read_text().endswith("# hooked\n")
    # Siblings travel with the build: the runner archives this whole directory.
    assert (built.parent / "data" / "rows.csv").is_file()
    assert (built.parent / "environment.yaml").read_text() == "type: skypilot\n"
    assert _snapshot(fx) == before


def test_a_prepared_variant_keeps_its_name_and_the_sibling_build_yaml(tmp_path):
    fx = _fixture(tmp_path)
    _write(fx / "build-variant.yaml", "granite.build: {variant: true}\n")
    _write(
        fx / "buildtest.yaml",
        _EXPECT + "space_uri: .\nbuild_yaml: build-variant.yaml\n",
    )
    spec = BuildTestSpecification.from_yaml(fx / "buildtest.yaml")
    work = tmp_path / "work"
    work.mkdir()
    built = prepare_build_dir(spec, work, [lambda text: text + "# hooked\n"])
    assert built.name == "build-variant.yaml"
    assert (built.parent / "build.yaml").read_text() == "granite.build: {}\n"


# ---- requirements --------------------------------------------------------------


def _spec_with(tmp_path, requires: str) -> BuildTestSpecification:
    _write(
        tmp_path / "buildtest.yaml",
        _EXPECT + "space_uri: .\n" + f"requires: {requires}\n",
    )
    return BuildTestSpecification.from_yaml(tmp_path / "buildtest.yaml")


def _space(tmp_path: Path, secrets: dict) -> None:
    """A local space at ``tmp_path`` (the specs' ``space_uri: .``) whose own
    ``secrets_dir`` holds ``secrets``, outside the default local store."""
    secrets_dir = tmp_path / "my-secrets"
    secrets_dir.mkdir()
    # The local store keeps YAML secret values base64-encoded.
    lines = "".join(
        f"{k}: {base64.b64encode(v.encode()).decode()}\n" for k, v in secrets.items()
    )
    _write(secrets_dir / "secrets.yaml", lines or "{}\n")
    _write(
        tmp_path / "space.yaml",
        "name: downstream\n"
        "secret_manager:\n"
        "  type: local\n"
        f"  config: {{secrets_dir: {secrets_dir}}}\n",
    )


def test_requirements_met_run(tmp_path, monkeypatch):
    monkeypatch.setenv("SOME_TOKEN", "x")
    _space(tmp_path, {"KEY": "v"})
    spec = _spec_with(tmp_path, "{env: [SOME_TOKEN], secrets: [KEY]}")
    assert spec_skip_reason(spec) is None


def test_missing_env_skips(tmp_path, monkeypatch):
    monkeypatch.delenv("SOME_TOKEN", raising=False)
    spec = _spec_with(tmp_path, "{env: [SOME_TOKEN]}")
    assert "SOME_TOKEN not set" in spec_skip_reason(spec)


def test_missing_secret_skips_naming_the_space(tmp_path):
    _space(tmp_path, {"OTHER": "v"})
    spec = _spec_with(tmp_path, "{secrets: [SSH_KEY]}")
    reason = spec_skip_reason(spec)
    assert "SSH_KEY" in reason and "'downstream' space" in reason


def test_secrets_come_from_the_space_secret_manager(tmp_path, monkeypatch):
    """Not the default local store: the space's own secret manager decides."""
    monkeypatch.setenv("GB_HOME_DIR", str(tmp_path / "empty-home"))
    _space(tmp_path, {"SSH_KEY": "k"})
    spec = _spec_with(tmp_path, "{secrets: [SSH_KEY]}")
    assert spec_skip_reason(spec) is None


def test_an_unreadable_space_fails_instead_of_skipping(tmp_path):
    spec = _spec_with(tmp_path, "{secrets: [SSH_KEY]}")  # no space.yaml
    with pytest.raises(RuntimeError, match="could not read the secrets"):
        spec_skip_reason(spec)


def test_no_secrets_required_never_reads_the_space(tmp_path, monkeypatch):
    monkeypatch.setattr(
        build_prep, "_space_secrets", lambda uri: pytest.fail("space was read")
    )
    assert spec_skip_reason(_spec_with(tmp_path, "{env: []}")) is None


def test_not_in_cicd(tmp_path, monkeypatch):
    spec = _spec_with(tmp_path, "{not_in_cicd: true}")
    monkeypatch.setenv("RUNNING_IN_CICD", "True")
    assert "CI/CD" in spec_skip_reason(spec)
    monkeypatch.setenv("RUNNING_IN_CICD", "false")
    assert spec_skip_reason(spec) is None
