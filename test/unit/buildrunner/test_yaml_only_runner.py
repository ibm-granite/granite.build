# SPDX-License-Identifier: Apache-2.0

"""libgbtest.buildrunner.yaml_only_runner: discovery, ownership and marks.

A fixture with a pytest wrapper (``test/<name>/test_*.py``) is owned by it; one
without is YAML-only and becomes one generated test per fixture.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from libgbtest.buildrunner import yaml_only_runner as runner

REPO_ROOT = Path(__file__).resolve().parents[3]
_SPEC = (
    "target_expectations:\n"
    "  - {target_name: t, step_count: 1, input_artifact_count: 0, "
    "output_artifact_count: 0}\n"
    "space_uri: .\n"
)


def _step(tmp_path: Path) -> Path:
    """A step dir with one wrapped fixture and two YAML-only ones."""
    step = tmp_path / "step"
    for name, extra in (
        ("wrapped", ""),
        ("slurm-site", "markers: [skypilot_integration]\nextended_only: true\n"),
        ("kube", "timeout_minutes: 90\n"),
    ):
        d = step / "test-data" / name
        d.mkdir(parents=True)
        (d / "buildtest.yaml").write_text(_SPEC + extra)
    wrapper = step / "test" / "wrapped"
    wrapper.mkdir(parents=True)
    (wrapper / "test_wrapped.py").write_text("")
    # Rendered or cached dirs are never fixtures.
    junk = step / "test-data" / "kube" / "site-env"
    junk.mkdir()
    (junk / "buildtest.yaml").write_text(_SPEC)
    return step


def test_only_unwrapped_fixtures_are_yaml_only(tmp_path):
    step = _step(tmp_path)
    found = runner.yaml_only_fixtures(step / "test-data", step / "test")
    assert [d.name for d in found] == ["kube", "slurm-site"]


def test_without_a_wrapper_root_every_fixture_is_yaml_only(tmp_path):
    step = _step(tmp_path)
    found = runner.yaml_only_fixtures(step / "test-data", None)
    assert [d.name for d in found] == ["kube", "slurm-site", "wrapped"]


def test_a_missing_root_has_no_fixtures(tmp_path):
    assert runner.yaml_only_fixtures(tmp_path / "nope", None) == []


def test_marks_come_from_the_spec(tmp_path):
    step = _step(tmp_path)
    marks = {m.name: m for m in runner.fixture_marks(step / "test-data" / "slurm-site")}
    assert {"skypilot_integration", "extended", "timeout"} <= set(marks)
    assert marks["timeout"].args == (30 * 60 + 300,)
    kube = {m.name: m for m in runner.fixture_marks(step / "test-data" / "kube")}
    assert set(kube) == {"timeout"} and kube["timeout"].args == (90 * 60 + 300,)


def test_params_are_ided_by_the_path_under_the_root(tmp_path):
    step = _step(tmp_path)
    params = runner.fixture_params(step / "test-data", step / "test")
    assert [p.id for p in params] == ["kube", "slurm-site"]


@pytest.mark.timeout(300)
def test_collection_yields_one_test_per_yaml_only_fixture(tmp_path):
    """The real collection path: the runner module passed to pytest with the roots."""
    step = _step(tmp_path)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_XDIST")}
    env.update(GB_ENVIRONMENT="STANDALONE", GBTEST_MODE="mock")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "--collect-only",
            "-q",
            "-p",
            "no:cacheprovider",
            str(REPO_ROOT / "test/libgbtest/buildrunner/yaml_only_runner.py"),
            f"--yaml-fixture-root={step / 'test-data'}",
            f"--yaml-fixture-wrapper-root={step / 'test'}",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=280,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    ids = sorted(
        line.split("::", 2)[2]
        for line in result.stdout.splitlines()
        if "TestYamlOnlyFixture::" in line
    )
    assert ids == [
        "test_runner[kube]",
        "test_runner[slurm-site]",
        "test_runner_cancellation[kube]",
        "test_runner_cancellation[slurm-site]",
    ]


def test_nested_fixtures_are_found_but_not_the_root_or_hidden_dirs(tmp_path):
    root = tmp_path / "test-data"
    for rel in ("slurm/cpu", "slurm/gpu", ".cache/x", ""):
        (root / rel).mkdir(parents=True, exist_ok=True)
        (root / rel / "buildtest.yaml").write_text(_SPEC)
    found = runner.yaml_only_fixtures(root, None)
    assert [str(d.relative_to(root)) for d in found] == ["slurm/cpu", "slurm/gpu"]


def test_excluded_fixtures_are_left_out(tmp_path):
    step = _step(tmp_path)
    exclude = runner._exclude_set("slurm-site, other")
    params = runner.fixture_params(step / "test-data", step / "test", exclude)
    assert [p.id for p in params] == ["kube"]


@pytest.mark.parametrize(
    "text",
    [
        "space_uri: [unclosed\n",  # not YAML
        "- a list\n",  # not a mapping
        "timeout_minutes:\n",  # null
        "timeout_minutes: soon\n",  # not a number
    ],
)
def test_a_bad_spec_gets_the_default_timeout_instead_of_breaking_collection(
    tmp_path, text
):
    (tmp_path / "buildtest.yaml").write_text(text)
    (mark,) = runner.fixture_marks(tmp_path)
    assert mark.name == "timeout" and mark.args == (30 * 60 + 300,)


def test_markers_must_be_a_list(tmp_path):
    (tmp_path / "buildtest.yaml").write_text(_SPEC + "markers: ibm\n")
    assert [m.name for m in runner.fixture_marks(tmp_path)] == ["timeout"]
