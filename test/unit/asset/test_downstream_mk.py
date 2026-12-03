# SPDX-License-Identifier: Apache-2.0

"""steps/downstream.mk, included from a directory outside granite.build's steps/.

A downstream repo includes it through a submodule to run YAML-only fixtures. The
pytest command is stubbed (BUILDTEST_PYTEST) with a script that records its
arguments and fails for one fixture, so these tests check the command line, the
ownership rule, BUILDTEST_EXCLUDE, and make's own failure behaviour (stop at the
first failure; keep going with -k; non-zero either way).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
DOWNSTREAM_MK = REPO_ROOT / "steps" / "downstream.mk"

pytestmark = pytest.mark.skipif(shutil.which("make") is None, reason="needs make")

_STUB = """\
import sys
from pathlib import Path
Path(sys.argv[1]).open("a").write(" ".join(sys.argv[2:]) + "\\n")
sys.exit(1 if any("[bad]" in a for a in sys.argv) else 0)
"""


def _repo(tmp_path: Path) -> Path:
    """A downstream step dir: fixtures good, bad and wrapped; Makefile including us."""
    step = tmp_path / "downstream" / "steps" / "aux" / "x" / "skypilot"
    for name in ("good", "bad", "wrapped"):
        d = step / "test-data" / name
        d.mkdir(parents=True)
        (d / "buildtest.yaml").write_text("space_uri: .\n")
    (step / "test" / "wrapped").mkdir(parents=True)
    (step / "test" / "wrapped" / "test_wrapped.py").write_text("")
    log = tmp_path / "calls.log"
    stub = tmp_path / "stub.py"
    stub.write_text(_STUB)
    (step / "Makefile").write_text(
        f"GB_ROOT := {REPO_ROOT}\n"
        f"BUILDTEST_PYTEST := {sys.executable} {stub} {log}\n"
        f"include {DOWNSTREAM_MK}\n"
    )
    return step


def _make(step: Path, *args: str) -> subprocess.CompletedProcess:
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "MAKEOVERRIDES")
    }
    return subprocess.run(
        ["make", "-s", *args],
        cwd=step,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def _calls(tmp_path: Path) -> list:
    log = tmp_path / "calls.log"
    return log.read_text().splitlines() if log.exists() else []


def test_list_shows_ownership(tmp_path):
    out = _make(_repo(tmp_path), "buildtests-list").stdout
    assert "YAML-only fixtures (make buildtests-<name>): bad good" in out
    assert "owned by a pytest wrapper in test/: wrapped" in out


def test_one_fixture_runs_its_two_node_ids_with_the_guard(tmp_path):
    result = _make(_repo(tmp_path), "buildtests-good")
    assert result.returncode == 0, result.stderr
    (call,) = _calls(tmp_path)
    runner = REPO_ROOT / "test/libgbtest/buildrunner/yaml_only_runner.py"
    assert call.startswith("-s ")
    assert f"{runner}::TestYamlOnlyFixture::test_runner[good]" in call
    assert f"{runner}::TestYamlOnlyFixture::test_runner_cancellation[good]" in call
    assert "--yaml-fixture-root=test-data" in call
    assert "--yaml-fixture-wrapper-root=test" in call
    assert "--fail-if-all-skipped" in call


def test_allow_skips_and_extra_args(tmp_path):
    result = _make(
        _repo(tmp_path),
        "buildtests-good",
        "BUILDTEST_ALLOW_SKIPS=true",
        "BUILDTEST_ARGS=--junitxml=r.xml",
    )
    assert result.returncode == 0, result.stderr
    (call,) = _calls(tmp_path)
    assert "--fail-if-all-skipped" not in call and call.endswith("--junitxml=r.xml")


def test_a_wrapped_fixture_has_no_target(tmp_path):
    result = _make(_repo(tmp_path), "buildtests-wrapped")
    assert result.returncode != 0
    assert _calls(tmp_path) == []


def test_buildtests_stops_at_the_first_failure(tmp_path):
    result = _make(_repo(tmp_path), "buildtests")
    assert result.returncode != 0
    # Targets run in name order: bad fails first, so good never runs.
    assert [c for c in _calls(tmp_path) if "[good]" in c] == []


def test_keep_going_runs_the_rest_and_still_fails(tmp_path):
    result = _make(_repo(tmp_path), "-k", "buildtests")
    assert result.returncode != 0
    calls = _calls(tmp_path)
    assert any("[bad]" in c for c in calls) and any("[good]" in c for c in calls)


def test_exclude_drops_a_fixture(tmp_path):
    result = _make(_repo(tmp_path), "buildtests", "BUILDTEST_EXCLUDE=bad")
    assert result.returncode == 0, result.stderr
    calls = _calls(tmp_path)
    assert len(calls) == 1 and "[good]" in calls[0]


def _tree(step: Path) -> None:
    """Add fixtures each discovery rule must agree on to a step's test-data/."""
    data = step / "test-data"
    for rel in ("slurm/cpu", "site-env", "good/site-env", ".cache/x", "__pycache__"):
        (data / rel).mkdir(parents=True, exist_ok=True)
        (data / rel / "buildtest.yaml").write_text("space_uri: .\n")
    (data / "buildtest.yaml").write_text("space_uri: .\n")  # at the root itself


def test_make_and_the_runner_find_the_same_fixtures(tmp_path):
    """downstream.mk's find and yaml_only_runner.yaml_only_fixtures share one rule."""
    sys.path.insert(0, str(REPO_ROOT / "test"))
    try:
        from libgbtest.buildrunner.yaml_only_runner import yaml_only_fixtures
    finally:
        sys.path.pop(0)
    step = _repo(tmp_path)
    _tree(step)
    out = _make(step, "buildtests-list").stdout
    listed = out.split("YAML-only fixtures (make buildtests-<name>): ")[1]
    from_make = listed.splitlines()[0].split()
    data = step / "test-data"
    from_runner = [
        str(d.relative_to(data)) for d in yaml_only_fixtures(data, step / "test")
    ]
    assert sorted(from_make) == sorted(from_runner) == ["bad", "good", "slurm/cpu"]


def test_a_nested_fixture_has_its_own_target(tmp_path):
    step = _repo(tmp_path)
    _tree(step)
    result = _make(step, "buildtests-slurm/cpu")
    assert result.returncode == 0, result.stderr
    (call,) = _calls(tmp_path)
    assert "::test_runner[slurm/cpu]" in call
