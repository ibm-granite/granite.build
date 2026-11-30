# SPDX-License-Identifier: Apache-2.0

"""`make test-env` renders a site-file environment for a step's build tests.

A fixture whose targets use ``environment_uri: file:site-env`` gets
<fixture>/site-env/environment.yaml from the shared SLURM template and a site file.
`make test-env` renders it for every such fixture (TEST_ENV_DIRS narrows that), and
for the published copy under test-data/steps/ when there is one. site-env/ holds one
site's values, so it is git-ignored, publish-step doesn't copy it, and check-published
doesn't report it.

Like test_publish_step_space_uri.py, this runs the real steps/common.mk against a
throwaway step in a temp tree. REPO_ROOT is derived from common.mk's location, so the
template, the renderer and the venv are passed in from this checkout.
"""

import pathlib
import shutil
import stat
import subprocess
import sys

import pytest
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
COMMON_MK = REPO_ROOT / "steps" / "common.mk"
RENDER_STEP = REPO_ROOT / "steps" / "scripts" / "render_step_template.py"
TEMPLATE = REPO_ROOT / "recipes" / "environments" / "skypilot-slurm.template.yaml"
RENDER_ENV = REPO_ROOT / "scripts" / "render_env_template.py"
EXAMPLE_SITE = (
    REPO_ROOT
    / "recipes/granite-switch/skypilot/slurm/answerability-lora/site.example.yaml"
)

FIXTURES = {
    "site-plain": "      environment_uri: file:site-env\n",
    "site-quoted": '      environment_uri: "file:site-env"  # quoted\n',
    "local": "      environment_uri: space://environments/skypilot/slurm/local\n",
    "lookalike": "      environment_uri: file:site-env-x\n",
}


def _build_yaml(env_line):
    return "granite.build:\n  name: t\n  targets:\n    t:\n" + env_line


def _make_step(root):
    (root / "steps" / "scripts").mkdir(parents=True)
    shutil.copy(COMMON_MK, root / "steps" / "common.mk")
    shutil.copy(RENDER_STEP, root / "steps" / "scripts" / RENDER_STEP.name)
    step = root / "steps" / "fake" / "skypilot"
    step.mkdir(parents=True)
    (step / "Makefile").write_text("STEP_NAME := fake\ninclude ../../common.mk\n")
    (step / "step-template.yaml").write_text("name: fake\n")
    (step / ".gbignore").write_text("**/*.md\nsrc/**\n")
    (step / "USAGE.md").write_text("# fake\n")
    for name, env_line in FIXTURES.items():
        (step / "test" / name).mkdir(parents=True)
        (step / "test" / name / f"test_{name.replace('-', '_')}.py").write_text("")
        (step / "test-data" / name).mkdir(parents=True)
        (step / "test-data" / name / "build.yaml").write_text(_build_yaml(env_line))
        (step / "test-data" / name / "buildtest.yaml").write_text(
            "targets: [t]\nspace_uri: ../../space\ntests: [runner]\n"
        )
    # A committed custom environment (file:.) is published and drift-checked as before.
    (step / "test-data" / "local" / "environment.yaml").write_text("name: custom\n")
    return step


def _make(step, *args, check=True):
    return subprocess.run(
        [
            "make",
            "-s",
            *args,
            f"TEST_ENV_TEMPLATE={TEMPLATE}",
            f"TEST_ENV_RENDER={RENDER_ENV}",
            f"VENV_DIR={sys.prefix}",
            "PUBLISH_REQUIRE_IMAGE=false",
        ],
        cwd=step,
        check=check,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _rendered(root, *parts):
    return root.joinpath(*parts, "site-env", "environment.yaml")


@pytest.fixture(name="step")
def fixture_step(tmp_path):
    if shutil.which("make") is None:
        pytest.skip("make not installed")
    return _make_step(tmp_path)


def test_test_env_needs_a_site_file(step):
    result = _make(step, "test-env", check=False)
    assert result.returncode != 0
    assert "usage: make test-env SITE=<site file>" in result.stderr


def test_test_env_refuses_a_missing_site_file(step):
    result = _make(step, "test-env", "SITE=/nonexistent/site.yaml", check=False)
    assert result.returncode != 0
    assert "/nonexistent/site.yaml: no such file" in result.stderr


def test_test_env_renders_every_site_env_fixture(step):
    _make(step, "test-env", f"SITE={EXAMPLE_SITE}")
    for name in ("site-plain", "site-quoted"):
        out = _rendered(step, "test-data", name)
        env = yaml.safe_load(out.read_text())
        assert env["type"] == "Skypilot" and env["subtype"] == "slurm"
        assert env["name"] == yaml.safe_load(EXAMPLE_SITE.read_text())["ENV_NAME"]
        assert stat.S_IMODE(out.stat().st_mode) == 0o600
    for name in ("local", "lookalike"):
        assert not (step / "test-data" / name / "site-env").exists()


def test_test_env_dirs_narrows_the_render(step):
    _make(step, "test-env", f"SITE={EXAMPLE_SITE}", "TEST_ENV_DIRS=site-quoted")
    assert _rendered(step, "test-data", "site-quoted").is_file()
    assert not (step / "test-data" / "site-plain" / "site-env").exists()


def test_test_env_refuses_an_unknown_fixture_dir(step):
    result = _make(
        step, "test-env", f"SITE={EXAMPLE_SITE}", "TEST_ENV_DIRS=nope", check=False
    )
    assert result.returncode != 0
    assert "test-data/nope: no such fixture dir" in result.stderr


@pytest.mark.parametrize("dirs", ["../test", "site-plain/sub", ".hidden"])
def test_test_env_dirs_refuses_a_path_that_is_not_a_fixture_name(step, dirs):
    # Each one names an existing dir, so only the name check stops a render into a
    # site-env/ outside test-data/*/, which .gitignore and the guards don't cover.
    (step / "test-data" / "site-plain" / "sub").mkdir()
    (step / "test-data" / ".hidden").mkdir()
    result = _make(
        step, "test-env", f"SITE={EXAMPLE_SITE}", f"TEST_ENV_DIRS={dirs}", check=False
    )
    assert result.returncode != 0
    assert f"TEST_ENV_DIRS: '{dirs}' must be a fixture dir name" in result.stderr
    root = step.parents[2]
    assert not [p for p in root.rglob("site-env") if p.is_dir()]


def test_test_env_reports_a_site_file_missing_a_key(step, tmp_path):
    site = tmp_path / "partial.yaml"
    site.write_text("ENV_NAME: partial\n")
    result = _make(step, "test-env", f"SITE={site}", check=False)
    assert result.returncode != 0
    assert "render_env_template" in result.stderr
    assert not (
        step / "test-data" / "site-plain" / "site-env" / "environment.yaml"
    ).exists()


def test_publish_step_never_copies_site_env_but_test_env_renders_both_copies(step):
    root = step.parents[2]
    published = root / "test-data" / "steps" / "fake" / "skypilot"
    _make(step, "test-env", f"SITE={EXAMPLE_SITE}")
    _make(step, "publish-step")
    assert not (published / "site-plain" / "site-env").exists()
    assert (published / "local" / "environment.yaml").read_text() == "name: custom\n"

    _make(step, "test-env", f"SITE={EXAMPLE_SITE}")
    assert _rendered(published, "site-plain").read_bytes() == (
        _rendered(step, "test-data", "site-plain").read_bytes()
    )


def test_check_published_ignores_site_env_on_either_side(step):
    root = step.parents[2]
    published = root / "test-data" / "steps" / "fake" / "skypilot"
    _make(step, "publish-step")
    _make(step, "test-env", f"SITE={EXAMPLE_SITE}")
    assert "OK:" in _make(step, "check-published").stdout
    shutil.rmtree(published / "site-plain" / "site-env")
    assert "OK:" in _make(step, "check-published").stdout


def test_check_published_still_reports_a_drifted_custom_environment(step):
    _make(step, "publish-step")
    (step / "test-data" / "local" / "environment.yaml").write_text("name: edited\n")
    result = _make(step, "check-published", check=False)
    assert "DRIFT" in result.stdout


@pytest.mark.parametrize(
    "path",
    [
        "steps/aux/byoc/skypilot/test-data/slurm-site/site-env/environment.yaml",
        "steps/train/nemo-rl/skypilot/test-data/slurm-sft/site-env/environment.yaml",
        "test-data/steps/eval/bfcl/skypilot/slurm-site/site-env/environment.yaml",
        "steps/eval/officeqa/skypilot/test-data/slurm-site/officeqa-synthetic/"
        "site-env/environment.yaml",
    ],
)
def test_rendered_environments_are_git_ignored(path):
    result = subprocess.run(
        ["git", "check-ignore", "-q", path], cwd=REPO_ROOT, check=False, timeout=30
    )
    assert result.returncode == 0, f"{path} is not git-ignored"


def test_committed_fixture_files_are_not_git_ignored():
    path = "steps/aux/byoc/skypilot/test-data/slurm-site/build.yaml"
    result = subprocess.run(
        ["git", "check-ignore", "-q", path], cwd=REPO_ROOT, check=False, timeout=30
    )
    assert result.returncode == 1
