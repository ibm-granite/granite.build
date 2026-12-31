# SPDX-License-Identifier: Apache-2.0

"""The steps under configurations/assets/environments/skypilot/aws/steps/ serve AWS only.

That folder held the committed skypilot/aws environment until #931 replaced it with
the skypilot-aws template (space://home/environments/skypilot-aws). Without an
environment.yaml beside it, its steps/ is a shared folder (docs/environments/
step-resolution.md), so each step must say itself, with `subtypes: [aws]`, that it
serves Skypilot/aws environments only. Otherwise a SLURM or Kubernetes build asking
for space://steps/hello or space://steps/openinstruct-sft would get the AWS copy.
"""

import os
import pathlib
import subprocess
from typing import List, Optional

import pytest
import yaml
from libgbtest.site_template import render_templated_env

from gbcommon.uri.space import SpaceURI
from gbcommon.uri.uri import URI

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
AWS_STEPS_DIR = (
    REPO_ROOT
    / "configurations"
    / "assets"
    / "environments"
    / "skypilot"
    / "aws"
    / "steps"
)


def aws_step_yamls() -> List[pathlib.Path]:
    """Every step.yaml directly under AWS_STEPS_DIR/<name>/."""
    return sorted(AWS_STEPS_DIR.glob("*/step.yaml"))


def test_the_folder_still_has_its_steps():
    """The scan below is not empty."""
    assert len(aws_step_yamls()) == 12


@pytest.mark.parametrize("step_yaml", aws_step_yamls(), ids=lambda p: p.parent.name)
def test_each_step_serves_skypilot_aws_only(step_yaml: pathlib.Path):
    configs = yaml.safe_load(step_yaml.read_text(encoding="utf-8"))[
        "environment_configs"
    ]
    assert set(configs) == {"Skypilot"}, step_yaml
    assert configs["Skypilot"].get("subtypes") == ["aws"], step_yaml


ASSETS = REPO_ROOT / "configurations" / "assets"
SKY = ASSETS / "environments" / "skypilot"
_TL_ATTRS = (
    "base_uris",
    "space_secrets",
    "current_env_dir_uri",
    "current_env_class_name",
    "current_env_subtype",
)
# The removed environment's URI: nothing may name it (CHANGELOG.md tells its history).
# Built from parts, so this file doesn't match its own pattern.
_REMOVED = "space://environments/" + r"skypilot/aws($|[^-a-zA-Z0-9_/])"


@pytest.fixture(scope="module", name="envs")
def _envs(tmp_path_factory):
    """name -> (env dir, subtype): the rendered templates and a committed k8s env."""
    root = tmp_path_factory.mktemp("templated-envs")
    return {
        "aws": (render_templated_env("skypilot-aws", root / "skypilot-aws"), "aws"),
        "slurm": (
            render_templated_env("skypilot-slurm", root / "skypilot-slurm"),
            "slurm",
        ),
        "kubernetes": (SKY / "kubernetes" / "local", "kubernetes"),
    }


@pytest.fixture(autouse=True)
def _isolate_thread_local():
    """Point base_uris at configurations/assets; restore the resolver's state after."""
    tl = SpaceURI._thread_local
    saved = {a: getattr(tl, a, None) for a in _TL_ATTRS}
    SpaceURI.set_baseuris([f"file://{ASSETS}"], {})
    try:
        yield
    finally:
        for attr, value in saved.items():
            if value is None:
                if hasattr(tl, attr):
                    delattr(tl, attr)
            else:
                setattr(tl, attr, value)


def _resolve(name: str, env: str, envs) -> Optional[pathlib.Path]:
    """Resolve space://steps/<name> for ``env``; None when unresolvable there."""
    env_dir, subtype = envs[env]
    with SpaceURI.with_current_env_class_name(
        "Skypilot", env_dir_uri=f"file://{env_dir}", env_subtype=subtype
    ):
        try:
            uri = URI.get_uri(
                f"space://steps/{name}", default_scheme="file", secrets={}
            )
        except ValueError as e:
            if "Unresolvable space uri" not in str(e):
                raise
            return None
    return pathlib.Path(uri.uri.path).resolve()


def test_the_environment_is_gone():
    """The folder holds steps only; skypilot-aws is a template now (#931)."""
    assert not (AWS_STEPS_DIR.parent / "environment.yaml").exists()


@pytest.mark.parametrize("step_yaml", aws_step_yamls(), ids=lambda p: p.parent.name)
def test_the_rendered_skypilot_aws_gets_each_step(step_yaml: pathlib.Path, envs):
    assert _resolve(step_yaml.parent.name, "aws", envs) == step_yaml.parent.resolve()


@pytest.mark.parametrize("env", ["slurm", "kubernetes"])
@pytest.mark.parametrize("step_yaml", aws_step_yamls(), ids=lambda p: p.parent.name)
def test_no_other_skypilot_env_gets_them(step_yaml: pathlib.Path, env: str, envs):
    resolved = _resolve(step_yaml.parent.name, env, envs)
    assert resolved is None or not resolved.is_relative_to(AWS_STEPS_DIR.resolve())


def test_nothing_names_the_removed_environment():
    """Every build, test, doc and skill moved to space://home/environments/skypilot-aws."""
    proc = subprocess.run(
        ["git", "grep", "-nE", _REMOVED, "--", ".", ":!CHANGELOG.md"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "GIT_PAGER": "cat"},
    )
    grep_ran = proc.returncode in (0, 1)  # 128: not a git checkout
    assert grep_ran, f"git grep failed ({proc.returncode}): {proc.stderr}"
    assert proc.returncode == 1, proc.stdout  # 1: no match
