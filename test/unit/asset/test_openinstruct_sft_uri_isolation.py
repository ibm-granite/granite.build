# SPDX-License-Identifier: Apache-2.0

"""The legacy and new `openinstruct-sft` steps each resolve only where they belong.

Two SFT steps share a leaf name: the hand-authored legacy asset at
skypilot/aws/steps/openinstruct-sft (fork-based, used by the granite4-350m aws
recipes) and the framework step skypilot/steps/train/openinstruct-sft (#229). The
new URI resolves to the new step on every SkyPilot environment. The legacy copy
lives in skypilot/aws/steps/, a shared folder since the skypilot-aws template
replaced the environment there (#931), and declares `subtypes: [aws]`: an AWS
environment gets it; no other SkyPilot environment does. Runs the real resolver against the real
configurations/assets tree.
"""

import pathlib
from typing import Optional

import pytest
from libgbtest.site_template import render_templated_env

from gbcommon.uri.space import SpaceURI
from gbcommon.uri.uri import URI

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
ASSETS = REPO_ROOT / "configurations" / "assets"
SKY = ASSETS / "environments" / "skypilot"
NEW_STEP = SKY / "steps" / "train" / "openinstruct-sft"
LEGACY_DIR = SKY / "aws" / "steps"
# Committed environments, and the templated one (configurations/templates/
# environments, rendered by make templated-envs), which the `envs` fixture renders
# from its example parameters.
COMMITTED_ENVS = {
    "kubernetes-local": (SKY / "kubernetes" / "local", "kubernetes"),
}
TEMPLATED_ENVS = {
    "slurm-templated": ("skypilot-slurm", "slurm"),
    "aws-templated": ("skypilot-aws", "aws"),
}
ENV_NAMES = sorted({*COMMITTED_ENVS, *TEMPLATED_ENVS})
_TL_ATTRS = (
    "base_uris",
    "space_secrets",
    "current_env_dir_uri",
    "current_env_class_name",
    "current_env_subtype",
)


@pytest.fixture(scope="module", name="envs")
def _envs(tmp_path_factory):
    """Every environment the tests use: name -> (env dir, subtype)."""
    root = tmp_path_factory.mktemp("templated-envs")
    envs = dict(COMMITTED_ENVS)
    for env, (template, subtype) in TEMPLATED_ENVS.items():
        envs[env] = (render_templated_env(template, root / template), subtype)
    return envs


def _legacy(envs):
    """The legacy AWS-only copy of openinstruct-sft."""
    return {(LEGACY_DIR / "openinstruct-sft").resolve()}


@pytest.fixture(autouse=True)
def _isolate_thread_local():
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


def _try_resolve(uri: str, env: str, envs) -> Optional[pathlib.Path]:
    """Resolve ``uri`` for ``env``; ``None`` when it is unresolvable there."""
    try:
        return _resolve(uri, env, envs)
    except ValueError as e:
        if "Unresolvable space uri" not in str(e):
            raise
        return None


def _resolve(uri: str, env: str, envs) -> pathlib.Path:
    env_dir, subtype = envs[env]
    with SpaceURI.with_current_env_class_name(
        "Skypilot", env_dir_uri=f"file://{env_dir}", env_subtype=subtype
    ):
        resolved = URI.get_uri(uri, default_scheme="file", secrets={})
    assert resolved.uri is not None, f"{uri} did not resolve to a path"
    return pathlib.Path(resolved.uri.path).resolve()


def test_new_step_is_published():
    assert (NEW_STEP / "step.yaml").is_file()


@pytest.mark.parametrize("env", ENV_NAMES)
def test_new_uri_resolves_to_the_new_step(env, envs):
    resolved = _resolve("space://steps/train/openinstruct-sft", env, envs)
    assert resolved == NEW_STEP.resolve()


@pytest.mark.parametrize("env", ["slurm-templated", "kubernetes-local"])
def test_legacy_copies_never_serve_another_env(env, envs):
    """An env-owned legacy copy is not a candidate for any other environment."""
    resolved = _try_resolve("space://steps/openinstruct-sft", env, envs)
    assert resolved not in _legacy(envs)


@pytest.mark.parametrize("env", ["aws-templated"])
def test_legacy_uri_resolves_on_aws(env, envs):
    expected = LEGACY_DIR / "openinstruct-sft"
    assert _resolve("space://steps/openinstruct-sft", env, envs) == expected.resolve()


def test_slurm_never_gets_an_aws_only_step(envs):
    """``hello`` exists only in skypilot/aws/steps (AWS only), so the slurm env can't resolve it."""
    assert _try_resolve("space://steps/hello", "slurm-templated", envs) is None
