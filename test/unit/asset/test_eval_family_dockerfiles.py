# SPDX-License-Identifier: Apache-2.0

"""The eval family Dockerfiles build on the shared base images and only add to them.

steps/eval/<family>/Dockerfile.{gpu,cpu} build FROM the base the Makefile passes
(ARG EVAL_BASE, from steps/eval/images/base/digests.mk), and every `uv sync` in
them is --inexact: a family layer may only add files to the base, because a
replaced or deleted base file leaves overlay whiteouts that SLURM's unprivileged
image import cannot apply (steps/eval/images/base/README.md). The image gate
catches actual whiteouts at scan time; this test catches the shape that causes
them before any build, in CI. Every org.granitebuild.vllm-version label in the
tree must name the vLLM venv lock's vllm.
"""

import re
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
_EVAL = REPO_ROOT / "steps" / "eval"
_DOCKERFILES = sorted(_EVAL.glob("*/Dockerfile.*"))


def _runs(text):
    """The RUN instructions, each with its continuation lines joined."""
    runs = []
    for line in text.splitlines():
        if line.startswith("RUN"):
            runs.append(line)
        elif runs and runs[-1].endswith("\\"):
            runs[-1] += "\n" + line
    return runs


def test_every_family_has_dockerfiles():
    # A glob that matched nothing would make every check below pass vacuously.
    assert len(_DOCKERFILES) >= 19, _DOCKERFILES


@pytest.mark.parametrize(
    "dockerfile", _DOCKERFILES, ids=lambda p: f"{p.parent.name}/{p.name}"
)
def test_family_dockerfile_builds_on_the_base_and_only_adds(dockerfile):
    text = dockerfile.read_text()
    assert "ARG EVAL_BASE\nFROM ${EVAL_BASE}" in text
    assert "FROM python:" not in text and "AS sysdeps" not in text
    syncs = [r for r in _runs(text) if r.startswith("RUN uv sync")]
    assert syncs
    for sync in syncs:
        assert "--inexact" in sync
        assert "--extra serve" not in sync


def test_every_vllm_version_label_names_the_vllm_lock():
    lock = tomllib.loads((_EVAL / "images" / "base" / "vllm" / "uv.lock").read_text())
    (vllm,) = [p["version"] for p in lock["package"] if p["name"] == "vllm"]
    labels = {
        path.relative_to(REPO_ROOT): re.findall(
            r"org\.granitebuild\.vllm-version=([0-9.]+)", path.read_text()
        )
        for path in _EVAL.rglob("Dockerfile*")
    }
    labels = {p: v for p, v in labels.items() if v}
    assert labels, "no org.granitebuild.vllm-version label found"
    for path, versions in labels.items():
        assert set(versions) == {
            vllm
        }, f"{path} labels vLLM {versions}, the vLLM lock pins {vllm}"
