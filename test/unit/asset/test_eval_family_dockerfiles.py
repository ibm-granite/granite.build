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
_BASE_GPU_DOCKERFILE = _EVAL / "images" / "base" / "gpu" / "Dockerfile"
_MCPMARK_GPU_DOCKERFILE = _EVAL / "mcpmark" / "Dockerfile.gpu"


def _runs(text):
    """The RUN instructions, each with its continuation lines joined."""
    runs = []
    for line in text.splitlines():
        if line.startswith("RUN"):
            runs.append(line)
        elif runs and runs[-1].endswith("\\"):
            runs[-1] += "\n" + line
    return runs


def _instructions(text, verb):
    """The `verb` (ENV, WORKDIR, ...) instructions, continuations joined.

    Comment lines are skipped; a line ending in `\\` pulls in the next one
    (Dockerfile line continuations), so a joined instruction is one string.
    """
    out = []
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        if out and out[-1].endswith("\\"):
            out[-1] = out[-1][:-1] + line
        elif line.startswith(verb + " ") or line == verb:
            out.append(line)
    return out


def _env(text):
    """The ENV declarations of `text` as a dict (later ones win).

    Handles both `ENV k=v` (one or more per instruction, `\\`-continued) and
    the legacy `ENV k v` space form. Values in these files hold no spaces.
    """
    env = {}
    for instruction in _instructions(text, "ENV"):
        tokens = instruction[len("ENV") :].split()
        if "=" in tokens[0]:
            for token in tokens:
                key, _, value = token.partition("=")
                env[key] = value
        else:
            for key, value in zip(tokens[::2], tokens[1::2]):
                env[key] = value
    return env


def _final_workdir(text):
    """The last WORKDIR instruction's value (the image's working directory)."""
    workdirs = _instructions(text, "WORKDIR")
    assert workdirs, "no WORKDIR instruction found"
    return workdirs[-1].split(None, 1)[1]


def _flattened_stage(text):
    """The text of the final `FROM scratch` stage (the flattened image).

    Instruction lines only: these Dockerfiles mention "FROM scratch" in
    comments too (e.g. "FROM scratch dropped them"), and a substring search
    would slice from the last of those instead.
    """
    lines = text.splitlines(keepends=True)
    starts = [i for i, line in enumerate(lines) if line.startswith("FROM scratch")]
    assert starts, "no FROM scratch stage found"
    return "".join(lines[starts[-1] :])


def test_every_family_has_dockerfiles():
    # A glob that matched nothing would make every check below pass vacuously.
    assert len(_DOCKERFILES) >= 19, _DOCKERFILES


@pytest.mark.parametrize(
    "dockerfile", _DOCKERFILES, ids=lambda p: f"{p.parent.name}/{p.name}"
)
def test_family_dockerfile_builds_on_the_base_and_only_adds(dockerfile):
    text = dockerfile.read_text()
    # A global ARG (before the first FROM), so `FROM ${EVAL_BASE}` can read it; the
    # stages between them are the build-time-only uv and Syft (bind-mounted, not in
    # the image).
    first_from = re.search(r"^FROM ", text, re.M).start()
    assert re.search(r"^ARG EVAL_BASE$", text[:first_from], re.M)
    assert re.search(r"^FROM \$\{EVAL_BASE\}( AS \S+)?$", text, re.M)
    assert "FROM python:" not in text and "AS sysdeps" not in text
    syncs = [r for r in _runs(text) if re.search(r"(^RUN |&& )uv sync", r, re.M)]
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


def test_mcpmark_flattened_stage_redeclares_the_base_gpu_env_and_workdir():
    """mcpmark's flattened stage re-declares the base's ENV/WORKDIR by hand.

    `FROM scratch` resets ENV and WORKDIR, so mcpmark/Dockerfile.gpu copies
    every ENV the base GPU image declares, verbatim. Nothing else enforced
    that (the label test above checks vllm-version only), so a base ENV added
    or changed later would leave mcpmark silently behaving differently at run
    time. mcpmark may ADD its own ENVs (PIPX_*, HF_HOME, ...), but every base
    key must be there with the same value, and the final WORKDIR must match.
    """
    base = _flattened_stage(_BASE_GPU_DOCKERFILE.read_text())
    flattened = _flattened_stage(_MCPMARK_GPU_DOCKERFILE.read_text())
    base_env = _env(base)
    flattened_env = _env(flattened)
    # Guards against a parser rot that would make the parity check vacuous.
    assert {"PATH", "LANG", "EVALS_HOME", "GRANITE_EVALS_VLLM"} <= set(
        base_env
    ), base_env
    for key, value in base_env.items():
        assert flattened_env.get(key) == value, (
            f"mcpmark/Dockerfile.gpu declares {key}="
            f"{flattened_env.get(key)!r}, the base gpu Dockerfile has "
            f"{key}={value!r}: the flattened stage must re-declare every "
            "base ENV verbatim (FROM scratch reset it)"
        )
    assert _final_workdir(flattened) == _final_workdir(base)
