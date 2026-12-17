# SPDX-License-Identifier: Apache-2.0

"""The SLURM eval recipes name no site's partitions or GPU model.

They run on the space's templated skypilot-slurm environment (its
SKYPILOT_SLURM_ENVIRONMENT_URI variable), whatever site it was rendered for, so their
defaults come from the environment's variables
(``{{ environment.variables.NAME }}``, see
docs/environments/README.md#environment-variables), never a literal:

- ``accelerators`` is ``{{ environment.variables.GPU_TYPE }}:$${TENSOR_PARALLEL_SIZE}``.
- ``GPU_PARTITION`` (the GPU targets' zone) defaults to the environment's ``GPU_PARTITION``,
  and ``CPU_PARTITION`` (the CPU-only score targets' zone) to its ``CPU_PARTITION``: each
  parameter is named after the variable it defaults to. ``--param`` still overrides them.
- ``CPU_PARTITION``, ``SCORE_CPUS`` and ``SCORE_MEMORY`` that ``parameters.yaml`` defines
  must be referenced by a build file beside it; nothing may define them unread (#978).
- No recipe defines or references the retired ``QUEUE`` / ``CPU_QUEUE`` names (#966).
"""

import pathlib
import re
from typing import List

import pytest
import yaml
from libgbtest.site_template import REPO_ROOT

_GPU_PARTITION = "{{ environment.variables.GPU_PARTITION }}"
_CPU_PARTITION = "{{ environment.variables.CPU_PARTITION }}"
_ACCELERATORS = re.compile(r"^\s*accelerators:\s*(?P<value>.*?)\s*$")
_GPU_TYPE = "{{ environment.variables.GPU_TYPE }}:"


def _site_accelerators(text: str) -> List[str]:
    """Every ``accelerators:`` line whose value doesn't start with the environment's GPU type.

    Args:
        text: A recipe file's text.

    Returns:
        The offending lines, stripped, in file order.
    """
    hits = []
    for line in text.splitlines():
        match = _ACCELERATORS.match(line)
        if match and not match["value"].strip("\"'").startswith(_GPU_TYPE):
            hits.append(line.strip())
    return hits


def _recipe_files(name: str) -> List[pathlib.Path]:
    """Every ``name`` file of an eval recipe's SkyPilot (SLURM) variant.

    Args:
        name: The file's basename or glob, e.g. ``"build*.yaml"``.

    Returns:
        The matching paths, sorted.
    """
    return sorted(REPO_ROOT.glob(f"recipes/evals/**/skypilot/{name}"))


_BUILDS = _recipe_files("build*.yaml")
_PARAMS = _recipe_files("parameters.yaml")


def _rel(path: pathlib.Path) -> str:
    """The path relative to the repo root, as a test id."""
    return str(path.relative_to(REPO_ROOT))


def test_the_recipes_are_found():
    # The globs would silently match nothing after a move: guard against that.
    assert len(_BUILDS) >= 60, _BUILDS
    assert len(_PARAMS) >= 60, _PARAMS


@pytest.mark.parametrize("path", _BUILDS, ids=_rel)
def test_accelerators_use_the_environment_gpu_type(path):
    hits = _site_accelerators(path.read_text(encoding="utf-8"))
    assert not hits, f"{_rel(path)}: use {_GPU_TYPE}<count>, not {hits}"


@pytest.mark.parametrize("path", _PARAMS, ids=_rel)
def test_partitions_default_to_the_environment_variables(path):
    params = yaml.safe_load(path.read_text(encoding="utf-8"))
    if "GPU_PARTITION" in params:
        assert params["GPU_PARTITION"] == _GPU_PARTITION, _rel(path)
    if "CPU_PARTITION" in params:
        assert params["CPU_PARTITION"] == _CPU_PARTITION, _rel(path)


_SCORE_KEYS = ("CPU_PARTITION", "SCORE_CPUS", "SCORE_MEMORY")


def _all_params_files() -> List[pathlib.Path]:
    """Every ``parameters.yaml`` under ``recipes/evals``, any variant.

    Returns:
        The matching paths, sorted.
    """
    return sorted(REPO_ROOT.glob("recipes/evals/**/parameters.yaml"))


@pytest.mark.parametrize("path", _all_params_files(), ids=_rel)
def test_defined_score_keys_are_referenced_by_a_build_file(path):
    params = yaml.safe_load(path.read_text(encoding="utf-8"))
    others = [
        other
        for other in sorted(path.parent.glob("*.yaml"))
        if other.name != "parameters.yaml"
    ]
    build_text = "\n".join(other.read_text(encoding="utf-8") for other in others)
    for key in _SCORE_KEYS:
        if key in params:
            referenced = re.search(rf"\$\$\{{{re.escape(key)}\}}", build_text)
            assert referenced, (
                f"{_rel(path.parent)} defines {key} in parameters.yaml but no "
                f"*.yaml build file in the directory references it"
            )


@pytest.mark.parametrize(
    "line",
    [
        'accelerators: "L40S:2"',
        'accelerators: "GH200:1"',
        "accelerators: H100:8",
        'accelerators: "{{ environment.variables.GPU_PARTITION }}:1"',
    ],
)
def test_the_check_catches_any_site_gpu(line):
    assert _site_accelerators(f"    resources:\n      {line}\n") == [line]


def test_the_check_accepts_the_environment_gpu_type():
    line = (
        'accelerators: "{{ environment.variables.GPU_TYPE }}:$${TENSOR_PARALLEL_SIZE}"'
    )
    assert not _site_accelerators(line)


@pytest.mark.parametrize("path", _PARAMS, ids=_rel)
def test_comments_name_only_the_partitions_a_recipe_has(path):
    text = path.read_text(encoding="utf-8")
    params = yaml.safe_load(text)
    comments = "\n".join(
        line for line in text.splitlines() if line.lstrip().startswith("#")
    )
    if "CPU_PARTITION" not in params:
        assert "CPU_PARTITION" not in comments, f"{_rel(path)} has no CPU_PARTITION"


_RETIRED_QUEUE_NAME = re.compile(r"\bQUEUE\b|\bCPU_QUEUE\b")


def test_no_recipe_still_names_the_retired_queue_parameters():
    # QUEUE and CPU_QUEUE were renamed to GPU_PARTITION and CPU_PARTITION (#966); no file
    # under recipes/evals may define or reference the old names, in code or comments.
    hits = []
    for path in sorted((REPO_ROOT / "recipes" / "evals").rglob("*")):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if _RETIRED_QUEUE_NAME.search(line):
                hits.append(f"{_rel(path)}: {line.strip()}")
    assert not hits, hits
