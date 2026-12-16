# SPDX-License-Identifier: Apache-2.0

"""The SLURM build tests name no site's partitions or GPU model.

They run on the developer's templated skypilot-slurm environment, whatever site it was
rendered for, so a partition or GPU model in them must come from the environment's
variables (``{{ environment.variables.NAME }}``, see
docs/environments/README.md#environment-variables), never a literal:

- ``zone`` is ``{{ environment.variables.CPU_PARTITION }}`` (or another variable). A GPU
  target sets none: the environment's ``config.zone`` is its GPU partition.
- ``accelerators`` is ``{{ environment.variables.GPU_TYPE }}:<count>``.
- No ``sbatch_options.constraint``: the template puts the site's GPU constraint on its GPU
  partition only, so a CPU target has nothing to clear (``constraint: null``), and a GPU
  target gets it from the environment.

Only YAML values are checked: comments may still describe where a test was calibrated.
"""

import pathlib
from typing import Any, Iterator, List, Tuple

import pytest
import yaml
from libgbtest.site_template import REPO_ROOT

_ENV_VARIABLE = "{{ environment.variables."
_GPU_TYPE = "{{ environment.variables.GPU_TYPE }}:"


def _build_test_files() -> List[pathlib.Path]:
    """Every build.yaml of a SLURM build test on the templated environment: the step
    sources (slurm-templated*, nemo-rl's slurm-sft), their published copies, the
    integration fixtures and the autotunex smoke test."""
    patterns = (
        "steps/**/test-data/slurm-templated*/build*.yaml",
        "test-data/steps/**/slurm-templated*/build*.yaml",
        "test-data/integration/**/skypilot_slurm_templated/**/build*.yaml",
        "autotunex/docker/buildtest/slurm-templated/build*.yaml",
        "steps/train/nemo-rl/skypilot/test-data/slurm-sft/build*.yaml",
        "test-data/steps/train/nemo-rl/skypilot/slurm-sft/build*.yaml",
    )
    return sorted({p for pattern in patterns for p in REPO_ROOT.glob(pattern)})


def _keyed_values(obj: Any, key: str = "") -> Iterator[Tuple[str, Any]]:
    """Every (key, value) pair in a nested YAML document, at any depth.

    Args:
        obj: The loaded document, or a part of it.
        key: The key ``obj`` sits under ("" at the top or in a list).

    Yields:
        Each mapping key with its value; list items inherit their list's key.
    """
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k), v
            yield from _keyed_values(v, str(k))
    elif isinstance(obj, list):
        for item in obj:
            yield from _keyed_values(item, key)


def _site_values(path: pathlib.Path) -> List[str]:
    """``key: value`` for each site value: a zone or accelerators value that isn't a
    variable, or any ``constraint``."""
    with open(path, encoding="utf-8") as f:
        doc = yaml.safe_load(f)
    hits = []
    for key, value in _keyed_values(doc):
        if key == "zone" and _ENV_VARIABLE not in str(value):
            hits.append(f"zone: {value}")
        if key == "accelerators" and not str(value).startswith(_GPU_TYPE):
            hits.append(f"accelerators: {value}")
        if key == "constraint":
            hits.append(f"constraint: {value}")
    return hits


_FILES = _build_test_files()


def test_the_build_tests_are_found():
    # The globs would silently match nothing after a move: guard against that.
    assert len(_FILES) >= 20, _FILES


@pytest.mark.parametrize("path", _FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_partitions_and_gpus_come_from_the_environment(path):
    hits = _site_values(path)
    assert not hits, (
        f"{path.relative_to(REPO_ROOT)} names site values {hits}: use "
        "{{ environment.variables.CPU_PARTITION }} for a CPU zone (a GPU target needs "
        "none) and {{ environment.variables.GPU_TYPE }}:<count> for accelerators, and "
        "set no sbatch_options.constraint (the environment's GPU partition carries it)"
    )
