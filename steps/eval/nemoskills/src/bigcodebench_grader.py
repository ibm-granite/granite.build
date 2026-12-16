# SPDX-License-Identifier: Apache-2.0

"""BigCodeBench grading for ns's ``eval_type=bigcodebench``, in the image's own env.

ns's evaluator (``nemo_skills/evaluation/evaluator/code.py::eval_bigcodebench``)
imports ``bigcodebench.evaluate`` in the job venv and, when that fails,
pip-installs ``bigcodebench`` and BigCodeBench's eval requirements, unpinned and
from GitHub ``main``, at run time. The images have no pip and the jobs run
offline, and those ~70 libraries cannot share the job venv anyway. So the image
puts a small ``bigcodebench`` package on the job venv's path
(``nemoskills/harness/bigcodebench``, via a ``.pth``) whose ``evaluate`` is
:func:`evaluate` here. ns's evaluator then runs unchanged: its preprocessing
before, and after, its read of ``<file>_eval_results.json`` (each task's
``status``) and the ``-saved`` rename.

:func:`evaluate` grades in ``/opt/bigcodebench`` (``nemoskills/extras.sh``:
bigcodebench 0.2.5 with the hash-locked ``bigcodebench-requirements.txt``, the
tasks' libraries at current versions), by running ``bigcodebench_runner.py``
with that env's Python:

* the problems (tests and canonical solutions) are BigCodeBench's ``v0.1.4``
  split of ``bigcode/bigcodebench`` at :data:`DATASET_REVISION`, read from the HF
  cache and written beside the samples for ``BIGCODEBENCH_OVERRIDE_PATH``
  (bigcodebench would otherwise ``load_dataset`` it unpinned);
* grading is ``execution="local"`` only, and restricted to the sampled task ids
  (``selective_evaluate``), so a ``LIMIT`` run checks only those tasks' ground
  truth;
* the ground-truth pass (each task's canonical solution, run first) is cached
  under the samples' directory, per task selection, not in ``~/.cache``. Its
  pass rate, which measures what the lifted library versions broke, is in
  ``<file>_pass_at_k.json`` (``gt_pass_rate``, ``failed_tasks``), and the
  nemoskills bridge records it in results.json (:func:`ground_truth`). Like
  upstream, a task whose own solution fails is still graded, so each one
  counts as a model failure;
* a ``<file>_eval_results.json`` left by an interrupted run is removed first:
  bigcodebench would otherwise stop at an interactive overwrite prompt.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

DATASET = "bigcode/bigcodebench"
DATASET_REVISION = "b74c0d0bf70d2c0bc459be537895cca163007f1a"
DATASET_SPLIT = "v0.1.4"  # bigcodebench 0.2.5's BIGCODEBENCH_VERSION
BIGCODEBENCH_VERSION = "0.2.5"
BCB_PYTHON = os.environ.get(
    "GRANITE_BIGCODEBENCH_PYTHON", "/opt/bigcodebench/bin/python"
)
RUNNER = Path(__file__).with_name("bigcodebench_runner.py")
# Child environment entries that would point the env's Python at another env.
_DROP_ENV = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")


def _sample_ids(samples: Path) -> list[str]:
    ids: list[str] = []
    with samples.open() as f:
        for line in f:
            if line.strip():
                ids.append(json.loads(line)["task_id"])
    return ids


def problems_file(directory: Path) -> Path:
    """BigCodeBench's problems at the pinned revision, as a jsonl in ``directory``
    (written once; ``datasets`` reads the HF cache, so offline works)."""
    path = directory / f"bigcodebench-{DATASET_SPLIT}-{DATASET_REVISION[:12]}.jsonl"
    if not path.exists():
        import datasets

        ds = datasets.load_dataset(
            DATASET, split=DATASET_SPLIT, revision=DATASET_REVISION
        )
        part = path.with_name(path.name + ".part")
        ds.to_json(str(part), lines=True)
        part.rename(path)
    return path


def evaluate(
    split: str, subset: str, samples: str | None = None, **kwargs: Any
) -> None:
    """bigcodebench's ``evaluate`` signature, graded in the image's own env."""
    if samples is None or not str(samples).endswith(".jsonl"):
        raise ValueError(
            f"bigcodebench grading needs a samples .jsonl, got {samples!r}"
        )
    execution = kwargs.pop("execution", "local")
    if execution != "local":
        raise ValueError(
            f"bigcodebench execution={execution!r}: only local execution is supported (no remote evaluator)"
        )
    if subset != "full":
        raise ValueError(
            f"bigcodebench subset {subset!r}: only 'full' ({DATASET}) is pinned"
        )
    if not Path(BCB_PYTHON).exists():
        raise RuntimeError(
            f"bigcodebench grading needs the env {BCB_PYTHON} (the nemoskills images'"
            " /opt/bigcodebench); this image has none"
        )
    sample_path = Path(samples)
    ids = _sample_ids(sample_path)
    if not ids:
        raise ValueError(f"{samples}: no samples to grade")
    directory = sample_path.parent
    problems = problems_file(directory)
    with problems.open() as f:
        known = {json.loads(line)["task_id"] for line in f if line.strip()}
    unknown = sorted(set(ids) - known)
    if unknown:
        raise ValueError(
            f"{samples}: task ids not in {DATASET}@{DATASET_REVISION[:12]}: {unknown[:5]}"
        )
    stale = Path(str(sample_path)[: -len(".jsonl")] + "_eval_results.json")
    if stale.exists():
        log.warning("bigcodebench: removing %s from an earlier run (re-grading)", stale)
        stale.unlink()

    request = {
        "version": BIGCODEBENCH_VERSION,
        "kwargs": {
            **kwargs,
            "split": split,
            "subset": subset,
            "samples": str(sample_path),
            "execution": "local",
            "selective_evaluate": ",".join(sorted(set(ids))),
        },
    }
    req_path = directory / (sample_path.stem + "-bigcodebench-request.json")
    req_path.write_text(json.dumps(request, indent=1))
    env = {k: v for k, v in os.environ.items() if k not in _DROP_ENV}
    env["BIGCODEBENCH_OVERRIDE_PATH"] = str(problems)
    # bigcodebench keys its ground-truth cache by the dataset alone, not by the tasks
    # selected, so each selection gets its own cache.
    selection = hashlib.sha256(
        request["kwargs"]["selective_evaluate"].encode()
    ).hexdigest()[:16]
    env["XDG_CACHE_HOME"] = str(directory / "bigcodebench-cache" / selection)
    cmd = [BCB_PYTHON, "-I", str(RUNNER), str(req_path)]
    log.info(
        "bigcodebench: grading %d samples (%d tasks): %s",
        len(ids),
        len(set(ids)),
        " ".join(cmd),
    )
    r = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, check=False)
    if r.returncode:
        raise RuntimeError(f"bigcodebench grading of {samples} exited {r.returncode}")
    passk = Path(str(sample_path)[: -len(".jsonl")] + "_pass_at_k.json")
    if passk.exists():
        p = json.loads(passk.read_text())
        log.info(
            "bigcodebench: ground truth pass rate %s (%d tasks failing their own solution)",
            p.get("gt_pass_rate"),
            len(p.get("failed_tasks") or ()),
        )


def ground_truth(generation_dir: Path, repeats: int) -> dict[str, Any]:
    """The ground-truth pass each repeat's grading recorded
    (``output-rs<k>_pass_at_k.json``): how many of the graded tasks' own
    solutions pass in this env, and which fail. ``gt_pass_rate`` is ``None``
    when a repeat's file is missing (the grading wrote none)."""
    per_repeat, failed = [], set()
    for k in range(repeats):
        path = Path(generation_dir) / f"output-rs{k}_pass_at_k.json"
        if not path.is_file():
            log.warning("bigcodebench: %s is missing: no ground-truth pass rate", path)
            per_repeat.append({"repeat": k, "gt_pass_rate": None, "failed_tasks": None})
            continue
        p = json.loads(path.read_text())
        tasks = sorted(p.get("failed_tasks") or ())
        failed.update(tasks)
        per_repeat.append({"repeat": k, "gt_pass_rate": p.get("gt_pass_rate"), "failed_tasks": tasks})
    rates = [r["gt_pass_rate"] for r in per_repeat]
    return {
        "gt_pass_rate": None if not rates or None in rates else min(rates),
        "failed_tasks": sorted(failed),
        "per_repeat": per_repeat,
        "note": "tasks whose own solution fails in this env are still graded (as upstream): "
        "each counts as a model failure",
    }
