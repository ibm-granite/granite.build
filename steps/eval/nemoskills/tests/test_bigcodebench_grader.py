# SPDX-License-Identifier: Apache-2.0
"""BigCodeBench grading in the image's own env (bigcodebench_grader, bigcodebench_runner,
the job venv's stand-in ``bigcodebench`` package)."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest
from granite_evals.benchmarks import bigcodebench_grader as grader
from granite_evals.benchmarks import bigcodebench_runner as runner

FAMILY = Path(__file__).resolve().parents[1]
HARNESS = FAMILY / "harness"


def _samples(tmp_path: Path, ids: list[str]) -> Path:
    path = tmp_path / "output-rs0.jsonl"
    path.write_text(
        "".join(
            json.dumps({"task_id": i, "solution": "x = 1", "split": "full"}) + "\n"
            for i in ids
        )
    )
    return path


def _problems(tmp_path: Path, ids: list[str]) -> Path:
    path = (
        tmp_path
        / f"bigcodebench-{grader.DATASET_SPLIT}-{grader.DATASET_REVISION[:12]}.jsonl"
    )
    path.write_text(
        "".join(
            json.dumps({"task_id": i, "test": "", "code_prompt": ""}) + "\n"
            for i in ids
        )
    )
    return path


FAKE_RUNNER = r"""
import json, os, sys
req = json.load(open(sys.argv[1]))
kw = req["kwargs"]
out = kw["samples"][: -len(".jsonl")]
json.dump({"argv": sys.argv, "flags": {"isolated": sys.flags.isolated},
           "env": {k: os.environ.get(k) for k in ("BIGCODEBENCH_OVERRIDE_PATH", "XDG_CACHE_HOME", "PYTHONPATH", "VIRTUAL_ENV")},
           "request": req}, open(out + "_seen.json", "w"))
json.dump({"gt_pass_rate": 1.0, "failed_tasks": []}, open(out + "_pass_at_k.json", "w"))
sys.exit(int(os.environ.get("FAKE_RC", "0")))
"""


@pytest.fixture
def fake_env(tmp_path, monkeypatch):
    fake = tmp_path / "fake_runner.py"
    fake.write_text(FAKE_RUNNER)
    monkeypatch.setattr(grader, "BCB_PYTHON", sys.executable)
    monkeypatch.setattr(grader, "RUNNER", fake)
    return tmp_path


def test_refuses_remote_execution_other_subsets_and_a_missing_env(
    tmp_path, monkeypatch
):
    samples = _samples(tmp_path, ["BigCodeBench/0"])
    monkeypatch.setattr(grader, "BCB_PYTHON", sys.executable)
    with pytest.raises(ValueError, match="only local execution"):
        grader.evaluate("instruct", "full", samples=str(samples), execution="gradio")
    with pytest.raises(ValueError, match="only 'full'"):
        grader.evaluate("instruct", "hard", samples=str(samples), execution="local")
    with pytest.raises(ValueError, match="samples .jsonl"):
        grader.evaluate("instruct", "full", samples=None)
    monkeypatch.setattr(grader, "BCB_PYTHON", str(tmp_path / "missing" / "python"))
    with pytest.raises(RuntimeError, match="needs the env"):
        grader.evaluate("instruct", "full", samples=str(samples), execution="local")


def test_grades_only_the_sampled_tasks_in_the_env_with_the_pinned_problems(
    fake_env, monkeypatch
):
    ids = ["BigCodeBench/7", "BigCodeBench/3", "BigCodeBench/7"]
    samples = _samples(fake_env, ids)
    problems = _problems(
        fake_env, ["BigCodeBench/3", "BigCodeBench/7", "BigCodeBench/9"]
    )
    stale = fake_env / "output-rs0_eval_results.json"
    stale.write_text("{}")
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    monkeypatch.setenv("VIRTUAL_ENV", "/opt/granite-evals/.venv")

    grader.evaluate(
        "instruct",
        "full",
        samples=str(samples),
        execution="local",
        pass_k="1",
        calibrated=True,
        save_pass_rate=True,
    )

    seen = json.loads((fake_env / "output-rs0_seen.json").read_text())
    kw = seen["request"]["kwargs"]
    assert kw["selective_evaluate"] == "BigCodeBench/3,BigCodeBench/7"
    assert (
        kw["execution"] == "local"
        and kw["split"] == "instruct"
        and kw["subset"] == "full"
    )
    assert (
        kw["pass_k"] == "1"
        and kw["calibrated"] is True
        and kw["save_pass_rate"] is True
    )
    assert seen["request"]["version"] == grader.BIGCODEBENCH_VERSION
    assert seen["env"]["BIGCODEBENCH_OVERRIDE_PATH"] == str(problems)
    assert seen["env"]["XDG_CACHE_HOME"].startswith(
        str(fake_env / "bigcodebench-cache") + os.sep
    )
    assert seen["env"]["PYTHONPATH"] is None and seen["env"]["VIRTUAL_ENV"] is None
    assert seen["flags"]["isolated"] == 1
    assert not stale.exists()


def test_each_task_selection_gets_its_own_ground_truth_cache(fake_env):
    _problems(fake_env, ["BigCodeBench/1", "BigCodeBench/2"])
    caches = []
    for ids in (["BigCodeBench/1"], ["BigCodeBench/1", "BigCodeBench/2"]):
        samples = _samples(fake_env, ids)
        grader.evaluate("instruct", "full", samples=str(samples), execution="local")
        caches.append(
            json.loads((fake_env / "output-rs0_seen.json").read_text())["env"][
                "XDG_CACHE_HOME"
            ]
        )
    assert caches[0] != caches[1]


def test_refuses_task_ids_the_pinned_problems_do_not_have(fake_env):
    samples = _samples(fake_env, ["BigCodeBench/1", "BigCodeBench/99999"])
    _problems(fake_env, ["BigCodeBench/1"])
    with pytest.raises(ValueError, match="BigCodeBench/99999"):
        grader.evaluate("instruct", "full", samples=str(samples), execution="local")


def test_a_failed_grading_fails_the_evaluation(fake_env, monkeypatch):
    samples = _samples(fake_env, ["BigCodeBench/1"])
    _problems(fake_env, ["BigCodeBench/1"])
    monkeypatch.setenv("FAKE_RC", "3")
    with pytest.raises(RuntimeError, match="exited 3"):
        grader.evaluate("instruct", "full", samples=str(samples), execution="local")


def test_problems_file_reads_the_pinned_revision_once(tmp_path, monkeypatch):
    calls = []

    class FakeDataset:
        def to_json(self, path, lines):
            assert lines is True
            Path(path).write_text(json.dumps({"task_id": "BigCodeBench/0"}) + "\n")

    def load_dataset(name, **kwargs):
        calls.append((name, kwargs))
        return FakeDataset()

    monkeypatch.setitem(
        sys.modules, "datasets", types.SimpleNamespace(load_dataset=load_dataset)
    )
    first = grader.problems_file(tmp_path)
    second = grader.problems_file(tmp_path)
    assert first == second and first.read_text().count("\n") == 1
    assert calls == [
        (
            grader.DATASET,
            {"split": grader.DATASET_SPLIT, "revision": grader.DATASET_REVISION},
        )
    ]


def test_the_stand_in_package_answers_ns_import_with_the_grader(monkeypatch):
    monkeypatch.syspath_prepend(str(HARNESS))
    for name in ("bigcodebench", "bigcodebench.evaluate"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    module = importlib.import_module("bigcodebench.evaluate")
    assert module.evaluate is grader.evaluate
    assert Path(module.__file__).resolve().is_relative_to(HARNESS.resolve())


FAKE_BCB = {
    "bigcodebench/__init__.py": "__version__ = '{version}'\n",
    "bigcodebench/evaluate.py": (
        "import json, sys\n"
        "import gradio_client, e2b, datasets\n"
        "from bigcodebench.generate import run_codegen\n"
        "def evaluate(**kw):\n"
        "    for call in (gradio_client.Client, e2b.Sandbox, datasets.load_dataset, run_codegen):\n"
        "        try:\n"
        "            call()\n"
        "        except RuntimeError:\n"
        "            pass\n"
        "        else:\n"
        "            raise AssertionError('a stub did not refuse')\n"
        "    json.dump(kw, open(kw['samples'] + '.kw', 'w'))\n"
    ),
}


@pytest.mark.parametrize("version,rc", [(grader.BIGCODEBENCH_VERSION, 0), ("0.0.1", 2)])
def test_runner_stubs_the_unused_imports_and_checks_the_version(tmp_path, version, rc):
    for rel, text in FAKE_BCB.items():
        path = tmp_path / "site" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text.format(version=version))
    req = tmp_path / "req.json"
    kwargs = {
        "split": "instruct",
        "subset": "full",
        "samples": str(tmp_path / "s.jsonl"),
    }
    req.write_text(
        json.dumps({"version": grader.BIGCODEBENCH_VERSION, "kwargs": kwargs})
    )
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "site")}
    r = subprocess.run(
        [sys.executable, str(Path(runner.__file__)), str(req)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == rc, r.stderr
    if rc == 0:
        assert json.loads((tmp_path / "s.jsonl.kw").read_text()) == kwargs
    else:
        assert "expects" in r.stderr


def _real_problems(tmp_path: Path) -> Path:
    if not Path(grader.BCB_PYTHON).exists():
        pytest.skip(
            f"no BigCodeBench env at {grader.BCB_PYTHON} (the nemoskills images have one)"
        )
    try:
        return grader.problems_file(tmp_path)
    except Exception as e:  # noqa: BLE001 -- no cached dataset in the image build
        pytest.skip(
            f"{grader.DATASET}@{grader.DATASET_REVISION[:12]} not readable here: {type(e).__name__}"
        )


def test_real_env_passes_canonical_solutions_and_fails_wrong_ones(tmp_path):
    """The real env on three tasks: each canonical solution passes, a wrong one fails
    (needs /opt/bigcodebench and the dataset in the HF cache: skipped otherwise)."""
    problems = {
        json.loads(line)["task_id"]: json.loads(line)
        for line in _real_problems(tmp_path).open()
    }
    ids = ["BigCodeBench/0", "BigCodeBench/1", "BigCodeBench/2"]
    rows = [
        {
            "task_id": i,
            "solution": problems[i]["code_prompt"] + problems[i]["canonical_solution"],
        }
        for i in ids
    ]
    rows.append(
        {
            "task_id": "BigCodeBench/0",
            "solution": problems["BigCodeBench/0"]["code_prompt"] + "    return None\n",
        }
    )
    samples = tmp_path / "output-rs0.jsonl"
    samples.write_text("".join(json.dumps(r) + "\n" for r in rows))
    grader.evaluate(
        "instruct",
        "full",
        samples=str(samples),
        execution="local",
        pass_k="1",
        calibrated=True,
    )
    results = json.loads((tmp_path / "output-rs0_eval_results.json").read_text())[
        "eval"
    ]
    assert [r["status"] for r in results["BigCodeBench/0"]] == ["pass", "fail"]
    assert (
        results["BigCodeBench/1"][0]["status"] == "pass"
        and results["BigCodeBench/2"][0]["status"] == "pass"
    )
    passk = json.loads((tmp_path / "output-rs0_pass_at_k.json").read_text())
    assert passk["gt_pass_rate"] == 1.0 and passk["failed_tasks"] == []
