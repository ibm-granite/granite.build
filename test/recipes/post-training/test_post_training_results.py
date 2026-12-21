# SPDX-License-Identifier: Apache-2.0

"""recipes/post-training/results.py: the check that makes a run green.

An eval target can report SUCCESS with nothing on disk, or with another eval's
file registered as its own. results.py reads every registered result and fails
the run unless each is real.
"""

import csv
import json
import types

import pytest
from libgbtest.site_template import REPO_ROOT

# Executed from its text, not imported, so no __pycache__ lands in the recipe dir.
_PATH = REPO_ROOT / "recipes" / "post-training" / "results.py"
results = types.ModuleType("pt_results")
exec(compile(_PATH.read_text(encoding="utf-8"), str(_PATH), "exec"), results.__dict__)


def _result(tmp_path, rel, **record):
    path = tmp_path / rel / "results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"benchmark": "lm-eval", "metric": "acc", "value": 0.5, "n": 2, **record}
        )
    )
    return path


def _run(tmp_path, lines):
    manifest = tmp_path / "manifest.txt"
    manifest.write_text("\n".join(" ".join(map(str, line)) for line in lines) + "\n")
    out = tmp_path / "out"
    rc = results.main(["results.py", str(manifest), str(out)])
    with open(out / "summary.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return rc, rows, (out / "summary.md").read_text()


def _line(
    tmp_path,
    path,
    target="lmeval-gsm8k",
    model="model",
    benchmark="lm-eval",
    family="lmeval",
):
    return [
        target,
        "lmeval-gsm8k",
        family,
        benchmark,
        model,
        tmp_path / "lmeval" / "gsm8k",
        path,
    ]


def test_a_real_result_is_green(tmp_path):
    path = _result(tmp_path, "lmeval/gsm8k/lm-eval_gsm8k")
    rc, rows, md = _run(tmp_path, [_line(tmp_path, path)])
    assert rc == 0
    assert (
        rows[0]["status"] == "ok" and rows[0]["value"] == "0.5" and rows[0]["n"] == "2"
    )
    assert "1 of 1 evals passed" in md


@pytest.mark.parametrize(
    "record, why",
    [
        ({"n": 0}, "n is not a positive integer"),
        ({"n": None}, "n is not a positive integer"),
        ({"value": None}, "value is not a number"),
        ({"value": float("nan")}, "value is not a number"),
        ({"benchmark": "olmes"}, "is for 'olmes'"),
    ],
)
def test_an_empty_or_foreign_result_fails(tmp_path, record, why):
    path = _result(tmp_path, "lmeval/gsm8k/x", **record)
    rc, rows, md = _run(tmp_path, [_line(tmp_path, path)])
    assert rc == 1
    assert why in rows[0]["status"]
    assert "## Failed" in md


def test_a_missing_file_fails(tmp_path):
    rc, rows, _ = _run(
        tmp_path,
        [_line(tmp_path, tmp_path / "lmeval" / "gsm8k" / "x" / "results.json")],
    )
    assert rc == 1 and "no results.json" in rows[0]["status"]


def test_another_evals_file_fails(tmp_path):
    """The registered path must lie under the eval's own directory."""
    path = _result(tmp_path, "lmeval/mmlu/x")
    rc, rows, _ = _run(tmp_path, [_line(tmp_path, path)])
    assert rc == 1 and "not under" in rows[0]["status"]


def test_unitxt_needs_a_json_in_its_output_dir(tmp_path):
    d = tmp_path / "unitxt" / "attaq"
    d.mkdir(parents=True)
    line = ["unitxt-attaq", "unitxt-attaq", "unitxt", "unitxt", "model", d, d]
    rc, rows, _ = _run(tmp_path, [line])
    assert rc == 1 and "no .json" in rows[0]["status"]
    (d / "sub").mkdir()
    (d / "sub" / "x.json").write_text("{}")
    rc, rows, _ = _run(tmp_path, [line])
    assert rc == 0, rows


def test_rungs_compare_side_by_side(tmp_path):
    lines = []
    for rung, value in (("step_2", 0.25), ("step_4", 0.75)):
        path = _result(tmp_path, f"{rung}/lmeval/gsm8k/x", value=value)
        lines.append(
            [
                f"lmeval-gsm8k-{rung.replace('_', '')}",
                "lmeval-gsm8k",
                "lmeval",
                "lm-eval",
                rung,
                tmp_path / rung / "lmeval" / "gsm8k",
                path,
            ]
        )
    rc, _, md = _run(tmp_path, lines)
    assert rc == 0
    assert "| eval | metric | step_2 | step_4 |" in md
    assert "| lmeval-gsm8k | acc | 0.2500 (n=2) | 0.7500 (n=2) |" in md


def test_a_short_manifest_line_is_refused(tmp_path):
    manifest = tmp_path / "m.txt"
    manifest.write_text("a b c\n")
    with pytest.raises(SystemExit, match="expected 7 fields"):
        results.main(["results.py", str(manifest), str(tmp_path / "out")])


def test_a_symlink_under_expected_pointing_elsewhere_is_refused(tmp_path):
    # Another eval's file, linked in under this eval's dir.
    other = _result(tmp_path, "lmeval/other/x")
    link = tmp_path / "lmeval" / "gsm8k" / "results.json"
    link.parent.mkdir(parents=True)
    link.symlink_to(other)
    rc, rows, _ = _run(tmp_path, [_line(tmp_path, link)])
    assert rc == 1 and "not under" in rows[0]["status"]


def test_the_metric_column_takes_the_first_non_empty_metric(tmp_path):
    lines = []
    for rung in ("step_2", "step_4"):
        lines.append(
            [
                f"lmeval-gsm8k-{rung.replace('_', '')}",
                "lmeval-gsm8k",
                "lmeval",
                "lm-eval",
                rung,
                tmp_path / rung / "lmeval" / "gsm8k",
                tmp_path / rung / "lmeval" / "gsm8k" / "x" / "results.json",
            ]
        )
    # step_2's results.json is missing; step_4's names the metric.
    _result(tmp_path, "step_4/lmeval/gsm8k/x")
    rc, _, md = _run(tmp_path, lines)
    assert rc == 1
    assert "| lmeval-gsm8k | acc | FAILED | 0.5000 (n=2) |" in md
