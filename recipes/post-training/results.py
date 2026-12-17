# SPDX-License-Identifier: Apache-2.0

"""Check and tabulate the eval results of one post-training run.

Usage:

    results.py MANIFEST OUTDIR

MANIFEST has one line per eval target, seven whitespace-separated fields:

    TARGET EVAL FAMILY BENCHMARK MODEL EXPECTED PATH

TARGET is the eval's target name, EVAL its catalog entry, MODEL the model it
scored (a rung such as step_500, or the model's own name), EXPECTED the directory the eval was told to
write under, and PATH the artifact the target registered: the results.json for a
granite-evals family, the output directory for unitxt.

A run is green only when every eval wrote a real result, so each line is checked:

* PATH lies under EXPECTED. A target can report SUCCESS while registering another
  eval's file; the location catches that.
* granite-evals: PATH is a results.json, it names BENCHMARK, its n is a positive
  integer and its value is a number.
* unitxt: PATH is a directory holding at least one non-empty .json file.

Writes OUTDIR/summary.csv (one row per eval, long form) and OUTDIR/summary.md (one
row per eval, one column per model, so rungs compare side by side, then every
failure). Exits 1 if any line failed, after writing both.

Standard library only, so a bare python image runs it.
"""

import csv
import json
import math
import os
import sys

FIELDS = [
    "target",
    "family",
    "benchmark",
    "model",
    "eval",
    "metric",
    "value",
    "n",
    "status",
    "path",
]


def _under(path, root):
    """PATH is ROOT itself (a unitxt output dir) or lies below it.

    Both sides are resolved, so a registered symlink under ROOT that points
    elsewhere is not under it."""
    path = os.path.realpath(path)
    root = os.path.realpath(root)
    return path == root or path.startswith(root + os.sep)


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def check_granite(row):
    """Fill metric, value, n and status from a granite-evals results.json."""
    path = row["path"]
    if os.path.basename(path) != "results.json" or not os.path.isfile(path):
        return "no results.json at the registered path"
    try:
        with open(path, encoding="utf-8") as f:
            record = json.load(f)
    except (OSError, ValueError) as exc:
        return f"unreadable results.json ({exc.__class__.__name__})"
    if not isinstance(record, dict):
        return "results.json is not an object"
    row["metric"] = str(record.get("metric") or "")
    n = record.get("n")
    value = record.get("value")
    row["n"] = "" if n is None else str(n)
    row["value"] = "" if value is None else str(value)
    if record.get("benchmark") != row["benchmark"]:
        return (
            f"results.json is for {record.get('benchmark')!r}, not {row['benchmark']!r}"
        )
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0:
        return "n is not a positive integer"
    if not _is_number(value):
        return "value is not a number"
    return ""


def check_unitxt(row):
    """A unitxt output dir counts when it holds a non-empty .json file."""
    path = row["path"]
    if not os.path.isdir(path):
        return "no output directory at the registered path"
    for base, _dirs, files in os.walk(path):
        for name in files:
            if name.endswith(".json") and os.path.getsize(os.path.join(base, name)) > 0:
                return ""
    return "no .json result in the output directory"


def read_manifest(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            parts = line.split()
            if not parts:
                continue
            if len(parts) != 7:
                raise SystemExit(
                    f"results.py: {path}:{number}: expected 7 fields, got {len(parts)}"
                )
            target, eval_name, family, benchmark, model, expected, result = parts
            rows.append(
                {
                    "target": target,
                    "family": family,
                    "benchmark": benchmark,
                    "model": model,
                    "eval": eval_name,
                    "expected": expected,
                    "metric": "",
                    "value": "",
                    "n": "",
                    "status": "",
                    "path": result,
                }
            )
    return rows


def check(rows):
    for row in rows:
        if not _under(row["path"], row["expected"]):
            problem = f"registered path is not under {row['expected']}"
        elif row["family"] == "unitxt":
            problem = check_unitxt(row)
        else:
            problem = check_granite(row)
        row["status"] = problem or "ok"
    return [row for row in rows if row["status"] != "ok"]


def write_csv(rows, path):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _cell(row):
    if row["status"] != "ok":
        return "FAILED"
    if row["family"] == "unitxt":
        return "ok"
    value = float(row["value"])
    return f"{value:.4f} (n={row['n']})"


def write_md(rows, failed, path):
    models = []
    evals = []
    for row in rows:
        if row["model"] not in models:
            models.append(row["model"])
        if row["eval"] not in evals:
            evals.append(row["eval"])
    cells = {(row["eval"], row["model"]): row for row in rows}
    metric = {}
    for row in rows:
        # The first non-empty one: a row whose results.json was unreadable has none.
        if row["metric"] and not metric.get(row["eval"]):
            metric[row["eval"]] = row["metric"]
    lines = ["# Eval results", ""]
    lines.append(
        f"{len(rows) - len(failed)} of {len(rows)} evals passed the results check."
    )
    lines.append("")
    lines.append("| eval | metric | " + " | ".join(models) + " |")
    lines.append("|---|---|" + "---|" * len(models))
    for name in evals:
        row_cells = []
        for model in models:
            row = cells.get((name, model))
            row_cells.append(_cell(row) if row else "")
        lines.append(
            f"| {name} | {metric.get(name) or ''} | " + " | ".join(row_cells) + " |"
        )
    if failed:
        lines += ["", "## Failed", ""]
        for row in failed:
            lines.append(f"- {row['target']}: {row['status']} ({row['path']})")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv):
    if len(argv) != 3:
        raise SystemExit("usage: results.py MANIFEST OUTDIR")
    rows = read_manifest(argv[1])
    if not rows:
        raise SystemExit("results.py: the manifest lists no evals")
    failed = check(rows)
    os.makedirs(argv[2], exist_ok=True)
    write_csv(rows, os.path.join(argv[2], "summary.csv"))
    write_md(rows, failed, os.path.join(argv[2], "summary.md"))
    with open(os.path.join(argv[2], "summary.md"), encoding="utf-8") as f:
        sys.stdout.write(f.read())
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
