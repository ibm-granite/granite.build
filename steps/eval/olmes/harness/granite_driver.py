# SPDX-License-Identifier: Apache-2.0

"""granite.build's entry into OLMES, run by the side venv's interpreter.

granite_evals.benchmarks.olmes runs ``<venv>/bin/python -I granite_driver.py
<command> <request.json>`` from the job venv, which has no OLMES installed.
Two commands:

``resolve``
    Expand each requested spec to OLMES's leaf task configs, the way OLMES's
    own launcher (oe_eval/launch.py, ``launch_eval``) does: a suite expands
    recursively to its tasks; a name in TASK_CONFIGS takes that config with
    ``metadata.alias`` set to the name (run_eval's suite aggregates match on
    it); anything else is parsed as a spec and merged over the TASK_CONFIGS
    entry of its task_name. Each leaf is then built as a Task (no data is
    read) to report the merged settings the bridge needs: use_chat_format,
    primary_metric, the dataset and its revision. Writes them as JSON to the
    request's ``output`` path (not stdout: OLMES and its imports print).

``run``
    Call OLMES's run_eval in-process with the resolved configs (passed as
    JSON task specs, so nothing is re-resolved) and the litellm model.

Written for granite.build (Apache-2.0); copied next to the pinned OLMES tree
by extras.sh, never imported by the job venv.
"""

from __future__ import annotations

import copy
import json
import sys


def resolve(specs: list[str]) -> list[dict]:
    from oe_eval.configs.tasks import TASK_CONFIGS
    from oe_eval.launch import resolve_task_suite
    from oe_eval.run_eval import load_task
    from oe_eval.utils import parse_args_string, update_nested_dict

    leaves = []
    for spec in specs:
        parents: dict = {}
        for leaf in resolve_task_suite(spec, parents):
            if leaf in TASK_CONFIGS:
                config = copy.deepcopy(TASK_CONFIGS[leaf])
                config.setdefault("metadata", {})["alias"] = leaf
            elif leaf in parents:
                config = {"task_name": leaf}
            else:
                config = parse_args_string(leaf, "task_name")
                if config["task_name"] in TASK_CONFIGS:
                    override = dict(config)
                    del override["task_name"]
                    config = update_nested_dict(
                        copy.deepcopy(TASK_CONFIGS[config["task_name"]]), override
                    )
            # An unknown task_name raises here ("not found in the task registry").
            task = load_task(config)
            merged = task.task_config
            leaves.append(
                {
                    "spec": spec,
                    "leaf": leaf,
                    "config": config,
                    "task_name": task.task_name,
                    "use_chat_format": bool(merged.get("use_chat_format")),
                    "primary_metric": merged.get("primary_metric"),
                    "dataset_path": merged.get("dataset_path"),
                    "dataset_name": merged.get("dataset_name"),
                    "revision": merged.get("revision"),
                }
            )
    return leaves


def run(req: dict) -> None:
    from oe_eval.run_eval import _parser, run_eval

    argv = [
        "--model",
        req["model"],
        "--model-type",
        "litellm",
        "--model-args",
        json.dumps(req["model_args"]),
        "--batch-size",
        str(req["batch_size"]),
        "--output-dir",
        req["output_dir"],
        "--task",
        *[json.dumps(c) for c in req["task_configs"]],
    ]
    if req.get("limit") is not None:
        argv += ["--limit", str(req["limit"])]
    run_eval(vars(_parser.parse_args(argv)))


def main() -> None:
    command, path = sys.argv[1], sys.argv[2]
    with open(path, encoding="utf-8") as f:
        req = json.load(f)
    if command == "resolve":
        leaves = resolve(req["specs"])
        with open(req["output"], "w", encoding="utf-8") as f:
            json.dump(leaves, f)
    elif command == "run":
        run(req)
    else:
        raise SystemExit(f"unknown command {command!r}")


if __name__ == "__main__":
    main()
