# SPDX-License-Identifier: Apache-2.0

"""Run bigcodebench's ``evaluate`` in ``/opt/bigcodebench`` (bigcodebench_grader.py).

Executed by that env's Python (``python -I bigcodebench_runner.py <request.json>``),
never imported by the job venv for anything but its tests: standard library only at
module level.

``bigcodebench.evaluate`` imports, at module level, its generation stack
(``bigcodebench.generate``: the model providers), its remote evaluators
(``gradio_client``, ``e2b``) and ``datasets`` (``bigcodebench.data``, for the
download ``BIGCODEBENCH_OVERRIDE_PATH`` skips). Local grading calls none of them,
so they are stubs that refuse when called, and the env does not carry them.
"""

from __future__ import annotations

import json
import sys
import types

STUBBED = ("gradio_client", "e2b", "datasets", "bigcodebench.generate")


def _refuse(*_args, **_kwargs):
    raise RuntimeError(
        "disabled in granite.build's BigCodeBench env (local grading only)"
    )


def install_stubs() -> None:
    attrs = {
        "gradio_client": {"Client": _refuse, "handle_file": _refuse},
        "e2b": {"Sandbox": _refuse},
        "datasets": {"load_dataset": _refuse},
        "bigcodebench.generate": {"run_codegen": _refuse},
    }
    for name in STUBBED:
        module = types.ModuleType(name)
        module.__dict__.update(attrs[name])
        sys.modules[name] = module


def main(argv: list[str]) -> int:
    with open(argv[1]) as f:
        request = json.load(f)
    install_stubs()
    import bigcodebench
    from bigcodebench.evaluate import evaluate

    got = getattr(bigcodebench, "__version__", None)
    if got != request["version"]:
        print(
            f"bigcodebench {got} in this env, the grader expects {request['version']}",
            file=sys.stderr,
        )
        return 2
    evaluate(**request["kwargs"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
