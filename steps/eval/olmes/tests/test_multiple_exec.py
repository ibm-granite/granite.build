"""The in-job MultiPL-E executor (harness/multiple_exec.py).

The programs below are shaped exactly like MultiPL-E HumanEval rows
(nuprl/MultiPL-E humaneval-<lang>, HumanEval_23_strlen): prompt + model
continuation + the row's tests. A language whose toolchain is not on PATH is
skipped here; the image has them all, and code_eval_granite refuses to run
without them rather than score 0.
"""

import importlib.util
import sys
import time
from pathlib import Path

import pytest

HARNESS = Path(__file__).resolve().parents[1] / "harness" / "multiple_exec.py"


if not HARNESS.exists():
    pytest.skip("harness/ is not beside the tests", allow_module_level=True)
if sys.platform != "linux":
    # The executor runs in the Linux image: util-linux prlimit, sched_getaffinity.
    pytest.skip("the MultiPL-E executor is Linux-only", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("multiple_exec", HARNESS)
mx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mx)

STRLEN = {
    "sh": (
        "#!/bin/bash\n# Return length of given string\n# $1 is a string\nstrlen() {\n",
        '    echo "${#1}"\n',
        '}\n\ncandidate() {\n    strlen "$@"\n}\n\nset -e\nrun_test() {\n'
        '    [[ $(candidate "") = "0" ]]\n    [[ $(candidate "x") = "1" ]]\n'
        '    [[ $(candidate "asdasnakj") = "9" ]]\n}\n\nrun_test',
    ),
    "cpp": (
        "#include<assert.h>\n#include<bits/stdc++.h>\nlong string_length(std::string string) {\n",
        "    return string.size();\n",
        "}\nint main() {\n    auto candidate = string_length;\n"
        '    assert(candidate(("")) == (0));\n    assert(candidate(("x")) == (1));\n'
        '    assert(candidate(("asdasnakj")) == (9));\n}\n',
    ),
    "java": (
        "import java.util.*;\nimport org.javatuples.*;\nclass Problem {\n"
        "    public static long strlen(String string) {\n",
        "        Pair<Integer, Integer> unused = Pair.with(1, 2);\n        return string.length();\n",
        "    }\n    public static void main(String[] args) {\n"
        '    assert(strlen(("")) == (0l));\n    assert(strlen(("x")) == (1l));\n'
        '    assert(strlen(("asdasnakj")) == (9l));\n    }\n\n}\n',
    ),
    "js": (
        "//Return length of given string\nfunction strlen(string){\n",
        "  return string.length;\n",
        "}\n\nconst assert = require('node:assert');\n\n\nfunction test() {\n"
        '  let candidate = strlen;\n  assert.deepEqual(candidate(""),0);\n'
        '  assert.deepEqual(candidate("x"),1);\n  assert.deepEqual(candidate("asdasnakj"),9);\n}\n\ntest();',
    ),
    "rs": (
        "/// Return length of given string\nfn strlen(string: String) -> isize {\n",
        "    string.len() as isize\n",
        "}\n\nfn main() {\n    let candidate = strlen;\n"
        '    assert_eq!(candidate(String::from("")), 0);\n'
        '    assert_eq!(candidate(String::from("x")), 1);\n'
        '    assert_eq!(candidate(String::from("asdasnakj")), 9);\n}\n',
    ),
}
WRONG = {
    "sh": '    echo "7"\n',
    "cpp": "    return 7;\n",
    "java": "        return 7;\n",
    "js": "  return 7;\n",
    "rs": "    7\n",
}
NO_BUILD = {
    "sh": "    echo (\n",
    "cpp": "    return undefined_name;\n",
    "java": "        return undefinedName;\n",
    "js": "  return (;\n",
    "rs": "    undefined_name\n",
}
HANG = {
    "sh": "    while :; do :; done\n",
    "cpp": "    for(;;){}\n",
    "java": "        while (true) {}\n",
    "js": "  for(;;){}\n",
    "rs": "    loop {}\n",
}


def _need(lang):
    missing = mx.missing_toolchains([lang])
    if missing:
        pytest.skip(f"{lang}: no {', '.join(missing)} here")


def _item(lang, body, res_id=0):
    prompt, _, tests = STRLEN[lang]
    return {
        "res_id": res_id,
        "language": lang,
        "completion": prompt + body,
        "test": tests,
    }


@pytest.mark.parametrize("lang", sorted(STRLEN))
def test_correct_wrong_unbuildable_and_hanging_programs(lang):
    _need(lang)
    body = STRLEN[lang][1]
    out = mx.code_eval_granite(
        [
            _item(lang, body, 0),
            _item(lang, WRONG[lang], 1),
            _item(lang, NO_BUILD[lang], 2),
            _item(lang, HANG[lang], 3),
        ],
        timeout_sec=3,
        n_exe_workers=4,
    )
    by_id = {o["res_id"]: o for o in out}
    assert (by_id[0]["passed"], by_id[0]["exec_result"]) == (1, "OK")
    assert (by_id[1]["passed"], by_id[1]["exec_result"]) == (0, "Exception")
    # Interpreted languages have no build step: a syntax error is a failed run.
    expected = "Exception" if lang in ("sh", "js") else "SyntaxError"
    assert (by_id[2]["passed"], by_id[2]["exec_result"]) == (0, expected)
    assert (by_id[3]["passed"], by_id[3]["exec_result"]) == (0, "Timeout")
    assert (
        by_id[0]["tested_completion"]
        == _item(lang, body)["completion"] + "\n" + STRLEN[lang][2]
    )


def test_timeout_kills_the_process_group():
    _need("sh")
    t0 = time.monotonic()
    r = mx.run_program("sh", "sleep 30 & sleep 30 & wait\n", timeout_s=1)
    assert r["status"] == "Timeout"
    assert time.monotonic() - t0 < 10


def test_limits_hold_from_exec_without_preexec_fn(monkeypatch):
    _need("sh")
    real = mx.subprocess.Popen
    seen = []

    def popen(*args, **kwargs):
        seen.append({**kwargs, "argv": list(args[0])})
        return real(*args, **kwargs)

    monkeypatch.setattr(mx.subprocess, "Popen", popen)
    # Read at once: prlimit sets them before the program's first instruction.
    r = mx.run_program(
        "sh", 'echo "$(ulimit -t) $(ulimit -c) $(ulimit -v)"\n', timeout_s=3
    )
    assert r["status"] == "OK", r
    assert r["output"].split() == ["4", "0", str(mx.MAX_MEMORY_BYTES // 1024)]
    assert seen and all("preexec_fn" not in kw for kw in seen)
    assert all(s["argv"][0] == mx.PRLIMIT and "--" in s["argv"] for s in seen)


def test_a_missing_prlimit_refuses(monkeypatch):
    real = mx.shutil.which
    monkeypatch.setattr(mx.shutil, "which", lambda t: None if t == "prlimit" else real(t))
    # The probes themselves run under prlimit, so it is reported, not raised.
    assert mx.missing_toolchains(["sh", "java", "rs"]) == ["prlimit"]


def test_a_timeout_does_not_wait_on_a_grandchild_outside_the_group(monkeypatch):
    _need("sh")
    if mx.shutil.which("setsid") is None:
        pytest.skip("no setsid here")
    monkeypatch.setattr(mx, "DRAIN_TIMEOUT_S", 1)
    t0 = time.monotonic()
    # The setsid'd sleep leaves the process group and keeps the stdout pipe.
    r = mx.run_program("sh", "setsid sleep 30 &\nsleep 30\n", timeout_s=1)
    assert r["status"] == "Timeout"
    assert time.monotonic() - t0 < 10


def test_workers_follow_the_cpus_the_job_may_use(monkeypatch):
    _need("sh")
    monkeypatch.setattr(mx.os, "sched_getaffinity", lambda _: {0, 1})
    monkeypatch.setattr(mx.os, "cpu_count", lambda: 256)
    seen = {}
    real = mx.ThreadPoolExecutor

    def pool(max_workers):
        seen["workers"] = max_workers
        return real(max_workers=max_workers)

    monkeypatch.setattr(mx, "ThreadPoolExecutor", pool)
    mx.code_eval_granite([_item("sh", STRLEN["sh"][1])], n_exe_workers=20)
    assert seen["workers"] == 2


def test_missing_toolchain_refuses_instead_of_scoring_zero(monkeypatch):
    real = mx.shutil.which
    monkeypatch.setattr(mx.shutil, "which", lambda t: real(t) if t == "prlimit" else None)
    with pytest.raises(RuntimeError, match="missing .*node"):
        mx.code_eval_granite([_item("js", STRLEN["js"][1])])


def test_unsupported_language_is_an_executor_error_not_a_crash():
    out = mx.code_eval_granite(
        [{"res_id": "a", "language": "cobol", "completion": "", "test": ""}]
    )
    assert out == [
        {
            "res_id": "a",
            "tested_completion": "\n",
            "passed": 0,
            "exec_result": "ExecutorError",
        }
    ]


def test_empty_batch():
    assert mx.code_eval_granite([]) == []
