# SPDX-License-Identifier: Apache-2.0

"""Run MultiPL-E programs in the job, without Docker or AWS Lambda.

Upstream OLMES grades MultiPL-E either on Ai2's Lambda or in an
olmes-docker container it starts itself; neither works in a Pyxis/enroot
job. extras.sh copies this module into the OLMES tree as
``oe_eval/metrics/code_evals/code_execution_granite.py`` and patch 0003
routes ``code_eval_multiple`` to :func:`code_eval_granite`.

Written for granite.build (Apache-2.0); no MultiPL-E evaluation code is
copied. The contract matches OLMES's remote executors: each input is
``{res_id, language, completion, test}``, the program is
``completion + "\\n" + test``, and a program passes when it builds and then
exits 0. ``exec_result`` is one of ``OK``, ``SyntaxError`` (the build
failed), ``Exception`` (non-zero exit), ``Timeout`` or ``ExecutorError``.

The model's code runs as the job user, confined only by a throwaway
working directory, a new session (so a timeout kills the whole process
group), a minimal environment, CPU-time/file-size/core rlimits and a memory
cap (``RLIMIT_AS`` for the native and shell programs, the heap flags for the
JVM and node, which reserve more address space than they use). That is the
same trust level the other OLMES ``code_eval_local`` tasks (HumanEval,
MBPP) already run at. The limits are set by util-linux ``prlimit``, which
wraps each argv (``prlimit --cpu=... -- <argv>``): it sets them and then
execs the program, so they hold from its first instruction. Not a
``preexec_fn``: the programs start from a thread pool, and Python documents
``preexec_fn`` as able to deadlock a child forked from a threaded parent.
There is no process-count cap: ``RLIMIT_NPROC``
counts every process of the job user, vLLM's threads included, so any value
that is safe for the job is no bound on a program.
"""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

JAVATUPLES_JAR = os.environ.get(
    "OLMES_JAVATUPLES_JAR", "/opt/olmes/lib/javatuples-1.2.jar"
)
BUILD_TIMEOUT_S = 60
MAX_FILE_BYTES = 64 * 1024 * 1024
# A run's memory: RLIMIT_AS for these languages' programs, heap flags below for
# java and node (RLIMIT_AS would stop the JVM and V8 at start-up).
MAX_MEMORY_BYTES = 2 * 1024 * 1024 * 1024
ADDRESS_SPACE_LIMITED = ("sh", "cpp", "rs")
# How long to wait for the output after a timeout kill: a grandchild that left
# the process group (setsid, a daemonizing child) can hold the pipe open.
DRAIN_TIMEOUT_S = 5
# util-linux prlimit, which applies the rlimits and execs the program.
PRLIMIT = "prlimit"
OUTPUT_TAIL = 2000
TOOLCHAIN_ENV = ("JAVA_HOME", "RUSTUP_HOME", "RUSTUP_TOOLCHAIN")

# language -> (source file name, build argv or None, run argv); "{src}" and
# "{bin}" are substituted with paths inside the per-program directory.
LANGUAGES: Dict[str, Tuple[str, Optional[List[str]], List[str]]] = {
    "sh": ("main.sh", None, ["bash", "{src}"]),
    "js": ("main.js", None, ["node", "--max-old-space-size=2048", "{src}"]),
    "cpp": (
        "main.cpp",
        ["g++", "-std=c++17", "-O0", "-o", "{bin}", "{src}"],
        ["{bin}"],
    ),
    "rs": (
        "main.rs",
        ["rustc", "--edition", "2021", "-C", "opt-level=0", "-o", "{bin}", "{src}"],
        ["{bin}"],
    ),
    # MultiPL-E's Java prompts declare `class Problem` and import
    # org.javatuples; the tests are bare `assert`s, so -ea is required.
    "java": (
        "Problem.java",
        ["javac", "-nowarn", "-cp", JAVATUPLES_JAR, "-d", "{dir}", "{src}"],
        [
            "java",
            "-ea",
            "-Xss16m",
            "-Xmx2g",
            "-cp",
            "{dir}:" + JAVATUPLES_JAR,
            "Problem",
        ],
    ),
}


def _limited(argv: Sequence[str], cpu_s: int, memory_bytes: Optional[int]) -> List[str]:
    """argv run under its rlimits: util-linux prlimit sets them, then execs argv."""
    limits = [
        f"--cpu={cpu_s}:{cpu_s + 1}",
        f"--fsize={MAX_FILE_BYTES}",
        "--core=0",
    ]
    if memory_bytes is not None:
        limits.append(f"--as={memory_bytes}")
    return [PRLIMIT, *limits, "--", *argv]


def _run(
    argv: Sequence[str],
    cwd: str,
    timeout_s: float,
    memory_bytes: Optional[int] = None,
) -> Tuple[str, int, str]:
    """Run argv; return (outcome, exit code, output tail).

    outcome is "ok", "fail" or "timeout".
    """
    env = {
        "PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin"),
        "HOME": cwd,
        "TMPDIR": cwd,
        "LANG": "C.UTF-8",
    }
    # Toolchain locations only (a rustup shim needs RUSTUP_HOME once HOME moves).
    env.update({k: os.environ[k] for k in TOOLCHAIN_ENV if k in os.environ})
    proc = subprocess.Popen(
        _limited(argv, int(timeout_s) + 1, memory_bytes),
        cwd=cwd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            out, _ = proc.communicate(timeout=DRAIN_TIMEOUT_S)
        except subprocess.TimeoutExpired as e:
            # Something outside the group still holds the pipe: give up on it.
            out = e.output or b""
            proc.stdout.close()
            proc.wait()
        return "timeout", -9, out[-OUTPUT_TAIL:].decode("utf-8", "replace")
    tail = out[-OUTPUT_TAIL:].decode("utf-8", "replace")
    # A CPU-rlimit kill (SIGXCPU) is a timeout too.
    if proc.returncode == -signal.SIGXCPU:
        return "timeout", proc.returncode, tail
    return ("ok" if proc.returncode == 0 else "fail"), proc.returncode, tail


def run_program(language: str, program: str, timeout_s: float = 10) -> Dict:
    """Build (if needed) and run one program; return its status."""
    if language not in LANGUAGES:
        return {
            "status": "ExecutorError",
            "exit_code": None,
            "output": f"unsupported language {language!r}",
        }
    src_name, build, run = LANGUAGES[language]
    with tempfile.TemporaryDirectory(prefix=f"multiple-{language}-") as d:
        sub = {
            "{dir}": d,
            "{src}": os.path.join(d, src_name),
            "{bin}": os.path.join(d, "main.bin"),
        }

        def fill(argv):
            out = []
            for a in argv:
                for k, v in sub.items():
                    a = a.replace(k, v)
                out.append(a)
            return out

        with open(sub["{src}"], "w", encoding="utf-8") as f:
            f.write(program)
        if build is not None:
            outcome, code, tail = _run(fill(build), d, max(BUILD_TIMEOUT_S, timeout_s))
            if outcome != "ok":
                return {"status": "SyntaxError", "exit_code": code, "output": tail}
        memory = MAX_MEMORY_BYTES if language in ADDRESS_SPACE_LIMITED else None
        outcome, code, tail = _run(fill(run), d, timeout_s, memory)
        status = {"ok": "OK", "fail": "Exception", "timeout": "Timeout"}[outcome]
        return {"status": status, "exit_code": code, "output": tail}


def _one(item: Dict, timeout_s: float) -> Dict:
    program = item["completion"] + "\n" + item["test"]
    try:
        result = run_program(item["language"], program, timeout_s)
    except Exception as e:  # noqa: BLE001 - one bad sample must not end the run
        logger.warning("executor error for res_id %s: %s", item.get("res_id"), e)
        result = {"status": "ExecutorError", "exit_code": None, "output": str(e)}
    return {
        "res_id": item["res_id"],
        "tested_completion": program,
        "passed": 1 if result["status"] == "OK" else 0,
        "exec_result": result["status"],
    }


def _tool_works(tool: str) -> bool:
    """On PATH and answers --version (``-version`` for the JDK tools) in the
    environment the programs run in -- a rustup shim without a toolchain, say,
    is on PATH but cannot build anything."""
    if shutil.which(tool) is None:
        return False
    flag = "-version" if tool in ("java", "javac") else "--version"
    with tempfile.TemporaryDirectory(prefix="multiple-probe-") as d:
        return _run([tool, flag], d, 60)[0] == "ok"


def missing_toolchains(languages: Sequence[str]) -> List[str]:
    """Tools the given languages need that do not work here (or the jar)."""
    if shutil.which(PRLIMIT) is None:
        # Every probe below runs under prlimit, so none can answer without it.
        return [PRLIMIT]
    missing = []
    for lang in languages:
        _, build, run = LANGUAGES[lang]
        for argv in (build or [], run):
            if argv and not argv[0].startswith("{") and not _tool_works(argv[0]):
                missing.append(argv[0])
        if lang == "java" and not os.path.isfile(JAVATUPLES_JAR):
            missing.append(JAVATUPLES_JAR)
    return sorted(set(missing))


def code_eval_granite(
    batched_code_test: List[Dict],
    timeout_sec: float = 10,
    n_exe_workers: Optional[int] = 1,
) -> List[Dict]:
    """Drop-in for OLMES's code_eval_docker / code_eval_lambda."""
    if not batched_code_test:
        return []
    languages = sorted({item["language"] for item in batched_code_test})
    missing = missing_toolchains([lang for lang in languages if lang in LANGUAGES])
    if missing:
        # Every sample would fail; say so instead of reporting pass@1 = 0.
        raise RuntimeError(f"MultiPL-E executor: missing {', '.join(missing)}")
    # The CPUs this job may use (SLURM's cpuset), not the node's.
    cpus = (
        len(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else os.cpu_count()
    )
    workers = max(1, min(n_exe_workers or 1, cpus or 1))
    logger.info(
        "Running %d MultiPL-E programs (%s) with %d workers",
        len(batched_code_test),
        ",".join(languages),
        workers,
    )
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(lambda it: _one(it, timeout_sec), batched_code_test))
