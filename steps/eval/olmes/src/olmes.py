"""OLMES (generic: any task or suite in the pinned harness).

The harness is upstream OLMES (allenai/olmes, Apache-2.0) at
:data:`OLMES_COMMIT`, baked by ``olmes/extras.sh`` into its own side venv
(``/opt/olmes/<commit>/.venv``: tarball sha256 + tree digest verified,
granite.build's patches applied, ``.granite-commit`` marker). The job venv
never imports it: this module runs ``granite_driver.py`` (olmes/harness/)
with the side venv's interpreter, once to resolve the requested spec and
once to run it.

Model access: OLMES's ``litellm`` model type pointed at the in-job vLLM
(``api_base_url`` = the served ``/v1`` endpoint, ``OPENAI_API_KEY=EMPTY``).
``api`` picks the route: ``chat`` sends ``openai/<served>`` (chat
completions, the served model's chat template), ``completions`` sends
``text-completion-openai/<served>`` (the raw prompt to ``/v1/completions``,
for base-model tasks such as gsm_symbolic and MultiPL-E), and ``auto`` (the
default) takes the tasks' own ``use_chat_format`` -- all leaves of a run
must agree, since OLMES runs them on one model.

Options (``--option k=v``):

``task`` (required)
    One OLMES spec: a task-suite name (expanded as OLMES's launcher does),
    a TASK_CONFIGS name such as ``gsm_symbolic::olmo3``, or a raw spec.
``api``
    ``auto`` | ``chat`` | ``completions`` (see above).
``max_length``
    The context length OLMES assumes (default 8192).
``max_failed_frac``
    Fraction of model outputs allowed to carry an API error (default 0).
    OLMES itself scores such an output as a wrong answer; here it is a
    failed request (``failure_policy``), not a model loss.

``--limit N`` caps every leaf task at N docs (written into each leaf's
config: OLMES's own ``--limit`` does not override a spec's limit). Sampling
repeats come from the task spec (MultiPL-E: 20), so ``--repeats`` must stay
1. HF datasets the tasks read are pinned here (:data:`DATASET_PINS`,
prefetched by scripts/prefetch_datasets.py); a leaf on an unpinned HF
dataset is recorded under ``unpinned_datasets``.

Headline: the suite's aggregate ``primary_score`` when ``task`` is a suite
(OLMES computes it, e.g. deepmind_math's macro mean), else the single
task's ``primary_score``, else the mean of the leaves' (recorded as such).
Not splittable: OLMES grades inside the run (MultiPL-E's programs run in
the job, through the in-job executor patch 0003 installs).

Reruns: OLMES reuses a ``task-<idx>-<name>-*`` file it finds in the output
directory, keyed only by index and name. The bridge writes a fingerprint of
what decides the scores (:data:`FINGERPRINT_FILE`: the harness commit, the
patch/harness digests of ``.granite-commit``, the side venv's freeze
digest, the model path, the
litellm model, model args but the server URL, task configs with their
limit) next to them. Only a retry of an interrupted run (same fingerprint,
no ``metrics-all.jsonl``) keeps the tasks it finished, minus any whose
predictions file does not parse (a kill mid-write); a finished run, or any
other rerun, starts clean. The server's own settings (max_model_len,
vllm_args, the reasoning parser) do not reach the bridge, so a retry is
assumed to keep them, as gb's retries of one target do.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

from granite_evals.registry import Benchmark, failure_policy, register

log = logging.getLogger(__name__)

REPO = "allenai/olmes"
OLMES_COMMIT = "5a51f502d463b8cdc4a2dcad7d7096c41ff1197e"
# The pre-patch tree digest extras.sh enforces (tests check the two agree).
OLMES_TREE_SHA256 = "6b95e7e94bd932b5f461be96ea075c4be80993f70138b20b8d983ee2e1e4ae16"
OLMES_HOME = Path(os.environ.get("GRANITE_OLMES_HOME", f"/opt/olmes/{OLMES_COMMIT}"))

# HF datasets the catalogued tasks read, at the revisions the scores are
# defined on (OLMES's task configs name none, so the Hub's head would be read).
GSM_SYMBOLIC_REPO = "apple/GSM-Symbolic"
GSM_SYMBOLIC_REVISION = "93b5b3758d9d9841ffe81d6cd2ae2b030685b078"
MULTIPL_E_REPO = "nuprl/MultiPL-E"
MULTIPL_E_REVISION = "28441b6024e71d4a1c1c0f6bf171c935cd5a43f2"
CRUXEVAL_REPO = "cruxeval-org/cruxeval"
CRUXEVAL_REVISION = "b96af0450242eb4da433032b90998f25588a5d0f"
HENDRYCKS_MATH_REPO = "EleutherAI/hendrycks_math"  # minerva_math
HENDRYCKS_MATH_REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
DATASET_PINS = {
    GSM_SYMBOLIC_REPO: GSM_SYMBOLIC_REVISION,
    MULTIPL_E_REPO: MULTIPL_E_REVISION,
    CRUXEVAL_REPO: CRUXEVAL_REVISION,
    HENDRYCKS_MATH_REPO: HENDRYCKS_MATH_REVISION,
}

FINGERPRINT_FILE = "granite-run-fingerprint.json"

APIS = ("auto", "chat", "completions")
LITELLM_PREFIX = {"chat": "openai/", "completions": "text-completion-openai/"}
DEFAULT_MAX_LENGTH = 8192


def _float(name: str, value: Any) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise SystemExit(f"olmes: {name} must be a number, not {value!r}") from None
    if not 0 <= out <= 1:
        raise SystemExit(f"olmes: {name} must be in [0, 1], not {out}")
    return out


@register
class Olmes(Benchmark):
    id = "olmes"
    metric = "the task's primary score (a suite's own aggregate)"
    # No pyproject extra: the harness lives in its own side venv (extras.sh),
    # and an empty extra would only churn the shared lock's markers.
    extra = ""
    # The pin every benchmark carries: the tasks (and deepmind_math's data)
    # live in the harness tree at this commit; results.json records the side
    # venv's marker and freeze digest under "harness".
    dataset = f"git+https://github.com/{REPO}"
    dataset_revision = OLMES_COMMIT
    splittable = False

    def __init__(self, config):
        super().__init__(config)
        if config.dataset or config.dataset_revision:
            raise SystemExit(
                "olmes: dataset/dataset_revision do not apply here (each task names its own "
                "data; the HF ones are pinned in DATASET_PINS)"
            )
        if self.repeats != 1:
            raise SystemExit(
                "olmes: sampling repeats come from the task spec (e.g. MultiPL-E's 20); leave --repeats at 1"
            )
        opts = config.options
        self.spec = str(opts.get("task", "")).strip()
        if not self.spec:
            raise SystemExit(
                "olmes: --option task=<OLMES task or suite spec> is required"
            )
        self.api = opts.get("api", "auto")
        if self.api not in APIS:
            raise SystemExit(
                f"olmes: api must be one of {', '.join(APIS)}, not {self.api!r}"
            )
        try:
            self.max_length = int(opts.get("max_length", DEFAULT_MAX_LENGTH))
        except ValueError:
            raise SystemExit(
                f"olmes: max_length must be an integer, not {opts.get('max_length')!r}"
            ) from None
        self.max_failed_frac = _float("max_failed_frac", opts.get("max_failed_frac", 0))
        # Resolved here, before the CLI starts vLLM: a bad spec fails in seconds.
        self.marker = self._check_install()
        self.leaves = self._resolve()
        self.route = self._route()

    # -- the side venv ---------------------------------------------------------

    @property
    def python(self) -> Path:
        return OLMES_HOME / ".venv" / "bin" / "python"

    @property
    def driver(self) -> Path:
        return OLMES_HOME / "granite_driver.py"

    def _check_install(self) -> str:
        marker = OLMES_HOME / ".granite-commit"
        if (
            not marker.is_file()
            or marker.read_text().split("\n", 1)[0].strip() != OLMES_COMMIT
        ):
            raise SystemExit(
                f"olmes: {OLMES_HOME} is not OLMES {OLMES_COMMIT} (bad or missing .granite-commit)"
            )
        for path in (self.python, self.driver):
            if not path.exists():
                raise SystemExit(
                    f"olmes: {path} is missing (the image's olmes/extras.sh did not finish)"
                )
        return marker.read_text()

    def _env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(
            {
                # vLLM ignores the key, litellm's OpenAI clients require one.
                "OPENAI_API_KEY": env.get("OPENAI_API_KEY") or "EMPTY",
                # litellm's bundled model-cost map, not a download at import.
                "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                "TOKENIZERS_PARALLELISM": "false",
            }
        )
        # The job venv's own interpreter settings must not leak into the side venv.
        for key in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
            env.pop(key, None)
        return env

    def _call_driver(
        self, command: str, request: dict[str, Any], workdir: Path
    ) -> subprocess.CompletedProcess:
        workdir.mkdir(parents=True, exist_ok=True)
        req_path = workdir / f"olmes-{command}-request.json"
        req_path.write_text(json.dumps(request, indent=1))
        argv = [str(self.python), "-I", str(self.driver), command, str(req_path)]
        log.info("olmes: %s", " ".join(argv))
        return subprocess.run(argv, cwd=workdir, env=self._env())

    # -- resolving the spec ------------------------------------------------------

    def _resolve(self) -> list[dict[str, Any]]:
        workdir = self.config.output_dir
        result = workdir / "olmes-resolved.json"
        result.unlink(missing_ok=True)
        proc = self._call_driver(
            "resolve", {"specs": [self.spec], "output": str(result)}, workdir
        )
        if proc.returncode != 0 or not result.is_file():
            raise SystemExit(
                f"olmes: could not resolve task {self.spec!r} (driver exit {proc.returncode}; see the log above)"
            )
        leaves = json.loads(result.read_text())
        if not leaves:
            raise SystemExit(f"olmes: task {self.spec!r} resolved to no tasks")
        return leaves

    def _route(self) -> str:
        if self.api != "auto":
            return self.api
        modes = {leaf["use_chat_format"] for leaf in self.leaves}
        if len(modes) > 1:
            chat = sorted(
                leaf["leaf"] for leaf in self.leaves if leaf["use_chat_format"]
            )
            raise SystemExit(
                f"olmes: {self.spec!r} mixes chat and non-chat tasks ({len(chat)} chat, e.g. {chat[0]}); "
                "set api=chat or api=completions, or run the parts as separate targets"
            )
        return "chat" if modes.pop() else "completions"

    def _task_configs(self) -> tuple[list[dict[str, Any]], list[str]]:
        configs, unpinned = [], []
        for leaf in self.leaves:
            config = dict(leaf["config"])
            repo = leaf.get("dataset_path")
            if repo in DATASET_PINS:
                if leaf.get("revision") not in (None, DATASET_PINS[repo]):
                    raise SystemExit(
                        f"olmes: {leaf['leaf']} pins {repo}@{leaf['revision']}, not {DATASET_PINS[repo]}"
                    )
                config["revision"] = DATASET_PINS[repo]
            elif repo and not str(repo).startswith("/") and not leaf.get("revision"):
                unpinned.append(str(repo))
            if self.config.limit:
                config["limit"] = int(self.config.limit)
            configs.append(config)
        return configs, sorted(set(unpinned))

    # -- run -------------------------------------------------------------------

    def run(self, base_url: str, served_model_name: str) -> dict[str, Any]:
        out = self.config.output_dir / "olmes"
        configs, unpinned = self._task_configs()
        if unpinned:
            log.warning(
                "olmes: %s read at the Hub's head (no pin in DATASET_PINS)",
                ", ".join(unpinned),
            )
        model = LITELLM_PREFIX[self.route] + served_model_name
        log.info(
            "olmes: %s -> %d task(s) via %s (%s)",
            self.spec,
            len(configs),
            self.route,
            model,
        )
        request = {
            "model": model,
            "model_args": {"api_base_url": base_url, "max_length": self.max_length},
            "batch_size": max(1, int(self.config.workers)),
            "output_dir": str(out),
            "task_configs": configs,
        }
        self._reuse_or_clear(out, request)
        proc = self._call_driver("run", request, out)
        if proc.returncode != 0:
            raise SystemExit(
                f"olmes: run_eval failed (exit {proc.returncode}; see the log above)"
            )
        return self._aggregate(out, unpinned)

    def _reuse_or_clear(self, out: Path, request: dict[str, Any]) -> None:
        """Keep the task files a run with this fingerprint left, else clear them.

        OLMES skips a task whose files exist whatever config wrote them, so a
        different limit, model or task set must not find them.
        """
        fingerprint = _fingerprint(request, self.config.model, self.marker)
        fp_file = out / FINGERPRINT_FILE
        try:
            previous = json.loads(fp_file.read_text()).get("sha256")
        except (OSError, ValueError, AttributeError):
            previous = None
        finished = (out / "metrics-all.jsonl").exists()
        if previous == fingerprint["sha256"] and not finished:
            torn = _unreadable_predictions(out)
            for f in torn:
                log.warning("olmes: %s does not parse (a kill mid-write); re-running its task", f.name)
                prefix = f.name[: -len("predictions.jsonl")]
                for g in out.glob(prefix + "*"):
                    g.unlink()
            log.info("olmes: retry of an interrupted run; OLMES reuses the finished tasks")
            return
        if out.is_dir():
            stale = [
                f
                for f in out.iterdir()
                if f.is_file() and f.name.startswith(("task-", "metrics"))
            ]
            if stale:
                log.info(
                    "olmes: %d file(s) from a %s; clearing them",
                    len(stale),
                    "finished run" if finished else "run with another fingerprint",
                )
            for f in stale:
                f.unlink()
        out.mkdir(parents=True, exist_ok=True)
        fp_file.write_text(json.dumps(fingerprint, indent=1, sort_keys=True))

    def _aggregate(self, out: Path, unpinned: list[str]) -> dict[str, Any]:
        metrics_file = out / "metrics-all.jsonl"
        if not metrics_file.is_file():
            raise SystemExit(f"olmes: {metrics_file} was not written")
        rows = [
            json.loads(line)
            for line in metrics_file.read_text().splitlines()
            if line.strip()
        ]

        def alias(row):
            return row.get("task_config", {}).get("metadata", {}).get(
                "alias"
            ) or row.get("task_name")

        # Leaf rows carry the index of their config in the run; aggregate
        # (suite) rows carry none and are named by the suite.
        by_idx = {r["task_idx"]: r for r in rows if r.get("task_idx") is not None}
        missing = [
            leaf["leaf"] for i, leaf in enumerate(self.leaves) if i not in by_idx
        ]
        if missing:
            raise SystemExit(
                f"olmes: no metrics for {len(missing)} task(s): {', '.join(missing[:5])}"
            )
        tasks = {self.leaves[i]["leaf"]: row for i, row in sorted(by_idx.items())}
        leaf_names = set(tasks)
        suite = next(
            (
                r
                for r in rows
                if r.get("task_idx") is None
                and alias(r) == self.spec
                and self.spec not in leaf_names
            ),
            None,
        )

        failed = total = 0
        for pred in sorted(out.glob("task-*-predictions.jsonl")):
            for line in pred.read_text().splitlines():
                if not line.strip():
                    continue
                for output in json.loads(line).get("model_output", []):
                    total += 1
                    failed += bool(output.get("llm_error"))
        policy = failure_policy(
            self.id, "responses", failed, total, self.max_failed_frac
        )

        unscored = sorted(
            name for name, row in tasks.items() if row["metrics"].get("primary_score") is None
        )
        if unscored:
            raise SystemExit(
                f"olmes: no primary_score for {len(unscored)} task(s): {', '.join(unscored[:5])}"
            )
        per_task = {
            name: {
                "primary_metric": row["task_config"].get("primary_metric"),
                "primary_score": row["metrics"].get("primary_score"),
                "n": row.get("num_instances"),
                "metrics": {
                    k: v for k, v in row["metrics"].items() if k != "extra_metrics"
                },
            }
            for name, row in sorted(tasks.items())
        }
        if suite is not None:
            value, how = (
                suite["metrics"]["primary_score"],
                f"suite {self.spec} aggregate",
            )
        elif len(tasks) == 1:
            value, how = (
                next(iter(tasks.values()))["metrics"]["primary_score"],
                "the task's primary_score",
            )
        else:
            scores = [t["primary_score"] for t in per_task.values()]
            value, how = sum(scores) / len(scores), "mean of the tasks' primary_score"
        return {
            "value": value,
            "n": sum(int(t["n"] or 0) for t in per_task.values()),
            "headline": how,
            "task": self.spec,
            "api": self.route,
            "suite_metrics": suite["metrics"] if suite is not None else None,
            "per_task": per_task,
            "dataset_pins": {
                leaf["dataset_path"]: DATASET_PINS[leaf["dataset_path"]]
                for leaf in self.leaves
                if leaf.get("dataset_path") in DATASET_PINS
            },
            "unpinned_datasets": unpinned,
            "harness": {
                "repo": REPO,
                "commit": OLMES_COMMIT,
                "marker": self.marker.splitlines(),
                "freeze_sha256": _sha256(OLMES_HOME / "granite-freeze.txt"),
            },
            **policy,
        }


def _fingerprint(request: dict[str, Any], model_path: str, marker: str) -> dict[str, Any]:
    """What decides a run's scores, and its sha256. Not the server URL (a retry
    gets a new port) nor batch_size (concurrency only). ``marker`` is the
    install's .granite-commit (commit plus patch and harness sha256s), so an
    image whose patches changed never reuses an older image's tasks."""
    model_args = {k: v for k, v in request["model_args"].items() if k != "api_base_url"}
    body = {
        "harness": OLMES_COMMIT,
        "install_marker": marker.splitlines(),
        # The side venv's locked packages score too (sympy, the metrics libraries).
        "freeze_sha256": _sha256(OLMES_HOME / "granite-freeze.txt"),
        "model_path": str(model_path),
        "model": request["model"],
        "model_args": model_args,
        "task_configs": request["task_configs"],
    }
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return {"sha256": digest, **body}


def _unreadable_predictions(out: Path) -> list[Path]:
    bad = []
    for f in sorted(out.glob("task-*-predictions.jsonl")):
        try:
            for line in f.read_text().splitlines():
                if line.strip():
                    json.loads(line)
        except (OSError, ValueError):
            bad.append(f)
    return bad


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
