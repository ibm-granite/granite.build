"""BFCL v4 (Berkeley Function Calling Leaderboard), Granite metric "overall_accuracy".

The pinned ``bfcl-eval`` package does everything that defines the number: test
data (shipped inside the package, so the package pin is the dataset pin), tool
schemas, the multi-turn / memory / web-search execution environments, the AST
and state checkers, and the leaderboard formula. The headline value is BFCL's
own "Overall Acc" (score/data_overall.csv): a 10/10/10/30/40 weighted mix of
non-live AST, live AST, irrelevance, multi-turn and agentic (web search +
memory) over all 22 scoring categories.

Handler: function-calling (FC) mode through BFCL's ``OpenAICompletionsHandler``
against the vLLM endpoint, i.e. the checkpoint's own chat template and tool
parser do the tool-call formatting, as for every "(FC)" leaderboard entry. (BFCL's
prompt-mode Granite handler hardcodes the Granite 3/4.0 prompt format, which is
not Granite 4.2's.) The thin subclass here only changes what is sent: sampling
parameters are sent only when set as options, so the checkpoint's
generation_config applies by default (BFCL itself sends temperature=0.001).

Web search: BFCL's ``WebSearchAPI.search_engine_query`` calls SerpAPI's DuckDuckGo
engine. Here it is patched, in the BFCL child process only, to call a configurable
google-search MCP server (tool ``google_pse_search``) and map its results onto
the same ``{title, href, body}`` shape; ``fetch_url_content`` is BFCL's own. This
is a documented deviation: search results (and so web-search scores) are not
identical to SerpAPI/DuckDuckGo's.

BFCL runs in a child process (:mod:`bfcl_v4_child`, ``python -I``) because it
reads ``BFCL_PROJECT_ROOT`` at import time and keeps state in module globals --
and, since its pins left the shared lock (they clash with the other families';
see bfcl-v4-requirements.txt), in the bfcl image's side venv
(``GRANITE_BFCL_V4_PYTHON``, default ``/opt/bfcl-v4/bin/python``, hash-locked),
as bfcl-v3 runs in /opt/bfcl-v3: this module never imports ``bfcl_eval``, and
the job venv no longer carries it. The parent stays here, reading the child's
result files and recording the side venv's harness versions
(``details.harness_versions``).

Generation resumes natively (finished test ids are skipped); inference errors
that look like infrastructure failures are dropped on restart so they are retried
(a memory category with one is regenerated whole). Those that remain are never
scored as model answers (they would read as wrong in AST categories and as
correct in irrelevance): failure_policy, as for the other infra-dependent
families, leaves them out of the score and marks the run incomplete, up to
``--option max_failed_frac`` (default 0.05). Above it, generate exits non-zero,
so the target retry resumes it, and the score phase refuses.

Phases: ``--phase generate`` runs BFCL's generation only (vLLM and the search
MCP server; results under ``bfcl/result/``); ``--phase score`` runs only BFCL's
evaluation on those files, which replays multi-turn calls in BFCL's local
simulators and never calls the model or web search. Every selected test id
needs a result: BFCL itself refuses a full evaluation with missing ones (and
silently drops them from a partial one), so a missing one fails the score phase.

``memory_vector`` is refused when named explicitly in ``--option categories=``
(its embedding backend is not in the side venv, and the reference run excludes
it anyway); collections keep excluding it silently (21/22 scoring categories).

Repeats: one generation per test id only (``--repeats 1``). BFCL keeps one
result per test id under one project root and its "Overall Acc" is a weighted
mix of category accuracies from its own score files, so k samples would mean k
BFCL runs and a re-implemented overall formula over them, i.e. a number BFCL
does not define. ``details.pass_at_k`` is the k = 1 record (both values the
headline) to keep results.json's shape.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import subprocess
from pathlib import Path
from typing import Any

from granite_evals.benchmarks.bfcl_v4_child import (
    CSV_UNSAFE,  # noqa: F401  re-exported: bfcl_v3's child copies it (a test keeps them equal)
    DEFAULT_MAX_FAILED_FRAC,
    HARNESS_VERSIONS,
    INFRA_ERROR,  # noqa: F401  re-exported: bfcl_v3's child copies it (a test keeps them equal)
    INFRA_EXIT,
    MISSING_EXIT,
    REGISTRY_NAME,
    SEARCH_STATS,
    TEST_IDS_FILE,
    category_over_limit,
    failed_entries,
    missing_results,
    over_limit_categories,  # noqa: F401  re-exported for test_bfcl_v3's copy check
    prune_infra_errors,  # noqa: F401  re-exported: bfcl_v3's parent prunes with it
    refuse_memory_vector,
    scored_ids,
)
from granite_evals.mcp_search import SEARCH_TOOL
from granite_evals.registry import Benchmark, failure_policy, pass_at_k_record, register

log = logging.getLogger(__name__)

HARNESS = "bfcl-eval"
HARNESS_VERSION = "2026.3.23"
DEFAULT_SEARCH_MCP_URL = ""  # set --option search_mcp_url=<MCP search endpoint>
CHILD_CONFIG = "granite_bfcl_config.json"
CHILD = Path(__file__).with_name("bfcl_v4_child.py")
PYTHON_ENV = "GRANITE_BFCL_V4_PYTHON"
DEFAULT_PYTHON = "/opt/bfcl-v4/bin/python"


@register
class BFCLv4(Benchmark):
    id = "bfcl-v4"
    metric = "overall_accuracy accuracy"
    default_repeats = 1
    # The harness is in the side venv, not the job venv results.json reads
    # versions from; details.harness_versions records the side venv's.
    harness_packages = ()
    splittable = True
    # The data ships inside the pinned package (bfcl_eval/data), so the dataset
    # is the exact package release, pinned by its wheel's sha256.
    dataset = f"https://pypi.org/project/{HARNESS}/{HARNESS_VERSION}/"
    dataset_revision = "sha256:3bb6dfa5f0c68ad403c9ec50b00db2bb3b4cc9b38ab1ff33f48fe30d853d3a0a"

    def opt(self, key: str, default: Any) -> Any:
        value = self.config.options.get(key)
        return default if value is None else type(default)(value)

    def sampling(self) -> dict[str, Any]:
        """Sampling sent with every request; unset ones come from the checkpoint's
        generation_config (vLLM applies it)."""
        out: dict[str, Any] = {}
        for key, cast in (("temperature", float), ("top_p", float), ("max_tokens", int)):
            if key in self.config.options:
                out[key] = cast(self.config.options[key])
        return out

    def python(self) -> str:
        python = os.environ.get(PYTHON_ENV) or DEFAULT_PYTHON
        if not Path(python).exists():
            raise SystemExit(f"{self.id}: no BFCL v4 interpreter at {python} (the bfcl image's side venv; "
                             f"set {PYTHON_ENV} to a venv with {HARNESS}=={HARNESS_VERSION})")
        return python

    def run(self, base_url: str, served_model_name: str) -> dict[str, Any]:
        if self.repeats != 1:
            raise SystemExit(
                "bfcl-v4 is a single-run metric (one BFCL result per test id; Overall Acc is BFCL's weighted "
                "mix of category scores, undefined over k samples); use --repeats 1"
            )
        categories = [c for c in self.opt("categories", "all_scoring").split(",") if c]
        refuse_memory_vector(categories)  # before any inference (the child parses groups itself)
        python = self.python()
        root = self.config.output_dir / "bfcl"
        root.mkdir(parents=True, exist_ok=True)
        child = {
            "served_model_name": served_model_name,
            "categories": categories,
            "limit": self.config.limit,
            "num_threads": self.config.workers,
            "sampling": self.sampling(),
            "search_mcp_url": self.opt("search_mcp_url", DEFAULT_SEARCH_MCP_URL),
            "include_input_log": self.opt("include_input_log", "false").lower() == "true",
            "phase": self.phase,
            "max_failed_frac": self.opt("max_failed_frac", DEFAULT_MAX_FAILED_FRAC),
        }
        (root / CHILD_CONFIG).write_text(json.dumps(child, indent=2))
        env = {
            **os.environ,
            "BFCL_PROJECT_ROOT": str(root),
            "OPENAI_BASE_URL": base_url,
            "OPENAI_API_KEY": os.environ.get("OPENAI_API_KEY") or "EMPTY",
            "TQDM_DISABLE": "1",
        }
        if not base_url:
            env.pop("OPENAI_BASE_URL")  # score phase: the handler is built, never called
        log.info("%s: categories=%s limit=%s workers=%d sampling=%s", self.id, ",".join(categories),
                 self.config.limit, self.config.workers, child["sampling"] or "generation_config")
        proc = subprocess.run([python, "-I", str(CHILD), str(root / CHILD_CONFIG)], env=env, check=False)
        if proc.returncode == MISSING_EXIT and not self.generating:
            missing = missing_results(root)
            raise self.not_generated(f"{len(missing)} test ids (first: {', '.join(missing[:5])})")
        failed, total, by_cat = failed_entries(root) if (root / TEST_IDS_FILE).exists() else ([], 0, {})
        if proc.returncode == INFRA_EXIT:
            raise infra_failure(self.id, failed, total, by_cat, child["max_failed_frac"], not self.generating)
        if proc.returncode != 0:
            raise RuntimeError(f"bfcl child process exited with {proc.returncode}")
        policy = {**failure_policy(self.id, "entries", len(failed), total, child["max_failed_frac"]),
                  "entries_failed_by_category": {c: f for c, (f, _) in by_cat.items() if f}}
        stats_path = root / SEARCH_STATS
        search_stats = json.loads(stats_path.read_text()) if stats_path.exists() else {}
        versions_path = root / HARNESS_VERSIONS
        versions = json.loads(versions_path.read_text()) if versions_path.exists() else {}
        if not self.scoring:
            missing = missing_results(root)
            generated = len(scored_ids(root)) - len(missing)
            log.info("%s: generated %d entries, %d without a result, %d with an infrastructure error",
                     self.id, generated, len(missing), len(failed))
            return {"n": generated, "missing": len(missing), "categories": categories, **policy,
                    "sampling": child["sampling"] or "checkpoint generation_config", "web_search": search_stats,
                    "harness_versions": versions}

        per_category = read_category_scores(root / "score" / REGISTRY_NAME)
        overall = read_overall(root / "score" / "data_overall.csv")
        for cat, s in per_category.items():
            log.info("%s: %s accuracy=%.4f (%d/%d)", self.id, cat, s["accuracy"], s["correct_count"], s["total_count"])
        log.info("%s: overall_accuracy=%.4f", self.id, overall["overall"])
        n = sum(s["total_count"] for s in per_category.values())
        return {
            "value": overall["overall"],
            "n": n,
            "dataset": self.dataset,
            "dataset_revision": self.dataset_revision,
            "harness": f"{HARNESS}=={HARNESS_VERSION}",
            "harness_versions": versions,
            "handler": "OpenAICompletionsHandler (FC) via vLLM tool parser",
            "sampling": child["sampling"] or "checkpoint generation_config",
            "max_tokens": budget_record(self.config.output_dir, self.config.options),
            "categories": categories,
            "partial": self.config.limit is not None,
            **policy,  # entries_failed / entries_total / incomplete: failed entries are left out of the score
            "groups": overall["groups"],
            "pass_at_k": pass_at_k_record(1, overall["overall"], overall["overall"], n, "BFCL Overall Acc, one sample"),
            "per_category": per_category,
            "web_search_backend": {
                "type": f"mcp:{SEARCH_TOOL}",
                "url": child["search_mcp_url"],
                "replaces": "SerpAPI duckduckgo engine (BFCL default)",
                **search_stats,
            },
        }


# -- result parsing (parent side, no harness import) ------------------------


def _pct(text: str) -> float | None:
    text = text.strip()
    if not text or text == "N/A":
        return None
    return float(text.rstrip("%")) / 100


OVERALL_GROUPS = {
    "non_live": "Non-Live AST Acc",
    "live": "Live Acc",
    "multi_turn": "Multi Turn Acc",
    "web_search": "Web Search Acc",
    "memory": "Memory Acc",
    "relevance": "Relevance Detection",
    "irrelevance": "Irrelevance Detection",
}


def check_cells(path: Path, row: dict[str, Any]) -> None:
    """Refuse a csv.DictReader row with more or fewer cells than the header has columns (BFCL
    writes its CSVs unquoted, so a "," in the model name shifts the columns after it, and a quote or
    line break can fold the cells after it into one)."""
    if None in row or None in row.values():  # a surplus cell sits under the key None, a missing one is None
        raise RuntimeError(
            f"{path}: more or fewer cells than columns (a ',' in the model name adds cells; "
            "a quote or line break in it can swallow them)"
        )


def read_overall(path: Path) -> dict[str, Any]:
    """BFCL's own "Overall Acc" and group scores from data_overall.csv, as fractions."""
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 1:
        raise RuntimeError(f"{path}: expected one model row, found {len(rows)}")
    row = rows[0]
    check_cells(path, row)
    return {
        "overall": _pct(row["Overall Acc"]) or 0.0,
        "groups": {k: _pct(row[col]) for k, col in OVERALL_GROUPS.items()},
    }


def read_category_scores(score_dir: Path) -> dict[str, dict[str, Any]]:
    """Per-category header ({accuracy, correct_count, total_count}) of each score file."""
    out = {}
    for path in sorted(score_dir.rglob("BFCL_v4_*_score.json")):
        cat = path.name[len("BFCL_v4_"):-len("_score.json")]
        with path.open() as f:
            header = json.loads(f.readline())
        out[cat] = {k: header[k] for k in ("accuracy", "correct_count", "total_count")}
    return out


# -- infrastructure errors: the parent's failure record ----------------------


FC_BUDGET_FILE = "fc_budget.json"


def budget_record(output_dir: Path, options: dict) -> dict:
    """results.json's max_tokens: what bounded each request's output. An explicit
    max_tokens option is sent with every request. Otherwise the bfcl step's decision,
    which its bfcl_serving wrote to the output dir's fc_budget.json before serving the
    generate (or all) phase; the score phase serves nothing and reports that record."""
    from granite_evals.benchmarks.bfcl_serving import describe

    if options.get("max_tokens"):
        return {"cap": int(options["max_tokens"]), "source": "the max_tokens option, sent with every request"}
    path = output_dir / FC_BUDGET_FILE
    return describe(json.loads(path.read_text()).get("fc_budget") if path.exists() else None)


def infra_failure(benchmark: str, failed: list[str], total: int, by_cat: dict[str, tuple[int, int]],
                  max_frac: float, score_only: bool) -> SystemExit:
    """The parent's error when the child stopped on infrastructure errors (INFRA_EXIT)."""
    try:
        failure_policy(benchmark, "entries", len(failed), total, max_frac)
        for cat, (f, n) in by_cat.items():
            if category_over_limit(f, n, max_frac):  # a category may lose one entry
                failure_policy(f"{benchmark} {cat}", "entries", f, n, max_frac)
        empty = [c for c, (f, n) in by_cat.items() if n and f == n]
        why = f"{benchmark}: every entry of {', '.join(empty)} hit an infrastructure error, so it has none to score"
    except SystemExit as e:
        why = str(e)
    first = f" (first: {', '.join(failed[:5])})"
    if score_only:
        how = ("This build's generate target already succeeded, so a retry or `gb build restart` of the build "
               "reuses it and does not retry them; and a new build with the same RUN_NAME emits this output dir's "
               "artifact URIs again, which gbserver refuses to register for a second build (\"Same artifact URI "
               "found ... for another build\"). Start a new build (gb build start) with a new RUN_NAME: a fresh "
               "output dir, generated in full.")  # max_failed_frac is no shortcut: it needs that new build too
    else:  # A failed generate registered no artifact (the step emits it only on success).
        how = ("A retry of this generate target (the recipes' MAX_RETRIES) resumes in this output dir and retries "
               "them. To score without them instead, start a new build with the same RUN_NAME and a higher "
               f"max_failed_frac (now {max_frac:g}; it is fixed when a build starts): its generate resumes in this "
               "output dir.")
    return SystemExit(f"{'refusing to score' if score_only else 'generation incomplete'}: {why}{first}. {how}")
