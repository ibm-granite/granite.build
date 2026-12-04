"""The BFCL v4 child process (``bfcl-v4``): BFCL's own generation and evaluation.

Runs under the bfcl-v4 side venv's interpreter (``python -I``), never the job
venv: bfcl-eval's pins (filelock==3.20.0, networkx==3.3, tree-sitter==0.21.3)
clash with the shared lock's, so the ``bfcl`` extra is gone from it and the
harness lives in /opt/bfcl-v4 (bfcl-v4-requirements.txt, hash-locked) instead.
This file therefore imports only the standard library at module level and
``bfcl_eval`` inside functions -- the job venv still imports it, because the
benchmark registry imports every module of the package (as
:mod:`granite_evals.benchmarks.bfcl` imports this module for the helpers it
shares with the parent).

What this changes in BFCL, and nothing else:

- the model: BFCL's ``OpenAICompletionsHandler`` in function-calling mode, as
  before the split (the checkpoint's own chat template and vLLM's tool parser
  format the calls), with sampling sent only when configured and the (vLLM)
  reasoning trace kept out of the chat history but in the log.
- web search: BFCL's ``WebSearchAPI.search_engine_query`` (SerpAPI's
  DuckDuckGo engine) is patched to call the configurable google-search MCP
  server. The client (``granite_evals.mcp_search``) is not installed into the
  side venv: the module ships beside this file in the assembled source tree
  (one directory up), and :func:`mcp_search` imports it from there; the side
  venv carries its one dependency (httpx, bfcl-v4.in).
- ``--limit``: as before the split, only the result files are filtered for a
  partial evaluation (BFCL aligns prompts and ground truth by position).

The config, result files and exit codes are the parent's contract
(``granite_evals.benchmarks.bfcl``): MISSING_EXIT (3) when the score phase
finds test ids without a result, INFRA_EXIT (4) above max_failed_frac, and
BFCL's own files under BFCL_PROJECT_ROOT unchanged, so results.json and the
restart / regenerate logic are unchanged by the split.

``memory_vector`` is refused when named explicitly in the categories option
(:func:`refuse_memory_vector`): its embedding backend (sentence-transformers,
faiss-cpu) is not in the side venv, and the reference run excludes the category
anyway. Every other category's backend is covered by the extras.sh import
smoke.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any

REGISTRY_NAME = "granite-fc"  # BFCL model-registry key; no "_" (BFCL maps "_" <-> "/")
TEST_IDS_FILE = "test_case_ids_to_generate.json"  # BFCL's TEST_IDS_TO_GENERATE_PATH, under BFCL_PROJECT_ROOT
SEARCH_STATS = "web_search_stats.json"
HARNESS_VERSIONS = "harness_versions.json"  # the side venv's package versions, for results.json
MISSING_EXIT = 3  # the child's exit code when the score phase finds test ids without a result
INFRA_EXIT = 4  # the child's exit code while too many results hold infrastructure errors
DEFAULT_MAX_FAILED_FRAC = 0.05  # as bird, tau, mcpmark and officeqa

EXCLUDED_CATEGORIES = {"memory_vector"}
"""Filtered out of every default/collection selection (21/22 scoring categories):
its embedding backend is not in the side venv, and the reference run excludes it
(granite-4.2's 128k context cannot support it). Named explicitly, it is refused
instead (refuse_memory_vector); the collections that expand to it (all,
all_scoring, memory, agentic) keep the silent filter, as the reference run does."""

# An inference error with one of these in its message is an infrastructure
# failure, not a model failure: drop it on restart so the entry is regenerated.
# "vLLM endpoint error" marks bfcl-v3 legacy-granite's own vLLM calls (bfcl_v3_child).
INFRA_ERROR = re.compile(
    r"Connection error|APIConnectionError|APITimeoutError|Request timed out|InternalServerError"
    r"|Error code: 5\d\d|ServiceUnavailable|RemoteProtocolError|vLLM endpoint error",
)


def refuse_memory_vector(categories: list[str]) -> None:
    """Refuse an explicitly selected memory_vector, before any inference: its embedding
    backend (sentence-transformers, faiss-cpu) is not installed in the side venv, and the
    reference run excludes the category anyway. Collections that expand to it are not
    refused; EXCLUDED_CATEGORIES filters them, as before the split."""
    if "memory_vector" in categories:
        raise SystemExit(
            "bfcl-v4: memory_vector is not available: its embedding backend (sentence-transformers, faiss-cpu) "
            "is not installed in the BFCL v4 side venv, and the reference run excludes the category anyway "
            "(granite-4.2's 128k context cannot support it). Select the other memory backends (memory_kv, "
            "memory_rec_sum) or a collection (all_scoring keeps excluding memory_vector)."
        )


def mcp_search():
    """The ``granite_evals.mcp_search`` module, from the assembled source tree this file
    lives in: the image and the test overlay place the child at
    granite_evals/benchmarks/ and the module at granite_evals/, so it is one directory
    up. The side venv carries the module's own dependency (httpx, in bfcl-v4.in);
    granite_evals itself is never installed there, and ``python -I`` keeps the job venv
    out, so the module is loaded from that one file, by path: the granite_evals
    package need not be importable, and no other module of the tree becomes
    importable as a top-level name that could shadow a side-venv package."""
    if "mcp_search" in sys.modules:
        return sys.modules["mcp_search"]
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "mcp_search.py"
    spec = importlib.util.spec_from_file_location("mcp_search", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["mcp_search"] = module
    spec.loader.exec_module(module)
    return module


def harness_versions() -> dict[str, str]:
    """The side venv's package versions for results.json (details.harness_versions), as
    bfcl_v3 records them: the harness, its API client and numpy."""
    from importlib import metadata

    out = {}
    for name in ("bfcl-eval", "openai", "numpy"):
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pass
    return out


# -- test selection, result reading and infrastructure errors (shared with the parent) --


def select_ids(entries_by_category: dict[str, list[dict]], limit: int | None) -> dict[str, list[str]]:
    """First ``limit`` scored entries of every category, in the given (harness)
    order. Memory entries bring the prerequisite conversations they depend on."""
    out = {}
    for cat, entries in entries_by_category.items():
        scored = [e for e in entries if "prereq" not in e["id"]]
        chosen = scored if limit is None else scored[:limit]
        ids = {e["id"] for e in chosen}
        for e in chosen:
            ids.update(e.get("depends_on") or [])
        out[cat] = [e["id"] for e in entries if e["id"] in ids]
    return out


def scored_ids(root: Path) -> list[str]:
    """The selected test ids BFCL scores (memory prereq conversations are not scored)."""
    ids = json.loads((root / TEST_IDS_FILE).read_text())
    return [i for cat_ids in ids.values() for i in cat_ids if "prereq" not in i]


def missing_results(root: Path) -> list[str]:
    """Selected scored test ids with no entry in any result file under ``root``."""
    present = set()
    for path in (root / "result" / REGISTRY_NAME).rglob("BFCL_v4_*_result.json"):
        present.update(json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip())
    return [i for i in scored_ids(root) if i not in present]


def is_infra_error(rec: dict) -> bool:
    """A result BFCL recorded for an infrastructure failure, not a model answer."""
    res = rec.get("result")
    return isinstance(res, str) and res.startswith("Error during inference") and bool(INFRA_ERROR.search(res))


def _records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def infra_error_ids(root: Path) -> list[str]:
    """Selected test ids (memory prereqs included: their state feeds the scored
    entries) whose result is an infrastructure error."""
    selected = {i for cat_ids in json.loads((root / TEST_IDS_FILE).read_text()).values() for i in cat_ids}
    return [rec["id"] for path in sorted((root / "result" / REGISTRY_NAME).rglob("BFCL_v4_*_result.json"))
            for rec in _records(path) if rec["id"] in selected and is_infra_error(rec)]


# -- infrastructure errors: granite_evals' failure_policy ----------------------------
#
# An entry whose result is an infrastructure error is no model answer: it is left out
# of the score (scored, it would read as wrong in AST categories and as correct in
# irrelevance), and the run is marked incomplete, as failure_policy does for every
# infra-dependent family. Resume prunes and retries such entries. Generate fails
# (INFRA_EXIT, so the target retry resumes it), and score refuses, only while the
# failed fraction is above max_failed_frac, or when a category has nothing else left.


def failed_entries(root: Path) -> tuple[list[str], int, dict[str, tuple[int, int]]]:
    """(failed scored ids, scored ids in all, {category: (failed, scored)}). A scored
    entry fails on its own infrastructure error, or, in a memory category, on one in
    any of the category's prereq conversations (they set its state)."""
    ids = json.loads((root / TEST_IDS_FILE).read_text())
    bad = set(infra_error_ids(root))
    failed, by_cat = [], {}
    for cat, cat_ids in ids.items():
        scored = [i for i in cat_ids if "prereq" not in i]
        prereq_failed = any(i in bad for i in cat_ids if "prereq" in i)
        cat_failed = [i for i in scored if prereq_failed or i in bad]
        failed += cat_failed
        by_cat[cat] = (len(cat_failed), len(scored))
    return failed, sum(n for _, n in by_cat.values()), by_cat


def over_failure_limit(failed: int, total: int, max_frac: float) -> bool:
    """failure_policy's rule (granite_evals.registry), for a child to choose its exit."""
    return bool(failed) and (not total or failed / total > max_frac)


def category_over_limit(failed: int, total: int, max_frac: float) -> bool:
    """One category's bound: max_failed_frac, but a category may always lose one entry.
    BFCL's smallest categories hold 16 entries (live_parallel, live_relevance), where one
    failure is already 6.25%; without this, one persistent failure in a healthy full run
    would fail generate on every retry. Two failures there (12.5%) are refused, and the
    overall bound still makes max_failed_frac=0 fatal for any failure."""
    return failed > 1 and over_failure_limit(failed, total, max_frac)


def over_limit_categories(by_cat: dict[str, tuple[int, int]], max_frac: float) -> list[str]:
    """Categories above their bound (category_over_limit), or with no entry left to
    score: failures in one category must not hide behind another's successes (tau's
    per-domain rule)."""
    return [c for c, (f, n) in by_cat.items() if category_over_limit(f, n, max_frac) or (n and f == n)]


def check_failures(benchmark: str, root: Path, max_frac: float) -> set[str]:
    """Child side: exit INFRA_EXIT above the limit, overall or in any one category (or
    with a category left empty); otherwise the failed scored ids, which the score
    leaves out."""
    failed, total, by_cat = failed_entries(root)
    over = over_limit_categories(by_cat, max_frac)
    if over_failure_limit(len(failed), total, max_frac) or over:
        detail = ", ".join(f"{c} {by_cat[c][0]}/{by_cat[c][1]}" for c in over)
        print(f"{benchmark}: {len(failed)}/{total} entries hit infrastructure errors (first: {', '.join(failed[:5])})"
              f"{'; by category: ' + detail if over else ''}; above max_failed_frac={max_frac:g}", flush=True)
        sys.exit(INFRA_EXIT)
    if failed:
        print(f"{benchmark}: {len(failed)}/{total} entries hit infrastructure errors; left out of the score "
              f"(max_failed_frac={max_frac:g})", flush=True)
    return set(failed)


def prune_infra_errors(result_file: Path) -> int:
    """Drop results that failed for infrastructure reasons, so resume retries them."""
    if not result_file.exists():
        return 0
    keep, dropped = [], 0
    for line in result_file.read_text().splitlines():
        if not line.strip():
            continue
        if is_infra_error(json.loads(line)):
            dropped += 1
            continue
        keep.append(line)
    if dropped:
        result_file.write_text("".join(line + "\n" for line in keep))
    return dropped


# -- web search through the MCP server (client in granite_evals.mcp_search) --


def make_search_engine_query(search):
    """A replacement for WebSearchAPI.search_engine_query with BFCL's signature
    and return shape ({title, href, body}, body dropped without snippets)."""

    def search_engine_query(self, keywords: str, max_results: int | None = 10, region: str | None = "wt-wt"):
        # region: the Google PSE tool has no region parameter; ignored.
        n = max(1, min(int(max_results or 10), 10))
        try:
            hits = search.search(keywords, n)
        except Exception as e:  # noqa: BLE001
            print(f"[WebSearchAPI/MCP] {e}", flush=True)
            return {"error": str(e)}
        if not hits:
            return {"error": "Failed to retrieve the search results from server. Please try again later."}
        if self.show_snippet:
            return hits[:n]
        return [{"title": h["title"], "href": h["href"]} for h in hits[:n]]

    return search_engine_query


# -- the BFCL child process ----------------------------------------------------


CSV_UNSAFE = r'[,"\r\n]'


def _make_handler(sampling: dict[str, Any], progress: dict[str, int]):
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler

    class GraniteFCHandler(OpenAICompletionsHandler):
        """BFCL's OpenAI-compatible FC handler; sends sampling only when configured
        and keeps the (vLLM) reasoning trace out of the chat history but in the log."""

        def _query_FC(self, inference_data: dict):
            message = inference_data["message"]
            tools = inference_data["tools"]
            inference_data["inference_input_log"] = {"message": repr(message), "tools": tools}
            kwargs = {"messages": message, "model": self.model_name, **sampling}
            if tools:
                kwargs["tools"] = tools
            return self.generate_with_backoff(**kwargs)

        def _parse_query_response_FC(self, api_response):
            data = super()._parse_query_response_FC(api_response)
            msg = api_response.choices[0].message
            history: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if msg.tool_calls:
                history["tool_calls"] = [
                    {"id": tc.id, "type": tc.type,
                     "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                    for tc in msg.tool_calls
                ]
            data["model_responses_message_for_chat_history"] = history
            reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
            if reasoning:
                data["reasoning_content"] = reasoning
            return data

        def write(self, result, result_dir, update_mode=False):
            super().write(result, result_dir, update_mode=update_mode)
            items = result if isinstance(result, list) else [result]
            for item in items:
                progress["done"] += 1
                print(f"bfcl-v4: generated {progress['done']}/{progress['total']} {item['id']}", flush=True)

    return GraniteFCHandler


def display_name(cfg: dict) -> str:
    """The model's name in BFCL's score CSVs. No ",", quote or line break in it: BFCL writes the
    CSVs unquoted, so a comma would shift every column after "Model" in data_overall.csv, and a
    quote or line break would make csv parse the row differently. served_model_name is a step
    parameter, so a user may set one with any of them; bfcl.read_overall refuses what still
    splits (check_cells)."""
    return f"{re.sub(CSV_UNSAFE, ' ', cfg['served_model_name'])} (FC granite)"


def evaluate_without(root: Path, cfg: dict, failed: set[str], evaluation_main) -> None:
    """BFCL's evaluation of this run's selection, the failed entries left out. With a
    --limit or a failure, only the selected, unfailed results are loaded: a result
    file can also hold entries outside the selection (generated earlier at a larger
    scope), which partial evaluation would otherwise score, an infrastructure error
    among them as correct in irrelevance. Only the result files are filtered (BFCL
    aligns prompts and ground truth by position, and some ground-truth ids differ
    from the prompt ids); partial evaluation then scores exactly the entries kept."""
    partial = cfg["limit"] is not None or bool(failed)
    if partial:
        from bfcl_eval.eval_checker import eval_runner

        ids = json.loads((root / TEST_IDS_FILE).read_text())
        keep = {i for cat_ids in ids.values() for i in cat_ids} - set(failed)
        load, results = eval_runner.load_file, (root / "result").resolve()

        def load_selection(path, *args, **kwargs):
            entries = load(path, *args, **kwargs)
            if Path(path).resolve().is_relative_to(results):
                entries = [e for e in entries if not isinstance(e, dict) or e.get("id") in keep]
            return entries

        eval_runner.load_file = load_selection
    evaluation_main([REGISTRY_NAME], cfg["categories"], None, None, partial)


def sampling_temperature(cfg: dict) -> float:
    # Only used for BFCL's own bookkeeping; GraniteFCHandler sends cfg["sampling"].
    return float(cfg["sampling"].get("temperature", 0.0))


def child_main(config_path: str) -> None:
    cfg = json.loads(Path(config_path).read_text())
    root = Path(os.environ["BFCL_PROJECT_ROOT"])
    refuse_memory_vector(cfg["categories"])  # before the harness import creates anything

    from types import SimpleNamespace

    from bfcl_eval._llm_response_generation import main as generation_main
    from bfcl_eval.constants.eval_config import TEST_IDS_TO_GENERATE_PATH
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING, ModelConfig
    from bfcl_eval.eval_checker.eval_runner import main as evaluation_main
    from bfcl_eval.eval_checker.multi_turn_eval.func_source_code import web_search
    from bfcl_eval.utils import (
        get_directory_structure_by_category,
        get_file_name_by_category,
        is_memory,
        load_dataset_entry,
        parse_test_category_argument,
        sort_key,
    )

    categories = [c for c in parse_test_category_argument(cfg["categories"]) if c not in EXCLUDED_CATEGORIES]
    # Collection names (e.g. "all_scoring") re-expand to the full set inside
    # generation_main/evaluation_main; pin the already-filtered category list
    # explicitly so every downstream BFCL call sees the same 21/22 categories.
    cfg["categories"] = categories
    entries = {c: sorted(load_dataset_entry(c), key=sort_key) for c in categories}
    ids = select_ids(entries, cfg["limit"])
    Path(TEST_IDS_TO_GENERATE_PATH).write_text(json.dumps(ids, indent=2))
    progress = {"done": 0, "total": sum(len(v) for v in ids.values())}
    print(f"bfcl-v4: {progress['total']} entries in {len(ids)} categories", flush=True)
    (root / HARNESS_VERSIONS).write_text(json.dumps(harness_versions(), indent=2))

    MODEL_CONFIG_MAPPING[REGISTRY_NAME] = ModelConfig(
        model_name=cfg["served_model_name"],
        display_name=display_name(cfg),
        url="",
        org="",
        license="",
        model_handler=_make_handler(cfg["sampling"], progress),
        is_fc_model=True,
        underscore_to_dot=True,  # OpenAI-style tool names: "." is sent as "_"
    )

    if cfg["phase"] == "score":
        # Score only what was generated; a missing result is no model failure to hide.
        if missing := missing_results(root):
            print(f"bfcl-v4: {len(missing)} test ids have no result (run --phase generate)", flush=True)
            sys.exit(MISSING_EXIT)
        failed = check_failures("bfcl-v4", root, cfg.get("max_failed_frac", DEFAULT_MAX_FAILED_FRAC))
        evaluate_without(root, cfg, failed, evaluation_main)
        return

    search = mcp_search().MCPSearch(cfg["search_mcp_url"])
    web_search.WebSearchAPI.search_engine_query = make_search_engine_query(search)

    result_root = root / "result" / REGISTRY_NAME
    for cat in categories:
        d = result_root / get_directory_structure_by_category(cat)
        f = d / get_file_name_by_category(cat, is_result_file=True)
        if is_memory(cat):
            # Memory prereq chains carry state, so never regenerate part of one: a
            # category with an infrastructure error is regenerated whole: its result
            # and prereq files, and its snapshot where BFCL's memory backend keeps it
            # (memory_api_metaclass: result/<model>/<category dir>/memory_snapshot;
            # BFCL's own overwrite path, result/<model>/memory_snapshot/<cat>, is
            # never written).
            files = [f, d / get_file_name_by_category(f"{cat}_prereq", is_result_file=True)]
            if n := sum(is_infra_error(rec) for p in files for rec in _records(p)):
                for p in files:
                    p.unlink(missing_ok=True)
                shutil.rmtree(d / "memory_snapshot", ignore_errors=True)
                print(f"bfcl-v4: {cat}: regenerating the category, {n} entries hit infrastructure errors", flush=True)
            continue
        if n := prune_infra_errors(f):
            print(f"bfcl-v4: {cat}: retrying {n} entries that hit infrastructure errors", flush=True)

    generation_main(SimpleNamespace(
        model=[REGISTRY_NAME], test_category=cfg["categories"], temperature=sampling_temperature(cfg),
        include_input_log=cfg["include_input_log"], exclude_state_log=False, num_gpus=1,
        num_threads=cfg["num_threads"], gpu_memory_utilization=0.9, backend="vllm",
        skip_server_setup=True, local_model_path=None, result_dir=None, allow_overwrite=False,
        run_ids=True, enable_lora=False, max_lora_rank=None, lora_modules=None,
    ))
    (root / SEARCH_STATS).write_text(json.dumps(search.stats, indent=2))
    # Above the limit, fail the job, so the target retry resumes and retries them.
    failed = check_failures("bfcl-v4", root, cfg.get("max_failed_frac", DEFAULT_MAX_FAILED_FRAC))
    if cfg["phase"] == "generate":
        return
    evaluate_without(root, cfg, failed, evaluation_main)


if __name__ == "__main__":
    import logging

    logging.basicConfig(level=logging.INFO)
    child_main(sys.argv[1])
