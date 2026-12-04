"""BFCL v4 adapter tests: the parent/child split (the child runs in the bfcl-v4 side
venv, ``python -I``), result parsing, --limit selection, resume pruning, the MCP
web-search backend and the memory_vector refusal, with fakes (no model, no network).
The real child (BFCL's own evaluator in the side venv) runs when that venv is present
(``GRANITE_BFCL_V4_PYTHON``, or the image's /opt/bfcl-v4), skipped otherwise."""

import ast
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import httpx
import pytest

from granite_evals.benchmarks import bfcl, bfcl_v4_child
from granite_evals.benchmarks.bfcl_v4_child import (
    EXCLUDED_CATEGORIES,
    check_failures,
    display_name,
    is_infra_error,
    missing_results,
    over_failure_limit,
    over_limit_categories,
    prune_infra_errors,
    refuse_memory_vector,
    scored_ids,
    select_ids,
)
from granite_evals.mcp_search import MCPSearch, parse_search_text
from granite_evals.registry import RunConfig, get

V4_PYTHON = os.environ.get(bfcl.PYTHON_ENV) or bfcl.DEFAULT_PYTHON
needs_v4_venv = pytest.mark.skipif(not Path(V4_PYTHON).exists(), reason=f"no BFCL v4 side venv at {V4_PYTHON}")

SEARCH_TEXT = (
    "Found 2 results for: tallest building in Europe\n\n"
    "1. List of tallest buildings in Europe - Wikipedia\n"
    "   https://en.wikipedia.org/wiki/List_of_tallest_buildings_in_Europe\n"
    "   The Lakhta Center in Saint Petersburg is the tallest skyscraper in Europe.\n"
    "   As of 2026, ...\n\n"
    "2. Margherita Hut - Wikipedia\n"
    "   https://en.wikipedia.org/wiki/Margherita_Hut\n\n"
)


@pytest.fixture
def v4_python(tmp_path, monkeypatch):
    """A stand-in side-venv interpreter: the parent only checks it exists (the child it
    runs is faked in these tests)."""
    python = tmp_path / "v4python"
    python.write_text("")
    monkeypatch.setenv(bfcl.PYTHON_ENV, str(python))
    return str(python)


def test_registered_with_suite_metric():
    cls = get("bfcl-v4")
    assert cls is bfcl.BFCLv4
    assert cls.metric == "overall_accuracy accuracy"
    # The harness is in the side venv: no job-venv extra, and results.json reads its
    # versions from details.harness_versions instead of the job venv.
    assert cls.extra == "" and cls.harness_packages == ()
    assert cls.dataset.startswith("https://pypi.org/") and cls.dataset_revision.startswith("sha256:")


def test_child_imports_only_stdlib_at_module_level():
    """The child runs under the side venv's python -I: it must not import
    granite_evals (or anything the side venv lacks) at module level."""
    tree = ast.parse(Path(bfcl_v4_child.__file__).read_text())
    top = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            top.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            top.add((node.module or "").split(".")[0])
    assert top <= {"__future__", "json", "logging", "os", "re", "shutil", "sys", "pathlib", "types", "typing"}, top


def test_the_child_finds_mcp_search_beside_itself():
    """The web-search client ships one directory up from the child, in the assembled
    source tree; granite_evals is never installed into the side venv. Only that one
    file is loaded: the tree's other modules (registry, data, ...) do not become
    top-level names that could shadow a side-venv package."""
    code = ("import sys; sys.path.insert(0, %r)\n"
            "import bfcl_v4_child as c\n"
            "m = c.mcp_search()\n"
            "import importlib.util\n"
            "print(m.__name__, m.SEARCH_TOOL, importlib.util.find_spec('registry') is None)\n"
            ) % str(Path(bfcl_v4_child.__file__).parent)
    out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.split() == ["mcp_search", "google_pse_search", "True"]


def test_parse_search_text_maps_to_bfcl_shape():
    hits = parse_search_text(SEARCH_TEXT)
    assert hits == [
        {
            "title": "List of tallest buildings in Europe - Wikipedia",
            "href": "https://en.wikipedia.org/wiki/List_of_tallest_buildings_in_Europe",
            "body": "The Lakhta Center in Saint Petersburg is the tallest skyscraper in Europe. As of 2026, ...",
        },
        {"title": "Margherita Hut - Wikipedia", "href": "https://en.wikipedia.org/wiki/Margherita_Hut", "body": ""},
    ]
    assert parse_search_text("Found 0 results for: zzz\n\n") == []


def test_select_ids_first_n_per_category_with_memory_prereqs():
    entries = {
        "simple_python": [{"id": f"simple_python_{i}"} for i in range(5)],
        "memory_kv": [
            {"id": "memory_kv_prereq_0-a-0", "depends_on": []},
            {"id": "memory_kv_prereq_1-a-1", "depends_on": ["memory_kv_prereq_0-a-0"]},
            {"id": "memory_kv_prereq_2-b-0", "depends_on": []},
            {"id": "memory_kv_0-a-0", "depends_on": ["memory_kv_prereq_0-a-0", "memory_kv_prereq_1-a-1"]},
            {"id": "memory_kv_1-b-0", "depends_on": ["memory_kv_prereq_2-b-0"]},
        ],
    }
    ids = select_ids(entries, 1)
    assert ids["simple_python"] == ["simple_python_0"]
    assert ids["memory_kv"] == ["memory_kv_prereq_0-a-0", "memory_kv_prereq_1-a-1", "memory_kv_0-a-0"]
    full = select_ids(entries, None)
    assert len(full["memory_kv"]) == 5 and len(full["simple_python"]) == 5


def test_prune_infra_errors_keeps_model_failures(tmp_path):
    f = tmp_path / "BFCL_v4_simple_python_result.json"
    lines = [
        {"id": "a", "result": [{"f": "{}"}]},
        {"id": "b", "result": "Error during inference: Connection error."},
        {"id": "c", "result": "Error during inference: Expecting value: line 1 column 1"},
    ]
    f.write_text("".join(json.dumps(x) + "\n" for x in lines))
    assert prune_infra_errors(f) == 1
    assert [json.loads(x)["id"] for x in f.read_text().splitlines()] == ["a", "c"]
    assert prune_infra_errors(tmp_path / "missing.json") == 0


def test_an_over_length_prompt_is_a_model_failure_not_infra():
    """vLLM 0.27.1 rejects a prompt longer than the context with a 400 (its /tokenize
    does not: TokenizeParams has no max_total_tokens). That rejection is scored as the
    entry's (wrong) answer, as BFCL's prompt mode does, not retried forever."""
    err = ("Error during inference: Error code: 400 - {'object': 'error', 'message': \"This model's maximum "
           "context length is 32768 tokens. However, you requested 4096 output tokens and your prompt contains "
           "31000 input tokens\", 'type': 'BadRequestError', 'code': 400}")
    assert not is_infra_error({"id": "x", "result": err})
    assert is_infra_error({"id": "x", "result": "Error during inference: Error code: 503 - overloaded"})


def test_read_overall_and_category_scores(tmp_path):
    csv_path = tmp_path / "data_overall.csv"
    cols = ["Rank", "Overall Acc", "Model", *bfcl.OVERALL_GROUPS.values()]
    vals = ["1", "52.41%", "m", "80.00%", "70.00%", "30.00%", "N/A", "10.00%", "90.00%", "85.00%"]
    csv_path.write_text(",".join(cols) + "\n" + ",".join(vals) + "\n")
    overall = bfcl.read_overall(csv_path)
    assert overall["overall"] == pytest.approx(0.5241)
    assert overall["groups"]["web_search"] is None and overall["groups"]["memory"] == pytest.approx(0.1)

    d = tmp_path / "score" / "granite-fc" / "agentic" / "memory" / "kv"
    d.mkdir(parents=True)
    (d / "BFCL_v4_memory_kv_score.json").write_text(
        json.dumps({"accuracy": 0.5, "correct_count": 1, "total_count": 2}) + "\n" + json.dumps({"id": "x"}) + "\n"
    )
    scores = bfcl.read_category_scores(tmp_path / "score" / "granite-fc")
    assert scores == {"memory_kv": {"accuracy": 0.5, "correct_count": 1, "total_count": 2}}


def _mcp_transport(log, *, throttle_first=0, sse=False):
    state = {"throttled": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        log.append((body.get("method"), request.headers.get("mcp-session-id")))
        if body["method"] == "initialize":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {}},
                                  headers={"mcp-session-id": "s1"})
        if body["method"] == "notifications/initialized":
            return httpx.Response(202)
        assert request.headers["mcp-session-id"] == "s1"
        assert body["params"] == {"name": "google_pse_search",
                                  "arguments": {"query": "q", "num_results": 3}}
        if state["throttled"] < throttle_first:
            state["throttled"] += 1
            return httpx.Response(429, text="slow down")
        msg = {"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": SEARCH_TEXT}]}}
        if sse:
            return httpx.Response(200, text=f"event: message\ndata: {json.dumps(msg)}\n\n",
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=msg)

    return httpx.MockTransport(handler)


@pytest.mark.parametrize("sse", [False, True])
def test_mcp_search_handshake_and_retry(sse, monkeypatch):
    import granite_evals.mcp_search as mcp_search

    monkeypatch.setattr(mcp_search.time, "sleep", lambda s: None)
    log = []
    s = MCPSearch("http://mcp/mcp", client=httpx.Client(transport=_mcp_transport(log, throttle_first=2, sse=sse)))
    hits = s.search("q", 3)
    assert len(hits) == 2 and hits[0]["href"].startswith("https://en.wikipedia.org/")
    assert log[0] == ("initialize", None) and log[1] == ("notifications/initialized", "s1")
    assert s.stats["throttled"] == 2 and s.stats["errors"] == 0
    s.search("q", 3)  # the session is reused
    assert sum(1 for m, _ in log if m == "initialize") == 1


def test_search_engine_query_replacement_shape(monkeypatch):
    class FakeSearch:
        def __init__(self):
            self.calls = []

        def search(self, query, n):
            self.calls.append((query, n))
            return parse_search_text(SEARCH_TEXT)

    class API:
        show_snippet = True

    fake = FakeSearch()
    query = bfcl_v4_child.make_search_engine_query(fake)
    api = API()
    assert query(api, "q", max_results=50, region="de-de") == parse_search_text(SEARCH_TEXT)
    assert fake.calls == [("q", 10)]  # the MCP tool caps num_results at 10
    api.show_snippet = False
    assert query(api, "q", max_results=1) == [{"title": "List of tallest buildings in Europe - Wikipedia",
                                               "href": "https://en.wikipedia.org/wiki/List_of_tallest_buildings_in_Europe"}]

    class Broken:
        def search(self, query, n):
            raise RuntimeError("down")

    assert "error" in bfcl_v4_child.make_search_engine_query(Broken())(api, "q")


def test_mcp_search_gives_up_with_error(monkeypatch):
    import granite_evals.mcp_search as mcp_search

    monkeypatch.setattr(mcp_search.time, "sleep", lambda s: None)
    transport = httpx.MockTransport(lambda r: httpx.Response(503))
    s = MCPSearch("http://mcp/mcp", client=httpx.Client(transport=transport), max_attempts=3)
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        s.search("q", 3)
    assert s.stats["errors"] == 1


# -- memory_vector ------------------------------------------------------------


@pytest.mark.parametrize("categories", [
    ["memory_vector"],
    ["simple_python", "memory_vector"],
    ["all_scoring", "memory_vector"],
])
def test_memory_vector_selected_explicitly_is_refused(categories):
    """The category's embedding backend is not in the side venv; naming it fails at
    selection, before any inference, with the reason."""
    with pytest.raises(SystemExit, match="memory_vector is not available: its embedding backend "
                                         r"\(sentence-transformers, faiss-cpu\) is not installed"):
        refuse_memory_vector(categories)


@pytest.mark.parametrize("categories", [["all_scoring"], ["all"], ["memory"], ["agentic"],
                                        ["memory_kv", "memory_rec_sum"], ["simple_python"]])
def test_collections_that_expand_to_memory_vector_are_not_refused(categories):
    """Only an explicit selection is refused; a collection keeps the silent EXCLUDED_CATEGORIES
    filter, as the reference run (21/22 categories) does."""
    refuse_memory_vector(categories)
    assert "memory_vector" in EXCLUDED_CATEGORIES


def test_the_parent_refuses_memory_vector_before_the_child_runs(tmp_path, monkeypatch, v4_python):
    """--option categories=...memory_vector fails before the child process starts (no
    inference, no run dir side effects beyond its creation)."""
    monkeypatch.setattr(bfcl.subprocess, "run", lambda *a, **k: pytest.fail("the child must not run"))
    cfg = RunConfig(model="m", output_dir=tmp_path, options={"categories": "simple_python,memory_vector"})
    with pytest.raises(SystemExit, match="memory_vector is not available"):
        bfcl.BFCLv4(cfg).run("http://srv/v1", "m")


# -- generate / score phases ---------------------------------------------------


def _write_results(root, ids):
    d = root / "result" / bfcl.REGISTRY_NAME / "non_live"
    d.mkdir(parents=True, exist_ok=True)
    (d / "BFCL_v4_simple_python_result.json").write_text(
        "".join(json.dumps({"id": i, "result": [{"f": "{}"}]}) + "\n" for i in ids))


def _fake_child(tmp_path, seen, *, results=("simple_python_0", "simple_python_1")):
    """The BFCL child by phase: generate writes ids and results, score writes scores
    (or exits MISSING_EXIT when a selected id has no result), as child_main does."""

    def run(cmd, env, check):
        root = tmp_path / "out" / "bfcl"
        cfg = json.loads((root / bfcl.CHILD_CONFIG).read_text())
        seen.append((cmd, cfg["phase"], env.get("OPENAI_BASE_URL")))
        (root / bfcl.TEST_IDS_FILE).write_text(json.dumps(
            {"simple_python": ["simple_python_0", "simple_python_1"], "memory_kv": ["memory_kv_prereq_0-a-0"]}))
        (root / bfcl_v4_child.HARNESS_VERSIONS).write_text(json.dumps({"bfcl-eval": bfcl.HARNESS_VERSION}))
        code = 0
        if cfg["phase"] in ("all", "generate"):
            _write_results(root, results)
            (root / bfcl.SEARCH_STATS).write_text(json.dumps({"calls": 4}))
        if cfg["phase"] == "score" and missing_results(root):
            code = bfcl.MISSING_EXIT
        elif cfg["phase"] in ("all", "score"):
            d = root / "score" / bfcl.REGISTRY_NAME / "non_live"
            d.mkdir(parents=True, exist_ok=True)
            (d / "BFCL_v4_simple_python_score.json").write_text(
                json.dumps({"accuracy": 0.5, "correct_count": 1, "total_count": 2}) + "\n")
            cols = ["Rank", "Overall Acc", "Model", *bfcl.OVERALL_GROUPS.values()]
            (root / "score" / "data_overall.csv").write_text(
                ",".join(cols) + "\n" + ",".join(["1", "5.00%", "m"] + ["N/A"] * 7) + "\n")
        return type("P", (), {"returncode": code})()

    return run


def test_run_collects_child_results(tmp_path, monkeypatch, v4_python):
    """run(): the child is faked; results come from BFCL's score files."""
    cmds = []

    def fake_child(cmd, env, check):
        cmds.append(cmd)
        root = tmp_path / "out" / "bfcl"
        cfg = json.loads((root / bfcl.CHILD_CONFIG).read_text())
        assert cfg["sampling"] == {"temperature": 0.5} and cfg["limit"] == 3
        assert env["OPENAI_BASE_URL"] == "http://srv/v1" and env["BFCL_PROJECT_ROOT"] == str(root)
        d = root / "score" / bfcl.REGISTRY_NAME / "non_live"
        d.mkdir(parents=True)
        (d / "BFCL_v4_simple_python_score.json").write_text(
            json.dumps({"accuracy": 2 / 3, "correct_count": 2, "total_count": 3}) + "\n")
        cols = ["Rank", "Overall Acc", "Model", *bfcl.OVERALL_GROUPS.values()]
        (root / "score" / "data_overall.csv").write_text(
            ",".join(cols) + "\n" + ",".join(["N/A", "12.34%", "m"] + ["N/A"] * 7) + "\n")
        (root / bfcl.SEARCH_STATS).write_text(json.dumps({"calls": 0}))

        class P:
            returncode = 0

        return P()

    monkeypatch.setattr(bfcl.subprocess, "run", fake_child)
    b = bfcl.BFCLv4(RunConfig(model="m", output_dir=tmp_path / "out", limit=3, options={"temperature": "0.5"}))
    out = b.run("http://srv/v1", "m")
    assert cmds == [[v4_python, "-I", str(bfcl.CHILD), str(tmp_path / "out" / "bfcl" / bfcl.CHILD_CONFIG)]]
    assert out["value"] == pytest.approx(0.1234) and out["n"] == 3
    pak = {"k": 1, "pass_at_1": pytest.approx(0.1234), "pass_at_k": pytest.approx(0.1234), "n": 3}
    assert out["pass_at_k"] == {**pak, "how": "BFCL Overall Acc, one sample"}
    assert out["web_search_backend"]["url"] == bfcl.DEFAULT_SEARCH_MCP_URL
    assert out["per_category"]["simple_python"]["correct_count"] == 2


def test_missing_results_ignores_memory_prereqs(tmp_path):
    root = tmp_path / "bfcl"
    root.mkdir()
    (root / bfcl.TEST_IDS_FILE).write_text(json.dumps(
        {"simple_python": ["simple_python_0", "simple_python_1"], "memory_kv": ["memory_kv_prereq_0-a-0"]}))
    assert scored_ids(root) == ["simple_python_0", "simple_python_1"]
    assert missing_results(root) == ["simple_python_0", "simple_python_1"]
    _write_results(root, ["simple_python_1"])
    assert missing_results(root) == ["simple_python_0"]


def test_generate_then_score(tmp_path, monkeypatch, v4_python):
    seen = []
    monkeypatch.setattr(bfcl.subprocess, "run", _fake_child(tmp_path, seen))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    (tmp_path / "out").mkdir()  # the step's bfcl_serving records its decision here
    (tmp_path / "out" / bfcl.FC_BUDGET_FILE).write_text(json.dumps({"fc_budget": "16384:step-default"}))
    gen = bfcl.BFCLv4(RunConfig(model="m", output_dir=tmp_path / "out", limit=2, phase="generate")).run("http://srv/v1", "m")
    assert "value" not in gen and (gen["n"], gen["missing"]) == (2, 0) and gen["web_search"] == {"calls": 4}
    assert "max_tokens" not in gen  # fc_budget.json is the record; generation.json does not repeat it
    assert gen["entries_failed_by_category"] == {}
    assert gen["harness_versions"] == {"bfcl-eval": bfcl.HARNESS_VERSION}  # the side venv's, via the child
    assert not (tmp_path / "out" / "bfcl" / "score").exists()
    out = bfcl.BFCLv4(RunConfig(model="m", output_dir=tmp_path / "out", limit=2, phase="score")).run("", "m")
    # score: no endpoint in the child's environment; the search stats are generation's
    child = [v4_python, "-I", str(bfcl.CHILD), str(tmp_path / "out" / "bfcl" / bfcl.CHILD_CONFIG)]
    assert seen == [(child, "generate", "http://srv/v1"), (child, "score", None)]
    assert out["value"] == pytest.approx(0.05) and out["n"] == 2
    assert out["web_search_backend"]["calls"] == 4
    assert out["harness_versions"] == {"bfcl-eval": bfcl.HARNESS_VERSION}
    assert out["max_tokens"]["cap"] == 16384 and "served default" in out["max_tokens"]["source"]


def test_score_with_a_missing_generation_fails(tmp_path, monkeypatch, v4_python):
    monkeypatch.setattr(bfcl.subprocess, "run", _fake_child(tmp_path, [], results=["simple_python_1"]))
    gen = bfcl.BFCLv4(RunConfig(model="m", output_dir=tmp_path / "out", limit=2, phase="generate")).run("http://s", "m")
    assert (gen["n"], gen["missing"]) == (1, 1)
    with pytest.raises(RuntimeError, match="no generation for 1 test ids .first: simple_python_0"):
        bfcl.BFCLv4(RunConfig(model="m", output_dir=tmp_path / "out", limit=2, phase="score")).run("", "m")


def test_needs_the_side_venv(tmp_path, monkeypatch):
    monkeypatch.setenv(bfcl.PYTHON_ENV, str(tmp_path / "nope"))
    with pytest.raises(SystemExit, match="no BFCL v4 interpreter"):
        bfcl.BFCLv4(RunConfig(model="m", output_dir=tmp_path)).run("http://s", "m")


@pytest.mark.parametrize("name,shown", [("m", "m (FC granite)"), ("m,x", "m x (FC granite)"), ('"ab', " ab (FC granite)")])
def test_display_name_has_no_csv_unsafe_character(name, shown):
    assert display_name({"served_model_name": name}) == shown
    assert display_name({"served_model_name": "a,b"}) == "a b (FC granite)"
    assert display_name({"served_model_name": 'a"b\r\nc'}) == "a b  c (FC granite)"


INFRA = "Error during inference: Connection error."


def test_infra_error_ids_counts_selected_entries_and_memory_prereqs(tmp_path):
    root = tmp_path / "bfcl"
    (root / "result" / bfcl.REGISTRY_NAME / "agentic" / "memory" / "kv").mkdir(parents=True)
    (root / bfcl.TEST_IDS_FILE).write_text(json.dumps(
        {"simple_python": ["simple_python_0", "simple_python_1"], "memory_kv": ["memory_kv_prereq_0-a-0"]}))
    d = root / "result" / bfcl.REGISTRY_NAME / "non_live"
    d.mkdir(parents=True)
    (d / "BFCL_v4_simple_python_result.json").write_text("".join(json.dumps(r) + "\n" for r in (
        {"id": "simple_python_0", "result": INFRA},
        {"id": "simple_python_1", "result": "Error during inference: bad JSON"},  # a model failure: scored
        {"id": "simple_python_7", "result": INFRA},  # not selected by this run's --limit
    )))
    (root / "result" / bfcl.REGISTRY_NAME / "agentic" / "memory" / "kv" / "BFCL_v4_memory_kv_prereq_result.json"
     ).write_text(json.dumps({"id": "memory_kv_prereq_0-a-0", "result": INFRA}) + "\n")
    assert bfcl_v4_child.infra_error_ids(root) == ["memory_kv_prereq_0-a-0", "simple_python_0"]


@pytest.mark.parametrize("phase, what", [("generate", "generation incomplete"), ("score", "refusing to score")])
def test_infra_errors_fail_the_phase(tmp_path, monkeypatch, v4_python, phase, what):
    root = tmp_path / "out" / "bfcl"

    def run(cmd, env, check):
        (root / bfcl.TEST_IDS_FILE).write_text(json.dumps({"simple_python": ["simple_python_0"]}))
        d = root / "result" / bfcl.REGISTRY_NAME / "non_live"
        d.mkdir(parents=True, exist_ok=True)
        (d / "BFCL_v4_simple_python_result.json").write_text(json.dumps({"id": "simple_python_0", "result": INFRA}) + "\n")
        return type("P", (), {"returncode": bfcl.INFRA_EXIT})()

    monkeypatch.setattr(bfcl.subprocess, "run", run)
    with pytest.raises(SystemExit, match=f"{what}: bfcl-v4: entries_failed 1/1 is above the allowed fraction 0.05") as err:
        bfcl.BFCLv4(RunConfig(model="m", output_dir=tmp_path / "out", phase=phase)).run("http://s", "m")
    msg = str(err.value)
    assert "(first: simple_python_0)" in msg
    # The recovery that works: a failed generate target is retried by the build; a
    # score-only refusal needs a new build, since a retry or restart reuses the
    # generate target that succeeded (target reuse only searches the same build).
    if phase == "score":
        assert "Start a new build (gb build start) with a new RUN_NAME" in msg and "`gb build restart`" in msg
        assert "Same artifact URI found" in msg  # why the same RUN_NAME does not work
        # No max_failed_frac shortcut: it is fixed per build, and the new build regenerates in full.
        assert "max_failed_frac" not in msg
    else:
        assert "A retry of this generate target" in msg
        # A failed generate registered no artifact, so a new build may keep the RUN_NAME.
        assert ("start a new build with the same RUN_NAME and a higher max_failed_frac (now 0.05; it is "
                "fixed when a build starts): its generate resumes in this output dir") in msg


def test_failure_rule_is_failure_policys():
    """The children choose their exit by failure_policy's own rule (v4's here, v3's copy
    in test_bfcl_v3): fail exactly when failure_policy would."""
    from granite_evals.registry import failure_policy

    for failed in range(0, 7):
        for total in (0, 1, 5, 20, 100):
            for frac in (0.0, 0.05, 0.2, 1.0):
                try:
                    failure_policy("b", "entries", failed, total, frac)
                    raises = False
                except SystemExit:
                    raises = True
                assert over_failure_limit(failed, total, frac) == raises, (failed, total, frac)


def _ids(root, ids):
    root.mkdir(parents=True, exist_ok=True)
    (root / bfcl.TEST_IDS_FILE).write_text(json.dumps(ids))


def test_failed_entries_memory_prereq_fails_its_category(tmp_path):
    root = tmp_path / "bfcl"
    _ids(root, {"simple_python": ["simple_python_0", "simple_python_1"],
                "memory_kv": ["memory_kv_prereq_0-a-0", "memory_kv_0", "memory_kv_1"]})
    d = root / "result" / bfcl.REGISTRY_NAME / "agentic" / "memory" / "kv"
    d.mkdir(parents=True)
    (d / "BFCL_v4_memory_kv_prereq_result.json").write_text(json.dumps({"id": "memory_kv_prereq_0-a-0", "result": INFRA}) + "\n")
    # A prereq failure fails every scored entry of its category (they replay its state).
    assert bfcl_v4_child.failed_entries(root) == (["memory_kv_0", "memory_kv_1"], 4, {"simple_python": (0, 2), "memory_kv": (2, 2)})


def test_check_failures_fails_a_category_left_empty_under_the_fraction(tmp_path):
    root = tmp_path / "bfcl"
    _ids(root, {"simple_python": [f"simple_python_{i}" for i in range(50)], "simple_java": ["simple_java_0"]})
    d = root / "result" / bfcl.REGISTRY_NAME / "non_live"
    d.mkdir(parents=True)
    (d / "BFCL_v4_simple_java_result.json").write_text(json.dumps({"id": "simple_java_0", "result": INFRA}) + "\n")
    for frac in (0.05, 1.0):  # 1/51 is under either fraction, but simple_java has nothing left to score
        with pytest.raises(SystemExit) as err:
            check_failures("bfcl-v4", root, frac)
        assert err.value.code == bfcl.INFRA_EXIT
    # The same one failure in a category that keeps others is left out, not fatal.
    (d / "BFCL_v4_simple_java_result.json").unlink()
    (d / "BFCL_v4_simple_python_result.json").write_text(json.dumps({"id": "simple_python_0", "result": INFRA}) + "\n")
    assert check_failures("bfcl-v4", root, 0.05) == {"simple_python_0"}


def test_the_refusal_names_the_category_over_its_bound():
    """live_parallel's one failure is allowed; the message must name simple_python's 2/20."""
    by_cat = {"live_parallel": (1, 16), "simple_python": (2, 20), "multiple": (0, 1000)}
    msg = str(bfcl.infra_failure("bfcl-v4", ["live_parallel_0", "simple_python_0", "simple_python_1"], 1036,
                                 by_cat, 0.05, False))
    assert "bfcl-v4 simple_python: entries_failed 2/20" in msg and "live_parallel: entries_failed" not in msg


def test_one_category_above_the_fraction_fails_under_the_overall_one(tmp_path):
    """2 of 20 live_simple entries failed (10%) next to 200 clean ones: 2/220 is under
    0.05 overall, but the category is above it (tau's per-domain rule)."""
    root = tmp_path / "bfcl"
    _ids(root, {"simple_python": [f"simple_python_{i}" for i in range(200)],
                "live_simple": [f"live_simple_{i}" for i in range(20)]})
    d = root / "result" / bfcl.REGISTRY_NAME / "live"
    d.mkdir(parents=True)
    (d / "BFCL_v4_live_simple_result.json").write_text(
        "".join(json.dumps({"id": f"live_simple_{i}", "result": INFRA}) + "\n" for i in range(2)))
    assert over_limit_categories(bfcl_v4_child.failed_entries(root)[2], 0.05) == ["live_simple"]
    with pytest.raises(SystemExit) as err:
        check_failures("bfcl-v4", root, 0.05)
    assert err.value.code == bfcl.INFRA_EXIT
    assert check_failures("bfcl-v4", root, 0.1) == {"live_simple_0", "live_simple_1"}  # 10% is not above 0.1
    msg = str(bfcl.infra_failure("bfcl-v4", ["live_simple_0", "live_simple_1"], 220,
                                 bfcl_v4_child.failed_entries(root)[2], 0.05, False))
    assert "bfcl-v4 live_simple: entries_failed 2/20 is above the allowed fraction 0.05" in msg


def test_max_failed_frac_option_reaches_the_child(tmp_path, monkeypatch, v4_python):
    cfgs = []
    real = _fake_child(tmp_path, [])

    def run(cmd, env, check):
        cfgs.append(json.loads((tmp_path / "out" / "bfcl" / bfcl.CHILD_CONFIG).read_text()))
        return real(cmd, env, check)

    monkeypatch.setattr(bfcl.subprocess, "run", run)
    out = bfcl.BFCLv4(RunConfig(model="m", output_dir=tmp_path / "out", limit=2, phase="generate")).run("http://s", "m")
    bfcl.BFCLv4(RunConfig(model="m", output_dir=tmp_path / "out", limit=2, phase="generate",
                          options={"max_failed_frac": "0.5"})).run("http://s", "m")
    assert [c["max_failed_frac"] for c in cfgs] == [0.05, 0.5]
    assert (out["entries_failed"], out["entries_total"], out["incomplete"]) == (0, 2, False)


@pytest.mark.parametrize("row", [["1", "5.00%", "m (FC, x)"] + ["N/A"] * 7, ["1", "5.00%"]], ids=["too-many", "too-few"])
def test_read_overall_refuses_a_shifted_row(tmp_path, row):
    cols = ["Rank", "Overall Acc", "Model", *bfcl.OVERALL_GROUPS.values()]
    path = tmp_path / "data_overall.csv"
    path.write_text(",".join(cols) + "\n" + ",".join(row) + "\n")
    with pytest.raises(RuntimeError, match="more or fewer cells than columns"):
        bfcl.read_overall(path)


def test_repeats_unsupported(tmp_path):
    b = bfcl.BFCLv4(RunConfig(model="m", output_dir=tmp_path, repeats=2))
    with pytest.raises(SystemExit, match="single-run metric"):
        b.run("http://srv/v1", "m")


# -- the real child, in the side venv ------------------------------------------------


def _v4(code: str, root: Path) -> str:
    env = {**os.environ, "BFCL_PROJECT_ROOT": str(root), "OPENAI_API_KEY": "EMPTY",
           "OPENAI_BASE_URL": "http://127.0.0.1:9/v1"}
    return subprocess.run([V4_PYTHON, "-I", "-c", code], env=env, check=True, capture_output=True, text=True).stdout


def _child(root, phase, categories, base_url=None):
    cfg = {"served_model_name": "m", "categories": categories, "limit": 1, "num_threads": 1, "sampling": {},
           "search_mcp_url": "http://127.0.0.1:9/mcp", "include_input_log": False, "phase": phase}
    root.mkdir(exist_ok=True)
    (root / bfcl.CHILD_CONFIG).write_text(json.dumps(cfg))
    env = {**os.environ, "BFCL_PROJECT_ROOT": str(root), "OPENAI_API_KEY": "EMPTY",
           **({"OPENAI_BASE_URL": base_url} if base_url else {})}
    return subprocess.run([V4_PYTHON, "-I", str(bfcl.CHILD), str(root / bfcl.CHILD_CONFIG)],
                          env=env, capture_output=True, text=True, check=False)


@needs_v4_venv
def test_handler_sends_only_configured_sampling(tmp_path):
    """The FC handler in the side venv: the served name, and sampling only when set."""
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import json, bfcl_v4_child as c\n"
        "sent = {}\n"
        "H = c._make_handler(%s, {'done': 0, 'total': 0})\n"
        "h = H(model_name='served', temperature=0.001, registry_name='granite-fc', is_fc_model=True)\n"
        "h.generate_with_backoff = lambda **kw: sent.update(kw) or ('resp', 0.1)\n"
        "h._query_FC({'message': [{'role': 'user', 'content': 'hi'}], 'tools': []})\n"
        "print(json.dumps(sent))\n"
    )
    src = str(Path(bfcl_v4_child.__file__).parent)
    assert json.loads(_v4(code % (src, "{}"), tmp_path)) == {
        "messages": [{"role": "user", "content": "hi"}], "model": "served"}
    sent = json.loads(_v4(code % (src, "{'temperature': 0.7, 'max_tokens': 100}"), tmp_path))
    assert sent["temperature"] == 0.7 and sent["max_tokens"] == 100 and sent["model"] == "served"


@needs_v4_venv
def test_handler_strips_reasoning_from_history(tmp_path):
    code = (
        "import sys; sys.path.insert(0, %r)\n"
        "import json, bfcl_v4_child as c\n"
        "from openai.types.chat import ChatCompletion\n"
        "resp = ChatCompletion.model_validate({\n"
        "    'id': 'x', 'object': 'chat.completion', 'created': 0, 'model': 'm',\n"
        "    'choices': [{'index': 0, 'finish_reason': 'tool_calls', 'message': {\n"
        "        'role': 'assistant', 'content': None, 'reasoning': 'think',\n"
        "        'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'f', 'arguments': '{\\\"a\\\": 1}'}}]}}],\n"
        "    'usage': {'prompt_tokens': 1, 'completion_tokens': 2, 'total_tokens': 3},\n"
        "})\n"
        "h = c._make_handler({}, {'done': 0, 'total': 0})(model_name='m', temperature=0,\n"
        "                                                 registry_name='granite-fc', is_fc_model=True)\n"
        "data = h._parse_query_response_FC(resp)\n"
        "print(json.dumps({'responses': data['model_responses'], 'reasoning': data.get('reasoning_content'),\n"
        "                  'history': data['model_responses_message_for_chat_history']}))\n"
    )
    out = json.loads(_v4(code % str(Path(bfcl_v4_child.__file__).parent), tmp_path))
    assert out["responses"] == [{"f": "{\"a\": 1}"}]
    assert out["reasoning"] == "think"
    hist = out["history"]
    assert hist["role"] == "assistant" and "reasoning" not in hist and hist["tool_calls"][0]["id"] == "c1"


@needs_v4_venv
def test_web_search_patch_target_exists(tmp_path):
    """The pinned release still has the attribute the child patches."""
    code = (
        "import inspect, json\n"
        "from bfcl_eval.eval_checker.multi_turn_eval.func_source_code.web_search import WebSearchAPI\n"
        "print(json.dumps(list(inspect.signature(WebSearchAPI.search_engine_query).parameters)))\n"
    )
    assert json.loads(_v4(code, tmp_path)) == ["self", "keywords", "max_results", "region"]


@needs_v4_venv
@pytest.mark.parametrize("name,shown", [("m", "m (FC granite)"), ("m,x", "m x (FC granite)"), ('"ab', " ab (FC granite)")])
def test_child_score_phase_evaluates_saved_results_only(tmp_path, name, shown):
    """The real child in the score phase: no search, no generation, BFCL's evaluation
    on the saved result file (endpoint and search server unreachable: never called),
    and the side venv's harness versions recorded. A subprocess, as in a run."""
    root = tmp_path / "bfcl"
    cfg = {"served_model_name": name, "categories": ["simple_python"], "limit": 1, "num_threads": 1,
           "sampling": {}, "search_mcp_url": "http://127.0.0.1:9/mcp", "include_input_log": False, "phase": "score"}
    root.mkdir(exist_ok=True)
    (root / bfcl.CHILD_CONFIG).write_text(json.dumps(cfg))
    child = [V4_PYTHON, "-I", str(bfcl.CHILD), str(root / bfcl.CHILD_CONFIG)]
    env = {**os.environ, "BFCL_PROJECT_ROOT": str(root), "OPENAI_API_KEY": "EMPTY"}
    assert subprocess.run(child, env=env, check=False).returncode == bfcl.MISSING_EXIT
    _write_results(root, ["simple_python_0"])
    subprocess.run(child, env=env, check=True)
    assert bfcl.read_category_scores(root / "score" / bfcl.REGISTRY_NAME)["simple_python"]["total_count"] == 1
    # The groups parse at their own columns: no category of the live group ran, which
    # BFCL reports as 0.00%, not N/A (a shifted row would read the previous column's N/A).
    assert bfcl.read_overall(root / "score" / "data_overall.csv")["groups"]["live"] == 0.0
    # A comma or a quote in served_model_name reaches BFCL's unquoted CSV only through display_name.
    with (root / "score" / "data_overall.csv").open(newline="") as f:
        assert [r["Model"] for r in csv.DictReader(f)] == [shown]
    versions = json.loads((root / bfcl_v4_child.HARNESS_VERSIONS).read_text())
    assert versions["bfcl-eval"] == bfcl.HARNESS_VERSION  # from the side venv, not the job venv


@needs_v4_venv
def test_child_refuses_memory_vector(tmp_path):
    """The child, invoked directly, refuses an explicitly selected memory_vector too
    (a collection keeps the silent filter): the category's backend is not installed."""
    root = tmp_path / "bfcl"
    proc = _child(root, "score", ["memory_vector"])
    assert proc.returncode != 0 and "memory_vector is not available" in proc.stderr, proc.stderr[-2000:]
    assert not (root / "score").exists()
    proc = _child(tmp_path / "bfcl-all", "score", ["all_scoring"])
    assert proc.returncode == bfcl.MISSING_EXIT  # the collection ran (nothing generated yet)
    # and its selection excludes memory_vector, as the reference run's does
    assert "memory_vector" not in json.loads((tmp_path / "bfcl-all" / bfcl.TEST_IDS_FILE).read_text())


@needs_v4_venv
def test_child_infra_errors_fail_generate_and_score(tmp_path):
    """The real child: an unreachable endpoint fails generate instead of handing
    the errors to a score phase, and the score phase refuses them."""
    root = tmp_path / "bfcl"
    proc = _child(root, "generate", ["simple_python"], _closed_port_url())
    assert proc.returncode == bfcl.INFRA_EXIT, proc.stderr[-2000:]
    assert "1/1 entries hit infrastructure errors (first: simple_python_0)" in proc.stdout
    assert bfcl_v4_child.infra_error_ids(root) == ["simple_python_0"]
    assert _child(root, "score", ["simple_python"]).returncode == bfcl.INFRA_EXIT
    assert not list((root / "score").rglob("*_score.json"))


@needs_v4_venv
def test_child_regenerates_a_memory_category_with_infra_errors(tmp_path):
    """Memory prereq chains are never partly regenerated: an infrastructure error
    anywhere in a memory category drops its results, prereqs and snapshot."""
    root = tmp_path / "bfcl"
    d = root / "result" / bfcl.REGISTRY_NAME / "agentic" / "memory" / "kv"
    d.mkdir(parents=True)
    # Stale records that the regeneration cannot write again: both files must be dropped,
    # not kept (BFCL would skip the ids they hold) or appended to.
    prereq, scored = d / "BFCL_v4_memory_kv_prereq_result.json", d / "BFCL_v4_memory_kv_result.json"
    prereq.write_text(json.dumps({"id": "memory_kv_prereq_0-a-0", "result": INFRA + " STALE-PREREQ"}) + "\n")
    scored.write_text(json.dumps({"id": "memory_kv_0", "result": [{"stale_scored": "{}"}]}) + "\n")
    # Where BFCL's memory backend keeps a category's state (memory_api_metaclass:
    # result/<model>/<category dir>/memory_snapshot), not BFCL's own overwrite path.
    snapshot = d / "memory_snapshot"
    snapshot.mkdir(parents=True)
    (snapshot / "stale-marker").write_text("")
    proc = _child(root, "generate", ["memory_kv"], _closed_port_url())
    assert "memory_kv: regenerating the category, 1 entries hit infrastructure errors" in proc.stdout, proc.stderr[-2000:]
    assert not (snapshot / "stale-marker").exists()
    for path, stale in ((prereq, "STALE-PREREQ"), (scored, "stale_scored")):
        assert not path.exists() or stale not in path.read_text(), path.name
    assert prereq.exists() and '"memory_kv_prereq_' in prereq.read_text()  # regenerated, not just dropped
    assert proc.returncode == bfcl.INFRA_EXIT  # the endpoint is still down: the regenerated chain failed again


def _closed_port_url():
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}/v1"


def _real_v4_sizes(root: Path) -> dict[str, list[str]]:
    """The real v4 category sizes, read in the side venv (bfcl_eval lives there)."""
    code = (
        "import json\n"
        "from bfcl_eval.utils import load_dataset_entry, parse_test_category_argument\n"
        "cats = [c for c in parse_test_category_argument(['all_scoring']) if c not in %r]\n"
        "print(json.dumps({c: [e['id'] for e in load_dataset_entry(c) if 'prereq' not in e['id']] for c in cats}))\n"
    ) % sorted(EXCLUDED_CATEGORIES)
    return json.loads(_v4(code, root))


@needs_v4_venv
def test_a_full_run_tolerates_one_failure_in_any_category(tmp_path):
    """A full v4 run (the real category sizes, the smallest 16 entries) with one
    persistent failure in any one category is scored, not refused on every retry:
    1/16 is 6.25%, above 0.05, but each category may lose one entry."""
    sizes = _real_v4_sizes(tmp_path)
    assert min(len(v) for v in sizes.values()) == 16  # live_parallel, live_relevance
    for cat, ids in sizes.items():
        assert over_limit_categories({cat: (1, len(ids))}, 0.05) == [], cat
    root = tmp_path / "bfcl"
    _ids(root, sizes)
    d = root / "result" / bfcl.REGISTRY_NAME / "live"
    d.mkdir(parents=True)
    f = d / "BFCL_v4_live_parallel_result.json"
    f.write_text(json.dumps({"id": sizes["live_parallel"][0], "result": INFRA}) + "\n")
    assert check_failures("bfcl-v4", root, 0.05) == {sizes["live_parallel"][0]}
    # Two in the same 16-entry category (12.5%) are refused, and so is one at max_failed_frac=0.
    f.write_text("".join(json.dumps({"id": i, "result": INFRA}) + "\n" for i in sizes["live_parallel"][:2]))
    for frac in (0.05, 0.0):
        with pytest.raises(SystemExit):
            check_failures("bfcl-v4", root, frac)
    f.write_text(json.dumps({"id": sizes["live_parallel"][0], "result": INFRA}) + "\n")
    with pytest.raises(SystemExit):
        check_failures("bfcl-v4", root, 0.0)


def _irrelevance_dir(tmp_path):
    # BFCL's fixed layout for the pinned release (get_directory_structure_by_category).
    d = tmp_path / "out" / "bfcl" / "result" / bfcl.REGISTRY_NAME / "non_live"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _score_irrelevance(tmp_path, limit):
    cfg = RunConfig(model="m", output_dir=tmp_path / "out", limit=limit, phase="score", options={"categories": "irrelevance"})
    return bfcl.BFCLv4(cfg).run("", "m")


@needs_v4_venv
def test_score_without_limit_leaves_a_failed_entry_out(tmp_path, monkeypatch):
    """The production shape (no --limit): BFCL's full evaluation would score the one
    failed irrelevance entry as correct; it must count nowhere instead."""
    monkeypatch.setenv(bfcl.PYTHON_ENV, V4_PYTHON)
    ids = [e["id"] for e in _dataset_entries("irrelevance", tmp_path)]
    recs = [{"id": i, "result": INFRA if n == 0 else "I cannot help with that."} for n, i in enumerate(ids)]
    (_irrelevance_dir(tmp_path) / "BFCL_v4_irrelevance_result.json").write_text(
        "".join(json.dumps(r) + "\n" for r in recs))
    out = _score_irrelevance(tmp_path, None)
    assert out["per_category"]["irrelevance"]["total_count"] == len(ids) - 1
    assert (out["entries_failed"], out["entries_total"]) == (1, len(ids))


def _dataset_entries(category: str, root: Path) -> list[dict]:
    """The pinned release's dataset entries for one category, read in the side venv."""
    code = (
        "import json\n"
        "from bfcl_eval.utils import load_dataset_entry\n"
        "print(json.dumps(load_dataset_entry(%r)))\n" % category
    )
    return json.loads(_v4(code, root))


@needs_v4_venv
def test_a_smaller_limit_evaluates_only_its_selection(tmp_path, monkeypatch):
    """An output dir generated at a larger scope, scored with a smaller --limit: the
    results outside the selection (an infrastructure error among them, which
    irrelevance would count as correct) are not evaluated at all."""
    monkeypatch.setenv(bfcl.PYTHON_ENV, V4_PYTHON)
    recs = [{"id": f"irrelevance_{i}", "result": INFRA if i == 10 else "I cannot help with that."} for i in range(20)]
    (_irrelevance_dir(tmp_path) / "BFCL_v4_irrelevance_result.json").write_text(
        "".join(json.dumps(r) + "\n" for r in recs))
    out = _score_irrelevance(tmp_path, 5)
    assert out["per_category"]["irrelevance"] == {"accuracy": 1.0, "correct_count": 5, "total_count": 5}
    assert (out["entries_failed"], out["entries_total"]) == (0, 5)


@needs_v4_venv
def test_score_leaves_failed_entries_out_below_the_limit(tmp_path, monkeypatch):
    """The real child through the parent: at max_failed_frac (1/20 = 0.05) the failed
    entry is left out of the score, so irrelevance does not count it as correct, and
    results.json records the policy; one more (2/20) and the score refuses."""
    monkeypatch.setenv(bfcl.PYTHON_ENV, V4_PYTHON)
    d = _irrelevance_dir(tmp_path)

    def write(n_failed):
        recs = [{"id": f"irrelevance_{i}", "result": INFRA if i < n_failed else "I cannot help with that."}
                for i in range(20)]
        (d / "BFCL_v4_irrelevance_result.json").write_text("".join(json.dumps(r) + "\n" for r in recs))

    def score():
        return _score_irrelevance(tmp_path, 20)

    write(1)
    out = score()
    assert out["per_category"]["irrelevance"] == {"accuracy": 1.0, "correct_count": 19, "total_count": 19}
    assert (out["entries_failed"], out["entries_total"], out["incomplete"]) == (1, 20, True)
    assert out["entries_failed_by_category"] == {"irrelevance": 1}
    write(2)
    with pytest.raises(SystemExit, match="refusing to score: bfcl-v4: entries_failed 2/20 is above the allowed fraction"):
        score()


# -- the side venv's requirements file ----------------------------------------------

FAMILY = Path(__file__).resolve().parents[1]


def _requirements_inputs():
    """The bfcl side-venv inputs, present when the tests run from the family's directory
    (the repo); the image and make test-src run the tests from an assembled tree that
    does not carry them."""
    if not (FAMILY / "bfcl-v4.in").exists():
        return None
    return FAMILY


@pytest.mark.parametrize("version", ["v3", "v4"])
def test_requirements_header_names_the_in_and_overrides_files(version):
    """The compiled file's header documents its inputs; it must name every pin the .in
    holds and every override the overrides file applies, so the three cannot drift
    apart (the install, extras.sh, takes the compiled file with --no-deps)."""
    family = _requirements_inputs()
    if family is None:
        pytest.skip("no side-venv inputs beside the tests (inside the image / assembled tree)")
    header = (family / f"bfcl-{version}-requirements.txt").read_text().splitlines()
    pins = [line for line in (family / f"bfcl-{version}.in").read_text().splitlines()
            if line and not line.startswith("#")]
    compiled_from = next(line for line in header if f"Compiled from (bfcl-{version}.in):" in line)
    for pin in pins:
        assert pin in compiled_from, pin
    overrides = [line.split(" ;")[0].split(">=")[0].split("==")[0].strip()
                 for line in (family / f"bfcl-{version}-overrides.txt").read_text().splitlines()
                 if line and not line.startswith("#")]
    with_line = "".join(header[header.index(compiled_from):])
    for override in overrides:
        assert override in with_line, override
