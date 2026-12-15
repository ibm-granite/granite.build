# SPDX-License-Identifier: Apache-2.0

"""generic lm-eval bridge tests: fakes only (no GPU, no network, no server,
no lm-eval install -- the harness surface is faked at the module's seams)."""

import json
import random
from pathlib import Path
from types import SimpleNamespace

import pytest
from granite_evals.benchmarks import chat_if, generic, include
from granite_evals.registry import RunConfig, get


class _FakeTask(SimpleNamespace):
    def set_config(self, key, value, update=False):
        """lm-eval's Task.set_config: update merges a dict into the key."""
        if update and isinstance(getattr(self.config, key, None), dict):
            getattr(self.config, key).update(value)
        else:
            setattr(self.config, key, value)


def _task(
    output_type="multiple_choice",
    metric="acc",
    filters=None,
    name=None,
    generation_kwargs=None,
    metrics=None,
):
    return _FakeTask(
        task_name=name,
        OUTPUT_TYPE=output_type,
        config=SimpleNamespace(
            metric_list=[{"metric": m, "aggregation": "mean"} for m in (metrics or [metric])],
            filter_list=(
                [{"name": f, "filter": []} for f in filters] if filters else None
            ),
            generation_kwargs=dict(generation_kwargs or {}),
        ),
    )


class _Group:
    """lm-eval's Group surface the bridge uses: name, direct children in
    yaml order (iteration), and every leaf (get_all_tasks)."""

    def __init__(self, name, *children):
        self.name = name
        self.children = list(children)

    def __iter__(self):
        return iter(self.children)

    def get_all_tasks(self):
        out = []
        for child in self.children:
            out += child.get_all_tasks() if isinstance(child, _Group) else [child]
        return out


def _config(tmp_path: Path, **options):
    return RunConfig(model="m", output_dir=tmp_path, options=options)


REAL_PROBE = generic.chat_template_thinking  # the autouse fixture fakes it


@pytest.fixture(autouse=True)
def _fake_harness_load(monkeypatch):
    """The bridge loads the selected tasks when it is constructed (before
    the server starts). By default each name loads as a multiple-choice
    task; a test that needs other tasks fakes load_tasks itself."""
    monkeypatch.setattr(
        generic,
        "load_tasks",
        lambda names: ({name: _task(name=name) for name in names}, {}),
    )
    monkeypatch.setattr(
        generic, "chat_template_thinking", lambda model: dict(GRANITE_PROBE)
    )


GRANITE_PROBE = {
    "switch": "enable_thinking",
    "switches": {"enable_thinking": {"default": "on", "on": True, "off": False}},
    "think_tokens": [],
    "always_thinks": False,
    "error": None,
    "load_error": None,
}
NO_SWITCH_PROBE = {
    "switch": None,
    "switches": {},
    "always_thinks": False,
    "think_tokens": ["<think>"],
    "error": None,
    "load_error": None,
}
ALWAYS_THINKS_PROBE = {
    "switch": None,
    "switches": {},
    "think_tokens": list(generic.THINK_TOKENS),
    "always_thinks": True,
    "error": None,
    "load_error": None,
}
LEVEL_PROBE = {
    "switch": "reasoning_effort",
    "switches": {
        "reasoning_effort": {"default": "high", "on": "high", "off": "none"}
    },
    "think_tokens": [],
    "always_thinks": False,
    "error": None,
    "load_error": None,
}
# a level switch with no level on one side: its levels render differently,
# but none of them opens (NO_ON) or closes (NO_OFF) a thought on that side
NO_ON_LEVEL_PROBE = {
    "switch": "reasoning_effort",
    "switches": {
        "reasoning_effort": {"default": "none", "on": None, "off": "none"}
    },
    "think_tokens": [],
    "always_thinks": False,
    "error": None,
    "load_error": None,
}
NO_OFF_LEVEL_PROBE = {
    "switch": "reasoning_effort",
    "switches": {
        "reasoning_effort": {"default": "neither", "on": "high", "off": None}
    },
    "think_tokens": [],
    "always_thinks": False,
    "error": None,
    "load_error": None,
}
# a level switch no level of which opens a thought: the kwarg changes the
# render, but the sides cannot be classified, so neither is ever set
UNCLASSIFIABLE_LEVEL_PROBE = {
    "switch": "reasoning_effort",
    "switches": {
        "reasoning_effort": {"default": "neither", "on": None, "off": None}
    },
    "think_tokens": [],
    "always_thinks": False,
    "error": None,
    "load_error": None,
}


def test_tasks_are_loaded_and_checked_before_the_server_starts(tmp_path, monkeypatch):
    # Construction is what the CLI does before it starts vLLM: the tasks are
    # loaded and their protocol resolved there, so run() only serves.
    monkeypatch.setattr(generic, "task_index", lambda: ["hellaswag"])
    loaded = []
    monkeypatch.setattr(
        generic,
        "load_tasks",
        lambda names: loaded.append(names)
        or ({"hellaswag": _task(name="hellaswag")}, {}),
    )
    bench = generic.LMEval(_config(tmp_path, tasks="hellaswag"))
    assert loaded == [["hellaswag"]]
    assert bench.mode_groups == {"base": ["hellaswag"]}


@pytest.mark.parametrize(
    "kind", ["multiple_choice", "loglikelihood", "loglikelihood_rolling"]
)
def test_mode_chat_on_a_loglikelihood_task_is_refused_at_startup(
    tmp_path, monkeypatch, kind
):
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k", "hellaswag"])
    monkeypatch.setattr(
        generic,
        "load_tasks",
        lambda names: (
            {"gsm8k": _gsm8k(), "hellaswag": _task(kind, name="hellaswag")},
            {},
        ),
    )
    with pytest.raises(SystemExit) as e:
        generic.LMEval(_config(tmp_path, tasks="gsm8k,hellaswag", mode="chat"))
    msg = str(e.value)
    assert "mode=chat runs generation tasks only" in msg and "hellaswag" in msg
    assert "gsm8k" not in msg.split("but", 1)[1]
    assert "mode=auto" in msg and "mode=base" in msg


def test_a_task_without_a_metric_is_refused_at_startup(tmp_path, monkeypatch):
    monkeypatch.setattr(generic, "task_index", lambda: ["x"])
    task = _task(name="x")
    task.config.metric_list = []
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"x": task}, {}))
    with pytest.raises(SystemExit, match="declares no metric_list"):
        generic.LMEval(_config(tmp_path, tasks="x"))


def test_mode_chat_on_generation_tasks_is_fine(tmp_path, monkeypatch):
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": _gsm8k()}, {}))
    bench = generic.LMEval(_config(tmp_path, tasks="gsm8k", mode="chat"))
    assert bench.mode_groups == {"chat": ["gsm8k"]}


def test_no_message_recommends_mode_chat_for_a_mixed_group():
    # mode=chat cannot run a group with multiple-choice tasks; the docs and
    # messages point at mode=base.
    import inspect

    src = inspect.getsource(generic)
    assert "mode=chat or mode=base" not in src
    assert "``mode=chat`` or ``mode=base``" not in src


def test_parse_tasks():
    assert generic.parse_tasks("a, b,a ") == ["a", "b"]
    with pytest.raises(SystemExit, match="tasks= is required"):
        generic.parse_tasks("")
    with pytest.raises(SystemExit, match="tasks= is required"):
        generic.parse_tasks(" , ")


def test_validate_tasks():
    known = ["arc_easy", "hellaswag", "mmlu"]
    generic.validate_tasks(["hellaswag", "mmlu"], known)  # no error
    with pytest.raises(SystemExit, match="helaswag"):
        generic.validate_tasks(["helaswag"], known)
    with pytest.raises(SystemExit, match="did you mean 'hellaswag'"):
        generic.validate_tasks(["helaswag"], known)


def test_parse_gen_kwargs():
    assert generic.parse_gen_kwargs(
        "temperature=0.6,max_gen_toks=2048,until=%3Cx%3E"
    ) == {
        "temperature": 0.6,
        "max_gen_toks": 2048,
        "until": "<x>",
    }
    with pytest.raises(SystemExit, match="key=value"):
        generic.parse_gen_kwargs("temperature")


@pytest.mark.parametrize(
    ("word", "value"), [("true", True), ("True", True), ("false", False), ("FALSE", False)]
)
def test_do_sample_is_a_bool(word, value):
    assert generic.parse_gen_kwargs(f"do_sample={word}") == {"do_sample": value}


def test_do_sample_rejects_other_words():
    with pytest.raises(SystemExit, match="do_sample must be true or false"):
        generic.parse_gen_kwargs("do_sample=1")


@pytest.mark.parametrize("key", ["model", "messages", "prompt", "stop"])
def test_gen_kwargs_cannot_replace_payload_fields(key):
    # lm-eval spreads gen_kwargs over the payload it builds: these would
    # replace the served model, the prompt or the task's stops.
    with pytest.raises(SystemExit, match=f"cannot set {key!r}"):
        generic.parse_gen_kwargs(f"{key}=x")


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"num_fewshot": "five"}, "num_fewshot must be a whole number"),
        ({"num_fewshot": "-1"}, "num_fewshot must be 0 or more"),
        ({"num_fewshot": "2.5"}, "num_fewshot must be a whole number"),
        ({"max_failed_frac": "lots"}, r"max_failed_frac must be a number in \[0, 1\]"),
        ({"max_failed_frac": "1.5"}, r"max_failed_frac must be in \[0, 1\]"),
        ({"max_failed_frac": "-0.1"}, r"max_failed_frac must be in \[0, 1\]"),
        ({"max_retries": "x"}, "max_retries must be a whole number"),
        ({"max_retries": "-1"}, "max_retries must be 0 or more"),
        ({"request_timeout": "1.5"}, "request_timeout must be a whole number"),
        ({"request_timeout": "0"}, "request_timeout must be more than 0"),
    ],
)
def test_bad_numbers_are_refused_at_startup(tmp_path, monkeypatch, options, match):
    monkeypatch.setattr(generic, "task_index", lambda: ["hellaswag"])
    with pytest.raises(SystemExit, match=match):
        generic.LMEval(_config(tmp_path, tasks="hellaswag", **options))


def test_adapter_options_are_parsed_at_startup(tmp_path, monkeypatch):
    """max_retries/request_timeout used to be cast in make_lm, after vLLM was
    up, with a bare ValueError (#797): parsed with the other option checks
    now, and the adapters get the parsed values."""
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": _gsm8k()}, {}))
    bench = generic.LMEval(_config(tmp_path, tasks="gsm8k"))
    assert bench.max_retries == 5 and bench.request_timeout == 3600  # the defaults
    bench = generic.LMEval(
        _config(tmp_path, tasks="gsm8k", max_retries="2", request_timeout="60")
    )
    assert bench.max_retries == 2 and bench.request_timeout == 60
    seen = []

    class FakeLM:
        def __init__(self, **kwargs):
            seen.append(kwargs)

    monkeypatch.setattr(chat_if, "_chat_lm_class", lambda: FakeLM)
    bench.make_lm("chat", "http://s/v1", "m", 1)
    assert seen[0]["max_retries"] == 2 and seen[0]["timeout"] == 60


@pytest.mark.parametrize(("value", "frac"), [(None, 0.05), ("0", 0.0), ("1", 1.0), ("0.2", 0.2)])
def test_max_failed_frac_bounds_and_default(tmp_path, monkeypatch, value, frac):
    monkeypatch.setattr(generic, "task_index", lambda: ["hellaswag"])
    options = {} if value is None else {"max_failed_frac": value}
    bench = generic.LMEval(_config(tmp_path, tasks="hellaswag", **options))
    assert bench.max_failed_frac == frac
    assert generic.MAX_FAILED_FRAC == 0.05


def test_resolve_modes():
    types = {"a": "generate_until", "b": "multiple_choice", "c": "loglikelihood"}
    assert generic.resolve_modes(types, "auto") == {"base": ["b", "c"], "chat": ["a"]}
    assert generic.resolve_modes(types, "base") == {"base": ["a", "b", "c"]}
    assert generic.resolve_modes({"a": "generate_until"}, "chat") == {"chat": ["a"]}
    with pytest.raises(SystemExit, match="generation tasks only"):
        generic.resolve_modes(types, "chat")
    with pytest.raises(SystemExit, match="mode must be one of"):
        generic.resolve_modes(types, "both")
    with pytest.raises(SystemExit, match="no auto protocol; set mode=base"):
        generic.resolve_modes({"a": "perplexity"}, "auto")


def test_metric_keys():
    assert generic.metric_keys("acc") == ["acc,none", "acc"]
    assert generic.metric_keys("exact_match", ["strict-match", "flexible-extract"]) == [
        "exact_match,none",
        "exact_match",
        "exact_match,strict-match",
        "exact_match,flexible-extract",
    ]
    # An explicit <metric>,<filter> is exactly that key.
    assert generic.metric_keys("exact_match,flexible-extract", ["strict-match"]) == [
        "exact_match,flexible-extract"
    ]


def test_task_filters():
    assert generic.task_filters(_task()) == []
    assert generic.task_filters(
        _task(filters=["strict-match", "flexible-extract"])
    ) == ["strict-match", "flexible-extract"]
    # filter_list entries as objects (a parsed config) work the same way.
    task = SimpleNamespace(
        config=SimpleNamespace(filter_list=[SimpleNamespace(name="maj@1")])
    )
    assert generic.task_filters(task) == ["maj@1"]


# gsm8k's row shape at lm-eval 0.4.13: one key per filter_list entry, no ",none".
GSM8K_ROW = {
    "alias": "gsm8k",
    "exact_match,strict-match": 0.25,
    "exact_match_stderr,strict-match": 0.01,
    "exact_match,flexible-extract": 0.75,
    "exact_match_stderr,flexible-extract": 0.02,
}
GSM8K_FILTERS = {"gsm8k": ["strict-match", "flexible-extract"]}


def test_summarize_results_filtered_metric():
    results = {
        "results": {"gsm8k": GSM8K_ROW},
        "n-samples": {"gsm8k": {"effective": 4, "original": 4}},
    }
    # The task's first filter, in filter_list order (not dict order).
    reordered = {
        "results": {"gsm8k": dict(reversed(list(GSM8K_ROW.items())))},
        "n-samples": results["n-samples"],
    }
    for res in (results, reordered):
        out = generic.summarize_results(
            res, ["gsm8k"], {"gsm8k": "exact_match"}, GSM8K_FILTERS
        )
        assert out["value"] == pytest.approx(0.25)
        assert out["per_task"]["gsm8k"] == {
            "metric": "exact_match",
            "key": "exact_match,strict-match",
            "value": 0.25,
            "n": 4,
        }
    # metric=<metric>,<filter> picks another filter.
    out = generic.summarize_results(
        results,
        ["gsm8k"],
        {"gsm8k": "exact_match,flexible-extract"},
        GSM8K_FILTERS,
    )
    assert out["value"] == pytest.approx(0.75)


RESULTS = {
    "results": {
        "hellaswag": {"acc,none": 0.5, "acc_stderr,none": 0.01, "acc_norm,none": 0.6},
        "arc_easy": {"acc,none": 0.7, "acc_stderr,none": 0.02},
        "mmlu": {"acc,none": 0.55},  # a group row: never in the tasks list
    },
    "n-samples": {
        "hellaswag": {"effective": 100, "original": 100},
        "arc_easy": {"effective": 50, "original": 50},
    },
    "samples": {
        "hellaswag": [{"doc_id": 0, "acc": 1.0}],
        "arc_easy": [{"doc_id": 0, "acc": 0.0}],
    },
    "groups": {"mmlu": {"acc,none": 0.55}},
}


def test_summarize_results():
    out = generic.summarize_results(
        RESULTS, ["arc_easy", "hellaswag"], {"arc_easy": "acc", "hellaswag": "acc"}
    )
    assert out["value"] == pytest.approx(0.6)  # macro mean, group row excluded
    assert out["n"] == 150
    assert out["per_task"]["hellaswag"] == {
        "metric": "acc",
        "key": "acc,none",
        "value": 0.5,
        "n": 100,
    }


def test_summarize_results_metric_override():
    out = generic.summarize_results(RESULTS, ["hellaswag"], {"hellaswag": "acc_norm"})
    assert out["value"] == pytest.approx(0.6)


def test_summarize_results_missing_metric():
    """A metric the row does not carry fails the run, naming what it has,
    rather than writing a null value into results.json."""
    with pytest.raises(SystemExit, match=r"'arc_easy': no 'f1' \(has acc,none\)"):
        generic.summarize_results(
            RESULTS, ["arc_easy", "hellaswag"], {"arc_easy": "f1", "hellaswag": "acc"}
        )
    # Without the task's filter names, a filtered-only row is a miss too.
    with pytest.raises(
        SystemExit, match="exact_match,flexible-extract, exact_match,strict-match"
    ):
        generic.summarize_results(
            {"results": {"gsm8k": GSM8K_ROW}}, ["gsm8k"], {"gsm8k": "exact_match"}
        )


def test_plan_passes_keeps_objects():
    """Requested groups reach simple_evaluate as the loaded Group objects
    (their overrides and aggregates apply), plain tasks as Task objects --
    never as names, which the harness would reload standalone."""
    arc = _task(name="arc_challenge")
    hs = _task(name="hellaswag")
    wino = _task(name="winogrande")
    group = _Group("mc_group", arc, hs)
    tasks = {"arc_challenge": arc, "hellaswag": hs, "winogrande": wino}
    mode_of = dict.fromkeys(tasks, "base")
    passes, split = generic.plan_passes(
        ["mc_group", "winogrande"], tasks, {"mc_group": group}, mode_of
    )
    assert split == []
    assert list(passes) == ["base"]
    assert passes["base"][0] is group
    assert passes["base"][1] is wino
    assert len(passes["base"]) == 2  # the group's leaves are not passed again


def test_plan_passes_splits_a_mixed_group():
    """openllm's shape: a group over multiple-choice tasks, a multiple-choice
    subgroup, and one generation task. Under mode=auto it cannot run as one
    pass: the uniform subgroup still goes whole (it aggregates), the leaves
    go as their (override-carrying) objects, the parent is reported split."""
    arc = _task(name="arc_challenge")
    anatomy = _task(name="mmlu_anatomy")
    astronomy = _task(name="mmlu_astronomy")
    gsm8k = _task("generate_until", "exact_match", name="gsm8k")
    mmlu = _Group("mmlu", anatomy, astronomy)
    openllm = _Group("openllm", arc, mmlu, gsm8k)
    tasks = {t.task_name: t for t in (arc, anatomy, astronomy, gsm8k)}
    groups = {"openllm": openllm, "mmlu": mmlu}
    mode_of = {**dict.fromkeys(tasks, "base"), "gsm8k": "chat"}
    passes, split = generic.plan_passes(["openllm"], tasks, groups, mode_of)
    assert split == ["openllm"]
    assert passes == {"base": [arc, mmlu], "chat": [gsm8k]}
    # mode=chat (or base) puts every leaf in one mode: the group runs whole.
    passes, split = generic.plan_passes(
        ["openllm"], tasks, groups, dict.fromkeys(tasks, "chat")
    )
    assert split == [] and passes == {"chat": [openllm]}


def test_init_requires_tasks(tmp_path):
    with pytest.raises(SystemExit, match="tasks= is required"):
        generic.LMEval(_config(tmp_path))


def test_init_validates_names(tmp_path, monkeypatch):
    monkeypatch.setattr(generic, "task_index", lambda: ["hellaswag"])
    with pytest.raises(SystemExit, match="unknown task"):
        generic.LMEval(_config(tmp_path, tasks="helaswag"))
    generic.LMEval(_config(tmp_path, tasks="hellaswag"))  # no error


def test_init_rejects_dataset(tmp_path, monkeypatch):
    monkeypatch.setattr(generic, "task_index", lambda: ["hellaswag"])
    config = RunConfig(
        model="m",
        output_dir=tmp_path,
        dataset="some/data",
        options={"tasks": "hellaswag"},
    )
    with pytest.raises(SystemExit, match="do not apply"):
        generic.LMEval(config)


def test_init_parses_options(tmp_path, monkeypatch):
    monkeypatch.setattr(generic, "task_index", lambda: ["hellaswag", "gsm8k"])
    # gsm8k generates, so the selection has a chat task and gen_kwargs applies
    monkeypatch.setattr(
        generic,
        "load_tasks",
        lambda names: ({"hellaswag": _task(name="hellaswag"), "gsm8k": _gsm8k()}, {}),
    )
    bench = generic.LMEval(
        _config(
            tmp_path,
            tasks="hellaswag,gsm8k",
            num_fewshot="5",
            gen_kwargs="temperature=0.6",
            metric="acc_norm",
        )
    )
    assert bench.task_list == ["hellaswag", "gsm8k"]
    assert bench.mode == "auto"
    assert bench.num_fewshot == 5
    assert bench.gen_kwargs == {"temperature": 0.6}
    assert bench.metric_override == "acc_norm"


def test_primary_metrics(tmp_path, monkeypatch):
    monkeypatch.setattr(generic, "task_index", lambda: ["a", "b"])
    bench = generic.LMEval(_config(tmp_path, tasks="a,b"))
    tasks = {"a": _task(metric="acc"), "b": _task(metric="exact_match")}
    assert bench.primary_metrics(tasks) == {"a": "acc", "b": "exact_match"}
    bench = generic.LMEval(_config(tmp_path, tasks="a,b", metric="acc_norm"))
    assert bench.primary_metrics(tasks) == {"a": "acc_norm", "b": "acc_norm"}


def test_registry():
    assert get("lm-eval") is generic.LMEval


def _gsm8k(**kw):
    return _task(
        "generate_until",
        "exact_match",
        filters=["strict-match", "flexible-extract"],
        name="gsm8k",
        **kw,
    )


HELLASWAG = _task("multiple_choice", "acc", name="hellaswag")
ARC_EASY = _task("multiple_choice", "acc", name="arc_easy")
GSM8K = _gsm8k()


def test_run_end_to_end(tmp_path, monkeypatch):
    """The orchestration, with the harness faked at its three seams: task
    names, task objects, simple_evaluate. One base-mode task pair and one
    chat-mode task, so the mixed-list two-pass path runs."""
    monkeypatch.setattr(
        generic, "task_index", lambda: ["hellaswag", "arc_easy", "gsm8k"]
    )
    monkeypatch.setattr(
        generic,
        "load_tasks",
        lambda tasks: (
            {
                "hellaswag": HELLASWAG,
                "arc_easy": ARC_EASY,
                "gsm8k": GSM8K,
            },
            {},
        ),
    )
    calls = []

    def fake_simple_evaluate(**kwargs):
        calls.append(kwargs)
        if GSM8K in kwargs["tasks"]:
            return {
                "results": {
                    "gsm8k": {
                        "exact_match,strict-match": 0.9,
                        "exact_match,flexible-extract": 0.1,
                    }
                },
                "n-samples": {"gsm8k": {"effective": 30, "original": 30}},
                "samples": {"gsm8k": [{"doc_id": 0, "exact_match": 1.0}]},
                "groups": {},
            }
        return RESULTS

    monkeypatch.setattr(generic, "run_simple_evaluate", fake_simple_evaluate)
    monkeypatch.setattr(
        generic.LMEval,
        "make_lm",
        lambda self, mode, base_url, served, seed: SimpleNamespace(mode=mode),
    )
    monkeypatch.setattr(generic, "drop_failed_requests", lambda cache_dir: 0)

    bench = generic.LMEval(_config(tmp_path, tasks="hellaswag,arc_easy,gsm8k"))
    outcome = bench.run("http://server/v1", "m")

    assert outcome["value"] == pytest.approx((0.5 + 0.7 + 0.9) / 3)
    assert outcome["n"] == 180
    assert outcome["mode"] == {"base": 2, "chat": 1}
    assert set(outcome["per_task"]) == {"hellaswag", "arc_easy", "gsm8k"}
    assert outcome["per_task"]["gsm8k"]["key"] == "exact_match,strict-match"
    assert len(outcome["per_repeat"]) == 1

    # Two passes, one per mode, chat flags only on the chat pass; each gets
    # the loaded Task objects, not names.
    assert [c["tasks"] for c in calls] == [[HELLASWAG, ARC_EASY], [GSM8K]]
    assert outcome["split_groups"] == []
    assert [c["apply_chat_template"] for c in calls] == [False, True]
    assert [c["fewshot_as_multiturn"] for c in calls] == [False, True]

    # Artifacts: merged lm_eval_results.json and per-task sample rows.
    keep = json.loads((tmp_path / "repeat-0" / "lm_eval_results.json").read_text())
    assert keep["leaf_tasks"] == ["arc_easy", "gsm8k", "hellaswag"]
    assert set(keep["results"]) == {"hellaswag", "arc_easy", "gsm8k", "mmlu"}
    rows = (tmp_path / "repeat-0" / "samples" / "gsm8k.jsonl").read_text().splitlines()
    assert json.loads(rows[0])["exact_match"] == 1.0


def test_run_passes_the_loaded_group(tmp_path, monkeypatch):
    """tasks=<group>: simple_evaluate gets the Group object the bridge
    loaded (whose children carry the group's overrides), so the harness
    computes the group's aggregate; the headline stays the leaf mean."""
    arc = _task(name="arc_challenge")
    arc.config.num_fewshot = 25  # the group's override, set at load time
    hs = _task(name="hellaswag")
    group = _Group("mc_group", arc, hs)
    monkeypatch.setattr(generic, "task_index", lambda: ["mc_group"])
    monkeypatch.setattr(
        generic,
        "load_tasks",
        lambda tasks: ({"arc_challenge": arc, "hellaswag": hs}, {"mc_group": group}),
    )
    calls = []

    def fake_simple_evaluate(**kwargs):
        calls.append(kwargs)
        (item,) = kwargs["tasks"]
        assert item is group
        assert item.children[0].config.num_fewshot == 25
        return {
            "results": {
                "mc_group": {"acc,none": 0.5},
                "arc_challenge": {"acc,none": 0.4},
                "hellaswag": {"acc,none": 0.8},
            },
            "groups": {"mc_group": {"acc,none": 0.5}},
            "n-samples": {
                "arc_challenge": {"effective": 3},
                "hellaswag": {"effective": 1},
            },
        }

    monkeypatch.setattr(generic, "run_simple_evaluate", fake_simple_evaluate)
    monkeypatch.setattr(
        generic.LMEval,
        "make_lm",
        lambda self, mode, base_url, served, seed: SimpleNamespace(mode=mode),
    )
    monkeypatch.setattr(generic, "drop_failed_requests", lambda cache_dir: 0)

    outcome = generic.LMEval(_config(tmp_path, tasks="mc_group")).run(
        "http://s/v1", "m"
    )
    assert len(calls) == 1
    assert outcome["value"] == pytest.approx((0.4 + 0.8) / 2)
    assert outcome["groups"] == ["mc_group"] and outcome["split_groups"] == []
    keep = json.loads((tmp_path / "repeat-0" / "lm_eval_results.json").read_text())
    assert keep["groups"] == {"mc_group": {"acc,none": 0.5}}


def test_thinking_budget_is_chat_ifs():
    assert generic.THINKING_BUDGET == chat_if.CARD_SAMPLING["max_tokens"] == 32768


def test_init_rejects_bad_thinking(tmp_path, monkeypatch):
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    with pytest.raises(SystemExit, match="thinking must be one of on, off"):
        generic.LMEval(_config(tmp_path, tasks="gsm8k", thinking="no"))


def test_thinking_is_off_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": _gsm8k()}, {}))
    bench = generic.LMEval(_config(tmp_path, tasks="gsm8k"))
    assert bench.thinking == "off"
    assert bench.chat_gen_kwargs() == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    bench = generic.LMEval(
        _config(tmp_path, tasks="gsm8k", thinking="on", gen_kwargs="temperature=0.6")
    )
    assert bench.chat_gen_kwargs() == {
        "temperature": 0.6,
        "chat_template_kwargs": {"enable_thinking": True},
    }


@pytest.mark.parametrize(
    ("probe", "thinking", "kwargs"),
    [
        (GRANITE_PROBE, "off", {"enable_thinking": False}),
        (
            {
                "switch": "thinking",
                "switches": {"thinking": {"default": "off", "on": True, "off": False}},
                "think_tokens": [],
                "always_thinks": False,
                "error": None,
            },
            "on",
            {"thinking": True},
        ),
        # a template that reads both switches sets both, not just the first
        (
            {
                "switch": "enable_thinking",
                "switches": {
                    "enable_thinking": {"default": "on", "on": True, "off": False},
                    "thinking": {"default": "off", "on": True, "off": False},
                },
                "think_tokens": [],
                "always_thinks": False,
                "error": None,
            },
            "on",
            {"enable_thinking": True, "thinking": True},
        ),
        # a level switch: the level the probe classified on that side
        (LEVEL_PROBE, "off", {"reasoning_effort": "none"}),
        (LEVEL_PROBE, "on", {"reasoning_effort": "high"}),
        # an unclassifiable level switch: neither side is set, so the
        # template's default render stands
        (UNCLASSIFIABLE_LEVEL_PROBE, "off", {}),
        (NO_SWITCH_PROBE, "off", {}),
        # always thinks: nothing to set, thinking=on just runs with its checks
        (ALWAYS_THINKS_PROBE, "on", {}),
    ],
)
def test_requests_set_the_detected_switch(
    tmp_path, monkeypatch, probe, thinking, kwargs
):
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": _gsm8k()}, {}))
    monkeypatch.setattr(generic, "chat_template_thinking", lambda model: dict(probe))
    bench = generic.LMEval(_config(tmp_path, tasks="gsm8k", thinking=thinking))
    assert bench.thinking_kwargs() == kwargs
    assert bench.chat_gen_kwargs() == (
        {"chat_template_kwargs": kwargs} if kwargs else None
    )


def test_an_unreadable_chat_template_is_refused_at_startup(tmp_path, monkeypatch):
    """A chat-mode task renders every request through the checkpoint's chat
    template: one the probe cannot read has nothing to render, so the run is
    refused before the server starts (#797) -- it used to warn and send
    enable_thinking anyway."""
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": _gsm8k()}, {}))
    monkeypatch.setattr(
        generic,
        "chat_template_thinking",
        lambda model: {
            "switch": None,
            "switches": {},
            "think_tokens": [],
            "always_thinks": False,
            "error": "OSError: not a model dir",
        },
    )
    for thinking in ("off", "on"):
        with pytest.raises(SystemExit, match="could not be read.*chat endpoint"):
            generic.LMEval(_config(tmp_path, tasks="gsm8k", thinking=thinking))


def test_an_always_thinking_template_is_refused_under_thinking_off(
    tmp_path, monkeypatch
):
    """The default render opens a thought and no switch closes it: thinking=off
    (the default or given) cannot stop it, and the text-stop guard would not
    run, so the run is refused and told to pass thinking=on (#797)."""
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": _gsm8k()}, {}))
    monkeypatch.setattr(
        generic, "chat_template_thinking", lambda model: dict(ALWAYS_THINKS_PROBE)
    )
    with pytest.raises(SystemExit, match="always thinks.*thinking=off cannot stop it"):
        generic.LMEval(_config(tmp_path, tasks="gsm8k"))  # the default
    with pytest.raises(SystemExit, match="Pass thinking=on"):
        generic.LMEval(_config(tmp_path, tasks="gsm8k", thinking="off"))


def test_an_always_thinking_template_runs_with_thinking_on_checks(
    tmp_path, monkeypatch, capsys
):
    """thinking=on on an always-thinking template: no kwarg to set, but the
    on checks apply -- the budget is given, a task that stops on text is
    refused pointing at mode=base (thinking=off cannot stop the thought)."""
    bare = _task("generate_until", "exact_match", name="bare", filters=["strict-match"])
    stopped = _gsm8k(generation_kwargs=dict(GSM8K_UNTIL))
    objects = {"bare": bare, "gsm8k": stopped}
    monkeypatch.setattr(generic, "task_index", lambda: list(objects))
    monkeypatch.setattr(
        generic, "load_tasks", lambda names: ({n: objects[n] for n in names}, {})
    )
    monkeypatch.setattr(
        generic, "chat_template_thinking", lambda model: dict(ALWAYS_THINKS_PROBE)
    )
    bench = generic.LMEval(_config(tmp_path, tasks="bare", thinking="on"))
    assert bench.thinking_kwargs() == {}  # nothing to set
    assert bench.budget_candidates() == ["bare"]  # the on checks apply
    assert "always thinks" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="always thinks, so use mode=base"):
        generic.LMEval(_config(tmp_path, tasks="gsm8k", thinking="on"))


@pytest.mark.parametrize(
    ("probe", "options", "line"),
    [
        (
            GRANITE_PROBE,
            {},
            "thinking=off (default); this checkpoint's chat template has a thinking switch "
            "(enable_thinking), pass thinking=on to use it",
        ),
        (
            GRANITE_PROBE,
            {"thinking": "off"},
            "thinking=off; this checkpoint's chat template has a thinking switch",
        ),
        (
            NO_SWITCH_PROBE,
            {},
            "thinking=off (default); this checkpoint's chat template has no thinking switch "
            "(its tokenizer has <think>, but the template renders the same either way)",
        ),
        (
            GRANITE_PROBE,
            {"thinking": "on"},
            "thinking=on; requests set every switch that turns thinking on "
            "(enable_thinking) in chat_template_kwargs",
        ),
        (
            ALWAYS_THINKS_PROBE,
            {"thinking": "on"},
            "thinking=on; this checkpoint's chat template always thinks, so the "
            "thinking=on checks apply",
        ),
        (
            NO_OFF_LEVEL_PROBE,
            {},
            "thinking=off (default); this checkpoint's chat template has a thinking "
            "switch (reasoning_effort), but no level of it turns thinking off -- its "
            "default render does not think, so no kwarg is set",
        ),
        # a level switch with no on level: thinking=on would be refused, so
        # the off line must not tell the user to pass it
        (
            NO_ON_LEVEL_PROBE,
            {},
            "thinking=off (default); requests set every switch that turns thinking "
            "off (reasoning_effort) in chat_template_kwargs",
        ),
    ],
)
def test_the_startup_status_line(tmp_path, monkeypatch, capsys, probe, options, line):
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": _gsm8k()}, {}))
    monkeypatch.setattr(generic, "chat_template_thinking", lambda model: dict(probe))
    bench = generic.LMEval(_config(tmp_path, tasks="gsm8k", **options))
    # printed, not logged: a run logged at WARNING still shows it (#797)
    assert line in capsys.readouterr().out
    assert bench.thinking_switch == probe


def test_no_chat_task_no_probe(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(generic, "task_index", lambda: ["hellaswag"])
    probed = []
    monkeypatch.setattr(
        generic, "chat_template_thinking", lambda model: probed.append(model)
    )
    with caplog.at_level("INFO", logger=generic.log.name):
        bench = generic.LMEval(_config(tmp_path, tasks="hellaswag"))
    assert probed == [] and bench.thinking_switch is None
    assert "thinking does not apply" in caplog.text
    with pytest.raises(SystemExit, match="thinking=on applies to chat-mode tasks"):
        generic.LMEval(_config(tmp_path, tasks="hellaswag", thinking="on"))


def test_thinking_on_without_a_switch_is_refused_at_startup(tmp_path, monkeypatch):
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": _gsm8k()}, {}))
    monkeypatch.setattr(
        generic, "chat_template_thinking", lambda model: dict(NO_SWITCH_PROBE)
    )
    with pytest.raises(SystemExit, match="has no thinking switch.*nothing to turn on"):
        generic.LMEval(_config(tmp_path, tasks="gsm8k", thinking="on"))


def test_thinking_on_without_a_level_to_turn_on_is_refused_at_startup(
    tmp_path, monkeypatch
):
    """A level switch with no thinking level ("on": None) still counts as a
    switch: thinking=on must be refused (there is no kwarg to set, but the
    budget and the thinking=on checks would apply) instead of accepted with a
    status line that says the requests set it."""
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": _gsm8k()}, {}))
    monkeypatch.setattr(
        generic, "chat_template_thinking", lambda model: dict(NO_ON_LEVEL_PROBE)
    )
    with pytest.raises(SystemExit, match="has a level that turns thinking on.*nothing to turn on"):
        generic.LMEval(_config(tmp_path, tasks="gsm8k", thinking="on"))
    # the same switch under thinking=off is fine: the off level is set
    monkeypatch.setattr(
        generic, "chat_template_thinking", lambda model: dict(NO_ON_LEVEL_PROBE)
    )
    bench = generic.LMEval(_config(tmp_path, tasks="gsm8k"))
    assert bench.thinking_kwargs() == {"reasoning_effort": "none"}


class _FakeTokenizer:
    """A chat template as transformers renders it: Granite 4.x-style (an
    enable_thinking switch, on by default), Granite 3.x-style (thinking,
    off by default), a reasoning_effort level switch (medium and high open a
    thought, the default level is high), one that rejects a level it does
    not know (level_raise) or the speculative kwarg outright (level_unknown,
    bool_unknown), a harmony-style one (the level changes the render but no
    level writes the think token), a template that always opens one
    (no switch at all), a Qwen3-style one (thinking off prefills a closed
    empty thought instead of dropping it), or none."""

    def __init__(self, style):
        self.style = style

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kw):
        assert tokenize is False and add_generation_prompt is True
        text = (
            "".join(f"<|{m['role']}|>{m['content']}" for m in messages)
            + "<|assistant|>"
        )
        if self.style == "granite4" and kw.get("enable_thinking", True):
            text += "<think>"
        if self.style == "granite3" and kw.get("thinking", False):
            text = "<|system|>think first" + text
        if self.style == "closed":
            # thinking off prefills a closed empty thought (Qwen3's
            # enable_thinking=False): only a still-open thought counts
            text += (
                generic.THINK_START
                if kw.get("enable_thinking", True)
                else generic.THINK_START + "\n\n" + generic.THINK_TOKENS[1] + "\n\n"
            )
        if self.style == "level" and kw.get("reasoning_effort", "high") in (
            "medium",
            "high",
        ):
            text += generic.THINK_TOKENS[0]
        if self.style == "level_raise" and kw.get("reasoning_effort") == "none":
            # the template rejects a level it does not know (jinja's
            # raise_exception): only that render fails
            raise ValueError("unknown reasoning_effort none")
        if self.style == "level_raise" and kw.get("reasoning_effort", "high") in (
            "medium",
            "high",
        ):
            text += generic.THINK_TOKENS[0]
        if self.style == "level_unknown" and "reasoning_effort" in kw:
            # the template rejects the speculative kwarg outright
            raise ValueError("unknown reasoning_effort")
        if self.style == "bool_unknown" and (
            "enable_thinking" in kw or "thinking" in kw
        ):
            # the template rejects the speculative bool kwarg outright (the
            # default render works): the kwarg is dropped, not the probe
            raise ValueError("unknown thinking switch")
        if self.style == "harmony" and "reasoning_effort" in kw:
            # a Reasoning: <level> system prompt: the level changes the
            # render, but no level writes the think token
            text += f"Reasoning: {kw['reasoning_effort']}"
        if self.style == "always":
            text += generic.THINK_TOKENS[0]
        return text

    def get_vocab(self):
        return {"<think>": 1, "</think>": 2} if self.style != "plain" else {"a": 1}


@pytest.mark.parametrize(
    ("style", "switch", "switches", "tokens"),
    [
        (
            "granite4",
            "enable_thinking",
            {"enable_thinking": {"default": "on", "on": True, "off": False}},
            ["<think>", "</think>"],
        ),
        (
            "granite3",
            "thinking",
            {"thinking": {"default": "off", "on": True, "off": False}},
            ["<think>", "</think>"],
        ),
        ("tokens-only", None, {}, ["<think>", "</think>"]),
        # thinking off prefills a closed empty thought: the switch still
        # turns thinking off (it used to be misread as always thinking)
        (
            "closed",
            "enable_thinking",
            {"enable_thinking": {"default": "on", "on": True, "off": False}},
            list(generic.THINK_TOKENS),
        ),
        # a level the template rejects drops that level, not the probe: the
        # sides are classified over the levels that do render
        (
            "level_raise",
            "reasoning_effort",
            {"reasoning_effort": {"default": "medium", "on": "high", "off": "low"}},
            list(generic.THINK_TOKENS),
        ),
        # a template that rejects the speculative kwarg outright has no
        # switch, and no error
        ("level_unknown", None, {}, list(generic.THINK_TOKENS)),
        # a template that rejects the bool kwargs outright (its default
        # render works) has no switch either, and no error: the kwarg is
        # dropped, not the run
        ("bool_unknown", None, {}, list(generic.THINK_TOKENS)),
        # a Reasoning:-style template: no level writes the think token, so
        # the sides cannot be classified and neither is set -- the first
        # quiet level must not be forced as the off side
        (
            "harmony",
            "reasoning_effort",
            {"reasoning_effort": {"default": "neither", "on": None, "off": None}},
            list(generic.THINK_TOKENS),
        ),
        ("plain", None, {}, []),
    ],
)
def test_chat_template_thinking_renders_the_template(
    monkeypatch, style, switch, switches, tokens
):
    import sys
    from types import ModuleType

    fake = ModuleType("transformers")
    loaded = []

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model, trust_remote_code):
            loaded.append(model)
            return _FakeTokenizer(style)

    fake.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake)
    probe = REAL_PROBE("/models/x")
    assert loaded == ["/models/x"]
    assert probe == {
        "switch": switch,
        "switches": switches,
        "think_tokens": tokens,
        "always_thinks": False,
        "error": None,
        "load_error": None,
    }


def test_chat_template_thinking_probes_levels_and_always(monkeypatch):
    """A reasoning_effort-style switch (a level, not a bool) is probed at
    each level, its sides classified by the think token in the render; a
    template that always opens a thought, with no switch, reports that
    (#797)."""
    import sys
    from types import ModuleType

    def fake_transformers(style):
        fake = ModuleType("transformers")

        class AutoTokenizer:
            @staticmethod
            def from_pretrained(model, trust_remote_code):
                return _FakeTokenizer(style)

        fake.AutoTokenizer = AutoTokenizer
        return fake

    monkeypatch.setitem(sys.modules, "transformers", fake_transformers("level"))
    probe = REAL_PROBE("x")
    assert probe["switch"] == "reasoning_effort"
    # medium and high render the same (both open a thought): the default is
    # recorded as the first level that renders like the no-kwarg default
    assert probe["switches"] == {
        "reasoning_effort": {"default": "medium", "on": "high", "off": "none"}
    }
    assert probe["always_thinks"] is False

    monkeypatch.setitem(sys.modules, "transformers", fake_transformers("always"))
    probe = REAL_PROBE("x")
    assert probe["switches"] == {}
    assert probe["always_thinks"] is True


def test_chat_template_thinking_never_raises(monkeypatch):
    import sys
    from types import ModuleType

    fake = ModuleType("transformers")

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model, trust_remote_code):
            raise OSError("not a model dir")

    fake.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", fake)
    probe = REAL_PROBE("x")
    assert probe["switch"] is None and probe["load_error"] == "OSError: not a model dir"
    assert probe["error"] is None


def _mixed_run(tmp_path, monkeypatch, tasks, samples=None, repeats=None, **options):
    """run() over hellaswag (base) and ``tasks`` (chat), simple_evaluate
    faked: returns the outcome and the simple_evaluate calls."""
    hs = _task("multiple_choice", "acc", name="hellaswag")
    objects = {"hellaswag": hs, **{t.task_name: t for t in tasks}}
    monkeypatch.setattr(generic, "task_index", lambda: list(objects))
    monkeypatch.setattr(generic, "load_tasks", lambda names: (dict(objects), {}))
    calls = []

    def fake_simple_evaluate(**kwargs):
        calls.append(kwargs)
        names = [t.task_name for t in kwargs["tasks"]]
        return {
            "results": {
                n: {"acc,none": 0.5, "exact_match,strict-match": 0.5} for n in names
            },
            "n-samples": {n: {"effective": 2} for n in names},
            "samples": {n: (samples or {}).get(n, []) for n in names},
        }

    monkeypatch.setattr(generic, "run_simple_evaluate", fake_simple_evaluate)
    monkeypatch.setattr(
        generic.LMEval,
        "make_lm",
        lambda self, mode, base_url, served, seed: SimpleNamespace(
            mode=mode, seed=seed
        ),
    )
    if not getattr(generic.drop_failed_requests, "_recorder", False):
        monkeypatch.setattr(generic, "drop_failed_requests", lambda cache_dir: 0)
    config = RunConfig(
        model="m",
        output_dir=tmp_path,
        repeats=repeats,
        options={"tasks": ",".join(objects), **options},
    )
    bench = generic.LMEval(config)
    return bench.run("http://s/v1", "m"), calls


def test_thinking_off_reaches_the_chat_pass_only(tmp_path, monkeypatch):
    gsm8k = _gsm8k()
    outcome, calls = _mixed_run(tmp_path, monkeypatch, [gsm8k])  # off: the default
    by_mode = {c["model"].mode: c for c in calls}
    assert by_mode["chat"]["gen_kwargs"] == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert outcome["thinking_switch"] == GRANITE_PROBE
    assert outcome["thinking_kwargs"] == {"enable_thinking": False}
    assert by_mode["base"]["gen_kwargs"] is None  # gen_kwargs never reach base mode
    assert gsm8k.config.generation_kwargs == {}  # no thinking budget when off
    assert outcome["thinking"] == "off"
    assert outcome["thinking_budget"]["tasks"] == []


def test_gen_kwargs_never_reach_base_mode(tmp_path, monkeypatch):
    _, calls = _mixed_run(
        tmp_path, monkeypatch, [_gsm8k()], gen_kwargs="temperature=0.6"
    )
    by_mode = {c["model"].mode: c for c in calls}
    assert by_mode["base"]["gen_kwargs"] is None
    assert by_mode["chat"]["gen_kwargs"] == {
        "temperature": 0.6,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_gen_kwargs_with_no_chat_task_is_refused_at_startup(tmp_path, monkeypatch):
    """gen_kwargs applies to chat-mode generation only (#818): where no task
    runs in chat mode it would change nothing but the run-dir name, so it is
    refused at startup, naming why -- mode=base, or an all-loglikelihood
    mode=auto selection."""
    monkeypatch.setattr(generic, "task_index", lambda: ["hellaswag"])
    for mode in ("base", "auto"):
        with pytest.raises(SystemExit, match="gen_kwargs applies to chat-mode"):
            generic.LMEval(
                _config(
                    tmp_path, tasks="hellaswag", mode=mode, gen_kwargs="temperature=0.6"
                )
            )
    # a selection with a chat task applies it, in both modes that have one
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": _gsm8k()}, {}))
    generic.LMEval(_config(tmp_path, tasks="gsm8k", gen_kwargs="temperature=0.6"))
    generic.LMEval(
        _config(tmp_path, tasks="gsm8k", mode="chat", gen_kwargs="temperature=0.6")
    )


def test_thinking_on_gives_the_budget(tmp_path, monkeypatch):
    """thinking on: a chat task with no max_gen_toks of its
    own gets the thinking budget; a task that sets one keeps it; base tasks
    are untouched."""
    bare = _gsm8k()
    own = _task(
        "generate_until",
        "exact_match",
        name="own",
        filters=["strict-match"],
        generation_kwargs={"max_gen_toks": 64},
    )
    outcome, _ = _mixed_run(tmp_path, monkeypatch, [bare, own], thinking="on")
    assert bare.config.generation_kwargs == {"max_gen_toks": generic.THINKING_BUDGET}
    assert own.config.generation_kwargs == {"max_gen_toks": 64}
    assert outcome["thinking_budget"] == {"max_gen_toks": 32768, "tasks": ["gsm8k"]}


@pytest.mark.parametrize("where", ["gen_kwargs", "task"])
def test_a_max_tokens_of_its_own_wins_over_the_budget(tmp_path, monkeypatch, where):
    # lm-eval sends max_tokens over max_gen_toks: the budget would not apply,
    # so it is neither set nor recorded.
    bare = _gsm8k(generation_kwargs={"max_tokens": 512} if where == "task" else None)
    options = {"gen_kwargs": "max_tokens=512"} if where == "gen_kwargs" else {}
    outcome, _ = _mixed_run(tmp_path, monkeypatch, [bare], thinking="on", **options)
    assert "max_gen_toks" not in bare.config.generation_kwargs
    assert outcome["thinking_budget"]["tasks"] == []


def test_gen_kwargs_max_gen_toks_wins_over_the_budget(tmp_path, monkeypatch):
    bare = _gsm8k()
    _, calls = _mixed_run(
        tmp_path, monkeypatch, [bare], gen_kwargs="max_gen_toks=1024", thinking="on"
    )
    assert bare.config.generation_kwargs == {}
    assert {c["model"].mode: c for c in calls}["chat"]["gen_kwargs"] == {
        "max_gen_toks": 1024,
        "chat_template_kwargs": {"enable_thinking": True},
    }


def test_response_counts():
    rows_chat = [
        {"resps": [["the answer"]]},
        {"resps": [[""]]},
        {"resps": [["   "]]},
        {"resps": [[chat_if.ERROR_MARKER]]},
    ]
    rows_base = [
        {"resps": [[(-1.0, True)], [(-2.0, False)]]},
        {"resps": [[(-1e9, False)], [(-2.0, False)]]},
        {"resps": [[[-1e9, False]], [[-2.0, False]]]},
    ]
    counts = generic.response_counts({"c": rows_chat, "b": rows_base}, {"c"})
    assert counts == {
        "c": {"docs": 4, "empty": 2, "errors": 1},
        "b": {"docs": 3, "empty": 0, "errors": 2},
    }


def test_base_mode_generations_are_checked_too(tmp_path, monkeypatch):
    """mode=base runs gsm8k through the completions endpoint: its empty and
    failed generations count like chat mode's."""
    rows = [
        {"doc_id": 0, "resps": [["#### 4"]]},
        {"doc_id": 1, "resps": [[""]]},
        {"doc_id": 2, "resps": [[chat_if.ERROR_MARKER]]},
    ]
    with pytest.raises(SystemExit, match="responses_failed 2/"):
        _mixed_run(tmp_path, monkeypatch, [_gsm8k()], samples={"gsm8k": rows}, mode="base")


def test_base_mode_generation_failures_are_the_text_marker(monkeypatch):
    """include's adapter answers a failed request with its loglikelihood
    tuple; a generation task's regex filters would be handed that. The
    bridge's base adapter answers a failed generation with ERROR_MARKER and
    leaves loglikelihood failures alone."""
    import asyncio

    class FakeInclude:
        async def amodel_call(self, session, sem, messages, *, generate=True, **kwargs):
            return [include.ERROR_LL] * len(messages)

    monkeypatch.setattr(include, "_lm_class", lambda: FakeInclude)
    lm = generic._base_lm_class()()
    gen = asyncio.run(lm.amodel_call(None, None, ["a", "b"], generate=True))
    ll = asyncio.run(lm.amodel_call(None, None, ["a"], generate=False))
    assert gen == [chat_if.ERROR_MARKER] * 2
    assert ll == [include.ERROR_LL]


@pytest.mark.parametrize(
    ("max_model_len", "outcome"),
    [(None, "ok"), (65536, "ok"), (32768, "refused"), (16384, "refused"), (36000, "warned")],
)
def test_the_thinking_budget_against_the_served_context(tmp_path, monkeypatch, caplog, max_model_len, outcome):
    monkeypatch.setattr(generic, "served_max_model_len", lambda base_url, served: max_model_len)
    with caplog.at_level("WARNING", logger=generic.log.name):
        if outcome == "refused":
            with pytest.raises(SystemExit, match=f"max_model_len is {max_model_len}"):
                _mixed_run(tmp_path, monkeypatch, [_gsm8k()], thinking="on")
            return
        _mixed_run(tmp_path, monkeypatch, [_gsm8k()], thinking="on")
    assert ("leaves" in caplog.text) == (outcome == "warned")


@pytest.mark.parametrize(
    ("argv", "value"),
    [
        (["granite-evals", "run", "lm-eval", "--max-model-len", "16384"], 16384),
        (["granite-evals", "run", "--max-model-len=40000"], 40000),
        (["granite-evals", "run", "lm-eval"], None),
        (["granite-evals", "--max-model-len", "x"], None),
    ],
)
def test_cli_max_model_len(argv, value):
    assert generic.cli_max_model_len(argv) == value


def test_a_too_small_context_is_refused_before_the_server_starts(tmp_path, monkeypatch):
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": _gsm8k()}, {}))
    monkeypatch.setattr(generic, "cli_max_model_len", lambda: 8192)
    with pytest.raises(SystemExit, match="max_model_len is 8192"):
        generic.LMEval(_config(tmp_path, tasks="gsm8k", thinking="on"))
    generic.LMEval(_config(tmp_path, tasks="gsm8k"))  # thinking off: no budget, no check
    generic.LMEval(_config(tmp_path, tasks="gsm8k", thinking="on", gen_kwargs="max_gen_toks=1024"))


def test_no_context_check_without_the_budget(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(
        generic, "served_max_model_len", lambda base_url, served: asked.append(1) or 100
    )
    _mixed_run(tmp_path, monkeypatch, [_gsm8k()])  # thinking off: no budget
    assert asked == []


def test_response_counts_count_each_doc_once():
    """lm-eval logs one sample row per doc per filter (gsm8k: strict-match and
    flexible-extract, the same raw resps): the second gsm8k cluster smoke
    reported docs 20 for --limit 10. Each doc counts once, by doc_id."""
    rows = []
    for doc_id, resp in enumerate(["#### 18", "", chat_if.ERROR_MARKER]):
        for filt in ("strict-match", "flexible-extract"):
            rows.append({"doc_id": doc_id, "filter": filt, "resps": [[resp]]})
    assert generic.response_counts({"gsm8k": rows}, {"gsm8k"}) == {
        "gsm8k": {"docs": 3, "empty": 1, "errors": 1}
    }


def test_empty_responses_fail_the_run(tmp_path, monkeypatch):
    """The cluster smoke's shape: every gsm8k response empty (the thought
    ran out of tokens, content null). Counted, and over max_failed_frac the
    run fails instead of reporting 0.0."""
    empty = {"gsm8k": [{"resps": [[""]]}, {"resps": [[""]]}]}
    with pytest.raises(SystemExit, match="responses_failed 2/2"):
        _mixed_run(tmp_path, monkeypatch, [_gsm8k()], samples=empty)


def test_few_empty_responses_are_recorded(tmp_path, monkeypatch):
    rows = [{"resps": [["#### 4"]]}] * 99 + [{"resps": [[""]]}]
    outcome, _ = _mixed_run(tmp_path, monkeypatch, [_gsm8k()], samples={"gsm8k": rows})
    assert outcome["responses"]["gsm8k"] == {"docs": 100, "empty": 1, "errors": 0}
    assert outcome["responses_failed"] == 1 and outcome["responses_total"] == 100
    assert outcome["incomplete"] is True
    with pytest.raises(SystemExit, match="above the allowed fraction 0.0"):
        _mixed_run(
            tmp_path / "strict",
            monkeypatch,
            [_gsm8k()],
            samples={"gsm8k": rows},
            max_failed_frac="0",
        )


def _gsm8k_rows(answers):
    """Sample rows as lm-eval logs them: one per doc per filter, each with the
    raw resps and that filter's per-doc exact_match."""
    rows = []
    for doc_id, (resp, em) in enumerate(answers):
        for filt in ("strict-match", "flexible-extract"):
            rows.append({"doc_id": doc_id, "filter": filt, "resps": [[resp]], "exact_match": em})
    return rows


def test_failed_and_empty_docs_are_left_out_of_the_score(tmp_path, monkeypatch):
    """registry.failure_policy: a failed item is never scored as a model loss.
    Two right answers, one empty, one failed request: the score is 2/2 over
    the docs left, not lm-eval's mean over all four."""
    rows = _gsm8k_rows([("#### 4", 1.0), ("#### 5", 1.0), ("", 0.0), (chat_if.ERROR_MARKER, 0.0)])
    outcome, _ = _mixed_run(
        tmp_path, monkeypatch, [_gsm8k()], samples={"gsm8k": rows}, max_failed_frac="1"
    )
    entry = outcome["per_task"]["gsm8k"]
    assert entry["value"] == 1.0 and entry["n"] == 2 and entry["left_out"] == 2
    assert entry["harness_value"] == 0.5  # what the harness scored
    assert outcome["per_task"]["hellaswag"]["value"] == 0.5  # nothing left out
    assert outcome["value"] == pytest.approx((0.5 + 1.0) / 2)
    assert outcome["n"] == 2 + 2
    assert outcome["responses_failed"] == 2 and outcome["incomplete"] is True


def test_the_headline_n_is_the_selection_not_a_repeats_scored_docs(tmp_path, monkeypatch):
    rows = _gsm8k_rows([("#### 4", 1.0), ("", 0.0)])
    outcome, _ = _mixed_run(
        tmp_path, monkeypatch, [_gsm8k()], samples={"gsm8k": rows}, max_failed_frac="1"
    )
    assert outcome["n"] == 2 + 2  # the harness's effective sizes (fake: 2 each)
    assert outcome["per_repeat"][0]["n"] == 2 + 1  # hellaswag 2, gsm8k 1 of 2 scored
    assert outcome["per_task"]["gsm8k"]["n"] == 1


@pytest.mark.parametrize(
    ("resps", "empty"), [([["", ""]], True), ([["", "#### 4"]], False), ([["#### 4", ""]], False)]
)
def test_a_doc_is_empty_only_when_every_response_is(resps, empty):
    # repeats in a task yaml give a doc several generations
    counts = generic.response_counts({"t": [{"doc_id": 0, "resps": resps}]}, {"t"})
    assert counts["t"]["empty"] == int(empty)


def test_the_none_answer_placeholder_counts_as_empty(monkeypatch):
    monkeypatch.setenv("LMEVAL_MODEL_NONE_ANSWER_PLACEHOLDER", "[none]")
    assert generic.is_empty_response("[none]")
    assert not generic.is_empty_response("[none] but more")
    counts = generic.response_counts({"t": [{"doc_id": 0, "resps": [["[none]"]]}]}, {"t"})
    assert counts["t"]["empty"] == 1


def test_a_metric_that_does_not_average_cannot_leave_docs_out(tmp_path, monkeypatch):
    gsm8k = _gsm8k()
    gsm8k.config.metric_list = [{"metric": "exact_match", "aggregation": "corpus_bleu"}]
    rows = _gsm8k_rows([("#### 4", 1.0), ("", 0.0)])
    with pytest.raises(SystemExit, match="does not average over docs"):
        _mixed_run(tmp_path, monkeypatch, [gsm8k], samples={"gsm8k": rows}, max_failed_frac="1")
    # nothing failed: the harness's number stands
    ok = _gsm8k_rows([("#### 4", 1.0), ("#### 5", 1.0)])
    outcome, _ = _mixed_run(tmp_path / "ok", monkeypatch, [gsm8k], samples={"gsm8k": ok})
    assert outcome["per_task"]["gsm8k"]["value"] == 0.5


def test_is_mean_metric_reads_the_harness_aggregation():
    def mean(xs):
        return sum(xs) / len(xs)

    def bleu(xs):
        return 0

    task = SimpleNamespace(aggregation=lambda: {"acc": mean, "bleu": bleu}, config=SimpleNamespace(metric_list=[]))
    assert generic.is_mean_metric(task, "acc") and not generic.is_mean_metric(task, "bleu")
    yaml_only = _task(metric="acc")
    assert generic.is_mean_metric(yaml_only, "acc")
    assert not generic.is_mean_metric(yaml_only, "f1")


def test_text_stops():
    assert generic.text_stops(["Question:", "</s>", "<|im_end|>"]) == ["Question:"]
    assert generic.text_stops("Q:") == ["Q:"]
    assert generic.text_stops(["<s>", "<|eot_id|>", ""]) == []
    assert generic.text_stops(None) == []
    # only a whole special token is one: text around it is still text
    assert generic.text_stops(["x</s>", "<|a|>b"]) == ["x</s>", "<|a|>b"]


GSM8K_UNTIL = {"until": ["Question:", "</s>", "<|im_end|>"]}


@pytest.mark.parametrize(
    ("until", "gen_kwargs", "named"),
    [
        (GSM8K_UNTIL, "", "gsm8k stops on ['Question:']"),
        ({"until": ["</s>"]}, "until=Q:", "gsm8k stops on ['Q:']"),
    ],
)
def test_thinking_on_with_text_stops_is_refused_at_startup(
    tmp_path, monkeypatch, until, gen_kwargs, named
):
    """The 2026-11-27 smoke's shape (gsm8k stops on Question:): refused at
    construction, before the server starts, naming the stops and thinking=off."""
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    gsm8k = _gsm8k(generation_kwargs=dict(until))
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": gsm8k}, {}))
    options = {"gen_kwargs": gen_kwargs} if gen_kwargs else {}
    with pytest.raises(SystemExit) as e:
        generic.LMEval(_config(tmp_path, tasks="gsm8k", thinking="on", **options))
    msg = str(e.value)
    assert msg.startswith("lm-eval: thinking=on, but " + named)
    assert "Use thinking=off" in msg and "gen_kwargs=until=" in msg


@pytest.mark.parametrize(
    ("options", "ok"),
    [
        ({}, True),
        ({"thinking": "off"}, True),
        ({"thinking": "on", "gen_kwargs": "until=</s>"}, True),
    ],
)
def test_text_stops_are_fine_with_thinking_off_or_special_stops(
    tmp_path, monkeypatch, options, ok
):
    monkeypatch.setattr(generic, "task_index", lambda: ["gsm8k"])
    gsm8k = _gsm8k(generation_kwargs=dict(GSM8K_UNTIL))
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"gsm8k": gsm8k}, {}))
    generic.LMEval(_config(tmp_path, tasks="gsm8k", **options))  # no error


def test_the_old_stop_hint_is_gone():
    # Refused at startup instead of diagnosed after the run.
    assert not hasattr(generic, "thinking_stop_hint")


@pytest.mark.parametrize("seed", [0, 7])
def test_tasks_are_built_after_seeding(tmp_path, monkeypatch, seed):
    """gpqa's process_docs shuffles each question's choices with random at
    task construction: the bridge seeds random as simple_evaluate does
    (the run's seed) before load_tasks, so every run draws the same order."""
    drawn = []

    def load_tasks(names):
        drawn.append(random.random())
        return {"hellaswag": _task(name="hellaswag")}, {}

    monkeypatch.setattr(generic, "task_index", lambda: ["hellaswag"])
    monkeypatch.setattr(generic, "load_tasks", load_tasks)
    monkeypatch.setattr(
        generic,
        "run_simple_evaluate",
        lambda **kw: {"results": {"hellaswag": {"acc,none": 1.0}}},
    )
    monkeypatch.setattr(
        generic.LMEval, "make_lm", lambda self, mode, base_url, served, seed: None
    )
    monkeypatch.setattr(generic, "drop_failed_requests", lambda cache_dir: 0)
    config = RunConfig(
        model="m", output_dir=tmp_path, seed=seed, options={"tasks": "hellaswag"}
    )
    random.seed(12345)  # whatever state the process is in
    generic.LMEval(config).run("http://s/v1", "m")
    assert drawn == [random.Random(seed).random()]


@pytest.mark.parametrize("split", ["test", "validation"])
def test_freeze_eval_docs_computes_them_once(split):
    calls = []

    class Task:
        def has_test_docs(self):
            return split == "test"

        def has_validation_docs(self):
            return True

        def test_docs(self):
            calls.append("test")
            return [random.random()]

        def validation_docs(self):
            calls.append("validation")
            return [random.random()]

    task = Task()
    generic.freeze_eval_docs(task)
    first = getattr(task, f"{split}_docs")()
    assert getattr(task, f"{split}_docs")() is first
    assert calls == [split]


def test_seed_like_simple_evaluate_seeds_numpy_too():
    numpy = pytest.importorskip("numpy")
    generic.seed_like_simple_evaluate(3)
    first = (random.random(), numpy.random.random())
    generic.seed_like_simple_evaluate(3)
    assert (random.random(), numpy.random.random()) == first
    # as simple_evaluate: random takes the run's seed, numpy lm-eval's 1234
    assert first[0] == random.Random(3).random()
    assert first[1] == numpy.random.RandomState(1234).random_sample()
    generic.seed_like_simple_evaluate(4)
    assert numpy.random.random() == first[1]  # numpy does not follow the run seed


def test_response_counts_sum_over_repeats(tmp_path, monkeypatch):
    """repeats=2: the failure threshold sees every repeat's failures, not
    the last one's."""
    rows = _gsm8k_rows([("#### 4", 1.0), ("", 0.0), ("#### 6", 1.0), ("#### 7", 1.0)])
    outcome, _ = _mixed_run(
        tmp_path, monkeypatch, [_gsm8k()], samples={"gsm8k": rows}, repeats=2, max_failed_frac="1"
    )
    assert outcome["responses"]["gsm8k"] == {"docs": 8, "empty": 2, "errors": 0}
    assert outcome["responses_failed"] == 2 and outcome["responses_total"] == 8


def test_failed_requests_are_dropped_in_both_modes(tmp_path, monkeypatch):
    """Each repeat's cache cleanup drops chat_if's ERROR_MARKER and
    include's ERROR_LL answers, so a resumed run retries them."""
    seen = []
    monkeypatch.setattr(
        chat_if, "drop_errors_from_cache", lambda d: seen.append(("chat", d)) or 1
    )
    monkeypatch.setattr(
        include, "drop_errors_from_cache", lambda d: seen.append(("base", d)) or 2
    )
    assert generic.drop_failed_requests(tmp_path) == 3
    assert seen == [("chat", tmp_path), ("base", tmp_path)]

    cleaned = []

    def recorder(cache_dir):
        cleaned.append(cache_dir)
        return 0

    recorder._recorder = True
    monkeypatch.setattr(generic, "drop_failed_requests", recorder)
    _mixed_run(tmp_path / "run", monkeypatch, [_gsm8k()], repeats=2)
    assert cleaned == [
        tmp_path / "run" / f"repeat-{k}" / "lm_cache" / generic.cache_key("m", "m", 1234 + k)
        for k in range(2)
    ]


def test_drop_failed_requests_on_a_real_cache(tmp_path):
    sqlitedict = pytest.importorskip("sqlitedict")
    with sqlitedict.SqliteDict(str(tmp_path / "cache_rank0.db"), autocommit=True) as db:
        db["ll"] = include.ERROR_LL
        db["gen"] = chat_if.ERROR_MARKER
        db["ok"] = (-1.5, True)
    assert generic.drop_failed_requests(tmp_path) == 2
    with sqlitedict.SqliteDict(str(tmp_path / "cache_rank0.db")) as db:
        assert dict(db) == {"ok": (-1.5, True)}


def test_primary_metric_is_the_first_metric_list_entry(tmp_path, monkeypatch):
    monkeypatch.setattr(generic, "task_index", lambda: ["gpqa"])
    bench = generic.LMEval(_config(tmp_path, tasks="gpqa"))
    task = _task(metrics=["acc", "acc_norm"], name="gpqa")
    assert bench.primary_metrics({"gpqa": task}) == {"gpqa": "acc"}


def _repeated_run(tmp_path, monkeypatch, values, **config):
    """run() over one base task with simple_evaluate faked to answer the
    k-th call with values[k]; returns the outcome and the calls."""
    task = _task(name="hellaswag")
    monkeypatch.setattr(generic, "task_index", lambda: ["hellaswag"])
    monkeypatch.setattr(generic, "load_tasks", lambda names: ({"hellaswag": task}, {}))
    calls = []

    def fake_simple_evaluate(**kwargs):
        calls.append(kwargs)
        return {
            "results": {"hellaswag": {"acc,none": values[len(calls) - 1]}},
            "n-samples": {"hellaswag": {"effective": 10}},
        }

    monkeypatch.setattr(generic, "run_simple_evaluate", fake_simple_evaluate)
    monkeypatch.setattr(
        generic.LMEval,
        "make_lm",
        lambda self, mode, base_url, served, seed: SimpleNamespace(
            mode=mode, seed=seed
        ),
    )
    monkeypatch.setattr(generic, "drop_failed_requests", lambda cache_dir: 0)
    run_config = RunConfig(
        model=config.pop("model", "m"),
        output_dir=tmp_path,
        options={"tasks": "hellaswag", **config.pop("options", {})},
        **config,
    )
    return generic.LMEval(run_config).run("http://s/v1", "m"), calls


def test_repeats_average_and_reseed(tmp_path, monkeypatch):
    """repeats=k: k passes, each with its own LM seed (seed + 1234 + k) and
    the run's random_seed; the headline averages all k."""
    outcome, calls = _repeated_run(
        tmp_path, monkeypatch, [0.2, 0.4, 0.9], repeats=3, seed=5
    )
    assert outcome["value"] == pytest.approx((0.2 + 0.4 + 0.9) / 3)
    assert [r["value"] for r in outcome["per_repeat"]] == [0.2, 0.4, 0.9]
    assert [c["model"].seed for c in calls] == [5 + 1234, 5 + 1234 + 1, 5 + 1234 + 2]
    assert {c["random_seed"] for c in calls} == {5}
    assert [c["use_cache"] for c in calls] == [
        str(
            tmp_path
            / f"repeat-{k}"
            / "lm_cache"
            / generic.cache_key("m", "m", 5 + 1234 + k)
            / "cache"
        )
        for k in range(3)
    ]


def test_the_response_cache_is_keyed_on_model_and_seed(tmp_path, monkeypatch):
    """The harness keys cached responses by request only: a second model, or
    another seed, in the same run dir must not replay the first one's."""
    dirs = []

    def run(model, seed, served="m"):
        _, calls = _repeated_run(tmp_path, monkeypatch, [0.5], model=model, seed=seed)
        (call,) = calls
        dirs.append(Path(call["use_cache"]).parent)
        return dirs[-1]

    a = run("org/model-a", 0)
    assert run("org/model-a", 0) == a  # a resume finds its cache
    b = run("org/model-b", 0)
    c = run("org/model-a", 1)
    assert len({a, b, c}) == 3
    assert all(d.parent == tmp_path / "repeat-0" / "lm_cache" for d in (a, b, c))
    assert a.name == generic.cache_key("org/model-a", "m", 0 + 1234)


def test_limit_and_num_fewshot_reach_the_harness(tmp_path, monkeypatch):
    _, calls = _repeated_run(
        tmp_path, monkeypatch, [0.5], limit=7, options={"num_fewshot": "3"}
    )
    (call,) = calls
    assert call["limit"] == 7
    assert call["num_fewshot"] == 3
    _, calls = _repeated_run(tmp_path / "default", monkeypatch, [0.5])
    assert calls[0]["limit"] is None and calls[0]["num_fewshot"] is None
