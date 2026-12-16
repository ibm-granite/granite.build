"""The olmes bridge (src/olmes.py).

Unit tests fake the side venv (the driver call); the pins are checked against
extras.sh and the requirements header against olmes.in when the family's
files are beside the tests. test_real_side_venv_* run OLMES itself and need
GRANITE_OLMES_HOME (an olmes/extras.sh install, e.g. the image's) plus the
MultiPL-E data (online, or a prefetched HF cache).
"""

import json
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from granite_evals import registry
from granite_evals.benchmarks import olmes as mod
from granite_evals.registry import RunConfig

FAMILY = Path(__file__).resolve().parents[1]
CHAT_LEAF = {
    "spec": "suite::x",
    "leaf": "a::x",
    "config": {"task_name": "a", "metadata": {"alias": "a::x"}},
    "task_name": "a",
    "use_chat_format": True,
    "primary_metric": "exact_match",
    "dataset_path": "/opt/olmes/data/a",
    "dataset_name": None,
    "revision": None,
}


def _leaf(name, chat=False, dataset=None, revision=None, spec=None):
    return {
        **CHAT_LEAF,
        "spec": spec or name,
        "leaf": name,
        "task_name": name.split("::")[0],
        "config": {"task_name": name.split("::")[0], "metadata": {"alias": name}},
        "use_chat_format": chat,
        "dataset_path": dataset,
        "revision": revision,
    }


def _row(alias, score, n, idx=None):
    return {
        "task_name": alias.split("::")[0],
        "task_config": {"metadata": {"alias": alias}, "primary_metric": "m"},
        "num_instances": n,
        "task_idx": idx,
        "metrics": {"primary_score": score, "m": score, "extra_metrics": {}},
    }


class FakeHarness:
    """Stands in for _call_driver: answers resolve with `leaves` and run by
    writing `rows` and one predictions file (with `errors` llm_error outputs)."""

    def __init__(self, leaves, rows=(), outputs=4, errors=0):
        self.leaves, self.rows, self.outputs, self.errors = (
            leaves,
            list(rows),
            outputs,
            errors,
        )
        self.requests = {}

    def __call__(self, bench, command, request, workdir):
        self.requests[command] = request
        workdir.mkdir(parents=True, exist_ok=True)
        if command == "resolve":
            Path(request["output"]).write_text(json.dumps(self.leaves))
        else:
            out = Path(request["output_dir"])
            (out / "metrics-all.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in self.rows)
            )
            outputs = [{"continuation": "x"}] * (self.outputs - self.errors) + [
                {"continuation": "", "llm_error": "Connection error"}
            ] * self.errors
            (out / "task-000-a-predictions.jsonl").write_text(
                json.dumps({"model_output": outputs}) + "\n"
            )

        class P:
            returncode = 0

        return P()


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "olmes-home"
    (h / ".venv" / "bin").mkdir(parents=True)
    (h / ".venv" / "bin" / "python").write_text("")
    (h / "granite_driver.py").write_text("")
    (h / ".granite-commit").write_text(mod.OLMES_COMMIT + "\nabc  patches/0001.patch\n")
    (h / "granite-freeze.txt").write_text("litellm==1\n")
    monkeypatch.setattr(mod, "OLMES_HOME", h)
    return h


def make(tmp_path, monkeypatch, harness, **kw):
    options = kw.pop("options", {"task": "a::x"})
    model = kw.pop("model", "m")
    monkeypatch.setattr(mod.Olmes, "_call_driver", lambda self, *a: harness(self, *a))
    return registry.get("olmes")(
        RunConfig(model=model, output_dir=tmp_path / "out", options=options, **kw)
    )


# -- pins and inputs ---------------------------------------------------------------


def test_pins_agree_with_extras_sh():
    extras = FAMILY / "extras.sh"
    if not extras.exists():
        pytest.skip("extras.sh is not beside the tests")
    text = extras.read_text()
    assert f"COMMIT={mod.OLMES_COMMIT}" in text
    assert f"TREE_SHA256={mod.OLMES_TREE_SHA256}" in text
    for patch in sorted((FAMILY / "patches").glob("*.patch")):
        assert patch.read_text().startswith("granite.build patch "), patch.name


def test_requirements_header_names_every_olmes_in_pin():
    if not (FAMILY / "olmes.in").exists():
        pytest.skip("olmes.in is not beside the tests")
    header = [
        line
        for line in (FAMILY / "olmes-requirements.txt").read_text().splitlines()
        if line.startswith("#")
    ]
    start = next(
        i for i, line in enumerate(header) if "Compiled from (olmes.in):" in line
    )
    block = " ".join(line.lstrip("# ").strip() for line in header[start:])
    pins = [
        line.split(" #")[0].strip()
        for line in (FAMILY / "olmes.in").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    for pin in pins:
        assert re.sub(r"\s+", " ", pin) in block, pin
    body = [
        line
        for line in (FAMILY / "olmes-requirements.txt").read_text().splitlines()
        if line and not line.startswith(("#", " "))
    ]
    assert not [
        line for line in body if re.match(r"(nvidia-|triton|vllm|xformers)", line)
    ], "GPU packages in the side venv"


# -- options -----------------------------------------------------------------------


def test_option_validation(tmp_path, monkeypatch, home):
    h = FakeHarness([CHAT_LEAF])
    with pytest.raises(SystemExit, match="task=<OLMES"):
        make(tmp_path, monkeypatch, h, options={})
    with pytest.raises(SystemExit, match="api must be one of"):
        make(tmp_path, monkeypatch, h, options={"task": "a", "api": "x"})
    with pytest.raises(SystemExit, match="repeats come from the task spec"):
        make(tmp_path, monkeypatch, h, repeats=3)
    with pytest.raises(SystemExit, match="dataset/dataset_revision do not apply"):
        make(tmp_path, monkeypatch, h, dataset="/x")
    with pytest.raises(SystemExit, match="max_failed_frac must be in"):
        make(tmp_path, monkeypatch, h, options={"task": "a", "max_failed_frac": "2"})


def test_install_marker_is_checked(tmp_path, monkeypatch, home):
    (home / ".granite-commit").write_text("deadbeef\n")
    with pytest.raises(SystemExit, match="bad or missing .granite-commit"):
        make(tmp_path, monkeypatch, FakeHarness([CHAT_LEAF]))


def test_auto_route_follows_use_chat_format(tmp_path, monkeypatch, home):
    assert make(tmp_path, monkeypatch, FakeHarness([CHAT_LEAF])).route == "chat"
    assert (
        make(tmp_path, monkeypatch, FakeHarness([_leaf("g::x")])).route == "completions"
    )
    mixed = FakeHarness([CHAT_LEAF, _leaf("g::x")])
    with pytest.raises(SystemExit, match="mixes chat and non-chat"):
        make(tmp_path, monkeypatch, mixed)
    assert (
        make(tmp_path, monkeypatch, mixed, options={"task": "s", "api": "chat"}).route
        == "chat"
    )


# -- run -----------------------------------------------------------------------------


def test_run_pins_datasets_applies_limit_and_routes(tmp_path, monkeypatch, home):
    leaves = [
        _leaf("gsm_symbolic::olmo3", dataset=mod.GSM_SYMBOLIC_REPO),
        _leaf("other::x", dataset="someone/else"),
    ]
    h = FakeHarness(
        leaves,
        rows=[_row("gsm_symbolic::olmo3", 0.5, 4, 0), _row("other::x", 0.25, 2, 1)],
    )
    b = make(tmp_path, monkeypatch, h, options={"task": "two"}, limit=3, workers=16)
    out = b.run("http://127.0.0.1:8000/v1", "policy")
    req = h.requests["run"]
    assert req["model"] == "text-completion-openai/policy"
    assert req["model_args"] == {
        "api_base_url": "http://127.0.0.1:8000/v1",
        "max_length": 8192,
    }
    assert req["batch_size"] == 16
    assert [c.get("revision") for c in req["task_configs"]] == [
        mod.GSM_SYMBOLIC_REVISION,
        None,
    ]
    assert [c["limit"] for c in req["task_configs"]] == [3, 3]
    assert out["unpinned_datasets"] == ["someone/else"]
    assert out["dataset_pins"] == {mod.GSM_SYMBOLIC_REPO: mod.GSM_SYMBOLIC_REVISION}
    assert (
        out["value"] == pytest.approx(0.375)
        and out["headline"] == "mean of the tasks' primary_score"
    )
    assert out["n"] == 6 and out["api"] == "completions"
    assert (
        out["harness"]["commit"] == mod.OLMES_COMMIT and out["harness"]["freeze_sha256"]
    )


def test_a_conflicting_dataset_pin_is_refused(tmp_path, monkeypatch, home):
    h = FakeHarness([_leaf("g::x", dataset=mod.MULTIPL_E_REPO, revision="0" * 40)])
    with pytest.raises(SystemExit, match="pins nuprl/MultiPL-E"):
        make(tmp_path, monkeypatch, h).run("u", "p")


def test_suite_headline_is_olmes_own_aggregate(tmp_path, monkeypatch, home):
    leaves = [
        _leaf("a::x", chat=True, spec="suite::x"),
        _leaf("b::x", chat=True, spec="suite::x"),
    ]
    rows = [_row("suite::x", 0.9, 2), _row("a::x", 1.0, 3, 0), _row("b::x", 0.8, 3, 1)]
    out = make(
        tmp_path, monkeypatch, FakeHarness(leaves, rows), options={"task": "suite::x"}
    ).run("u", "p")
    assert out["value"] == 0.9 and out["headline"] == "suite suite::x aggregate"
    assert sorted(out["per_task"]) == ["a::x", "b::x"] and out["n"] == 6


def test_single_task_headline(tmp_path, monkeypatch, home):
    out = make(
        tmp_path, monkeypatch, FakeHarness([CHAT_LEAF], [_row("a::x", 0.7, 5, 0)])
    ).run("u", "p")
    assert (out["value"], out["headline"], out["n"]) == (
        0.7,
        "the task's primary_score",
        5,
    )
    assert out["incomplete"] is False and out["responses_total"] == 4


def test_api_errors_are_failed_requests_not_model_losses(tmp_path, monkeypatch, home):
    h = FakeHarness([CHAT_LEAF], [_row("a::x", 0.5, 4, 0)], outputs=4, errors=1)
    with pytest.raises(SystemExit, match="responses_failed 1/4"):
        make(tmp_path, monkeypatch, h).run("u", "p")
    out = make(
        tmp_path, monkeypatch, h, options={"task": "a::x", "max_failed_frac": "0.5"}
    ).run("u", "p")
    assert (out["responses_failed"], out["incomplete"]) == (1, True)


def test_missing_task_metrics_fail(tmp_path, monkeypatch, home):
    h = FakeHarness([CHAT_LEAF, _leaf("b::x", chat=True)], [_row("a::x", 0.5, 4, 0)])
    with pytest.raises(SystemExit, match="no metrics for 1 task"):
        make(tmp_path, monkeypatch, h, options={"task": "s"}).run("u", "p")


def _interrupted(tmp_path, monkeypatch, **kw):
    """A run that finished task 0's files and died before metrics-all.jsonl."""
    h = FakeHarness([CHAT_LEAF], [_row("a::x", 0.5, 4, 0)])
    b = make(tmp_path, monkeypatch, h, **kw)
    b.run("http://node1:8000/v1", "p")
    out = b.config.output_dir / "olmes"
    (out / "metrics-all.jsonl").unlink()
    done = out / "task-000-a-metrics.json"
    done.write_text("{}")
    return h, done


def test_a_rerun_with_another_limit_clears_an_interrupted_runs_task_files(
    tmp_path, monkeypatch, home
):
    h, done = _interrupted(tmp_path, monkeypatch, limit=2)
    make(tmp_path, monkeypatch, h).run("http://node1:8000/v1", "p")
    assert not done.exists()


@pytest.mark.parametrize(
    "change",
    [
        {"served": "other"},
        # Another checkpoint under the same served name (two .../hf_model exports).
        {"model": "/ckpt/run-b/hf_model"},
        {"options": {"task": "a::x", "max_length": "4096"}},
    ],
)
def test_a_rerun_with_another_model_or_args_starts_clean(
    tmp_path, monkeypatch, home, change
):
    h, done = _interrupted(tmp_path, monkeypatch, limit=2)
    served = change.pop("served", "p")
    make(tmp_path, monkeypatch, h, limit=2, **change).run("http://node1:8000/v1", served)
    assert not done.exists()


def test_a_retry_keeps_what_the_interrupted_run_finished(tmp_path, monkeypatch, home):
    h, done = _interrupted(tmp_path, monkeypatch, limit=2)
    # A retry: same inputs, a new server (another node and port) and batch size.
    b = make(tmp_path, monkeypatch, h, limit=2, workers=7)
    b.run("http://node2:8123/v1", "p")
    assert done.exists()
    fp = json.loads((b.config.output_dir / "olmes" / mod.FINGERPRINT_FILE).read_text())
    assert fp["task_configs"][0]["limit"] == 2 and "api_base_url" not in fp["model_args"]
    assert fp["model_path"] == "m" and fp["install_marker"][0] == mod.OLMES_COMMIT


def test_a_finished_run_is_never_reused(tmp_path, monkeypatch, home):
    h = FakeHarness([CHAT_LEAF], [_row("a::x", 0.5, 4, 0)])
    b = make(tmp_path, monkeypatch, h, limit=2)
    b.run("u", "p")  # finished: metrics-all.jsonl written
    done = b.config.output_dir / "olmes" / "task-000-a-metrics.json"
    done.write_text("{}")
    make(tmp_path, monkeypatch, h, limit=2).run("u", "p")
    assert not done.exists()


def test_a_new_image_never_reuses_an_older_images_tasks(tmp_path, monkeypatch, home):
    h, done = _interrupted(tmp_path, monkeypatch, limit=2)
    (home / ".granite-commit").write_text(mod.OLMES_COMMIT + "\ndef  patches/0004.patch\n")
    make(tmp_path, monkeypatch, h, limit=2).run("http://node1:8000/v1", "p")
    assert not done.exists()


def test_a_new_side_venv_never_reuses_an_older_ones_tasks(tmp_path, monkeypatch, home):
    h, done = _interrupted(tmp_path, monkeypatch, limit=2)
    (home / "granite-freeze.txt").write_text("litellm==2\n")
    make(tmp_path, monkeypatch, h, limit=2).run("http://node1:8000/v1", "p")
    assert not done.exists()


def test_a_retry_reruns_a_task_whose_predictions_were_torn(tmp_path, monkeypatch, home):
    h, done = _interrupted(tmp_path, monkeypatch, limit=2)
    out = done.parent
    torn = out / "task-001-b-predictions.jsonl"
    torn.write_text('{"model_output": [')
    (out / "task-001-b-metrics.json").write_text("{}")
    make(tmp_path, monkeypatch, h, limit=2).run("http://node2:8123/v1", "p")
    assert done.exists() and not (out / "task-001-b-metrics.json").exists()
    assert not torn.exists()


def test_task_files_without_a_fingerprint_are_cleared(tmp_path, monkeypatch, home):
    h = FakeHarness([CHAT_LEAF], [_row("a::x", 0.5, 4, 0)])
    out = tmp_path / "out" / "olmes"
    out.mkdir(parents=True)
    stale = out / "task-007-old-predictions.jsonl"
    stale.write_text(json.dumps({"model_output": [{"llm_error": "old"}]}) + "\n")
    assert make(tmp_path, monkeypatch, h).run("u", "p")["responses_failed"] == 0
    assert not stale.exists()


def test_a_task_without_a_primary_score_is_named(tmp_path, monkeypatch, home):
    leaves = [_leaf("a::x", chat=True), _leaf("b::x", chat=True)]
    rows = [_row("a::x", 0.5, 4, 0), _row("b::x", None, 4, 1)]
    with pytest.raises(SystemExit, match="no primary_score for 1 task.*b::x"):
        make(
            tmp_path, monkeypatch, FakeHarness(leaves, rows), options={"task": "s"}
        ).run("u", "p")


# -- the real side venv ---------------------------------------------------------------

REAL_HOME = os.environ.get("GRANITE_OLMES_HOME")
real = pytest.mark.skipif(
    not REAL_HOME, reason="GRANITE_OLMES_HOME (an olmes/extras.sh install) is not set"
)


class _Server:
    """An OpenAI-compatible stub: answers the MultiPL-E sh strlen prompt with a
    correct body and every other prompt with a wrong one; records requests."""

    def __init__(self):
        self.requests = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                req = json.loads(self.rfile.read(int(self.headers["content-length"])))
                outer.requests.append((self.path, req))
                prompt = req.get("prompt") or json.dumps(req.get("messages"))
                text = (
                    '    echo "${#1}"\n}\n'
                    if "strlen() {" in prompt
                    else "    echo 7\n}\n"
                )
                usage = {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
                if self.path.endswith("/chat/completions"):
                    choice = {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": text},
                    }
                else:
                    choice = {
                        "index": 0,
                        "finish_reason": "stop",
                        "text": text,
                        "logprobs": None,
                    }
                body = json.dumps(
                    {
                        "id": "x",
                        "object": "x",
                        "created": 0,
                        "model": req["model"],
                        "usage": usage,
                        "choices": [choice],
                    }
                ).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@real
def test_real_side_venv_grades_multipl_e_sh_in_the_job(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "OLMES_HOME", Path(REAL_HOME))
    server = _Server()
    spec = json.dumps(
        {
            "task_name": "multipl_e_humaneval:sh::olmo3",
            "generation_kwargs": {"repeats": 1},
            "metric_kwargs": {"pass_at_ks": [1]},
        }
    )
    b = registry.get("olmes")(
        RunConfig(model="m", output_dir=tmp_path, workers=32, options={"task": spec})
    )
    assert b.route == "completions"
    out = b.run(server.url, "policy")
    server.httpd.shutdown()
    n = out["n"]
    assert n == 158 and len(server.requests) == 158  # humaneval-sh rows at the pin
    assert {p for p, _ in server.requests} == {"/v1/completions"}
    assert all(r["stop"] == ["\n}"] for _, r in server.requests)  # patch 0004
    assert all(r["model"] == "policy" for _, r in server.requests)
    assert out["value"] == pytest.approx(
        1 / 158
    )  # strlen only, graded by patch 0003's executor
    assert out["dataset_pins"] == {mod.MULTIPL_E_REPO: mod.MULTIPL_E_REVISION}
    assert out["responses_failed"] == 0
