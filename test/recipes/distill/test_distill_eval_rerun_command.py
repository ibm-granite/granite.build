#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""recipes/distill/distill-eval/rerun_command.py, against recorded build state.

The fixtures under fixtures/distill_eval_rerun/ are a distill build as the gb CLI
reports it (`gb build status/describe --format json`, and the archive's
parameters-applied.yaml): CKPT_LADDER 1000,2000, a screening subset on rung 1000
and FULL_EVAL_SET safety-eval,math-eval,bfcl,olmes-gsm-symbolic on rung 2000, with

    eval-olmes-gsm-symbolic-ck2000      failed on every attempt, its URI registered
    eval-judged-salad-ck1000            failed, then succeeded on the build's retry
    eval-bfcl-v3-ck1000-generate        failed, so eval-bfcl-v3-ck1000 never ran
    eval-unitxt-attaq-ck2000            never dispatched

and so no results-ck<N> or results-combined dispatched. The target list is a real
render of recipes/distill/distill with those parameters.

No gbserver is involved: the gb CLI is replaced by a reader of those files.
"""

import copy
import importlib.util
import json
import pathlib
import shlex
import subprocess

import pytest
import yaml

_REPO = pathlib.Path(__file__).resolve().parents[3]
_RECIPE = _REPO / "recipes" / "distill" / "distill-eval"
_SCRIPT = _RECIPE / "rerun_command.py"
_SITE = _REPO / "recipes" / "distill" / "site.example.yaml"
_CATALOG_FILE = _REPO / "recipes" / "post-training" / "eval-catalog.yaml"
_FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures" / "distill_eval_rerun"
_BUILD_ID = "5f0c2d1e-7a3b-4c9d-8e6f-0123456789ab"
_ROOT = f"/shared/distill/run1/{_BUILD_ID}"

_spec = importlib.util.spec_from_file_location("distill_eval_rerun_command", _SCRIPT)
rc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rc)

_CATALOG = yaml.safe_load(_CATALOG_FILE.read_text(encoding="utf-8"))["EVAL_CATALOG"]


def _status():
    return json.loads((_FIXTURES / "distill_build_status.json").read_text())


def _definition():
    return json.loads((_FIXTURES / "distill_build_describe.json").read_text())


def _applied():
    return yaml.safe_load(
        (_FIXTURES / "distill_build_parameters_applied.yaml").read_text()
    )


def _mark_all_success(status):
    seen = set()
    for t in status["targets"]:
        t["status"] = "success"
        seen.add(t["target_name"])
    for d in _definition():
        if d["target_name"] not in seen:
            status["targets"].append(
                {
                    "target_name": d["target_name"],
                    "status": "success",
                    "input_artifacts": [],
                    "output_artifacts": [],
                }
            )
    return status


# ─── plan() ───────────────────────────────────────────────────────────────────


def test_the_recorded_build_reruns_exactly_its_failed_evals():
    params, notes = rc.plan(_status(), _definition(), _CATALOG)
    assert params["EVALS"] == "1000:bfcl-v3;2000:olmes-gsm-symbolic,unitxt-attaq"
    assert params["EXPORTS"] == (
        f"1000=env://{_ROOT}/export-1000,2000=env://{_ROOT}/export-2000"
    )
    assert notes == []


def test_a_fully_measured_build_needs_nothing():
    params, notes = rc.plan(_mark_all_success(_status()), _definition(), _CATALOG)
    assert params is None and notes == []


def test_whole_rungs_reruns_every_eval_of_a_failed_rung():
    params, _ = rc.plan(_status(), _definition(), _CATALOG, whole_rungs=True)
    rungs = dict(spec.split(":") for spec in params["EVALS"].split(";"))
    assert rungs["1000"].split(",") == ["lmeval-gsm8k", "judged-salad", "bfcl-v3"]
    assert len(rungs["2000"].split(",")) == 8


def test_a_lost_results_check_with_its_evals_done_is_noted_not_planned():
    status = _mark_all_success(_status())
    for t in status["targets"]:
        if t["target_name"] == "results-ck2000":
            t["status"] = "failed"
    params, notes = rc.plan(status, _definition(), _CATALOG)
    assert params is None
    assert len(notes) == 1 and "results-ck2000" in notes[0]
    params, _ = rc.plan(status, _definition(), _CATALOG, whole_rungs=True)
    assert params["EVALS"].startswith("2000:")


def test_only_the_table_lost_is_noted():
    status = _mark_all_success(_status())
    for t in status["targets"]:
        if t["target_name"] == "results-combined":
            t["status"] = "failed"
    params, notes = rc.plan(status, _definition(), _CATALOG)
    assert params is None
    assert notes and "results-combined" in notes[0]


def test_a_lost_export_is_reported_not_planned():
    status = _status()
    status["targets"] = [
        t
        for t in status["targets"]
        if not (t["target_name"] == "export-2000" or "-ck2000" in t["target_name"])
    ]
    params, notes = rc.plan(status, _definition(), _CATALOG)
    assert params["EVALS"] == "1000:bfcl-v3"
    assert params["EXPORTS"] == f"1000=env://{_ROOT}/export-1000"
    assert any("rungs 2000" in n for n in notes)


def test_a_distill_eval_builds_models_come_from_its_eval_inputs():
    """A distill-eval build has no export-<N>; the eval's input is the model."""
    status = copy.deepcopy(_status())
    status["targets"] = [
        t
        for t in status["targets"]
        if t["target_name"].startswith(("eval-", "export-"))
        and not t["target_name"][7:].isdigit()
    ]
    for t in status["targets"]:
        for a in t["input_artifacts"]:
            a["uri"] = a["uri"].replace(f"env://{_ROOT}/export-", "hf://org/m-")
    definition = [
        d
        for d in _definition()
        if d["target_name"].startswith(("eval-", "export-"))
        and not d["target_name"][7:].isdigit()
    ]
    params, _ = rc.plan(status, definition, _CATALOG)
    assert params["EXPORTS"] == "1000=hf://org/m-1000,2000=hf://org/m-2000"


def test_a_rung_without_a_recorded_model_is_an_error():
    status = _status()
    for t in status["targets"]:
        if t["target_name"] == "export-1000":
            t["output_artifacts"] = []
        if "-ck1000" in t["target_name"]:
            t["input_artifacts"] = []
    with pytest.raises(rc.RerunError, match="1000"):
        rc.plan(status, _definition(), _CATALOG)


def test_an_eval_missing_from_the_catalog_is_an_error():
    definition = _definition() + [{"target_name": "eval-no-such-eval-ck1000"}]
    with pytest.raises(rc.RerunError):
        rc.plan(_status(), definition, _CATALOG)


@pytest.mark.parametrize(
    "name, matches",
    [
        ("eval-lmeval-gsm8k-ck1000", "eval"),
        ("eval-bfcl-v3-ck2000", "eval"),
        ("eval-lmeval-include-ar-de-es-fr-ck500", "eval"),
        ("eval-bfcl-v3-ck2000-generate", "generate"),
        ("export-1000", "export"),
        ("results-ck1000", "results"),
        ("results-combined", None),
        ("divergence-1000", None),
        # The retired recipes' names are not this recipe's targets.
        ("eval-transfer-1000", None),
        ("export-sage-ck1000", None),
        ("export-combined", None),
    ],
)
def test_target_name_patterns_are_distills(name, matches):
    got = {
        "eval": rc._EVAL_TARGET.match(name) and not name.startswith("eval-transfer"),
        "generate": rc._GENERATE_TARGET.match(name),
        "export": rc._EXPORT_TARGET.match(name),
        "results": rc._RESULTS_TARGET.match(name),
    }
    hits = [k for k, v in got.items() if v]
    assert hits == ([matches] if matches else []), name


def test_the_patterns_name_targets_distill_renders(tmp_path):
    """Every eval/export/results name the helper matches is one distill/build.yaml emits."""
    from gbcli.services.service_build import load_layered_params
    from gbcli.utils.buildutil import apply_parameters

    distill = _REPO / "recipes" / "distill" / "distill"
    merged = load_layered_params(
        str(distill / "build.yaml"), [str(_SITE), str(_CATALOG_FILE)]
    )
    # parameters.yaml ships RUN_NAME: "" (required, no default), and this render
    # does not carry a re-run's name.
    merged["RUN_NAME"] = merged.get("RUN_NAME") or "render-check"
    text = apply_parameters(
        (distill / "build.yaml").read_text(encoding="utf-8"),
        ["SCREEN_EVALS=lmeval-gsm8k,bfcl-v3", "FULL_EVAL_RUNGS=8000"],
        merged,
        str(tmp_path),
    )
    names = set(yaml.safe_load(text)["granite.build"]["targets"])
    assert {n for n in names if rc._EVAL_TARGET.match(n)}
    assert {n for n in names if rc._EXPORT_TARGET.match(n)}
    assert {n for n in names if rc._GENERATE_TARGET.match(n)}
    assert {n for n in names if rc._RESULTS_TARGET.match(n)}
    assert rc._COMBINED in names


# ─── overrides() and the render check ─────────────────────────────────────────


def test_overrides_carry_recipe_knobs_only():
    defaults = yaml.safe_load((_RECIPE / "parameters.yaml").read_text())
    site = set(yaml.safe_load(_SITE.read_text())) | set(
        yaml.safe_load(_CATALOG_FILE.read_text())
    )
    extra = rc.overrides(_applied(), defaults, site)
    # Read by distill-eval and different from its default. FULL_EVAL_SET is not
    # carried: the re-run names its evals outright (EVALS).
    assert extra == {"EVAL_SCORE_MEMORY": "32"}


def test_the_planned_parameters_render():
    params, _ = rc.plan(_status(), _definition(), _CATALOG)
    params.update(RUN_NAME="run1")
    targets = rc.render_check(_SITE, {"EVAL_SCORE_MEMORY": "32", **params})
    assert sorted(targets) == [
        "eval-bfcl-v3-ck1000",
        "eval-bfcl-v3-ck1000-generate",
        "eval-olmes-gsm-symbolic-ck2000",
        "eval-unitxt-attaq-ck2000",
        "results-ck1000",
        "results-ck2000",
        "results-combined",
    ]


# ─── main(), with the gb CLI replaced by the fixtures ─────────────────────────


@pytest.fixture(name="fake_gb")
def _fake_gb(monkeypatch):
    calls = []
    state = {"status": _status(), "applied": _applied()}

    def run(cmd, **kw):
        calls.append(cmd)
        assert cmd[0] == "gb" and "env" in kw
        sub = cmd[2]
        if sub == "status":
            out = json.dumps(state["status"])
        elif sub == "describe":
            out = json.dumps(_definition())
        elif sub == "init":
            dest = pathlib.Path(cmd[3])
            dest.mkdir(parents=True)
            (dest / "parameters-applied.yaml").write_text(
                yaml.safe_dump(state["applied"])
            )
            out = ""
        else:
            raise AssertionError(cmd)
        return subprocess.CompletedProcess(cmd, 0, out, "")

    monkeypatch.setattr(rc.subprocess, "run", run)
    return calls, state


def _command(stdout):
    return shlex.split(stdout.replace("\\\n", " "))


def test_main_prints_a_distill_eval_command(fake_gb, capsys):
    calls, _ = fake_gb
    assert rc.main([_BUILD_ID, "--site", str(_SITE)]) == 0
    out = capsys.readouterr().out
    argv = _command(out)
    assert argv[:5] == [
        "gb",
        "build",
        "start",
        "-f",
        "recipes/distill/distill-eval/build.yaml",
    ]
    assert argv[5:7] == ["--param-file", str(_SITE)]
    assert argv[7:9] == ["--param-file", "recipes/post-training/eval-catalog.yaml"]
    params = dict(a.split("=", 1) for a in argv[10::2])
    assert argv[9::2] == ["--param"] * len(params)
    assert params["EVALS"] == "1000:bfcl-v3;2000:olmes-gsm-symbolic,unitxt-attaq"
    assert params["RUN_NAME"] == "run1"
    # A new build writes under its own build id; no tag or experiment is needed.
    assert "RERUN_TAG" not in params and "EXPERIMENT" not in params
    assert params["EVAL_SCORE_MEMORY"] == "32"
    assert [c[2] for c in calls] == ["status", "describe", "init"]


def test_main_never_prints_site_values(fake_gb, capsys):
    assert rc.main([_BUILD_ID, "--site", str(_SITE)]) == 0
    out = capsys.readouterr().out
    params = dict(a.split("=", 1) for a in _command(out)[10::2])
    site = yaml.safe_load(_SITE.read_text())
    assert not set(params) & set(site)
    assert not set(params) & set(yaml.safe_load(_CATALOG_FILE.read_text()))
    # EVAL_PARTITION is in the build's applied parameters and must not ride along.
    assert "gpu-preemptible" not in out


def test_main_defaults_to_the_users_site_file(fake_gb, capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    assert rc.main([_BUILD_ID]) == 1
    assert "pass --site" in capsys.readouterr().err
    site = tmp_path / ".granite.build" / "local-env" / "distill-site.yaml"
    site.parent.mkdir(parents=True)
    site.write_text(_SITE.read_text())
    assert rc.main([_BUILD_ID]) == 0
    argv = _command(capsys.readouterr().out)
    # The EXPANDED site path, not the ~-containing default: a shell-quoted ~
    # is never expanded, so printing the raw arg would emit a command that
    # fails when pasted.
    import os as _os

    assert argv[5:7] == [
        "--param-file",
        _os.path.expanduser("~/.granite.build/local-env/distill-site.yaml"),
    ]


def test_main_refuses_a_running_build(fake_gb, capsys):
    _, state = fake_gb
    state["status"]["details"]["status"] = "running"
    assert rc.main([_BUILD_ID, "--site", str(_SITE)]) == 2
    assert capsys.readouterr().out == ""
    assert rc.main([_BUILD_ID, "--site", str(_SITE), "--allow-running"]) == 0


def test_main_with_nothing_to_rerun_prints_nothing(fake_gb, capsys):
    _, state = fake_gb
    state["status"] = _mark_all_success(state["status"])
    assert rc.main([_BUILD_ID, "--site", str(_SITE)]) == 0
    assert capsys.readouterr().out == ""


def test_main_needs_the_catalog_layer(fake_gb, capsys, tmp_path):
    missing = tmp_path / "no-catalog.yaml"
    assert rc.main([_BUILD_ID, "--site", str(_SITE), "--catalog", str(missing)]) == 1
    assert "pass --catalog" in capsys.readouterr().err


def test_a_gb_failure_is_reported(monkeypatch, capsys):
    monkeypatch.setattr(
        rc.subprocess,
        "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 1, "", "unreachable"),
    )
    assert rc.main([_BUILD_ID, "--site", str(_SITE)]) == 1
    assert "unreachable" in capsys.readouterr().err
