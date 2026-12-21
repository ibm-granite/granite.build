#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""recipes/pretrain/pretrain-eval: benchmark evals of existing exports, no training.

Rendered as `gb build start` renders it, with the parameters layered: the recipe's
parameters.yaml, then a site file (recipes/pretrain/site.example.yaml), then the eval
catalog layer (recipes/post-training/eval-catalog.yaml), then --param overrides.

The eval and results targets are the distill recipes' protocol: the CLI's renderer
has no template loader, so recipes/pretrain/pretrain, this recipe and the two distill
recipes carry the same text between marker comments. The tests hold the text equal,
and the rendered targets equal to the pretraining recipe's. What only this recipe
has is the EXPORTS / EVALS front end (distill-eval's) and the hub push of the
combined results (the pretraining recipe's).
"""

import pathlib
import re

import jinja2
import pytest
import yaml
from jinja2 import meta

from gbcli.services.service_build import get_params_from_file
from gbcli.utils.buildutil import apply_parameters

_REPO = pathlib.Path(__file__).resolve().parents[3]
_PRETRAIN = _REPO / "recipes" / "pretrain"
_SITE = _PRETRAIN / "site.example.yaml"
_CATALOG = _REPO / "recipes" / "post-training" / "eval-catalog.yaml"
_RECIPE = _PRETRAIN / "pretrain-eval"
_BUILD = _RECIPE / "build.yaml"
_PARAMS = _RECIPE / "parameters.yaml"
_TRAIN_BUILD = _PRETRAIN / "pretrain" / "build.yaml"
_TRAIN_PARAMS = _PRETRAIN / "pretrain" / "parameters.yaml"
_DISTILL_EVAL_BUILD = _REPO / "recipes" / "distill" / "distill-eval" / "build.yaml"
_SKYPILOT_STEPS = (
    _REPO / "configurations" / "assets" / "environments" / "skypilot" / "steps"
)

_STEP_SCHEMAS = {
    "space://steps/command": _REPO
    / "src/gbserver/builtins/steps/skypilot/command/step.yaml",
    **{
        f"space://steps/eval/{fam}": _SKYPILOT_STEPS / f"eval/{fam}/step.yaml"
        for fam in ("bfcl", "judged", "lmeval", "nemoskills", "olmes", "unitxt")
    },
}
_GENERIC_CONFIG = {
    "poll_interval_seconds",
    "log_retrieval_interval_seconds",
    "log_retrieval_mode",
    "compute_config",
    "launcher_config",
    # Read by the SkyPilot environment itself: the declared space secrets.
    "skypilot",
}
_BENCHMARK = re.compile(r"^(eval-.+-ck\d+(-generate)?|results-ck\d+|results-combined)$")
_SHARED = re.compile(
    r"^[ \t]*# >>> (shared eval [a-z]+) \(keep identical to [^)]+\)\n(.*?)^[ \t]*# <<< \1\n",
    re.M | re.S,
)
_HF_PUSH = ("# ─── hf push (shared with pretrain-eval) ───", "# ─── end hf push ───")

_RUNGS = (10000, 20000, 30000)
_EXPORTS = ",".join(f"{n}=env:///shared/run/b/export/ckpt_{n}/hf" for n in _RUNGS)
_TWO = (
    "10000=env:///shared/run/b/export/ckpt_10000/hf,"
    "30000=env:///shared/run/b/export/ckpt_30000/hf"
)
_ORG = "example-org"
_MARKER = re.compile(r"GB_ARTIFACT_ID:(\S+) GB_ARTIFACT_PATH:([^\"\s]+)")


# ─── Rendering ────────────────────────────────────────────────────────────────


def _yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _root():
    return f"{_yaml(_SITE)['WORKDIR_ROOT'].rstrip('/')}/test-run/{{{{ run_metadata.build_id }}}}"


def _layered(params_file=_PARAMS, catalog=True):
    merged = {}
    for layer in (params_file, _SITE) + ((_CATALOG,) if catalog else ()):
        merged.update(get_params_from_file(str(layer)))
    return merged


def _render_text(tmp_path, build=_BUILD, params_file=_PARAMS, catalog=True, **params):
    params.setdefault("RUN_NAME", "test-run")
    cli = [f"{k}={v}" for k, v in params.items()]
    return apply_parameters(
        build.read_text(encoding="utf-8"),
        cli,
        _layered(params_file, catalog),
        str(tmp_path),
    )


def _render(tmp_path, **params):
    params.setdefault("EXPORTS", _EXPORTS)
    return yaml.safe_load(_render_text(tmp_path, **params))


def _targets(rendered):
    return rendered["granite.build"]["targets"]


def _step(target):
    (step,) = target["steps"]
    return step


def _evals(targets, n):
    suffix = f"-ck{n}"
    return [
        t[len("eval-") : -len(suffix)]
        for t in targets
        if t.startswith("eval-") and t.endswith(suffix)
    ]


def _expand(names):
    cat = _yaml(_CATALOG)
    out = set()
    for s in names:
        out |= set(cat["EVAL_SETS"].get(s, [s]))
    return [e for e in cat["EVAL_CATALOG"] if e in out]


def _all_renders(tmp_path):
    yield _render(tmp_path, SCREEN_EVALS="base-eval,bfcl-v3")
    yield _render(tmp_path, SCREEN_EVALS="lmeval-base-core", FULL_EVAL_RUNGS="30000")
    yield _render(
        tmp_path,
        EXPORTS=_TWO,
        EVALS="10000:unitxt-attaq,bfcl-v3;30000:nemoskills-bigcodebench",
    )
    yield _render(tmp_path, SCREEN_EVALS="smoke", LIMIT="2", HF_PUSH_ORG=_ORG)


def _walk(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def _cli_env():
    return jinja2.Environment(
        variable_start_string="$${",
        variable_end_string="}",
        block_start_string="<%",
        block_end_string="%>",
    )


# ─── It renders, and holds no training ────────────────────────────────────────


def test_renders_and_loads(tmp_path):
    text = _render_text(tmp_path, EXPORTS=_EXPORTS, SCREEN_EVALS="base-eval")
    assert "$${" not in text and "<%" not in text
    rendered = yaml.safe_load(text)
    assert rendered["granite.build"]["name"] == "pretrain-eval"
    assert _targets(rendered)


def test_retries_reuse_what_succeeded(tmp_path):
    retries = _render(tmp_path, SCREEN_EVALS="base-eval")["granite.build"]["retries"]
    assert retries["target_reuse_enabled"] is True
    assert retries["max_retries"] == int(_yaml(_PARAMS)["MAX_RETRIES"]) >= 3


def test_no_training_or_export_targets(tmp_path):
    for rendered in _all_renders(tmp_path):
        for name, target in _targets(rendered).items():
            assert _BENCHMARK.match(name) or name == "push-evals", name
            assert _step(target)["step_uri"] in _STEP_SCHEMAS, name


def test_one_eval_set_per_rung(tmp_path):
    full = ",".join(str(n) for n in _RUNGS)
    targets = _targets(
        _render(tmp_path, FULL_EVAL_RUNGS=full, FULL_EVAL_SET="base-eval")
    )
    for n in _RUNGS:
        assert _evals(targets, n) == _expand(["base-eval"]), n
        assert f"results-ck{n}" in targets
        assert targets[f"eval-lmeval-base-core-ck{n}"]["inputs"]["model"] == {
            "uri": f"env:///shared/run/b/export/ckpt_{n}/hf",
            "type": "model",
        }
    assert {v["binding"] for v in targets["results-combined"]["inputs"].values()} == {
        f"results-ck{n}.results" for n in _RUNGS
    }


def test_screening_applies_to_every_rung(tmp_path):
    targets = _targets(
        _render(
            tmp_path,
            SCREEN_EVALS="base-eval",
            FULL_EVAL_RUNGS="20000",
            FULL_EVAL_SET="general-eval",
        )
    )
    assert _evals(targets, 10000) == _expand(["base-eval"])
    assert _evals(targets, 20000) == _expand(["base-eval", "general-eval"])


def test_evals_pick_per_rung(tmp_path):
    targets = _targets(
        _render(tmp_path, EXPORTS=_TWO, EVALS="10000:base-eval;30000:lmeval-base-core")
    )
    assert _evals(targets, 10000) == _expand(["base-eval"])
    assert _evals(targets, 30000) == ["lmeval-base-core"]
    assert sorted(targets["results-combined"]["inputs"]) == ["r_ck10000", "r_ck30000"]


def test_hf_and_unordered_exports(tmp_path):
    targets = _targets(
        _render(
            tmp_path,
            EXPORTS="20=hf://org/model-b, 10=env:///m/a",
            SCREEN_EVALS="lmeval-base-core",
        )
    )
    assert (
        targets["eval-lmeval-base-core-ck20"]["inputs"]["model"]["uri"]
        == "hf://org/model-b"
    )
    assert (
        targets["eval-lmeval-base-core-ck10"]["inputs"]["model"]["uri"] == "env:///m/a"
    )


@pytest.mark.parametrize(
    "params, needle",
    [
        ({"EXPORTS": ""}, "EXPORTS"),
        ({"EXPORTS": "10000"}, "EXPORTS"),
        ({"EXPORTS": "ck1=env:///a"}, "EXPORTS"),
        ({"EXPORTS": "0=env:///a"}, "EXPORTS"),
        ({"EXPORTS": "10000=/no/scheme"}, "EXPORTS"),
        ({"EXPORTS": "10000=env:///a,10000=env:///b"}, "EXPORTS"),
        ({"EXPORTS": '10000=env:///a"b'}, "EXPORTS_URIs"),
        ({"RUN_NAME": "", "SCREEN_EVALS": "base-eval"}, "RUN_NAME_must_be_set"),
        ({"RUN_NAME": "my run", "SCREEN_EVALS": "base-eval"}, "RUN_NAME_must_not_hold"),
        ({"SCREEN_EVALS": "", "FULL_EVAL_RUNGS": ""}, "SCREEN_EVALS"),
        ({"SCREEN_EVALS": "base-core"}, "SCREEN_EVALS"),
        ({"FULL_EVAL_RUNGS": "1234"}, "FULL_EVAL_RUNGS"),
        (
            {"FULL_EVAL_RUNGS": "10000,20000,30000", "FULL_EVAL_SET": "nope"},
            "FULL_EVAL_SET",
        ),
        ({"EVALS": "10000:no-such-eval"}, "EVALS"),
        ({"EVALS": "40000:base-eval"}, "EVALS"),
        (
            {
                "EVALS": "10000:base-eval;20000:base-eval;30000:base-eval",
                "SCREEN_EVALS": "base-eval",
            },
            "EVALS",
        ),
        # EXPORTS names 20000, EVALS gives it nothing.
        ({"EVALS": "10000:base-eval;30000:base-eval"}, "EXPORTS"),
        ({"FULL_EVAL_RUNGS": "10000"}, "EXPORTS"),
        ({"SCREEN_EVALS": "smoke", "LIMIT": "x"}, "LIMIT"),
    ],
)
def test_bad_inputs_fail_to_render(tmp_path, params, needle):
    params.setdefault("EXPORTS", _EXPORTS)
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params)
    assert needle in str(err.value)


def test_picking_an_eval_needs_the_catalog_layer(tmp_path):
    with pytest.raises(jinja2.exceptions.UndefinedError, match="catalog_layer"):
        _render_text(
            tmp_path, catalog=False, EXPORTS=_EXPORTS, SCREEN_EVALS="base-eval"
        )


# ─── Every build writes under its own root ────────────────────────────────────


def _places(rendered):
    out = []
    for target in _targets(rendered).values():
        cfg = _step(target)["config"]
        if "output_root" in cfg:
            out.append(f"{cfg['output_root']}/{cfg['run_name']}")
        if "unitxt_config" in cfg:
            out.append(cfg["unitxt_config"]["output_path"])
        if "command_config" in cfg:
            m = re.search(r'^\s*OUT="([^"]+)"$', cfg["command_config"]["command"], re.M)
            out.append(m.group(1))
    return out


def test_every_output_is_under_the_builds_own_root(tmp_path):
    for rendered in _all_renders(tmp_path):
        places = _places(rendered)
        assert places
        for place in places:
            assert place.startswith(f"{_root()}/"), place


def test_every_eval_writes_somewhere_of_its_own(tmp_path):
    rendered = _render(tmp_path, FULL_EVAL_RUNGS="10000,20000,30000")
    places = [
        p
        for n, p in zip(_targets(rendered), _places(rendered))
        if n.startswith("eval-")
    ]
    split = [t for t in _targets(rendered) if t.endswith("-generate")]
    assert len(places) - len(split) == len(set(places))


def test_no_retired_knob():
    """RUNGS / EXPORT_DIR / LAST_RUNG gave way to EXPORTS; the build id keeps the
    outputs of two builds apart, so no re-run tag is needed."""
    params = _yaml(_PARAMS)
    for key in (
        "RUNGS",
        "EXPORT_DIR",
        "SAVE_INTERVAL",
        "LAST_RUNG",
        "RERUN_TAG",
        "EVAL_ROOT",
    ):
        assert key not in params, key


# ─── The same targets as the pretraining recipe (and distill) ─────────────────


def _shared_blocks(path):
    return {
        m.group(1): m.group(2)
        for m in _SHARED.finditer(path.read_text(encoding="utf-8"))
    }


def test_shared_blocks_are_textually_identical():
    ours = _shared_blocks(_BUILD)
    assert set(ours) == {"shared eval protocol", "shared eval targets"}
    for other in (_TRAIN_BUILD, _DISTILL_EVAL_BUILD):
        theirs = _shared_blocks(other)
        assert set(theirs) == set(ours), other
        for name, text in ours.items():
            assert text == theirs[name], (other, name)


def test_marker_comments_name_distill_eval():
    raw = _BUILD.read_text(encoding="utf-8")
    assert raw.count("keep identical to recipes/distill/distill-eval/build.yaml") == 2


def _block(path, start, end):
    text = path.read_text(encoding="utf-8")
    assert text.count(start) == 1 and text.count(end) == 1, path
    i = text.index(start)
    return text[i : text.index(end, i) + len(end)]


def test_the_hf_push_block_is_the_pretraining_recipes():
    assert _block(_BUILD, *_HF_PUSH) == _block(_TRAIN_BUILD, *_HF_PUSH)


def test_push_evals_is_the_pretraining_recipes(tmp_path):
    """Same text, so the same hub layout whichever recipe scored the rungs."""

    def push_evals(path):
        raw = path.read_text(encoding="utf-8")
        start = raw.index("<%- if HF_ORG and EVAL_RUNGS %>")
        return raw[start : raw.index("<%- endif %>", start)]

    assert push_evals(_BUILD) == push_evals(_TRAIN_BUILD)


@pytest.mark.parametrize(
    "protocol",
    [
        {"SCREEN_EVALS": "base-eval,judged-salad,bfcl-v3", "FULL_EVAL_RUNGS": "30000"},
        {"SCREEN_EVALS": "smoke", "LIMIT": "2"},
    ],
)
def test_rendered_eval_targets_equal_the_pretraining_recipes(tmp_path, protocol):
    # The monitoring cadence is each recipe's own (a train job vs a pure eval build);
    # given the same, the targets are the same.
    common = dict(
        RUN_NAME="run",
        POLL_INTERVAL_SECONDS="60",
        LOG_RETRIEVAL_INTERVAL_SECONDS="60",
        **protocol,
    )
    train = yaml.safe_load(
        _render_text(
            tmp_path,
            build=_TRAIN_BUILD,
            params_file=_TRAIN_PARAMS,
            EVAL_RUNGS=",".join(str(n) for n in _RUNGS),
            **common,
        )
    )
    ours = {
        k: v
        for k, v in _targets(_render(tmp_path, **common)).items()
        if _BENCHMARK.match(k)
    }
    theirs = {k: v for k, v in _targets(train).items() if _BENCHMARK.match(k)}
    assert ours and set(ours) == set(theirs)
    for name, target in ours.items():
        other = theirs[name]
        if "model" in target.get("inputs", {}):
            n = int(re.search(r"-ck(\d+)", name).group(1))
            assert other["inputs"]["model"] == {"binding": f"export-{n}.hf_model"}
            assert target["inputs"]["model"]["uri"].endswith(f"/ckpt_{n}/hf")
            target = dict(target, inputs={**target["inputs"], "model": None})
            other = dict(other, inputs={**other["inputs"], "model": None})
        assert target == other, name


def test_eval_knobs_agree_with_the_pretraining_recipe():
    ours, theirs = _yaml(_PARAMS), _yaml(_TRAIN_PARAMS)
    # Retries: evals are preemptable. Monitoring: pretrain's is paced for a weeks-long
    # train job, this recipe's for minutes-long evals.
    deliberate = {
        "RUN_NAME",
        "MAX_RETRIES",
        "EVAL_RUNGS",
        "POLL_INTERVAL_SECONDS",
        "LOG_RETRIEVAL_INTERVAL_SECONDS",
    }
    shared = (set(ours) & set(theirs)) - deliberate
    assert {
        "FULL_EVAL_SET",
        "LIMIT",
        "EVAL_SCORE_MEMORY",
        "RESULTS_MEMORY",
        "EXP",
    } <= shared
    for key in sorted(shared):
        assert ours[key] == theirs[key], key


def test_every_shared_block_knob_is_ours():
    blocks = "".join(_shared_blocks(_BUILD).values())
    used = meta.find_undeclared_variables(_cli_env().parse(blocks))
    outside = set(_yaml(_SITE)) | set(_yaml(_CATALOG))
    knobs = {v for v in used if v.isupper() and "_must_" not in v} - outside
    knobs -= {"LADDER", "RUNG_PICK", "RUN_DIR"}
    assert knobs <= set(_yaml(_PARAMS)), sorted(knobs - set(_yaml(_PARAMS)))


# ─── Placement and the site/experiment split ──────────────────────────────────


def test_launchers_are_scheduler_neutral(tmp_path):
    allowed = {"cluster", "zone", "accelerators", "memory", "cpus"}
    for rendered in _all_renders(tmp_path):
        for name, target in _targets(rendered).items():
            config = _step(target)["config"]
            assert "zone" not in config, name
            launcher = config.get("launcher_config", {})
            keys = {k for k, _ in _walk(launcher)}
            assert "sbatch_options" not in keys, name
            assert "partition" not in keys, name
            assert set(launcher) <= {"resources"}, name
            assert set(launcher.get("resources", {})) <= allowed, name


def test_every_target_runs_on_a_site_partition(tmp_path):
    site = _yaml(_SITE)
    for rendered in _all_renders(tmp_path):
        for name, target in _targets(rendered).items():
            res = _step(target)["config"]["launcher_config"]["resources"]
            want = "EVAL_PARTITION" if "accelerators" in res else "CPU_PARTITION"
            assert res["zone"] == site[want], name


def test_every_value_is_defined():
    source = _BUILD.read_text(encoding="utf-8")
    undeclared = meta.find_undeclared_variables(_cli_env().parse(source))
    undeclared = {v for v in undeclared if "_must_" not in v and "_needs_" not in v} - {
        "_",
        "run_metadata",
    }
    defined = set(_yaml(_PARAMS)) | set(_yaml(_SITE)) | set(_yaml(_CATALOG))
    assert undeclared <= defined, sorted(undeclared - defined)


def test_every_parameter_is_read():
    source = _BUILD.read_text(encoding="utf-8")
    undeclared = meta.find_undeclared_variables(_cli_env().parse(source))
    unread = set(_yaml(_PARAMS)) - undeclared
    assert not unread, sorted(unread)


def test_site_and_experiment_are_separate():
    assert not set(_yaml(_PARAMS)) & set(_yaml(_SITE))


def test_config_keys_exist_in_step_schemas(tmp_path):
    for rendered in _all_renders(tmp_path):
        for name, target in _targets(rendered).items():
            step = _step(target)
            schema = _yaml(_STEP_SCHEMAS[step["step_uri"]]).get("config", {})
            for key, value in step["config"].items():
                if key in _GENERIC_CONFIG:
                    continue
                assert key in schema, (name, key)
                if isinstance(value, dict) and isinstance(schema[key], dict):
                    extra = set(value) - set(schema[key])
                    assert not extra, (name, key, sorted(extra))


# ─── Publishing to Hugging Face ───────────────────────────────────────────────


def test_no_push_target_without_an_org(tmp_path):
    assert _yaml(_SITE)["HF_PUSH_ORG"] == ""
    targets = _targets(_render(tmp_path, SCREEN_EVALS="base-eval"))
    assert not [t for t in targets if t.startswith("push-")]


def test_push_evals_publishes_the_combined_results(tmp_path):
    """Only the results: the exports are another run's, published (or not) by the
    build that wrote them, so there is no push-N."""
    rendered = _render(tmp_path, SCREEN_EVALS="base-eval", HF_PUSH_ORG=_ORG)
    assert [t for t in _targets(rendered) if t.startswith("push-")] == ["push-evals"]
    target = _targets(rendered)["push-evals"]
    exp = _yaml(_PARAMS)["EXP"]
    assert target["outputs"]["hub_results"] == {
        "uri": f"hf://huggingface.co/datasets/{_ORG}/{exp}-test-run-evals/main",
        "type": "dataset",
    }
    assert [s["binding"] for s in target["inputs"].values()] == [
        "results-combined.results"
    ]
    command = _step(target)["config"]["command_config"]["command"]
    assert f'OUT="{_root()}/results/combined"' in command
    assert "GB_ARTIFACT_ID:hub_results GB_ARTIFACT_PATH:$OUT" in command


def test_push_evals_is_pinned_to_the_resource_group(tmp_path):
    rg = "0123456789abcdef01234567"
    rendered = _render(
        tmp_path, SCREEN_EVALS="base-eval", HF_PUSH_ORG=_ORG, HF_RESOURCE_GROUP_ID=rg
    )
    out = _targets(rendered)["push-evals"]["outputs"]["hub_results"]
    assert out["store_push"] == {"config": {"hf": {"resource_group_id": rg}}}


def test_hf_push_repo_overrides_the_repo_name(tmp_path):
    rendered = _render(
        tmp_path, SCREEN_EVALS="base-eval", HF_PUSH_ORG=_ORG, HF_PUSH_REPO="my-model"
    )
    assert _targets(rendered)["push-evals"]["outputs"]["hub_results"]["uri"] == (
        f"hf://huggingface.co/datasets/{_ORG}/my-model-evals/main"
    )


@pytest.mark.parametrize(
    "params,message",
    [
        ({"HF_PUSH_ORG": "example org"}, "HF_PUSH_ORG_must_be_"),
        ({"HF_PUSH_ORG": _ORG, "HF_PUSH_REPO": "my/model"}, "HF_PUSH_REPO_must_be_"),
    ],
)
def test_a_bad_hub_name_fails_the_render(tmp_path, params, message):
    with pytest.raises(Exception, match=message):
        _render(tmp_path, SCREEN_EVALS="base-eval", **params)


# ─── Output registration ──────────────────────────────────────────────────────


def test_every_command_output_is_registered(tmp_path):
    """The SkyPilot monitor registers a command target's output only from a
    GB_ARTIFACT_ID line; without one the target reports SUCCESS with no output and
    every target bound to it never dispatches."""
    for rendered in _all_renders(tmp_path):
        missing = []
        for name, target in _targets(rendered).items():
            step = _step(target)
            if not step["step_uri"].endswith("/command"):
                continue
            command = step["config"]["command_config"]["command"]
            for output in target.get("outputs") or {}:
                if f"GB_ARTIFACT_ID:{output} GB_ARTIFACT_PATH:" not in command:
                    missing.append((name, output))
        assert missing == []
