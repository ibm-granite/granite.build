#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""recipes/distill/distill-eval: benchmark evals of existing exports, no training.

Rendered as `gb build start` renders it, with the parameters layered: the recipe's
parameters.yaml, then a site file (site.example.yaml), then the eval catalog layer
(recipes/post-training/eval-catalog.yaml), then --param overrides.

The eval targets are shared with recipes/distill/distill: the CLI's renderer has no
template loader (an include fails with "no loader for this environment"), so the
two recipes carry the same text between marker comments. The tests hold both the
text and the rendered targets equal.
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
_DISTILL = _REPO / "recipes" / "distill"
_SITE = _DISTILL / "site.example.yaml"
_CATALOG = _REPO / "recipes" / "post-training" / "eval-catalog.yaml"
_RECIPE = _DISTILL / "distill-eval"
_BUILD = _RECIPE / "build.yaml"
_PARAMS = _RECIPE / "parameters.yaml"
_TRAIN_BUILD = _DISTILL / "distill" / "build.yaml"
_TRAIN_PARAMS = _DISTILL / "distill" / "parameters.yaml"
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

_RUNGS = (1000, 2000, 3000)
_EXPORTS = ",".join(f"{n}=env:///shared/run/b/export-{n}" for n in _RUNGS)
_TWO = "1000=env:///shared/run/b/export-1000,3000=env:///shared/run/b/export-3000"
_ROOT = "/shared/distill/test-run/{{ run_metadata.build_id }}"


# ─── Rendering ────────────────────────────────────────────────────────────────


def _yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _layered(params_file=_PARAMS):
    """The recipe's parameters.yaml, then the site file, then the catalog layer
    (ibm-granite/granite.build#663's layering; --param overrides are applied after
    this by apply_parameters)."""
    merged = {}
    for layer in (params_file, _SITE, _CATALOG):
        merged.update(get_params_from_file(str(layer)))
    return merged


def _render_text(tmp_path, build=_BUILD, params_file=_PARAMS, **params):
    params.setdefault("RUN_NAME", "test-run")
    contents = build.read_text(encoding="utf-8")
    cli = [f"{k}={v}" for k, v in params.items()]
    return apply_parameters(contents, cli, _layered(params_file), str(tmp_path))


def _render(tmp_path, **params):
    params.setdefault("EXPORTS", _EXPORTS)
    return yaml.safe_load(_render_text(tmp_path, **params))


def _targets(rendered):
    return rendered["granite.build"]["targets"]


def _step(target):
    (step,) = target["steps"]
    return step


def _evals(targets, n):
    """The catalog entries rung n is scored on, in target order."""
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
    yield _render(tmp_path, SCREEN_EVALS="lmeval-gsm8k,bfcl-v3")
    yield _render(tmp_path, SCREEN_EVALS="lmeval-mgsm", FULL_EVAL_RUNGS="3000")
    yield _render(
        tmp_path,
        EXPORTS=_TWO,
        EVALS="1000:unitxt-attaq,bfcl-v3;3000:nemoskills-bigcodebench",
    )
    yield _render(tmp_path, SCREEN_EVALS="smoke", LIMIT="2")


def _walk(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


# ─── It renders, and holds no training ────────────────────────────────────────


def test_renders_and_loads(tmp_path):
    text = _render_text(tmp_path, EXPORTS=_EXPORTS, SCREEN_EVALS="lmeval-gsm8k,bfcl-v3")
    assert "$${" not in text and "<%" not in text
    rendered = yaml.safe_load(text)
    assert rendered["granite.build"]["name"] == "distill-eval"
    assert _targets(rendered)


def test_retries_reuse_what_succeeded(tmp_path):
    retries = _render(tmp_path, SCREEN_EVALS="bfcl-v3")["granite.build"]["retries"]
    assert retries["target_reuse_enabled"] is True
    # A preempted eval is retried; the default is above distill's.
    assert retries["max_retries"] == int(_yaml(_PARAMS)["MAX_RETRIES"]) >= 3


def test_no_training_targets(tmp_path):
    for rendered in _all_renders(tmp_path):
        for name, target in _targets(rendered).items():
            assert _BENCHMARK.match(name), name
            assert _step(target)["step_uri"] in _STEP_SCHEMAS, name
        names = set(_targets(rendered))
        for absent in ("train", "align", "corpus", "sources", "rollout-server"):
            assert absent not in names
        assert not [n for n in names if re.fullmatch(r"export-\d+|divergence-.*", n)]


def test_one_eval_set_per_rung(tmp_path):
    full = ",".join(str(n) for n in _RUNGS)
    targets = _targets(_render(tmp_path, FULL_EVAL_RUNGS=full))
    for n in _RUNGS:
        assert _evals(targets, n) == _expand(["full-eval"]), n
        assert f"results-ck{n}" in targets
        for t in (
            f"eval-lmeval-gsm8k-ck{n}",
            f"eval-bfcl-v3-ck{n}-generate",
            f"eval-bfcl-v3-ck{n}",
        ):
            assert targets[t]["inputs"]["model"] == {
                "uri": f"env:///shared/run/b/export-{n}",
                "type": "model",
            }
    assert {v["binding"] for v in targets["results-combined"]["inputs"].values()} == {
        f"results-ck{n}.results" for n in _RUNGS
    }


def test_screening_applies_to_every_rung(tmp_path):
    targets = _targets(
        _render(tmp_path, SCREEN_EVALS="judged-salad", FULL_EVAL_RUNGS="2000")
    )
    assert (
        "eval-judged-salad-ck1000" in targets and "eval-judged-salad-ck3000" in targets
    )
    assert "eval-bfcl-v3-ck2000" in targets and "eval-bfcl-v3-ck1000" not in targets
    assert "eval-unitxt-attaq-ck2000" in targets
    assert "eval-unitxt-attaq-ck1000" not in targets


def test_evals_pick_per_rung(tmp_path):
    targets = _targets(
        _render(
            tmp_path, EXPORTS=_TWO, EVALS="1000:unitxt-attaq,bfcl-v3;3000:lmeval-mgsm"
        )
    )
    assert sorted(t for t in targets if t.startswith("eval-")) == [
        "eval-bfcl-v3-ck1000",
        "eval-bfcl-v3-ck1000-generate",
        "eval-lmeval-mgsm-ck3000",
        "eval-unitxt-attaq-ck1000",
    ]
    assert sorted(targets["results-combined"]["inputs"]) == ["r_ck1000", "r_ck3000"]
    assert sorted(targets["results-ck1000"]["inputs"]) == [
        "r_eval_bfcl_v3_ck1000",
        "r_eval_unitxt_attaq_ck1000",
    ]


def test_evals_take_sets_too(tmp_path):
    targets = _targets(
        _render(tmp_path, EXPORTS=_TWO, EVALS="1000:safety-eval;3000:bfcl")
    )
    assert _evals(targets, 1000) == _expand(["safety-eval"])
    assert _evals(targets, 3000) == ["bfcl-v3"]


def test_hf_and_unordered_exports(tmp_path):
    targets = _targets(
        _render(
            tmp_path,
            EXPORTS="20=hf://org/model-b, 10=env:///m/a",
            SCREEN_EVALS="unitxt-attaq",
        )
    )
    assert (
        targets["eval-unitxt-attaq-ck20"]["inputs"]["model"]["uri"]
        == "hf://org/model-b"
    )
    assert targets["eval-unitxt-attaq-ck10"]["inputs"]["model"]["uri"] == "env:///m/a"


@pytest.mark.parametrize(
    "params, needle",
    [
        ({"EXPORTS": ""}, "EXPORTS"),
        ({"EXPORTS": "1000"}, "EXPORTS"),
        ({"EXPORTS": "ck1=env:///a"}, "EXPORTS"),
        ({"EXPORTS": "0=env:///a"}, "EXPORTS"),
        ({"EXPORTS": "1000=/no/scheme"}, "EXPORTS"),
        ({"EXPORTS": "1000=env:///a,1000=env:///b"}, "EXPORTS"),
        ({"EXPORTS": '1000=env:///a"b,2000=env:///b,3000=env:///c'}, "EXPORTS_URIs"),
        ({"EXPORTS": "1000=env:///a;b,2000=env:///b,3000=env:///c"}, "EXPORTS_URIs"),
        ({"RUN_NAME": "my run", "SCREEN_EVALS": "smoke"}, "RUN_NAME_must_not_hold"),
        ({"SCREEN_EVALS": "", "FULL_EVAL_RUNGS": ""}, "SCREEN_EVALS"),
        ({"SCREEN_EVALS": "no-such-eval"}, "SCREEN_EVALS"),
        # The retired sage names are not catalog names.
        ({"SCREEN_EVALS": "olmes-gsm8k"}, "SCREEN_EVALS"),
        ({"FULL_EVAL_RUNGS": "1234"}, "FULL_EVAL_RUNGS"),
        (
            {"FULL_EVAL_RUNGS": "1000,2000,3000", "FULL_EVAL_SET": "nope"},
            "FULL_EVAL_SET",
        ),
        ({"EVALS": "1000:no-such-eval"}, "EVALS"),
        ({"EVALS": "4000:unitxt-attaq"}, "EVALS"),
        ({"EVALS": "1000"}, "EVALS"),
        (
            {
                "EVALS": "1000:unitxt-attaq;2000:unitxt-attaq;3000:unitxt-attaq",
                "SCREEN_EVALS": "lmeval-mgsm",
            },
            "EVALS",
        ),
        # EXPORTS names 2000, EVALS gives it nothing.
        ({"EVALS": "1000:unitxt-attaq;3000:unitxt-attaq"}, "EXPORTS"),
        # A rung given but never evaluated is a wasted input, and likely a typo.
        ({"FULL_EVAL_RUNGS": "1000"}, "EXPORTS"),
        ({"SCREEN_EVALS": "smoke", "LIMIT": "x"}, "LIMIT"),
    ],
)
def test_bad_inputs_fail_to_render(tmp_path, params, needle):
    params.setdefault("EXPORTS", _EXPORTS)
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params)
    assert needle in str(err.value)


def test_picking_an_eval_needs_the_catalog_layer(tmp_path):
    merged = {}
    for layer in (_PARAMS, _SITE):
        merged.update(get_params_from_file(str(layer)))
    with pytest.raises(jinja2.exceptions.UndefinedError, match="catalog_layer"):
        apply_parameters(
            _BUILD.read_text(encoding="utf-8"),
            ["RUN_NAME=r", f"EXPORTS={_EXPORTS}", "SCREEN_EVALS=lmeval-gsm8k"],
            merged,
            str(tmp_path),
        )


# ─── Every build writes under its own root ────────────────────────────────────


def _places(rendered):
    """Every directory an eval or results target is told to write to."""
    out = []
    for target in _targets(rendered).values():
        cfg = _step(target)["config"]
        if "output_root" in cfg:
            out.append(f"{cfg['output_root']}/{cfg['run_name']}")
        if "unitxt_config" in cfg:
            out.append(cfg["unitxt_config"]["output_path"])
        if "command_config" in cfg:
            m = re.search(r'^OUT="([^"]+)"$', cfg["command_config"]["command"], re.M)
            out.append(m.group(1))
    return out


def test_every_output_is_under_the_builds_own_root(tmp_path):
    for rendered in _all_renders(tmp_path):
        places = _places(rendered)
        assert places
        for place in places:
            assert place.startswith(f"{_ROOT}/"), place
        for name, target in _targets(rendered).items():
            for out in target.get("outputs", {}).values():
                assert out["uri"] == "env://{{ binding.path }}", name


def test_every_eval_writes_somewhere_of_its_own(tmp_path):
    rendered = _render(tmp_path, FULL_EVAL_RUNGS="1000,2000,3000")
    places = _places(rendered)
    # A split entry's two halves share one directory, by design.
    split = [t for t in _targets(rendered) if t.endswith("-generate")]
    assert len(places) - len(split) == len(set(places))


def test_no_rerun_tag_or_experiment_knob():
    """The build id keeps outputs fresh; neither knob is needed any more."""
    for key in ("RERUN_TAG", "EXPERIMENT"):
        assert key not in _yaml(_PARAMS)
        assert key not in _yaml(_TRAIN_PARAMS)


# ─── The same targets as distill ──────────────────────────────────────────────


def _shared_blocks(path):
    return {
        m.group(1): m.group(2)
        for m in _SHARED.finditer(path.read_text(encoding="utf-8"))
    }


def test_shared_blocks_are_textually_identical():
    ours, theirs = _shared_blocks(_BUILD), _shared_blocks(_TRAIN_BUILD)
    assert set(ours) == {"shared eval protocol", "shared eval targets"}
    assert set(theirs) == set(ours)
    for name, text in ours.items():
        assert text == theirs[name], name


def test_marker_comments_name_the_other_recipe():
    assert "keep identical to recipes/distill/distill/build.yaml" in _BUILD.read_text()
    assert "keep identical to recipes/distill/distill-eval/build.yaml" in (
        _TRAIN_BUILD.read_text()
    )


@pytest.mark.parametrize(
    "protocol",
    [
        {
            "SCREEN_EVALS": "lmeval-gsm8k,judged-salad,bfcl-v3",
            "FULL_EVAL_RUNGS": "3000",
        },
        {"FULL_EVAL_RUNGS": "1000,2000,3000"},
        {"SCREEN_EVALS": "smoke", "LIMIT": "2"},
    ],
)
def test_rendered_eval_targets_equal_distills(tmp_path, protocol):
    common = dict(RUN_NAME="run", **protocol)
    ladder = ",".join(str(n) for n in _RUNGS)
    train = yaml.safe_load(
        _render_text(
            tmp_path,
            build=_TRAIN_BUILD,
            params_file=_TRAIN_PARAMS,
            CKPT_LADDER=ladder,
            GOLD_MAX_STEPS=str(_RUNGS[-1]),
            **common,
        )
    )
    ours = _targets(_render(tmp_path, **common))
    theirs = {k: v for k, v in _targets(train).items() if _BENCHMARK.match(k)}
    assert set(ours) == set(theirs)
    for name, target in ours.items():
        other = theirs[name]
        if "model" in target.get("inputs", {}):
            n = int(re.search(r"-ck(\d+)", name).group(1))
            assert other["inputs"]["model"] == {"binding": f"export-{n}.hf_model"}
            assert target["inputs"]["model"]["uri"].endswith(f"/export-{n}")
            target = dict(target, inputs={**target["inputs"], "model": None})
            other = dict(other, inputs={**other["inputs"], "model": None})
        assert target == other, name


def test_eval_knobs_agree_with_distill():
    """The eval settings both parameters.yaml carry are the same values, so a rung
    evaluated in either recipe is configured identically by default."""
    ours, theirs = _yaml(_PARAMS), _yaml(_TRAIN_PARAMS)
    deliberate = {"RUN_NAME", "MAX_RETRIES"}
    shared = (set(ours) & set(theirs)) - deliberate
    assert {"FULL_EVAL_SET", "LIMIT", "EVAL_SCORE_MEMORY", "RESULTS_MEMORY"} <= shared
    for key in sorted(shared):
        assert ours[key] == theirs[key], key


def test_every_shared_block_knob_is_ours():
    """Every recipe knob the shared blocks read is in this recipe's parameters.yaml."""
    blocks = "".join(_shared_blocks(_BUILD).values())
    used = meta.find_undeclared_variables(_cli_env().parse(blocks))
    outside = set(_yaml(_SITE)) | set(_yaml(_CATALOG))
    knobs = {v for v in used if v.isupper() and "_must_" not in v} - outside
    # Set by each recipe's own preamble.
    knobs -= {"LADDER", "RUNG_PICK", "RUN_DIR"}
    assert knobs <= set(_yaml(_PARAMS)), sorted(knobs - set(_yaml(_PARAMS)))


# ─── Scheduler neutrality and the site/experiment split ───────────────────────


def test_launchers_are_scheduler_neutral(tmp_path):
    # cpus: the CPU score jobs and the results checks, as in the post-training recipes.
    allowed = {"cluster", "zone", "accelerators", "memory", "cpus"}
    for rendered in _all_renders(tmp_path):
        for name, target in _targets(rendered).items():
            launcher = _step(target)["config"].get("launcher_config", {})
            keys = {k for k, _ in _walk(launcher)}
            assert "sbatch_options" not in keys, name
            assert "partition" not in keys, name
            assert set(launcher) <= {"resources"}, name
            assert set(launcher.get("resources", {})) <= allowed, name


def test_evals_run_on_the_site_partitions(tmp_path):
    site = _yaml(_SITE)
    for rendered in _all_renders(tmp_path):
        for name, target in _targets(rendered).items():
            res = _step(target)["config"]["launcher_config"]["resources"]
            want = "EVAL_PARTITION" if "accelerators" in res else "CPU_PARTITION"
            assert res["zone"] == site[want], name
            assert target["environment_uri"] == site["ENVIRONMENT_URI"]


def _cli_env():
    return jinja2.Environment(
        variable_start_string="$${",
        variable_end_string="}",
        block_start_string="<%",
        block_end_string="%>",
    )


def test_every_value_is_defined():
    source = _BUILD.read_text(encoding="utf-8")
    undeclared = meta.find_undeclared_variables(_cli_env().parse(source))
    # The deliberate render failures: an undefined name that says what is wrong.
    # `_` is the throwaway in `set _ = X.append(...)`; its first set is inside a
    # loop, so the static analysis reports it, though every render defines it.
    undeclared = {v for v in undeclared if "_must_" not in v and "_needs_" not in v} - {
        "_"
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


def test_no_site_values_in_parameters():
    bad = re.compile(r"(^|[\s\"'])/[a-z]|://|\b[AH]100\b|\bH200\b|\.org\b|\.com\b")
    for key, value in _yaml(_PARAMS).items():
        assert not bad.search(str(value)), (key, value)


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
