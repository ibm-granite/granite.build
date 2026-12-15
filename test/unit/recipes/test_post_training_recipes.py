# SPDX-License-Identifier: Apache-2.0

"""recipes/post-training/: the sft and sft-eval recipes and their layers.

Rendered as the CLI renders them (the recipe's parameters.yaml, then the site file,
the model layer and the catalog layer, then --param), these tests check that:

* the site file holds only site facts: no key is both a site key and a recipe
  parameter or layer key, and nothing site-specific is committed;
* every target names a step on the recipes' allowlist, with config keys that step
  declares, its required inputs, and bindings that resolve to another target's
  output;
* the smoke layer renders and validates;
* sft-eval, run as the eval-catalog smoke that first proved the catalog on SLURM,
  renders those targets, up to the differences listed in _DOCUMENTED_DIFFS;
* the render refuses what would otherwise fail on the cluster, or succeed with
  nothing to show for it.
"""

import json
import pathlib
import re

import pytest
import yaml
from jinja2.exceptions import UndefinedError
from libgbtest.site_template import REPO_ROOT, leak_hits

from gbcli.services.service_build import load_layered_params
from gbcli.utils.buildutil import apply_parameters

_ROOT = REPO_ROOT / "recipes" / "post-training"
_RECIPES = ("sft", "sft-eval")
_SITE = _ROOT / "site.example.yaml"
_MODEL = _ROOT / "models" / "granite4-350m.yaml"
_CATALOG = _ROOT / "eval-catalog.yaml"
_SMOKE = _ROOT / "smoke.yaml"
_FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "post_training_reference_smoke.json"
_STEPS = REPO_ROOT / "configurations" / "assets" / "environments" / "skypilot" / "steps"
_COMMAND = REPO_ROOT / "src" / "gbserver" / "builtins" / "steps" / "skypilot" / "command" / "step.yaml"
# The SFT step's template, not its published copy: the published one lags the
# template until `make publish-step`, which test_published_steps_match_their_templates
# checks on its own.
_SFT_TEMPLATE = REPO_ROOT / "steps" / "train" / "openinstruct-sft" / "skypilot" / "step-template.yaml"
_LAYERS = (_SITE, _MODEL, _CATALOG)
_OUT = "/output-root"

# Config keys every step takes from the framework rather than its own schema.
_GENERIC = {"poll_interval_seconds", "log_retrieval_interval_seconds", "launcher_config", "compute_config", "skypilot"}


def _yaml(path):
    return yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))


def _render_text(recipe, *layers, **params):
    build = _ROOT / recipe / "build.yaml"
    layered = load_layered_params(str(build), [str(p) for p in layers])
    cli = [f"{k}={v}" for k, v in params.items()]
    return apply_parameters(build.read_text(encoding="utf-8"), cli, layered, "/tmp")


def _render(recipe, *layers, **params):
    params.setdefault("OUTPUT_ROOT", _OUT)
    return yaml.safe_load(_render_text(recipe, *(layers or _LAYERS), **params))["granite.build"]


def _targets(recipe, *layers, **params):
    return _render(recipe, *layers, **params)["targets"]


def _config(target):
    return target["steps"][0]["config"]


def _step_path(target):
    uri = target["steps"][0]["step_uri"]
    assert uri.startswith("space://steps/"), uri
    return uri[len("space://steps/") :]


# ─── The site file and the layers ───────────────────────────────────────────


def _keys(path):
    return set(_yaml(path) or {})


def test_no_key_is_both_a_site_key_and_a_parameter_or_layer_key():
    site = _keys(_SITE)
    for other in [_ROOT / r / "parameters.yaml" for r in _RECIPES] + [_MODEL, _CATALOG, _SMOKE]:
        both = site & _keys(other)
        assert not both, f"{other.relative_to(REPO_ROOT)} and the site file both define {sorted(both)}"


def test_the_model_and_catalog_layers_define_no_recipe_parameter():
    params = set().union(*(_keys(_ROOT / r / "parameters.yaml") for r in _RECIPES))
    for layer in (_MODEL, _CATALOG):
        both = params & _keys(layer)
        assert not both, f"{layer.name} redefines the recipe parameters {sorted(both)}"


def test_the_smoke_layer_sets_only_sft_parameters():
    extra = _keys(_SMOKE) - _keys(_ROOT / "sft" / "parameters.yaml")
    assert not extra, f"smoke.yaml sets {sorted(extra)}, which are not sft parameters"


def test_output_root_is_set_per_run_not_in_any_file():
    for path in [_ROOT / r / "parameters.yaml" for r in _RECIPES] + list(_LAYERS) + [_SMOKE]:
        assert "OUTPUT_ROOT" not in _keys(path), path


def _recipe_files():
    return [p for p in _ROOT.rglob("*") if p.is_file() and "__pycache__" not in p.parts]


def test_nothing_site_specific_is_committed():
    files = _recipe_files() + [_FIXTURE]
    assert not leak_hits(files)


# ─── Every target is valid against its step ─────────────────────────────────

# The steps these recipes may call. An eval family is allowed only when the
# catalog uses it.
_FAMILIES = sorted({e["family"] for e in _yaml(_CATALOG)["EVAL_CATALOG"].values()})
_ALLOWED_STEPS = {"train/openinstruct-sft", "command"} | {f"eval/{f}" for f in _FAMILIES}


def _schema(path):
    if path == "command":
        return _yaml(_COMMAND)
    if path == "train/openinstruct-sft":
        return _yaml(_SFT_TEMPLATE)
    return _yaml(_STEPS / path / "step.yaml")


def test_every_allowed_step_is_published():
    for path in sorted(_ALLOWED_STEPS - {"command"}):
        assert (_STEPS / path / "step.yaml").is_file(), path
    assert _COMMAND.is_file()


def _check_build(build):
    """The problems of one rendered build, as strings (empty when valid)."""
    problems = []
    targets = build["targets"]
    for name, t in targets.items():
        path = _step_path(t)
        if path not in _ALLOWED_STEPS:
            problems.append(f"{name}: step {path} is not on the allowlist")
            continue
        schema = _schema(path)
        config = _config(t)
        unknown = set(config) - set(schema.get("config") or {}) - _GENERIC
        if unknown:
            problems.append(f"{name}: config keys {sorted(unknown)} are not in {path}'s schema")
        for section in ("openinstruct_sft_config", "unitxt_config", "command_config"):
            if section in config:
                extra = set(config[section]) - set(schema["config"][section])
                if extra:
                    problems.append(f"{name}: {section} keys {sorted(extra)} are not in {path}'s schema")
        inputs = t.get("inputs") or {}
        for req in ((schema.get("inputs") or {}).get("required") or {}):
            if req not in inputs:
                problems.append(f"{name}: required input {req} is not bound")
        for iname, spec in inputs.items():
            if "binding" in spec:
                src, _, out = spec["binding"].partition(".")
                if out not in (targets.get(src) or {}).get("outputs", {}):
                    problems.append(f"{name}: input {iname} binds {spec['binding']}, which no target outputs")
            elif "uri" not in spec:
                problems.append(f"{name}: input {iname} has neither a uri nor a binding")
        text = json.dumps(t["steps"])
        for used in set(re.findall(r"\{\{ bindings\.([A-Za-z0-9_]+)\.", text)):
            if used not in inputs:
                problems.append(f"{name}: reads bindings.{used}, which is not an input")
        if path.startswith("eval/"):
            allowed = set((schema.get("outputs") or {}).get("optional") or {})
            for out in t.get("outputs") or {}:
                if out not in allowed:
                    problems.append(f"{name}: output {out} is not one {path} registers")
        if "environment_uri" not in t or t["environment_uri"] != "{{ space.variables.SKYPILOT_SLURM_ENVIRONMENT_URI }}":
            problems.append(f"{name}: environment_uri is not the space's SLURM environment")
    return problems


_VARIANTS = [
    pytest.param("sft", (), {}, id="sft-train-only"),
    pytest.param("sft", (_SMOKE,), {}, id="sft-smoke"),
    pytest.param("sft", (), {"EVAL_SET": "full-eval,judged-salad-refusal"}, id="sft-full-final-model"),
    pytest.param("sft", (), {"EVAL_SET": "full-eval", "EVAL_RUNGS": "epoch:1,2"}, id="sft-full-epoch-rungs"),
    pytest.param("sft-eval", (), {"EVAL_SET": "full-eval,judged-salad-refusal"}, id="sft-eval-hub"),
    pytest.param("sft-eval", (), {"EVAL_SET": "full-eval", "MODEL": "/runs/a/model"}, id="sft-eval-dir"),
    pytest.param(
        "sft-eval", (), {"EVAL_SET": "full-eval", "RUNGS_DIR": "/runs/a/rungs", "EVAL_RUNGS": "step:2,4"}, id="sft-eval-rungs"
    ),
]


@pytest.mark.parametrize("recipe, extra, params", _VARIANTS)
def test_every_target_is_valid_against_its_step(recipe, extra, params):
    build = _render(recipe, *_LAYERS, *extra, **params)
    assert build["targets"]
    assert _check_build(build) == []


def test_the_smoke_layer_trains_briefly_and_scores_both_rungs():
    t = _targets("sft", *_LAYERS, _SMOKE)
    c = _config(t["train"])["openinstruct_sft_config"]
    assert c["hf_rungs"] == "step:2,4"
    assert c["args"]["max_train_steps"] == 4 and c["args"]["max_train_samples"] == 64
    assert {"model_step_2", "model_step_4"} <= set(t["train"]["outputs"])
    smoke = _yaml(_CATALOG)["EVAL_SETS"]["smoke"]
    for rung in ("step2", "step4"):
        for entry in smoke:
            assert f"{entry}-{rung}" in t
    assert "eval-results" in t
    for name, target in t.items():
        if name not in ("train", "eval-results") and _step_path(target).startswith("eval/"):
            assert _config(target)["limit"] == "2", name


# ─── Parity with the reference smoke ────────────────────────────────────────

# (target, flattened key): (reference value, sft-eval value). Each is a deliberate
# change, not drift:
# * the judge's limit is LIMIT like every other entry's (the reference ran 5);
# * bfcl's run_name is derived like every other entry's (the reference spelled
#   "smoke");
# * unitxt writes under OUTPUT_ROOT rather than its run directory, which teardown
#   removes;
# * the lmeval image moved from the reference's f866aa72 to 1d61c2e3b, which
#   installs ifeval's packages.
_REFERENCE_LMEVAL = "quay.io/granitebuild/steps/eval/lmeval/images/gpu:f866aa72"
_LMEVAL = "quay.io/granitebuild/steps/eval/lmeval/images/gpu:1d61c2e3b"
_LMEVAL_TARGETS = [
    name
    for name, t in json.loads(_FIXTURE.read_text(encoding="utf-8"))["targets"].items()
    if t.get("steps.config.image") == _REFERENCE_LMEVAL
]
_DOCUMENTED_DIFFS = {
    **{(t, "steps.config.image"): (_REFERENCE_LMEVAL, _LMEVAL) for t in _LMEVAL_TARGETS},
    **{
        (t, "steps.config.limit"): ("5", "2")
        for t in ("judged-salad-generate", "judged-salad", "judged-salad-refusal-generate", "judged-salad-refusal")
    },
    ("bfcl-v3-generate", "steps.config.run_name"): ("smoke", "v3"),
    ("bfcl-v3", "steps.config.run_name"): ("smoke", "v3"),
    ("unitxt-attaq", "steps.config.unitxt_config.output_path"): ("output", f"{_OUT}/unitxt/attaq"),
}


def _flat(d, prefix=""):
    out = {}
    for k, v in (d or {}).items():
        if k == "steps":
            v = v[0]
        if isinstance(v, dict):
            out.update(_flat(v, prefix + k + "."))
        else:
            out[prefix + k] = v
    return out


def test_sft_eval_reproduces_the_reference_smoke():
    ref = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    build = _render(
        "sft-eval",
        EVAL_SET="full-eval,judged-salad-refusal",
        LIMIT="2",
        MODEL="ibm-granite/granite-4.0-h-350m",
        EVAL_PARTITION="",
    )
    assert build["retries"] == ref["retries"]
    targets = build["targets"]
    assert set(targets) - {"eval-results"} == set(ref["targets"])
    diffs = {}
    for name, want in ref["targets"].items():
        got = _flat(targets[name])
        got.pop("environment_uri")
        for key in set(want) | set(got):
            a, b = want.get(key), got.get(key)
            if str(a) != str(b):
                diffs[(name, key)] = (a, b)
    assert len(_LMEVAL_TARGETS) == 10
    assert diffs == _DOCUMENTED_DIFFS


# ─── The catalog ────────────────────────────────────────────────────────────


def test_the_catalog_sets_partition_it_as_documented():
    cat = _yaml(_CATALOG)
    entries, sets = cat["EVAL_CATALOG"], cat["EVAL_SETS"]
    assert len(sets["full-eval"]) == 27
    assert set(entries) - set(sets["full-eval"]) == {"judged-salad-refusal"}
    themed = [n for s, m in sets.items() if s not in ("full-eval", "smoke") for n in m]
    assert sorted(themed) == sorted(sets["full-eval"])
    assert "unitxt-attaq" not in sets["smoke"]
    for name, e in entries.items():
        assert name.startswith(e["family"] + "-"), name


def test_each_eval_image_is_pinned_in_one_place():
    pins = [v for fam in _yaml(_CATALOG)["EVAL_IMAGES"].values() for v in fam.values()]
    for pin in pins:
        hits = [p for p in _recipe_files() if pin in p.read_text(encoding="utf-8")]
        assert hits == [_CATALOG], f"{pin} is spelled in {hits}"


def test_gated_gpqa_reads_the_token_on_both_halves():
    t = _targets("sft-eval", EVAL_SET="nemoskills-gpqa")
    for name in ("nemoskills-gpqa-generate", "nemoskills-gpqa"):
        secrets = _config(t[name])["skypilot"]["secrets"]["secret_names_to_use_as_env_variable"]
        assert secrets == [{"env_name": "HF_TOKEN"}]


def test_bigcodebench_dataset_keys_are_step_config_not_options():
    c = _config(_targets("sft-eval", EVAL_SET="nemoskills-bigcodebench")["nemoskills-bigcodebench"])
    assert c["dataset"] == "bigcode/bigcodebench" and c["dataset_revision"]
    assert "dataset" not in c["options"]


# ─── sft ────────────────────────────────────────────────────────────────────


def test_sft_without_an_eval_set_trains_only_and_needs_no_catalog():
    assert set(_targets("sft", _SITE, _MODEL)) == {"train"}


def test_sft_rungs_become_outputs_and_the_evaluated_models():
    t = _targets("sft", EVAL_SET="lmeval-gsm8k", EVAL_RUNGS="epoch:1,2")
    assert {"model_epoch_1", "model_epoch_2"} <= set(t["train"]["outputs"])
    assert t["lmeval-gsm8k-epoch1"]["inputs"]["model"] == {"binding": "train.model_epoch_1"}
    assert _config(t["lmeval-gsm8k-epoch2"])["output_root"] == f"{_OUT}/epoch_2/lmeval"
    assert "lmeval-gsm8k" not in t
    c = _config(t["train"])["openinstruct_sft_config"]
    assert c["rungs_path"] == f"{_OUT}/rungs" and c["output_path"] == f"{_OUT}/model"


def test_sft_without_rungs_scores_the_final_model():
    t = _targets("sft", EVAL_SET="lmeval-gsm8k")
    assert t["lmeval-gsm8k"]["inputs"]["model"] == {"binding": "train.model"}
    assert "hf_rungs" not in _config(t["train"])["openinstruct_sft_config"]


def test_a_chat_template_file_replaces_the_template_name():
    c = _config(_targets("sft", CHAT_TEMPLATE_PATH="/shared/t.jinja")["train"])["openinstruct_sft_config"]
    assert c["chat_template_path"] == "/shared/t.jinja"
    assert "chat_template_name" not in c["args"]


def test_tokenized_data_binds_the_tokenized_input():
    t = _targets("sft", DATASET_URI="", TOKENIZED_DATASET_URI="env:///shared/tok")["train"]
    assert t["inputs"]["tokenized_dataset"]["uri"] == "env:///shared/tok"
    assert "dataset" not in t["inputs"]


# ─── sft-eval ───────────────────────────────────────────────────────────────


def test_sft_eval_defaults_to_the_model_layers_base_model():
    c = _config(_targets("sft-eval", EVAL_SET="lmeval-gsm8k")["lmeval-gsm8k"])
    assert c["model_path"] == _yaml(_MODEL)["BASE_MODEL"]


def test_sft_eval_adopts_a_directory_through_a_per_run_symlink():
    t = _targets("sft-eval", EVAL_SET="lmeval-gsm8k", MODEL="/runs/a/model")
    assert t["adopt-model"]["outputs"]["model"]["uri"] == f"env://{_OUT}/models/model"
    assert t["lmeval-gsm8k"]["inputs"]["model"] == {"binding": "adopt-model.model"}
    assert 'SRC="/runs/a/model"' in _config(t["adopt-model"])["command_config"]["command"]


def test_sft_eval_scores_each_rung_of_an_earlier_run():
    t = _targets("sft-eval", EVAL_SET="lmeval-gsm8k", RUNGS_DIR="/runs/a/rungs", EVAL_RUNGS="step:2,4")
    assert {"adopt-step2", "adopt-step4", "lmeval-gsm8k-step2", "lmeval-gsm8k-step4"} <= set(t)
    assert 'SRC="/runs/a/rungs/step_4"' in _config(t["adopt-step4"])["command_config"]["command"]


# ─── Refusals ───────────────────────────────────────────────────────────────

_REFUSALS = [
    ("sft", {"OUTPUT_ROOT": ""}, "OUTPUT_ROOT_must_be_set"),
    ("sft", {"OUTPUT_ROOT": "runs/a"}, "OUTPUT_ROOT_must_be_an_absolute_path"),
    ("sft", {"OUTPUT_ROOT": "/runs/a b"}, "OUTPUT_ROOT_must_not_hold"),
    ("sft", {"EVAL_RUNGS": "epoch:3"}, "epoch_rungs_must_not_pass_NUM_EPOCHS"),
    ("sft", {"EVAL_RUNGS": "step:5", "MAX_TRAIN_STEPS": "4"}, "step_rungs_must_not_pass_MAX_TRAIN_STEPS"),
    ("sft", {"EVAL_RUNGS": "epoch:1,1"}, "must_not_repeat_a_rung"),
    ("sft", {"EVAL_RUNGS": "epoch:"}, "must_list_positive_integers"),
    ("sft", {"EVAL_RUNGS": "epoch:01"}, "must_list_positive_integers"),
    ("sft", {"EVAL_RUNGS": "1,2"}, "must_be_epoch_or_step"),
    ("sft", {"EVAL_SET": "no-such-eval"}, "EVAL_SET_must_name_sets"),
    ("sft", {"LIMIT": "0"}, "LIMIT_must_be_empty_or_a_positive_integer"),
    ("sft", {"TOKENIZED_DATASET_URI": "env:///t"}, "exactly_one_of_DATASET_URI"),
    ("sft", {"DATASET_URI": ""}, "exactly_one_of_DATASET_URI"),
    ("sft", {"MAX_TRAIN_STEPS": "x"}, "MAX_TRAIN_STEPS_and_MAX_TRAIN_SAMPLES"),
    ("sft-eval", {"EVAL_SET": ""}, "EVAL_SET_must_name_what_to_score"),
    ("sft-eval", {"RUNGS_DIR": "/r"}, "RUNGS_DIR_needs_EVAL_RUNGS"),
    ("sft-eval", {"EVAL_RUNGS": "step:2"}, "EVAL_RUNGS_needs_RUNGS_DIR"),
    ("sft-eval", {"RUNGS_DIR": "r", "EVAL_RUNGS": "step:2"}, "RUNGS_DIR_must_be_an_absolute_path"),
    ("sft-eval", {"MODEL": "a/b", "RUNGS_DIR": "/r", "EVAL_RUNGS": "step:2"}, "MODEL_and_RUNGS_DIR_are_exclusive"),
    ("sft-eval", {"MODEL": "hf:///a/b"}, "MODEL_must_be_a_Hub_id"),
    ("sft-eval", {"MODEL": "justaname"}, "MODEL_must_be_a_Hub_id"),
]


@pytest.mark.parametrize("recipe, params, error", _REFUSALS, ids=[e for _, _, e in _REFUSALS])
def test_the_render_refuses(recipe, params, error):
    params = {"OUTPUT_ROOT": _OUT, "EVAL_SET": "lmeval-gsm8k", **params}
    with pytest.raises(UndefinedError, match=error):
        _render_text(recipe, *_LAYERS, **params)


def test_an_eval_set_without_the_catalog_layer_names_the_layer():
    with pytest.raises(UndefinedError, match="needs_the_catalog_layer"):
        _render_text("sft", _SITE, _MODEL, OUTPUT_ROOT=_OUT, EVAL_SET="smoke")


def test_an_extra_arg_may_not_repeat_a_recipe_arg(tmp_path):
    layer = tmp_path / "extra.yaml"
    layer.write_text("SFT_EXTRA_ARGS: {learning_rate: 1.0e-4}\n", encoding="utf-8")
    with pytest.raises(UndefinedError, match="SFT_EXTRA_ARGS_must_not_repeat"):
        _render_text("sft", *_LAYERS, layer, OUTPUT_ROOT=_OUT)


def test_an_extra_arg_reaches_the_trainer(tmp_path):
    layer = tmp_path / "extra.yaml"
    layer.write_text("SFT_EXTRA_ARGS: {gradient_checkpointing: true}\n", encoding="utf-8")
    t = yaml.safe_load(_render_text("sft", *_LAYERS, layer, OUTPUT_ROOT=_OUT))["granite.build"]["targets"]
    assert _config(t["train"])["openinstruct_sft_config"]["args"]["gradient_checkpointing"] is True


def _catalog_with(tmp_path, name, entry):
    cat = _yaml(_CATALOG)
    cat["EVAL_CATALOG"][name] = entry
    layer = tmp_path / "catalog.yaml"
    layer.write_text(yaml.safe_dump(cat), encoding="utf-8")
    return layer


_BAD_ENTRIES = [
    ("lmeval-x-generate", {"family": "lmeval", "benchmark": "lm-eval"}, "must_not_end_in_generate"),
    ("Lmeval-x", {"family": "lmeval", "benchmark": "lm-eval"}, "names_must_be_lowercase"),
    ("lmeval-x", {"family": "nope", "benchmark": "lm-eval"}, "family_must_be_a_steps_eval_family"),
    ("lmeval-x", {"family": "lmeval"}, "must_name_a_benchmark"),
    ("lmeval-x", {"family": "lmeval", "benchmark": "lm-eval", "split": True}, "scores_in_generation"),
    ("lmeval-x", {"family": "lmeval", "benchmark": "lm-eval", "split": "false"}, "must_be_true_or_false"),
    ("judged-x", {"family": "judged", "benchmark": "salad-bench", "score_gpu": True}, "score_gpu_needs_split"),
    ("judged-x", {"family": "judged", "benchmark": "salad-bench", "split": True}, "need_a_cpu_image"),
    ("nemoskills-x", {"family": "nemoskills", "benchmark": "gpqa", "secrets": "HF_TOKEN"}, "secrets_must_be_a_list"),
    ("nemoskills-x", {"family": "nemoskills", "benchmark": "gpqa", "secrets": ["hf-token"]}, "secrets_must_be_a_list"),
    ("olmes-x", {"family": "olmes", "benchmark": "olmes", "limit_cap": 0}, "limit_cap_must_be_a_positive_integer"),
    ("unitxt-x", {"family": "unitxt", "unitxt_config": {"tasks": "t", "limit": 3}}, "set_by_the_recipe"),
    ("tau-x", {"family": "tau", "benchmark": "tau-bench"}, "must_pin_a_gpu_image"),
]


@pytest.mark.parametrize("name, entry, error", _BAD_ENTRIES, ids=[e for _, _, e in _BAD_ENTRIES])
def test_a_bad_catalog_entry_fails_the_render_even_when_not_picked(tmp_path, name, entry, error):
    layer = _catalog_with(tmp_path, name, entry)
    with pytest.raises(UndefinedError, match=error):
        _render_text("sft", _SITE, _MODEL, layer, OUTPUT_ROOT=_OUT, EVAL_SET="lmeval-gsm8k")
