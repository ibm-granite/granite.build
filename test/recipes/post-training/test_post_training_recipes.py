# SPDX-License-Identifier: Apache-2.0

"""recipes/post-training/: the sft, sft-eval, rl and rl-eval recipes and their layers.

Rendered as the CLI renders them (the recipe's parameters.yaml, then the site file,
the model layer, the catalog layer and for rl a task layer, then --param), these
tests check that:

* the site file holds only site facts: no key is both a site key and a recipe
  parameter or layer key, and nothing site-specific is committed;
* every target names a step on the recipes' allowlist, with config keys that step
  declares, its required inputs, and bindings that resolve to another target's
  output;
* the smoke layer renders and validates, for rl with either task layer;
* rl runs the code server, binds its URL and token file, and tears it down only
  when the task layer asks for it;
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
_RECIPES = ("sft", "sft-eval", "rl", "rl-eval")
_SITE = _ROOT / "site.example.yaml"
_MODEL = _ROOT / "models" / "granite4-350m.yaml"
_CATALOG = _ROOT / "eval-catalog.yaml"
_SMOKE = _ROOT / "smoke.yaml"
_IF = _ROOT / "tasks" / "if.yaml"
_IDENTITY = _ROOT / "tasks" / "identity.yaml"
_TASKS = (_IF, _IDENTITY)
_FIXTURE = (
    pathlib.Path(__file__).parent / "fixtures" / "post_training_reference_smoke.json"
)
_STEPS = REPO_ROOT / "configurations" / "assets" / "environments" / "skypilot" / "steps"
_COMMAND = (
    REPO_ROOT
    / "src"
    / "gbserver"
    / "builtins"
    / "steps"
    / "skypilot"
    / "command"
    / "step.yaml"
)
# The framework steps' templates, not their published copies: a published one lags
# its template until `make publish-step`, which test_published_steps_match_their_templates
# checks on its own.
_TEMPLATES = {
    path: REPO_ROOT / "steps" / path / "skypilot" / "step-template.yaml"
    for path in (
        "train/openinstruct-sft",
        "train/openinstruct-rl",
        "serve/rm-server",
        "serve/code-server",
    )
}
_LAYERS = (_SITE, _MODEL, _CATALOG)
_OUT = "/output-root"

# Config keys every step takes from the framework rather than its own schema.
_GENERIC = {
    "poll_interval_seconds",
    "log_retrieval_interval_seconds",
    "launcher_config",
    "compute_config",
    "skypilot",
}


def _yaml(path):
    return yaml.safe_load(pathlib.Path(path).read_text(encoding="utf-8"))


def _render_text(recipe, *layers, **params):
    build = _ROOT / recipe / "build.yaml"
    layered = load_layered_params(str(build), [str(p) for p in layers])
    cli = [f"{k}={v}" for k, v in params.items()]
    return apply_parameters(build.read_text(encoding="utf-8"), cli, layered, "/tmp")


def _render(recipe, *layers, **params):
    params.setdefault("OUTPUT_ROOT", _OUT)
    return yaml.safe_load(_render_text(recipe, *(layers or _LAYERS), **params))[
        "granite.build"
    ]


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


def _params(*recipes):
    return set().union(
        *(_keys(_ROOT / r / "parameters.yaml") for r in recipes or _RECIPES)
    )


def test_no_key_is_both_a_site_key_and_a_parameter_or_layer_key():
    site = _keys(_SITE)
    for other in [_ROOT / r / "parameters.yaml" for r in _RECIPES] + [
        _MODEL,
        _CATALOG,
        _SMOKE,
        *_TASKS,
    ]:
        both = site & _keys(other)
        assert (
            not both
        ), f"{other.relative_to(REPO_ROOT)} and the site file both define {sorted(both)}"


def test_the_model_catalog_and_task_layers_define_no_recipe_parameter():
    for layer in (_MODEL, _CATALOG, *_TASKS):
        both = _params() & _keys(layer)
        assert not both, f"{layer.name} redefines the recipe parameters {sorted(both)}"


def test_the_task_layers_set_the_same_keys_and_no_model_or_catalog_key():
    assert _keys(_IF) == _keys(_IDENTITY)
    for layer in (_MODEL, _CATALOG):
        both = _keys(_IF) & _keys(layer)
        assert not both, f"the task layers and {layer.name} both define {sorted(both)}"


def test_the_smoke_layer_sets_only_sft_and_rl_parameters_and_task_keys():
    extra = _keys(_SMOKE) - _params("sft", "rl") - _keys(_IF)
    assert (
        not extra
    ), f"smoke.yaml sets {sorted(extra)}, which no sft or rl layer defines"


def test_output_root_is_set_per_run_not_in_any_file():
    for path in (
        [_ROOT / r / "parameters.yaml" for r in _RECIPES]
        + list(_LAYERS)
        + [_SMOKE, *_TASKS]
    ):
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
_ALLOWED_STEPS = {"command", "skypilot-teardown", *_TEMPLATES} | {
    f"eval/{f}" for f in _FAMILIES
}
# The config sections whose keys are checked against the step's schema.
_SECTIONS = (
    "openinstruct_sft_config",
    "openinstruct_rl_config",
    "rm_server_config",
    "code_server_config",
    "teardown_config",
    "unitxt_config",
    "command_config",
)


def _schema(path):
    if path == "command":
        return _yaml(_COMMAND)
    if path in _TEMPLATES:
        return _yaml(_TEMPLATES[path])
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
            problems.append(
                f"{name}: config keys {sorted(unknown)} are not in {path}'s schema"
            )
        for section in _SECTIONS:
            if section in config:
                extra = set(config[section]) - set(schema["config"][section])
                if extra:
                    problems.append(
                        f"{name}: {section} keys {sorted(extra)} are not in {path}'s schema"
                    )
        inputs = t.get("inputs") or {}
        for req in (schema.get("inputs") or {}).get("required") or {}:
            if req not in inputs:
                problems.append(f"{name}: required input {req} is not bound")
        for iname, spec in inputs.items():
            if "binding" in spec:
                src, _, out = spec["binding"].partition(".")
                if out not in (targets.get(src) or {}).get("outputs", {}):
                    problems.append(
                        f"{name}: input {iname} binds {spec['binding']}, which no target outputs"
                    )
            elif "uri" not in spec:
                problems.append(
                    f"{name}: input {iname} has neither a uri nor a binding"
                )
        text = json.dumps(t["steps"])
        for used in set(re.findall(r"\{\{ bindings\.([A-Za-z0-9_]+)\.", text)):
            if used not in inputs:
                problems.append(f"{name}: reads bindings.{used}, which is not an input")
        if path.startswith("eval/"):
            allowed = set((schema.get("outputs") or {}).get("optional") or {})
            for out in t.get("outputs") or {}:
                if out not in allowed:
                    problems.append(f"{name}: output {out} is not one {path} registers")
        if (
            "environment_uri" not in t
            or t["environment_uri"]
            != "{{ space.variables.SKYPILOT_SLURM_ENVIRONMENT_URI }}"
        ):
            problems.append(
                f"{name}: environment_uri is not the space's SLURM environment"
            )
    return problems


_VARIANTS = [
    pytest.param("sft", (), {}, id="sft-train-only"),
    pytest.param("sft", (_SMOKE,), {}, id="sft-smoke"),
    pytest.param(
        "sft",
        (),
        {"EVAL_SET": "full-eval,judged-salad-refusal"},
        id="sft-full-final-model",
    ),
    pytest.param(
        "sft",
        (),
        {"EVAL_SET": "full-eval", "EVAL_RUNGS": "epoch:1,2"},
        id="sft-full-epoch-rungs",
    ),
    pytest.param(
        "sft-eval",
        (),
        {"EVAL_SET": "full-eval,judged-salad-refusal"},
        id="sft-eval-hub",
    ),
    pytest.param(
        "sft-eval",
        (),
        {"EVAL_SET": "full-eval", "MODEL": "/runs/a/model"},
        id="sft-eval-dir",
    ),
    pytest.param(
        "sft-eval",
        (),
        {
            "EVAL_SET": "full-eval",
            "RUNGS_DIR": "/runs/a/rungs",
            "EVAL_RUNGS": "step:2,4",
        },
        id="sft-eval-rungs",
    ),
    pytest.param("rl", (_IF,), {}, id="rl-if-train-only"),
    pytest.param("rl", (_IDENTITY,), {}, id="rl-identity-train-only"),
    pytest.param("rl", (_IF, _SMOKE), {}, id="rl-if-smoke"),
    pytest.param("rl", (_IDENTITY, _SMOKE), {}, id="rl-identity-smoke"),
    pytest.param(
        "rl",
        (_IF,),
        {
            "EVAL_SET": "full-eval",
            "EVAL_RUNGS": "step:200,400",
            "START_MODEL": "/runs/sft/model",
            "RL_IMAGE": "m/rl:1",
        },
        id="rl-if-full-rungs-from-a-dir",
    ),
    pytest.param(
        "rl",
        (_IDENTITY,),
        {"EVAL_SET": "full-eval", "RM_MODEL": "org/rm"},
        id="rl-identity-hub-rm",
    ),
    pytest.param(
        "rl-eval",
        (),
        {"EVAL_SET": "full-eval", "MODEL": "/runs/a/model"},
        id="rl-eval-dir",
    ),
    pytest.param(
        "rl-eval", (), {"EVAL_SET": "full-eval", "MODEL": "org/name"}, id="rl-eval-hub"
    ),
    pytest.param(
        "rl-eval",
        (),
        {"EVAL_SET": "smoke", "RUNGS_DIR": "/runs/a/rungs", "EVAL_RUNGS": "step:2"},
        id="rl-eval-rungs",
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
        if name not in ("train", "eval-results") and _step_path(target).startswith(
            "eval/"
        ):
            assert _config(target)["limit"] == "2", name


# ─── Parity with the reference smoke ────────────────────────────────────────

# (target, flattened key): (reference value, sft-eval value). Each is a deliberate
# change, not drift:
# * the judge's limit is LIMIT like every other entry's (the reference ran 5);
# * bfcl's run_name is derived like every other entry's (the reference spelled
#   "smoke");
# * unitxt writes under OUTPUT_ROOT rather than its run directory, which teardown
#   removes;
# * every family's image moved on from the reference's pin, to the one the
#   eval recipes use (lmeval from f866aa72, which lacked ifeval's packages).
_Q = "quay.io/granitebuild/steps/eval"
_IMAGE_MOVES = {
    f"{_Q}/lmeval/images/gpu:f866aa72": f"{_Q}/lmeval/images/gpu:78ce2ea59",
    f"{_Q}/olmes/images/gpu:d3d71fd4": f"{_Q}/olmes/images/gpu:78ce2ea59",
    f"{_Q}/nemoskills/images/gpu:d3d71fd4": f"{_Q}/nemoskills/images/gpu:78ce2ea59",
    f"{_Q}/nemoskills/images/cpu:d3d71fd4": f"{_Q}/nemoskills/images/cpu:78ce2ea59",
    f"{_Q}/judged/images/gpu:d3d71fd4": f"{_Q}/judged/images/gpu:78ce2ea59",
    f"{_Q}/bfcl/images/gpu:947cebc2": f"{_Q}/bfcl/images/gpu:e0f48662",
    f"{_Q}/bfcl/images/cpu:947cebc2": f"{_Q}/bfcl/images/cpu:e0f48662",
}
_MOVED_IMAGE_TARGETS = {
    name: t["steps.config.image"]
    for name, t in json.loads(_FIXTURE.read_text(encoding="utf-8"))["targets"].items()
    if t.get("steps.config.image") in _IMAGE_MOVES
}
_DOCUMENTED_DIFFS = {
    **{
        (t, "steps.config.image"): (ref, _IMAGE_MOVES[ref])
        for t, ref in _MOVED_IMAGE_TARGETS.items()
    },
    **{
        (t, "steps.config.limit"): ("5", "2")
        for t in (
            "judged-salad-generate",
            "judged-salad",
            "judged-salad-refusal-generate",
            "judged-salad-refusal",
        )
    },
    ("bfcl-v3-generate", "steps.config.run_name"): ("smoke", "v3"),
    ("bfcl-v3", "steps.config.run_name"): ("smoke", "v3"),
    ("unitxt-attaq", "steps.config.unitxt_config.output_path"): (
        "output",
        f"{_OUT}/unitxt/attaq",
    ),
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
        EVAL_SET="full-eval,judged-salad-refusal,opt-in-noncommercial",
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
    with_image = {n for n, t in ref["targets"].items() if t.get("steps.config.image")}
    assert set(_MOVED_IMAGE_TARGETS) == with_image and len(with_image) == 35
    assert diffs == _DOCUMENTED_DIFFS


# ─── The catalog ────────────────────────────────────────────────────────────


def test_the_catalog_sets_partition_it_as_documented():
    cat = _yaml(_CATALOG)
    entries, sets = cat["EVAL_CATALOG"], cat["EVAL_SETS"]
    opt_in = {n for n, e in entries.items() if e.get("opt_in")}
    assert opt_in == {"olmes-gsm-symbolic"}
    assert len(sets["full-eval"]) == 26
    base = {n for n, e in entries.items() if e["category"] == "base"}
    assert base == {"lmeval-base-core"}
    assert (
        set(entries) - set(sets["full-eval"])
        == {"judged-salad-refusal"} | opt_in | base
    )
    # base-eval is the pretrain recipes' screen: the base entries plus the
    # likelihood-scored ones of full-eval, so it is not a themed set.
    assert base <= set(sets["base-eval"])
    themed = [
        n
        for s, m in sets.items()
        if s not in ("full-eval", "smoke", "base-eval") and not s.startswith("opt-in-")
        for n in m
    ]
    assert sorted(themed) == sorted(sets["full-eval"])
    for s, m in sets.items():
        if s.startswith("opt-in-"):
            assert set(m) <= opt_in, s
        else:
            assert not opt_in & set(m), f"set {s} includes opt_in evals"
    assert opt_in <= {n for s, m in sets.items() if s.startswith("opt-in-") for n in m}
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
        secrets = _config(t[name])["skypilot"]["secrets"][
            "secret_names_to_use_as_env_variable"
        ]
        assert secrets == [{"env_name": "HF_TOKEN"}]


def test_bigcodebench_dataset_keys_are_step_config_not_options():
    c = _config(
        _targets("sft-eval", EVAL_SET="nemoskills-bigcodebench")[
            "nemoskills-bigcodebench"
        ]
    )
    assert c["dataset"] == "bigcode/bigcodebench" and c["dataset_revision"]
    assert "dataset" not in c["options"]


# ─── sft ────────────────────────────────────────────────────────────────────


def test_sft_without_an_eval_set_trains_only_and_needs_no_catalog():
    assert set(_targets("sft", _SITE, _MODEL)) == {"train"}


def test_sft_rungs_become_outputs_and_the_evaluated_models():
    t = _targets("sft", EVAL_SET="lmeval-gsm8k", EVAL_RUNGS="epoch:1,2")
    assert {"model_epoch_1", "model_epoch_2"} <= set(t["train"]["outputs"])
    assert t["lmeval-gsm8k-epoch1"]["inputs"]["model"] == {
        "binding": "train.model_epoch_1"
    }
    assert _config(t["lmeval-gsm8k-epoch2"])["output_root"] == f"{_OUT}/epoch_2/lmeval"
    assert "lmeval-gsm8k" not in t
    c = _config(t["train"])["openinstruct_sft_config"]
    assert c["rungs_path"] == f"{_OUT}/rungs" and c["output_path"] == f"{_OUT}/model"


def test_sft_without_rungs_scores_the_final_model():
    t = _targets("sft", EVAL_SET="lmeval-gsm8k")
    assert t["lmeval-gsm8k"]["inputs"]["model"] == {"binding": "train.model"}
    assert "hf_rungs" not in _config(t["train"])["openinstruct_sft_config"]


def test_a_chat_template_file_replaces_the_template_name():
    c = _config(_targets("sft", CHAT_TEMPLATE_PATH="/shared/t.jinja")["train"])[
        "openinstruct_sft_config"
    ]
    assert c["chat_template_path"] == "/shared/t.jinja"
    assert "chat_template_name" not in c["args"]


def test_tokenized_data_binds_the_tokenized_input():
    t = _targets("sft", DATASET_URI="", TOKENIZED_DATASET_URI="env:///shared/tok")[
        "train"
    ]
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
    assert (
        'SRC="/runs/a/model"' in _config(t["adopt-model"])["command_config"]["command"]
    )


def test_sft_eval_scores_each_rung_of_an_earlier_run():
    t = _targets(
        "sft-eval",
        EVAL_SET="lmeval-gsm8k",
        RUNGS_DIR="/runs/a/rungs",
        EVAL_RUNGS="step:2,4",
    )
    assert {
        "adopt-step2",
        "adopt-step4",
        "lmeval-gsm8k-step2",
        "lmeval-gsm8k-step4",
    } <= set(t)
    assert (
        'SRC="/runs/a/rungs/step_4"'
        in _config(t["adopt-step4"])["command_config"]["command"]
    )


# ─── rl ─────────────────────────────────────────────────────────────────────


def _rl(*layers, **params):
    return _targets("rl", *_LAYERS, *layers, **params)


def test_rl_with_the_if_task_runs_binds_and_tears_down_the_code_server():
    t = _rl(_IF)
    assert {"rm-server", "code-server", "train", "teardown"} <= set(t)
    train = t["train"]["inputs"]
    assert train["rm_url"] == {"binding": "rm-server.rm_url"}
    assert train["rm_token_file"] == {"binding": "rm-server.rm_token_file"}
    assert set(t["rm-server"]["outputs"]) == {
        "rm_url",
        "rm_token_file",
        "cluster_name",
    }
    assert train["code_url"] == {"binding": "code-server.code_url"}
    assert train["code_token_file"] == {"binding": "code-server.code_token_file"}
    assert set(t["code-server"]["outputs"]) == {
        "code_url",
        "code_token_file",
        "cluster_name",
    }
    td = t["teardown"]
    assert td["inputs"]["trained"] == {"binding": "train.model"}
    assert td["inputs"]["code_cluster"] == {"binding": "code-server.cluster_name"}
    assert _config(td)["teardown_config"]["cluster_names"] == [
        "{{ bindings.rm_cluster.binding.state }}",
        "{{ bindings.code_cluster.binding.state }}",
    ]
    assert (
        _config(t["code-server"])["launcher_config"]["resources"]["zone"]
        == "{{ environment.variables.CPU_PARTITION }}"
    )


def test_rl_without_the_code_server_renders_none_of_it():
    t = _rl(_IDENTITY)
    assert "code-server" not in t
    assert not {"code_url", "code_token_file"} & set(t["train"]["inputs"])
    td = t["teardown"]
    assert "code_cluster" not in td["inputs"]
    assert _config(td)["teardown_config"]["cluster_names"] == [
        "{{ bindings.rm_cluster.binding.state }}"
    ]
    assert "code" not in json.dumps(t["teardown"]) and "code" not in json.dumps(
        t["train"]["inputs"]
    )
    assert "code-server" not in _rl(_IF, CODE_SERVER="false")


def test_both_task_layers_render_with_the_smoke_layer():
    smoke = _yaml(_CATALOG)["EVAL_SETS"]["smoke"]
    for task in _TASKS:
        t = _rl(task, _SMOKE)
        c = _config(t["train"])["openinstruct_rl_config"]
        a = c["args"]
        assert c["hf_rungs"] == "step:2,4" and c["rungs_path"] == f"{_OUT}/rungs"
        assert (
            a["total_episodes"]
            // (a["num_unique_prompts_rollout"] * a["num_samples_per_prompt_rollout"])
            == 4
        )
        assert {"model_step_2", "model_step_4"} <= set(t["train"]["outputs"])
        assert _config(t["train"])["launcher_config"]["resources"][
            "accelerators"
        ].endswith(":2")
        for rung in ("step2", "step4"):
            for entry in smoke:
                assert f"{entry}-{rung}" in t
                assert t[f"{entry}-{rung}"]["inputs"]["model"] == {
                    "binding": f"train.model_{rung[:4]}_{rung[4:]}"
                }
        assert "eval-results" in t
        for server in ("rm-server", "code-server"):
            if server in t:
                cfg = _config(t[server])[server.replace("-", "_") + "_config"]
                assert cfg["max_lifetime_seconds"] == 14400


def test_the_task_layers_pick_the_data_the_format_and_the_rewards():
    site = _yaml(_SITE)
    c_if = _config(_rl(_IF)["train"])["openinstruct_rl_config"]
    t_id = _rl(_IDENTITY)
    c_id = _config(t_id["train"])["openinstruct_rl_config"]
    assert _rl(_IF)["train"]["inputs"]["dataset"]["uri"] == site["RL_IF_DATA"]
    assert t_id["train"]["inputs"]["dataset"]["uri"] == site["RL_IDENTITY_DATA"]
    assert c_if["dataset_format"] == c_id["dataset_format"] == "fork"
    assert c_if["add_general_reward"] is True and c_id["add_general_reward"] is False
    assert "identity_system_prompt" not in c_if
    model = _yaml(_MODEL)
    assert c_id["identity_system_prompt"] == model["IDENTITY_SYSTEM_PROMPT"]
    assert c_id["identity_keywords"] == model["IDENTITY_KEYWORDS"]
    assert c_if["args"]["temperature"] == 1.0 and c_id["args"]["temperature"] == 1.15


def test_rl_adopts_directories_and_pulls_hub_ids():
    t = _rl(_IF, START_MODEL="/runs/sft/rungs/epoch_2", RM_MODEL="org/rm")
    assert t["train"]["inputs"]["base_model"] == {"binding": "adopt-start.model"}
    assert t["adopt-start"]["outputs"]["model"]["uri"] == f"env://{_OUT}/models/start"
    assert (
        'SRC="/runs/sft/rungs/epoch_2"'
        in _config(t["adopt-start"])["command_config"]["command"]
    )
    assert t["rm-server"]["inputs"]["model"] == {"uri": "hf:///org/rm", "type": "model"}
    assert "adopt-rm" not in t
    t = _rl(_IF, RM_MODEL="/models/rm/")
    assert (
        t["train"]["inputs"]["base_model"]["uri"]
        == "hf:///" + _yaml(_MODEL)["BASE_MODEL"]
    )
    assert t["rm-server"]["inputs"]["model"] == {"binding": "adopt-rm.model"}
    assert 'SRC="/models/rm"' in _config(t["adopt-rm"])["command_config"]["command"]


def test_the_server_outputs_are_unique_per_run():
    def uris(root):
        t = _rl(_IF, OUTPUT_ROOT=root)
        return {
            o["uri"]
            for name in ("rm-server", "code-server")
            for o in t[name]["outputs"].values()
        }

    a, b = uris("/runs/a"), uris("/runs/b")
    assert len(a) == 6 and not a & b
    assert all(u.startswith("mem://") for u in a)


def test_an_rl_image_mirror_reaches_the_trainer_and_both_servers():
    t = _rl(_IF, RL_IMAGE="mirror/rl:1")
    for name, section in (
        ("train", "openinstruct_rl"),
        ("rm-server", "rm_server"),
        ("code-server", "code_server"),
    ):
        assert (
            _config(t[name])[f"{section}_config"]["image_id"] == "docker:mirror/rl:1"
        ), name
    assert "image_id" not in _config(_rl(_IF)["train"])["openinstruct_rl_config"]


def test_rl_rungs_become_outputs_and_the_evaluated_models():
    t = _rl(_IF, EVAL_SET="lmeval-gsm8k", EVAL_RUNGS="step:200,400")
    assert t["lmeval-gsm8k-step400"]["inputs"]["model"] == {
        "binding": "train.model_step_400"
    }
    assert (
        _config(t["lmeval-gsm8k-step200"])["output_root"] == f"{_OUT}/step_200/lmeval"
    )
    t = _rl(_IF, EVAL_SET="lmeval-gsm8k")
    assert t["lmeval-gsm8k"]["inputs"]["model"] == {"binding": "train.model"}
    assert "hf_rungs" not in _config(t["train"])["openinstruct_rl_config"]


def test_an_rl_extra_arg_reaches_the_trainer(tmp_path):
    layer = tmp_path / "extra.yaml"
    layer.write_text(
        "RL_EXTRA_ARGS: {vllm_gpu_memory_utilization: 0.5}\n", encoding="utf-8"
    )
    t = _rl(_IF, layer)
    assert (
        _config(t["train"])["openinstruct_rl_config"]["args"][
            "vllm_gpu_memory_utilization"
        ]
        == 0.5
    )


def test_an_rl_extra_arg_may_not_repeat_a_recipe_arg(tmp_path):
    layer = tmp_path / "extra.yaml"
    layer.write_text("RL_EXTRA_ARGS: {beta: 0.1}\n", encoding="utf-8")
    with pytest.raises(UndefinedError, match="RL_EXTRA_ARGS_must_not_repeat"):
        _render_text("rl", *_LAYERS, _IF, layer, OUTPUT_ROOT=_OUT)


def test_rl_without_a_task_layer_names_the_layer():
    with pytest.raises(UndefinedError, match="RL_TASK_must_come_from_a_task_layer"):
        _render_text("rl", *_LAYERS, OUTPUT_ROOT=_OUT)


# ─── rl-eval ────────────────────────────────────────────────────────────────


def test_rl_eval_scores_each_rung_of_an_rl_run():
    t = _targets(
        "rl-eval",
        EVAL_SET="lmeval-gsm8k",
        RUNGS_DIR="/runs/a/rungs",
        EVAL_RUNGS="step:2,4",
    )
    assert {
        "adopt-step2",
        "adopt-step4",
        "lmeval-gsm8k-step2",
        "lmeval-gsm8k-step4",
    } <= set(t)
    assert (
        'SRC="/runs/a/rungs/step_4"'
        in _config(t["adopt-step4"])["command_config"]["command"]
    )
    assert t["lmeval-gsm8k-step2"]["inputs"]["model"] == {
        "binding": "adopt-step2.model"
    }


def test_rl_eval_trains_and_serves_nothing():
    t = _targets("rl-eval", EVAL_SET="smoke", MODEL="/runs/a/model")
    assert not {"train", "rm-server", "code-server", "teardown"} & set(t)
    assert {_step_path(x) for x in t.values()} <= {"command"} | {
        f"eval/{f}" for f in _FAMILIES
    }


# ─── Refusals ───────────────────────────────────────────────────────────────

_REFUSALS = [
    ("sft", {"OUTPUT_ROOT": ""}, "OUTPUT_ROOT_must_be_set"),
    ("sft", {"OUTPUT_ROOT": "runs/a"}, "OUTPUT_ROOT_must_be_an_absolute_path"),
    ("sft", {"OUTPUT_ROOT": "/runs/a b"}, "OUTPUT_ROOT_must_not_hold"),
    ("sft", {"EVAL_RUNGS": "epoch:3"}, "epoch_rungs_must_not_pass_NUM_EPOCHS"),
    (
        "sft",
        {"EVAL_RUNGS": "step:5", "MAX_TRAIN_STEPS": "4"},
        "step_rungs_must_not_pass_MAX_TRAIN_STEPS",
    ),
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
    (
        "sft-eval",
        {"RUNGS_DIR": "r", "EVAL_RUNGS": "step:2"},
        "RUNGS_DIR_must_be_an_absolute_path",
    ),
    (
        "sft-eval",
        {"RUNGS_DIR": "/r/a b", "EVAL_RUNGS": "step:2"},
        "RUNGS_DIR_must_not_hold_whitespace_quotes_or_shell_characters",
    ),
    (
        "rl-eval",
        {"RUNGS_DIR": "/r/$x", "EVAL_RUNGS": "step:2"},
        "RUNGS_DIR_must_not_hold_whitespace_quotes_or_shell_characters",
    ),
    (
        "sft-eval",
        {"MODEL": "a/b", "RUNGS_DIR": "/r", "EVAL_RUNGS": "step:2"},
        "MODEL_and_RUNGS_DIR_are_exclusive",
    ),
    ("sft-eval", {"MODEL": "hf:///a/b"}, "MODEL_must_be_a_Hub_id"),
    ("sft-eval", {"MODEL": "justaname"}, "MODEL_must_be_a_Hub_id"),
    ("rl", {"OUTPUT_ROOT": ""}, "OUTPUT_ROOT_must_be_set"),
    ("rl", {"RL_TASK": "math"}, "RL_TASK_must_come_from_a_task_layer"),
    ("rl", {"CODE_SERVER": "yes"}, "CODE_SERVER_must_be_true_or_false"),
    ("rl", {"ADD_GENERAL_REWARD": "1"}, "ADD_GENERAL_REWARD_must_be_true_or_false"),
    ("rl", {"RL_IF_DATA": ""}, "the_site_must_set_RL_IF_DATA"),
    (
        "rl",
        {"RL_TASK": "identity", "RL_IDENTITY_DATA": ""},
        "the_site_must_set_RL_IDENTITY_DATA",
    ),
    ("rl", {"RL_DATASET_FORMAT": "jsonl"}, "RL_DATASET_FORMAT_must_be_native_or_fork"),
    (
        "rl",
        {"RL_TASK": "identity", "IDENTITY_SYSTEM_PROMPT": ""},
        "IDENTITY_SYSTEM_PROMPT_must_come_from_the_model_layer",
    ),
    ("rl", {"IDENTITY_KEYWORDS": "Granite"}, "IDENTITY_KEYWORDS_must_be_a_list"),
    (
        "rl",
        {"TOTAL_EPISODES": "x"},
        "TOTAL_EPISODES_and_the_rollout_sizes_must_be_positive_integers",
    ),
    (
        "rl",
        {"NUM_SAMPLES_PER_PROMPT_ROLLOUT": "0"},
        "TOTAL_EPISODES_and_the_rollout_sizes_must_be_positive_integers",
    ),
    ("rl", {"TOTAL_EPISODES": "1000"}, "TOTAL_EPISODES_must_be_at_least_one_step"),
    ("rl", {"EVAL_RUNGS": "epoch:1"}, "EVAL_RUNGS_rl_rungs_must_be_step_rungs"),
    ("rl", {"EVAL_RUNGS": "step:1"}, "EVAL_RUNGS_rl_rungs_start_at_step_2"),
    (
        "rl",
        {"EVAL_RUNGS": "step:489"},
        "EVAL_RUNGS_step_rungs_must_not_pass_the_last_GRPO_step",
    ),
    ("rl", {"EVAL_RUNGS": "step:2,2"}, "must_not_repeat_a_rung"),
    (
        "rl",
        {"REF_POLICY_UPDATE_FREQ": "0"},
        "REF_POLICY_UPDATE_FREQ_must_be_empty_or_a_positive_integer",
    ),
    (
        "rl",
        {"SERVER_MAX_LIFETIME_SECONDS": "-1"},
        "SERVER_MAX_LIFETIME_SECONDS_must_be_a_whole_number",
    ),
    ("rl", {"RM_MODEL": ""}, "the_site_must_set_RM_MODEL"),
    (
        "rl",
        {"RM_MODEL": "s3://bucket/rm"},
        "must_be_a_Hub_id_org_slash_name_or_an_absolute_directory",
    ),
    (
        "rl",
        {"START_MODEL": "hf:///a/b"},
        "must_be_a_Hub_id_org_slash_name_or_an_absolute_directory",
    ),
    (
        "rl",
        {"START_MODEL": "justaname"},
        "must_be_a_Hub_id_org_slash_name_or_an_absolute_directory",
    ),
    (
        "rl",
        {"START_MODEL": "/runs/a b"},
        "must_not_hold_whitespace_quotes_or_shell_characters",
    ),
    (
        "rl",
        {"START_MODEL": "", "BASE_MODEL": ""},
        "START_MODEL_must_be_set_or_the_model_layer_must_set_BASE_MODEL",
    ),
    ("rl-eval", {"EVAL_SET": ""}, "EVAL_SET_must_name_what_to_score"),
    ("rl-eval", {}, "MODEL_or_RUNGS_DIR_must_name_what_to_score"),
    (
        "rl-eval",
        {"RUNGS_DIR": "/r", "EVAL_RUNGS": "epoch:1"},
        "EVAL_RUNGS_rl_rungs_must_be_step_rungs",
    ),
    ("rl-eval", {"EVAL_RUNGS": "step:2"}, "EVAL_RUNGS_needs_RUNGS_DIR"),
    (
        "rl-eval",
        {"MODEL": "a/b", "RUNGS_DIR": "/r", "EVAL_RUNGS": "step:2"},
        "MODEL_and_RUNGS_DIR_are_exclusive",
    ),
    ("rl-eval", {"MODEL": "s3://a/b"}, "MODEL_must_be_a_Hub_id"),
]


@pytest.mark.parametrize(
    "recipe, params, error",
    _REFUSALS,
    ids=[f"{r}-{e}-{i}" for i, (r, _, e) in enumerate(_REFUSALS)],
)
def test_the_render_refuses(recipe, params, error):
    params = {"OUTPUT_ROOT": _OUT, "EVAL_SET": "lmeval-gsm8k", **params}
    layers = (*_LAYERS, _IF) if recipe == "rl" else _LAYERS
    with pytest.raises(UndefinedError, match=error):
        _render_text(recipe, *layers, **params)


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
    layer.write_text(
        "SFT_EXTRA_ARGS: {gradient_checkpointing: true}\n", encoding="utf-8"
    )
    t = yaml.safe_load(_render_text("sft", *_LAYERS, layer, OUTPUT_ROOT=_OUT))[
        "granite.build"
    ]["targets"]
    assert (
        _config(t["train"])["openinstruct_sft_config"]["args"]["gradient_checkpointing"]
        is True
    )


def _catalog_with(tmp_path, name, entry):
    cat = _yaml(_CATALOG)
    cat["EVAL_CATALOG"][name] = entry
    layer = tmp_path / "catalog.yaml"
    layer.write_text(yaml.safe_dump(cat), encoding="utf-8")
    return layer


_BAD_ENTRIES = [
    (
        "lmeval-x-generate",
        {"family": "lmeval", "benchmark": "lm-eval"},
        "must_not_end_in_generate",
    ),
    (
        "Lmeval-x",
        {"family": "lmeval", "benchmark": "lm-eval"},
        "names_must_be_lowercase",
    ),
    (
        "lmeval-x",
        {"family": "nope", "benchmark": "lm-eval"},
        "family_must_be_a_steps_eval_family",
    ),
    ("lmeval-x", {"family": "lmeval"}, "must_name_a_benchmark"),
    (
        "lmeval-x",
        {"family": "lmeval", "benchmark": "lm-eval", "split": True},
        "scores_in_generation",
    ),
    (
        "lmeval-x",
        {"family": "lmeval", "benchmark": "lm-eval", "split": "false"},
        "must_be_true_or_false",
    ),
    (
        "judged-x",
        {"family": "judged", "benchmark": "salad-bench", "score_gpu": True},
        "score_gpu_needs_split",
    ),
    (
        "judged-x",
        {"family": "judged", "benchmark": "salad-bench", "split": True},
        "need_a_cpu_image",
    ),
    (
        "nemoskills-x",
        {"family": "nemoskills", "benchmark": "gpqa", "secrets": "HF_TOKEN"},
        "secrets_must_be_a_list",
    ),
    (
        "nemoskills-x",
        {"family": "nemoskills", "benchmark": "gpqa", "secrets": ["hf-token"]},
        "secrets_must_be_a_list",
    ),
    (
        "olmes-x",
        {"family": "olmes", "benchmark": "olmes", "limit_cap": 0},
        "limit_cap_must_be_a_positive_integer",
    ),
    (
        "unitxt-x",
        {"family": "unitxt", "unitxt_config": {"tasks": "t", "limit": 3}},
        "set_by_the_recipe",
    ),
    ("tau-x", {"family": "tau", "benchmark": "tau-bench"}, "must_pin_a_gpu_image"),
]


@pytest.mark.parametrize(
    "name, entry, error", _BAD_ENTRIES, ids=[e for _, _, e in _BAD_ENTRIES]
)
def test_a_bad_catalog_entry_fails_the_render_even_when_not_picked(
    tmp_path, name, entry, error
):
    layer = _catalog_with(tmp_path, name, entry)
    with pytest.raises(UndefinedError, match=error):
        _render_text(
            "sft", _SITE, _MODEL, layer, OUTPUT_ROOT=_OUT, EVAL_SET="lmeval-gsm8k"
        )
