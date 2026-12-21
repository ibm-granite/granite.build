#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""recipes/pretrain/pretrain: pretrain an lm-engine model from scratch.

The recipe is rendered the way ``gb build start`` renders it, through
gbcli.utils.buildutil.apply_parameters, with its parameters layered: the recipe's
parameters.yaml, then a site file, then --param overrides (ibm-granite/granite.build#665).

The site file is NOT in this repository -- it carries the cluster, its partitions,
the image refs and the dataset and tokenizer paths. parameters.yaml holds the
experiment and nothing else, so the tests supply a placeholder site layer built from
``_SITE_KEYS`` and assert that the two key sets stay disjoint. Task 19 of the plan
replaces the placeholder with ``recipes/pretrain/site.example.yaml``.

What is asserted is agreement between values a person would otherwise keep in step by
hand: the 88 lm-engine knobs against ``render_config.DEFAULT_KNOBS``, the rung outputs
against the rung parameters, and the rendered config keys against the steps' schemas.
"""

import importlib.util
import pathlib
import re

import jinja2
import pytest
import yaml
from jinja2 import meta
from libgbtest.site_template import LEAK

from gbcli.services.service_build import get_params_from_file
from gbcli.utils.buildutil import apply_parameters

_REPO = pathlib.Path(__file__).resolve().parents[3]
_PRETRAIN = _REPO / "recipes" / "pretrain"
_RECIPE = _PRETRAIN / "pretrain"
_BUILD = _RECIPE / "build.yaml"
_PARAMS = _RECIPE / "parameters.yaml"
_STEPS = _REPO / "steps"
_RENDER_CONFIG = _STEPS / "train/lm-engine/pretrain/skypilot/src/render_config.py"

# step_uri -> the file whose `config` is that step's schema. All are in use (the
# eval step is space://steps/eval/<family>, one per family);
# test_every_step_uri_is_expected holds the set to exactly these.
_STEP_SCHEMAS = {
    "space://steps/train/lm-engine/pretrain": _STEPS
    / "train/lm-engine/pretrain/skypilot/step-template.yaml",
    "space://steps/train/lm-engine/export": _STEPS
    / "train/lm-engine/export/skypilot/step-template.yaml",
    # The eval families an EVAL_CATALOG entry can name (its `family`): the steps/eval
    # steps that share the granite-evals config contract.
    **{
        f"space://steps/eval/{t.parts[-3]}": t
        for t in sorted((_STEPS / "eval").glob("*/skypilot/step-template.yaml"))
        if "output_dir.j2" in t.read_text(encoding="utf-8")
    },
    # The roll-up runs the built-in command step, whose schema is gbserver's own.
    "space://steps/command": _REPO
    / "src/gbserver/builtins/steps/skypilot/command/step.yaml",
}

# Top-level step config keys every SkyPilot step reads through the shared monitor or
# the launcher, not through its own schema. `zone` is the SLURM partition the
# launcher falls back to when launcher_config.resources names none.
_GENERIC_CONFIG = {
    "poll_interval_seconds",
    "log_retrieval_interval_seconds",
    "log_retrieval_mode",
    "compute_config",
    "launcher_config",
    "zone",
    # Read by the SkyPilot environment itself: the declared space secrets.
    "skypilot",
}

# Free-form mappings: the schema spells them `{}` on purpose, so the key-by-key
# comparison test_every_recipe_config_key_is_in_step_schema makes for nested
# mappings cannot apply to them. `lme` has its own, stricter test below.
_FREE_FORM_CONFIG = {"lme", "nccl_env", "expected"}

# Everything the site file supplies, with placeholder values. Deliberately NOT in
# parameters.yaml: a cluster identifier, a shared-filesystem path, a registry ref or
# a dataset path in this repository is a leak, and a key defined in both layers hides
# the site's value behind the recipe's default.
_SITE_KEYS = {
    "WORKDIR_ROOT": "/shared/pretrain",
    "LME_IMAGE": "registry.example.org/my-team/lm-engine:0.1.0",
    "DATASET_URI": "env:///shared/data/nemotron-full",
    "TOKENIZER_URI": "env:///shared/tokenizers/granite-4",
    # The corpus's format belongs to the dataset DATASET_URI names.
    "FILE_TYPE": "hf_parquet",
    "COL_NAME": "contents",
    "COS_BUCKET": "example-bucket",
    "COS_ROOT": "tables/example",
    "COS_CACHE_DIR": "/cos-cache",
    # Empty, as a site that never streams leaves it: COS_STREAM true then fails
    # the render, so the tests that stream set it (_COS_ON).
    "COS_ENDPOINT": "",
    "COS_REGION": "example-region",
    "GPU_ACCELERATOR": "H100",
    "NCCL_ENV": {"NCCL_IB_HCA": "example_hca0,example_hca1"},
    # The eval fan-out's site facts: one image pin per eval family, two filesystem
    # roots and the accelerator model one eval GPU is asked for. None of them is an
    # experiment knob, so none of them may sit in parameters.yaml.
    "EVAL_IMAGES": {
        "lmeval": {"gpu": "registry.example.org/my-team/granite-evals-lmeval:0.1.0"},
    },
    "EVAL_ROOT": "/shared/evals",
    "HF_CACHE_PATH": "/shared/hf-cache",
    "EVAL_ACCELERATORS": "H100",
    # SLURM placement: the cluster layer's partitions. CPU targets run on
    # CPU_PARTITION, the per-rung evals on EVAL_PARTITION; train takes the
    # environment's default (GPU) partition.
    # Distinctive values, so a partition hardcoded in build.yaml cannot pass.
    "CPU_PARTITION": "cpu-partition-x",
    "EVAL_PARTITION": "eval-partition-x",
    # The Hugging Face org the exports and the roll-up are pushed to. Empty pushes
    # nothing, which is what every test that does not name one renders.
    "HF_PUSH_ORG": "",
    # The Enterprise resource group the repos are created in. Empty pins none.
    "HF_RESOURCE_GROUP_ID": "",
}

# The knobs the site file sets, so parameters.yaml carries no path at all.
_SITE_KNOBS = {
    "dataset_path",
    "tokenizer_name",
    "file_type",
    "col_name",
    "cos_bucket",
    "cos_root",
    "cos_cache_dir",
}

# Site keys the recipe has retired. build.yaml names them only to refuse them
# ("... is defined"), so they are undeclared on purpose.
_RETIRED_SITE_KEYS = {"DATASET_PATH", "TOKENIZER_NAME"}


# ─── Rendering ────────────────────────────────────────────────────────────────


def _render_config():
    """render_config.py, imported by path: it is a step's source, not an installed module."""
    spec = importlib.util.spec_from_file_location(
        "_pretrain_render_config", _RENDER_CONFIG
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _site(tmp_path):
    path = tmp_path / "site.yaml"
    path.write_text(yaml.safe_dump(_SITE_KEYS), encoding="utf-8")
    return path


def _layer(tmp_path, name, mapping):
    """An extra --param-file layer.

    The only way to set a list or a mapping: the CLI hands --param values through as
    strings, so EVAL_CATALOG -- a list of dicts -- can only arrive in a file."""
    path = tmp_path / f"{name}.yaml"
    path.write_text(yaml.safe_dump(mapping), encoding="utf-8")
    return path


def _layered(tmp_path, *layers):
    """Merge parameter files in order, later layers replacing a key whole.

    Mirrors the layered --param-file of ibm-granite/granite.build#665 (the recipe's
    parameters.yaml first, then each --param-file in order); --param overrides are
    applied after this by apply_parameters.
    """
    merged = {}
    for layer in (_PARAMS, _site(tmp_path), *layers):
        merged.update(get_params_from_file(str(layer)))
    return merged


def _render_text(tmp_path, *layers, **params):
    """Render with the site layer; params arrive as strings, exactly as
    `--param KEY=VALUE` delivers them."""
    cli = [f"{k}={v}" for k, v in params.items()]
    return apply_parameters(
        _BUILD.read_text(encoding="utf-8"),
        cli,
        _layered(tmp_path, *layers),
        str(tmp_path),
    )


def _render(tmp_path, *layers, **params):
    return yaml.safe_load(_render_text(tmp_path, *layers, **params))


def _targets(rendered):
    return rendered["granite.build"]["targets"]


def _step(rendered, target):
    (step,) = _targets(rendered)[target]["steps"]
    return step


def _config(rendered, target):
    return _step(rendered, target)["config"]


def _yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _schema(uri):
    return _yaml(_STEP_SCHEMAS[uri]).get("config", {})


def _norm(value):
    """None and "" both mean "unset" to render_config._is_set; a YAML round trip
    through a recipe parameter turns one into the other."""
    return "" if value is None else value


# ─── The train-only slice renders ─────────────────────────────────────────────


def test_train_only_renders(tmp_path):
    text = _render_text(tmp_path, RUN_NAME="t")
    assert "$${" not in text and "<%" not in text
    rendered = yaml.safe_load(text)
    assert set(_targets(rendered)) == {"data-check", "train"}


def test_data_check_runs_the_pretrain_step_on_cpu(tmp_path):
    rendered = _render(tmp_path)
    step = _step(rendered, "data-check")
    assert step["step_uri"] == "space://steps/train/lm-engine/pretrain"
    config = step["config"]
    assert config["phase"] == "data-check"
    # A CPU job: no accelerators anywhere in the launcher or the compute floor.
    assert "num_gpus_per_node" not in config["compute_config"]
    assert "accelerators" not in config["launcher_config"]["resources"]


def test_train_is_a_multi_node_gpu_target(tmp_path):
    params = _layered(tmp_path)
    config = _config(_render(tmp_path), "train")
    assert config["phase"] == "train"
    assert config["compute_config"]["num_nodes"] == int(params["NUM_NODES"])
    assert config["compute_config"]["num_gpus_per_node"] == int(params["GPUS_PER_NODE"])
    assert config["launcher_config"]["resources"]["accelerators"] == (
        f"{_SITE_KEYS['GPU_ACCELERATOR']}:{params['GPUS_PER_NODE']}"
    )


def test_train_is_ordered_after_data_check(tmp_path):
    """Ordering only: no artifact flows, but a bad corpus must not cost an allocation."""
    train = _targets(_render(tmp_path))["train"]
    bindings = {
        name: spec["binding"]
        for name, spec in train["inputs"].items()
        if "binding" in spec
    }
    assert any(b.startswith("data-check.") for b in bindings.values()), bindings


# ─── NCCL: site fabric facts, and the recipe's run knobs as step config ──────
# nccl_env reaches the job only when num_nodes > 1; the run knobs are their own
# step config keys, which the step exports on every run, one node included.


def test_nccl_run_knobs_are_parameters_and_reach_the_job(tmp_path):
    params = _yaml(_PARAMS)
    assert {"NCCL_TIMEOUT", "NCCL_DEBUG_SUBSYS"} <= set(params)
    config = _config(_render(tmp_path), "train")
    assert config["nccl_timeout"] == str(params["NCCL_TIMEOUT"])
    # nccl_env is the site's fabric facts and nothing else.
    assert config["nccl_env"] == _SITE_KEYS["NCCL_ENV"]


def test_an_empty_nccl_debug_subsys_renders_empty(tmp_path):
    assert _yaml(_PARAMS)["NCCL_DEBUG_SUBSYS"] == ""
    config = _config(_render(tmp_path), "train")
    assert config["nccl_debug_subsys"] == ""
    assert "NCCL_DEBUG_SUBSYS" not in config["nccl_env"]


def test_a_null_nccl_debug_subsys_renders_empty_not_none(tmp_path):
    layer = _layer(tmp_path, "null-subsys", {"NCCL_DEBUG_SUBSYS": None})
    assert _config(_render(tmp_path, layer), "train")["nccl_debug_subsys"] == ""


def test_a_set_nccl_debug_subsys_reaches_the_job(tmp_path):
    config = _config(_render(tmp_path, NCCL_DEBUG_SUBSYS="INIT,ENV"), "train")
    assert config["nccl_debug_subsys"] == "INIT,ENV"
    assert config["nccl_env"] == _SITE_KEYS["NCCL_ENV"]


def test_an_nccl_timeout_override_reaches_the_job(tmp_path):
    config = _config(_render(tmp_path, NCCL_TIMEOUT="600000"), "train")
    assert config["nccl_timeout"] == "600000"
    assert "NCCL_TIMEOUT" not in config["nccl_env"]


def test_a_non_mapping_nccl_env_fails_the_render(tmp_path):
    layer = _layer(tmp_path, "bad-nccl", {"NCCL_ENV": "NCCL_IB_HCA=example_hca0"})
    with pytest.raises(Exception, match="NCCL_ENV_must_be_a_mapping"):
        _render_text(tmp_path, layer)


# ─── COS streaming ───────────────────────────────────────────────────────────
# Only data-check and train read the corpus, so only they get the endpoint and
# the HMAC keys; the keys arrive as declared space secrets, never as config.

_COS_ON = dict(COS_STREAM="true", COS_ENDPOINT="https://s3.example.invalid")
_LME_TARGETS = ("data-check", "train")
# Rungs, evals and pushes, so every kind of target the recipe has is rendered.
_EVERY_TARGET = dict(
    EXPORT_RUNGS="10000",
    EVAL_RUNGS="20000",
    FULL_EVAL_RUNGS="20000",
    HF_PUSH_ORG="example-org",
)
_COS_SECRETS = [
    {"env_name": "AWS_ACCESS_KEY_ID", "secret_name": "COS_ACCESS_KEY_ID"},
    {"env_name": "AWS_SECRET_ACCESS_KEY", "secret_name": "COS_SECRET_ACCESS_KEY"},
]


def _secrets(rendered, target):
    return (
        _config(rendered, target)
        .get("skypilot", {})
        .get("secrets", {})
        .get("secret_names_to_use_as_env_variable")
    )


def test_cos_streaming_is_off_by_default(tmp_path):
    for target in _LME_TARGETS:
        assert _config(_render(tmp_path), target)["lme"]["cos_stream"] is False


def test_no_secret_is_declared_when_cos_is_off(tmp_path):
    """A declared secret the space does not hold fails the target, so none by default."""
    rendered = _render(tmp_path, **_EVERY_TARGET)
    for target in _targets(rendered):
        config = _config(rendered, target)
        assert "skypilot" not in config, target
        assert "cos_endpoint" not in config, target


def test_cos_secrets_reach_only_the_lme_targets(tmp_path):
    rendered = _render(tmp_path, **_COS_ON, **_EVERY_TARGET)
    assert {"export-10000", "eval-combined", "push-10000", "push-evals"} <= set(
        _targets(rendered)
    )
    for target in _targets(rendered):
        if target in _LME_TARGETS:
            assert _secrets(rendered, target) == _COS_SECRETS, target
        else:
            config = _config(rendered, target)
            assert "skypilot" not in config, target
            assert "cos_endpoint" not in config, target


def test_the_cos_secret_names_are_parameters(tmp_path):
    params = _yaml(_PARAMS)
    assert params["COS_ACCESS_KEY_SECRET"] == "COS_ACCESS_KEY_ID"
    assert params["COS_SECRET_KEY_SECRET"] == "COS_SECRET_ACCESS_KEY"
    rendered = _render(
        tmp_path,
        **_COS_ON,
        COS_ACCESS_KEY_SECRET="MY_KEY_ID",
        COS_SECRET_KEY_SECRET="MY_SECRET",
    )
    for target in _LME_TARGETS:
        assert _secrets(rendered, target) == [
            {"env_name": "AWS_ACCESS_KEY_ID", "secret_name": "MY_KEY_ID"},
            {"env_name": "AWS_SECRET_ACCESS_KEY", "secret_name": "MY_SECRET"},
        ], target


def test_cos_endpoint_and_region_come_from_the_site(tmp_path):
    rendered = _render(tmp_path, **_COS_ON)
    for target in _LME_TARGETS:
        config = _config(rendered, target)
        assert config["cos_endpoint"] == _COS_ON["COS_ENDPOINT"], target
        assert config["cos_region"] == _SITE_KEYS["COS_REGION"], target


@pytest.mark.parametrize("value", ["true", "True", "yes", "1"])
def test_cos_stream_turns_the_knob_on(tmp_path, value):
    rendered = _render(tmp_path, **dict(_COS_ON, COS_STREAM=value))
    for target in _LME_TARGETS:
        lme = _config(rendered, target)["lme"]
        assert lme["cos_stream"] is True, target
        assert lme["cos_bucket"] == _SITE_KEYS["COS_BUCKET"], target
        assert lme["cos_root"] == _SITE_KEYS["COS_ROOT"], target
        assert lme["cos_cache_dir"] == _SITE_KEYS["COS_CACHE_DIR"], target


def test_cos_streaming_needs_hf_parquet(tmp_path):
    """COSParquetHandler streams parquet only; an arrow corpus would fail at the
    first shard fetch, with the GPUs held."""
    with pytest.raises(
        Exception, match="FILE_TYPE_must_be_hf_parquet_when_COS_STREAM_is_true"
    ):
        _render_text(tmp_path, **_COS_ON, FILE_TYPE="arrow", COL_NAME="tokens")


@pytest.mark.parametrize(
    "key", ["COS_BUCKET", "COS_ROOT", "COS_ENDPOINT", "COS_CACHE_DIR"]
)
def test_cos_streaming_needs_every_site_part(tmp_path, key):
    with pytest.raises(Exception, match=f"{key}_must_be_set_when_COS_STREAM_is_true"):
        _render_text(tmp_path, **dict(_COS_ON, **{key: ""}))


def _render_text_with_site(tmp_path, site, **params):
    """Render with ``site`` as the site layer instead of _SITE_KEYS, so a test can
    leave a key out of the site file altogether (not just empty)."""
    merged = get_params_from_file(str(_PARAMS))
    merged.update(get_params_from_file(str(_layer(tmp_path, "partial-site", site))))
    return apply_parameters(
        _BUILD.read_text(encoding="utf-8"),
        [f"{k}={v}" for k, v in params.items()],
        merged,
        str(tmp_path),
    )


def _site_without(*keys):
    return {k: v for k, v in _SITE_KEYS.items() if k not in keys}


@pytest.mark.parametrize(
    "key, error",
    [
        ("COS_ENDPOINT", "COS_ENDPOINT_must_be_set_when_COS_STREAM_is_true"),
        ("COS_REGION", "COS_REGION_must_be_set_in_the_site_when_COS_STREAM_is_true"),
    ],
)
def test_a_cos_key_missing_from_the_site_is_named(tmp_path, key, error):
    """A key the site file omits must fail with its own message, not with a bare
    UndefinedError."""
    site = dict(_SITE_KEYS, COS_ENDPOINT="https://s3.example.invalid")
    del site[key]
    with pytest.raises(Exception, match=error):
        _render_text_with_site(tmp_path, site, COS_STREAM="true")


def test_a_site_without_the_cos_endpoint_and_region_renders_with_cos_off(tmp_path):
    rendered = yaml.safe_load(
        _render_text_with_site(tmp_path, _site_without("COS_ENDPOINT", "COS_REGION"))
    )
    for target in _LME_TARGETS:
        config = _config(rendered, target)
        assert config["lme"]["cos_stream"] is False, target
        assert "cos_endpoint" not in config and "cos_region" not in config, target


@pytest.mark.parametrize("key", ["COS_ACCESS_KEY_SECRET", "COS_SECRET_KEY_SECRET"])
@pytest.mark.parametrize("value", ["", "  ", "null"])
def test_an_empty_cos_secret_name_is_refused(tmp_path, key, value):
    """gbserver reads an empty secret_name as the env_name (AWS_ACCESS_KEY_ID), a
    space secret that most likely does not exist."""
    with pytest.raises(
        Exception, match=f"{key}_must_name_a_space_secret_when_COS_STREAM_is_true"
    ):
        _render_text(tmp_path, **dict(_COS_ON, **{key: value}))


def test_empty_cos_secret_names_are_fine_with_cos_off(tmp_path):
    _render_text(tmp_path, COS_ACCESS_KEY_SECRET="", COS_SECRET_KEY_SECRET="")


@pytest.mark.parametrize("value", ["", "0", "-1", "two"])
def test_cos_keep_must_be_a_positive_integer(tmp_path, value):
    """An empty COS_KEEP would render a YAML null the step refuses only once the
    job is up."""
    with pytest.raises(Exception, match="COS_KEEP_must_be_a_positive_integer"):
        _render_text(tmp_path, **_COS_ON, COS_KEEP=value)


def test_a_null_cos_keep_fails_the_render(tmp_path):
    layer = _layer(tmp_path, "null-keep", {"COS_KEEP": None})
    with pytest.raises(Exception, match="COS_KEEP_must_be_a_positive_integer"):
        _render_text(tmp_path, layer, **_COS_ON)


def test_the_cos_checks_are_skipped_when_cos_is_off(tmp_path):
    """A site that never streams may leave every COS key empty."""
    _render_text(tmp_path, COS_BUCKET="", COS_ROOT="", COS_CACHE_DIR="", COS_KEEP="")


def test_render_config_validate_passes_with_cos_on(tmp_path):
    module = _render_config()
    params = _layered(tmp_path)
    lme = _config(_render(tmp_path, **_COS_ON), "train")["lme"]
    errors = module.validate(
        lme,
        num_nodes=int(params["NUM_NODES"]),
        gpus_per_node=int(params["GPUS_PER_NODE"]),
    )
    assert errors == []


def test_cos_streaming_from_a_file_layer_renders(tmp_path):
    layer = _layer(
        tmp_path,
        "cos",
        {
            "COS_STREAM": True,
            "COS_ENDPOINT": "https://s3.example.invalid",
            "COS_KEEP": 3,
        },
    )
    rendered = _render(tmp_path, layer)
    for target in _LME_TARGETS:
        assert _config(rendered, target)["lme"]["cos_stream"] is True, target
        assert _config(rendered, target)["lme"]["cos_keep"] == 3, target
        assert _secrets(rendered, target) == _COS_SECRETS, target


# ─── The corpus and the tokenizer are lineage inputs ─────────────────────────
# Declared on every target that reads them, so gbserver records what a checkpoint
# was trained on and which tokenizer an export carries. The steps read the
# RESOLVED binding path, never the URI, so any scheme the environment pulls works.

_CORPUS_PATH = "{{ bindings.corpus.binding.path }}"
_TOKENIZER_PATH = "{{ bindings.tokenizer.binding.path }}"


@pytest.mark.parametrize("target", ["data-check", "train"])
def test_corpus_and_tokenizer_are_inputs_of_the_lme_targets(tmp_path, target):
    inputs = _targets(_render(tmp_path))[target]["inputs"]
    assert inputs["corpus"] == {"uri": _SITE_KEYS["DATASET_URI"]}
    assert inputs["tokenizer"] == {"uri": _SITE_KEYS["TOKENIZER_URI"]}


@pytest.mark.parametrize("target", ["data-check", "train"])
def test_the_lme_targets_read_the_resolved_paths(tmp_path, target):
    lme = _config(_render(tmp_path), target)["lme"]
    assert lme["dataset_path"] == _CORPUS_PATH
    assert lme["tokenizer_name"] == _TOKENIZER_PATH


def test_train_keeps_its_data_check_ordering_binding(tmp_path):
    inputs = _targets(_render(tmp_path))["train"]["inputs"]
    assert inputs["data_check"] == {"binding": "data-check.data_check"}


def test_every_export_declares_and_reads_the_tokenizer(tmp_path):
    rendered = _render(tmp_path, _SMOKE, RUN_NAME="s1")
    exports = _exports(rendered)
    assert exports
    for name in exports:
        target = _targets(rendered)[name]
        assert target["inputs"]["tokenizer"] == {"uri": _SITE_KEYS["TOKENIZER_URI"]}
        assert "corpus" not in target["inputs"]
        assert _config(rendered, name)["tokenizer_path"] == _TOKENIZER_PATH


def test_no_step_config_carries_the_raw_corpus_or_tokenizer(tmp_path):
    """A raw path in a step config next to the input would let the lineage
    record one artifact while the job reads another."""
    rendered = _render(tmp_path, _SMOKE, RUN_NAME="s1")
    raw = {_SITE_KEYS["DATASET_URI"], _SITE_KEYS["TOKENIZER_URI"]}
    raw |= {uri.removeprefix("env://") for uri in raw}
    for name, target in _targets(rendered).items():
        dumped = yaml.safe_dump([s["config"] for s in target["steps"]])
        assert not [r for r in raw if r in dumped], name


def test_a_trailing_slash_is_stripped_from_both_uris(tmp_path):
    """Lineage deduplicates by URI: two spellings would register two artifacts."""
    rendered = _render(
        tmp_path,
        DATASET_URI="env:///shared/data/x/",
        TOKENIZER_URI="env:///shared/tok/",
    )
    inputs = _targets(rendered)["train"]["inputs"]
    assert inputs["corpus"] == {"uri": "env:///shared/data/x"}
    assert inputs["tokenizer"] == {"uri": "env:///shared/tok"}


@pytest.mark.parametrize(
    "key, new", [("DATASET_PATH", "DATASET_URI"), ("TOKENIZER_NAME", "TOKENIZER_URI")]
)
def test_a_retired_site_key_fails_the_render(tmp_path, key, new):
    layer = _layer(tmp_path, "old-site", {key: "/shared/whatever"})
    with pytest.raises(
        Exception, match=f"{key}_was_renamed_so_the_site_must_set_{new}"
    ):
        _render_text(tmp_path, layer)


@pytest.mark.parametrize("key", ["DATASET_URI", "TOKENIZER_URI"])
@pytest.mark.parametrize("value", ["/shared/data/bare-path", "env:///"])
def test_a_uri_without_a_scheme_fails_the_render(tmp_path, key, value):
    """A bare "env:///" strips to "env:", which names no path at all."""
    with pytest.raises(Exception, match=f"{key}_must_be_a_URI_such_as_env"):
        _render_text(tmp_path, **{key: value})


# ─── The rungs ────────────────────────────────────────────────────────────────


def test_train_has_no_rung_outputs_when_no_rungs(tmp_path):
    params = _layered(tmp_path)
    assert str(params["EXPORT_RUNGS"]).strip() == ""
    assert str(params["EVAL_RUNGS"]).strip() == ""
    targets = _targets(_render(tmp_path))
    assert set(targets["train"]["outputs"]) == {"checkpoint"}
    config = _config(_render(tmp_path), "train")
    assert config["emit_checkpoint_artifacts"] is False
    assert str(config["ckpt_rungs"]) == ""


def test_rung_outputs_are_the_union_of_export_and_eval_rungs(tmp_path):
    rendered = _render(tmp_path, EXPORT_RUNGS="20000,10000", EVAL_RUNGS="30000,10000")
    targets = _targets(rendered)
    assert set(targets["train"]["outputs"]) == {
        "checkpoint",
        "checkpoint_10000",
        "checkpoint_20000",
        "checkpoint_30000",
    }
    config = _config(rendered, "train")
    assert config["emit_checkpoint_artifacts"] is True
    # Ascending and de-duplicated: the watcher walks the list in order.
    assert str(config["ckpt_rungs"]) == "10000,20000,30000"
    for name, spec in targets["train"]["outputs"].items():
        assert spec["type"] == "model", name


def test_eval_rungs_alone_still_emit_checkpoints(tmp_path):
    config = _config(_render(tmp_path, EVAL_RUNGS="10000"), "train")
    assert config["emit_checkpoint_artifacts"] is True
    assert str(config["ckpt_rungs"]) == "10000"


# ─── Render-time validation (the $${ } trick tasks 15/16 build on) ────────────


@pytest.mark.parametrize(
    "params",
    [
        # A rung the trainer never writes is not a late error but a target that
        # never dispatches.
        {"EXPORT_RUNGS": "10001"},
        {"EVAL_RUNGS": "10000", "SAVE_INTERVAL": "3000"},
        # Past the end of the run.
        {"EXPORT_RUNGS": "130000"},
        {"EXPORT_RUNGS": "0"},
        # A full-eval rung that is not evaluated at all is a typo.
        {"EVAL_RUNGS": "10000", "FULL_EVAL_RUNGS": "20000"},
        {"FULL_EVAL_RUNGS": "10000"},
    ],
)
def test_a_bad_rung_fails_the_render(tmp_path, params):
    with pytest.raises(Exception):
        _render_text(tmp_path, **params)


def test_good_rungs_render(tmp_path):
    _render_text(
        tmp_path,
        EXPORT_RUNGS="10000,120000",
        EVAL_RUNGS="120000",
        FULL_EVAL_RUNGS="120000",
    )


# `every` expands to each multiple of SAVE_INTERVAL up to NUM_TRAINING_STEPS:
# exactly the rungs the grid check accepts.
_EVERY_RUN = dict(NUM_TRAINING_STEPS="30000", SAVE_INTERVAL="10000")
_EVERY_STEPS = (10000, 20000, 30000)


def test_every_evaluates_each_saved_checkpoint(tmp_path):
    targets = _targets(_render(tmp_path, EVAL_RUNGS="every", **_EVERY_RUN))
    for n in _EVERY_STEPS:
        assert f"eval-base-core-ck{n}" in targets
        assert f"export-{n}" in targets


def test_every_stops_at_the_last_grid_point(tmp_path):
    params = dict(_EVERY_RUN, NUM_TRAINING_STEPS="35000")
    targets = _targets(_render(tmp_path, EVAL_RUNGS="every", **params))
    exports = {t for t in targets if t.startswith("export-")}
    assert exports == {f"export-{n}" for n in _EVERY_STEPS}
    for n in _EVERY_STEPS:
        assert f"eval-base-core-ck{n}" in targets


def test_every_also_works_for_exports(tmp_path):
    targets = _targets(
        _render(tmp_path, EXPORT_RUNGS="every", EVAL_RUNGS="", **_EVERY_RUN)
    )
    exports = {t for t in targets if t.startswith("export-")}
    assert exports == {f"export-{n}" for n in _EVERY_STEPS}
    assert not [t for t in targets if t.startswith("eval-")]


@pytest.mark.parametrize("key", ["EVAL_RUNGS", "EXPORT_RUNGS"])
def test_every_must_stand_alone(tmp_path, key):
    with pytest.raises(Exception, match=f"{key}_every_must_stand_alone"):
        _render_text(tmp_path, **{key: "every,10000"}, **_EVERY_RUN)


@pytest.mark.parametrize("key", ["EVAL_RUNGS", "EXPORT_RUNGS"])
def test_every_must_expand_to_a_rung(tmp_path, key):
    """A save interval past the end of the run leaves `every` empty: a build with
    no export and no eval that would report SUCCESS having evaluated nothing."""
    params = dict(NUM_TRAINING_STEPS="5000", SAVE_INTERVAL="10000")
    with pytest.raises(
        Exception,
        match="every_must_expand_to_at_least_one_rung_SAVE_INTERVAL_is_past_NUM_TRAI",
    ):
        _render_text(tmp_path, **{key: "every"}, **params)


def test_full_rungs_must_be_inside_the_expansion(tmp_path):
    with pytest.raises(
        Exception, match="FULL_EVAL_RUNGS_must_be_a_subset_of_EVAL_RUNGS"
    ):
        _render_text(
            tmp_path, EVAL_RUNGS="every", FULL_EVAL_RUNGS="15000", **_EVERY_RUN
        )


# ─── The 88 lm-engine knobs ───────────────────────────────────────────────────


@pytest.mark.parametrize("target", ["data-check", "train"])
def test_lme_keys_are_exactly_default_knobs(tmp_path, target):
    """The knob table is the contract. This is the test that keeps it honest from
    either side: a knob added to render_config.DEFAULT_KNOBS and not to the recipe
    silently trains on the step's default, and a key the recipe invents is dropped."""
    knobs = _render_config().DEFAULT_KNOBS
    lme = _config(_render(tmp_path), target)["lme"]
    assert set(lme) == set(knobs), {
        "missing": sorted(set(knobs) - set(lme)),
        "extra": sorted(set(lme) - set(knobs)),
    }
    assert len(knobs) == 88


def test_knobs_reach_step(tmp_path):
    params = _layered(tmp_path)
    lme = _config(_render(tmp_path), "train")["lme"]
    assert lme["m_width"] == params["M_WIDTH"]
    assert lme["hidden_size"] == params["HIDDEN_SIZE"]
    assert lme["sequence_length"] == params["SEQ_LEN"]
    assert lme["gradient_accumulation_steps"] == params["GRAD_ACCUM"]
    assert lme["num_training_steps"] == params["NUM_TRAINING_STEPS"]
    assert lme["experiment"] == params["EXP"]
    assert lme["seed"] == params["SEED"]
    assert lme["dataset_path"] == _CORPUS_PATH
    assert lme["tokenizer_name"] == _TOKENIZER_PATH


def test_knob_defaults_are_the_350m_mup_values(tmp_path):
    """Every knob the site file does not own renders at its DEFAULT_KNOBS value, so
    the recipe's defaults are the 350M muP model and not a re-typed copy of it."""
    knobs = _render_config().DEFAULT_KNOBS
    lme = _config(_render(tmp_path), "train")["lme"]
    differ = {
        key: (_norm(knobs[key]), _norm(lme[key]))
        for key in knobs
        if key not in _SITE_KNOBS and _norm(knobs[key]) != _norm(lme[key])
    }
    assert not differ, differ


def test_render_config_validate_passes_on_the_defaults(tmp_path):
    """A bad default is caught here, not on a cluster an hour into a queue."""
    module = _render_config()
    params = _layered(tmp_path)
    lme = _config(_render(tmp_path), "train")["lme"]
    errors = module.validate(
        lme,
        num_nodes=int(params["NUM_NODES"]),
        gpus_per_node=int(params["GPUS_PER_NODE"]),
    )
    assert errors == []


# ─── The shipped layers (smoke, 165M SP) ──────────────────────────────────────

_SMOKE = _RECIPE / "smoke.yaml"
_MODEL_165M = _RECIPE / "models" / "165m-sp-768x17.yaml"


def _validate(tmp_path, *layers, target="train"):
    """What the step itself would check, before any allocation is requested."""
    module = _render_config()
    params = _layered(tmp_path, *layers)
    lme = _config(_render(tmp_path, *layers), target)["lme"]
    return module.validate(
        lme,
        num_nodes=int(params["NUM_NODES"]),
        gpus_per_node=int(params["GPUS_PER_NODE"]),
    )


def test_the_smoke_layer_renders_and_validates(tmp_path):
    """The layer exists to be run on a new cluster: a rung off the save grid or a
    shard count the dataloader cannot deal would fail the render, not the run."""
    rendered = _render(tmp_path, _SMOKE, RUN_NAME="s1")
    assert _validate(tmp_path, _SMOKE) == []
    assert set(_targets(rendered)) == {
        "data-check",
        "train",
        "export-2",
        "export-4",
    }


def test_the_smoke_layer_stops_at_export(tmp_path):
    """No eval target, and so no roll-up: no published lmeval image carries the
    generic lm-eval bridge yet, and a 4-step base model scored in chat mode would
    be plumbing dressed as a number."""
    rendered = _render(tmp_path, _SMOKE, RUN_NAME="s1")
    assert _evals(rendered) == {}
    assert "eval-combined" not in _targets(rendered)


def test_the_smoke_layer_keeps_both_rungs_on_the_grid(tmp_path):
    """Rung 4 is the last step of the run: the final checkpoint is a rung like any
    other, and the watcher has to emit it before the job exits."""
    rendered = _render(tmp_path, _SMOKE, RUN_NAME="s1")
    lme = _config(rendered, "train")["lme"]
    assert lme["num_training_steps"] == 4
    assert lme["save_interval"] == 2
    assert set(_targets(rendered)["train"]["outputs"]) >= {
        "checkpoint_2",
        "checkpoint_4",
    }


def test_the_165m_layer_renders_and_validates(tmp_path):
    rendered = _render(tmp_path, _MODEL_165M, RUN_NAME="m1", EXPORT_RUNGS="10000")
    assert _validate(tmp_path, _MODEL_165M) == []
    lme = _config(rendered, "train")["lme"]
    assert (lme["hidden_size"], lme["num_layers"]) == (768, 17)
    assert (lme["num_heads"], lme["num_kv_heads"]) == (12, 4)


def test_the_165m_layer_is_standard_parametrization(tmp_path):
    """The muP knobs and the param groups are two halves of one decision; the
    renderer refuses either half alone, so this layer must carry both."""
    rendered = _render(tmp_path, _MODEL_165M, RUN_NAME="m1")
    lme = _config(rendered, "train")["lme"]
    assert lme["param_groups"].endswith("normal.yml")
    for key in ("m_width", "m_emb", "m_residual", "attention_multiplier"):
        assert _norm(lme[key]) == "", key


def test_the_165m_layer_exports_as_llama(tmp_path):
    """EXPORT_MODEL_TYPE auto resolves on the knobs the run trains with: no muP
    multiplier and no MoE is a llama, and the export step refuses a muP model under
    that architecture rather than writing a plausible 1."""
    rendered = _render(tmp_path, _MODEL_165M, RUN_NAME="m1", EXPORT_RUNGS="10000")
    assert _config(rendered, "export-10000")["model_type"] == "llama"


def test_the_two_layers_compose(tmp_path):
    """The documented combination: the 165M architecture on the smoke schedule.
    smoke.yaml comes last, so its schedule wins over anything the model layer says.
    """
    rendered = _render(tmp_path, _MODEL_165M, _SMOKE, RUN_NAME="s1")
    assert _validate(tmp_path, _MODEL_165M, _SMOKE) == []
    lme = _config(rendered, "train")["lme"]
    assert (lme["hidden_size"], lme["num_training_steps"]) == (768, 4)
    assert _config(rendered, "export-4")["model_type"] == "llama"


def test_the_smoke_layer_names_no_run(tmp_path):
    """Two builds sharing one RUN_NAME collide on every artifact URI: the second
    target reports SUCCESS with an empty output list and its consumers never
    dispatch. The layer must therefore not pin RUN_NAME."""
    assert "RUN_NAME" not in yaml.safe_load(_SMOKE.read_text(encoding="utf-8"))


# ─── Step schemas ─────────────────────────────────────────────────────────────


def test_every_expected_step_exists():
    for uri, schema in _STEP_SCHEMAS.items():
        assert schema.is_file(), uri


def test_every_step_uri_is_expected(tmp_path):
    raw = _BUILD.read_text(encoding="utf-8")
    uris = set(re.findall(r"step_uri:\s*\"?([^\s\"]+)", raw))
    # The eval targets' step is templated on the entry's family.
    templated = "space://steps/eval/$${fam}"
    assert templated in uris
    uris.discard(templated)
    uris |= {u for u in _STEP_SCHEMAS if u.startswith("space://steps/eval/")}
    # Equality: every step this recipe runs has its schema listed above, and a step
    # listed above with no target left using it is dead weight.
    assert uris == set(_STEP_SCHEMAS), sorted(uris ^ set(_STEP_SCHEMAS))
    for target in _targets(_render(tmp_path)):
        assert _step(_render(tmp_path), target)["step_uri"] in _STEP_SCHEMAS


_EVAL_FAMILY_NAMES = sorted(
    u.rsplit("/", 1)[1] for u in _STEP_SCHEMAS if u.startswith("space://steps/eval/")
)


def _every_family_layer(tmp_path):
    """One catalog entry per eval family, with every optional knob set, split
    wherever the family has a CPU image: each family's eval (and gen) targets then
    render every key the evals block can emit, against that family's schema."""
    entries = []
    images = {}
    for fam in _EVAL_FAMILY_NAMES:
        split = (_STEPS / "eval" / fam / "Dockerfile.cpu").exists()
        images[fam] = {"gpu": f"reg/{fam}-gpu:1"}
        if split:
            images[fam]["cpu"] = f"reg/{fam}-cpu:1"
        entries.append(
            {
                "name": f"x-{fam}",
                "family": fam,
                "benchmark": "lm-eval" if fam == "lmeval" else "b",
                "options": "tasks=hellaswag mode=base",
                "split": split,
                "dataset": "/d",
                "dataset_revision": "r",
                "workers": 4,
                "tool_call_parser": "hermes",
                "sandbox": True,
                "secrets": ["HF_TOKEN"],
            }
        )
    return _layer(
        tmp_path,
        "every-family",
        {
            "EVAL_CATALOG": entries,
            "SCREEN_EVALS": ",".join(e["name"] for e in entries),
            "EVAL_IMAGES": images,
        },
    )


def test_the_every_family_layer_renders_each_familys_targets(tmp_path):
    rendered = _render(tmp_path, _every_family_layer(tmp_path), EVAL_RUNGS="120000")
    uris = {
        _step(rendered, t)["step_uri"]
        for t in _targets(rendered)
        if t.startswith(("eval-x-", "gen-x-"))
    }
    assert uris == {f"space://steps/eval/{f}" for f in _EVAL_FAMILY_NAMES}
    gens = {t for t in _targets(rendered) if t.startswith("gen-")}
    assert gens, "no family split: the score-phase keys go unchecked"


def test_every_recipe_config_key_is_in_step_schema(tmp_path):
    every_family = _every_family_layer(tmp_path)
    for layers, params in (
        ((), {}),
        ((), {"EXPORT_RUNGS": "10000", "EVAL_RUNGS": "120000"}),
        (
            (),
            {
                "EXPORT_RUNGS": "10000",
                "EVAL_RUNGS": "120000",
                "HF_PUSH_ORG": "example-org",
            },
        ),
        ((), dict(_COS_ON, **_EVERY_TARGET)),
        ((every_family,), {"EVAL_RUNGS": "120000"}),
    ):
        rendered = _render(tmp_path, *layers, **params)
        for target in _targets(rendered):
            step = _step(rendered, target)
            schema = _schema(step["step_uri"])
            for key, value in step["config"].items():
                if key in _GENERIC_CONFIG:
                    continue
                assert key in schema, (target, key)
                if (
                    key not in _FREE_FORM_CONFIG
                    and isinstance(value, dict)
                    and isinstance(schema[key], dict)
                ):
                    extra = set(value) - set(schema[key])
                    assert not extra, (target, key, sorted(extra))


# ─── parameters.yaml and build.yaml agree ─────────────────────────────────────


def _template_names():
    source = _BUILD.read_text(encoding="utf-8")
    env = jinja2.Environment(
        variable_start_string="$${",
        variable_end_string="}",
        block_start_string="<%",
        block_end_string="%>",
    )
    return meta.find_undeclared_variables(env.parse(source))


def test_every_template_name_resolves(tmp_path):
    """No accidentally undefined name: apply_parameters renders with StrictUndefined,
    so one would fail the build at submission -- but only on the branch that uses it.

    The exception is deliberate: a render-time check reports itself by referencing a
    name that cannot exist, which is how the renderer fails with a message. Those are
    spelled `..._must_...` and are the only undefined names allowed."""
    known = set(_layered(tmp_path)) | {"run_metadata", "binding", "unique_hash"}
    undefined = _template_names() - known - _RETIRED_SITE_KEYS
    assert all("_must_" in name for name in undefined), sorted(undefined)
    # ... and every one of them is reachable, i.e. the trick works at all.
    assert undefined


def test_every_parameter_is_referenced_by_build_yaml():
    """An unused parameter is a lie to the user."""
    raw = _BUILD.read_text(encoding="utf-8")
    unused = [
        key
        for key in _yaml(_PARAMS)
        if not re.search(rf"(?<![A-Z_]){re.escape(key)}(?![A-Z_])", raw)
    ]
    assert not unused, unused


def test_run_dir_keeps_builds_apart():
    """A cross-build URI collision drops artifacts silently: the producing target
    still reports SUCCESS and nothing downstream dispatches."""
    (run_dir,) = re.findall(
        r"set RUN_DIR = (.+)$", _BUILD.read_text(encoding="utf-8"), re.M
    )
    assert "WORKDIR_ROOT" in run_dir
    assert "EXP" in run_dir
    assert "RUN_NAME" in run_dir


def test_every_target_uses_the_environment_uri_parameter():
    uris = re.findall(
        r"^\s*environment_uri:\s*(.+?)\s*$", _BUILD.read_text(encoding="utf-8"), re.M
    )
    assert uris
    assert set(uris) == {'"$${ENVIRONMENT_URI}"'}


# ─── No site value in the recipe ──────────────────────────────────────────────


def test_parameters_yaml_defines_no_site_key():
    """A key in both layers hides the site's value behind the recipe's default.
    Task 19's site.example.yaml inherits this check."""
    assert not set(_yaml(_PARAMS)) & set(_SITE_KEYS)


def test_parameters_yaml_leaks_no_site_value():
    """Absolute paths, URIs, registries, hostnames and accelerator models all name a
    site. parameters.yaml is the experiment; the site file is the site."""
    bad = re.compile(
        r"(^|[\s\"'])/[a-z]" r"|://" r"|\b[AH]100\b|\bH200\b|\.org\b|\.com\b",
        re.I,
    )
    for key, value in _yaml(_PARAMS).items():
        assert not bad.search(str(value)), (key, value)
        assert not LEAK.search(str(value)), (key, value)


# ─── The export fan-out ───────────────────────────────────────────────────────

# Standard parametrization: the four muP knobs null together, and param_groups with
# them (render_config.validate refuses either half alone).
_SP = {
    "M_WIDTH": "",
    "M_EMB": "",
    "M_RESIDUAL": "",
    "ATTENTION_MULTIPLIER": "",
    "PARAM_GROUPS": "configs/param-groups/normal.yml",
}

# A mixture of experts, keyed off MLP_TYPE -- the only knob render_config._mlp_block
# consults to build a MoE block.
_MOE = {
    "MLP_TYPE": "MoE",
    "MOE_NUM_EXPERTS": "32",
    "MOE_NUM_EXPERTS_PER_TOK": "4",
    "MOE_SHARED_INTERMEDIATE_SIZE": "512",
}

_MUP_EXPECTED = {"m_emb", "m_residual", "m_width", "attention_multiplier"}

_PLAIN_EXPECTED = {
    "model_type",
    "rope_theta",
    "vocab_size",
    "tie_word_embeddings",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "sequence_length",
}


def _exports(rendered):
    return {
        name: target
        for name, target in _targets(rendered).items()
        if name.startswith("export-")
    }


def test_no_export_target_without_rungs(tmp_path):
    """The train-only slice has no export at all, not an export of nothing."""
    assert _exports(_render(tmp_path)) == {}


def test_one_export_target_per_rung_and_no_more(tmp_path):
    rendered = _render(tmp_path, EXPORT_RUNGS="20000,10000", EVAL_RUNGS="30000,10000")
    assert set(_exports(rendered)) == {
        "export-10000",
        "export-20000",
        "export-30000",
    }


def test_each_export_exports_its_own_rung(tmp_path):
    """The pairing, not just the count: an off-by-one here exports the wrong
    checkpoint and every number downstream is attributed to the wrong step."""
    rendered = _render(tmp_path, EXPORT_RUNGS="10000,20000,120000")
    exports = _exports(rendered)
    assert len(exports) == 3
    for name, target in exports.items():
        rung = name.split("-", 1)[1]
        # The tokenizer is a uri input; the rung is the one and only binding.
        inputs = target["inputs"].values()
        bindings = [spec["binding"] for spec in inputs if "binding" in spec]
        assert bindings == [f"train.checkpoint_{rung}"], name
        config = _config(rendered, name)
        assert str(config["iteration"]) == rung, name
        # train_dir is the run's ONE training directory; the rung is `iteration`.
        assert config["train_dir"] == _config(rendered, "train")["train_dir"], name
        assert config["output_dir"].endswith(f"/export/ckpt_{rung}/hf"), name
        hf_model = target["outputs"]["hf_model"]
        assert hf_model["type"] == "model", name
        assert hf_model["uri"] == f"env://{config['output_dir']}", name


def test_export_output_uris_are_unique(tmp_path):
    """A URI two targets share is registered once: the second target still reports
    SUCCESS with an empty output list and its consumers wait forever."""
    rendered = _render(tmp_path, EXPORT_RUNGS="10000,20000", EVAL_RUNGS="30000")
    uris = [t["outputs"]["hf_model"]["uri"] for t in _exports(rendered).values()]
    dirs = [_config(rendered, name)["output_dir"] for name in _exports(rendered)]
    assert len(set(uris)) == len(uris) == 3, uris
    assert len(set(dirs)) == len(dirs) == 3, dirs
    assert _targets(rendered)["train"]["outputs"]["checkpoint"]["uri"] not in uris


def test_export_runs_the_export_step_on_one_cpu_pod(tmp_path):
    rendered = _render(tmp_path, EXPORT_RUNGS="10000")
    step = _step(rendered, "export-10000")
    assert step["step_uri"] == "space://steps/train/lm-engine/export"
    config = step["config"]
    assert config["image"] == _SITE_KEYS["LME_IMAGE"]
    assert config["tokenizer_path"] == _TOKENIZER_PATH
    assert config["compute_config"]["num_nodes"] == 1
    assert "num_gpus_per_node" not in config["compute_config"]
    assert "accelerators" not in config["launcher_config"]["resources"]


def test_export_keeps_the_steps_parity_tolerance(tmp_path):
    """The measured max |dlogits| is ~7e-07; the step's default 0.05 is deliberate
    headroom, and a tighter invented value fails faithful exports."""
    config = _config(_render(tmp_path, EXPORT_RUNGS="10000"), "export-10000")
    schema = _schema("space://steps/train/lm-engine/export")
    assert float(config["parity_tolerance"]) == float(schema["parity_tolerance"])


# ─── `expected`: what the exported config.json must still say ─────────────────


def test_expected_keys_are_exactly_intended_for_mup(tmp_path):
    """`expected` is checked key by key and ONLY for the keys it carries, so an
    empty or thinned block silently disables the config check that caught a
    dropped rope_theta."""
    config = _config(_render(tmp_path, EXPORT_RUNGS="10000"), "export-10000")
    assert set(config["expected"]) == _PLAIN_EXPECTED | _MUP_EXPECTED


def test_expected_omits_the_mup_fields_for_llama(tmp_path):
    """_export_llama_config writes no multiplier at all (it asserts they are None),
    so pinning them would fail every standard-parametrization export."""
    config = _config(_render(tmp_path, EXPORT_RUNGS="10000", **_SP), "export-10000")
    assert set(config["expected"]) == _PLAIN_EXPECTED


def test_expected_carries_the_mup_fields_for_granitemoehybrid(tmp_path):
    config = _config(_render(tmp_path, EXPORT_RUNGS="10000", **_MOE), "export-10000")
    assert set(config["expected"]) == _PLAIN_EXPECTED | _MUP_EXPECTED


@pytest.mark.parametrize(
    "params", [dict(_MOE, **_SP), {"EXPORT_MODEL_TYPE": "granite"}]
)
def test_expected_pins_no_multiplier_for_a_standard_parametrization_run(
    tmp_path, params
):
    """A Granite config of an SP run says `1` BECAUSE nothing was trained -- the
    exporters substitute 1 for a null multiplier -- so pinning the null would fail
    a faithful export. What is pinned is what training set, never a placeholder."""
    config = _config(
        _render(tmp_path, EXPORT_RUNGS="10000", **dict(_SP, **params)), "export-10000"
    )
    assert set(config["expected"]) == _PLAIN_EXPECTED
    assert not set(config["expected"]) & _MUP_EXPECTED


def test_expected_values_are_the_knobs_that_were_trained(tmp_path):
    """Keyed by the pretrain step's knob names, which is what export_checks reads:
    `sequence_length` is the one rename, onto the config's
    max_position_embeddings."""
    rendered = _render(tmp_path, EXPORT_RUNGS="10000")
    lme = _config(rendered, "train")["lme"]
    expected = _config(rendered, "export-10000")["expected"]
    for knob in sorted(set(expected) - {"model_type"}):
        assert expected[knob] == lme[knob], knob
    assert expected["sequence_length"] == _layered(tmp_path)["SEQ_LEN"]
    assert expected["rope_theta"] == _layered(tmp_path)["ROPE_THETA"]
    assert expected["tie_word_embeddings"] is True


def test_expected_is_keyed_the_way_export_checks_reads_it(tmp_path):
    """The authority is the step's own module, not this recipe: `expected` is keyed
    by TRAINING knob names and export_checks owns the rename, so a recipe that keyed
    it by the Hugging Face field name would pin nothing at all."""
    source = (
        _STEPS / "train/lm-engine/export/skypilot/src/export_checks.py"
    ).read_text(encoding="utf-8")
    assert '"sequence_length": "max_position_embeddings"' in source
    expected = _config(_render(tmp_path, EXPORT_RUNGS="10000"), "export-10000")[
        "expected"
    ]
    assert "max_position_embeddings" not in expected
    knobs = set(_render_config().DEFAULT_KNOBS)
    assert set(expected) - {"model_type"} <= knobs, sorted(set(expected) - knobs)


# ─── EXPORT_MODEL_TYPE ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "params,model_type",
    [
        # Dense muP: a Granite config, the only dense one carrying the multipliers.
        ({}, "granite"),
        # Standard parametrization: llama, because a Granite config with
        # attention_multiplier null is refused upstream.
        (_SP, "llama"),
        # MoE, and the hybrid, both of which are granitemoehybrid.
        (_MOE, "granitemoehybrid"),
        ({"MAMBA_HYBRID": "true"}, "granitemoehybrid"),
        (dict(_MOE, **_SP), "granitemoehybrid"),
        # An explicit value wins over the resolution.
        ({"EXPORT_MODEL_TYPE": "llama"}, "llama"),
        ({"EXPORT_MODEL_TYPE": "granitemoehybrid"}, "granitemoehybrid"),
    ],
)
def test_export_model_type_auto_resolves_from_the_knobs(tmp_path, params, model_type):
    rendered = _render(tmp_path, EXPORT_RUNGS="10000", **params)
    config = _config(rendered, "export-10000")
    assert config["model_type"] == model_type
    # ... and it is pinned in `expected`, which is what catches a muP model that
    # came out as `llama` and so skipped every multiplier check.
    assert config["expected"]["model_type"] == model_type


def test_an_unknown_export_model_type_fails_the_render(tmp_path):
    with pytest.raises(
        Exception,
        match="EXPORT_MODEL_TYPE_must_be_auto_granite_granitemoehybrid_or_llama",
    ):
        _render_text(tmp_path, EXPORT_RUNGS="10000", EXPORT_MODEL_TYPE="gpt_bigcode")


def test_an_unknown_export_model_type_fails_even_train_only(tmp_path):
    """The check is in the prelude, so a typo is caught before a rung is added."""
    with pytest.raises(
        Exception,
        match="EXPORT_MODEL_TYPE_must_be_auto_granite_granitemoehybrid_or_llama",
    ):
        _render_text(tmp_path, EXPORT_MODEL_TYPE="granite4")


def test_sliding_window_with_rungs_fails_the_render(tmp_path):
    """There is no faithful Hugging Face target for per-layer sliding window, so a
    run that wants exports may not use it."""
    with pytest.raises(
        Exception,
        match="SLIDING_WINDOW_must_not_be_set_when_a_run_has_export_or_eval_rungs",
    ):
        _render_text(tmp_path, EXPORT_RUNGS="10000", SLIDING_WINDOW="4096")


def test_sliding_window_with_eval_rungs_fails_the_render(tmp_path):
    with pytest.raises(
        Exception,
        match="SLIDING_WINDOW_must_not_be_set_when_a_run_has_export_or_eval_rungs",
    ):
        _render_text(tmp_path, EVAL_RUNGS="10000", SLIDING_WINDOW="4096")


def test_sliding_window_is_fine_for_a_train_only_run(tmp_path):
    rendered = _render(tmp_path, SLIDING_WINDOW="4096")
    assert _exports(rendered) == {}
    assert _config(rendered, "train")["lme"]["sliding_window"] == "4096"


# ─── The eval fan-out (the lmeval bridge) ─────────────────────────────────────

_LMEVAL = "space://steps/eval/lmeval"


def _evals(rendered):
    """The per-rung eval targets only: eval-combined is the roll-up OVER them, and
    counting it as one would make every target-set assertion below read as if a
    catalog entry had appeared."""
    return {
        name: target
        for name, target in _targets(rendered).items()
        if name.startswith("eval-") and name != "eval-combined"
    }


def _catalog():
    """The recipe's own default catalog: the tests assert against what a user gets,
    not against a copy of it."""
    return {e["name"]: e for e in _yaml(_PARAMS)["EVAL_CATALOG"]}


def _screen():
    return str(_yaml(_PARAMS)["SCREEN_EVALS"]).replace(" ", "").split(",")


def test_no_eval_target_without_eval_rungs(tmp_path):
    """Train + export is a mode, not a half-configured eval ladder: EXPORT_RUNGS
    alone exports every rung and scores none of them."""
    rendered = _render(tmp_path, EXPORT_RUNGS="10000,20000")
    assert _evals(rendered) == {}
    assert set(_exports(rendered)) == {"export-10000", "export-20000"}


def test_screen_evals_run_every_rung_and_the_catalog_only_the_full_ones(tmp_path):
    """The exact target set of a three-rung ladder with one full rung. A non-screen
    entry on a non-full rung would quietly multiply the GPU cost of a ladder by the
    size of the catalog."""
    rendered = _render(
        tmp_path, EVAL_RUNGS="10000,20000,30000", FULL_EVAL_RUNGS="30000"
    )
    assert set(_targets(rendered)) == {
        "data-check",
        "train",
        # EXPORT_RUNGS is empty: the exports exist because an eval rung needs one.
        "export-10000",
        "export-20000",
        "export-30000",
        # The screening subset, on every evaluated rung.
        "eval-base-core-ck10000",
        "eval-base-core-ck20000",
        "eval-base-core-ck30000",
        # The rest of the catalog, on the full rung ONLY.
        "eval-mmlu-ck30000",
        "eval-mmlu-prox-lite-ck30000",
        # One roll-up over all of them.
        "eval-combined",
    }


def test_the_full_rung_runs_the_whole_catalog(tmp_path):
    rendered = _render(tmp_path, EVAL_RUNGS="10000", FULL_EVAL_RUNGS="10000")
    assert set(_evals(rendered)) == {f"eval-{name}-ck10000" for name in _catalog()}


def test_a_screen_only_rung_runs_only_the_screen_entries(tmp_path):
    rendered = _render(tmp_path, EVAL_RUNGS="10000")
    assert set(_evals(rendered)) == {f"eval-{name}-ck10000" for name in _screen()}
    assert len(_screen()) < len(_catalog())


def test_each_eval_scores_its_own_rung(tmp_path):
    """The pairing, not the count: an off-by-one scores the wrong checkpoint and
    every number is attributed to the wrong step of the ladder."""
    rendered = _render(tmp_path, EVAL_RUNGS="10000,20000", FULL_EVAL_RUNGS="20000")
    evals = _evals(rendered)
    assert len(evals) == 1 + len(_catalog())
    for name, target in evals.items():
        rung = name.rsplit("-ck", 1)[1]
        bindings = [spec["binding"] for spec in target["inputs"].values()]
        assert bindings == [f"export-{rung}.hf_model"], name
        config = _config(rendered, name)
        assert f"/ckpt_{rung}/" in config["output_dir"], name
        assert config["served_model_name"].endswith(f"-ckpt_{rung}"), name


def test_model_path_is_the_export_binding(tmp_path):
    """The exported Hugging Face directory, resolved by gbserver from the binding --
    not a path this recipe spells a second time, and not the sharded checkpoint."""
    rendered = _render(tmp_path, EVAL_RUNGS="10000")
    target = _targets(rendered)["eval-base-core-ck10000"]
    (key,) = [
        k
        for k, spec in target["inputs"].items()
        if spec.get("binding") == "export-10000.hf_model"
    ]
    config = _config(rendered, "eval-base-core-ck10000")
    assert config["model_path"] == "{{ bindings.%s.binding.path }}" % key
    hf_model = _targets(rendered)["export-10000"]["outputs"]["hf_model"]
    assert hf_model["uri"].endswith("/export/ckpt_10000/hf")


def test_eval_output_dirs_are_unique_and_run_scoped(tmp_path):
    """The step's own default composes one path per benchmark, which every bridge
    run of every rung would share. A URI two targets claim is registered once: the
    second still reports SUCCESS with an empty output list and its consumers wait
    forever, so the directory must be unique per (run, rung, catalog entry)."""
    rendered = _render(
        tmp_path, RUN_NAME="r1", EVAL_RUNGS="10000,20000,30000", FULL_EVAL_RUNGS="30000"
    )
    dirs = [_config(rendered, name)["output_dir"] for name in _evals(rendered)]
    assert len(dirs) == 5
    assert len(set(dirs)) == len(dirs), dirs
    # RUN_NAME-scoped, so a re-run of the same experiment writes elsewhere.
    for path in dirs:
        assert "/r1/" in path, path
    other = _render(
        tmp_path, RUN_NAME="r2", EVAL_RUNGS="10000,20000,30000", FULL_EVAL_RUNGS="30000"
    )
    assert not set(dirs) & {
        _config(other, name)["output_dir"] for name in _evals(other)
    }
    # ... and unique against every other output_dir in the build, exports included.
    every = [
        _config(rendered, name)["output_dir"]
        for name in _targets(rendered)
        if "output_dir" in _config(rendered, name)
    ]
    assert len(set(every)) == len(every), every


def test_eval_output_dir_is_under_the_site_eval_root(tmp_path):
    config = _config(_render(tmp_path, EVAL_RUNGS="10000"), "eval-base-core-ck10000")
    params = _layered(tmp_path)
    assert config["output_dir"] == (
        f"{_SITE_KEYS['EVAL_ROOT']}/{params['EXP']}/{params['RUN_NAME']}"
        f"/ckpt_10000/base-core"
    )
    # output_root/run_name would have the step compose it instead; both set is a
    # contradiction waiting to be resolved in the wrong direction.
    assert "output_root" not in config
    assert "run_name" not in config


def test_each_eval_target_carries_its_catalog_entry(tmp_path):
    """`benchmark` and `options` are what the entry says, verbatim: the catalog is
    the recipe's only statement about what is scored."""
    catalog = _catalog()
    rendered = _render(tmp_path, EVAL_RUNGS="10000", FULL_EVAL_RUNGS="10000")
    for name in _evals(rendered):
        entry = catalog[name[len("eval-") : -len("-ck10000")]]
        step = _step(rendered, name)
        assert step["step_uri"] == _LMEVAL
        config = step["config"]
        assert config["benchmark"] == entry["benchmark"]
        assert str(config["options"]) == str(entry.get("options") or "")
        assert config["output_dir"].endswith(f"/ckpt_10000/{entry['name']}")


def test_eval_serves_one_gpu_with_the_runs_own_context_length(tmp_path):
    """max_model_len below SEQ_LEN truncates the prompts of a model that was trained
    to read them; the served name is what results.json records the model as."""
    params = _layered(tmp_path)
    config = _config(_render(tmp_path, EVAL_RUNGS="10000"), "eval-base-core-ck10000")
    assert config["served_model_name"] == f"{params['EXP']}-ckpt_10000"
    assert int(config["max_model_len"]) == int(params["SEQ_LEN"])
    assert config["image"] == _SITE_KEYS["EVAL_IMAGES"]["lmeval"]["gpu"]
    assert config["hf_home"] == _SITE_KEYS["HF_CACHE_PATH"]
    assert str(config["limit"]) == str(params["EVAL_LIMIT"])
    assert config["phase"] == "all"
    assert int(config["tensor_parallel_size"]) == 1
    assert config["compute_config"] == {"num_nodes": 1, "num_gpus_per_node": 1}
    resources = config["launcher_config"]["resources"]
    assert resources["accelerators"] == f"{_SITE_KEYS['EVAL_ACCELERATORS']}:1"
    assert int(resources["memory"]) == int(params["EVAL_MEMORY"])


def test_lmeval_image_is_retired():
    """EVAL_IMAGES pins one image per eval family; the single-family LMEVAL_IMAGE
    is dropped, not kept as an alias, so no recipe or example site names it."""
    for path in (
        _BUILD,
        _PRETRAIN / "pretrain-eval" / "build.yaml",
        _PRETRAIN / "site.example.yaml",
    ):
        assert "LMEVAL_IMAGE" not in path.read_text(encoding="utf-8"), path


def test_each_eval_declares_the_results_output(tmp_path):
    rendered = _render(tmp_path, EVAL_RUNGS="10000", FULL_EVAL_RUNGS="10000")
    optional = _yaml(_STEP_SCHEMAS[_LMEVAL])["outputs"]["optional"]
    for name, target in _evals(rendered).items():
        assert set(target["outputs"]) == {"granite_results"}, name
        assert target["outputs"]["granite_results"]["type"] == "dataset", name
        assert "granite_results" in optional, name


def test_the_eval_block_is_self_contained_between_its_markers(tmp_path):
    """Task 20 shares this block verbatim with recipes/pretrain/pretrain-eval, whose
    inputs are an export directory and the rungs rather than a train target: the
    block must therefore name no train target and compose its paths from EVAL_ROOT,
    never from RUN_DIR."""
    raw = _BUILD.read_text(encoding="utf-8")
    block = raw.split("─── evals (shared with pretrain-eval) ───", 1)[1].split(
        "─── end evals ───", 1
    )[0]
    assert "space://steps/eval/$${fam}" in block
    assert "train." not in block
    assert "RUN_DIR" not in block
    assert "EVAL_ROOT" in block


# ─── The roll-up (eval-combined) ──────────────────────────────────────────────


def _combined(rendered):
    return _targets(rendered)["eval-combined"]


def test_no_roll_up_without_evals(tmp_path):
    """A roll-up with no inputs would dispatch at once and write an empty table."""
    rendered = _render(tmp_path, EXPORT_RUNGS="10000")
    assert "eval-combined" not in _targets(rendered)


def test_the_roll_up_waits_for_every_eval(tmp_path):
    """Equality, not containment: a missing binding makes the roll-up race the eval
    it did not wait for and silently leave that rung's column empty."""
    rendered = _render(tmp_path, EVAL_RUNGS="10000,20000", FULL_EVAL_RUNGS="20000")
    bound = {spec["binding"] for spec in _combined(rendered)["inputs"].values()}
    assert bound == {f"{name}.granite_results" for name in _evals(rendered)}


def test_the_roll_up_writes_under_the_runs_own_eval_root(tmp_path):
    """The tables land beside the results they summarise, and the URI carries
    RUN_NAME (EVAL_DIR does), so two runs cannot claim one URI -- a claimed URI is
    registered once and the second target reports SUCCESS with nothing on disk."""
    rendered = _render(tmp_path, EVAL_RUNGS="10000", RUN_NAME="r1")
    out = _combined(rendered)["outputs"]["report"]
    assert out["type"] == "dataset"
    assert out["uri"].startswith("env://")
    assert out["uri"].endswith("/r1/report")
    eval_dir = _config(rendered, "eval-base-core-ck10000")["output_dir"]
    assert out["uri"] == f"env://{eval_dir.rsplit('/ckpt_', 1)[0]}/report"


def test_the_roll_up_runs_the_command_step_on_a_pinned_cpu_image(tmp_path):
    rendered = _render(tmp_path, EVAL_RUNGS="10000")
    step = _step(rendered, "eval-combined")
    assert step["step_uri"] == "space://steps/command"
    config = step["config"]
    # A digest, not a tag: the roll-up is the recipe's only unpinned-by-default
    # image risk, and a floating python:3.12-slim changes the interpreter under a
    # script shipped inline.
    assert "@sha256:" in config["command_config"]["image"]
    assert config["compute_config"] == {
        "num_nodes": 1,
        "num_cpus_per_node": _yaml(_PARAMS)["REPORT_CPUS"],
    }
    assert "accelerators" not in config["launcher_config"]["resources"]


def test_the_inlined_report_script_is_the_file(tmp_path):
    """recipes/pretrain/report.py is the single source: the heredoc body must be it
    verbatim, or the build runs a stale copy of a script that is unit-tested here."""
    rendered = _render(tmp_path, EVAL_RUNGS="10000")
    command = _config(rendered, "eval-combined")["command_config"]["command"]
    body = command.split("<<'GB_REPORT_PY'\n", 1)[1].split("\nGB_REPORT_PY\n", 1)[0]
    assert body + "\n" == (_PRETRAIN / "report.py").read_text(encoding="utf-8")


def test_the_roll_up_names_the_benchmark_each_entry_runs(tmp_path):
    """An entry name need not be a benchmark id (base-core runs lm-eval), so the
    roll-up is told each entry's benchmark, once per entry that ran, and checks
    a results.json against that rather than flagging every bridge entry."""
    rendered = _render(tmp_path, EVAL_RUNGS="10000,20000", FULL_EVAL_RUNGS="20000")
    command = _config(rendered, "eval-combined")["command_config"]["command"]
    (line,) = [
        ln for ln in command.splitlines() if ln.startswith("python -I report.py")
    ]
    expected = 'python -I report.py "$ROOT" --out "$OUT"' + "".join(
        f" --benchmark '{name}={entry['benchmark']}'"
        for name, entry in _catalog().items()
    )
    assert line == expected


def test_base_core_is_scored_on_accuracy_alone(tmp_path):
    """The bridge's headline is a macro mean of each task's primary metric, and
    lambada_openai's primary metric is perplexity: mixed in, the headline means
    nothing. metric=acc scores every base-core task, lambada_openai included, on
    accuracy."""
    options = _catalog()["base-core"]["options"].split()
    assert "metric=acc" in options
    rendered = _render(tmp_path, EVAL_RUNGS="10000")
    benchmark = _config(rendered, "eval-base-core-ck10000")
    assert "metric=acc" in yaml.safe_dump(benchmark)


def test_the_roll_up_is_inside_the_shared_eval_block(tmp_path):
    """Task 20's pretrain-eval reuses the block between the markers; the roll-up
    belongs to it, so an existing-exports run gets the same tables."""
    raw = _BUILD.read_text(encoding="utf-8")
    block = raw.split("─── evals (shared with pretrain-eval) ───", 1)[1].split(
        "─── end evals ───", 1
    )[0]
    assert "eval-combined:" in block


# ─── The catalog's own checks ─────────────────────────────────────────────────

_OK_ENTRY = {
    "name": "base-core",
    "benchmark": "lm-eval",
    "options": "tasks=hellaswag mode=base",
}


@pytest.mark.parametrize(
    "catalog,message",
    [
        # Two entries of one name are two targets of one name: YAML keeps the last
        # and the other benchmark simply never runs.
        (
            [_OK_ENTRY, dict(_OK_ENTRY, options="tasks=mmlu mode=base")],
            "EVAL_CATALOG_names_must_be_unique",
        ),
        # A name is half a target name and half a directory name, so the characters
        # legal in both are the only ones allowed. Refused, not sanitized: two names
        # that sanitize alike collide silently.
        ([dict(_OK_ENTRY, name="base core")], "EVAL_CATALOG_names_must_be"),
        ([dict(_OK_ENTRY, name="base/core")], "EVAL_CATALOG_names_must_be"),
        ([dict(_OK_ENTRY, name="Base-Core")], "EVAL_CATALOG_names_must_be"),
        ([dict(_OK_ENTRY, name="")], "EVAL_CATALOG_names_must_be"),
        # The step refuses an empty benchmark at launch, an hour into a queue.
        (
            [{"name": "base-core", "options": "tasks=hellaswag mode=base"}],
            "EVAL_CATALOG_entries_must_name_a_benchmark",
        ),
        # lm-eval: without tasks= the bridge has nothing to run, and without mode=
        # it picks one. `auto` on a base model means chat mode on a model with no
        # chat template -- numbers that look valid and mean nothing.
        (
            [dict(_OK_ENTRY, options="mode=base")],
            "EVAL_CATALOG_lm_eval_entries_must_set_tasks_and_mode",
        ),
        (
            [dict(_OK_ENTRY, options="tasks=hellaswag")],
            "EVAL_CATALOG_lm_eval_entries_must_set_tasks_and_mode",
        ),
        (
            [dict(_OK_ENTRY, options="")],
            "EVAL_CATALOG_lm_eval_entries_must_set_tasks_and_mode",
        ),
        (
            [dict(_OK_ENTRY, options="tasks=hellaswag mode=auto")],
            "EVAL_CATALOG_lm_eval_entries_must_not_score_a_base_model_in_mode_auto",
        ),
    ],
)
def test_a_bad_catalog_entry_fails_the_render(tmp_path, catalog, message):
    layer = _layer(tmp_path, "catalog", {"EVAL_CATALOG": catalog})
    with pytest.raises(Exception, match=message):
        _render_text(tmp_path, layer, EVAL_RUNGS="10000", SCREEN_EVALS="base-core")


def test_a_bad_catalog_fails_even_a_train_only_run(tmp_path):
    """The catalog is checked in the prelude, so a typo is caught before any rung is
    added -- the same way EXPORT_MODEL_TYPE is."""
    layer = _layer(
        tmp_path, "catalog", {"EVAL_CATALOG": [dict(_OK_ENTRY, options="mode=auto")]}
    )
    with pytest.raises(Exception, match="EVAL_CATALOG_lm_eval_entries_must_"):
        _render_text(tmp_path, layer, SCREEN_EVALS="base-core")


def test_screen_evals_must_name_catalog_entries(tmp_path):
    """A misspelled screening name is not an error at the step: it is a rung that
    scores nothing at all while the build reports SUCCESS."""
    with pytest.raises(
        Exception, match="SCREEN_EVALS_must_name_entries_of_EVAL_CATALOG"
    ):
        _render_text(tmp_path, EVAL_RUNGS="10000", SCREEN_EVALS="base-core,mmlu-pro")


def test_a_non_lm_eval_benchmark_needs_no_tasks_option(tmp_path):
    """The tasks=/mode= check is lm-eval's contract, not every benchmark's: the
    bridge's own benchmarks take their configuration from their id."""
    layer = _layer(
        tmp_path,
        "catalog",
        {
            "EVAL_CATALOG": [
                {"name": "prox", "benchmark": "mmlu-prox-lite", "options": ""}
            ]
        },
    )
    rendered = _render(tmp_path, layer, EVAL_RUNGS="10000", SCREEN_EVALS="prox")
    assert set(_evals(rendered)) == {"eval-prox-ck10000"}


def test_the_default_catalog_is_the_designed_one(tmp_path):
    """Base-model screening first: the cheap multiple-choice battery on every rung,
    the rest only where the whole battery is wanted."""
    catalog = _catalog()
    assert set(catalog) == {"base-core", "mmlu", "mmlu-prox-lite"}
    assert _screen() == ["base-core"]
    for name in ("base-core", "mmlu"):
        options = catalog[name]["options"]
        assert "tasks=" in options
        assert "mode=base" in options


# ─── SLURM placement ──────────────────────────────────────────────────────────


def _is_cpu_target(name, config=None):
    """By name, or -- for the score half of a split eval entry, an eval-* target
    like any other -- by its phase."""
    if config is not None and config.get("phase") == "score":
        return True
    return (
        name == "data-check"
        or name.startswith(("export-", "push-"))
        or name == "eval-combined"
    )


def test_cpu_targets_run_on_the_cpu_partition_without_the_gpu_constraint(tmp_path):
    rendered = _render(
        tmp_path, EXPORT_RUNGS="", EVAL_RUNGS="10000", HF_PUSH_ORG="example-org"
    )
    cpu = [n for n in _targets(rendered) if _is_cpu_target(n)]
    assert {
        "data-check",
        "export-10000",
        "eval-combined",
        "push-10000",
        "push-evals",
    } <= set(cpu)
    for name in cpu:
        config = _config(rendered, name)
        assert config["zone"] == _SITE_KEYS["CPU_PARTITION"], name
        assert config["launcher_config"]["sbatch_options"] == {"constraint": None}, name


def test_train_takes_the_environments_partition(tmp_path):
    config = _config(_render(tmp_path), "train")
    assert "zone" not in config
    assert "sbatch_options" not in config["launcher_config"]


def test_evals_run_on_the_eval_partition(tmp_path):
    rendered = _render(tmp_path, EVAL_RUNGS="10000")
    evals = [
        n for n in _targets(rendered) if n.startswith("eval-") and n != "eval-combined"
    ]
    assert evals
    for name in evals:
        config = _config(rendered, name)
        assert config["zone"] == _SITE_KEYS["EVAL_PARTITION"], name
        assert "sbatch_options" not in config["launcher_config"], name


def _placement(config, cpu, eval_):
    """Which of the three placements one target's config is, or None for none."""
    zone = config.get("zone")
    constraint = (
        config["launcher_config"].get("sbatch_options", {}).get("constraint", "unset")
    )
    if zone == cpu and constraint is None:
        return "cpu"
    if zone == eval_ and zone != cpu:
        return "eval"
    if "zone" not in config:
        return "train"
    return None


def test_every_target_has_exactly_one_placement(tmp_path):
    rendered = _render(
        tmp_path,
        EXPORT_RUNGS="10000",
        EVAL_RUNGS="20000",
        FULL_EVAL_RUNGS="20000",
        HF_PUSH_ORG="example-org",
    )
    assert {"push-10000", "push-20000", "push-evals"} <= set(_targets(rendered))
    _assert_one_placement_each(rendered)


def _assert_one_placement_each(rendered):
    seen = {}
    for name in _targets(rendered):
        config = _config(rendered, name)
        kind = _placement(
            config, _SITE_KEYS["CPU_PARTITION"], _SITE_KEYS["EVAL_PARTITION"]
        )
        assert kind is not None, f"{name} matches no placement"
        expected = (
            "cpu"
            if _is_cpu_target(name, config)
            else ("train" if name == "train" else "eval")
        )
        assert kind == expected, name
        seen.setdefault(kind, []).append(name)
    assert set(seen) == {"cpu", "train", "eval"}, seen


def test_a_split_eval_entry_is_placed_by_phase(tmp_path):
    """A split entry's GPU generate half runs on the eval partition; its CPU score
    half, though named eval-*, on the CPU partition."""
    entries = [
        {
            "name": "base-core",
            "benchmark": "lm-eval",
            "options": "tasks=hellaswag mode=base",
        },
        {
            "name": "ns",
            "family": "nemoskills",
            "benchmark": "nemoskills",
            "options": "benchmark=math-500",
            "split": True,
        },
    ]
    layer = tmp_path / "split.yaml"
    layer.write_text(
        yaml.safe_dump(
            {
                "EVAL_CATALOG": entries,
                "SCREEN_EVALS": "base-core,ns",
                "EVAL_IMAGES": {
                    "lmeval": {"gpu": "reg/lmeval-gpu:1"},
                    "nemoskills": {"gpu": "reg/ns-gpu:1", "cpu": "reg/ns-cpu:1"},
                },
            }
        ),
        encoding="utf-8",
    )
    rendered = _render(tmp_path, layer, EXPORT_RUNGS="", EVAL_RUNGS="20000")
    assert {"gen-ns-ck20000", "eval-ns-ck20000"} <= set(_targets(rendered))
    assert _config(rendered, "eval-ns-ck20000")["phase"] == "score"
    _assert_one_placement_each(rendered)


def test_no_target_names_a_launcher_zone(tmp_path):
    """launcher_config.resources.zone would override config.zone."""
    rendered = _render(
        tmp_path, EXPORT_RUNGS="10000", EVAL_RUNGS="20000", FULL_EVAL_RUNGS="20000"
    )
    for name in _targets(rendered):
        resources = _config(rendered, name)["launcher_config"].get("resources") or {}
        assert "zone" not in resources, name


# ─── Publishing to Hugging Face (push-N, push-evals) ──────────────────────────

_ORG = "example-org"
_MARKER = re.compile(r"GB_ARTIFACT_ID:(\S+) GB_ARTIFACT_PATH:([^\"\s]+)")


def _pushes(rendered):
    return {
        name: target
        for name, target in _targets(rendered).items()
        if name.startswith("push-")
    }


def _marker(rendered, target):
    """(artifact id, path) of the one GB_ARTIFACT line a push target prints."""
    command = _config(rendered, target)["command_config"]["command"]
    (marker,) = _MARKER.findall(command)
    return marker


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"EXPORT_RUNGS": "10000,20000"},
        {"EXPORT_RUNGS": "10000", "EVAL_RUNGS": "20000", "FULL_EVAL_RUNGS": "20000"},
    ],
)
def test_no_push_target_without_an_org(tmp_path, params):
    """HF_PUSH_ORG empty is the default and renders the graph as it was."""
    assert _SITE_KEYS["HF_PUSH_ORG"] == ""
    assert _pushes(_render(tmp_path, **params)) == {}


def test_one_push_per_exported_rung(tmp_path):
    rendered = _render(
        tmp_path, EXPORT_RUNGS="20000,10000", EVAL_RUNGS="30000,10000", HF_PUSH_ORG=_ORG
    )
    assert set(_pushes(rendered)) == {
        "push-10000",
        "push-20000",
        "push-30000",
        "push-evals",
    }
    rungs = {n.split("-", 1)[1] for n in _exports(rendered)}
    assert {n.split("-", 1)[1] for n in _pushes(rendered)} - {"evals"} == rungs


def test_each_push_publishes_its_own_rung(tmp_path):
    """The pairing: push-N binds export-N, names ckpt_N in the repo, and hands
    hfpush export-N's own directory -- an absolute path, because hfpush is a
    separate job on another node and resolves a relative one against its own CWD."""
    params = _layered(tmp_path)
    rendered = _render(
        tmp_path, RUN_NAME="r1", EXPORT_RUNGS="10000,20000", HF_PUSH_ORG=_ORG
    )
    for rung in ("10000", "20000"):
        name = f"push-{rung}"
        target = _targets(rendered)[name]
        bindings = [spec["binding"] for spec in target["inputs"].values()]
        assert bindings == [f"export-{rung}.hf_model"], name
        out = target["outputs"]["hub_model"]
        assert out["type"] == "model", name
        assert out["uri"] == (
            f"hf://huggingface.co/{_ORG}/{params['EXP']}-r1/main/ckpt_{rung}"
        ), name
        export_uri = _targets(rendered)[f"export-{rung}"]["outputs"]["hf_model"]["uri"]
        artifact, path = _marker(rendered, name)
        assert artifact == "hub_model", name
        assert path == export_uri[len("env://") :], name
        assert path.startswith("/"), name
        assert path == _config(rendered, f"export-{rung}")["output_dir"], name


def test_push_refuses_an_incomplete_export(tmp_path):
    """A config and no weights is what a crashed export leaves behind; pushing it
    would publish a model that does not load."""
    rendered = _render(tmp_path, EXPORT_RUNGS="10000", HF_PUSH_ORG=_ORG)
    step = _step(rendered, "push-10000")
    assert step["step_uri"] == "space://steps/command"
    command = step["config"]["command_config"]["command"]
    assert command.lstrip().startswith("set -euo pipefail")
    assert "config.json" in command
    assert ".safetensors" in command
    assert step["config"]["command_config"]["image"] == _yaml(_PARAMS)["REPORT_IMAGE"]


def test_hf_push_repo_overrides_the_repo_name(tmp_path):
    rendered = _render(
        tmp_path,
        EXPORT_RUNGS="10000",
        EVAL_RUNGS="10000",
        HF_PUSH_ORG=_ORG,
        HF_PUSH_REPO="my-model",
    )
    targets = _targets(rendered)
    assert targets["push-10000"]["outputs"]["hub_model"]["uri"] == (
        f"hf://huggingface.co/{_ORG}/my-model/main/ckpt_10000"
    )
    assert targets["push-evals"]["outputs"]["hub_results"]["uri"] == (
        f"hf://huggingface.co/datasets/{_ORG}/my-model-evals/main"
    )


def test_push_evals_publishes_the_roll_up(tmp_path):
    params = _layered(tmp_path)
    rendered = _render(tmp_path, RUN_NAME="r1", EVAL_RUNGS="10000", HF_PUSH_ORG=_ORG)
    target = _targets(rendered)["push-evals"]
    bindings = [spec["binding"] for spec in target["inputs"].values()]
    assert bindings == ["eval-combined.report"]
    out = target["outputs"]["hub_results"]
    assert out["type"] == "dataset"
    assert out["uri"] == (
        f"hf://huggingface.co/datasets/{_ORG}/{params['EXP']}-r1-evals/main"
    )
    artifact, path = _marker(rendered, "push-evals")
    assert artifact == "hub_results"
    report = _targets(rendered)["eval-combined"]["outputs"]["report"]["uri"]
    assert path == report[len("env://") :]
    assert path.startswith("/")
    command = _config(rendered, "push-evals")["command_config"]["command"]
    assert "summary.csv" in command


def test_no_push_evals_without_evals(tmp_path):
    rendered = _render(tmp_path, EXPORT_RUNGS="10000", HF_PUSH_ORG=_ORG)
    assert set(_pushes(rendered)) == {"push-10000"}


def test_push_evals_is_inside_the_shared_eval_block():
    raw = _BUILD.read_text(encoding="utf-8")
    block = raw.split("─── evals (shared with pretrain-eval) ───", 1)[1].split(
        "─── end evals ───", 1
    )[0]
    assert "push-evals:" in block
    assert "push-$${N}:" not in block


@pytest.mark.parametrize(
    "params,message",
    [
        ({"HF_PUSH_ORG": "example org"}, "HF_PUSH_ORG_must_be_"),
        ({"HF_PUSH_ORG": "example/org"}, "HF_PUSH_ORG_must_be_"),
        ({"HF_PUSH_ORG": _ORG, "HF_PUSH_REPO": "my/model"}, "HF_PUSH_REPO_must_be_"),
        ({"HF_PUSH_ORG": _ORG, "HF_PUSH_REPO": "my+model"}, "HF_PUSH_REPO_must_be_"),
        # The default repo name is EXP-RUN_NAME, so a RUN_NAME the Hub refuses is
        # caught here, not by hfpush after the first rung has been exported.
        ({"HF_PUSH_ORG": _ORG, "RUN_NAME": "run:1"}, "HF_PUSH_REPO_must_be_"),
        ({"HF_PUSH_ORG": _ORG, "HF_PUSH_REPO": "x" * 91}, "HF_PUSH_REPO_must_be_"),
    ],
)
def test_a_bad_hub_name_fails_the_render(tmp_path, params, message):
    with pytest.raises(Exception, match=message):
        _render_text(tmp_path, EXPORT_RUNGS="10000", **params)


_RG = "0123456789abcdef01234567"


def _hub_outputs(rendered):
    return {
        name: out
        for name, target in _pushes(rendered).items()
        for out in target["outputs"].values()
    }


def test_no_resource_group_is_pinned_by_default(tmp_path):
    """Empty leaves the group to gbserver: no push output carries store_push."""
    rendered = _render(
        tmp_path, EXPORT_RUNGS="10000", EVAL_RUNGS="10000", HF_PUSH_ORG=_ORG
    )
    outs = _hub_outputs(rendered)
    assert set(outs) == {"push-10000", "push-evals"}
    assert all("store_push" not in out for out in outs.values())


def test_every_push_is_pinned_to_the_resource_group(tmp_path):
    """An Enterprise org gates repo creation on the group, so a push left unpinned
    would be refused: both the model pushes and the roll-up carry it."""
    rendered = _render(
        tmp_path,
        EXPORT_RUNGS="10000,20000",
        EVAL_RUNGS="10000",
        HF_PUSH_ORG=_ORG,
        HF_RESOURCE_GROUP_ID=_RG,
    )
    outs = _hub_outputs(rendered)
    assert set(outs) == {"push-10000", "push-20000", "push-evals"}
    for name, out in outs.items():
        assert out["store_push"] == {"config": {"hf": {"resource_group_id": _RG}}}, name


@pytest.mark.parametrize("value", ["gbspace-example", "0123 4567", "rg/1"])
def test_a_resource_group_name_fails_the_render(tmp_path, value):
    """The pin is the group's id; a name (or a typo) would fail in hfpush instead."""
    with pytest.raises(Exception, match="HF_RESOURCE_GROUP_ID_must_be_"):
        _render_text(
            tmp_path, EXPORT_RUNGS="10000", HF_PUSH_ORG=_ORG, HF_RESOURCE_GROUP_ID=value
        )


def test_a_resource_group_is_ignored_when_nothing_is_pushed(tmp_path):
    rendered = _render(tmp_path, EXPORT_RUNGS="10000", HF_RESOURCE_GROUP_ID="not-an-id")
    assert _pushes(rendered) == {}


def test_a_bad_repo_name_is_fine_when_nothing_is_pushed(tmp_path):
    """The checks guard a push; with HF_PUSH_ORG empty the names are never used."""
    _render_text(tmp_path, EXPORT_RUNGS="10000", RUN_NAME="run:1")


def test_hf_push_org_is_a_site_key_and_hf_push_repo_a_parameter():
    params = _yaml(_PARAMS)
    assert "HF_PUSH_ORG" not in params
    assert params["HF_PUSH_REPO"] == ""
    site = _yaml(_PRETRAIN / "site.example.yaml")
    assert site["HF_PUSH_ORG"] == ""
    assert "HF_RESOURCE_GROUP_ID" not in params
    assert site["HF_RESOURCE_GROUP_ID"] == ""


# ─── Output registration ──────────────────────────────────────────────────────


def _unregistered_outputs(rendered):
    """(target, output) pairs a command target declares but never prints.

    The SkyPilot monitor registers an output only from a
    GB_ARTIFACT_ID:<name> GB_ARTIFACT_PATH:<path> line in the job's log. A command
    target without it still reports SUCCESS, with no output, and every target bound
    to that output is silently never dispatched."""
    missing = []
    for name, target in rendered["granite.build"]["targets"].items():
        for step in target["steps"]:
            if not step["step_uri"].endswith("/command"):
                continue
            command = step["config"]["command_config"]["command"]
            for output in target.get("outputs") or {}:
                if f"GB_ARTIFACT_ID:{output} GB_ARTIFACT_PATH:" not in command:
                    missing.append((name, output))
    return missing


def test_every_command_output_is_registered(tmp_path):
    assert _unregistered_outputs(_render(tmp_path, **_EVERY_TARGET)) == []
