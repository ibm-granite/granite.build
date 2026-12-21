#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""recipes/pretrain/cos-manifest -- build a COS-streaming run's manifest.

One CPU target runs the pretraining step's ``manifest`` phase. The recipe takes
the same site layers as a COS run of recipes/pretrain/pretrain, so these tests
render it the way ``gb build start`` does (apply_parameters over parameters.yaml,
the example site file and a COS corpus layer) and check what reaches the step:
the partition, the secrets, the phase, the manifest block and where it writes.
"""

import pathlib

import pytest
import yaml

from gbcli.services.service_build import get_params_from_file
from gbcli.utils.buildutil import apply_parameters

_REPO = pathlib.Path(__file__).resolve().parents[3]
_PRETRAIN = _REPO / "recipes" / "pretrain"
_BUILD = _PRETRAIN / "cos-manifest" / "build.yaml"
_PARAMS = _PRETRAIN / "cos-manifest" / "parameters.yaml"
_TRAIN_PARAMS = _PRETRAIN / "pretrain" / "parameters.yaml"
_SITE = _PRETRAIN / "site.example.yaml"
_STEP = _REPO / "steps/train/lm-engine/pretrain/skypilot/step-template.yaml"

# The COS corpus layer a user adds over the example site (all fake values).
_COS_LAYER = {
    "COS_BUCKET": "example-bucket",
    "COS_ROOT": "tables/example",
    "COS_ENDPOINT": "https://s3.example.invalid",
    "COS_REGION": "example-region",
    "DATASET_URI": "env:///shared/manifests/example-mix/",
    "SUB_DATASETS": "sub_a, sub_b",
}

_SECRETS = [
    {"env_name": "AWS_ACCESS_KEY_ID", "secret_name": "COS_ACCESS_KEY_ID"},
    {"env_name": "AWS_SECRET_ACCESS_KEY", "secret_name": "COS_SECRET_ACCESS_KEY"},
]


def _layered(site=None, cos=None):
    merged = get_params_from_file(str(_PARAMS))
    merged.update(get_params_from_file(str(_SITE)) if site is None else site)
    merged.update(_COS_LAYER if cos is None else cos)
    return merged


def _render_text(tmp_path, site=None, cos=None, **params):
    return apply_parameters(
        _BUILD.read_text(encoding="utf-8"),
        [f"{k}={v}" for k, v in params.items()],
        _layered(site, cos),
        str(tmp_path),
    )


def _render(tmp_path, **kw):
    return yaml.safe_load(_render_text(tmp_path, **kw))


def _target(rendered):
    (name,) = rendered["granite.build"]["targets"]
    assert name == "manifest"
    return rendered["granite.build"]["targets"][name]


def _config(rendered):
    (step,) = _target(rendered)["steps"]
    return step["config"]


# ─── The target ───────────────────────────────────────────────────────────────


def test_one_cpu_target_running_the_manifest_phase(tmp_path):
    rendered = _render(tmp_path)
    target = _target(rendered)
    site = get_params_from_file(str(_SITE))
    # The space's templated environment, through its variable (parameters.yaml).
    assert target["environment_uri"] == (
        "{{ space.variables.SKYPILOT_SLURM_ENVIRONMENT_URI }}"
    )
    (step,) = target["steps"]
    assert step["step_uri"] == "space://steps/train/lm-engine/pretrain"
    config = step["config"]
    assert config["phase"] == "manifest"
    assert config["image"] == site["LME_IMAGE"]
    # As in the distill recipes: the partition is the launcher's zone, and no sbatch
    # option -- the environment scopes its GPU constraint to the GPU partition.
    assert "zone" not in config
    assert "sbatch_options" not in config["launcher_config"]
    params = get_params_from_file(str(_PARAMS))
    assert config["launcher_config"]["resources"] == {
        "cpus": params["MANIFEST_CPUS"],
        "memory": params["MANIFEST_MEMORY"],
        "zone": site["CPU_PARTITION"],
    }
    assert config["compute_config"] == {
        "num_nodes": 1,
        "num_cpus_per_node": params["MANIFEST_CPUS"],
    }


def test_the_manifest_block_comes_from_the_cos_layer(tmp_path):
    config = _config(_render(tmp_path))
    assert config["manifest"] == {
        "bucket": "example-bucket",
        "cos_root": "tables/example",
        "datasets": ["sub_a", "sub_b"],
        # DATASET_URI's path, its trailing slash dropped.
        "out_dir": "/shared/manifests/example-mix",
        "workers": 32,
        "limit": 0,
        "tokens_proxy": "documents",
        "data_subdir": "data",
        "append": False,
        "allow_mixed_roots": False,
    }
    assert config["cos_endpoint"] == "https://s3.example.invalid"
    assert config["cos_region"] == "example-region"


def test_the_secrets_are_the_pretraining_runs(tmp_path):
    config = _config(_render(tmp_path))
    secrets = config["skypilot"]["secrets"]["secret_names_to_use_as_env_variable"]
    assert secrets == _SECRETS
    # Same names, same defaults, as recipes/pretrain/pretrain.
    train = get_params_from_file(str(_TRAIN_PARAMS))
    mine = get_params_from_file(str(_PARAMS))
    for key in ("COS_ACCESS_KEY_SECRET", "COS_SECRET_KEY_SECRET"):
        assert mine[key] == train[key], key


def test_the_secret_names_are_parameters(tmp_path):
    config = _config(
        _render(
            tmp_path, COS_ACCESS_KEY_SECRET="MY_KEY_ID", COS_SECRET_KEY_SECRET="MY_KEY"
        )
    )
    secrets = config["skypilot"]["secrets"]["secret_names_to_use_as_env_variable"]
    assert [s["secret_name"] for s in secrets] == ["MY_KEY_ID", "MY_KEY"]


def test_the_output_is_the_manifest_directory(tmp_path):
    outputs = _target(_render(tmp_path))["outputs"]
    assert outputs == {
        "manifest": {"uri": "env://{{ binding.path }}", "type": "dataset"}
    }


def test_manifest_dir_overrides_the_dataset_uri(tmp_path):
    config = _config(_render(tmp_path, MANIFEST_DIR="/shared/manifests/probe/"))
    assert config["manifest"]["out_dir"] == "/shared/manifests/probe"


def test_manifest_dir_makes_a_non_env_dataset_uri_irrelevant(tmp_path):
    cos = dict(_COS_LAYER, DATASET_URI="s3://example-bucket/x")
    config = _config(_render(tmp_path, cos=cos, MANIFEST_DIR="/shared/m"))
    assert config["manifest"]["out_dir"] == "/shared/m"


def test_limit_workers_and_proxy_pass_through(tmp_path):
    config = _config(_render(tmp_path, LIMIT="50", WORKERS="8", TOKENS_PROXY="size"))
    assert config["manifest"]["limit"] == 50
    assert config["manifest"]["workers"] == 8
    assert config["manifest"]["tokens_proxy"] == "size"


def test_a_comma_string_of_one_dataset(tmp_path):
    config = _config(_render(tmp_path, SUB_DATASETS="sub_a"))
    assert config["manifest"]["datasets"] == ["sub_a"]


def test_every_config_key_is_in_the_step_schema(tmp_path):
    """A key the step does not define is silently ignored by it."""
    schema = yaml.safe_load(_STEP.read_text(encoding="utf-8"))["config"]
    generic = {
        "poll_interval_seconds",
        "log_retrieval_interval_seconds",
        "compute_config",
        "launcher_config",
        "skypilot",
    }
    config = _config(_render(tmp_path))
    assert set(config) - generic <= set(schema), sorted(set(config) - set(schema))
    assert set(config["manifest"]) == set(schema["manifest"])


# ─── The guards ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("key", ["COS_BUCKET", "COS_ROOT", "COS_ENDPOINT"])
@pytest.mark.parametrize("value", ["", "null"])
def test_an_empty_cos_key_is_named(tmp_path, key, value):
    with pytest.raises(Exception, match=f"{key}_must_be_set_to_build_a_manifest"):
        _render_text(tmp_path, cos=dict(_COS_LAYER, **{key: value}))


@pytest.mark.parametrize(
    "key, error",
    [
        ("COS_BUCKET", "COS_BUCKET_must_be_set_to_build_a_manifest"),
        ("COS_ROOT", "COS_ROOT_must_be_set_to_build_a_manifest"),
        ("COS_ENDPOINT", "COS_ENDPOINT_must_be_set_to_build_a_manifest"),
        ("COS_REGION", "COS_REGION_must_be_set_in_the_site_to_build_a_manifest"),
    ],
)
def test_a_cos_key_missing_from_every_layer_is_named(tmp_path, key, error):
    site = get_params_from_file(str(_SITE))
    site.pop(key, None)
    cos = {k: v for k, v in _COS_LAYER.items() if k != key}
    with pytest.raises(Exception, match=error):
        _render_text(tmp_path, site=site, cos=cos)


@pytest.mark.parametrize("key", ["COS_ACCESS_KEY_SECRET", "COS_SECRET_KEY_SECRET"])
@pytest.mark.parametrize("value", ["", "none"])
def test_an_empty_secret_name_is_refused(tmp_path, key, value):
    with pytest.raises(Exception, match=f"{key}_must_name_a_space_secret"):
        _render_text(tmp_path, **{key: value})


@pytest.mark.parametrize("value", ["", " , ", "null"])
def test_no_sub_datasets_is_refused(tmp_path, value):
    with pytest.raises(
        Exception, match="SUB_DATASETS_must_name_the_sub_datasets_to_list"
    ):
        _render_text(tmp_path, cos=dict(_COS_LAYER, SUB_DATASETS=value))


@pytest.mark.parametrize(
    "uri", ["s3://example-bucket/x", "/shared/manifests/x", "hf://datasets/x", ""]
)
def test_a_non_env_dataset_uri_without_manifest_dir_is_refused(tmp_path, uri):
    with pytest.raises(
        Exception,
        match="DATASET_URI_must_be_env_triple_slash_path_or_MANIFEST_DIR_must_be_set",
    ):
        _render_text(tmp_path, cos=dict(_COS_LAYER, DATASET_URI=uri))


def test_a_dataset_uri_missing_from_every_layer_is_named(tmp_path):
    site = get_params_from_file(str(_SITE))
    site.pop("DATASET_URI")
    cos = {k: v for k, v in _COS_LAYER.items() if k != "DATASET_URI"}
    with pytest.raises(
        Exception,
        match="DATASET_URI_must_be_env_triple_slash_path_or_MANIFEST_DIR_must_be_set",
    ):
        _render_text(tmp_path, site=site, cos=cos)


@pytest.mark.parametrize(
    "over", [{"MANIFEST_DIR": "relative/dir"}, {"MANIFEST_DIR": "/"}]
)
def test_a_relative_or_root_manifest_dir_is_refused(tmp_path, over):
    with pytest.raises(
        Exception, match="MANIFEST_DIR_or_the_DATASET_URI_path_must_be_an_absolute"
    ):
        _render_text(tmp_path, **over)


def test_an_env_uri_with_a_relative_path_is_refused(tmp_path):
    with pytest.raises(
        Exception, match="MANIFEST_DIR_or_the_DATASET_URI_path_must_be_an_absolute"
    ):
        _render_text(tmp_path, cos=dict(_COS_LAYER, DATASET_URI="env://relative"))


@pytest.mark.parametrize("value", ["-1", "x", "1.5", ""])
def test_a_bad_limit_is_refused(tmp_path, value):
    with pytest.raises(Exception, match="LIMIT_must_be_a_non_negative_integer"):
        _render_text(tmp_path, LIMIT=value)


@pytest.mark.parametrize("value", ["0", "-2", "many"])
def test_a_bad_workers_is_refused(tmp_path, value):
    with pytest.raises(Exception, match="WORKERS_must_be_a_positive_integer"):
        _render_text(tmp_path, WORKERS=value)


def test_a_bad_tokens_proxy_is_refused(tmp_path):
    with pytest.raises(Exception, match="TOKENS_PROXY_must_be_documents_or_size"):
        _render_text(tmp_path, TOKENS_PROXY="tokens")
