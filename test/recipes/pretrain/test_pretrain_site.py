#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""recipes/pretrain/: the example site file.

The pretrain recipes (pretrain, pretrain-eval, cos-manifest) run in the space's
templated skypilot-slurm environment (make templated-envs renders
configurations/templates/environments/skypilot-slurm/ from the developer's own
parameter file), which their parameters.yaml name through the
SKYPILOT_SLURM_ENVIRONMENT_URI space variable. The site file holds only the
recipes' own keys. These tests check that it and each recipe's parameters.yaml
together give the recipe every key it reads, that no key is in both, that the keys
it shares with the environment agree with the template's example parameters, that
the example's paths are visible inside the containers, and that nothing
site-specific is committed under recipes/pretrain/, steps/train/lm-engine/ or the
lm-engine steps' published copies. test_distill_site.py covers the template itself.
"""

import pathlib
import re

import pytest
import yaml
from libgbtest.site_template import (
    EXAMPLE_PARAMETERS_FILE,
    LEAK,
    REPO_ROOT,
    SLURM_TEMPLATE,
    undeclared_keys,
)

from gbcli.services.service_build import get_params_from_file, load_layered_params
from gbcli.utils.buildutil import apply_parameters

_PRETRAIN = REPO_ROOT / "recipes" / "pretrain"
_BUILD = _PRETRAIN / "pretrain" / "build.yaml"
_PARAMS = _PRETRAIN / "pretrain" / "parameters.yaml"
_EVAL_BUILD = _PRETRAIN / "pretrain-eval" / "build.yaml"
_EVAL_PARAMS = _PRETRAIN / "pretrain-eval" / "parameters.yaml"
_MANIFEST_BUILD = _PRETRAIN / "cos-manifest" / "build.yaml"
_MANIFEST_PARAMS = _PRETRAIN / "cos-manifest" / "parameters.yaml"
_SITE = _PRETRAIN / "site.example.yaml"
_CATALOG = REPO_ROOT / "recipes" / "post-training" / "eval-catalog.yaml"
_ENV_EXAMPLE = SLURM_TEMPLATE.parent / EXAMPLE_PARAMETERS_FILE
_LOCAL_SPACE = REPO_ROOT / "configurations" / "spaces" / "local" / "space.yaml"
_SPACE_VARIABLE = "SKYPILOT_SLURM_ENVIRONMENT_URI"
_BUILDS = [_BUILD, _EVAL_BUILD, _MANIFEST_BUILD]

# Site keys the recipes read that the environment's parameter file also sets: the
# partition their CPU targets name. It must agree with it, so the example's must
# equal the template's example parameters.
# EVAL_PARTITION is not among them: the environment only reads it (with an
# EVAL_QOS) to give the eval lane its own sbatch QOS, and its example parameter
# file deliberately leaves that optional lane commented out. The site still names
# the partition — the eval targets' zone — but as a key only the recipes read.
_SHARED_KEYS = {"CPU_PARTITION"}

# Per-run parameters each build needs to render, as --param would give them.
_RUN_PARAMS = {
    _BUILD: ["RUN_NAME=r1"],
    _EVAL_BUILD: [
        "RUN_NAME=e1",
        "EXPORTS=10000=env:///shared/pretrain/r1/b/export/ckpt_10000/hf",
        "SCREEN_EVALS=base-eval",
    ],
    # The example site streams nothing, so its COS keys are empty: a COS corpus
    # layer supplies them, as --param here.
    _MANIFEST_BUILD: [
        "COS_BUCKET=example-bucket",
        "COS_ROOT=tables/example",
        "COS_ENDPOINT=https://s3.example.invalid",
        "SUB_DATASETS=sub_a",
    ],
}

# NCCL settings that are run knobs, hence recipe parameters, not site facts.
_NCCL_RUN_KNOBS = {"NCCL_TIMEOUT", "NCCL_DEBUG", "NCCL_DEBUG_SUBSYS"}
# Site keys the pretrain recipe has retired: it names them only in render guards
# that refuse them, so no layer is expected to supply them.
_RETIRED_SITE_KEYS = {"DATASET_PATH", "TOKENIZER_NAME"}


def _load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _layers(build):
    """The --param-file layers a build is given: the site file, and for the two
    recipes that run evals the shared eval catalog."""
    if build == _MANIFEST_BUILD:
        return [str(_SITE)]
    return [str(_SITE), str(_CATALOG)]


def _site():
    """The example site file, as a dict."""
    return _load(_SITE)


def _env_params():
    """The skypilot-slurm template's example parameter file."""
    return _load(_ENV_EXAMPLE)


def test_example_site_is_a_flat_mapping():
    site = _site()
    assert isinstance(site, dict)
    for key in site:
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*", key), key


def test_example_site_holds_no_environment_only_key():
    """The cluster's own keys (hosts, accounts, QOS, mounts, the SSH key secret)
    belong to the environment's parameter file: a site key that the template also
    reads is one of the few the recipes read too."""
    both = set(_site()) & set(_env_params())
    assert both == _SHARED_KEYS, sorted(both ^ _SHARED_KEYS)


def test_example_site_agrees_with_the_example_environment():
    site, env = _site(), _env_params()
    for key in _SHARED_KEYS:
        assert site[key] == env[key], key


def test_environment_is_the_spaces_slurm_environment():
    """Every recipe defaults ENVIRONMENT_URI to the space variable, which the
    shipped local space defines; no site file has to name the environment."""
    for build in _BUILDS:
        params = _load(build.parent / "parameters.yaml")
        assert (
            params["ENVIRONMENT_URI"] == f"{{{{ space.variables.{_SPACE_VARIABLE} }}}}"
        ), build
    assert "ENVIRONMENT_URI" not in _site()
    assert _SPACE_VARIABLE in _load(_LOCAL_SPACE)["variables"]


def test_example_site_has_no_unused_key():
    """A key no recipe reads is a value a user is asked to find out for nothing
    (the environment's own keys live in its parameter file)."""
    used = set().union(*(undeclared_keys(b) for b in _BUILDS))
    unused = set(_site()) - used
    assert not unused, sorted(unused)


@pytest.mark.parametrize(
    "build", [_BUILD, _EVAL_BUILD, _MANIFEST_BUILD], ids=lambda p: p.parent.name
)
def test_every_recipe_gets_every_key_from_site_and_parameters(build):
    """Every name a recipe reads comes from the site file or parameters.yaml,
    except its render guards: undefined names spelled `..._must_...` that fail
    the render with their own text (test_pretrain_recipe.py holds that rule), and
    the retired site keys those guards refuse ("... is defined")."""
    # Only all-uppercase names: the guards are mixed case, and `_` is the shared
    # blocks' throwaway.
    reads = {k for k in undeclared_keys(build) if k.isupper() and "_must_" not in k}
    reads -= _RETIRED_SITE_KEYS
    given = set(load_layered_params(str(build), _layers(build)))
    assert reads <= given, sorted(reads - given)


@pytest.mark.parametrize(
    "params", [_PARAMS, _EVAL_PARAMS, _MANIFEST_PARAMS], ids=lambda p: p.parent.name
)
def test_no_key_is_both_a_site_key_and_a_parameter(params):
    """The layers are merged in order, so a key in both would be silently
    overridden by whichever came last -- and a cluster path would travel in the
    public parameters.yaml."""
    both = set(get_params_from_file(str(params))) & set(_site())
    assert not both, sorted(both)


def test_example_paths_are_visible_in_the_container():
    """Training, export and eval run in containers, which see only the mounts
    and the cluster workdir of the environment: the example's paths are under one
    of the example environment's. An env:// input is read in place, so its path
    counts; another scheme downloads under the build's own run directory."""
    site, env = _site(), _env_params()
    roots = [m["container_path"] for m in env["CONTAINER_MOUNTS"]]
    roots.append(env["CLUSTER_WORKDIR"])
    paths = {"WORKDIR_ROOT": site["WORKDIR_ROOT"]}
    if site["EVAL_HF_HOME"]:
        paths["EVAL_HF_HOME"] = site["EVAL_HF_HOME"]
    for key in ("DATASET_URI", "TOKENIZER_URI"):
        if site[key].startswith("env://"):
            paths[key] = site[key].removeprefix("env://")
    assert {"DATASET_URI", "TOKENIZER_URI"} <= set(paths)  # the example uses env://
    for key, value in paths.items():
        path = pathlib.PurePosixPath(value)
        assert any(path.is_relative_to(r) for r in roots), (key, value)


def test_the_cos_cache_mount_is_the_environments():
    """COS_CACHE_DIR is node-local, but the trainer writes it from inside the
    container, so it needs a mount, and mounts are the environment's. The example
    environment has none for it (pyxis fails every container job whose host path
    is missing, and COS_STREAM is false by default), so the example's comment says
    where to add one."""
    site, env = _site(), _env_params()
    cache = pathlib.PurePosixPath(site["COS_CACHE_DIR"])
    roots = [m["container_path"] for m in env["CONTAINER_MOUNTS"]]
    roots.append(env["CLUSTER_WORKDIR"])
    assert not any(cache.is_relative_to(r) for r in roots)
    text = " ".join(_SITE.read_text(encoding="utf-8").split())
    assert "CONTAINER_MOUNTS entry of your skypilot-slurm parameter file" in text
    params = get_params_from_file(str(_PARAMS))
    assert str(params["COS_STREAM"]).lower() == "false"


def test_nccl_env_is_a_mapping_of_strings():
    """NCCL_ENV holds the cluster's fabric facts only; the run knobs are
    recipe parameters."""
    nccl = _site()["NCCL_ENV"]
    assert isinstance(nccl, dict)
    for key, value in nccl.items():
        assert key.startswith(("NCCL_", "UCX_")), key
        assert isinstance(value, str), (key, value)
    assert not _NCCL_RUN_KNOBS & set(nccl), sorted(_NCCL_RUN_KNOBS & set(nccl))


def test_every_target_runs_in_the_spaces_environment(tmp_path):
    """With the example site, every recipe's every target renders on the space
    variable, which gbserver resolves when the build is submitted."""
    for build, cli in _RUN_PARAMS.items():
        text = apply_parameters(
            build.read_text(encoding="utf-8"),
            cli,
            load_layered_params(str(build), _layers(build)),
            str(tmp_path),
        )
        targets = yaml.safe_load(text)["granite.build"]["targets"]
        assert {t["environment_uri"] for t in targets.values()} == {
            f"{{{{ space.variables.{_SPACE_VARIABLE} }}}}"
        }, build


_LM_ENGINE = REPO_ROOT / "steps" / "train" / "lm-engine"
_LM_ENGINE_ASSETS = (
    REPO_ROOT
    / "configurations"
    / "assets"
    / "environments"
    / "skypilot"
    / "steps"
    / "train"
    / "lm-engine"
)
_PATCHES = _LM_ENGINE / "patches"


def _recipe_files():
    return [p for p in _PRETRAIN.rglob("*") if p.is_file()]


def _scanned_files():
    """The pretrain recipes, the lm-engine steps and image sources (the
    lock/ files are pinned hashes, not prose) and the steps' published copies."""
    files = _recipe_files()
    files += [
        p
        for p in _LM_ENGINE.rglob("*")
        if p.is_file() and "lock" not in p.relative_to(_LM_ENGINE).parts[:1]
    ]
    files += [p for p in _LM_ENGINE_ASSETS.rglob("*") if p.is_file()]
    return files


def _allowed(path, line):
    """A patch's `From: ` header is the commit's author, which the DCO
    sign-off has to match."""
    return path.is_relative_to(_PATCHES) and line.startswith("From: ")


def test_no_site_specific_tokens_in_the_recipes_or_the_lm_engine_steps():
    files = _scanned_files()
    assert _SITE in files
    assert any(p.is_relative_to(_LM_ENGINE_ASSETS) for p in files)
    hits = []
    for p in files:
        try:
            text = p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if _allowed(p, line):
                continue
            m = LEAK.search(line)
            if m:
                hits.append(f"{p.relative_to(REPO_ROOT)}:{n}: {m.group(0)}")
    assert not hits, "\n".join(hits)


@pytest.mark.parametrize(
    "line",
    [
        'LME_IMAGE: "us.icr.io/x/y:1"',
        "NCCL_IB_HCA=mlx5_0",
        "us.icr.io/x/lm-engine:1",
    ],
)
def test_leak_guard_catches_site_tokens(line):
    """The guard is not vacuous: it catches the kinds of value the steps used to
    name (an internal registry, an HCA). Tokens that would themselves name a
    private cluster are checked by the private site repo, not listed here."""
    assert LEAK.search(line), line


def test_leak_guard_allows_fake_values():
    for line in ("example_hca0,example_hca1", "registry.example.org/x:1"):
        assert not LEAK.search(line), line


@pytest.mark.parametrize("params", [_PARAMS, _EVAL_PARAMS], ids=lambda p: p.parent.name)
def test_hf_push_org_is_a_site_key_that_pushes_nothing_by_default(params):
    """The org is a site fact (whose account the space's HF_TOKEN writes to), so
    the example carries it empty, and neither recipe's parameters.yaml defines it."""
    assert _site()["HF_PUSH_ORG"] == ""
    assert "HF_PUSH_ORG" not in get_params_from_file(str(params))
