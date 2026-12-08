#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""recipes/pretrain/: the example site file.

The pretrain recipes (pretrain, pretrain-eval, cos-manifest) run in an
environment rendered from the shared SLURM template
(recipes/environments/skypilot-slurm.template.yaml) and take their site values
from the same site file. These tests check that the example renders the
template (eval lane included), that it and each recipe's parameters.yaml
together give the recipe every key it reads, that no key is in both, that the
example's paths are visible inside the containers, and that nothing
site-specific is committed under recipes/pretrain/, steps/train/lm-engine/ or
the lm-engine steps' published copies. test_distill_site.py covers the template
itself.
"""

import os
import pathlib
import re
import subprocess
import sys

import pytest
import yaml
from libgbtest.site_template import (
    LEAK,
    OPTIONAL_KEYS,
    REPO_ROOT,
    SLURM_TEMPLATE,
    render,
    undeclared_keys,
    value_keys,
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
_SETUP = REPO_ROOT / "scripts" / "setup-local-space.sh"

# Per-run parameters each build needs to render, as --param would give them.
_RUN_PARAMS = {
    _BUILD: ["RUN_NAME=r1"],
    _EVAL_BUILD: [
        "RUN_NAME=e1",
        "EXPORT_DIR=/shared/pretrain/exp/run1/export",
        "RUNGS=10000,20000",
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


def _site():
    """The example site file, as a dict."""
    with open(_SITE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_example_site_is_a_flat_mapping():
    site = _site()
    assert isinstance(site, dict)
    for key in site:
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*", key), key


def test_template_renders_from_example(tmp_path):
    out = tmp_path / "rendered.yaml"
    proc = render(_SITE, out)
    assert proc.returncode == 0, proc.stderr
    env = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert env["name"] == _site()["ENV_NAME"]
    assert env["subtype"] == "slurm"
    assert env["config"]["steps"]["hfpull"]["zone"] == _site()["CPU_PARTITION"]


def test_the_eval_lane_renders(tmp_path):
    """The per-rung evals run on EVAL_PARTITION with EVAL_QOS: the example sets
    both, to a partition the template does not already configure, so the
    rendered environment carries the eval lane's QOS override."""
    site = _site()
    assert site["EVAL_QOS"] and site["EVAL_PARTITION"]
    assert site["EVAL_PARTITION"] not in (site["GPU_PARTITION"], site["CPU_PARTITION"])
    out = tmp_path / "rendered.yaml"
    proc = render(_SITE, out)
    assert proc.returncode == 0, proc.stderr
    env = yaml.safe_load(out.read_text(encoding="utf-8"))
    cluster = env["config"]["cloud_config"]["slurm"]["cluster_configs"][site["CLUSTER"]]
    lane = cluster["partition_configs"][site["EVAL_PARTITION"]]
    assert lane["sbatch_options"]["qos"] == site["EVAL_QOS"]


def test_every_required_template_key_is_in_example_site():
    site = set(_site())
    required = undeclared_keys() - OPTIONAL_KEYS
    assert value_keys() - OPTIONAL_KEYS <= site, sorted(value_keys() - site)
    assert required <= site, sorted(required - site)


def test_example_site_has_no_unused_key():
    """A key neither the template nor either recipe reads is a value a user is
    asked to find out for nothing."""
    used = (
        undeclared_keys(_BUILD)
        | undeclared_keys(_EVAL_BUILD)
        | undeclared_keys(_MANIFEST_BUILD)
        | undeclared_keys()
    )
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
    reads = {k for k in undeclared_keys(build) if "_must_" not in k}
    reads -= _RETIRED_SITE_KEYS
    given = set(load_layered_params(str(build), [str(_SITE)]))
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
    and the cluster workdir: the example's paths are under one of them. An env://
    input is read in place, so its path counts; another scheme downloads into the
    cache (HF_CACHE_PATH or the shared workdir), which is checked already."""
    site = _site()
    roots = [m["container_path"] for m in site["CONTAINER_MOUNTS"]]
    roots.append(site["CLUSTER_WORKDIR"])
    paths = {key: site[key] for key in ("WORKDIR_ROOT", "EVAL_ROOT", "HF_CACHE_PATH")}
    for key in ("DATASET_URI", "TOKENIZER_URI"):
        if site[key].startswith("env://"):
            paths[key] = site[key].removeprefix("env://")
    assert {"DATASET_URI", "TOKENIZER_URI"} <= set(paths)  # the example uses env://
    for key, value in paths.items():
        path = pathlib.PurePosixPath(value)
        assert any(path.is_relative_to(r) for r in roots), (key, value)


def _commented_mounts(text):
    """container_path of each CONTAINER_MOUNTS entry the example comments out,
    with the comment line just above it."""
    lines = text.splitlines()
    found = {}
    for n, line in enumerate(lines):
        m = re.fullmatch(r'\s*#\s*- container_path: "([^"]+)"', line)
        if m:
            found[m.group(1)] = lines[n - 1].strip()
    return found


def test_the_cos_cache_mount_is_documented_but_off():
    """COS_CACHE_DIR is node-local, but the trainer writes it from inside the
    container, so it needs a mount. The example leaves that mount commented out:
    pyxis fails every container job whose host path is missing, and the example
    does not stream from COS (COS_STREAM is false by default). So the cache must
    be under an active mount or under the commented one, whose comment says
    when to turn it on."""
    site = _site()
    cache = pathlib.PurePosixPath(site["COS_CACHE_DIR"])
    active = [m["container_path"] for m in site["CONTAINER_MOUNTS"]]
    active.append(site["CLUSTER_WORKDIR"])
    if any(cache.is_relative_to(r) for r in active):
        return
    commented = _commented_mounts(_SITE.read_text(encoding="utf-8"))
    (root,) = [r for r in commented if cache.is_relative_to(r)]
    assert "uncomment when COS_STREAM is true" in commented[root], commented[root]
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


def test_setup_script_points_every_recipe_at_the_rendered_environment(tmp_path):
    """scripts/setup-local-space.sh on a copy of the example: every recipe then
    render with every target in the environment it wrote."""
    site = tmp_path / "site.yaml"
    site.write_text(_SITE.read_text(encoding="utf-8"), encoding="utf-8")
    space = tmp_path / "space"
    proc = subprocess.run(
        [
            "bash",
            str(_SETUP),
            "--template",
            str(SLURM_TEMPLATE),
            "--site",
            str(site),
            "--name",
            "pt-test",
            "--space-dir",
            str(space),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "GB_PYTHON": sys.executable,
            "GB_HOME_DIR": str(tmp_path / "gbhome"),
            "GB_ENVIRONMENT": "STANDALONE",
        },
    )
    assert proc.returncode == 0, proc.stderr
    env = space / "overlay/environments/skypilot-local/pt-test/environment.yaml"
    assert yaml.safe_load(env.read_text(encoding="utf-8"))["type"] == "Skypilot"

    for build, cli in _RUN_PARAMS.items():
        text = apply_parameters(
            build.read_text(encoding="utf-8"),
            cli,
            load_layered_params(str(build), [str(site)]),
            str(tmp_path),
        )
        targets = yaml.safe_load(text)["granite.build"]["targets"]
        assert {t["environment_uri"] for t in targets.values()} == {
            "space://environments/skypilot-local/pt-test"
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
