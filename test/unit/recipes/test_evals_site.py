# SPDX-License-Identifier: Apache-2.0

"""recipes/evals/: the eval recipes take where they run from a site file.

The recipes are moving there one family at a time, a change per family under
recipes/evals/<family>/. A family counts as converted once no parameters.yaml
under it defines ENVIRONMENT_URI; a recipe of such a family takes every site
key (the environment, the cluster, the partitions and the GPU model) from a
private site file, whose keys and fake values recipes/evals/site.example.yaml
lists, and no converted recipe's parameters.yaml may define one. The
per-recipe checks below apply to the converted families only, discovered from
the tree as just defined, so converting a family needs no edit to this file;
test_no_family_is_half_converted keeps the move to whole families. The
recipes are rendered the way `gb build start -f <build> --param-file <site>`
renders them: the recipe's parameters.yaml, then the site file, through
gbcli's own loader and renderer.

The GPU targets run on EVAL_PARTITION and EVAL_ACCELERATOR when the site sets them
and on GPU_PARTITION and GPU_ACCELERATOR when it does not, so a site file that
lacks the two EVAL_ keys must serve every converted recipe.

The keys share their names with recipes/distill/site.example.yaml and the SLURM
environment template, so the distill site file must serve these recipes too.
"""

import re

import jinja2
import pytest
import yaml
from jinja2 import meta
from libgbtest.site_template import (
    REPO_ROOT,
    leak_hits,
    render,
    undeclared_keys,
    value_keys,
)

from gbcli.services.service_build import get_params_from_file, load_layered_params
from gbcli.utils.buildutil import apply_parameters

_EVALS = REPO_ROOT / "recipes" / "evals"
_SITE = _EVALS / "site.example.yaml"
_DISTILL_SITE = REPO_ROOT / "recipes" / "distill" / "site.example.yaml"

# The keys the eval recipes read from the site file: where the targets run and
# the GPU model they ask for. Three are optional, and each falls back to a key
# every site has: build-local.yaml's SCORE_REMOTE_HOST to CLUSTER, the GPU
# targets' EVAL_PARTITION to GPU_PARTITION and EVAL_ACCELERATOR to GPU_ACCELERATOR.
_SITE_KEYS = {
    "ENVIRONMENT_URI",
    "CLUSTER",
    "GPU_PARTITION",
    "EVAL_PARTITION",
    "CPU_PARTITION",
    "SCORE_REMOTE_HOST",
    "GPU_ACCELERATOR",
    "EVAL_ACCELERATOR",
}
_OPTIONAL_SITE_KEYS = {"SCORE_REMOTE_HOST", "EVAL_PARTITION", "EVAL_ACCELERATOR"}
_FALLBACK = {"EVAL_PARTITION": "GPU_PARTITION", "EVAL_ACCELERATOR": "GPU_ACCELERATOR"}
# The names these keys had before the site file, which must not come back.
_OLD_KEYS = {"QUEUE", "CPU_QUEUE"}

# ─── Which families the site file serves, discovered from the tree ──────
# A family counts as converted when no parameters.yaml under
# recipes/evals/<family>/ defines ENVIRONMENT_URI. No family is named here,
# so the change that converts one needs no edit to this file.

_FAMILIES = sorted(p.name for p in _EVALS.iterdir() if p.is_dir())


def _defining_parameters(family):
    """The family's parameters.yaml files that still define ENVIRONMENT_URI."""
    return [
        p
        for p in sorted((_EVALS / family).rglob("parameters.yaml"))
        if "ENVIRONMENT_URI" in get_params_from_file(str(p))
    ]


_CONVERTED = [f for f in _FAMILIES if not _defining_parameters(f)]
_CONVERTED_SET = frozenset(_CONVERTED)


def _under_converted_family(path):
    """Is the path under recipes/evals/<family>/ for a converted family?"""
    return path.relative_to(_EVALS).parts[0] in _CONVERTED_SET


_SCORE_LOCAL = _EVALS / "judged" / "multi-challenge" / "skypilot" / "score-local.yaml"
_MULTI_CHALLENGE_LOCAL = (
    _EVALS / "judged" / "multi-challenge" / "skypilot" / "build-local.yaml"
)
_RECIPE_DIRS = sorted(
    d for family in _CONVERTED for d in (_EVALS / family).glob("*/skypilot")
)
_BUILDS = sorted(
    b for family in _CONVERTED for b in (_EVALS / family).glob("*/skypilot/build*.yaml")
)
# score-local.yaml runs only on the gbserver host, so it never takes a site
# file; it is checked, like every recipe, once its family is converted.
_LOCAL_ONLY = [p for p in [_SCORE_LOCAL] if _under_converted_family(p)]
_SITE_BUILDS = [b for b in _BUILDS if b not in _LOCAL_ONLY]


def _rel(path):
    return "none-yet" if path is None else str(path.relative_to(_EVALS))


def _load(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _or_skipped(items, what):
    """The items to parametrise over, or one placeholder param that skips.

    pytest skips an empty parameter set with a reason of its own that does
    not say why: until a family converts there is nothing to check, and the
    placeholder says that instead.
    """
    if items:
        return items
    return [
        pytest.param(
            None,
            marks=pytest.mark.skip(reason=f"no {what} under a converted family yet"),
        )
    ]


def _read_keys(build):
    """Every parameter the build file reads, in a value or a <% %> block."""
    jenv = jinja2.Environment(
        variable_start_string="$${",
        variable_end_string="}",
        block_start_string="<%",
        block_end_string="%>",
    )
    return meta.find_undeclared_variables(jenv.parse(build.read_text(encoding="utf-8")))


def _render(build, tmp_path, sites=(), params=()):
    """`gb build start -f build [--param-file site ...] [--param k=v ...]`'s render."""
    layered = load_layered_params(str(build), [str(s) for s in sites])
    return apply_parameters(
        build.read_text(encoding="utf-8"), list(params), layered, str(tmp_path)
    )


@pytest.fixture(scope="module")
def site_files(tmp_path_factory):
    """The example and distill's site files, plus two derived from the example.

    "minimal" has no EVAL_PARTITION, EVAL_ACCELERATOR, EVAL_QOS or
    SCORE_REMOTE_HOST, and names its GPU partition and model with values the
    example and distill's files do not use. "override" sets both EVAL_ keys, to values that
    differ from GPU_PARTITION and GPU_ACCELERATOR. Every model and partition
    is fake, and distinct, so a recipe that hard-codes one fails a case.
    """
    base = _load(_SITE)
    d = tmp_path_factory.mktemp("sites")
    minimal = {
        k: v
        for k, v in base.items()
        if k
        not in {"EVAL_PARTITION", "EVAL_ACCELERATOR", "EVAL_QOS", "SCORE_REMOTE_HOST"}
    }
    minimal.update(GPU_PARTITION="gpu-main", GPU_ACCELERATOR="FAKEGPU-A")
    override = dict(
        base,
        EVAL_PARTITION="gpu-evals",
        EVAL_ACCELERATOR="FAKEGPU-B",
        GPU_ACCELERATOR="FAKEGPU-A",
    )
    files = {"evals": _SITE, "distill": _DISTILL_SITE}
    for name, values in (("minimal", minimal), ("override", override)):
        files[name] = d / f"{name}.yaml"
        files[name].write_text(yaml.safe_dump(values), encoding="utf-8")
    return files


def test_the_globs_see_every_recipe():
    """The parametrisations cover every recipe of the converted families.

    The floors run on the unfiltered tree, converted families or not:
    without them, a discovery bug that called every family unconverted
    would empty the per-recipe parametrisations, and every check below
    would skip and stay green. Every directory under recipes/evals/ holds
    recipes, so the family discovery cannot miss a family, and the family
    set equals the directories that hold one, so a misnamed family cannot
    drop out of it. The per-recipe lists, recomputed here from the whole
    tree, then hold every recipe and build file of the converted families.
    The two files this module names by hand exist in every state.
    """
    every = sorted(_EVALS.glob("*/*/skypilot"))
    every_build = sorted(_EVALS.glob("*/*/skypilot/build*.yaml"))
    assert len(every) >= 70
    assert len(every_build) > len(every)
    assert set(_FAMILIES) == {d.relative_to(_EVALS).parts[0] for d in every}
    assert _RECIPE_DIRS == [d for d in every if _under_converted_family(d)]
    assert _BUILDS == [b for b in every_build if _under_converted_family(b)]
    assert all(list(d.glob("build*.yaml")) for d in _RECIPE_DIRS)
    assert all(p.is_file() for p in [_SCORE_LOCAL, _MULTI_CHALLENGE_LOCAL])


def _conversion_id(family):
    state = "converted" if family in _CONVERTED_SET else "unconverted"
    return f"{family}-{state}"


@pytest.mark.parametrize("family", _FAMILIES, ids=_conversion_id)
def test_no_family_is_half_converted(family):
    """The move to the site file is made one whole family at a time.

    A family counts as converted when none of its parameters.yaml defines
    ENVIRONMENT_URI, and as not converted while they all do. A family with
    some of each would count as not converted, and the recipes of it that
    already take the site file would ship with nothing reading them.
    """
    every = sorted((_EVALS / family).rglob("parameters.yaml"))
    holding = _defining_parameters(family)
    assert holding in ([], every), (
        f"{family} is half-converted: {[_rel(p) for p in holding]} still define "
        f"ENVIRONMENT_URI, {[_rel(p) for p in every if p not in holding]} do not"
    )


def test_example_site_is_a_flat_mapping():
    site = _load(_SITE)
    assert isinstance(site, dict)
    for key in site:
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*", key), key


def test_example_site_has_every_recipe_and_template_key():
    site = set(_load(_SITE))
    needed = _SITE_KEYS | value_keys() | undeclared_keys()
    assert needed <= site, sorted(needed - site)


def test_example_site_leaves_the_optional_eval_keys_empty():
    site = _load(_SITE)
    assert site["GPU_PARTITION"] and site["GPU_ACCELERATOR"]
    assert site["EVAL_PARTITION"] == "" and site["EVAL_ACCELERATOR"] == ""


def test_distill_site_has_every_required_recipe_key():
    site = set(_load(_DISTILL_SITE))
    required = _SITE_KEYS - _OPTIONAL_SITE_KEYS
    assert required <= site, sorted(required - site)


@pytest.mark.parametrize("name", ["evals", "minimal", "override"])
def test_template_renders_from_the_site_files(name, site_files, tmp_path):
    out = tmp_path / "rendered.yaml"
    proc = render(site_files[name], out)
    assert proc.returncode == 0, proc.stderr
    text = out.read_text(encoding="utf-8")
    assert "$${" not in text and "<%" not in text
    assert yaml.safe_load(text)["config"]["cluster"] == _load(_SITE)["CLUSTER"]


@pytest.mark.parametrize("recipe", _or_skipped(_RECIPE_DIRS, "recipe"), ids=_rel)
def test_parameters_yaml_defines_no_site_key(recipe):
    params = set(get_params_from_file(str(recipe / "parameters.yaml")))
    assert not params & (_SITE_KEYS | _OLD_KEYS), sorted(
        params & (_SITE_KEYS | _OLD_KEYS)
    )


@pytest.mark.parametrize("name", ["evals", "distill", "minimal", "override"])
@pytest.mark.parametrize("build", _or_skipped(_BUILDS, "build file"), ids=_rel)
def test_recipe_renders_with_the_site_file(build, name, site_files, tmp_path):
    site = site_files[name]
    text = _render(build, tmp_path, sites=[site])
    assert "$${" not in text and "<%" not in text
    values = _load(site)
    # What the GPU targets must get: the EVAL_ key when the site sets it, else its fallback.
    partition = values.get("EVAL_PARTITION") or values["GPU_PARTITION"]
    accelerator = values.get("EVAL_ACCELERATOR") or values["GPU_ACCELERATOR"]
    targets = yaml.safe_load(text)["granite.build"]["targets"]
    assert targets
    for tname, target in targets.items():
        if target["environment_uri"] in (
            "space://environments/bash",
            "space://environments/docker",
        ):
            continue
        assert target["environment_uri"] == values["ENVIRONMENT_URI"], tname
        for step in target["steps"]:
            res = step["config"]["launcher_config"]["resources"]
            assert res["cluster"] == values["CLUSTER"], tname
            # A GPU target runs on the eval lane, a CPU-only one on the CPU partition.
            gpu = "accelerators" in res
            assert res["zone"] == (partition if gpu else values["CPU_PARTITION"]), tname
            if gpu:
                model, _, count = res["accelerators"].partition(":")
                assert model == accelerator, tname
                assert count.isdigit(), tname
            # The template pins the GPU constraint env-wide: a CPU-only target must
            # clear it (null drops the directive), a GPU target must keep it.
            over = step["config"]["launcher_config"].get("sbatch_options", {})
            if gpu:
                assert "constraint" not in over, tname
            else:
                assert over.get("constraint", "unset") is None, tname


def test_the_derived_site_files_tell_the_lanes_apart(site_files):
    """The cases above only catch a wrong key if the keys' values differ."""
    for name in ("minimal", "override"):
        v = _load(site_files[name])
        assert len({v["GPU_PARTITION"], v["CPU_PARTITION"]}) == 2
        assert v["GPU_ACCELERATOR"] not in {"A100", "H200"}
    assert "EVAL_PARTITION" not in _load(site_files["minimal"])
    assert "EVAL_ACCELERATOR" not in _load(site_files["minimal"])
    o = _load(site_files["override"])
    assert o["EVAL_PARTITION"] not in {o["GPU_PARTITION"], o["CPU_PARTITION"]}
    assert o["EVAL_ACCELERATOR"] != o["GPU_ACCELERATOR"]


@pytest.mark.parametrize("build", _or_skipped(_SITE_BUILDS, "build file"), ids=_rel)
def test_gpu_targets_name_the_eval_keys_with_their_fallbacks(build):
    """The recipe text itself: no literal model or partition, no bare EVAL_ key."""
    text = build.read_text(encoding="utf-8")
    for key, fallback in _FALLBACK.items():
        reads = re.findall(rf"\$\${{\s*{key}\b[^}}]*}}", text)
        assert reads, f"reads no {key}"
        assert all(
            r == f"$${{{key} | default({fallback}, true)}}" for r in reads
        ), reads
    for line in text.splitlines():
        if line.strip().startswith("accelerators:"):
            assert re.fullmatch(
                r'accelerators: "\$\${EVAL_ACCELERATOR[^"]*}:[^"]+"', line.strip()
            )


@pytest.mark.parametrize("build", _or_skipped(_SITE_BUILDS, "build file"), ids=_rel)
def test_recipe_needs_a_site_file(build, tmp_path):
    """Without --param-file the render fails, and only for want of site keys."""
    params = set(get_params_from_file(str(build.parent / "parameters.yaml")))
    missing = _read_keys(build) - params
    assert missing - _OPTIONAL_SITE_KEYS, "reads no site key"
    assert missing <= _SITE_KEYS, sorted(missing - _SITE_KEYS)
    with pytest.raises(jinja2.UndefinedError) as e:
        _render(build, tmp_path)
    assert re.search(rf"'({'|'.join(sorted(_SITE_KEYS))})' is undefined", str(e.value))


@pytest.mark.parametrize(
    "build", _or_skipped(_LOCAL_ONLY, "score-local recipe"), ids=_rel
)
def test_local_only_recipe_reads_no_site_key(build, tmp_path):
    """score-local.yaml runs only on the gbserver host, so it needs no site file."""
    assert not _read_keys(build) & (_SITE_KEYS | _OLD_KEYS)
    assert "$${" not in _render(build, tmp_path)


def _fetch_host(tmp_path, sites, params=()):
    rendered = yaml.safe_load(
        _render(_MULTI_CHALLENGE_LOCAL, tmp_path, sites=sites, params=params)
    )
    command = rendered["granite.build"]["targets"]["multi-challenge-fetch"]["steps"][0][
        "config"
    ]["command_config"]["command"]
    (host,) = re.findall(r'"([^"\s]+):\$SRC_DIR"', command)
    return host


# Both checks below read build-local.yaml's fetch host, a site key with a
# CLUSTER fallback the recipe has only once its family converts.
_SCORE_HOST_TAKES_SITE = _under_converted_family(_MULTI_CHALLENGE_LOCAL)


@pytest.mark.skipif(
    not _SCORE_HOST_TAKES_SITE,
    reason="the multi-challenge recipe does not take the site file yet",
)
@pytest.mark.parametrize("site", [_SITE, _DISTILL_SITE], ids=["evals", "distill"])
def test_score_remote_host_defaults_to_cluster(site, tmp_path):
    assert _fetch_host(tmp_path, [site]) == _load(site)["CLUSTER"]


@pytest.mark.skipif(
    not _SCORE_HOST_TAKES_SITE,
    reason="the multi-challenge recipe does not take the site file yet",
)
def test_score_remote_host_overrides_cluster(tmp_path):
    host = _fetch_host(tmp_path, [_SITE], ["SCORE_REMOTE_HOST=login.example.org"])
    assert host == "login.example.org"


def test_no_site_specific_tokens_under_recipes_evals():
    """No file this check reads names one site's infrastructure.

    The shared files under recipes/evals/ and everything under a converted
    family are ported, so they carry no site's names; a family not yet
    converted still carries its own, which leave with it when it converts.
    """
    files = sorted(p for p in _EVALS.iterdir() if p.is_file())
    for family in _CONVERTED:
        files += sorted(p for p in (_EVALS / family).rglob("*") if p.is_file())
    assert _SITE in files
    hits = leak_hits(files)
    assert not hits, "\n".join(hits)
