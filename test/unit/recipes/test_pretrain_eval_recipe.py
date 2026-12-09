#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""recipes/pretrain/pretrain-eval -- the eval half, pointed at existing exports.

The eval, roll-up and catalog-check text is the pretraining recipe's own, copied
between marker comments: `gb build start` uploads build.yaml alone, so a recipe
cannot yet ship a shared include (ibm-granite/granite.build#628). The first tests
here hold the copies byte-identical; the rest cover what only this recipe has --
the adopt targets that turn an existing export directory into the binding the
shared block expects.
"""

import ast
import difflib
import pathlib

import pytest
import yaml

from gbcli.services.service_build import get_params_from_file
from gbcli.utils.buildutil import apply_parameters

_REPO = pathlib.Path(__file__).resolve().parents[3]
_PRETRAIN = _REPO / "recipes" / "pretrain"
_TRAIN_BUILD = _PRETRAIN / "pretrain" / "build.yaml"
_BUILD = _PRETRAIN / "pretrain-eval" / "build.yaml"
_PARAMS = _PRETRAIN / "pretrain-eval" / "parameters.yaml"
_SITE = _PRETRAIN / "site.example.yaml"

_SHARED = [
    ("# ─── catalog (shared with pretrain-eval) ───", "# ─── end catalog ───"),
    ("# ─── hf push (shared with pretrain-eval) ───", "# ─── end hf push ───"),
    ("# ─── evals (shared with pretrain-eval) ───", "# ─── end evals ───"),
]


def _block(path, start, end):
    text = path.read_text(encoding="utf-8")
    assert text.count(start) == 1 and text.count(end) == 1, path
    i = text.index(start)
    return text[i : text.index(end, i) + len(end)]


# ─── The copies stay identical ────────────────────────────────────────────────


@pytest.mark.parametrize("start,end", _SHARED, ids=["catalog", "hf-push", "evals"])
def test_the_shared_blocks_are_byte_identical(start, end):
    """One source, two files: a change made to one copy only is this failure. The
    eval block decides what is scored and where the results land, so two versions
    of it would mean a re-score that silently differs from the run it re-scores."""
    left = _block(_TRAIN_BUILD, start, end).splitlines()
    right = _block(_BUILD, start, end).splitlines()
    diff = "\n".join(
        difflib.unified_diff(left, right, "pretrain", "pretrain-eval", lineterm="")
    )
    assert not diff, f"the two copies differ; change both together:\n{diff}"


# ─── Rendering ────────────────────────────────────────────────────────────────


def _layered(tmp_path, *layers):
    merged = {}
    for layer in (_PARAMS, _SITE, *layers):
        merged.update(get_params_from_file(str(layer)))
    return merged


def _render_text(tmp_path, *layers, **params):
    cli = [f"{k}={v}" for k, v in params.items()]
    return apply_parameters(
        _BUILD.read_text(encoding="utf-8"),
        cli,
        _layered(tmp_path, *layers),
        str(tmp_path),
    )


def _render(tmp_path, **params):
    defaults = {
        "RUN_NAME": "e1",
        "EXPORT_DIR": "/shared/pretrain/exp/run1/export",
        "RUNGS": "10000,20000",
    }
    defaults.update(params)
    return yaml.safe_load(_render_text(tmp_path, **defaults))


def _targets(rendered):
    return rendered["granite.build"]["targets"]


def _config(rendered, target):
    (step,) = _targets(rendered)[target]["steps"]
    return step["config"]


def test_the_graph_is_one_adopt_and_one_eval_per_rung(tmp_path):
    rendered = _render(tmp_path)
    assert set(_targets(rendered)) == {
        "export-10000",
        "export-20000",
        "eval-base-core-ck10000",
        "eval-base-core-ck20000",
        "eval-combined",
    }


def test_the_full_rung_runs_the_whole_catalog(tmp_path):
    rendered = _render(tmp_path, RUNGS="10000", FULL_EVAL_RUNGS="10000")
    catalog = yaml.safe_load(_PARAMS.read_text(encoding="utf-8"))["EVAL_CATALOG"]
    assert {t for t in _targets(rendered) if t.startswith("eval-ck")} == set()
    assert {f"eval-{e['name']}-ck10000" for e in catalog} <= set(_targets(rendered))


def test_no_rungs_fails_the_render(tmp_path):
    """A recipe whose only job is scoring rungs must not render to a build that
    scores nothing and reports SUCCESS. The guard is an undefined name whose text
    is the message, so the render raises (StrictUndefined) with it."""
    with pytest.raises(Exception, match="RUNGS_must_name_at_least_one_exported_rung"):
        _render_text(tmp_path, RUN_NAME="e1", EXPORT_DIR="/x", RUNGS="")


def test_a_full_rung_outside_rungs_fails_the_render(tmp_path):
    with pytest.raises(Exception, match="FULL_EVAL_RUNGS_must_name_rungs_of_RUNGS"):
        _render_text(
            tmp_path,
            RUN_NAME="e1",
            EXPORT_DIR="/x",
            RUNGS="10000",
            FULL_EVAL_RUNGS="999",
        )


# ─── The adopt targets ────────────────────────────────────────────────────────


def test_each_adopt_target_publishes_a_run_scoped_symlink(tmp_path):
    """The URI must be this build's own: two builds may not register one artifact
    URI, and re-registering the source export would make the second build report
    SUCCESS with an empty output list while every eval downstream waits forever."""
    rendered = _render(tmp_path, RUN_NAME="e1")
    out = _targets(rendered)["export-10000"]["outputs"]["hf_model"]
    assert out["type"] == "model"
    assert out["uri"].endswith("/e1/models/ckpt_10000/hf")
    assert "/shared/pretrain/exp/run1/export" not in out["uri"]


def test_the_adopt_command_links_the_source_export(tmp_path):
    command = _config(_render(tmp_path), "export-20000")["command_config"]["command"]
    assert "/shared/pretrain/exp/run1/export/ckpt_20000/hf" in command
    assert "ln -sfn" in command


def test_the_adopt_command_refuses_a_half_written_export(tmp_path):
    """A directory with a config and no weights is what a crashed export leaves;
    without this check it surfaces as a vLLM load error in an eval pod, with the
    rung's name nowhere in the message."""
    command = _config(_render(tmp_path), "export-10000")["command_config"]["command"]
    assert "config.json" in command
    assert ".safetensors" in command
    assert command.lstrip().startswith("set -euo pipefail")


def test_the_adopt_targets_cost_one_cpu(tmp_path):
    config = _config(_render(tmp_path), "export-10000")
    assert config["compute_config"]["num_nodes"] == 1
    assert "accelerators" not in config["launcher_config"]["resources"]


def test_the_adopt_targets_have_no_inputs(tmp_path):
    """Nothing in this build produces the export, so there is nothing to bind: the
    ordering edge the evals need is their own binding on hf_model."""
    assert "inputs" not in _targets(_render(tmp_path))["export-10000"]


# ─── The shared half, as rendered here ────────────────────────────────────────


def test_each_eval_reads_its_rung_through_the_binding(tmp_path):
    rendered = _render(tmp_path)
    target = _targets(rendered)["eval-base-core-ck10000"]
    assert target["inputs"]["hf_model"]["binding"] == "export-10000.hf_model"
    assert (
        _config(rendered, "eval-base-core-ck10000")["model_path"]
        == "{{ bindings.hf_model.binding.path }}"
    )


def test_the_roll_up_waits_for_every_eval(tmp_path):
    rendered = _render(tmp_path)
    bound = {
        spec["binding"]
        for spec in _targets(rendered)["eval-combined"]["inputs"].values()
    }
    assert bound == {
        "eval-base-core-ck10000.granite_results",
        "eval-base-core-ck20000.granite_results",
    }


def test_the_eval_context_length_is_the_trained_one(tmp_path):
    """SEQ_LEN is a parameter of this recipe too: vLLM's max_model_len must be what
    the exports were trained at, or prompts are invented or truncated."""
    rendered = _render(tmp_path, SEQ_LEN="4096")
    assert _config(rendered, "eval-base-core-ck10000")["max_model_len"] == 4096


# ─── The site boundary ────────────────────────────────────────────────────────


def test_no_key_is_both_a_site_key_and_a_parameter():
    params = set(yaml.safe_load(_PARAMS.read_text(encoding="utf-8")))
    site = set(yaml.safe_load(_SITE.read_text(encoding="utf-8")))
    both = params & site
    assert not both, sorted(both)


def test_the_shared_eval_knobs_match_the_training_recipe():
    """A catalog or a screen worked out on a ladder has to transfer to a re-score
    unchanged, so the knobs the shared block reads must be spelled the same and
    default the same in both recipes."""
    mine = yaml.safe_load(_PARAMS.read_text(encoding="utf-8"))
    theirs = yaml.safe_load(
        (_PRETRAIN / "pretrain" / "parameters.yaml").read_text(encoding="utf-8")
    )
    for key in (
        "EVAL_CATALOG",
        "SCREEN_EVALS",
        "EVAL_LIMIT",
        "EVAL_MEMORY",
        "REPORT_IMAGE",
        "REPORT_CPUS",
        "REPORT_MEMORY",
        "FULL_EVAL_RUNGS",
        "HF_PUSH_REPO",
    ):
        assert mine[key] == theirs[key], key


# ─── SLURM placement ──────────────────────────────────────────────────────────


# site.example.yaml's partitions overridden with distinctive values, so a partition
# hardcoded in build.yaml (or one that merely matches the example) cannot pass.
_PLACEMENT = {"CPU_PARTITION": "cpu-partition-x", "EVAL_PARTITION": "eval-partition-x"}


def _site_key(key):
    return _PLACEMENT[key]


def _render_placed(tmp_path):
    return _render(tmp_path, HF_PUSH_ORG="example-org", **_PLACEMENT)


def _is_cpu_target(name):
    return name.startswith(("export-", "push-")) or name == "eval-combined"


def test_cpu_targets_run_on_the_cpu_partition_without_the_gpu_constraint(tmp_path):
    rendered = _render_placed(tmp_path)
    cpu = [n for n in _targets(rendered) if _is_cpu_target(n)]
    assert {"export-10000", "export-20000", "eval-combined", "push-evals"} <= set(cpu)
    for name in cpu:
        config = _config(rendered, name)
        assert config["zone"] == _site_key("CPU_PARTITION"), name
        assert config["launcher_config"]["sbatch_options"] == {"constraint": None}, name


def test_evals_run_on_the_eval_partition(tmp_path):
    rendered = _render_placed(tmp_path)
    evals = [
        n for n in _targets(rendered) if n.startswith("eval-") and n != "eval-combined"
    ]
    assert evals
    for name in evals:
        config = _config(rendered, name)
        assert config["zone"] == _site_key("EVAL_PARTITION"), name
        assert "sbatch_options" not in config["launcher_config"], name


def _placement(config):
    """Which of the three placements one target's config is, or None for none."""
    zone = config.get("zone")
    constraint = (
        config["launcher_config"].get("sbatch_options", {}).get("constraint", "unset")
    )
    if zone == _site_key("CPU_PARTITION") and constraint is None:
        return "cpu"
    if zone == _site_key("EVAL_PARTITION"):
        return "eval"
    if "zone" not in config:
        return "train"
    return None


def test_every_target_has_exactly_one_placement(tmp_path):
    """No train target here: the graph is adopt (CPU), evals and the CPU roll-up."""
    rendered = _render_placed(tmp_path)
    seen = set()
    for name in _targets(rendered):
        kind = _placement(_config(rendered, name))
        assert kind is not None, f"{name} matches no placement"
        assert kind == ("cpu" if _is_cpu_target(name) else "eval"), name
        seen.add(kind)
    assert seen == {"cpu", "eval"}


def test_no_target_names_a_launcher_zone(tmp_path):
    """launcher_config.resources.zone would override config.zone."""
    rendered = _render_placed(tmp_path)
    for name in _targets(rendered):
        resources = _config(rendered, name)["launcher_config"].get("resources") or {}
        assert "zone" not in resources, name


# ─── Publishing to Hugging Face ───────────────────────────────────────────────


def test_no_push_target_without_an_org(tmp_path):
    """site.example.yaml's HF_PUSH_ORG is empty, which renders the graph as it was."""
    assert yaml.safe_load(_SITE.read_text(encoding="utf-8"))["HF_PUSH_ORG"] == ""
    assert not [t for t in _targets(_render(tmp_path)) if t.startswith("push-")]


def test_push_evals_publishes_the_roll_up(tmp_path):
    """Only the roll-up: the exports here are another run's, already published (or
    not) by the build that wrote them, so there is no push-N."""
    rendered = _render(tmp_path, RUN_NAME="e1", HF_PUSH_ORG="example-org")
    assert [t for t in _targets(rendered) if t.startswith("push-")] == ["push-evals"]
    target = _targets(rendered)["push-evals"]
    exp = yaml.safe_load(_PARAMS.read_text(encoding="utf-8"))["EXP"]
    assert target["outputs"]["hub_results"] == {
        "uri": f"hf://huggingface.co/datasets/example-org/{exp}-e1-evals/main",
        "type": "dataset",
    }
    assert [s["binding"] for s in target["inputs"].values()] == ["eval-combined.report"]
    command = _config(rendered, "push-evals")["command_config"]["command"]
    report = _targets(rendered)["eval-combined"]["outputs"]["report"]["uri"]
    path = report[len("env://") :]
    assert path.startswith("/")
    assert f"GB_ARTIFACT_ID:hub_results GB_ARTIFACT_PATH:{path}" in command


def test_push_evals_is_pinned_to_the_resource_group(tmp_path):
    rg = "0123456789abcdef01234567"
    rendered = _render(tmp_path, HF_PUSH_ORG="example-org", HF_RESOURCE_GROUP_ID=rg)
    out = _targets(rendered)["push-evals"]["outputs"]["hub_results"]
    assert out["store_push"] == {"config": {"hf": {"resource_group_id": rg}}}


def test_hf_push_repo_overrides_the_repo_name(tmp_path):
    rendered = _render(tmp_path, HF_PUSH_ORG="example-org", HF_PUSH_REPO="my-model")
    assert _targets(rendered)["push-evals"]["outputs"]["hub_results"]["uri"] == (
        "hf://huggingface.co/datasets/example-org/my-model-evals/main"
    )


@pytest.mark.parametrize(
    "params,message",
    [
        ({"HF_PUSH_ORG": "example org"}, "HF_PUSH_ORG_must_be_"),
        (
            {"HF_PUSH_ORG": "example-org", "HF_PUSH_REPO": "my/model"},
            "HF_PUSH_REPO_must_be_",
        ),
    ],
)
def test_a_bad_hub_name_fails_the_render(tmp_path, params, message):
    with pytest.raises(Exception, match=message):
        _render(tmp_path, **params)


# ─── Families ─────────────────────────────────────────────────────────────────

# The steps/eval families that share the granite-evals config contract: each one's
# step template derives its output directory the same way (output_dir.j2). unitxt
# has a different contract and is not one.
_FAMILIES = sorted(
    p.parts[-3]
    for p in (_REPO / "steps" / "eval").glob("*/skypilot/step-template.yaml")
    if "output_dir.j2" in p.read_text(encoding="utf-8")
)
_IMAGES = {f: {"gpu": f"reg/{f}-gpu:1", "cpu": f"reg/{f}-cpu:1"} for f in _FAMILIES}
_RENDER = dict(RUN_NAME="e1", EXPORT_DIR="/x", RUNGS="2")
_BASE_CORE = {
    "name": "base-core",
    "benchmark": "lm-eval",
    "options": "tasks=hellaswag mode=base",
}


def _catalog_layer(tmp_path, entries, images=None, screen=None):
    layer = {
        "EVAL_CATALOG": entries,
        "SCREEN_EVALS": screen or ",".join(e["name"] for e in entries),
    }
    if images is not None:
        layer["EVAL_IMAGES"] = images
    path = tmp_path / "catalog.yaml"
    path.write_text(yaml.safe_dump(layer), encoding="utf-8")
    return path


def test_the_template_knows_every_shared_contract_family():
    """A family added to steps/eval is one the catalog cannot name until the
    template's list has it; one removed would render a target with no step."""
    assert len(_FAMILIES) == 11, _FAMILIES
    block = _block(_BUILD, *_SHARED[0])
    (line,) = [
        ln for ln in block.splitlines() if ln.startswith("<%- set EVAL_FAMILIES = ")
    ]
    listed = ast.literal_eval(line[line.index("[") : line.rindex("]") + 1])
    assert listed == _FAMILIES


def test_an_unknown_family_fails_the_render(tmp_path):
    layer = _catalog_layer(
        tmp_path, [{"name": "x", "family": "unitxt", "benchmark": "y"}], _IMAGES
    )
    with pytest.raises(
        Exception, match="EVAL_CATALOG_family_must_be_a_granite_evals_family"
    ):
        _render_text(tmp_path, layer, **_RENDER)


def test_a_family_without_a_gpu_pin_fails_the_render(tmp_path):
    layer = _catalog_layer(
        tmp_path,
        [{"name": "math", "family": "nemoskills", "benchmark": "aime24"}],
        {"lmeval": {"gpu": "g"}},
    )
    with pytest.raises(
        Exception,
        match="EVAL_IMAGES_must_pin_a_gpu_image_for_every_family_the_catalog_uses",
    ):
        _render_text(tmp_path, layer, **_RENDER)


def test_the_pin_check_covers_entries_no_rung_runs(tmp_path):
    """A rung added to FULL_EVAL_RUNGS weeks into a run must not be what discovers
    a missing pin: every catalog entry is checked, screened or not."""
    layer = _catalog_layer(
        tmp_path,
        [_BASE_CORE, {"name": "math", "family": "nemoskills", "benchmark": "aime24"}],
        {"lmeval": {"gpu": "g"}},
        screen="base-core",
    )
    with pytest.raises(
        Exception,
        match="EVAL_IMAGES_must_pin_a_gpu_image_for_every_family_the_catalog_uses",
    ):
        _render_text(tmp_path, layer, **_RENDER)


def test_split_needs_a_cpu_image(tmp_path):
    layer = _catalog_layer(
        tmp_path, [dict(_BASE_CORE, split=True)], {"lmeval": {"gpu": "g"}}
    )
    with pytest.raises(
        Exception, match="EVAL_CATALOG_split_entries_must_have_a_cpu_image"
    ):
        _render_text(tmp_path, layer, **_RENDER)


def test_an_entry_image_cpu_satisfies_split(tmp_path):
    layer = _catalog_layer(
        tmp_path,
        [dict(_BASE_CORE, split=True, image_cpu="c")],
        {"lmeval": {"gpu": "g"}},
    )
    _render_text(tmp_path, layer, **_RENDER)


def _step_of(rendered, target):
    (step,) = _targets(rendered)[target]["steps"]
    return step


def test_an_unsplit_entry_runs_its_familys_step(tmp_path):
    ns = {
        "name": "ns",
        "family": "nemoskills",
        "benchmark": "nemoskills",
        "options": "benchmark=math-500",
        "dataset": "/d",
        "dataset_revision": "sha256:ab",
    }
    layer = _catalog_layer(tmp_path, [_BASE_CORE, ns], _IMAGES)
    rendered = yaml.safe_load(_render_text(tmp_path, layer, **_RENDER))
    step = _step_of(rendered, "eval-ns-ck2")
    assert step["step_uri"] == "space://steps/eval/nemoskills"
    config = step["config"]
    assert config["image"] == "reg/nemoskills-gpu:1"
    assert config["phase"] == "all"
    assert config["dataset"] == "/d"
    assert config["dataset_revision"] == "sha256:ab"
    step = _step_of(rendered, "eval-base-core-ck2")
    assert step["step_uri"] == "space://steps/eval/lmeval"
    assert step["config"]["image"] == "reg/lmeval-gpu:1"


def test_an_entry_image_overrides_the_family_pin(tmp_path):
    layer = _catalog_layer(tmp_path, [dict(_BASE_CORE, image="reg/other:2")], _IMAGES)
    rendered = yaml.safe_load(_render_text(tmp_path, layer, **_RENDER))
    assert _config(rendered, "eval-base-core-ck2")["image"] == "reg/other:2"


def test_unset_knobs_leave_the_step_defaults(tmp_path):
    """The family steps' defaults are not empty (workers, tool_call_parser): a key
    emitted empty would override them, so an unset knob is no key at all."""
    config = _config(_render(tmp_path, RUNGS="10000"), "eval-base-core-ck10000")
    for key in (
        "workers",
        "tool_call_parser",
        "dataset",
        "dataset_revision",
        "sandbox_cache",
        "skypilot",
    ):
        assert key not in config, key


def test_set_knobs_pass_through(tmp_path):
    entry = dict(
        _BASE_CORE,
        workers=8,
        tool_call_parser="hermes",
        sandbox=True,
        secrets=["EVAL_JUDGE_API_KEY"],
    )
    layer = _catalog_layer(tmp_path, [entry], _IMAGES)
    rendered = yaml.safe_load(_render_text(tmp_path, layer, **_RENDER))
    config = _config(rendered, "eval-base-core-ck2")
    params = _layered(tmp_path)
    assert str(config["workers"]) == "8"
    assert config["tool_call_parser"] == "hermes"
    root = str(params["EVAL_ROOT"]).rstrip("/")
    assert config["sandbox_cache"] == f"{root}/{params['EXP']}/e1/enroot-cache"
    assert config["skypilot"]["secrets"]["secret_names_to_use_as_env_variable"] == [
        {"env_name": "EVAL_JUDGE_API_KEY"}
    ]
