#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""recipes/distill/distill: one distillation recipe, three lambda modes, a smoke layer.

The recipe is rendered the way `gb build start` renders it, through
gbcli.utils.buildutil.apply_parameters, with its parameters layered: the recipe's
parameters.yaml, then a site file (here site.example.yaml), then optionally
smoke.yaml, then --param overrides. Most of what is asserted is agreement between
values a person would otherwise keep in step by hand: the lambda mode and the
rollout server, the ladder and the trainer's save grid, the recipe's config keys
and the steps' schemas.
"""

import ast
import copy
import functools
import pathlib
import re
import sys
import types

import jinja2
import pytest
import yaml
from jinja2 import meta

from gbcli.services.service_build import get_params_from_file
from gbcli.utils.buildutil import apply_parameters

_REPO = pathlib.Path(__file__).resolve().parents[3]
_DISTILL = _REPO / "recipes" / "distill"
_RECIPE = _DISTILL / "distill"
_BUILD = _RECIPE / "build.yaml"
_PARAMS = _RECIPE / "parameters.yaml"
_SMOKE = _RECIPE / "smoke.yaml"
_SITE = _DISTILL / "site.example.yaml"
# The eval catalog layer the benchmark evals read: the post-training recipes' own.
_CATALOG = _REPO / "recipes" / "post-training" / "eval-catalog.yaml"
_RESULTS_PY = _REPO / "recipes" / "post-training" / "results.py"
_STEPS = _REPO / "steps"
_SKYPILOT_STEPS = (
    _REPO / "configurations" / "assets" / "environments" / "skypilot" / "steps"
)

_MODES = ("off-policy", "ramp", "on-policy")

# step_uri -> the file whose `config` is that step's schema.
_STEP_SCHEMAS = {
    "space://steps/train/distill/data-mixture": _STEPS
    / "train/distill/data-mixture/skypilot/step-template.yaml",
    "space://steps/train/distill/data-prep": _STEPS
    / "train/distill/data-prep/skypilot/step-template.yaml",
    "space://steps/train/distill/data-validate": _STEPS
    / "train/distill/data-validate/skypilot/step-template.yaml",
    "space://steps/train/distill/tokenizer-align": _STEPS
    / "train/distill/tokenizer-align/skypilot/step-template.yaml",
    "space://steps/train/distill/student-sft": _STEPS
    / "train/distill/student-sft/skypilot/step-template.yaml",
    "space://steps/train/distill/student-rollout-generator": _STEPS
    / "train/distill/student-rollout-generator/skypilot/step-template.yaml",
    "space://steps/train/distill/logit-distill": _STEPS
    / "train/distill/logit-distill/skypilot/step-template.yaml",
    "space://steps/train/distill/teacher-divergence": _STEPS
    / "train/distill/teacher-divergence/skypilot/step-template.yaml",
    "space://steps/train/distill/repetition-check": _STEPS
    / "train/distill/repetition-check/skypilot/step-template.yaml",
    "space://steps/aux/hf-export": _STEPS / "aux/hf-export/skypilot/step-template.yaml",
    "space://steps/skypilot-teardown": _SKYPILOT_STEPS / "skypilot-teardown/step.yaml",
    "space://steps/command": _REPO
    / "src/gbserver/builtins/steps/skypilot/command/step.yaml",
    # The eval families the catalog layer's entries name.
    **{
        f"space://steps/eval/{fam}": _SKYPILOT_STEPS / f"eval/{fam}/step.yaml"
        for fam in ("bfcl", "judged", "lmeval", "nemoskills", "olmes", "unitxt")
    },
}
# The family step of a catalog entry, as build.yaml spells it before rendering.
_FAMILY_URI = "space://steps/eval/$${fam}"

# Top-level step config keys every SkyPilot step reads through the shared monitor or
# the launcher, not through its own schema.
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


# ─── Rendering ────────────────────────────────────────────────────────────────


# libyaml's loader when PyYAML has it: the grid parses a rendered build per case.
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


@functools.cache
def _layered_cached(layers):
    """load_layered_params for ``layers``, read once per run.

    The layers are committed recipe files, unchanged during a run, and parsing them
    is a large part of each render; use ``_layered``, which copies the result.

    :param layers: tuple of parameter-file paths, in layering order.
    :returns: the merged parameters.
    """
    from gbcli.services.service_build import load_layered_params

    return load_layered_params(str(_BUILD), [str(l) for l in layers])


def _layered(*layers):
    """Merge parameter files in order, later layers replacing a key whole.

    The same loader `gb build start` uses (load_layered_params, from the
    layered --param-file work, ibm-granite/granite.build#663), so the tests
    exercise the recipe exactly as the CLI layers it; --param overrides are
    applied after this by apply_parameters. Returns a fresh copy of a cached
    load (``_layered_cached``): apply_parameters updates the dict it is given.
    """
    return copy.deepcopy(_layered_cached(layers))


@functools.cache
def _build_text():
    """The recipe's build.yaml text, read once per run.

    :returns: the text of recipes/distill/distill/build.yaml.
    """
    return _BUILD.read_text(encoding="utf-8")


def _render_text(tmp_path, *layers, **params):
    """Render with the site file and the given extra layers; params arrive as
    strings, exactly as `--param KEY=VALUE` delivers them. RUN_NAME is required
    by the recipe (the mem:// URIs collide without it), so a test that does not
    care gets a default; the refusal itself is tested separately."""
    params.setdefault("RUN_NAME", "test-run")
    cli = [f"{k}={v}" for k, v in params.items()]
    return apply_parameters(_build_text(), cli, _layered(_SITE, *layers), str(tmp_path))


def _render(tmp_path, *layers, **params):
    return yaml.load(_render_text(tmp_path, *layers, **params), Loader=_YAML_LOADER)


def _targets(rendered):
    return rendered["granite.build"]["targets"]


def _step(rendered, target):
    (step,) = _targets(rendered)[target]["steps"]
    return step


def _config(rendered, target):
    return _step(rendered, target)["config"]


def _gold(rendered):
    return _config(rendered, "train")["gold_config"]


def _yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _ladder(params):
    return [int(n) for n in str(params["CKPT_LADDER"]).replace(" ", "").split(",")]


# ─── Every mode renders ───────────────────────────────────────────────────────


@pytest.mark.parametrize("smoke", [False, True], ids=["full", "smoke"])
@pytest.mark.parametrize("mode", _MODES)
def test_every_mode_renders(tmp_path, mode, smoke):
    layers = (_SMOKE,) if smoke else ()
    text = _render_text(tmp_path, *layers, RUN_NAME="t", LMBDA_MODE=mode)
    assert "$${" not in text and "<%" not in text
    rendered = yaml.safe_load(text)
    assert isinstance(_targets(rendered), dict)


def test_defaults_are_off_policy():
    assert _layered()["LMBDA_MODE"] == "off-policy"


# ─── LMBDA_MODE ───────────────────────────────────────────────────────────────


def test_off_policy(tmp_path):
    rendered = _render(tmp_path, LMBDA_MODE="off-policy")
    targets = _targets(rendered)
    assert "rollout-server" not in targets
    assert "teardown" not in targets
    gold = _gold(rendered)
    assert gold["lmbda"] == 0.0
    assert gold["vllm_num_servers"] == 0
    assert "vllm" not in targets["train"]["inputs"]
    # The on-policy-only keys the renderer refuses off-policy stay unrendered.
    for key in ("lmbda_schedule", "min_completion_length", "lmbda_ramp_steps"):
        assert key not in gold


def test_ramp(tmp_path):
    rendered = _render(tmp_path, LMBDA_MODE="ramp")
    targets = _targets(rendered)
    assert "rollout-server" in targets and "teardown" in targets
    gold = _gold(rendered)
    assert gold["lmbda"] == 1.0
    assert gold["lmbda_schedule"] == "linear"
    assert gold["lmbda_init"] == 0.0
    assert "lmbda_ramp_start_step" in gold and "lmbda_ramp_steps" in gold
    assert targets["train"]["inputs"]["vllm"] == {"binding": "rollout-server.vllm_url"}


def test_on_policy(tmp_path):
    rendered = _render(tmp_path, LMBDA_MODE="on-policy")
    targets = _targets(rendered)
    assert "rollout-server" in targets and "teardown" in targets
    gold = _gold(rendered)
    assert gold["lmbda"] == 1.0
    assert gold["lmbda_schedule"] == "constant"
    # The renderer refuses the ramp window under a constant schedule.
    assert "lmbda_ramp_steps" not in gold
    assert "vllm" in targets["train"]["inputs"]


def test_fractional_lmbda_needs_the_server(tmp_path):
    rendered = _render(tmp_path, LMBDA_MODE="on-policy", LMBDA="0.5")
    targets = _targets(rendered)
    assert "rollout-server" in targets and "teardown" in targets
    gold = _gold(rendered)
    assert gold["lmbda"] == 0.5
    assert gold["lmbda_schedule"] == "constant"


def test_fractional_lmbda_ends_the_ramp(tmp_path):
    gold = _gold(_render(tmp_path, LMBDA_MODE="ramp", LMBDA="0.75"))
    assert (gold["lmbda"], gold["lmbda_schedule"]) == (0.75, "linear")


@pytest.mark.parametrize(
    "params, needle",
    [
        ({"LMBDA_MODE": "onpolicy"}, "LMBDA_MODE"),
        ({"LMBDA_MODE": ""}, "LMBDA_MODE"),
        ({"LMBDA_MODE": "off-policy", "LMBDA": "0.5"}, "LMBDA_MODE"),
        ({"LMBDA_MODE": "on-policy", "LMBDA": "0"}, "LMBDA"),
        ({"LMBDA_MODE": "on-policy", "LMBDA": "1.5"}, "LMBDA"),
    ],
)
def test_bad_lambda_settings_fail_to_render(tmp_path, params, needle):
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params)
    assert needle in str(err.value)


def test_an_empty_run_name_is_refused(tmp_path):
    """RUN_NAME is required, not defaulted: the rollout server's mem:// URIs and
    every output path hang off it, so two builds on one default would collide
    where gbserver refuses artifact re-registration."""
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, RUN_NAME="")
    assert "RUN_NAME_must_be_set" in str(err.value)


@pytest.mark.parametrize(
    "params, needle",
    [
        ({"LMBDA_MODE": "off-policy", "MIN_COMPLETION_LENGTH": "16"}, "MIN_COMPLETION"),
        ({"LMBDA_MODE": "off-policy", "LMBDA_RAMP_START_STEP": "100"}, "LMBDA_RAMP"),
        ({"LMBDA_MODE": "off-policy", "LMBDA_RAMP_STEPS": "100"}, "LMBDA_RAMP"),
        ({"LMBDA_MODE": "on-policy", "LMBDA_RAMP_START_STEP": "100"}, "LMBDA_RAMP"),
        ({"LMBDA_MODE": "on-policy", "LMBDA_RAMP_STEPS": "100"}, "LMBDA_RAMP"),
    ],
)
def test_settings_a_mode_would_drop_fail_to_render(tmp_path, params, needle):
    """A key the mode does not render would otherwise be silently ignored."""
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params)
    assert needle in str(err.value)


@pytest.mark.parametrize("mode", _MODES)
def test_zero_and_empty_drop_settings_render(tmp_path, mode):
    """0 is never a setting the mode drops, and empty is the floor's default."""
    _render(
        tmp_path,
        LMBDA_MODE=mode,
        MIN_COMPLETION_LENGTH="0",
        LMBDA_RAMP_START_STEP="0",
        LMBDA_RAMP_STEPS="0",
    )
    _render(tmp_path, LMBDA_MODE=mode, MIN_COMPLETION_LENGTH="")


@pytest.mark.parametrize("mode", _MODES)
@pytest.mark.parametrize("lmo", [None, "false"], ids=["unset", "false"])
def test_uld_without_last_message_only_fails_to_render(tmp_path, mode, lmo):
    """ULD's teacher is the last assistant turn alone, so with LAST_MESSAGE_ONLY false no
    multi-turn row aligns and the run trains at zero gradient. Refused before
    submission, naming the parameter, rather than at launch on a held allocation."""
    params = {"LMBDA_MODE": mode, "LOSS_ARM": "uld"}
    if lmo is not None:
        params["LAST_MESSAGE_ONLY"] = lmo
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params)
    assert "LAST_MESSAGE_ONLY_must_be_true_when_LOSS_ARM_is_uld" in str(err.value)


@pytest.mark.parametrize("mode", _MODES)
def test_uld_with_last_message_only_reaches_the_step(tmp_path, mode):
    """Off-policy the recipe passes the key only for uld, since the step emits it
    off-policy for that arm alone; on-policy its usual block carries it. Once either way.
    """
    text = _render_text(
        tmp_path, LMBDA_MODE=mode, LOSS_ARM="uld", LAST_MESSAGE_ONLY="true"
    )
    gold = _gold(yaml.safe_load(text))
    assert gold["loss_arm"] == "uld"
    assert gold["last_message_only"] is True
    assert text.count("last_message_only:") == 1


@pytest.mark.parametrize(
    "sopd",
    [{"LOSS_ARM": "sampled_opd"}, {"USE_SAMPLED_OPD_LOSS": "true"}],
    ids=["arm", "switch"],
)
@pytest.mark.parametrize("lmo", [None, "false"], ids=["unset", "false"])
def test_sampled_opd_without_last_message_only_fails_to_render(tmp_path, sopd, lmo):
    """The same requirement, with the same render-time refusal, as uld: the step's
    renderer and CustomGOLDConfig both refuse the sampled-OPD loss without it."""
    params = {"LMBDA_MODE": "on-policy", **sopd}
    if lmo is not None:
        params["LAST_MESSAGE_ONLY"] = lmo
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params)
    assert "LAST_MESSAGE_ONLY_must_be_true_for_the_sampled_OPD_loss" in str(err.value)


@pytest.mark.parametrize(
    "sopd",
    [{"LOSS_ARM": "sampled_opd"}, {"USE_SAMPLED_OPD_LOSS": "true"}],
    ids=["arm", "switch"],
)
def test_sampled_opd_with_last_message_only_renders(tmp_path, sopd):
    gold = _gold(
        _render(tmp_path, LMBDA_MODE="on-policy", LAST_MESSAGE_ONLY="true", **sopd)
    )
    assert gold["last_message_only"] is True


def test_other_arms_pass_no_last_message_only_off_policy(tmp_path):
    for arm in ("", "jsd", "ce"):
        assert "last_message_only" not in _gold(
            _render(tmp_path, LMBDA_MODE="off-policy", LOSS_ARM=arm)
        )


@pytest.mark.parametrize(
    "sopd",
    [{"LOSS_ARM": "sampled_opd"}, {"USE_SAMPLED_OPD_LOSS": "true"}],
    ids=["arm", "switch"],
)
def test_sampled_opd_off_policy_fails_to_render(tmp_path, sopd):
    """Off-policy the recipe passes use_sampled_opd_loss nowhere (only its on-policy
    block carries it), so the switch was dropped and the run trained plain JSD while
    its parameters asked for the sampled-OPD loss. The arm reached the step, whose
    renderer refuses it, but only once the allocation is up. Both are refused before
    submission, with LAST_MESSAGE_ONLY set so that refusal is not the one that fires."""
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(
            tmp_path, LMBDA_MODE="off-policy", LAST_MESSAGE_ONLY="true", **sopd
        )
    assert "LMBDA_MODE_must_be_on_policy_for_the_sampled_OPD_loss" in str(err.value)


@pytest.mark.parametrize(
    "sopd",
    [{"LOSS_ARM": "sampled_opd"}, {"USE_SAMPLED_OPD_LOSS": "true"}],
    ids=["arm", "switch"],
)
def test_sampled_opd_with_lmbda_other_than_1_fails_to_render(tmp_path, sopd):
    """CustomGOLDConfig requires lmbda 1.0 for the sampled-OPD loss. The switch form
    passed the recipe and the step's renderer and failed at trainer start, the arm form
    at the step's renderer, both once the allocation was up."""
    params = dict(LMBDA_MODE="on-policy", LMBDA="0.5", LAST_MESSAGE_ONLY="true", **sopd)
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params)
    assert "LMBDA_must_be_1_for_the_sampled_OPD_loss" in str(err.value)
    # An explicit 1 is the loss's own value: it renders, and the step's renderer takes it.
    rendered = _render(tmp_path, **dict(params, LMBDA="1"))
    assert _gold(rendered)["lmbda"] == 1.0
    cfg = _logit_distill_renders(tmp_path, rendered)
    assert cfg["use_sampled_opd_loss"] is True and cfg["lmbda"] == 1.0


@pytest.mark.parametrize(
    "sopd",
    [{"LOSS_ARM": "sampled_opd"}, {"USE_SAMPLED_OPD_LOSS": "true"}],
    ids=["arm", "switch"],
)
@pytest.mark.parametrize("lmbda", [None, "1", "0.5"], ids=["unset", "1", "0.5"])
def test_sampled_opd_under_a_ramp_fails_to_render(tmp_path, sopd, lmbda):
    """#793: LMBDA_MODE ramp renders lmbda_schedule linear from lmbda_init 0.0, so its L
    of 1.0 passed the lmbda check, and the run drew corpus batches until the ramp's end,
    which the sampled-OPD loss scores as if the student had sampled them. Refused before
    submission whatever LMBDA is; the step's renderer and CustomGOLDConfig refuse it too.
    """
    params = dict(LMBDA_MODE="ramp", LAST_MESSAGE_ONLY="true", **sopd)
    if lmbda is not None:
        params["LMBDA"] = lmbda
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params)
    assert "LMBDA_MODE_must_be_on_policy_for_the_sampled_OPD_loss" in str(err.value)


def _gate_args(*extra):
    """The renderer's own parser over a minimal on-policy command line, as the step's run
    block would pass it, plus ``extra``."""
    return _RGC._parse_args(
        [
            "--output",
            "/dev/null",
            "--total-nodes",
            "2",
            "--model-name-or-path",
            "student",
            "--teacher-model-name-or-path",
            "teacher",
            "--dataset-name",
            "corpus",
            "--vllm-num-servers",
            "1",
            "--last-message-only",
            "true",
            *extra,
        ]
    )


_RAMP = ["--lmbda-schedule", "linear"]


@pytest.mark.parametrize(
    "gate, extra, lmbda, init, refusal",
    [
        (
            "arm",
            ["--loss-arm", "sampled_opd", "--use-sampled-opd-loss", "true"],
            "1.0",
            "0.0",
            r"loss_arm='sampled_opd' requires lmbda=1.0 at every step",
        ),
        (
            "switch",
            ["--use-sampled-opd-loss", "true"],
            "1.0",
            "0.0",
            r"use_sampled_opd_loss requires lmbda 1.0 at every step",
        ),
        (
            "ce",
            ["--loss-arm", "ce"],
            "0.0",
            "0.5",
            r"loss_arm='ce' requires lmbda=0.0 at every step",
        ),
    ],
    ids=["arm", "switch", "ce"],
)
@pytest.mark.parametrize("moves", [True, False], ids=["moving-ramp", "still-ramp"])
def test_the_renderer_gates_judge_a_linear_schedule_by_value(
    gate, extra, lmbda, init, refusal, moves
):
    """#793, in CI (which runs only this tree, not the step's own tests): the step's
    renderer needs lmbda at the required value at every step for the sampled-OPD arm, the
    switch and ce. A ramp that moves is refused, one whose lmbda_init equals lmbda passes
    the gate (ce 0 -> 0 included: it never generates)."""
    args = _gate_args(
        *extra, *_RAMP, "--lmbda", lmbda, "--lmbda-init", init if moves else lmbda
    )
    if moves:
        with pytest.raises(ValueError, match=refusal):
            _RGC.build_config(args)
        return
    cfg = _RGC.build_config(args)
    assert cfg["lmbda_schedule"] == "linear" and cfg["lmbda"] == float(lmbda)


@pytest.mark.parametrize(
    "sopd",
    [{"LOSS_ARM": "sampled_opd"}, {"USE_SAMPLED_OPD_LOSS": "true"}],
    ids=["arm", "switch"],
)
def test_sampled_opd_with_the_fused_liger_jsd_fails_to_render(tmp_path, sopd):
    """CustomGOLDConfig refuses use_sampled_opd_loss with use_liger_fused_jsd; the step's
    renderer refuses both forms at launch."""
    params = dict(
        LMBDA_MODE="on-policy", LAST_MESSAGE_ONLY="true", USE_LIGER_FUSED_JSD="true"
    )
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params, **sopd)
    assert "USE_LIGER_FUSED_JSD_must_be_false_for_the_sampled_OPD_loss" in str(
        err.value
    )


@pytest.mark.parametrize(
    "params",
    [
        {"LMBDA_MODE": "off-policy"},
        {"LMBDA_MODE": "on-policy"},
        {"LMBDA_MODE": "ramp"},
        {"LMBDA_MODE": "off-policy", "LOSS_ARM": "uld", "LAST_MESSAGE_ONLY": "true"},
        {"LMBDA_MODE": "on-policy", "LOSS_ARM": "uld", "LAST_MESSAGE_ONLY": "true"},
        {
            "LMBDA_MODE": "on-policy",
            "LOSS_ARM": "sampled_opd",
            "LAST_MESSAGE_ONLY": "true",
        },
        {
            "LMBDA_MODE": "on-policy",
            "USE_SAMPLED_OPD_LOSS": "true",
            "LAST_MESSAGE_ONLY": "true",
        },
        {"LMBDA_MODE": "off-policy", "LOSS_ARM": "jsd"},
        {"LMBDA_MODE": "off-policy", "LOSS_ARM": "kl_interpolation"},
        {"LMBDA_MODE": "off-policy", "LOSS_ARM": "liger_fused_jsd"},
        {"LMBDA_MODE": "on-policy", "LOSS_ARM": "liger_fused_kl_interpolation"},
        {"LMBDA_MODE": "ramp", "LOSS_ARM": "distillm2"},
        {"LMBDA_MODE": "ramp", "LOSS_ARM": "distillm2_like"},
        {
            "LMBDA_MODE": "on-policy",
            "LMBDA": "0.5",
            "LOSS_ARM": "reversed_distillm2_like",
        },
        {"LMBDA_MODE": "off-policy", "LOSS_ARM": "ce"},
        {"LMBDA_MODE": "off-policy", "LOSS_ARM": " ULD ", "LAST_MESSAGE_ONLY": "true"},
    ],
    ids=lambda p: ",".join(
        f"{k}={v}" for k, v in p.items() if k != "LAST_MESSAGE_ONLY"
    ),
)
def test_what_the_recipe_renders_the_step_renderer_accepts(tmp_path, params):
    """End to end: the recipe's train target, through the logit-distill step's own
    template and render_gold_config.py, renders a gold config. One config every arm
    runs with, so the grid below cannot pass by the recipe refusing an arm outright.
    LOSS_ARM=sampled_opd once died at launch: the recipe passed use_sampled_opd_loss
    false beside it, which the renderer refuses."""
    cfg = _logit_distill_renders(tmp_path, _render(tmp_path, **params))
    if params.get("LOSS_ARM") == "sampled_opd" or "USE_SAMPLED_OPD_LOSS" in params:
        assert cfg["use_sampled_opd_loss"] is True


@pytest.mark.parametrize(
    "params, refusal",
    [
        (
            dict(LOSS_ARM="uld", USE_SAMPLED_OPD_LOSS="true", LMBDA_MODE="on-policy"),
            "USE_SAMPLED_OPD_LOSS_must_be_false_beside_a_LOSS_ARM_other_than_sampled_opd",
        ),
        (
            dict(LOSS_ARM="jsd", USE_SAMPLED_OPD_LOSS="true", LMBDA_MODE="on-policy"),
            "USE_SAMPLED_OPD_LOSS_must_be_false_beside_a_LOSS_ARM_other_than_sampled_opd",
        ),
        (
            dict(LOSS_ARM="uld", USE_LIGER_FUSED_JSD="true", LMBDA_MODE="off-policy"),
            "USE_LIGER_FUSED_JSD_must_be_false_beside_a_LOSS_ARM_that_does_not_imply_it",
        ),
        (
            dict(LOSS_ARM="adaptive_kld", LMBDA_MODE="off-policy"),
            "LOSS_ARM_must_be_empty_or_one_of_the_logit_distill_steps_arms",
        ),
        (
            dict(LOSS_ARM="ce", LMBDA_MODE="on-policy"),
            "LMBDA_MODE_must_be_off_policy_for_LOSS_ARM_ce",
        ),
        (
            dict(LOSS_ARM="distillm2", LMBDA_MODE="off-policy"),
            "LOSS_ARM_distillm2_needs_LMBDA_MODE_ramp_or_an_LMBDA_strictly_between_0_and_1",
        ),
        (
            dict(LOSS_ARM="kl_interpolation", BETA="1.0", LMBDA_MODE="off-policy"),
            "BETA_must_be_strictly_between_0_and_1_for_the_kl_interpolation_arms",
        ),
    ],
    ids=["uld+sopd", "jsd+sopd", "uld+liger", "rejected", "ce", "distillm2", "beta"],
)
def test_an_arm_the_step_would_refuse_fails_to_render(tmp_path, params, refusal):
    params = {"LAST_MESSAGE_ONLY": "true", **params}
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params)
    assert refusal in str(err.value)


@pytest.mark.parametrize("arm", ["liger_fused_jsd", "liger_fused_kl_interpolation"])
def test_a_liger_arm_passes_the_switch_it_implies(tmp_path, arm):
    """USE_LIGER_FUSED_JSD defaults to false, which the step's renderer refuses beside a
    liger arm; the recipe passes true."""
    gold = _gold(_render(tmp_path, LMBDA_MODE="off-policy", LOSS_ARM=arm))
    assert gold["use_liger_fused_jsd"] is True and gold["loss_arm"] == arm


def test_the_arm_is_passed_on_as_the_recipe_reads_it(tmp_path):
    """Trimmed and lowercased: the recipe reads it so, and the renderer would refuse
    the raw value."""
    gold = _gold(
        _render(
            tmp_path,
            LMBDA_MODE="on-policy",
            LOSS_ARM=" Sampled_OPD ",
            LAST_MESSAGE_ONLY="true",
        )
    )
    assert gold["loss_arm"] == "sampled_opd"


def _renderer_arms():
    sys.path.insert(0, str(_STEPS / "train/distill/logit-distill/skypilot/src"))
    import render_gold_config as rgc

    return rgc


_RGC = _renderer_arms()
# Every arm the step's renderer knows or rejects, none, and one in mixed case, which the
# recipe normalises. Arms with a beta requirement also get the two ends of BETA. LMBDA
# unset, fractional and 1.
_GRID = [
    dict(
        LOSS_ARM=arm,
        LMBDA_MODE=mode,
        USE_LIGER_FUSED_JSD=liger,
        USE_SAMPLED_OPD_LOSS=sopd,
        LAST_MESSAGE_ONLY=lmo,
        **({"LMBDA": lmbda} if lmbda is not None else {}),
        **({"BETA": beta} if beta is not None else {}),
    )
    for arm in [
        "",
        *sorted(_RGC.LOSS_ARMS),
        *sorted(_RGC.REJECTED_LOSS_ARMS),
        "Sampled_OPD",
    ]
    for mode in _MODES
    for liger in ("false", "true")
    for sopd in ("false", "true")
    for lmo in ("false", "true")
    for lmbda in (None, "0.5", "1.0")
    for beta in (
        (None, "0.0", "1.0")
        if "beta_strictly_between" in _RGC.LOSS_ARMS.get(arm, {}).get("requires", {})
        else (None,)
    )
]
# The recipe's refusals of a loss configuration. A grid config the recipe refuses must
# be refused by one of these, not by some other undefined name (a typo in the recipe,
# or a refusal of something the grid does not vary).
_LOSS_REFUSALS = {
    "BETA_must_be_strictly_between_0_and_1_for_the_kl_interpolation_arms",
    "LAST_MESSAGE_ONLY_must_be_true_for_the_sampled_OPD_loss",
    "LAST_MESSAGE_ONLY_must_be_true_when_LOSS_ARM_is_uld",
    "LMBDA_MODE_must_be_off_policy_for_LOSS_ARM_ce",
    "LMBDA_MODE_must_be_on_policy_for_the_sampled_OPD_loss",
    "LMBDA_MODE_must_be_ramp_or_on_policy_when_LMBDA_is_set",
    "LMBDA_must_be_1_for_the_sampled_OPD_loss",
    "LOSS_ARM_distillm2_needs_LMBDA_MODE_ramp_or_an_LMBDA_strictly_between_0_and_1",
    "LOSS_ARM_must_be_empty_or_one_of_the_logit_distill_steps_arms",
    "USE_LIGER_FUSED_JSD_must_be_false_beside_a_LOSS_ARM_that_does_not_imply_it",
    "USE_LIGER_FUSED_JSD_must_be_false_for_the_sampled_OPD_loss",
    "USE_SAMPLED_OPD_LOSS_must_be_false_beside_a_LOSS_ARM_other_than_sampled_opd",
}


def _recipe_refusal(tmp_path, params):
    """The recipe's rendering of params, or None if the recipe refuses them; a refusal
    must be one of _LOSS_REFUSALS."""
    try:
        return _render(tmp_path, **params)
    except jinja2.exceptions.UndefinedError as err:
        match = re.fullmatch(r"'(\w+)' is undefined", str(err))
        assert match and match.group(1) in _LOSS_REFUSALS, str(err)
        return None


@pytest.mark.parametrize(
    "params", _GRID, ids=lambda p: ",".join(f"{k}={v}" for k, v in p.items())
)
def test_every_config_the_recipe_accepts_the_step_renderer_accepts(tmp_path, params):
    """Every LOSS_ARMS arm x LMBDA_MODE x USE_LIGER_FUSED_JSD x USE_SAMPLED_OPD_LOSS x
    LAST_MESSAGE_ONLY x LMBDA (and BETA for the arms that need it in range): either the
    recipe refuses it before submission, with one of its loss refusals, or the step's
    renderer accepts what it renders. The arms come from the renderer's own tables, so
    a new arm is in the grid without editing this test; one the recipe refuses outright
    passes here and fails test_every_renderer_arm_has_a_config_the_recipe_accepts. A new
    requirement is checked only as far as these dimensions reach it."""
    rendered = _recipe_refusal(tmp_path, params)
    if rendered is not None:
        _logit_distill_renders(tmp_path, rendered)


def test_check_configs_step_arms_are_the_renderers():
    """masking.py check-config's list of a step block's arms (#795) is the step
    renderer's LOSS_ARMS, plus "". Here as well as in the step's own suite, because CI
    runs test/recipes and not the steps' suites. masking imports without trl."""
    sys.path.insert(0, str(_STEPS / "train/distill/src"))
    from gb_steps_post_training.distillation import masking

    assert set(masking._STEP_LOSS_ARMS) == {"", *_RGC.LOSS_ARMS}


def test_check_configs_rejected_arms_are_the_renderers():
    """masking.py check-config's table of arms the renderer refuses outright, with the
    reasons it reports for them (#795), is the step renderer's REJECTED_LOSS_ARMS. Here
    as well as in the step's own suite, because CI runs test/recipes and not the steps'
    suites. masking imports without trl."""
    sys.path.insert(0, str(_STEPS / "train/distill/src"))
    from gb_steps_post_training.distillation import masking

    assert masking._STEP_REJECTED_ARMS == _RGC.REJECTED_LOSS_ARMS


def test_the_dropped_key_defaults_cover_the_in_repo_uld_fields():
    """masking.py's _DROPPED_KEY_DEFAULTS has, for every use_uld_loss / uld_* field that
    CustomGOLDConfig itself defines, an entry of equal value and type. Read with ``ast``
    from the field(default=...) literals: nothing is imported or executed, so it needs
    neither trl nor torch and cannot leak a stub into another test. A field whose default
    is not a literal (or a bare list/dict factory) fails here rather than being skipped.
    The fields that come from trl's GOLDConfig are compared only where trl is installed,
    by the step's test_the_dropped_key_defaults_are_custom_gold_configs."""
    sys.path.insert(0, str(_STEPS / "train/distill/src"))
    from gb_steps_post_training.distillation import masking

    path = (
        _STEPS
        / "train/distill/src/gb_steps_post_training/distillation/custom_gold_config.py"
    )
    tree = ast.parse(path.read_text(), filename=str(path))
    (cls,) = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "CustomGOLDConfig"
    ]
    own = {}
    for node in cls.body:
        if not (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and (node.target.id == "use_uld_loss" or node.target.id.startswith("uld_"))
        ):
            continue
        name, value = node.target.id, node.value
        assert value is not None, f"{name} has no default"
        if (
            isinstance(value, ast.Call)
            and ast.unparse(value.func) == "field"
            and value.keywords
        ):
            kw = {k.arg: k.value for k in value.keywords}
            if "default" in kw:
                value = kw["default"]
            else:
                factory = ast.unparse(kw["default_factory"])
                assert factory in ("list", "dict"), f"{name}: factory {factory}"
                own[name] = {"list": [], "dict": {}}[factory]
                continue
        own[name] = ast.literal_eval(value)
    assert len(own) >= 15, sorted(own)  # the class's own fields were found
    for name, default in own.items():
        assert name in masking._DROPPED_KEY_DEFAULTS, name
        table = masking._DROPPED_KEY_DEFAULTS[name]
        assert table == default and type(table) is type(default), name


_GOLD_CONFIG = (
    _STEPS
    / "train/distill/src/gb_steps_post_training/distillation/custom_gold_config.py"
)
_FIX_CONSTANT = "Set lmbda=1.0."
_FIX_LINEAR = "Set lmbda_schedule='constant' with lmbda=1.0, or set lmbda_init and lmbda both to 1.0."
_FIX_WEIGHT = " Or set uld_hybrid_sampled_opd_weight to 0."


def _gold_config_post_init():
    """CustomGOLDConfig.__post_init__ lifted from the source with ``ast`` (minus its
    ``super().__post_init__()`` call, which is trl's), and the class's literal field
    defaults. Nothing is imported, so it needs neither trl nor torch."""
    tree = ast.parse(_GOLD_CONFIG.read_text(), filename=str(_GOLD_CONFIG))
    (cls,) = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "CustomGOLDConfig"
    ]
    # the trl GOLDConfig attributes __post_init__ reads that the class does not define
    defaults = {"lmbda": 0.5, "use_uld_loss": False, "uld_use_hybrid_loss": False}
    for node in cls.body:
        if not (isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name)):
            continue
        value = node.value
        if isinstance(value, ast.Call) and ast.unparse(value.func) == "field":
            kw = {k.arg: k.value for k in value.keywords}
            if "default" in kw:
                value = kw["default"]
            else:
                factory = ast.unparse(kw["default_factory"])
                assert factory in ("list", "dict"), f"{node.target.id}: {factory}"
                defaults[node.target.id] = {"list": [], "dict": {}}[factory]
                continue
        defaults[node.target.id] = ast.literal_eval(value)
    (fn,) = [
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef) and n.name == "__post_init__"
    ]
    assert ast.unparse(fn.body[0]) == "super().__post_init__()"
    fn.body = fn.body[1:]
    namespace = {}
    exec(
        compile(ast.Module(body=[fn], type_ignores=[]), str(_GOLD_CONFIG), "exec"),
        namespace,
    )
    return namespace["__post_init__"], defaults


def _gold_config_check(**overrides):
    post_init, defaults = _gold_config_post_init()
    post_init(types.SimpleNamespace(**{**defaults, **overrides}))


@pytest.mark.parametrize(
    "rule, on, tail",
    [
        (
            "use_sampled_opd_loss",
            dict(use_sampled_opd_loss=True, last_message_only=True),
            "",
        ),
        (
            "uld_hybrid_sampled_opd_weight>0",
            dict(
                uld_hybrid_sampled_opd_weight=0.5,
                use_uld_loss=True,
                uld_use_hybrid_loss=True,
                last_message_only=True,
            ),
            _FIX_WEIGHT,
        ),
    ],
    ids=["sampled-opd-793", "hybrid-sampled-opd-803"],
)
@pytest.mark.parametrize(
    "lmbda, schedule, init, accepted",
    [
        (1.0, "constant", None, True),
        (1.0, "linear", 1.0, True),
        (1.0, "linear", 0.0, False),
        (0.5, "constant", None, False),
    ],
    ids=["constant-1", "linear-1-to-1", "linear-0-to-1", "constant-0.5"],
)
def test_the_sampled_opd_rules_need_lmbda_1_at_every_step(
    rule, on, tail, lmbda, schedule, init, accepted
):
    """#793 and #803: the two sampled-OPD terms are a policy gradient on the sampled token
    and need lmbda 1.0 at every step. CustomGOLDConfig.__post_init__ runs here from its
    source (see _gold_config_post_init), because CI runs only this directory, without trl;
    the step's test_vendored_lmbda.py checks the same against the real dataclass."""
    kwargs = dict(on, lmbda=lmbda, lmbda_schedule=schedule, lmbda_init=init)
    if accepted:
        _gold_config_check(**kwargs)
        return
    with pytest.raises(ValueError) as err:
        _gold_config_check(**kwargs)
    message = str(err.value)
    assert message.startswith(f"{rule} requires lmbda=1.0 at every step"), message
    fix = _FIX_LINEAR if schedule == "linear" else _FIX_CONSTANT
    assert message.endswith(fix + tail), message


def test_the_hybrid_sampled_opd_weight_needs_the_hybrid_uld_loss_and_zero_is_free():
    on = dict(uld_hybrid_sampled_opd_weight=0.5, last_message_only=True, lmbda=1.0)
    for missing in (
        dict(use_uld_loss=True),
        dict(uld_use_hybrid_loss=True),
        {},
    ):
        with pytest.raises(ValueError, match="requires use_uld_loss=true and"):
            _gold_config_check(**on, **missing)
    _gold_config_check(**on, use_uld_loss=True, uld_use_hybrid_loss=True)
    # weight 0 is the default and stays free of the rule, even at lmbda 0.5
    _gold_config_check(uld_hybrid_sampled_opd_weight=0.0, lmbda=0.5)


@pytest.mark.parametrize("arm", sorted(_RGC.LOSS_ARMS))
def test_every_renderer_arm_has_a_config_the_recipe_accepts(tmp_path, arm):
    """The grid passes for an arm the recipe refuses in every config, such as one added
    to the renderer and not to the recipe's list. So each arm needs one grid config that
    the recipe accepts and the step's renderer renders with that arm."""
    for params in (p for p in _GRID if p["LOSS_ARM"] == arm):
        rendered = _recipe_refusal(tmp_path, params)
        if rendered is not None:
            assert _gold(rendered)["loss_arm"] == arm
            _logit_distill_renders(tmp_path, rendered)
            return
    pytest.fail(f"the recipe refuses LOSS_ARM={arm} in every grid config")


@functools.cache
def _logit_distill_step():
    """The logit-distill step template's config defaults and its compiled gold
    launcher ``run`` template, parsed and compiled once per run.

    The caller must copy the config before changing it; the Template holds no
    render state, so it can be shared.

    :returns: (the template's ``config`` dict, the launcher's ``run`` Template).
    """
    template = _STEP_SCHEMAS["space://steps/train/distill/logit-distill"]
    step = yaml.load(template.read_text(encoding="utf-8"), Loader=_YAML_LOADER)
    launcher = step["environment_configs"]["Skypilot"]["launchers"]["gold"]["config"]
    return step["config"], jinja2.Template(launcher["run"])


def _logit_distill_renders(tmp_path, rendered):
    """Run the logit-distill step's render_gold_config.py exactly as its run script
    calls it for this recipe's train target, and return the gold config it writes.

    The step's config is the template's defaults with the target's config merged over
    them (gbserver's merge_dicts). The run script is rendered from the template, and
    its renderer command is cut out and run under bash with the shell variables it
    reads set. Two keys are turned off, both checks of the delivered files, which this
    test has none of: verify_trainer_accepts_keys (it imports CustomGOLDConfig) and
    check_corpus_tokenizer (it reads the corpus)."""
    import os
    import subprocess
    import sys

    from gbserver.utils.filesystem import merge_dicts

    template = _STEP_SCHEMAS["space://steps/train/distill/logit-distill"]
    step_config, run_template = _logit_distill_step()
    config = merge_dicts(copy.deepcopy(step_config), _config(rendered, "train"))
    config["gold_config"]["verify_trainer_accepts_keys"] = False
    config["gold_config"]["check_corpus_tokenizer"] = False
    bindings = {
        "student": {"binding": {"path": "/models/student"}},
        "teacher": {"binding": {"path": "/models/teacher"}},
        "corpus": {"binding": {"path": "/data/corpus/train.jsonl"}},
    }
    if config["gold_config"].get("vllm_num_servers", 0):
        bindings["vllm"] = {"binding": {"state": "http://rollout:8000"}}
    script = run_template.render(config=config, bindings=bindings)
    start = script.index(
        '"$PYBIN" "$DISTILL_HOME/steps/logit-distill/render_gold_config.py"'
    )
    lines = []
    for line in script[start:].splitlines():
        lines.append(line)
        if not line.rstrip().endswith("\\"):
            break
    home = tmp_path / "distill-home"
    (home / "steps").mkdir(parents=True, exist_ok=True)
    link = home / "steps" / "logit-distill"
    if not link.exists():
        link.symlink_to(template.parent / "src")
    out = tmp_path / "gold_config_rendered.yaml"
    env = dict(
        os.environ,
        PYBIN=sys.executable,
        DISTILL_HOME=str(home),
        CFG=str(out),
        NODES="2",
    )
    result = subprocess.run(
        ["bash", "-c", "\n".join(lines)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return yaml.safe_load(out.read_text(encoding="utf-8"))


@pytest.mark.parametrize("mode", ["ramp", "on-policy"])
def test_generation_floor_defaults_to_16_online(tmp_path, mode):
    assert _gold(_render(tmp_path, LMBDA_MODE=mode))["min_completion_length"] == 16
    gold = _gold(_render(tmp_path, LMBDA_MODE=mode, MIN_COMPLETION_LENGTH="0"))
    assert gold["min_completion_length"] == 0


def test_ramp_window_reaches_the_trainer(tmp_path):
    gold = _gold(
        _render(
            tmp_path,
            LMBDA_MODE="ramp",
            LMBDA_RAMP_START_STEP="2000",
            LMBDA_RAMP_STEPS="2500",
        )
    )
    assert (gold["lmbda_ramp_start_step"], gold["lmbda_ramp_steps"]) == (2000, 2500)


@pytest.mark.parametrize("mode", _MODES)
def test_the_server_is_never_carved_out_of_the_trainer(tmp_path, mode):
    """vllm_num_servers > 0 without the `vllm` input would split the trainer's own
    allocation. The renderer requires 1 alongside a bound external server, so the
    count may only be non-zero when the input is bound."""
    rendered = _render(tmp_path, LMBDA_MODE=mode)
    servers = _gold(rendered)["vllm_num_servers"]
    bound = "vllm" in _targets(rendered)["train"]["inputs"]
    assert servers == (1 if bound else 0)


@pytest.mark.parametrize("mode", ["ramp", "on-policy"])
def test_rollout_server_serves_the_trained_student(tmp_path, mode):
    for sft in ("false", "true"):
        targets = _targets(_render(tmp_path, LMBDA_MODE=mode, INCLUDE_SFT=sft))
        assert (
            targets["rollout-server"]["inputs"]["model"]
            == targets["train"]["inputs"]["student"]
        )
        assert targets["teardown"]["inputs"]["trained"] == {
            "binding": "train.checkpoint"
        }
        cfg = _config({"granite.build": {"targets": targets}}, "rollout-server")
        assert (
            cfg["vllm_config"]["max_model_len"]
            >= _gold({"granite.build": {"targets": targets}})["max_length"]
        )


@pytest.mark.parametrize("smoke", [False, True], ids=["full", "smoke"])
@pytest.mark.parametrize("mode", ["ramp", "on-policy"])
def test_trainer_and_server_share_one_stop_file(tmp_path, mode, smoke):
    """The trainer's rank 0 writes the stop file when it fails; the server polls
    the same path and stops. One path, under the build's shared directory, so
    both allocations see it and no other build's file is ever read."""
    layers = (_SMOKE,) if smoke else ()
    rendered = _render(tmp_path, *layers, LMBDA_MODE=mode, RUN_NAME="arm-x")
    trainer = _config(rendered, "train")["rollout_stop_file"]
    server = _config(rendered, "rollout-server")["vllm_config"]["stop_file"]
    assert trainer and trainer == server
    assert "{{ run_metadata.build_id }}" in trainer
    root = _layered(_SITE)["WORKDIR_ROOT"].rstrip("/")
    assert trainer.startswith(f"{root}/arm-x/{{{{ run_metadata.build_id }}}}/")


def test_server_lifetime_cap_is_twelve_hours(tmp_path):
    """The stop file handles a trainer that fails; the cap is only the backstop
    for a rank 0 killed outright, so it need not cover a whole run. Smoke's own
    cap stays the smaller."""
    assert int(_layered()["VLLM_MAX_LIFETIME_SECONDS"]) == 43200
    assert int(_yaml(_SMOKE)["VLLM_MAX_LIFETIME_SECONDS"]) < 43200
    cfg = _config(_render(tmp_path, LMBDA_MODE="ramp"), "rollout-server")
    assert cfg["vllm_config"]["max_lifetime_seconds"] == 43200


def test_off_policy_sets_no_stop_file(tmp_path):
    cfg = _config(_render(tmp_path, LMBDA_MODE="off-policy"), "train")
    assert not cfg.get("rollout_stop_file")


def test_on_policy_mem_uris_carry_the_run_name(tmp_path):
    outputs = _targets(_render(tmp_path, LMBDA_MODE="ramp", RUN_NAME="arm-x"))[
        "rollout-server"
    ]["outputs"]
    assert {o["uri"] for o in outputs.values()} == {
        "mem://distill-rollout-arm-x",
        "mem://distill-rollout-cluster-arm-x",
    }


# ─── Step URIs ────────────────────────────────────────────────────────────────


def _all_renders(tmp_path):
    for mode in _MODES:
        yield _render(tmp_path, LMBDA_MODE=mode)
        yield _render(tmp_path, _SMOKE, LMBDA_MODE=mode)
    yield _render(tmp_path, INCLUDE_SFT="true", CORPUS_DIR="/c")
    yield _render(
        tmp_path, _CATALOG, SCREEN_EVALS="lmeval-gsm8k,bfcl-v3", FULL_EVAL_RUNGS="8000"
    )
    yield _render(
        tmp_path,
        _SMOKE,
        _CATALOG,
        LMBDA_MODE="on-policy",
        SCREEN_EVALS="smoke",
        LIMIT="2",
    )
    for tool, keys in _TRACKING_OK.items():
        yield _render(tmp_path, INCLUDE_SFT="true", TRACKING_TOOL=tool, **keys)
    yield _render(
        tmp_path,
        INCLUDE_SFT="true",
        TRACKING_TOOL="clearml",
        TRACKING_SECRETS="CLEARML_API_HOST,CLEARML_API_ACCESS_KEY,CLEARML_API_SECRET_KEY",
        **_TRACKING_OK["clearml"],
    )


def test_every_step_uri_is_expected(tmp_path):
    raw = _build_text()
    uris = set(re.findall(r"step_uri:\s*\"?([^\s\"]+)", raw))
    families = {u for u in _STEP_SCHEMAS if u.startswith("space://steps/eval/")}
    assert uris == (set(_STEP_SCHEMAS) - families) | {
        _FAMILY_URI,
        "space://steps/eval/unitxt",
    }
    assert not any(u.startswith("space://steps/distill/") for u in uris)
    for rendered in _all_renders(tmp_path):
        for target in _targets(rendered):
            assert _step(rendered, target)["step_uri"] in _STEP_SCHEMAS


@pytest.mark.parametrize("uri", list(_STEP_SCHEMAS))
def test_every_expected_step_exists(uri):
    assert _STEP_SCHEMAS[uri].is_file(), uri


# ─── The ladder ───────────────────────────────────────────────────────────────


@pytest.mark.parametrize("smoke", [False, True], ids=["full", "smoke"])
def test_one_export_per_rung(tmp_path, smoke):
    layers = (_SMOKE,) if smoke else ()
    params = _layered(_SITE, *layers)
    ladder = _ladder(params)
    targets = _targets(_render(tmp_path, *layers))
    exports = sorted(int(t[7:]) for t in targets if re.fullmatch(r"export-\d+", t))
    assert exports == ladder
    assert ladder[-1] == int(params["GOLD_MAX_STEPS"])
    assert all(n % int(params["GOLD_SAVE_STEPS"]) == 0 for n in ladder)
    saves = -(-int(params["GOLD_MAX_STEPS"]) // int(params["GOLD_SAVE_STEPS"]))
    assert int(params["GOLD_SAVE_TOTAL_LIMIT"]) >= saves >= len(ladder)
    for n in ladder:
        assert targets[f"export-{n}"]["inputs"]["train_output"] == {
            "binding": f"train.checkpoint_{n}"
        }
        assert targets[f"divergence-{n}"]["inputs"]["student"] == {
            "binding": f"export-{n}.hf_model"
        }
    rungs = _config({"granite.build": {"targets": targets}}, "repetition-check")[
        "gen_smoke_config"
    ]["rungs"]
    assert [int(r.split(":", 1)[0]) for r in rungs] == ladder


@pytest.mark.parametrize(
    "params",
    [
        {"CKPT_LADDER": "1000,2000"},  # last rung short of GOLD_MAX_STEPS
        {"CKPT_LADDER": "1000,2500,8000"},  # 2500 is off the save grid
        {"GOLD_MAX_STEPS": "0"},  # epoch-bounded: the last rung is unknowable
        {"GOLD_SAVE_TOTAL_LIMIT": "2"},  # would evict rungs still to be exported
    ],
)
def test_inconsistent_ladder_fails_to_render(tmp_path, params):
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params)
    assert "CKPT_LADDER" in str(err.value) or "GOLD_" in str(err.value)


def test_rotation_counts_every_save_not_only_the_rungs(tmp_path):
    """HF Trainer saves every GOLD_SAVE_STEPS and, after each save, deletes the
    oldest checkpoint-* beyond save_total_limit (protecting only the newest; this
    recipe has no best checkpoint). Saves between rungs count, so a limit that
    covers the rungs alone can still delete one before its export reads it."""
    # 4 rungs, 8 saves (every 1000 to 8000): a limit of 4 covers the rungs only.
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(
            tmp_path, CKPT_LADDER="2000,4000,6000,8000", GOLD_SAVE_TOTAL_LIMIT="7"
        )
    assert "GOLD_SAVE_TOTAL_LIMIT" in str(err.value)
    # The boundary: exactly one slot per save.
    _render(tmp_path, CKPT_LADDER="2000,4000,6000,8000", GOLD_SAVE_TOTAL_LIMIT="8")
    # 0 turns rotation off (HF deletes nothing at a limit <= 0).
    _render(tmp_path, GOLD_SAVE_TOTAL_LIMIT="0")


def test_rotation_bound_ends_at_stop_at_step(tmp_path):
    # 4500 / 250 = 18 saves, whatever GOLD_MAX_STEPS is.
    params = dict(
        GOLD_MAX_STEPS="8150",
        STOP_AT_STEP="4500",
        GOLD_SAVE_STEPS="250",
        CKPT_LADDER="2250,2500,3000,3500,4000,4500",
    )
    with pytest.raises(jinja2.exceptions.UndefinedError):
        _render_text(tmp_path, GOLD_SAVE_TOTAL_LIMIT="17", **params)
    _render(tmp_path, GOLD_SAVE_TOTAL_LIMIT="18", **params)
    # A resume does not relax it: the start step is unknown at render time.
    with pytest.raises(jinja2.exceptions.UndefinedError):
        _render_text(
            tmp_path,
            GOLD_SAVE_TOTAL_LIMIT="17",
            RESUME_FROM_CHECKPOINT_DIR="/x/run_node2",
            RESUME_EMIT_SEEDED="false",
            **params,
        )


@pytest.mark.parametrize("smoke", [False, True], ids=["full", "smoke"])
def test_default_save_limit_covers_every_save(tmp_path, smoke):
    layers = (_SMOKE,) if smoke else ()
    params = _layered(_SITE, *layers)
    saves = -(-int(params["GOLD_MAX_STEPS"]) // int(params["GOLD_SAVE_STEPS"]))
    assert int(params["GOLD_SAVE_TOTAL_LIMIT"]) >= saves
    _render(tmp_path, *layers)


def test_stop_at_step_ends_the_ladder(tmp_path):
    targets = _targets(_render(tmp_path, STOP_AT_STEP="4000", CKPT_LADDER="2000,4000"))
    assert _gold({"granite.build": {"targets": targets}})["stop_at_step"] == 4000
    with pytest.raises(jinja2.exceptions.UndefinedError):
        _render_text(tmp_path, STOP_AT_STEP="4000")


def test_repetition_check_reports_and_never_gates(tmp_path):
    cfg = _config(_render(tmp_path), "repetition-check")["gen_smoke_config"]
    assert cfg["gate_final_rung"] is False


# ─── Resume ───────────────────────────────────────────────────────────────────


def test_train_resume_contract(tmp_path):
    rendered = _render(tmp_path)
    train = _targets(rendered)["train"]
    cfg = train["steps"][0]["config"]
    assert "{{ run_metadata.build_id }}" in cfg["train_dir"]
    assert cfg["train_dir"].endswith("/train")
    assert cfg["require_progress"] is True
    assert cfg["emit_checkpoint_artifacts"] is True
    assert cfg["resume_from_checkpoint_dir"] == ""
    for n in _ladder(_layered(_SITE)):
        assert train["outputs"][f"checkpoint_{n}"]["uri"] == "env://{{ binding.path }}"
    retries = rendered["granite.build"]["retries"]
    assert retries == {"max_retries": 3, "target_reuse_enabled": True}


def test_resume_dir_passes_through(tmp_path):
    cfg = _config(_render(tmp_path, RESUME_FROM_CHECKPOINT_DIR="/x/run_node2"), "train")
    assert cfg["resume_from_checkpoint_dir"] == "/x/run_node2"


# ─── The smoke layer ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", _MODES)
def test_smoke_layer(tmp_path, mode):
    site = _yaml(_SITE)
    rendered = _render(tmp_path, _SMOKE, LMBDA_MODE=mode)
    targets = _targets(rendered)
    cfg = _config(rendered, "train")
    assert cfg["compute_config"] == {"num_nodes": 1, "num_gpus_per_node": 2}
    assert cfg["launcher_config"]["resources"]["accelerators"].endswith(":2")
    assert sorted(t for t in targets if re.fullmatch(r"export-\d+", t)) == [
        "export-1",
        "export-2",
    ]
    assert _gold(rendered)["max_steps"] == 2
    assert _gold(rendered)["save_steps"] == 1
    (source,) = [v["uri"] for v in targets["sources"]["inputs"].values()]
    assert source == site["SMOKE_DATASET_URI"]
    assert not [t for t in targets if _BENCHMARK.match(t)]
    corpus = _config(rendered, "corpus")["corpus_config"]
    assert (corpus["max_examples"], corpus["eval_fraction"]) == (64, 0.25)
    assert _config(rendered, "divergence-2")["eval_config"]["max_samples"] == 8
    if mode != "off-policy":
        server = _config(rendered, "rollout-server")
        assert server["compute_config"]["num_gpus_per_node"] == 1


def test_full_run_mixes_the_site_splits(tmp_path):
    site = _yaml(_SITE)
    targets = _targets(_render(tmp_path))
    uris = [v["uri"] for v in targets["sources"]["inputs"].values()]
    root = site["DATASET_URI"].rstrip("/")
    assert uris == [f"{root}/{s}" for s in site["DATASET_SPLITS"]]
    cfg = targets["sources"]["steps"][0]["config"]["sources_config"]
    assert len(cfg["sources"]) == len(uris)
    assert all(s.startswith("{{ bindings.source_") for s in cfg["sources"])
    assert targets["corpus"]["inputs"]["source_dataset"] == {
        "binding": "sources.corpus_source"
    }


def test_a_single_file_dataset_is_used_as_is(tmp_path):
    site = _layered(_SITE)
    # parameters.yaml ships RUN_NAME: "" (required, no default), so setdefault
    # alone would keep the empty string.
    site["RUN_NAME"] = site.get("RUN_NAME") or "test-run"
    site["DATASET_SPLITS"] = []
    contents = _build_text()
    targets = _targets(
        yaml.safe_load(apply_parameters(contents, [], site, str(tmp_path)))
    )
    uris = [v["uri"] for v in targets["sources"]["inputs"].values()]
    assert uris == [site["DATASET_URI"]]


# ─── Benchmark evals ──────────────────────────────────────────────────────────


def _catalog():
    return _yaml(_CATALOG)


def _picked(targets, n):
    """The catalog entries rung n is scored on, in target order."""
    suffix = f"-ck{n}"
    return [
        t[len("eval-") : -len(suffix)]
        for t in targets
        if t.startswith("eval-") and t.endswith(suffix)
    ]


def _expand(names):
    cat = _catalog()
    out = set()
    for s in names:
        out |= set(cat["EVAL_SETS"].get(s, [s]))
    return [e for e in cat["EVAL_CATALOG"] if e in out]


def test_benchmark_evals_are_off_by_default(tmp_path):
    for layers in ((), (_CATALOG,)):
        assert not [
            t for t in _targets(_render(tmp_path, *layers)) if _BENCHMARK.match(t)
        ]


def test_picking_an_eval_needs_the_catalog_layer(tmp_path):
    with pytest.raises(jinja2.exceptions.UndefinedError, match="catalog_layer"):
        _render_text(tmp_path, SCREEN_EVALS="lmeval-gsm8k")


def test_screening_and_full_battery(tmp_path):
    ladder = _ladder(_layered(_SITE))
    last = ladder[-1]
    screen = ["lmeval-gsm8k", "judged-salad", "bfcl-v3"]
    targets = _targets(
        _render(
            tmp_path, _CATALOG, SCREEN_EVALS=",".join(screen), FULL_EVAL_RUNGS=str(last)
        )
    )
    catalog = _catalog()["EVAL_CATALOG"]
    for n in ladder:
        expected = _expand(screen + (["full-eval"] if n == last else []))
        assert _picked(targets, n) == expected, n
        for e in expected:
            name = f"eval-{e}-ck{n}"
            split = bool(catalog[e].get("split"))
            assert (f"{name}-generate" in targets) is split, name
            for t in [name] + ([f"{name}-generate"] if split else []):
                assert targets[t]["inputs"]["model"] == {
                    "binding": f"export-{n}.hf_model"
                }
    # full-eval leaves the non-commercial opt-in entry out.
    assert "olmes-gsm-symbolic" not in _picked(targets, last)


def test_full_eval_set_names_what_a_full_rung_runs(tmp_path):
    last = _ladder(_layered(_SITE))[-1]
    targets = _targets(
        _render(
            tmp_path,
            _CATALOG,
            FULL_EVAL_RUNGS=str(last),
            FULL_EVAL_SET="safety-eval,olmes-gsm-symbolic",
        )
    )
    assert _picked(targets, last) == _expand(["safety-eval", "olmes-gsm-symbolic"])
    assert [t for t in targets if t.startswith("results-ck")] == [f"results-ck{last}"]


def test_each_rungs_results_bind_only_that_rungs_evals(tmp_path):
    ladder = _ladder(_layered(_SITE))
    targets = _targets(
        _render(
            tmp_path, _CATALOG, SCREEN_EVALS="smoke", FULL_EVAL_RUNGS=str(ladder[-1])
        )
    )
    for n in ladder:
        bound = {
            v["binding"].split(".")[0]
            for v in targets[f"results-ck{n}"]["inputs"].values()
        }
        scored = {
            f"eval-{e}-ck{n}"
            for e in _picked(targets, n)
            if not e.endswith("-generate")
        }
        assert bound == scored, n
    combined = {v["binding"] for v in targets["results-combined"]["inputs"].values()}
    assert combined == {f"results-ck{n}.results" for n in ladder}


def test_the_combined_table_reads_every_rungs_manifest(tmp_path):
    ladder = _ladder(_layered(_SITE))
    rendered = _render(tmp_path, _CATALOG, SCREEN_EVALS="lmeval-gsm8k")
    cmd = _config(rendered, "results-combined")["command_config"]["command"]
    for n in ladder:
        assert f'cat "{{{{ bindings.r_ck{n}.binding.path }}}}/manifest.txt"' in cmd
    per_rung = _config(rendered, f"results-ck{ladder[0]}")["command_config"]["command"]
    assert f"lmeval lm-eval ckpt_{ladder[0]} " in per_rung


def test_a_rung_without_evals_gets_no_results_target(tmp_path):
    ladder = _ladder(_layered(_SITE))
    targets = _targets(_render(tmp_path, _CATALOG, FULL_EVAL_RUNGS=str(ladder[-1])))
    assert [t for t in targets if t.startswith("results-ck")] == [
        f"results-ck{ladder[-1]}"
    ]
    assert "results-combined" in targets


def test_eval_images_come_from_the_catalog_layer(tmp_path):
    cat = _catalog()
    pins = {img for fam in cat["EVAL_IMAGES"].values() for img in fam.values()}
    rendered = _render(
        tmp_path, _CATALOG, FULL_EVAL_RUNGS=str(_ladder(_layered(_SITE))[-1])
    )
    seen = set()
    for t in _targets(rendered):
        cfg = _config(rendered, t)
        if t.startswith("eval-") and "image" in cfg:
            seen.add(cfg["image"])
        if t.startswith("results-"):
            assert cfg["command_config"]["image"] == cat["RESULTS_IMAGE"], t
    assert seen and seen <= pins


def test_evals_write_under_the_builds_own_root(tmp_path):
    site = _yaml(_SITE)
    root = f"{site['WORKDIR_ROOT']}/test-run/{{{{ run_metadata.build_id }}}}"
    n = _ladder(_layered(_SITE))[-1]
    rendered = _render(tmp_path, _CATALOG, FULL_EVAL_RUNGS=str(n))
    for t in _targets(rendered):
        cfg = _config(rendered, t)
        if t.startswith("eval-") and "output_root" in cfg:
            assert cfg["output_root"].startswith(f"{root}/evals/ckpt_{n}/"), t
        if t.startswith("eval-unitxt"):
            assert cfg["unitxt_config"]["output_path"].startswith(
                f"{root}/evals/ckpt_{n}/unitxt/"
            )
    cmd = _config(rendered, f"results-ck{n}")["command_config"]["command"]
    assert f'OUT="{root}/results/ckpt_{n}"' in cmd


def test_evals_run_on_the_site_partitions(tmp_path):
    site = _yaml(_SITE)
    rendered = _render(
        tmp_path, _CATALOG, FULL_EVAL_RUNGS=str(_ladder(_layered(_SITE))[-1])
    )
    for t in _targets(rendered):
        if not _BENCHMARK.match(t):
            continue
        res = _config(rendered, t)["launcher_config"]["resources"]
        if "accelerators" in res:
            assert res["zone"] == site["EVAL_PARTITION"], t
            assert res["accelerators"] == f"{site['EVAL_ACCELERATOR']}:1", t
        else:
            assert res["zone"] == site["CPU_PARTITION"], t


def test_limit_reaches_every_eval(tmp_path):
    rendered = _render(tmp_path, _CATALOG, SCREEN_EVALS="smoke", LIMIT="2")
    evals = [t for t in _targets(rendered) if t.startswith("eval-")]
    assert evals
    for t in evals:
        cfg = _config(rendered, t)
        got = cfg["unitxt_config"]["limit"] if "unitxt_config" in cfg else cfg["limit"]
        assert str(got) == "2", t


def test_the_inline_results_py_is_the_file(tmp_path):
    rendered = _render(tmp_path, _CATALOG, SCREEN_EVALS="lmeval-gsm8k")
    want = _RESULTS_PY.read_text(encoding="utf-8")
    for t in _targets(rendered):
        if t.startswith("results-"):
            cmd = _config(rendered, t)["command_config"]["command"]
            body = cmd.split("<<'GB_RESULTS_PY'\n", 1)[1].split("GB_RESULTS_PY\n", 1)[0]
            assert body == want, t


@pytest.mark.parametrize(
    "params, needle",
    [
        ({"SCREEN_EVALS": "no-such-eval"}, "SCREEN_EVALS_must_name"),
        # The retired sage names are not catalog names.
        ({"SCREEN_EVALS": "olmes-gsm8k"}, "SCREEN_EVALS_must_name"),
        ({"FULL_EVAL_RUNGS": "1234"}, "FULL_EVAL_RUNGS_must_be_rungs_on_the_ladder"),
        (
            {"FULL_EVAL_RUNGS": "8000", "FULL_EVAL_SET": ""},
            "FULL_EVAL_SET_must_name_what",
        ),
        (
            {"FULL_EVAL_RUNGS": "8000", "FULL_EVAL_SET": "nope"},
            "FULL_EVAL_SET_must_name_EVAL_SETS",
        ),
        ({"SCREEN_EVALS": "smoke", "LIMIT": "0"}, "LIMIT_must_be_empty_or_a_positive"),
    ],
)
def test_bad_eval_settings_fail_to_render(tmp_path, params, needle):
    with pytest.raises(jinja2.exceptions.UndefinedError, match=needle):
        _render_text(tmp_path, _CATALOG, **params)


@pytest.mark.parametrize("run_name", ["my run", 'a"b', "a'b", "a$b", "a;b"])
def test_an_unsafe_run_root_fails_only_when_evals_run(tmp_path, run_name):
    # The run root is spelled into the whitespace-split manifest and shell commands.
    with pytest.raises(jinja2.exceptions.UndefinedError, match="must_not_hold"):
        _render_text(tmp_path, _CATALOG, RUN_NAME=run_name, SCREEN_EVALS="smoke")
    # Without evals there is no manifest, so the name stays the user's business.
    if run_name == "my run":
        assert _targets(_render(tmp_path, _CATALOG, RUN_NAME=run_name))


# ─── Corpus reuse and the SFT arm ─────────────────────────────────────────────


def test_corpus_dir_reuses_a_corpus(tmp_path):
    targets = _targets(_render(tmp_path, CORPUS_DIR="/prev/corpus/"))
    assert "sources" not in targets and "corpus" not in targets
    assert "corpus-validate" in targets
    cfg = targets["corpus-validate"]["steps"][0]["config"]["pin_check_config"]
    assert cfg["corpus_dir"] == "/prev/corpus"
    train = targets["train"]["inputs"]
    assert train["corpus"] == {
        "uri": "env:///prev/corpus/train.jsonl",
        "type": "dataset",
    }
    assert train["corpus_pin"] == {"binding": "corpus-validate.pin_check"}
    div = targets["divergence-baseline"]["steps"][0]["config"]["eval_config"]
    assert div["corpus"] == "/prev/corpus/eval.jsonl"
    for target in targets.values():
        for value in target.get("inputs", {}).values():
            assert value.get("binding", "").split(".")[0] not in ("corpus", "sources")


def test_without_corpus_dir_no_validation(tmp_path):
    targets = _targets(_render(tmp_path))
    assert "corpus-validate" not in targets
    assert targets["train"]["inputs"]["corpus"] == {"binding": "corpus.corpus"}


@pytest.mark.parametrize("value", ["true", "True", "yes", "1"])
def test_include_sft(tmp_path, value):
    targets = _targets(_render(tmp_path, INCLUDE_SFT=value))
    assert "train-sft" in targets
    assert targets["train"]["inputs"]["student"] == {"binding": "train-sft.checkpoint"}


@pytest.mark.parametrize("value", ["false", "False", "no", "0"])
def test_include_sft_off(tmp_path, value):
    targets = _targets(_render(tmp_path, INCLUDE_SFT=value))
    assert "train-sft" not in targets
    assert targets["train"]["inputs"]["student"] == {
        "binding": "align.retagged_student"
    }


# ─── Scheduler neutrality and the site/experiment split ───────────────────────


def _walk(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k, v
            yield from _walk(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v)


def test_launchers_are_scheduler_neutral(tmp_path):
    # cpus: the CPU score jobs and the results checks, as in the post-training recipes.
    allowed = {"cluster", "zone", "accelerators", "memory", "cpus"}
    for rendered in _all_renders(tmp_path):
        for target in _targets(rendered):
            launcher = _config(rendered, target).get("launcher_config", {})
            keys = {k for k, _ in _walk(launcher)}
            assert "sbatch_options" not in keys, target
            assert "partition" not in keys, target
            assert set(launcher) <= {"resources", "image_id"}, target
            assert set(launcher.get("resources", {})) <= allowed, target


def test_every_target_uses_the_site_environment(tmp_path):
    site = _yaml(_SITE)
    for rendered in _all_renders(tmp_path):
        for target in _targets(rendered).values():
            assert target["environment_uri"] == site["ENVIRONMENT_URI"]


def _cli_env():
    return jinja2.Environment(
        variable_start_string="$${",
        variable_end_string="}",
        block_start_string="<%",
        block_end_string="%>",
    )


def test_every_value_is_defined():
    source = _build_text()
    undeclared = meta.find_undeclared_variables(_cli_env().parse(source))
    # The deliberate render failures: an undefined name that says what is wrong.
    # `_` is the throwaway in `set _ = X.append(...)`; its first set is inside a
    # loop, so the static analysis reports it, though every render defines it.
    undeclared = {v for v in undeclared if "_must_" not in v and "_needs_" not in v} - {
        "_"
    }
    defined = set(_layered(_SITE, _CATALOG))
    assert undeclared <= defined, sorted(undeclared - defined)


def test_every_parameter_is_read():
    source = _build_text()
    undeclared = meta.find_undeclared_variables(_cli_env().parse(source))
    for layer in (_PARAMS, _SMOKE):
        unread = set(_yaml(layer)) - undeclared
        assert not unread, (layer.name, sorted(unread))


def test_site_and_experiment_are_separate():
    site = set(_yaml(_SITE))
    for layer in (_PARAMS, _SMOKE):
        assert not set(_yaml(layer)) & site, layer.name


def test_smoke_only_overrides_recipe_knobs():
    assert set(_yaml(_SMOKE)) <= set(_yaml(_PARAMS))


def test_no_site_values_in_recipe_files():
    """No path, host, partition or accelerator model in the recipe's own layers."""
    bad = re.compile(r"(^|[\s\"'])/[a-z]|://|\b[AH]100\b|\bH200\b|\.org\b|\.com\b")
    for layer in (_PARAMS, _SMOKE):
        for key, value in _yaml(layer).items():
            assert not bad.search(str(value)), (layer.name, key, value)


# ─── Config keys exist in each step's schema ──────────────────────────────────


def _schema(uri):
    return _yaml(_STEP_SCHEMAS[uri]).get("config", {})


def test_config_keys_exist_in_step_schemas(tmp_path):
    for rendered in _all_renders(tmp_path):
        for target in _targets(rendered):
            step = _step(rendered, target)
            schema = _schema(step["step_uri"])
            for key, value in step["config"].items():
                if key in _GENERIC_CONFIG:
                    continue
                assert key in schema, (target, key)
                if isinstance(value, dict) and isinstance(schema[key], dict):
                    extra = set(value) - set(schema[key])
                    assert not extra, (target, key, sorted(extra))


def test_gold_config_keys_are_logit_distill_keys(tmp_path):
    schema = _schema("space://steps/train/distill/logit-distill")["gold_config"]
    for mode in _MODES:
        gold = _gold(_render(tmp_path, LMBDA_MODE=mode))
        assert set(gold) <= set(schema), sorted(set(gold) - set(schema))


# ─── Experiment tracking ──────────────────────────────────────────────────────

_TRACKING_OK = {
    "wandb": {"TRACKING_WANDB_ENTITY": "ibm", "TRACKING_WANDB_PROJECT": "kd"},
    "clearml": {"TRACKING_CLEARML_PROJECT": "distill"},
}
_TRAINING_TARGETS = ("train", "train-sft")


def test_tracking_is_off_by_default(tmp_path):
    """No tracking block at all: the steps' own default is off, and a render that tracks
    nothing is the render it was before tracking was a parameter."""
    rendered = _render(tmp_path, INCLUDE_SFT="true")
    for target in _TRAINING_TARGETS:
        assert "tracking" not in _config(rendered, target), target


@pytest.mark.parametrize("tool", sorted(_TRACKING_OK))
def test_the_chosen_tool_reaches_both_training_targets(tmp_path, tool):
    rendered = _render(
        tmp_path, INCLUDE_SFT="true", TRACKING_TOOL=tool, **_TRACKING_OK[tool]
    )
    suffix = {"train": "distill", "train-sft": "sft"}
    for target in _TRAINING_TARGETS:
        tracking = _config(rendered, target)["tracking"]
        assert tracking["tool"] == tool
        if tool == "wandb":
            assert tracking == {
                "tool": "wandb",
                "wandb_entity": "ibm",
                "wandb_project": "kd",
                "wandb_run_name": f"test-run-{suffix[target]}",
            }
        else:
            assert tracking == {
                "tool": "clearml",
                "clearml_project": "distill",
                "clearml_run_name": f"test-run-{suffix[target]}",
            }


@pytest.mark.parametrize(
    "params,needle",
    [
        ({"TRACKING_TOOL": "mlflow"}, "TRACKING_TOOL_must_be_none_wandb_or_clearml"),
        (
            {"TRACKING_TOOL": "wandb", "TRACKING_WANDB_PROJECT": "kd"},
            "TRACKING_TOOL_wandb_needs_TRACKING_WANDB_ENTITY_and_TRACKING_WANDB_PROJECT",
        ),
        (
            {"TRACKING_TOOL": "clearml"},
            "TRACKING_TOOL_clearml_needs_TRACKING_CLEARML_PROJECT",
        ),
        (
            {"TRACKING_TOOL": "none", "TRACKING_CLEARML_PROJECT": "d"},
            "TRACKING_CLEARML_PROJECT_must_be_empty_unless_TRACKING_TOOL_is_clearml",
        ),
        (
            {
                "TRACKING_TOOL": "clearml",
                "TRACKING_CLEARML_PROJECT": "d",
                "TRACKING_WANDB_ENTITY": "e",
            },
            "TRACKING_WANDB_parameters_must_be_empty_unless_TRACKING_TOOL_is_wandb",
        ),
    ],
)
def test_bad_tracking_settings_fail_to_render(tmp_path, params, needle):
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params)
    assert needle in str(err.value)


_FORBIDDEN_CHARS = ['"', "$", "`", "\\", "\n"]


@pytest.mark.parametrize("char", _FORBIDDEN_CHARS, ids=repr)
@pytest.mark.parametrize(
    "param",
    ["TRACKING_WANDB_ENTITY", "TRACKING_WANDB_PROJECT", "RUN_NAME"],
)
def test_a_shell_character_in_a_tracking_value_fails_to_render(tmp_path, param, char):
    """The values are pasted inside double quotes into the steps' shell commands."""
    params = {"TRACKING_TOOL": "wandb", **_TRACKING_OK["wandb"], param: f"a{char}b"}
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params)
    assert "TRACKING_values_and_RUN_NAME_must_not_contain" in str(err.value)


@pytest.mark.parametrize("char", _FORBIDDEN_CHARS, ids=repr)
def test_a_shell_character_in_the_clearml_project_fails_to_render(tmp_path, char):
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(
            tmp_path, TRACKING_TOOL="clearml", TRACKING_CLEARML_PROJECT=f"d{char}e"
        )
    assert "TRACKING_values_and_RUN_NAME_must_not_contain" in str(err.value)


def test_tracking_tool_is_case_and_space_insensitive(tmp_path):
    rendered = _render(tmp_path, TRACKING_TOOL=" WandB ", **_TRACKING_OK["wandb"])
    assert _config(rendered, "train")["tracking"]["tool"] == "wandb"


def _secrets(rendered, target):
    return (
        _config(rendered, target)
        .get("skypilot", {})
        .get("secrets", {})
        .get("secret_names_to_use_as_env_variable")
    )


def test_no_secret_is_declared_by_default(tmp_path):
    """A declared secret the space does not hold fails the target, so none by default."""
    for tool, keys in _TRACKING_OK.items():
        rendered = _render(tmp_path, INCLUDE_SFT="true", TRACKING_TOOL=tool, **keys)
        for target in _TRAINING_TARGETS:
            assert "skypilot" not in _config(rendered, target), (tool, target)


@pytest.mark.parametrize(
    "tool,names",
    [
        ("wandb", "WANDB_API_KEY"),
        ("wandb", " WANDB_API_KEY , WANDB_BASE_URL "),
        ("clearml", "CLEARML_API_HOST,CLEARML_API_ACCESS_KEY,CLEARML_API_SECRET_KEY"),
    ],
)
def test_tracking_secrets_reach_both_training_targets(tmp_path, tool, names):
    """The granite-switch recipes' shape: each variable from the space secret of its name."""
    rendered = _render(
        tmp_path,
        INCLUDE_SFT="true",
        TRACKING_TOOL=tool,
        TRACKING_SECRETS=names,
        **_TRACKING_OK[tool],
    )
    want = [{"env_name": n.strip(), "secret_name": n.strip()} for n in names.split(",")]
    for target in _TRAINING_TARGETS:
        assert _secrets(rendered, target) == want, target


@pytest.mark.parametrize(
    "params",
    [
        {"TRACKING_TOOL": "none", "TRACKING_SECRETS": "WANDB_API_KEY"},
        {
            "TRACKING_TOOL": "wandb",
            "TRACKING_SECRETS": "CLEARML_API_ACCESS_KEY",
            **_TRACKING_OK["wandb"],
        },
        {
            "TRACKING_TOOL": "clearml",
            "TRACKING_SECRETS": "HF_TOKEN",
            **_TRACKING_OK["clearml"],
        },
    ],
)
def test_secrets_of_another_tool_fail_to_render(tmp_path, params):
    with pytest.raises(jinja2.exceptions.UndefinedError) as err:
        _render_text(tmp_path, **params)
    assert "TRACKING_SECRETS_must_name_only_the_chosen_tools_variables" in str(
        err.value
    )
