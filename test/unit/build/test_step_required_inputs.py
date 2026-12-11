#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""A target that does not bind a step's required inputs fails build validation (#453).

This is the point of declaring inputs: the failure happens when the build is created,
before anything is queued, instead of on the cluster after queue time, where an
unresolved `{{ bindings.<name>... }}` used to arrive as literal text.

Each step with required inputs is resolved through the standalone `local` space, the
same `space://steps/...` lookup a real build does, with nothing launched. Each step's
environment is derived from the subtypes its published step.yaml declares, so a step
whose subtypes change still resolves wherever they admit, without editing this file.
"""

import pathlib

import pytest
import yaml
from libgbtest.site_template import render_templated_home

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
ASSETS_DIR = REPO_ROOT / "configurations" / "assets"
TEMPLATES_DIR = REPO_ROOT / "configurations" / "templates" / "environments"
LOCAL_SPACE = REPO_ROOT / "configurations" / "spaces" / "local"

_LSF_ENV = "space://home/environments/skypilot-lsf"
_SLURM_ENV = "space://home/environments/skypilot-slurm"
_BASH_ENV = "space://environments/bash"


def _env_for(step: str) -> str:
    """The environment a step resolves in, read from its published step.yaml.

    The copy at configurations/assets/environments/skypilot/steps/<step>/ is the
    environment-agnostic one the `space://steps/<step>` lookup serves, and its
    `subtypes` say which skypilot environments may resolve the step. The
    environment follows them — the lsf one while the step lists `lsf`, else the
    slurm one — so a subtype dropped from a step needs no edit here: the step
    keeps resolving wherever its remaining subtypes admit. A step with no copy
    there is not a skypilot step and stays on the bash environment.
    """
    published = ASSETS_DIR / "environments" / "skypilot" / "steps" / step / "step.yaml"
    if not published.is_file():
        return _BASH_ENV
    declared = yaml.safe_load(published.read_text(encoding="utf-8")) or {}
    entry = (declared.get("environment_configs") or {}).get("Skypilot") or {}
    subtypes = entry.get("subtypes") or []
    return _LSF_ENV if "lsf" in subtypes else _SLURM_ENV


# step path (under space://steps/) -> the environment it is resolved in
STEPS = {
    step: _env_for(step)
    for step in (
        "train/distill/tokenizer-align",
        "train/distill/data-prep",
        "train/distill/data-validate",
        "train/distill/student-sft",
        "train/distill/logit-distill",
        "train/distill/teacher-divergence",
        "aux/hf-export",
        "train/distill/teacher-logits",
        "train/distill/student-rollout-generator",
        "inference",
        "inference-lora",
        "lora-finetune",
    )
}


def _step_yaml(step: str, env: str) -> dict:
    env_dir = env.removeprefix("space://")
    path = ASSETS_DIR / env_dir / "steps" / step / "step.yaml"
    if env_dir.startswith("home/environments/"):  # a templated env's own steps
        name = env_dir.removeprefix("home/environments/")
        path = TEMPLATES_DIR / name / "steps" / step / "step.yaml"
    if not path.is_file():  # environment-agnostic steps live one level up
        path = ASSETS_DIR / "environments" / "skypilot" / "steps" / step / "step.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _build(tmp_path, monkeypatch, step: str, env: str, inputs: dict):
    from gbserver.build.build import Build
    from gbserver.build.space import Space

    # The LSF steps run on space://home/environments/skypilot-lsf, which the local
    # space finds through its file://$GB_HOME/configurations/assets base.
    monkeypatch.setenv("GB_HOME_DIR", str(render_templated_home(tmp_path / "gb_home")))
    declared = _step_yaml(step, env)
    outputs = {
        name: {"type": spec["type"]}
        for name, spec in (
            (declared.get("outputs") or {}).get("required") or {}
        ).items()
    }
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    target = {"environment_uri": env, "steps": [{"step_uri": f"space://steps/{step}"}]}
    if inputs:
        target["inputs"] = inputs
    if outputs:
        target["outputs"] = outputs
    (build_dir / "build.yaml").write_text(
        yaml.safe_dump({"granite.build": {"name": "t", "targets": {"t": target}}})
    )
    return Build(
        build_dir=build_dir,
        space=Space(uri=f"file://{LOCAL_SPACE}", username="t"),
        username="t",
    )


def _bound(step: str, env: str) -> dict:
    required = _step_yaml(step, env)["inputs"]["required"]
    return {
        name: {"uri": f"env:///inputs/{name}", "type": spec["type"]}
        for name, spec in required.items()
    }


@pytest.mark.parametrize("step", sorted(STEPS))
def test_the_step_has_required_inputs(step):
    assert _step_yaml(step, STEPS[step])["inputs"]["required"]


@pytest.mark.parametrize("step", sorted(STEPS))
def test_binding_every_required_input_validates(tmp_path, monkeypatch, step):
    _build(tmp_path, monkeypatch, step, STEPS[step], _bound(step, STEPS[step]))


@pytest.mark.parametrize("step", sorted(STEPS))
def test_a_missing_required_input_fails_validation(tmp_path, monkeypatch, step):
    env = STEPS[step]
    bound = _bound(step, env)
    for missing in sorted(bound):
        inputs = {k: v for k, v in bound.items() if k != missing}
        sub = tmp_path / missing
        sub.mkdir()
        with pytest.raises(ValueError) as raised:
            _build(sub, monkeypatch, step, env, inputs)
        cause = str(raised.value.__cause__)
        assert f"Required input `{missing}`" in cause and "is missing" in cause, cause


def _gold_beside(tmp_path, monkeypatch, gold_inputs: dict, producer: tuple):
    """train/distill/logit-distill with its required inputs as uris, overridden by `gold_inputs`,
    beside a `producer` (name, step, outputs) target whose output a binding can name."""
    from gbserver.build.build import Build
    from gbserver.build.space import Space

    monkeypatch.setenv("GB_HOME_DIR", str(render_templated_home(tmp_path / "gb_home")))
    build_dir = tmp_path / "build"
    build_dir.mkdir()
    gold_step = "train/distill/logit-distill"
    gold_env = _env_for(gold_step)
    gold = {
        "environment_uri": gold_env,
        "inputs": {**_bound(gold_step, gold_env), **gold_inputs},
        "steps": [{"step_uri": f"space://steps/{gold_step}"}],
    }
    name, step, outputs = producer
    producer_env = _env_for(step)
    produced = {
        "environment_uri": producer_env,
        "inputs": _bound(step, producer_env),
        "outputs": outputs,
        "steps": [{"step_uri": f"space://steps/{step}"}],
    }
    (build_dir / "build.yaml").write_text(
        yaml.safe_dump(
            {
                "granite.build": {
                    "name": "t",
                    "targets": {name: produced, "gold": gold},
                }
            }
        )
    )
    return Build(
        build_dir=build_dir,
        space=Space(uri=f"file://{LOCAL_SPACE}", username="t"),
        username="t",
    )


_VLLM_SERVER = (
    "server",
    "train/distill/student-rollout-generator",
    {"vllm_url": {"uri": "mem://vllm-url"}},
)
_CORPUS_PREP = (
    "prep",
    "train/distill/data-prep",
    {"corpus": {"uri": "mem://corpus", "type": "dataset"}},
)


def _gold_with_vllm(tmp_path, monkeypatch, vllm_input: dict):
    return _gold_beside(tmp_path, monkeypatch, {"vllm": vllm_input}, _VLLM_SERVER)


def test_a_binding_only_input_accepts_a_binding(tmp_path, monkeypatch):
    """gold's `vllm` input accepts [binding] only. A bound input's uri is None, not "",
    and the check once read None != "" as "a uri was given", refusing every binding."""
    _gold_with_vllm(tmp_path, monkeypatch, {"binding": "server.vllm_url"})


def test_a_binding_only_input_still_refuses_a_uri(tmp_path, monkeypatch):
    with pytest.raises(ValueError) as raised:
        _gold_with_vllm(tmp_path, monkeypatch, {"uri": "mem://x", "type": "fileset"})
    cause = str(raised.value.__cause__)
    assert "Optional input `vllm`" in cause and "does not accept uri" in cause, cause


def test_an_input_accepting_uri_or_binding_accepts_a_binding(tmp_path, monkeypatch):
    """gold's `corpus` input accepts [uri, binding]; binding it to corpus-prep's output
    validates, as the uri `_bound` gives it does in the tests above."""
    _gold_beside(
        tmp_path, monkeypatch, {"corpus": {"binding": "prep.corpus"}}, _CORPUS_PREP
    )
