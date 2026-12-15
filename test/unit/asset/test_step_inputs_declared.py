#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Every published step declares its inputs, and the declarations are pinned (#453).

A step that declares no `inputs:` cannot have a missing or misnamed input caught at
build validation: the non-strict config renderer passes an unresolved
`{{ bindings.<name>... }}` through as literal text, and the step fails on the cluster,
after queue time. So every step declares an `inputs:` block, even when it is only
`allow_unknown: true` with a comment saying why the step has no named inputs.

EXPECTED is the inventory, asserted against disk. Adding a step, or changing what one
requires, means changing this table — a decision, not a silent drift.
"""

import pathlib
import re

import pytest
import yaml

from gbserver.types.stepconfig import StepConfig

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
ASSETS_DIR = REPO_ROOT / "configurations" / "assets"
# The templated environments' companion directories carry environment-owned steps
# (e.g. skypilot-lsf/steps/), copied beside the rendered environment.yaml.
TEMPLATES_DIR = REPO_ROOT / "configurations" / "templates" / "environments"

_SKY = "environments/skypilot/steps"
_LSF = "templates/skypilot-lsf/steps"
_AWS = "environments/skypilot/aws/steps"

# step dir (relative to configurations/assets, or templates/<rel> for one under
# TEMPLATES_DIR) -> (required, optional). Empty sets are
# the listed exceptions: each such step.yaml says why in a comment above `inputs:`.
EXPECTED = {
    # Distillation: not in any tag yet, so the inputs are required outright.
    f"{_SKY}/train/distill/tokenizer-align": (
        {"teacher", "student"},
        {"chat_template"},
    ),
    f"{_SKY}/train/distill/data-prep": ({"source_dataset", "tokenizer"}, set()),
    f"{_SKY}/train/distill/data-validate": ({"tokenizer"}, set()),
    f"{_SKY}/train/distill/student-sft": ({"student", "corpus"}, set()),
    f"{_SKY}/train/distill/logit-distill": ({"student", "teacher", "corpus"}, {"vllm"}),
    f"{_SKY}/train/distill/teacher-divergence": ({"student"}, {"teacher"}),
    f"{_SKY}/aux/hf-export": ({"train_output"}, {"expected_tokenizer"}),
    f"{_SKY}/train/distill/teacher-logits": (
        {"corpus", "teacher", "teacher_tokenizer"},
        set(),
    ),
    f"{_SKY}/train/distill/student-rollout-generator": ({"model"}, set()),
    f"{_SKY}/train/distill/data-mixture": (
        set(),
        set(),
    ),  # variable-length sources list
    f"{_SKY}/train/distill/repetition-check": (
        set(),
        set(),
    ),  # variable-length rungs list
    f"{_SKY}/train/distill/preflight-check": (
        set(),
        set(),
    ),  # diagnostic, literal paths
    # NeMo-RL training: new, so base_model is required outright; dataset is optional
    # (omit it to use the NeMo-RL config's built-in dataset).
    f"{_SKY}/train/nemo-rl": ({"base_model"}, {"dataset"}),
    # Open-Instruct SFT: new, so base_model is required outright; dataset and
    # tokenized_dataset are optional (bind one, or train on
    # openinstruct_sft_config.dataset_mixer_list instead).
    f"{_SKY}/train/openinstruct-sft": ({"base_model"}, {"dataset", "tokenized_dataset"}),
    # Open-Instruct GRPO: new, so base_model is required outright; dataset is
    # optional (or openinstruct_rl_config.dataset_mixer_list), and the servers'
    # rm_url / code_url / code_token_file bindings are optional mem:// values.
    f"{_SKY}/train/openinstruct-rl": (
        {"base_model"},
        {"dataset", "rm_url", "code_url", "code_token_file"},
    ),
    # The reward-model SERVICE step serves the bound model.
    f"{_SKY}/serve/rm-server": ({"model"}, set()),
    # HF-PEFT SFT: new, so base_model is required outright; dataset is optional
    # (omit it to train on hf_peft_sft_config.dataset_name instead).
    f"{_SKY}/train/hf-peft-sft": ({"base_model"}, {"dataset"}),
    # fms-hf-tuning: new, so base_model is required outright; dataset is optional
    # (omit it to train on fms_hf_tuning_config.dataset_name or data_config instead).
    f"{_SKY}/train/fms-hf-tuning": ({"base_model"}, {"dataset"}),
    # Granite-evals benchmark families: model_path is a config string and recipes
    # bind only ordering-only inputs (names vary by recipe), so no named inputs.
    f"{_SKY}/eval/bfcl": (set(), set()),
    f"{_SKY}/eval/bird": (set(), set()),
    f"{_SKY}/eval/ifbench": (set(), set()),
    f"{_SKY}/eval/judged": (set(), set()),
    f"{_SKY}/eval/lmeval": (set(), set()),
    f"{_SKY}/eval/mcpmark": (set(), set()),
    f"{_SKY}/eval/nemoskills": (set(), set()),
    f"{_SKY}/eval/officeqa": (set(), set()),
    f"{_SKY}/eval/olmes": (set(), set()),
    f"{_SKY}/eval/swebench": (set(), set()),
    f"{_SKY}/eval/tau": (set(), set()),
    f"{_SKY}/eval/tbench": (set(), set()),
    # Evaluation: not in any tag yet either, so the model input is required outright.
    f"{_SKY}/eval/unitxt": ({"model"}, set()),
    # Shipped in v0.3.x: optional during the deprecation window, with the old config
    # key as a fallback.
    f"{_SKY}/sage-eval": (set(), {"model"}),
    f"{_SKY}/bfcl-eval": (set(), {"model"}),
    f"{_LSF}/openinstruct-sft": (set(), {"model"}),
    f"{_LSF}/openinstruct-rl": (set(), {"rm_url", "code_url"}),
    f"{_SKY}/data/dpk": (set(), {"docs"}),
    # data-designer: a seed dataset is optional (a sampler/LLM-only config needs none).
    f"{_SKY}/data/data-designer": (set(), {"seed"}),
    f"{_AWS}/openinstruct-sft": (set(), {"model"}),
    f"{_SKY}/digit": (set(), {"digit_input"}),
    "environments/skypilot-managed/kubernetes/steps/digit": (set(), {"digit_input"}),
    "steps/k8s/digit": (set(), {"digit_input"}),
    "environments/bash/steps/inference": ({"model"}, set()),
    "environments/bash/steps/inference-lora": ({"model"}, {"adapter"}),
    "environments/bash/steps/lora-finetune": ({"model"}, {"dataset"}),
    "environments/bash/steps/train/fm-tune": ({"dataset"}, {"base_model"}),
    f"{_SKY}/train/fm-tune": ({"dataset"}, {"base_model"}),
    # MergeKit merge: new, so model_1 is required outright; the rest are optional (a recipe
    # may also name Hugging Face models directly, which MergeKit fetches itself).
    f"{_SKY}/merge/mergekit": (
        {"model_1"},
        {"model_2", "model_3", "model_4", "base_model"},
    ),
    # Exceptions: no named inputs, by design.
    f"{_SKY}/aux/byoc": (set(), set()),  # free-form command, any number of inputs
    f"{_SKY}/skypilot-teardown": (set(), set()),  # variable-length cluster list
    f"{_SKY}/serve/code-server": (set(), set()),  # the server needs nothing staged
    f"{_LSF}/rm-server": (set(), set()),
    f"{_LSF}/code-server": (set(), set()),
    f"{_LSF}/bcb-server": (set(), set()),
    f"{_SKY}/bfcl-export": (set(), set()),  # ordering-only gate inputs
    f"{_SKY}/sage-export": (set(), set()),
    f"{_SKY}/combined-export": (set(), set()),
    f"{_SKY}/sage": (set(), set()),
    "environments/skypilot-managed/kubernetes/steps/sage": (set(), set()),
    # AWS evals take the model as an S3 URI mounted by file_mounts.
    f"{_AWS}/sage-eval": (set(), set()),
    f"{_AWS}/sage-eval-bcb": (set(), set()),
    f"{_AWS}/sage-eval-bcb-generate": (set(), set()),
    f"{_AWS}/sage-eval-bcb-execute": (set(), set()),
    f"{_AWS}/sage-eval-multilingual-grouped": (set(), set()),
    f"{_AWS}/sage-eval-code-grouped": (set(), set()),
    f"{_AWS}/sage-eval-olmes-grouped": (set(), set()),
    f"{_AWS}/sage-eval-safety-grouped": (set(), set()),
    f"{_AWS}/bfcl-eval": (set(), set()),
    f"{_AWS}/openinstruct-rl": (set(), set()),
    "environments/bash/steps/hello": (set(), set()),
    "environments/docker/steps/hello": (set(), set()),
    "environments/runpod/steps/hello": (set(), set()),
    f"{_AWS}/hello": (set(), set()),
}

STEP_YAMLS = sorted(
    [*ASSETS_DIR.glob("**/step.yaml"), *TEMPLATES_DIR.glob("*/steps/**/step.yaml")]
)


def _rel(step_yaml: pathlib.Path) -> str:
    """The step dir, relative to ASSETS_DIR, or templates/<rel> under TEMPLATES_DIR."""
    if step_yaml.is_relative_to(TEMPLATES_DIR):
        return "templates/" + step_yaml.parent.relative_to(TEMPLATES_DIR).as_posix()
    return step_yaml.parent.relative_to(ASSETS_DIR).as_posix()


def test_the_inventory_matches_disk():
    """A new or removed step must be added to (or dropped from) EXPECTED."""
    assert {_rel(p) for p in STEP_YAMLS} == set(EXPECTED)


@pytest.mark.parametrize("step_yaml", STEP_YAMLS, ids=_rel)
def test_every_step_declares_inputs(step_yaml):
    raw = yaml.safe_load(step_yaml.read_text(encoding="utf-8"))
    assert "inputs" in raw, (
        f"{_rel(step_yaml)} declares no `inputs:`. Declare what it reads, or "
        "`inputs: {allow_unknown: true}` with a comment saying why it has none."
    )


@pytest.mark.parametrize("step_yaml", STEP_YAMLS, ids=_rel)
def test_the_declaration_parses_and_matches(step_yaml):
    config = StepConfig.from_yaml(step_yaml)
    required, optional = EXPECTED[_rel(step_yaml)]
    assert set(config.inputs.required) == required
    assert set(config.inputs.optional) == optional


@pytest.mark.parametrize("step_yaml", STEP_YAMLS, ids=_rel)
def test_an_exception_says_why(step_yaml):
    """A step with no named inputs must explain itself above its `inputs:` block."""
    required, optional = EXPECTED[_rel(step_yaml)]
    if required or optional:
        return
    lines = step_yaml.read_text(encoding="utf-8").splitlines()
    # Block (`inputs:`) or flow (`inputs: {allow_unknown: true}`) style.
    at = next(i for i, line in enumerate(lines) if re.match(r"inputs:(\s|$)", line))
    comment = []
    for line in reversed(lines[:at]):
        if not line.startswith("#"):
            break
        comment.insert(0, line.lstrip("#").strip())
    why = " ".join(comment)
    assert len(why.split()) >= 4 and not re.match(
        r"(TODO|FIXME|XXX)\b", why, re.IGNORECASE
    ), f"{_rel(step_yaml)} declares no named inputs without a comment saying why"
