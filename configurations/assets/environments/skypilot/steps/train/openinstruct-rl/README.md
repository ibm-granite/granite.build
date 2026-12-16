# openinstruct-rl (SkyPilot)

Runs reinforcement learning (GRPO) with upstream
[Open-Instruct](https://github.com/allenai/open-instruct) `open_instruct/grpo_fast.py`,
pinned at release v0.3.0. The step trains on a single node and splits the GPUs the
build requests between DeepSpeed learners and vLLM engines that generate the
rollouts. It takes the build's bound base model, trains it on HF datasets or a
staged dataset, scores every rollout with the verifier its row names, and
registers the trained HF model as a `model` artifact. It can also register models
mid-run (rungs).

Rewards come from upstream's verifiers (IFEval constraints, math answers, code
tests, ...) plus two the image adds: `general_rm` and `general_identity_rm`, which
score a reply with a reward model served by the
`space://steps/serve/rm-server` step. Code rows (`code`, `code_stdio`) are
scored by the `space://steps/serve/code-server` step, which runs the model's
programs unsandboxed as your user: read that step's Security section first.

The step runs in its own image: the pinned Open-Instruct source, its locked
training and generation stack (torch, DeepSpeed, Ray, vLLM, transformers), and the
step's scripts.

> **Developing or testing this step?** See `steps/README.md` in the granite.build
> repository for how steps are generated, tested, and published.

## Referencing the step

Point your build's Space at one that provides the step, then reference it by its
stable URI:

```yaml
steps:
  - step_uri: space://steps/train/openinstruct-rl
```

## Inputs and output

| Name | Kind | Required | Type | Purpose |
|---|---|---|---|---|
| `base_model` | input | **yes** | model | The policy to train: a Hugging Face model directory with a `config.json` and a chat template (the prompts are formatted with it, unless `chat_template_path` names another). An `hf://` URI or a prior-step model binding. |
| `dataset` | input | no | dataset | Training data as a staged file or directory of `.jsonl`, `.json` or `.parquet` files (for example an `hf:///datasets/...` URI), in `dataset_format`. See [Data](#data). |
| `rm_url` | input | no | fileset | The reward model's URL: bind an rm-server target's `rm_url` output (a `mem://` value). Needed by `general_rm` / `general_identity_rm` rows. |
| `rm_token_file` | input | with `rm_url` | fileset | The reward model server's bearer-token file: bind the same rm-server target's `rm_token_file` output (the file's path on shared storage, never the token). The reward-model verifiers send the token with every request; the step refuses `rm_url` without it. |
| `code_url` | input | no | fileset | The code server's URL: bind a code-server target's `code_url` output. Needed by `code` / `code_stdio` rows. |
| `code_token_file` | input | with `code_url` | fileset | The code server's bearer-token file: bind the same code-server target's `code_token_file` output (the file's path on shared storage, never the token). The code verifier sends the token with every request; the step refuses `code_url` without it. |
| `model` | output | no | model | The trained HF model, registered under `openinstruct_rl_config.output` (default `model`). |
| `<output>_step_<N>` | output | no | model | With `hf_rungs`, one servable HF model per rung, registered mid-run. The target declares one per rung (`env://{{ binding.path }}`). |

**Exactly one data source.** Bind a `dataset` input, or set
`openinstruct_rl_config.dataset_mixer_list`. Setting both, or neither, fails the
build at step creation.

Before training, the step checks on the node that `base_model` is a model directory,
that a bound `dataset` and a `chat_template_path` exist, that the bound URLs are
`http(s)://` URLs, and that nothing still holds an unrendered `{{ ... }}`.

## Config contract (openinstruct_rl_config)

| Field | Type | Default | Meaning |
|---|---|---|---|
| `output` | string | `model` | Name of the declared target output (type `model`) to register. One word, no double quote. |
| `output_path` | string | `""` | Where the trained model is written and registered from. Empty means `./model_output` in the per-target workdir, which teardown removes: set shared storage here when a downstream target reads the model, and use the same path in the output's `env:///` uri. |
| `hf_rungs` | string | `""` | `step:<N>[,<N>...]`: also save and register a servable model after each of these training steps, while training continues. Each N is at least 2 and at most the run's last step. Empty: only the final model. See [Rungs](#rungs). |
| `rungs_path` | string | `""` | Where the rungs go, one `step_<N>` dir each. Empty means `<output_path>.rungs`. Cleared at the start of every run. |
| `rung_watch_interval_seconds` | int | `60` | Seconds between the rung watcher's sweeps. |
| `dataset_mixer_list` | map | `{}` | HF dataset id to a fraction (`<= 1.0`) or a row count, rendered as `--dataset_mixer_list <id> <value> ...`. Rows must already be in upstream's format. |
| `dataset_mixer_list_splits` | list | `["train"]` | Split names for `dataset_mixer_list`. |
| `dataset_format` | string | `native` | The bound `dataset`'s row format: `native` or `fork`. See [Data](#data). |
| `dataset_samples` | number | `1.0` | Fraction (`<= 1.0`) or row count of the bound dataset to train on. |
| `add_general_reward` | bool | `false` | Also score every row of the bound dataset with the reward model (`general_rm`). Needs `rm_url`. |
| `identity_system_prompt` | string | `""` | For `fork` rows marked `general_identity`: the system prompt the reward model scores the reply under. The policy's own prompt is unchanged. Needs `rm_url`. |
| `identity_keywords` | list | `[]` | Keywords a `general_identity` reply earns a bonus for (case-insensitive substrings). |
| `identity_keyword_bonus` | number | `2.0` | The bonus for containing all `identity_keywords`, paid pro rata. |
| `learners` | int | `0` | GPUs for DeepSpeed learners. `0`: the GPUs the engines leave, or half the node's GPUs (rounded down) when `vllm_engines` is `0` too. Each side needs at least one GPU (except on a one-GPU node), or the step fails before training. |
| `vllm_engines` | int | `0` | GPUs for vLLM engines. `0`: the GPUs the learners leave. On a one-GPU node both share it. |
| `chat_template_path` | string | `""` | The absolute path of a Jinja chat-template file on the node, passed as `--chat_template_name <path>`. Do not also set `args.chat_template_name`. |
| `args` | map | `{}` | Any other `grpo_fast.py` flag, rendered as `--<key> <value>`. See [Passing grpo_fast.py flags](#passing-grpo_fastpy-flags-args). |
| `image_id` | string | the step's published image | The step's image. Override it with another image or, on SLURM, a `.sqsh` path. `docker:` is added when missing. |

Config errors fail the build at step creation, with a message that starts
`openinstruct-rl:`.

GPUs are requested by the build, through
`launcher_config.resources.accelerators` (for example `"H100:8"`). A build without a
GPU request is refused. The step is single-node: a `num_nodes` above 1 is refused.

## Data

grpo_fast trains on rows of `messages` (the prompt; a trailing assistant reply is
dropped), `ground_truth` and `dataset` (the verifier that scores the reply against
that ground truth). Both may be lists, one label per verifier, and the rewards are
summed. The step converts a bound `dataset` into one JSONL file of such rows, with
every label as a string (a code row's list of tests becomes its JSON). grpo_fast
takes every message but the last as the prompt when a row has more than one, so the
step ends each such prompt with an empty assistant reply for it to drop: a
`[system, user]` prompt keeps its question.

`dataset_format: native` takes rows already in that format, such as
`allenai/RLVR-GSM` (`dataset: gsm8k`) or a code-RL set (`dataset: code`, the
ground truth a list of `assert` lines).

`dataset_format: fork` takes the row format of IBM's earlier Open-Instruct fork:
`dataset` is a list (or its JSON) of IFEval constraint ids such as
`keywords:existence`, plus optionally `general` or `general_identity`, and
`extra_info` maps each id to `{"instruction_kwargs": {...}}`. Each row becomes:

- `ifeval`, with all of the row's constraints in one label. Upstream's IFEval
  verifier pays the fraction of constraints met, times `verification_reward`. The
  fork paid each constraint 0 or `verification_reward` and averaged, which is the
  same, so IF-only rows score the same. Rows that mix IF constraints with a
  reward-model reward may combine differently: the fork averaged the rewards,
  upstream sums them. The constraint checks are upstream's IFEvalG; they have not
  been verified identical to the fork's.
- `general_rm` for a `general` row, and for every row under `add_general_reward`.
- `general_identity_rm` for a `general_identity` row (see `identity_*` above).

The fork's `ground_truth`, `score` and `thinking_row` columns are not used.

### Reward-model rewards

`general_rm` posts the prompt plus the reply to the rm-server's `/get_scores` and
adds the score to the reward **unscaled**, as the fork did: the verifier's weight is
`1 / verification_reward`, which cancels the multiplier upstream applies to every
verifier. A reward model that cannot be reached, or that returns anything but one
finite score, is retried five times and then fails the run, rather than training on a
silent 0. The fork also gave a reply that did not stop a fixed reward; upstream's
equivalent is `args: {non_stop_penalty: true, non_stop_penalty_value: -40}`.

## Rungs

grpo_fast saves a Hugging Face model every `save_freq` steps. With `hf_rungs`, the
step sets `--save_freq` to the greatest common divisor of the rungs. A watcher then
moves each listed rung into `rungs_path` as soon as grpo_fast marks it complete,
finalizes it like the final model, and registers it as `<output>_step_<N>` while
training continues. A target bound to that output dispatches mid-run. Saves at other
multiples are not registered and are deleted with the staging dir.

A rung past the run's last step fails at step creation. The last step is
`total_episodes // (num_unique_prompts_rollout * num_samples_per_prompt_rollout)`,
from `args`, or upstream's defaults (100000, 16 and 4: 1562 steps). A declared rung
that is never registered fails the step.

```yaml
outputs:
  model:        {uri: "env:///shared/run/model", type: model}
  model_step_100: {uri: "env://{{ binding.path }}", type: model}
  model_step_200: {uri: "env://{{ binding.path }}", type: model}
...
openinstruct_rl_config:
  output_path: /shared/run/model
  hf_rungs: "step:100,200"
```

## Passing grpo_fast.py flags (args)

`args` keys are full `grpo_fast.py` flag names. A list becomes repeated values, a
bool becomes `true` or `false`, and `null` is omitted. Flags the step sets itself are
refused at step creation, along with any abbreviation of one:

- the model, the output dir, and the data (`dataset_mixer_list` and its splits);
- saving (`save_freq`, `checkpoint_state_freq`);
- the GPU split (`num_learners_per_node`, `vllm_num_engines`, `single_gpu_mode`,
  `num_nodes`);
- the code server URL (`code_api_url`);
- tracking and the Hub push, and the Beaker and GCS hooks.

The step runs with `--push_to_hub false`, `--with_tracking false`, and
`WANDB_MODE=disabled`.

Common flags: `total_episodes`, `num_unique_prompts_rollout`,
`num_samples_per_prompt_rollout`, `max_prompt_token_length`, `response_length`,
`pack_length` (at least prompt plus response length), `learning_rate`, `beta`,
`temperature`, `deepspeed_stage`, `vllm_gpu_memory_utilization`, `seed`.

## Example

```yaml
targets:
  train:
    environment_uri: space://environments/skypilot/slurm
    inputs:
      base_model: {uri: "hf:///ibm-granite/granite-3.3-2b-instruct"}
    outputs:
      model: {uri: "env:///model", type: model}
    steps:
      - step_uri: space://steps/train/openinstruct-rl
        config:
          launcher_config:
            resources: {accelerators: "H100:8"}
          openinstruct_rl_config:
            dataset_mixer_list: {"allenai/RLVR-GSM": 1.0}
            args:
              total_episodes: 200000
              num_unique_prompts_rollout: 64
              num_samples_per_prompt_rollout: 8
              response_length: 1024
              pack_length: 2048
```

For reward-model and code rewards, `recipes/post-training/rl` in the granite.build
repository runs the rm-server and code-server steps next to the trainer and binds
their URLs and token files.

Both servers refuse requests without their tokens. The trainer reads the token
files at start-up, so a missing or empty file fails the run then, instead of every
code row scoring 0 or every reward-model request being refused.
