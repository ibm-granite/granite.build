# openinstruct-sft (SkyPilot)

Runs supervised fine-tuning (SFT) with upstream
[Open-Instruct](https://github.com/allenai/open-instruct) `open_instruct/finetune.py`,
pinned at release v0.3.0. Training runs under `accelerate launch`, with DeepSpeed
ZeRO-3 by default. The step trains on a single node and uses the GPUs the build
requests. It runs on any SkyPilot endpoint (cloud or SLURM). It takes the build's
bound base model, trains it on HF datasets or a staged dataset, and registers the
trained HF model as a `model` artifact. ClearML experiment tracking turns on
automatically when server credentials are present in the step env.

The step runs in its own image. The image bakes in the pinned Open-Instruct source,
its locked training stack (torch, accelerate, DeepSpeed, transformers), `clearml`,
and the step's scripts.

> **Developing or testing this step?** See `steps/README.md` in the granite.build
> repository for how steps are generated, tested, and published.

## Referencing the step

Point your build's Space at one that provides the step, then reference it by its
stable URI:

```yaml
steps:
  - step_uri: space://steps/train/openinstruct-sft
```

## Inputs and output

Inputs are assetstore bindings (portable across endpoints), not `file_mounts`.
`hf://` inputs are staged on the node before training.

| Name | Kind | Required | Type | Purpose |
|---|---|---|---|---|
| `base_model` | input | **yes** | model | The model to fine-tune. Must be a Hugging Face model directory with a `config.json` at its root. An `hf://` URI or a prior-step model binding. Passed as `--model_name_or_path <path>`. |
| `dataset` | input | no | dataset | Training data as a staged dataset dir (for example an `hf:///datasets/...` URI). Passed as `--dataset_mixer_list <path> 1.0`. |
| `tokenized_dataset` | input | no | dataset | Training data already tokenized: a directory written by `datasets.save_to_disk` (a `Dataset`, or a `DatasetDict` with a `train` split) whose columns include `input_ids`, `attention_mask` and `labels`. Passed as `--tokenized_data <path>`; the step skips tokenization and `dataset_mixer_list_splits`. |
| `model` | output | no | model | The trained HF model. Registered under the name in `openinstruct_sft_config.output` (default `model`). |
| `<output>_epoch_<N>`, `<output>_step_<N>` | output | no | model | With `hf_rungs`, one servable HF model per rung, registered mid-run. The target declares one per rung (`env://{{ binding.path }}`). See [Rungs: models mid-run](#rungs-models-mid-run). |

**Exactly one data source.** Bind a `dataset` input, bind a `tokenized_dataset`
input, or set `openinstruct_sft_config.dataset_mixer_list`. Setting more than one, or
none, fails the build at step creation, before any node is provisioned.

The step accepts extra inputs and outputs (`allow_unknown: true`), so a recipe can
bind other inputs purely to order targets.

Before training, the step checks on the node that `base_model` is a directory with
a `config.json`, that a bound `dataset` exists, that a bound `tokenized_dataset` is a directory
holding `dataset_info.json` or `dataset_dict.json`, that a `chat_template_path` is a
file, and that no path still holds an
unrendered `{{ ... }}` (a misspelled binding name).

## Config contract (openinstruct_sft_config)

All fields live under the step's `config.openinstruct_sft_config`.

| Field | Type | Default | Meaning |
|---|---|---|---|
| `output` | string | `model` | Name of the declared target output (type `model`) to register: the artifact marker's ID. Must be one word with no double quote. |
| `output_path` | string | `""` | Where the trained HF model is written and registered from. Empty means `./model_output` in the per-target workdir, which teardown removes. See [When a downstream target reads the model](#when-a-downstream-target-reads-the-model). |
| `hf_rungs` | string | `""` | `epoch:<N>[,<N>...]` or `step:<N>[,<N>...]`: also save and register a servable model at each of these points of the run, while training continues. Empty: only the final model. See [Rungs: models mid-run](#rungs-models-mid-run). |
| `rungs_path` | string | `""` | Where the rungs are written, one `epoch_<N>` or `step_<N>` dir each. Empty means `<output_path>.rungs`. Cleared at the start of every run. Refused without `hf_rungs`. |
| `rung_watch_interval_seconds` | int | `60` | Seconds between the rung watcher's sweeps. |
| `dataset_mixer_list` | map | `{}` | HF dataset id to a fraction (`<= 1.0`) or a sample count, rendered as `--dataset_mixer_list <id> <value> ...`. Exactly one of this, a bound `dataset` or a bound `tokenized_dataset` supplies the training data. |
| `dataset_mixer_list_splits` | list | `["train"]` | Split names, rendered as `--dataset_mixer_list_splits <split> ...`. Must be a non-empty list. |
| `deepspeed_config` | string | `stage3_no_offloading_accelerate.conf` | A file under the image's `/opt/open-instruct/configs/ds_configs/`. Empty means plain accelerate (no DeepSpeed). A value containing `/` is refused. |
| `accelerate_config` | string | `""` | A file under the image's `/opt/openinstruct-sft/accelerate/`, passed as `accelerate launch --config_file`; the step's own launch flags (processes, mixed precision) override its keys. The image ships `fsdp_full_shard.yaml` (FSDP full shard, transformer-based wrap). Requires `deepspeed_config: ""`. A value containing `/` is refused. |
| `chat_template_path` | string | `""` | The absolute path of a Jinja chat-template file on the node, passed as `--chat_template_name <path>`; the image's `finetune.py` reads a `chat_template_name` that is an existing file as the template itself. Do not also set `args.chat_template_name`. |
| `mixed_precision` | string | `bf16` | Passed to `accelerate launch --mixed_precision`. |
| `args` | map | `{}` | Any other `finetune.py` flag, rendered as `--<key> <value>`. Keys are full `finetune.py` flag names: an abbreviation of a step-owned flag is refused at step creation, any other fails the run. See [Passing finetune.py flags (args)](#passing-finetunepy-flags-args). |
| `image_id` | string | the step's published image | The step's image, filled in when the step is generated. Override it with another image or, on SLURM, optionally a `.sqsh` path (SLURM environments with a `slurm_image_cache` cache the registry image themselves). `docker:` is added when missing. |
| `clearml_enabled` | string | `auto` | `auto` (on iff `CLEARML_API_HOST`, `CLEARML_API_ACCESS_KEY` and `CLEARML_API_SECRET_KEY` are all set in the step env), `true`, or `false`. |
| `clearml_project` | string | `""` | ClearML project. Empty means `openinstruct-sft`. Used only when ClearML is on. |
| `clearml_task_name` | string | `""` | ClearML task name. Empty means `finetune`. Used only when ClearML is on. |

Config errors fail the build at step creation, with a message that starts
`openinstruct-sft:`. Examples:

- more than one data source, or none;
- an `accelerate_config` containing `/`, or set together with a `deepspeed_config`;
- `chat_template_path` together with `args.chat_template_name`;
- `args.reduce_loss: sum` together with `args.use_liger_kernel: true`;
- an empty or multi-word `output`;
- a bad `clearml_enabled`;
- in `args`: a key that is not a bare flag name (it holds `=`, a leading `-` or
  whitespace, or is empty), a step-owned flag, an abbreviation of one, or a `no_*`
  key; a value, or list item, that starts with `-` followed by anything but a digit
  or `.` (`-x`, `--x`, `--`).

The step also fails at step creation, with gbserver's own message, unless the `num_nodes`
the launch would use is 1: the step sets `single_node: true`, and of `compute_config`, the
step's launcher config and `launcher_config`, the last one set wins. `1.0`, and a string
such as `"01"` that reads as the integer 1, count as 1.

## Passing finetune.py flags (args)

Each `args` entry becomes `--<key>` followed by its value, after the step's own
flags. Every value reaches `finetune.py` as its own argv word, byte for byte, so a
value with spaces or quotes is never word-split. `$MY_VAR` is therefore a literal,
not an expansion. Parameterise the build with `$${PARAM}` instead.

Keys must be full `finetune.py` flag names, never abbreviations: the step's
`finetune.py` parses with prefix matching off. A key that is not a flag, or is a
prefix of one, such as `learning_rat` or `max_seq_len`, fails the run with
`ValueError: Some specified arguments are not used by the HfArgumentParser` rather
than silently setting a flag. A `_` in a name may be written `-`.

| YAML value | Renders as |
|---|---|
| scalar: `max_seq_length: 4096` | `--max_seq_length 4096` |
| list: `dataset_transform_fn: [a, b]` | `--dataset_transform_fn a b` (repeated values) |
| bool: `gradient_checkpointing: true` | `--gradient_checkpointing true` (`false` renders `false`) |
| `no_*` key: `no_fused_optimizer: true` | refused at step creation (`--no_<flag>` takes no value); write `fused_optimizer: false` |
| null: `seed: null` | omitted |
| empty list: `foo: []` | refused at step creation (`--foo` alone would take the next flag as its value) |
| map | refused at step creation |
| value starting with `-` and a non-digit: `[a, --output_dir, /x]`, `"--output_dir=/x"` | refused at step creation (`finetune.py` would read it as a flag); a `-` followed by a digit or `.` (a negative number such as `-0.5`, `-1` or `-.5`), and a lone `-`, render as usual |

The step sets these flags itself, so they are refused in `args` at step creation:
as keys, including their `-` spellings and abbreviations (`output_d` or `push_to` is
refused), and inside values, since any value that starts with `-` followed by anything
but a digit or `.` is refused. (A negative number in exponent form passes this check,
but `finetune.py`'s parser reads it as a flag, so the run fails. A small YAML float
such as `-0.00001` renders in that form, `-1e-05`; quote it, `"-0.00001"`, to pass it
as written.)

```
model_name_or_path, output_dir, dataset_name, dataset_mixer, dataset_mixer_list,
dataset_mixer_list_splits, with_tracking, report_to, wandb_entity, push_to_hub,
try_launch_beaker_eval_jobs, try_auto_save_to_beaker, do_not_randomize_output_dir,
resume_from_checkpoint, dataset_local_cache_dir, dataset_cache_mode,
no_push_to_hub, no_try_launch_beaker_eval_jobs, no_try_auto_save_to_beaker,
tokenized_data
```

Use the `base_model`/`dataset`/`tokenized_dataset` inputs, `output_path`, `dataset_mixer_list(_splits)`
or `clearml_*` instead. The step always passes `--push_to_hub false`,
`--try_launch_beaker_eval_jobs false`, `--try_auto_save_to_beaker false`,
`--do_not_randomize_output_dir` and `--dataset_cache_mode local`
(`dataset_cache_mode: hf` would push the tokenized dataset to the Hub as
`<hf_user>/dataset-mix-cached` whenever `HF_TOKEN` is set).

Example:

```yaml
openinstruct_sft_config:
  args:
    chat_template_name: tulu
    max_seq_length: 4096
    per_device_train_batch_size: 1
    gradient_accumulation_steps: 4
    learning_rate: 5.0e-06
    num_train_epochs: 2
    gradient_checkpointing: true
    seed: null            # omitted: finetune.py's default applies
```

## GPUs

The step requests no GPUs itself. Request them in the build with
`launcher_config.resources.accelerators`:

```yaml
config:
  launcher_config:
    resources:
      accelerators: "A100-80GB:8"
  compute_config:
    num_nodes: 1
```

The step uses all of them. It launches one process per GPU, taking the count from
`$SKYPILOT_NUM_GPUS_PER_NODE` (falling back to `nvidia-smi -L`). A build with neither
`accelerators` nor a GPU `instance_type` fails at step creation, before a node is
provisioned; a node that still has no GPUs fails before training. There is no
`gpu_model` or `num_gpus_per_node` key. `compute_config.num_nodes` must be `1`, and so
must `launcher_config.num_nodes` when set.

## ClearML tracking

`clearml_enabled` decides whether ClearML is used:

| Value | Behaviour |
|---|---|
| `auto` (default) | On only when all three of `CLEARML_API_HOST`, `CLEARML_API_ACCESS_KEY` and `CLEARML_API_SECRET_KEY` are set in the step env. Otherwise off, with no error. |
| `true` | Always on. |
| `false` | Always off, even when credentials are present. |

Supply the three `CLEARML_API_*` variables through the build's space secrets
(`config.skypilot.secrets.secret_names_to_use_as_env_variable`). The step never
bakes in a server URL, so it works against any ClearML server.

The project and task come from `clearml_project` and `clearml_task_name` (defaults
`openinstruct-sft` and `finetune`). When on, accelerate's ClearML tracker records
the training scalars (such as `train/loss`) and the hyperparameters.

To track without a server, set `CLEARML_OFFLINE_MODE=1` through
`launcher_config.envs`, with `clearml_enabled: true`. The session is then written
locally on the node:

```yaml
config:
  launcher_config:
    envs:
      CLEARML_OFFLINE_MODE: "1"
  openinstruct_sft_config:
    clearml_enabled: true
```

wandb is always disabled (`WANDB_MODE=disabled`): `finetune.py` requires a wandb
tracker whenever tracking is on, so the step runs a no-op wandb next to ClearML.

## When a downstream target reads the model

The default `output_path` lands in the per-target workdir, which is removed at
teardown. That is fine for a terminal target. If another target binds the `model`
output (an eval, an `hfpush`, a second training stage), write it to shared storage
and use the same path in an `env:///` output URI:

```yaml
      outputs:
        model:
          uri: "env:///shared/models/sft-run1"
          type: model
      steps:
        - step_uri: space://steps/train/openinstruct-sft
          config:
            openinstruct_sft_config:
              output: model
              output_path: /shared/models/sft-run1   # must match the uri above
```

Make the path unique per run (for example with a `$${PARAM}` suffix). A re-run of
the same path replaces the earlier model. To avoid deleting anything else, the step
refuses, before training, an `output_path` that is non-empty and has no
`config.json` at its root, and one that is the staged `base_model`, inside it, or
contains it.

The model is written to `<output_path>.partial` first. It is moved to `output_path`
only after training saved a `config.json`. A run that saves no model registers
nothing.

Before the move, the step makes the saved model ready to serve. Each change is
printed as an `openinstruct-sft: finalize:` line in the log:

- **Weights in the base model's dtype.** FSDP saves its float32 master weights, so
  a bf16 base model would come out twice the size, and vLLM serves float32
  checkpoints in float16 by default. Floating-point tensors are cast to the dtype
  the base model's `config.json` records, which is then written as both `dtype` and
  `torch_dtype`. A base model that records no dtype keeps the saved weights.
- **One copy of a tied embedding matrix.** With `tie_word_embeddings: true`, FSDP's
  gathered state dict stores the shared matrix twice, as `lm_head.weight` and the
  input embedding. A bit-identical `lm_head.weight` is dropped (205 MB of the
  350m model). One that differs is refused: consumers of a tied config would use
  the input embedding for both and serve a model that was not trained.
- **RoPE settings at the top level of `config.json`.** transformers 5 writes them
  only inside `rope_parameters`. vLLM and other consumers on the transformers 4
  schema read the top-level `rope_theta`; without it, granite 4 is served at RoPE
  base 10,000 instead of 10,000,000. Every numeric value in a nested
  `*_parameters` dict is copied to the top level, and the nested dict is kept.
  `use_cache` is turned back on, and keys holding transformers 5's `__float__`
  value are dropped.
- **Published tokenizer defaults.** `padding_side` is set to `right` (training
  pads left), the load-time keys `is_local` and `local_files_only` are removed, and
  `tokenizer.json`'s truncation and padding are cleared. `tokenizer_class` is kept
  as the base model has it, except transformers 5's `TokenizersBackend`, which is
  written as `PreTrainedTokenizerFast` so that transformers 4 can load it.

These are the rules `space://steps/aux/hf-export` applies to a training
checkpoint, so the output needs no export step. If the model cannot be finalized
(for example, a nested RoPE value disagrees with the top-level one), the step
fails and registers nothing.

## Rungs: models mid-run

`hf_rungs` makes the step register a servable model at named points of the run, so
a target bound to one (an eval, say) runs while training continues. That is what a
recipe needs to compare epochs or steps and decide where to stop.

```yaml
    train:
      outputs:
        model:
          uri: "env:///shared/runs/sft-run1/model"
          type: model
        # One output per rung, named <output>_epoch_<N> (or _step_<N>).
        model_epoch_1:
          uri: "env://{{ binding.path }}"
          type: model
        model_epoch_2:
          uri: "env://{{ binding.path }}"
          type: model
      steps:
        - step_uri: space://steps/train/openinstruct-sft
          config:
            openinstruct_sft_config:
              output_path: /shared/runs/sft-run1/model
              hf_rungs: "epoch:1,2"
              rungs_path: /shared/runs/sft-run1/rungs
              args:
                num_train_epochs: 3
    eval-epoch-1:
      inputs:
        model:
          binding: train.model_epoch_1
```

- **What a rung is.** `epoch:<N>` is the model after N completed epochs, counted
  from 1. `step:<N>` is the model after optimizer step N. One unit per run.
- **How it is written.** At each rung every rank runs upstream's
  `save_with_accelerate`, the same save the final model gets (FSDP and DeepSpeed
  state are gathered the same way), into `<rungs_path>/epoch_<N>`, then writes
  `COMPLETED` (the `--hf_rungs` patch, `patches/finetune_hf_rungs.py`). Training
  waits for the save; each rung costs one full-model write.
- **How it is registered.** A watcher in the run script sweeps `rungs_path` every
  `rung_watch_interval_seconds`. For each rung with a `COMPLETED` file, it applies
  the final model's finalize (dtype, tied head, RoPE, tokenizer; see above) and
  prints `GB_ARTIFACT_ID:<output>_epoch_<N>`. The monitor reads it on its next log
  retrieval (`log_retrieval_interval_seconds`), and a target bound to the rung is
  dispatched while training goes on. A last sweep after training catches a rung the
  watcher had not reached.
- **Checked before training.** A malformed list is refused at step creation. A rung
  past the end of the run (an epoch above `num_train_epochs`, a step above
  `max_train_steps`) fails before the first training step.
- **Checked after training.** A rung that was never written, or could not be
  finalized, fails the step and the final model is not registered: a target bound
  to a missing rung would otherwise wait forever. Rungs registered before a training
  failure stay registered.
- **Not `checkpointing_steps`.** Upstream's `--checkpointing_steps` saves training
  state (`accelerator.save_state`), which no server loads, and its cleanup removes
  only `output_path`'s checkpoints. Rungs are independent of it. `rungs_path` must
  not overlap `output_path`, its `.partial` staging dir or the base model.
- **On a retry.** Every run starts fresh, so a retried target clears `rungs_path`,
  trains again and registers every rung again at the same paths. gbserver accepts
  the re-registration within one build, and with `target_reuse_enabled` it reuses a
  bound target that already succeeded instead of re-running it: such an eval keeps
  the score of the previous attempt's weights.

## Running on SLURM

The same step runs on a SkyPilot SLURM endpoint (for example
`space://home/environments/skypilot-slurm`). What differs from a cloud
endpoint:

- **The image is cached automatically.** SLURM environments with a `slurm_image_cache`
  block (the `skypilot-slurm` template has one) import the step's registry image once into a shared
  `.sqsh` and launch every later run from it. The first run on a cold cache imports
  it in a CPU job before the GPU job starts (about 10 minutes for this 11 GB image
  once the CPU job starts, plus queueing); later runs start the container in seconds. No manual `enroot` import and no `image_id`
  override are needed. To pin a `.sqsh` you built yourself, set `image_id` to its
  path; the step adds `docker:`, and Pyxis gets the path as is.
- **Request memory.** On SLURM, gbserver sends `compute_config` memory only on
  clusters that track memory, and SkyPilot's default without it is 1 GB per CPU
  (4 GB per CPU with GPUs). Request memory in `launcher_config.resources`, which
  wins on every cluster, as bare GiB, as a string:

  ```yaml
  launcher_config:
    resources:
      accelerators: "{{ environment.variables.GPU_TYPE }}:1"
      memory: "64"
  ```

- **Match the partition's GPU type.** `accelerators` becomes a typed GRES request
  (`--gres=gpu:<type>:<count>`). Use a type the partition has and that the
  partition's GPU constraint allows. Environments created from the `skypilot-slurm`
  template define `GPU_TYPE`, the GPU model that the environment's GPU partition
  and its constraint schedule jobs on, so request
  `accelerators: "{{ environment.variables.GPU_TYPE }}:<count>"`. In an
  environment that does not define `GPU_TYPE`, use the partition's GPU type
  literally (for example `H200:<count>`).
- **Inputs are staged by their own steps.** SLURM endpoints stage `hf://` inputs
  with separate hfpull jobs onto shared storage, so a build shows one extra step per
  `hf://` input.

## Example build.yaml

Single-node SFT of a Granite base model on 10,000 samples of an HF dataset. The
`$${...}` values come from a parameter file.

```yaml
    train:
      environment_uri: $${ENVIRONMENT_URI}
      inputs:
        base_model:
          uri: "$${BASE_MODEL}"
      outputs:
        # The trained HF model; openinstruct_sft_config.output names this entry.
        model:
          uri: "$${MODEL_URI}"
          type: model
      steps:
        - step_uri: space://steps/train/openinstruct-sft
          config:
            poll_interval_seconds: $${POLL_INTERVAL_SECONDS}
            launcher_config:
              resources:
                # GPUs are requested here; the step uses all of them.
                accelerators: "$${ACCELERATORS}"
            compute_config:
              num_nodes: 1
            openinstruct_sft_config:
              dataset_mixer_list:
                "$${DATASET}": $${DATASET_SAMPLES}
              clearml_project: "$${CLEARML_PROJECT}"
              # Any finetune.py flag, as --<key> <value>.
              args:
                chat_template_name: tulu
                max_seq_length: 4096
                per_device_train_batch_size: 1
                gradient_accumulation_steps: 4
                learning_rate: 5.0e-06
                lr_scheduler_type: linear
                warmup_ratio: 0.03
                num_train_epochs: 2
                gradient_checkpointing: true
                logging_steps: 1
                seed: 123
```

With parameters such as:

```yaml
# The rendered skypilot-aws template (make templated-envs); any environment URI works.
ENVIRONMENT_URI: "space://home/environments/skypilot-aws"
BASE_MODEL: "hf:///ibm-granite/granite-3.3-2b-base"
MODEL_URI: "env:///model"
ACCELERATORS: "A100-80GB:8"
DATASET: "allenai/tulu-3-sft-mixture"
DATASET_SAMPLES: 10000
CLEARML_PROJECT: "openinstruct-sft"
POLL_INTERVAL_SECONDS: 300
```

To train on your own data, bind a `dataset` input and remove `dataset_mixer_list`:

```yaml
      inputs:
        base_model:
          uri: hf:///ibm-granite/granite-3.3-2b-base
        dataset:
          uri: hf:///datasets/my-org/my-sft-data
```

## Pre-tokenized data, summed loss, FSDP and a chat-template file

Four build-time patches (see the README's Patches section) add what recipes written
for a forked `finetune.py` relied on. The fork's flags map onto this step as follows:

| Fork flag | This step |
|---|---|
| `--tokenized_data <dir>` | the `tokenized_dataset` input |
| `--reduce_loss sum` | `args.reduce_loss: sum` (default `mean`: upstream's per-token mean). `sum` adds the token losses of each micro-batch, ignoring `-100` labels; it is refused with `sequence_parallel_size > 1`, and with `use_liger_kernel: true` (liger's fused cross-entropy returns the mean and no logits; the fork turned the fused loss off instead) |
| `--padfree` | `args.packing: true` (padding-free collator; it labels each sequence boundary `-100`, so `sum` stays per-sequence) |
| `--chat_template <file>` | `chat_template_path` |
| FSDP via accelerate | `accelerate_config: fsdp_full_shard.yaml` with `deepspeed_config: ""` |

Example:

```yaml
      inputs:
        base_model:
          uri: $${BASE_MODEL_URI}
        tokenized_dataset:
          uri: $${TOKENIZED_DATA_URI}
      config:
        openinstruct_sft_config:
          deepspeed_config: ""
          accelerate_config: fsdp_full_shard.yaml
          chat_template_path: $${CHAT_TEMPLATE_PATH}
          args:
            packing: true
            reduce_loss: sum
            max_seq_length: 4096
```

## Notes and limitations

- **Hybrid Mamba models and `packing`.** The image has no `mamba_ssm` or
  `causal_conv1d` kernels, so a hybrid model's Mamba layers (Granite 4.0 "H"
  models, for example) run transformers' slower PyTorch path, which does not keep
  packed sequences apart. Leave `args.packing` off for such a model. Models whose
  layers are all attention, such as the dense Granite 4.0 models, are unaffected.

- **Single node only.** The step sets `single_node: true`, so gbserver refuses, when it
  creates the step, a resolved `num_nodes` other than 1 (`1.0` and `"01"` count as 1): of
  `compute_config`, the step's launcher config and `launcher_config`, the last one set
  wins. With more nodes, each would run its own single-node training.
- **`finetune.py` is deprecated upstream, and pinned here.** Upstream favours
  `olmo_core_finetune.py`, which supports only OLMo and Qwen3 configs (no Granite).
  The step pins Open-Instruct v0.3.0 (commit
  `26de99604002d6a7b25a2c5f2ee880e388a21dca`), so upstream changes do not reach you
  unannounced. The commit is recorded as the step metadata `open_instruct_commit`.
- **A model without a chat template needs `args.chat_template_name`** (for example
  `tulu`) or a `chat_template_path`.
- **Every run starts fresh.** There is no resume. `resume_from_checkpoint` is
  step-owned, and each run trains into a fresh staging dir, so a warm-cluster re-run
  never resumes an earlier run. `rungs_path` is cleared the same way.
- **A gated model or dataset needs `HF_TOKEN`** in the step env (a space secret).
- **Progress shows in the step status.** `finetune.py` logs a progress line every
  `args.logging_steps` steps. The step's monitor turns each one into a `RUNNING`
  workload-status event whose `message` is the rest of the line from `Step:`, for
  example `Step: 3, LR: 1.9e-05, Loss: 0.7012, TPS: 1234.5`.
