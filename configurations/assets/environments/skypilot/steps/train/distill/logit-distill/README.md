# logit-distill (SkyPilot / LSF or SLURM)

Distils a small **student** from a larger **teacher** with the GOLD trainer (generalized
JSD, `gb_steps_post_training.distillation.gold`), multi-node via the SkyPilot LSF or SLURM
cloud (one step, both subtypes).
The step renders the trainer's config, assigns each node its role (trainer, or vLLM server
on the on-policy path) and starts `accelerate` with that node's rank. It registers the
checkpoint directory as a `model` artifact, and optionally each intermediate checkpoint as
soon as it is written.

> **Developing or testing this step?** See `steps/train/distill/logit-distill/skypilot/README.md` in the
> granite.build repository for how the step is generated, tested, and published — including
> the opt-in that runs the real two-node BlueVela build test.

## Referencing the step

Point your build's Space at one that provides the step, then reference it by the stable
`space://steps/train/distill/logit-distill` URI:

```yaml
steps:
  - step_uri: space://steps/train/distill/logit-distill
```

## Config contract (`gold_config`)

The trainer's settings live under `config.gold_config`. Checkpoint emission, resume and
the monitor are top-level `config` keys. The trainer source has no config field at all —
it's baked into the shared GPU image (see [Source delivery](#source-delivery)).

The student, teacher and corpus are no longer config fields; they are the required
`student`, `teacher` and `corpus` target inputs — see [Inputs](#inputs) below. The
student is also, on the on-policy path, the model the vLLM server nodes serve, and must
share a tokenizer with the teacher (see
[Choosing a student/teacher pair](#choosing-a-studentteacher-pair)). The corpus **must be
think-filtered** (`*_nothink.jsonl`): an assistant completion containing an inline
`<think>...</think>` breaks GOLD's completion extraction.

### Optional

#### Code and run naming

| Field | Type | Purpose |
|---|---|---|
| `ds_config` | string | DeepSpeed ZeRO-3 `accelerate` config, relative to `$DISTILL_HOME` (`/opt/distill`, where the image bakes the trainer and the shared configs). Default: `configs/deepspeed/accelerate_deepspeed_zero3.yaml`. |
| `run_name` | string | Names the checkpoint directory and the rendered config. The node count is appended at run time, from the allocation (`<run_name>_node<N>`), so the two cannot disagree. Default: `gold`. |

#### Weight residency

| Field | Type | Purpose |
|---|---|---|
| `check_weight_residency` | boolean | Refuse to start when the student or teacher path names weights GPFS has migrated to tape. See [Weight residency refusal](#weight-residency-refusal). Default: `true`. |
| `allow_offline_weights` | boolean | Proceed through the OFFLINE refusal anyway; announces itself in the log. For when you know the recall is already running. Default: `false`. |

#### Training hyperparameters

| Field | Type | Purpose |
|---|---|---|
| `num_train_epochs` | number | Epochs over the `corpus` input. Default: `1.0`. |
| `max_steps` | integer | Cap the run by optimizer steps rather than epochs. `0` leaves the key out of the rendered config, so an epoch-bounded run is unaffected; any positive value overrides `num_train_epochs` in the trainer. One epoch of the 802,027-row reference corpus is 4,177 steps at effective batch 192. Default: `0`. |
| `data_seed` | integer | Seed for the training data sampler only. `-1` leaves the key out, so the sampler follows the trainer's `seed` (42). Set it when initialising from another run's checkpoint over the same corpus, or the new run draws the very batches the old one trained on. `0` is a valid seed. Default: `-1`. |
| `learning_rate` | number | Peak learning rate. Rendered as a YAML float. Default: `1.0e-05`. |
| `min_lr` | number | Floor of the `cosine_with_min_lr` schedule; rendered under `lr_scheduler_kwargs`, not at the top level. Default: `1.0e-06`. |
| `warmup_ratio` | number | Warmup fraction of the schedule, in `[0, 1)`. Rendered as the trainer's `warmup_steps`, which reads a value below 1 as a ratio (transformers 5.16 removed `warmup_ratio`). Default: `0.05`. |
| `adam_beta2` | number | Adam's `beta2`, in `(0, 1)`. `-1` leaves the key out and the trainer keeps `0.999` (a second-moment horizon of ~1,000 steps; `0.95` is ~20). Default: `-1.0`. |
| `train_sampling_strategy` | string | The training sampler: `random`, `sequential` or `group_by_length`. Empty leaves the key out (the trainer's `random`). `sequential` feeds the corpus in file order, the only way a corpus whose row order is part of its design reaches the trainer in that order. Default: `""`. |
| `lr_scheduler_type` | string | Scheduler. Default: `cosine_with_min_lr`. |
| `per_device_train_batch_size` | integer | Per-GPU batch. Default: `1`. |
| `gradient_accumulation_steps` | integer | Effective batch is `per_device x grad_accum x nodes x gpus_per_node`; see [Things that will bite](#things-that-will-bite). Default: `6`. |
| `max_completion_length` | integer | Maximum completion tokens. Default: `4096`. |
| `max_length` | integer | Maximum sequence length; also the vLLM server's `--max-model-len` on the on-policy path. Default: `16384`. |
| `gradient_checkpointing` | boolean | Activation checkpointing. Default: `true`. |
| `save_strategy` | string | `steps` pairs with `save_steps` and is what every validated reference config sets; `no` turns checkpointing off without editing the step. Default: `steps`. |
| `save_steps` | integer | Save interval in optimizer steps. Default: `500`. |
| `save_total_limit` | integer | Checkpoints kept. Keep it high; see [Things that will bite](#things-that-will-bite). Default: `20`. |
| `logging_steps` | integer | Logging interval in optimizer steps. Default: `5`. |
| `dataset_num_proc` | integer | Processes for dataset preprocessing. Default: `64`. |

#### GOLD loss

| Field | Type | Purpose |
|---|---|---|
| `temperature` | number | Distillation temperature. Default: `1.0`. |
| `lmbda` | number | Fraction of on-policy (student-generated) training. `0.0` => off-policy: every node trains on the fixed dataset. `> 0` needs `vllm_num_servers > 0`; the renderer refuses it otherwise (TRL's in-process generation path would mask every generated EOS when pad == eos). Default: `0.0`. |
| `beta` | number | Generalized JSD interpolation: `0.0` = forward KL, `1.0` = reverse KL. Default: `0.0`. |
| `use_liger_fused_jsd` | boolean | Fused Liger JSD kernel. **Leave false:** granite's `logits_scaling=10` overflows the fused bf16 kernel and gives NaN loss. Default: `false`. |
| `loss_arm` | string | The objective as a validated preset instead of free boolean combinations; see [Loss arms](#loss-arms). Empty means unchanged — the flags above stay authoritative. Default: `""`. |
| `response_template` | string | Locates the completion span for loss masking (the nothink chat template has no `{% generation %}` tag). Must match the pair's chat markup; see [Choosing a student/teacher pair](#choosing-a-studentteacher-pair). A trailing line boundary must be written as the two-character escape `\n`; see [Response template escape](#response-template-escape). Default: `<|im_start|>assistant`. |

#### Pre-launch checks

| Field | Type | Purpose |
|---|---|---|
| `check_corpus_tokenizer` | boolean | Verify the student's tokenizer is the one the corpus was built with, before the config is rendered. Worth turning on for any build that chains the `space://steps/train/distill/data-prep` step into this one, because a mismatch does not error — it trains on mis-segmented text at full speed with a falling loss. Default: `false`. |
| `verify_trainer_accepts_keys` | boolean | Check every emitted key that upstream trl's `GOLDConfig` does not define (the on-policy shaping pair, `min_completion_length`, the lmbda ramp window, `stop_at_step`) against the delivered trainer's dataclass, and refuse before `accelerate` launches. Only emitted keys are checked, so a build leaving them at their defaults never triggers it. Set false only to render deliberately against a trainer you know differs. Default: `true`. |

#### NCCL and distributed diagnostics

| Field | Type | Purpose |
|---|---|---|
| `nccl_debug` | string | `NCCL_DEBUG`. Empty disables NCCL's own logging. `INFO` (with `nccl_debug_subsys: INIT,NET`) shows which transport and HCA each rank selected — the only way to tell an IB path from a silent TCP fallback, or to see where a collective stalls. Default: `""`. |
| `nccl_debug_subsys` | string | `NCCL_DEBUG_SUBSYS`. Default: `INIT,NET`. |
| `nccl_timeout_ms` | integer | Collective timeout (`TORCH_NCCL_TIMEOUT_MS` and `NCCL_TIMEOUT`). 1 h survives a slow 30B teacher forward without spurious aborts; lower it for debugging so a hang reports in minutes. Default: `3600000`. |
| `nccl_enable_monitoring` | boolean | `TORCH_NCCL_ENABLE_MONITORING`: whether torch's monitor thread may abort a stalled collective. The reference launcher disables this; it defaults on here because with it off a deadlock hangs forever holding the allocation, with no diagnostic. Default: `true`. |
| `nccl_ib_hca` | string | `NCCL_IB_HCA` for this run, overriding the environment's `nccl_tuning_file`. Empty => not touched. Keep the tuning file's exclusions when setting it, e.g. on BlueVela `^=mlx5_1,mlx5_6,mlx5_8` drops the mlx5_8 rail on top of the storage NICs. Default: `""`. |

#### On-policy

All default to off-policy. See [On-policy](#on-policy-1). The external vLLM server is no
longer a config field; it is the optional `vllm` mem:// input (see [Inputs](#inputs)) —
binding it requires `vllm_num_servers > 0` and `lmbda > 0`, and makes every node train.
Not yet run on a cluster.

On the SLURM subtype, the vLLM-serving branch runs `ldconfig` before starting the server:
SLURM's pyxis/enroot builds the container in a separate `srun` from the one that injects
the NVIDIA driver, so the image's own `/etc/ld.so.cache` misses `libcuda.so` and Triton's
driver discovery fails with "libcuda.so cannot found!" otherwise. Unconditional and
harmless where the gap doesn't exist — see `steps/train/distill/images/gpu/README.md`.

| Field | Type | Purpose |
|---|---|---|
| `vllm_num_servers` | integer | `> 0` selects on-policy, and is required by `lmbda > 0` (the renderer refuses `lmbda > 0` with `0`). Without the optional `vllm` input bound, dedicates the **last** N nodes of the allocation to serving the student under vLLM and trains on the rest. Default: `0`. |
| `vllm_mode` | string | `server` = talk to a vLLM HTTP server (the reference launcher's value). Passed to the trainer on the external-server path; every on-policy config also states `vllm_mode: server`, because trl 1.x's own default is `colocate`. Default: `server`. |
| `vllm_sync_frequency` | integer | How often, in optimizer steps, the trainer pushes updated weights to the server; a larger value samples from a staler policy. Passed to the trainer only on the external-server path. Default: `1`. |
| `top_p` | number | Rollout sampling `top_p`; emitted only on-policy. Default: `0.95`. |
| `use_sampled_opd_loss` | boolean | Sampled on-policy-distillation loss; emitted only on-policy, and `true` is refused off-policy, with `lmbda` other than 1.0, or under a `lmbda_schedule: linear` ramp that moves (it needs lmbda 1.0 at every step: a constant schedule, or a linear one that does not move). Prefer `loss_arm: sampled_opd`, which enforces its requirements. Default: `false`. |
| `last_message_only` | boolean | Trainer `last_message_only`: supervise only the final assistant turn. Emitted on-policy, and off-policy only for `loss_arm: uld` (every other off-policy render leaves the trainer at its default, `false`). Required `true` by the `sampled_opd` and `uld` arms. Default: `false`. |
| `clip_alpha` | number | Trainer `clip_alpha`; emitted only on-policy. Default: `0.1`. |
| `opd_importance_sampling` | boolean | Truncated importance sampling for the sampled OPD loss; emitted only on-policy. Default: `false`. |
| `lmbda_schedule` | string | `constant`, or `linear` to ramp `lmbda` from `lmbda_init` up to `lmbda` across training — off-policy early, on-policy later. `linear` needs `vllm_num_servers > 0`; the renderer refuses it otherwise. Default: `constant`. |
| `lmbda_init` | number | Starting `lmbda` for the linear schedule, in `[0.0, 1.0]`. Default: `0.0`. |
| `lmbda_ramp_start_step` | integer | Linear schedule only: the optimizer step the ramp starts at; `lmbda` is `lmbda_init` before it. Lets a resumed run ramp over its own steps. Refused with a constant schedule. Default: `0`. |
| `lmbda_ramp_steps` | integer | Linear schedule only: the ramp's length in steps; `lmbda` holds after it. `0` ramps until `max_steps`. Refused with a constant schedule. Default: `0`. |
| `stop_at_step` | integer | Save and end training at this step, leaving `max_steps` (and the LR schedule built from it) unchanged: what a resume of a longer run needs to train a fixed number of extra steps on its original schedule. Refused past a positive `max_steps`. `0` disables. A retry that resumes from a checkpoint at or past it does not launch the trainer; see [Already at the limit](#already-at-the-limit). Default: `0`. |
| `min_completion_length` | integer | vLLM `min_tokens` for the student's rollout; `> 0` blocks the immediate-EOS mode collapse. Needs `vllm_num_servers > 0`. The trainer sends it as `min_tokens` in every vLLM request (and as `SamplingParams.min_tokens` in colocate mode). Default: `0`. |

### Checkpoint emission and resume (top-level `config`)

| Field | Type | Purpose |
|---|---|---|
| `emit_checkpoint_artifacts` | boolean | Off: exactly one artifact, `checkpoint`, at the end. On: a watcher on rank 0 emits `checkpoint_<N>` for each complete `checkpoint-<N>` directory as it is written. See [Per-checkpoint artifacts](#per-checkpoint-artifacts). Default: `false`. |
| `checkpoint_watch_interval_seconds` | integer | How often that watcher polls. The monitor's log-retrieval interval is the other half of the latency. Default: `60`. |
| `resume_from_checkpoint_dir` | string | The `<run_name>_node<N>` checkpoint directory of an earlier run of this step to resume from. See [Resume](#resume). Default: `""` (no resume). |
| `resume_emit_seeded` | boolean | Whether seeded checkpoints are emitted as `checkpoint_<N>` again. Only has an effect with both `resume_from_checkpoint_dir` and `emit_checkpoint_artifacts` set. Default: `true`. |
| `train_dir` | string | A training directory that is stable for the whole build: the checkpoint directory becomes `<train_dir>/checkpoints/<run_name>_node<N>` and the rendered config sits under `<train_dir>` too. Empty keeps both under `GB_BUILD_WORKDIR`. See [Stable train_dir](#stable-train_dir). Default: `""`. |
| `rollout_stop_file` | string | A path on a filesystem the rollout server shares. When this step exits non-zero, rank 0 writes it, so a separate rollout server (`student-rollout-generator`'s `vllm_config.stop_file`, set to the same path) stops at once. See [Stopping the rollout server](#stopping-the-rollout-server). Empty turns it off and renders nothing. Default: `""`. |
| `require_progress` | boolean | With `train_dir` set: refuse to train when the two previous attempts in this `train_dir` both failed to raise the highest complete checkpoint, and refuse every attempt after a refusal. Build-level retries only: `retry_workload` relaunches are not checked. See [No-progress refusal](#no-progress-refusal). Default: `true`. |

### Monitor (top-level `config`)

| Field | Type | Purpose |
|---|---|---|
| `poll_interval_seconds` | integer | Monitor poll interval. Default: `900`. |
| `log_retrieval_mode` | string | Default: `periodic`, because a distillation run lasts hours and `on_completion` surfaces nothing until the end. |
| `log_retrieval_interval_seconds` | integer | Periodic log retrieval interval. Default: `900`. |

### Experiment tracking (top-level `config.tracking`)

| Field | Type | Purpose |
|---|---|---|
| `tool` | string | `wandb`, `clearml`, or `none`. Default: `""` (none: tracking off). |
| `clearml_project` | string | ClearML project; required with `tool: clearml`. Default: `""`. |
| `clearml_run_name` | string | ClearML task name; derived when empty. Default: `""`. |
| `wandb_entity` | string | W&B entity; required with `tool: wandb`. Default: `""`. |
| `wandb_project` | string | W&B project; required with `tool: wandb`. Default: `""`. |
| `wandb_run_name` | string | W&B run name; derived when empty. Default: `""`. |

One tool per run. `tool` chooses it: `wandb`, `clearml`, or `none` (empty, the default, means
none: tracking off). A step that invented a project name would log every recipe's runs into one
bucket, so nothing is on unless the recipe says where.

Refused when gbserver renders the step (before anything is launched; the distill recipe refuses
the same at render time, from `TRACKING_TOOL`):
- an unknown `tool`;
- another tool's keys beside the chosen one, or any tool's keys with no tool chosen. Nothing is
  inferred from which keys happen to be set;
- a *partial* config: W&B needs `wandb_entity` and `wandb_project`, ClearML `clearml_project`.
  Neither tool fails on an incomplete config, they log to their own defaults, which is how a
  multi-day run ends up somewhere nobody looks;
- a project, entity or run name containing a double quote, `$`, a backtick, a backslash or a
  newline (the values are pasted into a shell command).

Refused when the trainer starts, before it loads a model (only the node can see these):
- the chosen tool's package missing from the image;
- no credentials for the chosen tool (`WANDB_API_KEY` and the like, from `TRACKING_SECRETS` in the
  recipe or the step's secrets; offline and disabled modes need none);
- the credentials probe errored: ClearML's config could not be read (a broken `clearml.conf` or
  `CLEARML_CONFIG_FILE`, or the interpreter cannot import it);
- a W&B server address wandb rejects, checked with wandb's own validator, and a `WANDB_MODE`
  wandb rejects (it is case-sensitive: `online`, `offline`, `shared`, `disabled`, `dryrun`,
  `run`).

The chosen tool is the only tracker the Trainer reports to: any other integration in
`report_to` is dropped, with a message; local TensorBoard stays. In student-sft,
`extra_config_yaml` may set `report_to` to `tensorboard` (or `[tensorboard]`), which is how to
turn TensorBoard on there, or to `none`, `[none]` or `[]`, which only turn integrations off.
Any other value is refused. logit-distill has no such passthrough. The run name is optional;
left empty, it is derived from the student, the corpus and the arm.

**Servers.** Each tool talks to its public server unless the user names another:
- W&B: `https://api.wandb.ai`, unless the job's environment sets `WANDB_BASE_URL` or one of
  wandb's settings files sets `base_url`: `wandb/settings` under the directory the trainer starts
  in, then `~/.config/wandb/settings` (or `$WANDB_CONFIG_DIR/settings`). wandb 0.31 and later
  default to `https://api.forge.coreweave.com` (CoreWeave Forge; W&B and CoreWeave say
  `api.wandb.ai` keeps working with the same keys). The step sets
  `WANDB_BASE_URL=https://api.wandb.ai` when nothing is set, as wandb before 0.31 defaulted.
  An address with an `@` in it (a user or password; `%40` and a fullwidth `＠` count) is
  refused and shown as `https://***@host`, in `WANDB_BASE_URL`, `WANDB_APP_URL` (or
  `WANDB_APP_URL_OVERRIDE`, in any case) or a settings file (the global one, and
  `<cwd>/wandb/settings`, or `<cwd>/.wandb/settings` when that directory exists): wandb itself
  prints the addresses it is given. Name the host only, and give
  the credentials as `WANDB_API_KEY` or in the netrc. Refused too, as wandb would print a
  secret from them: a settings file with a `%` wandb cannot interpolate, an unparsable one with
  an `@` in it, or any key but `email`, `entity`, `project` and the proxies whose value has an
  `@` (and a `project` wandb would reject); and a proxy
  (`WANDB_HTTP(S)_PROXY`, `http(s)_proxy`) with an `@` that wandb rejects. A valid
  authenticated proxy is kept. `WANDB_BASE_URL` must be spelled so: wandb also reads other
  cases of it, which the check does not.
- ClearML: the step sets nothing. clearml reads its server from its environment
  (`CLEARML_API_HOST`) and its configuration (`api.api_server`), and falls back to
  `https://api.clear.ml` (with `https://app.clear.ml` and `https://files.clear.ml`) on its own.
  A self-hosted server named in `clearml.conf` is therefore kept, and its keys go to it. The log
  says only "public" or "self-hosted", never the URL.

**Credentials** are looked up on the node, the way each tool looks them up, for that server:
- W&B: `WANDB_API_KEY`, or `WANDB_IDENTITY_TOKEN_FILE` (not both; in every mode but `disabled`,
  a token path that is not a file is refused, as wandb would fail on it; wandb takes the path as
  written, with no `~` expansion); else the netrc entry for the
  server's host (`$NETRC`, else `~/.netrc`, else `~/_netrc`), which `wandb login` writes. For a
  Forge server the entry for `api.wandb.ai` also counts, as wandb accepts it.
- ClearML: clearml's own config loader decides, in a subprocess that reports only yes/no:
  `CLEARML_AUTH_TOKEN`, or an access/secret key pair from `CLEARML_API_ACCESS_KEY`/
  `CLEARML_API_SECRET_KEY` or from the configuration clearml merges: `~/clearml.conf` and
  `~/trains.conf` (or `$CLEARML_CONFIG_FILE` in their place), together with
  `$CLEARML_CONFIG_PATH/default/*.conf` when that is set, in any HOCON form. One key without
  the other is not enough to log in.

The distill recipe can pass these from space secrets (`TRACKING_SECRETS`); a step used on its own
declares them under `config.skypilot.secrets`. With a tool chosen, none found ends the run
before any model loads (like a missing package), and the message says what to set and where it
looked. So does a ClearML configuration that cannot be read. Only `tool: none`, an empty tool or
no `tracking` block is off. The ClearML check runs on local rank 0 of each node, once per node,
and the other ranks do not repeat it.
`WANDB_MODE=offline` or `CLEARML_OFFLINE_MODE=1` needs no credentials; `WANDB_MODE=disabled`
turns W&B off and says so. ClearML's checkpoint upload is off (`CLEARML_LOG_MODEL=FALSE`) unless
the environment sets it. If ClearML cannot create its task, the run is refused, on global rank 0,
before the model loads: at once for credentials it rejects, and for a server that does not answer
only once clearml's own retries (`api.http.retries` in its config) give up, which with clearml's
defaults takes hours.

The shared GPU image carries both tools: clearml 2.1.12 and wandb 0.31.2
(`steps/train/distill/images/gpu/pyproject.toml`). The rules live in
`steps/train/distill/src/gb_steps_post_training/distillation/tracking.py`; its self-test runs in
logit-distill's suite and in `make test-in-image`, not in CI.

### Source delivery

Nothing is cloned or mounted at job-launch time. The trainer (`gold.py`,
`custom_gold_trainer.py`, `run_vllm_serve.py` and their shared helpers) is baked into the
shared GPU image (`steps/train/distill/images/gpu/Dockerfile` COPYs `steps/train/distill/src/`,
copied from `gb-steps-distillation` commit `a5d59bc45524a8d75706e20d44ae1a254f273f23`), with
the local patches listed in `steps/train/distill/src/VENDORED.md` folded into that copy. `$PYBIN` and `$CODE_DIR` come from that image
(the venv `python` and `$DISTILL_HOME`, i.e. `/opt/distill`), not from a config field.

### Image

This step runs in the shared GPU image used by every GPU distillation step (`logit-distill`, `student-sft`,
`teacher-logits`, `teacher-divergence`, `student-rollout-generator`, `repetition-check`,
`preflight-check`) — see
`steps/train/distill/images/gpu/README.md`. The image bakes in CUDA, a uv-managed Python 3.12, the
trainer's own pinned deps (torch, transformers, trl, vllm, deepspeed, etc.) via
`uv sync --locked` at build time, and the vendored trainer source itself, so nothing
installs or clones at job-launch time. A dependency-pin bump means rebuilding and
republishing this image (and bumping every GPU step's `image_id`), not a per-run resync.

## Inputs and outputs

### Inputs

The step declares its inputs; the run script reads path inputs as
`{{ bindings.<name>.binding.path }}` and the `mem://` `vllm` input as
`{{ bindings.vllm.binding.state }}`:

| Input | Required | Type | Typical source |
|---|---|---|---|
| `student` | yes | model | `align.retagged_student`, or the `checkpoint` of `space://steps/train/distill/student-sft` |
| `teacher` | yes | model | a direct `uri:` to the teacher directory |
| `corpus` | yes | dataset | `corpus.corpus` (the `space://steps/train/distill/data-prep` step) |
| `vllm` | no | `mem://` | `<server>.vllm_url` (the `space://steps/train/distill/student-rollout-generator` step) |

```yaml
inputs:
  student:
    binding: align.retagged_student   # or an SFT target's checkpoint
  corpus:
    binding: corpus.corpus
  teacher:
    uri: "env:///proj/.../teacher"
    type: model
  vllm:                               # external-server on-policy path only
    binding: rollout-server.vllm_url
```

`gold_config.model_name_or_path`, `teacher_model_name_or_path`, `dataset_name` and
`vllm_server_url` are no longer read; a target that still sets one fails at run time with a
message naming the input to bind instead.

### Outputs

| Output | Type | What it is |
|---|---|---|
| `checkpoint` | `model` | `$GB_BUILD_WORKDIR/checkpoints/<run_name>_node<N>` (`<train_dir>/checkpoints/<run_name>_node<N>` with `train_dir` set), the trainer's output directory holding its `checkpoint-<N>` subdirectories. Declared optional in the step. |
| `checkpoint_<N>` | — | Only with `emit_checkpoint_artifacts: true`: one per complete `checkpoint-<N>` directory. Not declared by the step; the target must declare a matching `checkpoint_<N>` output for every rung it binds. |

Markers, printed on rank 0 only (the executor streams every node into one driver log, so an
unguarded marker would register N artifacts):

```
GB_ARTIFACT_ID:checkpoint GB_ARTIFACT_PATH:<CKPT_DIR>
GB_ARTIFACT_ID:checkpoint_<N> GB_ARTIFACT_PATH:<CKPT_DIR>/checkpoint-<N>
```

The `<N>` in `<run_name>_node<N>` comes from the allocation, not from a parameter, so it
always describes the run that produced it. The trainer's ZeRO-3 config saves 16-bit weights,
so a checkpoint is HF-native; downstream, the `space://steps/aux/hf-export` step selects
and checks one.

#### Step metadata: training health

After the trainer exits 0, rank 0 reads the final `trainer_state.json` (the highest
`checkpoint-<N>/` one, with the output dir's root as the fallback) and records up to five
step metadata keys from its `log_history` — the training-step entries, i.e. the rows
carrying a `loss`:

| Key | Value |
|---|---|
| `train_steps` | count of logged training steps (`0` and nothing else when the log holds no training-step rows) |
| `train_grad_norm_max` | max measured `grad_norm` over those steps, `%.6g`; `nan` if any is NaN, `inf` if any is infinite. Omitted when no step has a measured norm. |
| `train_grad_norm_last` | the last measured `grad_norm`, `%.6g` (`nan`/`inf` as above). Omitted when no step has a measured norm. |
| `train_loss_last` | the last step's `loss`, `%.6g` |
| `train_nonfinite_steps` | count of steps whose `loss` is non-finite, or whose measured `grad_norm` is non-finite |

`train_steps` and `train_nonfinite_steps` count **logged** training steps — `log_history`
rows — not optimizer steps: with `logging_steps` > 1 the count is roughly
`global_step / logging_steps`. A `grad_norm` is optional on a step: HF stops logging it
entirely under `max_grad_norm: 0`, and DeepSpeed logs it as `None` when its engine never
measured one. An unmeasured norm is *not measured*, not non-finite — it contributes nothing
to `train_grad_norm_max`/`train_grad_norm_last` and never counts in
`train_nonfinite_steps` — and when no step has one, both norm keys are omitted entirely (a
build test asserting on them fails on their absence, like a missing `trainer_state.json`).

This exists because of #869: several build tests PASSED over a ruined model — from step 2
on, loss exactly 0 and grad_norm √2, the signature of an infinite step-1 gradient turned
into NaN weights — since they checked only that the pipeline completed. A missing or
unreadable `trainer_state.json` emits nothing and never fails the step; assert on these keys
(`metadata_matches` in a build test) so their *absence* fails the check instead. A healthy
run of the build-test fixture holds `train_loss_last` nonzero and below 1, `train_grad_norm_max`
finite and below 1000, and `train_nonfinite_steps` exactly 0. The keys are also the run's
post-mortem: a real run's values are on the step's metadata record in the UI/API.

## Working directory and paths

`run` executes on **every** node with that node's own rank, read from SkyPilot's own
generic topology vars (`SKYPILOT_NODE_RANK`, `SKYPILOT_NUM_NODES`, `SKYPILOT_NODE_IPS`,
`SKYPILOT_NUM_GPUS_PER_NODE` — present on both the lsf and slurm subtypes, unlike LSF's
provisioner-specific `RANK`/`TOTAL_NODES`/`MASTER_ADDR`/`MASTER_PORT`). All paths are under
`$GB_BUILD_WORKDIR` (the per-run workdir, on `/proj` on BlueVela and identity-mounted into
the container), falling back to the current directory when unset:

- `$DISTILL_HOME/steps/logit-distill` — the step's `src/` (config renderer and residency
  check), baked into the image.
- `/opt/distill` (`$DISTILL_HOME`, also `$CODE_DIR`) — the trainer package (`src/`) and the
  shared `configs/`, baked into the image. No per-run clone, so no rank-0-clones/others-wait
  delay. `ds_config` resolves relative to it.
- `gold_config_<run_name>_node<N>.yaml` — the rendered trainer config, printed to the log by
  rank 0.
- `checkpoints/<run_name>_node<N>/` — the trainer's `--output_dir`, and the `checkpoint`
  artifact.

The resolved `student`, `teacher` and `corpus` input paths, and
`resume_from_checkpoint_dir`, are used as given; pass/bind absolute paths.

## Example build.yaml

Two-node off-policy run; `accelerators` is **per node**:

```yaml
granite.build:
  name: logit-distill-example
  targets:
    train:
      environment_uri: space://home/environments/skypilot-lsf
      inputs:
        student:
          uri: "env:///proj/.../student_overlays/granite-4.1-3b-base-hub"
          type: model
        teacher:
          uri: "env:///proj/.../teacher_overlays/granite-4.2-30b"
          type: model
        corpus:
          uri: "env:///proj/.../subsampled_0.4_shuffled_nothink.jsonl"
          type: dataset
      outputs:
        checkpoint:
          uri: "env://{{ binding.path }}"
          type: model
      steps:
        - step_uri: space://steps/train/distill/logit-distill
          config:
            compute_config:
              num_nodes: 2            # accelerators below are PER NODE
              num_gpus_per_node: 8
            launcher_config:
              resources:
                accelerators: "H100:8"
                memory: 256           # host memory per node; the LSF default is 16G
                cluster: "bluevela"
                zone: "normal"
            gold_config:
              gradient_accumulation_steps: 12
```

`gradient_accumulation_steps: 12` holds the reference effective batch of 192 on two nodes
instead of four. For a full chain (align, data-prep, optional SFT, logit-distill, export), see
`recipes/distill/distill` in the granite.build repository, and its `README.md`.

## Notes and limitations

### What supplies what

| Piece | Source |
|---|---|
| Pinned deps (torch, transformers, trl, vllm, deepspeed) | baked into the shared GPU image via `uv sync --locked` at build time (see "Image" above) |
| Trainer (`gold.py`, `custom_gold_trainer.py`, DeepSpeed config) | baked into the shared GPU image, from `steps/train/distill/src/` (see [Source delivery](#source-delivery)) |
| Job submission, container import, per-node rank/master | the provisioner (LSF's `bsub`/`blaunch`/enroot, or SLURM's `sbatch`/`srun`/pyxis) |
| Config rendering, node roles, `accelerate` launch | this step |

### Choosing a student/teacher pair

**In this step's configuration the two must share a tokenizer** — a same-sized vocabulary is
not sufficient, the token IDs must agree.

That is a limitation of *this step*, not of GOLD. Upstream GOLD (`trl.experimental.gold`,
which `CustomGOLDTrainer` subclasses) exists precisely to distil across *differing*
tokenizers, aligning them by byte offsets via its ULD loss; the trainer carries that path in
full (`use_uld_loss`, `teacher_tokenizer_name_or_path`, and ~15 `uld_*` options in
`custom_gold_config.py`). This step exposes `use_uld_loss` only through `loss_arm: uld`,
and exposes neither `teacher_tokenizer_name_or_path` nor any `uld_*` option, so the
cross-tokenizer path cannot be configured end to end; the shared-vocabulary path is the one
this step is built for. Adding the missing keys is a config-surface change, not a redesign —
see "Adding a hyperparameter" in the step's source README.

A mismatched pair on the shared-vocabulary path is a **loud** failure, not a silent one:
`gold.py` calls `verify_tokenizer_consistency()`, which raises `RuntimeError` naming both
sources when the two tokenizers disagree on class, pre-tokenizer, post-processor,
normalizer, decoder, added-token table or a battery of encoding probes. (The trainer skips
that check only when `use_uld_loss` is set, i.e. under `loss_arm: uld`.) Confirmed by direct
measurement.

Model directories fall into several tokenizer families, and the family does **not** track the
version number — two models with different names can ship byte-identical tokenizers, and two
models sharing a name prefix may not. Group by the hash of `tokenizer.json`, not by name:

```shell
for d in path/to/{student,teacher}_overlays/*; do
  echo "$(md5sum "$d/tokenizer.json" | cut -c1-8)  $(basename "$d")"
done | sort
```

A second, **independent** constraint is the one that really is silent, and it is about chat
markup rather than tokenizers. The default `response_template` (`<|im_start|>assistant`) only
works for families whose vocabulary contains `<|im_start|>`. Others (the granite-4 markup
families, using `<think_off>`, `<documents>`, …) need a `response_template` matching their
own chat format — otherwise the template matches nothing, the completion span is never
located, and the loss is computed over the wrong tokens **without any error**. Nothing checks
this: a pair can pass `verify_tokenizer_consistency` and still train against the wrong span.

As of this writing the reference pair (`granite-4.1-3b-base-hub` + `granite-4.2-30b`) is the
only pair in its family, so there is no smaller drop-in substitute. Scale down context and
data instead.

### Things that will bite

- **Effective batch is `per_device x grad_accum x nodes x gpus_per_node`.**
  The reference run is 192 (1 x 6 x 4 x 8) and the LR schedule was tuned against it, so
  halving the nodes wants `gradient_accumulation_steps: 12` to hold it. Change the node count
  without this and you have changed the optimization, not just the throughput.
- **The dataset must be think-filtered** (`*_nothink.jsonl`). An inline `<think>...</think>`
  in an assistant turn breaks completion extraction.
- **Leave `use_liger_fused_jsd: false`.** granite's `logits_scaling=10` overflows the fused
  bf16 JSD kernel and gives NaN loss.
- **Keep `save_total_limit` high.** An early, less-forgotten checkpoint is often the best one
  to evaluate; a small limit deletes it irrecoverably.
- **The image is an SM90 (H100) build** and will not run on A100.
- **LSF and SLURM only** (`subtypes: [lsf, slurm]`) — not yet validated on aws/kubernetes.
- **Multi-node needs a SkyPilot build with multi-node support for the subtype in use.**
  gbserver refuses the launch otherwise rather than silently running on one node.
- **State host memory on LSF.** The LSF provisioner defaults to 16G per node, and a
  host-memory kill presents as a cross-node NCCL hang.

### Weight residency refusal

A refusal that says `[residency] REFUSING to start` is not a config error: GPFS has migrated
those weight files to tape, and the first read would block on a recall of tens of GB with
the GPUs already held. Stage them in (`dd` to `/dev/null` on a login node, or
`mmrestripefile`) and resubmit, or pass `allow_offline_weights: true` to hold the allocation
through the recall deliberately. `check_weight_residency: false` turns the check off
entirely — appropriate on a cluster where `mmlsattr` is absent, though there it already warns
and proceeds.

The check is metadata-only (`mmlsattr`, and `st_blocks` arithmetic where `mmlsattr` cannot
answer) and never touches file contents. It refuses on OFFLINE — GPFS's own verdict, or a
large file with almost nothing allocated — or on a path it cannot stat at all; the
cannot-stat refusal is not overridden by `allow_offline_weights`. If it cannot measure, it
warns and proceeds, and a hub id rather than a path is not a finding. On BlueVela the
environment bind-mounts `/usr/lpp/mmfs` so the container gets `mmlsattr`'s answer rather than
only the arithmetic's. It is **not** a completeness check: a resident shard can still be
truncated.

### Loss arms

`loss_arm` names the objective as a preset instead of nine booleans a build may combine
freely. Empty means unchanged: the flags stay authoritative and every existing recipe renders
exactly the config it rendered before (so `use_liger_fused_jsd: true` remains a direct escape
hatch). Naming an arm buys two things a boolean cannot: the arm sets switches the renderer
has no flag for (`use_kl_interpolation`, `use_adaptive_kld`, `use_distillm2`,
`use_distillm2_like`, `use_reversed_distillm2_like`, `use_uld_loss`, `use_ce_loss`), and it
enforces that arm's requirements — several exist because outside them the arm does not fail,
it silently becomes a different arm.

| Arm | What it is | Requirement enforced |
|---|---|---|
| `jsd` | mixture generalized JSD; `beta` 0.0 = forward KL, 1.0 = reverse KL | — |
| `kl_interpolation` | convex `(1-beta)*FKL + beta*RKL` | `0 < beta < 1` (else identical to `jsd`) |
| ~~`adaptive_kld`~~ | ~~adaptive KL divergence weighting~~ **refused**: the vendored implementation does not compute the paper's objective (arXiv 2404.02657) — see `REJECTED_LOSS_ARMS` in `render_gold_config.py` | render fails |
| `liger_fused_jsd` | same JSD math via Liger's fused kernel; lower peak memory | — |
| `liger_fused_kl_interpolation` | fused kernel computing the convex FKL/RKL interpolation | `0 < beta < 1` |
| `distillm2` | DistiLLM-2, comparative: reverse KL on on-policy tokens, forward KL off | `0 < lmbda < 1` |
| `distillm2_like` | DistiLLM-2 shape, non-comparative; policy class per microbatch | `0 < lmbda < 1` |
| `reversed_distillm2_like` | `distillm2_like` with the divergence roles exchanged | `0 < lmbda < 1` |
| `sampled_opd` | REINFORCE-style policy gradient on sampled tokens; optional truncated IS | `lmbda == 1.0` at every step (a constant schedule, or a linear one that does not move), `last_message_only: true` |
| `uld` | Universal Logit Distillation over sorted logits; the cross-tokenizer arm | `last_message_only: true` (ULD's teacher is the last assistant turn; with `false` the student's span starts at the first, so no multi-turn row aligns and the loss is zero) |
| `ce` | cross entropy only — in-trainer SFT control; the teacher is still loaded | `lmbda == 0.0` at every step (a constant schedule, or a linear one that does not move) |

An `lmbda ==` requirement means lmbda is that value at every step: a constant schedule at
that value, or a linear one whose `lmbda_init` and `lmbda` are both that value (a ramp that
never moves). Under `lmbda_schedule: linear`, `lmbda` is only the ramp's end value, so any
ramp that moves is refused.

- For `sampled_opd`, a ramp from `lmbda_init` 0 to `lmbda` 1 draws corpus batches until its
  end, which the loss (a policy gradient on the sampled token) would score as if the student
  had sampled them.
- For `ce`, a ramp down to 0 generates on-policy before its end, and the trainer reads only
  the end value to decide the run is off-policy (`custom_gold_trainer.py` filters the
  dataset on `args.lmbda == 0.0`, and `gold.py` labels the run off-policy from `lmbda`). So
  the run would be treated as off-policy while it trains on the student's own samples.

To fix a refusal, use `lmbda_schedule: constant` (dropping `lmbda_init` and the ramp window),
or set `lmbda_init` and `lmbda` both to the required value.

Under `lmbda_schedule: linear`, `0 < lmbda < 1` is judged over the whole ramp: a ramp from
`lmbda_init` 0 to `lmbda` 1 has both policy classes at every step but its two ends, so it
satisfies the requirement, while a ramp that never moves is judged by its one value.

The renderer also refuses an arm that contradicts a standalone flag (`use_liger_fused_jsd`,
`use_sampled_opd_loss`), and an arm whose flag is on-policy-only on an off-policy render.
`LOSS_ARMS` in [`src/render_gold_config.py`](src/render_gold_config.py) lists each arm and
why.

### ULD alignment refusal

Under `loss_arm: uld`, each row's student completion is aligned with the teacher's by text.
A row whose alignment yields no groups contributes no loss and is skipped. That is right for
the rare row, but when the two renders disagree for every row, the run trains at exactly zero
gradient and still checkpoints and reports success. So the trainer sums, over every rank, the
rows that reached alignment and the ones that did not, at every optimizer step, and fails the
run with a `RuntimeError` in three cases.

When every row of an optimizer step is unaligned. The check runs at the optimizer step
(`on_pre_optimizer_step`). Under this step's DeepSpeed ZeRO-3, accelerate's backward has
already run `engine.step()` by then, so the run takes that step's update, with zero
gradient, once. The raise then stops the run before the step is counted or saved:

```
RuntimeError: ULD step <n>: all <rows> rows that reached alignment, across all ranks, yielded no alignment groups, so this step computed no loss at all. ...
```

When more than half the rows of a logging window (`logging_steps` optimizer steps) are
unaligned. The final, partial window is judged when training ends:

```
RuntimeError: ULD steps <a>-<b>: <u> of <r> rows (<pct>) yielded no alignment groups and contributed no loss, more than uld_max_unaligned_fraction=0.5. ...
```

When any row of an optimizer step has a completion at position 0, where no logit predicts
its first token. The loss skips such a row, and the check at the optimizer step fails the run
on every rank together, as in the first case; a row evaluated after the last step fails it
when training ends (`ULD, at train end: ...`). No layout this step builds produces one:

```
RuntimeError: ULD step <n>: <k> rows (regions, on the hybrid path) across all ranks have a completion at position 0, so no logit predicts their first token; they were skipped. ...
```

A log line carries the counts since the previous line, summed over ranks:
`train/alignment_rows`, `train/alignment_unaligned_rows` and
`train/alignment_unaligned_rate`. It carries them only when at least one row reached
alignment since the previous line. A row reaches alignment when it has a completion on both
sides. On aligned data the rate is 0, or close to it. The
known systematic cause, `last_message_only: false`, is refused before the run starts (see
the `uld` row above), so the refusal is a backstop for causes nobody has met yet. If it
fires, set `ULD_DEBUG=1` to print the first batch's spans.

**Fixed through this step.** The threshold (0.5) and the window (`logging_steps`) are
`CustomGOLDConfig` fields (`uld_max_unaligned_fraction`, `uld_unaligned_window_steps`). This
step does not expose them, as it exposes no `uld_*` option (see
[Choosing a student/teacher pair](#choosing-a-studentteacher-pair)). The all-unaligned rule
has no threshold. At a global batch of 1 (one GPU, `per_device_train_batch_size` 1, no
gradient accumulation), a single unaligned row is an all-unaligned step, so it fails the run:
that step computed no loss at all. Raise `gradient_accumulation_steps` if a run must
tolerate a rare unaligned row.

### Response template escape

A trailing line boundary in `response_template` must be written as the two-character escape
`\n`, not as a real newline: gbserver fills every config string through Jinja, which strips
exactly one trailing newline from each value, so a real one never reaches this step.
`render_gold_config.py` decodes the escape once, in the container. The default wants no line
boundary and so carries none.

### Per-checkpoint artifacts

With `emit_checkpoint_artifacts: true`, a background watcher on rank 0 polls the checkpoint
directory during training and emits `checkpoint_<N>` per HF `checkpoint-<N>` directory as
soon as it is completely written (`model.safetensors` or, for sharded weights,
`model.safetensors.index.json`, plus `tokenizer.json` and `trainer_state.json`: the same
rule the move-aside, the seed, the re-emit and the progress check use). A recipe that declares matching `checkpoint_<N>` outputs
can then export and evaluate rung N while the run is still training — see
`recipes/distill/distill`, whose `export-N` targets do exactly that (on an earlier 350m run
it turned ~36 GPU-h of eval from a serial tail into work overlapped with a 13-hour epoch). After the trainer exits, the step
sweeps once more, which catches the final checkpoint of an epoch-bounded run.

The emitted ids are a **contract** with the recipe: a rung whose checkpoint directory the
trainer never writes is an artifact never emitted, and a target bound to it waits forever
with no error. Hence every rung should be a multiple of `save_steps`, and hence the step
fails loudly if it emitted **zero** checkpoints.

### Resume

The checkpoint directory is under `GB_BUILD_WORKDIR`, which is new for every build **and**
target run, so the trainer's own auto-resume (`gold.py` resumes when its `output_dir` already
holds a `checkpoint-*`) never finds an earlier run's checkpoints. `resume_from_checkpoint_dir`
names the `<run_name>_node<N>` directory of an earlier run, e.g.
`/proj/.../builds/<build>/runs/<run>/checkpoints/<run_name>_node2`. Before the trainer
starts, rank 0 hardlinks every **complete** `checkpoint-<N>` from there into this run's
checkpoint directory (falling back to a copy across filesystems; incomplete ones, and names
HF never loads such as `checkpoint-final`, are skipped) and the trainer resumes from the
highest `checkpoint-<N>` there — weights, optimizer, scheduler, RNG and data position. The
other ranks wait for rank 0 to finish, and stop at once if it fails (at most 900 s if it
dies outright). The step records `resumed_from` step metadata: the source's highest complete
checkpoint. Hardlinks, not copies: no data is duplicated and the source is never modified.

- **The world size must match the source's.** A ZeRO-3 checkpoint holds one optimizer shard
  per rank, so the step refuses a source saved by a different number of training ranks rather
  than letting DeepSpeed fail after allocation.
- **The schedule must match too** (`max_steps`, batch sizes, learning rate). The trainer
  restores the scheduler's state, not its shape; nothing checks this.
- **The save and logging grid are this run's.** HF Trainer restores `trainer_state.json`
  whole, `save_steps` and `logging_steps` included, so a run seeded from a source saved every
  1000 steps would save every 1000 whatever its own `save_steps`. Rank 0 rewrites both in the
  resumed checkpoint's `trainer_state.json` and logs each change. That one file is replaced
  rather than edited, so it is no longer a hardlink and the source keeps its own.
- **An automatic retry of a resumed run resumes from its own progress.** A `retry_workload`
  relaunch reuses `GB_BUILD_WORKDIR`, so the checkpoint directory still holds what the
  failed attempt wrote, and HF resumes from its highest `checkpoint-<N>`, not necessarily
  the source's. The world-size check and the rewrite apply to that one. A checkpoint the
  failed attempt was still writing (rank 0's files missing, or fewer ZeRO shards than
  ranks) is moved aside to `incomplete-checkpoint-<N>.<timestamp>`, so the retry resumes
  from the highest complete one rather than failing on it; the per-run workdir, and these
  with it, is reaped when the target run tears down. This all happens only when
  `resume_from_checkpoint_dir` or `train_dir` is set: a retry of a run with neither goes
  straight to `gold.py`'s own resume.
- **A seeded checkpoint is never moved aside for its shard count.** On a later attempt the
  move-aside meets the seeded checkpoints again; one whose name is complete in the source
  carries the source's ZeRO shards, so the shard rule is skipped for it.
- **No complete checkpoint is an error,** not a fresh start: starting from step 0 would
  silently spend the whole schedule again.
- **With `emit_checkpoint_artifacts` on,** every seeded checkpoint is emitted as
  `checkpoint_<N>` again (`resume_emit_seeded: true`), so its downstream export and eval
  targets re-run — which is also what keeps them from waiting forever on a rung this run never
  writes. Set `resume_emit_seeded: false` when the stopped run already exported and evaluated
  the seeded rungs and the relaunch's ladder names only the rungs still to come.

### Already at the limit

With `resume_from_checkpoint_dir` or `train_dir` set and a positive `stop_at_step` (or,
when that is `0`, a positive `max_steps`), rank 0 compares the checkpoint the trainer
would resume from against that limit. At or past it there is nothing left to train:
the trainer's `stop_at_step` check runs at the end of a step and HF trains a step before
looking (and stops at `max_steps` on resume only on an epoch boundary), so launching it
would train one step past the limit and save an off-ladder checkpoint. Instead rank 0
logs `logit-distill: checkpoint-<N> is at stop_at_step <S> or past it: training is
already done; not launching the trainer`, still re-emits and emits as usual, and hands
the other ranks `done:<token>`; every rank, the in-allocation vLLM nodes included, skips
`accelerate launch` and exits 0. A retry after a run that saved its last checkpoint and
then failed (in export, say, or in teardown) therefore finishes at once.

### Stable train_dir

`GB_BUILD_WORKDIR` is per target run: a build-level retry (same build id) gets a new one,
and the target run's teardown reaps it. With `train_dir` empty, a retried build therefore
restarts training at step 0. A recipe sets `train_dir` to a directory that is stable for the
build and outside the per-run tree, e.g. `<WORKDIR_ROOT>/<RUN_NAME>/<build_id>/train`: a
build-level retry finds what the failed attempt wrote and `gold.py` resumes from its highest
`checkpoint-<N>`, and post-build cleanup leaves it in place. A new build gets a new
directory. With `train_dir` set, every attempt, before anything else:

1. **moves a half-written checkpoint aside** (rank 0's files missing, or fewer ZeRO
   shards than ranks) to `incomplete-checkpoint-<N>.<timestamp>`, as a resumed run always
   has. Under `train_dir` these are kept: nothing reaps them.
2. **seeds from `resume_from_checkpoint_dir` only when the directory holds no
   `checkpoint-*` yet.** Otherwise the step logs
   `logit-distill: resume: train_dir already holds checkpoints; ignoring resume_from_checkpoint_dir`
   and skips seeding: what an earlier attempt of this build wrote is further along the
   same lineage. The world-size check and the `trainer_state.json` rewrite described under
   [Resume](#resume) apply to the checkpoint the trainer resumes from, either way.
3. **checks progress** (`require_progress`; see below).
4. **re-emits on resume.** With `emit_checkpoint_artifacts` on, rank 0 emits
   `GB_ARTIFACT_ID:checkpoint_<N> GB_ARTIFACT_PATH:<path>` for every complete
   checkpoint already in the directory, at the same paths, in ascending step order,
   before the trainer starts; the watcher then announces only new ones. This is required,
   not cosmetic: gbserver decides whether to reuse a downstream export only once its input
   binding is delivered again on the retry, and a consumer whose binding is not re-delivered
   is never dispatched, while the build still reports SUCCESS. A checkpoint moved aside in
   step 1 is never emitted. Seeded rungs withheld by `resume_emit_seeded: false` stay
   withheld.

The other ranks wait for rank 0 on the same handshake as a resume and stop at once if it
fails. The final `checkpoint` artifact is unchanged.

### No-progress refusal

With `train_dir` set and `require_progress: true`, rank 0 appends one record per attempt to
`<train_dir>/attempts.jsonl` (its id, the highest complete checkpoint it starts from, and a
`status` of `started` or `refused`), after the move-aside and the seed and before anything is
emitted or `accelerate` launches. An attempt is a **target run** (`GB_TARGETRUN_ID`): a
build-level retry is a new one. An attempt is refused with exit 3 when the **two** most
recent `started` attempts both began at a step at or above the one it would start from,
that is, when two consecutive attempts made no progress:

```
logit-distill: FATAL: no progress over the last 2 attempts (<a>, <b>; still at checkpoint-<N>); not retrying
```

It means both attempts failed before their next save, and this one would fail at the same
point: a deterministic failure (a bad batch, an OOM at a fixed length, a key the trainer
rejects after loading) would otherwise burn every retry the build has, each holding the
allocation until it got there. A **single** attempt that dies before its next save is let
through: on our clusters an NCCL/IB hang or a dead node does that often, and the next
attempt usually gets past it. Progress by any attempt in between resets the count.

The refusal is itself recorded (`status: refused`), and once one attempt has been refused
every later attempt in that `train_dir` is refused at once, naming the refusal:

```
logit-distill: FATAL: attempt <id> was refused for no progress (at checkpoint-<N>); not retrying
```

Those later retries fail fast: they still pay the queue wait to reach rank 0, but train
nothing. Read the failed attempts' logs, fix the cause, and start a new build: a new build
has a new `train_dir`. `require_progress: false` turns the check off.

The cost: after its first failure, a deterministic failure now costs **two** extra
attempts, where it used to cost one: a retry that trains to the same point and fails again
(let through as possibly transient), then one refused at rank 0 after its queue wait.

**What it does not check.** Only build-level retries are judged. A `retry_workload` relaunch
(the environment's `retry` block, which relaunches the workload inside one target run) keeps
its `GB_TARGETRUN_ID`, is let through unrecorded, and is not counted, so it is bounded only
by that block's own retry count. That step-level retry is off unless the environment enables
it.

### Stopping the rollout server

With an external rollout server (the `vllm` input bound to `student-rollout-generator`),
the teardown target that ends the server waits on this target's checkpoint, which a
failed run never emits; gbserver waits for every running target, so the build would sit
RUNNING until the server's `max_lifetime_seconds`. Set `rollout_stop_file` here and the
server's `vllm_config.stop_file` to the same path on a shared filesystem, e.g. under the
build's directory. The step then arms an EXIT handler before anything else that, on
**rank 0** and only on a **non-zero** exit, writes the file atomically (to a temporary
name, then `mv`):

```
<GB_TARGETRUN_ID>
logit-distill rank 0 exited with status <N>
```

The server sees it within its `stop_poll_seconds` and fails its own target. The handler
survives the resume handshake's and the checkpoint watcher's own EXIT traps, and leaves
the exit status unchanged. A successful run never writes it. A rank 0 killed outright
(SIGKILL, a dead node) runs no handler, so the server's lifetime cap stays the backstop.
Empty (the default) renders nothing.

### On-policy

`vllm_num_servers > 0` dedicates the **last** N nodes to serving the student under vLLM and
trains on the rest; the renderer rejects a count that leaves no trainers, or on-policy on a
single node. On-policy continues from a good off-policy checkpoint — bind the `student`
input to that checkpoint, not the base overlay. `--use_vllm` is passed to the trainer
explicitly in both directions from `vllm_num_servers`: emitted only negatively, an
on-policy run would allocate a vLLM node and then generate locally, leaving the server idle
(build `d77546a9` did exactly that and died in the local path).

With the optional `vllm` input bound, the server lives in another target's allocation and
every node here trains. The trainer pushes updated student weights to the server over NCCL,
so an external server means a NCCL process group spanning two allocations. This path has
run on LSF (build `9973e766`) and on SLURM (on-policy smoke `9e5794c1` on BlueVela), each
against `student-rollout-generator` with all 362 parameter tensors synced across the two
allocations (`n_sync_params: 362`). The renderer refuses the `vllm` input with `vllm_num_servers: 0` (the run
would train off-policy while a server sat idle) or with `lmbda: 0` (the student would never
generate).

The in-allocation server (no `vllm` input) passes no `--host`, so trl's `vllm-serve` binds
its default, `0.0.0.0`: every interface of the serving node, with no API key. For the
job's lifetime anyone who can reach that node can generate with the student, push weights
into it or call into its workers. The image's `images/gpu/scan-ignore` records this as an
accepted exposure, until 2027-05-31; #775 tracks binding it to the
node's address or to loopback.

## Running as root

The shared images default to `DISTILL_UID=0` (root). On SLURM/enroot this preserves
the validated cluster behaviour: the containers run against group-shared filesystems
and a shared HF cache whose group membership a fixed uid cannot assume. On Kubernetes
or plain docker, where running as root is the actual exposure, pass
`--build-arg DISTILL_UID=1000` at image build time, or set `securityContext.runAsUser`
in the pod spec. See each image's Dockerfile for the argument.
