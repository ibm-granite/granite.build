# student-sft (SkyPilot / SLURM; LSF work in progress)

Plain SFT on the distillation corpus, with **no teacher**. It is a `training` step that declares SkyPilot's SLURM and LSF backends (`subtypes: [lsf, slurm]`) and runs on one GPU node, in the prebuilt
`docker:quay.io/granitebuild/steps/train/distill/images/gpu:7c39c59a` image; SLURM is the tested path and the `lsf` subtype is kept as work in progress — SkyPilot-LSF support was removed in #942 and no LSF cluster is available. It builds no image.
With `precomputed_logits_dir` set, the same step becomes forward-KL distillation against a
frozen teacher — see [Two uses](#two-uses-and-the-second-one-is-not-a-control).

> **Developing or testing this step?** See `steps/train/distill/student-sft/skypilot/README.md` in the
> granite.build repository for how the step is generated, tested, and published.

## Referencing the step

Point your build's Space at one that provides the step, then reference it by the stable
`space://steps/train/distill/student-sft` URI:

```yaml
steps:
  - step_uri: space://steps/train/distill/student-sft
```

## Config contract (`sft_config`)

All fields in these tables live under the step's `config.sft_config`.

The student and the corpus are no longer config fields; they are the required `student`
and `corpus` target inputs — see [Inputs](#inputs) below. The student must be the
**retagged** student (empty or a non-directory binding is refused): a control trained on
the base student would also differ in its embedding rows for the control tokens, so the
comparison would measure two things at once. The corpus must be the tokenizer the student
was built for.

### Optional

| Field | Type | Purpose |
|---|---|---|
| `output_dir` | string | Trainer output directory and the `checkpoint` artifact; relative values resolve against `$GB_BUILD_WORKDIR`. Default: `sft`. |
| `check_weight_residency` | boolean | Runs `src/check_weight_residency.py` on the student before launch, to refuse when GPFS has migrated its weights to tape. See [Weight residency](#weight-residency). Default: `true`. |
| `allow_offline_weights` | boolean | Proceed through a migrated-weights refusal, loudly. For when the recall is already under way. Does not override a weight path that cannot be stat'd. Default: `false`. |
| `response_template` | string | The literal whose match locates each assistant span for the loss mask. In plain SFT (the default) `sft.py` never requests the `{% generation %}` mask — `render_sft_config.py` pins `assistant_only_loss: False` — so this string is always what masks the loss and must match the student's chat markup: the ChatML default fits a ChatML student, a Granite-role student needs `'<\|start_of_role\|>assistant<\|end_of_role\|>'`. In KD mode (`precomputed_logits_dir` set) the `{% generation %}` mask is requested and this is the fallback, used only when that mask comes back with no assistant tokens. Carried as a literal backslash-n; see [The response template's trailing newline](#the-response-templates-trailing-newline). Default: `'<\|im_start\|>assistant\n'` (single-quoted). |
| `max_length` | integer | Must be the same parameter the corpus was filtered at and the eval steps measure at. Default: `4096`. |
| `per_device_train_batch_size` | integer | Default: `1`. |
| `gradient_accumulation_steps` | integer | Default: `8`. |
| `learning_rate` | string | A number, quoted so that `1e-6` survives YAML 1.1 (which parses bare `1e-6` as a string); converted to a float by the renderer, which refuses a non-number. Default: `"1e-6"`. |
| `num_train_epochs` | number | Must be > 0. Default: `1`. |
| `save_steps` | integer | Must be >= 1: this step runs on preemptable capacity, so a run that never checkpoints loses everything on the first preemption. Default: `100`. |
| `seed` | integer | Default: `42`. |
| `resume` | string | `auto` \| `never` \| `require`. The trainer resumes on the mere **presence** of a checkpoint directory, so this is enforced as preflight validation rather than trusted. Default: `auto`. |
| `deepspeed_config` | string | Accelerate DeepSpeed config. **Relative resolves against `$DISTILL_HOME` (`/opt/distill`)**; a missing file fails the step before launch. Default: `configs/deepspeed/accelerate_deepspeed_zero3.yaml`. |
| `use_liger_memory_opt` | boolean | Fused linear+CE loss, no model-internal patching. Default: `false`. |
| `use_liger_swiglu_mlp` | boolean | Liger tiled-MLP patch to `GraniteSWAMLP`. **`true` is refused**: the patch is not part of this collection. Default: `false`. |
| `precomputed_logits_dir` | string | **Setting this stops the step being a control**: it becomes forward-KL distillation against the teacher logits in this directory (an output of the `space://steps/train/distill/teacher-logits` step). Must be a directory when set. Default: `""`. |
| `kd_top_k` | integer | KD only. Must be >= 1. Default: `256`. |
| `kd_weight` | number | KD only. Must be >= 0, and > 0 when `precomputed_logits_dir` is set. Default: `1.0`. |
| `ce_weight` | number | KD only. Must be >= 0; `kd_weight` and `ce_weight` may not both be 0. Default: `0.0`. |
| `kd_temperature` | number | KD only. Must be > 0. Default: `1.0`. |
| `max_dataset_size` | integer | Debug knob: `-1` = the whole corpus, or a positive row count. `0` and other negatives are refused. Default: `-1`. |
| `extra_config_yaml` | string | YAML mapping for the long tail of `CustomSFTConfig`. Merged **under** the explicit keys, so a collision is an error rather than a silent winner. Default: `""`. |

> **The `kd_*` keys are refused when changed without `precomputed_logits_dir`.** They are read
> only on the precomputed-logits path, so a changed value with no logits directory expresses an
> intent nothing would honour; the renderer stops instead of training plain CE under a config
> that reads as KD.

### Workload (`workload`)

| Field | Type | Purpose |
|---|---|---|
| `gpus_per_node` | integer | **Asserted** against the GPUs visible in the container (`CUDA_VISIBLE_DEVICES`, else `nvidia-smi -L`); a mismatch fails the step. Must match the allocation the target requests. Default: `8`. |
| `nodes` | integer | Only `1` is accepted; more is **refused**. Default: `1`. See [Single node only](#single-node-only). |
| `hf_home` | string | Overrides `HF_HOME` for this step only; empty leaves the launcher's value. Default: `""`. |

### Experiment tracking (`tracking`)

| Field | Type | Purpose |
|---|---|---|
| `tool` | string | `wandb`, `clearml`, or `none`. Default: `""` (none: tracking off). |
| `clearml_project` | string | ClearML project; required with `tool: clearml`. Default: `""`. |
| `clearml_run_name` | string | ClearML task name; derived when empty. Default: `""`. |
| `wandb_entity` | string | W&B entity; required with `tool: wandb`. Default: `""`. |
| `wandb_project` | string | W&B project; required with `tool: wandb`. Default: `""`. |
| `wandb_run_name` | string | W&B run name; derived when empty. Default: `""`. |

All empty means tracking off; see [Tracking](#tracking) before setting any of them.

### Monitor (top-level `config`)

| Field | Type | Purpose |
|---|---|---|
| `poll_interval_seconds` | integer | Monitor poll interval. Default: `900`. |
| `log_retrieval_mode` | string | Log retrieval mode. Default: `periodic` — a training run lasts far longer than the library's default `on_completion` mode surfaces anything for, so a stalled run would look identical to a slow one. |
| `log_retrieval_interval_seconds` | integer | Log retrieval interval. Default: `900`. |

The trainer package and this step's scripts are baked into the shared image under
`$DISTILL_HOME` (`/opt/distill`); nothing is cloned or mounted.

## Inputs and outputs

### Inputs

The step declares two required inputs, read as `{{ bindings.<name>.binding.path }}`:

| Input | Required | Type | Typical source |
|---|---|---|---|
| `student` | yes | model | `align.retagged_student` (the `space://steps/train/distill/tokenizer-align` step) |
| `corpus` | yes | dataset | `corpus.corpus` (the `space://steps/train/distill/data-prep` step) |

For the KD arm, `precomputed_logits_dir` stays a config key, wired from the
`space://steps/train/distill/teacher-logits` step.

`sft_config.student_model_path` and `sft_config.corpus_path` are no longer read; a target
that still sets either fails at run time with a message naming the input to bind instead.

### Outputs

| Output | Type | What it is |
|---|---|---|
| `checkpoint` | `model` | The trainer's `output_dir`. Emitted as `GB_ARTIFACT_ID:checkpoint GB_ARTIFACT_PATH:<abs output_dir>`. |

Declare it on the target as `uri: "env://{{ binding.path }}"`, `type: model`. In epic 61's
pipeline it is bound (`train-sft.checkpoint`) as the student of the `space://steps/train/distill/logit-distill`
step.

## Working directory and paths

The run starts in the step's working directory, `$GB_BUILD_WORKDIR` (falling back to `$PWD`).
The scripts run from the image, under `$DISTILL_HOME/steps/student-sft` (`/opt/distill`):
`run-sft.sh` renders the trainer config with `render_sft_config.py` and launches upstream's
`sft.py` through `accelerate`. The shared package and `sft.py` are at `$DISTILL_HOME/src`; the
step points `run-sft.sh` at them with
`SFT_SRC=$DISTILL_HOME/src/gb_steps_post_training/distillation` and
`LIB_DIR=$DISTILL_HOME/shell`.

- A relative `output_dir` is absolutised against `$GB_BUILD_WORKDIR` before the artifact marker
  is printed, because the monitor hands the path to the `env://` store, possibly from another
  host, and a relative `env:` URI is rejected at config load.
- A relative `deepspeed_config` resolves against `$DISTILL_HOME` (`/opt/distill`).
- The resolved `student` and `corpus` input paths, and `precomputed_logits_dir`, are passed
  through unchanged, so bind/give them as absolute paths.
- `run-sft.sh` puts its preprocessing cache in `sft-preprocess-cache/` beside `output_dir` (its
  parent directory), so runs writing different output dirs under one parent share it; set
  `SFT_PREPROCESS_CACHE_ROOT` to override.

## Example build.yaml

The warm-up stage, after align and data-prep (their targets as in the
`space://steps/train/distill/data-prep` step's example):

```yaml
    train-sft:
      environment_uri: space://home/environments/skypilot-slurm
      inputs:
        student:
          binding: align.retagged_student
        corpus:
          binding: corpus.corpus
      outputs:
        checkpoint:
          uri: "env://{{ binding.path }}"
          type: model
      steps:
        - step_uri: space://steps/train/distill/student-sft
          config:
            compute_config:
              num_nodes: 1
              num_gpus_per_node: $${NUM_GPUS_PER_NODE}
            workload:
              gpus_per_node: $${NUM_GPUS_PER_NODE}   # must match the allocation
              nodes: 1
            sft_config:
              output_dir: "$${RUN_NAME}/train-sft"
              max_length: $${MAX_LENGTH}             # the corpus's own budget
              # Must match the student's chat template: plain SFT always masks via this
              # string. The align target in the data-prep step's example runs
              # tokenizer-align with its defaults, which gives a ChatML student — so keep
              # this step's ChatML default ('<|im_start|>assistant\n', single-quoted YAML
              # with a literal backslash-n; see the trailing-newline section below). Set
              # the Granite-role markup only when align installed a Granite-role
              # chat_template (require_chatml: false), e.g.:
              # response_template: '<|start_of_role|>assistant<|end_of_role|>'
```

`max_length` must be the same parameter the corpus was filtered at and the eval steps measure at.

## Notes and limitations

### Two uses, and the second one is not a control

With `precomputed_logits_dir` **empty** this is the SFT baseline the distillation arms are
measured against. Every number an arm reports is a comparison; without this step the honest
statement about a distillation run is *"it got better at something, possibly just from more
training on this data."* The `arm` line near the top of the log says which of the two ran.

**Set `precomputed_logits_dir` and the same step becomes forward-KL distillation** against a
frozen teacher — the `space://steps/train/distill/teacher-logits` arm, wearing this step's name. A
recipe that sets it should say so in its own README.

In epic 61's pipeline this step's role is the **SFT warm-up stage** rather than a parallel
control: its checkpoint becomes the GOLD student. That is a recipe-level choice; the step is the
same either way.

### Using this step as a control

A control that trains at a different batch size, learning rate or sequence length than the
treatment is not a control. This step's defaults are **not** those of
`space://steps/train/distill/logit-distill`:

| Key | logit-distill (`config.gold_config`) | this step (`config.sft_config`) |
|---|---|---|
| `learning_rate` | `1.0e-05` | `1e-6` |
| `gradient_accumulation_steps` | `6` | `8` |
| `max_length` | `16384` | `4096` |
| `save_steps` | `500` | `100` |

`per_device_train_batch_size` (`1`) and `num_train_epochs` (`1`) agree. To run this step as
the control for a logit-distill run, set the four keys above to the values that run uses. The
response template differs too, by its trailing newline; see the next section.

### The response template's trailing newline

The single easiest thing to get silently wrong here, and it is a **transport** problem rather than
a config one.

`sft.py` can mask the loss to assistant tokens two ways: `apply_chat_template`'s
`{% generation %}` markers, or a scan of the rendered token ids for the literal
`response_template`; it raises if the resulting mask is all zeros. Which one runs depends on the
arm: KD (`precomputed_logits_dir` set) requests the markers, with `response_template` as its
fallback; plain SFT — `render_sft_config.py` pins `assistant_only_loss: False` — never requests
the markers, so `response_template` is always what masks the loss and must match the student's
chat markup. Its trailing newline **is the data** — that is where loss masking begins.

But gbserver fills every config string through Jinja, and its `SandboxedEnvironment`s are built
without `keep_trailing_newline`, so **Jinja strips exactly one trailing newline from each value**:

```
'<|im_start|>assistant\n'   ->  '<|im_start|>assistant'
```

A run then masks a span one token off, trains, and reports success — nothing errors, no NaN,
checkpoints written, loss plausible. That was measured on the `space://steps/train/distill/logit-distill` step
and is fixed the same way here: the default is **single-quoted YAML holding a
literal backslash-n**, which has no trailing whitespace for anything to strip, and the launcher
decodes it once inside the container.

The decode uses a sentinel — `"$(printf '%b.' "$V")"` then strip the `.` — because `$(...)`
*also* strips trailing newlines, so the obvious form loses exactly the character the mechanism
exists to carry. A test executes both forms and asserts the sentinel version keeps one more byte.

Installing `{% generation %}` markers via the `space://steps/train/distill/tokenizer-align`
step does **not** make them the mask in plain SFT — they are never requested there — so a
Granite-role student still needs `response_template` set to its own role markup; the SLURM build
test overrides the key for exactly that. The markers take over only in KD mode, where the
`response_template` fallback runs just if they yield no assistant tokens. A student whose
template has no markers **and** an empty `response_template` is refused before launch.

### Weight residency

`check_weight_residency` refuses to launch when GPFS has migrated the student's weights to tape,
where the first read blocks on a recall with the GPUs already held. It reads metadata only
(`mmlsattr -L`, else `st_blocks` arithmetic) and never reads a shard:

- `mmlsattr` reporting `OFFLINE` is authoritative and refuses; reporting resident clears the file.
- Without `mmlsattr`, the `st_blocks` heuristic can only condemn: a weight file of 16 MiB or more
  with under 50% of its size allocated refuses; otherwise it warns and starts normally.
- A weight path that does not exist or cannot be stat'd also refuses, and `allow_offline_weights`
  does not override that — it is not a tape recall.
- A hub id rather than a path is skipped, not condemned.

`precomputed_logits_dir` is deliberately not checked: it holds no weight shards and is streamed.

### `deepspeed_config`

The one deepspeed config the distill steps use is the shared
`$DISTILL_HOME/configs/deepspeed/accelerate_deepspeed_zero3.yaml`, baked into the GPU image from
`steps/train/distill/images/gpu/configs/` — `student-sft` has none of its own and reuses that
one. `configs/distillation/deepspeed/` was the pre-port path (an in-image
`/opt` copy that does not exist in this image) and stayed as a stale default through the port,
until a real run confirmed it missing ("deepspeed config not found"). It is an
**accelerate** config, not a bare DeepSpeed one, and it is load-bearing — its own header records a
predecessor whose `offload_param  offload_param_device: none` parsed as *one* key, so the setting
was silently dead. A typo in this file does not fail loudly.

### Boolean flags are rendered as pairs

`use_liger_memory_opt` / `use_liger_swiglu_mlp` are rendered as `--flag`/`--no-flag` pairs.
**This step is where that house rule was learned**: Jinja renders a YAML boolean with Python
casing, so `--use-liger-memory-opt {{ … }}` reached the script as the literal string `False`;
nothing errors, and a shell test against `"true"` is then false forever, silently, in both
directions.

`use_liger_swiglu_mlp` monkey-patches `GraniteSWAMLP.forward`, is needed only for long-context
(>=64K) GraniteSWA training, costs ~2-3x MLP forward, and applies to no model this collection
trains. Its module is not in the collection, so `true` is refused at render time rather than
failing with an ImportError minutes into an allocated run.

### Single node only

`nodes > 1` is **refused**. The script gets no host list, so a multi-node `accelerate launch`
would have no `main_process_ip`, port or `machine_rank` per host. Refusing beats launching one
node while reporting N — which would train a control at 1/N of the declared global batch and
report the declared one. Lifting it needs the provisioner's `RANK`/`TOTAL_NODES`/`MASTER_ADDR`
fed in as the `space://steps/train/distill/logit-distill` step does.

`gpus_per_node` is asserted for a related reason: a mismatch between what the recipe asked for and
what the scheduler granted is a run that trains at a different effective batch size than the config
says.

### Tracking

One tool per run. `tool` chooses it: `wandb`, `clearml`, or `none` (empty, the default, means
none: tracking off). A step that invented a project name would log every recipe's runs into one
bucket, so nothing is on unless the recipe says where.

**Breaking (#752):** a `tracking` block that set project keys without `tool` turned that tool on
before; it is now refused. Add `tool: clearml` or `tool: wandb`.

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
`report_to` is dropped, with a message; local TensorBoard stays. `extra_config_yaml`
may set `report_to` to `tensorboard` (or `[tensorboard]`), which is how to turn TensorBoard on
here, or to `none`, `[none]` or `[]` (all become `[]`: they only turn integrations off).
Anything else (`all`, `wandb`, `[clearml, tensorboard]`) is refused at render. logit-distill has
no such passthrough. The run name is optional;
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

### Hub kernels

The launcher does not set `HF_HUB_OFFLINE`, and sets `GOLD_PREFETCH_KERNELS=1` so `run-sft.sh`'s
kernel preflight fetches any required hub kernel missing from the HF cache inside the job. The
image caches no hub kernels: its `HF_HOME` is `/opt/hf-cache`, which the image does not create
and the environment mounts. On a cold cache the preflight fetches
`kernels-community/{mamba-ssm,causal-conv1d}` at the revisions `hub_kernel_pins.py` pins, and
`kernels-community/flash-attn2` at the major version transformers 5.20.2 asks for (3), which
transformers needs because the renderer selects `flash_attention_2` for a granite student. That
costs a hub fetch per run unless the mounted cache persists; a warm shared cache (the pinned
kernels prefetched once, out of band, against a persistent `workload.hf_home`) avoids it.

## Running as root

This step's image (`quay.io/granitebuild/steps/train/distill/images/gpu`) defaults to `DISTILL_UID=0` (root). On SLURM/enroot that
preserves the validated cluster behaviour: the containers run against group-shared
filesystems and a shared HF cache whose group membership a fixed uid cannot assume. On
Kubernetes or plain docker, where running as root is the actual exposure, build the image
with `--build-arg DISTILL_UID=1000` (see `steps/train/distill/images/gpu/Dockerfile`) or set `securityContext.runAsUser` in the
pod spec.
