# hf-export (SkyPilot / SLURM; LSF work in progress)

Packages one `checkpoint-N` of an HF Trainer or accelerate training run (SFT,
distillation, or anything else that writes `checkpoint-N/` directories) into a
self-contained, downloadable HuggingFace model directory. It selects the checkpoint, prunes
resume state, normalises the tokenizer and model config for publishing, and asserts the
result loads. It is not a weight converter, needs no GPU, and runs in its own small CPU
image on SkyPilot's SLURM and LSF backends. SLURM is the tested path (see below); the
`lsf` subtype and its LSF build test are kept as work in progress — SkyPilot-LSF support
was removed in #942 and no LSF cluster is available, so they cannot run today.

> **Moved from `space://steps/distill/hf-export`.** The step is the same, with the same
> config and the same inputs and outputs; only the URI and the image changed. A recipe
> switches by changing `step_uri`. An `hf_model` directory exported by the old step is
> recognised by the new one and skipped, not redone.

> **Developing or testing this step?** See `steps/aux/hf-export/skypilot/README.md` in
> the granite.build repository for how the step is generated, tested, and published —
> including the SLURM build test that runs the full train → export pipeline on the SLURM cluster.

## Referencing the step

Point your build's Space at one that provides the step, then reference it by the stable
`space://steps/aux/hf-export` URI:

```yaml
steps:
  - step_uri: space://steps/aux/hf-export
```

## Config contract (`export_config`)

All fields in the first two tables live under the step's `config.export_config`.

The trainer's output directory is no longer a config field; it is the required
`train_output` target input — see [Inputs](#inputs) below. It must be the **trainer's**
`output_dir` — the parent containing `checkpoint-25/`, `checkpoint-50/`, … — not a single
checkpoint.

### Optional

| Field | Type | Purpose |
|---|---|---|
| `dest` | string | Where the packaged model is written; this is what gets published as `hf_model`. A relative value resolves against `$GB_BUILD_WORKDIR`. Default: `hf_model`. |
| `checkpoint` | string | Which checkpoint to publish: a bare `checkpoint-N` (resolved under the `train_output` input) or a path. Empty selects the **highest step number**, not the newest mtime. Default: `""`. |
| `padding_side` | string | `right` (publish-correct, the reason this step exists) \| `left` (knowingly publishing a generation-only artifact) \| `keep` (copy the trainer's value verbatim). Default: `right`. |
| `allow_unknown` | boolean | `false` refuses checkpoint files the keep list does not recognise; `true` drops them and records them in `export_manifest.json`. Default: `false` — but see [allow_unknown and distributed checkpoints](#allow_unknown-and-distributed-checkpoints). |
| `chat_template_thinking` | string | `keep` \| `default-off`: which generation prompt `apply_chat_template(..., add_generation_prompt=True)` hands out. Default: `keep`. |
| `verify` | boolean | Load the result with `AutoConfig`/`AutoTokenizer` before declaring success. Costs seconds; catches an export missing a file. Default: `true`. |

The optional `expected_tokenizer` input (see [Inputs](#inputs)) replaces
`expect_tokenizer_from`: a tokenizer directory the export must agree with, token id for
token id — the tokenizer the run trained with (in a distillation recipe, the
`retagged_student` output of the `space://steps/train/distill/tokenizer-align` step). Unbound
skips the check.

> **Bind `expected_tokenizer` rather than leaving it unbound.** It is the only check in the
> pipeline that catches a checkpoint trained against a different tokenizer than the recipe
> believes, which no amount of "does it load" can detect.

### Top-level step config

| Field | Type | Purpose |
|---|---|---|
| `compute_config` | mapping | Node and CPU counts, e.g. `{num_nodes: 1, num_cpus_per_node: 4}`. No GPU is needed. |
| `launcher_config` | mapping | SkyPilot launcher overrides, notably `resources` (`cluster`, `zone`, `memory`) and `image_id`. |
| `poll_interval_seconds` | integer | Read by the shared `space://monitors/skypilot` monitor. Default: `300`. |
| `log_retrieval_mode` | string | Read by the shared monitor. Default: `on_completion`. |

## Inputs and outputs

### Inputs

The step declares its inputs, read as `{{ bindings.<name>.binding.path }}`:

| Input | Required | Type | Typical source |
|---|---|---|---|
| `train_output` | yes | model | the trainer target's output directory, e.g. the `checkpoint` output of `space://steps/train/distill/logit-distill` or `student-sft` |
| `expected_tokenizer` | no | model | the tokenizer the run trained with, e.g. `align.retagged_student`; unbound skips the cross-check |

Binding `expected_tokenizer` means the cross-check cannot name a tokenizer this build did
not produce. `export_config.checkpoint` stays a config key: it is the NAME of the
checkpoint under `train_output` to publish (e.g. `"checkpoint-500"`), not a path.

Nothing is deleted, moved or written under `train_output`.

`export_config.train_output_dir` and `export_config.expect_tokenizer_from` are no longer
read; a target that still sets either fails at run time with a message naming the input to
bind instead.

### Outputs

| Output | Type | What it is |
|---|---|---|
| `hf_model` | `model` | The `dest` directory: the kept model and tokenizer files plus `export_manifest.json`, which records the source checkpoint, what was kept, pruned and dropped, every normalisation, and the `padding_side` and `chat_template_thinking` policies. |

The step template prints the marker after the export script returns successfully:

```
GB_ARTIFACT_ID:hf_model GB_ARTIFACT_PATH:<absolute dest>
```

Declare `hf_model` on the target (typically `uri: "env://{{ binding.path }}"`,
`type: model`). Any step that loads an HF model directory can consume it; in this repo
those include the `space://steps/train/distill/teacher-divergence` step (`student`), the
`space://steps/train/distill/repetition-check` step (one rung per export) and `space://steps/bfcl-eval`
(`model_path`).

## Working directory and paths

- The run block sets `WORK="${GB_BUILD_WORKDIR:-$PWD}"`. A relative `dest` is absolutised to
  `$WORK/<dest>` before the marker, because the monitor hands the path to the `env://` store,
  possibly from another host, and a relative `env:` URI is rejected at config load.
- The resolved `train_output` and `expected_tokenizer` input paths, and `checkpoint`, are
  passed to the script unchanged. Use absolute paths; bindings already resolve to absolute
  paths.
- Nothing is cloned or mounted: `export_hf_model.py` and its resume gate are baked into
  the image at `$HF_EXPORT_HOME` (`/opt/hf-export`), and the workload is
  `python $HF_EXPORT_HOME/export_hf_model.py` from the image's venv.
- `HF_HUB_OFFLINE=1` and `HF_HOME=/opt/hf-cache`: a missing local file fails here rather than
  silently fetching.

## Example build.yaml

The `export` target after a trainer, here from a distillation recipe on a SLURM cluster.
`align` and `train` are targets running the `space://steps/train/distill/tokenizer-align` and
`space://steps/train/distill/logit-distill` steps; they are elided here.

```yaml
granite.build:
  name: distill-export-example
  version: 0.0.1
  targets:
    # align, corpus, train: elided.

    export:
      environment_uri: space://home/environments/skypilot-slurm
      inputs:
        train_output:
          binding: train.checkpoint
        # Bound so the cross-check below cannot name a tokenizer this build did not produce.
        expected_tokenizer:
          binding: align.retagged_student
      outputs:
        hf_model:
          uri: "env://{{ binding.path }}"
          type: model
      steps:
        - step_uri: space://steps/aux/hf-export
          config:
            compute_config:
              num_nodes: 1
              num_cpus_per_node: 4
            launcher_config:
              resources:
                # A 3B checkpoint plus its verify load. Host memory, per node.
                memory: 64
            export_config:
              dest: "/shared/run/hf_model"
              # Needed for a multi-GPU training run; see Notes and limitations.
              allow_unknown: true
```

## Notes and limitations

### What it is, and what it deliberately is not

**It is not a weight converter.** It needs HF-native `model.safetensors` (or sharded
`model-*.safetensors`) **at the checkpoint root**, which HF Trainer writes for a plain or
FSDP run, and for DeepSpeed ZeRO-3 when `zero3_save_16bit_model: true` is set (the
distillation trainers set it). Any DeepSpeed `global_step*/` shard tree beside it is left
behind. Anyone
expecting `zero_to_fp32.py` to be invoked here will not find it: that tree is **pruned, not
converted**.

It has five jobs, each of which exists because the trainer cannot do it:

| | Why the trainer can't |
|---|---|
| **SELECT** which `checkpoint-N` is the release | The trainer saves every `save_steps` and has no notion of "the one we ship". Eval may well prefer an earlier checkpoint over the last. |
| **PRUNE** resume state | `global_step*/`, optimizer, scheduler and RNG state are needed *during* a run and are noise in a release — and publishing them invites someone to resume from a release. ~4.7 G → ~679 M measured. |
| **NORMALISE** `padding_side`, strip `local_files_only`/`is_local` | A trainer that **generates** (e.g. on-policy distillation) sets `left`. Correct for a trainer, wrong for a published model, where left padding silently corrupts batched non-generative use. |
| **REWRITE** a `tokenizer_class` of `TokenizersBackend` to `PreTrainedTokenizerFast` | transformers 5 records its fast-tokenizer backend under a name transformers 4 cannot resolve, so a v4 consumer raises `ValueError: Tokenizer class TokenizersBackend does not exist` before reading a token. These steps run transformers 5.8.0, so every published model carried the pin — `bfcl-eval`, a v4 image, died on it in a test run. `PreTrainedTokenizerFast` exists in both generations and loads `tokenizer.json` directly, so the spelling changes and the tokenizer does not. Only that one name is rewritten; any other class is left alone. |
| **ASSERT** the result loads | A directory missing one file it needs looks fine until a user downloads it. |

Grafting a tokenizer from somewhere else is **not** one of its jobs. If the trainer's tokenizer
disagrees with the corpus the run trained on, that is a defect to fail on, not to paper over at
packaging time — which is what the `expected_tokenizer` input is for.

**The prune is by omission.** Files reach `dest` through `shutil.copy2` against an explicit keep
list; nothing is deleted, moved or written under the `train_output` input. So pointing this step
at a checkpoint you did not produce is safe.

The NORMALISE job also covers the model config and `tokenizer.json`; `src/export_hf_model.py`
documents each rule and the measurement behind it. In short: numeric values that transformers 5
nests under a `*_parameters` dict (notably `rope_parameters.rope_theta`) are also written at top
level, because transformers-4-schema consumers such as vLLM and `bfcl-eval` read only the
top-level key; the trainer's runtime `truncation`/`padding` state is stripped from
`tokenizer.json`; a `use_cache: false` left by the trainer (which disables the KV cache for
gradient checkpointing) is restored to `true`; and an infinite `time_step_limit` sentinel that
transformers 4 cannot read is dropped.

### `checkpoint` selection

Empty selects the **highest step number**, which is *not* newest mtime: a resumed run rewrites
older checkpoints' mtimes, so mtime ordering can pick one that is behind. Set it explicitly
(`checkpoint-500`) to publish a specific one — for instance when eval preferred an earlier
checkpoint over the last.

### `padding_side` and `chat_template_thinking`

- `padding_side: keep` is for reproducing an existing release byte-for-byte, or for diagnosing
  whether `padding_side` is the culprit. Whichever value is chosen, the change (or its absence)
  is recorded in `export_manifest.json`, so a published model can be traced back to what was
  done.
- `chat_template_thinking` applies to Granite-style chat templates with an
  `enable_thinking` switch. It is **not** a training-data policy such as the `think_policy` of
  the `space://steps/train/distill/data-prep` step, which decides whether reasoning traces stay in
  the training data. This key touches no data, only which generation prompt a consumer gets. `keep`
  copies `chat_template.jinja` verbatim and is the default, because which prompt a published
  model hands out is a decision about the artifact, and this step's job is to make it explicit
  and recorded, not to make it. `default-off` flips the default prompt to
  `<|im_start|>assistant\n<think></think>` instead of `<|im_start|>assistant\n<think>\n`; it is
  right for a model trained on data with no think traces, whose weights were never
  conditioned on the newline the reasoning prompt ends with.

### `allow_unknown` and distributed checkpoints

`false` is the default on purpose: the keep list is explicit, so a future transformers or TRL
release that starts writing a new file would otherwise have it silently published in a
directory users download. A failure here means "someone must classify this file" — a one-line
change, not an incident.

In practice, a checkpoint from a **multi-GPU** training run fails that check: HF Trainer writes
one `rng_state_<rank>.pth` per rank, while the classifier's known-prune list carries only the
single-process `rng_state.pth`. Recipes exporting a multi-GPU run (the distillation recipes
do) therefore set `allow_unknown: true`; `export_manifest.json` still records exactly what was
dropped.

### Resume

A restarted recipe re-runs every step. If `dest` already holds an export made under the same
expectation (source checkpoint, kept files and policy flags), the step prints
`nothing to do` and still emits the `hf_model` marker. If `dest` holds an export made under a
different expectation, the step refuses and fails rather than overwrite it. An existing export
whose `config.json` no longer meets the current normalisation rules is re-exported rather than
skipped. The completion record is written only after `verify` passes. Exports made by the
earlier `space://steps/distill/hf-export` are read the same way: the record format and its step
name are unchanged.

### Why the export comes before eval

An evaluator such as `bfcl-eval` needs an **HF-native model directory** loadable by vLLM, not a raw `checkpoint-N`
carrying DeepSpeed state. So `export` is not optional decoration between training and
capability evaluation — it is what makes the checkpoint loadable by anything but the trainer.

### Runtime

- **Type** `data_processing`; **environment** SkyPilot, SLURM and LSF (`subtypes: [lsf, slurm]`).
- **Image** `quay.io/granitebuild/steps/aux/hf-export`, this step's own CPU image
  (the version is pinned in `step.yaml`), built from the Dockerfile next to the step: Python 3.12 with `transformers`, `tokenizers`,
  `safetensors` and `huggingface-hub`, hash-locked in `requirements.lock`. No torch.
- **No GPU**, by design — if this step appears to need one, something has been misdiagnosed.
  CPUs and memory come from the build.yaml.

## Running as root

This step's image (`quay.io/granitebuild/steps/aux/hf-export`) defaults to `DISTILL_UID=0` (root). On SLURM/enroot that
preserves the validated cluster behaviour: the containers run against group-shared
filesystems and a shared HF cache whose group membership a fixed uid cannot assume. On
Kubernetes or plain docker, where running as root is the actual exposure, build the image
with `--build-arg DISTILL_UID=1000` (see `steps/aux/hf-export/skypilot/Dockerfile`) or set `securityContext.runAsUser` in the
pod spec.
