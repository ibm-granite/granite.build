# lm-engine-pretrain

Pretrain an [lm-engine](https://github.com/IBM/lm-engine) model from scratch on a
SkyPilot environment. One target is one pretraining job: it renders
lm-engine's `config.yml` from `config.lme`, launches the run, and emits the
checkpoints as artifacts.

Reference it from a `build.yaml` as:

```yaml
step_uri: space://steps/train/lm-engine/pretrain
```

## Configuration

| Key | Default | What it does |
| --- | --- | --- |
| `image` | `""` | The lm-engine image reference, pinned by tag. Required. |
| `phase` | `train` | `train` runs pretraining; `data-check` only validates and summarises the tokenized corpus, then exits. |
| `train_dir` | `""` | The run's training directory. Required, and it must be a path on the cluster's shared filesystem that is stable across attempts of the same build, so a relaunch resumes from what the previous attempt wrote. |
| `lme` | `{}` | Every lm-engine knob, as the nested mapping lm-engine's `config.yml` expects. `{}` leaves lm-engine's own defaults. |
| `ckpt_rungs` | `""` | Comma-separated optimizer step counts at which to emit a checkpoint artifact mid-run, e.g. `"2000,4000"`. |
| `emit_checkpoint_artifacts` | `false` | Run the rank-0 checkpoint watcher at all. Set it to `true` when `ckpt_rungs` is set. |
| `checkpoint_watch_interval_seconds` | `60` | How often the watcher looks for a newly completed rung. |
| `require_progress` | `true` | Fail the step when the job made no optimizer progress, instead of reporting success for a job that wrote nothing. |
| `resume_from_checkpoint_dir` | `""` | Resume from this directory instead of the latest checkpoint under `train_dir`. Empty auto-detects, and starts fresh when `train_dir` holds no checkpoint. |
| `nccl_env` | `{}` | Cluster facts (interface names, HCA lists, timeouts), exported verbatim into the job's environment. Keys are used as given, so a cluster's `NCCL_*` and `UCX_*` settings belong here. Applied only when `num_nodes > 1`. |
| `nccl_debug` | `WARN` | `NCCL_DEBUG` for the job, on every run. |
| `nccl_timeout` | `"10800000"` | `NCCL_TIMEOUT` for the job, in ms, on every run. |
| `nccl_debug_subsys` | `""` | `NCCL_DEBUG_SUBSYS` for the job, on every run; empty leaves it unset. |
| `cos_endpoint` | `""` | The COS endpoint URL the corpus streams from, exported as `AWS_ENDPOINT_URL`. Required when `lme.cos_stream` is true. The access keys are not config: the build declares them as space secrets. |
| `cos_region` | `us-east` | `AWS_REGION` for the COS client; exported only when `lme.cos_stream` is true. |
| `wandb.project` | `""` | Weights & Biases project. |
| `wandb.mode` | `offline` | `offline` needs no API key; `online` needs one, `disabled` turns tracking off. |
| `wandb.name` | `""` | Run name; empty lets lm-engine pick one. |
| `wandb.entity` | `""` | W&B entity. |

## COS streaming

With `lme.cos_stream` true the corpus streams from COS (lm-engine patch 0005):
`lme.dataset_path` is a manifest built by `src/cos_manifest.py`, and the shards
are fetched into `lme.cos_cache_dir`, a node-local directory.

- **A per-job cache.** Each node caches in its own subdirectory of
  `cos_cache_dir`, named `<SLURM_JOB_ID>.<attempt token>.node<rank>` (off
  SLURM, `<attempt token>.node<rank>`), so two jobs, two attempts or two ranks
  that share a disk never read each other's shards. The trainer is handed that
  subdirectory as its `cos_cache_dir`.
- **Removed on exit.** An EXIT trap removes the subdirectory, never the shared
  base, on every exit path the shell sees (success, failure, SIGTERM). A failed
  removal prints `lm-engine: warning: could not remove the COS cache <dir>` and
  leaves the job's exit status as it was.
- **Free space.** Before the resume decision, the job checks that the cache's
  filesystem has at least `LME_COS_CACHE_MIN_KB` KB available (default
  25000000, about 25 GB, above the ~18 GB a node holds at the default knobs) and
  fails at once if not. `LME_COS_CACHE_MIN_KB` is an operations and test knob,
  read from the job's environment; the template does not set it.
- **What data-check read.** In COS mode, `phase: data-check` reads one parquet
  footer per sub-dataset and, on success, logs one line per object before the
  final `data-check: ok`:

  ```text
  data-check: cos ok s3://example-bucket/tables/example/sub_a/data/x.parquet (3 columns)
  data-check: ok
  ```

**Known limitation:** a job that is killed outright (SIGKILL, or a preemption
that ends in one) runs no trap and leaves its cache subdirectory behind.
Nothing sweeps those yet.

## Inputs

The step declares no named inputs: the corpus and the tokenizer arrive through
`config.lme`, as paths inside the image or on the cluster's shared filesystem, not
as bindings. `inputs.allow_unknown` is `true`, so a build may bind an
ordering-only input (a corpus-prep target's output, say) to sequence the targets
without the step reading it.

## Outputs

| Output | Type | When |
| --- | --- | --- |
| `checkpoint` | `model` | Optional: the final checkpoint of a `train` run. A `data-check` run emits nothing. |
| `checkpoint_<N>` | `model` | One per entry in `ckpt_rungs`, emitted as the run passes step `N`. The step cannot declare these — the rungs are a build-time choice, so the build that sets `ckpt_rungs` declares the matching outputs. |

## Example

```yaml
targets:
  - name: pretrain
    step_uri: space://steps/train/lm-engine/pretrain
    config:
      image: quay.io/granitebuild/gb-step-lm-engine:v0.1.0
      train_dir: /shared/runs/my-run/train
      ckpt_rungs: "2000,4000"
      emit_checkpoint_artifacts: true
      lme:
        model:
          n_layers: 24
        trainer:
          max_steps: 4000
      wandb:
        project: my-pretrain
    outputs:
      checkpoint: env:///shared/runs/my-run/artifacts/final
      checkpoint_2000: env:///shared/runs/my-run/artifacts/step-2000
      checkpoint_4000: env:///shared/runs/my-run/artifacts/step-4000
```

An `env://` output that another target reads must be a path on the cluster's shared
filesystem: the per-run working directory is deleted at target teardown.
