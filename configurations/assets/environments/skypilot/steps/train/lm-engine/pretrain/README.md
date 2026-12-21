# lm-engine-pretrain

Pretrain an [lm-engine](https://github.com/IBM/lm-engine) model from scratch on a
SkyPilot environment. One target is one pretraining job: it renders
lm-engine's `config.yml` from `config.lme`, launches the run, and emits the
checkpoints as artifacts. Two other phases share the step: `data-check`
validates the corpus and the tokenizer, and `manifest` builds the manifest a
COS-streaming run reads as its corpus.

Reference it from a `build.yaml` as:

```yaml
step_uri: space://steps/train/lm-engine/pretrain
```

## Configuration

| Key | Default | What it does |
| --- | --- | --- |
| `image` | `""` | The lm-engine image reference, pinned by tag. Required. |
| `phase` | `train` | `train` runs pretraining; `data-check` only validates and summarises the tokenized corpus, then exits; `manifest` builds a COS manifest from `manifest.*`, then exits (see [The manifest phase](#the-manifest-phase)). |
| `train_dir` | `""` | The run's training directory. Required (except by `phase: manifest`), and it must be a path on the cluster's shared filesystem that is stable across attempts of the same build, so a relaunch resumes from what the previous attempt wrote. |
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
| `cos_endpoint` | `""` | The COS endpoint URL the corpus streams from, exported as `AWS_ENDPOINT_URL`. Required when `lme.cos_stream` is true, and by `phase: manifest`. The access keys are not config: the build declares them as space secrets. |
| `cos_region` | `us-east` | `AWS_REGION` for the COS client; exported only when `lme.cos_stream` is true, or for `phase: manifest`. |
| `manifest.bucket` | `""` | `phase: manifest` only, like every `manifest.*` key: the COS bucket. Required. |
| `manifest.cos_root` | `""` | The prefix above each dataset folder; the run's `lme.cos_root`. Required. |
| `manifest.datasets` | `""` | The sub-dataset folders, a list or a comma-separated string; `NAME:COS_ROOT` gives one its own root. Required. |
| `manifest.out_dir` | `""` | The manifest directory, on the shared filesystem: what a run's `lme.dataset_path` then names. Required. |
| `manifest.workers` | `32` | Parallel footer reads. |
| `manifest.limit` | `0` | Only the first N shards per dataset, for a probe; `0` lists every shard. |
| `manifest.tokens_proxy` | `documents` | What the `tokens` column holds: `documents` (row counts) or `size` (bytes). With `lme.weights` unset, the loader mixes by it. |
| `manifest.data_subdir` | `data` | The folder under `<cos_root>/<dataset>` holding the parquet (Iceberg: `data`). |
| `manifest.append` | `false` | Merge into the manifest already in `out_dir` instead of refusing. |
| `manifest.allow_mixed_roots` | `false` | Accept a `NAME:COS_ROOT` whose root is not `cos_root`. The loader fetches every shard from the run's one `cos_root`, so such a dataset is listed but not fetchable. |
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
- **What data-check read.** In COS mode, `phase: data-check` checks the
  manifest's `meta/manifest.json` against the run (below), reads one parquet
  footer per sub-dataset and, on success, logs what it verified before the
  final `data-check: ok`:

  ```text
  data-check: manifest s3://example-bucket/tables/example (1200 shards)
  data-check: cos ok s3://example-bucket/tables/example/sub_a/data/x.parquet (3 columns)
  data-check: ok
  ```

  A manifest built by an older builder has no `manifest.json`; data-check then
  logs `data-check: warning: <dataset_path> has no meta/manifest.json; bucket and
  root not verified (rebuild with the manifest phase)` instead of the first line
  and goes on.

**Known limitation:** a job that is killed outright (SIGKILL, or a preemption
that ends in one) runs no trap and leaves its cache subdirectory behind.
Nothing sweeps those yet.

## The manifest phase

`phase: manifest` runs `src/cos_manifest.py` on `manifest.*`: it lists
`s3://<bucket>/<cos_root>/<dataset>/<data_subdir>/` for each dataset and reads
one parquet footer per shard (for the row count); no shard body is downloaded.
It writes `out_dir` as patch 0005's loader reads it:

```text
<out_dir>/<dataset>/          one empty folder per dataset
<out_dir>/meta/counts.csv     dataset/filename,size,documents,tokens; one row per shard
<out_dir>/meta/manifest.json  where the rows came from; written last
```

`manifest.json` (format 1) records the bucket, `cos_root`, `data_subdir`,
`tokens_proxy`, `limit` and, per dataset, its root, shard count, bytes, documents
and limit, with a UTC timestamp. No endpoint and no credential. `data-check`
refuses a run whose `lme.cos_bucket` or `lme.cos_root` differs from it, or whose
sub-datasets it does not list.

- **Nothing train needs.** The phase exports only `LME_PHASE`,
  `LME_MANIFEST_JSON` (the `manifest` mapping), `AWS_ENDPOINT_URL`, `AWS_REGION`
  and `HOME`; `train_dir` is not required. The HMAC keys come from the build's
  declared secrets, as for a COS-streaming run.
- **The output.** On success the job prints
  `GB_ARTIFACT_ID:manifest GB_ARTIFACT_PATH:<out_dir>`, so the build declares a
  `manifest` output (`uri: "env://{{ binding.path }}"`, type `dataset`). A
  failed build registers nothing and fails the step with the builder's exit
  status.
- **Never a partial manifest.** Every listing and footer read finishes before
  anything is written; a footer read is retried with backoff, and one that keeps
  failing, or a dataset with no shard, stops the build (exit 1) with nothing
  written. Both files are written atomically, `counts.csv` first.
- **Refusals (exit 2).** An existing `meta/counts.csv` without `append`; with
  `append`, a `counts.csv` with no `manifest.json` (provenance unknown: rebuild
  into a fresh `out_dir`) or a bucket, `cos_root`, `data_subdir` or
  `tokens_proxy` other than the existing manifest's.
- **Appending.** Rows merge by `dataset/filename`, the new listing winning. Each
  listed dataset's entry is recounted from the merged rows; `limit` is kept per
  dataset and the top-level `limit` is their maximum, so one probe dataset marks
  the whole manifest a probe.

The render refuses `phase: manifest` without `manifest.bucket`,
`manifest.cos_root`, `manifest.datasets`, `manifest.out_dir` or `cos_endpoint`.

## Inputs

The step declares no named inputs: the corpus and the tokenizer arrive through
`config.lme`, as paths inside the image or on the cluster's shared filesystem, not
as bindings. `inputs.allow_unknown` is `true`, so a build may bind an
ordering-only input (a corpus-prep target's output, say) to sequence the targets
without the step reading it.

## Outputs

| Output | Type | When |
| --- | --- | --- |
| `checkpoint` | `model` | Optional: the final checkpoint of a `train` run. A `data-check` or `manifest` run does not emit it. |
| `data_check` | — | Emitted by a passing `data-check` run (`GB_ARTIFACT_PATH` is `train_dir`), so a build can order `train` after it. Declared by the build. |
| `manifest` | — | Emitted by a successful `manifest` run, at `manifest.out_dir`. Declared by the build. |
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
