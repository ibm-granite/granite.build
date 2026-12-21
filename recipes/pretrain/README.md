# lm-engine pretraining

Pretrain a model from scratch with [lm-engine](https://github.com/open-lm-engine/lm-engine),
export its checkpoints to Hugging Face format while the run continues, and score
them. The defaults are the granite-4 350M muP model at about 500B tokens; a
smoke layer runs the same graph in GPU-minutes, and a 165M example shows the
other parametrization.

| Path | What it is |
|---|---|
| [`pretrain/build.yaml`](pretrain/build.yaml) | The recipe: corpus check, training, the checkpoint ladder, the exports, the benchmark evals with their results checks, and the optional Hugging Face pushes. |
| [`pretrain/parameters.yaml`](pretrain/parameters.yaml) | The experiment's knobs — 113 of them, in 19 groups. Every model knob is an upper-cased knob of the training step's `render_config.DEFAULT_KNOBS`. |
| [`pretrain/smoke.yaml`](pretrain/smoke.yaml) | A layer that shortens a run to 4 optimizer steps on one 2-GPU node. |
| [`pretrain/models/165m-sp-768x17.yaml`](pretrain/models/165m-sp-768x17.yaml) | A layer: a 165M standard-parametrization model (768 x 17), instead of the 350M muP default. |
| [`pretrain-eval/`](pretrain-eval/) | The evals alone, pointed at exports a previous run wrote (`EXPORTS=<rung>=<uri>,...`). |
| [`cos-manifest/`](cos-manifest/) | One CPU job that builds the manifest a COS-streaming run reads as its corpus (see [Streaming from COS](#streaming-from-cos)). |
| [`site.example.yaml`](site.example.yaml) | The recipes' own site keys (partitions, the training image, the output root, the corpus, the tokenizer), all with fake values. The cluster itself is the space's templated `skypilot-slurm` environment. |

The steps the recipe runs live in [`steps/train/lm-engine/`](../../steps/train/lm-engine/)
(the image, the pretraining step and the export step) and
[`steps/eval/<family>/`](../../steps/eval/) (the benchmarks). The evals are the
distill recipes' protocol, from the post-training recipes' eval catalog; see
[Benchmark evals](#benchmark-evals).

## The graph

```
data-check ──▶ train ──▶ export-N ──▶ eval-<entry>-ckN ──▶ results-ckN ──▶ results-combined ──▶ push-evals
   (CPU)    (multi-node    (CPU)           (1 GPU)            (CPU)            (CPU)              (CPU)
                GPU)          │
                              └──▶ push-N
                                    (CPU)
```

The two `push-` targets exist only when `HF_PUSH_ORG` is set; see
[Publishing to Hugging Face](#publishing-to-hugging-face).

`data-check` runs the training step with `phase: data-check` in one cheap CPU
job. It reads schemas only, and it fails in seconds on a mis-mounted volume, a
misspelled sub-dataset or a tokenizer whose special-token ids disagree with the
model knobs — before `train` asks for `NUM_NODES x GPUS_PER_NODE` accelerators
and dies building its dataloader. `train` binds it for ordering only; no
artifact flows between them.

Everything to the right of `train` exists because of the **rungs**. A rung is a
checkpoint the trainer writes mid-run: the rank-0 watcher prints
`GB_ARTIFACT_ID:checkpoint_<N>` once checkpoint N is completely written, so
gbserver dispatches work on rung N while training continues.

| Target | Present when |
|---|---|
| `data-check` | always |
| `train` | always |
| `export-N` | N is in `EXPORT_RUNGS` **or** `EVAL_RUNGS` |
| `eval-<entry>-ckN` (and `eval-<entry>-ckN-generate` for a split entry), `results-ckN` | N is in `EVAL_RUNGS`, and `SCREEN_EVALS` — or, for N in `FULL_EVAL_RUNGS`, `FULL_EVAL_SET` — names `<entry>` |
| `results-combined` | any `results-ckN` exists |
| `push-N` | `export-N` exists and `HF_PUSH_ORG` is set |
| `push-evals` | `results-combined` exists and `HF_PUSH_ORG` is set |

The two rung lists are a **union**, not a subset: an eval rung implies an export
rung, because an eval scores a Hugging Face directory. Naming a rung in both
lists still produces one checkpoint and one export. Every rung must sit on the
save grid (`SAVE_INTERVAL`) and inside the run; a rung that does not fails the
render rather than becoming a target that never dispatches. Either list may
instead be `every`, on its own: each multiple of `SAVE_INTERVAL` up to
`NUM_TRAINING_STEPS`, the final step included only when it is on the grid.

## Setup

Once per cluster:

1. Render the cluster's environment. The recipes run in the space's templated
   `skypilot-slurm` environment, which `make templated-envs` renders from your own
   parameter file (the hosts, the account and QOS, the shared paths, the container
   mounts, the GPU constraint, the SSH key secret; see
   [`configurations/templates/environments/`](../../configurations/templates/environments/README.md)):

   ```bash
   make templated-envs ENV_PARAMS_DIR=<dir>    # <dir>/skypilot-slurm.yaml
   ```

   That writes `space://home/environments/skypilot-slurm` into your home space
   (`$GB_HOME/local-space`), and every recipe's `parameters.yaml` defaults
   `ENVIRONMENT_URI` to the space's `SKYPILOT_SLURM_ENVIRONMENT_URI` variable,
   which points there. The environment names the cluster; the recipe never does.
2. Fill in the recipes' own site values. Copy
   [`site.example.yaml`](site.example.yaml) to a private place and fill in your
   own values: the partitions the targets name (`CPU_PARTITION` the same value as
   in your parameter file), the GPU models, `NCCL_ENV`, the training image, the
   output root, the corpus with its format, and the tokenizer. You may split it into layers
   (for example the cluster's facts, then a corpus layer), passed in order; the
   layers must not share a key. Keep them out of this repository.
3. Build the images and push them to a registry the cluster can pull from.
   The training image: `make -C steps/train/lm-engine image check-image
   publish-image REGISTRY=...`, pinned as `LME_IMAGE` by tag or digest, never
   `latest`. The eval images are the catalog's public pins (`EVAL_IMAGES` in
   [`eval-catalog.yaml`](../post-training/eval-catalog.yaml)); there is nothing to
   build for them.

## Running it

The site file (or its layers, in order) always comes first among the
`--param-file`s, and the eval catalog after it whenever a rung is evaluated.
`RUN_NAME` is required: every output lives under
`RUN_DIR = WORKDIR_ROOT/RUN_NAME/<build id>`, so a re-run never collides with an
earlier build's artifact URIs. `EXP` is the lm-engine experiment name only; it
names no directory.

**Smoke: the training graph in GPU-minutes.** Run this first on a new cluster.

```bash
gb build start -f recipes/pretrain/pretrain/build.yaml \
  --param-file <site.yaml> \
  --param-file recipes/pretrain/pretrain/smoke.yaml \
  --param RUN_NAME=smoke
```

Add the evals to it with `--param-file recipes/post-training/eval-catalog.yaml
--param EVAL_RUNGS=2,4 --param SCREEN_EVALS=lmeval-base-core --param LIMIT=8`. Not
`base-eval`: the smoke trains at `SEQ_LEN` 1024, which the export records as the model's
context length, and `lmeval-mmlu`'s 5-shot prompts do not fit in it.

**A full run with a ladder.** Rungs every 10,000 steps, the base-model screen on
each eval rung, the whole catalog on the last:

```bash
gb build start -f recipes/pretrain/pretrain/build.yaml \
  --param-file <site.yaml> \
  --param-file recipes/post-training/eval-catalog.yaml \
  --param RUN_NAME=run1 \
  --param EXPORT_RUNGS=10000,20000,40000,80000,120000 \
  --param EVAL_RUNGS=20000,40000,80000,120000 \
  --param SCREEN_EVALS=base-eval \
  --param FULL_EVAL_RUNGS=120000
```

`--param EVAL_RUNGS=every` screens every checkpoint the run saves instead. Mind
the cost: it launches rungs x screened entries eval jobs (a split entry is two),
which at the defaults is twelve rungs' worth. A `SAVE_INTERVAL` past
`NUM_TRAINING_STEPS` leaves `every` with no rung, and fails the render
(`every_must_expand_to_at_least_one_rung_SAVE_INTERVAL_is_past_NUM_TRAINING_STEPS`)
rather than training a run that evaluates nothing. An `EVAL_RUNGS` rung that
picks no eval fails it too (`EVAL_RUNGS_must_pick_an_eval_with_SCREEN_EVALS_or_FULL_EVAL_RUNGS`).

**Score exports that already exist.** No training, no export: `pretrain-eval`
is `distill-eval`'s front end on the same eval targets. `EXPORTS` maps each rung
to its exported model (`env:///<path>` or `hf://...`); `SCREEN_EVALS` and
`FULL_EVAL_RUNGS` pick as above, or `EVALS=<rung>:<names>;...` names each rung's
evals outright.

```bash
gb build start -f recipes/pretrain/pretrain-eval/build.yaml \
  --param-file <site.yaml> \
  --param-file recipes/post-training/eval-catalog.yaml \
  --param RUN_NAME=rescore1 \
  --param EXPORTS=20000=env://<run dir>/export/ckpt_20000/hf,40000=env://<run dir>/export/ckpt_40000/hf \
  --param SCREEN_EVALS=base-eval
```

**A different architecture.** Layer a model file, and put `smoke.yaml` last if
you want both:

```bash
gb build start -f recipes/pretrain/pretrain/build.yaml \
  --param-file <site.yaml> \
  --param-file recipes/pretrain/pretrain/models/165m-sp-768x17.yaml \
  --param-file recipes/pretrain/pretrain/smoke.yaml \
  --param RUN_NAME=sp165m
```

A list or a mapping — `KERNELS`, `NCCL_ENV` — can only arrive in a
`--param-file`. `--param KEY=VALUE` hands every value through as a string, so a
list passed that way renders as the text of a list.

## Benchmark evals

The evals are the distill recipes' protocol, carried here as the same text (see
the distill README's
[Benchmark evals](../distill/README.md#benchmark-evals) for the full account):
the entries, the sets and the image pins are the post-training recipes' eval
catalog, [`recipes/post-training/eval-catalog.yaml`](../post-training/eval-catalog.yaml),
which a build that picks an eval takes as a parameter layer after the site file.

- **The protocol.** Every `EVAL_RUNGS` rung runs `SCREEN_EVALS`; a rung in
  `FULL_EVAL_RUNGS` (which must be eval rungs) also runs `FULL_EVAL_SET` (default
  `full-eval`). Names are catalog entries or sets; a rung runs the union, in
  catalog order. `LIMIT` scores only the first N examples of each task.
- **`base-eval` is the screen for a base model.** It holds the likelihood-scored
  lm-eval entries: `lmeval-base-core` (hellaswag, arc, piqa, winogrande,
  lambada, scored on `acc`) and `lmeval-mmlu` (5-shot, whose prompts need more
  than 1024 tokens of context). `lmeval-base-core` is in the catalog's `base`
  category, which `full-eval` leaves out.
- **Keep chat and agentic entries off a base model's screen.** Most of
  `full-eval` prompts in chat or calls tools, which a from-scratch checkpoint has
  no template for: such entries score near zero, and look like a result. Put
  them on a final checkpoint, through `FULL_EVAL_RUNGS` or `pretrain-eval`.
- **Green means results.** `results-ckN` binds only rung N's evals and runs
  [`results.py`](../post-training/results.py) over them: each must have left a
  real `results.json` under its own directory, naming its benchmark, with
  `n > 0`. It writes `summary.csv` and `summary.md` under
  `RUN_DIR/results/ckpt_N` and fails if any eval has no real result.
  `results-combined` binds every `results-ckN` and writes one column per rung
  under `RUN_DIR/results/combined`. A failed eval leaves its rung without a
  table, and `results-combined` (and `push-evals`) never run.
- **Where the evals write.** `RUN_DIR/evals/ckpt_N/<family>/<run name>`.

The shared text sits between `# >>> shared eval protocol` / `# >>> shared eval
targets` markers in all four builds (`pretrain`, `pretrain-eval`, `distill`,
`distill-eval`); the tests hold the copies equal and the rendered targets equal
to distill's. Change one, then copy it to the other three.

## Publishing to Hugging Face

Pushing is off by default. To turn it on, set `HF_PUSH_ORG` in the site
file to the Hub org (or user) to publish to, and give the space an `HF_TOKEN`
secret that can write there. With it set, each run publishes to private repos:

- **One model repo per run**, `<HF_PUSH_ORG>/<repo>`, with each exported rung
  under `ckpt_<N>/` on `main`. `<repo>` is `HF_PUSH_REPO`, or `<EXP>-<RUN_NAME>`
  when that is empty.
- **One dataset repo for the results**, `<HF_PUSH_ORG>/<repo>-evals`, holding
  `results-combined`'s `summary.csv` and `summary.md`. `pretrain-eval` pushes
  this one too, under its own `RUN_NAME` unless `HF_PUSH_REPO` names the
  training run's repo.

In a Hugging Face Enterprise org, your account may be able to write only inside
a resource group, so the repos have to be created in it. Two settings do that:

- `HF_RESOURCE_GROUP_ID` in the site file: the group's id, not its name (the
  Hub has no lookup by name for a non-admin token). Every push output then
  carries it as `store_push.config.hf.resource_group_id`.
- The org in the hf store's `enterprise_organizations`, or gbserver refuses
  the pin. The store the space resolves is the checkout's
  `configurations/assets` copy: the GB-home assets are listed after it, so a
  per-user store there does not override it. Until there is a per-space way to
  mark an org, add it to the store gbserver runs with.

To check a token before a run, `https://huggingface.co/api/whoami-v2` shows its
role (`write`, or fine-grained scopes). The org role it lists can stay `read`,
because resource-group roles are not listed there.

A rung is pushed as soon as its export is done, while training continues.
`push-N` checks that the export is complete (a `config.json` and at least one
`.safetensors` file) and hands the directory to gbserver's `hfpush` step, which
uploads it as a separate CPU job. To load a rung:

```python
from transformers import AutoModelForCausalLM

model = AutoModelForCausalLM.from_pretrained("example-org/<repo>", subfolder="ckpt_20000")
```

The render rejects an org or repo name the Hub would refuse, before any job is
queued. Only letters, digits, `.`, `_` and `-` are allowed, and the repo name may
be at most 90 characters.

## Resuming

`MAX_RETRIES` (2 by default) lets gbserver retry a failed build in place,
re-running only the failed targets. `train` resumes from its own build-stable
`train_dir`, which sits outside the per-target workdir that teardown deletes, so
a fault does not re-train from step 0. The step refuses an attempt that makes no
optimizer progress, so a deterministic failure does not spend every retry
holding the allocation.

Once the retries are spent, continue the same build by hand. It reuses the
targets that succeeded and re-runs the rest:

```bash
gb build restart <build-id>
```

To continue a run in a **new** build, point `RESUME_FROM_CHECKPOINT_DIR` at the
old run's `train` directory (`WORKDIR_ROOT/<RUN_NAME>/<old build id>/train`). The recipe seeds the new run from it and then
ignores it, so once the new run has written a checkpoint of its own it resumes
from that instead.

## What the cluster owns

The recipe's `parameters.yaml` holds no path, registry reference, accelerator
model or cluster name; a unit test holds the parameter names and the site keys
disjoint, and a second scans every file here for a real cluster's names. The
templated environment supplies the SLURM side: the cluster, account and QOS, the
GPU constraint, the shared workdir, the container mounts, the image cache, the
Hugging Face cache and the login hosts. The site file supplies what the targets
name (`CPU_PARTITION`, the same value as the environment's parameter file, and
`EVAL_PARTITION`), the GPU models (`GPU_ACCELERATOR`, `EVAL_ACCELERATOR`), an
optional warm Hugging Face cache for the evals (`EVAL_HF_HOME`), the fabric, the
training image, the output root (`WORKDIR_ROOT`), the corpus and the tokenizer. The corpus and the tokenizer are URIs, `DATASET_URI` and
`TOKENIZER_URI` (`env:///<path>` on the shared filesystem), because they are
target inputs: `data-check` and `train` declare both, and every `export-N`
declares the tokenizer, so a build's lineage records what each checkpoint was
trained on and which tokenizer each export carries. The steps read the resolved
binding path, so any scheme the environment pulls works. The corpus's format
is `FILE_TYPE` (`hf_parquet` for raw text, `arrow` for pre-tokenized ids) and
`COL_NAME` (`tokens` for arrow), because the format belongs to the dataset.
The old keys `DATASET_PATH` and `TOKENIZER_NAME` fail the render.
The `COS_*` keys are for streaming the corpus from object storage instead; see
[Streaming from COS](#streaming-from-cos).

Each target lands on its own partition, named as `launcher_config.resources.zone`
as in the distill recipes; no target passes sbatch options:

| Target | Partition |
|---|---|
| `data-check`, `export-N`, `push-N`, `results-ckN`, `results-combined`, `push-evals` (and `cos-manifest`'s `manifest`) | `CPU_PARTITION` |
| `train` | the environment's default (GPU) partition |
| `eval-<entry>-ckN` of an unsplit entry, `eval-<entry>-ckN-generate` | `EVAL_PARTITION`, with one `EVAL_ACCELERATOR` |
| `eval-<entry>-ckN` of a `split` entry (the scoring half) | `CPU_PARTITION`, unless the entry's grader serves a judge model |

The environment scopes its GPU constraint to its GPU partition, so the CPU
targets need no override. `EVAL_PARTITION` may be preemptable: the build retries
a preempted eval, and each entry writes to its own directory.

Steps run in containers (Pyxis) and see only the environment's `CONTAINER_MOUNTS`
and `CLUSTER_WORKDIR`, so every path — `WORKDIR_ROOT`, `EVAL_HF_HOME`, the paths
of an `env://` `DATASET_URI` and `TOKENIZER_URI` — must sit under one of them.
`NCCL_ENV` holds only the fabric's facts (HCAs, interfaces); `NCCL_DEBUG`,
`NCCL_DEBUG_SUBSYS` and `NCCL_TIMEOUT` are recipe parameters.

### Streaming from COS

`COS_STREAM=true` makes `data-check` and `train` stream `hf_parquet` shards
from Cloud Object Storage (lm-engine patch 0005) rather than read them from the
shared filesystem. It needs:

- **A manifest as the corpus.** `DATASET_URI` then names a directory holding
  `meta/counts.csv`, `meta/manifest.json` and one empty folder per
  sub-dataset, not the data. Build it once per corpus with the
  [`cos-manifest`](cos-manifest/) recipe, from the same layers the COS run
  takes (the COS corpus layer holds `COS_BUCKET`, `COS_ROOT`, `COS_ENDPOINT`,
  `COS_REGION`, `DATASET_URI` and `SUB_DATASETS`):

  ```bash
  gb build start -f recipes/pretrain/cos-manifest/build.yaml \
    --param-file <site.yaml> --param-file <cos-corpus-layer.yaml>
  ```

  One CPU job runs the pretraining step's `manifest` phase with the same two
  space secrets the run uses. It lists `s3://COS_BUCKET/COS_ROOT/<sub-dataset>/data/`
  (`DATA_SUBDIR`) and reads one parquet footer per shard; no shard body is
  downloaded. It writes into the path of `DATASET_URI`, which must be
  `env:///<path>`, and registers that directory as its `manifest` output. A
  footer read that fails is retried with backoff; one that keeps failing, or a
  sub-dataset that lists no shard, stops the job and writes nothing. A
  directory that already holds a manifest is refused, so a rebuild goes to a
  fresh directory. `SUB_DATASETS` may not be empty: a manifest lists named
  sub-datasets only.
- **Probe first.** `--param LIMIT=50 --param MANIFEST_DIR=/shared/manifests/probe`
  lists only the first 50 shards per sub-dataset, into a directory of its own.
  Point a smoke run's `DATASET_URI` at it; `data-check` reports it as a probe.
  Then build the full manifest at `DATASET_URI` with `LIMIT` left at 0.
- **Where the manifest came from.** `meta/manifest.json` records the bucket,
  `COS_ROOT`, the data subdir, the tokens proxy, the limit and each
  sub-dataset's shard, byte and document counts; no endpoint and no
  credential. The step's
  [USAGE.md](../../steps/train/lm-engine/pretrain/skypilot/USAGE.md#the-manifest-phase)
  has the details, and
  [`src/cos_manifest.py`](../../steps/train/lm-engine/pretrain/skypilot/src/cos_manifest.py)
  still runs by hand for a mix whose datasets need their own roots.
- **The mix follows `counts.csv`.** With `WEIGHTS` empty, the loader weights
  each sub-dataset by the sum of its rows' `tokens` column. `cos_manifest.py`
  fills that column with document counts by default (`--tokens-proxy
  documents`), or with bytes (`--tokens-proxy size`, a better proxy across
  heterogeneous datasets), so the mix is proportional to that proxy, not to
  real token counts. A filesystem corpus without `counts.csv`, by contrast,
  mixes its sub-datasets evenly. Set `WEIGHTS` to choose the mix yourself.
- **Five site keys**: `COS_BUCKET` and `COS_ROOT` (shards are fetched from
  `s3://COS_BUCKET/COS_ROOT/<sub-dataset>/...`), `COS_ENDPOINT`, `COS_REGION`,
  and `COS_CACHE_DIR`. An empty bucket, root, endpoint or cache directory fails
  the render, as do a `FILE_TYPE` other than `hf_parquet` and a `COS_KEEP` that
  is not a positive integer.
- **Two space secrets**, holding the HMAC keys. The recipe names them, by
  `COS_ACCESS_KEY_SECRET` and `COS_SECRET_KEY_SECRET` (default
  `COS_ACCESS_KEY_ID` and `COS_SECRET_ACCESS_KEY`, the names the S3/COS asset
  store uses), and declares them on `data-check` and `train` only, as
  `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. No other target gets them.
- **A node-local `COS_CACHE_DIR`, mounted into the container.** Each node fetches
  its own shards, so it must be local disk, and the trainer writes it from inside
  the container, so it must sit under a `CONTAINER_MOUNTS` entry of the
  environment's parameter file: add a mount of the node-local disk there. Pyxis
  fails every container job whose host path is missing, so mount only a disk
  every node has. Each
  job caches under its own subdirectory and removes it on exit (see the step's
  [USAGE.md](../../steps/train/lm-engine/pretrain/skypilot/USAGE.md#cos-streaming)).

`data-check` then validates the manifest (one counts CSV with the columns the
loader reads, `tokens` included when `WEIGHTS` is empty, and a row for every
sub-dataset) and reads one parquet footer per sub-dataset from COS, so a wrong
key, endpoint, bucket or root fails on the CPU node in seconds. It also holds
the run to `meta/manifest.json`: a `COS_BUCKET` or `COS_ROOT` other than the
one the manifest was built from, a sub-dataset it does not list, or an unknown
format fails the check. Its log says what it verified
(`data-check: manifest s3://<bucket>/<root> (<N> shards)`, with
`probe: first <N> per dataset` for a probe) and names each object it read
(`data-check: cos ok s3://...`). A manifest built before `manifest.json`
existed only draws a warning (`bucket and root not verified`); rebuild it to
have them checked. It proves COS is reachable from that node, not from the GPU
nodes.

Each loader process keeps `COS_KEEP` shards, but it writes a new shard before
it evicts the oldest, so it briefly holds `COS_KEEP` + 1. One node's cache
therefore peaks near `GPUS_PER_NODE` x `NUM_WORKERS` x (`COS_KEEP` + 1) x the
shard size: 96 shards at the default knobs, about 18 GB for the corpus the step
was sized against. The step refuses to start with less than about 25 GB free
there.

A job that is killed outright (SIGKILL, or a preemption that ends in one) runs
no cleanup, so it leaves its cache subdirectory behind under `COS_CACHE_DIR`.
Nothing sweeps those yet; remove them by hand.

## Not yet verified on a cluster

Everything here is covered by unit tests — the renders, the shared blocks,
the lm-engine config against a golden fixture captured from the Ansible role
this recipe replaces, and the export step's parity check. On a SLURM cluster, the
single-node smoke (`smoke.yaml`) has run the data check, training, the exports
and the Hugging Face pushes, reading both a local Arrow corpus and a COS-streamed
one. With the evals added, it has run `lmeval-base-core` on both rungs, and
`pretrain-eval` has rescored those exports through `results-ckN`,
`results-combined` and `push-evals`. Not yet run there:

- **The other catalog entries** on a pretrain export. They are distill's
  targets, which have run, but only `lmeval-base-core` has scored a
  from-scratch model; `lmeval-mmlu` needs a model trained past 1024 tokens of
  context.
- The first multi-node run is the test of whether NCCL goes over InfiniBand
  or falls back to sockets: run with `NCCL_DEBUG=INFO` and check that it
  reports `NET/IB` rather than `NET/Socket`.
- The first import of the multi-GB lm-engine image into a cold Pyxis image
  cache can take a long time.
- `require_progress` cannot catch a run that dies before its first checkpoint;
  it has no baseline to compare against.
- A seeded resume symlink dangles if the source run's directory is reaped.
- **COS streaming** has run only against local stand-ins: the streaming path
  through patch 0005 on real GPUs, the per-node cache of a multi-node job, and
  whether the GPU nodes (not just the CPU node `data-check` runs on) reach the
  COS endpoint are all untested.
