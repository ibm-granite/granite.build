# lm-engine pretraining

Pretrain a model from scratch with [lm-engine](https://github.com/open-lm-engine/lm-engine),
export its checkpoints to Hugging Face format while the run continues, and score
them. The defaults are the granite-4 350M muP model at about 500B tokens; a
smoke layer runs the same graph in GPU-minutes, and a 165M example shows the
other parametrization.

| Path | What it is |
|---|---|
| [`pretrain/build.yaml`](pretrain/build.yaml) | The recipe: corpus check, training, the checkpoint ladder, the exports, the evals, the roll-up and the optional Hugging Face pushes. |
| [`pretrain/parameters.yaml`](pretrain/parameters.yaml) | The experiment's knobs — 113 of them, in 19 groups. Every model knob is an upper-cased knob of the training step's `render_config.DEFAULT_KNOBS`. |
| [`pretrain/smoke.yaml`](pretrain/smoke.yaml) | A layer that shortens a run to 4 optimizer steps on one 2-GPU node. |
| [`pretrain/models/165m-sp-768x17.yaml`](pretrain/models/165m-sp-768x17.yaml) | A layer: a 165M standard-parametrization model (768 x 17), instead of the 350M muP default. |
| [`pretrain-eval/`](pretrain-eval/) | The eval half alone, pointed at exports a previous run wrote. |
| [`cos-manifest/`](cos-manifest/) | One CPU job that builds the manifest a COS-streaming run reads as its corpus (see [Streaming from COS](#streaming-from-cos)). |
| [`site.example.yaml`](site.example.yaml) | The recipes' own site keys (partitions, images, roots, the corpus, the tokenizer), all with fake values. The cluster itself is the space's templated `skypilot-slurm` environment. |
| [`report.py`](report.py) | The roll-up: one results table per rung. The `eval-combined` target ships this file inline. |

The steps the recipe runs live in [`steps/train/lm-engine/`](../../steps/train/lm-engine/)
(the image, the pretraining step and the export step) and
[`steps/eval/lmeval/`](../../steps/eval/lmeval/) (the benchmarks).

## The graph

```
data-check ──▶ train ──▶ export-N ──▶ eval-<entry>-ckN ──▶ eval-combined ──▶ push-evals
   (CPU)    (multi-node    (CPU)           (1 GPU)             (CPU)            (CPU)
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
| `eval-<entry>-ckN` | N is in `EVAL_RUNGS`, and `<entry>` is in `SCREEN_EVALS` — or N is in `FULL_EVAL_RUNGS`, which runs the whole `EVAL_CATALOG` |
| `eval-combined` | any `eval-` target exists |
| `push-N` | `export-N` exists and `HF_PUSH_ORG` is set |
| `push-evals` | `eval-combined` exists and `HF_PUSH_ORG` is set |

The two rung lists are a **union**, not a subset: an eval rung implies an export
rung, because an eval scores a Hugging Face directory. Naming a rung in both
lists still produces one checkpoint and one export. Every rung must sit on the
save grid (`SAVE_INTERVAL`) and inside the run; a rung that does not fails the
render rather than becoming a target that never dispatches.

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
   Add `HF_ENTERPRISE_ORGS=<org>` to push to an Enterprise org (see
   [Publishing to Hugging Face](#publishing-to-hugging-face)). Start gbserver on
   that space: `gbserver standalone --space-dir ~/.granite.build/local-space`. Its
   `space.yaml` lists the overlay first, then the checkout that rendered it, so the
   overlay's hf store wins; plain `gbserver standalone` uses
   `configurations/spaces/local`, which lists the overlay last, so an Enterprise
   org marked there does not apply. The script writes `space.yaml` only when there
   is none, and warns when an existing one names another checkout or lacks
   `SKYPILOT_SLURM_ENVIRONMENT_URI`: move it aside and render again.
2. Fill in the recipes' own site values. Copy
   [`site.example.yaml`](site.example.yaml) to a private place and fill in your
   own values: the partitions and the cache the targets name (the same values as
   in your parameter file), the GPU models, `NCCL_ENV`, the images, the roots,
   the corpus with its format, and the tokenizer. You may split it into layers
   (for example the cluster's facts, then a corpus layer), passed in order; the
   layers must not share a key. Keep them out of this repository.
3. Build the two images and push them to a registry the cluster can pull from.
   The training image: `make -C steps/train/lm-engine image check-image
   publish-image REGISTRY=...`. The lmeval image: `make -C steps/eval
   image-lmeval publish-image-lmeval REGISTRY=...`. Pin both in the site file
   by tag or digest, never `latest`.

## Running it

The site file (or its layers, in order) always comes first among the `--param-file`s.
Give every run its own
`RUN_NAME`, with a timestamp: `RUN_DIR` is `WORKDIR_ROOT/EXP/RUN_NAME`, and two
builds may not register one artifact URI — the second target reports SUCCESS
with an empty output list, and everything downstream of it waits forever.

**Smoke: the whole graph in GPU-minutes.** Run this first on a new cluster.

```bash
gb build start -f recipes/pretrain/pretrain/build.yaml \
  --param-file <site.yaml> \
  --param-file recipes/pretrain/pretrain/smoke.yaml \
  --param RUN_NAME=smoke-$(date +%Y%m%d-%H%M)
```

**A full run with a ladder.** Rungs every 10,000 steps, the screening evals on
each, the whole catalog on the last:

```bash
gb build start -f recipes/pretrain/pretrain/build.yaml \
  --param-file <site.yaml> \
  --param RUN_NAME=run-$(date +%Y%m%d-%H%M) \
  --param EXPORT_RUNGS=10000,20000,40000,80000,120000 \
  --param EVAL_RUNGS=20000,40000,80000,120000 \
  --param FULL_EVAL_RUNGS=120000
```

**Score exports that already exist.** No training, no export; one CPU job per
rung adopts the existing directory, then the same evals and the same roll-up
run. Use a new `RUN_NAME`: the results of a re-score are new artifacts.

```bash
gb build start -f recipes/pretrain/pretrain-eval/build.yaml \
  --param-file <site.yaml> \
  --param EXP=<the run's EXP> \
  --param EXPORT_DIR=<WORKDIR_ROOT>/<EXP>/<run>/export \
  --param RUNGS=20000,40000 \
  --param RUN_NAME=rescore-$(date +%Y%m%d-%H%M)
```

**A different architecture.** Layer a model file, and put `smoke.yaml` last if
you want both:

```bash
gb build start -f recipes/pretrain/pretrain/build.yaml \
  --param-file <site.yaml> \
  --param-file recipes/pretrain/pretrain/models/165m-sp-768x17.yaml \
  --param-file recipes/pretrain/pretrain/smoke.yaml \
  --param RUN_NAME=sp165m-$(date +%Y%m%d-%H%M)
```

A list or a mapping — `EVAL_CATALOG`, `KERNELS`, `NCCL_ENV` —
can only arrive in a `--param-file`. `--param KEY=VALUE` hands every value
through as a string, so a list passed that way renders as the text of a list.

## Publishing to Hugging Face

Pushing is off by default. To turn it on, set `HF_PUSH_ORG` in the site
file to the Hub org (or user) to publish to, and give the space an `HF_TOKEN`
secret that can write there. With it set, each run publishes to private repos:

- **One model repo per run**, `<HF_PUSH_ORG>/<repo>`, with each exported rung
  under `ckpt_<N>/` on `main`. `<repo>` is `HF_PUSH_REPO`, or `<EXP>-<RUN_NAME>`
  when that is empty.
- **One dataset repo for the eval roll-up**, `<HF_PUSH_ORG>/<repo>-evals`,
  holding `summary.csv`, `per_task.csv` and `summary.md`. `pretrain-eval` pushes
  this one too, under its own `RUN_NAME` unless `HF_PUSH_REPO` names the
  training run's repo.

In a Hugging Face Enterprise org, your account may be able to write only inside
a resource group, so the repos have to be created in it. Two settings do that:

- `HF_RESOURCE_GROUP_ID` in the site file: the group's id, not its name (the
  Hub has no lookup by name for a non-admin token). Every push output then
  carries it as `store_push.config.hf.resource_group_id`.
- The org in the space's hf store `enterprise_organizations`, or gbserver
  refuses the pin. To mark it in your space alone, without naming it in the
  public `store.yaml`, render the environments with
  `make templated-envs ENV_PARAMS_DIR=<dir> HF_ENTERPRISE_ORGS=<org>` (several orgs
  space-separated). That writes an extended copy of the store to the home space's
  overlay, and it stays there until removed by hand. Run gbserver with
  `--space-dir ~/.granite.build/local-space` (see [Setup](#setup)): the default
  space lists the overlay after the checkout's assets, so the public store wins there.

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
old run's `train` directory. The recipe seeds the new run from it and then
ignores it, so once the new run has written a checkpoint of its own it resumes
from that instead.

## Reading the results

Each eval target writes one `results.json` under
`EVAL_ROOT/EXP/RUN_NAME/ckpt_<N>/<entry>/`. `eval-combined` joins them into
`report/`:

- `summary.csv` — one row per rung, one column per entry, the cell being that
  run's headline value.
- `per_task.csv` — long form: rung, entry, task, metric, value, n.
- `summary.md` — the same headline table, the metric each entry is measured in,
  and a Notes section listing every gap.

Nothing in the roll-up fails on missing data: a missing or unreadable
`results.json` is an empty cell and a note. That matters because a failed eval
target leaves the rest of the ladder worth reading. To run the roll-up by hand
over a tree of results, use [`report.py`](report.py) directly:

```bash
python report.py <EVAL_ROOT>/<EXP>/<RUN_NAME>
```

## What the cluster owns

The recipe's `parameters.yaml` holds no path, registry reference, accelerator
model or cluster name; a unit test holds the parameter names and the site keys
disjoint, and a second scans every file here for a real cluster's names. The
templated environment supplies the SLURM side: the cluster, account and QOS, the
GPU constraint, the shared workdir, the container mounts, the image cache, the
Hugging Face cache and the login hosts. The site file supplies what the targets
name (`CPU_PARTITION`, `EVAL_PARTITION`, `HF_CACHE_PATH`, the same values as the
environment's parameter file), the GPU models, the fabric, both images, the two
roots (`WORKDIR_ROOT`, `EVAL_ROOT`), the corpus and the tokenizer. The corpus and the tokenizer are URIs, `DATASET_URI` and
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

Each target lands on its own partition:

| Target | Partition | Environment-wide GPU constraint |
|---|---|---|
| `data-check`, `export-N`, `eval-combined`, `push-N`, `push-evals` (and `pretrain-eval`'s adopt targets, roll-up and push, and `cos-manifest`'s `manifest`) | `CPU_PARTITION` | no |
| `train` | the environment's default (GPU) partition | yes |
| `eval-<entry>-ckN` | `EVAL_PARTITION` | yes |

`EVAL_PARTITION` may be preemptable: the build retries a preempted eval, and
each entry writes to its own `output_dir`. The evals keep the environment-wide
GPU constraint (`GPU_CONSTRAINT` in its parameter file), so `EVAL_PARTITION` must
have nodes with that feature, and `EVAL_ACCELERATORS` must be the GPU model the
constraint pins. To give the eval lane its own QOS, set `EVAL_PARTITION` and
`EVAL_QOS` in the parameter file too.

Steps run in containers (Pyxis) and see only the environment's `CONTAINER_MOUNTS`
and `CLUSTER_WORKDIR`, so every path — `WORKDIR_ROOT`, `EVAL_ROOT`, `HF_CACHE_PATH`,
the paths of an `env://` `DATASET_URI` and `TOKENIZER_URI` — must sit under
one of them. `NCCL_ENV` holds only the fabric's facts (HCAs, interfaces);
`NCCL_DEBUG`, `NCCL_DEBUG_SUBSYS` and `NCCL_TIMEOUT` are recipe parameters.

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

Everything here is covered by unit tests — the renders, the two shared blocks,
the lm-engine config against a golden fixture captured from the Ansible role
this recipe replaces, and the export step's parity check. None of it has run on
a cluster yet. Specifically:

- **The eval targets cannot run against any published image.** They need an
  lmeval image carrying the generic `lm-eval` bridge
  ([`steps/eval/lmeval/src/generic.py`](../../steps/eval/lmeval/src/generic.py)),
  which this tree has but no published tag does. Build and push the lmeval
  family image yourself, or run with `EVAL_RUNGS` empty, as `smoke.yaml` does.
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
