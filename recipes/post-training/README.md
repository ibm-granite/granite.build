# Post-training recipes

Recipes that fine-tune a model and score it with one shared eval catalog, on
SkyPilot over SLURM.

| Recipe | What it does |
|---|---|
| [`sft/`](sft/build.yaml) | Supervised fine-tuning with open-instruct (`space://steps/train/openinstruct-sft`), then, optionally, the eval catalog on the final model or on every rung you name. |
| [`sft-eval/`](sft-eval/build.yaml) | The eval half on its own: scores a Hub model, a model directory, or the rungs of an earlier `sft` run. |

Every eval runs on a public framework step (`space://steps/eval/<family>`) and a
public image.

## Layers

A build is the recipe's `parameters.yaml` plus up to four `--param-file` layers,
then any `--param`, applied in this order:

| Layer | Holds | File |
|---|---|---|
| site | what belongs to your cluster: data locations, the eval partition, caches | your own copy of [`site.example.yaml`](site.example.yaml), kept outside the repo |
| model | what belongs to the model: the base checkpoint, sharding, context length | [`models/granite4-350m.yaml`](models/granite4-350m.yaml) |
| catalog | the evals, their sets and their image pins | [`eval-catalog.yaml`](eval-catalog.yaml) |
| smoke | a minutes-long run of the whole `sft` graph | [`smoke.yaml`](smoke.yaml) |

A key belongs to exactly one place, and unit tests check this. The cluster itself
(hosts, partitions, QOS, GPU model) is the templated `skypilot-slurm` environment,
which the recipes reach through the space variable `SKYPILOT_SLURM_ENVIRONMENT_URI`.
See [configurations/templates/environments/README.md](../../configurations/templates/environments/README.md).

`OUTPUT_ROOT` is in none of the files. Set it on the command line for each run:
an absolute directory on the shared filesystem, new each time. The render refuses
a build without it. Everything the run writes goes under it:

```
OUTPUT_ROOT/
  model/                      the final model (sft)
  rungs/<unit>_<N>/           a servable model per rung (sft, with EVAL_RUNGS)
  models/<name>               symlinks to adopted models (sft-eval)
  [<unit>_<N>/]<family>/...   each eval's output, per rung when there are rungs
  results/                    summary.csv, summary.md, manifest.txt
```

A second build with the same root would register the same artifact URIs. The
second build's targets would then report SUCCESS while their consumers never
dispatch. That is why the root must be new per run.

## Running

Smoke-test `sft` first. It trains 4 steps on 64 samples, saves a rung at steps 2
and 4, and scores both rungs on the smoke set at 2 examples per task:

```shell
gb build start -f recipes/post-training/sft/build.yaml \
  --param-file <site.yaml> \
  --param-file recipes/post-training/models/granite4-350m.yaml \
  --param-file recipes/post-training/eval-catalog.yaml \
  --param-file recipes/post-training/smoke.yaml \
  --param OUTPUT_ROOT=/shared/runs/sft-smoke-$(date +%Y%m%d-%H%M)
```

A real run, scoring the full catalog at the end of each of three epochs:

```shell
gb build start -f recipes/post-training/sft/build.yaml \
  --param-file <site.yaml> \
  --param-file recipes/post-training/models/granite4-350m.yaml \
  --param-file recipes/post-training/eval-catalog.yaml \
  --param OUTPUT_ROOT=/shared/runs/sft-$(date +%Y%m%d-%H%M) \
  --param NUM_EPOCHS=3 --param EVAL_RUNGS=epoch:1,2,3 --param EVAL_SET=full-eval
```

Score models that already exist with `sft-eval`:

```shell
# A Hub model (empty MODEL means the model layer's BASE_MODEL):
gb build start -f recipes/post-training/sft-eval/build.yaml \
  --param-file <site.yaml> \
  --param-file recipes/post-training/models/granite4-350m.yaml \
  --param-file recipes/post-training/eval-catalog.yaml \
  --param OUTPUT_ROOT=/shared/runs/eval-$(date +%Y%m%d-%H%M) \
  --param MODEL=ibm-granite/granite-4.0-h-350m --param EVAL_SET=full-eval

# The rungs of an earlier sft run, side by side:
  ... --param RUNGS_DIR=/shared/runs/sft-20260101-1200/rungs --param EVAL_RUNGS=epoch:1,2,3
```

`MODEL` may also be an absolute model directory, such as an earlier run's
`OUTPUT_ROOT/model`. A directory, or a rung, is adopted by a cheap CPU target. It
checks for a `config.json` and `.safetensors` weights, then links the model under
this run's root, so each build registers its own URIs.

## Rungs: where to stop training

`EVAL_RUNGS` (`epoch:1,2,3` or `step:500,1000`) makes the SFT step save a
servable Hugging Face model at each rung, into `OUTPUT_ROOT/rungs/<unit>_<N>`, and
register it mid-run. Each rung's evals bind that rung's model alone, so the evals
of epoch 1 run while epoch 2 trains.

With `EVAL_RUNGS` set, the rungs are evaluated instead of the final model. To score
the final model as well, name the last epoch (or step) as a rung. The render
refuses a rung that training never reaches: an epoch past `NUM_EPOCHS`, or a step
past `MAX_TRAIN_STEPS`.

`results/summary.md` has one row per eval and one column per rung. That table is
the evidence for where to stop.

## Choosing the evals

`EVAL_SET` is a comma list of set names and entry names from the catalog. The
union runs, in catalog order. An unknown name fails the render. In `sft`, an empty
`EVAL_SET` trains only.

| Set | Entries |
|---|---|
| `full-eval` | all 27 benchmarks |
| `code-eval`, `general-eval`, `math-eval`, `safety-eval`, `multilingual-eval`, `bfcl` | the catalog by category |
| `smoke` | one cheap entry per family the smoke run must prove: `lmeval-gsm8k`, `olmes-gsm-symbolic`, `nemoskills-human-eval`, `bfcl-v3`, and `judged-salad-refusal` (the judge's self-check, which must score 1.0) |

`LIMIT=N` scores only the first N examples of each task. An entry whose limit
counts per subtask (`olmes-deepmind-math`, 56 subtasks) caps it with `limit_cap`.

Each entry in [`eval-catalog.yaml`](eval-catalog.yaml) names its `family` (the
step), its `benchmark` and `options`, and optional knobs. The knobs and their
meanings are documented at the top of the file.

- A `split` entry is two targets on one output directory. `<entry>-generate`
  holds a GPU only while the model generates. `<entry>` then grades the
  generation, on a CPU node, or on a GPU when `score_gpu` says the grader serves a
  judge model.
- `nemoskills-gpqa` reads a gated dataset. Its two targets read the space secret
  `HF_TOKEN` as an environment variable. The token's account must have accepted
  the dataset's terms.
- `unitxt-attaq` is in `full-eval` and out of `smoke`. It is known not to run yet
  (see its `todo`).

The render checks every catalog entry, not only the picked ones: names, families,
image pins, switches and secrets. A broken entry fails the build before submission.

### Images

`EVAL_IMAGES` in the catalog is the only place an eval image is named, one pin per
family. Moving a family to a new image is a one-line change, and a unit test fails
if a pin is spelled anywhere else.

## Green means results

An eval target can report SUCCESS with nothing on disk. Every build that runs evals
therefore ends in `eval-results`, a CPU target that binds every eval's result and
runs [`results.py`](results.py) over them. A result counts only when:

- it lies under that eval's own directory;
- it is a `results.json` that names the eval's benchmark, with `n > 0` and a
  numeric `value` (for unitxt: an output directory holding a non-empty `.json`).

It writes `OUTPUT_ROOT/results/summary.csv` and `summary.md`, and fails the build if
any result does not count. A run is green when `eval-results` is.

## Retries and placement

`MAX_RETRIES` (default 5) with target reuse re-runs only the failed targets. A
preempted eval re-runs its own benchmark. A failed `train` starts from scratch,
because the step never resumes.

GPU eval jobs run on the site's `EVAL_PARTITION` when it is set, and otherwise on
the environment's `GPU_PARTITION`. CPU score halves and the results check run on
its `CPU_PARTITION`. Training runs on the environment's default partition, with
`SFT_GPUS` GPUs of its `GPU_TYPE`.

## Shared text

`gb build start` uploads `build.yaml` alone
([ibm-granite/granite.build#628](https://github.com/ibm-granite/granite.build/issues/628)),
so the two recipes cannot include a shared file. Instead:

- `sft` and `sft-eval` carry the same catalog checks and eval targets, between
  `# ─── catalog …` and `# ─── evals …` markers.
- `eval-results` carries `results.py` inline.

[`test_post_training_eval_block.py`](../../test/unit/recipes/test_post_training_eval_block.py)
holds every copy equal. Change one, then copy it to the other.
