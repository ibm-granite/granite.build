# Eval recipes

One recipe per benchmark: a `build.yaml` + `parameters.yaml` pair at
`recipes/evals/<family>/<benchmark>/skypilot/` that serves a checkpoint with vLLM and
scores it on one benchmark, writing its results under `OUTPUT_ROOT`. The recipes come
in 12 families — `bfcl`, `bird`, `ifbench`, `judged`, `lmeval`, `mcpmark`,
`nemoskills`, `officeqa`, `olmes`, `swebench`, `tau`, `tbench` — one family per
granite-evals image, because the upstream harnesses' dependencies conflict
([`steps/eval/README.md`](../../steps/eval/README.md)).

Every recipe runs the family's eval step, `space://steps/eval/<family>`, on the
templated `skypilot-slurm` environment. Most are two targets over one output dir: a
GPU target that generates, and a CPU score target that grades that output (no vLLM),
so the GPU is held only while the model runs. The `lmeval`, `mcpmark` and `tbench` recipes
are a single GPU target (`--phase all`): scoring runs inline with generation. The
`nemoskills/flores200` and `nemoskills/wmt24pp` recipes are two GPU targets — their
scorer (XCOMET-XXL) needs one — so they have no CPU score target either. Each
`parameters.yaml` pins the family's images
(`IMAGE`, and `IMAGE_CPU` where scoring splits from generation); they are public on
`quay.io/granitebuild`, so nothing needs building to run them.

Benchmark data is either baked into the family image, or pinned and fetched into the
HF cache at run start — warm it once with `make -C steps/eval prefetch HF_HOME=<cache>`
and point the recipe's `HF_HOME` there to avoid a fetch per run. Two recipes run
offline from a warm cache instead (`lmeval/gpqa-diamond`,
`officeqa/officeqa-pro-warmcache`); their `parameters.yaml` headers say how to warm it.

## Setup

**1. The environment.** The recipes run on the templated `skypilot-slurm` environment,
rendered once into your GB home from your own parameter file. See
[Distillation recipes, Setup](../distill/README.md#setup) for the walkthrough and
[Environment templates](../../configurations/templates/environments/README.md) for the
rendering rules; in short:

```bash
mkdir -p ~/env-params        # anywhere outside this repo
cp configurations/templates/environments/skypilot-slurm/example-parameters.yaml \
  ~/env-params/skypilot-slurm.yaml
# fill in your cluster's values, then, from the repo root:
make templated-envs ENV_PARAMS_DIR=~/env-params
```

The parameter file names your cluster's hosts, partitions and the space secret holding
the SSH key, so keep it out of this repo.

**2. gbserver.** Standalone, on a local space that reaches the rendered environment
and defines `SKYPILOT_SLURM_ENVIRONMENT_URI` — the in-repo
[`configurations/spaces/local`](../../configurations/spaces/local/space.yaml) does both
(it resolves the variable to `space://home/environments/skypilot-slurm`):

```bash
gbserver standalone
```

**3. Secrets.** The recipes declare the space secrets they read by name; the values
never enter the repo. Which ones you need depends on the recipes you run:

| Secret | Read by |
|---|---|
| `HF_TOKEN` | `nemoskills`: `browsecomp-plus`, `flores200`, `gpqa`, `hle`, `hle-tools`, `wmt24pp` (gated Hub data, and for `flores200` / `wmt24pp` the gated XCOMET-XXL judge they score with); `officeqa`: `officeqa-full`, `officeqa-pro` (the dataset's click-through gate) |
| `EVAL_JUDGE_API_KEY` | `judged` (every recipe but `salad-bench`, which serves its MD-Judge judge in the job); `nemoskills`: `aa-lcr`, `arena-hard-v2`, `browsecomp`, `browsecomp-plus`, `hle`, `hle-tools`, `imo-answerbench`, `omniscience`, `omniscience-hallucination`; `tau`: `tau3-airline-retail`, `tau3-banking-knowledge`, `tau3-bench`, `tau3-retail` — the paid LLM judge, reached at the recipe's `JUDGE_BASE_URL` (no default; set it for your site) |
| `EVAL_USER_API_KEY` | `tau` (all six recipes) — the LLM user simulator, at `USER_BASE_URL` (defaults to the judge gateway) |
| `ARTIFICIAL_ANALYSIS_API_KEY` | `nemoskills`: `critpt`, `critpt-tools` — CritPt's scoring API |

A few recipes also need a web-search MCP endpoint (`SEARCH_MCP_URL`, no default):
`bfcl-v4` and `bfcl-agentic`, `judged/mcpatlas`, and `nemoskills/browsecomp`,
`browsecomp-plus`, `hle-tools`.

## Where the site values come from

This group has no site file: everything site-specific comes from the environment the
space picks, so one recipe runs on any site's rendered environment.

| Value | Comes from | Override for one build |
|---|---|---|
| The environment | the space's `SKYPILOT_SLURM_ENVIRONMENT_URI` variable (recipe key `ENVIRONMENT_URI`) | `--param ENVIRONMENT_URI=<uri>` |
| The GPU targets' partition | the environment's `GPU_PARTITION` (recipe key `GPU_PARTITION`) | `--param GPU_PARTITION=<partition>` |
| The CPU score targets' partition | the environment's `CPU_PARTITION` (recipe key `CPU_PARTITION`) | `--param CPU_PARTITION=<partition>` |
| The GPU model | the environment's `GPU_TYPE` (the accelerators line; the count is `TENSOR_PARALLEL_SIZE`) | — |

The variables are read as `{{ environment.variables.NAME }}`; see
[Environment variables](../../docs/environments/README.md#environment-variables).
`<root>`, `<partition>` and the other placeholders follow
[Recipes, Placeholders](../README.md#placeholders).

## Per-run parameters

- **`OUTPUT_ROOT`** — required, no default, in every recipe: runs land
  in `$OUTPUT_ROOT/$RUN_NAME/<benchmark>`. Pass `--param OUTPUT_ROOT=<root>`,
  somewhere the dispatching user can write (a `<shared-fs>` path the containers see).
- **`SCORE_REMOTE_HOST`** — required by `judged/multi-challenge`'s
  `build-local.yaml`, its local-scoring variant: that build generates on SkyPilot/SLURM
  as usual, then copies the output dir to the gbserver host with scp and scores it
  there in the CPU image, for a judge gateway the cluster cannot reach.
  `SCORE_REMOTE_HOST` is the `Host` alias in `SCORE_SSH_CONFIG` (the rendered SLURM
  environment's own cluster name); the fetch target stops before scp when it is empty.
  `score-local.yaml`, which re-scores an existing output there (e.g. to compare
  judges), instead requires **`GENERATION_PATH`**, the absolute path of a
  `generation.json` with its `items/` beside it.

## Running

```bash
gb build start -f recipes/evals/lmeval/gsm8k/skypilot/build.yaml --space <space> \
  --param OUTPUT_ROOT=<root> --param LIMIT=5
```

Recipes that read a secret or a judge or user gateway (see Setup, step 3) also need
that secret in the space, and `JUDGE_BASE_URL` / `USER_BASE_URL` passed with
`--param` — the gateways are OpenAI-compatible with no default, so set them for your
site, and `USER_BASE_URL` defaults to the judge gateway.

Every recipe takes `--param LIMIT=N` for a quick functional check — score only the
first N examples (3–10 is enough to prove the plumbing, the recipes' comments say) —
and `--param KEY=VALUE` overrides anything else in `parameters.yaml`.

Leave `RUN_NAME` empty and it derives from the model's basename; then re-running the
same model re-resolves the same artifact URIs, and a reused SUCCESS target's
downstream (the score target) never dispatches. Make it unique per run to force a
fresh one. A run's directory is named after everything that can change its results
(the benchmark selection, protocol options, the data pin), so two runs that differ
never share one; see "Run dirs" in
[The generic bridges](../../steps/eval/README.md#the-generic-bridges).

## The recipes

| Family | Step | Recipes | Notes |
|---|---|---|---|
| `bfcl` | `space://steps/eval/bfcl` | `bfcl-agentic`, `bfcl-live`, `bfcl-multiturn`, `bfcl-v3`, `bfcl-v4` | BFCL function-calling; `bfcl-agentic` scores the v4 web-search+memory categories and, with `bfcl-v4`, takes a web-search MCP endpoint (`SEARCH_MCP_URL`); `bfcl-live` scores the live categories |
| `bird` | `space://steps/eval/bird` | `birdbench` | text-to-SQL: the predicted and gold queries both execute on the question's SQLite database |
| `ifbench` | `space://steps/eval/ifbench` | `ifbench` | instruction-following, NeMo-Skills' own ifbench verifiers (loose and strict) |
| `judged` | `space://steps/eval/judged` | `fortress-adversity`, `fortress-benign`, `gdpval`, `mcpatlas`, `multi-challenge`, `profbench`, `salad-bench`, `strongreject` | every recipe but `salad-bench` scores with a paid LLM judge, on the CPU image; `salad-bench` scores on a GPU, serving the open MD-Judge model itself (no API key); `multi-challenge` also has the `build-local.yaml` / `score-local.yaml` local-scoring variants (see Per-run parameters), and `mcpatlas` takes `SEARCH_MCP_URL` |
| `lmeval` | `space://steps/eval/lmeval` | `gpqa-diamond`, `gsm8k`, `hellaswag`, `include-44`, `mmlu-prox-lite` | one GPU target (`--phase all`); `gsm8k`, `hellaswag` and `gpqa-diamond` run the lm-eval bridge, and `gpqa-diamond` runs offline from a warm HF cache (the dataset is Hub-gated) |
| `mcpmark` | `space://steps/eval/mcpmark` | `mcpmark-filesystem`, `mcpmark-filesystem-easy`, `mcpmark-playwright`, `mcpmark-postgres`, `mcpmark-postgres-easy` | one GPU target; the MCP services run in the job container. The `-easy` recipes run the `mcpmark` bridge on the easy task suites, and `mcpmark-playwright` drives the live public web, so expect run-to-run variance |
| `nemoskills` | `space://steps/eval/nemoskills` | `aa-lcr`, `aime24`, `aime25`, `aime26`, `arena-hard-v2`, `browsecomp`, `browsecomp-plus`, `critpt`, `critpt-tools`, `flores200`, `gpqa`, `hle`, `hle-tools`, `hmmt-feb25`, `human-eval`, `human-eval-tools`, `imo-answerbench`, `livecodebench-v6`, `math-500`, `mbpp`, `mbpp-tools`, `mmlu-pro`, `ns-math-500`, `omniscience`, `omniscience-hallucination`, `ruler-64k`, `ruler-128k`, `ruler-256k`, `ruler-512k`, `ruler-1m`, `scicode`, `wmt24pp` | the largest family. Nine recipes judge with `EVAL_JUDGE_API_KEY` (`aa-lcr`, `arena-hard-v2`, `browsecomp`, `browsecomp-plus`, `hle`, `hle-tools`, `imo-answerbench`, `omniscience`, `omniscience-hallucination`), six read gated Hub data with `HF_TOKEN`, `critpt` / `critpt-tools` score via CritPt's API, three add web search (`SEARCH_MCP_URL`), the `ruler-*` recipes sweep five context lengths, and `ns-math-500` is the generic `nemoskills` bridge; several run in enroot sandboxes (`SANDBOX_CACHE`) |
| `olmes` | `space://steps/eval/olmes` | `cruxeval`, `deepmind-math`, `gsm-symbolic`, `minerva-math`, `multipl-e-cpp`, `multipl-e-java`, `multipl-e-js`, `multipl-e-rs`, `multipl-e-sh` | upstream OLMES's task configs through the generic `olmes` bridge, one GPU target (`--phase all`: OLMES grades inside the run); MultiPL-E and cruxeval execute the model's code in the job. The HF datasets are pinned and read from a warm cache (`HF_OFFLINE` on) |
| `officeqa` | `space://steps/eval/officeqa` | `officeqa-full`, `officeqa-pro`, `officeqa-pro-warmcache` | the dataset is behind the Hub's click-through gate (`HF_TOKEN`); `officeqa-pro-warmcache` instead runs offline from a warm HF cache, no token in the job |
| `swebench` | `space://steps/eval/swebench` | `swebench-multilingual`, `swebench-multilingual-druid`, `swebench-pro`, `swebench-verified` | agentic coding; every benchmark runs each instance in its own sandbox (`SANDBOX_CACHE`, a shared squashfs cache), and `swebench-multilingual-druid` is the generic `swebench` bridge |
| `tau` | `space://steps/eval/tau` | `tau3-airline`, `tau3-airline-retail`, `tau3-banking-knowledge`, `tau3-bench`, `tau3-retail`, `tau3-telecom` | the served model is the tool-calling agent against an LLM user simulator on a paid API (`EVAL_USER_API_KEY`); four also LLM-judge their assertions (`EVAL_JUDGE_API_KEY`); `tau3-airline-retail` is the generic `tau3` bridge |
| `tbench` | `space://steps/eval/tbench` | `terminal-bench-2.0`, `terminal-bench-2.1` | the Terminus agent drives the model per task, in an enroot sandbox started from the task's prebuilt image (`SANDBOX_CACHE`) |

Each family's `USAGE.md` (`steps/eval/<family>/skypilot/USAGE.md`) documents its
benchmarks, config fields and options; `granite-evals list` inside a job prints the
authoritative set and sizes.
