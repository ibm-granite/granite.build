# olmes (SkyPilot)

Scores a checkpoint on upstream [OLMES](https://github.com/allenai/olmes) tasks
and task suites (Apache-2.0, baked into the image at a pinned commit), through
the granite-evals **olmes** family's one generic benchmark, `olmes`. The model
is served by vLLM in the job; OLMES's own `run_eval` drives it over the
OpenAI API (through litellm) and grades inside the run. `options` names the
task:

```yaml
steps:
  - step_uri: space://steps/eval/olmes
    config:
      benchmark: olmes
      options: "task=gsm_symbolic::olmo3"
```

The code is the vendored granite-evals runtime (`steps/eval/src`) plus this
family's bridge (`steps/eval/olmes/src/olmes.py`), baked into this family's
image by `Dockerfile.gpu` one directory up (built by `steps/eval/Makefile`),
which also carries the patched OLMES tree in its own hash-locked venv
(`olmes/extras.sh`) and the toolchains MultiPL-E's programs run with. Nothing
is built from this step at run time.

## Data and its licenses

- OLMES and its task definitions are the pinned `allenai/olmes` commit
  (`5a51f502…`, Apache-2.0), verified at image build time by the codeload
  tarball's sha256 and a digest of the extracted tree. deepmind_math's data
  (100 problems per subtask) ships inside that tree.
- HF datasets are read from the HF cache at the revisions the module pins
  (`make -C steps/eval prefetch`): `nuprl/MultiPL-E` (MIT) and
  `apple/GSM-Symbolic` (**CC-BY-NC-ND-4.0**: read at run time, never
  redistributed). A task on any other HF dataset is read at the Hub's head and
  listed under `details.unpinned_datasets`.
- MultiPL-E's programs (model code) run in the job container, as the job
  user, each in a throwaway directory with a timeout and CPU/file-size limits
  (granite.build's executor, `olmes/harness/multiple_exec.py`) — the same trust
  level OLMES's own HumanEval/MBPP grading has.

## Tasks the catalog uses

| `options` | Route | Headline |
|---|---|---|
| `task=deepmind_math:0shot_cot::tulu3` | chat | the suite's macro mean of 56 subtasks' exact match |
| `task=gsm_symbolic::olmo3` | completions | exact match, 8-shot |
| `task=multipl_e_humaneval:<lang>::olmo3` (`sh`, `cpp`, `java`, `js`, `rs`) | completions | pass@1 over 20 samples |

Any other OLMES task, suite or JSON spec works the same way; `granite-evals
list` names the benchmark, OLMES's own registry the tasks.

## Config

| Field | Purpose |
|---|---|
| `benchmark` | Required: `olmes` (the family's one id). |
| `image` | Required. The granite-evals `olmes` image, pinned by tag (`GRANITE_EVALS_IMAGE_OLMES`). |
| `model_path` | Required. Local HF checkpoint dir, usually `{{ bindings.model.binding.path }}`. |
| `served_model_name` | Name vLLM serves under. Empty = basename of `model_path`. |
| `output_dir` | Full output dir, relative to `$GB_BUILD_WORKDIR`. Empty: composed from `output_root`. |
| `output_root` | With `output_dir` empty, the run writes `$output_root/$run_name/$benchmark`; a run with options that can change its results (a selection such as `tasks=`, `domains=` or `instances=`, a protocol option such as `thinking=` or `num_fewshot=`, a `dataset` / `dataset_revision`, or a `seed` other than 0) writes `…/<benchmark>@<key>-<value>…` instead, every value escaped into one Hydra-safe path segment, e.g. `…/lm-eval@tasks-hellaswag@thinking-on`; operational options (worker counts, retries and timeouts of a call whose failure is left out of the score, failure thresholds such as `max_failed_frac`, endpoint addresses) do not count (see steps/eval/README.md, Run dirs). |
| `run_name` | Run directory under `output_root`; empty = basename of `model_path`. |
| `limit` | **Smoke knob:** the first N docs of every leaf task (a suite's members included). Empty = each task's own size. |
| `repeats` | Must stay empty (1): sampling repeats come from the OLMES task spec (MultiPL-E: 20); the module refuses otherwise. |
| `workers` | Requests in flight (OLMES's litellm batch size); default `64`. |
| `dataset` / `dataset_revision` | Must stay empty: every OLMES task names its own data (the HF ones are pinned in the module). |
| `options` | Space-separated `key=value` benchmark options; see below. |
| `phase` | `all` only: scoring happens inside generation (the key exists because every granite step shares one contract). |
| `tensor_parallel_size` / `gpu_memory_utilization` / `max_model_len` | vLLM. |
| `tool_call_parser` / `reasoning_parser` | vLLM parsers (default `auto`: detected from the checkpoint; `""` disables one). |
| `vllm_args` | Space-separated extra `vllm serve` arguments, each passed as `--vllm-arg`. |
| `base_url` | An existing OpenAI-compatible endpoint; skips starting vLLM (`served_model_name` must name the model there). |
| `seed` | Seed for the benchmark's own sampling (default `0`). |
| `sandbox_cache` | Unused by this family (MultiPL-E programs run in the job container); kept for the shared config contract. |
| `hf_home` | Overrides `HF_HOME`. |
| `hf_offline` | `1`/`true`/`yes`/`on` (empty/`0`/`false`/`no`/`off`: off; anything else fails the run). Warm-cache mode: `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` — every hub read (datasets; the model if it is a hub id) resolves from `hf_home`'s cache, never the hub. Warm it first (`HF_TOKEN=... make -C steps/eval prefetch HF_HOME=<same cache>`, which also prepares the `datasets.load_dataset` configs the benchmarks request; gated datasets need a token with access) and share it across runs; data the cache lacks fails fast. What runs offline (not terminal-bench; lm-eval bridge tasks only once prepared): steps/eval/README.md, "The warm HF cache". |

GPUs, queue and memory come from the target's `launcher_config.resources`. The step
declares none. No HF token is needed.

### Options (`options`)

| Option | Default | Purpose |
|---|---|---|
| `task` | (required) | One OLMES task (`gsm_symbolic::olmo3`), task suite (`deepmind_math:0shot_cot::tulu3`, expanded as OLMES's launcher does) or spec. |
| `api` | `auto` | `chat` (chat completions: the served model's chat template), `completions` (the raw prompt to `/v1/completions`), or `auto`: the tasks' own `use_chat_format`. A suite mixing both needs an explicit choice. |
| `max_length` | `8192` | The context length OLMES assumes. |
| `max_failed_frac` | `0` | Model outputs allowed to carry an API error. OLMES would score such an output as a wrong answer; here it is a failed request, and above this fraction the run fails. |

## Output

`granite_results` (dataset): the `results.json` file — the headline (`value`),
`details.per_task` (each leaf task's primary score and metrics), the suite's
own aggregate metrics when `task` is a suite, the dataset pins, and the side
venv's marker and freeze digest. OLMES's own files (per-task metrics,
predictions with the graded programs, recorded inputs) stay under `output/olmes/`.
A rerun of the same output dir starts clean (OLMES would mix stale task files
into the metrics).
