# swebench (SkyPilot)

Scores a checkpoint on one of the granite-evals **swebench** family's benchmarks:
SWE-bench variants, each run with mini-swe-agent in one enroot sandbox per instance and
graded in a fresh sandbox with the upstream `swebench` harness. `benchmark`
selects which one.

The code is the vendored granite-evals runtime (`steps/eval/src`),
baked into this family's image by `Dockerfile.gpu` / `Dockerfile.cpu` one directory up (built by
`steps/eval/Makefile`). Nothing is built from this step at run time.

```yaml
steps:
  - step_uri: space://steps/eval/swebench
    config:
      benchmark: swebench-verified
```

## Benchmarks in this family

| `benchmark` | Size | Notes |
|---|---|---|
| `swebench-verified` | 500 instances (`SWE-bench/SWE-bench_Verified`, pinned) | mini-swe-agent against the upstream task, graded with the `swebench` harness |
| `swebench-pro` | 642 tasks, V2 public set | follows Scale's V2 locked protocol ([SWE-bench_Pro-os](https://github.com/scaleapi/SWE-bench_Pro-os) v2.0.0): mini-swe-agent with the protocol's tool-calling config works each task's `instruction.md` |
| `swebench-multilingual` | 300 instances, 9 languages (C/C++, Go, Java, JavaScript/TypeScript, PHP, Ruby, Rust) | same pipeline as `swebench-verified`, mini-swe-agent's `swebench.yaml` config |
  | `swebench` | pass@1 resolve rate | The generic bridge: `dataset=` (required, pinned: a local path, or a hub id with `dataset_revision` a 40-hex commit -- an unpinned set floats with the Hub and is refused) runs any swebench-format set that carries each instance's image, eval_script and log_parser; `instances=` subsets. |

See `granite-evals list` for the current, authoritative set and sizes.

## Config

| Field | Purpose |
|---|---|
| `benchmark` | Required. One of the ids in the table above. |
| `image` | Required. The granite-evals `swebench` image, pinned by tag (`GRANITE_EVALS_IMAGE_SWEBENCH`). |
| `model_path` | Required. Local HF checkpoint dir, usually `{{ bindings.model.binding.path }}`. |
| `served_model_name` | Name vLLM serves under. Empty = basename of `model_path`. |
| `output_dir` | Full output dir, relative to `$GB_BUILD_WORKDIR`. Empty: composed from `output_root`. |
| `output_root` | With `output_dir` empty, the run writes `$output_root/$run_name/$benchmark`; a run with options that can change its results (a selection such as `tasks=`, `domains=` or `instances=`, a protocol option such as `thinking=` or `num_fewshot=`, a `dataset` / `dataset_revision`, or a `seed` other than 0) writes `…/<benchmark>@<key>-<value>…` instead, every value escaped into one Hydra-safe path segment, e.g. `…/lm-eval@tasks-hellaswag@thinking-on`; operational options (worker counts, retries and timeouts of a call whose failure is left out of the score, failure thresholds such as `max_failed_frac`, endpoint addresses) do not count (see steps/eval/README.md, Run dirs). |
| `run_name` | Run directory under `output_root`; empty = basename of `model_path`. |
| `limit` | **Smoke knob:** score only the first N instances by `instance_id`. Empty = the full set. |
| `repeats` | Independent agent runs per instance (avg-of-k). Empty = benchmark default (1). |
| `workers` | Concurrent instances (agent sandboxes + requests to vLLM). Recipes set `8` for every benchmark in this family. |
| `dataset` / `dataset_revision` | Override the dataset pinned in granite-evals for the selected benchmark. On the bridge id a hub id must carry `dataset_revision` (a 40-hex commit); a local path needs no pin. |
| `options` | Space-separated `key=value` benchmark options: `step_limit`, `temperature`, `top_p`, `max_tokens`, `eval_timeout`, `instances` (regex), `patch=gold`. |
| `phase` | `all` generates and scores in one job. `generate` serves the model and writes `generation.json` (`granite_generation`); `score` grades that output dir without a GPU (same `output_dir`, `limit`, `repeats`) and writes `results.json`. |
| `tensor_parallel_size` / `gpu_memory_utilization` / `max_model_len` | vLLM. |
| `tool_call_parser` / `reasoning_parser` | vLLM parsers (default `auto`: detected from the checkpoint; `""` disables one). |
| `vllm_args` | Space-separated extra `vllm serve` arguments, each passed as `--vllm-arg`. |
| `base_url` | An existing OpenAI-compatible endpoint; skips starting vLLM (`served_model_name` must name the model there). |
| `seed` | Seed for the benchmark's own sampling (default `0`). |
| `sandbox_cache` | Shared squashfs cache for instance images. Every benchmark in this family sandboxes, so recipes always set this. |
| `hf_home` | Overrides `HF_HOME`. |
| `hf_offline` | `1`/`true`/`yes`/`on` (empty/`0`/`false`/`no`/`off`: off; anything else fails the run). Warm-cache mode: `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` — every hub read (datasets; the model if it is a hub id) resolves from `hf_home`'s cache, never the hub. Warm it first (`HF_TOKEN=... make -C steps/eval prefetch HF_HOME=<same cache>`, which also prepares the `datasets.load_dataset` configs the benchmarks request; gated datasets need a token with access) and share it across runs; data the cache lacks fails fast. What runs offline (not terminal-bench; lm-eval bridge tasks only once prepared): steps/eval/README.md, "The warm HF cache". |

GPUs, queue and memory come from the target's `launcher_config.resources`. The step
declares none. Every dataset in this family is public; no HF token is needed.

`patch=gold` grades the reference patches without a model (set `model_path: none`).
Use it to validate the images, the sandbox and the grading on a new cluster. A few
`swebench-verified` instances (e.g. `psf__requests-1724`) call the live httpbin.org and
can fail under gold.

## Output

`granite_results` (dataset): the `results.json` file (phase `all` or `score`).
`granite_generation` (dataset): the `generation.json` file (phase `generate`). A split run
is two targets on the same `output_dir`: the score target binds the generate target's
output, so it runs after it:

```yaml
<bench>-generate:            # GPU
  outputs:
    granite_generation:
      uri: "env://{{ binding.path }}"
<bench>:                     # CPU only, phase: score
  inputs:
    generation:
      binding: <bench>-generate.granite_generation
  outputs:
    granite_results:
      uri: "env://{{ binding.path }}"
```

Per-instance trajectories, patches and test logs are kept next to it under
`output/repeat-<k>/<instance_id>/`.
