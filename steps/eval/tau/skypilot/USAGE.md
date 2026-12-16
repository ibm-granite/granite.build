# tau (SkyPilot)

Scores a checkpoint on one of the granite-evals **tau** family's benchmarks: τ³-bench
domains, each run through the pinned [tau2-bench](https://github.com/sierra-research/tau2-bench)
v1.0.1 harness. The served model is the tool-calling agent, an LLM user simulator plays
the customer, and the harness's own evaluators grade each simulation. `benchmark`
selects which domain (or the Overall average).

The code is the vendored granite-evals runtime (`steps/eval/src`),
baked into this family's image by `Dockerfile.gpu` / `Dockerfile.cpu` one directory up (built by
`steps/eval/Makefile`). Nothing is built from this step at run time.

```yaml
steps:
  - step_uri: space://steps/eval/tau
    config:
      benchmark: tau3-airline
```

## Benchmarks in this family

| `benchmark` | Metric | Size |
|---|---|---|
| `tau3-airline` | pass@1 | 50 airline tasks |
| `tau3-banking-knowledge` | pass@1 | 97 banking_knowledge tasks, with BM25 + grep retrieval |
| `tau3-bench` | pass@1 (avg of 3) | the mean of per-domain pass@1 over airline, retail and telecom, as the τ²-bench leaderboard's Overall |
| `tau3-retail` | pass@1 | 114 retail tasks |
| `tau3-telecom` | pass@1 | 114 telecom tasks |
  | `tau3` | pass@1 (mean over the chosen domains) | The generic bridge: `domains=` (required) runs any combination of the pinned tau2-bench data (a domain the data does not ship is refused at startup, before vLLM, naming the ones it ships); `task_split=`/`tasks=` select within a domain. |

See `granite-evals list` for the current, authoritative set and sizes.

## Config

| Field | Purpose |
|---|---|
| `benchmark` | Required. One of the ids in the table above. |
| `image` | Required. The granite-evals `tau` image, pinned by tag (`GRANITE_EVALS_IMAGE_TAU`). |
| `model_path` | Required. Local HF checkpoint dir, usually `{{ bindings.model.binding.path }}`. |
| `served_model_name` | Name vLLM serves under. Empty = basename of `model_path`. |
| `output_dir` | Full output dir, relative to `$GB_BUILD_WORKDIR`. Empty: composed from `output_root`. |
| `output_root` | With `output_dir` empty, the run writes `$output_root/$run_name/$benchmark`; a run with options that can change its results (a selection such as `tasks=`, `domains=` or `instances=`, a protocol option such as `thinking=` or `num_fewshot=`, a `dataset` / `dataset_revision`, or a `seed` other than 0) writes `…/<benchmark>@<key>-<value>…` instead, every value escaped into one Hydra-safe path segment, e.g. `…/lm-eval@tasks-hellaswag@thinking-on`; operational options (worker counts, retries and timeouts of a call whose failure is left out of the score, failure thresholds such as `max_failed_frac`, endpoint addresses) do not count (see steps/eval/README.md, Run dirs). |
| `run_name` | Run directory under `output_root`; empty = basename of `model_path`. |
| `limit` | **Smoke knob:** score only the first N tasks per domain, in harness order. Empty = the full set. |
| `repeats` | Trials per task. Empty = benchmark default (1); k > 1 averages pass@1 over k trials and adds pass@k (`details.pass_at_k`). |
| `workers` | Concurrent simulations. Recipes set `16` for every benchmark in this family. |
| `dataset` / `dataset_revision` | Override the task data. Empty = `data/tau2` of the pinned tau2-bench commit, baked into the image. |
| `options` | Space-separated `key=value` benchmark options: `user_model`, `user_base_url`, `user_api_key_env`, `user_reasoning_effort`, `judge_*` (same, retail only), `temperature`, `top_p`, `max_tokens`, `enable_thinking`, `max_steps`, `max_errors`, `tasks` (regex), `task_split`, `retrieval_config`, `agent=gold`. |
| `phase` | `all` generates and scores in one job. `generate` serves the model and writes `generation.json` (`granite_generation`); `score` grades that output dir without a GPU (same `output_dir`, `limit`, `repeats`) and writes `results.json`. |
| `tensor_parallel_size` / `gpu_memory_utilization` / `max_model_len` | vLLM. |
| `tool_call_parser` / `reasoning_parser` | vLLM parsers (default `auto`: detected from the checkpoint; `""` disables one). |
| `vllm_args` | Space-separated extra `vllm serve` arguments, each passed as `--vllm-arg`. |
| `base_url` | An existing OpenAI-compatible endpoint; skips starting vLLM (`served_model_name` must name the model there). |
| `seed` | Seed for the benchmark's own sampling (default `0`). |
| `sandbox_cache` | Unused by this family (no sandboxes); kept for the shared config contract. |
| `hf_home` | Overrides `HF_HOME`. |
| `hf_offline` | `1`/`true`/`yes`/`on` (empty/`0`/`false`/`no`/`off`: off; anything else fails the run). Warm-cache mode: `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` — every hub read (datasets; the model if it is a hub id) resolves from `hf_home`'s cache, never the hub. Warm it first (`HF_TOKEN=... make -C steps/eval prefetch HF_HOME=<same cache>`, which also prepares the `datasets.load_dataset` configs the benchmarks request; gated datasets need a token with access) and share it across runs; data the cache lacks fails fast. What runs offline (not terminal-bench; lm-eval bridge tasks only once prepared): steps/eval/README.md, "The warm HF cache". |

GPUs, queue and memory come from the target's `launcher_config.resources`. The step
declares none.

**Paid APIs.** The user simulator (and, for `tau3-retail`, the NL-assertion judge)
defaults to `aws/claude-sonnet-5` on the IBM LiteLLM gateway. The job needs
`EVAL_USER_API_KEY` (and `EVAL_JUDGE_API_KEY` for retail) in its
environment, and every call is metered against `GRANITE_EVALS_SPEND_LEDGER` /
`GRANITE_EVALS_SPEND_BUDGET_USD`; at the budget the meter answers HTTP 402 and the run
stops scoring. `user_model=self judge_model=self` uses the served model instead (smoke
runs, no key, not comparable with published numbers). With `judge_model=self`, the
domains with NL assertions (`retail`, `banking_knowledge`) are graded by the served
model, so scoring them needs it: run that shape as one GPU target with `phase: all`.
Split into a GPU `generate` and a CPU `score` (as the recipes are), it is refused before
any server starts — the score phase of a split run serves nothing, so the generate would
only hold a GPU for outputs no CPU job could grade. The other domains (`airline`,
`telecom`) split as usual.

`agent=gold` replays each task's reference actions without a model (set
`model_path: none`) and must score 1.0; use it to validate the data, the environments
and the grading on a new cluster.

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

Per-simulation records, with the full harness trajectory, are kept next to it under
`output/<domain>/trial-<k>/`.
