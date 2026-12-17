# tbench (SkyPilot)

Scores a checkpoint on **Terminal-Bench 2.1** (Granite metric: pass@1 resolve
rate). The job serves the model with vLLM and runs each task as a
[harbor](https://github.com/harbor-framework/harbor) trial: the reference Terminus 2
agent drives the model inside an enroot sandbox started from the task's prebuilt image,
then harbor's verifier runs the task's tests. It writes one `results.json`.

The code is the vendored granite-evals runtime (`steps/eval/src`),
baked into this family's image by `Dockerfile.gpu` one directory up (built by
`steps/eval/Makefile`). Nothing is built from this step at run time.

```yaml
steps:
  - step_uri: space://steps/eval/tbench
```

## Config

| Field | Default | Purpose |
|---|---|---|
| `benchmark` | `""` (required) | The benchmark id passed to `granite-evals run`. Currently only `terminal-bench-2.1` exists in this family; see `granite-evals list`. |
| `image` | `""` (required) | granite-evals tbench image, pinned by tag. |
| `model_path` | `""` (required) | Local HF checkpoint dir, usually `{{ bindings.model.binding.path }}`. |
| `served_model_name` | basename of `model_path` | Name vLLM serves under. |
| `output_dir` | `""` | Full output dir, relative to `$GB_BUILD_WORKDIR`. Empty: composed from `output_root`. |
| `output_root` | `""` | With `output_dir` empty, the run writes `$output_root/$run_name/$benchmark`; a run with options that can change its results (a selection such as `tasks=`, `domains=` or `instances=`, a protocol option such as `thinking=` or `num_fewshot=`, a `dataset` / `dataset_revision`, or a `seed` other than 0) writes `…/<benchmark>@<key>-<value>…` instead, every value escaped into one Hydra-safe path segment, e.g. `…/lm-eval@tasks-hellaswag@thinking-on`; operational options (worker counts, retries and timeouts of a call whose failure is left out of the score, failure thresholds such as `max_failed_frac`, endpoint addresses) do not count (see steps/eval/README.md, Run dirs). |
| `run_name` | basename of `model_path` | Run directory under `output_root`. |
| `limit` | `""` (all runnable tasks) | **Smoke knob:** first N tasks by name. |
| `repeats` | `""` (1) | Independent agent runs per task (avg-of-k). |
| `workers` | `8` | Concurrent tasks. Tasks that serve on fixed ports run one at a time. |
| `dataset` / `dataset_revision` | `""` | Override the tasks pinned in granite-evals (upstream `harborframework/terminal-bench-2.1` at a fixed commit, checked against the published task digests). On the bridge id a hub id must carry `dataset_revision` (a 40-hex commit); a local path needs no pin. |
| `options` | `""` | Space-separated `key=value` benchmark options: `temperature`, `top_p`, `max_tokens`, `max_turns`, `timeout_multiplier`, `max_retries`, `tasks` (regex), `exclude` (comma list, or `none`), `agent=oracle`. |
| `tensor_parallel_size` / `gpu_memory_utilization` / `max_model_len` | `1` / `0.9` / `""` | vLLM. |
| `tool_call_parser` / `reasoning_parser` | `auto` / `auto` | vLLM parsers; `auto` detects them from the checkpoint, `""` disables one. |
| `vllm_args` | `""` | Space-separated extra `vllm serve` arguments, each passed as `--vllm-arg`. |
| `base_url` | `""` | An existing OpenAI-compatible endpoint; skips starting vLLM (`served_model_name` must name the model there). |
| `seed` | `0` | Seed for the benchmark's own sampling. |
| `sandbox_cache` | `""` | Shared squashfs cache for task images; every benchmark in this family sandboxes, so recipes always set this. |
| `hf_home` | `""` | Overrides `HF_HOME`. |
| `hf_offline` | `""` | `1`/`true`/`yes`/`on` (empty/`0`/`false`/`no`/`off`: off; anything else fails the run). Warm-cache mode: `HF_HUB_OFFLINE=1` and `HF_DATASETS_OFFLINE=1` — every hub read (datasets; the model if it is a hub id) resolves from `hf_home`'s cache, never the hub. Warm it first (`HF_TOKEN=... make -C steps/eval prefetch HF_HOME=<same cache>`, which also prepares the `datasets.load_dataset` configs the benchmarks request; gated datasets need a token with access) and share it across runs; data the cache lacks fails fast. What runs offline (not terminal-bench; lm-eval bridge tasks only once prepared): steps/eval/README.md, "The warm HF cache". |
  | `terminal-bench` | pass@1 resolve rate | The generic bridge: `dataset=` (required, pinned: a local path, or a hub id with `dataset_revision` a 40-hex commit -- an unpinned dataset floats with the Hub and is refused) runs any Terminal-Bench-format dataset (registry or registry-less layout); `tasks=`/`exclude=` subset. |

GPUs, queue and memory come from the target's `launcher_config.resources`. The step
declares none. The dataset and the task images (Docker Hub) are public; no token is
needed. Tasks need outbound internet (package installs in the tests).

`agent=oracle` runs each task's reference solution instead of a model (set
`model_path: none`). Use it to validate the images, the sandbox and the tests on a new
cluster.

Tasks that can't run on the enroot sandbox are excluded from the score.
`results.json` records `n`, `n_total` (89) and `excluded` (task: reason).

Approved (2026-09-29): `configure-git-webserver` and `git-multibranch` are excluded,
so the score is out of 87 of the 89 tasks. Both run sshd and clone over ssh to
localhost:22, which on the shared host network reaches the node's own sshd (their
oracle fails on such a cluster). The score is therefore not directly comparable with an
89-task leaderboard number.

Known upstream failures (not pinned or patched; the oracle fails on these too):

- `build-pov-ray`: the task's download of the POV-Ray source is refused with a
  Cloudflare HTTP 403.
- `build-cython-ext`: the oracle installs `planarity` unpinned and gets 1.0.0, whose
  `networkx_graph()` no longer sets node `pos`. That makes
  `test_reconstructed_space_curve` fail with `KeyError: 'pos'`. With
  `planarity<1.0` (0.6) the same test passes (checked in a live run).

## Output

`granite_results` (dataset): the `results.json` file. Declare it on the target:

```yaml
outputs:
  granite_results:
    uri: "env://{{ binding.path }}"
```

Harbor's trial directories (agent trajectory, terminal recording, verifier output,
`result.json`) are kept next to it under `output/repeat-<k>/<task>/`.
