# NeMo-Gym migration plan

Draft for maintainer discussion. No implementation until this plan is approved.
It proposes replacing NVIDIA NeMo-Skills with NeMo-Gym in the eval steps.

## 1. Why

- NeMo-Skills is deprecated upstream. Commit `b123c1ac` (2026-12-03,
  [NVIDIA-NeMo/Skills#1565](https://github.com/NVIDIA-NeMo/Skills/pull/1565))
  deprecates it in favour of [NeMo-Gym](https://github.com/NVIDIA-NeMo/Gym).
  Past that commit no fixes are expected.
- `steps/eval/src/core/pyproject.toml` pins `nemo-skills` at
  `bcf059af` (`nemoskills` extra, also used by `ifbench` and `bird`) at
  `litellm==1.84.10`. That version carries advisories we accept in
  `steps/eval/scan-ignore` (issue #769). The acceptance cannot end without
  leaving NeMo-Skills.
- `compute-eval` data under the NVIDIA Evaluation Dataset License is pulled
  into the published images via NeMo-Skills. Issue #947 tracks this; round 7
  ([PR #995](https://github.com/granite-build/granite.build/pull/995)) deletes
  the data at build time as a workaround, not a fix.
- Issue #979 (laminair, cmadam) asks for a NeMo-Gym step that keeps
  NeMo-Skills only for backward compatibility, prioritising human-eval, mbpp,
  mmlu-pro, bigcodebench and gpqa so the recipes consolidated in #943 can move
  quickly. BigCodeBench grading belongs in that first batch.
- Issue #451 (swith005) asks for an agentic evaluation step with NeMo-Gym
  across Skypilot-Slurm, Skypilot-AWS, Kubernetes and Skypilot-Kubernetes.
  This plan must coordinate with #451 so there is one NeMo-Gym step, not two.

## 2. Scope

NeMo-Skills is used today by three image families and 34 recipes:

- `nemoskills` — 32 recipes under `recipes/evals/nemoskills/`
- `bird` — 1 recipe, `recipes/evals/bird/birdbench` (see [bird/src/birdbench.py](bird/src/birdbench.py))
- `ifbench` — 1 recipe, `recipes/evals/ifbench/ifbench` (see [ifbench/src/ifbench.py](ifbench/src/ifbench.py))

The bridge layer is in [src/core/granite_evals/benchmarks/nemo_skills.py](src/core/granite_evals/benchmarks/nemo_skills.py)
(`nemo_skills.inference.generate`, `nemo_skills.evaluation.metrics`, judge
endpoint helpers, `scicode_utils`, `nemo_skills.dataset.ruler` / `.wmt24pp`)
and the family modules under [nemoskills/src/](nemoskills/src/),
[bird/src/](bird/src/) and [ifbench/src/](ifbench/src/) (`nemo_skills.dataset.birdbench.prepare`,
`nemo_skills.evaluation.evaluator.bird`, `nemo_skills.prompt.utils`).

What stays: the three families and their images stay published until their
recipes are moved. NeMo-Skills is kept for backward compatibility per #979;
nothing is removed until a Gym-backed recipe replaces it.

Relation to #943 and #451: #943 consolidates the `recipes/evals/*` layout;
the new family should follow that layout. #451's agentic work and this
migration must share one image/family — coordinate owners before building.

## 3. Target design (proposal)

New family `nemogym` with one GPU image (and a CPU image only if a
benchmark needs split generate/score). It builds `FROM` the shared bases
([images/base/gpu/Dockerfile](images/base/gpu/Dockerfile),
[images/base/README.md](images/base/README.md)) and follows the existing
`steps/eval` layout: `nemogym/skypilot/step-template.yaml`, `nemogym/src/`,
`nemogym/Dockerfile.gpu`.

NeMo-Gym (clone of `main` at `aede5ceaa`, 2026-12-15) is Apache-2.0,
requires `>=3.13.14`, last release `v0.7.0` (2026-10-08) is ~1,578 commits
behind `main`. We would pin a `main` commit, as we do for NeMo-Skills today.
It runs three processes — resources server (task + grading), agent, model
server — via `gym eval prepare` / `gym env start` / `gym eval run`.
Benchmarks are `benchmarks/<name>/config.yaml` chaining to a resources server
(e.g. `gpqa` → `resources_servers/mcqa`, `grading_mode: lenient_answer_colon_md`,
`num_repeats: 8`). Model access is `responses_api_models/vllm_model`
with `base_url`/`api_key`/`model`, so it can point at the vLLM server the
steps already start (`GRANITE_EVALS_VLLM` in [src/core/granite_evals/serving.py](src/core/granite_evals/serving.py)).

### Python 3.13

The eval GPU base is `FROM python:3.12-slim-bookworm` and the vLLM env
requires `==3.12.*`. The core package allows `>=3.11.5`. Gym requires
`>=3.13.14`. Options:

| Option | How | Trade-off |
|---|---|---|
| A — separate 3.13 env in the image | New venv at `/opt/nemogym` (like `/opt/vllm/.venv`), base stays 3.12 | Smaller blast radius, matches existing pattern, larger image, two Pythons |
| B — bump base to 3.13 | `FROM python:3.13-slim-bookworm` for this family only (new base tag) | Simpler inside the image, but vLLM 0.33 does not support 3.13 — needs a vLLM upgrade or a separate base |

Recommended: **A** for the first implementation. It keeps the shared bases
unchanged and isolates the risk. Revisit B when vLLM supports 3.13.

### Pinning and environments

- Pin one Gym commit in `src/core/pyproject.toml` (or the family's own
  manifest) and vendor the needed `benchmarks/*/config.yaml` and
  `resources_servers/*` files.
- Per-server environments are locked at image build time — no run-time `pip`.
  Gym ships 207 benchmark dirs, 229 resources servers and 239
  `pyproject.toml` files (one per server, some with `uv.lock`, e.g. RULER).
  Build one venv per server that the migrated benchmarks need, from its
  `pyproject.toml`/`uv.lock`, and bake it into the image.
- Code-execution benchmarks need `nemo-gym[sandbox]`. Providers include
  enroot, apptainer, docker, local, bwrap. On the SLURM environment there is
  no Docker — use enroot (already in the base at 4.2.1) or apptainer.

## 4. Phases

### Phase 0 — spike: one benchmark end to end

Benchmark: `gpqa`. Run it on the SLURM environment through the new family
against the same model used for the current NeMo-Skills `gpqa` recipe.

Exit: one green SLURM build-test, score parity check within tolerance
(see §5), scan gate passes, and a short write-up of what was changed to
wire the three Gym processes and the vLLM server.

### Phase 1 — #979 first batch

Benchmarks: human-eval, mbpp, mmlu-pro, gpqa, bigcodebench (including its
grading — Gym ships it, we do not run it today). These unblock #943.

Exit: all five run on the SLURM environment, each passes §5 checks, recipes
for them exist under the new layout and are referenced in `docs/dependency-licenses.md`.

### Phase 2 — remaining benchmarks, family by family

Migrate the other 28 recipes that have a Gym counterpart (33 of 34 do;
`browsecomp-plus` has no counterpart — see §6). Order: non-code benchmarks
first, then code-execution and RULER last (they need sandbox and larger
per-server envs).

Exit: per-family green builds, parity and licence checks passing.

### Phase 3 — repin and retire

Repin recipes to the new image tags, remove the `compute-eval` workaround
added in #995, remove the `litellm==1.84.10` entries from
`steps/eval/scan-ignore` (issue #769) where they are no longer needed, and
mark the old families deprecated. Old images stay published until every
recipe that pins them is moved — no deletion in this phase.

## 5. Checks per benchmark

Every migrated benchmark must pass, on the SLURM environment, before its
recipe is switched:

1. **Licence** — the benchmark data's licence recorded in
   `docs/dependency-licenses.md` (follow the existing table format). Flag
   non-commercial, share-alike or missing licences for maintainer decision.
2. **Score parity** — within a stated tolerance against the current
   NeMo-Skills number for the same model and protocol. Suggested default:
   ±2 percentage points for accuracy/win-rate, or within the existing
   `pass@k` variance for `k>1`; record the reference model, the two scores
   and the delta in the PR description.
3. **Scan gate** — `make scan-deps` and `make scan-image-nemogym` (and
   `scan-image-cpu-nemogym` if there is a CPU image) pass without new
   `scan-ignore` entries, or with entries justified as for the other families.
4. **SLURM build test** — the family's `skypilot/test-data/slurm-templated`
   build test passes (as the other families do).

## 6. Open questions for maintainers

1. `browsecomp-plus` has no Gym benchmark. Keep it on NeMo-Skills, drop it,
   or add a Gym benchmark for it?
2. Should #451's agentic step and this family share one image? If so, which
   agent and sandbox defaults does the shared image carry?
3. Python 3.13: confirm option A (separate env) vs B (base bump) and whether
   the vLLM version can move to one that supports 3.13.
4. How much of Gym's per-server env sprawl to ship — one venv per needed
   server, or a smaller shared venv where versions allow?
5. `bigcodebench` grading details: which sandbox provider is canonical on the
   SLURM environment (enroot vs apptainer)?
6. Whether `birdbench` and `ifbench` stay as separate families or move into
   `nemogym` — they have Gym counterparts (`birdbench`, `ifbench`).

## 7. Risks

- Gym `main` is far ahead of its last release; pinning a commit tracks
  upstream churn with no stability guarantee.
- Per-server envs (239 `pyproject.toml` files) are large to vendor and
  cache; image size and build time will grow.
- Python 3.13 in a 3.12 base image adds operational complexity until vLLM
  supports 3.13.
- Score parity may not hold exactly — prompts, grading and sandbox
  differences can shift numbers even when the benchmark name matches.
- Sandbox on the SLURM environment (enroot/apptainer) needs validation for
  every code-execution benchmark.
