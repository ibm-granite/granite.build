# NeMo-Gym migration plan

Draft for maintainer discussion. No implementation until this plan is approved.
It proposes replacing NVIDIA NeMo-Skills with NeMo-Gym in the eval steps.

Upstream facts in this document are as of 2026-12-15 and must be re-checked
when work starts — see the block below.

### Upstream facts as of 2026-12-15

- **NeMo-Skills** is deprecated at commit `b123c1ac` (2026-12-04,
  [NVIDIA-NeMo/Skills#1565](https://github.com/NVIDIA-NeMo/Skills/pull/1565));
  past that commit no fixes are expected. The repo has no GitHub releases and
  its latest commit still pins `litellm==1.84.10`, so no newer NeMo-Skills pin
  can lift the `1.84.10` advisories.
- **NeMo-Gym** is at `aede5ceaa` on `main` (clone 2026-12-15), Apache-2.0,
  `requires >=3.13.14`, last release `v0.7.0` (2026-10-08) ~1,578 commits behind
  `main`. It ships 207 benchmark dirs, 229 resources servers and 239
  `pyproject.toml` files (one per server, some with `uv.lock`, e.g. RULER).
- **Recipe accounting:** NeMo-Skills is used today by three image families and
  34 recipes — `nemoskills` with 32 recipes under `recipes/evals/nemoskills/`,
  `bird` with `recipes/evals/bird/birdbench` and `ifbench` with
  `recipes/evals/ifbench/ifbench` (32 + 1 + 1 = 34). Of the 34, 33 have a Gym
  counterpart; `browsecomp-plus` has none (see §6). `bigcodebench` has no
  recipe under `recipes/evals/nemoskills/` and is new in this plan.

## 1. Why

- NeMo-Skills is deprecated upstream (see upstream facts above).
- `steps/eval/src/core/pyproject.toml` pins `nemo-skills` at `bcf059af`
  (`nemoskills` extra and the `bird` extra — both pin the same commit — with
  `ifbench` reusing the `nemoskills` extra via `granite-evals[nemoskills]`) at
  `litellm==1.84.10`. That version carries advisories accepted in
  `steps/eval/scan-ignore` under issue #769.
- `compute-eval` data under the NVIDIA Evaluation Dataset License is pulled
  into the published `bird`, `ifbench` and `nemoskills` images through the
  `nemo-skills` dependency (see `docs/dependency-licenses.md`). Issue #947
  tracks this; round 7 (open PR #995, not yet merged) would delete the data at
  build time as a workaround, not a fix — until it merges the data is still
  shipped.
- Issue #979 (laminair, cmadam) asks for a NeMo-Gym step that keeps
  NeMo-Skills only for backward compatibility, prioritising human-eval, mbpp,
  mmlu-pro, bigcodebench and gpqa so the recipes consolidated in #943 can move
  quickly. BigCodeBench grading belongs in that first batch.
- Issue #451 (swith005) asks for an agentic evaluation step with NeMo-Gym
  across Skypilot-Slurm, Skypilot-AWS, Kubernetes and Skypilot-Kubernetes.
  This plan must coordinate with #451 so there is one NeMo-Gym step, not two.

## 2. Scope

The bridge layer is in [src/core/granite_evals/benchmarks/nemo_skills.py](src/core/granite_evals/benchmarks/nemo_skills.py)
(`nemo_skills.inference.generate`, `nemo_skills.evaluation.metrics`, judge
endpoint helpers, `scicode_utils`, `nemo_skills.dataset.ruler` / `.wmt24pp`)
and the family modules under [nemoskills/src/](nemoskills/src/) and
[bird/src/](bird/src/) (`nemo_skills.dataset.birdbench.prepare`,
`nemo_skills.evaluation.evaluator.bird`, `nemo_skills.prompt.utils`).
[ifbench/src/](ifbench/src/) is different: `ifbench.py` is a thin `NemoSkillsBenchmark`
subclass with no direct `nemo_skills` imports. It reaches NeMo-Skills through the bridge,
the `ifbench` extra (`granite-evals[nemoskills]`, the pinned NeMo-Skills commit) and
[ifbench/extras.sh](ifbench/extras.sh) (the `ifbench.patch` fetched at `NS_COMMIT`).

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

To expose `make image-nemogym`, `make scan-image-nemogym` and
`make publish-image-nemogym` (and the `*-cpu-*` variants when there is a CPU
image), register `nemogym` in `steps/eval/Makefile` `FAMILIES` and, if it has
a CPU image, `CPU_FAMILIES`. The scan gate in §5 depends on those targets.
Any new pinned HF datasets for the migrated benchmarks must be added to
`steps/eval/scripts/prefetch_datasets.py` so `make prefetch` and
`make check-pins` cover them (see that script's `DATASETS` map and `check_pins()`).

NeMo-Gym (see upstream facts for commit and release) runs three processes —
resources server (task + grading), agent, model server — via
`gym eval prepare` / `gym env start` / `gym eval run`. Benchmarks are
`benchmarks/<name>/config.yaml` chaining to a resources server (e.g. `gpqa` →
`resources_servers/mcqa`, `grading_mode: lenient_answer_colon_md`,
`num_repeats: 8`). Model access is `responses_api_models/vllm_model`
with `base_url`/`api_key`/`model`, so it can point at the vLLM server the
steps already start (`GRANITE_EVALS_VLLM` in [src/core/granite_evals/serving.py](src/core/granite_evals/serving.py)).

### Python 3.13

The eval GPU base is `FROM python:3.12-slim-bookworm` and the vLLM env
declares `requires-python = "==3.12.*"` in
`images/base/vllm/pyproject.toml` — a repo convention so the lock matches the
base image's interpreter, not a statement about vLLM's own support. The core
package allows `>=3.11.5`. Gym requires `>=3.13.14`. vLLM 0.33.0 on PyPI
declares `requires_python = ">=3.11,<3.15"` and ships an abi3 (cp38) wheel, so
it does support Python 3.13. Options:

| Option | How | Trade-off |
|---|---|---|
| A — separate 3.13 env in the image | New venv at `/opt/nemogym` (like `/opt/vllm/.venv`) on a uv-managed 3.13 interpreter, base stays 3.12 | Smaller blast radius, matches existing pattern, larger image, two Pythons |
| B — bump base to 3.13 | `FROM python:3.13-slim-bookworm` for this family only (new base tag) | Simpler inside the image; vLLM 0.33.0 does support 3.13, but bumping the shared bases to 3.13 means a new base image and relocking the vLLM env and core for 3.13, which touches every eval family if done for the shared bases — can be scoped to the nemogym family only |

Recommended: **A** for the first implementation. It keeps the shared bases
unchanged and isolates the risk. B is viable — vLLM 0.33.0 supports 3.13 — and
can be scoped to the nemogym family with a family-only base tag to avoid
touching every family; revisit the choice in §6 Q3.

For option A, the 3.13 interpreter comes from uv's managed Python:
`uv python install 3.13.<patch>` with the exact patch version pinned in the
Dockerfile, installed at image build time — no network at run time. This is
the recommended mechanism, since uv is already pinned in the base image
(`COPY --from=ghcr.io/astral-sh/uv:...`). The alternative is a
digest-pinned `python:3.13-slim` stage copied into the image; do not use a
distro package. Whichever mechanism is chosen, pin it exactly (exact patch
version for `uv python install`, digest for a `python:3.13-slim` stage) and
install it at build time only, like the vLLM env — nothing may download a
Python at run time.

### Pinning and environments

- Pin one Gym commit in `src/core/pyproject.toml` (or the family's own
  manifest) and vendor the needed `benchmarks/*/config.yaml` and
  `resources_servers/*` files.
- Per-server environments are locked at image build time — no run-time `pip`.
  Build one venv per server that the migrated benchmarks need, from its
  `pyproject.toml`/`uv.lock`, and bake it into the image (Gym's counts are in
  the upstream facts above).
- Code-execution benchmarks need `nemo-gym[sandbox]`. Providers include
  enroot, apptainer, docker, local, bwrap. On the SLURM environment there is
  no Docker — use enroot (already in the base at 4.2.1) or apptainer.

## 4. Phases

### Phase 0 — spike: one benchmark end to end

Benchmark: `gpqa`. Run it on the SLURM environment through the new family
against the same model used for the current NeMo-Skills `gpqa` recipe.

Tasks: create the `nemogym` family skeleton (`nemogym/src/`,
`nemogym/Dockerfile.gpu`, `nemogym/skypilot/step-template.yaml`), register
`nemogym` in `steps/eval/Makefile` (`FAMILIES` and `CPU_FAMILIES` if a CPU
image is added), and add any new HF dataset pins to
`steps/eval/scripts/prefetch_datasets.py` so `make prefetch`/`make check-pins`
cover them.

Exit: one green SLURM build-test, score parity check within tolerance
(see §5), scan gate passes, and a short write-up of what was changed to
wire the three Gym processes and the vLLM server.

### Phase 1 — #979 first batch

Benchmarks: human-eval, mbpp, mmlu-pro, gpqa, bigcodebench (including its
grading — Gym ships it; not run in the eval steps or via NeMo-Skills today,
only in the distill `olmes-bigcodebench` recipe). These unblock #943.
`bigcodebench` has no recipe under `recipes/evals/nemoskills/` today — it is
new in this phase. `human-eval-tools` and `mbpp-tools` are not in this
batch; they stay in Phase 2 (they are tool-use variants of
`human-eval`/`mbpp` and map to the same Gym benchmarks).

Exit: all five benchmarks (human-eval, mbpp, mmlu-pro, gpqa, bigcodebench)
run on the SLURM environment, each passes §5 checks (bigcodebench: check 2
against `olmes-bigcodebench` or published numbers, with the §5 fallback),
recipes for them exist under the new layout and are referenced in
`docs/dependency-licenses.md`.

### Phase 2 — remaining benchmarks, family by family

Migrate the other 29 recipes that have a Gym counterpart (see §2 accounting —
33 of the 34 do; `browsecomp-plus` has none; of the 33, 4 are already in
Phase 1 — `human-eval`, `mbpp`, `mmlu-pro`, `gpqa` — leaving 29;
`bigcodebench` is not among the 34 and is introduced in Phase 1):
`aa-lcr`, `aime24`, `aime25`, `aime26`, `arena-hard-v2`, `browsecomp`,
`critpt`, `critpt-tools`, `flores200`, `hle`, `hle-tools`, `hmmt-feb25`,
`human-eval-tools`, `imo-answerbench`, `livecodebench-v6`, `math-500`,
`mbpp-tools`, `ns-math-500`, `omniscience`, `omniscience-hallucination`,
`ruler-64k`, `ruler-128k`, `ruler-256k`, `ruler-512k`, `ruler-1m`, `scicode`,
`wmt24pp`, `birdbench`, `ifbench`. The `-tools` variants map to the same Gym
benchmarks as their base recipes. Order: non-code benchmarks first, then
code-execution and RULER last (they need sandbox and larger per-server envs).

Exit: per-family green builds, parity and licence checks passing.

### Phase 3 — repin and retire

Repin recipes to the new image tags, and mark the old families deprecated.
Old images stay published until every recipe that pins them is moved — no
deletion in this phase. Two remaining pieces, handled separately:

- **Compute-eval data** — the data reaches the `bird`, `ifbench` and
  `nemoskills` images through the `nemo-skills` dependency (see
  `docs/dependency-licenses.md`); the `nemogym` image without `nemo-skills`
  never contains `compute_eval/releases/`. On PR #995 the `bird`, `ifbench`
  and `nemoskills` images delete `compute_eval/releases/` at build time
  (verified in the built images: the package is installed, `releases/` is
  absent). Images published before #995 still contain the data; deleting
  those old digests is a separate maintainer decision taken after the
  replacement images are in and the steps are merged. Phase 3 therefore needs
  no `nemogym` deletion: retiring NeMo-Skills removes the dependency and
  with it both the data and the build-time deletion. Until #995's images
  replace the old digests and those digests are handled, the licence exposure
  lasts.
- **scan-ignore cleanup** — the `litellm@1.84.10` purl in the shared
  `GHSA-g5ff-637f-6q2m` entry in `steps/eval/scan-ignore` (issue #769 — the
  only `scan-ignore` line that lists `1.84.10`, alongside `1.80.0` and
  `1.82.6`; the other `litellm` entries are for `tau` at `1.82.6` and
  `mcpmark` at `1.80.0`) must stay as long as any image built from the
  NeMo-Skills lock is still built or scanned. It can be dropped only when the
  `nemoskills`, `bird` and `ifbench` families stop being built from this repo.
  The comment block at the top of that section also mentions `1.84.10` and
  needs updating together with the purl when that condition is met.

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
   and the delta in the PR description. `bigcodebench` has no NeMo-Skills
   recipe under `recipes/evals/nemoskills/` and no NeMo-Skills baseline to
   compare against. Its parity check is against the `olmes-bigcodebench`
   result from the distill eval recipes for the same model, where one
   exists (`EVAL_CATALOG` entries `olmes-bigcodebench` in
   `recipes/distill/distill-eval/parameters.yaml` and
   `recipes/distill/distill/parameters.yaml` — image `sage-py311-olmes`,
   script `code_olmes_bigcodebench_slim.sh`, needing a running BigCodeBench
   server via `OE_EVAL_BCB_API_URL`). Note that OLMES and NeMo-Gym may
   differ in prompt and protocol, so the tolerance may need to be wider
   than ±2 percentage points; any widened tolerance must be stated in the
   PR. If no `olmes-bigcodebench` result exists for the model, fall back to
   published reference numbers for the same model and protocol (e.g. the
   model card or the BigCodeBench leaderboard). If neither exists, exempt
   `bigcodebench` from this check, record why there is no baseline, and
   require only a grading sanity check. No benchmark results are stored in
   the repo.
3. **Scan gate** — `make scan-deps` and `make scan-image-nemogym` (and
   `scan-image-cpu-nemogym` if there is a CPU image) pass without new
   `scan-ignore` entries, or with entries justified as for the other families.
   These targets exist once `nemogym` is registered in `steps/eval/Makefile`
   (see §3).
4. **SLURM build test** — the family's `skypilot/test-data/slurm-templated`
   build test passes (as the other families do).

## 6. Open questions for maintainers

1. `browsecomp-plus` has no Gym benchmark. Keep it on NeMo-Skills, drop it,
   or add a Gym benchmark for it?
2. Should #451's agentic step and this family share one image? If so, which
   agent and sandbox defaults does the shared image carry?
3. Python 3.13: confirm option A (separate 3.13 venv in the image, on a
   uv-managed 3.13 interpreter installed at build time) vs B
   (bump base to 3.13). vLLM 0.33.0 already supports 3.13
   (`requires_python >=3.11,<3.15`, abi3 wheel); the `==3.12.*` in
   `images/base/vllm/pyproject.toml` is a repo convention. B means a new base
   tag and relocking the vLLM env and core for 3.13 — scoped to the nemogym
   family's base only, or shared (which touches every eval family).
4. How much of Gym's per-server env sprawl to ship — one venv per needed
   server, or a smaller shared venv where versions allow? (Counts in upstream
   facts above.)
5. `bigcodebench` grading details: which sandbox provider is canonical on the
   SLURM environment (enroot vs apptainer)?
6. Whether `birdbench` and `ifbench` stay as separate families or move into
   `nemogym` — they have Gym counterparts (`birdbench`, `ifbench`).

## 7. Risks

- Gym `main` is far ahead of its last release (see upstream facts); pinning a
  commit tracks upstream churn with no stability guarantee.
- Per-server envs (see upstream facts for counts) are large to vendor and
  cache; image size and build time will grow.
- Python 3.13 in a 3.12 base image (option A) adds two-Python operational
  complexity; option B avoids it but needs a new base tag and a 3.13 relock
  of the vLLM env and core. vLLM 0.33.0 itself already supports 3.13.
- Score parity may not hold exactly — prompts, grading and sandbox
  differences can shift numbers even when the benchmark name matches.
- Sandbox on the SLURM environment (enroot/apptainer) needs validation for
  every code-execution benchmark.
