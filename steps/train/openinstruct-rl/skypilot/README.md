# openinstruct-rl (SkyPilot): development

> **Using this step?** See [USAGE.md](USAGE.md) for how to reference and configure
> `openinstruct-rl` in a `build.yaml`. This file covers how the step is built,
> tested and published, and why it is shaped the way it is.

A reusable GRPO step: upstream Open-Instruct `grpo_fast.py` (v0.3.0), single node,
DeepSpeed learners and vLLM engines on the same node. It is a custom-image step,
the sibling of [openinstruct-sft](../../openinstruct-sft/skypilot/README.md): the same
Open-Instruct pin, bases and security pins, except that this image keeps vLLM. It is
referenced as `space://steps/train/openinstruct-rl`. Its build test runs on a
SLURM site. The rm-server and code-server steps (`steps/serve/`) run from this
image too. The framework it follows is described in
[steps/README.md](../../../README.md).

## Layout

```
Makefile              STEP_NAME, REGISTRY, IMAGE_VERSION; common.mk; scan-image
Dockerfile            the image (see Image)
scan-ignore           advisories the scan gate accepts, scoped and dated
scan-baseline         the HIGH backlog the HIGH gate accepts (make scan-baseline)
requirements-overrides.{in,txt}  the security pins, and their hashed compiled form
patches/              build-time edits to upstream files (see Patches)
src/
  openinstruct_rl_setup.sh     setup: the image is the one the step expects
  openinstruct_rl_guard.sh     setup and run: staged paths and bound URLs
  openinstruct_rl_run.sh       run: GPU split, data, grpo_fast, rungs, markers
  openinstruct_rl_data.py      the dataset converter (native and fork rows)
  openinstruct_rl_finalize.py  openinstruct-sft's finalize, renamed (a test holds it)
  rm_server.py                 the rm-server step's FastAPI app
macros/validate.j2    the render-time checks setup: and run: share
step-template.yaml    the step
test/                 unit and render tests; slurm-templated/ build test
test-data/            build.yaml + parameters.yaml (the exemplar); slurm-templated/
```

The shell lives in `src/`, with values passed as argv from the template, for the
reasons openinstruct-sft's README gives ("Why the shell lives in src/").

## Image

`Dockerfile` is openinstruct-sft's, with three differences:

1. **vLLM stays.** grpo_fast runs vLLM's engine in-process inside Ray actors and
   syncs the learners' weights into it over NCCL, so the learner and the engine
   need one interpreter. A separate vLLM venv (as the eval images use for
   `vllm serve`) does not work here. vLLM 0.19.1 is the lock's. Every vLLM from 0.20
   on needs torch 2.11, which would replace the locked torch 2.10 and flash-attn
   training stack. See Scanning for its one CRITICAL advisory.
2. **No clearml.** The step runs grpo_fast without experiment tracking.
3. **Its own patches** (below), and `src/` copied to `/opt/openinstruct-rl/`.

The security pins on top of `uv sync --frozen` are openinstruct-sft's, without
clearml: `requirements-overrides.in`, compiled by `make overrides` into the hashed
`requirements-overrides.txt` and installed with `--no-deps --require-hashes` (from
`oi-v0.3.0-7`; openinstruct-sft's README, Image, says how the file is compiled).
`test/test_dockerfile.py` holds the two `.in` files equal (but for clearml), and the
bases and the Open-Instruct commit too. Bump both steps together.

Ray's runtime-env agent vendors `aiohttp` and its dependencies (`yarl`, `multidict`,
`propcache` and more) in `thirdparty_files`, first on its `sys.path`; the image
deletes all of them, so the agent imports the venv's `aiohttp` 3.14.4 stack. GRPO
starts Ray, and deleting only `aiohttp` (as the SFT image, which never starts Ray,
does) left the vendored `yarl` 1.22.0 in front of `aiohttp` 3.14.4, which needs
1.25.1: the agent failed to import and the raylet died at start
(`oi-v0.3.0-7-rc1`). `test_grpo_flags_in_image.py` starts Ray and runs a task.

## Patches

Each patch is a small Python script that edits one upstream file and fails the image
build if its anchor is not found exactly once.

| Patch | File | What |
|---|---|---|
| `grpo_no_abbrev.py` | `grpo_fast.py` | Builds the parser with `allow_abbrev=False`, so `args: {learning_rat: ...}` fails instead of setting `learning_rate`. |
| `rm_reward.py` | `ground_truth_utils.py` | Adds the `general_rm` and `general_identity_rm` verifiers (USAGE.md, "Reward-model rewards"). `build_all_verifiers` registers every direct `VerifierFunction` subclass, so the classes only need to be defined before it. They send `Authorization: Bearer <token>`, read in `__init__` from the file `RM_API_TOKEN_FILE` names (set by the run script from the `rm_token_file` input), so a bad file fails the run at start-up. |
| `chat_template_file.py` | `dataset_transformation.py` | openinstruct-sft's patch, byte for byte: `--chat_template_name` may name a template file. |
| `code_auth.py` | `ground_truth_utils.py` | `CodeVerifier` sends `Authorization: Bearer <token>`, read from the file `CODE_API_TOKEN_FILE` names (set by the run script from the `code_token_file` input). The file is read in `__init__`, so a bad one fails the run at start-up; upstream would score every refused request 0 with a warning. Applied after `rm_reward.py`. |

The reward-model verifiers take the place of the fork's `general` and
`general_identity` rewards. Left out, on purpose: thinking-mode rewards, the n-gram
repetition penalty, the temperature schedule, and the fork's loss-mode, entropy and
iterator options. Upstream's own GRPO options cover what the recipes need.

`test/test_grpo_patches.py` applies each patch to an upstream stand-in and runs the
result. `test/test_grpo_flags_in_image.py` checks the real patched files and the
step-owned flags inside the image:

The image has no uv, so its `uv pip check` runs the Dockerfile's uv stage, mounted:

```bash
UV=ghcr.io/astral-sh/uv:0.13.5@sha256:32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff
podman pull "$UV"
podman run --rm --platform linux/amd64 --security-opt label=disable --entrypoint bash \
  --mount type=image,source="$UV",destination=/opt/gb-uv \
  -v "$PWD/steps/train/openinstruct-rl/skypilot:/step:ro" <IMAGE_REF> \
  -c 'PATH=/opt/gb-uv:$PATH python -m pytest -p no:cacheprovider /step/test/test_grpo_flags_in_image.py'
```

## Scanning

`make scan-image` is the gate to pass before `make publish-image`:

- trivy (pinned image, `trivy-ignore.py` turns `scan-ignore` into its ignore file)
  over the saved image;
- osv-scanner (pinned image) over the venv's Python packages (listed out of the image
  by `steps/train/shared/venv_freeze.py`, run with the venv's python), gated by
  `steps/train/distill/images/osv-gate.py`.

Both fail on a fixable CRITICAL that `scan-ignore` does not list for that package, and
on a fixable advisory not yet scored (trivy's UNKNOWN), which fails closed. The trivy
run also prints the HIGH and CRITICAL table, fixed and unfixed, for the PR.

CI does not run `make scan-image`: run it by hand on the built image before
`make publish-image`. trivy and osv-scanner read their vulnerability databases at
scan time, so the same image can fail a later scan once a new advisory is published
or rescored; a failure with no code change is a new finding, not a regression.

**`wandb-core` is deleted.** wandb bundles a Go binary, `wandb/bin/wandb-core`. The
first scan of `oi-v0.3.0-1` (2026-12-15) failed on eight fixable, unscored findings in
it, against the Go stdlib 1.27.4 and `golang.org/x/net` v0.63.0 it links:
CVE-2026-97044, -97047 (in both), -97048, -97049, -97050 and -97053 (stdlib only).
wandb 0.31.3, the newest release, links the same versions. Nothing in this image runs
the binary. wandb starts it only from `wandb.init` or `wandb.login` in a tracking
mode; grpo_fast calls those only under `--with_tracking`, which the step sets false
and refuses in `args`; and the step exports `WANDB_MODE=disabled`, whose no-op run
needs no binary. So the install layer deletes it, rather than listing eight advisories
in `scan-ignore`. An accidental start would fail loudly (`WandbCoreNotAvailableError`)
rather than track silently. `test_dockerfile.py` checks the deletion;
`test_grpo_flags_in_image.py` checks, in the image, that the binary is gone, that a
disabled run works without it, and that every `wandb.init`/`wandb.login` call in
grpo_fast.py sits under `with_tracking`, so a pin bump that changes this fails there.
Restore the binary only with a wandb whose `wandb-core` scans clean.

**GitPython is 3.2.1** (openinstruct-sft has it from `oi-v0.3.0-14`). The second
scan (2026-12-15) passed trivy and failed osv-gate on GHSA-gq48-pqfc-9p58
(CVE-2026-110860): GitHub rates it MODERATE, OSV has no score yet, and an unscored
advisory with a fix fails closed. It is fixed in 3.2.0, which carries another
(GHSA-83vg-56qc-22m7); 3.2.1 has none. Nothing in the image requires GitPython (wandb
0.31.2 dropped it; upstream's lock keeps it), so the bump changes no code path.

**The HIGH gate** and **`litellm` 1.100.4** (both from `oi-v0.3.0-7`), with
`aiohttp` 3.14.4 and `cryptography` 50.0.0, are openinstruct-sft's; its README's Scanning section describes them. grpo_fast loads
litellm at import (`ground_truth_utils` imports the rubric helpers, which call it), so `test_grpo_flags_in_image.py` must pass on the
new image before it is published.

`scan-ignore` holds one advisory, under all three of its ids (trivy reports
the CVE; osv and quay report the GHSA or the PYSEC id):

- **GHSA-94f4-hr76-p5j6 / CVE-2026-48746 / PYSEC-2026-226**, in `vllm` 0.19.1
  (CRITICAL, fixed in 0.22.0): an authentication bypass in vLLM's OpenAI-compatible
  HTTP server. That server is not reachable here. grpo_fast calls vLLM's engine
  in-process, and nothing in the image starts the server (the rm-server serves its
  own app, the code-server upstream's `code_utils.api`). The entry is scoped to
  `pkg:pypi/vllm@0.19.1`. It expires 2027-06-30, or sooner, when the Open-Instruct
  pin moves to a lock with vllm 0.22.0 or later.

OSV lists 91 advisories for vllm 0.19.1, many of them HIGH. The gate is CRITICAL.
An advisory without a CVSS score that has a fix fails the gate closed (osv-gate's
rule). Review any such advisory and add it to `scan-ignore` with its reason, or fix
it. Do not widen the gate.

When quay cannot scan a pushed tag, the OSV run above stands in for it.

Result for `oi-v0.3.0-1` (2026-12-15, the third build): `make scan-image` passed,
trivy and osv-gate both, with the vllm advisory above the only one accepted. The
HIGH findings are not gated; the scan lists them. `test_grpo_flags_in_image.py`
passed in the image (11 tests). Quay's scan of the pushed tag (2026-12-15):
2 CRITICAL, both the accepted vllm advisory (GHSA-94f4-hr76-p5j6 / PYSEC-2026-226).
Of its 5 Unknown, the virtualenv ones are OSV HIGHs. vllm's PYSEC-2026-3408 is in the
Anthropic-compatible router of the API server nothing here starts. `starlette`
0.50.0's PYSEC-2026-161 (GHSA-86qp-5c8j-p5mr, MODERATE) affects checks on
`request.url.path`; the code-server's token check reads the raw `scope["path"]`.

Result for `oi-v0.3.0-2` (2026-12-15; `src/` only: the run script passes the
converted dataset's directory, not the file): `make scan-image` passed, trivy and
osv-gate both. OSV over the venv's 316 packages: 214 advisory groups (1 CRITICAL,
99 HIGH, 82 MEDIUM, 32 LOW), none fixable at CRITICAL outside scan-ignore; the one
CRITICAL is the accepted vllm advisory. `test_grpo_flags_in_image.py` passed in the
image (12 tests).

Result for `oi-v0.3.0-3` (2026-12-15; adds the `libxcb1` system package, which
opencv-python-headless needs when vLLM imports cv2): `make scan-image` passed,
trivy and osv-gate both. The OSV findings are `-2`'s, unchanged: 214 advisory
groups (1 CRITICAL, 99 HIGH, 82 MEDIUM, 32 LOW), the one CRITICAL the accepted vllm
advisory. `test_grpo_flags_in_image.py` passed in the image (13 tests, the new cv2
check included).

Result for `oi-v0.3.0-4` (2026-12-16; `src/` only: the run script sets upstream's
vLLM and Ray environment for grpo_fast, and refuses a base model whose pad token
grpo_fast would place outside the embeddings): `make scan-image` passed, trivy and
osv-gate both. The OSV findings are `-3`'s, unchanged: 214 advisory groups
(1 CRITICAL, 99 HIGH, 82 MEDIUM, 32 LOW), the one CRITICAL the accepted vllm
advisory. The slurm-templated build test passed on this tag.

Result for `oi-v0.3.0-5` (2026-12-16; `src/` only: the converter ends every prompt
of two or more messages with an empty assistant reply, which grpo_fast drops, so
a `[system, user]` prompt keeps its question): `make scan-image` passed. The OSV
findings are `-4`'s, unchanged: 214 advisory groups (1 CRITICAL, 99 HIGH,
82 MEDIUM, 32 LOW), the one CRITICAL the accepted vllm advisory.

Result for `oi-v0.3.0-6` (2026-12-16; adds NLTK's punkt, punkt_tab and words data,
from a fixed nltk_data commit with each zip's sha256 checked, for the IFEval
verifier): `make scan-image` passed. The OSV findings are `-5`'s, unchanged:
214 advisory groups (1 CRITICAL, 99 HIGH, 82 MEDIUM, 32 LOW), the one CRITICAL
the accepted vllm advisory. The data files are not Python packages, so OSV's
count is unchanged. `test_grpo_flags_in_image.py` passed in the image (14 tests,
the new NLTK check included).

Result for `oi-v0.3.0-7`: pending (hashed overrides, `litellm` 1.100.4, `aiohttp`
3.14.4, `cryptography` 50.0.0, the
`opentelemetry` set wandb requires, the HIGH gate, the rm-server's bearer token,
the GPU split check, the converter's split matching and the rung watcher's TERM
fix).

## Bumping IMAGE_VERSION

`IMAGE_VERSION` (`oi-v0.3.0-7`) is a stable version, as in openinstruct-sft. Bump the
suffix when the Dockerfile, `patches/` or `src/` changes, and the prefix with the
Open-Instruct pin. After a bump: build, scan, publish the image, then
`make publish-step`.

## Publishing the image

```bash
make -C steps/train/openinstruct-rl/skypilot image scan-image
make -C steps/train/openinstruct-rl/skypilot publish-image
sh steps/scripts/registry-tag-status.sh quay.io/granitebuild/steps/train/openinstruct-rl/skypilot:oi-v0.3.0-7
make -C steps/train/openinstruct-rl/skypilot publish-step check-published
```

The repository must be public (SkyPilot pulls anonymously). `publish-step` refuses
until the tag exists on the registry.

## Tests

```bash
.venv/bin/python -m pytest -m "not extended" steps/train/openinstruct-rl/skypilot/test
```

| Test | Covers |
|---|---|
| `test_skypilot_train_openinstruct_rl_render.py` | The template under gbserver's strict renderer: every refusal, the argv each script gets. |
| `test_openinstruct_rl_run_sh.py` | The run script with a fake `grpo_fast.py`: the GPU split, conversion, launch argv and env, rungs mid-run, the swap and the markers. |
| `test_openinstruct_rl_data.py` | The converter, native and fork rows. |
| `test_openinstruct_rl_guard_sh.py` | The guard's refusals. |
| `test_grpo_patches.py` | Each patch, applied to an upstream stand-in and run. The RM verifiers run against a local HTTP server. |
| `test_rm_server.py` | The rm-server app with a fake scorer, and its bearer-token check. |
| `test_code_auth_patch.py` | `code_auth.py` on a stand-in CodeVerifier: the token is sent, a wrong or missing one is refused by a local server, a bad token file fails at construction, and each anchor's loss fails the build. |
| `test_openinstruct_rl_finalize.py` | The finalize is openinstruct-sft's, renamed. |
| `test_dockerfile.py` | Digest pins, the shared pin and security pins, every patch applied, the scan-ignore scope. |
| `test_exemplar_build.py` | Every build.yaml this step ships renders through the template's validation. |
| `test_grpo_flags_in_image.py` | In the image only (skips elsewhere): the step-owned flags against grpo_fast's dataclasses, the patches, the vLLM version, every override installed, `ground_truth_utils` (and so litellm) importing, Ray starting and running a task with nothing vendored in its agent, and `uv pip check` reporting nothing but the deliberate departures (open-instruct's own pins the `.in` moves past, upstream's `override-dependencies`). |
| `slurm-templated/` | The build test: 2 GPUs, granite-4.0-1b on `allenai/RLVR-GSM`, 4 steps, rungs at 2 and 4. |

The build test is `extended`: run it with `make test TESTS=test/slurm-templated`.
Never run this directory without `-m "not extended"` by hand.
