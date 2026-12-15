# openinstruct-rl (SkyPilot): development

> **Using this step?** See [USAGE.md](USAGE.md) for how to reference and configure
> `openinstruct-rl` in a `build.yaml`. This file covers how the step is built,
> tested and published, and why it is shaped the way it is.

A reusable GRPO step: upstream Open-Instruct `grpo_fast.py` (v0.3.0), single node,
DeepSpeed learners and vLLM engines on the same node. It is a custom-image step,
the sibling of [openinstruct-sft](../../openinstruct-sft/skypilot/README.md): the same
Open-Instruct pin, bases and security pins, except that this image keeps vLLM. It is
referenced as `space://steps/train/openinstruct-rl`. Its build test runs on IBM
BlueVela SLURM. The rm-server and code-server steps (`steps/serve/`) run from this
image too. The framework it follows is described in
[steps/README.md](../../../README.md).

## Layout

```
Makefile              STEP_NAME, REGISTRY, IMAGE_VERSION; common.mk; scan-image
Dockerfile            the image (see Image)
scan-ignore           advisories the scan gate accepts, scoped and dated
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

The security pins on top of `uv sync --frozen` are openinstruct-sft's;
`test/test_dockerfile.py` holds the two lists equal, and the bases and the
Open-Instruct commit too. Bump both steps together.

Ray's vendored `aiohttp` copy (the runtime-env agent's) is deleted, as in the SFT
image. GRPO does start Ray, so the agent imports the venv's `aiohttp` 3.13.4. The
build test is what proves that works.

## Patches

Each patch is a small Python script that edits one upstream file and fails the image
build if its anchor is not found exactly once.

| Patch | File | What |
|---|---|---|
| `grpo_no_abbrev.py` | `grpo_fast.py` | Builds the parser with `allow_abbrev=False`, so `args: {learning_rat: ...}` fails instead of setting `learning_rate`. |
| `rm_reward.py` | `ground_truth_utils.py` | Adds the `general_rm` and `general_identity_rm` verifiers (USAGE.md, "Reward-model rewards"). `build_all_verifiers` registers every direct `VerifierFunction` subclass, so the classes only need to be defined before it. |
| `chat_template_file.py` | `dataset_transformation.py` | openinstruct-sft's patch, byte for byte: `--chat_template_name` may name a template file. |
| `code_auth.py` | `ground_truth_utils.py` | `CodeVerifier` sends `Authorization: Bearer <token>`, read from the file `CODE_API_TOKEN_FILE` names (set by the run script from the `code_token_file` input). The file is read in `__init__`, so a bad one fails the run at start-up; upstream would score every refused request 0 with a warning. Applied after `rm_reward.py`. |

The reward-model verifiers take the place of the fork's `general` and
`general_identity` rewards. Left out, on purpose: thinking-mode rewards, the n-gram
repetition penalty, the temperature schedule, and the fork's loss-mode, entropy and
iterator options. Upstream's own GRPO options cover what the recipes need.

`test/test_grpo_patches.py` applies each patch to an upstream stand-in and runs the
result. `test/test_grpo_flags_in_image.py` checks the real patched files and the
step-owned flags inside the image:

```bash
podman run --rm --platform linux/amd64 --entrypoint bash \
  -v "$PWD/steps/train/openinstruct-rl/skypilot:/step:ro" <IMAGE_REF> \
  -c 'python -m pytest -p no:cacheprovider /step/test/test_grpo_flags_in_image.py'
```

## Scanning

`make scan-image` is the gate to pass before `make publish-image`:

- trivy (pinned image, `trivy-ignore.py` turns `scan-ignore` into its ignore file)
  over the saved image;
- osv-scanner (pinned image) over the venv's Python packages (`uv pip freeze` out of
  the image), gated by `steps/train/distill/images/osv-gate.py`.

Both fail on a fixable CRITICAL that `scan-ignore` does not list for that package. The
trivy run also prints the HIGH and CRITICAL table, fixed and unfixed, for the PR.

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

Result for `oi-v0.3.0-1`: not built or scanned yet.

## Bumping IMAGE_VERSION

`IMAGE_VERSION` (`oi-v0.3.0-1`) is a stable version, as in openinstruct-sft. Bump the
suffix when the Dockerfile, `patches/` or `src/` changes, and the prefix with the
Open-Instruct pin. After a bump: build, scan, publish the image, then
`make publish-step`.

## Publishing the image

```bash
make -C steps/train/openinstruct-rl/skypilot image scan-image
make -C steps/train/openinstruct-rl/skypilot publish-image
sh steps/scripts/registry-tag-status.sh quay.io/granitebuild/steps/train/openinstruct-rl/skypilot:oi-v0.3.0-1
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
| `test_rm_server.py` | The rm-server app with a fake scorer. |
| `test_code_auth_patch.py` | `code_auth.py` on a stand-in CodeVerifier: the token is sent, a wrong or missing one is refused by a local server, a bad token file fails at construction, and each anchor's loss fails the build. |
| `test_openinstruct_rl_finalize.py` | The finalize is openinstruct-sft's, renamed. |
| `test_dockerfile.py` | Digest pins, the shared pin and security pins, every patch applied, the scan-ignore scope. |
| `test_exemplar_build.py` | Every build.yaml this step ships renders through the template's validation. |
| `test_grpo_flags_in_image.py` | In the image only (skips elsewhere): the step-owned flags against grpo_fast's dataclasses, the patches, the vLLM version. |
| `slurm-templated/` | The build test: 2 GPUs, SmolLM2-135M-Instruct on `allenai/RLVR-GSM`, 4 steps, rungs at 2 and 4. |

The build test is `extended`: run it with `make test TESTS=test/slurm-templated`.
Never run this directory without `-m "not extended"` by hand.
