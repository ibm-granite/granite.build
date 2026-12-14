# hf-export — development notes

User-facing documentation is [USAGE.md](USAGE.md), which `make publish-step` copies to the
released step as its `README.md`.

A generic step: it packages one `checkpoint-N` of any HF Trainer / accelerate run, so it
lives under `steps/aux/` rather than with the training collection that first needed it.
It was `space://steps/distill/hf-export` until it moved here.

## Layout

| | What it is |
|---|---|
| `step-template.yaml` | the step; `image_id` is filled from the Makefile's image |
| `Dockerfile`, `requirements.in`, `requirements.lock` | the step's own CPU image (no torch) |
| `src/export_hf_model.py` | the workload |
| `src/hf_export_state/` | the resume gate (`.step-done.json`), copied from the distillation package so this step imports nothing from `steps/train/distill` |
| `test/test_step_template.py` | template contract tests |
| `test/test_export_hf_model.py` | the workload's unit tests |
| `test-data/chatml_granite_42_generation.jinja` | the real chat template the thinking-policy tests run against |

## Resume compatibility with the old URI

`hf_export_state/step_state.py` refuses a `.step-done.json` written under a different step
name. `export_state.STEP_NAME` therefore stays `distill-hf-export`: it names the record on
disk, not the step, and changing it would turn every export made before the move into a
refusal. `test_step_template.py::TestResumeCompatibility` pins both that name and the marker
schema shared with `steps/train/distill/src/.../step_state.py`.

## Three fixes made when the step was first ported

- **The original SkyPilot launcher used `image:`, not `image_id:`.** That is not a key the
  provisioner reads, so the task would have had no image at all. A test asserts `image_id` is
  present and `image` is absent.
- **The original test suite errored on collection when run alone.** It inserted only
  `src/` on `sys.path` while `export_hf_model.py` imported the distillation package at module
  scope. Now the gate ships in `src/`, and `conftest.py` adds `src/`.
- **`REAL_TEMPLATE` reached for a `templates/` directory** that does not exist here. The
  template is vendored into `test-data/` instead.

## Tests

```bash
make test                          # contract + unit tests, no cluster needed
```

### SLURM build test

`test/slurm-templated/test_skypilot_slurm_templated_hf_export.py` runs the full
train → export pipeline on the SLURM cluster, via the templated `skypilot-slurm`
environment. Three things gate it: `requires_templated_env("skypilot-slurm")` skips it
unless that environment is rendered in the GB home (`make templated-envs`, see
`configurations/templates/environments/`); `RUNNING_IN_CICD=true` always skips it; and
this Makefile defaults `STEP_PYTEST_MARK_EXPR ?= not ibm`, so a plain `make test`
stays offline even where the environment is rendered. Opt in with
`make test STEP_PYTEST_MARK_EXPR=` (runs everything), or run only the cluster
test with `make test STEP_PYTEST_MARK_EXPR=ibm`. `PYTEST_ARGS` can still narrow
the run (e.g. `-k ...`) without dropping the filter; an explicit `-m` in
`PYTEST_ARGS` replaces it, because pytest keeps the last `-m` it sees.

### LSF build test (work in progress)

`test/lsf/test_skypilot_lsf_hf_export.py` is kept as work in progress alongside the
SLURM build test above, which is the tested path. SkyPilot-LSF support was removed
from the SkyPilot environment in #942 and no LSF cluster is available, so it cannot
run today (it skips unless a `skypilot-lsf` templated environment is rendered and
`GB_STEP_BLUEVELA_BUILD` is set).

## Image and publishing

```bash
make lock                                  # after editing requirements.in
make scan-lock                             # osv-scanner on requirements.lock; no build needed
make image scan-image IMAGE_VERSION=<v>    # build, then scan-lock + trivy on the built image
make image publish-image IMAGE_VERSION=<v> # build, scan, push quay.io/granitebuild/steps/aux/hf-export:<v>
make publish-step IMAGE_VERSION=<v>        # write configurations/.../steps/aux/hf-export
```

Bump `IMAGE_VERSION` in the Makefile with each image change; `publish-image` refuses to
overwrite an existing tag.

`publish-image` runs `scan-lock` and `scan-image` first and pushes only if both pass, so an
unscanned tag is never pushed (`SKIP_SCAN=true` skips them). The gate is the one the
distillation images use (`steps/train/distill/Makefile`): it fails on a fixable vulnerability
at `SCAN_SEVERITY` (default `HIGH`) or above, and on a fixable one with no score. Both
scanners run as containers pinned by digest (osv-scanner, and trivy 0.76.2); trivy's database
is cached under `SCAN_CACHE`. Before the gate, trivy prints a report of every `HIGH` and
above finding, fixed or not. Accepted findings go in [`scan-ignore`](scan-ignore), one id per
line with the reason, the issue that removes it and an expiry; both scanners read it. Neither
the Makefile nor `scan-ignore` is published, so changing them needs no `make publish-step`.

`scan-image` scans whatever image is tagged `$(IMAGE_REF)` in local storage. Because
`IMAGE_VERSION` is pinned, a local `make image` takes the published tag's name; to scan the
published image instead, pull it first:

```bash
podman pull quay.io/granitebuild/steps/aux/hf-export:<IMAGE_VERSION> && make scan-image
```
