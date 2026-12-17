# tokenizer-align — development notes

User-facing documentation is [USAGE.md](USAGE.md), which `make publish-step` copies to the
released step as its `README.md`. This file is for people changing the step.

## What is ours and what is upstream

| | Where it lives | Change it where? |
|---|---|---|
| `step-template.yaml` | here | here |
| `src/run-align.sh` | here, a near-verbatim port | **upstream**, then re-sync |
| `test/test_step_template.py` | here | here |
| `test/test_build_overlay.py` | here, a near-verbatim port (upstream revision recorded in its header) | **upstream**, then re-sync |
| `gb_steps_post_training.distillation` (the actual work) | `steps/train/distill/src` (see `VENDORED.md`), baked into the image | there, then rebuild the image |

Ported files carry a header marking them as ported; keep them near-verbatim so a
re-sync stays a three-way merge. Behaviour changes belong upstream.

The shared package exists in this repo once, at `steps/train/distill/src`, and every distill
step uses that one copy from the image (`$DISTILL_HOME/src`): its `tokenizer_identity` module
writes a guard whose reader is the trainer in that same package, and a second copy is how the
two halves drift apart.

## Non-image step

There is no `Dockerfile` here, so `steps/common.mk` auto-detects a non-image step
(`STEP_USES_IMAGE := $(if $(wildcard $(DOCKERFILE)),true,false)`), `IMAGE_REF` is empty, and
`image` / `publish-image` become no-ops. `make all` reduces to `make space`. The step runs in
the shared distillation CPU image built by `steps/train/distill/Makefile`.

The image is named literally in the template rather than as `${IMAGE_REF}`. Its contents were
measured on a cluster run rather than assumed: python 3.12.14, torch 2.8.0+cu128, transformers 5.8.0,
tokenizers 0.22.1, safetensors 0.7.0, datasets 4.4.1, trl 0.26.2, deepspeed 0.17.5, accelerate
1.12.0, numpy 2.2.6, vllm 0.11.0, liger_kernel, pyyaml 6.0.3. **`clearml` and `wandb` are
absent** — they are imported lazily and only when a tracking project is configured, so tracking
must stay off.

## Two traps encoded in the template

- **`${#VAR}` opens a Jinja comment.** The renderer does not override `comment_start_string`, so
  it stays the default `{#`. A build.yaml carrying `${#TOKEN}` fails validation with
  "Missing end of comment tag" and nothing naming the real cause. Use `printf %s "$V" | wc -c`.
- **`[ -n "$X" ] && echo …` as the last statement of an if-body aborts the run.** The launcher
  prefixes `set -eu`, and that compound returns 1 when `X` is empty.
  `steps/train/distill/logit-distill/skypilot/step-template.yaml:219` still carries this latent bug; a test here
  asserts this step does not.

## Publishing

```bash
make space          # render the Space; cheap, offline
make test           # space + pytest
make publish-step   # -> configurations/assets/environments/skypilot/steps/train/distill/tokenizer-align/
make check-published
```

`publish-step` writes to `configurations/assets/environments/skypilot/steps/`, which
`skypilot/steps/` serves to every skypilot environment below it; the step gates itself
to SLURM with `environment_configs.Skypilot.subtypes: [slurm]`.

## Tests

```bash
make test                                                   # contract tests + 39 ported upstream tests (test_build_overlay.py)
```

`conftest.py` puts the in-repo `steps/train/distill/src` on `sys.path`, so the ported suite
runs with no external checkout.

The contract tests read the template and `src/run-align.sh` directly and assert, among other
things, that every declared artifact id is actually printed (and vice versa), that booleans are
rendered as `--flag`/`--no-flag` pairs rather than `--flag {{ value }}`, and that every flag the
template passes is one the script parses.

### SLURM build test

`test/slurm-templated/test_skypilot_slurm_templated_distill_tokenizer_align.py`
exercises the tokenizer retag on the SLURM cluster, via the templated
`skypilot-slurm` environment. Four things gate it:
`requires_templated_env("skypilot-slurm")` skips it unless that environment is
rendered in the GB home (`make templated-envs`, see
`configurations/templates/environments/`); `RUNNING_IN_CICD=true` always skips it;
this Makefile defaults `STEP_PYTEST_MARK_EXPR ?= not templated_cluster`, so a plain `make test`
stays offline even where the environment is rendered; and the class is
`@extended_testing_only` (the `extended` marker), so the repo's quick and PR
selections deselect it (`-m "... and not extended"`) — it runs in the extended
suite (`make extended-tests` at the repo root) or under an explicit `-m` that
leaves `extended` in. Opt in with
`make test STEP_PYTEST_MARK_EXPR=` (runs everything), or run only the cluster
test with `make test STEP_PYTEST_MARK_EXPR=templated_cluster`. `PYTEST_ARGS` can still narrow
the run (e.g. `-k ...`) without dropping the filter; an explicit `-m` in
`PYTEST_ARGS` replaces it, because pytest keeps the last `-m` it sees.

Its fixture mounts the ``granite_4_role_generation.jinja`` template (the only
copy, in ``test-data/``) at launch via ``file_mounts`` so the real retag can
run under ``require_chatml: false``: the fixture names the source as
``__GBTEST_REPO_ROOT__/steps/train/distill/tokenizer-align/skypilot/test-data/granite_4_role_generation.jinja``,
the harness (``libgbtest.buildrunner.buildtest._run_build_test`` via
``libgbtest.fixture_render``) replaces the placeholder with the repo root before
the build runs, and the SkyPilot launcher rsyncs it to the relative
``gbtest/chat_template.jinja`` (``_remap_relative_dest`` into
``$GB_BUILD_WORKDIR``, visible inside the Pyxis container). That path is what
``align_config.chat_template`` names. Images carry no model-specific template;
see that docstring for why. The six SLURM-templated fixtures — this one, the
four in ``steps/train/distill/{data-prep,student-sft,teacher-divergence,
logit-distill}``, and ``steps/aux/hf-export`` — share the one file.
