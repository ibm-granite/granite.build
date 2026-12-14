# data-prep — development notes

User-facing documentation is [USAGE.md](USAGE.md), which `make publish-step` copies to the
released step as its `README.md`.

## What is ours and what is upstream

| | Where | Change it where? |
|---|---|---|
| `step-template.yaml` | here | here |
| `src/prep_corpus.py`, `src/merge_shards.py` | here, near-verbatim ports (they carry the 88 tests) | **upstream**, then re-sync |
| `test/test_step_template.py` | here | here |
| `test/test_prep_corpus.py` | here, a near-verbatim port (upstream revision recorded in its header) | **upstream**, then re-sync |
| `gb_steps_post_training.distillation` | `steps/train/distill/src` (see `VENDORED.md`), baked into the image | there, then rebuild the image |

`merge_shards.py` imports `prep_corpus` by flat name, so the two ship together; a test asserts it.

## Source delivery

The package and this step's `src/` are baked into the shared CPU image under `$DISTILL_HOME`
(`/opt/distill`); nothing is cloned or mounted at launch.

## Tests

```bash
make test                                                   # contract tests + 88 ported upstream tests
```

`test/conftest.py` puts the in-repo `steps/train/distill/src` on `sys.path`, so no external
checkout is needed.

### SLURM build test

`test/slurm-templated/test_skypilot_slurm_templated_distill_corpus_prep.py` runs the
corpus prep end to end on the SLURM cluster (a real tokenizer from an upstream align
artifact, conversations rendered and filtered, the corpus registered as the train
JSONL), via the templated `skypilot-slurm` environment. Three things gate it:
`requires_templated_env("skypilot-slurm")` skips it unless that environment is
rendered in the GB home (`make templated-envs`, see
`configurations/templates/environments/`); `RUNNING_IN_CICD=true` always skips it; and
this Makefile defaults `STEP_PYTEST_MARK_EXPR ?= not ibm`, so a plain `make test`
stays offline even where the environment is rendered. Opt in with
`make test STEP_PYTEST_MARK_EXPR=` (runs everything), or run only the cluster
test with `make test STEP_PYTEST_MARK_EXPR=ibm`. `PYTEST_ARGS` can still narrow
the run (e.g. `-k ...`) without dropping the filter; an explicit `-m` in
`PYTEST_ARGS` replaces it, because pytest keeps the last `-m` it sees.

### LSF build test (work in progress)

`test/lsf/test_skypilot_lsf_distill_corpus_prep.py` is kept as work in progress
alongside the SLURM build test above, which is the tested path. SkyPilot-LSF
support was removed from the SkyPilot environment in #942 and no LSF cluster is
available, so it cannot run today (it skips unless a `skypilot-lsf` templated
environment is rendered and `GB_STEP_BLUEVELA_BUILD` is set).

## Publishing

```bash
make space && make test && make publish-step && make check-published
```

Publishes to `configurations/assets/environments/skypilot/steps/train/distill/data-prep/`; the
step gates itself with `subtypes: [lsf, slurm]`.
