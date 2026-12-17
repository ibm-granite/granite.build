# teacher-divergence — development notes

User-facing documentation is [USAGE.md](USAGE.md), which `make publish-step` copies to the
released step as its `README.md`.

## What is ours and what is upstream

| | Where | Change it where? |
|---|---|---|
| `step-template.yaml` | here | here |
| `src/run-eval.sh` | here, a near-verbatim port | **upstream**, then re-sync |
| `test/test_step_template.py` | here | here |
| `test/test_divergence.py` | here, a near-verbatim port (upstream revision recorded in its header) | **upstream**, then re-sync |
| `gb_steps_post_training.distillation` (`run_divergence`, `eval_state`) | `steps/train/distill/src` (see `VENDORED.md`), baked into the image | there, then rebuild the image |

## One upstream bug the port fixed

Upstream printed the `eval_metrics` marker **twice**: once from `run-eval.sh`'s
`publish_artifacts()` (called on both the success and SKIP paths) and again from the
step-template after the script returned. That would register two `NEWARTIFACT` events for one
id. The port keeps the script's marker — it is the one that also fires on the resume path — and
drops the template's. Tests assert both halves: the script prints it, the template does not.

## The monitor is overridden

`log_retrieval.mode` is `periodic`, not the library default `on_completion`, for the same reason
`logit-distill` overrides it: a teacher forward pass over 256 samples is not a seconds-long job,
and `on_completion` surfaces nothing until the end — so a stalled run looks identical to a slow
one. Both intervals stay recipe-overridable.

## Source delivery

The package and this step's `src/` are baked into the shared GPU image under `$DISTILL_HOME`
(`/opt/distill`); nothing is cloned or mounted at launch.

## Tests

```bash
make test                                                   # contract + 21 ported tests (10 skip without torch)
```

`test/conftest.py` puts the in-repo `steps/train/distill/src` on `sys.path`, so no external
checkout is needed.

Ten of the ported tests need torch and skip without it. That is upstream's design, not an
oversight: the metric arithmetic is worth testing against real tensors, and the image that has
torch is the cluster's, not CI's.

### SLURM build test

`test/slurm-templated/test_skypilot_slurm_templated_distill_eval.py` runs the full
align → dataset-jsonl → corpus → eval-transfer-baseline pipeline on the SLURM cluster, via the templated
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

## Publishing

```bash
make space && make test && make publish-step && make check-published
```
