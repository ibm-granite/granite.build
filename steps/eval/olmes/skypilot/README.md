# olmes (SkyPilot)

Scores a checkpoint on upstream [OLMES](https://github.com/allenai/olmes) tasks
and task suites (Apache-2.0, baked into the image at a pinned commit), through
the granite-evals **olmes** family's one generic benchmark, `olmes`. The model
is served by vLLM in the job; OLMES's own `run_eval` drives it over the
OpenAI API (through litellm) and grades inside the run. `options` names the
task:

```yaml
steps:
  - step_uri: space://steps/eval/olmes
    config:
      benchmark: olmes
      options: "task=gsm_symbolic::olmo3"
```

The code is the vendored granite-evals runtime (`steps/eval/src`) plus this
family's bridge (`steps/eval/olmes/src/olmes.py`), baked into this family's
image by `Dockerfile.gpu` one directory up (built by `steps/eval/Makefile`),
which also carries the patched OLMES tree in its own hash-locked venv
(`olmes/extras.sh`) and the toolchains MultiPL-E's programs run with. Nothing
is built from this step at run time.

See USAGE.md (published as the step's README) for the config, the options and
the data licenses. Development notes:

- `make unit-tests` runs the template contract tests (every family's template
  must share one config contract; `test/test_step_template.py`).
- The bridge's tests are in `steps/eval/olmes/tests/` (`make -C steps/eval
  test-src`); `test_real_side_venv_*` run OLMES itself and need
  `GRANITE_OLMES_HOME` pointing at an `olmes/extras.sh` install.
- `test/slurm-templated/` is the BlueVela SLURM build test (extended suite).
