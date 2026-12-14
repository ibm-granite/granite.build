# logit-distill — authoring notes

User-facing documentation is in [USAGE.md](USAGE.md), which `make publish-step`
publishes as the asset's `README.md`. This file is for people changing the step.

## Why the config is rendered by a Python script

`src/render_gold_config.py`, not a heredoc in `run:`. Jinja works in `run:` (see
`openinstruct-rl`), so this is about which mistakes stay silent, and the trainer
has three requirements that corrupt a run without erroring:

1. `learning_rate` / `min_lr` must be YAML **floats**. PyYAML reads a bare
   `1e-05` as a string, which crashes min_lr handling partway into a run.
   `yaml.safe_dump` of a real float makes that structural.
2. Booleans must be lower-case. `safe_dump` does it by construction; a template
   emits `True` unless every site remembers `| lower`.
3. The six on-policy keys must appear **only** when `vllm_num_servers > 0` — one
   testable branch here, versus `{% if %}` inside a quoted heredoc inside a YAML
   literal block. This is also the seam the on-policy phase reopens.

Dumping with the library the trainer parses with means a config that renders is a
config the trainer can read. `test/test_render_gold_config.py` covers each rule.

## What is deliberately not ported

The ansible path's launcher scripts. The provisioner (SLURM's
`sbatch`/`srun`/pyxis) already does job submission and container
import/creation.
The step reimplements only the inner logic: pick a role, render the config,
start `accelerate`. It reads SkyPilot's own generic topology vars
(`SKYPILOT_NODE_RANK` / `SKYPILOT_NUM_NODES` / `SKYPILOT_NODE_IPS` /
`SKYPILOT_NUM_GPUS_PER_NODE`) rather than provisioner-specific
`RANK`/`TOTAL_NODES`/`MASTER_ADDR`/`MASTER_PORT`, so the run script needs no
`{% if %}` branching on the provisioner it runs under — see the
step-template.yaml header comment for why (and why that's the house
convention here, not a shortcut).

Consequences worth keeping in mind:

- `run:` executes on **every** node with that node's own rank, so anything that
  must happen once is guarded by `[ "$NODE_RANK" = "0" ]`. The artifact marker in
  particular: the executor streams all nodes into one driver log, so an unguarded
  marker registers N artifacts.
- `MASTER_PORT` has no SkyPilot-generic equivalent, so it's derived by
  offsetting a base port by a job id mod 1000, using
  `SKYPILOT_INTERNAL_JOB_ID`, which is generic.
- The node count is read from the allocation, never from a build parameter, so the
  checkpoint path cannot claim a topology the run did not have.

## Adding a hyperparameter

Add it in three places, in this order: `config.gold_config` in
`step-template.yaml` (with a comment saying why a non-obvious default is what it
is), an argument in `render_gold_config.py`, and a flag in the `run:` block's
renderer invocation. A test in `test/test_render_gold_config.py` if the value has
a failure mode worse than "wrong number".

## Running the tests

```shell
# Safe everywhere — contract + unit tests only, never submits a cluster job
# (the Makefile defaults STEP_PYTEST_MARK_EXPR ?= not ibm):
make -C steps/train/distill/logit-distill/skypilot test
# Also runs the SLURM build test when the skypilot-slurm environment is rendered (see below):
make -C steps/train/distill/logit-distill/skypilot test STEP_PYTEST_MARK_EXPR=
```

What actually gates the SLURM build test (`skypilot/test/slurm-templated/`, marked
`ibm`, `extended` and `skypilot_integration`): `requires_templated_env("skypilot-slurm")`
skips it unless that templated environment is rendered in the GB home
(`make templated-envs`), and it is always skipped on CI (`RUNNING_IN_CICD=true`).
The markers gate nothing on their own — `common.mk`'s `test` target passes no
`-m` of its own unless the step sets `STEP_PYTEST_MARK_EXPR`, so they filter
only when `-m` reaches pytest. The consequence: on a machine
where `skypilot-slurm` IS rendered, the SLURM build test would submit a real
two-node job (up to buildtest.yaml's 180-minute timeout), so this step's Makefile
defaults `STEP_PYTEST_MARK_EXPR ?= not ibm` — a plain `make test` never submits
it. Run `make test STEP_PYTEST_MARK_EXPR=` to opt in to the cluster run, or
`make test STEP_PYTEST_MARK_EXPR=ibm` to run only the cluster test.
`PYTEST_ARGS` can still narrow the run (`-k ...`) without dropping the filter;
an explicit `-m` there replaces it, because pytest keeps the last `-m` it sees.

LSF build test (`skypilot/test/lsf/`) is kept as work in progress alongside the SLURM
build test above, which is the tested path. SkyPilot-LSF support was removed from the
SkyPilot environment in #942 and no LSF cluster is available, so it cannot run today
(it skips unless a `skypilot-lsf` templated environment is rendered, `GB_STEP_BLUEVELA_BUILD=1`
is set, and the login node is reachable over SSH).
