# Environment templates

These are **templates**, not environments. Each `<name>/environment.yaml` here describes a kind
of cluster, with every site-specific value (hosts, partitions, accounts, paths) a `$${KEY}`
placeholder. A developer renders them from their own **parameter files** into their home space,
where builds use them as `space://home/environments/<name>`. The site's values never enter this
repo.

| Template | URI after rendering | Also copied beside it |
|---|---|---|
| `skypilot-slurm/` | `space://home/environments/skypilot-slurm` | — |
| `skypilot-lsf/` | `space://home/environments/skypilot-lsf` | `steps/` (the environment's own steps) |

Each template directory holds:

- `environment.yaml`: the template.
- `example-parameters.yaml`: every key the template takes, with a fake value and a comment.
- anything else (e.g. `steps/`): copied as is beside the rendered `environment.yaml`.

## Setting up a clone

1. **Write a parameter file per template you need**, in a directory of your own, named after
   the template: `<dir>/skypilot-slurm.yaml` fills `skypilot-slurm/environment.yaml`, and so on.
   Start from the template's `example-parameters.yaml`. Keep the directory out of this repo, for
   example in a private repo: the files name your hosts, users and paths. Secrets are only named
   in them (for example the space secret holding an SSH key), never given. IBM developers: BlueVela's are in granite.build.internal's
   `configurations/parameters/environments/`.
2. **Render them**, from the repo root:

   ```bash
   make templated-envs ENV_PARAMS_DIR=<dir>
   ```

   For each template with a parameter file, this writes
   `$GB_HOME/configurations/assets/home/environments/<name>/environment.yaml` (plus the template
   directory's other contents beside it, but not `example-parameters.yaml`). `$GB_HOME` is
   `$GB_HOME_DIR`, or `~/.granite.build`, made absolute the way gbserver does: a leading `~` is
   expanded, and a relative `GB_HOME_DIR` is taken against the current directory. A template
   without a parameter file is skipped, and a parameter file without a template is reported. It
   is safe to re-run, and you should, after editing a parameter file or pulling a change to a
   template.
3. **Define the secrets** the parameter files name (for example the SSH key secret) in the space
   you run builds in. See
   [Secrets in `cluster_ssh_configs`](../../../docs/environments/skypilot-slurm.md#secrets-in-cluster_ssh_configs).

## How builds find them

A space reaches the rendered environments through the base `file://$GB_HOME/configurations/assets`.
gbserver expands the `$GB_HOME` token, and only that token, and skips the base while its
directory doesn't exist (see
[The `$GB_HOME` token in `base_uris`](../../../docs/spaces/README.md#the-gb_home-token-in-base_uris)).
Where the base sits in a space's list decides whether a rendered environment can shadow a
committed one:

| Space | `$GB_HOME` base position | Effect |
|---|---|---|
| `configurations/spaces/local` (build tests, recipes) | last, after `configurations/assets` | adds URIs, never shadows a committed environment |
| the space `make space` renders for a step's own build tests | last | the same |

The GB home holds only assets, not a space of its own. `gbserver standalone` serves
`configurations/spaces/local` by default, so `space://home/environments/<name>` resolves to your
rendered environment from build tests, recipes and `gbserver standalone` alike. The token works only in a local (`file://`) space:
a git- or db-backed space, or `gbserver space-snapshot`, refuses it.

The eval recipes don't name the URI themselves. Their `ENVIRONMENT_URI` is
`{{ space.variables.SKYPILOT_SLURM_ENVIRONMENT_URI }}`. `configurations/spaces/local` sets it
to `space://home/environments/skypilot-slurm`, so you don't change anything. A shared space sets
the variable to its own environment, and `--param ENVIRONMENT_URI=<uri>` overrides it for one
build.

## Moving an existing home

Before #886 the GB home kept the rendered environments in `$GB_HOME/local-space/overlay/` and
the standalone space in `$GB_HOME/local-space/space.yaml`. Nothing reads that directory now.
The setup scripts (`make templated-envs`, `scripts/render-env.sh`, the granite-switch AWS
`setup-local-space.sh`) move it for you before they render, and report each step on lines
starting `migrate:`:

- Each file under `overlay/` moves to the same path under `$GB_HOME/configurations/assets/`. A
  file the new layout already has wins, and the old copy is removed. The render that follows
  rewrites the environments anyway. An environment at a path this checkout also ships (one
  you rendered with `--path` to override a shipped environment) gets a warning: the spaces
  list the GB home's assets last, so the shipped one is used.
- A `space.yaml` that a setup script wrote is moved to `$GB_HOME/local-space.space.yaml.pre-886`,
  and none is written in its place: the GB home has no space of its own any more. Copy any
  variables you added to it into the space you run, then delete it. A `space.yaml` you wrote
  yourself is kept, and the script says so, with a warning if it still lists the old overlay.
- `local-space/` is removed once it's empty. If anything is left, the script lists it.

A gbserver started with `--space-dir ~/.granite.build/local-space` must be restarted as plain
`gbserver standalone`, whose default space reads `$GB_HOME/configurations/assets`.

## Running the build tests on them

The build tests that use these environments skip until the environment is rendered, saying to
run `make templated-envs` (`requires_templated_env` in `test/libgbtest/templated_envs.py`). The
check runs at test setup, against the `GB_HOME_DIR` the build will use. They also skip on the
SPS CI/CD hosts, which have no cluster credentials. Today these are the BlueVela tests: the
`slurm_bluevela/` and `lsf_bluevela/` integration tests under
`test/integration/ibm/buildrunner/skypilot/`, and the step tests under
`steps/**/test/slurm-bluevela*/`, `steps/**/test/lsf/` and nemo-rl's `test/slurm-sft/`. See
[docs/testing](../../../docs/testing/README.md#tests-on-templated-environments).

The SLURM tests name no site values: the `skypilot-slurm` template renders `variables:`
(`GPU_PARTITION`, `CPU_PARTITION` and `GPU_TYPE`, from your parameter file), and their
`build.yaml` files use `zone: "{{ environment.variables.CPU_PARTITION }}"` for a CPU-only target
and `accelerators: "{{ environment.variables.GPU_TYPE }}:<count>"` for a GPU one (see
[Environment variables](../../../docs/environments/README.md#environment-variables)). So they
run on any site's rendering of the template. The LSF tests still set BlueVela's queue, cluster
and GPU model (ibm-granite/granite.build#876).

## Changing a rendered environment

Edit the parameter file and re-run `make templated-envs`; don't edit the rendered copy, which the
next render overwrites. To try a change for one build test, copy the rendered `environment.yaml`
next to the test's `build.yaml` and use `environment_uri: file:.` (see
[Custom test environments](../../../steps/README.md#custom-test-environments)). Don't commit that
copy: it holds your site's values.

## Adding a template

Add a directory `<name>/` with:
- `environment.yaml`, in the gb CLI's build.yaml parameter syntax: `$${KEY}` values and
  `<% %>` blocks, rendered under StrictUndefined, so a missing key is an error. gbserver's own
  `{{ }}` / `{% %}` templates pass through.
- `example-parameters.yaml`, with every key.

Any other files the environment needs beside its `environment.yaml` go in the same directory.
The unit tests render every template with its example parameters
(`test/libgbtest/site_template.py`).
