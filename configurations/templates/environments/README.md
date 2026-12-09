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
| `lsf/` | `space://home/environments/lsf` (native `type: Lsf`, see [docs/environments/lsf.md](../../../docs/environments/lsf.md)). **Work in progress:** not yet verified on an LSF cluster (ibm-granite/granite.build#916) | — |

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
   `$GB_HOME/local-space/overlay/home/environments/<name>/environment.yaml` (plus the template
   directory's other contents beside it, but not `example-parameters.yaml`). `$GB_HOME` is
   `$GB_HOME_DIR`, or `~/.granite.build`, made absolute the way gbserver does: a leading `~` is
   expanded, and a relative `GB_HOME_DIR` is taken against the current directory. A template
   without a parameter file is skipped, and a parameter file without a template is reported. It
   is safe to re-run, and you should, after editing a parameter file or pulling a change to a
   template.
3. **Define the secrets** the parameter files name (for example the SSH key secret) in the space
   you run builds in. See
   [Secrets in `cluster_ssh_configs`](../../../docs/environments/skypilot-slurm.md#secrets-in-cluster_ssh_configs).
   The native `lsf` template's `SSH_KEY_SECRET` must be a secret: unlike the SkyPilot
   templates, it has no key-file option.

## How builds find them

A space reaches the rendered environments through the base `file://$GB_HOME/local-space/overlay`.
gbserver expands the `$GB_HOME` token, and only that token, and skips the base while its
directory doesn't exist (see
[The `$GB_HOME` token in `base_uris`](../../../docs/spaces/README.md#the-gb_home-token-in-base_uris)).
Where the base sits in a space's list decides whether a rendered environment can shadow a
committed one:

| Space | Overlay position | Effect |
|---|---|---|
| `configurations/spaces/local` (build tests, recipes) | last, after `configurations/assets` | adds URIs, never shadows a committed environment |
| the space `make space` renders for a step's own build tests | last | the same |
| the standalone space `scripts/setup-local-space.sh` writes (`$GB_HOME/local-space/space.yaml`) | first | your environments win |

So `space://home/environments/<name>` resolves to your rendered environment from build tests,
recipes and `gbserver standalone` alike. The token works only in a local (`file://`) space:
a git- or db-backed space, or `gbserver space-snapshot`, refuses it.

The eval recipes don't name the URI themselves. Their `ENVIRONMENT_URI` is
`{{ space.variables.SKYPILOT_SLURM_ENVIRONMENT_URI }}`. `configurations/spaces/local` and the
standalone space `scripts/setup-local-space.sh` writes both set it to
`space://home/environments/skypilot-slurm`, so you don't change anything. A shared space sets
the variable to its own environment, and `--param ENVIRONMENT_URI=<uri>` overrides it for one
build.

## Running the build tests on them

The build tests that use these environments skip until the environment is rendered, saying to
run `make templated-envs` (`requires_templated_env` in `test/libgbtest/templated_envs.py`). The
check runs at test setup, against the `GB_HOME_DIR` the build will use. They also skip on the
SPS CI/CD hosts, which have no cluster credentials. Today these are the BlueVela tests: the
`slurm_bluevela/` and `lsf_bluevela/` integration tests under
`test/integration/ibm/buildrunner/skypilot/`, the native-LSF test
`test/integration/ibm/buildrunner/lsf/` (the builtin `command` step on the `lsf` template), and
the step tests under
`steps/**/test/slurm-bluevela*/`, `steps/**/test/lsf/` and nemo-rl's `test/slurm-sft/`. See
[docs/testing](../../../docs/testing/README.md#tests-on-templated-environments).

The SLURM tests name no site values: the `skypilot-slurm` template renders `variables:`
(`GPU_PARTITION`, `CPU_PARTITION` and `GPU_TYPE`, from your parameter file), and their
`build.yaml` files use `zone: "{{ environment.variables.CPU_PARTITION }}"` for a CPU-only target
and `accelerators: "{{ environment.variables.GPU_TYPE }}:<count>"` for a GPU one (see
[Environment variables](../../../docs/environments/README.md#environment-variables)). So they
run on any site's rendering of the template. The SkyPilot-LSF tests still set BlueVela's queue,
cluster and GPU model (ibm-granite/granite.build#876). The native-LSF test names none: its queue
and group come from the `lsf` environment's `config.lsf.bsub`, and the template also renders
`QUEUE` and `GPU_MODEL` as `variables:` for tests that need them.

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
