# Environment templates

These are **templates**, not environments. Each `<name>/environment.yaml` here describes a kind
of cluster, with every site-specific value (hosts, partitions, accounts, paths) a `$${KEY}`
placeholder. A developer renders them from their own **parameter files** into their GB home's assets,
where builds use them as `space://home/environments/<name>`. The site's values never enter this
repo.

| Template | URI after rendering | Also copied beside it |
|---|---|---|
| `skypilot-slurm/` | `space://home/environments/skypilot-slurm` | — |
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
   in them (for example the space secret holding an SSH key), never given.
2. **Render them**, from the repo root:

   ```bash
   make templated-envs ENV_PARAMS_DIR=<dir>
   # the same as: gb environment render-templates --local --env-params-dir <dir>
   ```

   No server is involved. For each template with a parameter file, this renders it (as
   `gb environment generate` does: a missing key is named, and the result is checked as an
   environment) and writes
   `$GB_HOME/configurations/assets/home/environments/<name>/environment.yaml` (plus the template
   directory's other contents beside it, but not `example-parameters.yaml`). `$GB_HOME` is
   `$GB_HOME_DIR`, or `~/.granite.build`, made absolute the way gbserver does: a leading `~` is
   expanded, and a relative `GB_HOME_DIR` is taken against the current directory. A template
   without a parameter file is skipped, and a parameter file without a template is reported. If
   any template doesn't render, nothing is written. It is safe to re-run, and you should, after
   editing a parameter file or pulling a change to a template. Add `--dry-run` to render and
   check without writing.
3. **Define the secrets** the parameter files name (for example the SSH key secret) in the space
   you run builds in. See
   [Secrets in `cluster_ssh_configs`](../../../docs/environments/skypilot-slurm.md#secrets-in-cluster_ssh_configs).
   The native `lsf` template's `SSH_KEY_SECRET` must be a secret: unlike the SkyPilot
   templates, it has no key-file option.

## Shared or db-backed spaces

`make templated-envs` serves **local** spaces only: the `$GB_HOME` base it writes through works
only in a space loaded from a `file://` directory. To put the rendered environments into one
space on a gbserver, a shared or db-backed one included, render them and create them there:

```bash
gb environment render-templates --remote --space <space> --env-params-dir <dir> [--context <ctx>]
```

Each becomes `space://environments/<name>` in that space, replacing an earlier one. The server
is the CLI context's (`--context`, `GB_CONTEXT`, `GBSERVER_HOST`, or `current-context`), and
creating needs space admin. A git-backed space is refused: commit the rendered environment to
its repository instead. The command then names the space variables to point at the results,
for example `SKYPILOT_SLURM_ENVIRONMENT_URI: space://environments/skypilot-slurm` (set them in
the space's `space.yaml`; no API sets them). A template's other files (e.g. `steps/`) are not
uploaded.

For one environment, render it and create it yourself:

```bash
gb environment generate -f my-template.yaml --param-file <site> -o ~/my-env.yaml
gb environment create --local -f ~/my-env.yaml --path skypilot-local/mine   # space://home/environments/skypilot-local/mine
gb environment create --remote --space <space> -f ~/my-env.yaml --path mine  # space://environments/mine
```

A build then names it with `--param ENVIRONMENT_URI=<uri>` (or a parameter-file line).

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
`make templated-envs` no longer moves it: it warns while the old directory is there. Move it
yourself, as below. The granite-switch AWS `setup-local-space.sh` still moves it for you before
it renders, and these steps describe what it does. Each step is reported on a line starting
`migrate:`, plus a `warning:` line for a shadowed environment:

- Each file and symlink under `overlay/` moves to the same path under
  `$GB_HOME/configurations/assets/`. Where the new layout already has that path, an identical
  old copy is removed, and a differing one is kept beside it as `<path>.pre-886` and named, so
  no edit is lost. A symlinked `overlay/` (kept in a private repo, say) is moved as the link
  itself, to `configurations/assets`, when that doesn't exist yet. Otherwise it is refused,
  and you move its contents yourself.
- An environment at a path this checkout also ships (one you rendered with `--path` to
  override a shipped environment) gets a `warning:`. The spaces list the GB home's assets
  last, so the shipped one is used. Render yours under another path, such as
  `environments/skypilot-local/<name>`.
- `space.yaml` is moved to `$GB_HOME/local-space.space.yaml.pre-886` when a setup script
  wrote it (its first line says so) and it lists the old overlay. None is written in its
  place: the GB home has no space of its own any more. Copy any variables you added to it into
  the space you run, then delete it. Any other `space.yaml` is kept, and the script says so,
  with a warning if it still lists the old overlay.
- `local-space/` is removed once it's empty. If anything is left (a kept `space.yaml`, say),
  the script lists it, and reports the old layout again on every run until you move or
  remove what is left.

A failed move stops the script, with a `migrate:` line naming the file, and leaves the rest of
`local-space/` in place.

A gbserver started with `--space-dir ~/.granite.build/local-space` must be restarted as plain
`gbserver standalone`, whose default space reads `$GB_HOME/configurations/assets`.

Two cases the scripts can't see, which you fix by hand:

- **A space kept elsewhere** (in another repo, say) that lists `file://$GB_HOME/local-space/overlay`
  as a base: change that base to `file://$GB_HOME/configurations/assets`. A missing `file://`
  base is skipped without a message, so until then builds fail later, on an environment
  "not found".
- **A home space written with `--space-dir X`** (`X/overlay/`, `X/space.yaml`): move the
  contents of `X/overlay/` into `$GB_HOME/configurations/assets/`, then remove `X`.

## Running the build tests on them

The build tests that use these environments skip until the environment is rendered, saying to
run `make templated-envs` (`requires_templated_env` in `test/libgbtest/templated_envs.py`). The
check runs at test setup, against the `GB_HOME_DIR` the build will use. They also skip on the
CI/CD hosts, which have no cluster credentials. Today these are the real-cluster tests: the
`skypilot_slurm_templated/` integration tests under
`test/integration/buildrunner/`, the native-LSF test
`test/integration/buildrunner/lsf/` (the builtin `command` step on the `lsf` template), and
the step tests under
`steps/**/test/slurm-templated*/`, `steps/**/test/lsf/` and nemo-rl's `test/slurm-sft/`. See
[docs/testing](../../../docs/testing/README.md#tests-on-templated-environments).

The SLURM tests name no site values: the `skypilot-slurm` template renders `variables:`
(`GPU_PARTITION`, `CPU_PARTITION` and `GPU_TYPE`, from your parameter file), and their
`build.yaml` files use `zone: "{{ environment.variables.CPU_PARTITION }}"` for a CPU-only target
and `accelerators: "{{ environment.variables.GPU_TYPE }}:<count>"` for a GPU one (see
[Environment variables](../../../docs/environments/README.md#environment-variables)). So they
run on any site's rendering of the template. The native-LSF test names none either: its queue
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
