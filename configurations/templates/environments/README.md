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
   `$GB_HOME/local-space/overlay/home/environments/<name>/environment.yaml` (plus the template
   directory's other contents beside it), where `$GB_HOME` is `$GB_HOME_DIR`, or
   `~/.granite.build`. A template without a parameter file is skipped, and a parameter file
   without a template is reported. It is safe to re-run after editing a parameter file.
3. **Define the secrets** the parameter files name (for example the SSH key secret) in the space
   you run builds in. See
   [Secrets in `cluster_ssh_configs`](../../../docs/environments/skypilot-slurm.md#secrets-in-cluster_ssh_configs).

## How builds find them

The public space, `configurations/spaces/local`, lists `file://$GB_HOME/local-space/overlay` as
its last base (gbserver expands the `$GB_HOME` token), and so does the space `make space`
renders for a step's own build tests. So `space://home/environments/<name>` resolves to your
rendered environment, from build tests, recipes and `gbserver standalone` alike. Until you render
one, its URI is unresolvable, and the build tests on it skip, saying to run
`make templated-envs`.

## Adding a template

Add a directory `<name>/` with:
- `environment.yaml`, in the gb CLI's build.yaml parameter syntax: `$${KEY}` values and
  `<% %>` blocks, rendered under StrictUndefined, so a missing key is an error. gbserver's own
  `{{ }}` / `{% %}` templates pass through.
- `example-parameters.yaml`, with every key.

Any other files the environment needs beside its `environment.yaml` go in the same directory.
The unit tests render every template with its example parameters
(`test/libgbtest/site_template.py`).
