# Environments

> **Audience:** operators configuring `environment.yaml`, and step authors who need to know
> which compute backend a step runs on. For how `space://steps/<name>` URIs route to an impl,
> see [step-resolution.md](step-resolution.md).

An **environment** is the compute backend a build target runs on. Each target in a `build.yaml`
names an `environment_uri` (e.g. `space://environments/bash`); that points at
an environment asset whose `environment.yaml` declares the environment **type**, its credentials and
behaviour, and the asset stores reachable from it. The `space://` URI is resolved through the active
space's `base_uris` — see [Spaces and `space.yaml`](../spaces/README.md).

This page covers the framework common to **all** environment types — the `environment.yaml` schema,
asset stores, the shared `step.yaml` launcher/monitor structure, the `event_configs` log-parsing
schema, and the common `config:` fields. Each environment type then has its own page covering only
what is unique to it.

## Compute-endpoint map

Every compute endpoint gbserver can run a step on, and the page that documents it:

| Compute endpoint | `type:` | Reached via | Page |
|------------------|---------|-------------|------|
| Local OS process | `Bash` | direct | [bash.md](bash.md) |
| Local container (Docker / Podman) | `Docker` | direct | [docker.md](docker.md) |
| Kubernetes / OpenShift | `K8s` | direct (Helm + AppWrapper) | [k8s.md](k8s.md) |
| IBM LSF cluster | `Lsf` | direct (`bsub` over SSH) | [lsf.md](lsf.md) |
| RunPod GPU pods | `Runpod` | direct (RunPod API) | [runpod.md](runpod.md) |
| **SkyPilot** (multi-cloud) | `Skypilot` | per-step `sky.launch()` | [skypilot.md](skypilot.md) |
| &nbsp;&nbsp;↳ SLURM | `Skypilot` | `default_cloud: slurm` | [skypilot-slurm.md](skypilot-slurm.md) |
| &nbsp;&nbsp;↳ Kubernetes | `Skypilot` | `default_cloud: kubernetes` | [skypilot-kubernetes.md](skypilot-kubernetes.md) |
| &nbsp;&nbsp;↳ AWS | `Skypilot` | `default_cloud: aws` | [skypilot-aws.md](skypilot-aws.md) |

Kubernetes is reachable **two ways**: natively via Helm/AppWrapper ([k8s.md](k8s.md)) or through
SkyPilot ([skypilot-kubernetes.md](skypilot-kubernetes.md)). Pick the native type when you want
gbserver's first-class lifecycle (AppWrapper retries, RabbitMQ event streaming); pick SkyPilot when
you want one environment definition that can target several clouds with a uniform launcher. LSF is
reached through the native `Lsf` type ([lsf.md](lsf.md)).

SkyPilot can in principle target additional clouds (GCP, Azure, Lambda, …); only the three above are
documented in depth here.

## How environments work

The base class is [`Environment`](../../src/gbserver/environment/environment.py); each type is a
subclass in [`src/gbserver/environment/`](../../src/gbserver/environment/) (`bash.py`, `docker.py`,
`k8s.py`, `lsf.py`, `runpod.py`, `skypilot.py`). Types are discovered dynamically: the filename,
capitalized, is the class name and the `type:` value (`bash.py` → `Bash`). See
[architecture/environment-classes.md](../architecture/environment-classes.md) for the internals.

A step runs through a small lifecycle the environment implements as suffixed methods —
`setup_<suffix>()`, `launch_<suffix>()`, `monitor_<suffix>()`, `cleanup_<suffix>()`. The step's
`step.yaml` `environment_configs` section (below) selects which launcher and monitors to use per
environment type.

## Templated environments

Some environments are site-specific: they name a cluster's hosts, partitions, accounts and
paths. Instead of committing them, the repo ships **templates** in
[`configurations/templates/environments/`](../../configurations/templates/environments/README.md).
Each developer renders their own environments from **parameter files they provide**, into their
GB home's assets (`$GB_HOME/configurations/assets`):

```bash
make templated-envs ENV_PARAMS_DIR=<dir>     # <dir>/<name>.yaml fills templates/environments/<name>/
```

| Template | URI | What it describes |
|---|---|---|
| [`skypilot-slurm/`](../../configurations/templates/environments/skypilot-slurm/environment.yaml) | `space://home/environments/skypilot-slurm` | A SkyPilot-on-SLURM cluster |
| [`lsf/`](../../configurations/templates/environments/lsf/environment.yaml) | `space://home/environments/lsf` | A native LSF cluster (`type: Lsf`, see [lsf.md](lsf.md)); work in progress, not yet verified on a cluster (ibm-granite/granite.build#916) |

The rendered environments go into `$GB_HOME/configurations/assets/`, which the in-repo spaces reach
through a `file://$GB_HOME/configurations/assets` base (see
[The `$GB_HOME` token in `base_uris`](../spaces/README.md#the-gb_home-token-in-base_uris)). Until
an environment is rendered its URI is unresolvable, and the build tests on it skip.

**How to set them up, how builds find them, and how the tests use them:** see
[Environment templates](../../configurations/templates/environments/README.md), the one place
this is described. Recipes that run on these environments take any remaining site values
from their `parameters.yaml`, so you can override them with `--param-file`
(ibm-granite/granite.build#876).

## `environment.yaml` — common top-level structure

```yaml
name: <string>          # Human-readable name (informational).
type: <string>          # Environment class to instantiate: Bash, Docker, K8s, Lsf, Runpod, Skypilot.
subtype: <string>       # Optional: distinguishes envs of the same type (see below).
variables:              # Optional: string values build files reference (see below).
  <NAME>: <string>
config:                 # Environment-type-specific config — see the per-type page.
  ...
assetstores:            # Asset stores accessible from this environment (see below).
  - store_uri: <uri>
    pull:
      - mode: <mode>
        config: {}
    push:
      - mode: <mode>
        config: {}
```

`name`, `type`, `subtype`, `variables` and `assetstores` are the fields the shared schema
([`EnvironmentConfig`](../../src/gbserver/types/environmentconfig.py)) defines; everything under
`config:` is a free-form dict interpreted by the environment class. The per-type pages document each
type's `config:` block.

An environment's identity is its **path** in the space,
`environments/<path>/environment.yaml`, referenced as
`environment_uri: space://environments/<path>`; `name:` is informational.
A space also inherits the environments of its `space.yaml` `base_uris`: the
first base that has `environments/<path>` wins.

### Creating environments (`gb environment`)

An environment that holds your own resource ids (a file-system id, a region, an
AMI) is best written from a **template**: an `environment.yaml` whose values
are parameters in the build.yaml syntax (`$${NAME}`, see
[Layering parameter files](../builds/build-yaml-reference.md#layering-parameter-files)).
`gb environment generate` fills them in, with `environment-parameters.yaml`
next to the template as the base layer, then each `--param-file`, then
`--param`. It runs locally, refuses a parameter without a value, and validates
the result:

```bash
gb environment generate -f my-template.yaml --param FS_ID=fs-0123 -o my-env.yaml
gb environment create --local -f my-env.yaml --path skypilot-local/my-env    # your GB home
gb environment create --remote --space <space> -f my-env.yaml --path skypilot-local/my-env  # space admin
gb environment list --all
gb environment describe --path skypilot-local/my-env
gb environment remove --path skypilot-local/my-env
```

`create` takes a target. **`--local`** writes your GB home's assets directly, with no server:
the environment is `space://home/environments/<path>` for every local space that lists
`file://$GB_HOME/configurations/assets` (as `configurations/spaces/local` does).
**`--remote --space <name>`** creates it in that space through gbserver, as
`space://environments/<path>`, on the server of the CLI context (`--context`, `GB_CONTEXT`,
`GBSERVER_HOST` or `current-context`). For the shipped environment templates,
`gb environment render-templates` renders and creates them all at once; see
[Environment templates](../../configurations/templates/environments/README.md).

Templating works as in a build.yaml: list and map values, `<% for %>` and
`<% if %>` blocks, and `| default(...)`. A parameter is missing only if the
render needs it, so one under `| default(...)` or in a false `<% if %>` is
optional. Keys a parameters file holds that the template does not use are
ignored, so one site file can feed both `gb environment generate` and
`gb build start --param-file`. A later layer replaces a top-level key whole:
lists and maps are not merged.

Parameters are filled in comments too, so a template's comments must not use
the `$${...}` syntax, and values in `{ ... }` flow mappings must not hold a
parameter (its `}` would end the mapping).

`create --remote`, `remove`, `list` and `describe` go through gbserver and edit
the space itself, never its `base_uris`:

* **`file://` spaces** (e.g. `gbserver standalone --space-dir <dir>`): the file
  is written under the directory, mode 600.
* **`db://spaces/<name>` spaces** (the space stored in the gb_spaces table):
  the stored snapshot is edited and marked as edited in place. Re-taking it
  with `gbserver space-snapshot` drops those edits (it warns), so commit an
  environment you want to keep to the space repository.
* **Git-backed spaces** are not supported: commit the environment to the
  space repository.

`create` refuses a path already in use in the space (unless `--force`), a
`name:` another environment of the space has, a path nested in or around
another environment of the space (resolution would become ambiguous), and a
path inside an inherited environment (it would hide it). Overriding an
inherited environment at the very same path is allowed, with a warning. See the
[`gb` CLI reference](../cli/gb-cli-reference.md#environment--compute-environments).

### Environment variables

An environment may define `variables:`, string values that a build's step `config` references
as `{{ environment.variables.NAME }}`, the way `{{ space.variables.NAME }}` works for a space.
Use them for site values, such as a partition or a GPU model, so one build file runs on any
environment that defines the same names:

```yaml
# environment.yaml
variables:
  CPU_PARTITION: "cpu"
  GPU_TYPE: "A100"
```

```yaml
# build.yaml: two targets on that environment
targets:
  prepare:                  # CPU-only: the environment's CPU partition
    environment_uri: space://home/environments/skypilot-slurm
    steps:
      - step_uri: space://steps/command
        config:
          launcher_config:
            resources:
              zone: "{{ environment.variables.CPU_PARTITION }}"
  train:                    # GPU: no zone, so the environment's default (GPU) partition
    environment_uri: space://home/environments/skypilot-slurm
    steps:
      - step_uri: space://steps/command
        config:
          launcher_config:
            resources:
              accelerators: "{{ environment.variables.GPU_TYPE }}:2"
```

- **Where they apply:** string values in a step's `config` (build.yaml and step.yaml), rendered
  when the step is prepared, including `launcher_config`. Not URIs (`environment_uri`, inputs,
  outputs), and not the environment's own `config:` block.
- **Values are strings.** A value is substituted into the string that references it, so
  `"{{ environment.variables.GPU_TYPE }}:2"` becomes `"A100:2"`.
- **Their values count toward reuse.** A target's reuse hash includes the value of every
  environment variable its steps reference, in build.yaml or step.yaml. Changing one in the
  environment re-runs those targets instead of reusing a result made with the old value.
- **An undefined name is an error.** A step config that references a name the target's
  environment doesn't define fails the target before it launches, naming the variable, the
  environment and the names it does define. References in `{% … %}` tags count too: a
  lenient render would read an undefined name in `{% if environment.variables.X %}` as
  false and silently take the other branch. A reference with its own fallback,
  `{{ environment.variables.ZONE | default('cpu') }}`, or one tested with `is defined`, is
  not checked: an environment without `ZONE` gets `cpu`. (Other unknown names in step `config` are left as
  written; see the
  [build.yaml specification](../builds/build-yaml-specification.md#jinja-templates---).)

### Per-step-type config defaults (`config.steps.<type>`)

`config:` may carry an optional `steps:` map that sets **per-step-type defaults** for top-level step
`config` keys. This lets a single environment steer different step types differently — without editing
any `build.yaml` — for **any** environment class (Bash, Docker, K8s, Lsf, Skypilot, …); it is not
specific to one type.

Each key under `steps:` is a **step-type slug** — the *last path segment* of the step URI. So
`space://steps/hfpull` is `hfpull`, `space://steps/hfpush` is `hfpush`, `space://steps/command` is
`command`, and so on. Its value is a small map of top-level `config` keys applied only to steps of that
type.

> **Slugs resolve within this environment.** A slug names a step type **relative to the environment
> this `environment.yaml` belongs to** — it is not a global identifier. The same last-path-segment
> slug can name different step implementations in different environment families (e.g. `hfpull`
> exists under `builtins/steps/{k8s,lsf,skypilot}/`, and step names such as `hello` recur
> across families). Because `config.steps` is scoped to one environment, such reuse is unambiguous
> here: a slug matches only the step of that type resolved for *this* environment, so a multi-backend
> space's like-named steps in other environments are never affected by this map.

```yaml
config:
  cluster: slurm-docker
  zone: normal            # env-wide default (any top-level config key works here)
  steps:
    hfpull:  { zone: io }
    hfpush:  { zone: io }
    command: { zone: gpu }
```

> **The default/base step's slug is `gbstep`.** A target step that omits `step_uri` (or leaves it
> empty) defaults to the built-in base step at `…/builtins/steps/gbstep`, so its slug — the last path
> segment — is **`gbstep`**, not the name of any `space://steps/<type>` step. To steer those
> default steps, key the override on `gbstep`:
>
> ```yaml
> config:
>   steps:
>     gbstep: { zone: gpu }   # applies to steps that omit step_uri
> ```
>
> A `config.steps.<slug>` key that matches **no** step type in the build is **silently ignored** (the
> miss is only logged at `DEBUG`). If an override isn't taking effect, confirm the key equals the step
> URI's last path segment — `gbstep` for the default base step, `command`/`hfpull`/… for an explicit
> `space://steps/<type>`.

This feature adds `config.steps.<type>.<key>` (layer 2 below) and seeds it — for **every** environment
class — into the matching step's merged `config`, beneath `step_default.yaml`. A step *listed* under
`config.steps` therefore resolves that key across the following layers, **lowest priority first — a
later layer overrides an earlier one**:

1. `environment.yaml` `config.steps.<type>.<key>` — the per-step-type default (**this feature**).
2. `step_default.yaml`.
3. `step.yaml`.
4. `build.yaml` — wins.

In the example above (`zone` is used only as a concrete key — the mechanism applies to any top-level
`config` key), a `command` step with no `zone` of its own picks up `gpu` and `hfpull`/`hfpush` pick
up `io` — yet a `zone` set in that step's `step.yaml` or the target's `build.yaml` still wins over all
of them.

> **Env-wide default for *unlisted* steps is environment-specific.** The env-wide `config.<key>` (e.g.
> `zone: normal` above) is the environment's default for that key. Whether a step that is **not** listed
> under `config.steps` still inherits it depends on the environment — it is not a guarantee of this
> shared mechanism. Where an environment supports that fallback, it is documented in that environment's
> own page (for SkyPilot SLURM see
> [skypilot-slurm.md](skypilot-slurm.md#cluster--zone)). To steer a specific step type on **any**
> environment class, list it under `config.steps.<type>`.

> **Phase-1 scope.** Only **top-level `config` keys** (such as `zone` and `cluster`) are honored under
> `config.steps.<type>` today. Per-step `resources` overrides — which live under
> `environment_configs.<Class>.launchers.<name>.config.resources` rather than at the top level — are
> **not** yet resolved per step type; that is a planned Phase-2 follow-up. Set resource overrides at
> the step or build layer for now.

### Sharing step implementations across environments

Steps are resolved relative to the active environment (see
[step-resolution.md](step-resolution.md)). A `steps/` folder next to an `environment.yaml` holds
that environment's own steps and serves only it. Any other `steps/` folder is shared: a **single**
`step.yaml` there, such as `environments/skypilot/steps/aux/hf-export/step.yaml` in a folder with no
`environment.yaml`, serves every environment its `environment_configs` admit (for `aux/hf-export`,
the SLURM ones such as `skypilot/slurm/local`). An env's own `steps/<name>/` still overrides a
shared copy for that env. No configuration needed.

### Restricting a shared step by sub-type (`subtype` / `subtypes`)

Because environments that differ only in compute endpoint often share one `type` (all skypilot
endpoints are class `Skypilot`, differing only by `config.default_cloud`), the class alone can't
say *which* of them may use a shared step. A **sub-type** provides that discriminator:

- An `environment.yaml` may declare an optional `subtype` (any free-form string — no predefined
  set; the skypilot endpoints use `kubernetes`/`slurm`/`aws` by convention).
- A step's `environment_configs.<Class>` may declare an optional `subtypes` list. **Empty (the
  default) = universal** — the step matches any environment of that class (this is how builtins
  and general shared steps keep resolving everywhere). A **non-empty** list restricts the step to
  environments whose `subtype` is one of the listed values (exact string match); an environment
  with no `subtype` does not match such a step.

Example: the shared `aux/hf-export` step, usable only by the slurm endpoints:

```yaml
# environments/skypilot/steps/aux/hf-export/step.yaml
environment_configs:
  Skypilot:
    subtypes: [slurm]   # kubernetes and aws endpoints are excluded
    ...
```

The sub-type filter is applied wherever the resolver finds a copy of the step, so the restriction
holds regardless of which base or folder the file is in.

### Single-node steps (`single_node`)

A step's `environment_configs.<Class>` may set `single_node: true`: gbserver then fails the step
at creation unless the `num_nodes` the launch would use is 1. The SkyPilot environments enforce
it (see [SkyPilot](skypilot.md#single-node-steps)); any other environment refuses a step that
sets it rather than ignore it.

### Asset stores

`assetstores` map a store URI to the **pull** (input) and **push** (output) behaviour for this
environment. Each `pull`/`push` entry has a `mode` and an optional `config`. The input key is `pull`
(it pairs with `push` and matches the `pullasset_*` handler); the former name `load` is still accepted
as a **deprecated alias** (parsing it logs a warning recommending `pull`). Modes are implemented by
`pullasset_*` / `pushasset_*` methods on the environment class, which may queue a built-in step; the
exact set is per-type — see each page.

The env-local (`env://`) and in-memory (`mem://`) stores are the exceptions: each is registered
implicitly for **every** environment (their push/pull transfer nothing — env:// is a shared-filesystem
no-op, mem:// passes a value through the build's shared memory — handled by the base class), so `env://`
and `mem://` inputs and outputs work without an `assetstores` entry here. Declare one only to override
its default `load`/`push` mode. The `file:` store is **not** implicit — an environment that supports it
declares `space://assetstores/file/` (the builtin File store) here with the modes it implements (e.g.
`bash` = load+push; `docker` = push only, since it has no `pullasset_filestore`).

For the full list of modes and the store types themselves (URI schemes, secrets, configuration), see
[Asset stores](../asset-stores/README.md#load-and-push-modes).

## `step.yaml` — `environment_configs` (common structure)

`environment_configs` declares, per environment type, which launchers and monitors run a step. The
shape is the same for every type; the available launcher/monitor `type:` values differ and are
documented on each per-type page.

```yaml
environment_configs:
  K8s:                          # or Bash, Docker, Lsf, Runpod, Skypilot. Case-insensitive match.
    default_launcher: <name>    # Optional: launcher used when the step names none.
    launchers:
      <launcher_name>:
        type: <suffix>          # Maps to launch_<suffix>() on the environment class.
        monitors:               # Monitor names (from monitors:) run concurrently with this launcher.
          - <monitor_name>
        config: { ... }         # Launcher-specific kwargs.
    monitors:
      <monitor_name>:
        type: <suffix>          # Maps to monitor_<suffix>() on the environment class.
        config:
          event_configs: [ ... ]  # Log-line parsing rules (see below).
```

A monitor entry may instead **reference** a shared monitor from the library rather than inline
`type`/`config`:

```yaml
    monitors:
      <monitor_name>:
        ref: space://monitors/<name>   # e.g. bash, docker, skypilot
        config: { ... }                # Optional overlay deep-merged over the referenced monitor.
```

The referenced monitor lives at `src/gbserver/builtins/monitors/<name>/monitor.yaml` and already
carries the standard `GB_ARTIFACT_*` rules (dual-accepting the legacy `LLMB_` prefix). See
[Referencing a shared monitor](../steps/monitoring-and-artifact-events.md#referencing-a-shared-monitor-the-monitor-library)
for the overlay rules (`extra_event_configs`, same-type constraint).

## `event_configs` — log-line parsing rules

`event_configs` live under a monitor's `config` and turn matching log lines into `BuildEvent`s
(artifact registration, status, messages). The schema is shared across the environment types whose
monitors tail logs (Bash, Docker, K8s, Lsf, Skypilot).

```yaml
event_configs:
  - event_type: <BuildEventType>   # NEWARTIFACT_IN_ENVIRONMENT_EVENT | MESSAGE_EVENT |
                                   # WORKLOAD_STATUS_EVENT | VALIDATION_DATA_EVENT | ARTIFACT_PUSHED_EVENT
    line_regex: "<regex>"          # Matched against each log line; the matched portion feeds field extraction.
    is_json: false                 # If true, parse the matched portion as JSON into event_data["data"].
    event_fields:
      - field_name: <name>         # Key in the event payload.
        field_regex: "<regex>"     # Extract value via regex (full match). Mutually exclusive with field_value_template.
        field_value_template: "..." # Jinja2 template. Context: {{ fields.<name> }}, {{ fields.data.<key> }}.
        is_json: false             # Parse the extracted value as JSON before storing.
        is_data: false             # Store under event_data["data"] instead of the top-level payload.
```

### Event type conventions

| `event_type` | Typical trigger | Common fields |
|--------------|-----------------|---------------|
| `NEWARTIFACT_IN_ENVIRONMENT_EVENT` | Workload writes an output | `binding_id` (matches an output name in `build.yaml`), `binding` (JSON with `"path"` for filesystem outputs, or `"state"` for `mem://` outputs) |
| `MESSAGE_EVENT` | Informational line for the build UI | `msg` |
| `WORKLOAD_STATUS_EVENT` | Progress update | `status` |
| `VALIDATION_DATA_EVENT` | Structured metrics | `data` |
| `ARTIFACT_PUSHED_EVENT` | Upload step confirms a push | `uri`, `binding_id` |

### Example: artifact detection from a log line

```
# Log line emitted by the workload:
Final checkpoint saved in /gpfs/workspace/output/checkpoint-final

# Matching rule:
- event_type: NEWARTIFACT_IN_ENVIRONMENT_EVENT
  line_regex: "Final\\scheckpoint\\ssaved\\sin\\s.*"
  is_json: false
  event_fields:
    - field_name: binding_id
      field_value_template: final_checkpoint   # Static value; matches an output name in build.yaml
    - field_name: path
      field_regex: "/.*"
      is_data: true                            # Stored in data dict for the binding template
    - field_name: binding
      field_value_template: '{ "path": "{{ fields.data.path }}" }'
      is_json: true
```

Most steps standardize on the `GB_ARTIFACT_ID:<id> GB_ARTIFACT_PATH:<path>` convention so a single
rule works across environments. The shipped monitors **dual-accept** the standardized `GB_` prefix
and the legacy `LLMB_` one, so the rule matches both:

```yaml
- event_type: NEWARTIFACT_IN_ENVIRONMENT_EVENT
  line_regex: "(?:GB_|LLMB_)ARTIFACT_ID:.* (?:GB_|LLMB_)ARTIFACT_PATH:.*"
  is_json: false
  event_fields:
    - field_name: binding_id
      field_regex: "(?:(?<=GB_ARTIFACT_ID:)|(?<=LLMB_ARTIFACT_ID:))[^ ]+"
    - field_name: path
      field_regex: "(?:(?<=GB_ARTIFACT_PATH:)|(?<=LLMB_ARTIFACT_PATH:)).*"
      is_data: true
    - field_name: binding
      field_value_template: '{ "path": "{{ fields.data.path }}" }'
      is_json: true
```

For a `mem://` output the workload emits `GB_ARTIFACT_STATE:<value>` instead, and the rule
builds a `"state"` binding (passed to the consumer verbatim, no path normalisation). See
[Monitoring and artifact events](../steps/monitoring-and-artifact-events.md) for the step
author's guide to both variants and the `GB_`/`LLMB_` prefix policy.

## `step.yaml` `config:` — common fields read by environments

The `config:` section of `step.yaml` (and per-step `config` overrides in `build.yaml`) carries fields
environments read at launch time. These are common; type-specific blocks (`k8s.*`, `lsf.*`,
`docker.*`, launcher `resources`, …) are documented on each page.

```yaml
config:
  retry_enabled_default: false      # Whether retry is enabled for this step type by default.
                                    # Overridable per-run in build.yaml. Default: false.
  retry_transparently_default: true # Deduplicate NEWARTIFACT events across retries. Default: true.

  compute_config:                   # Generic resource hints, translated into backend resource specs.
    num_nodes: 1                    # SkyPilot reads num_nodes, num_cpus_per_node and
    num_gpus_per_node: 0            # total_memory_per_node; it takes accelerators from the
    num_cpus_per_node: 0            # launcher's resources instead of num_gpus_per_node.
    total_memory_per_node: ""        # See skypilot.md.

  workload:                         # Used by Lsf (and bash-style steps) to derive workspace/log paths.
    path: ""
    args: ""
    workspace_dir: ""
    output_dir: ""
```

### Secrets as environment variables

Every environment that supports secret injection reads the **same** declarative allow-list, so the
block's *shape* carries across compute backends — place it under the matching per-cloud key
(`config.docker`, `config.k8s`, `config.lsf`, or `config.skypilot`). One caveat: when `secret_name` is **omitted** the
secret key each backend looks up is *not* identical (K8s lowercases it; Docker/LSF/SkyPilot use `env_name`
**verbatim** — see **Delivery differs by environment** below), so a target that must run on more than
one backend should set `secret_name` explicitly to match the space secret's actual key:

```yaml
config:
  <docker|k8s|lsf|skypilot>:        # The per-environment key for the target's environment type.
    secrets:
      secret_names_to_use_as_env_variable:
        - env_name: HF_TOKEN        # Environment variable exposed to the workload.
          secret_name: huggingface_token  # Space secret to read. Optional — see the default below.
```

Only the secrets a step **declares** here are injected — **least-privilege**; the full secret bag is
never dumped. A declared secret that is absent from the resolved secret bag **fails the launch fast**
with a `ValueError` (the secret *value* is never included in the message).

**Delivery differs by environment:**

- **Docker, LSF and SkyPilot** resolve the value in the build server and inject it as a container,
  task or job environment variable. When `secret_name` is omitted it defaults to `env_name` **verbatim**.
- **K8s** never materializes the value in the build server: it passes the secret *name* to Helm as a
  `valueFrom.secretKeyRef` and the kubelet mounts the value into the pod at runtime. The pod env var
  uses the `env_name` **verbatim** (portable with Docker/LSF/SkyPilot). When `secret_name` is omitted the
  Secret **data-key** defaults to the **lowercased** `env_name` — the long-standing K8s convention,
  since the space Secret stores each value under its lowercased key.

K8s additionally supports `secret_names_to_use_as_pull_secret` (image pull secrets), which has no
analogue on the other backends. See [docker.md](docker.md#secrets), [k8s.md](k8s.md), [lsf.md](lsf.md), and [skypilot.md](skypilot.md)
for the per-environment specifics, and [Custom code steps](../steps/custom-code-steps.md#secrets-as-environment-variables)
for a worked example.

## See also

- [Setup guides](setup/) — provisioning the backends (SkyPilot Kubernetes/SLURM, RunPod) and build-time secret scripts
- [build.yaml specification](../builds/build-yaml-specification.md)
- [Steps](../steps/README.md) — built-in steps and step.yaml structure
- [architecture/environment-classes.md](../architecture/environment-classes.md) — the `Environment` base class internals
- [Troubleshooting](../help/troubleshooting.md)
