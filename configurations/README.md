# `configurations/`

This directory holds the space, environment, step, and assetstore
configurations consumed by builds.
Primarily this is designed to support the local compute environment
in which: 

1. the gbserver components run locally in standalone mode
(independent of space definitions),
2. the compute environments also run on the local machine where the 
build is started.

## Layout

```
configurations/
├── README.md
├── assets/                              # reusable primitives — referenced via base_uris
│   ├── assetstores/
│   │   └── <name>/store.yaml
│   ├── environments/
│   │   ├── bash/environment.yaml
│   │   ├── docker/environment.yaml
│   │   ├── skypilot/
│   │   │   ├── steps/                   # shared: skypilot/ has no environment.yaml
│   │   │   │   └── <name>/step.yaml     # serves every env its environment_configs admit
│   │   │   ├── kubernetes/
│   │   │   │   ├── environment.yaml     # gets the shared ../steps copies
│   │   │   │   └── steps/               # optional: this env only
│   │   │   │       └── <name>/step.yaml # wins over the shared ../steps copy for this env
│   │   │   └── slurm/
│   │   │       └── local/environment.yaml         # gets the shared ../../steps copies
│   │   └── skypilot-managed/
│   │       └── kubernetes/environment.yaml
│   ├── pluggable/                       # generic environments: space://pluggable/<path>
│   │   └── environments/                # (see docs/environments/README.md#pluggable-environments)
│   │       └── skypilot/
│   │           ├── slurm-gpu/environment.yaml    # space://pluggable/environments/skypilot/slurm-gpu (BlueVela SLURM)
│   │           └── lsf-gpu/                      # space://pluggable/environments/skypilot/lsf-gpu (BlueVela LSF)
│   │               ├── environment.yaml
│   │               └── steps/<name>/step.yaml    # this env only
│   ├── steps/
│   │   ├── <name>/step.yaml             # shared step (matches any env it admits)
│   │   └── <env-class>/<name>/step.yaml # env-class-keyed split (matches envs whose
│   │                                    # class is `<env-class>`, e.g. `bash/`,
│   │                                    # `docker/`, `skypilot/`, `k8s/`)
│   └── templates/                       # reusable build.yaml templates
│       └── <name>/
│           ├── README.md
│           └── build.yaml
└── spaces/
    └── local/                       # user-facing local/public/standalone space
        └── space.yaml               # name: public, base_uris: [file://../../assets]
```

## How it composes

- **`assets/`** is the leaf primitives directory. It holds no `space.yaml`; it's a target for `base_uris`, not a space in its own right.
- **`assets/pluggable/`** has the same layout as `assets/` and holds the pluggable environments: generic URIs such as `space://pluggable/environments/skypilot/slurm-gpu`, which a developer can back with their own cluster. It resolves through the `assets/` base, so it needs no base of its own. See [Pluggable environments](../docs/environments/README.md#pluggable-environments).
- **`configurations/spaces/local/space.yaml`** is the canonical user-facing space. Its `base_uris` chains into `configurations/assets/` so `space://environments/...`, `space://assetstores/...`, and `space://steps/...` resolve through to the assets tree.
- **Environment-owned `steps/` are not inherited.** A `steps/` next to an `environment.yaml` serves that environment only, not environments nested below it. For example, `kubernetes/local` (which sits under `kubernetes/`, itself an environment) gets nothing from a `kubernetes/steps/`. To share steps with nested environments, put them in a folder with no `environment.yaml`, such as `skypilot/steps/`.
- **Step resolution**: when a target runs, `space://steps/<name>` resolves to one copy of the step:
  1. **Candidates.** A copy counts only if its `environment_configs` list the active environment's class (e.g. `Bash`, `Docker`, `K8s`, `Skypilot`), and its optional `subtypes` admit the environment. A `steps/` folder next to an `environment.yaml` holds that environment's own steps and serves only that environment, so `skypilot/aws/steps/<name>` serves only `skypilot/aws`. Every other `steps/` folder is shared, so `skypilot/steps/<name>` (in a folder with no `environment.yaml`) serves every environment it admits. A step with no `environment_configs` is never a candidate.
  2. **Base order.** The space's own root `steps/<name>` wins outright. Otherwise bases are searched in order: the space's own directory, the environment's own folder if no base contains it, the space's `base_uris` as listed, then the builtins. The first base holding a candidate wins.
  3. **Within one base.** The environment's own `steps/` first, then shared copies; among shared copies, the one with the fewest `environment_configs` keys. Two equally specific copies are an error (`Ambiguous space uri`), as is selecting a step in the environment's own `steps/` that doesn't admit it.
  4. **Fallback.** If no base has a candidate, `<base>/steps/<name>/` is tried in base order, still subject to the environment check.

  `subtypes` restricts a shared step to environments declaring one of those `subtype` values; for example, `digit`/`sage` are shared by `skypilot/steps/` but limited to `subtypes: [kubernetes, slurm]`. See [docs/environments/step-resolution.md](../docs/environments/step-resolution.md) for the full reference.

## Consumers

- **`gbserver standalone`** — `--space-dir` defaults to `configurations/spaces/local` ([command_standalone.py:259-267](../src/gbserver/commands/command_standalone.py#L259-L267)).
- **Build tests** under `test/integration/standalone/buildrunner/` — each `buildtest.yaml` sets `space_uri` to a relative path resolving to `configurations/spaces/local`.
- **Templates** — `gbserver build run-and-monitor configurations/assets/templates/<name> --space-name public` runs the reusable build templates under `configurations/assets/templates/`.

## See also

- [docs/environments/README.md](../docs/environments/README.md) — environment.yaml and step.yaml reference.
- [docs/environments/step-resolution.md](../docs/environments/step-resolution.md) — full step resolution rules (base order, env-folder ownership, env-class match, env-agnostic fallback).
- [src/gbcommon/uri/space.py](../src/gbcommon/uri/space.py) — `SpaceURI` resolver implementing the lookup.
- [src/gbserver/build/targetstep.py](../src/gbserver/build/targetstep.py) — scopes the active env on the resolver thread-local during step assimilation.
