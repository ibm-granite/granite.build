# Spaces and `space.yaml`

> **Audience:** operators setting up a space, and anyone who needs to understand how `space://` URIs,
> secrets, and template variables are configured. For how a build references a space see the
> [build.yaml specification](../builds/build-yaml-specification.md); for how `space://steps/<name>` resolves to
> an implementation see [step-resolution.md](../environments/step-resolution.md).

## What is a space?

A **space** is the top-level context a build runs in. It bundles together everything a build needs but
doesn't declare inline:

- **Environments** — the compute backends a target's `environment_uri` resolves to (see the
  [environments overview](../environments/README.md)).
- **Steps** — the step implementations `space://steps/<name>` resolves to.
- **Asset stores** — the stores `space://assetstores/<name>` resolves to.
- **Secrets** — resolved through the space's configured secret manager.
- **Variables** — space-level template values available to every `build.yaml` run in the space.

A space is defined by a `space.yaml` file at its root. Everything else (environments, steps,
assetstores) is discovered by resolving `space://…` URIs against the space's `base_uris` chain. The
implementation is [`Space`](../../src/gbserver/build/space.py); the config model is
[`SpaceConfig`](../../src/gbserver/types/spaceconfig.py).

## `space.yaml` schema

```yaml
name: public                      # Space identifier (e.g. "public", "standalone").
secret_manager:                   # Required. How secrets are resolved for this space.
  type: local                     # local | env | hybrid | ibmcloud
  config: {}                      # Type-specific config (see the secret-manager section).
base_uris:                        # Optional. Where space:// URIs resolve. Relative paths resolve
  - file://../../assets           # against this space.yaml's directory; absolute URIs pass through.
variables:                        # Optional. Template values exposed to build.yaml as
  DEFAULT_ENVIRONMENT: skypilot/kubernetes   # ${variables.<key>} / space.variables.<key>.
```

| Field | Type | Required | Purpose |
|-------|------|----------|---------|
| `name` | string | — (default `""`) | Space identifier, used in secret grouping and logs. |
| `secret_manager` | `{type, config}` | **yes** | Backend that resolves the build's secrets. `type` is one of `local`, `env`, `hybrid`, `ibmcloud`; `config` is type-specific. |
| `base_uris` | list of URIs | no | Base locations searched to resolve `space://…` URIs. Relative `file://`/bare paths resolve against the space directory; absolute URIs (any scheme, e.g. `git://`) pass through unchanged. A `file://` entry may start with the [`$GB_HOME` token](#the-gb_home-token-in-base_uris). |
| `variables` | map of string→string | no | Space-level template variables, referenced in `build.yaml` as `${variables.<key>}` (or `space.variables.<key>`). |

### `base_uris` and `space://` resolution

`base_uris` is the search path for `space://` URIs. When a target uses
`environment_uri: space://environments/skypilot/kubernetes` or a step is `space://steps/hfpull`, the
resolver searches the `base_uris` chain to find the matching
asset. For steps, only copies that match the active environment count, and the earliest base with
one wins: the space's own directory, then `base_uris` in the order listed, then the builtins. The full
algorithm, including how copies inside one base are ranked, is in
[step-resolution.md](../environments/step-resolution.md).

#### Worked example: how a space references environments and asset stores

A space doesn't inline environments or asset stores — it points `base_uris` at a directory that holds
them, and refers to them by `space://` URI. The in-repo `local` space
([`configurations/spaces/local/space.yaml`](../../configurations/spaces/local/space.yaml)) sets
`base_uris: [file://../../assets, file://$GB_HOME/configurations/assets]`. The first resolves to
`configurations/assets/`. The second is the developer's own
[templated environments](#the-gb_home-token-in-base_uris), searched after it:

```
configurations/spaces/local/space.yaml         # base_uris: [file://../../assets, file://$GB_HOME/...]
configurations/assets/                          # ← what the first base points at
├── environments/   bash · docker · runpod · skypilot · skypilot-managed   → space://environments/<name>
├── assetstores/    env-local · hf · local · mem · s3                      → space://assetstores/<name>
└── steps/          per-environment step impls (e.g. k8s/)                 → space://steps/<name>
```

So a build running in this space resolves, for example:

- `environment_uri: space://environments/docker` → [`configurations/assets/environments/docker/environment.yaml`](../../configurations/assets/environments/) — a complete [environment](../environments/README.md) definition;
- `environment_uri: space://environments/skypilot/kubernetes` → `configurations/assets/environments/skypilot/kubernetes/` (the space's `DEFAULT_ENVIRONMENT` variable);
- an [asset store](../asset-stores/README.md) reference like `space://assetstores/hf` → [`configurations/assets/assetstores/hf/`](../../configurations/assets/assetstores/).

**The space's own directory wins.** The directory containing `space.yaml` is always searched first,
ahead of any `base_uris` — it is `base_uris[0]` in the resolver. This holds for **all three** asset
kinds: an `environments/<name>`, `assetstores/<name>`, or `steps/<name>` the space itself ships
**overrides** any copy inherited through the rest of the `base_uris` chain (e.g. a shared
`configurations/assets` tree). So a space can develop and test its own environment, asset store, or
step locally and have it take effect before — or instead of — the published/inherited version. The
same order runs through the rest of the chain: an earlier base's copy outranks a later one's (for
steps, among copies that match the environment; see
[step-resolution.md](../environments/step-resolution.md#resolution-order)).

#### The `$GB_HOME` token in `base_uris`

A `file://` entry may start with the token `$GB_HOME`, as in `file://$GB_HOME/configurations/assets`.
gbserver expands it to the GB home directory when it resolves the space:

- **The value.** `$GB_HOME_DIR`, or `~/.granite.build` when that is unset, made absolute. A leading
  `~` is expanded, and a relative `GB_HOME_DIR` is taken against gbserver's working directory.
- **Only that token.** It must be the whole entry (`file://$GB_HOME`) or be followed by `/`.
  `file://$GB_HOMEX`, a `$GB_HOME` later in the path, and any other `$VAR` are left as written, so
  they resolve as an ordinary relative path.
- **Local spaces only**, ones loaded from a `file://` directory. Any other space may be read by a
  shared gbserver, where the token would name the *server's* home (its space secrets and its
  database), so gbserver refuses it with an error: in a git space (`space_uri: git+ssh://...`) and
  in a db-backed one (`space_uri: db://spaces/<name>`). `gbserver space-snapshot` refuses it as
  well, rather than storing an entry the server would read from its own home.
- **A missing directory is skipped**, as for any `file://` base, so a space can list it before the
  developer has created anything there.

The in-repo spaces use it to reach each developer's templated environments
(`space://home/environments/<name>`), which `make templated-envs` renders into
`$GB_HOME/configurations/assets/`. See
[Environment templates](../../configurations/templates/environments/README.md).

**`base_uris` is optional.** Because the space's own directory is always searched, a **self-contained**
space can drop the `environments/`, `assetstores/`, and `steps/` directories right next to its
`space.yaml` and omit `base_uris` entirely:

```
my-space/
├── space.yaml            # no base_uris needed
├── environments/         → space://environments/<name>
├── assetstores/          → space://assetstores/<name>
└── steps/                → space://steps/<name>
```

Use `base_uris` when you'd rather pull assets in from elsewhere — a shared sibling directory (as the
`local` space does) or a `git://` URL — instead of, or in addition to, colocating them.

### `secret_manager`

The secret manager backend resolves every secret the build references (environment credentials, HF
tokens, SSH keys, …). `type` is one of `local`, `env`, `hybrid`, or `ibmcloud`, and `config` is
backend-specific. See **[Secrets](../secrets/README.md)** for what each backend does and how secrets are
consumed.

### `variables`

`variables` are space-scoped template values available to every build in the space. A `build.yaml`
references them as `${variables.<key>}` / `space.variables.<key>` (see the
[build.yaml specification](../builds/build-yaml-specification.md)). A common use is `DEFAULT_ENVIRONMENT` and
deployment-specific bucket URIs, so builds stay portable across spaces.

## Creating a space

A space is just a directory containing a `space.yaml`. Point the server or a build at it with a space
URI (a local path or a `git://` URI). Minimal `env`-secrets space:

```yaml
name: standalone
secret_manager:
  type: env
  config: {}
```

A local-development space that pulls its environments/steps/assetstores from the shared assets
directory and defines template variables:

```yaml
name: public
secret_manager:
  type: local
  config: {}
base_uris:
  - file://../../assets     # relative to this space.yaml's directory
variables:
  DEFAULT_ENVIRONMENT: skypilot/kubernetes
```

Working examples in the repo:

- [`configurations/spaces/local/space.yaml`](../../configurations/spaces/local/space.yaml) — local dev space with `base_uris` + `variables`.
- [`samples/spaces/env-secrets-example/space.yaml`](../../samples/spaces/env-secrets-example/space.yaml) — env-var secrets.
- [`samples/spaces/hybrid-secrets-example/space.yaml`](../../samples/spaces/hybrid-secrets-example/space.yaml) — chained/fallback secret managers.

## Registering and referencing a space by name

A space is **registered in gbserver under its `name`** (the `name` from `space.yaml`). The server keeps
a registry of spaces (the `gb_spaces` table) recording each space's name and the git repo URI its assets
live in. Register the predefined spaces with
[`gbserver create-spaces`](../cli/gbserver-cli-reference.md#administration); a standalone server registers
the space passed via [`gbserver standalone --space-dir`](../cli/gbserver-cli-reference.md#running-the-server)
(its name overridable with `--space-name`).

Once registered, builds and the CLI reference a space **by name** rather than by path:

- **CLI** — `gb space list` shows registered spaces; `gb space set <space-name>` sets the active space
  for subsequent commands; most commands also take a `--space <name>` filter (e.g.
  `gb build list --space public`). See the [CLI reference](../cli/gb-cli-reference.md#space--work-with-spaces).
- **Builds** — a submitted build runs under a named space; the BuildRunner resolves the build's
  `space://` URIs against that space's registered git repo. In [`gbtest`](../cli/gbtest-cli-reference.md), the
  space is named with `space_name:` plus a required `space_uri:` override (a git URI or a local
  directory) that replaces the registered repo.

The name is also what the IBM Cloud secret manager matches against and what appears in lineage
(`{space_name}/{build_name}`).

## Storing a space in the database (no git access)

A registered space can carry snapshots of its space repo and of each git repo its `base_uris`
names, so builds and the REST server never fetch them from git. Take or refresh the snapshots with
[`gbserver space-snapshot`](../cli/gbserver-cli-reference.md#administration):

```shell
# From the remotes (any of https://, git+ssh://, ssh://, git@host:org/repo):
gbserver space-snapshot --space-name public --space-repo https://github.example.com/org/gbspace-public
# Always clone over https with GBSERVER_GITHUB_TOKEN, even where space.yaml writes git+ssh://:
gbserver space-snapshot --space-name public --https
# From local checkouts (e.g. while a remote is unreachable); each --checkout is matched to the
# base_uris entry for its origin repo (or give REPO=DIR):
gbserver space-snapshot --space-name public --space-repo ../gbspace-public --checkout ../assets
```

The command stores only committed files at the head of each branch: the space config branch
(default: the deployment's config branch, e.g. `gbspace-config`, else the repo's default branch),
and for each `base_uris` entry the branch it names (its `@<ref>`, else the default branch). No git
history, `.git` directory, or untracked files are kept. From each `base_uris` repo it takes only
`steps/` and `templates/` under the entry's `#subdirectory` (`--base-uri-path` to change), leaving
out docs, images and other files builds don't resolve. It then:

- sets the row's `space_uri` to `db://spaces/<name>`, so the space is loaded from the snapshot
  (pass `--no-switch` to store the snapshots and leave `space_uri` as it is);
- rewrites each git entry `base_uris[i]` in the stored `space.yaml`, in place, to
  `db://spaces/<name>/base_uri_<i>` (a `#subdirectory=` suffix is kept). The list keeps its
  order, so `space://` lookups search the bases in the same order as before. An entry for a
  repo and branch already snapshotted reuses the earlier slot. Relative `file://` entries are
  served from inside the space snapshot; one that points outside the space repo is refused;
- records each snapshot's source repo (normalized to `https://host/org/repo`), branch, commit,
  and the `base_uris` entry it was taken for.

`gb environment create` and `gb environment remove` can change a database-stored space's
environments without git: they edit the stored space snapshot (never a `base_uris` one) and mark
it as edited in place. Re-taking the snapshot replaces it from the repo and drops those edits;
`gbserver space-snapshot` warns when that is about to happen. Commit an environment to the space
repo to keep it. See
[Creating environments](../environments/README.md#creating-environments-gb-environment); the
same commands work on a `file://` space (`gbserver standalone --space-dir`), but not on a
git-backed one.

The snapshots are kept in the row's `json` column: `space`, and `base_uris`, a list aligned with
`space.yaml`'s `base_uris` (`null` where an entry is not snapshotted). Each holds `archive` (a
base64-encoded zip, like a build's `build_archive`), `source_uri`, `source_ref`, `source_commit`,
`snapshot_time` and `entry`. At use, gbserver unpacks the snapshots a space needs into a private temp
directory owned by that use (a build run, or a request) and removes it afterwards, as it does
with a git-backed space's checkout.

`space_uri` says where a space is loaded from; unset means `git_repo_uri`. Like the snapshots it
lives in the `json` column, so no schema change is needed. `git_repo_uri` keeps naming the space's
git repo, which is what secret groups, build/space consistency checks, build PRs and `gb` CLI
clients use. Moving a space to the database therefore changes none of them. `space-snapshot`
refuses a snapshot taken from a different repo than `git_repo_uri` (in any URI form), and clearing
`space_uri` moves the space back to git.

Build PRs and their messages still go to the space's repo (`git_repo_uri`). They are optional for every space. If GitHub is unreachable, the build runs without a
PR, its messages are kept in the build's events, and after a few consecutive failures the build run
stops trying (see `GBSERVER_BUILD_GIT_*` in
[environment variables](../configuration/environment-variables.md)).

Re-running `gbserver create-spaces` (including `--replace`/`--clear`) for a db-backed space keeps
its `space_uri` and snapshot when the spec names the same repo (e.g. the predefined public space), so the space is
not moved back to git. Likewise, the environment-files API reads the public space's environments
from its snapshot.

Each db-backed row holds its own copy: `space_uri` is always `db://spaces/<own name>`. The
notation could name another row, but serving a space from another's snapshot is not
supported and is refused. `GET /api/v1/spaces/` omits the archives (but keeps the source
metadata); `GET /api/v1/spaces/<name>` returns them.

## See also

- [Secrets](../secrets/README.md) — the `secret_manager` backends and how secrets are resolved
- [Step resolution](../environments/step-resolution.md) — how `space://` URIs route via `base_uris`
- [Environments overview](../environments/README.md) — the environments a space provides
- [build.yaml specification](../builds/build-yaml-specification.md) — referencing a space and its variables
- [Glossary](../glossary.md)
