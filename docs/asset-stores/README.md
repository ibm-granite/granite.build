# Asset stores

> **Audience:** operators configuring where a build's inputs and outputs live, and anyone tracing how an
> artifact URI resolves. Asset stores are declared per environment — see the
> [environments overview](../environments/README.md#asset-stores) for the `environment.yaml` config.

An **asset store** describes *where* a build's artifacts live and *how to reach them* — it does not move
the data itself. Given an artifact **URI** (chosen by scheme — `hf://`, `cos://`, `file://`, …) a store
maps it to a concrete location (`get_relpath`), classifies the artifact (model, dataset, …), and supplies
the credentials to access it. The actual transfer — pulling inputs before a step runs and pushing outputs
after — is performed by the **environment**'s `pullasset_*` / `pushasset_*` methods, which typically
inject a built-in transfer step (`hfpull`, `cosrclone`, `lhpull` / `lhpush`) or mount a volume.

Each environment declares the stores it can reach in its `environment.yaml` `assetstores` block, and
builds refer to them via `space://assetstores/<name>` URIs resolved through the space's `base_uris`.

> **`env://` and `mem://` are always available.** The env-local (`env://`) and in-memory (`mem://`)
> stores are registered implicitly for **every** environment class — neither needs an `assetstores`
> entry in `environment.yaml`. Their push/pull transfer nothing (env:// is a shared-filesystem no-op;
> mem:// passes a value through the build's shared memory), so any backend can consume/produce
> `env://` / `mem://` artifacts. Each store is resolved in the same order: an explicit
> `environment.yaml` entry for that scheme wins; otherwise a space-provided
> `space://assetstores/env-local` / `space://assetstores/mem-local` store *if one exists*; otherwise a
> bundled
> [`builtins/assetstores/env-local`](../../src/gbserver/builtins/assetstores/env-local/store.yaml) /
> [`builtins/assetstores/mem-local`](../../src/gbserver/builtins/assetstores/mem-local/store.yaml)
> default. **No shipped space defines an `env-local`/`mem-local` store**, so out of the box the bundled
> default is used; adding one to a space is an optional customization. See
> [Env-local / In-memory](#store-types-and-uri-schemes) below and
> [`Environment._register_default_envstore`](../../src/gbserver/environment/environment.py) /
> [`_register_default_memstore`](../../src/gbserver/environment/environment.py).

> **The File store (`file:`) is a declared store, not auto-registered.** Unlike `env://`/`mem://`, an
> environment that supports `file:` declares it in its `environment.yaml` as
> `space://assetstores/file/` — the bundled
> [`builtins/assetstores/file`](../../src/gbserver/builtins/assetstores/file/store.yaml) store, resolved
> via the builtins base_uri. Declare only the modes the backend actually implements (its
> `pullasset_filestore` / `pushasset_filestore` methods): `bash` implements both `load` and `push`;
> `docker` implements `push` only (no `pullasset_filestore`), so it declares `push` and not `load`.

## Store types and URI schemes

| Store | URI scheme(s) | Maps a URI to… | Credentials (default secret name) |
|-------|---------------|----------------|-----------------------------------|
| File | `file://` | a local filesystem path | none |
| Git | `git+https://`, `git+ssh://`, `git+git://` | a cloned repo (optional `#subdirectory=`, `@ref`) | `GIT_TOKEN_<HOST>` (https, per host; see [Secrets](../secrets/README.md)) or `GIT_SSH_KEY` (ssh) |
| COS / S3 | `cos://`, `s3://` | a bucket + object path | `COS_ACCESS_KEY_ID`, `COS_SECRET_ACCESS_KEY` |
| HuggingFace | `hf://` | `owner/repo[/revision][/path]` | `HF_TOKEN` |
| Lakehouse | `lh://` | a Lakehouse asset → its backing COS path | `LAKEHOUSE_TOKEN` |
| Env-local | `env://` | a path on the environment's own filesystem | none |
| In-memory | `mem://` | an opaque key in the build's shared memory | none |

Notes:

- **HuggingFace (`hf://`)** pulls the whole repo unless the URI names a path in it after an explicit
  revision: `hf:///datasets/org/repo/main/data/train` downloads only `data/train` (a file or a
  directory). The repo layout is kept under the download dir, and the input is bound at the path
  itself, so a step sees the named directory, not the repo root. A path that names a single file
  (`hf:///org/model/main/config.json`) is bound at that file, so `binding.path` is a file, not a
  directory. A path that matches nothing in the repo fails the pull. A dataset repo needs the
  `datasets/` type segment (`hf:///datasets/org/repo/...`); without it the URI names a model repo.
  Bucket inputs (`hf:///buckets/org/name[/prefix]`) work on the `K8s`, `Bash` and `Docker`
  environment types. Any `Skypilot` environment, whatever its cloud (including `kubernetes`),
  refuses them before launching a cluster for them, because its hfpull step and inline download
  use `hf download`, which has no bucket type.
- **Env-local (`env://`)** models an artifact that already lives on a filesystem the worker can see, so
  the store resolves the path directly and transfers nothing. Common on bare-metal HPC backends (e.g.
  LSF/SLURM with shared GPFS), but supported by **all** environment classes and registered
  automatically — no `environment.yaml` `assetstores` entry is required (see the note above).
  Because it transfers nothing, an `env://` path must be **absolute**: relative `env:` URIs (e.g.
  `env:outputs/foo`) have no resolution root and are **rejected at build-config load**. Use an absolute
  `env:///…` (a templated `env://{{ binding.path }}` is fine — it resolves to an absolute path).
- **In-memory (`mem://`)** passes a producer's binding value (e.g. a service URL) verbatim to downstream
  consumers without touching a filesystem. Like `env://`, it is supported by **all** environment classes
  and registered automatically — no `environment.yaml` `assetstores` entry is required (see the note
  above). Because a `mem://` URI is an **opaque key** rather than a path, the value is passed through
  unchanged — unlike `env://`, it applies no path normalisation, so a value such as `http://host:8000`
  survives intact instead of being mangled into `/http:/host:8000`.
  - **Consuming** a `mem://` input works on every environment (the transport is host-side and
    environment-agnostic). **Producing** a `mem://` output additionally requires the step's **monitor**
    to recognize the `GB_ARTIFACT_STATE` marker the workload prints — the shipped `bash`, `skypilot`,
    and `docker` library monitors carry that rule; other environments' monitors need it added (see
    [Value outputs (`mem://`)](../steps/monitoring-and-artifact-events.md#value-outputs-mem)).
- **Lakehouse (`lh://`)** pushes never replace existing content. The built-in `lhpush` step doesn't
  delete, append to, or `--overwrite` an existing table, model revision, fileset, or dataset. If the
  target already exists, the push fails, so give each output a unique URI (e.g. with a
  `{{ run_metadata.targetsteprun_id | short_hash }}` suffix). The table names `model`, `model_shared`,
  `fileset`, and `fileset_shared` are **reserved**: every namespace uses these physical tables to store
  model and fileset metadata. So `lh://<env>/<namespace>/tables/<reserved name>` is rejected wherever
  it is parsed: at build-config load for a literal URI, at push/pull time for a templated one, and by
  `gb artifact push --type table`. Model and fileset URIs such as
  `lh://…/models/model_shared/<label>/<revision>` still work normally.

The store implementations live in [`src/gbserver/asset/`](../../src/gbserver/asset/); the matching URI
parsers in [`src/gbcommon/uri/`](../../src/gbcommon/uri/).

## Secrets

A store reads the credentials it needs **by name** from the space's secret manager — nothing sensitive is
inlined in the store config. Defaults are shown above (`HF_TOKEN`, `COS_ACCESS_KEY_ID` /
`COS_SECRET_ACCESS_KEY`, `LAKEHOUSE_TOKEN`, `GIT_SSH_KEY`); each name is **configurable** in the
store's `store.yaml` (e.g. `token_secretname`, `cos_access_key_id_secret_name`). The git https token
is the exception: it is always the per-host `GIT_TOKEN_<HOST>`.
If a secret isn't found in the space, stores fall back to the same-named environment variable. See
[Secrets](../secrets/README.md) for the backends that resolve these.

## Store configuration (`store.yaml`)

A store is defined by a `store.yaml` ([`AssetStoreConfig`](../../src/gbserver/types/assetstoreconfig.py))
that declares which URIs it handles and any store-specific settings:

- `base_uri` or `uri_regex` — the URIs this store handles (used to route a URI to the right store).
- `config` — store-specific settings: the secret names above, plus e.g. COS `cos_endpoint` / `cos_region`,
  Lakehouse `env`, and HuggingFace `enterprise_organizations`.

For a COS / S3 store:

- **`cos_endpoint` is the endpoint the cluster's transfer steps use.** A bare host
  (`s3.amazonaws.com`) gets `https://`. Plain `http://` is accepted only for loopback or
  single-label private hosts, such as a `gb-s3` container on a private container network.
  - **It is required** for SkyPilot `s3pull` / `s3push` and for the input existence check. They
    fail with a clear error when it's unset, rather than guess between AWS S3 and IBM COS. Use
    `s3.amazonaws.com` for AWS, or the regional IBM COS endpoint.
  - **`cos_region` is likewise used only when set.** It isn't filled in for these.
  - **The K8s / LSF `cosrclone` steps still default** to the IBM COS us-east endpoint and region
    when these are unset.
- **`cos_gbserver_endpoint` (optional) is the endpoint gbserver itself uses**, for example for
  the input existence check that build validation runs (`Cosstore.uri_exists`, reached through the
  target environment's `input_exists`). Set it when gbserver can't reach `cos_endpoint`.
  The local SeaweedFS store [`s3-local`](../../configurations/assets/assetstores/s3-local/store.yaml)
  uses `http://gb-s3:9000` for the cluster and `http://localhost:9000` for gbserver.
- **`cos_bucket_name` (optional) replaces the URI's bucket.**

On SkyPilot, a COS / S3 store's pull config (`assetstores[].pull[].config` in
`environment.yaml`) also accepts:

- **`cache_path`:** where pulled inputs are cached. Defaults to `{shared_workdir}/cos_cache`.
- **`cache_max_age_days`:** evict cached inputs downloaded more than this many days ago. Default
  30; 0 disables. Inputs held by a live reader lease are never evicted.
- **`lease_max_age_days`:** treat reader leases older than this many days as dead. Default 0: a
  lease lasts until its build's workdir is removed.
- **`step_uri`:** overrides the builtin `s3pull` step.

### Multiple S3/COS endpoints

To use several endpoints in one environment, give each endpoint its own `store.yaml` with a
distinct `base_uri` prefix, and list each store in the environment's `assetstores`. Each URI goes
to the store with the longest matching prefix, and that store supplies the endpoint, region and
secret names:

```text
assetstores/s3/store.yaml        base_uri: "s3://"               cos_endpoint: s3.amazonaws.com
assetstores/s3-local/store.yaml  base_uri: "s3://local/"   cos_endpoint: http://gb-s3:9000  cos_bucket_name: gb-checkpoints
assetstores/ibmcos/store.yaml    base_uri: "cos://"              cos_access_key_id_secret_name: IBMCOS_KEY_ID ...
```

Each `base_uri` must be unique: the store registry is keyed by it. Routing is by URI only, so two
endpoints that share a bucket name need distinct prefixes.

For the `hf` store, `config.enterprise_organizations` lists the HF organizations that use
Enterprise resource groups; pushes to any other org skip resource groups entirely. Omitting
the key treats every org as Enterprise. See
[HuggingFace push — Enterprise vs non-Enterprise organizations](../builds/hf-push.md#enterprise-vs-non-enterprise-organizations).

Stores are referenced from a build/environment as `space://assetstores/<name>`, resolved against the
space's `base_uris` (the same mechanism as steps and environments — see
[Spaces](../spaces/README.md) and [step resolution](../environments/step-resolution.md)).

## Load and push modes

An `environment.yaml` `assetstores` entry maps a store URI to **load** (input) and **push** (output)
behaviour. Dispatch to a `pullasset_*` / `pushasset_*` handler is by store **type** (derived from the
URI scheme), not by `mode`. Outside k8s the `mode` field is therefore not meaningful, and the enforced
invariant is that it must be **unset or `default`**.

Only **k8s** genuinely branches on `mode` — it selects mounting vs. copying vs. queuing a step:

| `mode` (k8s only) | Direction | Effect |
|-------------------|-----------|--------|
| `afm_mount` / `cos_mount` | load | Mount the asset into the pod instead of copying it. |
| `hf_pull` | load | Download from a HuggingFace repo. |
| `cos_pull` / `dmf_pull` | load | Queue a COS/DMF transfer step. |

For every **other** environment (skypilot, lsf, bash, docker, runpod, and the base mem/env handlers),
`mode` is ignored (dispatch is by store *type*). Declare `mode: default` (or omit it); a non-`default`
value is still accepted for backwards compatibility but logs a deprecation warning at pull/push time
(via `Environment._warn_non_default_mode`).

Each store type is implemented by a `pullasset_*` / `pushasset_*` method on the environment class — some
pull/push inline, others inject a built-in step (e.g. `hfpull`, `cosrclone`, `s3pull` / `s3push`, `lhpull`). Which methods an
environment provides, and whether they mount volumes or queue steps, is environment-specific: see
[environments](../environments/README.md#asset-stores) for the `environment.yaml` config and
[environment classes](../architecture/environment-classes.md) for the per-environment implementations.

## How a store is selected

Stores are auto-discovered and registered by the **URI class** they handle
([`src/gbserver/asset/assetstore.py`](../../src/gbserver/asset/assetstore.py)): a filename like
`hfstore.py` → `Hfstore`, which declares the URI classes it supports. At runtime the artifact's URI scheme
picks the URI class, which selects the store; when several stores could match, the longest `base_uri` /
`uri_regex` match wins.

## See also

- [Environments](../environments/README.md#asset-stores) — declaring `assetstores` in `environment.yaml`
- [Secrets](../secrets/README.md) — how store credentials are resolved
- [Builds](../builds/README.md#artifacts-inputs-and-outputs) — artifacts as target inputs/outputs
- [Environment classes](../architecture/environment-classes.md) — per-environment `pullasset_*`/`pushasset_*`
