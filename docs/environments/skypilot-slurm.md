# SkyPilot on SLURM

> **Audience:** operators configuring a `Skypilot` environment whose `default_cloud` is `slurm`.
> Read [skypilot.md](skypilot.md) first for the compute model and config common to all clouds; this
> page covers only what is SLURM-specific.

## SkyPilot patches

gbserver installs the PyPI SkyPilot release pinned in `pyproject.toml` (`skypilot==0.14.2`).
SLURM fixes we need that are not yet in that release live in
[`src/gbserver/utils/sky_patches.py`](../../src/gbserver/utils/sky_patches.py) and are applied
inside the SkyPilot API server, which is where provisioning runs:

- gbserver registers `sky_patches.SkyPatchesPlugin` in `sky_plugins.yaml` under its home directory
  (`$GB_HOME_DIR`, default `~/.granite.build`) and points the API server it starts there through
  `SKYPILOT_SERVER_PLUGINS_CONFIG`. SkyPilot installs the plugin in its main, uvicorn and executor
  processes. API servers started outside gbserver don't load it.
- An API server started before the plugin was registered is reported as an error at launch. Run
  `sky api stop` and gbserver starts it again with the patches.
- `sky_patches` refuses any SkyPilot version other than the pin, and each source edit must match
  exactly once, so an upgrade fails at server start instead of silently dropping a fix. To upgrade,
  bump both pins, then drop the fixes the new release already has and re-anchor the rest.

**Moving off the SkyPilot fork.** An existing venv keeps a git-installed SkyPilot, because it
reports the same version. Before starting gbserver:

- `pip install --force-reinstall --no-deps skypilot==0.14.2`, then `sky api stop`. gbserver refuses
  a git-installed SkyPilot with this hint.
- Remove any `lsf:` section, and `lsf` in `allowed_clouds`, from `~/.sky/config.yaml`. 0.14.2 has no
  LSF cloud, so loading such a config fails with `Found unsupported field 'lsf'`.
- `sky down` any SkyPilot-LSF clusters, or move `~/.sky/state.db` aside: 0.14.2 cannot read their
  records.

Optional knobs the patches add: `SKYPILOT_API_SERVER_WORKER_MAX_TASKS` (requests per API-server
worker before it is recycled; default 100, `0` disables), and a host rsync for container images
without rsync or apt-get, mounted through `slurm.container_mounts` as
`/opt/sky-host-tools/rsync: /usr/bin/rsync`. The per-cluster
[`uv_cache_dir`](#uv_cache_dir--shared-uv-cache-for-skypilots-runtime) setting is also a patch.

## Compute environment

With `default_cloud: slurm`, SkyPilot provisions onto an existing **SLURM** cluster. It reaches the
cluster over **SSH** (login node), submits the job to a partition, and runs the step on the allocated
compute node. gbserver materializes the SSH reachability config from the environment.yaml at launch
time, so the environment asset fully describes how to reach the cluster.

To stand up a local SLURM cluster for development and integration testing, see
[skypilot-slurm-setup.md](setup/skypilot-slurm-setup.md).

## SLURM-specific configuration

### `cluster_ssh_configs.slurm` — reachability

SkyPilot's SLURM provisioner reads `~/.slurm/config` (OpenSSH format). Inline the host entries and
gbserver materializes that file at launch:

```yaml
config:
  default_cloud: slurm
  cluster_ssh_configs:
    slurm:
      - Host: slurm-docker          # Cluster alias SkyPilot references (always literal).
        HostName: 127.0.0.1         # Each non-Host directive value is secret-name-or-literal.
        User: root
        Port: 2222
        IdentityFile: ~/.ssh/slurm_docker_key   # Path to a key already on the host.
        StrictHostKeyChecking: "no"
        UserKnownHostsFile: /dev/null
```

Keys are the **exact OpenSSH directive names**, so the env mirrors `~/.slurm/config` 1:1. Use either
`IdentityFile` (a path to a key already on the host) **or** `IdentityKey` (the key *contents*, typically
via a secret — gbserver writes a `0600` file and points `IdentityFile` at it); specifying both is an
error. The SSH private key and the cluster itself stay out-of-band — gbserver does not provision them.

Every non-`Host` directive value is **secret-name-or-literal** — when it exactly matches a secret name
in the space using this environment, the secret's value is what gets written to `~/.slurm/config`. See
[Secrets in `cluster_ssh_configs`](#secrets-in-cluster_ssh_configs) for how to set those secrets.

A host can instead authenticate via an already-issued rotating SSH cert (e.g. Smallstep `step`) with
`IdentityStepCert: true` in place of `IdentityFile`/`IdentityKey`:

```yaml
  cluster_ssh_configs:
    slurm:
      - Host: slurm-cluster
        HostName: SLURM_LOGIN_NODES      # Secret name (or literal) — as above.
        User: SLURM_LOGIN_USER           # The *login account*, not the cert's identity-provider
        IdentityStepCert: true           # principal — the two need not match; the remote host
                                         # reconciles them, not gbserver.
```

With `IdentityStepCert: true`, gbserver checks at launch that **some** currently loaded cert (e.g.
from `step ssh list`) is still within its validity window — a cert printed `Valid: forever` counts as
valid — then drops the directive. It never adds an `IdentityFile`/`CertificateFile` line, since the
cert is already in the local ssh-agent and its bytes rotate independently of this config; identities
in the agent that are *not* certificates (plain keys) are skipped, not errors. gbserver **never runs
`step ssh login` itself** (that needs interactive browser/OIDC auth it can't perform from a build
codepath); if no valid cert is loaded — or the `step` CLI is missing or unreachable — the build fails
fast with an actionable error telling you to run `step ssh login` yourself and retry. A falsy value
simply disables the check: the directive is dropped and never rendered (`IdentityStepCert no` is not
a real ssh option, and `ssh -F` would reject the whole config file over an unknown directive), and
it does not conflict with an `IdentityKey`/`IdentityFile` on the same host. The value must be a YAML
**boolean** — an unquoted `true`/`false` (or `yes`/`no`): a *quoted* `"no"` is a truthy non-empty
string and would turn the check **on** instead of off, so a non-boolean `IdentityStepCert` is
rejected when the environment loads. Do **not** set
`IdentitiesOnly` on an `IdentityStepCert` host: since no `IdentityFile` is ever added,
`IdentitiesOnly: "yes"` would tell `ssh` to offer no identities at all, so it would never offer the
agent-loaded certificate either — gbserver rejects this combination at materialize time.

gbserver merges this block into `~/.slurm/config` with last-writer-wins semantics: a differing
gbserver-managed block for the same alias is **overwritten** (so a stale or re-keyed entry self-heals
— no manual `rm ~/.slurm/config`); a *foreign* (non-gbserver) entry for the same alias is refused
(`SkypilotConfigCollisionError`) — gbserver never clobbers user-owned entries.
See [Inline SkyPilot config](skypilot.md#inline-skypilot-config-cluster_ssh_configs--cloud_config--aws_credentials).

#### The login key and `authorized_keys`

SkyPilot reaches compute nodes through an `sshd` that trusts only the cluster user's
`~/.ssh/authorized_keys`, and each launch appends SkyPilot's own key (`sky-key`) there if it is
missing. Build-runner pods start with an empty `~/.sky`, so SkyPilot would add a new key on every
build, and each standalone setup would add its own. gbserver therefore installs the launch target's
`IdentityFile`/`IdentityKey` as `sky-key` before a Slurm launch; the login key is already listed, so
nothing is appended. This is on by default; set `GBSERVER_SKYPILOT_REUSE_LOGIN_KEY=false` to keep
SkyPilot's own key. Limits:

- If login does not go through `authorized_keys` (`IdentityStepCert`, `AuthorizedKeysCommand`),
  SkyPilot's key is appended once per build (build runners) or once per machine (standalone).
- An existing `sky-key` is kept, since clusters still up may use it (from a Kubernetes step, another
  Slurm cluster, or an earlier standalone run). A launch to a cluster with a different login key then
  appends it once and logs a warning naming both keys. Standalone `~/.sky` persists, so a machine
  keeps its first key until switched (below).
- The installed `sky-key` has the login key's type (often ed25519, not RSA). Standalone, the `sky`
  CLI shares `~/.sky`, so your own launches use it too, and a launch to a cloud that accepts only
  RSA keys may fail.

##### Switching an existing machine

A machine that ran SkyPilot before has its own RSA `sky-key`, which is kept. To switch it to the
login key:

1. Check that `sky status` lists no clusters; `sky down` any that are up, since they use the old key.
2. Move the old pair aside: `mv ~/.sky/clients/<hash>/ssh ~/.sky/clients/<hash>/ssh.bak`, where
   `<hash>` is the content of `~/.sky/user_hash`.
3. Launch to the Slurm cluster through gbserver, which installs the login key. A plain `sky launch`
   before that restores the old key from SkyPilot's state database instead.
4. Remove the old key from the cluster's `authorized_keys`. SkyPilot keys are plain `ssh-rsa` lines
   with no comment, so check each against the keys that should be there (compare `ssh-keygen -lf`
   fingerprints) before deleting it.

#### Multiple login nodes (`HostName` list)

`HostName` may be a single value (above) **or** a list of interchangeable candidate login hostnames
sharing one `Host` block — the fit for a cluster reached through several equivalent login nodes:

```yaml
  cluster_ssh_configs:
    slurm:
      - Host: slurm-docker
        HostName:                     # Candidate login nodes for this one cluster.
          - login1.cluster.example.com
          - login2.cluster.example.com
        User: root
        IdentityFile: ~/.ssh/slurm_docker_key
```

Each candidate — or a scalar `HostName` — may instead name a **secret**, like any other directive.
Because `HostName` feeds candidate selection before rendering, its secret may hold one login node
**or several** (comma- or whitespace-separated), and every one joins the same failover pool:

```yaml
  cluster_ssh_configs:
    slurm:
      - Host: slurm-docker
        # Secret holding e.g. "login1.cluster.example.com,login2.cluster.example.com":
        HostName: SLURM_LOGIN_NODES
        User: SLURM_LOGIN_USER        # Any directive can name a secret the same way.
        IdentityKey: SSH_PRIVATE_KEY
```

At launch gbserver picks one candidate and writes it as a normal scalar `HostName`. The pick is
**sticky**: a candidate already written for this cluster in `~/.<cloud>/config` (for example by a
parallel launch that just failed over to a healthy node) is kept, so a failover is not undone by a
fresh random choice; only when nothing is written yet — or the written node is no longer a candidate —
is one chosen at random (spreading load across the login nodes). The `Host` alias stays fixed (it must
equal `cluster:`), so all candidates share this block's `User`/`Port`/`IdentityFile`/etc. A list of
*different* clusters still uses separate `Host` blocks with distinct aliases.

The candidates are also a **failover pool**. There is no up-front reachability probe (an earlier probe
held a login-node SSH slot waiting on slow banners and starved the control SSH SkyPilot opens next, so
a healthy cluster failed the launch). Instead, if provisioning fails with a transient SSH
control-plane error — a late banner, a wedged session, a key-exchange reset (`ValueError: Failed to
get partitions for cluster …`, `Connection timed out during banner exchange`, and the like) — gbserver
rewrites `~/.<cloud>/config` to the *next* candidate before the launch is retried, so a single wedged
login node is skipped rather than failing the build. Capacity failures (`Failed to acquire resources
in <partition>`) do **not** trigger failover — any login node would hit them alike — and neither do SSH
*auth* rejections, which never succeed on retry. Failover reuses the ordinary provision retry budget
(`GBSERVER_SKYPILOT_PROVISION_MAX_ATTEMPTS`); when the candidates are exhausted (or there is only one)
the genuine error surfaces, so a true outage is never hidden.

> **Failover is launch-time only.** The rotation happens *while provisioning*. Once a cluster is up,
> SkyPilot has pinned the chosen login node into the cluster handle, so its status polling, log
> streaming, and teardown all stay on that node — unlike the native-LSF SSH tunnel (see
> [lsf.md](lsf.md)), which re-selects a reachable node per operation. If the pinned node fails
> *after* provisioning, that operation fails against it; the next *launch* re-selects (and, being
> sticky, prefers the node already written unless it is rotated off). When the infra names no cluster
> (a bare `slurm` infra) but the environment declares exactly one host for that cloud, that host
> is the unambiguous launch target, so its candidates still fail over.

> **Re-keying caveat (test-only `GBTEST_SKY_SSH_RESET`).** Even after `~/.slurm/config` self-heals,
> SkyPilot reuses a persisted SSH ControlMaster socket keyed on `(host, port, user)` — **not** the key
> — so a changed `IdentityFile`/`IdentityKey` can be masked by a live connection until its
> `ControlPersist` window expires (300s, or up to 1 day on the interactive-auth path). To validate a
> credential change against a freshly edited key, set `GBTEST_SKY_SSH_RESET=true` in gbserver's
> environment: on each HPC launch gbserver then clears the persisted control sockets first, forcing
> re-authentication with the current key. This is a **test-only** toggle (manually set, unconditional
> — not idle-gated); production never clears sockets, since the socket root is shared by all of the OS
> user's SkyPilot SSH connections. It is not an environment-config key.

#### Secrets in `cluster_ssh_configs`

Every non-`Host` directive value is **secret-name-or-literal**: when the value exactly matches a secret
name in the space using this environment, the secret's value is what gets written to `~/.slurm/config`.
This is how a *private* environment can name its reachability requirements — `HostName`, `User`, the
key — without embedding cluster-internal hostnames, accounts, or key material in the asset; the space
that deploys it supplies the values.

`HostName` follows the same rule with one addition: it is resolved *before* login-node selection, so a
`HostName` secret may hold **several** interchangeable login nodes (comma- or whitespace-separated) and
all of them become failover candidates (see [Multiple login nodes](#multiple-login-nodes-hostname-list)).
For these directives a value that looks like a secret name (UPPER_SNAKE) but matches no secret falls
back to the literal, with a warning in gbserver's log — an SSH failure right after is the usual symptom
of a missing secret. `IdentityKey` is stricter, because it names key *contents*: a secret-looking value
with no matching secret fails the launch immediately instead of writing a garbage key file:

```text
SSH host 'mycluster': IdentityKey names secret CLUSTER_SSH_PRIVATE_KEY, which is not defined in this space.
Create it (see docs/environments/skypilot-slurm.md#secrets-in-cluster_ssh_configs) and retry.
```

The templated `skypilot-slurm` environment names its login nodes and user as literals from the
parameter file — they are not secrets (the rendered environment already names the cluster's paths,
account, and partitions in the clear), so a space running it defines exactly **one** secret, the
one the parameter file's `SSH_KEY_SECRET` names (`CLUSTER_SSH_PRIVATE_KEY` in the example
parameters):

| Secret | Holds |
|---|---|
| `CLUSTER_SSH_PRIVATE_KEY` | The SSH private key contents (`IdentityKey`). |

How you set it depends on the secret manager the space's `space.yaml` selects (see
[Secrets](../secrets/README.md) for the full backend docs); on a machine that already holds the
key, `gb secret create CLUSTER_SSH_PRIVATE_KEY --from-file ~/.ssh/<key>` is the quickest route:

- **`local`** — a file in the space's secrets dir (default
  `$GB_HOME_DIR/space_secrets/<space name>/`), with the value base64-encoded in `payload` and tagged
  `labels: [encode:base64]` — for a private key, `base64 < ~/.ssh/<key>` → `payload: <output>`.
- **`env`** — environment variables with the `GBSERVER_SECRET_` prefix, e.g.
  `GBSERVER_SECRET_CLUSTER_SSH_PRIVATE_KEY` (ideal for CI/CD and containers).
- **`ibmcloud`** — the secret of the same name in IBM Cloud Secrets Manager (read-only at build time).

### `cluster` / `zone`

- `cluster` is composed into `infra=slurm/<cluster>` for steps that don't set their own
  `resources.infra`.
- `zone` maps to the SLURM **partition** (submitted via `--partition`), composed as
  `infra=slurm/<cluster>/<zone>`. It is **omitted entirely when unset**, letting SLURM pick the
  cluster's default partition. A `zone` set **without** a `cluster` is rejected with a clear
  error: SkyPilot's `cloud/region/zone` grammar cannot place a partition without a cluster, so a
  bare `zone` would otherwise be silently mislabeled as the cluster — set a `cluster` too.

Both are resolved with the following precedence (highest first), so the partition can be set at
whichever layer is most convenient:

1. `resources.infra` on the step launcher — an explicit full infra string wins outright.
2. `resources.cluster` / `resources.zone` on the step launcher (from `step.yaml`, or `build.yaml`
   `config.launcher_config.resources`).
3. `cluster` / `zone` as plain top-level keys in the step/build `config` (e.g. a `zone:` in
   `build.yaml`).
4. `cluster` / `zone` in this `environment.yaml` `config`.

This precedence is implemented in `Skypilot._resolve_infra_and_zone` and applies to the `slurm`
cloud (other clouds consult only the step launcher's `resources`). Because the resolver ends by
falling back to the environment's own `config.cluster` / `config.zone`, this env-wide default is
**enforced for every step**, including step types not listed under `config.steps` (see
[Per-step-type config defaults](README.md#per-step-type-config-defaults-configstepstype)). A
`command` step with no `zone` of its own thus lands on the environment's partition, while the step
types listed under `config.steps` (`hfpull`, `hfpush`, `s3pull`, `s3push` and `dpk` in the
`skypilot-slurm` template)
take their per-type partition. For a real-cluster example, the SLURM integration fixtures
under `test-data/integration/standalone/buildrunner/skypilot_slurm_templated/` run on a SLURM site
(reached through its login nodes) via the templated `skypilot-slurm` environment, whose default
partition is the parameter file's `GPU_PARTITION`.

> **Those fixtures and the step build tests under `steps/` use the templated `skypilot-slurm`
> environment.** They resolve `space://home/environments/skypilot-slurm` through this repo's
> public space (`configurations/spaces/local`), whose `file://$GB_HOME/configurations/assets` base
> finds it once `make templated-envs` has rendered it from
> [`configurations/templates/environments/skypilot-slurm/environment.yaml`](../../configurations/templates/environments/skypilot-slurm/environment.yaml)
> and the developer's parameter file (see [Templated environments](README.md#templated-environments)).
> Rendered, it sets `cluster` and `zone` from the parameter file's `CLUSTER` and `GPU_PARTITION`, a shared
> `shared_workdir`, and the `cloud_config` workdir mapping described below, and authenticates to
> the SLURM login node with the SSH key held in the space secret `SSH_KEY_SECRET` names (see
> [Secrets in `cluster_ssh_configs`](#secrets-in-cluster_ssh_configs)).
>
> Using it needs network access to your site's login nodes and the site user's key, held in
> that space secret. Without a SLURM site, use the local Docker SLURM environment instead
> (`make slurm-setup`; see [skypilot-slurm-setup.md](setup/skypilot-slurm-setup.md)).

#### Override the partition (`zone`) per build

To run a target on a different partition than its environment declares, set `zone` in the build's
step `config` — no `environment.yaml` change needed. Either build-level layer above works. Because a
`zone` without a `cluster` is rejected (see above), also supply a `cluster` unless the environment
already sets one (the `skypilot-slurm` template does).

Layer 2 — under `launcher_config.resources` (wins over a top-level `zone`):

```yaml
# build.yaml
targets:
  my-target:
    environment_uri: space://home/environments/skypilot-slurm
    steps:
      - step_uri: space://steps/command
        config:
          launcher_config:
            resources:
              zone: gpu-high        # override the env's gpu-mid partition
              accelerators: "H200:1"  # a GPU partition may need a GPU request (see below)
              # cluster: mycluster  # only if the environment doesn't already set one
```

A build meant to run on any site's templated `skypilot-slurm` environment names no partition or
GPU model: the template renders `variables:` (`GPU_PARTITION`, `CPU_PARTITION`, `GPU_TYPE`) from
the site's parameter file, and the build references them (see
[Environment variables](README.md#environment-variables)). A GPU target sets no `zone` (the
environment's `config.zone` is already `GPU_PARTITION`):

```yaml
          launcher_config:
            resources:
              zone: "{{ environment.variables.CPU_PARTITION }}"     # a CPU-only target
              # accelerators: "{{ environment.variables.GPU_TYPE }}:1"   # a GPU target instead
```

Layer 3 — a plain top-level `zone` in the step `config` (shorter; overridden by any
`launcher_config.resources.zone`):

```yaml
        config:
          zone: gpu-high            # override the partition
          launcher_config:
            resources:
              accelerators: "H200:1"  # still needed on such a GPU partition
```

> **CPU-only steps belong on the CPU partition.** A site may reject a job that requests no GPUs
> on its GPU partition (for example: `sbatch: error: This job requests no GPUs, so it cannot
> run in gpu-mid`). For step types that never need a GPU, the `skypilot-slurm` template does this
> itself: its `config.steps` sends `hfpull`, `hfpush`, `s3pull`, `s3push` and `dpk` to
> `CPU_PARTITION`, and gives the four I/O steps an `sbatch_options.time` (`IO_TIME_LIMIT`,
> default 45 minutes; see the time limit note under
> [`sbatch_options`](#sbatch_options--slurm-sbatch-directives)). For any other
> step, such as `command`, only the build knows whether it needs a GPU, so a CPU-only step sets
> its zone:
>
> ```yaml
>         config:
>           zone: "{{ environment.variables.CPU_PARTITION }}"
> ```
>
> Nothing else is needed: the template puts the GPU constraint (`GPU_CONSTRAINT`) on the GPU
> partition (and an eval partition) in `cloud_config.slurm...partition_configs`, so a job on the
> CPU partition never gets it. See [`sbatch_options`](#sbatch_options--slurm-sbatch-directives).
>
> A step that does use GPUs stays on a GPU partition and requests them with
> `launcher_config.resources.accelerators`
> (`"{{ environment.variables.GPU_TYPE }}:1"` → e.g. `--gres=gpu:H200:1`).
> `compute_config.num_gpus_per_node` alone is **not** a GPU request on SLURM, so a step that sets
> only that is still rejected.

### Autostop is ignored

SLURM does not support cluster autostop, so gbserver forces `idle_minutes_to_autostop=None` on the
`slurm` cloud — any value you set is ignored. Per-step `cleanup_skypilot()` runs `sky down` after each
step, which releases the node allocation. If you queue more parallel steps than the cluster has nodes,
the surplus stay PENDING until earlier ones finish and free a node.

### `sbatch_options` — SLURM `#SBATCH` directives

By default a SkyPilot step inherits the partition's scheduling defaults (its
`DefaultTime`/`MaxTime`, default `--gres`, etc.). Set `sbatch_options` to a map
of SLURM directive names (without the leading `--`) to forward them verbatim to
the submitted job's `#SBATCH` lines — most commonly `time`, but also `qos`,
`account`, `constraint`, `nodelist`, and similar scheduling directives.

```yaml
# build.yaml — cap a step at four hours on a named QOS/account
steps:
  - step_uri: space://steps/command
    config:
      launcher_config:
        sbatch_options:
          time: "4:00:00"       # -> #SBATCH --time=4:00:00
          qos: high             # -> #SBATCH --qos=high
          account: my-project   # -> #SBATCH --account=my-project
```

Values use SLURM's own formats — e.g. `time` accepts bare minutes (`240`),
`MM:SS`, `HH:MM:SS` (`"4:00:00"`), or `D-HH:MM:SS` (`"7-00:00:00"`).

> **Set `time` on short jobs.** With no `time`, SkyPilot asks for the partition's
> `MaxTime` (its `DefaultTime` only when `MaxTime` is `UNLIMITED`), which can be
> days. The backfill scheduler starts a lower-priority job early only if it ends
> before the resources it uses are promised to higher-priority jobs, so a small job
> with a days-long limit waits on `Priority` even with idle nodes. The limit counts
> from when the job starts (container import, SkyPilot's runtime setup on the node,
> the step's `setup`, then its `run`), not time in the queue; a job that runs past it
> is killed by SLURM. SkyPilot checks only the format of `time`, not that it fits the
> partition, so a value above the partition's `MaxTime` leaves the job pending
> (`PartitionTimeLimit`) or rejected.
>
> The `skypilot-slurm` template gives its I/O steps (`hfpull`, `hfpush`, `s3pull`,
> `s3push`) a limit through `config.steps`, from the optional `IO_TIME_LIMIT`
> parameter (default `"00:45:00"`). A build can't set those auto-queued steps'
> `launcher_config`, so set `IO_TIME_LIMIT` in the site's parameter file to raise it
> for very large transfers. These steps always retry, so a transfer killed at the
> limit is relaunched, up to the environment's `retry.max_retries` times: a limit
> that is too small shows up as repeated relaunches, not one clear failure. A build
> sets its own steps' limits as above.

> **Some directives are managed by SkyPilot and silently dropped from
> `sbatch_options`.** SkyPilot generates a set of `#SBATCH` lines itself from the
> provisioned resources and **removes** those keys from `sbatch_options` (logging
> a warning only into the provisioning log, not the build output). Setting them
> here is a no-op — a value like `gres: "gpu:2"` never reaches SLURM and the step
> can land on a CPU-only allocation while the build still reports success. Use
> the first-class field instead:
>
> | Protected key (dropped) | Set this instead |
> |---|---|
> | `gres` | `launcher_config.resources.accelerators` — typed `"H100:2"` → `--gres=gpu:H100:2`, or untyped `":2"` → `--gres=gpu:2`. Always quote the value (a YAML int like `2` errors, and a bare `"2"` is read as *type* `2`, count 1 → `--gres=gpu:2:1`). |
> | `cpus-per-task` | `compute_config.num_cpus_per_node`, or `resources.cpus` |
> | `mem` | `compute_config.total_memory_per_node` on a cluster that tracks memory, or `resources.memory` (see [Step memory](#step-memory-total_memory_per_node)) |
> | `partition` | the `infra` string / `zone` (`"slurm/<cluster>/<partition>"`) — see [`cluster` / `zone`](#cluster--zone) |
> | `nodes` | `compute_config.num_nodes` — plumbed to `sky.Task.num_nodes`, from which the provisioner generates `--nodes` (see [Multi-node jobs and NCCL](#multi-node-jobs-and-nccl)) |
>
> `nodes`, `job-name`, `output`, and `error` are likewise SkyPilot-managed.
> Multi-node is driven by `compute_config.num_nodes` (or a step/build
> `launcher_config.num_nodes`): the launcher resolves it to `sky.Task.num_nodes`
> and the provisioner derives `--nodes` from it, so a `nodes` key inside
> `sbatch_options` is still dropped. A `num_nodes` placed under `resources` is
> ignored with a warning — it is a task field, not a resources one. Confirmed to
> pass through unchanged: `time`, `qos`, `account`, `constraint`, `nodelist`.

It resolves per step, merged **per key** (highest precedence last), so a step can
override one directive while inheriting the rest:

1. `sbatch_options` in this `environment.yaml` `config` (env-wide default).
2. `sbatch_options` on the step launcher (`step.yaml`).
3. `config.launcher_config.sbatch_options` in the build.yaml step (wins).

gbserver passes the merged result to SkyPilot as a task-level override. SkyPilot merges its own
`cloud_config.slurm` options global < `cluster_configs.<cluster>` <
`cluster_configs.<cluster>.partition_configs.<partition>` < task, so a value from any of the three
layers above beats a per-partition one. To give one partition a directive that the others don't
get, put it in `partition_configs` and not in `config.sbatch_options`. The `skypilot-slurm`
template does this with its GPU constraint, so CPU-partition jobs never get it.

Notes:

- `time` requests a ceiling; it **cannot exceed** the partition's `MaxTime` —
  SLURM rejects a job whose `--time` is above the partition limit, so keep it at
  or below what the partition (or admin) allows.
- It is a **SLURM-only** knob (maps to SkyPilot's per-task SLURM
  `sbatch_options`). On aws/kubernetes it is a no-op (a WARNING is logged if set).
- For a containerized GPU step, gbserver can additionally **generate** a typed
  `gpus-per-node` directive and the `NVIDIA_*` export list Pyxis needs — opt-in
  per environment via `slurm_gpu_sbatch_directives: true` (off by default; the
  `skypilot-slurm` template sets it). An explicit `sbatch_options` value still
  wins per key — but the generated directive is `gpus-per-node`, so overriding
  the GPU type/count means setting `gpus-per-node` yourself: an explicit `gpus`
  is a *different* key, and both would be emitted. See the GPU note under
  [No `image_id` on bare-host clusters](#no-image_id-on-bare-host-clusters).

### Step memory (`total_memory_per_node`)

gbserver applies a step's `compute_config.total_memory_per_node` as `#SBATCH --mem` only on a
cluster that schedules memory as a consumable resource. Before the first launch that needs it,
gbserver reads the cluster's `SelectTypeParameters` (`scontrol show config`, cached for an hour).
When gbserver sends no memory, SkyPilot's SLURM catalog decides `--mem` itself:

| `SelectTypeParameters` | gbserver sends | The job gets |
|---|---|---|
| `CR_CPU_Memory`, `CR_Core_Memory` (combined values like `CR_Core_Memory,CR_ONE_TASK_PER_CORE` too) | the step's memory | `--mem` of the declared size (e.g. 10 GiB for the built-in `hfpull`/`hfpush`). |
| `CR_CPU`, `CR_Core` | nothing | no `--mem`, so the partition default. SkyPilot omits it because a `--mem` request can fail to schedule there. |
| Can't be read (SSH error, or no answer within 60 s) | nothing (gbserver logs a WARNING) | usually `--mem` = 1 GB per requested CPU. SkyPilot runs its own check, with no time limit, and assumes memory is tracked unless it finds otherwise. |

A step without `total_memory_per_node` also gets SkyPilot's 1 GB per CPU on a memory-tracking
cluster. That is what starved `hfpull` (`num_cpus_per_node: 1`) on a SLURM site before this was
applied: 1 GB is too little for an `hf download` of a multi-GB repo.

Any `launcher_config.resources.memory` key (in the step, build, or the environment's `steps:`
overrides) wins over the step memory, and the cluster isn't probed then:

- A size (e.g. `memory: "16"`) is sent as-is.
- `memory: 0` sends no `--mem` at all; SkyPilot allows 0 on SLURM and leaves the directive out.
  On a memory-tracking cluster that's the only way to turn `--mem` off, for example for a
  partition whose own `SelectTypeParameters` override doesn't track memory: gbserver reads the
  cluster-wide value only.
- `memory: null` drops the step memory, and SkyPilot applies its own default (see the table
  above): on a memory-tracking cluster that's still `--mem` of 1 GB per CPU, or 4 GB per CPU with
  GPUs.

The probe needs to know the cluster. With a bare `slurm` infra (no `slurm/<cluster>`), gbserver
probes the environment's one declared host. If it declares several, gbserver sends nothing and
SkyPilot checks every cluster in `~/.slurm/config`.

### No `image_id` on bare-host clusters

Setting `image_id` on a launcher runs the job in a container, which on SLURM **requires the Pyxis SPANK
plugin**. On a bare-host SLURM cluster (including the local Docker fixture), omit `image_id` or the
launch fails with `NotSupportedError`; the `run:` command then executes directly on the compute node.

> **Container images must be Debian/Ubuntu-based (apt).** When running in a container, SkyPilot
> bootstraps its in-container SSH shim with `apt-get`, so only Debian-based images are supported (see
> the SkyPilot [Docker containers docs](https://docs.skypilot.ai/en/latest/examples/docker-containers.html)).
> A non-Debian image (e.g. a Fedora/RPM `quay.io/fedora/...` image) pulls fine but fails during job
> setup — enroot launches it, the `apt-get` step exits non-zero, and the failure surfaces only as a
> generic `ResourcesUnavailableError: Failed to acquire resources in <partition>`. Confirm with
> `sacct -j <job_id> --format=JobID,State,ExitCode,Reason`: the container-setup sub-steps show
> `FAILED 1:0` while the host-side steps complete. The image must also grant passwordless `sudo` (or run
> as root).

> **GPU steps needing runtime CUDA JIT compilation**: a plain `python:slim`/`ubuntu` base with only
> pip-installed `nvidia-*-cu12` wheels has no `nvcc`/dev toolkit, so anything that JIT-compiles CUDA at
> runtime (`torch.compile`/Inductor, raw Triton kernels, FlashInfer's JIT sampler) fails with
> `libcuda.so cannot found!` or `Could not find nvcc`. Build your step's image `FROM` an NGC CUDA
> **devel** tag directly (e.g.
> [`steps/train/distill/images/gpu/Dockerfile`](../../steps/train/distill/images/gpu/Dockerfile)/
> [`README.md`](../../steps/train/distill/images/gpu/README.md), the distillation steps' shared GPU image). That
> image's own README covers two residual gaps it does NOT solve, split across two different layers:
> the generated Pyxis GPU sbatch directives (opt-in via
> `slurm_gpu_sbatch_directives: true` — see
> [`sbatch_options`](#sbatch_options--slurm-sbatch-directives)) already set
> `NVIDIA_VISIBLE_DEVICES`/
> `NVIDIA_DRIVER_CAPABILITIES` so pyxis actually injects the host's driver libraries into the
> container (without it, pyxis's NVIDIA hook sees `NVIDIA_VISIBLE_DEVICES` unset, defaults to
> `"void"`, and skips injection entirely — no `ldconfig` can fix a library that was never injected);
> but once injected, the container's own `/etc/ld.so.cache` is still stale (built at image time, never
> refreshed), so Triton's driver discovery (`ldconfig -p` first, `LD_LIBRARY_PATH` only as a fallback)
> still won't find it until a step's own launch script runs `ldconfig` as root at container start —
> that part stays a genuine per-consumer concern, pip/uv can also still shadow the toolkit at the
> package level regardless of either fix.
>
> Without `slurm_image_cache`, Pyxis's own enroot import runs inside each job and its result is
> confirmed per-node (node-local storage, not shared) — the first job to land on a given node after
> an image changes pays a real cold-import cost; that's expected, not a hang. The shared `.sqsh`
> cache below exists precisely to remove that cost.

### `slurm_image_cache` — shared `.sqsh` image cache

Given a registry `image_id`, SkyPilot's SLURM driver passes `registry#path` to Pyxis, which runs a full
`enroot import` inside the job's allocation and discards the result when the job ends. enroot's own
cache is node-local and only covers the layer download, so every launch pays the whole import again.
On one site that is about 22 minutes for a 5 GB eval image, with the GPU idle.

`slurm_image_cache` makes gbserver import each image once into a shared squashfs file and launch from
that file:

```yaml
config:
  slurm_image_cache:
    share_path: /proj/granite-build/g4os   # files live in <share_path>/enroot/
    partition: cpu                         # where the import job runs
    sbatch_options:                        # extra #SBATCH directives for the import job
      account: grp_granite_dot_build
      qos: cpu
    # Optional:
    # timeout_seconds: 18000               # give up waiting (queueing included) and fall back
    # poll_interval_seconds: 30
    # ssh_timeout_seconds: 120
    # known_hosts:                         # pin the login nodes' host keys (see below)
    #   - "login1.example.org ssh-ed25519 AAAA..."
    # enabled: false                       # turn it off without deleting the block
```

Before a SLURM container step launches, gbserver checks over SSH (the `~/.slurm/config` alias) whether
`<share_path>/enroot/<image>.sqsh` exists and is a flat root filesystem. On a hit, `image_id` becomes
that path, which the driver hands to Pyxis unchanged, and the container starts in seconds. On a miss,
gbserver submits one short job on `partition` (the login nodes have no `enroot`) that imports the image,
waits for it, then launches from the new file. The GPU job is not submitted until the image is ready.
The import job defaults to 16 CPUs, 64 GB and a 3-hour limit; override them in `sbatch_options` (a
`null` value drops a default). gbserver waits up to `timeout_seconds` (default 5 hours), counted once it
holds the image's lock and including the import job's queue time; keep it above the job's `time`, or a
healthy import that started late is abandoned. An import gbserver gives up on is cancelled only if that
gbserver submitted it. Allow for the image size: the 20 GB NeMo-RL image took 72 minutes, nearly all of it
download and extract. For a large image the first launch therefore takes about as long as before, but no
GPU is allocated while it waits; later launches start in seconds. Its log goes to `<share_path>/enroot/logs/gb-image-import-<hash>-<jobid>.out`.

Concurrent launches of one image import it once:

- targets of one build that use the same image share a single import job;
- a second gbserver finds a running import of the same file by its job name and waits on it;
- the job takes `flock` on `<image>.sqsh.lock` and re-checks under it, so concurrent imports of one
  image serialize.

The job imports to a job-unique temporary file and renames it into place only after checking that it
has `/bin/sh`, so a killed or failed import never leaves a truncated or layered `.sqsh` at the final
name. It does not flatten a layered image. Layered files come from an `enroot-mksquashovlfs`
wrapper, which the import job does not install, and a plain `enroot import` writes a flat root
filesystem. If one ever came out layered, the job would refuse it, and that image would launch from
the registry every time; the import job's log says why.

gbserver checks for and imports the image over SSH using the `~/.slurm/config` alias, with its own
`~/.slurm/gbserver_known_hosts` file. By default a login node's host key is recorded on first contact and
must match afterwards (`StrictHostKeyChecking=accept-new`), so a fresh gbserver host needs no
`~/.ssh/known_hosts` entry. To trust only known keys instead, list them in `known_hosts` (lines as
`ssh-keyscan` prints them); gbserver then writes exactly those to the file and checks strictly. Without
either, `BatchMode` would refuse an unknown host and every launch would quietly fall back to the registry.

A malformed block (a bad path, partition or `sbatch_options` key or value, a non-positive interval) is
rejected when the environment loads. Partition names and `sbatch_options` keys and values are
allowlisted because they become `#SBATCH` lines in the import script.

File names are the image reference with `/` and `:` replaced by `-` (`registry.example.com/a/b:tag` →
`registry.example.com-a-b-tag.sqsh`).

The cache never fails a launch. If the import fails, times out or the login node is unreachable, gbserver
logs a warning and launches from the registry reference as before. An `image_id` that is already a
`.sqsh` path is used as is. Without `slurm_image_cache`, or on any other cloud, nothing changes.

A tag that is re-pushed with new content keeps its old cached file. Delete the `.sqsh` to re-import it,
or use a new tag (the image builds in this repo already tag by commit).

### `uv_cache_dir` — shared uv cache for SkyPilot's runtime

Every step launches its own SkyPilot cluster, and each cluster builds a `skypilot-runtime` venv with
uv: CPython 3.10 and about 100 packages. SkyPilot keeps uv's wheel cache in `/tmp/uv_cache_<uid>` on
each compute node, and CPython and the uv binary under the per-cluster `$HOME`, which teardown
deletes. So every cluster downloads CPython again, and a cluster on a node without that cache also
downloads every package again. On BlueVela that took 6 min 10 s of an 8 min 42 s runtime setup.

`uv_cache_dir` puts the wheel cache and the CPython installs on the cluster's shared filesystem, so
only the first cluster downloads them. When the cluster has a SkyPilot `workdir` and `uv_cache_dir`
is not set, it defaults to `<workdir>/.sky_uv`, next to `.sky_clusters`; the `workdir` is the one
SkyPilot resolves, with `$VAR`s expanded on the login node. Without a `workdir` there is no default
and SkyPilot's node-local `/tmp` cache stays. So this example needs no `uv_cache_dir` line:

```yaml
config:
  cloud_config:
    slurm:
      cluster_configs:
        bluevela:
          workdir: /proj/data-eng/llmb-read-write
          # Implied: uv_cache_dir: /proj/data-eng/llmb-read-write/.sky_uv
          # Another folder:   uv_cache_dir: /proj/data-eng/llmb-read-write/uv
          # Node-local cache: uv_cache_dir: false
```

- The default applies to every Slurm environment with a `workdir`, including existing ones, from
  the gbserver release that adds it. Set `uv_cache_dir: false` on a cluster to keep SkyPilot's
  node-local `/tmp` cache there, for example when the shared filesystem has no file locks between
  clients (see below). In the skypilot-slurm environment template, the `UV_CACHE_DIR` parameter
  sets another path, `false` renders `uv_cache_dir: false`, and `""` or leaving it out keeps the
  default.
- A set path must be absolute, visible from every compute node, and under the SkyPilot `workdir`.
  Only the `workdir` is mounted into a step's container (see the container item below). `/` and
  paths with a `..` segment are refused. If the `workdir` gives a default that breaks these rules,
  gbserver skips the default (with a debug log) and the cluster uses the node-local cache.
- gbserver exports `UV_CACHE_DIR=<uv_cache_dir>/uv_cache_<account>` and
  `UV_PYTHON_INSTALL_DIR=<uv_cache_dir>/uv_python_<account>` before every command SkyPilot runs on
  the cluster's nodes, in place of SkyPilot's `/tmp` export. `<account>` is SkyPilot's submit user
  when there is one, otherwise the SSH `User`. It is fixed in the path before the command is sent:
  inside a container, commands run as uid 0 (`--container-remap-root`), so `$(id -u)` cannot tell
  accounts apart.
- Before each export, the node creates `uv_cache_dir` with mode 1777 (as `/tmp`) if it is missing,
  whatever the umask, then the two folders (mode 700) if they are missing. It checks that each
  folder is a directory, not a symlink, owned by the account the command runs as, and not writable
  by group or others; and that `uv_cache_dir` itself is not writable by group or others, or has the
  sticky bit set. If a check fails, the command uses SkyPilot's node-local `/tmp` cache and prints
  a warning starting `gbserver: uv_cache_dir:` to stderr, once per node of each cluster. Runtime
  venvs run the CPython they find in `uv_python_<account>`, so an account that could write or
  replace another account's folder could change what that account's clusters run; the checks
  refuse such a folder.
- With one account, any folder that account owns and others cannot write works. Several accounts
  share `uv_cache_dir` when people with their own SSH `User` share a `workdir`, or with SkyPilot's
  `submit_as_user`. Each account needs its own `uv_cache_<account>` and `uv_python_<account>`.
  Either an administrator creates them, owned by each account, in a parent only the administrator
  can write, or the parent is mode 1777 so each account creates its own and no other account can
  rename it. The node creates a missing `uv_cache_dir` with mode 1777, so the default works for
  several accounts. A `uv_cache_dir` that already exists keeps its mode: one that is group-writable
  without the sticky bit (775, from umask 002) sends every account to the `/tmp` cache, and one that
  others cannot write (755, from umask 022) gives the cache to its owner only. Run
  `chmod 1777 <uv_cache_dir>` to share it. A folder another account created first fails the
  ownership check, and that account's clusters use the `/tmp` cache.
- If a command already has `UV_PYTHON_INSTALL_DIR` set, for example from an image's
  `ENV UV_PYTHON_INSTALL_DIR=/python`, that value is kept, so uv still finds the Pythons in the
  image. `UV_CACHE_DIR` is always replaced, as SkyPilot's own export replaces it.
- Inside a container, the same export applies. If the container does not mount the path (the
  `workdir` is mounted; see [`workdir`](#workdir-containerized-steps)), uv writes the cache into the
  container's own filesystem, which is discarded with the container, and the setting saves nothing
  for that cluster.
- The step's own commands run with the same two variables. A step that runs uv uses the shared cache
  too; one that does not is unaffected.
- uv takes file locks on its cache. Concurrent launches from several nodes are safe only if the
  shared filesystem supports file locks between its clients, as GPFS and NFS with `lockd` normally
  do. Two clusters that start at once on an empty cache may both download.
- The cache only grows. `uv cache prune` (with `UV_CACHE_DIR` set to the folder) removes unused
  entries. Delete `uv_cache_<account>` only when none of the account's clusters are launching: a
  cluster that is running `uv pip install` while it is deleted can fail its runtime setup. The next
  cluster fills it again. Each cluster's runtime venv uses the CPython build in
  `uv_python_<account>`, so delete that folder, or run `uv python uninstall` there, only when none
  of the account's clusters are running.
- The runtime venv, `$HOME` and the uv binary stay per cluster.
- The setting is registered by gbserver's SkyPilot patches. An API server started by an older
  gbserver refuses it (`Found unsupported field 'uv_cache_dir'`) and the launch fails, so upgrade
  gbserver and run `sky api stop` before an environment sets it. The `<workdir>/.sky_uv` default
  starts once the API server runs the new patches.

With `uv_cache_dir: false`, or without a `workdir` and `uv_cache_dir`, nothing changes.

### `workdir` (containerized steps)

A containerized step (`command_config.image` set) runs its `run:` inside an enroot container whose
filesystem is **not** the compute node's. The SkyPilot SLURM backend bind-mounts only three host
paths into that container: the account home, the ccache dir, and the SkyPilot **`workdir`**
(SkyPilot's `sky/provision/slurm/instance.py` builds `--container-mounts` as `home:home`,
`ccache:ccache`, and `workdir:workdir`, the last only when `workdir` is set and differs from home).
It does **not** identity-mount `/proj`. So unless `shared_workdir` falls under a mounted path, the
per-run `$GB_BUILD_WORKDIR` does not exist inside the container: the launcher's `cd
"$GB_BUILD_WORKDIR"` `mkdir`s it in the container's ephemeral writable overlay, the step writes its
output there, the overlay is discarded at teardown, and the separate bare `hfpush` step then fails
with `out does not exist` (or `<path> does not exist`).

**Fix:** set the SkyPilot `workdir` to an ancestor of (or equal to) `shared_workdir` via the
environment's `cloud_config` block, which is deep-merged into `~/.sky/config.yaml` at launch. The key
path is `slurm.cluster_configs.<cluster>.workdir` (`<cluster>` is the `cluster:` name):

```yaml
config:
  shared_workdir: /proj/data-eng/llmb-read-write/builds/
  cloud_config:
    slurm:
      cluster_configs:
        mycluster:                                   # must match config.cluster
          workdir: /proj/data-eng/llmb-read-write/builds   # ancestor of shared_workdir
```

With this, the enroot container mounts `/proj/data-eng/llmb-read-write/builds` identity, the container's
`cd "$GB_BUILD_WORKDIR"` lands on the real shared filesystem, and a relative output path (e.g. `out/`)
is visible to the downstream `hfpush`. No `build.yaml` change is needed.

Constraints and notes:

- **`workdir` must be an ancestor of (or equal to) `shared_workdir`** so the derived
  `$GB_BUILD_WORKDIR = <shared_workdir>/builds/<build_id>/runs/<targetrun_id>/` falls inside the
  `workdir:workdir` bind mount.
- **`workdir` must not equal the account home** (`remote_home_dir`); when it does, the backend adds no
  extra mount and the fix is inert.
- **Bare steps don't need this** — they run on the host and see `shared_workdir` directly. `workdir` is
  only required once a step runs in a container.
- **Pulled inputs need to be under the mount too.** An `s3://` / `cos://` input defaults to
  `<shared_workdir>/cos_cache`, so it falls inside `workdir` whenever `shared_workdir` does. An
  explicit storeload `cache_path` (for hf or COS) that sits outside `workdir` is invisible to a
  containerized step.
- **Side effect:** SkyPilot relocates its cluster home to `<workdir>/.sky_clusters/<cluster>`. This is
  benign and does not collide with gbserver's `<shared_workdir>/builds/...` run tree.

### `container_mounts` (extra container bind mounts)

`workdir` covers the per-run build tree, but a containerized step that reads or writes anywhere
**else** on the shared filesystem needs that path mounted too: the SLURM backend's
`--container-mounts` starts from only `home:home`, `ccache:ccache`, and `workdir:workdir`. The
`container_mounts` key (a `slurm.cluster_configs.<cluster>` sibling of `workdir`, deep-merged into
`~/.sky/config.yaml` at launch) adds host paths, mapped container path → host path with an optional
`mode`:

```yaml
config:
  cloud_config:
    slurm:
      cluster_configs:
        mycluster:                             # must match config.cluster
          container_mounts:
            /proj:
              host_path: /proj
              mode: rw
```

This example, from one GPFS site, mounts the whole `/proj` tree identity, so inputs and outputs
staged anywhere under `/proj` are visible in-container regardless of which group tree holds them,
and every node of a multi-node job sees an identical layout. It replaced that site's earlier,
narrower `/proj/granite-build`-only mount and matches the mount set the site's operators
validated for multi-node NCCL training (`container_mounts=/proj:/proj` in their reference sbatch script). Nested overlap with
`workdir` is fine: bind mounts of the same underlying filesystem coexist.

### Multi-node jobs and NCCL

Multi-node is requested per step with `compute_config.num_nodes` (a step/build
`launcher_config.num_nodes` also works; a `num_nodes` under `resources` is ignored with a warning).
The launcher maps it to `sky.Task.num_nodes`, from which the provisioner derives `--nodes`, and the
SkyPilot SLURM executor (`sky/skylet/executor/slurm.py`) runs one task per node
(`--ntasks-per-node=1`, `--kill-on-bad-exit`) while re-asserting `SKYPILOT_NODE_RANK` and
`SKYPILOT_NODE_IPS` on each node at run time — the rank/rendezvous inputs torchrun-based steps
(e.g. the `logit-distill` step) consume for `--node_rank`/`--nnodes`. No PMIx or hostfile plumbing is
needed; `MASTER_ADDR`/`MASTER_PORT` come from the step's own launcher script.

No device mounts were needed for NCCL on that site: enroot's own device hook carries `/dev` into
the container (with `/dev/shm` explicitly mounted even under `ENROOT_RESTRICT_DEV`), and the site
operators' multi-node all-reduce reference runs on exactly the `home + ccache + workdir + /proj` mount set
this environment produces. If a future step needs an additional shared path, add it via
[`container_mounts`](#container_mounts-extra-container-bind-mounts), not device nodes.

NCCL diagnostics and tuning (`NCCL_DEBUG`, `NCCL_DEBUG_SUBSYS`, `NCCL_DEBUG_FILE`, ...) belong to
the **recipe/build layer** — a step-level `sbatch_options.export` or the recipe's NCCL parameters —
never to the environment-wide default and never to step images: they are run-scoped knobs, not
cluster identity. An explicit `export` is merged with the generated Pyxis `NVIDIA_*` items item by
item (`_merge_sbatch_export_items` in `src/gbserver/environment/skypilot.py`), so setting
`export: NCCL_DEBUG=INFO` on a step cannot accidentally drop the generated CUDA-visibility
directives. `--exclusive` (useful for clean multi-node performance comparisons) is likewise per
step, via `sbatch_options.exclusive: true`.

## Example `environment.yaml` (bare-host SLURM)

This is the pattern used by the
[`skypilot_slurm` integration test](../../test/integration/standalone/buildrunner/skypilot_slurm/)
against the local Docker SLURM cluster from [skypilot-slurm-setup.md](setup/skypilot-slurm-setup.md). No
`image_id` is set because the local cluster has no Pyxis plugin.

```yaml
name: slurm-local
type: Skypilot
config:
  default_cloud: slurm
  cluster: slurm-docker
  zone: normal                  # SLURM partition.
  idle_minutes_to_autostop: 0   # Ignored on SLURM; per-step `sky down` handles teardown.
  shared_workdir: /shared       # Path shared across slurmctld/c1/c2 in the local Docker fixture.
                                # HF cache defaults to /shared/hf_cache via this declaration.
  cluster_ssh_configs:
    slurm:
      - Host: slurm-docker
        HostName: 127.0.0.1
        User: root
        Port: 2222
        IdentityFile: ~/.ssh/slurm_docker_key
        StrictHostKeyChecking: "no"
        UserKnownHostsFile: /dev/null
assetstores:
  - store_uri: space://assetstores/hf
    pull:
      - mode: default
    push:
      - mode: default
```

A `command` step on this env runs directly on the compute node when no image is
given (leave `command_config.image` empty so `image_id` resolves to empty and the
launcher runs on the bare node; set it to run inside a container instead):

```yaml
environment_configs:
  Skypilot:
    default_launcher: command
    launchers:
      command:
        type: skypilot
        monitors:
          - skypilot_monitor
        config:
          # image_id resolves to "" when command_config.image is empty — runs
          # directly on the SLURM compute node.
          image_id: '{{ ("docker:" ~ config.command_config.image) if config.command_config.image else "" }}'
          resources:
            cpus: "1+"
            memory: "1+"
          run: |
            {{ config.command_config.command }}
    monitors:
      # References the shipped monitor library (builtins/monitors/skypilot) as-is —
      # no inline event rules to maintain. It carries the standard GB_ARTIFACT_*
      # convention (GB_ markers, with the legacy LLMB_ prefix dual-accepted, and the
      # `binding` field) plus the default poll/log_retrieval profile; a build.yaml step
      # `config.poll_interval_seconds` flows through the monitor's own `| default(...)`
      # template (see the `command` step at
      # src/gbserver/builtins/steps/skypilot/command/step.yaml).
      skypilot_monitor:
        ref: space://monitors/skypilot
```

## See also

- [SkyPilot overview](skypilot.md) — compute model, launcher fields, inline-config rules
- [Local SLURM setup](setup/skypilot-slurm-setup.md) — bring up a Docker SLURM cluster + local S3 store
