# LSF (`Lsf`) environment

> **Audience:** operators configuring a native `Lsf` environment and step authors targeting it.
> For the common schema and `event_configs` see [Environment overview](README.md).

## Compute environment

The **Lsf** environment submits each step to an **IBM LSF** cluster with `bsub`, reaching the cluster
over **SSH** (login nodes), staging job scripts and assets to a remote workspace, and tailing the job
log to emit build events. This is the *native* LSF path — gbserver builds and submits the `bsub`
command itself.

> LSF can also be reached **through SkyPilot** ([skypilot-lsf.md](skypilot-lsf.md)), where SkyPilot's
> LSF provisioner submits the job. Use the native `Lsf` type when you want gbserver's SSH workspace
> management and `bsub` lifecycle directly; use SkyPilot-LSF for a single environment definition that
> shares a launcher shape with other clouds.

The implementation is [`Lsf`](../../src/gbserver/environment/lsf.py).

## Templated environment

> **Work in progress.** The `lsf` template, the Lsf `command` step and the native-LSF build test
> (`test/integration/ibm/buildrunner/lsf/test_1step.py`) are so far checked only by unit tests.
> They have not yet run on an LSF cluster: that waits on a compute environment to verify the
> build tests against (tracked in ibm-granite/granite.build#916).

To run builds (and the native-LSF build test) on your own cluster without writing an
`environment.yaml` by hand, render the shipped template
[`configurations/templates/environments/lsf/`](../../configurations/templates/environments/lsf/environment.yaml)
from a private parameter file (start from its `example-parameters.yaml`):

```bash
make templated-envs ENV_PARAMS_DIR=<dir>    # <dir>/lsf.yaml fills the template
```

Builds then use `environment_uri: space://home/environments/lsf`. The template covers every key
below; its `variables:` give `QUEUE` and `GPU_MODEL` as `{{ environment.variables.* }}`. Define the
secret its `SSH_KEY_SECRET` names in the space you run builds in. See
[the templates README](../../configurations/templates/environments/README.md).

## Site requirements

The LSF job scripts assume these on the cluster. The template can't set them:

- **conda on the compute nodes.** When `conda` isn't on PATH, the job wrapper
  (`llmb_lsf_wrapper.sh`) sources `/opt/share/miniconda/etc/profile.d/conda.sh`, and the job
  exits if conda still isn't available.
- **The helm-merge conda env**, for a step that ships `values.yaml` files: the wrapper activates
  `LLMB_LSF_HELM_MERGE_EMULATION_CONDA_ENV`, whose default is a path on the cluster it was
  written for. Set it on another site.
- **A shared filesystem** for `remote_dir` and the asset caches, seen by the login and compute
  nodes.

Making the first two configurable is part of verifying the template on a cluster
(ibm-granite/granite.build#916).


## `environment.yaml`

```yaml
name: my-lsf-env
type: Lsf
config:
  workspace:
    local_dir: /tmp/gbserver/lsf    # Local staging directory (non-SSH mode only).
                                    # Default: <DEFAULT_ROOT_WORKSPACE_DIR>/env_lsf
    remote_dir: /gpfs/workspace     # Remote directory on the LSF cluster. Required in SSH mode;
                                    # base path for all copied job scripts and outputs.

  authentication:
    use_ssh: true                   # Use SSH to reach the LSF cluster. Default: true.
    copy_method: scp                # Asset transfer method: "scp" or "rsync". Default: scp.
    ssh_port: 22                    # SSH port. Default: 22.
    ssh_max_sessions: 10            # Max concurrent multiplexed SSH sessions. Default: 10.
    login_nodes:                    # SSH login nodes. At least one required when use_ssh: true.
      - login1.cluster.example.com  # Tried round-robin; unreachable nodes are skipped.
      - login2.cluster.example.com
    login_node_username: myuser     # SSH username.
    login_node_ssh_key: my_ssh_key  # Secret name whose value is the SSH private key (PEM).
                                    # Required when use_ssh: true.
    ssh_host_key_verification: true # Verify the login nodes' SSH host keys against the gbserver
                                    # host's known_hosts. Default: the
                                    # GBSERVER_ENABLE_SSH_HOST_KEY_VERIFICATION env var, else
                                    # false. Set it true; false passes StrictHostKeyChecking=no.
    ssh_probe_timeout_s: 30         # SSH reachability probe timeout (seconds). Default: the
                                    # GBSERVER_LSF_SSH_PROBE_TIMEOUT_S env var, else 30.

  retry:
    enabled: true                   # Master switch. Default: true.
    max_retries: 3                  # Default: 3.
    strategies:                     # Optional. Default: LsfTransientError and AsperaFailure. A list
      - type: LsfTransientError     # here REPLACES the defaults: list every strategy you want.
      - type: AsperaFailure

  lsf:
    bsub:                           # Env-wide bsub defaults; a step's config.lsf.bsub overrides
                                    # them, except as noted.
      queue: normal                 # Queue (-q). Default: normal. An empty step value keeps this.
      jobs_group: my-group          # User group (-G). Default: none, so no -G and bsub uses the
                                    # user's default group. An empty step value keeps this: a
                                    # step can't clear the environment's group.
      additional_args: ""           # Extra flags appended to every bsub command. A step's value
                                    # replaces this one; it is not appended to it.
      use_functional_id: true       # Submit as login_node_username with plain bsub. Default: false.
      user_mapping_file: ""         # JSON file on the cluster mapping build users to LSF users.
                                    # With it and without use_functional_id, jobs run via
                                    # bsubmit --user <mapped>; with neither, plain bsub.
                                    # Read only from the environment, never from a step.

  workload:
    python_env:
      env_dirs: []                  # Base directories searched for the venv/conda a step names
                                    # (config.workload.python_env.venv / .conda): the first
                                    # <dir>/<name> that exists is activated. Nothing is added to
                                    # PYTHONPATH. A step's own env_dirs replaces the list.

assetstores:
  - store_uri: hf://huggingface.co/my-org
    pull:
      - mode: default              # Dispatch is by store type (hf) — injects the hfpull built-in step.
        config:
          cache_path: /gpfs/cache/hf    # Required. Cluster path where HF data is cached.
          step_uri: space://steps/hfpull  # Optional override of the hfpull step URI.
    push:
      - mode: default
        config:
          step_uri: space://steps/hfpush
  - store_uri: cos://my-bucket
    pull:
      - mode: default              # Dispatch is by store type (cos) — injects the cosrclone step.
        config:
          cache_path: /gpfs/cache/cos   # Required. Cluster path where COS data is downloaded.
    push:
      - mode: default
```

## Built-in steps

Besides the auto-queued asset steps (`hfpull`/`hfpush`, `lhpull`/`lhpush`, and `cosrclone` for
s3:// and cos://), `Lsf` has the [`command`](../steps/command.md) step (`space://steps/command`):
it runs `config.command_config.command` as a bsub job. The step succeeds when the command exits
0 and fails otherwise; the exact code isn't kept. It starts in the staged step scripts
directory under `remote_dir`, so use absolute paths. The job wrapper registers each
sub-directory of `$LLMB_LSF_OUTPUT_DIR` as an output artifact named after it, so a command
writes an output `<name>` to `$LLMB_LSF_OUTPUT_DIR/<name>/`.

## `step.yaml` — launcher and monitor types

| `type` | Method | When to use |
|--------|--------|-------------|
| `bsub` (launcher) | `launch_bsub` | Standard: submits the job via `bsub`. |
| `bsub_monitor` | `monitor_bsub_monitor` | Recommended: polls `bjobs` and tails the job log. |
| `logfile_monitor` | `monitor_logfile_monitor` | Deprecated. Was a separate log tail; now a no-op. Move `event_configs` to `bsub_monitor`. |

The `bsub` launcher takes no launcher-level config — job-submission options come from the step
`config` section below.

### Referencing the shared LSF monitor

Rather than spell out the artifact rules in every step, reference the shipped LSF monitor
library — [`builtins/monitors/lsf/monitor.yaml`](../../src/gbserver/builtins/monitors/lsf/monitor.yaml).
It is a `bsub_monitor` carrying the standard `LLMB_ARTIFACT_*` (both `PATH` and `STATE`) and
`LLMB_STEP_METADATA_KEY/VALUE` rules, so a step that references it gets artifact capture and
step-metadata (lineage) events for free:

```yaml
    monitors:
      bsub_monitor:
        ref: space://monitors/lsf
```

To add step-specific rules (e.g. an `ARTIFACT_PUSHED_EVENT`, or a `WORKLOAD_STATUS_EVENT`)
without discarding the inherited ones, append them via `extra_event_configs` — see
[Overriding a referenced monitor](../steps/monitoring-and-artifact-events.md#overriding-a-referenced-monitor).
The inline form below remains valid when a step needs a bespoke rule set.

## Step `config` blocks read by Lsf

```yaml
config:
  workload:                         # Used to derive workspace and log paths.
    path: ""                        # Path to the workload entry point.
    args: ""                        # Command-line args for the workload.
    workspace_dir: ""               # Base workspace directory inside the cluster.
    output_dir: ""                  # Output dir (defaults to <workspace_dir>/outputs).
                                    # Job log is written to <output_dir>/job.log.
    python_env:
      env_dirs: []                  # Base directories searched for `venv` / `conda` by name.
      venv: ""                      # Virtualenv to activate.
      conda: ""                     # Conda environment to activate.

  lsf:                              # LSF-specific overrides for a single step run.
    secrets:
      secret_names_to_use_as_env_variable:
        - env_name: HF_TOKEN        # Env var injected into the job's environment.
          secret_name: huggingface_token  # Space secret to read; defaults to env_name (verbatim)
                                    # when omitted. Only declared secrets are injected
                                    # (least-privilege). A declared secret missing from the space
                                    # secret bag fails the launch fast with a ValueError (the secret
                                    # value is never logged). This is the same allow-list K8s and
                                    # SkyPilot read — see the generalized environment reference.
    bsub:
      jobid: ""                     # Adopt this pre-existing job ID instead of submitting a new one.
      log_path: ""                  # Log file path to use with a pre-existing jobid.
      args: ""                      # Full bsub argument string (managed externally).
      additional_args: ""           # Extra args appended to the generated bsub command.
      queue: ""                     # LSF queue name.
      jobs_group: ""                # LSF jobs group (-G). Unset here and in the environment's
                                    # config.lsf.bsub: no -G, so the user's default group.
      job_name: ""                  # LSF job name.
```

## Complete example

### `environment.yaml`

```yaml
name: frontier-lsf
type: Lsf
config:
  workspace:
    local_dir: /tmp/gbserver/lsf
    remote_dir: /gpfs/projects/myteam/gbserver
  authentication:
    use_ssh: true
    copy_method: scp
    ssh_port: 22
    ssh_max_sessions: 10
    login_nodes:
      - frontier-login1.example.com
      - frontier-login2.example.com
    login_node_username: gbsvcuser
    login_node_ssh_key: frontier_ssh_key
    ssh_host_key_verification: true
    ssh_probe_timeout_s: 30
  retry:
    enabled: true
    max_retries: 3
assetstores:
  - store_uri: hf://huggingface.co/my-org
    pull:
      - mode: default
        config:
          cache_path: /gpfs/cache/hf
    push:
      - mode: default
```

### `step.yaml`

This example uses the **inline** monitor form to show the `event_configs` schema in context;
most steps instead `ref: space://monitors/lsf` (see [above](#referencing-the-shared-lsf-monitor))
and append only what they add.

```yaml
name: my-lsf-step
version: 1.0.0
type: custom
config:
  retry_enabled_default: false
  workload:
    workspace_dir: ""    # derived from remote_dir + launch hierarchy at runtime
    output_dir: ""       # defaults to <workspace_dir>/outputs; job.log written here

environment_configs:
  Lsf:
    launchers:
      training:
        type: bsub
        monitors:
          - bsub_monitor
    monitors:
      bsub_monitor:
        type: bsub_monitor
        config:
          event_configs:
            # Markers standardized on GB_; the legacy LLMB_ prefix is dual-accepted.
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
            - event_type: WORKLOAD_STATUS_EVENT
              line_regex: "^(?:GB_|LLMB_)EVENT_WORKLOAD_STATUS:.+"
              is_json: false
              event_fields:
                - field_name: status
                  field_regex: "(?:(?<=GB_EVENT_WORKLOAD_STATUS:)|(?<=LLMB_EVENT_WORKLOAD_STATUS:)).+"
```

## See also

- [Environments overview](README.md) and the shared [event_configs schema](README.md#event_configs--log-line-parsing-rules)
- [SkyPilot on LSF](skypilot-lsf.md) — the same cluster, fronted by SkyPilot
- [Build retry](../builds/build-retry.md)
- [Troubleshooting](../help/troubleshooting.md)
