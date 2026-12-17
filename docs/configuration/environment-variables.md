# Environment variables

> **Audience:** operators who need the full list. For the handful that matter most, start with the
> [configuration overview](README.md#most-consequential-settings).

gbserver reads its configuration from `GBSERVER_*` / `GB_*` environment variables. The authoritative,
exhaustive list — with exact defaults — is the central registry
[`src/gbserver/types/constants.py`](../../src/gbserver/types/constants.py); the tables below group the
important ones by concern. Defaults shown are the built-in values (before any
`GBSERVER_DEPLOYMENT_CONFIG` file). The deployment settings are listed in [deployment.md](deployment.md).

## Core

| Variable | Default | Purpose |
|----------|---------|---------|
| `GBSERVER_MODE` | `standalone` | `standalone` (one user's own server) or `shared` (a server several users share). See [Server mode](deployment.md#server-mode-gbserver_mode). |
| `GBSERVER_DEPLOYMENT_CONFIG` | — | YAML file with the deployment settings. |
| `GB_ENVIRONMENT` | — | Deprecated; only supplies the deployment name and mode. See [deployment.md](deployment.md#gb_environment-deprecated). |
| `GBSERVER_METADATA_STORAGE` | `sql` | Metadata backend: `sql` (PostgreSQL) or `sqlite`. |
| `GBSERVER_DEFAULT_BUILDRUNNER_TYPE` | `job` | `job` (k8s), `process`, or `thread`. |
| `GBSERVER_DEFAULT_LOG_LEVEL` | `info` | `debug`/`info`/`warning`/`error`/`critical`. |
| `GBSERVER_DEBUG_MODE` | — | Optional debug flag. |
| `GBSERVER_PROCEED_WITHOUT_SECRETS` | `false` | Skip the secret manager (standalone default `true`). |

## REST server

| Variable | Default | Purpose |
|----------|---------|---------|
| `GBSERVER_REST_SERVER_WORKERS` | `1` | uvicorn worker processes. |
| `GBSERVER_REST_SERVER_TIMEOUT_KEEP_ALIVE` | `120` | Keep-alive timeout (seconds). |
| `GBSERVER_AUTH_MODE` | `github` | `github` / `apikey` / `oidc` / `multi`. Unset or empty means `github`; any other value is rejected (the REST server won't start). |
| `GBSERVER_API_KEY` | `` | Shared secret for `apikey` mode. |
| `GBSERVER_API_USER` | `standalone` | Default user for API-key auth. |

## Authentication (SSO / OIDC)

Needed when `GBSERVER_AUTH_MODE` is `oidc` or `multi` (see [authentication](../rest-api/multi-provider-authentication.md)).

| Variable | Default | Purpose |
|----------|---------|---------|
| `GBSERVER_OIDC_ISSUER` | `` | The provider's issuer URL. Its signing keys and authorization and token endpoints are read from `{issuer}/.well-known/openid-configuration`. |
| `GBSERVER_OIDC_CLIENT_ID` / `GBSERVER_OIDC_CLIENT_SECRET` | `` | OIDC client credentials (server is the confidential client). |
| `GBSERVER_OIDC_CALLBACK_URL` | `` | Legacy-flow redirect URI registered with the SSO provider. |
| `GBSERVER_OIDC_REMOTE_CALLBACK_URL` | derived from `_CALLBACK_URL` | Redirect URI for `gb auth login --sso --remote` (`…/auth/oidc/remote-callback`). |
| `GBSERVER_OIDC_USERNAME_ATTRIBUTE` | `email` | The id_token claim used as the username (e.g. `email`, `preferred_username`). Changing it on a running deployment changes who owns existing builds and secrets. |

The REST server won't start without the issuer, client ID, client secret and callback URL. An empty value counts as unset.

## SQL storage

Used when `GBSERVER_METADATA_STORAGE=sql`.

| Variable | Default | Purpose |
|----------|---------|---------|
| `GBSERVER_SQL_SCHEME` | `postgresql+psycopg` | DB scheme, including the SQLAlchemy driver (psycopg 3). |
| `GBSERVER_SQL_HOST` / `GBSERVER_SQL_PORT` | (IBM Cloud) / `31842` | Host and port. |
| `GBSERVER_SQL_DBNAME` | `ibmclouddb` | Database name. |
| `GBSERVER_SQL_SCHEMA` | per-environment | Schema (e.g. `granite_dot_build_prod`). |
| `GBSERVER_SQL_USER` / `GBSERVER_SQL_PASSWD` | (IBM Cloud) / `` | Credentials. |
| `GBSERVER_SQL_SSLROOT_CERT_FILE` / `_SSLROOT_CERT_BASE64` | — | SSL root cert (path or base64). |
| `GBSERVER_SQL_ECHO` | `false` | Log SQL statements. |

## Messaging & events

| Variable | Default | Purpose |
|----------|---------|---------|
| `GBSERVER_EVENT_PUBLISHING_ENABLED` | `false` | Publish build events (standalone `true`). |
| `GBSERVER_NATS_EMBEDDED` | `true` | Start an embedded NATS/JetStream server (standalone). |
| `GBSERVER_NATS_URL` | `nats://localhost:4222` | NATS server address. |
| `GBSERVER_NATS_STREAM_MAX_AGE` / `_MAX_DELIVER` / `_ACK_WAIT` | `604800` / `5` / `30` | JetStream tuning. |
| `RABBITMQ_HOST` | — | Presence selects RabbitMQ (cloud) over NATS. |
| `GBSERVER_RABBITMQ_MGMT_URL` / `_USER` / `_PASSWORD` | `localhost:15672` / `guest` / `guest` | RabbitMQ management API. |
| `GBSERVER_BUILD_EVENTS_EXCHANGE` | `build-events` | Topic exchange name. |
| `GBSERVER_EVENT_SUBSCRIBE_TTL` | `60` | Subscription credential TTL (seconds). |

## Build runner (Kubernetes job mode)

Used when `GBSERVER_DEFAULT_BUILDRUNNER_TYPE=job`.

| Variable | Default | Purpose |
|----------|---------|---------|
| `GBSERVER_IMAGE_TAG` | `latest` | Build-runner image tag. |
| `GBSERVER_SIDECAR_MONITORING_IMAGE_TAG` | `latest` | Monitoring-sidecar image tag. |
| `GBSERVER_IMAGE_PULL_SECRETS` | — | Pull secrets for build-runner jobs ([deployment setting](deployment.md#deployment-settings)). |
| `GBSERVER_BUILDRUNNERJOB_NAMESPACE` | per-environment | Namespace for build-runner jobs. |
| `GBSERVER_BUILDRUNNERJOB_IMAGE_OVERRIDE` | (gbserver image) | Override the runner image. |
| `GBSERVER_BUILDRUNNERJOB_SECRET_NAME` | `gb-buildrunner-secret` | Main secret of the build-runner pods. |
| `GBSERVER_BUILDRUNNERJOB_DB_CA_CERT_KEY` | — | Database CA certificate's key in that secret, mounted as `/app/<key>` for `GBSERVER_SQL_SSLROOT_CERT_FILE`; empty: none. Set by the chart's `secrets.dbCaCertKey`. |
| `GBSERVER_BUILDRUNNERJOB_BUILD_WORKSPACE_PVC_NAME` | `gb-buildws-pvc` | Workspace PVC. |
| `GBSERVER_BUILDRUNNERJOB_CONFIGMAP_NAME` | `granite-dot-build-configmap` | ConfigMap. |
| `GBSERVER_BUILDRUNNERJOB_TERMINATION_GRACE_SECONDS` | `60` | Seconds between SIGTERM and SIGKILL when a build-runner pod is deleted (e.g. on cancel); covers workload teardown and status finalization. |
| `GBSERVER_DEFAULT_ROOT_WORKSPACE_DIR` | `gbserverworkspace` | Root workspace dir (watchers derive subdirs). |

## GitHub & git

| Variable | Default | Purpose |
|----------|---------|---------|
| `GBSERVER_GITHUB_TOKEN` (aka `GBSERVER_DEFAULT_GITHUB_TOKEN`) | `` | GHE token (falls back to `GITHUB_TOKEN`). Also the service token for git over https to `GB_GH_DOMAIN`, unless `GBSERVER_GIT_TOKEN_<HOST>` is set for it. |
| `GBSERVER_GIT_TOKEN_<HOST>` | `` | Service token for git over https to one host. `<HOST>` is the hostname in upper case with `.` replaced by `_` and `-` by `__`, e.g. `GBSERVER_GIT_TOKEN_GITHUB_COM`, `GBSERVER_GIT_TOKEN_MY__GIT_EXAMPLE_COM` for `my-git.example.com`. Each host's token is sent to that host only. Set one for every host other than `GB_GH_DOMAIN` that holds a space repo: the space's `gbspace-config` lookup and clone run before its secrets are loaded, so a `GIT_TOKEN_<HOST>` secret can't stand in. Without it, the space loads from the repo's default branch. |
| `GBSERVER_GIT_TRANSPORT` | `ssh_then_https` | Unset or empty means the default. How server-side clones of `git+ssh://` URIs (space, step `uri`, `base_uris`, `validator_uri`, monitors) connect. `ssh_then_https`: try ssh, and clone over https if it fails. `https`: skip ssh. `ssh`: ssh only. A clone that falls back after an ssh failure logs a warning; with `https` it logs at info. Over https, the host's service token is tried first, then the build's `GIT_TOKEN_<HOST>` secret where the clone has the build's secrets (space and `base_uris` resolution; a user secret overrides a space secret), then anonymous access. |
| `GBSERVER_DEFAULT_GH_REQUEST_TIMEOUT` | `60` | GitHub request timeout (seconds). |
| `GITHUB_API_MAX_RETRIES` / `_RETRY_BASE_DELAY` / `_RETRY_MAX_DELAY` | `10` / `1.0` / `60.0` | GitHub API retry policy. |
| `BUILD_GIT_MAX_CONSECUTIVE_FAILURES` / `BUILD_GIT_OPERATION_DEADLINE` | `3` / `120` | A build's PR and PR messages are optional: if the PR is never created, the rest of the build runs without it. Each git clone, pull or push for the PR is killed after the deadline (seconds; API calls have `GBSERVER_DEFAULT_GH_REQUEST_TIMEOUT`), and retries stop at it. After this many consecutive failures the rest of that build run, in-place retries included, skips them (a build that started without a PR stays without one). |
| `MAX_PR_CREATION_TRIES` / `PR_CREATION_RETRY_INTERVAL` | `100` / `5` | Hard cap on PR-creation attempts per build run (the `BUILD_GIT_MAX_CONSECUTIVE_FAILURES` give-up normally stops it first), and the pause (seconds) between them. |
| `GIT_CLONE_MAX_RETRIES` / `_RETRY_MIN_WAIT` / `_RETRY_MAX_WAIT` | `5` / `1.0` / `30.0` | git clone retry policy. |

## Monitoring & metrics

| Variable | Default | Purpose |
|----------|---------|---------|
| `GBSERVER_MONITORING_GRACE_PERIOD` | `30` | Grace period for event consumption (seconds). |
| `GBSERVER_API_FAILURE_TIMEOUT` | `300` | Max sustained API-failure duration (seconds). |
| `GBSERVER_METRICS_ENDPOINT` / `_AUTH_TOKEN` | `` | Metrics push endpoint + token. |
| `GBSERVER_PUSH_METRICS_TIMEOUT` | `10` | Metrics push timeout (seconds). |

## Secrets & lineage

| Variable | Default | Purpose |
|----------|---------|---------|
| `GBSERVER_USER_SECRET_MANAGER` | `ibmcloud` (standalone `local`) | Per-user secret backend. See [secrets](../secrets/README.md). |
| `GBSERVER_USER_SECRET_DIR` / `_MANAGER_CONFIG` | — | Local backend dir / JSON config. |
| `GBSERVER_LINEAGE_PROVIDER` | `wandb` (standalone `none`) | Lineage backend. See [lineage](../builds/lineage.md). |
| `GBSERVER_WANDB_API_KEY` / `_PROJECT` / `_ENTITY` / `_BASE_URL` | (W&B) | W&B lineage settings. |

## Compute environment tuning

| Variable | Default | Purpose |
|----------|---------|---------|
| `GBSERVER_SKYPILOT_LAUNCH_CONCURRENCY` | `4` | Concurrent `sky.launch` operations. |
| `GBSERVER_SKYPILOT_PROVISION_MAX_ATTEMPTS` / `_BACKOFF_MAX` | `4` / `30` | Provision retry policy (also drives login-node failover — see [SkyPilot SLURM](../environments/skypilot-slurm.md)). |
| `GBSERVER_LSF_TRANSIENT_ERROR_MAX_RETRIES` / `_RETRY_DELAY` | `3` / `30` | LSF transient-error retry policy. |
| `GBSERVER_DOCKER_PULL_MAX_ATTEMPTS` / `_RETRY_BASE_DELAY` / `_RETRY_MAX_DELAY` | `4` / `5.0` / `30.0` | Docker image pull retry policy for transient registry errors (rate limits, 5xx). |
| `GBSERVER_ENABLE_STEP_RETRY` | `true` | Master switch for step-level retry. See [step retry](../builds/step-retry-configuration.md). |
| `GBSERVER_ENABLE_SSH_HOST_KEY_VERIFICATION` | `false` | Verify SSH host keys. |

## Build-files API caps

Limits on the build-files REST endpoints: `GBSERVER_BUILD_FILES_DOWNLOAD_MAX_BYTES` (uncapped),
`_LIST_MAX_ENTRIES` (10000), `_GREP_MAX_HITS` (5000), `_GREP_LINE_MAX_BYTES` (512),
`_GREP_MAX_CONTEXT` (50), `_PEEK_MAX_LINES` (10000), `_PEEK_MAX_BYTES` (256 KiB),
`_STAT_BATCH_MAX` (500).

## Environment queue API

`GET /api/v1/environments/{space}/{env_path}/queue` (running and pending granite.build jobs),
`…/capacity` (GPU capacity from `sinfo`) and `…/history?days=1|7|30` (finished jobs and
GPU-hours from `sacct`) read a Slurm cluster over SSH. The environment is the asset at
`environments/{env_path}` in `{space}`; login nodes, user and key secret come from its
`cluster_ssh_configs.slurm` host, so no server configuration names environments. Each route is
a 404 unless the caller has access to the space and the asset is a Slurm environment. `…/history` needs
the cluster to keep job comments in accounting (`AccountingStoreFlags=job_comment`); without
them its jobs can't be linked to builds and are all shown redacted (`comments_recorded: false`).

| Variable | Default | Purpose |
|---|---|---|
| `GBSERVER_ENV_QUEUE_CACHE_TTL_S` | `30` | One `squeue` refresh per environment per TTL; a failed refresh is cached too. `…/history` is cached for 5 minutes. |
| `GBSERVER_ENV_QUEUE_CAPACITY_TTL_S` | `120` | One `sinfo` refresh for `…/capacity` per environment per TTL (failures included). |
| `GBSERVER_ENV_QUEUE_SSH_BUDGET_S` | `20` | Time budget for trying the login nodes in turn. |
| `GBSERVER_ENV_QUEUE_COMMAND_TIMEOUT_S` | `20` | Timeout per remote command. |
| `GBSERVER_ENV_QUEUE_MAX_JOBS` | `5000` | Cap on jobs returned; `truncated` is set beyond it. |

## See also

- [Configuration overview](README.md) — the most consequential settings and precedence
- [`constants.py`](../../src/gbserver/types/constants.py) — the exhaustive source of truth
