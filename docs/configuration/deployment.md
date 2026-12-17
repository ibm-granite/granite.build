# Deployment settings

> **Audience:** operators configuring what one gbserver installation is (standalone or shared, its
> name, database schema, public space, images, …). For the full env-var list see
> [environment-variables.md](environment-variables.md).

Each gbserver installation is a **deployment**. Its settings
([`src/gbserver/types/deployment.py`](../../src/gbserver/types/deployment.py)) are resolved from, lowest
precedence first:

1. built-in defaults, which describe a local standalone server;
2. a YAML file named by `GBSERVER_DEPLOYMENT_CONFIG` (keys are the field names below);
3. the `GBSERVER_*` environment variables.

Nothing deployment-specific is built into the code: a shared server sets its own values.

| Field (YAML key) | Env var | Default | Purpose |
|------------------|---------|---------|---------|
| `mode` | `GBSERVER_MODE` | `standalone` | `standalone` or `shared`; see [Server mode](#server-mode-gbserver_mode). |
| `deployment_name` | `GBSERVER_DEPLOYMENT_NAME` | `standalone` | A label (display, the `gb_environment` step variable, the per-user secret group). **Required in shared mode.** |
| `default_sql_schema` | `GBSERVER_SQL_SCHEMA` | `standalone` | PostgreSQL schema. **Required in shared mode.** |
| `default_pod_namespace` | `GBSERVER_BUILDRUNNERJOB_NAMESPACE` | `default` | Namespace for build-runner jobs. |
| `image_repository` | `GBSERVER_IMAGE_REPOSITORY` | — | gbserver image (no tag, no digest) for runner jobs and built-in steps. It also places the monitoring-sidecar image: `gb-sidecar-monitoring` beside it (`quay.io/my-org/gbserver` → `quay.io/my-org/gb-sidecar-monitoring`), which k8s steps whose monitor is `sidecar_monitor` or `event_monitor` need; without it they fail at render. |
| `image_pull_secrets` | `GBSERVER_IMAGE_PULL_SECRETS` | — | Pull secrets for the gbserver image in build-runner jobs (JSON list or comma-separated). The Helm chart sets it from `deployments.imagePullSecrets`. |
| `buildwatcher_deployment_yaml` | `GBSERVER_BUILDWATCHER_DEPLOYMENT_YAML` | `k8s/dep-build-runner.yaml` | Runner job template (k8s job runner); relative to the working directory. |
| `public_space_git_uri` | `GBSERVER_PUBLIC_SPACE_GIT_URI` | — | The public space's repo. |
| `space_config_branch_name` | `GBSERVER_SPACE_CONFIG_BRANCH_NAME` | `main` | Branch in a space repo holding steps, assetstores, etc. |
| `branch_assets` | `GBSERVER_BRANCH_ASSETS` | — | Branch the CLI reads step/template assets from. |
| `assets_repo_url` | `GBSERVER_ASSETS_REPO_URL` | — | Repo the CLI lists templates and steps from. |
| `default_space` | `GBSERVER_DEFAULT_SPACE` | `standalone` | The space `default` resolves to. |
| `web_ui_url` | `GBSERVER_WEB_UI_URL` | standalone: `http://localhost:<port>/dashboard` | Web UI base URL in build links. |
| `dashboard_instance` | `GBSERVER_DASHBOARD_INSTANCE` | — | Dashboard URL in build links. |
| `server_log_application_name` | `GBSERVER_LOG_APPLICATION_NAME` | `gbserver-standalone` | Application name in log queries. |
| `user_secret_group` | `GBSERVER_USER_SECRET_GROUP` | `_gbuser-<NAME>` | Secret-manager group for per-user secrets. |
| `hf_organization` | `GBSERVER_HF_ORGANIZATION` | — | Default HuggingFace organization for pushes. |
| `hf_enterprise_organizations` | `GBSERVER_HF_ENTERPRISE_ORGANIZATIONS` | unset: pushes use each hf store's `store.yaml` list (missing key = all); advertised to the CLI as all (standalone: the bundled store's list) | HF orgs using Enterprise resource groups (JSON list or comma-separated). When set, it overrides the hf asset store's `store.yaml` list for the server's own pushes too, not just the CLI advertisement. |
| `hf_resource_group_suffix` | `GBSERVER_HF_RESOURCE_GROUP_SUFFIX` | — | Appended to space resource-group names (`gbspace-<space>-<suffix>`). |
| `require_prod_safe_artifacts` | `GBSERVER_REQUIRE_PROD_SAFE_ARTIFACTS` | `false` | Reject artifact registrations whose URI isn't production-safe. |
| `files_environment` | `GBSERVER_FILES_ENVIRONMENT` | — (API off) | The LSF environment the `/files` API serves (`environments/<name>` in the public space config repo). Where its folders live, and the POSIX group guarding each, come from the `gbserver.environment_files_resolvers` plugin registered under this name (see [Plugins](../plugins/README.md)); with none, no folder resolves. |
| `files_space_name` | `GBSERVER_FILES_SPACE_NAME` | `public` | Space whose secrets hold the SSH key the `/files` API logs in with. |
| `build_update` / `build_events` | `GBSERVER_BUILD_UPDATE` / `GBSERVER_BUILD_EVENTS` | `true` / `true` | Capabilities advertised to clients. |

With the Helm chart, set these under `deploymentSettings:` in your values file
(see [`k8s/chart/values.yaml`](../../k8s/chart/values.yaml)). A blank env var counts as unset.

A shared server that leaves `GBSERVER_DEPLOYMENT_NAME` or `GBSERVER_SQL_SCHEMA` unset refuses to start,
rather than use the standalone name or schema.
Its server components also log a warning for each of the runner image, runner namespace, log
application name, public space repo, web UI URL and dashboard left unset. With job build runners,
`build-watch` refuses to start without a runner image or a readable runner template.
`--server-runtime-config <file>` is an alias for `GBSERVER_DEPLOYMENT_CONFIG`.

gbserver uses the space-config branch only once it has confirmed the branch exists in the space repo.
That check needs the deployment's token for the repo's host: `GBSERVER_GITHUB_TOKEN` for `GB_GH_DOMAIN`
(default `github.com`), or `GBSERVER_GIT_TOKEN_<HOST>` for any other host (see
[environment-variables.md](environment-variables.md#github--git)). Without one, the space loads from the
repo's default branch, and a warning is logged.

Build-runner pods receive the server's resolved settings in `GBSERVER_DEPLOYMENT_CONFIG_JSON`, so they
need no separate configuration.

## Images

granite.build publishes no gbserver or monitoring-sidecar image: a deployment builds both
and pushes them to a registry it controls (#992).

```bash
make image sidecar-image                                  # local gbserver:<tag>, gb-sidecar-monitoring:<tag>
make publish-image publish-sidecar-image REGISTRY=quay.io/my-org
```

`REGISTRY` is the registry and namespace, as in the [step framework](../../steps/README.md);
it has no default. The targets assume you are logged in (`podman login`), or log in first
when `REGISTRY_USER` and `REGISTRY_PASSWORD` are set in the environment. Then point the
server at the pushed images:

- `GBSERVER_IMAGE_REPOSITORY=quay.io/my-org/gbserver`. The sidecar image is found beside it,
  at `quay.io/my-org/gb-sidecar-monitoring`, where `publish-sidecar-image` puts it;
- the tags need no setting: `make image` bakes both into the gbserver image
  (`GBSERVER_IMAGE_TAG`, `GBSERVER_SIDECAR_MONITORING_IMAGE_TAG`), and build-runner pods,
  which render the steps, read them from there. Build and publish both images from the same
  commit (`make info` prints the tags);
- for a private registry, the pull secret's name in the Helm chart's
  `deployments.imagePullSecrets` (the server pods and build-runner jobs). Step pods, which
  run the sidecar, take theirs from the k8s environment's `config.imagePullSecrets`
  (secrets already in the cluster), or from a step's
  `config.k8s.secrets.secret_names_to_use_as_pull_secret` (see
  [K8s](../environments/k8s.md#step-config-blocks-read-by-k8s)).

## Server mode (`GBSERVER_MODE`)

Every gbserver runs in one of two modes:

- **`standalone`** — one user's own server, on their machine. Builds may use the
  server host itself, everything is stored locally, and nothing external is required.
- **`shared`** — a server that several users share. Builds can't reach the server
  host, users authenticate, and the deployment supplies its own database, secret
  manager, images and the other [deployment settings](#deployment-settings).

The mode is resolved, first match wins:

1. `gbserver standalone` always runs standalone (it sets `GBSERVER_MODE=standalone`);
2. `GBSERVER_MODE` (`standalone` or `shared`; any other value is an error);
3. `mode` in the deployment config file (or the settings forwarded to build-runner pods);
4. the deprecated `GB_ENVIRONMENT` (`STANDALONE` means standalone, anything else shared);
5. otherwise `standalone`.

The server components (`rest-server`, `build-watch`, `build-runner`, `lineage-watch`,
`lineage-indexer`) don't take that default: run alone, they refuse to start until one of 2–4 names
the mode. Local tools such as `gbserver build run` still default to standalone.

What the mode changes:

| | `standalone` | `shared` |
|---|---|---|
| Builds using the server host: the Bash environment, `file:` URIs, host-path file mounts | allowed | rejected |
| Metadata storage (`GBSERVER_METADATA_STORAGE`) | SQLite | PostgreSQL |
| Build runner (`GBSERVER_DEFAULT_BUILDRUNNER_TYPE`) | in-process thread | Kubernetes job |
| Auth (`GBSERVER_AUTH_MODE`) | API key; localhost allowed without one while `GBSERVER_API_KEY` is unset | `github` (or `oidc`, `multi`) |
| Per-user secrets (`GBSERVER_USER_SECRET_MANAGER`) | local files | a remote secret manager |
| Lineage provider (`GBSERVER_LINEAGE_PROVIDER`) | `none` | `wandb` |
| Build events (`GBSERVER_EVENT_PUBLISHING_ENABLED`) | on, via embedded NATS when `nats-server` is installed | off; RabbitMQ (`RABBITMQ_HOST`) when enabled |
| Required settings | none | `GBSERVER_DEPLOYMENT_NAME`, `GBSERVER_SQL_SCHEMA` (the server refuses to start without them) |

Except for host access and the required settings, these are only defaults: setting the
variable in the parentheses overrides them in either mode.

Clients don't read `GBSERVER_MODE`. The server advertises the mode, and what follows from
it (whether requests need a token, where spaces come from, the GitHub host), in
[`/api/v1/deployment-config`](#what-clients-see); the `gb` CLI caches that per context.

## What clients see

`GET /api/v1/deployment-config` (no authentication) returns the deployment's public configuration: mode,
login providers, web UI URL, default space, space branches, HF organizations, and capabilities. The `gb`
CLI caches it per [context](../cli/gb-cli-reference.md#contexts).

## `GB_ENVIRONMENT` (deprecated)

`GB_ENVIRONMENT` used to select a built-in per-environment config. Those built-ins are gone. On the
server it now only supplies the deployment name and mode when `GBSERVER_DEPLOYMENT_NAME` /
`GBSERVER_MODE` are unset (`STANDALONE` means standalone, anything else shared), and logs a warning.
`PROD` also turns on `GBSERVER_REQUIRE_PROD_SAFE_ARTIFACTS`, and `STAGING`/`DEV` set
`GBSERVER_HF_RESOURCE_GROUP_SUFFIX` to `staging`/`dev`, unless those are set.
The CLI still accepts `GB_ENVIRONMENT`, with a warning, when it names the deployment of exactly one saved
context (see [Contexts](../cli/gb-cli-reference.md#contexts)).

## Standalone mode

Standalone is the default: no Kubernetes or hosted services required. `gbserver standalone` also forces
it (`GBSERVER_MODE=standalone`). On startup `check_and_init_for_standalone()`
([`src/gbserver/commands/utils.py`](../../src/gbserver/commands/utils.py)) applies these defaults **only
where you haven't set them** (`STANDALONE_ENV_DEFAULTS` in
[`constants.py`](../../src/gbserver/types/constants.py)):

| Variable | Standalone default | Effect |
|----------|--------------------|--------|
| `GBSERVER_METADATA_STORAGE` | `sqlite` | Local SQLite instead of PostgreSQL. |
| `GBSERVER_DEFAULT_BUILDRUNNER_TYPE` | `thread` | Run builds in-process instead of as k8s jobs. |
| `GBSERVER_AUTH_MODE` | `apikey` | Simple shared-key auth (localhost allowed unauthenticated). |
| `GBSERVER_EVENT_PUBLISHING_ENABLED` | `true` | Publish build events (embedded NATS). |
| `GBSERVER_PROCEED_WITHOUT_SECRETS` | `true` | Don't require a remote secret manager. |

The defaults are applied with `os.environ.setdefault(...)`, so any variable you export before starting
the server wins (e.g. export `GBSERVER_METADATA_STORAGE=sql` to use PostgreSQL even in standalone). Two
settings are resolved dynamically rather than written to the environment: the per-user secret backend
defaults to `local`, and the lineage provider defaults to `none`.

Beyond applying those defaults, `check_and_init_for_standalone()` performs the rest of the one-time
standalone setup: it reloads the `constants` module so import-time values pick up the defaults, installs
the **SQLite** storage factory (migrating any legacy database first), installs the standalone **space
access manager** (which bypasses remote authorization), and — for the standalone *server* — registers
the `--space-dir` space under `public` (and the legacy aliases `standalone` / `local`). Outside standalone
the function is a no-op.

## See also

- [Configuration overview](README.md) · [Environment variables](environment-variables.md) · [Config files](config-files.md)
- [`gbserver` CLI reference](../cli/gbserver-cli-reference.md) — the `standalone` command
- [`gb` CLI contexts](../cli/gb-cli-reference.md#contexts) — choosing which deployment the CLI talks to
