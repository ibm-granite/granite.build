# Config files

> **Audience:** operators running the server or the watchers. For env vars see
> [environment-variables.md](environment-variables.md); for the CLI options see the
> [`gbserver` CLI reference](../cli/gbserver-cli-reference.md).

Two optional YAML config files supplement the environment variables: a **deployment config** (the
deployment's settings, global to `gbserver`) and a **watcher config** (which spaces the build/PR
watchers poll).

## Deployment config (`GBSERVER_DEPLOYMENT_CONFIG`)

`GBSERVER_DEPLOYMENT_CONFIG=<path>` (or the global option `gbserver --server-runtime-config <path>`)
names a YAML file with the deployment's settings; keys are the field names in
[deployment.md](deployment.md). Unknown keys are ignored.

```yaml
mode: deployed
deployment_name: team-a
default_sql_schema: my_schema
default_pod_namespace: my-namespace
public_space_git_uri: https://github.com/my-org/my-space
build_events: true
```

An explicit `GBSERVER_*` environment variable still wins (precedence in the
[overview](README.md#how-configuration-works)).

## Watcher config (`build-watch` `--config`)

`gbserver build-watch --config <path>` takes a YAML file
describing **which spaces to watch** and polling behaviour. The file is reloaded when it changes (unless
`--no-watch`).

**`build-watch`** — [`BuildWatcherConfig`](../../src/gbserver/types/buildwatcherconfig.py):

```yaml
spaces:                       # spaces to watch; empty/omitted = all spaces
  - name: public
  - name: my-space
monitoring_interval: 5        # poll/monitor interval, seconds (floored at the minimum)
buildrunner_type: job         # thread | process | job (defaults to GBSERVER_DEFAULT_BUILDRUNNER_TYPE)
gh_api_endpoint: https://api.github.com
workspace_dir: gbserverworkspace
watcher_workspace_dir: gbserverworkspace/gbserver-buildwatcher-workspace
```

An empty/omitted `spaces` list means **watch all registered spaces**. Space names refer to spaces
registered in gbserver (see [Spaces](../spaces/README.md#registering-and-referencing-a-space-by-name)).

### Asset stores directory

`build-watch --asset_stores_dir <dir>` loads asset-store definitions from a directory of
[`store.yaml`](../asset-stores/README.md#store-configuration-storeyaml) files
([`AssetStoreConfig`](../../src/gbserver/types/assetstoreconfig.py)).

## See also

- [Configuration overview](README.md) · [Environment variables](environment-variables.md) · [Deployment settings](deployment.md)
- [`gbserver` CLI reference](../cli/gbserver-cli-reference.md)
