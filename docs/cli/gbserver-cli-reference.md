# `gbserver` CLI reference

Quick reference for the `gbserver` command — the server-side CLI that runs the REST API, the build and
PR watchers, the build runner, the all-in-one standalone server, and admin tasks.

> **Audience:** operators running gbserver. For the client CLI that talks to a running server, see the
> [`gb` CLI reference](gb-cli-reference.md).

> Run `gbserver --help` or `gbserver <command> --help` for the exhaustive list of options. This page is
> the cheat sheet — it lists what's there and points at the source for the details.

## Top-level options

Global options on the `gbserver` group (before the subcommand):

| Option | Notes |
|--------|-------|
| `--log-level` | `debug`, `info` (default), `warning`, `error`, `critical`. |
| `--log-file <path>` | Also write logs to this file. |
| `--gb-admin-table-prefix <prefix>` | Prefix for the admin metadata table names (mainly for testing). |
| `--server-runtime-config <path>` | Path to a server runtime config file. |

Behaviour is driven largely by environment variables (see [below](#key-environment-variables)).

## Running the server

To run a local standalone server, prefer
[`gb server start`](gb-cli-reference.md#server--run-a-local-standalone-gbserver-in-the-background):
it runs `gbserver standalone` in the background, tracked, so `gb server
status|logs|stop|restart` and the `gb` commands find it. `gbserver standalone`
itself runs a bare standalone server in the foreground (logs on stdout, Ctrl-C
to stop), e.g. under a process supervisor or in a container.

| Command | Purpose |
|---------|---------|
| `gbserver standalone [--host 0.0.0.0] [--port 8080] [--space-dir <dir>]` | All-in-one local server: REST API + BuildWatcher in one process. Forces standalone mode (`GBSERVER_MODE=standalone`) and applies standalone-friendly defaults (SQLite storage, thread build runner, API-key auth, embedded NATS). `--space-dir` defaults to the in-repo `configurations/spaces/local`. `--service-dir <dir>` makes it the [`gb server`](gb-cli-reference.md#server--run-a-local-standalone-gbserver-in-the-background) service in that dir (`gb server start` sets it). |
| `gbserver rest-server [--port 8080]` | Start just the REST API server (`/api/v1`). Like the other server components below, it needs an explicit [mode](../configuration/deployment.md#server-mode-gbserver_mode) (`GBSERVER_MODE`). |
| `gbserver build-watch [--gh-token <t>] [--config <f>] [--watch/--no-watch]` | Watch for pending builds (from PRs or a config) and dispatch build runners. |
| `gbserver build-runner (--build-id <id> \| --build-dir <dir>) [...]` | Execute a single build — either a `PENDING` build from storage (`--build-id`) or one loaded from a directory (`--build-dir`). `--build-id` and `--build-dir` are mutually exclusive. |

`build-runner` extras (directory mode): `--space-name`, `--space-config-uri`, `--space-dir`, `--target/-t` (repeatable),
`--username`, `--workspace-dir`, `--monitoring-interval`, `--create-pr`, `--dry-run`.
`--space-name`, `--space-config-uri`, and `--space-dir` are mutually exclusive — pick one to select the build's space.
`--space-dir <dir>` is a convenience form of `--space-config-uri` for a local space: point it at a directory containing a
`space.yaml` (e.g. `configurations/spaces/local`) and it is resolved to a `file://` URI.
The runner backend is chosen by `GBSERVER_DEFAULT_BUILDRUNNER_TYPE` (`job` / `process` / `thread`).

Signals: pressing **Ctrl+C** (SIGINT) cancels a running build (marked `CANCELLED`); **SIGTERM** fails it (marked `FAILED`),
unless a cancel was already requested for the build (`CANCEL_REQUESTED`), in which case it is marked `CANCELLED`. This is how
`gb build cancel` reaches a Kubernetes build-runner: the pod is deleted, so the runner receives SIGTERM.
In all cases the runner finalizes the build (and its targets/steps/artifacts) before exiting rather than leaving it `RUNNING`.
Exit code: `0` for `SUCCESS` and `CANCELLED` (a Ctrl+C cancel, or a SIGTERM after a cancel request); non-zero for `FAILED`
(including a SIGTERM with no pending cancel) and `INVALID`, so callers can key off the exit code.

## Local builds

Run a build directly from a directory, without the watcher:

| Command | Purpose |
|---------|---------|
| `gbserver build run [BUILD_DIR] [--space-name <n> \| --space-config-uri <uri>] [-t TARGET]... [--dry-run]` | Run a build from `BUILD_DIR` (defaults to the current directory). |
| `gbserver build run-and-monitor [BUILD_DIR] [...]` | Same as `build run`, but streams all emitted events. Does not exit on its own — Ctrl+C to stop. |

Both accept `--cancel_on_error` and `--user-name`.

## Administration

| Command | Purpose |
|---------|---------|
| `gbserver add-users <users_file>` | Add users to spaces from a YAML file (`spaces: <name>: [{username, role}]`). |
| `gbserver create-spaces [--spaces-path <f>] [--clear] [--replace] [--force]` | Create the predefined spaces (registers them in the `gb_spaces` table). Each space in the YAML accepts `name`, `git_repo_uri`, and an optional `hf_default_resource_group_id` (the HF Enterprise resource group id for the space's default group, cached for HF pushes; no HF API lookup is done here) and an optional `hf_default_resource_group_name` (the group that id is for). The server uses the id only while that name, if given, is the default group's name as it derives it; otherwise it resolves the group again. A name that differs from the one this command derives is logged as a warning. Refuses a space that would share another registered space's default local secrets directory (same space.yaml `name`; see [local-secrets-manager.md](../secrets/local-secrets-manager.md#default-location-no-secrets_dir)). [`samples/config/create-spaces.yaml`](../../samples/config/create-spaces.yaml) is an example `--spaces-path` file. |
| `gbserver space-snapshot --space-name <n> [--space-repo <url\|dir>] [--checkout [<repo>=]<dir>]... [--https] [--base-uri-path <p>]... [--create] [--no-switch] [--dry-run]` | Store the latest snapshots of a space repo and of each git repo its `base_uris` names (`steps/` and `templates/` only, no git history) in the space's `gb_spaces` row, and serve the space from them (`space_uri: db://spaces/<n>`; `git_repo_uri` is unchanged). `--https` clones over https with `GBSERVER_GITHUB_TOKEN` whatever form the URIs are written in. See [Storing a space in the database](../spaces/README.md#storing-a-space-in-the-database-no-git-access). |
| `gbserver admin-tables --operation <op> [--dry-run]` | Repair admin metadata: `fail-zombie-builds`, `fix-zombie-targets`, `fix-zombie-steps`, `fail-pending-without-pr`. Prompts for confirmation. |

`rest-server-worker` is an internal pseudo-command used when running the REST server with multiple
workers; it is not invoked directly.

## Key environment variables

`gbserver`'s behaviour is driven mostly by `GBSERVER_*` / `GB_*` env vars. The full grouped reference,
the config files, and the deployment settings / standalone mechanics live in
**[Configuration](../configuration/README.md)** (source of truth:
[`constants.py`](../../src/gbserver/types/constants.py)). A few that most directly affect these commands:

| Variable | Purpose |
|----------|---------|
| `GBSERVER_MODE` | `standalone` (default; one user's own server) or `shared` (several users; see [Server mode](../configuration/deployment.md#server-mode-gbserver_mode)); a shared server sets its own [deployment settings](../configuration/deployment.md) (`standalone` forces standalone). |
| `GBSERVER_DEFAULT_BUILDRUNNER_TYPE` | `job` (k8s), `process`, or `thread` — how `build-watch` / `build-runner` execute builds. |
| `GBSERVER_GITHUB_TOKEN` | Default GitHub token for the watchers/runner (overridable per-command with `--gh-token`). |

For everything else — storage, [authentication](../rest-api/README.md#authentication), messaging, image
tags, etc. — see [Configuration](../configuration/README.md).

## Where commands live

`gbserver`'s root ([`src/gbserver/cli.py`](../../src/gbserver/cli.py)) discovers subcommands dynamically
from [`src/gbserver/commands/`](../../src/gbserver/commands/): a file `command_<name>.py` becomes the
`gbserver <name>` command (underscores → hyphens), exporting a `cli` Click command.

## See also

- [CLIs overview](README.md) — how `gb` and `gbserver` relate
- [`gb` CLI reference](gb-cli-reference.md) — the client CLI
- [Environment setup](../environments/setup/) · [Troubleshooting](../help/troubleshooting.md)
