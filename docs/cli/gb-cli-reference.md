# `gb` CLI reference

Quick reference for the `gb` command. The CLI is a thin client over
gbserver's REST API at `/api/v1`.

> Run `gb <command> --help` or `gb <command> <subcommand> --help` for the
> exhaustive list of options. This page is the cheat sheet — it lists what's
> there and points at the source for the details.

## Top-level options

| Option       | Notes |
|--------------|-------|
| `--loglevel` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, `CRITICAL`. |
| `--format`   | `simple` (default), `json`, or `plain` — varies by command. |
| `--quiet`    | Suppress informational output. |
| `--skip-version-check` | Skip the client/server version check at startup. The check's result is cached for 6 hours (`GBCLI_VERSION_CHECK_TTL`, in seconds); `gb version --check-updates` always checks live. |
| `--context NAME` | Use this [context](#contexts) for this command only (also accepted after the subcommand). |

The server a command talks to, and the credentials it uses, come from the
active [context](#contexts). See [Authentication](#auth--authentication) and the
[REST API docs](../rest-api/README.md#authentication) for the full credential model.

## Contexts

A **context** is a named gbserver plus the identity you use there, as in kubectl.
Contexts live in `~/.gbcli/config` (`[contexts.<name>]`, plus `current-context`)
and their credentials in `~/.gbcli/credentials`. With no configuration, the CLI
uses the implicit `local` context: a standalone server at
`http://127.0.0.1:$GBSERVER_PORT` (default 8080). The name `local` is reserved for a server on
this machine.

| Command | Purpose |
|---------|---------|
| `gb auth login --server https://… [--context NAME]` | Add a context for a server and switch to it. The name defaults to the server's deployment name; the login flow to the one the server prefers. |
| `gb config get-contexts` (alias `list`) | List contexts; `*` marks the current one. |
| `gb config current-context` (alias `status`) | Print the current context. |
| `gb config use-context NAME` | Switch to a context. |
| `gb config rename-context OLD NEW` / `delete-context NAME` | Rename or remove a context (its credentials and space cache go with it). |
| `gb config view [NAME]` / `refresh [NAME]` | Show, or fetch again, the server's configuration cached for a context. |

A command picks its context from, highest first: `--context`, `GB_CONTEXT`,
`GBSERVER_HOST` (an unsaved context for that URL), the deprecated `GB_ENVIRONMENT`,
`current-context`, then `local`. `GB_WEB_UI_URL` overrides the web UI URL the server advertises.

The server's configuration (`GET /api/v1/deployment-config`) is cached at login
and refreshed only by `gb config refresh` or another login.

`GB_ENVIRONMENT` is deprecated. Its value selects the one saved context whose
DEPLOYMENT (in `gb config get-contexts`) has that name, or that was migrated
from that env by an older `gb`, with a warning. Deployment names are the
servers' own and may collide: anything but exactly one match fails.
`STANDALONE` selects `local`. Use `--context` or `GB_CONTEXT` instead.

On first use, a `~/.gbcli` written by an older `gb` is migrated to contexts. Its
space settings are copied, so an older `gb` keeps working on the same files;
`gb cleanup --all` removes everything, old entries included. If the server address
can't be determined, commands stop with a `gb auth login --server` hint; that
login carries the space settings over.

## Command groups

Each top-level group is implemented in a single file under
[`src/gbcli/commands/`](../../src/gbcli/commands/) — `command_build.py`
becomes `gb build`, etc.

### `build` — work with builds

Most-used group. Submit, monitor, and inspect builds.

| Subcommand | Purpose |
|------------|---------|
| `gb build start [-f <build.yaml>] [TARGETS...]` | Submit a build. Optionally name specific targets. |
| `gb build validate [TARGETS...]` | Validate without submitting. |
| `gb build list` | List builds. |
| `gb build status <build-id>` | Show status and per-step state. |
| `gb build log <build-id>` | Stream or fetch build logs. |
| `gb build cancel <build-id>` | Cancel a running build. |
| `gb build restart <build-id>` | Restart a finished build in a fresh runner, skipping succeeded targets. |
| `gb build describe [<build-id> \| -f <build.yaml>]` | Describe targets and steps. |
| `gb build diff <build-id-1> [<build-id-2>]` | Diff two builds (or one against its `build.yaml`). |
| `gb build lineage <build-id>` | Show build lineage. |
| `gb build monitor <build-id>` | Live progress view. |
| `gb build init [NAME \| -f <file>]` | Scaffold a new build definition. |
| `gb build update <build-id>` | Update description or tags. |
| `gb build notification [on\|off]` | Toggle build notifications for the active space. |

Common flags: `--param key=value` (repeatable), `--param-file <file>`
(repeatable; layered over the recipe's `parameters.yaml`, later files win; see
[Layering parameter files](../builds/build-yaml-specification.md#ii6-parameters-and-jinja-templating)),
`--tag <name>`, `--skip-validation`, `--format json`.

### `artifact` — work with artifacts

Upload, download, register, and tag artifacts produced or consumed by builds.

| Subcommand | Purpose |
|------------|---------|
| `gb artifact push --from-local <path> --artifact-name <name> --type <type>` | Upload a local artifact to HuggingFace and register it. `--type` is one of `model`, `dataset`, `bucket` (`--hf-organization` selects the org; `--resource-group-id` applies to HF Enterprise orgs only — see [HuggingFace push](../builds/hf-push.md#enterprise-vs-non-enterprise-organizations)). If an earlier `gb artifact push` registered the artifact but its upload did not complete, rerun with `--retry`: it reuses that registration (status `pending`, `failed` or `cancelled`; yours, or in a space you administer) and marks it `success` once the upload completes. It never overwrites a successful artifact, refuses an archived one (unarchive it first), and refuses a build's outputs (use `gb build restart`). Don't retry while the original push may still be uploading. |
| `gb artifact register --artifact-name <name>` | Register an existing artifact on HuggingFace without uploading. |
| `gb artifact list` | List artifacts; filter by build, space, user, tag, or checksum. |
| `gb artifact download <artifact-id>` | Download by UUID or URI. |
| `gb artifact describe <artifact-id>` | Show description and tags. |
| `gb artifact checksum <artifact-id>` | Print the checksum. |
| `gb artifact update <artifact-id>` | Update description or tags. The only status changes allowed are `pending` to `success`/`failed`/`cancelled` and `failed`/`cancelled` to `pending`; `success` is final. |
| `gb artifact archive <artifact-id>` / `unarchive` | Toggle archived state. |
| `gb artifact copy <artifact-id> --space-to <space>` | Copy a model to another space. |

### `auth` — authentication

| Subcommand | Purpose |
|------------|---------|
| `gb auth login [--server URL] [--context NAME] [--token \| --sso \| --api-key]` | Authenticate. Without a flag, uses the server's preferred flow; `--sso` uses single sign-on (see below); `--api-key` uses gbserver API credentials. `--server` adds (and switches to) a context for that server. |
| `gb auth provider [--set <provider>]` | Show or change the default auth provider. |
| `gb auth refresh [--format json]` | Renew the SSO login now with its refresh token (SSO logins only). |

#### SSO login (`--sso`)

| Command | Use when |
|---------|----------|
| `gb auth login --sso` | The browser runs on the same machine as `gb`. The CLI opens the sign-in page and receives the browser's redirect on `http://127.0.0.1:48731/callback`. |
| `gb auth login --sso --redirect-port N` | Port 48731 is taken. `N` must match a redirect URI registered with the SSO provider; ask your gbserver admin. |
| `gb auth login --sso --remote` | `gb` can't receive the redirect (e.g. over SSH). Open the printed URL in a browser on any device, sign in, click **Copy verification code**, and paste it at the CLI's prompt. |

`--remote` and `--redirect-port` require `--sso` and can't be combined. Over
SSH, or with no desktop browser, `--sso` exits right away and points to
`--sso --remote`; use that too if `--sso` times out or can't listen on the port.
If the redirect can reach this machine anyway (VS Code Remote-SSH, or SSH port
forwarding of 48731), a set `BROWSER` variable skips that check.

Paste a verification code only into a `gb` you started yourself, and never
send it to anyone: whoever started the login can use it to sign in as you. Only
sign in through a URL that your own `gb` printed.

The paste is hidden. If a long code is reported as not valid on macOS, the
terminal's 1024-byte input line limit may have cut it; see the
[auth design notes](../rest-api/multi-provider-authentication.md#token-exchange-proxy).

#### SSO refresh

An SSO login lasts only as long as its id_token (often an hour or two). When
the SSO provider also issued a refresh token, `gb` renews the login itself: any
command that sends credentials to gbserver first refreshes the id_token if it
expires within the margin below. This happens silently; problems are reported
on stderr, never stdout, and `gb` never opens a browser for it. A refresh can't
outlast the provider's own session: once the provider rejects the refresh
token, run `gb auth login --sso` again.

`gb auth refresh` refreshes right away, however long the id_token has left, and
prints its new expiry. It exits with status 1 for a login that isn't SSO, has
no refresh token, or whose refresh fails. With `--format json` it prints one
JSON object instead, with the expiry in ISO 8601 with the UTC offset:

```json
{"success": true, "login": "user@example.com", "server": "https://gbserver.example.com", "expires_at": "2026-12-10T13:55:11-08:00"}
{"success": false, "reason": "rejected", "error": "The SSO login can't be renewed: ..."}
```

`reason` is `not_sso`, `not_logged_in`, `no_refresh_token`, `rejected` (log in
again) or `failed` (a retry may work).

| Variable | Default | Purpose |
|----------|---------|---------|
| `GB_AUTH_AUTO_REFRESH` | `true` | `false` (or `0`, `no`, `off`) turns off the automatic refresh; `gb auth refresh` still works. |
| `GB_AUTH_REFRESH_MARGIN_MINUTES` | `15` | Refresh automatically once the id_token has this many minutes or fewer left. `0` waits until it has expired. |

GitHub and API-key logins are never refreshed.

### `space` — work with spaces

A space is the gbserver-side container for environments, steps, builds, and
artifacts.

| Subcommand | Purpose |
|------------|---------|
| `gb space list [--all] [--refresh]` | List spaces visible to the user. |
| `gb space set <space-name>` | Set the active space for subsequent commands. |

### `environment` — compute environments

Generate an `environment.yaml` from a template, add or replace it in your GB home or a
space, and remove and inspect the environments of a space. `gb env` is an alias.
`generate` runs locally. `create` and `render-templates` take a target:
`--local` writes your GB home's assets directly, with no server
(`space://home/environments/<path>`, read by every local space listing
`file://$GB_HOME/configurations/assets`); `--remote --space <name>` goes through gbserver
(the CLI context's) into a space stored in a directory (`file://`) or in the gb_spaces table
(`db://spaces/<name>`), as `space://environments/<path>`. `remove`, `list` and `describe`
go through gbserver. A git-backed space's environments are committed to its repository
instead. See
[Creating environments](../environments/README.md#creating-environments-gb-environment).

| Subcommand | Purpose |
|------------|---------|
| `gb environment generate -f <template> [--param-file <file>]... [--param key=value]... [-o <file>] [--overwrite]` | Fill a template's `$${NAME}` parameters (base layer: `environment-parameters.yaml` next to the template) and validate the result. Prints it, or writes `-o` (mode 600, creating its directory). Renders only. |
| `gb environment create (--local \| --remote --space <name>) -f <file> --path <path> [--force] [--dry-run]` | Add an environment file (any name). `--local`: into your GB home's assets, as `space://home/environments/<path>`, no server. `--remote`: into the space, as `space://environments/<path>`. Refuses a path already in use (unless `--force`), a yaml `name:` another environment there has, and a path nested in or around another environment. With `--remote`, overriding an inherited environment at the same path is allowed, with a warning. |
| `gb environment render-templates (--local \| --remote --space <name>) --env-params-dir <dir> [--templates-dir <dir>] [--dry-run]` | Render every environment template (default: the shipped `configurations/templates/environments/`) that has a `<dir>/<name>.yaml`, and create each at `<name>`, replacing an earlier one. `--local` also copies the template's other files and is what `make templated-envs` runs; `--remote` names the space variables to set. Nothing is created if a template doesn't render. See [Environment templates](../../configurations/templates/environments/README.md). |
| `gb environment remove --path <path> [--recursive] [--yes] [--dry-run]` | Remove one of the space's own environments. `--recursive` also removes the directory's other files (e.g. environment-scoped `steps/`). |
| `gb environment list [--all]` | List the space's environments; `--all` adds those inherited from `base_uris` (with their source, and which are shadowed). |
| `gb environment describe --path <path>` | Print the `environment.yaml` the space resolves `<path>` to, and where it comes from. |

`remove`, `list` and `describe` take `--space <name>` (default: the active space); all take
`--format`. Creating (`--remote`) and removing need space admin.

### `secret` — manage secrets

Per-space or per-user secrets pulled by builds at runtime. See also
[`secrets/`](../secrets/README.md).

| Subcommand | Purpose |
|------------|---------|
| `gb secret list [--space \| --personal]` | List secrets. |
| `gb secret get <name>` | Show a secret. |
| `gb secret create <name> --value <text>` (or `--from-file <path>`) | Create. |
| `gb secret update <name>` | Update. |
| `gb secret delete <name>` | Delete. |

### `step` — work with step definitions

| Subcommand | Purpose |
|------------|---------|
| `gb step list [--space \| --step-repo]` | List available steps. |
| `gb step describe <name>` | Show step contents and config. |

### `template` — work with build templates

| Subcommand | Purpose |
|------------|---------|
| `gb template list [--space \| --template-repo]` | List templates. |
| `gb template describe <name>` | Show template contents. Supports `--format simple\|full\|json`. |

### `tag` — list tags

| Subcommand | Purpose |
|------------|---------|
| `gb tag list [--builds \| --artifacts]` | List tags. Filter with `--space` and `--username`. |

### `cleanup` — clean local state

| Subcommand | Purpose |
|------------|---------|
| `gb cleanup --all` | Clean everything below. |
| `gb cleanup --config [--yes]` | Remove `~/.gbcli/config`, including contexts (asks first unless `--yes`). |
| `gb cleanup --credentials` | Remove `~/.gbcli/credentials`. |
| `gb cleanup --local-cache` | Clear `~/.gbcli/workdir`. |
| `gb cleanup --space-repo-fork` | Print instructions to delete a fork repo. |

### `admin` — admin-only operations

| Subcommand | Purpose |
|------------|---------|
| `gb admin log <module>` | Fetch server logs for `gbserver-rest-server`, `gbserver-build-watch`, or `gbserver-build-runner`. |
| `gb admin space-membership` | List/add/remove/update space members. |

### `dataset` — *placeholder*

Subcommands (`search`, `diff`, `import`, `list`, `move`, `download`) currently
print "not yet available". Use `gb artifact` for dataset operations today.

### `version` — client version

| Subcommand | Purpose |
|------------|---------|
| `gb version` | Show client version. |
| `gb version --check-updates` | Check for a newer release. |
| `gb version --client` | Print only the client version. |

## Where commands live

Each command's source is the place to look when `--help` isn't enough:

```
src/gbcli/
├── cli.py                    # top-level group, global options
├── commands/
│   ├── command_admin.py
│   ├── command_artifact.py
│   ├── command_auth.py
│   ├── command_build.py
│   ├── command_cleanup.py
│   ├── command_dataset.py
│   ├── command_environment.py
│   ├── command_secret.py
│   ├── command_space.py
│   ├── command_step.py
│   ├── command_tag.py
│   ├── command_template.py
│   ├── command_version.py
│   └── common_options.py     # shared flags
├── client/                   # REST client
└── services/                 # higher-level operations
```

## See also

- [CLIs overview](README.md) — how `gb` and `gbserver` relate
- [`gbserver` CLI reference](gbserver-cli-reference.md) — the server / operator CLI
