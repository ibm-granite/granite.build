# AGENTS.md

This file provides guidance to coding agents (Claude Code and others) when working with code in this repository.

## Git Commits

Always create commits with the `-s` (sign-off) flag — e.g. `git commit -s -m "..."`. The upstream repo (`ibm-granite/granite.build`) enforces the [DCO check](https://developercertificate.org/), which requires a `Signed-off-by:` trailer on every commit. Commits without it will fail CI on the PR.

## GitHub PRs and Issues

When writing PR or issue descriptions, comments, and reviews, do **not** use bare `#`-number notation (`#1`, `#2`, …) to enumerate list items or steps. GitHub auto-links `#N` to the issue or PR with that number, so a list numbered this way turns into a set of misleading cross-references. Use plain numbers (`1.`, `2.`), letters (`(a)`, `(b)`), or descriptive names instead. Reserve `#N` for genuine references to a specific issue or PR (e.g. "builds on #257").

## Project Overview

gbserver is the build orchestration server for LLM.Build (Granite.Build). It manages model build pipelines — watching PRs and repos for build configurations, executing multi-step builds on Kubernetes/LSF clusters, and exposing a REST API for build management. Written in Python 3.11+, it uses Click for CLI, FastAPI for the REST API, and SQLAlchemy with PostgreSQL for metadata storage.

## Common Commands

### Virtual Environment Setup
```shell
make venv        # standalone: [standalone,thirdparty,dev], PyPI only
source .venv/bin/activate
```

### Running Tests
`pytest -s test` runs the suite (live tests take their secrets from the environment or a git-ignored `.env.test`, and skip the ones that need a secret that isn't set; see `docs/testing/README.md#live-test-secrets`); narrow with the usual `test/dir`, `file.py`, or `file.py::Class::method` args. `make help` (or plain `make`) lists every target with a one-line description. The non-obvious ones:
```shell
make test-pr          # live PR selection: test/unit, test/recipes and test/e2e, not extended (coverage + parallel)
make test-merge       # test-pr plus the `extended` tests
# `-setup` targets provision the venv and infra first:
make quick-tests-setup quick-tests        # fast: GBTEST_MODE=mock, -m "not templated_cluster and not extended", no coverage (PYTEST_COV="--cov --cov-report=xml" turns it on)
make extended-tests-setup extended-tests  # full: GBTEST_MODE=live, -m "not templated_cluster"; setup also brings up SLURM, kind and (best effort) PostgreSQL, NATS, RabbitMQ
make kube-setup    # just the kind cluster for the skypilot/kubernetes tests (installs pinned kind + kubectl into the venv,
                   # socat + GNU netcat if missing; needs docker; leaves your current kube context as it was)
make templated-envs ENV_PARAMS_DIR=<dir>  # render the site environments (space://home/environments/<name>)
                   # the real-cluster (templated) tests need; they skip without them.
                   # See configurations/templates/environments/README.md
make kube-teardown # delete the kind cluster and remove gbserver's cloud_config from ~/.sky/config.yaml
```

### Formatting and Linting
```shell
make format        # isort + black on everything
make staticcheck   # pylint + mypy on src/gbserver/
```

### Docker Images
```shell
# Build container image (requires clean git status)
make image      # native platform
make imagex     # cross-platform (for Mac ARM → linux/x86_64)
# DOCKER defaults to podman; override with DOCKER=docker
```

### CLI Usage
```shell
gbserver --help
gbserver rest-server --help
GBSERVER_MODE=standalone gbserver build-watch --build-dir <dir>   # server components need a mode
GBSERVER_MODE=standalone gbserver build-runner ...
```

## Architecture

### Source Layout (`src/gbserver/`)

Most directory names are self-describing; these carry non-obvious behavior worth knowing up front:

- **cli.py** — Click CLI root. Discovers subcommands from `commands/command_*.py` (`command_build_watch.py` → `build-watch`).
- **build/** — Core execution engine. Hierarchy: a `Build` contains `Target`s, each has `Step`s, each `Step` produces a `TargetStepRun`.
- **buildwatcher/** — Watches for pending builds (PRs or local dirs) and dispatches runners as k8s jobs, processes, or threads (`GBSERVER_DEFAULT_BUILDRUNNER_TYPE`).
- **storage/** — Persistence layer; `storage_factory.py` selects the backend (`sql/` PostgreSQL, `sqlite/` local) from `GBSERVER_METADATA_STORAGE`. `singleton_storage.py` is the global access point.
- **types/** — Pydantic models. `constants.py` is the central `GBSERVER_*` env-var registry; `gbserverenvconfig.py` handles DEV/STAGING/PROD config.
- **builtins/** — Built-in step implementations (gbstep, command, hfpull, hfpush, s3pull, s3push).
- **api/** (FastAPI, routes under `/api/v1`), **spacesecretmanager/**, **github/**, **messaging/**, **resilience/**, **metrics/**, **monitoring/**, **environment/** (k8s, LSF) — self-explanatory by name.

### Test Layout (`test/`)

- **conftest.py** — Session setup loading the live test secrets (environment, `.env.test`, and plugins implementing the `pytest_gbtest_load_test_env` hook in `libgbtest/hookspecs.py`); also dumps build state on pytest failure.
- **unit/** — Mirrors source structure. `secret_manager`-marked tests need real IBM Cloud and are excluded by default.
- Parallelism via `pytest-xdist` `--dist=loadgroup`.

## Environment Variables

The central registry is `src/gbserver/types/constants.py`. All gbserver env vars use the `GBSERVER_` prefix. Key ones for development:

- `GBSERVER_MODE` — `standalone` (default) or `shared`; a shared server sets its own settings (`GBSERVER_DEPLOYMENT_CONFIG` / `GBSERVER_*`, see docs/configuration/deployment.md). The `gb` CLI picks its server by context (`gb config use-context`, `--context`, `GB_CONTEXT`).
- `GBSERVER_GITHUB_TOKEN` — GitHub Enterprise access token
- `GBSERVER_DEFAULT_BUILDRUNNER_TYPE` — `job` (k8s), `process`, or `thread` (useful for local dev: set to `thread` to avoid needing a cluster)
- `GBSERVER_METADATA_STORAGE` — Storage backend selection (default: `sql`)
- `GBTEST_ENV_FILE` — env file for the live test secrets (default: `.env.test` at the repo root)

## Code Style

- Formatting: **black** (default config) + **isort** (profile: black)
- Linting: **pylint** (config in `.pylintrc`) + **mypy** (`--disable-error-code=import-untyped`)
- Python 3.11+ required (3.12 for pylint target)
- Apache License 2.0. Every source file needs the license header (see
  "License headers" in [CONTRIBUTING.md](CONTRIBUTING.md)); add it with
  `python scripts/check_license_headers.py --fix FILE...`

## Frontend (gb-ui)

The `frontend/` directory is a yarn workspace: `frontend/packages/ui-core` holds the generic, standalone-capable dashboard code (components, API clients, hooks, config, styles, types) and `frontend/apps/standalone` is the thin Next.js app shell that builds it into a static export. `src/gb_ui_backend/` is the analytics service backing it. Both are part of this repo after the gb-ui migration.

Another deployment, in a separate repo, can depend on both as external packages and layer its own pages on top. Two independent distribution mechanisms exist:

- **Frontend**: `scripts/publish-ui-core.sh` runs `git subtree split --prefix=frontend/packages/ui-core` and tags the result `ui-core-<tag>` per release (the subtree split's own temp branch is deleted once the tag exists), that a consumer's `package.json` depends on via yarn's git shorthand (e.g. `ibm-granite/granite.build#ui-core-v0.3.4`).
- **Backend**: `src/gb_ui_backend/` carries its own nested `pyproject.toml` (distribution name `granite-build-analytics`), independent of the root `pyproject.toml`'s `analytics`/`standalone`/`chat` extras below. This lets a consumer depend on `pip install "granite-build-analytics @ git+https://github.com/ibm-granite/granite.build.git@<tag>#subdirectory=src/gb_ui_backend"` without pulling in the whole granite.build distribution (gbserver, gbcli, etc.). `src/gbcommon/` (needed for one `parse_boolean` helper) is bundled into the same nested distribution rather than declared as its own dependency — pip does not reliably resolve a *nested* package's own relative `file:` dependency against that package's own directory, only against the top-level install's CWD, so bundling avoids the problem entirely. Since `gb_ui_backend` only touches `gbcommon.types.constants` (no `gbserver` dependency), the rest of `gbcommon` rides along inertly.
  - The nested distribution deliberately has no `chat`/`chat-anthropic` extras (unlike the root `pyproject.toml`'s, see "Agent Chat" below): Agent Chat's tool-calling loop spawns `gbmcp`, whose tools call `gbcli`'s `GBClient` — pulling in essentially all of `gbcli`'s `services/` layer and most of this repo's base dependency list (click, requests, PyYAML, GitPython, huggingface-hub, jsonschema, pandas, pyarrow, ...). Bundling that would defeat the point of the nested package. A nested-only install therefore does not get Agent Chat; it would need a full `granite.build[chat]` install alongside `granite-build-analytics` for that feature to work.
  - Similarly, `gbserver` imports elsewhere in `gb_ui_backend` (e.g. build.yaml extraction from archives) are lazy and guarded, so a nested-only install doesn't fail loudly — it just silently loses that functionality. "No `gbserver` dependency" above is about `gbcommon` specifically, not a blanket guarantee for all of `gb_ui_backend`.
  - `gbcommon` ships in both the root distribution and this nested one. Functionally inert as described above, but a consumer who installs both `granite.build[...]` and `granite-build-analytics` into the same environment ends up with two copies contributing to one `gbcommon` import path — last-writer-wins by `sys.path` order.

### Frontend commands

```shell
# Compile and sync to src/gbserver/static/ui/ (incremental — reuses .next/ cache)
make build-frontend

# Full clean rebuild (wipes frontend/apps/standalone/out/, frontend/apps/standalone/.next/, src/gbserver/static/ui/)
make clean-frontend && make build-frontend

# Wipe all build artifacts without rebuilding
make clean-frontend
```

`yarn build` produces a static export and removes `out/404.html` via a postbuild script so the SPA fallback handler works correctly. `build-frontend` does not call `clean-frontend` — run them together for a guaranteed fresh compile.

### Running modes

The frontend has two modes:

**Standalone mode** — gbserver serves the compiled static files and REST API from the same origin. This is the default for end users.

```shell
make build-frontend           # compile once (or after any frontend change)
gbserver standalone           # serves UI + API at http://localhost:8080
```

API calls use relative paths (`/api/v1`, `/api/analytics`) — no extra configuration needed. To point the frontend at a different gbserver, set `GBSERVER_API_URL` at build time:

```shell
GBSERVER_API_URL=http://other-host:8080 make build-frontend
gbserver standalone
```

**Dev mode** — Next.js dev server at `:3000` with hot reload. Useful when iterating on UI changes without rebuilding the static export.

```shell
cd frontend && yarn dev       # UI at http://localhost:3000, no backend required
```

Without a backend, the UI loads but all data pages show empty states. To connect to a running gbserver:

```shell
# frontend/apps/standalone/.env.local
GBSERVER_API_URL=http://localhost:8080
```

```shell
cd frontend && yarn dev       # proxies /api/* to gbserver at :8080 (no CORS)
```

`GBSERVER_API_URL` in `.env.local` sets the proxy destination — the browser always uses relative paths, so no CORS configuration is needed on gbserver.

### Running with the analytics service

`gb_ui_backend` ships in the `standalone` extra (`pip install -e ".[standalone]"`). When installed, gbserver mounts its routers at `/api/analytics/*` in its own process — no separate port. The analytics DB (`GB_UI_DATABASE_URL`, see table below) is auto-derived from `GBSERVER_METADATA_STORAGE` when unset.

### Agent Chat

A floating chat widget (rendered globally by `ClientShell`) backed by a hand-rolled agentic tool-calling loop that calls gbmcp's tools on the user's behalf, against either Claude directly or any OpenAI-compatible model API.

- **Backend**: `src/gb_ui_backend/api/chat.py` (`/api/analytics/chat/{status,stream,stop,confirm}`) + `src/gb_ui_backend/services/chat_agents/` — `tool_loop_backend.py` (the loop itself), `providers/{anthropic_provider,openai_compat_provider}.py`, `dashboard_tools.py`, `gbmcp_policy.py`, `tool_registry.py`, `ui_actions.py`.
- **Frontend**: `frontend/packages/ui-core/components/ChatWidget.tsx` + `.module.scss`, `frontend/packages/ui-core/api/chat.ts`, `frontend/packages/ui-core/lib/sse.ts` (SSE stream parsing for `chat.ts`'s streaming responses).
- **Config** (`Config` in `src/gb_ui_backend/config.py`): `chat_backend` (default `tool_loop`), `chat_model`, `chat_llm_base_url`/`chat_llm_api_key` (fall back to `llm_base_url`/`llm_api_key` if unset, via `resolved_chat_llm_base_url`/`resolved_chat_llm_api_key`), `chat_provider` (`openai_compatible` or `anthropic`, auto-detected if unset — OpenAI-compatible wins auto-detection since it requires no external API key). `Config.chat_enabled` reports whether either provider is actually configured. Anthropic auth reads the standard `ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` env vars directly (not `GB_UI_`-prefixed — read by the `anthropic` SDK itself).
- **Install**: the `chat` extra (`mcp`) is bundled into `standalone` by default (`regex`, which `search_build_yaml` uses, is a core dependency); `chat-anthropic` additionally adds the `anthropic` package and is opt-in (Anthropic is not the default provider).

### Frontend source layout

| Path | Description |
|------|-------------|
| `frontend/packages/ui-core/` | Shared, generic dashboard library — no app router, no build step. Consumed both by `apps/standalone` here and, as an external git dependency, by other deployments |
| `frontend/packages/ui-core/components/` | Shared React components (Carbon Design System) |
| `frontend/packages/ui-core/api/` | API clients — `gbserver.ts`, `analytics.ts`, `chat.ts`, `dataProcessing.ts`; all built through `client.ts`'s `createApiClient()` |
| `frontend/packages/ui-core/api/client.ts` | `apiBase()` helper — handles `GBSERVER_API_URL` override — plus `createApiClient()`, the factory every client above is created with, and the host overrides it applies |
| `frontend/apps/standalone/app/` | Next.js App Router pages |
| `frontend/apps/standalone/next.config.ts` | Build config — static export in standalone mode, rewrite proxy in dev, `transpilePackages: ['@granite-build/ui-core']` |
| `frontend/apps/standalone/.env.local.example` | Dev environment template — copy to `.env.local` |
| `frontend/packages/ui-core/components/ChatWidget.tsx` | Agent Chat floating widget, rendered globally by `ClientShell` |
| `frontend/packages/ui-core/lib/sse.ts` | SSE stream parsing shared by `api/chat.ts` |
| `src/gb_ui_backend/` | Analytics service — FastAPI routers for charts, AI analysis, Agent Chat; included directly into gbserver, and independently pip-installable (see nested `pyproject.toml` above) |
| `src/gb_ui_backend/api/chat.py`, `services/chat_agents/` | Agent Chat backend — tool-calling loop against gbmcp, Anthropic/OpenAI-compatible provider abstraction |
| `src/gb_ui_backend/config.py` | Pydantic settings — all `GB_UI_*` env vars |
| `src/gbserver/api/root_api.py` | Includes gb_ui_backend's routers under `/api/analytics/*` and calls its startup init |
| `src/gbserver/static/ui/` | Compiled frontend served by gbserver at runtime |

### Key env vars (frontend / analytics)

| Variable | Where set | Description |
|---|---|---|
| `GBSERVER_API_URL` | `frontend/apps/standalone/.env.local` or build env | API base URL. Dev: rewrite-proxy target. Standalone: baked into the bundle at `make build-frontend` time. Unset = same-origin default. |
| `GBSERVER_UI_DIR` | gbserver env | Override path to compiled frontend (default: `src/gbserver/static/ui/`) |
| `GB_UI_DATABASE_URL` | gbserver env | Analytics DB. Auto-derived from `GBSERVER_METADATA_STORAGE` when unset (`derive_analytics_database_url()` in `constants.py`): `sql` inherits `GBSERVER_SQL_*` as a `postgresql+asyncpg://` URL (with TLS cert if any), connecting to the same Postgres; `sqlite` uses its own `dashboard-analytics.db` under `GB_HOME_DIR`. |
| `GB_UI_DATABASE_CONNECT_ARGS` | gbserver env (internal) | JSON `create_async_engine()` connect args, set by gbserver when the SQL store needs TLS (carries the cert path — `ssl.SSLContext` isn't JSON-serializable). Not hand-set. |
| `GB_UI_GBSERVER_DB_URL` | gbserver env | gbserver's own DB for richer analytics. Auto-set to gbserver's SQLite file when unset and storage is sqlite. |
| `GB_UI_GBSERVER_URL` | analytics env | gbserver URL for the dev-mode startup banner (default: `http://localhost:8080`) |
| `GB_UI_LLM_BASE_URL` / `GB_UI_LLM_API_KEY` | analytics env | OpenAI-compatible endpoint for AI analysis (disabled if the URL is unset) + optional key (empty sends no auth header) |
| `GB_UI_LLM_API_KEY_HEADER` | analytics env | Header carrying the key (default `Authorization`, sent as `Bearer <key>`; any other name sends the bare key) |
| `GB_UI_LLM_URL_LAYOUT` | analytics env | `openai` (default, `<base_url>/v1/chat/completions`) or `slug-prefixed` (`<base_url>/<slug>/v1/chat/completions`) |
| `GB_UI_CHAT_LLM_BASE_URL` / `GB_UI_CHAT_LLM_API_KEY` / `GB_UI_CHAT_LLM_API_KEY_HEADER` / `GB_UI_CHAT_LLM_URL_LAYOUT` | analytics env | Agent Chat's own OpenAI-compatible endpoint. Unset, the base URL falls back to `GB_UI_LLM_BASE_URL`; the key, header and layout fall back to their `GB_UI_LLM_*` counterparts only while `GB_UI_CHAT_LLM_BASE_URL` is unset too, else take the defaults (no key) |
| `GB_UI_CHAT_PROVIDER` | analytics env | `openai_compatible` or `anthropic` — overrides Agent Chat's provider auto-detection |
| `GB_UI_CHAT_MODEL` | analytics env | Model identifier passed to Agent Chat's active provider (meaning is provider-specific) |
| `ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN` | analytics env | Enables Agent Chat's Anthropic provider — standard Anthropic SDK vars, deliberately not `GB_UI_`-prefixed |

## Deployment

- Container images built on UBI 10 minimal + Python 3.12
- No published platform images: a deployment builds the gbserver and sidecar images and pushes them to its own registry (`make publish-image publish-sidecar-image REGISTRY=<registry>/<namespace>`), then sets `GBSERVER_IMAGE_REPOSITORY`; the sidecar image is `gb-sidecar-monitoring` beside it (see `docs/configuration/deployment.md#images`)
- Kubernetes deployments managed via Helm charts in `k8s/chart/`
- CI via GitHub Actions (`.github/workflows/`). Actions are locked in `.github/workflows/actions.lock`: after changing a `uses:` line, run `gh actions-lock` (see CONTRIBUTING.md)
- Image tags derived from git commit SHA (`commit-<hash>`)