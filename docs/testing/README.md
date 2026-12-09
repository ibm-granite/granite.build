# Testing

> **Audience:** contributors running gbserver's test suites, and build authors validating a build with
> `gbtest`. Basic commands also live in [CONTRIBUTING.md](../../CONTRIBUTING.md).

Tests are driven through the **Makefile** (which wraps `pytest`) and, for build-level assertions, the
**`gbtest`** CLI. Markers and a mock/live mode select which tests run and whether they hit real services.

## Set up a virtual environment

| Target | Use |
|--------|-----|
| `make venv` | Standalone venv (`[standalone,thirdparty,dev]`, no IBM Artifactory). Used by the quick/extended suites and the SkyPilot PR workflow (`skypilot-pr.yml`). |
| `make ibm-venv` | IBM venv (`[all,dev]`); needs `ARTIFACTORY_USER` / `ARTIFACTORY_API_KEY`. Used by `cicd-pr-test`/`cicd-merge-test`. |

Both build into the single `.venv`, so building one replaces the other. The build records
the flavor in `.venv/.flavor`, and the IBM-venv test targets (`test-pr`, `test-merge`) refuse to
run if it is not `ibm` (a venv built before this file existed
only gets a warning). The old names
(`standalone-venv`, `dev-venv`, `cicd-venv`, `demo-venv`, `g4os-skypilot-venv`) are deprecated aliases.

Then `source .venv/bin/activate`. Loading test secrets from IBM Secrets Manager requires
`GBTEST_SPS_IBMCLOUD_API_KEY` (see [env vars](#test-modes-and-environment-variables)).

## Run the suites (Makefile)

| Command | What it runs |
|---------|--------------|
| `make quick-tests-setup quick-tests` | Fast suite — `GBTEST_MODE=mock`, `-m "not ibm and not extended"`, no infrastructure. |
| `make extended-tests-setup extended-tests` | Full suite — `GBTEST_MODE=live`, `-m "not ibm"` (includes `extended`); setup also brings up [SLURM](../environments/setup/skypilot-slurm-setup.md) and kind, plus (best effort) PostgreSQL, NATS and RabbitMQ. |
| `make test-standalone` | Open-source CI suite — `test/unit`, no IBM infra. |
| `make cicd-pr-test` / `make cicd-merge-test` | CI suites (abbreviated / extended), with coverage + parallelism. |
| `make py-test ARGS="…"` | Quick local `pytest -s` with the default markers; pass extra pytest args via `ARGS`. |

Under the hood these call `pytest` with coverage and `pytest-xdist` (`-n auto --dist=loadgroup`).

### Overriding test macros

Pass any of these as `make VAR=value` to control a test run (they're `?=` defaults in the Makefile):

| Macro | Default | Effect |
|-------|---------|--------|
| `PYTEST_TEST_TARGETS` | `test` | The path(s) pytest runs (used by `.test`-based suites like `quick-tests`/`extended-tests`). |
| `PYTEST_MARKERS` | per-suite | The `-m` marker expression (e.g. `"not ibm and not extended"`). |
| `GBTEST_MODE` | per-suite | `mock` or `live`. |
| `PYTEST_NUM_TEST_PROC` | `auto` | xdist worker count (`-n`); use `0` or `1` to disable parallelism when debugging. |
| `PYTEST_DIST_MODE` | `loadgroup` | xdist distribution (`--dist`). |
| `PYTEST_COV` | `--cov --cov-report=xml` | Coverage flags; override empty (`PYTEST_COV=`) to skip coverage. |
| `PYTEST_CAPTURE` | `-s` | Output capture; override empty (`PYTEST_CAPTURE=`) to let pytest capture. |
| `ARGS` | `test` | For `make py-test` only — passed straight to `pytest` (paths, `-k`, etc.). |

The marker-set variables `DEFAULT_PYTEST_MARKERS`, `STANDALONE_PYTEST_MARKERS`, `PR_PYTEST_MARKERS`, and
`MERGE_PYTEST_MARKERS` can likewise be overridden.

**Scope a suite to specific tests** with `PYTEST_TEST_TARGETS` — this keeps the suite's mode/markers/infra
while narrowing the paths. For example, to run just the SkyPilot-SLURM standalone build-integration tests
through the extended suite (live mode):

```bash
# one-time: provision the venv + SLURM the extended suite needs
make extended-tests-setup

# then run just those tests (repeat as needed; the setup is reused)
make extended-tests PYTEST_TEST_TARGETS=test/integration/standalone/buildrunner/skypilot_slurm
```

For a quick **single file or test**, `make py-test` with `ARGS` (passed straight to `pytest`) is simplest:

```bash
# a whole standalone build-integration file
make py-test ARGS="test/integration/standalone/buildrunner/bash/test_buildrunner_1step_local.py"
# narrow to one test with -k
make py-test ARGS="test/integration/standalone/buildrunner/bash -k retry"
```

`py-test` uses the default markers and `GBTEST_MODE=live`; add `GBTEST_MODE=mock` for mocked services.

## Run pytest directly

```bash
# a whole directory
pytest -s test/unit/space
# a single file, class, or method (fastest feedback)
pytest -s test/unit/space/test_space_config.py::TestSpaceConfig::test_load
# select by marker
pytest -s -m "not ibm and not extended" test/unit
```

`--dist=loadgroup` keeps tests tagged `@pytest.mark.xdist_group(name=…)` on the same worker (so a group
that shares state doesn't split across processes).

## Markers

Tests are tagged with markers (declared in `pyproject.toml`); suites select tests with `-m` expressions.
The two you'll reach for most:

- **`ibm`** — requires **IBM infrastructure**: IBM's network, clusters or accounts. Here that is
  only the build tests that run on BlueVela: the integration tests under
  `test/integration/ibm/` and the step tests.
  Open-source and standalone runs exclude these with `-m "not ibm"`. Running them needs the
  [IBM-infrastructure env vars](#test-modes-and-environment-variables) below.
- **`ibm_extra(<module>, ...)`** — needs a package from the optional `ibm` extra (e.g.
  `kubernetes_asyncio`), not IBM infrastructure. Without the named module the test is
  skipped with that reason, so a venv without the extra needs no `-m` filter; `-m "not ibm_extra"`
  lists what it can run. `requires_k8s` in `test/libgbtest/constants.py` is `ibm_extra("kubernetes_asyncio")`.
- **`extended`** — slow / real-infrastructure tests (defined as `extended_testing_only = pytest.mark.extended`
  in [`test/libgbtest/constants.py`](../../test/libgbtest/constants.py)). The fast suites run `-m "not extended"`;
  `make extended-tests` (or `pytest -m extended`) includes them. There is **no enable-flag environment
  variable** — extended tests are gated purely by this marker.

Other markers: `standalone` (only standalone deps), `thirdparty` (open-source deps, CI-runnable),
`secret_manager` (IBM Cloud Secrets Manager), `nats_server` (running NATS), `docker_required`
(Docker/Podman daemon), `skypilot_integration` (local SLURM — `make integration-test`),
`hf_integration` (real HuggingFace Hub), `slow`, and `live` (opt specific services into live mode).

## Test modes and environment variables

`GBTEST_MODE` controls whether external services are mocked or real: `mock` (the quick suite's default —
placeholder credentials, services stubbed) or `live` (real connections). You can opt individual services
into live mode with `GBTEST_LIVE_<SERVICE>=true` (e.g. `GBTEST_LIVE_STORAGE=true`) or per test with
`@pytest.mark.live("storage", "github")`. The services are listed in `SERVICES` in
`test/libgbtest/mode.py`. `"space_access"` lifts only the mock-mode bypass of space-access checks
(`is_super_admin`, write access) and keeps the other GitHub mocks; `"github"` lifts all of them.

The run-relevant environment variables:

| Variable | Purpose |
|----------|---------|
| `GB_ENVIRONMENT` | `DEV` / `STAGING` / `PROD` / `STANDALONE` — selects cluster, namespace, storage, and standalone defaults. |
| `GBTEST_MODE` | `mock` (quick suite) or `live` (extended/CI). |
| `GBSERVER_DEFAULT_BUILDRUNNER_TYPE` | `job` (k8s), `process`, or `thread`. Use `thread` for local test runs. |
| `GBTEST_SPS_IBMCLOUD_API_KEY` | Loads test secrets from IBM Cloud Secrets Manager (SPS). |
| `GBTEST_STANDALONE_ENVIRONMENT` | Under `GB_ENVIRONMENT=STANDALONE`, which environment's HF resource group pushes target. The **source** default is empty, i.e. the production `gbspace-public` a real standalone user must get; `test/conftest.py` defaults it to `STAGING` for any pytest run, so tests push to a group the CI token can write. Set it explicitly (including to empty) to override. |
| `GBTEST_ENABLE_MANUAL_TESTS` | Set to `1` to run tests marked `@manual_testing_only` (from `libgbtest.constants`) — manual-only tests that depend on external, possibly-unpushed resources (private repos, unpushed assets steps, cluster SSH, real secrets). Skipped otherwise, including in CI. See the test's docstring for its specific prerequisites. |
| `GBTEST_SPS_ENABLE_ENV_VAR_OVERRIDE` | When `true`, a locally-set env var supersedes the value `conftest.set_test_env` fetches from SPS (default `false`, so the SPS secret wins). Set it alongside a local write `HF_TOKEN` to push with your own token instead of the shared `hf-token` secret (see the hf:// push note below). |
| **IBM infrastructure** | For `ibm`-marked / live-cluster tests: |
| `GBSERVER_IMAGE_TAG` | The gbserver build-runner image tag to run against. K8s build tests (`@requires_k8s_image_tags`) are skipped unless it is set. |
| `GBSERVER_SIDECAR_MONITORING_IMAGE_TAG` | The monitoring sidecar image tag. K8s build tests (`@requires_k8s_image_tags`) are skipped unless it is set. |

For the IBM-infra tags, the Makefile prints ready-to-`source` lines (`export GBSERVER_IMAGE_TAG=…` /
`export GBSERVER_SIDECAR_MONITORING_IMAGE_TAG=…`) derived from the current git commit — use those so tests
run against the image you built.

> **`hf://` push tests need a write token.** Tests that push an `hf://` output (e.g. the gated
> `test/integration/standalone/buildrunner/skypilot_aws/test_shared_fs.py`) resolve `HF_TOKEN` through
> `conftest.set_test_env` — from the shared SPS `hf-token` secret unless overridden. That secret should be a
> **write**-capable token; otherwise run with `GBTEST_SPS_ENABLE_ENV_VAR_OVERRIDE=true` and a local write
> `HF_TOKEN`. Note that an ambient `HF_TOKEN` env var also takes precedence over the token from
> `hf auth login`, so a read-only `HF_TOKEN` in your shell will shadow a write token you logged in with.

## Running tests in VS Code

The repo ships a `.vscode/settings.json` that enables pytest discovery:

```json
{
  "python.testing.pytestEnabled": true,
  "python.testing.pytestArgs": ["test"]
}
```

so the Test Explorer lists and runs tests out of the box (against the activated `.venv`). Set the
environment variables above through the Python test configuration, or via an `env` block in a
`launch.json` config — the repo's `launch.json` includes a `gbserver build-runner` example that pins
`GB_ENVIRONMENT=STANDALONE`.

> **Caveat:** the Test Explorer's **Debug** button hangs on tests that make blocking `subprocess.wait()`
> calls. Debug via a "pytest as module" `launch.json` config (`python -m pytest <file>::<test>`) instead.
> See [troubleshooting](../help/troubleshooting.md#vscode-pytest-debugger-hangs-on-a-subprocess).

## Formatting and linting

```bash
make format        # isort + black
make staticcheck   # pylint + mypy on src/gbserver/
make lint          # full check-mode lint across src/gbserver, src/gbcli, src/gbcommon
```

`make xformat` / `make xcheck` limit formatting/typecheck to files changed against the `main` branch.

`make xcheck` runs pylint + mypy on just the changed python files anywhere in the repo, except `autotunex/` (it has
its own ruff config and CI). It is not a full static check: unchanged files are not linted, so their existing errors
don't fail or bury the report, and each file is checked the next time it changes. Files are grouped by how their imports
resolve, with the repo `src/` and `test/` always on the import path:

- `steps/` files are checked from each step's root (the directory holding `step-template.yaml`), with the step's
  `src/` also on the path. Module names like `conftest.py` repeat across steps, so they can't be checked in one run.
- `configurations/` and `test-data/` files are loose scripts (often `bash_scripts/*/run.py`), checked one directory
  at a time for the same reason.
- Everything else (`src/`, `test/`, `scripts/`, ...) is checked together from the repo root.

Imports of runtime-only dependencies (torch, transformers, ...) that aren't installed in the dev venv are not reported,
and errors in imported but unchanged files are left out. pylint's `redefined-outer-name` is disabled for files under a
`test/` directory (every pytest fixture argument triggers it).

## Test layout

```
test/
├── conftest.py            # session fixtures (secret loading, failure-state dumps)
├── libgbtest/             # shared harness (incl. buildrunner/{buildtest,gbtest,gbtest_runner}.py)
├── unit/                  # unit tests
├── integration/
│   ├── environment/       # environment backends (docker, SkyPilot SLURM)
│   ├── ibm/               # @pytest.mark.ibm — the BlueVela build tests (buildrunner/skypilot/)
│   ├── messaging/         # NATS / RabbitMQ messaging
│   └── standalone/        # standalone/open-source (incl. buildrunner/skypilot_aws: AWS, gated on credentials)
└── e2e/                   # end-to-end
```

### REST API tests: mixins

The API tests (artifacts, builds, lineage, spaces) are written once, as mixins:

- **`test/integration/standalone/api/`** holds the bodies, as mixin classes (`ArtifactAPITests`,
  `BuildAPITests`, …), and runs them on **apikey auth** through `AbstractStandaloneAPITest`
  (`libgbtest/api/utils.py`). They need no GitHub, IBM, or WandB access, in mock or live mode:
  storage is SQLite, the `public` space is `configurations/spaces/local`, and tests needing two users
  (admin vs. non-admin) get them by switching `GBSERVER_API_USER` per request. The lineage tests use the
  real WandB lineage store with its WandB service stubbed out.
- The same files run them on **GitHub-token auth** (`Test*GitHubAuth`, through
  `AbstractMockedGitHubAPITest`). The server runs `GBSERVER_AUTH_MODE=github`, with the GitHub auth
  provider's call to GitHub patched so that each identity is a fake token for its own GitHub user. They
  need no GitHub account, token or network either.
- `TestLineageAPIWandB` runs the lineage tests against a **real WandB lineage service**. It is
  `extended` and skips unless `GBSERVER_WANDB_API_KEY` and `GBSERVER_WANDB_BASE_URL` are set; a
  free wandb.ai account works (`GBSERVER_WANDB_BASE_URL=https://api.wandb.ai`). Also set
  `GBSERVER_WANDB_ENTITY` (your W&B username or team) and `GBSERVER_WANDB_PROJECT`, all before
  pytest starts.
- Subclassing the mixins with `AbstractAPITest` runs them on real GitHub tokens
  (`GBSERVER_GITHUB_TOKEN`, plus `GBTEST_ADMIN_GITHUB_TOKEN` / `GBTEST_NON_ADMIN_GITHUB_TOKEN` for the
  two-user tests).

Write new API tests in the standalone mixins so every subclass picks them up. Tests name their callers
through the identity hooks (`get_test_client(identity)`, `get_caller_username(identity)`,
`admin_identity()`, `non_admin_identity()`, `grant_super_admin(identity)`), never a token or apikey
user directly.

### SQL storage tests: local PostgreSQL

The SQL storage tests follow the same pattern. Their bodies are mixins (`SQL*Tests`) in
`test/unit/storage/postgres/`, next to the SQLite tests in `test/unit/storage/sqlite/`, and run
against a **local, TLS-enabled PostgreSQL**. Subclassing the mixins with
`HOSTED_POSTGRES_TEST_MARKS` (`test/libgbtest/local_postgres.py`) runs them against a hosted
PostgreSQL instead.

```bash
make postgres-setup      # start it (also run, best-effort, by `make extended-tests-setup`)
make extended-tests PYTEST_TEST_TARGETS=test/unit/storage/postgres
make postgres-teardown   # stop it and delete its data, certs and credentials
                         # (`make extended-tests-teardown` also stops SLURM)
```

`postgres-setup` (`scripts/postgres/setup-postgres.sh`) does the following:
- Starts `quay.io/sclorg/postgresql-16-c9s` on `127.0.0.1:55432`, with a random password. The server
  requires TLS 1.3 and a password for every TCP login and rejects plaintext. Its `pg_hba.conf` replaces
  the image's, which trusts `127.0.0.1` with no password. The tests connect with `sslmode=verify-full`
  against a CA the script generates.
- Creates the `gbtest` schema.
- Writes the `GBSERVER_SQL_*` settings and `GBTEST_LOCAL_POSTGRES=true` to
  `.cache/gbtest-postgres/postgres.env`, readable only by you.

The tests load that file themselves (`test/libgbtest/local_postgres.py`, imported first by
`test/conftest.py`) in `GB_ENVIRONMENT=STANDALONE` runs, which `make extended-tests` sets. That
covers plain `pytest` and VS Code too, as long as `GB_ENVIRONMENT=STANDALONE`. Without the file, or
outside STANDALONE, the standalone SQL tests skip (`requires_local_postgres`). They also skip when the
file is loaded but its server isn't reachable (a stopped container, or a reboot), so a stale file can't
turn into connection failures. If setup fails, it leaves no env file. While it's loaded, its
`GBSERVER_SQL_*` values take precedence over the SPS secrets and over any you set yourself. That points
everything using SQL storage in the run, subprocesses included, at the local server. To keep your own
`GBSERVER_SQL_*` in a STANDALONE run while the file exists, set `GBTEST_LOCAL_POSTGRES=false`. If the
file, which holds the password, is readable by group or others, loading it warns.

Tests marked for a hosted database skip in every STANDALONE run
(`requires_hosted_postgres`), whether or not the local server is set up: the STANDALONE schema
(`standalone`) doesn't exist in the hosted database, and with the env file loaded `GBSERVER_SQL_*` point
at localhost. Run them with `GB_ENVIRONMENT=STAGING` or `DEV`. They also skip when storage is mocked
(`GBTEST_MODE=mock`, unless `GBTEST_LIVE_STORAGE=true`), where they would otherwise run on SQLite; SQLite
has its own tests in `test/unit/storage/sqlite/`. Both kinds get the SQL storage factory from
`PostgresStorageTestMixin` (`test/libgbtest/storage/postgres_storage.py`).

### Event subscription tests: local RabbitMQ

`test/integration/messaging/test_subscribe_api_rabbitmq.py` runs the build event subscription API
in-process against a local RabbitMQ: it subscribes, connects with the scoped credentials the server
provisions, and receives an event. It is `extended` and `docker_required`, needs `aio_pika` (the
`thirdparty` extra), and skips, saying why, without the broker or the package. `make
extended-tests-setup` starts the broker (best effort) and `make extended-tests` runs it. To run it
alone, call pytest directly (`make extended-tests` also refuses a dirty tree's image tag):

```bash
make start-rabbitmq      # localhost:5672 (AMQP) and :15672 (management), guest/guest
GB_ENVIRONMENT=STANDALONE GBTEST_MODE=live .venv/bin/pytest -m extended test/integration/messaging/test_subscribe_api_rabbitmq.py
make stop-rabbitmq
```

### Tests on templated environments

Some build tests run on a real cluster through a **templated environment**: one each developer
renders from their own parameter file, because the repo ships only its template (see
[Environment templates](../../configurations/templates/environments/README.md)). Today these
are the BlueVela tests:

- the integration tests under `test/integration/ibm/buildrunner/skypilot/{slurm_bluevela,lsf_bluevela}/`
- the native-LSF integration test `test/integration/ibm/buildrunner/lsf/test_1step.py`, on the
  `lsf` template (`space://home/environments/lsf`)
- the step tests under `steps/**/test/slurm-bluevela*/`, `steps/**/test/lsf/` and nemo-rl's
  `test/slurm-sft/`, plus their published copies under `test/steps/`

To run them, render the environments once (and again after editing a parameter file or pulling a
template change), define the secrets the parameter files name, and then run the tests as usual:

```bash
make templated-envs ENV_PARAMS_DIR=<dir>     # <dir>/skypilot-slurm.yaml, skypilot-lsf.yaml, lsf.yaml

# a step's own build test, from its local source
make -C steps/aux/byoc/skypilot test TESTS=test/slurm-bluevela

# its published copy, or an integration test, by path: no make test target selects `ibm`
# tests. Like the step's own test, they need GBTEST_SPS_IBMCLOUD_API_KEY (live `ibm` tests
# check the secrets it loads)
GB_ENVIRONMENT=STANDALONE GBTEST_MODE=live .venv/bin/pytest -m ibm test/steps/aux/byoc/skypilot/slurm-bluevela/
GB_ENVIRONMENT=STANDALONE GBTEST_MODE=live .venv/bin/pytest -m ibm test/integration/ibm/buildrunner/skypilot/slurm_bluevela/test_1step.py
```

Without a rendered environment they **skip**, not fail, with a message naming the missing file
and the `make templated-envs` command (`requires_templated_env` in
`test/libgbtest/templated_envs.py`). The check runs at test setup, against the `GB_HOME_DIR` the
build will use, so a test that points `GB_HOME_DIR` elsewhere is checked against that home. They
also skip on the SPS CI/CD hosts (`RUNNING_IN_CICD=true`), which have no cluster credentials.

Run BlueVela tests from one clone at a time: two runs at once share the per-user
`~/.sky/config.yaml` (ibm-granite/granite.build#878).

## Build-level tests: `gbtest`

For asserting on a *build* (expected status, per-target step/artifact counts, cancellation behaviour),
write a `buildtest.yaml` and run it through the harness:

```bash
gbtest path/to/buildtest.yaml
```

`gbtest` wraps pytest against the YAML-driven build-test runner — no need to author a test class. See the
[`gbtest` CLI reference](../cli/gbtest-cli-reference.md) for the `buildtest.yaml` schema and options.

## See also

- [CONTRIBUTING.md](../../CONTRIBUTING.md) — contributor quickstart
- [`gbtest` CLI reference](../cli/gbtest-cli-reference.md) — the build-test harness
- [SkyPilot SLURM setup](../environments/setup/skypilot-slurm-setup.md) — local SLURM for extended tests
