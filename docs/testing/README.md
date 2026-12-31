# Testing

> **Audience:** contributors running gbserver's test suites, and build authors validating a build with
> `gbtest`. Basic commands also live in [CONTRIBUTING.md](../../CONTRIBUTING.md).

Tests are driven through the **Makefile** (which wraps `pytest`) and, for build-level assertions, the
**`gbtest`** CLI. Markers and a mock/live mode select which tests run and whether they hit real services.

## Set up a virtual environment

| Target | Use |
|--------|-----|
| `make venv` | Standalone venv (`[standalone,thirdparty,dev]`). Used by the quick and extended suites. |

Then `source .venv/bin/activate`. Live tests take their secrets from the environment or a
git-ignored `.env.test` file (see [Live test secrets](#live-test-secrets)).

## Run the suites (Makefile)

| Command | What it runs |
|---------|--------------|
| `make quick-tests-setup quick-tests` | Fast suite — `GBTEST_MODE=mock`, `-m "not templated_cluster and not extended"`, no infrastructure, no coverage unless `PYTEST_COV` is given. |
| `make extended-tests-setup extended-tests` | Full suite — `GBTEST_MODE=live`, `-m "not templated_cluster"` (includes `extended`); setup also brings up [SLURM](../environments/setup/skypilot-slurm-setup.md) and kind, plus (best effort) PostgreSQL, NATS and RabbitMQ. |
| `make test-standalone` | Open-source CI suite — `test/unit` and `test/recipes`, without the templated-cluster tests. |
| `make test-pr` / `make test-merge` | Live suites over `test/unit`, `test/recipes` and `test/e2e` (merge adds the `extended` tests), with coverage + parallelism. They run in any venv. |
| `make py-test ARGS="…"` | Quick local `pytest -s` with the default markers; pass extra pytest args via `ARGS`. |

The `.test`-based suites (`quick-tests`, `extended-tests`, `test-pr`, `test-merge`) call `pytest` with
coverage and `pytest-xdist` (`-n logical --dist=loadgroup`); `test-standalone` and `py-test` run plain
`pytest -s`, with neither. In the `.test`-based suites, on Python 3.12+, coverage is measured through
`sys.monitoring` (`COVERAGE_CORE=sysmon`), which is much cheaper than the default tracer; set
`COVERAGE_CORE` yourself to override.

`quick-tests` is the exception among them: it skips coverage (and the coverage gate) to stay fast, unless you pass
`PYTEST_COV` yourself, e.g. `make quick-tests PYTEST_COV="--cov --cov-report=xml"`. The PR workflow
(`ci.yml`) runs plain `make quick-tests`; coverage and the `--fail-under=$(MIN_COVERAGE)` gate are enforced
by the nightly `make extended-tests` run (`nightly-tests.yml`), so a coverage drop shows up there rather
than on the PR.

### Overriding test macros

Pass any of these as `make VAR=value` to control a test run (they're `?=` defaults in the Makefile):

| Macro | Default | Effect |
|-------|---------|--------|
| `PYTEST_TEST_TARGETS` | `test` | The path(s) pytest runs (used by `.test`-based suites like `quick-tests`/`extended-tests`). |
| `PYTEST_MARKERS` | per-suite | The `-m` marker expression (e.g. `"not templated_cluster and not extended"`). |
| `GBTEST_MODE` | per-suite | `mock` or `live`. |
| `PYTEST_NUM_TEST_PROC` | `logical` | xdist worker count (`-n`): one worker per vCPU (`auto` counts physical cores only); use `0` or `1` to disable parallelism when debugging. |
| `PYTEST_DIST_MODE` | `loadgroup` | xdist distribution (`--dist`). |
| `PYTEST_COV` | `--cov --cov-report=xml` (`quick-tests`: empty) | Coverage flags; override empty (`PYTEST_COV=`) to skip coverage and the coverage gate, or set it to turn coverage on for `quick-tests`. |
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
make extended-tests PYTEST_TEST_TARGETS=test/integration/buildrunner/skypilot_slurm
```

For a quick **single file or test**, `make py-test` with `ARGS` (passed straight to `pytest`) is simplest:

```bash
# a whole standalone build-integration file
make py-test ARGS="test/integration/buildrunner/bash/test_buildrunner_1step_local.py"
# narrow to one test with -k
make py-test ARGS="test/integration/buildrunner/bash -k retry"
```

`py-test` uses the default markers and `GBTEST_MODE=live`; add `GBTEST_MODE=mock` for mocked services.

## Run pytest directly

```bash
# a whole directory
pytest -s test/unit/space
# a single file, class, or method (fastest feedback)
pytest -s test/unit/space/test_space_config.py::TestSpaceConfig::test_load
# select by marker
pytest -s -m "not templated_cluster and not extended" test/unit
```

`--dist=loadgroup` keeps tests tagged `@pytest.mark.xdist_group(name=…)` on the same worker (so a group
that shares state doesn't split across processes).

## Markers

Tests are tagged with markers (declared in `pyproject.toml`); suites select tests with `-m` expressions.
The two you'll reach for most:

- **`templated_cluster`**: runs on a cluster you configure with `make templated-envs`, which the
  repo cannot start for you. These are the integration tests under
  `test/integration/buildrunner/{lsf,skypilot_slurm_templated}/`, the templated `skypilot_aws/`
  ones, and the step build tests on those environments. The default suites exclude them with `-m "not templated_cluster"`. Running them
  needs the [live-cluster env vars](#test-modes-and-environment-variables) below.
- **`optional_module(<module>, ...)`** — needs an optional package (e.g.
  `kubernetes_asyncio`, from the `thirdparty` extra). Without the named module the test is
  skipped with that reason, so a venv without it needs no `-m` filter; `-m "not optional_module"`
  lists what it can run. `requires_k8s` in `test/libgbtest/constants.py` is `optional_module("kubernetes_asyncio")`.
- **`extended`** — slow / real-infrastructure tests (defined as `extended_testing_only = pytest.mark.extended`
  in [`test/libgbtest/constants.py`](../../test/libgbtest/constants.py)). The fast suites run `-m "not extended"`;
  `make extended-tests` (or `pytest -m extended`) includes them. There is **no enable-flag environment
  variable** — extended tests are gated purely by this marker.
- **`recipe`** — the tests of the recipes under `recipes/`. `test/recipes/conftest.py` applies it to
  every test under `test/recipes/`, so no test file carries it by hand. Every suite still runs them;
  `pytest -m recipe` runs just these, and `-m "not recipe"` leaves them out.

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
| `GBSERVER_MODE` | `standalone` (default) or `shared`. Suites run standalone unless set; a `shared` run needs that deployment's [settings](../configuration/deployment.md). |
| `GBTEST_MODE` | `mock` (quick suite) or `live` (extended/CI). |
| `GBSERVER_DEFAULT_BUILDRUNNER_TYPE` | `job` (k8s), `process`, or `thread`. Use `thread` for local test runs. |
| `GBTEST_SKIP_HF_TOKEN_CHECK` | `true` skips the `make` targets' check for `HF_TOKEN` in the shell, for a run whose plugin supplies it (see [Live test secrets](#live-test-secrets)). |
| `GBTEST_ENV_FILE` | The env file to load the live test secrets from, instead of `<repo>/.env.test` (see [Live test secrets](#live-test-secrets)). |
| `GBTEST_STANDALONE_ENVIRONMENT` | On a standalone server, which environment's HF resource group pushes target. The **source** default is empty, i.e. the production `gbspace-public` a real standalone user must get; `test/conftest.py` defaults it to `STAGING` for any pytest run, so tests push to a group the CI token can write. Set it explicitly (including to empty) to override. |
| `GBTEST_ENABLE_MANUAL_TESTS` | Set to `1` to run tests marked `@manual_testing_only` (from `libgbtest.constants`) — manual-only tests that depend on external, possibly-unpushed resources (private repos, unpushed assets steps, cluster SSH, real secrets). Skipped otherwise, including in CI. See the test's docstring for its specific prerequisites. |
| **Live clusters** | For `templated_cluster`-marked / live-cluster tests: |
| `GBSERVER_IMAGE_TAG` | The gbserver build-runner image tag to run against. K8s build tests (`@requires_k8s_image_tags`) are skipped unless it is set. |
| `GBSERVER_SIDECAR_MONITORING_IMAGE_TAG` | The monitoring sidecar image tag. K8s build tests (`@requires_k8s_image_tags`) are skipped unless it is set. |
| `GBSERVER_IMAGE_REPOSITORY` | The registry path of the gbserver image you pushed, without tag (e.g. `quay.io/my-org/gbserver`); the sidecar is taken from `gb-sidecar-monitoring` beside it ([Images](../configuration/deployment.md#images)). No registry is built in, so the `make` test targets don't set it. K8s build tests (`@requires_k8s_image_tags`) are skipped unless it is set. |

For these image tags, the Makefile prints ready-to-`source` lines (`export GBSERVER_IMAGE_TAG=…` /
`export GBSERVER_SIDECAR_MONITORING_IMAGE_TAG=…`) derived from the current git commit — use those so tests
run against the image you built.

> **`hf://` push tests need a write token.** Tests that push an `hf://` output (e.g. the gated
> `test/integration/buildrunner/skypilot_aws/test_shared_fs.py`) use the `HF_TOKEN` of the
> [live test secrets](#live-test-secrets), which must then be **write**-capable. Note that an ambient
> `HF_TOKEN` env var also takes precedence over the token from `hf auth login`, so a read-only `HF_TOKEN`
> in your shell will shadow a write token you logged in with.

## Live test secrets

In live mode (`GBTEST_MODE=live`, or `GBTEST_LIVE_SECRETS=true` in mock mode), `test/conftest.py`
fills the test environment at session start, through `libgbtest.live_env.load_test_env`. It
loads the values in this order:

1. **The environment** pytest runs in.
2. **`.env.test`** at the repo root, or the file `GBTEST_ENV_FILE` names. It's git-ignored and in
   [dotenv format](https://github.com/theskumar/python-dotenv#file-format), and it only fills
   variables the environment doesn't set (a blank value counts as unset; in mock mode with
   `GBTEST_LIVE_SECRETS=true` it also replaces the mock placeholders):

   ```bash
   HF_TOKEN=hf_...
   GITHUB_TOKEN=ghp_...
   ```

   Values are taken as written: `${VAR}` isn't expanded. Quote a value that contains ` #`
   (`TOKEN='abc #def'`); unquoted, the rest of the line is a comment. Both `.gitignore` and
   `.dockerignore` list the file, so it stays out of commits and image build contexts.

3. **Plugins** that implement the `pytest_gbtest_load_test_env` hook (below), which fetch values from a
   site's own secret store. They run last, and each decides whether its values replace ones
   already set (from the environment or `.env.test`).

Only pytest reads `.env.test` and plugins. A `make` target that checks a variable before pytest
starts sees only the shell: `make extended-tests` (live, standalone) needs
`HF_TOKEN` exported, not just in `.env.test`. A wrapper whose plugin supplies `HF_TOKEN` can pass
`GBTEST_SKIP_HF_TOKEN_CHECK=true` to skip that check; the tests that need the token and don't get
it are then skipped.

`libgbtest.live_env.TEST_REQUIRED_ENV_VARS` lists the variables the live tests read. None is
mandatory: a test declares the ones it needs, and is skipped, naming the missing ones, when any
is unset:

```python
from libgbtest.live_env import requires_env

@requires_env("HF_TOKEN")
class TestPushesToTheHub(AbstractYamlBuildRunnerTest): ...
```

`@pytest.mark.requires_env(...)` works the same way.

### Loading secrets from a secret store (plugin)

A site that keeps its test secrets in a secret manager loads them with a pytest plugin that
implements `pytest_gbtest_load_test_env` (specified in
[`test/libgbtest/hookspecs.py`](../../test/libgbtest/hookspecs.py)), so it needn't patch
`test/conftest.py`:

```python
# my_site_gbtest.py
import os

import pytest


@pytest.hookimpl(optionalhook=True)
def pytest_gbtest_load_test_env(config, required, placeholders):
    for name in required:
        if not os.environ.get(name, "").strip() or name in placeholders:
            value = fetch_from_my_secret_store(name)  # your site's lookup
            if value is not None:
                os.environ[name] = value
    os.environ.setdefault("GBSERVER_RAISE_BUILD_EXCEPTIONS", "True")  # site defaults, if any
```

Load it as any pytest plugin: from a `pytest11` entry point of a package installed in the venv
(found automatically), with `-p my_site_gbtest`, or from a `conftest.py` in the rootdir or in a
directory you pass to pytest. A conftest pytest only finds while collecting, in a subdirectory,
comes too late: the hook runs at session start, once per pytest
process, after the environment and `.env.test` are in `os.environ`. The implementation decides
whether a value already set wins. `placeholders` names the variables still set to a mock
placeholder (under `GBTEST_LIVE_SECRETS=true`), which it should replace either way; an
implementation may leave `placeholders` or `required` out of its signature. Afterwards `test/conftest.py` reloads the modules that read the
environment at import time and records the GB\* baseline each test is restored to. While a local
test PostgreSQL is in use, its `GBSERVER_SQL_*` settings win over a plugin's.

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
`launch.json` config.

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
├── recipes/               # tests of the recipes under recipes/, one dir per recipe family
│                          #   (distill/, evals/, granite-switch/, post-training/); auto-marked
│                          #   `recipe`; home-isolated like unit/ (libgbtest/home_isolation.py)
├── integration/
│   ├── api/               # REST API tests (mixins; see below)
│   ├── buildrunner/       # build tests per environment (skypilot_aws: AWS, on the skypilot-aws template
│   │                      #   except the ephemeral-EFS tests; {lsf,skypilot_slurm_templated}:
│   │                      #   @pytest.mark.templated_cluster, templated envs)
│   ├── buildwatcher/      # build watcher
│   ├── environment/       # environment backends (docker, SkyPilot SLURM)
│   ├── lineage/           # OpenLineage service
│   ├── messaging/         # NATS / RabbitMQ messaging
│   ├── node_health/       # node-health / node-failure handling
│   └── utils/             # user-spaces listing (gbserver.spaces)
└── e2e/                   # end-to-end
```

### REST API tests: mixins

The API tests (artifacts, builds, lineage, spaces) are written once, as mixins:

- **`test/integration/api/`** holds the bodies, as mixin classes (`ArtifactAPITests`,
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
`test/conftest.py`) in standalone runs, the default (as in `make extended-tests`). That
covers plain `pytest` and VS Code too. Without the file, or
outside STANDALONE, the standalone SQL tests skip (`requires_local_postgres`). They also skip when the
file is loaded but its server isn't reachable (a stopped container, or a reboot), so a stale file can't
turn into connection failures. If setup fails, it leaves no env file. While it's loaded, its
`GBSERVER_SQL_*` values take precedence over any set by a `pytest_gbtest_load_test_env` plugin or by you. That points
everything using SQL storage in the run, subprocesses included, at the local server. To keep your own
`GBSERVER_SQL_*` in a STANDALONE run while the file exists, set `GBTEST_LOCAL_POSTGRES=false`. If the
file, which holds the password, is readable by group or others, loading it warns.

Tests marked for a hosted database skip in every STANDALONE run
(`requires_hosted_postgres`), whether or not the local server is set up: the STANDALONE schema
(`standalone`) doesn't exist in the hosted database, and with the env file loaded `GBSERVER_SQL_*` point
at localhost. Run them against a shared server (`GBSERVER_MODE=shared` with its settings). They also skip when storage is mocked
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
GBTEST_MODE=live .venv/bin/pytest -m extended test/integration/messaging/test_subscribe_api_rabbitmq.py
make stop-rabbitmq
```

### Tests on templated environments

Some build tests run on a real cluster through a **templated environment**: one each developer
renders from their own parameter file, because the repo ships only its template (see
[Environment templates](../../configurations/templates/environments/README.md)). Today these
are the real-cluster tests:

- the integration tests under `test/integration/buildrunner/skypilot_slurm_templated/`
- the native-LSF integration test `test/integration/buildrunner/lsf/test_1step.py`, on the
  `lsf` template (`space://home/environments/lsf`)
- the step tests under `steps/**/test/slurm-templated*/`, `steps/**/test/lsf/` and nemo-rl's
  `test/slurm-sft/`, plus their published copies under `test/steps/`
- on the `skypilot-aws` template (`space://home/environments/skypilot-aws`): the AWS step tests
  under `steps/**/test/aws*/` and their published copies, and the `skypilot_aws/` integration
  tests except the ephemeral-EFS ones. Each needs one form of the template (plain EC2, BYO EFS,
  or BYO EFS through an access point) and skips on the others; see
  [Environment templates](../../configurations/templates/environments/README.md#running-the-build-tests-on-them)

`skypilot_slurm/` and `skypilot_slurm_templated/` sit side by side under
`test/integration/buildrunner/` but target different clusters: `skypilot_slurm/` runs
against the local slurm-docker cluster (`make integration-test`, no site credentials), while
`skypilot_slurm_templated/` runs against a real site through the rendered `skypilot-slurm`
template and skips until that template is rendered.

To run them, render the environments once (and again after editing a parameter file or pulling a
template change), define the secrets the parameter files name, and then run the tests as usual:

```bash
make templated-envs ENV_PARAMS_DIR=<dir>     # <dir>/skypilot-slurm.yaml, lsf.yaml, skypilot-aws.yaml

# a step's own build test, from its local source
make -C steps/aux/byoc/skypilot test TESTS=test/slurm-templated

# its published copy, or an integration test, by path: no make test target selects `templated_cluster`
# tests. Those that push or pull hf:// need HF_TOKEN (see "Live test secrets")
GBTEST_MODE=live .venv/bin/pytest -m templated_cluster test/steps/aux/byoc/skypilot/slurm-templated/
GBTEST_MODE=live .venv/bin/pytest -m templated_cluster test/integration/buildrunner/skypilot_slurm_templated/test_1step.py
# (AWS: needs AWS credentials, provisions EC2)
GBTEST_MODE=live .venv/bin/pytest -m templated_cluster test/steps/data/dpk/skypilot/aws-tok/
```

Without a rendered environment they **skip**, not fail, with a message naming the missing file
and the `make templated-envs` command (`requires_templated_env` in
`test/libgbtest/templated_envs.py`). The check runs at test setup, against the `GB_HOME_DIR` the
build will use, so a test that points `GB_HOME_DIR` elsewhere is checked against that home. They
also skip on the CI/CD hosts (`RUNNING_IN_CICD=true`), which have no cluster credentials.

Run these tests from one clone at a time: two runs at once share the per-user
`~/.sky/config.yaml` (ibm-granite/granite.build#878).

## Build-test fixture placeholders

Like the `__GBTEST_HF_PUSH_ORG__` / `__GBTEST_HF_PUSH_RUN__` placeholders in
`test/libgbtest/hfpush.py` (replaced at run time with the push org and a per-run
suffix) and `__GBTEST_S3_RUN__` in `test/libgbtest/s3.py`, a fixture may mount a
local test-data file via SkyPilot `file_mounts` with
`__GBTEST_REPO_ROOT__/path/to/file` (see `test/libgbtest/fixture_render.py` for
`repo_root()` and `GBTEST_REPO_ROOT`). The harness renders the `build.yaml`
automatically before the build runs — in
`test/libgbtest/buildrunner/buildtest.py` (`_run_build_test`), which every build
test that goes through the harness's build-test runner passes — so fixtures do
not need their own rendering and the same replacement covers pytest classes,
published copies, step-local tests, and the `gbtest` CLI. A test that calls
`_run_build_test_build` directly instead (for example
`test/integration/buildrunner/bash/test_buildrunner_restart.py`)
bypasses the rendering, so a fixture with `__GBTEST_REPO_ROOT__` run that way
keeps the literal placeholder. The only file currently mounted this way is the
distill and hf-export SLURM-templated fixtures' `granite_4_role_generation.jinja`
template.

The SLURM-templated `dpk-tok-image` fixture names its container image with
`__GBTEST_DPK_TOKENIZATION_IMAGE__`. Like the hf-push and S3 placeholders, and unlike
`__GBTEST_REPO_ROOT__`, the harness doesn't fill it: its pytest class does
(`test/integration/buildrunner/skypilot_slurm_templated/test_dpk_tok_image.py`,
from `GBTEST_DPK_TOKENIZATION_IMAGE`; its docstring has the build commands). granite.build
publishes no image for it: build the `Dockerfile` beside the fixture for the nodes'
architecture (`--platform linux/amd64` on Apple Silicon), push it to a registry the cluster
can pull from, and set the variable. The test skips when it is unset.

A test class can fill its own placeholder the same way with
`test/libgbtest/buildrunner/fixture_placeholder.py`: `build_yaml_override` runs the build from
a rendered copy of `build.yaml`, and `replace_placeholder_in_expected_configs` fills the
expected step configs. Before a build is created, the harness refuses a `build.yaml` whose keys
or values still hold a `__GBTEST_<NAME>__` placeholder (`check_no_unfilled_placeholders` in
`test/libgbtest/fixture_render.py`; comments aren't checked). So the `gbtest` CLI, which
doesn't run the test classes, stops before launch on a fixture with a class-filled placeholder,
rather than failing on the cluster. Handing it a filled copy with `--build-yaml` gets past the
check, but the expected configs in `buildtest.yaml` still hold the placeholder, so the run fails
when they are compared. A test that calls `_run_build_test_build` directly skips this check, as
it skips the `__GBTEST_REPO_ROOT__` rendering.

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
