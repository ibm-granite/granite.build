# SPDX-License-Identifier: Apache-2.0

import importlib
import os
import re
from typing import Optional

import pytest
from pydantic import BaseModel

try:
    from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
    from ibm_secrets_manager_sdk.secrets_manager_v2 import SecretsManagerV2

    _HAS_IBM_SDK = True
except ImportError:
    _HAS_IBM_SDK = False


def _can_import(*modules: str) -> bool:
    """Return True if all named modules are importable."""
    for mod in modules:
        if importlib.util.find_spec(mod) is None:
            return False
    return True


# Conditionally ignore test files whose dependencies are not installed.
# When the full venv (.[all,dev]) is active these are all importable and
# every test is collected. With a minimal / standalone venv the files are
# silently skipped instead of raising ImportError during collection.
collect_ignore: list[str] = []

if not _can_import("psutil"):
    collect_ignore += [
        "integration/ibm/buildrunner/k8s/test_buildrunner_1step_cpu.py",
        "integration/ibm/buildrunner/k8s/test_buildrunner_1step_gpu.py",
        "integration/ibm/buildrunner/k8s/test_buildrunner_retry.py",
        "integration/ibm/buildrunner/k8s/test_buildrunnerjob.py",
        "integration/ibm/buildrunner/k8s/test_builds.py",
        "integration/ibm/buildwatcher/test_buildwatcher.py",
        "e2e/sidecar/test_multi_sidecar_cmdmon_delayed_pytest.py",
        "e2e/sidecar/test_multi_sidecar_cmdmon_pytest.py",
        "e2e/sidecar/test_multi_sidecar_pytest.py",
        "e2e/sidecar/test_sidecar_cmdmon_delayed_pytest.py",
        "e2e/sidecar/test_sidecar_cmdmon_pytest.py",
        "e2e/sidecar/test_sidecar_pytest.py",
        "e2e/sidecar/test_sidecar_tuning_pytest.py",
    ]

if not _can_import("kubernetes_asyncio"):
    collect_ignore.append("unit/resilience/test_k8s_retry.py")
    collect_ignore.append("unit/monitoring/test_appwrapper_monitor.py")
    collect_ignore.append("unit/environment/test_cleanup_retry.py")
    collect_ignore.append("integration/environment/test_k8s_raycluster_cleanup.py")

if not _can_import("asyncssh"):
    collect_ignore.append("integration/ibm/utils/test_ssh_tunnel.py")


# Before importing gbserver (below): loads the local test PostgreSQL's
# GBSERVER_SQL_* settings in STANDALONE runs, which gbserver reads at import.
import libgbtest.local_postgres  # noqa: E402  # isort: skip


import libgbtest
import libgbtest.constants
from libgbtest import abort_cleanup, xdist_groups
from libgbtest.constants import BUILD_ID_PATTERN

import gbserver.types.constants
from gbcommon.types.testing import ENV_VAR_GBTEST_STANDALONE_ENVIRONMENT
from gbserver.storage.artifact_registration import ArtifactRegistration
from gbserver.storage.stored_build import StoredBuild
from gbserver.storage.stored_step_run import StoredStepRun
from gbserver.storage.stored_target_run import StoredTargetRun
from gbserver.utils.logger import get_logger

logger = get_logger(__name__)

# Authoritative clean snapshot of all GB* environment variables, captured once
# per xdist worker process at the end of pytest_sessionstart (after set_test_env
# has loaded secrets/defaults). Standalone tests start a real server in a daemon
# thread that mutates os.environ (GB_ENVIRONMENT=STANDALONE, GBSERVER_AUTH_MODE=
# apikey via setdefault) and never reverts it; the daemon can also write env
# AFTER a test's teardown. Restoring to a per-test snapshot would therefore
# "restore" to already-polluted state, so _restore_gb_env_vars restores to this
# fixed baseline instead. See https://github.com/ibm-granite/granite.build/issues/142
_GB_ENV_BASELINE: dict[str, str] = {}

SECRET_TYPE = "arbitrary"
SPS_SECRET_GROUP_NAME = "SPS-Secret-Group"

ENV_VAR_SPS_IBMCLOUD_API_KEY = "GBTEST_SPS_IBMCLOUD_API_KEY"

# By default, have the don't allow local env vars to override SPS secret values.
ENV_VAR_SPS_ENABLE_ENV_VAR_OVERRIDE = "GBTEST_SPS_ENABLE_ENV_VAR_OVERRIDE"
ENABLE_ENV_VAR_OVERRIDE_DEFAULT = "False"

SECRET_MANAGER_ENDPOINT = "https://c78b6ab2-edd0-407e-afac-5892d6017045.us-south.secrets-manager.appdomain.cloud"

TEST_REQUIRED_ENV_VARS = [
    # GB Server Configuration
    "GB_ENVIRONMENT",
    "GBSERVER_RAISE_BUILD_EXCEPTIONS",  # Have build tests fail on buildrunner exceptions
    # GB Test Configuration
    "GBTEST_HAS_COMPUTE_CLUSTER_ACCESS",
    "GBTEST_HAS_GB_CLUSTER_ACCESS",
    # GB Server Secrets
    "GBSERVER_GITHUB_TOKEN",
    "GBSERVER_SQL_PASSWD",
    "GBSERVER_SQL_SSLROOT_CERT_BASE64",
    "GITHUB_TOKEN",
    "IBM_CLOUD_API_KEY",
    "HF_TOKEN",
    # GB Test Secrets
    "GBTEST_GB_CLUSTER_API_KEY",
    "GBTEST_ADMIN_GITHUB_TOKEN",
    "GBTEST_NON_ADMIN_GITHUB_TOKEN",
    "GBSERVER_WANDB_ENTITY",
    "GBSERVER_WANDB_API_KEY",
]

DEFAULT_NON_SECRET_ENV_VAR_VALUES = {}
DEFAULT_NON_SECRET_ENV_VAR_VALUES["GB_ENVIRONMENT"] = "DEV"
DEFAULT_NON_SECRET_ENV_VAR_VALUES["GBTEST_HAS_COMPUTE_CLUSTER_ACCESS"] = "True"
DEFAULT_NON_SECRET_ENV_VAR_VALUES["GBTEST_HAS_GB_CLUSTER_ACCESS"] = "True"
DEFAULT_NON_SECRET_ENV_VAR_VALUES["GBSERVER_RAISE_BUILD_EXCEPTIONS"] = "True"

# SPS id of the secret
TEST_ENV_VAR_SPS_NAMES = {}
# GHE token for Granite.Dot.Build.Test
TEST_ENV_VAR_SPS_NAMES["GBSERVER_GITHUB_TOKEN"] = "github-token"
TEST_ENV_VAR_SPS_NAMES["GITHUB_TOKEN"] = "github-token"
TEST_ENV_VAR_SPS_NAMES["GBTEST_NON_ADMIN_GITHUB_TOKEN"] = "github-token"
# GHE token for Granite.Dot.Build.Test.Admin
TEST_ENV_VAR_SPS_NAMES["GBTEST_ADMIN_GITHUB_TOKEN"] = "github-admin-token"
TEST_ENV_VAR_SPS_NAMES["GBSERVER_SQL_PASSWD"] = "gbserver-sql-passwd"
TEST_ENV_VAR_SPS_NAMES["GBSERVER_SQL_SSLROOT_CERT_BASE64"] = (
    "gbserver-sql-sslroot-cert-base64"
)
# RIS3
TEST_ENV_VAR_SPS_NAMES["IBM_CLOUD_API_KEY"] = "ris3-api-key"

# Get the cluster API key secret name from environment variable
gb_api_key_secret_name = os.getenv("GBTEST_GB_API_KEY_SECRET_NAME", "vpc-api-key")
TEST_ENV_VAR_SPS_NAMES["GBTEST_GB_CLUSTER_API_KEY"] = gb_api_key_secret_name
TEST_ENV_VAR_SPS_NAMES["HF_TOKEN"] = "hf-token"
TEST_ENV_VAR_SPS_NAMES["GBSERVER_WANDB_ENTITY"] = "gbserver-wandb-entry"
TEST_ENV_VAR_SPS_NAMES["GBSERVER_WANDB_API_KEY"] = "gbserver-wandb-api-key"


def _local_postgres_owns(env_var: str) -> bool:
    """Whether a local test PostgreSQL's settings must win over SPS for ``env_var``.

    While the local server's env is in effect (see libgbtest.local_postgres), the
    SPS SQL secrets (the hosted database's password/cert) must not replace its
    GBSERVER_SQL_* values.

    Args:
        env_var: Name of the environment variable being resolved.

    Returns:
        True if ``env_var`` is a GBSERVER_SQL_* setting and the local server is in use.
    """
    return (
        env_var.startswith("GBSERVER_SQL_")
        and libgbtest.local_postgres.GBTEST_LOCAL_POSTGRES
    )


# Set each required environment variable, either from value or secret manager
def set_test_env(sps_api_key: str, enable_env_var_override: bool):
    """Set up the test env vars using one of 1) local env vars, 2) default values or 3) sps secrets.
    if enable_env_var_override is True, then let local env vars supersede secret values.
    Local GBSERVER_SQL_* values always supersede them while a local test PostgreSQL
    is in use (see _local_postgres_owns).

    Args:
        sps_api_key (str): _description_
        enable_env_var_override (bool):  if True, then let local env vars supersede secret values.
    """
    if not _HAS_IBM_SDK:
        logger.info(
            "IBM SDK not installed — skipping SPS secret loading. Install ibm_cloud_sdk_core for full test env setup."
        )
        return
    authenticator = IAMAuthenticator(sps_api_key)
    secrets_manager_service = SecretsManagerV2(authenticator=authenticator)
    secrets_manager_service.set_service_url(SECRET_MANAGER_ENDPOINT)
    # breakpoint() # Debugging.
    for env_var in TEST_REQUIRED_ENV_VARS:
        env_var_value = os.getenv(env_var, None)
        if env_var in TEST_ENV_VAR_SPS_NAMES:
            # Handle secrets
            if env_var_value is not None and (
                enable_env_var_override or _local_postgres_owns(env_var)
            ):
                value = env_var_value
                value_source = "Local Environment"
            else:
                secret_name = TEST_ENV_VAR_SPS_NAMES[env_var]
                response = secrets_manager_service.get_secret_by_name_type(
                    secret_type=SECRET_TYPE,
                    name=secret_name,
                    secret_group_name=SPS_SECRET_GROUP_NAME,
                )
                secret_payload = response.get_result()
                value = secret_payload["payload"]
                value_source = "Secret Manager"
        elif env_var in DEFAULT_NON_SECRET_ENV_VAR_VALUES:
            # Handle non-secrets with default values.
            if env_var_value is None:
                value = DEFAULT_NON_SECRET_ENV_VAR_VALUES[env_var]
                value_source = "Default Value"
            else:
                value = env_var_value
                value_source = "Local Environment"

        if value is None:
            logger.warning(f"Potential missing Environment Variable: {env_var}")
        elif env_var in TEST_ENV_VAR_SPS_NAMES:
            logger.info(
                f"Setting Environment Variable from {value_source}: {env_var}=<secret>"
            )
            # logger.info(f"Setting Environment Variable from {value_source}: {env_var}={value}")
            os.environ[env_var] = value
        else:
            logger.info(
                f"Setting Environment Variable from {value_source}: {env_var}={value}"
            )
            os.environ[env_var] = value


@pytest.fixture(autouse=True)
def _reset_space_access_manager():
    """Reset the global space access manager after each test.

    Tests that call _run_standalone() set a StandaloneSpaceAccessManager
    singleton that persists in the xdist worker process.  This fixture
    ensures subsequent tests get the default StorageSpaceAccessManager.
    """
    yield
    from gbserver.spaces.space_access_manager import set_space_access_manager

    set_space_access_manager(None)  # type: ignore[arg-type]


def log_gb_env_vars():
    """Log all environment variables whose name starts with 'GB', masking secret values.

    Variables whose names contain 'TOKEN', 'KEY', 'PASSWD', or 'SECRET' have
    their values replaced with '<secret>' in the output.
    """
    _SECRET_PATTERNS = re.compile(r"TOKEN|KEY|PASSWD|SECRET", re.IGNORECASE)
    gb_vars = {k: v for k, v in sorted(os.environ.items()) if k.startswith("GB")}
    if not gb_vars:
        logger.info("No GB* environment variables found.")
        return
    lines = []
    for k, v in gb_vars.items():
        display = "<secret>" if _SECRET_PATTERNS.search(k) else v
        lines.append(f"  {k}={display}")
    logger.info("GB* environment variables:\n" + "\n".join(lines))


@pytest.fixture(autouse=True)
def _reset_lineage_store():
    """Reset the lineage store singleton after each test.

    The lineage store backend is selected by a feature flag evaluated once at
    first use.  Without a reset, a test that patches the flag (or reloads
    constants with a different GB_ENVIRONMENT) can leave a stale backend that
    causes subsequent tests to write/read lineage from the wrong store.
    """
    yield
    from gbserver.lineage.jobstats import reset_lineage_store

    reset_lineage_store()


@pytest.fixture(autouse=True)
def _restore_gb_env_vars():
    """Restore all GB* environment variables to the worker baseline after each test.

    Standalone tests (test/e2e/standalone/*) start a real server via
    _run_standalone() in a daemon thread. That thread sets GB_ENVIRONMENT=
    STANDALONE and (via check_and_init_for_standalone) setdefault()s
    STANDALONE_ENV_DEFAULTS, including GBSERVER_AUTH_MODE=apikey, into the shared
    worker os.environ. These mutations escape the test's patch.dict (which does
    not cover GB_ENVIRONMENT and whose context exits while the daemon thread is
    still alive). A later test on the same xdist worker then reads the leaked
    GBSERVER_AUTH_MODE live (gbserver.api.auth reads os.getenv at request time),
    runs in apikey mode, resolves every request to user 'standalone', and 401s.

    We restore against the once-per-worker baseline (captured in
    pytest_sessionstart after set_test_env), not a per-test snapshot: the daemon
    thread can write env after a test's teardown but before the next test's
    setup, so a per-test snapshot would capture and re-apply the polluted state.

    This also subsumes the former test/unit/standalone/conftest.py fixture that
    restored a hand-listed subset of standalone leak keys: it covered fewer keys
    (only the STANDALONE_ENV_DEFAULTS that is_standalone() setdefault()s) and its
    constants reload / lineage-store reset are redundant — every standalone test
    that mutates constants self-restores via monkeypatch + a finally-reload, and
    the lineage singleton is already reset by _reset_lineage_store above.

    See https://github.com/ibm-granite/granite.build/issues/142
    """
    yield
    current_gb = {k for k in os.environ if k.startswith("GB")}
    # Remove GB* keys a test (or the standalone path) added beyond the baseline.
    for key in current_gb - _GB_ENV_BASELINE.keys():
        del os.environ[key]
    # Reset changed values and re-add any baseline GB* keys a test deleted.
    for key, value in _GB_ENV_BASELINE.items():
        if os.environ.get(key) != value:
            os.environ[key] = value


def pytest_addoption(parser):
    """Register custom pytest CLI options.

    --buildtest-yaml: path to a buildtest.yaml file consumed by
    TestYamlRunnerCli in test/libgbtest/buildrunner/gbtest_runner.py (driven by
    the ``gbtest`` console script).  Allows running a single YAML-driven
    build test from the command line without authoring a concrete test
    class.
    """
    parser.addoption(
        "--buildtest-yaml",
        action="store",
        default=None,
        metavar="PATH",
        help="Path to a buildtest.yaml file to run via the generic YAML runner test.",
    )
    parser.addoption(
        "--build-yaml",
        action="store",
        default=None,
        metavar="PATH",
        help="Override the build.yaml a buildtest uses (gbtest's `-f`); resolves "
        "against CWD instead of the buildtest.yaml's directory.",
    )
    _addoption_build_test_options(parser)


def _addoption_build_test_options(parser):
    """Register the YAML build-test options shared by gbtest, make and the runner.

    --keep-build-dir: keep each prepared build (a fixture copy whose build.yaml
    was rewritten, e.g. hf:// push names; see libgbtest.buildrunner.build_prep)
    under this directory.
    --fail-if-all-skipped: fail the session when every test skipped
    (libgbtest.skip_guard).
    --yaml-fixture-root / --yaml-fixture-wrapper-root: where the YAML-only
    runner (libgbtest.buildrunner.yaml_only_runner) finds fixtures, and where it
    looks for the pytest wrappers that own some of them.
    --yaml-fixture-exclude: fixtures the runner leaves out (BUILDTEST_EXCLUDE).
    """
    parser.addoption(
        "--keep-build-dir",
        action="store",
        default=None,
        metavar="DIR",
        help="Keep each YAML build test's prepared build in a new subdirectory of DIR.",
    )
    parser.addoption(
        "--fail-if-all-skipped",
        action="store_true",
        default=False,
        help="Fail the session if every test skipped and none passed.",
    )
    parser.addoption(
        "--yaml-fixture-root",
        action="store",
        default=None,
        metavar="DIR",
        help="Directory of <name>/buildtest.yaml fixtures for the YAML-only runner.",
    )
    parser.addoption(
        "--yaml-fixture-wrapper-root",
        action="store",
        default=None,
        metavar="DIR",
        help="Directory of <name>/test_*.py wrappers; a fixture with one is skipped "
        "by the YAML-only runner (its wrapper owns it).",
    )
    parser.addoption(
        "--yaml-fixture-exclude",
        action="store",
        default=None,
        metavar="IDS",
        help="Fixture ids (paths under --yaml-fixture-root) the YAML-only runner "
        "leaves out, separated by spaces or commas (make's BUILDTEST_EXCLUDE).",
    )


def _default_mock_in_mock_mode(mock_var: str, live_var: str) -> None:
    """Resolve a GBTEST_MOCK_<SERVICE> flag for a GBTEST_MODE=mock session.

    Mock mode defaults the mock ON; an explicitly set, non-blank ``mock_var``
    then wins (parsed with getenv_boolean); a whole-run ``live_var=true``
    opt-in turns it OFF. The result is written back as "true"/"false" so
    in-process readers and dispatched workers (whose shell guards match on
    "true") agree. A blank value counts as "no choice made", not an opt-out.

    Args:
        mock_var: the mock flag, e.g. GBTEST_MOCK_HF or GBTEST_MOCK_COS.
        live_var: the whole-run live opt-in, e.g. GBTEST_LIVE_HF.
    """
    from gbcommon.types.gbenvconfig import getenv_boolean

    mocked = True
    if os.environ.get(mock_var, "").strip():
        mocked = getenv_boolean(mock_var, mocked)
    if os.environ.get(live_var, "").lower() == "true":
        mocked = False
    os.environ[mock_var] = "true" if mocked else "false"


def pytest_sessionstart(session):
    """
    Called after the Session object has been created and
    before performing collection and entering the run test loop.
    """
    from libgbtest.mode import get_test_mode

    if libgbtest.local_postgres.LOADED_ENV_FILE is not None:
        logger.info(
            "Loaded local test PostgreSQL settings from %s",
            libgbtest.local_postgres.LOADED_ENV_FILE,
        )

    test_mode = get_test_mode()
    logger.info(f"GBTEST_MODE={test_mode}")

    # Redirect STANDALONE HF resource-group pushes to the staging group for the
    # whole pytest session. This belongs to the test runner, not to a Makefile
    # target: the source default is empty (the production gbspace-public, which
    # is what a real standalone user must get), and a bare `pytest test/unit`
    # would otherwise aim a live push at the production group. setdefault, so an
    # explicit value from the caller's environment still wins.
    os.environ.setdefault(ENV_VAR_GBTEST_STANDALONE_ENVIRONMENT, "STAGING")
    logger.info(
        "%s=%s",
        ENV_VAR_GBTEST_STANDALONE_ENVIRONMENT,
        os.environ[ENV_VAR_GBTEST_STANDALONE_ENVIRONMENT],
    )

    if test_mode != "live":
        # Mock mode: apply placeholder env vars so modules can import safely
        from libgbtest.mock_env import MOCK_ENV_DEFAULTS, MOCK_ENV_FORCED

        from gbcommon.types.testing import (
            ENV_VAR_GBTEST_MOCK_COS,
            ENV_VAR_GBTEST_MOCK_HF,
        )

        for key, value in MOCK_ENV_FORCED.items():
            os.environ[key] = value
        for key, value in MOCK_ENV_DEFAULTS.items():
            os.environ.setdefault(key, value)

        # HF mocking: mock mode turns it on, then an explicit setting overrides.
        #
        # (1) GBTEST_MODE=mock defaults HF mocking ON. This is a deliberate
        #     test-initialization step, not a property of the var itself —
        #     is_hf_mocked() stays a plain boolean read where unset and empty are
        #     both False.
        # (2) An explicitly set, non-blank GBTEST_MOCK_HF then wins, parsed with
        #     the repo-standard getenv_boolean, so GBTEST_MOCK_HF=false opts out
        #     of the default and GBTEST_MOCK_HF=1/yes/on opt in.
        #
        # Blank is deliberately treated as "no choice made", not as an opt-out:
        # `make .test` exports `GBTEST_MOCK_HF=${GBTEST_MOCK_HF}` unconditionally,
        # which leaves the var present-but-empty when no caller set it. Reading
        # that as false silently un-mocked HF for all of CI (PR #314 review).
        #
        # The resolved value is written back to the environment so every consumer
        # sees the same normalized "true"/"false": in-process is_hf_mocked(), and
        # dispatched jobs/pods, which receive only the forwarded env var and
        # re-read it in a separate process (their shell guards match on "true").
        #
        # A whole-run live-HF opt-in (GBTEST_LIVE_HF=true) lifts the HF mock so
        # the entire mock-mode run can exercise real HuggingFace. Per-test opt-in
        # is handled by the _hf_mock fixture via @pytest.mark.live("hf").
        _default_mock_in_mock_mode(ENV_VAR_GBTEST_MOCK_HF, "GBTEST_LIVE_HF")
        # S3/COS mocking follows the same rules (GBTEST_LIVE_COS=true lifts it),
        # so an s3:// build test, like an hf:// one, runs mocked in mock mode and
        # for real in live mode unless GBTEST_MOCK_COS says otherwise.
        _default_mock_in_mock_mode(ENV_VAR_GBTEST_MOCK_COS, "GBTEST_LIVE_COS")
        logger.info(
            "Mock mode: applied placeholder env vars. "
            "Set GBTEST_MODE=live or per-service GBTEST_LIVE_<SERVICE>=true for real connections."
        )

    # In mock mode, skip SPS secret loading unless GBTEST_LIVE_SECRETS=true
    load_secrets = (
        test_mode == "live" or os.getenv("GBTEST_LIVE_SECRETS", "").lower() == "true"
    )

    # Set GBTEST_SPS_IBMCLOUD_API_KEY environment variable by generating an API Key in ibmcloud inside the ETE SPS Account
    sps_api_key = os.getenv(ENV_VAR_SPS_IBMCLOUD_API_KEY, "")
    if not load_secrets:
        logger.info("Mock mode: skipping SPS secret loading.")
    elif sps_api_key == "":
        logger.info(
            f"To load test environment variables from SPS, set {ENV_VAR_SPS_IBMCLOUD_API_KEY} environment variable to an IBM Cloud API Key from the SPS ETE Account."
        )
    else:
        value = os.getenv(
            ENV_VAR_SPS_ENABLE_ENV_VAR_OVERRIDE, ENABLE_ENV_VAR_OVERRIDE_DEFAULT
        ).lower()
        enable_env_var_override = value == "true"
        set_test_env(sps_api_key, enable_env_var_override)

        # If GBTEST_GB_CLUSTER_PROJECT is set, also set the backend namespace and buildrunnerjob namespace
        # so that runtime code uses the same namespace as the test cluster login
        gbtest_cluster_project = os.getenv("GBTEST_GB_CLUSTER_PROJECT")
        if gbtest_cluster_project:
            gb_env = os.getenv("GB_ENVIRONMENT", "STAGING").upper()
            if gb_env == "STAGING":
                os.environ["GBSERVER_BACKEND_SERVER_NAMESPACE_STAGING"] = (
                    gbtest_cluster_project
                )
                logger.info(
                    f"Setting GBSERVER_BACKEND_SERVER_NAMESPACE_STAGING={gbtest_cluster_project} based on GBTEST_GB_CLUSTER_PROJECT"
                )
            elif gb_env == "DEV":
                os.environ["GBSERVER_BACKEND_SERVER_NAMESPACE_DEV"] = (
                    gbtest_cluster_project
                )
                logger.info(
                    f"Setting GBSERVER_BACKEND_SERVER_NAMESPACE_DEV={gbtest_cluster_project} based on GBTEST_GB_CLUSTER_PROJECT"
                )
            elif gb_env == "PROD":
                os.environ["GBSERVER_BACKEND_SERVER_NAMESPACE_PROD"] = (
                    gbtest_cluster_project
                )
                logger.info(
                    f"Setting GBSERVER_BACKEND_SERVER_NAMESPACE_PROD={gbtest_cluster_project} based on GBTEST_GB_CLUSTER_PROJECT"
                )
            # Also set BUILDRUNNERJOB_NAMESPACE directly
            os.environ["GBSERVER_BUILDRUNNERJOB_NAMESPACE"] = gbtest_cluster_project
            logger.info(
                f"Setting GBSERVER_BUILDRUNNERJOB_NAMESPACE={gbtest_cluster_project} based on GBTEST_GB_CLUSTER_PROJECT"
            )

        importlib.reload(gbserver.types.constants)
        importlib.reload(libgbtest.constants)

        # gbcommon.uri.git captures SPACE_REPO_CONFIG_BRANCH_NAME as a *frozen default
        # arg* (get_gb_space_config_uri) at import time — which, via the buildconfig ->
        # gbcommon.uri handler-load chain, happens when this conftest is first
        # imported, BEFORE the env vars are set above. Reloading constants alone
        # doesn't refresh that already-bound default. Reload git after constants
        # (so it re-binds the now-set value), then re-run URI handler registration so
        # URI.uri_handler_classes points at the reloaded classes (uri.py/URI is not
        # reloaded, so issubclass and resolution stay consistent).
        import gbcommon.uri.git
        from gbcommon.uri.uri import URI

        importlib.reload(gbcommon.uri.git)
        URI._load_urihandlers()

        from gbserver.lineage.jobstats import reset_lineage_store

        reset_lineage_store()
        # importlib.reload(gbserver_test.test_utils)
        # import gbserver_test.buildwatcher.utils
        # importlib.reload(gbserver_test.buildwatcher.utils)
        log_gb_env_vars()

    # Capture the authoritative clean GB* baseline for this worker process.
    # Unconditional (outside the live/mock branches) so it also runs in mock
    # mode where the SPS block above is skipped. _restore_gb_env_vars resets
    # os.environ's GB* keys to this baseline after every test, so a standalone
    # test cannot leak GB_ENVIRONMENT/GBSERVER_AUTH_MODE into later tests on the
    # same worker. See https://github.com/ibm-granite/granite.build/issues/142
    _GB_ENV_BASELINE.clear()
    _GB_ENV_BASELINE.update({k: v for k, v in os.environ.items() if k.startswith("GB")})
    logger.info(
        "Captured GB* env baseline (%d vars) for test isolation.",
        len(_GB_ENV_BASELINE),
    )


# ---------------------------------------------------------------------------
# Stall watchdog — diagnose the intermittent xdist shutdown/coordination hang.
#
# The hang leaves workers idle in execnet and the CONTROLLER stuck where a
# pytest_sessionfinish hook can't reach.  We use faulthandler's C-level timer
# (dump_traceback_later): it fires from a signal/C thread, so it works even when
# Python threads aren't being scheduled, and on fire it dumps EVERY thread on the
# process then force-exits (unwedging it).  We re-arm the timer on every test
# report, so the countdown only runs out once test activity stops — i.e. on a real
# stall.  It runs on every process (controller + each worker); the controller gets
# a report for every test across all workers, so it stays quiet during active
# (even slow) testing and trips only on the hang.
#
# Wait at least GBTEST_STALL_WATCHDOG_SECONDS after it looks stuck to see the dump.
# Disable with GBTEST_STALL_WATCHDOG_SECONDS=0; GBTEST_STALL_WATCHDOG_EXIT=0 dumps
# without force-exiting.
# ---------------------------------------------------------------------------
def _arm_stall_watchdog() -> None:
    """(Re)arm the faulthandler stall timer; each call resets the countdown."""
    import faulthandler
    import sys

    # Opt-in (default off): set GBTEST_STALL_WATCHDOG_SECONDS=N to enable. Kept as a
    # debugging aid for the xdist/async shutdown-hang class. It's off by default so it
    # can't false-fire on legitimately long-running tests (e.g. the minutes-long
    # skypilot extended tests, which emit no per-test progress while running).
    timeout = float(os.getenv("GBTEST_STALL_WATCHDOG_SECONDS", "0"))
    if timeout <= 0:
        return
    exit_on_stall = os.getenv("GBTEST_STALL_WATCHDOG_EXIT", "1") != "0"
    # repeat=False so it fires once; re-armed below on each test report. Not
    # cancelled at sessionfinish, so a *shutdown* hang still trips it.
    faulthandler.dump_traceback_later(
        timeout, repeat=False, exit=exit_on_stall, file=sys.stderr
    )


# Handlers SIGTERM / SIGHUP had before pytest_configure mapped them to SIGINT's.
_PREVIOUS_SIGNAL_HANDLERS: dict = {}


def pytest_configure(config):
    """Arm the stall watchdog and SIGTERM-as-SIGINT (controller and each xdist worker).

    SIGTERM / SIGHUP otherwise kill pytest without running teardown, leaking the
    remote resources tests clean up there; see libgbtest.abort_cleanup.
    """
    _arm_stall_watchdog()
    _PREVIOUS_SIGNAL_HANDLERS.update(abort_cleanup.map_termination_signals_to_sigint())
    if config.getoption("--fail-if-all-skipped", False) and not hasattr(
        config, "workerinput"
    ):
        # The controller sees every report (xdist workers forward theirs).
        from libgbtest.skip_guard import SkipGuard

        config.pluginmanager.register(SkipGuard(), "gbtest-skip-guard")
    # Run tests against the SkyPilot gbserver ships: patched, as in its API server.
    # This also fails the run early if an edit no longer matches the pin.
    if _can_import("sky"):
        from gbserver.utils import sky_patches

        sky_patches.apply()


def pytest_unconfigure(config):
    """Restore the signal handlers pytest_configure replaced."""
    abort_cleanup.restore_signal_handlers(_PREVIOUS_SIGNAL_HANDLERS)
    _PREVIOUS_SIGNAL_HANDLERS.clear()


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Serialize the SkyPilot tests. tryfirst: xdist reads the groups after."""
    xdist_groups.group_skypilot_integration_tests(
        items, strict=xdist_groups.is_loadgroup(config)
    )


@pytest.hookimpl(tryfirst=True, optionalhook=True)
def pytest_timeout_set_timer(item, settings):
    """Record when pytest-timeout fires for ``item``, as it starts the timer.

    Build tests use it to keep their own waits shorter and to clean up before the
    thread method's ``os._exit`` (see libgbtest.abort_cleanup). Returns None so
    pytest-timeout's own hook still sets the timer.
    """
    abort_cleanup.record_timeout_deadline(item, settings)


def pytest_runtest_logreport(report):
    """Reset the stall countdown on every test phase report (progress = alive)."""
    _arm_stall_watchdog()


class BuildAggregation(BaseModel):
    build: Optional[StoredBuild]
    targets: list[StoredTargetRun] = []
    steps: list[StoredStepRun] = []
    artifacts: list[ArtifactRegistration] = []
    assert_message: str = ""

    @staticmethod
    def create(build_id: str, assert_message: str) -> "BuildAggregation":
        from gbserver.storage.singleton_storage import (
            get_admin_storage,  # So conftest env var setting works on this
        )

        storage = get_admin_storage()
        build = storage.build_storage.get_by_uuid(build_id)
        if build is not None:
            assert isinstance(build, StoredBuild)
            targets = storage.target_storage.get_by_where({"build_id": build_id})
            steps = storage.step_storage.get_by_where({"build_id": build_id})
            artifacts = storage.artifact_registry.get_by_where(
                {"created_by_build_id": build_id}
            )
            ba = BuildAggregation(
                build=build,
                targets=targets,
                steps=steps,
                artifacts=artifacts,
                assert_message=assert_message,
            )
        else:
            ba = BuildAggregation(
                build=None, assert_message=f"Build with id {build_id} not found?!"
            )
        return ba


FAILURE_MARKER = "Failed Test Build: "


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """Hook to capture build information when buildtest assertions fail."""
    outcome = yield
    report = outcome.get_result()

    # Only process failures during the test call phase
    if report.when == "call" and report.failed:
        # Try to parse build ID from the assertion message format: [Build: <id>]
        if report.longrepr:
            longrepr_str = str(report.longrepr)
            assert_msg = str(call.excinfo)
            match = re.search(BUILD_ID_PATTERN, longrepr_str)
            if match:
                failed_build_id = match.group(1)
                build_aggregation = BuildAggregation.create(
                    failed_build_id, assert_message=assert_msg
                )
                build_json = build_aggregation.model_dump_json()
                info = f"id={failed_build_id} build={build_json}\n"
                logger.info(info)
                # breakpoint()    # Debugging
                extra_info = f"\n\n{FAILURE_MARKER}{info}\n"
                report.longrepr = str(report.longrepr) + extra_info


# ---------------------------------------------------------------------------
# Mock fixtures (formerly test/gbserver_test/conftest.py)
# Applied to all test tiers: unit/, integration/, e2e/
# ---------------------------------------------------------------------------

from unittest.mock import AsyncMock, MagicMock, patch  # noqa: E402

from libgbtest.fixture_loader import load_fixture  # noqa: E402
from libgbtest.mode import should_use_live  # noqa: E402

# ---------------------------------------------------------------------------
# 0. Test-environment guard — never run against PROD; `ibm` tests need cloud creds
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _check_test_env(request):
    """Guard the test environment for every test.

    - Always: refuse to run with GB_ENVIRONMENT=PROD.
    - For tests marked ``ibm``: assert the IBM/cloud secret bundle is present
      (no-op in mock mode).  This replaces the old per-class
      ``_is_cloud_config_required`` gate — the requirement now tracks the
      ``ibm`` marker, which already designates "needs IBM infrastructure".
    """
    from gbserver.types.constants import GB_ENVIRONMENT

    assert GB_ENVIRONMENT != "PROD", "Refusing to run tests with GB_ENVIRONMENT=PROD."
    if request.node.get_closest_marker("ibm"):
        from libgbtest.utils import check_cloud_config

        check_cloud_config()
    yield


# ---------------------------------------------------------------------------
# a. Storage — mock = SQLite, live = whatever the test class chooses
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True, scope="class")
def _configure_storage_for_mock(request):
    """In mock mode, override storage factory to use SQLite."""
    if should_use_live(request, "storage"):
        yield
        return

    cls = request.cls
    if cls is None or not hasattr(cls, "_get_storage_factory"):
        yield
        return

    from gbserver.storage.sqlite.storage_factory import SqliteStorageFactory

    original_factory = cls.__dict__.get("_get_storage_factory")

    cls._get_storage_factory = classmethod(lambda c: SqliteStorageFactory())

    yield

    if original_factory is not None:
        cls._get_storage_factory = original_factory
    else:
        if "_get_storage_factory" in cls.__dict__:
            delattr(cls, "_get_storage_factory")


# ---------------------------------------------------------------------------
# b. GitHub Auth — mock = synthetic user via apikey localhost bypass
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _mock_github_auth(request):
    """In mock mode, patch get_gh_user to return a synthetic user."""
    if should_use_live(request, "github"):
        yield
        return

    from gbserver.types.auth import User

    user_data = load_fixture("github", "user.json")
    fake_user = User(**user_data)
    with (
        patch("gbserver.api.auth.get_gh_user", return_value=(fake_user, "")),
        patch(
            "libgbtest.storage.build_storage.get_gh_user",
            return_value=(fake_user, ""),
        ),
        patch(
            "libgbtest.api.utils.get_gh_user",
            return_value=(fake_user, ""),
        ),
    ):
        yield


# ---------------------------------------------------------------------------
# c. GitHub API — mock = stub MyGHApi
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _mock_github_api(request):
    """In mock mode, patch MyGHApi to return canned responses."""
    if should_use_live(request, "github"):
        yield
        return

    branch_data = load_fixture("github", "branch_exists.json")
    file_data = load_fixture("github", "file_content.json")
    pr_data = load_fixture("github", "pull_request.json")

    instance = MagicMock()
    instance.branch_exists.return_value = branch_data["exists"]
    instance.get_file_content.return_value = file_data.get("content", "{}")
    instance.is_repo_present.return_value = True
    instance.get_pull_request.return_value = pr_data
    instance.get_open_prs.return_value = []
    instance.create_pr.return_value = pr_data
    instance.merge_pr.return_value = True

    mock_cls = MagicMock(return_value=instance)
    with (
        patch("gbserver.github.myghapi.MyGHApi", mock_cls),
        patch("gbserver.buildrunner.build_setup.MyGHApi", mock_cls),
        patch("gbserver.buildrunner.buildrunner.MyGHApi", mock_cls),
        patch("gbserver.buildrunner.buildlogger.MyGHApi", mock_cls),
    ):
        yield instance


# ---------------------------------------------------------------------------
# c1b. GitURI branch check — mock = simulate branch existence per repo
# ---------------------------------------------------------------------------

_REPOS_WITH_CONFIG_BRANCH = {"gbspace-public", "gb-test"}


def _fake_get_config_branch(token, uri, config_branch_name):
    """Return config_branch_name only for repos that 'have' the branch."""
    for repo in _REPOS_WITH_CONFIG_BRANCH:
        if repo in uri:
            return config_branch_name
    return None


@pytest.fixture(autouse=True)
def _mock_git_uri_branch_check(request):
    """In mock mode, patch GitURI.__get_config_branch to avoid GitHub calls.

    Also injects a non-empty token default so the empty-token guard in
    get_gb_space_config_uri does not short-circuit the branch check.
    """
    if should_use_live(request, "github"):
        yield
        return

    from gbcommon.uri.git import GitURI

    func = GitURI.get_gb_space_config_uri
    original_defaults = func.__defaults__
    func.__defaults__ = ("mock-token", original_defaults[1])

    with patch(
        "gbcommon.uri.git.GitURI._GitURI__get_config_branch",
        side_effect=_fake_get_config_branch,
    ):
        yield

    func.__defaults__ = original_defaults


# ---------------------------------------------------------------------------
# c2. Space access — mock = always allow writes
# ---------------------------------------------------------------------------


@pytest.fixture
def allow_bash_environment():
    """Allow constructing the Bash environment in a non-STANDALONE test run.

    Bash refuses to run outside a STANDALONE server (it executes step commands
    on the server host). Tests run as GB_ENVIRONMENT=DEV, so a test that builds
    a Bash instance directly opts in with
    ``pytestmark = pytest.mark.usefixtures("allow_bash_environment")``.
    """
    with patch("gbserver.environment.bash.is_standalone", return_value=True):
        yield


@pytest.fixture(autouse=True)
def _mock_space_access(request):
    """In mock mode, bypass space write-access checks.

    Live for ``@pytest.mark.live("space_access")`` (real checks, other GitHub mocks
    kept) or ``"github"`` (everything GitHub real).
    """
    if should_use_live(request, "github") or should_use_live(request, "space_access"):
        yield
        return

    with (
        patch(
            "gbserver.api.utils._has_existing_item_write_access",
            return_value=(True, "standalone"),
        ),
        patch(
            "gbserver.api.utils.is_super_admin",
            return_value=True,
        ),
        patch(
            "gbserver.api.artifacts.confirm_existing_item_write_access",
            return_value=None,
        ),
        patch(
            "gbserver.api.artifacts.is_super_admin",
            return_value=True,
        ),
        patch(
            "gbserver.api.builds.confirm_existing_item_write_access",
            return_value=None,
        ),
    ):
        yield


# ---------------------------------------------------------------------------
# d. Kubernetes — mock = AsyncMock
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _mock_kubernetes(request):
    """In mock mode, patch K8s client creation."""
    if should_use_live(request, "kubernetes"):
        yield
        return

    try:
        import kubernetes_asyncio  # noqa: F401
    except ImportError:
        yield
        return

    mock_client = AsyncMock()
    with (
        patch(
            "gbserver.environment.k8s.kubernetes_asyncio.config.load_incluster_config",
            side_effect=lambda: None,
        ),
        patch(
            "gbserver.environment.k8s.kubernetes_asyncio.client.BatchV1Api",
            return_value=mock_client,
        ),
        patch(
            "gbserver.environment.k8s.kubernetes_asyncio.client.CoreV1Api",
            return_value=mock_client,
        ),
    ):
        yield mock_client


# ---------------------------------------------------------------------------
# e. HuggingFace — mock = stub
# ---------------------------------------------------------------------------


def _wants_live_hf(request) -> bool:
    """True if this test opted in to real HF via marker or GBTEST_LIVE_HF.

    Deliberately narrower than ``should_use_live(request, "hf")``, which also
    returns True for the whole run when GBTEST_MODE=live. GBTEST_MOCK_HF is an
    independent axis from GBTEST_MODE, so live mode alone must not strip an
    explicit GBTEST_MOCK_HF=true — only an HF-specific opt-in does.
    """
    for mark in request.node.iter_markers("live"):
        if "hf" in mark.args:
            return True
    return os.environ.get("GBTEST_LIVE_HF", "").lower() == "true"


@pytest.fixture(autouse=True)
def _hf_mock(request):
    """Bridge the ``live("hf")`` marker to the GBTEST_MOCK_HF guard.

    In mock mode pytest_sessionstart resolves GBTEST_MOCK_HF to "true" by default
    (an explicit non-blank value overrides), so every HF op (push/pull/exists/
    delete) short-circuits in HfURI without touching the Hub — no per-test setup
    needed. A test marked ``@pytest.mark.live("hf")`` exercises real HF instead,
    so lift the guard for its duration and restore it afterwards. (A whole-run
    GBTEST_LIVE_HF=true is already resolved to "false" at session start; popping
    the var here is equivalent, since unset also reads as not-mocked.)

    This is the single gate for HF mocking: it is marker-aware at function, class
    and module scope, so no test base class should re-gate it (a second gate in
    setup_method would re-set the var after this fixture lifted it — see #314).
    """
    if _wants_live_hf(request):
        prior = os.environ.pop("GBTEST_MOCK_HF", None)
        try:
            yield
        finally:
            # Restore exactly the entry state: always clear first (in case the
            # test body set the var), then put back the prior value if there was
            # one. Guards against leaking GBTEST_MOCK_HF into later tests in the
            # same worker when it was unset on entry (e.g. a GBTEST_LIVE_HF run).
            os.environ.pop("GBTEST_MOCK_HF", None)
            if prior is not None:
                os.environ["GBTEST_MOCK_HF"] = prior
    else:
        yield


# ---------------------------------------------------------------------------
# f. Lineage store — mock = stub that returns empty/True
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _mock_lineage(request):
    """In mock mode, patch get_lineage_store to return a no-op stub.

    Tests that assert the real lineage store (noop or wandb) opt out with
    @pytest.mark.live("lineage").
    """
    if should_use_live(request, "lineage"):
        yield
        return

    mock_store = MagicMock()
    mock_store.does_release_id_exist.return_value = True
    mock_store.count_release_ids.return_value = 1
    mock_store.add_jobstats_for_build.return_value = None
    mock_store.add_jobstats_for_build_target.return_value = None
    mock_store.add_jobstats_for_original_artifact.return_value = None
    mock_store.create_jobstats_for_target.return_value = ([], {})
    mock_store.create_jobstats_for_original_artifact.return_value = None

    # NOTE: buildrunner no longer imports get_lineage_store — lineage recording
    # moved to LineageWatcher, which resolves the store via
    # gbserver.lineage.jobstats.get_lineage_store (patched above).
    with (
        patch("gbserver.lineage.jobstats.get_lineage_store", return_value=mock_store),
        patch("gbserver.api.artifacts.get_lineage_store", return_value=mock_store),
    ):
        yield


# ---------------------------------------------------------------------------
# g. Time/Sleep — mock = instant (sync only)
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _mock_time(request):
    """In mock mode, replace time.sleep with a short real sleep."""
    if should_use_live(request, "time"):
        yield
        return

    import time as _time

    _real_sleep = _time.sleep

    def _short_sleep(seconds):
        _real_sleep(seconds if seconds >= 1 else 0.01)

    mock_sleep = MagicMock(side_effect=_short_sleep)
    with patch("time.sleep", mock_sleep):
        request.node._mock_sync_sleep = mock_sleep
        yield
