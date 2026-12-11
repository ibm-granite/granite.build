# SPDX-License-Identifier: Apache-2.0

"""The live tests' environment: where their secrets and settings come from.

``test/conftest.py`` calls :func:`load_test_env` at session start, in live mode (or with
``GBTEST_LIVE_SECRETS=true``). It loads the values in this order:

1. the environment pytest runs in;
2. the optional, git-ignored ``.env.test`` file at the repo root (or the file
   ``GBTEST_ENV_FILE`` names), which only fills variables the environment doesn't set
   (or sets blank), and the mock placeholders under ``GBTEST_LIVE_SECRETS=true``;
3. plugins implementing the ``pytest_gbtest_load_test_env`` hook (:mod:`libgbtest.hookspecs`),
   which fetch them from a site's own secret store. A plugin runs last and decides
   whether its values replace ones already set; it may also default the non-secret
   settings its site needs (e.g. ``GBSERVER_RAISE_BUILD_EXCEPTIONS``).

A secret that none of them sets stays unset, and the tests that declare it with
:data:`requires_env` are skipped, saying which variable is missing.
"""

import os
from collections.abc import Collection, Iterable, Sequence
from pathlib import Path
from typing import Any, Optional

import libgbtest.local_postgres
import pytest
from dotenv import dotenv_values

from gbserver.utils.logger import get_logger

logger = get_logger(__name__)

# The repo root: test/libgbtest/ is two levels below it.
_REPO_ROOT = Path(__file__).resolve().parents[2]

ENV_VAR_GBTEST_ENV_FILE = "GBTEST_ENV_FILE"
"""Names the env file to load instead of ``<repo>/.env.test``."""

DEFAULT_ENV_FILE = _REPO_ROOT / ".env.test"

TEST_REQUIRED_ENV_VARS = [
    # GB Server Configuration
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
"""The variables the live tests read. Passed to the ``pytest_gbtest_load_test_env`` hook."""

REQUIRES_ENV_MARKER = "requires_env"

requires_env = getattr(pytest.mark, REQUIRES_ENV_MARKER)
"""Skip a test unless the named environment variables are set (and not blank).

Usage::

    from libgbtest.live_env import requires_env

    @requires_env("HF_TOKEN")
    class TestNeedingHF: ...

The marker can also be written ``@pytest.mark.requires_env("HF_TOKEN")``.
"""


def load_env_file(
    path: Optional[Path] = None, replaceable: Collection[str] = ()
) -> Optional[Path]:
    """Set the variables of an env file that the environment doesn't already set.

    A variable set to a blank value counts as unset, as for :data:`requires_env`.

    Args:
        path: The file to load. Defaults to the file ``GBTEST_ENV_FILE`` names, else
            ``<repo>/.env.test``.
        replaceable: Variables the file sets even if the environment does (e.g. the mock
            placeholders, under ``GBTEST_LIVE_SECRETS=true``).

    Returns:
        The file loaded, or None if there is none. A missing ``.env.test`` is normal; a
        missing file that ``GBTEST_ENV_FILE`` names, or one that can't be read, is logged
        as a warning.
    """
    if path is None:
        named = os.getenv(ENV_VAR_GBTEST_ENV_FILE, "").strip()
        if named:
            path = Path(named).expanduser()
            if not path.is_file():
                logger.warning(
                    "%s=%s: no such file; no env file loaded",
                    ENV_VAR_GBTEST_ENV_FILE,
                    named,
                )
                return None
        else:
            path = DEFAULT_ENV_FILE
    if not path.is_file():
        return None
    try:
        # interpolate=False: a secret containing ``$`` is taken as written.
        values = dotenv_values(path, interpolate=False)
    except (OSError, ValueError) as e:  # ValueError: e.g. not UTF-8
        reason = e.strerror if isinstance(e, OSError) else type(e).__name__
        logger.warning("%s: can't read it (%s); no env file loaded", path, reason)
        return None
    for key, value in values.items():
        if value is None:
            continue
        if key in replaceable or not os.environ.get(key, "").strip():
            os.environ[key] = value
    return path


def _local_postgres_settings() -> dict[str, str]:
    """Return the local test PostgreSQL's GBSERVER_SQL_* settings, if it is in use."""
    if not libgbtest.local_postgres.GBTEST_LOCAL_POSTGRES:
        return {}
    return {k: v for k, v in os.environ.items() if k.startswith("GBSERVER_SQL_")}


def load_test_env(
    hook: Any, config: Optional[pytest.Config], replaceable: Collection[str] = ()
) -> bool:
    """Fill the live tests' environment from the env file and the plugins.

    Args:
        hook: The plugin manager's hook relay (``config.hook``), whose
            ``pytest_gbtest_load_test_env`` the plugins implement.
        config: The pytest config, passed on to the hook.
        replaceable: Placeholder variables the env file may replace (see
            :func:`load_env_file`). Those it doesn't are passed to the hook as
            ``placeholders``.

    Returns:
        True if this changed ``os.environ``, so the modules that read it at import
        time need reloading.
    """
    before = dict(os.environ)
    loaded = load_env_file(replaceable=replaceable)
    placeholders = tuple(
        sorted(name for name in replaceable if os.environ.get(name) == before.get(name))
    )
    if loaded is not None:
        logger.info("Loaded test environment variables from %s", loaded)

    local_postgres = _local_postgres_settings()
    hook.pytest_gbtest_load_test_env(
        config=config,
        required=tuple(TEST_REQUIRED_ENV_VARS),
        placeholders=placeholders,
    )
    # The local test PostgreSQL's settings win over any a plugin set.
    os.environ.update(local_postgres)

    missing = [
        name for name in TEST_REQUIRED_ENV_VARS if not os.getenv(name, "").strip()
    ]
    if missing:
        logger.info(
            "Not set: %s. Tests that need them are skipped; set them in the "
            "environment or in %s.",
            ", ".join(missing),
            DEFAULT_ENV_FILE.name,
        )
    return dict(os.environ) != before


def missing_env_vars(item: pytest.Item) -> list[str]:
    """Return the variables an item's ``requires_env`` marks name that aren't set.

    Args:
        item: A collected test.

    Returns:
        The unset (or blank) names, sorted, without duplicates.
    """
    names: Iterable[str] = (
        name for mark in item.iter_markers(REQUIRES_ENV_MARKER) for name in mark.args
    )
    return sorted({name for name in names if not os.getenv(name, "").strip()})


def skip_missing_env(items: Sequence[pytest.Item]) -> None:
    """Skip each test whose ``requires_env`` variables aren't all set.

    Args:
        items: The collected tests.
    """
    for item in items:
        missing = missing_env_vars(item)
        if missing:
            item.add_marker(
                pytest.mark.skip(
                    reason=f"{', '.join(missing)} not set: export it or add it to "
                    f"{DEFAULT_ENV_FILE.name} at the repo root"
                )
            )
