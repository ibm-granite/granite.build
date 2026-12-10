# SPDX-License-Identifier: Apache-2.0

"""Hooks a pytest plugin can implement to extend granite.build's test setup.

``test/conftest.py`` registers these with ``pytest_addhooks``. A plugin implements one
with a function of the same name, and is loaded like any pytest plugin: from a
``pytest11`` entry point of an installed package, with ``-p <module>``, or from a
``conftest.py`` in the rootdir or a directory passed to pytest. (A conftest pytest only
finds while collecting, in a subdirectory, comes too late: the hook runs at session
start.) Decorate the implementation ``@pytest.hookimpl(optionalhook=True)``: pytest
rejects a plugin implementing a ``pytest_`` hook that no loaded plugin defines, as in
a session without granite.build's ``test/conftest.py``.
"""

from collections.abc import Sequence

import pytest


@pytest.hookspec
def pytest_gbtest_load_test_env(
    config: pytest.Config, required: Sequence[str], placeholders: Sequence[str]
) -> None:
    """Put the live tests' secrets and settings in ``os.environ``.

    Called once per pytest process (the xdist controller and each worker) from
    ``pytest_sessionstart``, in live mode (``GBTEST_MODE=live``) or when
    ``GBTEST_LIVE_SECRETS=true``. By then the variables set in the environment and
    those from the optional ``.env.test`` file are in ``os.environ``. Afterwards
    ``test/conftest.py`` reloads the modules that read the environment at import time
    (if the environment changed) and records the GB* baseline that each test is
    restored to.

    An implementation fetches values from wherever its site keeps them (a secret
    manager, a vault, ...) and decides whether a value already in the environment wins.
    It may also default the non-secret settings its site's tests expect, such as
    ``GBSERVER_RAISE_BUILD_EXCEPTIONS``; the public harness defaults none of them.
    A variable in ``placeholders`` holds a mock placeholder, not a value someone set,
    so an implementation that lets the environment win should still replace it.
    It need not set every name in ``required``: a test that needs a missing one is
    skipped (``@pytest.mark.requires_env``). While a local test PostgreSQL is in use
    (``libgbtest.local_postgres``), its ``GBSERVER_SQL_*`` settings are restored after
    this hook, so an implementation can't replace them.

    Args:
        config: The pytest config.
        required: The names of the variables the live tests read, secrets included
            (``libgbtest.live_env.TEST_REQUIRED_ENV_VARS``).
        placeholders: The variables still set to a mock placeholder
            (``libgbtest.mock_env``): under ``GBTEST_LIVE_SECRETS=true``, those
            neither the environment nor the env file set. Empty in live mode.
            Implementations may leave this argument out of their signature.
    """
