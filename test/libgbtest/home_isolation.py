# SPDX-License-Identifier: Apache-2.0

"""Autouse fixtures that isolate a test tree from the developer's real home directory.

The standalone SQLite db lives under ``GB_HOME_DIR`` (default ~/.granite.build), and
gbcli keeps its contexts under ``GB_CONFIG`` (default ~/.gbcli). Many tests create
randomly named tables through ``SqliteStorageFactory()``; without these fixtures they
would pile up in the developer's real db.

A tree opts in by importing the two per-test fixtures into its ``conftest.py``::

    from libgbtest.home_isolation import (  # noqa: F401
        _isolate_gb_home_dir,
        _isolate_gbcli_contexts,
    )

The session-wide real-db guard, ``_guard_real_gb_home_db``, is registered once, by
``test/conftest.py``, so a run of several isolated trees sets it up once. It needs no
list of the trees: a test is isolated when ``_isolate_gb_home_dir`` applies to it.
"""

import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from gbcommon.types.constants import get_gb_home_dir
from gbserver.storage import singleton_storage
from gbserver.storage.sql.engine_cache import get_singleton_engine_cache
from gbserver.storage.sqlite.sqlite_storage import SQLITE_DB_FILE_NAME

# Cached module globals in singleton_storage that a test can populate lazily.
_SINGLETON_GLOBALS = ("__STORAGE", "__STORAGE_FACTORY")


def _real_db_tables(db_path: Path) -> set[str]:
    """Return the table names in the SQLite db at ``db_path``.

    :param db_path: path of the SQLite db file.
    :returns: the table names, or an empty set if the file doesn't exist.
    :raises sqlite3.Error: when the db can't be read (locked, corrupt, ...).
    """
    if not db_path.exists():
        return set()
    # Read-only, so the guard itself never touches the developer's db.
    with closing(
        sqlite3.connect(db_path.absolute().as_uri() + "?mode=ro", uri=True)
    ) as conn:
        rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
        return {name for (name,) in rows}


def _all_items_isolated(session: pytest.Session) -> bool:
    """Return True when ``_isolate_gb_home_dir`` applies to every collected test.

    It applies to the tests of every tree whose conftest.py imports it, so this needs
    no list of those trees.

    :param session: the pytest session holding the collected items.
    :returns: True if no collected test comes from a non-isolated tree.
    """
    return all(
        "_isolate_gb_home_dir" in getattr(item, "fixturenames", ())
        for item in session.items
    )


@pytest.fixture(scope="session", autouse=True)
def _guard_real_gb_home_db(request):
    """Fail the run if any isolated test left new tables in the real db.

    Registered once, by test/conftest.py. Resolved before any per-test override, so
    it is the db the developer's standalone server actually uses. Only active when
    every collected test is isolated (``_all_items_isolated``): integration/e2e tests
    are not, and may legitimately use the real db, which would show up here as a
    false positive.

    :param request: the pytest fixture request (for the session's items).
    :raises AssertionError: at session end, if the real db gained tables or was created.
    """
    if not _all_items_isolated(request.session):
        yield
        return
    db_path = Path(get_gb_home_dir()) / SQLITE_DB_FILE_NAME
    existed = db_path.exists()
    try:
        before = _real_db_tables(db_path)
    except sqlite3.Error:
        # Locked, WAL without -shm, or corrupt: can't snapshot, so don't guard.
        yield
        return
    yield
    try:
        after = _real_db_tables(db_path)
    except sqlite3.Error:
        return
    leaked = sorted(after - before)
    created = not existed and db_path.exists()
    assert not leaked and not created, (
        f"Tests wrote to the real SQLite db {db_path}: "
        f"{'created the file; ' if created else ''}new tables {leaked}. "
        "Some test bypasses the GB_HOME_DIR isolation in test/libgbtest/home_isolation.py."
    )


@pytest.fixture(autouse=True)
def _isolate_gb_home_dir(tmp_path_factory, monkeypatch):
    """Point GB_HOME_DIR at a fresh temp dir for each test and restore the storage singletons after it.

    :param tmp_path_factory: pytest's temp-dir factory.
    :param monkeypatch: pytest's monkeypatch, to set GB_HOME_DIR for the test only.
    """
    # Outside the test's own tmp_path: some tests assert exactly what is in it, and
    # some create a "gb_home" there themselves to check it gets created.
    home = tmp_path_factory.mktemp("gb_home_sqlite")
    # sqlite_storage resolves the home dir via get_gb_home_dir() when a storage is
    # constructed, so setting the env var is enough to redirect storage built during
    # the test. Storage built earlier (setup_class, module/session fixtures) still
    # points at the real db.
    monkeypatch.setenv("GB_HOME_DIR", str(home))
    # The `local` context finds a `gb server` under GB_SERVER_DIR (default
    # GB_HOME_DIR/server); keep a developer's running one out of the tests.
    monkeypatch.delenv("GB_SERVER_DIR", raising=False)
    # Start each test with no admin storage singleton, so it builds one on this temp
    # db instead of sharing one an earlier integration/e2e test on this worker left
    # on another db (possibly the real one). Restored afterwards.
    saved = {name: getattr(singleton_storage, name) for name in _SINGLETON_GLOBALS}
    singleton_storage.reset_admin_storage()
    yield
    for name, value in saved.items():
        setattr(singleton_storage, name, value)
    # Each test gets its own db path and so its own cached engine; dispose them so
    # pooled connections don't accumulate until atexit. This also disposes Postgres
    # engines under live-storage tests (and logs INFO lines per engine); that is
    # expected and harmless, they are recreated on demand.
    get_singleton_engine_cache().dispose_all()


@pytest.fixture(autouse=True)
def _isolate_gbcli_contexts(request, monkeypatch, tmp_path_factory):
    """A fresh ~/.gbcli per test, and no fetches from a real local gbserver.

    Contexts then use their fallback config. Mark a test
    ``live_deployment_config`` to fetch for real (or patch the fetch yourself).

    :param request: the pytest fixture request (for the test's markers).
    :param monkeypatch: pytest's monkeypatch, to set GB_CONFIG and stub the fetch.
    :param tmp_path_factory: pytest's temp-dir factory.
    """
    from gbcli.utils import context  # pylint: disable=import-outside-toplevel

    monkeypatch.setenv("GB_CONFIG", str(tmp_path_factory.mktemp("gbcli_config")))
    context.reset_cache()
    context.reset_cli_context()
    if request.node.get_closest_marker("live_deployment_config") is None:

        def unavailable(server):
            """Stand in for fetch_deployment_config: no server is reachable.

            :param server: the server URL the context would fetch from.
            :raises context.ContextError: always.
            """
            raise context.ContextError(
                f"(isolated tests) no deployment config: {server}"
            )

        monkeypatch.setattr(context, "fetch_deployment_config", unavailable)
    yield
    context.reset_cache()
    context.reset_cli_context()
