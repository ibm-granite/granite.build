# SPDX-License-Identifier: Apache-2.0

"""A Postgres-default class run after a SQLite-forcing standalone test class.

When the run's configured default is the SQL (Postgres) factory, as in IBM runs
with GB_METADATA_STORAGE=sql, a standalone test class forces SQLite. A class run
after it that relies on the default factory must still get Postgres, not the
leaked SQLite factory, and its storage must really work against Postgres.

Under GB_ENVIRONMENT=STANDALONE (where the local test PostgreSQL runs) the default
is SQLite, so the module installs the SQL factory as the configured default itself.
The classes run in definition order on one xdist worker.
"""

import pytest
from libgbtest.local_postgres import LOCAL_POSTGRES_TEST_MARKS
from libgbtest.utils import (
    AbstractIsolatedSqliteStorageTest,
    AbstractSingletonStorageUsingTest,
)

from gbserver.storage import singleton_storage
from gbserver.storage.sql.storage_factory import SQLStorageFactory
from gbserver.storage.sqlite.storage_factory import SqliteStorageFactory
from gbserver.storage.stored_space import StoredSpace

pytestmark = [
    *LOCAL_POSTGRES_TEST_MARKS,
    pytest.mark.xdist_group(name="postgres_factory_after_sqlite_class"),
]

_CONFIGURED_DEFAULT = SQLStorageFactory()


@pytest.fixture(scope="module", autouse=True)
def postgres_as_configured_default():
    """Make the SQL factory the default before either class's setup_class."""
    saved = getattr(singleton_storage, "__STORAGE_FACTORY")
    setattr(singleton_storage, "__STORAGE_FACTORY", _CONFIGURED_DEFAULT)
    yield
    setattr(singleton_storage, "__STORAGE_FACTORY", saved)


class TestAStandaloneClassForcesSqlite(AbstractIsolatedSqliteStorageTest):
    _gb_home_prefix = "gb_pg_after_sqlite_"

    def test_it_runs_on_sqlite(self):
        assert isinstance(singleton_storage.get_storage_factory(), SqliteStorageFactory)


# Deliberately keeps the base _get_storage_factory(): that default is what is under test.
class TestALaterClassGetsPostgres(  # pylint: disable=abstract-method
    AbstractSingletonStorageUsingTest
):
    def test_it_gets_the_sql_factory_and_storage_works(self):
        assert singleton_storage.get_storage_factory() is _CONFIGURED_DEFAULT
        space = StoredSpace(
            name="pg_after_sqlite",
            git_repo_uri="file:///tmp/none",
            lakehouse_namespace="",
        )
        self.storage.space_storage.add([space])
        assert self.storage.space_storage.get_by_name("pg_after_sqlite") is not None
