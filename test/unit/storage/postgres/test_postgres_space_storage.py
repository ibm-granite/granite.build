# SPDX-License-Identifier: Apache-2.0

from libgbtest.local_postgres import LOCAL_POSTGRES_TEST_MARKS
from libgbtest.storage.postgres_storage import PostgresStorageTestMixin
from libgbtest.storage.space_storage import (
    BaseSpaceStorageTest,
)

# The test bodies are mixins (SQL*Tests), so another suite can run them against
# another PostgreSQL by subclassing them; here they run against the local test
# PostgreSQL.
pytestmark = LOCAL_POSTGRES_TEST_MARKS


class SQLSpaceStorageTests(PostgresStorageTestMixin, BaseSpaceStorageTest):
    """SQLSpaceStorage tests, as a mixin (see TestSQLSpaceStorage below)."""


class TestSQLSpaceStorage(SQLSpaceStorageTests):
    """SQLSpaceStorage tests against the local test PostgreSQL."""
