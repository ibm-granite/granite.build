# SPDX-License-Identifier: Apache-2.0

from libgbtest.local_postgres import LOCAL_POSTGRES_TEST_MARKS
from libgbtest.storage.event_storage import (
    BaseEventStorageTest,
)
from libgbtest.storage.postgres_storage import PostgresStorageTestMixin

# The test bodies are mixins (SQL*Tests), so another suite can run them against
# another PostgreSQL by subclassing them; here they run against the local test
# PostgreSQL.
pytestmark = LOCAL_POSTGRES_TEST_MARKS


class SQLEventStorageTests(PostgresStorageTestMixin, BaseEventStorageTest):
    """SQLEventStorage tests, as a mixin (see TestSQLEventStorage below)."""


class TestSQLEventStorage(SQLEventStorageTests):
    """SQLEventStorage tests against the local test PostgreSQL."""
