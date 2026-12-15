# SPDX-License-Identifier: Apache-2.0

from libgbtest.local_postgres import LOCAL_POSTGRES_TEST_MARKS
from libgbtest.storage.node_failure_storage import (
    BaseNodeFailureStorageTest,
)
from libgbtest.storage.postgres_storage import PostgresStorageTestMixin

# The test bodies are mixins (SQL*Tests), so another suite can run them against
# another PostgreSQL by subclassing them; here they run against the local test
# PostgreSQL.
pytestmark = LOCAL_POSTGRES_TEST_MARKS


class SQLNodeFailureStorageTests(PostgresStorageTestMixin, BaseNodeFailureStorageTest):
    """SQLNodeFailureStorage tests, as a mixin (see TestSQLNodeFailureStorage below)."""


class TestSQLNodeFailureStorage(SQLNodeFailureStorageTests):
    """SQLNodeFailureStorage tests against the local test PostgreSQL."""
