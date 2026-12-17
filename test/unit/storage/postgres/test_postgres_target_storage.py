# SPDX-License-Identifier: Apache-2.0

from libgbtest.local_postgres import LOCAL_POSTGRES_TEST_MARKS
from libgbtest.storage.postgres_storage import PostgresStorageTestMixin
from libgbtest.storage.target_storage import (
    BaseTargetStorageTest,
)

# The test bodies are mixins (SQL*Tests), so another suite can run them against
# another PostgreSQL by subclassing them; here they run against the local test
# PostgreSQL.
pytestmark = LOCAL_POSTGRES_TEST_MARKS


class SQLTargetStorageTests(PostgresStorageTestMixin, BaseTargetStorageTest):
    """SQLTargetStorage tests, as a mixin (see TestSQLTargetStorage below)."""


class TestSQLTargetStorage(SQLTargetStorageTests):
    """SQLTargetStorage tests against the local test PostgreSQL."""
