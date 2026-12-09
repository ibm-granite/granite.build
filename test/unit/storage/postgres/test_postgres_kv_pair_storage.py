# SPDX-License-Identifier: Apache-2.0

from libgbtest.local_postgres import LOCAL_POSTGRES_TEST_MARKS
from libgbtest.storage.kv_pair_storage import (
    BaseKeyValuePairStorageTest,
)
from libgbtest.storage.kv_pair_storage import (
    TestKeyValuePairValueMethods as _TestKeyValuePairValueMethods,
)
from libgbtest.storage.postgres_storage import PostgresStorageTestMixin

# The test bodies are mixins (SQL*Tests), so another suite can run them against
# another PostgreSQL by subclassing them; here they run against the local test
# PostgreSQL.
pytestmark = LOCAL_POSTGRES_TEST_MARKS


class SQLKeyValuePairStorageTests(
    PostgresStorageTestMixin, BaseKeyValuePairStorageTest
):
    """SQLKeyValuePairStorage tests, as a mixin (see TestSQLKeyValuePairStorage below)."""


class SQLKeyValuePairValueMethodsTests(
    PostgresStorageTestMixin, _TestKeyValuePairValueMethods
):
    """SQLKeyValuePairValueMethods tests, as a mixin (see TestSQLKeyValuePairValueMethods below)."""


class TestSQLKeyValuePairStorage(SQLKeyValuePairStorageTests):
    """SQLKeyValuePairStorage tests against the local test PostgreSQL."""


class TestSQLKeyValuePairValueMethods(SQLKeyValuePairValueMethodsTests):
    """SQLKeyValuePairValueMethods tests against the local test PostgreSQL."""
