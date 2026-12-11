# SPDX-License-Identifier: Apache-2.0

from libgbtest.local_postgres import LOCAL_POSTGRES_TEST_MARKS
from libgbtest.storage.artifact_storage import (
    BaseArtifactStorageTest,
)
from libgbtest.storage.postgres_storage import PostgresStorageTestMixin

# The test bodies are mixins (SQL*Tests), so another suite can run them against
# another PostgreSQL by subclassing them; here they run against the local test
# PostgreSQL.
pytestmark = LOCAL_POSTGRES_TEST_MARKS


class SQLArtifactStorageTests(PostgresStorageTestMixin, BaseArtifactStorageTest):
    """SQLArtifactStorage tests, as a mixin (see TestSQLArtifactStorage below)."""


class TestSQLArtifactStorage(SQLArtifactStorageTests):
    """SQLArtifactStorage tests against the local test PostgreSQL."""
