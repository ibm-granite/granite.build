#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

import datetime
import hashlib
import os
import random
import shutil
import tempfile
from abc import abstractmethod
from typing import Optional

from libgbtest.singleton_state import (
    restore_singleton_storage_state,
    save_singleton_storage_state,
)

from gbserver.storage import singleton_storage
from gbserver.storage.sql.engine_cache import get_singleton_engine_cache
from gbserver.storage.sqlite.storage_factory import SqliteStorageFactory
from gbserver.storage.storage import BaseItemStorage, BaseStoredItem, IItemStorage
from gbserver.storage.storage_factory import StorageFactory
from gbserver.storage.stored_space import StoredSpace
from gbserver.types.constants import (
    GB_ARTIFACT_REGISTRY_TABLE_NAME,
    GB_BUILDS_TABLE_NAME,
    GB_ENVIRONMENT,
    GB_EVENTS_TABLE_NAME,
    GB_LINEAGE_INDEX_TABLE_NAME,
    GB_LINEAGE_JOB_TABLE_NAME,
    GB_NODE_FAILURES_TABLE_NAME,
    GB_SPACES_TABLE_NAME,
    GB_STEP_RUNS_TABLE_NAME,
    GB_TARGET_RUNS_TABLE_NAME,
    GBSERVER_GITHUB_TOKEN,
    LAKEHOUSE_ENVIRONMENT,
    PUBLIC_SPACE_GIT_URI,
    PUBLIC_SPACE_LH_NAMESPACE,
    PUBLIC_SPACE_NAME,
)
from gbserver.utils.logger import get_logger

_SACRED_TABLE_NAMES = [
    GB_BUILDS_TABLE_NAME,
    GB_TARGET_RUNS_TABLE_NAME,
    GB_STEP_RUNS_TABLE_NAME,
    GB_ARTIFACT_REGISTRY_TABLE_NAME,
    GB_SPACES_TABLE_NAME,
    GB_EVENTS_TABLE_NAME,
    GB_NODE_FAILURES_TABLE_NAME,
    GB_LINEAGE_INDEX_TABLE_NAME,
    GB_LINEAGE_JOB_TABLE_NAME,
]


_NOW = datetime.datetime.now()
_DATESTR = f"d{_NOW.month:02d}{_NOW.day:02d}"


def check_env_var_set(varname: str, msg: Optional[str] = None):
    val = os.environ.get(varname)
    assert val is not None, (
        msg if msg else f"{varname} environment variable must be set."
    )


logger = get_logger(__name__)


def check_cloud_config():
    """Assert the IBM/cloud secret bundle needed by `ibm`-marked tests is present.

    Covers the Lakehouse environment, IBM Cloud Secret Manager, and GitHub
    Enterprise credentials.  Invoked from the ``_check_test_env`` autouse fixture only for
    tests carrying the ``ibm`` marker.  No-op in mock mode (GBTEST_MODE != 'live'),
    where credentials are intentionally absent.  The general ``GB_ENVIRONMENT !=
    PROD`` guard is handled separately (the fixture + storage ``setup_class``),
    not here.
    """
    from libgbtest.mode import is_mock_mode

    if is_mock_mode():
        return

    assert (
        LAKEHOUSE_ENVIRONMENT != "PROD"
    ), f"LAKEHOUSE_ENVIRONMENT={LAKEHOUSE_ENVIRONMENT}, but should we one of STAGING or DEV"
    check_env_var_set(
        "IBM_CLOUD_API_KEY"
    )  # Needed for ibm cloud secrets and maybe others
    assert GBSERVER_GITHUB_TOKEN != ""


class AbstractReadonlySingletonStorageUsingTest:
    """A helper class to enable running tests on a clean/empty set of admin tables that use a table name prefix to
    avoid wrecking the production/staging g.b tables.
    Sets the global singleton storage instances for each test_*() method.

    setup_class replaces the process-wide storage factory and teardown_class puts
    the previous one back. Subclasses that override either must call ``super()``,
    and an override of setup_class that does more work after ``super().setup_class()``
    must call ``cls.teardown_class()`` if that work raises (pytest skips
    teardown_class when setup_class raises).
    """

    @classmethod
    def setup_class(cls):
        # Save the process-wide storage and factory before replacing them, so
        # teardown_class can put them back. Otherwise a later class that relies on
        # the default factory (via _get_storage_factory()) would inherit this
        # class's one, e.g. SQLite instead of Postgres in a live-storage run.
        cls._saved_singleton_state = save_singleton_storage_state()
        try:
            # Safety anchor: these tests create and drop prefix-namespaced tables,
            # and setup_method() clears them — never let that run against PROD.
            # setup_class runs once before any setup_method, so this is the
            # ordering-safe place to guard.  (The cloud-secret bundle for ibm tests
            # is enforced separately by the conftest `_check_test_env` fixture.)
            assert (
                GB_ENVIRONMENT != "PROD"
            ), "Refusing to run storage tests with GB_ENVIRONMENT=PROD."
            f = cls._get_storage_factory()
            assert isinstance(
                f, StorageFactory
            ), "A StorageFactory instance was not provided"
            singleton_storage.set_storage_factory(f)
        except BaseException:
            # pytest skips teardown_class when setup_class raises.
            cls.teardown_class()
            raise

    @classmethod
    def teardown_class(cls):
        """Restore the storage and factory that were in place before setup_class."""
        state = cls.__dict__.get("_saved_singleton_state")
        if state is not None:
            restore_singleton_storage_state(state)
            del cls._saved_singleton_state

    @classmethod
    @abstractmethod
    def _get_storage_factory(cls) -> StorageFactory:
        """Get the storage factory to use in this test.  Sub-classes may override, for example, to test a specific factory."""
        return singleton_storage.get_storage_factory()

    def _verify_equal(self, result, expected):
        """Enables refined object comparison, for example, to allow ignoring updated_time field, when it is present."""
        is_equal = result == expected
        return is_equal

    def _verify_get_results(self, expected_results, results, ordered=True):
        if expected_results is None:
            assert (
                results is None
            ), f"Did not expect any results, but got {len(results)}"
        elif results is None:
            assert False, f"Expected {len(expected_results)}, but got none."
        elif isinstance(expected_results, BaseStoredItem):
            assert isinstance(results, BaseStoredItem), "Result is not a BaseStoredItem"
            assert self._verify_equal(
                results, expected_results
            ), f"Expected item {expected_results} is not equal to result {results}"
        elif isinstance(expected_results, list) and isinstance(results, list):
            assert len(expected_results) == len(
                results
            ), f"Expected {len(expected_results)} items, but got {len(results)}."
            index = 0
            for expected in expected_results:
                if ordered:
                    result = results[index]
                    if expected is None:
                        found = result is None
                    elif result is None:
                        found = expected is None
                    else:
                        found = self._verify_equal(result, expected)
                    index += 1
                else:
                    found = False
                    for result in results:
                        if expected is None:
                            match = result is None
                        elif result is None:
                            match = expected is None
                        else:
                            match = self._verify_equal(result, expected)
                        found = found or match
                        if found:
                            break
                assert found, f"Did not find expected item {expected}"
        else:
            assert False, f"Did not expected to get here."


class AbstractSingletonStorageUsingTest(AbstractReadonlySingletonStorageUsingTest):
    """A helper class to enable running tests on a clean/empty set of admin tables that use a table name prefix to
    avoid wrecking the production/staging g.b tables.
    Sets the global singleton storage instances for each test_*() method.
    """

    def setup_method(self, method):
        random_number = random.randint(
            0, 99999
        )  # So we have very low probablity of colliding with other test runs.
        # Build a prefix that fits within PostgreSQL's 63-char identifier limit.
        # A 6-char hex hash of the full method name ensures uniqueness even when the
        # name is truncated.  Format: d{MMDD}_{hex6}_{rand5}_{method_name}_
        # Fixed overhead: 5+1+6+1+5+1+1 = 20 chars; longest suffix "gb_lineage_index" = 16 chars.
        # That leaves 63 - 20 - 16 = 27 chars for the (possibly truncated) method name.
        name_hash = hashlib.sha1(method.__name__.encode()).hexdigest()[:6]
        short_method_name = method.__name__[:27]
        table_prefix = (
            f"{_DATESTR}_{name_hash}_{random_number:05d}_{short_method_name}_"
        )
        storage = getattr(self, "storage", None)
        assert (
            storage is None
        ), "This is not thread-safe.  Tests within a class must be run serially."
        # Re-apply the class's factory: the first import of gbserver.api.root_api (e.g. by a
        # function-scoped fixture) runs the standalone init, which installs SQLite after setup_class.
        singleton_storage.set_storage_factory(self._get_storage_factory())
        self.storage = singleton_storage.set_storage_prefix(table_prefix)
        self._clear_storage()

    def teardown_method(self, method):
        self._clear_storage()
        self.storage = None
        # Don't leave this test's prefixed storage as the global singleton for
        # the next test that calls get_admin_storage().
        singleton_storage.reset_admin_storage()

    # def get_testing_artifact_registry(self) -> LhArtifactRegistry:
    #     """Get the singleton instance of artifact registration storage that is cleaned before and after test_*() methods.  """
    #     return self.storage.artifact_registry

    # def get_testing_build_storage(self) -> LhBuildStorage:
    #     """Get the singleton instance of artifact registration storage that is cleaned before and after test_*() methods.  """
    #     return self.storage.build_storage

    # def get_testing_target_storage(self) -> LhTargetRunStorage:
    #     """Get the singleton instance of TargetRun storage that is cleaned before and after test_*() methods.  """
    #     return self.storage.target_storage

    # def get_testing_step_storage(self) -> LhStepRunStorage:
    #     """Get the singleton instance of StoredStepRun storage that is cleaned before and after test_*() methods.  """
    #     return self.storage.step_storage

    # def get_testing_space_storage(self) -> LhSpaceStorage:
    #     """Get the singleton instance of SpaceStorage storage that is cleaned before and after test_*() methods.  """
    #     return self.storage.space_storage

    def _get_storage_to_clear(self) -> list[BaseItemStorage]:
        """Get the instances in self.storage that should actually be cleaned before/after each test
        Sub-classes can override this to return only the storage instance(s) that they are using during testing to speed up the tests.
        """
        return [
            self.storage.build_storage,
            self.storage.target_storage,
            self.storage.step_storage,
            self.storage.space_storage,
            self.storage.space_user_storage,
            self.storage.artifact_registry,
            self.storage.event_storage,
            self.storage.node_failure_storage,
        ]

    def _clear_storage(self):
        to_clean = self._get_storage_to_clear()
        for storage in to_clean:
            self.__clear_storage(storage)

    def __clear_storage(self, storage: IItemStorage):
        assert isinstance(storage, IItemStorage)
        assert not storage.get_table_name() in _SACRED_TABLE_NAMES
        try:
            storage.delete_table()
        except Exception as e:
            logger.warning(
                f"Ignoring failed table deletion on table {storage.get_table_name()}: {e}"
            )


class AbstractIsolatedSqliteStorageTest(AbstractSingletonStorageUsingTest):
    """Per-test prefixed SQLite admin tables in a private, throwaway GB_HOME_DIR.

    For tests that run a server thread or subprocess that writes to the SQLite db
    (the standalone tests). The storage factory is forced to SQLite, and GB_HOME_DIR
    points at a fresh temp dir *before* the base class builds the prefixed storage,
    so the test never touches the shared ``~/.granite.build`` db (which a running
    ``gbserver standalone`` could hold locked).

    Teardown deliberately does NOT call the base class ``teardown_method``: its
    per-table DROP loop can wedge on a SQLite file another thread or process wrote
    to concurrently (a FileLock/lock interaction that loop cannot clear). Instead it
    disposes every cached SQL engine in the process (so no pooled connection keeps
    an fd open on the temp db), resets the admin-storage singleton, restores
    GB_HOME_DIR, and deletes the whole temp home (removing all prefixed tables at
    once). ``self.storage`` is reset so the next ``setup_method`` (which asserts it
    is None) is satisfied.

    The temp home is available as ``self._gb_home``. Subclasses may set
    ``_gb_home_prefix`` to name their temp dirs.
    """

    _gb_home_prefix: str = "gb_isolated_sqlite_"

    @classmethod
    def _get_storage_factory(cls) -> StorageFactory:
        """Force SQLite, whatever the session's default factory is."""
        return SqliteStorageFactory()

    def setup_method(self, method):
        """Isolate GB_HOME_DIR before the base class builds the prefixed storage.

        If the base setup raises, pytest skips ``teardown_method``, so run the same
        cleanup here before re-raising; otherwise GB_HOME_DIR would stay pointed at
        the orphaned temp home for every later test in this worker.
        """
        self._prev_gb_home = os.environ.get("GB_HOME_DIR")
        self._gb_home = tempfile.mkdtemp(prefix=self._gb_home_prefix)
        os.environ["GB_HOME_DIR"] = self._gb_home
        try:
            super().setup_method(method)
        except BaseException:
            self._discard_isolated_home()
            raise

    def teardown_method(self, method):
        """Discard the whole isolated db and restore GB_HOME_DIR."""
        self._discard_isolated_home()

    def _discard_isolated_home(self):
        """Close engines, reset the singleton, restore GB_HOME_DIR, delete the temp home."""
        get_singleton_engine_cache().dispose_all()
        self.storage = None
        # Don't leave a singleton pointing at the temp db we're about to delete.
        singleton_storage.reset_admin_storage()
        if self._prev_gb_home is None:
            os.environ.pop("GB_HOME_DIR", None)
        else:
            os.environ["GB_HOME_DIR"] = self._prev_gb_home
        shutil.rmtree(self._gb_home, ignore_errors=True)


public_space = StoredSpace(
    name=PUBLIC_SPACE_NAME,
    git_repo_uri=PUBLIC_SPACE_GIT_URI,
    lakehouse_namespace=PUBLIC_SPACE_LH_NAMESPACE,
)


class AbstractSingletonStorageUsingPreloadedSpaceTest(
    AbstractSingletonStorageUsingTest
):
    """Extends the super class to preload the space admin table with public and testspace space definitions"""

    def setup_method(self, method):
        """Use the super class to initialize the admin storage and then create the "public" space.

        Args:
            method (_type_): _description_
        """
        super().setup_method(method)
        self.storage.space_storage.add(self._get_preloaded_spaces())

    def _get_preloaded_spaces(self) -> list[StoredSpace]:
        """Spaces added to the space table before each test (default: the "public" space)."""
        return [public_space]

    @classmethod
    def setup_class(cls):
        super().setup_class()


def find_unequal_attributes(obj1, obj2):
    unequal_attrs = {}
    # Get attributes common to both objects, excluding dunder methods/attributes
    attrs1 = {k: v for k, v in obj1.__dict__.items() if not k.startswith("__")}
    attrs2 = {k: v for k, v in obj2.__dict__.items() if not k.startswith("__")}

    # Check for differing values in common attributes
    for attr_name in attrs1:
        if attr_name in attrs2:
            if attrs1[attr_name] != attrs2[attr_name]:
                unequal_attrs[attr_name] = (attrs1[attr_name], attrs2[attr_name])
        else:
            # Attribute exists in obj1 but not obj2
            unequal_attrs[attr_name] = (attrs1[attr_name], "Attribute missing in obj2")

    # Check for attributes present in obj2 but not obj1
    for attr_name in attrs2:
        if attr_name not in attrs1:
            unequal_attrs[attr_name] = ("Attribute missing in obj1", attrs2[attr_name])

    return unequal_attrs


def is_pytest_running_parallel():
    return "PYTEST_XDIST_WORKER" in os.environ
