# SPDX-License-Identifier: Apache-2.0

"""The storage factory isolation in AbstractReadonlySingletonStorageUsingTest.

A storage test class forces its factory in setup_class. teardown_class must put
the previous factory (and the storage built from it) back, or a later class that
relies on the default factory, such as a Postgres class in a live-storage run,
silently inherits the forced one.

These drive the class hooks directly; test/unit/conftest.py restores the
singleton globals after each test either way.
"""

from types import SimpleNamespace

import pytest
from libgbtest.storage.storage import AbstractStorageTest
from libgbtest.utils import AbstractReadonlySingletonStorageUsingTest

from gbserver.storage import singleton_storage
from gbserver.storage.sqlite.storage_factory import SqliteStorageFactory
from gbserver.storage.storage_factory import StorageFactory


class _SessionDefaultFactory(SqliteStorageFactory):
    """Stands in for the session's default factory (e.g. Postgres in a live run)."""


class _ForcedFactory(SqliteStorageFactory):
    """Stands in for the factory a test class forces (e.g. SQLite)."""


class _ForcesAFactory(AbstractReadonlySingletonStorageUsingTest):
    @classmethod
    def _get_storage_factory(cls) -> StorageFactory:
        return _ForcedFactory()


# Deliberately keeps the base _get_storage_factory(): that default is what is under test.
class _UsesTheDefaultFactory(  # pylint: disable=abstract-method
    AbstractReadonlySingletonStorageUsingTest
):
    """Inherits the base _get_storage_factory(): whatever factory is current."""


class _ReturnsNoFactory(AbstractReadonlySingletonStorageUsingTest):
    @classmethod
    def _get_storage_factory(cls):
        return object()


class _BrokenFactory(SqliteStorageFactory):
    """Fails while set_storage_factory() rebuilds the cached storage from it."""

    def create_build_storage(self, *args, **kwargs):
        raise RuntimeError("database is down")


class _ForcesABrokenFactory(AbstractReadonlySingletonStorageUsingTest):
    @classmethod
    def _get_storage_factory(cls) -> StorageFactory:
        return _BrokenFactory()


class _StorageTestWithFailingConfig(AbstractStorageTest):
    """Its base setup_class succeeds, then its own setup_class work raises."""

    @classmethod
    def _get_storage_factory(cls) -> StorageFactory:
        return _ForcedFactory()

    @classmethod
    def _get_test_config(cls):
        raise RuntimeError("config unavailable")


@pytest.fixture
def session_default():
    """Install a known 'default' factory and admin storage to check they come back."""
    factory = _SessionDefaultFactory()
    # set_storage_factory() rebuilds cached storage from its table prefix.
    storage = SimpleNamespace(table_name_prefix="t_base_isolation_")
    setattr(singleton_storage, "__STORAGE_FACTORY", factory)
    setattr(singleton_storage, "__STORAGE", storage)
    return factory, storage


def _current():
    return (
        getattr(singleton_storage, "__STORAGE_FACTORY"),
        getattr(singleton_storage, "__STORAGE"),
    )


def test_teardown_class_restores_the_previous_factory_and_storage(session_default):
    _ForcesAFactory.setup_class()
    assert isinstance(singleton_storage.get_storage_factory(), _ForcedFactory)
    # The cached storage was rebuilt from the forced factory.
    assert _current()[1] is not session_default[1]

    _ForcesAFactory.teardown_class()
    assert _current() == session_default


def test_a_later_default_factory_class_does_not_inherit_a_forced_factory(
    session_default,
):
    _ForcesAFactory.setup_class()
    _ForcesAFactory.teardown_class()

    _UsesTheDefaultFactory.setup_class()
    try:
        assert singleton_storage.get_storage_factory() is session_default[0]
    finally:
        _UsesTheDefaultFactory.teardown_class()


def test_a_setup_class_that_fails_before_replacing_anything_leaves_state_unchanged(
    session_default,
):
    # The factory check fails before set_storage_factory(), so this only checks
    # that the failure path leaves the state (and the class) clean.
    with pytest.raises(AssertionError, match="StorageFactory instance"):
        _ReturnsNoFactory.setup_class()
    assert _current() == session_default
    assert "_saved_singleton_state" not in _ReturnsNoFactory.__dict__


def test_a_setup_class_that_fails_mid_rebuild_restores_the_previous_state(
    session_default,
):
    # set_storage_factory() installs the new factory, then rebuilds the cached
    # storage from it; a rebuild failure (e.g. the database is down) used to leave
    # the half-installed factory behind.
    with pytest.raises(RuntimeError, match="database is down"):
        _ForcesABrokenFactory.setup_class()
    assert _current() == session_default
    assert "_saved_singleton_state" not in _ForcesABrokenFactory.__dict__


def test_teardown_class_without_setup_class_is_a_no_op(session_default):
    _ForcesAFactory.teardown_class()
    assert _current() == session_default


def test_a_failing_subclass_setup_class_restores_the_previous_state(session_default):
    with pytest.raises(RuntimeError, match="config unavailable"):
        _StorageTestWithFailingConfig.setup_class()
    assert _current() == session_default
