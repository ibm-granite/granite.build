# SPDX-License-Identifier: Apache-2.0

"""A storage test class's forced factory does not reach the next class, under pytest.

Unlike test_storage_test_base_isolation.py, which calls the class hooks directly,
these are real collected classes, so pytest itself runs setup_class and
teardown_class in its normal order. They run in definition order on one xdist
worker: the first class forces a factory, the second relies on the default
factory and checks it got the one in place before the first class ran.

They use AbstractSingletonStorageUsingTest, which re-applies its class's factory
in setup_method: on an xdist worker, the first gbserver.api.root_api import
(from a function fixture) runs the standalone init after setup_class, which
installs SQLite (see that class's setup_method).
"""

import pytest
from libgbtest.utils import AbstractSingletonStorageUsingTest

from gbserver.storage import singleton_storage
from gbserver.storage.sqlite.storage_factory import SqliteStorageFactory
from gbserver.storage.storage_factory import StorageFactory

pytestmark = [
    # Both classes must run on the same worker, in order.
    pytest.mark.xdist_group(name="storage_test_base_isolation_lifecycle"),
    # Keep each class's own factory in mock mode, where test/conftest.py would
    # otherwise swap in SQLite for every class.
    pytest.mark.live("storage"),
]


class _ConfiguredDefaultFactory(SqliteStorageFactory):
    """Stands in for the run's configured default factory (e.g. Postgres)."""


class _ForcedFactory(SqliteStorageFactory):
    """Stands in for the factory a class forces (e.g. SQLite in a standalone test)."""


_CONFIGURED_DEFAULT = _ConfiguredDefaultFactory()


@pytest.fixture(scope="module", autouse=True)
def configured_default_factory():
    """Install the configured default before either class's setup_class."""
    saved = getattr(singleton_storage, "__STORAGE_FACTORY")
    setattr(singleton_storage, "__STORAGE_FACTORY", _CONFIGURED_DEFAULT)
    yield
    setattr(singleton_storage, "__STORAGE_FACTORY", saved)


class TestAClassThatForcesAFactory(AbstractSingletonStorageUsingTest):
    @classmethod
    def _get_storage_factory(cls) -> StorageFactory:
        return _ForcedFactory()

    def test_it_runs_with_its_forced_factory(self):
        assert isinstance(singleton_storage.get_storage_factory(), _ForcedFactory)


# Deliberately keeps the base _get_storage_factory(): that default is what is under test.
class TestALaterClassOnTheDefaultFactory(  # pylint: disable=abstract-method
    AbstractSingletonStorageUsingTest
):
    def test_it_gets_the_configured_default_not_the_forced_factory(self):
        assert singleton_storage.get_storage_factory() is _CONFIGURED_DEFAULT
