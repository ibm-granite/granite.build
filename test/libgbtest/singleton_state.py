#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Save and restore the process-wide admin storage singleton around a test.

``gbserver.storage.singleton_storage`` caches two module globals: the storage
factory and the admin storage built from it. Tests that force a factory (e.g.
SQLite) must put both back afterwards, or later tests in the same worker that
rely on the default factory silently inherit the forced one.

The two are saved and restored together, so the cached storage always matches
its factory. Restoring writes the globals directly rather than calling
``set_storage_factory()``, which would rebuild the cached storage from the
restored factory instead of putting the saved pair back.
"""

from typing import Any

from gbserver.storage import singleton_storage

# Module globals in singleton_storage that a test can populate, lazily or explicitly.
_SINGLETON_GLOBALS = ("__STORAGE", "__STORAGE_FACTORY")


def save_singleton_storage_state() -> dict[str, Any]:
    """Return the current admin storage and storage factory (either may be None).

    Reads the globals directly, so it never creates a factory as a side effect
    the way ``get_storage_factory()`` does when none is set.
    """
    return {name: getattr(singleton_storage, name) for name in _SINGLETON_GLOBALS}


def restore_singleton_storage_state(state: dict[str, Any]) -> None:
    """Put back the admin storage and storage factory saved by ``save_singleton_storage_state()``."""
    for name, value in state.items():
        setattr(singleton_storage, name, value)
