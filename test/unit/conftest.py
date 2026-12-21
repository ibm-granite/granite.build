#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Isolate the unit tests from the developer's real home directory.

The standalone SQLite db lives under ``GB_HOME_DIR`` (default ~/.granite.build).
Many unit tests create randomly named tables through ``SqliteStorageFactory()``;
without these fixtures they would pile up in the developer's real db. The autouse
fixtures, shared with ``test/recipes/conftest.py``, live in
``libgbtest/home_isolation.py``; importing them here applies them to this tree.
The session-wide real-db guard is registered once, by ``test/conftest.py``.
"""

# pylint: disable=unused-import
from libgbtest.home_isolation import (  # noqa: F401
    _isolate_gb_home_dir,
    _isolate_gbcli_contexts,
)
