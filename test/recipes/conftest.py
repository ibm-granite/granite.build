#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Isolate the recipe tests and auto-mark everything under ``test/recipes/`` as ``recipe``.

The recipe tests get the same home-directory isolation as ``test/unit`` (the autouse
fixtures in ``libgbtest/home_isolation.py``): a temp ``GB_HOME_DIR`` and ``GB_CONFIG``
per test, and a guard that fails the run if any test wrote to the real SQLite db (the
guard is registered once, by ``test/conftest.py``).

Every test collected here is marked ``recipe``, the same way ``test/steps/conftest.py``
marks its tree ``extended``, so no test file carries the marker by hand and a
``not recipe`` selection deselects the whole tree.
"""

from pathlib import Path

import pytest

# pylint: disable=unused-import
from libgbtest.home_isolation import (  # noqa: F401
    _isolate_gb_home_dir,
    _isolate_gbcli_contexts,
)

# Root of the recipe tests; every test collected below it is auto-marked.
_RECIPES_DIR = Path(__file__).parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Tag every test under ``test/recipes/`` with the ``recipe`` marker.

    :param items: the list of collected pytest items (modified in place).
    """
    for item in items:
        if _RECIPES_DIR in item.path.parents:
            item.add_marker(pytest.mark.recipe)
