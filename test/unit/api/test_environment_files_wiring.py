#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0
"""root_api mounts the /files API only when FILES_API_ENABLED is set, that is,
when GBSERVER_FILES_ENVIRONMENT and GBSERVER_FILES_BASE are both set.

Importing root_api boots the app the same way test/unit/standalone/
test_regression_smoke.py does, so this is a supported test-time import. Same
reload approach as test_autotunex_proxy_wiring.py.
"""

import importlib
from contextlib import contextmanager

import pytest

FILES_PREFIX = "/api/v1/files"


@contextmanager
def _root_api_with_files(enabled: bool):
    """root_api as imported with FILES_API_ENABLED at `enabled`.

    The mount is decided at import, so flip the constant and reload root_api if
    the cached copy disagrees; on exit, restore both so nothing leaks into later
    tests in the same worker.
    """
    import gbserver.api.root_api as root_api_mod
    import gbserver.types.constants as constants

    prev = constants.FILES_API_ENABLED
    constants.FILES_API_ENABLED = enabled
    reloaded = False
    try:
        if root_api_mod.FILES_API_ENABLED != enabled:
            root_api_mod = importlib.reload(root_api_mod)
            reloaded = True
        yield root_api_mod.root_api
    finally:
        constants.FILES_API_ENABLED = prev
        if reloaded:
            importlib.reload(root_api_mod)


def _mount_paths(app) -> list:
    return [getattr(r, "path", None) for r in app.routes]


@pytest.mark.parametrize("enabled", [True, False])
def test_files_api_mounted_only_when_enabled(enabled):
    with _root_api_with_files(enabled) as app:
        assert (FILES_PREFIX in _mount_paths(app)) is enabled
