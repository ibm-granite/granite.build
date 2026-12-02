#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Every lazily cached global in a storage-using module of src/ is either restored
per test or deliberately exempt, so a new storage singleton can't silently leak
between tests (#605).

A "lazily cached global" is a module-level name initialized to None/False that a
function in the same module rebinds with ``global``. Only modules that reference
the admin storage singleton or a storage factory are scanned: those are where a
cached global can pin a db, and limiting the scan keeps unrelated globals (e.g.
log-once flags, remote clients) from needing an entry here. Dict caches,
``lru_cache`` and class attributes are not detected; the conftest handles those by
hand.
"""

import ast
import re
import sys
from pathlib import Path

# The unit conftest is loaded by pytest under its rootdir-relative module name.
conftest = next(
    m
    for name, m in sys.modules.items()
    if name.endswith("conftest") and hasattr(m, "_OTHER_SINGLETONS")
)

SRC = Path(__file__).resolve().parents[2] / "src"

_USES_STORAGE = re.compile(r"singleton_storage|StorageFactory|storage_factory")

# State in a scanned module that is not a leak risk. Each entry must say why.
EXEMPT = {
    # Saved/restored as a pair via singleton_storage._singleton_state().
    ("gbserver.storage.singleton_storage", "__STORAGE"),
    ("gbserver.storage.singleton_storage", "__STORAGE_FACTORY"),
    # Set to True for every test by the conftest fixture itself.
    ("gbserver.cli", "process_initialized"),
}


def _lazily_cached_globals(storage_only: bool) -> set[tuple[str, str]]:
    found = set()
    for path in SRC.rglob("*.py"):
        rel = path.relative_to(SRC)
        # setuptools output (src/build/lib/...), not the gbserver.build package.
        if rel.parts[0] == "build":
            continue
        source = path.read_text()
        if storage_only and not _USES_STORAGE.search(source):
            continue
        tree = ast.parse(source)
        unset = set()
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and isinstance(
                node.value, ast.Constant
            ):
                if node.value.value in (None, False):
                    targets = (
                        node.targets if isinstance(node, ast.Assign) else [node.target]
                    )
                    unset |= {t.id for t in targets if isinstance(t, ast.Name)}
        rebound = {
            name
            for node in ast.walk(tree)
            if isinstance(node, ast.Global)
            for name in node.names
        }
        module = ".".join(rel.with_suffix("").parts)
        found |= {(module, name) for name in unset & rebound}
    return found


def test_every_cached_global_is_restored_or_exempt():
    restored = {(module, name) for module, name, _ in conftest._OTHER_SINGLETONS}
    unclassified = _lazily_cached_globals(storage_only=True) - restored - EXEMPT
    assert not unclassified, (
        f"New lazily cached globals {sorted(unclassified)}: add each to "
        "_OTHER_SINGLETONS in test/unit/conftest.py if it holds storage, a db or "
        "anything under GB_HOME_DIR, else to EXEMPT here with the reason."
    )


def test_no_stale_entries():
    # Against every module: _OTHER_SINGLETONS also lists globals in modules that
    # reach storage only indirectly.
    present = _lazily_cached_globals(storage_only=False)
    restored = {(module, name) for module, name, _ in conftest._OTHER_SINGLETONS}
    stale = (restored | EXEMPT) - present
    assert not stale, f"Entries no longer match a cached global: {sorted(stale)}"
