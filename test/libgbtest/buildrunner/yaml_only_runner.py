# SPDX-License-Identifier: Apache-2.0

"""Run every YAML-only build-test fixture as a pytest test.

A fixture is a directory holding a ``buildtest.yaml`` (and usually its
``build.yaml``). It is **owned** by a pytest wrapper when the mirrored wrapper
directory holds a ``test_*.py`` (``test-data/<name>/`` -> ``test/<name>/``); the
wrapper runs it. A fixture with no wrapper is **YAML-only**, and this module runs
it: ``pytest_generate_tests`` finds the fixtures when pytest collects the module
and yields one test per fixture, so adding a ``buildtest.yaml`` is all it takes. No
``.py`` file is generated.

Each test's id is the fixture's path relative to the root (``slurm-site``, or
``eval/unitxt/skypilot/slurm-cpu``), and its marks come from the spec:
``markers`` (``skypilot_integration`` keeps its serialized xdist group),
``extended_only`` (``extended``), and a ``timeout`` of ``timeout_minutes * 60 +
300``. Requirements (``requires``) are checked when the test runs.

Where the fixtures are:

* ``--yaml-fixture-root=<dir>`` / ``--yaml-fixture-wrapper-root=<dir>`` when this
  module is passed to pytest directly: a step's ``make test`` (Mode 1, root
  ``test-data``, wrappers ``test``) and ``steps/downstream.mk`` (a downstream repo);
* otherwise the importing module's ``YAML_FIXTURE_ROOT`` /
  ``YAML_FIXTURE_WRAPPER_ROOT`` (``test/steps/test_yaml_only_fixtures.py``, Mode 2).

Run one fixture with ``-k <id>``, its node id
(``...::TestYamlOnlyFixture::test_runner[<id>]``), or ``gbtest <dir>/buildtest.yaml``.
"""

from pathlib import Path
from typing import List, Optional, Self

import pytest
import yaml
from libgbtest.buildrunner.buildtest import AbstractYamlBuildRunnerTest

SPEC_FILENAME = "buildtest.yaml"
TIMEOUT_MARGIN_SECONDS = 300
DEFAULT_TIMEOUT_MINUTES = 30
_SKIPPED_PARTS = {"__pycache__", "site-env"}


def has_wrapper(fixture_dir: Path, root: Path, wrapper_root: Path) -> bool:
    """Whether a pytest wrapper owns the fixture.

    Args:
        fixture_dir: The fixture directory, under ``root``.
        root: The fixtures' root (e.g. ``test-data``).
        wrapper_root: The wrappers' root it mirrors (e.g. ``test``).

    Returns:
        True if ``<wrapper_root>/<fixture path>/test_*.py`` exists.
    """
    mirrored = wrapper_root / fixture_dir.relative_to(root)
    return any(mirrored.glob("test_*.py"))


def yaml_only_fixtures(root: Path, wrapper_root: Optional[Path]) -> List[Path]:
    """The fixture directories under ``root`` that no wrapper owns, sorted.

    Args:
        root: The fixtures' root.
        wrapper_root: The wrappers' root, or None (then no fixture is owned).

    Returns:
        Each directory holding a ``buildtest.yaml`` with no wrapper.
    """
    if not root.is_dir():
        return []
    found = []
    for spec in root.rglob(SPEC_FILENAME):
        rel_parts = spec.relative_to(root).parts
        if _SKIPPED_PARTS.intersection(rel_parts) or any(
            p.startswith(".") for p in rel_parts
        ):
            continue
        if wrapper_root is None or not has_wrapper(spec.parent, root, wrapper_root):
            found.append(spec.parent)
    return sorted(found)


def fixture_marks(fixture_dir: Path) -> list:
    """The pytest marks a fixture's spec asks for.

    Reads the raw YAML, not the validated model, so one bad spec fails its own
    test (when ``from_yaml`` runs) instead of the whole collection.

    Args:
        fixture_dir: The fixture directory.

    Returns:
        ``markers``, ``extended`` for ``extended_only``, and a timeout mark.
    """
    data = yaml.safe_load((fixture_dir / SPEC_FILENAME).read_text()) or {}
    marks = [getattr(pytest.mark, str(name)) for name in data.get("markers") or []]
    if data.get("extended_only"):
        marks.append(pytest.mark.extended)
    minutes = int(data.get("timeout_minutes", DEFAULT_TIMEOUT_MINUTES))
    marks.append(pytest.mark.timeout(minutes * 60 + TIMEOUT_MARGIN_SECONDS))
    return marks


def fixture_params(root: Path, wrapper_root: Optional[Path]) -> list:
    """One ``pytest.param`` per YAML-only fixture, id'd by its path under ``root``."""
    return [
        pytest.param(d, id=str(d.relative_to(root)), marks=fixture_marks(d))
        for d in yaml_only_fixtures(root, wrapper_root)
    ]


def _option_or_module_path(
    metafunc: pytest.Metafunc, option: str, attribute: str
) -> Optional[Path]:
    """A root from the command-line option (relative to the invocation dir), or the
    importing module's attribute, or None."""
    value = metafunc.config.getoption(option, None)
    if value:
        return (metafunc.config.invocation_params.dir / value).resolve()
    value = getattr(metafunc.module, attribute, None)
    return Path(value).resolve() if value else None


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize ``TestYamlOnlyFixture`` over the YAML-only fixtures."""
    if "yaml_fixture_dir" not in metafunc.fixturenames:
        return
    root = _option_or_module_path(metafunc, "--yaml-fixture-root", "YAML_FIXTURE_ROOT")
    wrapper_root = _option_or_module_path(
        metafunc, "--yaml-fixture-wrapper-root", "YAML_FIXTURE_WRAPPER_ROOT"
    )
    params = fixture_params(root, wrapper_root) if root else []
    metafunc.parametrize("yaml_fixture_dir", params)


class TestYamlOnlyFixture(AbstractYamlBuildRunnerTest):
    """One YAML-only fixture's build test (``test_runner`` and its cancellation)."""

    @pytest.fixture(autouse=True)
    def _select_fixture(self: Self, yaml_fixture_dir: Path) -> None:
        """Point the test at its parametrized fixture directory."""
        self._yaml_fixture_dir = yaml_fixture_dir

    def _get_yaml_spec_dir(self: Self) -> Path:
        """The fixture directory holding this test's buildtest.yaml."""
        return self._yaml_fixture_dir
