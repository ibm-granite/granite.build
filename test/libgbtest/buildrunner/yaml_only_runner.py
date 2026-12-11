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

``--yaml-fixture-exclude=<ids>`` leaves fixtures out (make's ``BUILDTEST_EXCLUDE``).

Run one fixture with ``-k <id>``, its node id
(``...::TestYamlOnlyFixture::test_runner[<id>]``), or ``gbtest <dir>/buildtest.yaml``.
"""

import re
from pathlib import Path
from typing import Iterable, List, Optional, Self, Set

import pytest
import yaml
from libgbtest.buildrunner.buildtest import AbstractYamlBuildRunnerTest
from libgbtest.buildrunner.gbtest import spec_timeout_seconds

SPEC_FILENAME = "buildtest.yaml"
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


def _exclude_set(value: Optional[str]) -> Set[str]:
    """The fixture ids an exclude option names.

    Args:
        value: ``--yaml-fixture-exclude``'s value: ids separated by spaces or
            commas (make's BUILDTEST_EXCLUDE), or None.

    Returns:
        The ids, e.g. ``{"slurm-bluevela", "slurm/cpu"}``.
    """
    return {part for part in re.split(r"[\s,]+", value or "") if part}


def yaml_only_fixtures(
    root: Path, wrapper_root: Optional[Path], exclude: Iterable[str] = ()
) -> List[Path]:
    """The fixture directories under ``root`` that no wrapper owns, sorted.

    The rule steps/downstream.mk applies too (a unit test keeps them in step): a
    ``buildtest.yaml`` at any depth below ``root``, but not in ``root`` itself, nor
    under a ``site-env``, ``__pycache__`` or dot directory.

    Args:
        root: The fixtures' root.
        wrapper_root: The wrappers' root, or None (then no fixture is owned).
        exclude: Fixture ids (paths relative to ``root``) to leave out.

    Returns:
        Each directory holding a ``buildtest.yaml`` with no wrapper, not excluded.
    """
    if not root.is_dir():
        return []
    excluded = set(exclude)
    found = []
    for spec in root.rglob(SPEC_FILENAME):
        rel_dir = spec.parent.relative_to(root)
        parts = rel_dir.parts
        if not parts or _SKIPPED_PARTS.intersection(parts):
            continue
        if any(p.startswith(".") for p in parts) or str(rel_dir) in excluded:
            continue
        if wrapper_root is None or not has_wrapper(spec.parent, root, wrapper_root):
            found.append(spec.parent)
    return sorted(found)


def fixture_marks(fixture_dir: Path) -> list:
    """The pytest marks a fixture's spec asks for.

    Reads the raw YAML, not the validated model, and never raises: a spec that
    can't be read gets only the default timeout, so it fails its own test (when
    ``from_yaml`` runs, naming the problem) instead of the whole collection.

    Args:
        fixture_dir: The fixture directory.

    Returns:
        ``markers`` (when it is a list of names), ``extended`` for
        ``extended_only``, and a timeout mark.
    """
    try:
        data = yaml.safe_load((fixture_dir / SPEC_FILENAME).read_text(encoding="utf-8"))
        timeout = spec_timeout_seconds(data)
    except (OSError, ValueError, yaml.YAMLError):
        return [pytest.mark.timeout(spec_timeout_seconds({}))]
    data = data or {}
    markers = data.get("markers")
    names = markers if isinstance(markers, list) else []
    marks = [getattr(pytest.mark, name) for name in names if isinstance(name, str)]
    if data.get("extended_only") is True:
        marks.append(pytest.mark.extended)
    marks.append(pytest.mark.timeout(timeout))
    return marks


def fixture_params(
    root: Path, wrapper_root: Optional[Path], exclude: Iterable[str] = ()
) -> list:
    """One ``pytest.param`` per YAML-only fixture, id'd by its path under ``root``.

    Args:
        root: The fixtures' root.
        wrapper_root: The wrappers' root, or None.
        exclude: Fixture ids to leave out.

    Returns:
        The params, each with the fixture's marks.
    """
    return [
        pytest.param(d, id=str(d.relative_to(root)), marks=fixture_marks(d))
        for d in yaml_only_fixtures(root, wrapper_root, exclude)
    ]


def _option_or_module_path(
    metafunc: pytest.Metafunc, option: str, attribute: str
) -> Optional[Path]:
    """A root from the command line, else from the importing module.

    Args:
        metafunc: The collecting module's metafunc.
        option: The option (its value is relative to the invocation dir).
        attribute: The importing module's attribute to fall back on.

    Returns:
        The resolved directory, or None if neither is set.
    """
    value = metafunc.config.getoption(option, None)
    if value:
        return (metafunc.config.invocation_params.dir / value).resolve()
    value = getattr(metafunc.module, attribute, None)
    return Path(value).resolve() if value else None


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Parametrize ``TestYamlOnlyFixture`` over the YAML-only fixtures.

    Args:
        metafunc: The collecting module's metafunc.
    """
    if "yaml_fixture_dir" not in metafunc.fixturenames:
        return
    root = _option_or_module_path(metafunc, "--yaml-fixture-root", "YAML_FIXTURE_ROOT")
    wrapper_root = _option_or_module_path(
        metafunc, "--yaml-fixture-wrapper-root", "YAML_FIXTURE_WRAPPER_ROOT"
    )
    exclude = _exclude_set(metafunc.config.getoption("--yaml-fixture-exclude", None))
    params = fixture_params(root, wrapper_root, exclude) if root else []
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
