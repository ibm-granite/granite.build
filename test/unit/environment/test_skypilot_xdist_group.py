# SPDX-License-Identifier: Apache-2.0

"""libgbtest.xdist_groups puts every real-SkyPilot test in one xdist group."""

import importlib.util
import inspect
import pathlib
import re
import types
from collections.abc import Callable

import pytest
from libgbtest import xdist_groups
from libgbtest.kube import KUBE_XDIST_GROUP

_REPO = pathlib.Path(__file__).resolve().parents[3]
# An uncommented environment_uri naming a SkyPilot environment: a shipped one
# (environments/skypilot/...) or a templated one (home/environments/skypilot-slurm).
_SKYPILOT_ENV = re.compile(r"^\s*environment_uri:\s*\S*environments/skypilot[/-]", re.M)
# The `ibm` marker (IBM infrastructure), not `ibm_extra` (an optional dependency).
_IBM_MARK = re.compile(r"\bpytest\.mark\.ibm\b")
# The SkyPilot environment_uri values in a build.yaml.
_SKYPILOT_ENV_URIS = re.compile(
    r"^\s*environment_uri:\s*(\S*environments/skypilot[/-]\S*)", re.M
)


def _lsf_pending_removal(env_uris: list[str]) -> bool:
    """Whether a fixture runs only on SkyPilot-LSF.

    SkyPilot-LSF support is gone (#942) and its last tests are being deleted
    (#962), so they keep their old group until then. Remove this exclusion once
    no fixture matches it.

    :param env_uris: the fixture's SkyPilot ``environment_uri`` values.
    :returns: True if every one of them is a ``skypilot-lsf`` environment.
    """
    return bool(env_uris) and all("skypilot-lsf" in uri for uri in env_uris)


class _Item:
    """The slice of pytest.Item the helper reads and writes."""

    def __init__(self, nodeid: str, *marks: pytest.MarkDecorator):
        self.nodeid = nodeid
        self.marks = [m.mark for m in marks]

    def get_closest_marker(self, name):
        return next((m for m in self.marks if m.name == name), None)

    def iter_markers(self, name):
        return (m for m in self.marks if m.name == name)

    def add_marker(self, marker):
        self.marks.append(marker.mark)

    def groups(self) -> list[str]:
        return [
            m.args[0] if m.args else m.kwargs["name"]
            for m in self.iter_markers("xdist_group")
        ]


def test_skypilot_integration_items_join_the_group():
    slurm = _Item("slurm", pytest.mark.skypilot_integration)
    other = _Item("unit")
    xdist_groups.group_skypilot_integration_tests([slurm, other])
    assert slurm.groups() == ["skypilot"]
    assert other.groups() == []


def test_kube_marker_is_the_same_group():
    """A kube test carries KUBE_XDIST_GROUP and gets the group again: one name."""
    kube = _Item("kube", pytest.mark.skypilot_integration, KUBE_XDIST_GROUP)
    xdist_groups.group_skypilot_integration_tests([kube])
    assert set(kube.groups()) == {"skypilot"}


def test_another_group_is_rejected():
    """xdist would join the names into a separate, still-concurrent group."""
    aws = _Item(
        "aws",
        pytest.mark.skypilot_integration,
        pytest.mark.xdist_group("buildtest_aws"),
    )
    with pytest.raises(pytest.UsageError, match="buildtest_aws"):
        xdist_groups.group_skypilot_integration_tests([aws], strict=True)


def test_another_group_is_tolerated_without_loadgroup():
    """Groups are inert outside loadgroup, so a plain local run never errors."""
    aws = _Item(
        "aws",
        pytest.mark.skypilot_integration,
        pytest.mark.xdist_group("buildtest_aws"),
    )
    xdist_groups.group_skypilot_integration_tests([aws])
    assert "skypilot" in aws.groups()


def _skypilot_fixture_test_modules(
    exclude: Callable[[list[str]], bool] | None = None,
) -> set[pathlib.Path]:
    """Test modules whose build.yaml fixture (test-data/<dir>, any depth) targets SkyPilot.

    :param exclude: skip fixtures for which this returns True, given their
        SkyPilot ``environment_uri`` values.
    :returns: the test modules next to those fixtures.
    """
    modules = set()
    for build in (_REPO / "test-data").rglob("build.yaml"):
        text = build.read_text()
        if not _SKYPILOT_ENV.search(text):
            continue
        if exclude is not None and exclude(_SKYPILOT_ENV_URIS.findall(text)):
            continue
        for parent in build.parents:
            if parent == _REPO / "test-data":
                break
            test_dir = _REPO / "test" / parent.relative_to(_REPO / "test-data")
            found = sorted(test_dir.glob("test_*.py"))
            if found:
                modules.update(found)
                break
    return modules


def test_every_extended_skypilot_build_test_is_grouped():
    """ibm-marked tests need IBM infrastructure and never run in CI, so are skipped."""
    modules = [
        m
        for m in _skypilot_fixture_test_modules()
        if not _IBM_MARK.search(m.read_text())
    ]
    assert len(modules) > 15, modules  # the fixture scan still finds them
    unmarked = [
        str(m.relative_to(_REPO))
        for m in modules
        if "pytest.mark.skypilot_integration" not in m.read_text()
    ]
    assert not unmarked, unmarked


def _own_marks(obj: object) -> list[pytest.Mark]:
    """The marks set directly on a module, class or function (``pytestmark``)."""
    marks = vars(obj).get("pytestmark", []) if hasattr(obj, "__dict__") else []
    if not isinstance(marks, list):
        marks = [marks]
    return [getattr(m, "mark", m) for m in marks]


def _test_items(module: types.ModuleType) -> dict[str, list[pytest.Mark]]:
    """Each test pytest would collect from a module, with the marks it carries.

    Like pytest: module marks, then the class's marks through its MRO, then the
    function's. Classes named ``Test*`` and functions named ``test*``, defined
    in the module itself.
    """
    module_marks = _own_marks(module)
    items: dict[str, list[pytest.Mark]] = {}
    for name, obj in vars(module).items():
        if getattr(obj, "__module__", None) != module.__name__:
            continue
        if inspect.isclass(obj) and name.startswith("Test"):
            class_marks = [m for k in obj.__mro__ for m in _own_marks(k)]
            for attr in dir(obj):
                func = getattr(obj, attr)
                if attr.startswith("test") and callable(func):
                    items[f"{name}::{attr}"] = (
                        module_marks + class_marks + _own_marks(func)
                    )
        elif inspect.isfunction(obj) and name.startswith("test"):
            items[name] = module_marks + _own_marks(obj)
    return items


def _load(path: pathlib.Path) -> types.ModuleType:
    """Import a test module under a private name, apart from pytest's own import."""
    name = "_xdist_guard_" + "_".join(path.relative_to(_REPO).with_suffix("").parts)
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ibm_skypilot_build_tests_use_the_skypilot_group():
    """ibm-marked SkyPilot build tests are in the "skypilot" group and no other.

    They skip the check above, and they don't all carry ``skypilot_integration``
    (``make integration-test`` selects on it), so the conftest hook doesn't
    regroup them. This imports each module and reads the marks pytest applies
    to each test, so mark constants, base classes and module ``pytestmark``
    count, and comments and docstrings don't.
    """
    wrong = {}
    checked = 0
    for path in sorted(_skypilot_fixture_test_modules(exclude=_lsf_pending_removal)):
        for item, marks in _test_items(_load(path)).items():
            if not any(m.name == "ibm" for m in marks):
                continue
            checked += 1
            groups = {
                m.kwargs.get("name", m.args[0] if m.args else "default")
                for m in marks
                if m.name == "xdist_group"
            }
            if any(m.name == "skypilot_integration" for m in marks):
                # the conftest hook adds "skypilot"; any other name stays merged in
                ok = groups <= {xdist_groups.SKYPILOT_XDIST_GROUP_NAME}
            else:
                ok = groups == {xdist_groups.SKYPILOT_XDIST_GROUP_NAME}
            if not ok:
                wrong[f"{path.relative_to(_REPO)}::{item}"] = sorted(groups)
    assert checked  # the fixture scan still finds the templated tests
    assert not wrong, wrong


def test_is_loadgroup_reads_the_worker_option():
    """On an xdist worker dist is "no"; loadgroup holds the mode."""
    worker = types.SimpleNamespace(
        option=types.SimpleNamespace(dist="no", loadgroup=True)
    )
    controller = types.SimpleNamespace(option=types.SimpleNamespace(dist="loadgroup"))
    plain = types.SimpleNamespace(option=types.SimpleNamespace(dist="no"))
    assert xdist_groups.is_loadgroup(worker)
    assert xdist_groups.is_loadgroup(controller)
    assert not xdist_groups.is_loadgroup(plain)
