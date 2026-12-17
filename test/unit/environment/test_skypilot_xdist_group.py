# SPDX-License-Identifier: Apache-2.0

"""libgbtest.xdist_groups puts every real-SkyPilot test in one xdist group."""

import ast
import importlib.util
import inspect
import pathlib
import re
import types

import pytest
from libgbtest import xdist_groups
from libgbtest.kube import KUBE_XDIST_GROUP

_REPO = pathlib.Path(__file__).resolve().parents[3]
# An uncommented environment_uri naming a SkyPilot environment: a shipped one
# (environments/skypilot/...) or a templated one (home/environments/skypilot-slurm).
_SKYPILOT_ENV = re.compile(r"^\s*environment_uri:\s*\S*environments/skypilot[/-]", re.M)


def _has_templated_cluster_mark(path: pathlib.Path) -> bool:
    """Whether a module's code gives its tests the ``templated_cluster`` mark.

    The mark comes from a ``@requires_templated_env(...)`` decorator on a class or
    function, or from ``pytest.mark.templated_cluster`` written out. The module is
    parsed, so text in comments, docstrings and other strings does not count.

    Args:
        path: The test module.

    Returns:
        True if the module's code applies the mark.
    """
    for node in ast.walk(ast.parse(path.read_text(), filename=str(path))):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            for decorator in node.decorator_list:
                target = (
                    decorator.func if isinstance(decorator, ast.Call) else decorator
                )
                name = getattr(target, "id", getattr(target, "attr", None))
                if name == "requires_templated_env":
                    return True
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "templated_cluster"
            and ast.unparse(node.value) == "pytest.mark"
        ):
            return True
    return False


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


def _skypilot_fixture_test_modules() -> set[pathlib.Path]:
    """Test modules whose build.yaml fixture (test-data/<dir>, any depth) targets SkyPilot.

    :returns: the test modules next to those fixtures.
    """
    modules = set()
    for build in (_REPO / "test-data").rglob("build.yaml"):
        if not _SKYPILOT_ENV.search(build.read_text()):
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


@pytest.mark.parametrize(
    "source, expected",
    [
        ('@requires_templated_env("skypilot-slurm")\nclass TestA:\n    pass\n', True),
        (
            '@templated_envs.requires_templated_env("x")\ndef test_a():\n    pass\n',
            True,
        ),
        ("pytestmark = pytest.mark.templated_cluster\n", True),
        ('"""Notes.\n\n@requires_templated_env("skypilot-slurm")\n"""\n', False),
        ('TEXT = "pytest.mark.templated_cluster"\n', False),
        ("# @requires_templated_env(\n", False),
    ],
)
def test_templated_cluster_mark_found_in_code_only(
    tmp_path: pathlib.Path, source: str, expected: bool
):
    """Decorators and mark expressions count; strings and comments do not."""
    module = tmp_path / "test_module.py"
    module.write_text(source)
    assert _has_templated_cluster_mark(module) is expected


def test_every_extended_skypilot_build_test_is_grouped():
    """templated_cluster tests need a cluster you configure and never run in CI, so are skipped."""
    modules = [
        m
        for m in _skypilot_fixture_test_modules()
        if not _has_templated_cluster_mark(m)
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

    As pytest applies them: the module's marks, the class's marks through its
    MRO, and the function's (order doesn't matter here, only the set). Classes
    named ``Test*`` and functions named ``test*``, defined in the module itself.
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


def test_templated_cluster_skypilot_build_tests_use_the_skypilot_group():
    """templated_cluster SkyPilot build tests are in the "skypilot" group and no other.

    They skip the check above, and they don't all carry ``skypilot_integration``
    (``make integration-test`` selects on it), so the conftest hook doesn't
    regroup them. This imports each module and reads the marks pytest applies
    to each test, so mark constants, base classes and module ``pytestmark``
    count, and comments and docstrings don't. Only modules that use
    ``@requires_templated_env`` or name the ``templated_cluster`` mark are imported: the
    others are covered above, and many run reachability probes (ssh, kubectl) at
    import time.
    """
    wrong = {}
    checked = 0
    for path in sorted(_skypilot_fixture_test_modules()):
        if not _has_templated_cluster_mark(path):
            continue
        for item, marks in _test_items(_load(path)).items():
            if not any(m.name == "templated_cluster" for m in marks):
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
    assert checked > 40, checked  # the fixture scan still finds them (60 today)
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
