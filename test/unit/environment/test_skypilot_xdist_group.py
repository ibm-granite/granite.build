# SPDX-License-Identifier: Apache-2.0

"""libgbtest.xdist_groups puts every real-SkyPilot test in one xdist group."""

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
# The `ibm` marker (IBM infrastructure), not `ibm_extra` (an optional dependency).
_IBM_MARK = re.compile(r"\bpytest\.mark\.ibm\b")
# An xdist_group mark's name, as `xdist_group(name="x")` or `xdist_group("x")`.
# Only string literals: a name passed as a constant or f-string is not seen.
_XDIST_GROUP_NAME = re.compile(r"xdist_group\(\s*(?:name\s*=\s*)?[\"']([^\"']+)[\"']")
# The SKYPILOT_XDIST_GROUP decorator on a line of its own (not the import), and
# the test classes it must cover.
_SKYPILOT_DECORATOR = re.compile(r"^\s*@SKYPILOT_XDIST_GROUP\b", re.M)
_TEST_CLASS = re.compile(r"^class Test", re.M)
# SKYPILOT_XDIST_GROUP in a module-level pytestmark, alone or in a list.
_SKYPILOT_PYTESTMARK = re.compile(
    r"^pytestmark\s*=\s*(?:\[[^\]]*|[^\n]*)\bSKYPILOT_XDIST_GROUP\b", re.M
)
# SkyPilot-LSF fixtures. SkyPilot-LSF support is gone (#942) and these tests are
# being deleted (#741), so they keep their old group until then. Remove this
# exclusion once no fixture matches it.
_LSF_PENDING_REMOVAL = re.compile(r"^\s*environment_uri:\s*\S*skypilot-lsf\b", re.M)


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
    exclude: re.Pattern[str] | None = None,
) -> set[pathlib.Path]:
    """Test modules whose build.yaml fixture (test-data/<dir>, any depth) targets SkyPilot.

    :param exclude: skip fixtures whose build.yaml matches this pattern.
    :returns: the test modules next to those fixtures.
    """
    modules = set()
    for build in (_REPO / "test-data").rglob("build.yaml"):
        text = build.read_text()
        if not _SKYPILOT_ENV.search(text):
            continue
        if exclude is not None and exclude.search(text):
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


def test_ibm_skypilot_build_tests_use_the_skypilot_group():
    """ibm-marked SkyPilot build tests join the "skypilot" group too.

    They skip the check above, and they don't all carry ``skypilot_integration``
    (``make integration-test`` selects on it), so the conftest hook doesn't
    regroup them. Each must still be in the one serialized group, by the marker
    or ``SKYPILOT_XDIST_GROUP``, and name no other group. Comment lines are
    ignored, so a comment that mentions an old group doesn't count.
    """
    modules = [
        m
        for m in _skypilot_fixture_test_modules(exclude=_LSF_PENDING_REMOVAL)
        if _IBM_MARK.search(m.read_text())
    ]
    assert modules  # the fixture scan still finds the templated tests
    wrong = {}
    for m in modules:
        text = "\n".join(
            line
            for line in m.read_text().splitlines()
            if not line.lstrip().startswith("#")
        )
        others = sorted(
            set(_XDIST_GROUP_NAME.findall(text))
            - {xdist_groups.SKYPILOT_XDIST_GROUP_NAME}
        )
        grouped = (
            "pytest.mark.skypilot_integration" in text
            or _SKYPILOT_PYTESTMARK.search(text) is not None
            # every test class carries the decorator, not just the import
            or len(_SKYPILOT_DECORATOR.findall(text))
            >= len(_TEST_CLASS.findall(text))
            > 0
        )
        if others or not grouped:
            wrong[str(m.relative_to(_REPO))] = others or "not in the skypilot group"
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
