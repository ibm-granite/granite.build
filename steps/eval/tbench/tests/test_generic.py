# SPDX-License-Identifier: Apache-2.0

"""tbench generic-bridge tests: fakes only (no GPU, no network, no harness)."""

import pytest
from granite_evals.benchmarks import generic, tbench
from granite_evals.registry import RunConfig, get


def _config(tmp_path, dataset="", dataset_revision=None, **options):
    return RunConfig(
        model="m", output_dir=tmp_path, dataset=dataset,
        dataset_revision=dataset_revision, options=options,
    )


def test_dataset_is_required(tmp_path):
    with pytest.raises(SystemExit, match="dataset= is required"):
        generic.TerminalBenchSet(_config(tmp_path))


def test_an_unpinned_dataset_is_refused(tmp_path):
    # #818: the pinning rule every bridge shares -- an unpinned hub id floats
    # with the Hub, and a URL is not a form here.
    with pytest.raises(SystemExit, match="pin it with dataset_revision=<40-hex commit>"):
        generic.TerminalBenchSet(_config(tmp_path, dataset="harborframework/terminal-bench-2.0"))
    with pytest.raises(SystemExit, match="is a URL"):
        generic.TerminalBenchSet(
            _config(tmp_path, dataset="https://example.org/tasks.tar",
                    dataset_revision="sha256:" + "0" * 64)
        )


def test_a_local_dataset_needs_no_pin(tmp_path):
    root = tmp_path / "mirror"
    root.mkdir()
    bench = generic.TerminalBenchSet(_config(tmp_path, dataset=str(root)))
    assert bench.dataset_source() == (str(root), None)


def test_harness_pin_and_override(tmp_path):
    bench = generic.TerminalBenchSet(
        _config(tmp_path, dataset="harborframework/terminal-bench-2.0",
                dataset_revision="b" * 40)
    )
    assert bench.dataset_source() == ("harborframework/terminal-bench-2.0", "b" * 40)
    assert bench.dataset.startswith("https://pypi.org/project/harbor/")
    assert bench.dataset_revision.startswith("sha256:")


def test_registry():
    assert get("terminal-bench") is generic.TerminalBenchSet


def test_load_tasks_registry_less_layout(tmp_path):
    """The terminal-bench-2.0 mirror has no registry.json: one task directory
    per task at the root, each with its task.toml."""
    root = tmp_path / "mirror"
    for name in ("b-task", "a-task", "not-a-task"):
        (root / name).mkdir(parents=True)
    (root / "a-task" / "task.toml").write_text("[task]\n")
    (root / "b-task" / "task.toml").write_text("[task]\n")
    (root / "not-a-task" / "other.txt").write_text("x")
    got_root, rows = tbench.load_tasks(str(root), None, tmp_path / "dest")
    assert [r["name"] for r in rows] == ["a-task", "b-task"]
    assert got_root == root


def test_load_tasks_requires_tasks(tmp_path):
    root = tmp_path / "empty"
    root.mkdir()
    with pytest.raises(SystemExit, match="no registry.json"):
        tbench.load_tasks(str(root), None, tmp_path / "dest")
