# SPDX-License-Identifier: Apache-2.0

"""swebench generic-bridge tests: fakes only (no GPU, no network, no harness)."""

import pytest
from granite_evals.benchmarks import generic
from granite_evals.registry import RunConfig, get


def _config(tmp_path, dataset="", dataset_revision=None, **options):
    return RunConfig(
        model="m", output_dir=tmp_path, dataset=dataset,
        dataset_revision=dataset_revision, options=options,
    )


def test_dataset_is_required(tmp_path):
    with pytest.raises(SystemExit, match="dataset= is required"):
        generic.SWEBenchSet(_config(tmp_path))


def test_an_unpinned_dataset_is_refused(tmp_path):
    # #818: the pinning rule every bridge shares -- an unpinned hub id floats
    # with the Hub. A branch or tag moves too, and a URL is not a form here.
    with pytest.raises(SystemExit, match="pin it with dataset_revision=<40-hex commit>"):
        generic.SWEBenchSet(_config(tmp_path, dataset="org/custom-set"))
    with pytest.raises(SystemExit, match="pin it with dataset_revision=<40-hex commit>"):
        generic.SWEBenchSet(_config(tmp_path, dataset="org/custom-set", dataset_revision="main"))
    with pytest.raises(SystemExit, match="is a URL"):
        generic.SWEBenchSet(
            _config(tmp_path, dataset="https://example.org/set.tar",
                    dataset_revision="sha256:" + "0" * 64)
        )


def test_a_local_dataset_needs_no_pin(tmp_path):
    root = tmp_path / "set"
    root.mkdir()
    bench = generic.SWEBenchSet(_config(tmp_path, dataset=str(root)))
    assert bench.dataset_source() == (str(root), None)


def test_harness_pin_and_override(tmp_path):
    bench = generic.SWEBenchSet(
        _config(tmp_path, dataset="org/custom-set", dataset_revision="a" * 40)
    )
    assert bench.dataset_source() == ("org/custom-set", "a" * 40)
    assert bench.dataset.startswith("https://pypi.org/project/swebench/")
    assert bench.dataset_revision.startswith("sha256:")


def test_registry():
    assert get("swebench") is generic.SWEBenchSet
