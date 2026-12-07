# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the COS manifest builder.

``cos_manifest.py`` writes what patch 0005's ``setup()`` reads under
``LME_COS_STREAM=1`` and what ``data_check.py``'s COS mode validates, so the
tests pin that contract: rows the loader parses back to the object keys, and a
manifest that ``check_data`` accepts. COS is a ``pyarrow.fs.SubTreeFileSystem``
over a local ``objects/`` tree laid out as ``<bucket>/<cos_root>/<sub>/...``.
"""

import csv
import pathlib
import subprocess
import sys

import cos_manifest as cm  # conftest.py puts src/ on sys.path
import data_check as dc
import pytest
import render_config as rc

pa = pytest.importorskip("pyarrow")

import pyarrow.fs as pafs  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

_SRC = pathlib.Path(__file__).resolve().parent.parent / "src" / "cos_manifest.py"

HEADER = ["dataset/filename", "size", "documents", "tokens"]


# ── fixtures ────────────────────────────────────────────────────────────────────


def put(objects, key, rows, root="tables/example"):
    """A parquet object at ``example-bucket/<root>/<key>`` with ``rows`` rows."""
    path = objects / "example-bucket" / root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"contents": ["hello world"] * rows}), path)
    return path


def sub_a(objects):
    return {
        "x": put(objects, "sub_a/data/p0/x.parquet", 2),
        "y": put(objects, "sub_a/data/p0/y.parquet", 3),
        "z": put(objects, "sub_a/data/p1/z.parquet", 4),
    }


def local_fs(objects):
    return pafs.SubTreeFileSystem(str(objects), pafs.LocalFileSystem())


def build(objects, out, *extra, datasets=("sub_a",), cos_root="tables/example"):
    argv = ["--bucket", "example-bucket", "--out-dir", str(out), "--workers", "2"]
    if cos_root:
        argv += ["--cos-root", cos_root]
    for name in datasets:
        argv += ["--dataset", name]
    fs = local_fs(objects)
    return cm.main([*argv, *extra], open_fs=lambda: fs)


def read_counts(out):
    with open(out / "meta" / "counts.csv", newline="") as handle:
        return list(csv.reader(handle))


# ── the contract ────────────────────────────────────────────────────────────────


def test_manifest_rows_are_what_the_loader_parses(tmp_path):
    objects = tmp_path / "objects"
    files = sub_a(objects)
    out = tmp_path / "out"
    assert build(objects, out) == 0

    rows = read_counts(out)
    assert rows[0] == HEADER
    assert rows[1:] == [
        ["/sub_a/data/p0/x.parquet", str(files["x"].stat().st_size), "2", "2"],
        ["/sub_a/data/p0/y.parquet", str(files["y"].stat().st_size), "3", "3"],
        ["/sub_a/data/p1/z.parquet", str(files["z"].stat().st_size), "4", "4"],
    ]
    assert (out / "sub_a").is_dir()
    assert list((out / "sub_a").iterdir()) == []

    # setup()'s COS branch: the shard name is what follows "/<sub>/".
    sub_root = objects / "example-bucket" / "tables/example" / "sub_a"
    for row in rows[1:]:
        key = row[0]
        rel = key[key.rfind("/sub_a/") + len("sub_a") + 2 :]
        assert (sub_root / rel).is_file()


def cos_knobs(out, **over):
    return {
        **rc.DEFAULT_KNOBS,
        "dataset_path": str(out),
        "tokenizer_name": "/TOKENIZER",
        "file_type": "hf_parquet",
        "col_name": "contents",
        "cos_stream": True,
        "cos_bucket": "example-bucket",
        "cos_root": "tables/example",
        **over,
    }


def test_the_manifest_passes_data_check(tmp_path):
    # Producer and consumer: what the builder writes, data_check accepts.
    objects = tmp_path / "objects"
    sub_a(objects)
    put(objects, "sub_b/data/w.parquet", 1)
    out = tmp_path / "out"
    assert build(objects, out, datasets=("sub_a", "sub_b")) == 0
    fs = local_fs(objects)
    assert dc.check_data(cos_knobs(out), open_fs=lambda: fs) == []


def test_a_per_dataset_root_is_not_what_the_handler_fetches(tmp_path):
    # COSParquetHandler keys every shard under the ONE cos_root knob, so a
    # dataset listed as NAME:COS_ROOT with another root is in the manifest but
    # is fetched from the wrong prefix; data_check reports it.
    objects = tmp_path / "objects"
    sub_a(objects)
    put(objects, "sub_b/data/w.parquet", 1, root="tables/other")
    out = tmp_path / "out"
    assert build(objects, out) == 0
    assert build(objects, out, "--append", datasets=("sub_b:tables/other",)) == 0
    fs = local_fs(objects)
    errors = dc.check_data(cos_knobs(out), open_fs=lambda: fs)
    assert len(errors) == 1
    assert "example-bucket/tables/example/sub_b/data/w.parquet" in errors[0]


# ── refuse / append ─────────────────────────────────────────────────────────────


def test_refuses_to_truncate_an_existing_manifest(tmp_path, capsys):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    assert build(objects, out) == 0
    before = (out / "meta" / "counts.csv").read_bytes()

    with pytest.raises(SystemExit) as exc:
        build(objects, out)
    assert exc.value.code == 2
    assert "--append" in capsys.readouterr().err
    assert (out / "meta" / "counts.csv").read_bytes() == before


def test_append_merges_datasets(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    put(objects, "sub_b/data/q/v.parquet", 5, root="tables/other")
    put(objects, "sub_b/data/a.parquet", 6, root="tables/other")
    out = tmp_path / "out"
    assert build(objects, out) == 0
    assert build(objects, out, "--append", datasets=("sub_b:tables/other",)) == 0

    expected = [
        "/sub_a/data/p0/x.parquet",
        "/sub_a/data/p0/y.parquet",
        "/sub_a/data/p1/z.parquet",
        "/sub_b/data/a.parquet",
        "/sub_b/data/q/v.parquet",
    ]
    assert [r[0] for r in read_counts(out)[1:]] == expected
    assert (out / "sub_b").is_dir()

    assert build(objects, out, "--append", datasets=("sub_b:tables/other",)) == 0
    rows = read_counts(out)
    assert rows[0] == HEADER
    assert [r[0] for r in rows[1:]] == expected


def test_append_to_a_fresh_dir_creates_it(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    assert build(objects, out, "--append") == 0
    assert len(read_counts(out)) == 4


# ── knobs ───────────────────────────────────────────────────────────────────────


def test_limit_takes_the_first_n_per_dataset(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    put(objects, "sub_b/data/b.parquet", 1)
    put(objects, "sub_b/data/a.parquet", 1)
    out = tmp_path / "out"
    assert build(objects, out, "--limit", "1", datasets=("sub_a", "sub_b")) == 0
    assert [r[0] for r in read_counts(out)[1:]] == [
        "/sub_a/data/p0/x.parquet",
        "/sub_b/data/a.parquet",
    ]


def test_tokens_proxy_defaults_to_documents(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    assert build(objects, out) == 0
    assert all(r[3] == r[2] for r in read_counts(out)[1:])


def test_tokens_proxy_size_writes_bytes(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    assert build(objects, out, "--tokens-proxy", "size") == 0
    rows = read_counts(out)[1:]
    assert all(r[3] == r[1] for r in rows)
    assert [r[2] for r in rows] == ["2", "3", "4"]


def test_data_subdir_is_the_listing_root(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    put(objects, "sub_a/other/w.parquet", 7)
    out = tmp_path / "out"
    assert build(objects, out, "--data-subdir", "other") == 0
    assert [r[0] for r in read_counts(out)[1:]] == ["/sub_a/other/w.parquet"]


def test_a_dataset_without_a_root_is_refused(tmp_path, capsys):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        build(objects, out, cos_root=None)
    assert exc.value.code == 2
    assert "sub_a" in capsys.readouterr().err
    assert not out.exists()


def test_parse_dataset_arg():
    assert cm.parse_dataset_arg("sub_a", "tables/example") == (
        "sub_a",
        "tables/example",
    )
    assert cm.parse_dataset_arg(" sub_b : tables/other ", None) == (
        "sub_b",
        "tables/other",
    )


# ── CLI ─────────────────────────────────────────────────────────────────────────


def test_missing_credentials_fail_cleanly(tmp_path, monkeypatch, capsys):
    for var in ("AWS_ENDPOINT_URL", "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.delenv(var, raising=False)
    out = tmp_path / "out"
    rc_ = cm.main(
        [
            "--bucket",
            "example-bucket",
            "--cos-root",
            "tables/example",
            "--dataset",
            "sub_a",
            "--out-dir",
            str(out),
        ]
    )
    assert rc_ != 0
    err = capsys.readouterr().err
    assert "AWS_ENDPOINT_URL" in err
    assert "Traceback" not in err
    assert not (out / "meta" / "counts.csv").exists()


def test_help_needs_no_pyarrow():
    result = subprocess.run(
        [sys.executable, "-I", str(_SRC), "--help"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert "--tokens-proxy" in result.stdout


def test_module_imports_without_pyarrow():
    code = (
        "import sys, importlib;"
        "sys.modules['pyarrow'] = None;"
        f"sys.path.insert(0, {str(_SRC.parent)!r});"
        "importlib.import_module('cos_manifest')"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr
