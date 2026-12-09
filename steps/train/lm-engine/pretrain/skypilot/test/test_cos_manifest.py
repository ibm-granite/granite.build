# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the COS manifest builder.

``cos_manifest.py`` writes what patch 0005's ``setup()`` reads under
``LME_COS_STREAM=1`` and what ``data_check.py``'s COS mode validates, so the
tests pin that contract: rows the loader parses back to the object keys, and a
manifest that ``check_data`` accepts. COS is a ``pyarrow.fs.SubTreeFileSystem``
over a local ``objects/`` tree laid out as ``<bucket>/<cos_root>/<sub>/...``.
"""

import csv
import json
import os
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


def build(
    objects,
    out,
    *extra,
    datasets=("sub_a",),
    cos_root="tables/example",
    fs=None,
    workers=2,
    sleeps=None,
):
    argv = ["--bucket", "example-bucket", "--out-dir", str(out)]
    argv += ["--workers", str(workers)]
    if cos_root:
        argv += ["--cos-root", cos_root]
    for name in datasets:
        argv += ["--dataset", name]
    fs = fs or local_fs(objects)
    sleeps = [] if sleeps is None else sleeps
    return cm.main([*argv, *extra], open_fs=lambda: fs, sleep=sleeps.append)


def read_counts(out):
    with open(out / "meta" / "counts.csv", newline="") as handle:
        return list(csv.reader(handle))


def read_manifest(out):
    return json.loads((out / "meta" / "manifest.json").read_text())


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
    report = []
    assert dc.check_data(cos_knobs(out), open_fs=lambda: fs, report=report) == []
    # manifest.json is honoured: its provenance line, and no "not verified" warning.
    assert report[0] == "manifest s3://example-bucket/tables/example (4 shards)"
    assert not any(line.startswith("warning:") for line in report)
    # ... and checked: a run pointed at another bucket or root is refused.
    other_bucket = dc.check_data(
        cos_knobs(out, cos_bucket="other-bucket"), open_fs=lambda: fs
    )
    assert len(other_bucket) == 1 and "other-bucket" in other_bucket[0]
    other_root = dc.check_data(cos_knobs(out, cos_root="tables/x"), open_fs=lambda: fs)
    assert len(other_root) == 1 and "tables/x" in other_root[0]


def test_a_probe_manifest_passes_data_check_as_a_probe(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    assert build(objects, out, "--limit", "2") == 0
    fs = local_fs(objects)
    report = []
    assert dc.check_data(cos_knobs(out), open_fs=lambda: fs, report=report) == []
    assert report[0] == (
        "manifest s3://example-bucket/tables/example "
        "(2 shards, probe: first 2 per dataset)"
    )


def test_a_per_dataset_root_is_not_what_the_handler_fetches(tmp_path):
    # COSParquetHandler keys every shard under the ONE cos_root knob, so a
    # dataset listed as NAME:COS_ROOT with another root is in the manifest but
    # is fetched from the wrong prefix; data_check reports it.
    objects = tmp_path / "objects"
    sub_a(objects)
    put(objects, "sub_b/data/w.parquet", 1, root="tables/other")
    out = tmp_path / "out"
    assert build(objects, out) == 0
    mix = ("--append", "--allow-mixed-roots")
    assert build(objects, out, *mix, datasets=("sub_b:tables/other",)) == 0
    fs = local_fs(objects)
    errors = dc.check_data(cos_knobs(out), open_fs=lambda: fs)
    assert len(errors) == 1
    assert "example-bucket/tables/example/sub_b/data/w.parquet" in errors[0]


# ── meta/manifest.json ──────────────────────────────────────────────────────────


def test_manifest_json_records_the_build(tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_ENDPOINT_URL", "https://s3.example.invalid")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "fake-access-key-value")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake-secret-key-value")
    objects = tmp_path / "objects"
    files = sub_a(objects)
    put(objects, "sub_b/data/w.parquet", 1)
    out = tmp_path / "out"
    assert build(objects, out, "--workers", "3", datasets=("sub_a", "sub_b")) == 0

    m = read_manifest(out)
    created = m.pop("created_at")
    assert created.endswith("Z") and "T" in created
    assert m == {
        "format": 1,
        "bucket": "example-bucket",
        "cos_root": "tables/example",
        "data_subdir": "data",
        "tokens_proxy": "documents",
        "limit": 0,
        "datasets": {
            "sub_a": {
                "root": "tables/example",
                "shards": 3,
                "bytes": sum(f.stat().st_size for f in files.values()),
                "documents": 9,
                "limit": 0,
            },
            "sub_b": {
                "root": "tables/example",
                "shards": 1,
                "bytes": (
                    objects / "example-bucket/tables/example/sub_b/data/w.parquet"
                )
                .stat()
                .st_size,
                "documents": 1,
                "limit": 0,
            },
        },
        "builder": "granite.build steps/train/lm-engine/pretrain cos_manifest.py",
    }
    # No endpoint, no credential.
    text = (out / "meta" / "manifest.json").read_text()
    for secret in ("s3.example.invalid", "fake-access-key-value", "fake-secret"):
        assert secret not in text


def test_the_cos_root_is_recorded_stripped(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    assert build(objects, out, cos_root="/tables/example/") == 0
    assert read_manifest(out)["cos_root"] == "tables/example"


def test_counts_first_manifest_last_both_atomic(tmp_path, monkeypatch):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    order = []
    real = cm._write_atomic

    def spy(path, write):
        # Nothing is at the final path yet when a file is being written.
        assert not os.path.exists(path)
        order.append(os.path.basename(path))
        real(path, write)

    monkeypatch.setattr(cm, "_write_atomic", spy)
    assert build(objects, out) == 0
    assert order == ["counts.csv", "manifest.json"]
    # No temporary file is left, and none ever looks like a counts CSV.
    assert sorted(p.name for p in (out / "meta").iterdir()) == [
        "counts.csv",
        "manifest.json",
    ]


def test_the_files_get_the_umask_mode_not_mkstemps(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    old = os.umask(0o022)
    try:
        assert build(objects, out) == 0
    finally:
        os.umask(old)
    for name in ("counts.csv", "manifest.json"):
        assert (out / "meta" / name).stat().st_mode & 0o777 == 0o644, name


def test_a_failed_write_leaves_no_temp_file(tmp_path):
    meta = tmp_path / "meta"
    meta.mkdir()

    def boom(handle):
        handle.write("partial")
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError):
        cm._write_atomic(str(meta / "counts.csv"), boom)
    assert list(meta.iterdir()) == []


def test_a_failed_build_writes_no_manifest_json(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    assert build(objects, out, datasets=("sub_a", "sub_typo")) == 1
    assert not (out / "meta" / "manifest.json").exists()


def test_append_merges_the_manifest_datasets(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    put(objects, "sub_b/data/w.parquet", 1)
    out = tmp_path / "out"
    assert build(objects, out) == 0
    assert build(objects, out, "--append", "--limit", "1", datasets=("sub_b",)) == 0
    m = read_manifest(out)
    assert sorted(m["datasets"]) == ["sub_a", "sub_b"]
    assert m["datasets"]["sub_a"]["shards"] == 3
    assert m["datasets"]["sub_a"]["limit"] == 0
    assert m["datasets"]["sub_b"]["limit"] == 1
    # One probe dataset makes the whole manifest a probe.
    assert m["limit"] == 1


def test_re_appending_a_dataset_recounts_it_from_the_merged_rows(tmp_path):
    # The rows are merged, never dropped, so the entry must describe what
    # counts.csv now holds for the dataset, not just the latest listing.
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    assert build(objects, out, "--limit", "1") == 0
    assert read_manifest(out)["datasets"]["sub_a"]["shards"] == 1
    assert build(objects, out, "--append") == 0
    m = read_manifest(out)
    assert m["datasets"]["sub_a"]["shards"] == 3
    assert m["datasets"]["sub_a"]["documents"] == 9
    assert m["limit"] == 0


@pytest.mark.parametrize(
    "extra, kwargs, field",
    [
        (("--bucket", "other-bucket"), {}, "bucket"),
        ((), {"cos_root": "tables/other"}, "cos_root"),
        (("--data-subdir", "other"), {}, "data_subdir"),
        (("--tokens-proxy", "size"), {}, "tokens_proxy"),
    ],
)
def test_append_with_another_provenance_is_refused(
    tmp_path, capsys, extra, kwargs, field
):
    objects = tmp_path / "objects"
    sub_a(objects)
    put(objects, "sub_a/other/w.parquet", 7)
    put(objects, "sub_a/data/v.parquet", 1, root="tables/other")
    out = tmp_path / "out"
    assert build(objects, out) == 0
    before = {p.name: p.read_bytes() for p in (out / "meta").iterdir()}
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        build(objects, out, "--append", *extra, **kwargs)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert field in err and "fresh --out-dir" in err
    assert {p.name: p.read_bytes() for p in (out / "meta").iterdir()} == before


def test_append_to_a_counts_csv_without_manifest_json_is_refused(tmp_path, capsys):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    assert build(objects, out) == 0
    (out / "meta" / "manifest.json").unlink()
    before = (out / "meta" / "counts.csv").read_bytes()
    with pytest.raises(SystemExit) as exc:
        build(objects, out, "--append")
    assert exc.value.code == 2
    assert "manifest.json" in capsys.readouterr().err
    assert (out / "meta" / "counts.csv").read_bytes() == before
    assert not (out / "meta" / "manifest.json").exists()


@pytest.mark.parametrize("text", ["{not json", '{"format": 2, "datasets": {}}', "[]"])
def test_append_to_a_malformed_manifest_json_is_refused(tmp_path, capsys, text):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    assert build(objects, out) == 0
    (out / "meta" / "manifest.json").write_text(text)
    with pytest.raises(SystemExit) as exc:
        build(objects, out, "--append")
    assert exc.value.code == 2
    assert "manifest.json" in capsys.readouterr().err


# ── --config: the step's config.manifest ────────────────────────────────────────


def _config(objects, out, **cfg):
    base = {
        "bucket": "example-bucket",
        "cos_root": "tables/example",
        "datasets": ["sub_a"],
        "out_dir": str(out),
        "workers": 2,
        "limit": 0,
        "tokens_proxy": "documents",
        "data_subdir": "data",
        "append": False,
        "allow_mixed_roots": False,
    }
    base.update(cfg)
    fs = local_fs(objects)
    return cm.main(["--config", json.dumps(base)], open_fs=lambda: fs, sleep=[].append)


def test_config_builds_what_the_options_build(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    assert build(objects, tmp_path / "a") == 0
    assert _config(objects, tmp_path / "b") == 0
    assert read_counts(tmp_path / "a") == read_counts(tmp_path / "b")


@pytest.mark.parametrize(
    "datasets", [["sub_a", "sub_b"], "sub_a, sub_b", "sub_a,sub_b,"]
)
def test_config_datasets_as_a_list_or_a_comma_string(tmp_path, datasets):
    objects = tmp_path / "objects"
    sub_a(objects)
    put(objects, "sub_b/data/w.parquet", 1)
    out = tmp_path / "out"
    assert _config(objects, out, datasets=datasets) == 0
    assert sorted(read_manifest(out)["datasets"]) == ["sub_a", "sub_b"]


def test_config_passes_limit_proxy_subdir_and_flags(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    put(objects, "sub_b/data/w.parquet", 1, root="tables/other")
    out = tmp_path / "out"
    assert _config(objects, out, limit=1, tokens_proxy="size") == 0
    rows = read_counts(out)[1:]
    assert len(rows) == 1 and rows[0][3] == rows[0][1]
    assert (
        _config(
            objects,
            out,
            datasets="sub_b:tables/other",
            tokens_proxy="size",
            limit="1",
            append="true",
            allow_mixed_roots="yes",
        )
        == 0
    )
    assert sorted(read_manifest(out)["datasets"]) == ["sub_a", "sub_b"]


def test_config_flags_off_mean_off(tmp_path, capsys):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    assert _config(objects, out) == 0
    with pytest.raises(SystemExit) as exc:
        _config(objects, out, append="false")
    assert exc.value.code == 2
    assert "--append" in capsys.readouterr().err


@pytest.mark.parametrize(
    "text, needle",
    [
        ("{not json", "not valid JSON"),
        ("[1]", "JSON object"),
        ('{"bucket": "b", "endpoint": "x"}', "unknown key"),
    ],
)
def test_a_bad_config_is_refused(tmp_path, capsys, text, needle):
    with pytest.raises(SystemExit) as exc:
        cm.main(["--config", text], open_fs=lambda: None)
    assert exc.value.code == 2
    assert needle in capsys.readouterr().err


def test_an_empty_bucket_is_refused(tmp_path, capsys):
    objects = tmp_path / "objects"
    sub_a(objects)
    with pytest.raises(SystemExit) as exc:
        _config(objects, tmp_path / "out", bucket="")
    assert exc.value.code == 2
    assert not (tmp_path / "out").exists()


def test_config_argv():
    assert cm.config_argv(
        json.dumps(
            {
                "bucket": "example-bucket",
                "cos_root": " tables/example ",
                "datasets": "a, b",
                "out_dir": "/shared/m",
                "workers": 8,
                "limit": 0,
                "tokens_proxy": None,
                "data_subdir": "",
                "append": "on",
                "allow_mixed_roots": False,
            }
        )
    ) == [
        "--bucket",
        "example-bucket",
        "--cos-root",
        "tables/example",
        "--dataset",
        "a",
        "--dataset",
        "b",
        "--out-dir",
        "/shared/m",
        "--workers",
        "8",
        "--limit",
        "0",
        "--append",
    ]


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
    mix = ("--append", "--allow-mixed-roots")
    assert build(objects, out) == 0
    assert build(objects, out, *mix, datasets=("sub_b:tables/other",)) == 0

    expected = [
        "/sub_a/data/p0/x.parquet",
        "/sub_a/data/p0/y.parquet",
        "/sub_a/data/p1/z.parquet",
        "/sub_b/data/a.parquet",
        "/sub_b/data/q/v.parquet",
    ]
    assert [r[0] for r in read_counts(out)[1:]] == expected
    assert (out / "sub_b").is_dir()

    assert build(objects, out, *mix, datasets=("sub_b:tables/other",)) == 0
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


@pytest.mark.parametrize("root", ["/", "//", " / "])
def test_a_root_that_strips_to_nothing_is_refused(tmp_path, capsys, root):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        build(objects, out, cos_root=root)
    assert exc.value.code == 2
    assert "sub_a" in capsys.readouterr().err
    assert not out.exists()


def test_a_per_dataset_root_that_strips_to_nothing_is_refused(tmp_path, capsys):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        build(objects, out, datasets=("sub_a:/",), cos_root=None)
    assert exc.value.code == 2
    assert "sub_a" in capsys.readouterr().err
    assert not out.exists()


def test_mixed_roots_are_refused_without_the_flag(tmp_path, capsys):
    objects = tmp_path / "objects"
    sub_a(objects)
    put(objects, "sub_b/data/w.parquet", 1, root="tables/other")
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as exc:
        build(objects, out, datasets=("sub_a", "sub_b:tables/other"))
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "sub_b" in err and "tables/other" in err
    assert "single cos_root" in err and "--allow-mixed-roots" in err
    assert not out.exists()
    # Two per-dataset roots that disagree, with no --cos-root, are mixed too.
    with pytest.raises(SystemExit):
        build(
            objects,
            out,
            datasets=("sub_a:tables/example", "sub_b:tables/other"),
            cos_root=None,
        )
    assert not out.exists()


def test_a_per_dataset_root_equal_to_cos_root_is_not_mixed(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    assert build(objects, out, datasets=("sub_a:/tables/example/",)) == 0
    assert len(read_counts(out)) == 4


def test_a_dataset_with_no_shards_fails(tmp_path, capsys):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    assert build(objects, out, datasets=("sub_a", "sub_typo")) == 1
    err = capsys.readouterr().err
    assert "sub_typo" in err
    assert "example-bucket/tables/example/sub_typo/data" in err
    assert "Traceback" not in err
    assert not (out / "meta" / "counts.csv").exists()
    assert not (out / "sub_a").exists()


# ── footer reads ────────────────────────────────────────────────────────────────


class FlakyFS:
    """``local_fs`` whose ``open_input_file`` raises ``OSError`` ``fails`` times
    per object (``fails=None``: always) before it succeeds."""

    def __init__(self, objects, fails=None):
        self._fs = local_fs(objects)
        self.fails = fails
        self.calls: dict[str, int] = {}

    def get_file_info(self, selector):
        return self._fs.get_file_info(selector)

    def open_input_file(self, path):
        n = self.calls[path] = self.calls.get(path, 0) + 1
        if self.fails is None or n <= self.fails:
            raise OSError(f"When reading information for key '{path}': timeout")
        return self._fs.open_input_file(path)


def test_footer_reads_are_retried_with_backoff(tmp_path):
    objects = tmp_path / "objects"
    sub_a(objects)
    out = tmp_path / "out"
    fs, sleeps = FlakyFS(objects, fails=3), []
    assert build(objects, out, fs=fs, sleeps=sleeps) == 0
    assert set(fs.calls.values()) == {4}
    # Three retries per object (3 objects), each doubling from the base delay.
    base = cm.FOOTER_BACKOFF_S
    assert sorted(sleeps) == sorted([base, 2 * base, 4 * base] * 3)
    assert [r[2] for r in read_counts(out)[1:]] == ["2", "3", "4"]


def test_a_footer_that_keeps_failing_stops_the_build(tmp_path, capsys):
    objects = tmp_path / "objects"
    for i in range(40):
        put(objects, f"sub_a/data/s{i:02d}.parquet", 1)
    out = tmp_path / "out"
    fs = FlakyFS(objects)  # every read fails
    # A real (short) sleep so the main thread sees the first failure, and
    # cancels the queue, long before one worker could work through 40 objects.
    import time

    argv = [
        "--bucket",
        "example-bucket",
        "--cos-root",
        "tables/example",
        "--dataset",
        "sub_a",
        "--out-dir",
        str(out),
        "--workers",
        "1",
    ]
    rc_ = cm.main(argv, open_fs=lambda: fs, sleep=lambda s: time.sleep(0.005))
    assert rc_ == 1
    err = capsys.readouterr().err
    lines = [line for line in err.splitlines() if line.strip()]
    assert len(lines) == 1, err
    assert "s3://example-bucket/tables/example/sub_a/data/s00.parquet" in lines[0]
    assert f"after {cm.FOOTER_ATTEMPTS} attempts" in lines[0]
    assert "OSError" in lines[0] and "timeout" in lines[0]
    assert "Traceback" not in err
    assert fs.calls[next(iter(fs.calls))] == cm.FOOTER_ATTEMPTS
    assert len(fs.calls) < 40  # pending reads were cancelled
    assert not (out / "meta" / "counts.csv").exists()


def test_parse_dataset_arg():
    assert cm.parse_dataset_arg("sub_a", "tables/example") == (
        "sub_a",
        "tables/example",
    )
    assert cm.parse_dataset_arg(" sub_b : tables/other ", None) == (
        "sub_b",
        "tables/other",
    )
    assert cm.parse_dataset_arg("sub_c:/tables/x/", None) == ("sub_c", "tables/x")
    assert cm.parse_dataset_arg("sub_d:/", "tables/example") == ("sub_d", None)
    assert cm.parse_dataset_arg("sub_e", "/") == ("sub_e", None)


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
