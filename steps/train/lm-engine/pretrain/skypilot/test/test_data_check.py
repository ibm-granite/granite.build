# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the fail-fast data/tokenizer check.

The point of ``data_check.py`` is that one cheap CPU pod reports *everything*
wrong with the dataset and tokenizer before ``train`` asks for a multi-node GPU
allocation. So the tests pin two things: that each failure mode the restored IBM
dataloader can hit is caught, and that several of them are reported together.

Fixtures are tiny real parquet/arrow files written in ``tmp_path`` (pyarrow is in
the step's venv); the tokenizer is a monkeypatched loader, since ``transformers``
is not a test-time dependency of the step.
"""

import copy
import json
import pathlib
import subprocess
import sys

import data_check as dc  # conftest.py puts src/ on sys.path
import pytest
import render_config as rc

pa = pytest.importorskip("pyarrow")

BASE = rc.DEFAULT_KNOBS

_SRC = pathlib.Path(__file__).resolve().parent.parent / "src" / "data_check.py"


# ── fixtures ────────────────────────────────────────────────────────────────────


class FakeTokenizer:
    """Enough of a ``transformers`` tokenizer for the three id asserts."""

    def __init__(self, bos=100257, eos=100257, pad=100256, vocab=100352):
        self.bos_token_id = bos
        self.eos_token_id = eos
        self.pad_token_id = pad
        self._vocab = vocab

    def __len__(self):
        return self._vocab


def write_parquet(path, columns=("contents",), rows=2):
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({name: ["hello world"] * rows for name in columns})
    pq.write_table(table, path)
    return path


def write_arrow(path, columns=("tokens",), rows=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table({name: [[1, 2, 3]] * rows for name in columns})
    with pa.OSFile(str(path), "wb") as sink:
        with pa.ipc.new_file(sink, table.schema) as writer:
            writer.write_table(table)
    return path


def parquet_tree(root, subs=("sub_a", "sub_b"), columns=("contents",)):
    """``dataset_path`` as the loader expects it: subfolders of shard files."""
    for sub in subs:
        write_parquet(root / sub / "shard-0000.parquet", columns=columns)
    return root


def knobs(root=None, **over):
    k = copy.deepcopy(BASE)
    if root is not None:
        k["dataset_path"] = str(root)
    k["tokenizer_name"] = over.pop("tokenizer_name", "/TOKENIZER")
    k.update(over)
    return k


def errs(root=None, tokenizer=None, **over):
    loader = (lambda name: tokenizer) if tokenizer is not None else _ok_loader
    return dc.check(knobs(root, **over), load_tokenizer=loader)


def _ok_loader(name):
    return FakeTokenizer()


# ── happy path ──────────────────────────────────────────────────────────────────


def test_hf_parquet_tree_ok(tmp_path):
    assert errs(parquet_tree(tmp_path)) == []


def test_arrow_tree_ok(tmp_path):
    root = tmp_path / "ds"
    write_arrow(root / "sub_a" / "shard-0000.arrow")
    assert errs(root, file_type="arrow", col_name="tokens") == []


def test_shards_may_be_nested_deeper(tmp_path):
    # StreamingDocDataset.setup() walks the sub-dataset recursively.
    root = tmp_path / "ds"
    write_parquet(root / "sub_a" / "part-0" / "shard-0000.parquet")
    assert errs(root) == []


def test_meta_folder_is_not_a_sub_dataset(tmp_path):
    # SamplingDataset's auto-discovery skips any entry whose name holds "meta".
    root = parquet_tree(tmp_path, subs=("sub_a",))
    (root / "meta").mkdir()
    (root / "meta" / "counts.csv").write_text("dataset/filename,tokens\n")
    assert errs(root) == []


def test_loose_files_at_the_top_are_not_sub_datasets(tmp_path):
    root = parquet_tree(tmp_path, subs=("sub_a",))
    write_parquet(root / "stray.parquet")
    assert errs(root) == []


# ── dataset_path ────────────────────────────────────────────────────────────────


def test_dataset_path_unset(tmp_path):
    # DEFAULT_KNOBS ships "" and render_config.validate does not reject it.
    found = errs(None)
    assert any("dataset_path" in e and "not set" in e for e in found)
    assert not any("Traceback" in e for e in found)


def test_dataset_path_missing(tmp_path):
    assert any("does not exist" in e for e in errs(tmp_path / "nope"))


def test_dataset_path_is_a_file(tmp_path):
    path = tmp_path / "file"
    path.write_text("x")
    assert any("dataset_path" in e for e in errs(path))


def test_dataset_path_empty_directory(tmp_path):
    assert any("no sub-dataset" in e for e in errs(tmp_path))


def test_dataset_path_only_meta(tmp_path):
    (tmp_path / "meta").mkdir()
    assert any("no sub-dataset" in e for e in errs(tmp_path))


# ── sub_datasets / weights ──────────────────────────────────────────────────────


def test_named_sub_datasets_ok(tmp_path):
    root = parquet_tree(tmp_path)
    assert errs(root, sub_datasets=["sub_a", "sub_b"]) == []


def test_typoed_sub_dataset_rejected(tmp_path):
    root = parquet_tree(tmp_path)
    found = errs(root, sub_datasets=["sub_a", "sub_c"])
    # One error, naming the typo: sub_a is fine and is not re-checked as missing.
    assert len(found) == 1
    assert "not found" in found[0] and "'sub_c'" in found[0]


def test_sub_datasets_accepts_csv_string(tmp_path):
    # parse_data_args() splits a comma-separated string.
    root = parquet_tree(tmp_path)
    assert errs(root, sub_datasets="sub_a, sub_b") == []
    assert any("sub_c" in e for e in errs(root, sub_datasets="sub_a,sub_c"))


def test_weights_length_must_match_named_sub_datasets(tmp_path):
    root = parquet_tree(tmp_path)
    found = errs(root, sub_datasets=["sub_a", "sub_b"], weights=[1])
    assert any("weights" in e for e in found)


def test_weights_length_must_match_discovered_sub_datasets(tmp_path):
    root = parquet_tree(tmp_path)  # two subfolders
    assert any("weights" in e for e in errs(root, weights=[1, 2, 3]))
    assert errs(root, weights=[1, 2]) == []


def test_weights_must_be_positive(tmp_path):
    root = parquet_tree(tmp_path)
    assert any("positive" in e for e in errs(root, weights=[1, 0]))
    assert any("positive" in e for e in errs(root, weights=[1, -1]))


def test_non_numeric_weight_rejected(tmp_path):
    root = parquet_tree(tmp_path)
    found = errs(root, weights=["1", "lots"])
    assert any("weights" in e for e in found)


# ── shard files ─────────────────────────────────────────────────────────────────


def test_sub_dataset_without_matching_files(tmp_path):
    root = parquet_tree(tmp_path, subs=("sub_a",))
    (root / "sub_b").mkdir()
    found = errs(root)
    assert any("sub_b" in e and "parquet" in e for e in found)


def test_every_sub_dataset_is_checked(tmp_path):
    root = parquet_tree(tmp_path, subs=("sub_a",))
    (root / "sub_b").mkdir()
    (root / "sub_c").mkdir()
    found = errs(root)
    assert any("sub_b" in e for e in found)
    assert any("sub_c" in e for e in found)


def test_arrow_files_do_not_satisfy_hf_parquet(tmp_path):
    root = tmp_path / "ds"
    write_arrow(root / "sub_a" / "shard-0000.arrow")
    assert any("parquet" in e for e in errs(root))


def test_parquet_files_do_not_satisfy_arrow(tmp_path):
    root = parquet_tree(tmp_path, subs=("sub_a",))
    found = errs(root, file_type="arrow", col_name="tokens")
    assert any("arrow" in e for e in found)


def test_bad_file_type(tmp_path):
    root = parquet_tree(tmp_path)
    assert any("file_type" in e for e in errs(root, file_type="jsonl"))


# ── column ──────────────────────────────────────────────────────────────────────


def test_missing_column_in_arrow(tmp_path):
    root = tmp_path / "ds"
    write_arrow(root / "sub_a" / "shard-0000.arrow", columns=("input_ids",))
    found = errs(root, file_type="arrow", col_name="tokens")
    assert any("tokens" in e and "input_ids" in e for e in found)


def test_column_among_several_is_ok(tmp_path):
    root = tmp_path / "ds"
    write_arrow(root / "sub_a" / "s.arrow", columns=("tokens", "doc_id"))
    assert errs(root, file_type="arrow", col_name="tokens") == []


def test_column_as_the_only_column_is_ok(tmp_path):
    root = tmp_path / "ds"
    write_arrow(root / "sub_a" / "s.arrow", columns=("tokens",))
    assert errs(root, file_type="arrow", col_name="tokens") == []


def test_missing_column_in_parquet(tmp_path):
    root = parquet_tree(tmp_path, subs=("sub_a",), columns=("text",))
    found = errs(root, col_name="contents")
    assert any("contents" in e for e in found)


def test_parquet_needs_exactly_one_legal_field(tmp_path):
    # ParquetHandler.open() asserts len({text,content,contents} & columns) == 1.
    root = parquet_tree(tmp_path, subs=("sub_a",), columns=("contents", "text"))
    found = errs(root, col_name="contents")
    assert any("contents" in e and "text" in e for e in found)


def test_parquet_col_name_outside_the_legal_fields(tmp_path):
    # ParquetHandler ignores col_name and reads the legal field it finds, so a
    # col_name of its own would silently train on a different column.
    root = parquet_tree(tmp_path, subs=("sub_a",), columns=("body", "text"))
    found = errs(root, col_name="body")
    assert any("body" in e for e in found)


def test_unreadable_shard_file(tmp_path):
    root = tmp_path / "ds"
    bad = root / "sub_a" / "shard-0000.parquet"
    bad.parent.mkdir(parents=True)
    bad.write_text("not parquet at all")
    found = errs(root)
    assert any("shard-0000.parquet" in e for e in found)
    assert not any("Traceback" in e for e in found)


# ── tokenizer ───────────────────────────────────────────────────────────────────


def test_tokenizer_unset(tmp_path):
    root = parquet_tree(tmp_path)
    found = dc.check({**knobs(root), "tokenizer_name": ""}, load_tokenizer=_ok_loader)
    assert any("tokenizer_name" in e and "not set" in e for e in found)


def test_tokenizer_does_not_load(tmp_path):
    root = parquet_tree(tmp_path)

    def boom(name):
        raise OSError(f"can't load tokenizer for {name!r}")

    found = dc.check(knobs(root), load_tokenizer=boom)
    assert any("tokenizer" in e and "/TOKENIZER" in e for e in found)
    assert not any("Traceback" in e for e in found)


def test_eos_mismatch(tmp_path):
    root = parquet_tree(tmp_path)
    found = errs(root, tokenizer=FakeTokenizer(eos=2))
    assert any("eos_token_id" in e for e in found)


def test_bos_mismatch(tmp_path):
    root = parquet_tree(tmp_path)
    assert any("bos_token_id" in e for e in errs(root, tokenizer=FakeTokenizer(bos=1)))


def test_pad_mismatch(tmp_path):
    root = parquet_tree(tmp_path)
    assert any("pad_token_id" in e for e in errs(root, tokenizer=FakeTokenizer(pad=0)))


def test_pad_none_on_the_tokenizer_is_not_a_failure(tmp_path):
    # model_wrapper/base.py guards each assert with `is not None` on the
    # tokenizer side, so a tokenizer without a pad token never trips it.
    root = parquet_tree(tmp_path)
    assert errs(root, tokenizer=FakeTokenizer(pad=None)) == []


def test_pad_none_on_both_sides_is_not_a_failure(tmp_path):
    root = parquet_tree(tmp_path)
    assert errs(root, tokenizer=FakeTokenizer(pad=None), pad_token_id=None) == []


def test_tokenizer_id_set_but_knob_null_is_a_failure(tmp_path):
    # The config would carry null and the assert compares against it.
    root = parquet_tree(tmp_path)
    found = errs(root, tokenizer=FakeTokenizer(pad=100256), pad_token_id=None)
    assert any("pad_token_id" in e for e in found)


def test_all_three_ids_reported_together(tmp_path):
    root = parquet_tree(tmp_path)
    found = errs(root, tokenizer=FakeTokenizer(bos=1, eos=2, pad=3))
    assert len([e for e in found if "token_id" in e]) == 3


# ── vocab ───────────────────────────────────────────────────────────────────────


def test_vocab_equal_to_vocab_size_is_allowed(tmp_path):
    root = parquet_tree(tmp_path)
    assert errs(root, tokenizer=FakeTokenizer(vocab=100352)) == []


def test_vocab_one_over_vocab_size_rejected(tmp_path):
    root = parquet_tree(tmp_path)
    found = errs(root, tokenizer=FakeTokenizer(vocab=100353))
    assert any("vocab" in e for e in found)


def test_vocab_under_vocab_size_is_allowed(tmp_path):
    root = parquet_tree(tmp_path)
    assert errs(root, tokenizer=FakeTokenizer(vocab=50000)) == []


def test_vocab_from_vocab_size_attribute(tmp_path):
    class NoLen:
        bos_token_id = 100257
        eos_token_id = 100257
        pad_token_id = 100256
        vocab_size = 100353

    root = parquet_tree(tmp_path)
    assert any("vocab" in e for e in errs(root, tokenizer=NoLen()))


# ── reporting everything at once ────────────────────────────────────────────────


def test_every_failure_is_reported(tmp_path):
    root = parquet_tree(tmp_path, subs=("sub_a",), columns=("text",))
    (root / "sub_b").mkdir()
    found = errs(
        root,
        sub_datasets=["sub_a", "sub_b", "sub_z"],
        weights=[1],
        col_name="contents",
        tokenizer=FakeTokenizer(eos=7, vocab=999999),
    )
    for needle in ("sub_z", "sub_b", "weights", "contents", "eos_token_id", "vocab"):
        assert any(needle in e for e in found), (needle, found)


# ── COS mode ────────────────────────────────────────────────────────────────────
#
# With cos_stream on, dataset_path is a manifest: meta/counts*.csv plus one empty
# folder per sub-dataset. Patch 0005's COSParquetHandler maps the placeholder
# <dataset_path>/<sub>/<rel> to the object <bucket>/<cos_root>/<sub>/<rel>.


class FakeS3:
    """Serves <bucket>/<key> from a local dir; raises like pyarrow for a denied read."""

    def __init__(self, root, deny=False):
        self.root, self.deny, self.opened = pathlib.Path(root), deny, []

    def open_input_file(self, path):
        self.opened.append(path)
        if self.deny:
            raise OSError("AWS Error ACCESS_DENIED during HeadObject operation")
        return pa.OSFile(str(self.root / path), "rb")


def cos_manifest(root, rows, counts="counts.csv"):
    for name in {r.split("/")[1] for r in rows}:
        (root / name).mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    lines = ["dataset/filename,size,documents,tokens"] + [f"{r},10,2,2" for r in rows]
    (root / "meta" / counts).write_text("\n".join(lines) + "\n")
    return root


def cos_knobs(manifest, **over):
    cos = {
        "file_type": "hf_parquet",
        "col_name": "contents",
        "cos_stream": True,
        "cos_bucket": "example-bucket",
        "cos_root": "tables/example",
    }
    return knobs(manifest, **{**cos, **over})


def put(objects, key, columns=("contents",)):
    return write_parquet(
        objects / "example-bucket" / "tables/example" / key, columns=columns
    )


ROWS = [
    "/sub_a/data/x.parquet",
    "/sub_a/data/y.parquet",
    "/sub_b/data/z.parquet",
]


def test_cos_manifest_with_readable_footers_ok(tmp_path):
    manifest = cos_manifest(tmp_path / "manifest", ROWS)
    objects = tmp_path / "objects"
    for row in ROWS:
        put(objects, row.lstrip("/"))
    fs = FakeS3(objects)
    assert dc.check_data(cos_knobs(manifest), open_fs=lambda: fs) == []
    # The first sorted shard of each sub-dataset, keyed as _cos_key() keys it.
    assert fs.opened == [
        "example-bucket/tables/example/sub_a/data/x.parquet",
        "example-bucket/tables/example/sub_b/data/z.parquet",
    ]


def test_cos_mode_needs_no_shard_files(tmp_path):
    manifest = cos_manifest(tmp_path / "manifest", ROWS)
    assert not any(p.is_file() for p in (manifest / "sub_a").rglob("*"))
    assert not any(p.is_file() for p in (manifest / "sub_b").rglob("*"))
    objects = tmp_path / "objects"
    for row in ROWS:
        put(objects, row.lstrip("/"))
    assert dc.check_data(cos_knobs(manifest), open_fs=lambda: FakeS3(objects)) == []


def test_cos_leading_slash_in_cos_root_is_stripped(tmp_path):
    # COSParquetHandler strips "/" off cos_root before building the key.
    manifest = cos_manifest(tmp_path / "manifest", ROWS[:1])
    objects = tmp_path / "objects"
    put(objects, "sub_a/data/x.parquet")
    fs = FakeS3(objects)
    k = cos_knobs(manifest, cos_root="/tables/example/")
    assert dc.check_data(k, open_fs=lambda: fs) == []
    assert fs.opened == ["example-bucket/tables/example/sub_a/data/x.parquet"]


def test_cos_missing_counts_csv(tmp_path):
    manifest = tmp_path / "manifest"
    (manifest / "sub_a").mkdir(parents=True)
    found = dc.check_data(cos_knobs(manifest), open_fs=lambda: FakeS3(tmp_path))
    assert len(found) == 1, found
    assert "counts" in found[0] and str(manifest) in found[0]


def test_cos_counts_mix_csv_is_accepted(tmp_path):
    # setup() takes any meta/ entry whose name holds "counts" and "csv".
    manifest = cos_manifest(tmp_path / "manifest", ROWS, counts="counts_mix.csv")
    objects = tmp_path / "objects"
    for row in ROWS:
        put(objects, row.lstrip("/"))
    assert dc.check_data(cos_knobs(manifest), open_fs=lambda: FakeS3(objects)) == []


def test_cos_two_counts_csvs_are_ambiguous(tmp_path):
    # setup() reads whichever one os.listdir() returns first.
    manifest = cos_manifest(tmp_path / "manifest", ROWS)
    cos_manifest(manifest, ROWS, counts="counts_mix.csv")
    found = dc.check_data(cos_knobs(manifest), open_fs=lambda: FakeS3(tmp_path))
    assert any("counts.csv" in e and "counts_mix.csv" in e for e in found), found


def test_cos_counts_csv_needs_size_and_documents(tmp_path):
    manifest = tmp_path / "manifest"
    (manifest / "sub_a").mkdir(parents=True)
    (manifest / "meta").mkdir()
    (manifest / "meta" / "counts.csv").write_text(
        "dataset/filename,tokens\n/sub_a/data/x.parquet,2\n"
    )
    objects = tmp_path / "objects"
    put(objects, "sub_a/data/x.parquet")
    found = dc.check_data(cos_knobs(manifest), open_fs=lambda: FakeS3(objects))
    assert any("size" in e and "documents" in e for e in found), found


def _manifest_without_tokens(tmp_path):
    manifest = tmp_path / "manifest"
    (manifest / "sub_a").mkdir(parents=True)
    (manifest / "meta").mkdir()
    (manifest / "meta" / "counts.csv").write_text(
        "dataset/filename,size,documents\n/sub_a/data/x.parquet,10,2\n"
    )
    objects = tmp_path / "objects"
    put(objects, "sub_a/data/x.parquet")
    return manifest, objects


def test_cos_counts_csv_needs_tokens_when_weights_are_unset(tmp_path):
    # get_datasets_weights() sums int(row["tokens"]) per sub-dataset then.
    manifest, objects = _manifest_without_tokens(tmp_path)
    found = dc.check_data(cos_knobs(manifest), open_fs=lambda: FakeS3(objects))
    assert len(found) == 1, found
    assert "'tokens'" in found[0] and "weights" in found[0]


def test_cos_counts_csv_without_tokens_is_fine_with_weights(tmp_path):
    manifest, objects = _manifest_without_tokens(tmp_path)
    found = dc.check_data(
        cos_knobs(manifest, weights="1"), open_fs=lambda: FakeS3(objects)
    )
    assert found == []


def test_main_reports_the_cos_objects_it_read(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dc, "load_tokenizer", _ok_loader)
    manifest = cos_manifest(tmp_path / "manifest", ROWS)
    objects = tmp_path / "objects"
    for row in ROWS:
        put(objects, row.lstrip("/"))
    monkeypatch.setattr(dc, "open_cos_fs", lambda: FakeS3(objects))
    assert dc.main(["--knobs", json.dumps(cos_knobs(manifest))]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"data-check: warning: {manifest} has no meta/manifest.json; bucket and "
        "root not verified (rebuild with the manifest phase)",
        "data-check: cos ok s3://example-bucket/tables/example/sub_a/data/x.parquet "
        "(1 columns)",
        "data-check: cos ok s3://example-bucket/tables/example/sub_b/data/z.parquet "
        "(1 columns)",
        "data-check: ok",
    ]


def test_cos_report_skips_objects_with_errors(tmp_path):
    manifest = cos_manifest(tmp_path / "manifest", ROWS[:1])
    objects = tmp_path / "objects"
    put(objects, "sub_a/data/x.parquet", columns=("text",))
    report = []
    found = dc.check_data(
        cos_knobs(manifest), open_fs=lambda: FakeS3(objects), report=report
    )
    assert found
    assert not any(line.startswith("cos ok") for line in report), report


def test_cos_sub_dataset_without_rows(tmp_path):
    manifest = cos_manifest(tmp_path / "manifest", ROWS[:2])
    (manifest / "sub_b").mkdir()
    objects = tmp_path / "objects"
    put(objects, "sub_a/data/x.parquet")
    found = dc.check_data(
        cos_knobs(manifest, sub_datasets="sub_a,sub_b"),
        open_fs=lambda: FakeS3(objects),
    )
    assert len(found) == 1, found
    assert "sub_b" in found[0]


def test_cos_object_without_the_column(tmp_path):
    manifest = cos_manifest(tmp_path / "manifest", ROWS[:1])
    objects = tmp_path / "objects"
    put(objects, "sub_a/data/x.parquet", columns=("text",))
    found = dc.check_data(cos_knobs(manifest), open_fs=lambda: FakeS3(objects))
    assert any("contents" in e and "s3://" in e for e in found), found


def test_cos_access_denied(tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "s3cr3t-value")
    monkeypatch.setenv("AWS_ENDPOINT_URL", "https://s3.example.invalid")
    manifest = cos_manifest(tmp_path / "manifest", ROWS[:1])
    found = dc.check_data(
        cos_knobs(manifest), open_fs=lambda: FakeS3(tmp_path, deny=True)
    )
    assert len(found) == 1, found
    assert "s3://example-bucket/tables/example/sub_a/data/x.parquet" in found[0]
    assert "ACCESS_DENIED" in found[0]
    assert "s3.example.invalid" in found[0]
    assert not any("s3cr3t-value" in e for e in found)


def test_cos_credential_value_is_redacted_from_errors(tmp_path, monkeypatch):
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "s3cr3t-value")

    def leaky():
        raise ValueError("bad secret s3cr3t-value")

    manifest = cos_manifest(tmp_path / "manifest", ROWS[:1])
    found = dc.check_data(cos_knobs(manifest), open_fs=leaky)
    assert len(found) == 1, found
    assert "s3cr3t-value" not in found[0]


def test_cos_real_open_fs_without_endpoint(tmp_path, monkeypatch):
    pytest.importorskip("pyarrow.fs")
    monkeypatch.delenv("AWS_ENDPOINT_URL", raising=False)
    manifest = cos_manifest(tmp_path / "manifest", ROWS)
    found = dc.check_data(cos_knobs(manifest))
    assert len(found) == 1, found
    assert "AWS_ENDPOINT_URL" in found[0]


@pytest.mark.parametrize(
    "key, value",
    [
        *[("cos_bucket", v) for v in ("", None, "null")],
        # The handler strips "/" off cos_root, so "/" is an empty root too.
        *[("cos_root", v) for v in ("", None, "null", "/")],
    ],
)
def test_cos_empty_bucket_or_root(tmp_path, key, value):
    manifest = cos_manifest(tmp_path / "manifest", ROWS)
    fs = FakeS3(tmp_path)
    found = dc.check_data(cos_knobs(manifest, **{key: value}), open_fs=lambda: fs)
    assert len(found) == 1, found
    assert key in found[0]
    assert fs.opened == []


def test_cos_stream_needs_hf_parquet(tmp_path):
    manifest = cos_manifest(tmp_path / "manifest", ROWS)
    found = dc.check_data(
        cos_knobs(manifest, file_type="arrow", col_name="tokens"),
        open_fs=lambda: FakeS3(tmp_path),
    )
    assert any("hf_parquet" in e for e in found), found


@pytest.mark.parametrize("flag", [True, "true", "1", "yes"])
def test_cos_stream_flag_spellings(tmp_path, flag):
    manifest = cos_manifest(tmp_path / "manifest", ROWS[:1])
    objects = tmp_path / "objects"
    put(objects, "sub_a/data/x.parquet")
    fs = FakeS3(objects)
    assert dc.check_data(cos_knobs(manifest, cos_stream=flag), open_fs=lambda: fs) == []
    assert fs.opened


@pytest.mark.parametrize("flag", [False, "false", "", None])
def test_cos_stream_off_walks_shard_files(tmp_path, flag):
    root = parquet_tree(tmp_path)

    def never():
        raise AssertionError("open_fs must not be called with streaming off")

    assert dc.check_data(knobs(root, cos_stream=flag), open_fs=never) == []


def test_check_passes_open_fs_through(tmp_path):
    manifest = cos_manifest(tmp_path / "manifest", ROWS[:1])
    objects = tmp_path / "objects"
    put(objects, "sub_a/data/x.parquet")
    fs = FakeS3(objects)
    found = dc.check(cos_knobs(manifest), load_tokenizer=_ok_loader, open_fs=lambda: fs)
    assert found == []
    assert fs.opened


# ── COS mode: meta/manifest.json ───────────────────────────────────────────────
#
# cos_manifest.py records where the rows came from; a manifest built from another
# bucket or root would have lm-engine fetch keys that were never listed.


def manifest_json(manifest, **over):
    """A format-1 meta/manifest.json for ROWS' two sub-datasets."""
    data = {
        "format": 1,
        "bucket": "example-bucket",
        "cos_root": "tables/example",
        "data_subdir": "data",
        "tokens_proxy": "documents",
        "limit": 0,
        "datasets": {
            "sub_a": {"root": "tables/example", "shards": 2, "bytes": 20},
            "sub_b": {"root": "tables/example", "shards": 1, "bytes": 10},
        },
        "created_at": "2026-01-01T00:00:00Z",
        "builder": "test",
        **over,
    }
    (manifest / "meta" / "manifest.json").write_text(json.dumps(data))
    return manifest


def _cos_world(tmp_path):
    manifest = cos_manifest(tmp_path / "manifest", ROWS)
    objects = tmp_path / "objects"
    for row in ROWS:
        put(objects, row.lstrip("/"))
    return manifest, FakeS3(objects)


def _check(manifest, fs, **over):
    report = []
    found = dc.check_data(
        cos_knobs(manifest, **over), open_fs=lambda: fs, report=report
    )
    return found, report


def test_a_matching_manifest_json_is_reported(tmp_path):
    manifest, fs = _cos_world(tmp_path)
    manifest_json(manifest)
    found, report = _check(manifest, fs)
    assert found == []
    assert report[0] == "manifest s3://example-bucket/tables/example (3 shards)"
    assert not any(line.startswith("warning:") for line in report)
    assert fs.opened  # the footers are still read


def test_a_probe_manifest_says_so(tmp_path):
    manifest, fs = _cos_world(tmp_path)
    manifest_json(manifest, limit=50)
    found, report = _check(manifest, fs)
    assert found == []
    assert report[0] == (
        "manifest s3://example-bucket/tables/example "
        "(3 shards, probe: first 50 per dataset)"
    )


def test_no_manifest_json_warns_and_goes_on(tmp_path):
    manifest, fs = _cos_world(tmp_path)
    found, report = _check(manifest, fs)
    assert found == []
    assert report[0] == (
        f"warning: {manifest} has no meta/manifest.json; bucket and root not "
        "verified (rebuild with the manifest phase)"
    )
    assert fs.opened


def test_a_manifest_from_another_bucket_is_refused(tmp_path):
    manifest, fs = _cos_world(tmp_path)
    manifest_json(manifest, bucket="other-bucket")
    found, report = _check(manifest, fs)
    assert len(found) == 1, found
    assert "other-bucket" in found[0] and "example-bucket" in found[0]
    assert fs.opened == [] and report == []


def test_a_manifest_from_another_root_is_refused(tmp_path):
    manifest, fs = _cos_world(tmp_path)
    manifest_json(manifest, cos_root="tables/other")
    found, _ = _check(manifest, fs)
    assert len(found) == 1, found
    assert "tables/other" in found[0] and "cos_root" in found[0]
    assert fs.opened == []


def test_roots_are_compared_stripped_of_slashes(tmp_path):
    manifest, fs = _cos_world(tmp_path)
    manifest_json(manifest, cos_root="/tables/example/")
    found, _ = _check(manifest, fs, cos_root="tables/example/")
    assert found == []


def test_a_sub_dataset_the_manifest_does_not_list_is_refused(tmp_path):
    manifest, fs = _cos_world(tmp_path)
    manifest_json(manifest, datasets={"sub_a": {"root": "tables/example", "shards": 2}})
    found, _ = _check(manifest, fs)
    assert len(found) == 1, found
    assert "sub_b" in found[0] and "manifest.json" in found[0]


def test_bucket_root_and_datasets_are_all_reported(tmp_path):
    manifest, fs = _cos_world(tmp_path)
    manifest_json(manifest, bucket="b2", cos_root="r2", datasets={})
    found, _ = _check(manifest, fs)
    assert len(found) == 3, found


@pytest.mark.parametrize("fmt", [2, 0, None, "1"])
def test_an_unknown_manifest_format_is_refused(tmp_path, fmt):
    manifest, fs = _cos_world(tmp_path)
    manifest_json(manifest, format=fmt)
    found, _ = _check(manifest, fs)
    assert len(found) == 1, found
    assert "format" in found[0]
    assert fs.opened == []


@pytest.mark.parametrize("text", ["{not json", "[1, 2]", ""])
def test_a_malformed_manifest_json_is_refused(tmp_path, text):
    manifest, fs = _cos_world(tmp_path)
    (manifest / "meta" / "manifest.json").write_text(text)
    found, _ = _check(manifest, fs)
    assert len(found) == 1, found
    assert "manifest.json" in found[0]
    assert fs.opened == []


def test_a_manifest_without_datasets_is_refused(tmp_path):
    manifest, fs = _cos_world(tmp_path)
    manifest_json(manifest, datasets=["sub_a", "sub_b"])
    found, _ = _check(manifest, fs)
    assert len(found) == 1 and "datasets" in found[0], found


def test_main_prints_the_manifest_line_first(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dc, "load_tokenizer", _ok_loader)
    manifest, fs = _cos_world(tmp_path)
    manifest_json(manifest, limit=5)
    monkeypatch.setattr(dc, "open_cos_fs", lambda: fs)
    assert dc.main(["--knobs", json.dumps(cos_knobs(manifest))]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == (
        "data-check: manifest s3://example-bucket/tables/example "
        "(3 shards, probe: first 5 per dataset)"
    )
    assert out[-1] == "data-check: ok"


def test_main_prints_errors_for_a_mismatched_manifest(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dc, "load_tokenizer", _ok_loader)
    manifest, fs = _cos_world(tmp_path)
    manifest_json(manifest, bucket="other-bucket")
    monkeypatch.setattr(dc, "open_cos_fs", lambda: fs)
    assert dc.main(["--knobs", json.dumps(cos_knobs(manifest))]) == 1
    captured = capsys.readouterr()
    assert "error: " in captured.err and "other-bucket" in captured.err
    assert "data-check: ok" not in captured.out


# ── CLI ─────────────────────────────────────────────────────────────────────────


def _cli(*args, python_isolated=True):
    cmd = [sys.executable]
    if python_isolated:
        cmd.append("-I")
    return subprocess.run(
        [*cmd, str(_SRC), *args], capture_output=True, text=True, timeout=120
    )


def test_cli_help_needs_no_heavy_imports():
    # transformers and pyarrow are imported inside the functions that need them,
    # so the module is importable (and --help works) without either.
    result = _cli("--help")
    assert result.returncode == 0, result.stderr
    assert "--knobs" in result.stdout


def test_module_imports_without_transformers_or_pyarrow():
    code = (
        "import sys, importlib;"
        "sys.modules['pyarrow'] = None;"
        "sys.modules['transformers'] = None;"
        f"sys.path.insert(0, {str(_SRC.parent)!r});"
        "importlib.import_module('data_check')"
    )
    result = subprocess.run(
        [sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 0, result.stderr


def test_main_ok(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dc, "load_tokenizer", _ok_loader)
    root = parquet_tree(tmp_path)
    assert dc.main(["--knobs", json.dumps(knobs(root))]) == 0
    assert "data-check: ok" in capsys.readouterr().out


def test_main_reports_and_exits_nonzero(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(dc, "load_tokenizer", _ok_loader)
    assert dc.main(["--knobs", json.dumps(knobs(tmp_path / "nope"))]) == 1
    captured = capsys.readouterr()
    assert "does not exist" in captured.err
    assert "ok" not in captured.out


def test_cli_rejects_bad_json():
    result = _cli("--knobs", "{not json")
    assert result.returncode != 0
    assert "Traceback" not in result.stderr
