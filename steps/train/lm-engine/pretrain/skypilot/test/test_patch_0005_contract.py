# SPDX-License-Identifier: Apache-2.0

"""Pin the lines of lm-engine patch 0005 that ``data_check`` and ``cos_manifest`` mirror.

Both scripts re-implement a few rules of patch 0005's ``COSParquetHandler`` and
of ``StreamingDocDataset.setup()``'s ``LME_COS_STREAM`` branch: how a placeholder
path becomes an object key, how ``cos_root`` is stripped, which ``meta/`` entry is
the counts CSV, how a row's ``dataset/filename`` is sliced into a shard name, and
how the S3 filesystem is built. Nothing ties the copies together at run time, so
this test reads the patch text and fails if any of those lines changed. When it
fails, re-check data_check.py and cos_manifest.py against the new patch, then
update the lines below.
"""

import pathlib

import pytest

_PATCH = (
    pathlib.Path(__file__).resolve().parents[3]
    / "patches"
    / "0005-cos-streaming-parquet-handler.patch"
)

#: (what it is, the exact line as the patch adds it, leading whitespace ignored)
_MIRRORED = [
    ("cos_root strip", 'self.cos_root = cos_root.strip("/")'),
    ("local_root strip", 'self.local_root = local_root.rstrip("/")'),
    ("_cos_key relpath", "rel = os.path.relpath(path, self.local_root)"),
    ("_cos_key key", 'return rel, f"{self.cos_root}/{rel}"'),
    (
        "object path",
        'with self._s3().open_input_file(f"{self.bucket}/{key}") as s,'
        ' open(tmp, "wb") as d:',
    ),
    (
        "counts CSV selection",
        '_cf = [x for x in os.listdir(_meta) if "counts" in x and "csv" in x]'
        " if os.path.exists(_meta) else []",
    ),
    ("COS branch switch", 'if os.environ.get("LME_COS_STREAM", "") == "1":'),
    ("row filename column", '_fp = _row["dataset/filename"]'),
    ("rfind slice", '_p = _fp.rfind("/" + dataset + "/")'),
    ("shard name", "shards.append(_fp[_p + len(dataset) + 2 :])"),
    ("shard sort", "shards = sorted(set(shards))"),
    (
        "_s3 endpoint",
        'ep = os.environ["AWS_ENDPOINT_URL"].replace("https://", "")'
        '.replace("http://", "")',
    ),
    ("_s3 region", 'region=os.environ.get("AWS_REGION", "us-east"),'),
    ("_s3 scheme", 'scheme="https",'),
]


def _added_lines() -> set[str]:
    return {
        line[1:].strip()
        for line in _PATCH.read_text().splitlines()
        if line.startswith("+") and not line.startswith("+++")
    }


@pytest.mark.parametrize("what,line", _MIRRORED, ids=[w for w, _ in _MIRRORED])
def test_patch_0005_changed_recheck_data_check_and_cos_manifest_key_rules(what, line):
    assert line in _added_lines(), (
        f"patch 0005 changed: re-check data_check/cos_manifest key rules "
        f"({what}: {line!r} is no longer in {_PATCH.name})"
    )
