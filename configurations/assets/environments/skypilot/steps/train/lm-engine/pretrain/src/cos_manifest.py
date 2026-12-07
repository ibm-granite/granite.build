# SPDX-License-Identifier: Apache-2.0

"""Build the COS-streaming manifest that lm-engine's loader reads as its corpus.

Under ``LME_COS_STREAM=1`` (lm-engine patch 0005) ``dataset_path`` is not a
tree of shard files but a *manifest*::

  <out-dir>/<dataset>/        one empty folder per sub-dataset
  <out-dir>/meta/counts.csv   dataset/filename,size,documents,tokens
                              one row per shard, for every dataset

``StreamingDocDataset.setup()`` takes shard names, sizes and document counts from
``counts.csv`` and opens nothing; ``COSParquetHandler`` then fetches
``<bucket>/<cos_root>/<dataset>/<rel>`` from COS when a shard is read. The step's
``data_check.py`` validates exactly this layout in its COS mode. The manifest is
tens of MB however large the corpus; the parquet itself never leaves COS.

Each ``dataset/filename`` is written ``/<dataset>/<rel>`` (leading slash), so the
loader's ``rfind("/<dataset>/")`` yields ``<rel>``, the shard's path under the
dataset's folder, and ``SamplingDataset.get_datasets_weights`` can bucket rows
per dataset. Building it lists the objects and reads one parquet *footer* per
shard (for the row count); no shard body is downloaded.

Pass ``--dataset`` repeatedly for a mix: all datasets become sibling folders of
one ``--out-dir`` and share one ``counts.csv``. ``NAME:COS_ROOT`` gives a dataset
its own parent prefix (COS prefixes hold no ``:``). Note that
``COSParquetHandler`` fetches every shard under the single ``cos_root`` knob, so
a dataset whose root differs from the run's ``cos_root`` is listed but not
fetchable by the patched loader as it stands. An existing
``meta/counts.csv`` is never truncated: pass ``--append`` to merge into it
(rows de-duplicated by ``dataset/filename``, the new listing winning), or use a
fresh ``--out-dir``.

Run once per corpus, outside the recipe, where the ``AWS_ENDPOINT_URL``,
``AWS_ACCESS_KEY_ID`` and ``AWS_SECRET_ACCESS_KEY`` (optionally ``AWS_REGION``)
variables are set, ``pyarrow`` is installed and ``--out-dir`` is writable::

  python -I src/cos_manifest.py --bucket example-bucket \\
      --cos-root tables/example --dataset sub_a \\
      --out-dir /shared/manifests/example

  python -I src/cos_manifest.py --bucket example-bucket \\
      --cos-root tables/example --dataset sub_a --dataset sub_b \\
      --out-dir /shared/manifests/example-mix --workers 32

Add ``--limit N`` (per dataset) for a quick probe.

Ported from gbansible ``scripts/cos_build_manifest.py`` by karve.
"""

from __future__ import annotations

import argparse
import csv
import os
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

try:
    from data_check import open_cos_fs
except ModuleNotFoundError:  # pragma: no cover - python -I/-P: no script dir on path
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

    from data_check import open_cos_fs

HEADER = ("dataset/filename", "size", "documents", "tokens")

Row = tuple[str, int, int, int]


def parse_dataset_arg(value: str, default_root: str | None) -> tuple[str, str | None]:
    """``NAME`` -> (NAME, default_root); ``NAME:COS_ROOT`` -> (NAME, COS_ROOT)."""
    if ":" in value:
        name, root = value.split(":", 1)
        return name.strip(), root.strip()
    return value.strip(), default_root


def collect_dataset_rows(
    fs: Any,
    bucket: str,
    cos_root: str,
    dataset: str,
    data_subdir: str,
    workers: int,
    limit: int,
    tokens_proxy: str,
) -> list[Row]:
    """List and footer-read one dataset's shards: ``(/<dataset>/<rel>, size, docs, tokens)``."""
    import pyarrow.fs as pafs
    import pyarrow.parquet as pq

    cos_root = cos_root.strip("/")
    data_prefix = f"{bucket}/{cos_root}/{dataset}/{data_subdir}"
    print(f"[{dataset}] listing {data_prefix} ...", flush=True)
    infos = fs.get_file_info(pafs.FileSelector(data_prefix, recursive=True))
    shards = [
        i for i in infos if i.type == pafs.FileType.File and i.path.endswith(".parquet")
    ]
    shards.sort(key=lambda i: i.path)
    if limit:
        shards = shards[:limit]
    print(f"[{dataset}] {len(shards)} parquet shards", flush=True)

    base = f"{bucket}/{cos_root}/{dataset}/"  # rel = path under <dataset>/

    def num_rows(info):
        with fs.open_input_file(info.path) as source:
            return info, pq.read_metadata(source).num_rows

    rows: list[Row] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(num_rows, s) for s in shards]
        for done, future in enumerate(as_completed(futures), start=1):
            info, n = future.result()
            rel = info.path[len(base) :]
            tokens = info.size if tokens_proxy == "size" else n
            rows.append((f"/{dataset}/{rel}", info.size, n, tokens))
            if done % 500 == 0:
                print(f"  [{dataset}] footer {done}/{len(shards)}", flush=True)
    return rows


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bucket", required=True)
    ap.add_argument(
        "--cos-root",
        default=None,
        help="default COS parent prefix of each <dataset> (e.g. tables/example); "
        "override per dataset with --dataset NAME:COS_ROOT. Required unless "
        "every --dataset carries its own root.",
    )
    ap.add_argument(
        "--dataset",
        action="append",
        required=True,
        help="sub-dataset folder name, repeatable. 'NAME' uses --cos-root; "
        "'NAME:COS_ROOT' overrides it.",
    )
    ap.add_argument(
        "--out-dir",
        required=True,
        help="manifest root; datasets become sibling dirs, the CSV goes in <out-dir>/meta",
    )
    ap.add_argument(
        "--data-subdir",
        default="data",
        help="subdir under <dataset> holding the parquet (Iceberg: data)",
    )
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument(
        "--limit",
        type=int,
        default=0,
        help="only the first N shards PER DATASET (probe)",
    )
    ap.add_argument(
        "--append",
        action="store_true",
        help="merge into an existing <out-dir>/meta/counts.csv instead of refusing "
        "(rows de-duplicated by dataset/filename; the new listing wins on conflict)",
    )
    ap.add_argument(
        "--tokens-proxy",
        choices=["documents", "size"],
        default="documents",
        help="value written to the 'tokens' column. SamplingDataset.get_datasets_weights "
        "reads it only when weights are unset (size-proportional mixing). "
        "'documents' = parquet row count (default); 'size' = bytes, a better proxy "
        "across heterogeneous datasets. Real token counts need a tokenizing pass.",
    )
    return ap


def _read_counts(csv_path: str) -> dict[str, Row]:
    rows: dict[str, Row] = {}
    with open(csv_path, newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["dataset/filename"]
            rows[key] = (
                key,
                int(row["size"]),
                int(row["documents"]),
                int(row["tokens"]),
            )
    return rows


def main(argv=None, open_fs: Callable[[], Any] | None = None) -> int:
    ap = _parser()
    args = ap.parse_args(argv)

    datasets = [parse_dataset_arg(d, args.cos_root) for d in args.dataset]
    missing = [name for name, root in datasets if not root]
    if missing:
        ap.error(
            f"no COS root for dataset(s) {missing}: pass --cos-root or use "
            "--dataset NAME:COS_ROOT"
        )
    csv_path = os.path.join(args.out_dir, "meta", "counts.csv")
    if os.path.exists(csv_path) and not args.append:
        ap.error(
            f"{csv_path} already exists; use --append to merge, or a fresh "
            "--out-dir (refusing to truncate it)"
        )

    try:
        fs = (open_fs or open_cos_fs)()
    except KeyError as exc:
        var = exc.args[0] if exc.args else "an AWS_* variable"
        print(
            f"error: {var} is not set; reading COS needs AWS_ENDPOINT_URL, "
            "AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY",
            file=sys.stderr,
        )
        return 1

    all_rows: dict[str, Row] = {}
    if args.append and os.path.exists(csv_path):
        all_rows = _read_counts(csv_path)
        print(f"appending to existing {csv_path} ({len(all_rows)} rows)", flush=True)

    summary = []
    for name, root in datasets:
        rows = collect_dataset_rows(
            fs,
            args.bucket,
            root,
            name,
            args.data_subdir,
            args.workers,
            args.limit,
            args.tokens_proxy,
        )
        for row in rows:
            all_rows[row[0]] = row
        # The empty sibling folder is how SamplingDataset discovers the dataset.
        os.makedirs(os.path.join(args.out_dir, name), exist_ok=True)
        summary.append(
            (name, root, len(rows), sum(r[1] for r in rows), sum(r[2] for r in rows))
        )

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for key in sorted(all_rows):
            writer.writerow(all_rows[key])

    print(
        f"\nwrote {csv_path}  ({len(all_rows)} total shards across "
        f"{len(datasets)} dataset(s))"
    )
    for name, root, shards, size, docs in summary:
        print(
            f"  {name:45s} root={root:28s} shards={shards:>7,}  "
            f"docs={docs:>14,}  cos={size / 1e9:8.1f} GB"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
