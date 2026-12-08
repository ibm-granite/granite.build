# SPDX-License-Identifier: Apache-2.0

"""Build the COS-streaming manifest that lm-engine's loader reads as its corpus.

Under ``LME_COS_STREAM=1`` (lm-engine patch 0005) ``dataset_path`` is not a
tree of shard files but a *manifest*::

  <out-dir>/<dataset>/        one empty folder per sub-dataset
  <out-dir>/meta/counts.csv   dataset/filename,size,documents,tokens
                              one row per shard, for every dataset
  <out-dir>/meta/manifest.json  where the rows came from (below); written
                              last, so it marks a complete manifest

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
its own parent prefix (COS prefixes hold no ``:``). ``COSParquetHandler``
fetches every shard under the single ``cos_root`` knob, so a dataset whose root
differs from ``--cos-root`` (or, without it, from the other datasets' roots) is
listed but not fetchable by the patched loader as it stands: such a mix is
refused unless ``--allow-mixed-roots`` is passed. An existing
``meta/counts.csv`` is never truncated: pass ``--append`` to merge into it
(rows de-duplicated by ``dataset/filename``, the new listing winning), or use a
fresh ``--out-dir``.

``meta/manifest.json`` records the build (format 1)::

  {"format": 1, "bucket": ..., "cos_root": ..., "data_subdir": ...,
   "tokens_proxy": ..., "limit": <max of the datasets' limits; 0 = full>,
   "datasets": {<name>: {"root", "shards", "bytes", "documents", "limit"}},
   "created_at": <UTC ISO 8601>, "builder": ...}

No endpoint and no credential is recorded. ``data_check.py`` refuses a run
whose ``cos_bucket``/``cos_root`` differ from it or whose sub-datasets it does
not list. Both files are written atomically (a temporary file in ``meta/``,
then ``os.replace``), ``counts.csv`` first and ``manifest.json`` last.

``--append`` merges into ``manifest.json`` too: the ``datasets`` entries of the
datasets listed now are replaced (their counts recomputed from the merged
``counts.csv``), and a ``bucket``, ``cos_root``, ``data_subdir`` or
``tokens_proxy`` other than the existing manifest's is refused (exit 2, nothing
written). ``limit`` is kept per dataset; the top-level ``limit`` is their
maximum, so one probe dataset marks the whole manifest as a probe. A
``counts.csv`` without a ``manifest.json`` (an older builder, or a build that
died between the two writes) cannot be appended to: its provenance is unknown,
so rebuild it into a fresh ``--out-dir``.

The step runs this as its ``manifest`` phase (``run_pretrain.sh``), passing
the step's ``config.manifest`` mapping as ``--config JSON``: its keys are the
long options below with ``_`` for ``-`` (``datasets`` is a list or a comma
string; ``append`` and ``allow_mixed_roots`` are flags).

Run once per corpus, outside the recipe, where the ``AWS_ENDPOINT_URL``,
``AWS_ACCESS_KEY_ID`` and ``AWS_SECRET_ACCESS_KEY`` (optionally ``AWS_REGION``)
variables are set, ``pyarrow`` is installed and ``--out-dir`` is writable::

  python -I src/cos_manifest.py --bucket example-bucket \\
      --cos-root tables/example --dataset sub_a \\
      --out-dir /shared/manifests/example

  python -I src/cos_manifest.py --bucket example-bucket \\
      --cos-root tables/example --dataset sub_a --dataset sub_b \\
      --out-dir /shared/manifests/example-mix --workers 32

Add ``--limit N`` (per dataset) for a quick probe. Each footer read is retried
with exponential backoff (``FOOTER_ATTEMPTS`` tries); a read that still fails,
or a dataset that lists no shard, stops the build with exit 1 and writes nothing.

Ported from gbansible ``scripts/cos_build_manifest.py`` by karve.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import pathlib
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

try:
    from data_check import _flag, _splitstrip, open_cos_fs
except ModuleNotFoundError:  # pragma: no cover - python -I/-P: no script dir on path
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

    from data_check import _flag, _splitstrip, open_cos_fs

HEADER = ("dataset/filename", "size", "documents", "tokens")

Row = tuple[str, int, int, int]

#: ``meta/manifest.json``'s ``format``; data_check refuses any other.
MANIFEST_FORMAT = 1
MANIFEST_NAME = "manifest.json"
BUILDER = "granite.build steps/train/lm-engine/pretrain cos_manifest.py"
#: Top-level fields an ``--append`` must agree with.
APPEND_MUST_MATCH = ("bucket", "cos_root", "data_subdir", "tokens_proxy")

#: Tries per footer read, and the first backoff delay (doubled after each try).
FOOTER_ATTEMPTS = 5
FOOTER_BACKOFF_S = 1.0


class ManifestError(Exception):
    """A failure that stops the build: printed as one line, exit 1."""


def _strip_root(root: str | None) -> str | None:
    """A COS root as ``COSParquetHandler`` uses it: ``"/"`` stripped; ``""`` -> None."""
    if root is None:
        return None
    return root.strip().strip("/") or None


def parse_dataset_arg(value: str, default_root: str | None) -> tuple[str, str | None]:
    """``NAME`` -> (NAME, default_root); ``NAME:COS_ROOT`` -> (NAME, COS_ROOT).

    Roots come back stripped of ``/``; one that strips to nothing is ``None``.
    """
    if ":" in value:
        name, root = value.split(":", 1)
        return name.strip(), _strip_root(root)
    return value.strip(), _strip_root(default_root)


def _num_rows(
    fs: Any, path: str, attempts: int, backoff: float, sleep: Callable[[float], None]
) -> int:
    """The parquet footer's row count, retrying ``OSError`` with exponential backoff."""
    import pyarrow.parquet as pq

    for attempt in range(1, attempts + 1):
        try:
            with fs.open_input_file(path) as source:
                return pq.read_metadata(source).num_rows
        except OSError:
            if attempt == attempts:
                raise
            sleep(backoff * 2 ** (attempt - 1))
    raise AssertionError("unreachable")  # pragma: no cover


def collect_dataset_rows(
    fs: Any,
    bucket: str,
    cos_root: str,
    dataset: str,
    data_subdir: str,
    workers: int,
    limit: int,
    tokens_proxy: str,
    *,
    attempts: int = FOOTER_ATTEMPTS,
    backoff: float = FOOTER_BACKOFF_S,
    sleep: Callable[[float], None] = time.sleep,
) -> list[Row]:
    """List and footer-read one dataset's shards: ``(/<dataset>/<rel>, size, docs, tokens)``.

    Raises ``ManifestError`` when the listing is empty or a footer read still
    fails after ``attempts`` tries; reads not yet started are then cancelled.
    """
    import pyarrow.fs as pafs

    cos_root = cos_root.strip("/")
    data_prefix = f"{bucket}/{cos_root}/{dataset}/{data_subdir}"
    print(f"[{dataset}] listing {data_prefix} ...", flush=True)
    selector = pafs.FileSelector(data_prefix, recursive=True, allow_not_found=True)
    try:
        infos = fs.get_file_info(selector)
    except OSError as exc:
        raise ManifestError(
            f"cannot list s3://{data_prefix}: {type(exc).__name__}: {exc}"
        ) from None
    shards = [
        i for i in infos if i.type == pafs.FileType.File and i.path.endswith(".parquet")
    ]
    shards.sort(key=lambda i: i.path)
    if limit:
        shards = shards[:limit]
    print(f"[{dataset}] {len(shards)} parquet shards", flush=True)
    if not shards:
        raise ManifestError(
            f"dataset {dataset} lists no *.parquet shard under s3://{data_prefix}; "
            "check the dataset name, --cos-root and --data-subdir"
        )

    base = f"{bucket}/{cos_root}/{dataset}/"  # rel = path under <dataset>/

    def num_rows(info):
        return info, _num_rows(fs, info.path, attempts, backoff, sleep)

    rows: list[Row] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(num_rows, s): s for s in shards}
        for done, future in enumerate(as_completed(futures), start=1):
            try:
                info, n = future.result()
            except Exception as exc:
                # Stop at the first failure: drop the reads still queued.
                ex.shutdown(wait=False, cancel_futures=True)
                tries = (
                    f" after {attempts} attempts" if isinstance(exc, OSError) else ""
                )
                raise ManifestError(
                    f"cannot read the parquet footer of s3://{futures[future].path}"
                    f"{tries}: {type(exc).__name__}: {exc}"
                ) from None
            rel = info.path[len(base) :]
            tokens = info.size if tokens_proxy == "size" else n
            rows.append((f"/{dataset}/{rel}", info.size, n, tokens))
            if done % 500 == 0:
                print(f"  [{dataset}] footer {done}/{len(shards)}", flush=True)
    return rows


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--config",
        default=None,
        metavar="JSON",
        help="the step's config.manifest mapping, as JSON: keys bucket, cos_root, "
        "datasets (list or comma string), out_dir, data_subdir, workers, limit, "
        "tokens_proxy, append, allow_mixed_roots. Stands for the options it "
        "names; options given after it are added",
    )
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
        "--allow-mixed-roots",
        action="store_true",
        help="accept a NAME:COS_ROOT whose root differs from --cos-root (or from "
        "another dataset's). COSParquetHandler fetches every shard from the run's "
        "single cos_root, so such a dataset is not fetchable by the loader as it stands",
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


def _mixed_roots(datasets: list[tuple[str, str]], cos_root: str | None) -> list:
    """``NAME:COS_ROOT`` entries the handler's single ``cos_root`` cannot fetch."""
    reference = cos_root or datasets[0][1]
    return [(name, root) for name, root in datasets if root != reference]


#: ``--config`` keys: option name, and whether the key is a flag.
_CONFIG_KEYS = {
    "bucket": False,
    "cos_root": False,
    "datasets": False,
    "out_dir": False,
    "data_subdir": False,
    "workers": False,
    "limit": False,
    "tokens_proxy": False,
    "append": True,
    "allow_mixed_roots": True,
}


def config_argv(text: str) -> list[str]:
    """The argv a ``--config`` JSON mapping stands for (the step's ``config.manifest``).

    Raises ``ValueError`` on bad JSON, a non-mapping or an unknown key. An empty
    value (``""``/``None``) is left out, so the option's default applies.
    """
    try:
        cfg = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"--config is not valid JSON: {exc}") from None
    if not isinstance(cfg, dict):
        raise ValueError(f"--config must be a JSON object, got {type(cfg).__name__}")
    unknown = sorted(set(cfg) - set(_CONFIG_KEYS))
    if unknown:
        raise ValueError(f"--config has unknown key(s) {unknown}")
    argv: list[str] = []
    for key, is_flag in _CONFIG_KEYS.items():
        value = cfg.get(key)
        option = "--" + key.replace("_", "-")
        if is_flag:
            if _flag(value):
                argv.append(option)
            continue
        if key == "datasets":
            names = [] if value is None else _splitstrip(value)
            for name in names:
                if name is not None and str(name).strip():
                    argv += ["--dataset", str(name).strip()]
            continue
        if value is None or str(value).strip() == "":
            continue
        argv += [option, str(value).strip()]
    return argv


def _write_atomic(path: str, write: Callable[[Any], None]) -> None:
    """``write(handle)`` into a temporary file next to ``path``, then rename it.

    The temporary name holds neither "counts" nor "csv": lm-engine's setup()
    takes the first ``meta/`` entry holding both as the counts CSV, so a
    leftover temp file must never look like one.
    """
    fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".partial-")
    try:
        with os.fdopen(fd, "w", newline="") as handle:
            write(handle)
        # mkstemp creates the file 0600; give it the mode open() would have.
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_manifest(path: str) -> dict:
    """The existing ``manifest.json``; ``ValueError`` if it is not one."""
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"cannot read {path}: {exc}") from None
    if not isinstance(data, dict) or data.get("format") != MANIFEST_FORMAT:
        raise ValueError(
            f"{path} is not a format-{MANIFEST_FORMAT} manifest "
            f"(format {data.get('format') if isinstance(data, dict) else None!r})"
        )
    if not isinstance(data.get("datasets"), dict):
        raise ValueError(f"{path} has no 'datasets' mapping")
    return data


def _dataset_stats(rows: dict[str, Row], name: str) -> tuple[int, int, int]:
    """(shards, bytes, documents) of the merged rows under ``/<name>/``."""
    mine = [r for key, r in rows.items() if key.startswith(f"/{name}/")]
    return len(mine), sum(r[1] for r in mine), sum(r[2] for r in mine)


def main(
    argv=None,
    open_fs: Callable[[], Any] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    ap = _parser()
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    known, rest = pre.parse_known_args(argv)
    if known.config is not None:
        try:
            argv = config_argv(known.config) + rest
        except ValueError as exc:
            ap.error(str(exc))
    args = ap.parse_args(argv)
    if not args.bucket.strip():
        ap.error("--bucket is empty")

    datasets = [parse_dataset_arg(d, args.cos_root) for d in args.dataset]
    missing = [name for name, root in datasets if not root]
    if missing:
        ap.error(
            f"no COS root for dataset(s) {missing}: pass --cos-root or use "
            "--dataset NAME:COS_ROOT (a root of '/' strips to nothing)"
        )
    mixed = _mixed_roots(datasets, _strip_root(args.cos_root))
    if mixed and not args.allow_mixed_roots:
        reference = _strip_root(args.cos_root) or datasets[0][1]
        ap.error(
            f"dataset(s) {mixed} have a COS root other than {reference!r}; "
            "COSParquetHandler fetches every shard from the run's single cos_root, "
            "so the loader could not fetch them. Pass --allow-mixed-roots to "
            "build such a manifest anyway"
        )
    csv_path = os.path.join(args.out_dir, "meta", "counts.csv")
    json_path = os.path.join(args.out_dir, "meta", MANIFEST_NAME)
    if os.path.exists(csv_path) and not args.append:
        ap.error(
            f"{csv_path} already exists; use --append to merge, or a fresh "
            "--out-dir (refusing to truncate it)"
        )
    top = {
        "bucket": args.bucket.strip(),
        "cos_root": _strip_root(args.cos_root) or datasets[0][1],
        "data_subdir": args.data_subdir,
        "tokens_proxy": args.tokens_proxy,
    }
    existing: dict = {}
    if args.append and os.path.exists(csv_path):
        if not os.path.exists(json_path):
            ap.error(
                f"{csv_path} has no {MANIFEST_NAME} beside it (an older builder, "
                "or a build that stopped between the two writes), so where its "
                "rows came from is unknown; rebuild into a fresh --out-dir"
            )
        try:
            existing = _read_manifest(json_path)
        except ValueError as exc:
            ap.error(str(exc))
        clash = [
            f"{key} {existing.get(key)!r} (now {top[key]!r})"
            for key in APPEND_MUST_MATCH
            if existing.get(key) != top[key]
        ]
        if clash:
            ap.error(
                f"--append to {json_path} with a different "
                + ", ".join(clash)
                + "; one manifest describes one bucket, root, data subdir and "
                "tokens proxy. Use a fresh --out-dir"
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
    try:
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
                sleep=sleep,
            )
            for row in rows:
                all_rows[row[0]] = row
            summary.append(
                (
                    name,
                    root,
                    len(rows),
                    sum(r[1] for r in rows),
                    sum(r[2] for r in rows),
                )
            )
    except ManifestError as exc:
        print(f"error: {exc}; nothing written", file=sys.stderr)
        return 1

    # Written only once every dataset is listed and read, so a failure leaves
    # no partial manifest. The empty sibling folder is how SamplingDataset
    # discovers the dataset.
    for name, _root in datasets:
        os.makedirs(os.path.join(args.out_dir, name), exist_ok=True)
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    # manifest.json is the completion marker: an append first removes the old
    # one, so a build that dies after counts.csv is replaced leaves no marker
    # describing rows it no longer matches.
    if os.path.exists(json_path):
        os.unlink(json_path)

    def write_counts(handle):
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for key in sorted(all_rows):
            writer.writerow(all_rows[key])

    _write_atomic(csv_path, write_counts)

    entries = dict(existing.get("datasets") or {})
    for name, root, *_ in summary:
        shards, size, docs = _dataset_stats(all_rows, name)
        entries[name] = {
            "root": root,
            "shards": shards,
            "bytes": size,
            "documents": docs,
            "limit": args.limit,
        }
    manifest = {
        "format": MANIFEST_FORMAT,
        **top,
        "limit": max(int(e.get("limit") or 0) for e in entries.values()),
        "datasets": {name: entries[name] for name in sorted(entries)},
        "created_at": datetime.datetime.now(datetime.timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "builder": BUILDER,
    }

    def write_manifest(handle):
        json.dump(manifest, handle, indent=2, sort_keys=False)
        handle.write("\n")

    _write_atomic(json_path, write_manifest)

    print(
        f"\nwrote {csv_path} and {MANIFEST_NAME}  ({len(all_rows)} total shards across "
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
