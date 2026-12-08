# SPDX-License-Identifier: Apache-2.0

"""Fail fast on a bad dataset or tokenizer, on a CPU pod, before ``train`` runs.

``recipes/pretrain`` puts this in a ``data-check`` target ahead of ``train`` so a
mis-mounted PVC, a typo'd sub-dataset name or a tokenizer whose special-token ids
disagree with the model knobs costs seconds on one CPU pod instead of a
multi-node GPU allocation that builds its dataloader and dies.

What it checks, and where each check comes from in the pinned lm-engine
(``steps/train/lm-engine/UPSTREAM``, patch 0001 restores the IBM scalable
dataloader as ``lm_engine/training/data/ibm.py``):

* ``dataset_path`` is a non-empty directory -- ``_StatefulDataset.__init__``
  asserts "Data path ... must be a non-empty folder".
* it holds sub-dataset *subfolders*. ``SamplingDataset.get_datasets_weights()``
  treats ``dataset_path`` as a parent of one folder per sub-dataset: with
  ``sub_datasets`` null it discovers every entry that is not a file and whose
  name does not contain ``meta`` (the optional ``meta/counts.csv`` sidecar), and
  with ``sub_datasets`` set it uses exactly those names. A named sub-dataset that
  does not exist is a silent 0-shard iterator, so every name is checked.
* ``weights``, if set, has one positive number per sub-dataset -- the same
  assertions ``get_datasets_weights()`` makes, which ``render_config.validate``
  does not cover.
* each sub-dataset holds at least one shard file, and the first of them (sorted)
  carries ``col_name``. ``StreamingDocDataset.setup()`` walks the sub-dataset
  recursively and keeps files whose extension contains ``arrow`` (file_type
  ``arrow``) or ``parquet`` (``hf_parquet``), so the walk is recursive here too.
  For ``hf_parquet``, ``ParquetHandler.open()`` additionally asserts that exactly
  one of ``text``/``content``/``contents`` is present and then reads *that*
  column -- a ``col_name`` outside that set would silently train on another
  column, so both are checked.
* COS mode (``cos_stream`` on; patch 0005, ``COSParquetHandler``). With
  ``LME_COS_STREAM=1``, ``StreamingDocDataset.setup()`` takes shard names, sizes
  and document counts from ``<dataset_path>/meta/<x>`` -- the first entry whose
  name holds both ``counts`` and ``csv`` -- so ``dataset_path`` is a *manifest*:
  that CSV plus one empty folder per sub-dataset. The shard walk above is
  replaced by: exactly one counts CSV, carrying the ``dataset/filename``,
  ``size`` and ``documents`` columns ``setup()`` reads, and the ``tokens``
  column too when ``weights`` is unset (``get_datasets_weights()`` then sums
  ``int(row["tokens"])`` per sub-dataset to weight the mix); ``file_type`` is
  ``hf_parquet`` and ``cos_bucket``/``cos_root`` are set; every sub-dataset has
  a row (``setup()`` keeps rows holding ``/<sub>/``, by ``rfind``); and the
  first of them (sorted, as ``setup()`` sorts) is read from COS as the handler's
  ``_cos_key()`` names it, ``<cos_bucket>/<cos_root>/<sub>/<rel>``, with the
  filesystem built as its ``_s3()`` builds it from ``AWS_ENDPOINT_URL``,
  ``AWS_ACCESS_KEY_ID``, ``AWS_SECRET_ACCESS_KEY`` and ``AWS_REGION``. Only the
  parquet *footer* is read, and the column rules above apply to it. This proves
  the keys and that COS is reachable from the CPU node data-check runs on, not
  from the GPU nodes; credential values never appear in an error. On success
  the CLI prints one ``data-check: cos ok s3://<bucket>/<key> (<n> columns)``
  line per object it read, before the final ``data-check: ok``.
* COS mode, provenance. ``cos_manifest.py`` writes ``meta/manifest.json``
  beside the CSV (the bucket, root and datasets the rows were listed from).
  When it is there, a ``format`` other than 1, a ``bucket`` or ``cos_root``
  other than the run's (both stripped of ``/``), or a sub-dataset it does not
  list is an error -- the loader would fetch keys the manifest was never built
  from -- and the CLI prints ``data-check: manifest s3://<bucket>/<root> (<n>
  shards[, probe: first <limit> per dataset])``. When it is absent (a manifest
  from an older builder) the check warns and goes on.
* the tokenizer directory loads, and its ``bos``/``eos``/``pad`` ids match the
  knobs -- ``model_wrapper/base.py::_setup_model`` asserts all three at model
  construction, each guarded by ``is not None`` on the *tokenizer* side. A
  tokenizer id of ``None`` therefore never trips the assert and is not an error
  here, whatever the knob says; a tokenizer id that is set must equal the knob,
  including when the knob is null.
* the tokenizer is not bigger than ``vocab_size``: equal is fine (ids are
  ``0..vocab_size-1``), one more is not.

Only schemas are read, never a table: these datasets are hundreds of GB on a PVC.
``pyarrow`` and ``transformers`` are imported inside the functions that need them,
so the module -- and ``--help`` -- work without either.

CLI (``run_pretrain.sh`` dispatches ``LME_PHASE=data-check`` here first):

    python data_check.py --knobs '<the config.lme dict, as JSON>'

Every failure is printed, not just the first; exit 1 if there is any.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Callable

FILE_TYPES = ("arrow", "hf_parquet")
#: Extension substring ``_ShardFileHandler.is_legal()`` matches, per file type.
_SHARD_EXT = {"arrow": "arrow", "hf_parquet": "parquet"}
#: ``ParquetHandler.open()`` requires exactly one of these in the schema.
_PARQUET_LEGAL_FIELDS = ("text", "content", "contents")
_ID_KNOBS = (
    ("bos_token_id", "bos_token_id"),
    ("eos_token_id", "eos_token_id"),
    ("pad_token_id", "pad_token_id"),
)


# ── helpers ─────────────────────────────────────────────────────────────────────


def _is_set(value: Any) -> bool:
    """Whether an optional knob carries a value (``render_config._is_set``)."""
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in ("", "null", "none")
    if isinstance(value, (list, tuple, dict)):
        return len(value) > 0
    return True


def _flag(value: Any) -> bool:
    """Whether a boolean knob is on (``render_config._flag``)."""
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    return str(value).strip().lower() in ("true", "yes", "on", "1", "y")


def _splitstrip(value: Any) -> list:
    """``ibm.parse_data_args``'s splitstrip: csv string or list -> list."""
    if isinstance(value, str):
        return [item.strip() for item in value.split(",")]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


# ── dataset ─────────────────────────────────────────────────────────────────────


def _discover(dataset_path: str) -> list[str]:
    """Auto-discovery, as ``SamplingDataset.get_datasets_weights()`` does it."""
    return sorted(
        name
        for name in os.listdir(dataset_path)
        if not os.path.isfile(os.path.join(dataset_path, name)) and "meta" not in name
    )


def _shard_files(folder: str, ext: str) -> list[str]:
    """Shard files under a sub-dataset, as ``StreamingDocDataset.setup()`` walks."""
    found = [
        os.path.join(root, name)
        for root, _dirs, files in os.walk(folder)
        for name in files
        if ext in os.path.splitext(name)[1]
    ]
    found.sort()
    return found


def _arrow_columns(path: str) -> list[str]:
    import pyarrow as pa

    with pa.memory_map(path) as source:
        return list(pa.ipc.open_file(source).schema.names)


def _parquet_columns(path: str) -> list[str]:
    import pyarrow.parquet as pq

    return list(pq.read_metadata(path).schema.names)


def _check_columns(path: str, file_type: str, col_name: str) -> list[str]:
    """Schema-only column check for one shard file."""
    try:
        columns = (
            _arrow_columns(path) if file_type == "arrow" else _parquet_columns(path)
        )
    except Exception as exc:  # unreadable, truncated, wrong format
        return [f"cannot read the {file_type} schema of {path}: {exc}"]
    return _column_errors(path, columns, file_type, col_name)


def _column_errors(
    label: str, columns: list[str], file_type: str, col_name: str
) -> list[str]:
    """The column rules, for the shard (file or COS object) named ``label``."""
    errors: list[str] = []
    if col_name not in columns:
        errors.append(
            f"{label} has no column {col_name!r} (columns: {sorted(columns)})"
        )
    if file_type == "hf_parquet":
        # ParquetHandler.open() ignores col_name and reads the one legal field.
        overlap = sorted(set(_PARQUET_LEGAL_FIELDS) & set(columns))
        if len(overlap) != 1:
            errors.append(
                f"{label} must have exactly one of {list(_PARQUET_LEGAL_FIELDS)} "
                f"(has {overlap}); lm-engine's ParquetHandler asserts this"
            )
        elif overlap[0] != col_name:
            errors.append(
                f"col_name {col_name!r} is not one of "
                f"{list(_PARQUET_LEGAL_FIELDS)}, so lm-engine would read "
                f"{overlap[0]!r} from {label} instead"
            )
    return errors


# ── COS mode ────────────────────────────────────────────────────────────────────

#: The environment ``COSParquetHandler._s3()`` reads; values are never printed.
_COS_SECRETS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY")
#: Columns of the counts CSV ``StreamingDocDataset.setup()`` reads in COS mode.
_COUNTS_COLUMNS = ("dataset/filename", "size", "documents")
#: The column ``get_datasets_weights()`` sums per sub-dataset when weights is unset.
_TOKENS_COLUMN = "tokens"


def open_cos_fs():
    """The COS filesystem, built as ``COSParquetHandler._s3()`` builds it.

    A seam the tests replace; ``pyarrow`` is lazy. A missing variable raises
    ``KeyError`` naming it, as the handler would.
    """
    import pyarrow.fs as pafs

    endpoint = (
        os.environ["AWS_ENDPOINT_URL"].replace("https://", "").replace("http://", "")
    )
    return pafs.S3FileSystem(
        endpoint_override=endpoint,
        access_key=os.environ["AWS_ACCESS_KEY_ID"],
        secret_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        region=os.environ.get("AWS_REGION", "us-east"),
        scheme="https",
    )


def _redact(text: str) -> str:
    """``text`` with any credential value from the environment masked."""
    for var in _COS_SECRETS:
        value = os.environ.get(var, "")
        if value:
            text = text.replace(value, f"<{var}>")
    return text


def _counts_files(dataset_path: str) -> list[str]:
    """``meta/`` entries ``setup()`` would take as the counts CSV."""
    meta = os.path.join(dataset_path, "meta")
    if not os.path.isdir(meta):
        return []
    return sorted(x for x in os.listdir(meta) if "counts" in x and "csv" in x)


def _manifest_rows(
    dataset_path: str, need_tokens: bool = False
) -> tuple[list[str], list[str]]:
    """(``dataset/filename`` values, errors) from the manifest's counts CSV.

    ``need_tokens``: weights is unset, so the loader reads ``tokens`` as well.
    """
    import csv

    meta = os.path.join(dataset_path, "meta")
    found = _counts_files(dataset_path)
    if not found:
        return [], [
            f"cos_stream is on but {meta} holds no counts*.csv; with LME_COS_STREAM=1 "
            f"lm-engine reads shard names from it, so the manifest at {dataset_path} "
            "is incomplete"
        ]
    if len(found) > 1:
        return [], [
            f"{meta} holds several counts CSVs ({found}); lm-engine reads whichever "
            "os.listdir() returns first, so keep exactly one"
        ]
    path = os.path.join(meta, found[0])
    try:
        with open(path, newline="") as handle:
            reader = csv.DictReader(handle)
            missing = [c for c in _COUNTS_COLUMNS if c not in (reader.fieldnames or [])]
            if missing:
                return [], [
                    f"{path} lacks the column(s) {missing}; lm-engine's setup() reads "
                    f"{list(_COUNTS_COLUMNS)} from it (size and documents too)"
                ]
            if need_tokens and _TOKENS_COLUMN not in (reader.fieldnames or []):
                return [], [
                    f"{path} lacks the column {_TOKENS_COLUMN!r}; with weights unset "
                    "lm-engine's get_datasets_weights() sums it per sub-dataset to "
                    "weight the mix (set weights, or rebuild the manifest with "
                    "cos_manifest.py)"
                ]
            return [row["dataset/filename"] or "" for row in reader], []
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        return [], [f"cannot read {path}: {exc}"]


#: ``meta/manifest.json`` formats this checker understands (cos_manifest.py).
_MANIFEST_FORMATS = (1,)


def _check_manifest_json(
    dataset_path: str,
    bucket: str,
    cos_root: str,
    sub_datasets: list[str],
    report: list[str] | None,
) -> list[str]:
    """``meta/manifest.json`` against the run's bucket, root and sub-datasets.

    Absent: a warning in ``report``, no error. Present: errors for a malformed
    file, an unknown ``format``, another bucket or root, or a sub-dataset it
    does not list; on none, a ``manifest s3://...`` line in ``report``.
    """
    path = os.path.join(dataset_path, "meta", "manifest.json")
    if not os.path.isfile(path):
        if report is not None:
            report.append(
                f"warning: {dataset_path} has no meta/manifest.json; bucket and "
                "root not verified (rebuild with the manifest phase)"
            )
        return []
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return [f"cannot read {path}: {exc}"]
    if not isinstance(data, dict):
        return [f"{path} is not a JSON object"]
    if data.get("format") not in _MANIFEST_FORMATS:
        return [
            f"{path} has format {data.get('format')!r}; this check knows "
            f"{list(_MANIFEST_FORMATS)} (rebuild the manifest, or update the step)"
        ]
    datasets = data.get("datasets")
    if not isinstance(datasets, dict):
        return [f"{path} has no 'datasets' mapping"]

    errors: list[str] = []
    built_bucket = str(data.get("bucket") or "").strip()
    built_root = str(data.get("cos_root") or "").strip().strip("/")
    if built_bucket != bucket:
        errors.append(
            f"the manifest at {dataset_path} was built from bucket "
            f"{built_bucket!r}, but cos_bucket is {bucket!r}"
        )
    if built_root != cos_root:
        errors.append(
            f"the manifest at {dataset_path} was built from cos_root "
            f"{built_root!r}, but cos_root is {cos_root!r}; lm-engine would "
            "fetch every shard from the wrong prefix"
        )
    unlisted = [name for name in sub_datasets if name not in datasets]
    if unlisted:
        errors.append(
            f"sub-dataset(s) {unlisted} are not in {path} "
            f"(it lists {sorted(datasets)})"
        )
    if errors:
        return errors

    if report is not None:
        shards = 0
        for entry in datasets.values():
            try:
                shards += int((entry or {}).get("shards") or 0)
            except (AttributeError, TypeError, ValueError):
                pass
        try:
            limit = int(data.get("limit") or 0)
        except (TypeError, ValueError):
            limit = 0
        probe = f", probe: first {limit} per dataset" if limit > 0 else ""
        report.append(
            f"manifest s3://{built_bucket}/{built_root} ({shards} shards{probe})"
        )
    return []


def _shards_of(rows: list[str], dataset: str) -> list[str]:
    """``setup()``'s COS branch: shard paths under ``dataset``, by ``rfind``."""
    shards = set()
    for row in rows:
        prefix = row.rfind("/" + dataset + "/")
        if prefix >= 0:
            shards.add(row[prefix + len(dataset) + 2 :])
    return sorted(shards)


def _check_cos(
    knobs: dict,
    dataset_path: str,
    sub_datasets: list[str],
    open_fs: Callable[[], Any] | None,
    report: list[str] | None = None,
) -> list[str]:
    """The shard check for a COS manifest: one parquet footer per sub-dataset.

    Each object read cleanly is appended to ``report`` as a
    ``cos ok s3://<bucket>/<key> (<n> columns)`` line.
    """
    errors: list[str] = []
    if knobs.get("file_type") != "hf_parquet":
        errors.append(
            "cos_stream needs file_type 'hf_parquet' (COSParquetHandler streams "
            f"parquet shards only; got {knobs.get('file_type')!r})"
        )
    bucket = str(knobs.get("cos_bucket") or "").strip()
    # COSParquetHandler strips "/" off cos_root before it builds the key.
    cos_root = str(knobs.get("cos_root") or "").strip().strip("/")
    for key, value in (("cos_bucket", bucket), ("cos_root", cos_root)):
        if not _is_set(value):
            errors.append(f"cos_stream is on, so {key} must be set")

    rows, row_errors = _manifest_rows(
        dataset_path, need_tokens=not _is_set(knobs.get("weights"))
    )
    errors += row_errors
    if errors:
        return errors
    errors += _check_manifest_json(dataset_path, bucket, cos_root, sub_datasets, report)
    if errors:
        return errors

    targets = []
    for name in sub_datasets:
        shards = _shards_of(rows, name)
        if not shards:
            errors.append(
                f"sub-dataset {name} has no row in {dataset_path}/meta's counts CSV "
                f"(no dataset/filename holds '/{name}/'), so lm-engine would see "
                "0 shards for it"
            )
            continue
        # The local placeholder is <dataset_path>/<name>/<shard>; _cos_key()
        # takes its path relative to dataset_path and prefixes cos_root.
        targets.append(f"{bucket}/{cos_root}/{name}/{shards[0]}")
    if not targets:
        return errors

    endpoint = os.environ.get("AWS_ENDPOINT_URL", "")
    where = f" at {endpoint}" if endpoint else ""
    try:
        fs = (open_fs or open_cos_fs)()
    except KeyError as exc:
        var = exc.args[0] if exc.args else "an AWS_* variable"
        return errors + [
            f"{var} is not set in the job's environment; COS streaming needs "
            "AWS_ENDPOINT_URL, AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY"
        ]
    except Exception as exc:
        return errors + [
            _redact(
                f"cannot build the COS filesystem{where}: {type(exc).__name__}: {exc}"
            )
        ]

    import pyarrow.parquet as pq

    for obj in targets:
        try:
            with fs.open_input_file(obj) as source:
                columns = list(pq.read_metadata(source).schema.names)
        except Exception as exc:
            errors.append(
                _redact(
                    f"cannot read the parquet footer of s3://{obj}{where}: "
                    f"{type(exc).__name__}: {exc}"
                )
            )
            continue
        column_errors = _column_errors(
            f"s3://{obj}", columns, "hf_parquet", str(knobs.get("col_name"))
        )
        errors += column_errors
        if report is not None and not column_errors:
            report.append(f"cos ok s3://{obj} ({len(columns)} columns)")
    return errors


def check_data(
    knobs: dict,
    *,
    open_fs: Callable[[], Any] | None = None,
    report: list[str] | None = None,
) -> list[str]:
    """Errors about ``dataset_path``/``sub_datasets``/``weights``/shard files.

    With ``cos_stream`` on the shards are COS objects named by the manifest;
    ``open_fs`` (default ``open_cos_fs``) returns the filesystem to read them,
    and each object read is noted in ``report`` (if given).
    """
    errors: list[str] = []

    file_type = knobs.get("file_type")
    if file_type not in FILE_TYPES:
        errors.append(
            f"file_type must be one of {list(FILE_TYPES)} (got {file_type!r})"
        )

    dataset_path = str(knobs.get("dataset_path") or "").strip()
    if not dataset_path:
        errors.append("dataset_path is not set; the recipe must pass a dataset path")
        return errors
    if not os.path.isdir(dataset_path):
        what = (
            "is not a directory" if os.path.exists(dataset_path) else "does not exist"
        )
        errors.append(f"dataset_path {dataset_path} {what}")
        return errors

    if _is_set(knobs.get("sub_datasets")):
        sub_datasets = [str(name) for name in _splitstrip(knobs["sub_datasets"])]
        missing = [
            name
            for name in sub_datasets
            if not os.path.isdir(os.path.join(dataset_path, name))
        ]
        if missing:
            errors.append(
                f"sub_datasets not found under {dataset_path}: {missing} "
                f"(present: {_discover(dataset_path)})"
            )
        sub_datasets = [name for name in sub_datasets if name not in missing]
    else:
        sub_datasets = _discover(dataset_path)
        if not sub_datasets:
            errors.append(
                f"dataset_path {dataset_path} holds no sub-dataset subfolder; "
                "lm-engine expects one folder of shard files per sub-dataset"
            )

    errors += _check_weights(knobs, len(sub_datasets))

    if _flag(knobs.get("cos_stream")):
        return errors + _check_cos(knobs, dataset_path, sub_datasets, open_fs, report)

    if file_type in FILE_TYPES:
        ext = _SHARD_EXT[file_type]
        for name in sub_datasets:
            folder = os.path.join(dataset_path, name)
            shards = _shard_files(folder, ext)
            if not shards:
                errors.append(
                    f"sub-dataset {name} ({folder}) holds no *.{ext} file, "
                    f"which file_type {file_type!r} requires"
                )
                continue
            errors += _check_columns(shards[0], file_type, str(knobs.get("col_name")))
    return errors


def _check_weights(knobs: dict, num_datasets: int) -> list[str]:
    """``get_datasets_weights()``: one positive weight per sub-dataset."""
    if not _is_set(knobs.get("weights")):
        return []
    raw = _splitstrip(knobs["weights"])
    try:
        weights = [float(value) for value in raw]
    except (TypeError, ValueError):
        return [f"weights must all be numbers (got {raw})"]
    if len(weights) != num_datasets:
        return [
            f"weights has {len(weights)} value(s) but there are {num_datasets} "
            "sub-dataset(s); lm-engine asserts the two match"
        ]
    bad = [value for value in weights if value <= 0]
    if bad:
        return [f"every weight must be positive (got {bad})"]
    return []


# ── tokenizer ───────────────────────────────────────────────────────────────────


def load_tokenizer(tokenizer_name: str):
    """The real loader; a seam the tests replace. ``transformers`` is lazy."""
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(tokenizer_name)


def _vocab_size(tokenizer) -> int | None:
    try:
        return len(tokenizer)
    except TypeError:
        pass
    size = getattr(tokenizer, "vocab_size", None)
    return int(size) if isinstance(size, int) else None


def check_tokenizer(knobs: dict, load: Callable[[str], Any] | None = None) -> list[str]:
    """Errors about the tokenizer directory, its special-token ids and its size."""
    tokenizer_name = str(knobs.get("tokenizer_name") or "").strip()
    if not tokenizer_name:
        return ["tokenizer_name is not set; the recipe must pass a tokenizer path"]

    try:
        tokenizer = (load or load_tokenizer)(tokenizer_name)
    except Exception as exc:
        return [f"cannot load the tokenizer at {tokenizer_name}: {exc}"]

    errors: list[str] = []
    for attr, knob in _ID_KNOBS:
        # model_wrapper/base.py asserts only when the TOKENIZER's id is set.
        tokenizer_id = getattr(tokenizer, attr, None)
        if tokenizer_id is None:
            continue
        expected = knobs.get(knob) if _is_set(knobs.get(knob)) else None
        if expected is None or int(expected) != int(tokenizer_id):
            errors.append(
                f"tokenizer {attr} is {tokenizer_id} but the knob {knob} is "
                f"{knobs.get(knob)!r}; lm-engine asserts they are equal"
            )

    vocab = _vocab_size(tokenizer)
    try:
        vocab_size = int(knobs.get("vocab_size"))
    except (TypeError, ValueError):
        errors.append(
            f"vocab_size must be an integer (got {knobs.get('vocab_size')!r})"
        )
        return errors
    if vocab is not None and vocab > vocab_size:
        errors.append(
            f"the tokenizer at {tokenizer_name} has {vocab} tokens, more than "
            f"vocab_size {vocab_size}; the model has no embedding row for the rest"
        )
    return errors


# ── check ───────────────────────────────────────────────────────────────────────


def check(
    knobs: dict,
    *,
    load_tokenizer: Callable[[str], Any] | None = None,
    open_fs: Callable[[], Any] | None = None,
    report: list[str] | None = None,
) -> list[str]:
    """Every error in the knobs' dataset and tokenizer (empty = ok).

    ``report`` collects what was read from COS (see ``check_data``).
    """
    return check_data(knobs, open_fs=open_fs, report=report) + check_tokenizer(
        knobs, load_tokenizer
    )


# ── CLI ─────────────────────────────────────────────────────────────────────────


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--knobs", required=True, help="the config.lme dict, as JSON")
    args = parser.parse_args(argv)

    try:
        knobs = json.loads(args.knobs)
    except json.JSONDecodeError as exc:
        print(f"error: --knobs is not valid JSON: {exc}", file=sys.stderr)
        return 1

    # No loader passed: check_tokenizer() falls back to the module-level
    # load_tokenizer, which a test (and a caller) can swap.
    report: list[str] = []
    errors = check(knobs, report=report)
    if errors:
        for error in errors:
            print(f"error: {error}", file=sys.stderr)
        return 1
    for line in report:
        print(f"data-check: {line}")
    print("data-check: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
