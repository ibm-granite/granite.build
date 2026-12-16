"""Dataset resolution.

Every benchmark reads its upstream dataset straight from the HF hub, pinned by
commit: each ``Benchmark`` declares ``dataset`` and ``dataset_revision``, so a
published score always names the exact bytes it was computed on. Public data
is not mirrored. ``--dataset`` / ``--dataset-revision`` override the pin with
any hub id or local path.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

HUB_COMMIT = re.compile(r"^[0-9a-f]{40}$")
"""A dataset pin that cannot move: a hub id's commit (a branch or tag moves)."""


def check_dataset_pin(benchmark_id: str, dataset: str, revision: str | None) -> None:
    """The pinning rule every bridge that requires ``dataset=`` shares (#818):
    the data must not float. A local path is its own pin (its bytes are on
    disk); anything else is a hub id, which ``dataset_revision=<40-hex
    commit>`` must pin -- an unpinned id, or a branch or tag, moves with the
    Hub. A URL is refused too: only the NeMo-Skills bridge reads one (pinned
    by its sha256). SystemExit names the missing pin."""
    if not dataset or Path(dataset).exists():
        return
    if dataset.startswith(("http://", "https://")):
        raise SystemExit(
            f"{benchmark_id}: dataset={dataset} is a URL, which this bridge does not "
            "read; give it a local path or a hub id with dataset_revision=<40-hex commit>"
        )
    if not HUB_COMMIT.match(revision or ""):
        raise SystemExit(
            f"{benchmark_id}: dataset={dataset} is a hub id: pin it with "
            "dataset_revision=<40-hex commit> (an unpinned id floats with the Hub; "
            "a local path needs no pin)"
        )


def load_split(
    source: str,
    *,
    revision: str | None = None,
    split: str = "test",
    name: str | None = None,
) -> list[dict]:
    """Load one split of ``source`` (hub id or local path) as a list of rows."""
    from datasets import load_dataset

    if not source:
        raise SystemExit("no dataset: the benchmark pins none, pass --dataset <hub-id-or-path>")
    log.info("loading %s split=%s revision=%s", source, split, revision or "default")
    if Path(source).exists():
        return list(load_dataset(source, name=name, split=split))
    return list(load_dataset(source, name=name, split=split, revision=revision))


def take(rows: list[dict], limit: int | None, *, key: str) -> list[dict]:
    """First ``limit`` rows in a stable order, so smoke runs are comparable."""
    rows = sorted(rows, key=lambda r: r[key])
    return rows if limit is None else rows[:limit]
