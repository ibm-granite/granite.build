#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timezone
from typing import Any, List, Optional, Self, Tuple

from gbserver.storage.storage import (
    BaseItemStorage,
    IItemStorage,
    Pagination,
    QueryControl,
    SortOrder,
)
from gbserver.storage.stored_target_run import StoredTargetRun
from gbserver.types.constants import GB_TARGET_RUNS_TABLE_NAME
from gbserver.types.status import Status


class IStoredTargetRunStorage(IItemStorage[StoredTargetRun]):

    def get_successful_finished_since(
        self, cutoff_utc: datetime, page_index: int, page_size: int
    ) -> list[StoredTargetRun]:
        """One newest-finished-first page of successful targets near ``cutoff_utc``.

        A read-only prefilter, never the exact answer: a backend may return rows
        before the cutoff (this base form returns every successful target), and the
        caller re-checks each ``finished_at``. It must never drop a row at or after
        the cutoff, nor one whose time it cannot read.
        """
        raise NotImplementedError

    def get_successful_finished_after(
        self,
        cutoff_utc: Optional[datetime],
        after: Optional[Tuple[Any, str]],
        page_size: int,
    ) -> List[Tuple[Any, StoredTargetRun]]:
        """One page of successful targets in completion order, oldest first.

        Keyset paging: each entry is ``(key, target)`` ordered by ``(key, uuid)``,
        where ``key`` is an opaque sort key of the completion instant that never
        orders two instants against their true order (it may tie them, e.g. at a
        coarser precision). Pass the last entry's ``(key, target.uuid)`` as
        ``after`` for the next page. ``cutoff_utc`` drops targets finished before
        it; ties of ``key`` with it are kept for the caller's exact check.

        Raises:
            NotImplementedError: When this backend cannot order by instant in SQL,
                or holds a row it cannot place in that order; the caller then
                reads with :meth:`get_successful_finished_since` instead.
        """
        raise NotImplementedError


class BaseStoredTargetRunStorage(
    BaseItemStorage[StoredTargetRun], IStoredTargetRunStorage
):

    def __init__(self: Self, **kwargs):
        kwargs["item_class"] = StoredTargetRun
        if (
            kwargs.get("table_name") is None
        ):  # Allow for testing using alternate table names.
            kwargs["table_name"] = GB_TARGET_RUNS_TABLE_NAME
        super().__init__(**kwargs)

    def get_successful_finished_since(
        self, cutoff_utc: datetime, page_index: int, page_size: int
    ) -> list[StoredTargetRun]:
        """The fallback: every successful target, paged as the lineage scan pages."""
        return self.get_by_where(
            {"status": Status.SUCCESS.name},
            query_control=QueryControl(
                pagination=Pagination(index=page_index, size=page_size),
                sort_orders=[SortOrder(column="finished_at", ascending=False)],
            ),
        )

    def _get_column_values(self: Self, item: StoredTargetRun) -> dict:
        fields_to_include = {
            "name",
            "build_id",
            "status",
            "target_hash",
            # Exposed as a column so lineage reconciliation can sort/paginate
            # successful targets newest-first by completion time and stop at its
            # watermark, fetching only newly-finished targets each scan.
            "finished_at",
        }
        json = item.model_dump(include=fields_to_include)
        json["status"] = item.status.name
        if item.finished_at is not None:
            # The column is a sort-only copy; the JSON blob keeps the original
            # offset and is what the item is rebuilt from. SQLite stores
            # DateTime(timezone=True) as wall-clock text with the offset dropped
            # and sorts it as text, so a local-offset value (get_time()) orders by
            # wall-clock reading, not instant. Writing UTC makes text order match
            # instant order on SQLite (Postgres is unaffected). Write side only:
            # rows written before this keep their local text and are never
            # reinterpreted on read. A naive value is taken as local, matching
            # as_aware in the lineage reconciler. (#279)
            json["finished_at"] = item.finished_at.astimezone(timezone.utc)
        return json

    @classmethod
    def _get_sample_item(cls) -> StoredTargetRun:
        """Implemented per superclass requirements to return an item for use by BaseItemStorage"""
        item = StoredTargetRun(
            build_id="build_id",
            environment_uri="space://some-env",
            started_at=datetime.now(),
            finished_at=datetime.now(),
        )
        return item
