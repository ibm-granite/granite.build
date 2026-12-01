# SPDX-License-Identifier: Apache-2.0

"""The typed ``finished_at`` column is written as UTC on SQLite (#279).

SQLite stores ``DateTime(timezone=True)`` as offset-stripped text and orders it as
text, so same-instant values written under different offsets used to sort hours
apart. The JSON blob (the read path) must keep the original offset.
"""

import os
import uuid as uuid_module
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import text

from gbserver.storage.sqlite.storage_factory import SqliteStorageFactory
from gbserver.storage.storage import Pagination, QueryControl, SortOrder
from gbserver.storage.stored_target_run import StoredTargetRun
from gbserver.types.status import Status

pytestmark = pytest.mark.skipif(
    os.environ.get("SKIP_SQL_ADMIN_TESTS", "False").lower() == "true",
    reason="Don't want to run this in CICD.",
)

MINUS_3 = timezone(timedelta(hours=-3))


@pytest.fixture(name="targets")
def targets_fixture():
    table = f"t_targets_utc_{uuid_module.uuid4().hex[:8]}"
    storage = SqliteStorageFactory().create_target_storage(table_name=table)
    yield storage, table
    storage.delete_table()


def _add(storage, name, finished_at):
    target = StoredTargetRun(
        build_id="b1",
        environment_uri="env",
        name=name,
        status=Status.SUCCESS,
        finished_at=finished_at,
    )
    storage.add(target)
    return target


def _sorted_names(storage):
    rows = storage.get_by_where(
        None,
        query_control=QueryControl(
            pagination=Pagination(index=0, size=10),
            sort_orders=[SortOrder(column="finished_at", ascending=False)],
        ),
    )
    return [r.name for r in rows]


def test_mixed_offsets_sort_by_instant(targets):
    storage, _ = targets
    # b is the same instant as a; c is 1h after a. b is 2h before c, but its
    # wall-clock text ('09:00') would sort it 4h before c under the old form.
    _add(storage, "a", datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc))
    _add(storage, "b", datetime(2026, 1, 1, 9, 0, tzinfo=MINUS_3))
    _add(storage, "c", datetime(2026, 1, 1, 13, 0, tzinfo=timezone.utc))
    # d is 30m after c, at -03:00: under the old wall-clock text ('10:30') it
    # would have sorted below a and c.
    _add(storage, "d", datetime(2026, 1, 1, 10, 30, tzinfo=MINUS_3))

    names = _sorted_names(storage)
    assert names[:2] == ["d", "c"]
    assert set(names[2:]) == {"a", "b"}


def test_column_is_utc_json_keeps_offset(targets):
    storage, table = targets
    target = _add(storage, "b", datetime(2026, 1, 1, 9, 0, tzinfo=MINUS_3))
    with storage._engine.begin() as conn:  # pylint: disable=protected-access
        column = conn.execute(
            text(f"SELECT finished_at FROM {table} WHERE uuid = :u"),
            {"u": target.uuid},
        ).scalar_one()
    assert str(column).startswith("2026-01-01 12:00:00")

    loaded = storage.get_by_uuid(target.uuid)
    assert loaded.finished_at == datetime(2026, 1, 1, 9, 0, tzinfo=MINUS_3)
    assert loaded.finished_at.utcoffset() == timedelta(hours=-3)


def test_unfinished_stays_null(targets):
    storage, table = targets
    target = _add(storage, "pending", None)
    with storage._engine.begin() as conn:  # pylint: disable=protected-access
        column = conn.execute(
            text(f"SELECT finished_at FROM {table} WHERE uuid = :u"),
            {"u": target.uuid},
        ).scalar_one()
    assert column is None
    assert storage.get_by_uuid(target.uuid).finished_at is None
