# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the lineage indexer (gbserver.lineage.indexer)."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import requests

from gbserver.lineage import indexer as idx
from gbserver.storage.stored_lineage_row import JobStore
from gbserver.storage.stored_target_run import StoredTargetRun

# The registry resolves nothing, so lineage_view keeps every uuid as-is: these
# tests are about the scan, not mem:// filtering (see test_mem_artifacts).
_NO_ARTIFACTS = SimpleNamespace(get_by_uuid=lambda uuid: None)


@pytest.fixture(autouse=True)
def _standalone_by_default():
    """Most tests here exercise scanning, which only runs unseeded in standalone.

    Pinned so the suite means the same under any GB_ENVIRONMENT; the tests about
    the non-standalone rule patch ``is_standalone`` themselves, inside this.
    """
    with patch.object(idx, "is_standalone_server", return_value=True):
        yield


class _KV:
    def __init__(self):
        self.values = {}

    def get_value(self, key):
        return self.values.get(key)

    def set_value(self, key, value):
        self.values[key] = value

    def compare_and_set(self, key, expected, value):
        if self.values.get(key) != expected:
            return False
        self.set_value(key, value)
        return True


def _storage():
    return SimpleNamespace(kv_pair_storage=_KV(), artifact_registry=_NO_ARTIFACTS)


def _artifact(uri, type="dataset"):
    return SimpleNamespace(
        metadata={"uri": uri, "namespace": "ns", "name": uri}, name=uri, type=type
    )


def _run(run_id, created_at, state="finished", job_id="t1", outputs=("out",)):
    config = {"job_name": "train", "job_namespace": "space/build"}
    if job_id:
        config.update({"job_id": job_id, "release_id": "b1", "owner": "u"})
    return SimpleNamespace(
        id=run_id,
        name="train",
        created_at=created_at,
        state=state,
        config=config,
        tags=["build_id=b1", f"target_id={job_id}"],
        used_artifacts=lambda: [_artifact("in")],
        logged_artifacts=lambda: [_artifact(o) for o in outputs],
    )


def _indexed_runs():
    """The W&B indexer's ``writer`` collaborator, read like the old sink: one
    ``write_job`` call per run indexed, so a side effect on it fails that run."""
    writer = MagicMock()

    def index(job, **kwargs):
        writer.write_job(job, **kwargs)
        return True

    writer.index_job_entry.side_effect = index
    return writer


def _indexer(runs):
    """The W&B indexer, its API, and its ``writer`` (which is all it writes)."""
    api = MagicMock()
    api.runs.return_value = runs
    writer = _indexed_runs()
    sink = MagicMock()
    ix = idx.WandBLineageIndexer(sink=sink, api=api, writer=writer)
    # These tests exercise the scan itself from an empty checkpoint; the
    # standalone seed-from-latest rule has its own test.
    ix._seeds_when_standalone = False
    # Nothing goes to gb_lineage_job from W&B.
    sink.write_job.side_effect = AssertionError("W&B runs are not copied")
    return ix, api, writer


def _checkpoint(storage, provider="wandb"):
    """Get the checkpoint for a provider. Defaults to wandb for W&B tests."""
    key = idx._checkpoint_key_for_provider(provider)
    return storage.kv_pair_storage.values.get(key)


@pytest.fixture(autouse=True)
def _project(monkeypatch):
    monkeypatch.setattr(
        idx.WandBLineageIndexer, "_project_path", staticmethod(lambda: "e/p")
    )


# -- source resolution ------------------------------------------------------


@pytest.mark.parametrize(
    "provider,expected",
    [
        ("none", idx.INDEXER_SOURCE_ADMIN_DB),
        ("db", idx.INDEXER_SOURCE_LINEAGE_JOB),
        ("wandb", idx.INDEXER_SOURCE_LINEAGE_STORE),
    ],
)
@pytest.mark.parametrize("standalone", [True, False])
def test_source_follows_provider_in_every_mode(standalone, provider, expected):
    with (
        patch("gbcommon.types.gbenvconfig.is_standalone", return_value=standalone),
        patch.object(idx, "_resolve_lineage_provider", return_value=provider),
    ):
        assert idx.resolve_indexer_source() == expected


# -- create_indexer ---------------------------------------------------------


@pytest.mark.parametrize(
    "source,cls",
    [
        (idx.INDEXER_SOURCE_ADMIN_DB, idx.TargetLineageIndexer),
        (idx.INDEXER_SOURCE_LINEAGE_JOB, idx.LineageJobIndexer),
        (idx.INDEXER_SOURCE_LINEAGE_STORE, idx.WandBLineageIndexer),
    ],
)
def test_create_indexer_per_source(source, cls):
    sink = MagicMock()
    ix = idx.create_indexer(source, sink=sink)
    assert isinstance(ix, cls)
    assert ix._sink is sink


# -- lineage_job source -----------------------------------------------------


def _job_record(job_id, recorded_at, entry=True):
    from gbserver.storage.stored_lineage_job import StoredLineageJob

    attributes = {}
    if entry:
        attributes["entry"] = {
            "event": {
                "job": {"namespace": "space/build", "name": "t"},
                "job_details": {"job_id": job_id},
                "sources": [{"uri": f"s3://bucket/in-{job_id}"}],
                "targets": [{"uri": f"s3://bucket/out-{job_id}"}],
            },
            "build_id": "b1",
            "target_run_uuid": job_id,
        }
    return StoredLineageJob(
        job_id=job_id, recorded_at=recorded_at, attributes=attributes
    )


def _admin_with_jobs(jobs, keyset=True):
    kv = {}
    storage = MagicMock()

    def recorded_after(cutoff, after, limit):
        ordered = sorted(
            (j for j in jobs if j.recorded_at), key=lambda j: (j.recorded_at, j.job_id)
        )
        if cutoff:
            ordered = [j for j in ordered if j.recorded_at >= cutoff]
        if after is not None:
            ordered = [j for j in ordered if (j.recorded_at, j.job_id) > after]
        return ordered[:limit]

    if keyset:
        storage.lineage_job_storage.get_recorded_after.side_effect = recorded_after
    else:
        storage.lineage_job_storage.get_recorded_after.side_effect = NotImplementedError

    def newest_first(_where=None, query_control=None):
        page = query_control.pagination
        ordered = sorted(jobs, key=lambda j: j.recorded_at, reverse=True)
        return ordered[page.index * page.size : (page.index + 1) * page.size]

    storage.lineage_job_storage.get_by_where.side_effect = newest_first
    storage.lineage_job_storage.get_jobs_by_id.side_effect = lambda ids: {
        j.job_id: j for j in jobs if j.job_id in ids
    }
    storage.kv_pair_storage.get_value.side_effect = kv.get
    storage.kv_pair_storage.set_value.side_effect = kv.__setitem__

    def compare_and_set(key, expected, value):
        if kv.get(key) != expected:
            return False
        kv[key] = value
        return True

    storage.kv_pair_storage.compare_and_set.side_effect = compare_and_set
    return storage, kv


def test_lineage_job_indexer_reads_in_order_and_checkpoints():
    jobs = [
        _job_record("j2", "2026-01-02T00:00:00.000000+00:00"),
        _job_record("j1", "2026-01-01T00:00:00.000000+00:00"),
    ]
    storage, kv = _admin_with_jobs(jobs)
    # The writer collaborator indexes, not the sink: the index is the indexer's.
    writer = MagicMock()
    writer.index_job_records.side_effect = len
    ix = idx.LineageJobIndexer(sink=MagicMock(), writer=writer)
    with patch.object(idx, "_resolve_lineage_provider", return_value="db"):
        assert ix.scan_once(storage) == 2
        (batch,) = [c.args[0] for c in writer.index_job_records.call_args_list]
        assert [j.job_id for j in batch] == ["j1", "j2"]
        cp = kv["lineage_index_checkpoint:gb_lineage_job"]
        assert cp["timestamp"] == "2026-01-02T00:00:00.000000+00:00"
        # Nothing new: nothing re-read.
        assert ix.scan_once(storage) == 0


def test_db_sink_record_only_then_index_dedups():
    """The store records; only the indexer writes rows. Both halves, in order."""
    from gbserver.lineage.db_jobstats import DBLineageStore
    from gbserver.lineage.index_writer import LineageIndexWriter

    rows, jobs = MagicMock(), MagicMock()
    jobs.get_job.return_value = None
    store = DBLineageStore(job_storage=jobs)
    event = _job_record("j1", "x").attributes["entry"]["event"]
    with patch("gbserver.lineage.index_writer.upsert_row") as upsert_row:
        store.write_job(event, build_id="b1", target_run_uuid="j1")
        # The store cannot write a row -- it has no index storage at all now.
        upsert_row.assert_not_called()
        record = jobs.add.call_args.args[0]
        assert record.attributes["entry"]["events"] == [event]

        reader = LineageIndexWriter(storage=rows)
        assert reader.index_job_record(record) is True
        assert reader.index_job_record(record) is True
        # Every pass goes through upsert_row, which merges into an existing row.
        assert upsert_row.call_count == 2
        jobs.add.assert_called_once()


def test_index_job_records_bulk_adds_new_and_merges_existing():
    from gbserver.lineage.index_writer import LineageIndexWriter
    from gbserver.storage.stored_lineage_row import StoredLineageRow

    def row(job_id, inp, out):
        return StoredLineageRow(job_id=job_id, input=inp, output=out).model_dump(
            mode="json", exclude={"uuid"}
        )

    new = _job_record("new", "x", entry=False)
    new.attributes["entry"] = {
        "rows": [row("new", "a", "b"), row("new", "a", "b"), row("new", "", "b")]
    }
    old = _job_record("old", "x", entry=False)
    old.attributes["entry"] = {"rows": [row("old", "c", "d")]}

    rows = MagicMock()
    rows.get_rows_by_jobs.return_value = [MagicMock(job_id="old")]
    store = LineageIndexWriter(storage=rows)
    with patch("gbserver.lineage.index_writer.upsert_row") as upsert_row:
        assert store.index_job_records([new, old]) == 2
    # One bulk add: the duplicate collapsed, the superseded terminal dropped.
    (added,) = rows.add.call_args.args
    assert [(r.input, r.output) for r in added] == [("a", "b")]
    # The job that already had rows is merged row by row (dedup).
    assert [c.args[1].job_id for c in upsert_row.call_args_list] == ["old"]


def test_index_job_record_without_entry_is_skipped():
    from gbserver.lineage.index_writer import LineageIndexWriter

    store = LineageIndexWriter(storage=MagicMock())
    assert store.index_job_record(_job_record("j1", "x", entry=False)) is False


# -- run conversion ---------------------------------------------------------


def test_run_to_job_uses_config_namespace_not_entity_project():
    job = idx.wandb_run_to_job(_run("r1", "2026-01-01T00:00:00"))
    assert job["job"]["namespace"] == "space/build"
    assert job["job_details"]["job_id"] == "t1"
    assert [s["uri"] for s in job["sources"]] == ["in"]
    assert [t["uri"] for t in job["targets"]] == ["out"]


def test_run_to_job_drops_wandb_system_artifacts():
    # wandb attaches e.g. run-<id>-history once someone opens the run's charts;
    # it must not become a dataset in the index. Filtering is by type, so an
    # artifact whose *name* starts with "run-" is still kept.
    run = _run("r1", "2026-01-01T00:00:00")
    run.logged_artifacts = lambda: [
        _artifact("out"),
        _artifact("run-r1-history", type="wandb-history"),
        _artifact("run-r1-events", type="wandb-events"),
        _artifact("run-r1-samples", type="run_table"),
        _artifact("run-model", type="model"),
    ]
    job = idx.wandb_run_to_job(run)
    assert [t["uri"] for t in job["targets"]] == ["out", "run-model"]


def test_run_without_job_id_is_not_lineage():
    assert idx.wandb_run_to_job(_run("r1", "t", job_id=None)) is None


# -- W&B scanning -----------------------------------------------------------

D1, D2, D3 = "2026-01-01T00:00:00Z", "2026-01-02T00:00:00Z", "2026-01-03T00:00:00Z"


def test_scan_checkpoints_the_timestamp_and_the_ids_done_on_it():
    storage = _storage()
    ix, api, sink = _indexer([_run("r1", D1, job_id="j1"), _run("r2", D2, job_id="j2")])

    assert ix.scan_once(storage) == 2
    assert sink.write_job.call_count == 2
    assert _checkpoint(storage) == {
        "timestamp": D2,
        "item_ids": ["r2"],
        "version": 1,
    }

    api.runs.return_value = []
    ix.scan_once(storage)
    assert api.runs.call_args.kwargs["filters"] == {"createdAt": {"$gte": D2}}


def test_first_scan_reads_from_the_beginning():
    ix, api, _ = _indexer([])
    ix.scan_once(_storage())
    assert api.runs.call_args.kwargs["filters"] == {}


def test_a_stale_running_run_is_indexed_and_does_not_stop_scan():
    """A run still "running" long past the age cap is a writer that died before
    finish(); waiting on it would pin the scan forever. (A fresh one is pending:
    see test_running_wandb_run_is_pending_until_it_finishes_or_ages_out.)"""
    storage = _storage()
    ix, _, _ = _indexer(
        [
            _run("r1", D1, job_id="j1"),
            _run("r2", D2, job_id="j2", state="running"),
            _run("r3", D3, job_id="j3"),
        ]
    )
    assert ix.scan_once(storage) == 3
    assert _checkpoint(storage)["timestamp"] == D3


def test_a_fresh_running_lineage_run_holds_only_the_checkpoint():
    """Its artifacts and job_id are still being logged: it is not indexed yet and
    the checkpoint stays behind it, but the runs after it are indexed now and
    remembered, so one stuck writer does not hold up everyone's lineage."""
    storage = _storage()
    recent = (datetime.now(timezone.utc) - timedelta(minutes=1)).replace(tzinfo=None)
    later = (recent + timedelta(seconds=30)).isoformat()
    runs = [
        _run("r1", D1, job_id="j1"),
        _run("r2", recent.isoformat(), job_id="j2", state="running"),
        _run("r3", later, job_id="j3"),
    ]
    ix, _, sink = _indexer(runs)
    ix.settle_grace_s = 0  # isolate the running rule from the settle grace
    assert ix.scan_once(storage) == 2  # r1 and r3, not r2
    checkpoint = _checkpoint(storage)
    assert checkpoint["timestamp"] == D1
    assert set(checkpoint["done_ahead"]) == {"r3"}

    # Next scan: r2 still running, r3 is not redone.
    sink.write_job.reset_mock()
    assert ix.scan_once(storage) == 0
    sink.write_job.assert_not_called()

    # r2 finishes: it is indexed and the checkpoint moves across r3 too.
    runs[1].state = "finished"
    assert ix.scan_once(storage) == 1
    checkpoint = _checkpoint(storage)
    assert checkpoint["item_ids"] == ["r3"]
    assert "done_ahead" not in checkpoint


def test_jobs_past_a_held_one_stop_at_the_done_ahead_cap(monkeypatch):
    monkeypatch.setattr(idx, "_MAX_DONE_AHEAD", 1)
    storage = _storage()
    recent = (datetime.now(timezone.utc) - timedelta(minutes=1)).replace(tzinfo=None)
    ix, _, _ = _indexer(
        [
            _run("r1", D1, job_id="j1"),
            _run("r2", recent.isoformat(), job_id="j2", state="running"),
            _run("r3", (recent + timedelta(seconds=10)).isoformat(), job_id="j3"),
            _run("r4", (recent + timedelta(seconds=20)).isoformat(), job_id="j4"),
        ]
    )
    ix.settle_grace_s = 0
    assert ix.scan_once(storage) == 2  # r1, r3; r4 waits
    assert set(_checkpoint(storage)["done_ahead"]) == {"r3"}


def test_a_fresh_running_unrelated_run_does_not_stop_the_scan():
    """A training run in the shared project (no job_id, not the lineage job_type)
    is skipped, not waited on."""
    storage = _storage()
    recent = (datetime.now(timezone.utc) - timedelta(minutes=1)).replace(tzinfo=None)
    later = (recent + timedelta(seconds=30)).isoformat()
    ix, _, _ = _indexer(
        [
            _run("r1", D1, job_id="j1"),
            _run("r2", recent.isoformat(), job_id=None, state="running"),
            _run("r3", later, job_id="j3"),
        ]
    )
    ix.settle_grace_s = 0
    assert ix.scan_once(storage) == 2
    assert _checkpoint(storage)["timestamp"] == later


def test_runs_on_the_same_instant_are_all_indexed_across_a_crash():
    """Two runs on one second: the first is done, the next scan picks up the second."""
    storage = _storage()
    ix, api, sink = _indexer([_run("r1", D1, job_id="j1"), _run("r2", D1, job_id="j2")])
    sink.write_job.side_effect = lambda job, **kw: (
        (_ for _ in ()).throw(RuntimeError("crash"))
        if job["run"]["runId"] == "r2"
        else None
    )
    assert ix.scan_once(storage) == 1
    assert _checkpoint(storage)["item_ids"] == ["r1"]

    sink.write_job.reset_mock(side_effect=True)
    assert ix.scan_once(storage) == 1
    assert [c.args[0]["run"]["runId"] for c in sink.write_job.call_args_list] == ["r2"]
    assert _checkpoint(storage) == {
        "timestamp": D1,
        "item_ids": ["r1", "r2"],
        "version": 1,
    }


def test_caught_up_scan_neither_reindexes_nor_writes_the_checkpoint():
    storage = _storage()
    ix, _, sink = _indexer([_run("r1", D1, job_id="j1"), _run("r2", D2, job_id="j2")])
    ix.scan_once(storage)
    sink.write_job.reset_mock()
    with patch.object(storage.kv_pair_storage, "set_value") as set_value:
        assert ix.scan_once(storage) == 0
    sink.write_job.assert_not_called()
    set_value.assert_not_called()


def test_failing_run_retries_per_run_then_is_skipped():
    storage = _storage()
    # Same job_id on both: the attempt count must still be per run.
    ix, _, sink = _indexer([_run("r1", D1), _run("r2", D2)])
    sink.write_job.side_effect = lambda job, **kw: (
        (_ for _ in ()).throw(RuntimeError("boom"))
        if job["run"]["runId"] == "r1"
        else None
    )
    for _ in range(idx._MAX_JOB_ATTEMPTS - 1):
        assert ix.scan_once(storage) == 0
        assert _checkpoint(storage) is None
    assert ix.scan_once(storage) == 1
    assert _checkpoint(storage)["timestamp"] == D2


def test_non_lineage_run_advances_checkpoint_without_writing():
    storage = _storage()
    ix, _, sink = _indexer([_run("r1", D1, job_id=None)])
    assert ix.scan_once(storage) == 0
    sink.write_job.assert_not_called()
    assert _checkpoint(storage)["timestamp"] == D1


# -- W&B seeding ------------------------------------------------------------


def test_wandb_seed_by_timestamp_is_spelled_like_created_at():
    """A seed reads like a checkpoint a scan wrote: UTC with a trailing Z."""
    ix, api, _ = _indexer([])
    storage = _storage()
    assert ix.seed_if_absent(storage, "2026-01-01T03:00:00+03:00") is True
    assert _checkpoint(storage)["timestamp"] == D1
    api.runs.assert_not_called()


def test_wandb_seeded_timestamp_is_the_scan_filter():
    ix, api, _ = _indexer([])
    storage = _storage()
    ix.seed_if_absent(storage, D2)
    ix.scan_once(storage)
    assert api.runs.call_args.kwargs["filters"] == {"createdAt": {"$gte": D2}}


def test_seed_never_overwrites_without_force():
    ix, api, _ = _indexer([])
    storage = _storage()
    key = idx._checkpoint_key_for_provider("wandb")
    storage.kv_pair_storage.set_value(key, {"timestamp": D1})
    assert ix.seed_if_absent(storage, D2) is False
    assert ix.seed_if_absent(storage, "all") is False
    assert _checkpoint(storage)["timestamp"] == D1
    api.runs.assert_not_called()


def test_seed_all_writes_the_from_beginning_mark_and_scans_unfiltered():
    """``all`` must be explicit: outside standalone, absence means "nothing yet"."""
    ix, api, _ = _indexer([])
    storage = _storage()
    assert ix.seed_if_absent(storage, "all") is True
    assert _checkpoint(storage)["timestamp"] == "1970-01-01T00:00:00Z"
    with patch.object(idx, "is_standalone_server", return_value=False):
        ix.scan_once(storage)
    # A full read, not a $gte filter on the sentinel date.
    assert "createdAt" not in (api.runs.call_args.kwargs.get("filters") or {})


def test_force_replaces_only_once_the_new_anchor_resolves():
    ix, _, _ = _indexer([])
    storage = _storage()
    key = idx._checkpoint_key_for_provider("wandb")
    storage.kv_pair_storage.set_value(key, {"timestamp": D1})
    with pytest.raises(idx.LineageSeedError):
        ix.seed_if_absent(storage, "not-a-time", force=True)
    assert _checkpoint(storage)["timestamp"] == D1
    assert ix.seed_if_absent(storage, D2, force=True) is True
    assert _checkpoint(storage)["timestamp"] == D2


def test_seed_that_is_not_a_timestamp_raises():
    """A job_id (the old flag's value) is refused, not silently read as a date."""
    ix, _, _ = _indexer([])
    storage = _storage()
    with pytest.raises(idx.LineageSeedError):
        ix.seed_if_absent(storage, "3cd41742-fb87-4ead-9fce-84dba81f3edf")
    assert storage.kv_pair_storage.values == {}


def test_wandb_seed_from_latest_with_no_runs_raises():
    ix, _, _ = _indexer([])
    with pytest.raises(idx.LineageSeedError):
        ix.seed_if_absent(_storage(), "from-latest")


# -- gb_targets scanning (standalone) ---------------------------------------

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


def _ts(minutes):
    return (T0 + timedelta(minutes=minutes)).isoformat()


def _no_keyset_read(storage, cutoff, after):
    raise NotImplementedError("these tests drive the listed-keys read")


@pytest.fixture(autouse=True)
def _listed_keys_read():
    """Every test here drives the listed-keys read; the keyset read has its own."""
    with patch.object(idx, "_finished_after_page", side_effect=_no_keyset_read):
        yield


# Every target built by _target, by uuid: the scan lists keys, then loads the
# targets by uuid, which _load_targets_from_registry serves from here.
_TARGETS: dict[str, StoredTargetRun] = {}


@pytest.fixture(autouse=True)
def _load_targets_from_registry():
    _TARGETS.clear()
    with patch.object(
        idx,
        "_targets_by_uuid",
        side_effect=lambda storage, uuids: [_TARGETS.get(u) for u in uuids],
    ):
        yield


def _target(uuid, minutes, build_id="b1", artifacts=True):
    target = StoredTargetRun(
        uuid=uuid,
        build_id=build_id,
        environment_uri="env",
        finished_at=T0 + timedelta(minutes=minutes),
        input_artifacts={"in": "a-in"} if artifacts else {},
        output_artifacts={"out": ["a-out"]} if artifacts else {},
    )
    _TARGETS[uuid] = target
    return target


def _target_indexer(targets, indexed=()):
    """Targets are served newest-finished first, as the DB page would."""
    sink = MagicMock()
    # The builder is pure; one event per target is enough to drive the loop.
    sink.create_jobstats_for_target.side_effect = (
        lambda storage, target, build=None, view=None: (
            [{"job_id": target.uuid}],
            {},
        )
    )
    # "Already indexed" is a question about the index, which the writer collaborator
    # owns. Under this source gb_targets IS the job store, so there is no job
    # record to ask the sink about.
    writer = MagicMock()
    writer.has_rows_for_job.side_effect = lambda job_id: job_id in indexed
    writer.index_job_entry.return_value = True
    ix = idx.TargetLineageIndexer(sink=sink, writer=writer)
    ordered = sorted(targets, key=lambda t: t.finished_at, reverse=True)
    page = patch.object(
        idx,
        "_targets_page",
        side_effect=lambda storage, i, cutoff: ordered if i == 0 else [],
    )
    return ix, writer, page


def test_targets_are_indexed_oldest_first_across_builds():
    storage = _storage()
    ix, writer, page = _target_indexer(
        [_target("t2", 2, build_id="b2"), _target("t1", 1, build_id="b1")]
    )
    with page:
        with patch.object(idx, "_resolve_lineage_provider", return_value="none"):
            assert ix.scan_once(storage) == 2
    assert [
        c.kwargs["target_run_uuid"] for c in writer.index_job_entry.call_args_list
    ] == ["t1", "t2"]
    assert _checkpoint(storage, provider="none")["timestamp"] == _ts(2)


def test_targets_behind_the_checkpoint_are_not_read():
    storage = _storage()
    mark = {"timestamp": _ts(60), "item_ids": ["at"], "version": 1}
    key = idx._checkpoint_key_for_provider("none")
    storage.kv_pair_storage.set_value(key, dict(mark))
    ix, writer, page = _target_indexer(
        [_target("old", 58), _target("at", 60), _target("tie", 60), _target("new", 61)]
    )
    with page:
        with patch.object(idx, "_resolve_lineage_provider", return_value="none"):
            assert ix.scan_once(storage) == 2
    ids = [c.kwargs["target_run_uuid"] for c in writer.index_job_entry.call_args_list]
    # "at" is listed as done on the mark; "tie" shares its instant and is not.
    assert ids == ["tie", "new"]
    assert _checkpoint(storage, provider="none")["timestamp"] == _ts(61)
    assert _checkpoint(storage, provider="none")["item_ids"] == ["new"]


def test_target_scan_reads_past_a_page_that_reaches_the_checkpoint():
    """A newer row on a later page (SQLite text order) must still be read."""
    storage = _storage()
    key = idx._checkpoint_key_for_provider("none")
    storage.kv_pair_storage.set_value(key, {"timestamp": _ts(60), "item_ids": []})
    ix, rows, _ = _target_indexer([])
    rows.has_rows_for_job.return_value = False
    first = [_target(f"old{i}", 0) for i in range(idx._SCAN_PAGE_SIZE)]
    pages = [first, [_target("missorted", 61)]]
    with patch.object(
        idx,
        "_targets_page",
        side_effect=lambda storage, i, cutoff: pages[i] if i < len(pages) else [],
    ):
        with patch.object(idx, "_resolve_lineage_provider", return_value="none"):
            assert ix.scan_once(storage) == 1
    assert _checkpoint(storage, provider="none")["item_ids"] == ["missorted"]


def test_artifactless_targets_are_not_indexed():
    storage = _storage()
    ix, writer, page = _target_indexer(
        [_target("empty", 2, artifacts=False), _target("t3", 3)]
    )
    with page:
        with patch.object(idx, "_resolve_lineage_provider", return_value="none"):
            assert ix.scan_once(storage) == 1
    writer.index_job_entry.assert_called_once()
    assert _checkpoint(storage, provider="none")["timestamp"] == _ts(3)


# -- gb_targets seeding -----------------------------------------------------


def test_target_seed_by_timestamp_keeps_its_offset():
    """gb_targets' form: the aware isoformat, never rewritten to UTC."""
    storage = _storage()
    ix, _, _ = _target_indexer([])
    with patch.object(idx, "_resolve_lineage_provider", return_value="none"):
        assert ix.seed_if_absent(storage, "2026-01-01T02:05:00+02:00") is True
    assert (
        _checkpoint(storage, provider="none")["timestamp"]
        == "2026-01-01T02:05:00+02:00"
    )


def test_target_seed_indexes_from_that_instant_inclusive():
    storage = _storage()
    ix, writer, page = _target_indexer([_target("t1", 1), _target("t2", 5)])
    with patch.object(idx, "_resolve_lineage_provider", return_value="none"):
        ix.seed_if_absent(storage, _ts(5))
    with page:
        with patch.object(idx, "_resolve_lineage_provider", return_value="none"):
            ix.scan_once(storage)
    indexed = [
        c.kwargs["target_run_uuid"] for c in writer.index_job_entry.call_args_list
    ]
    assert "t2" in indexed


def test_target_seed_from_latest_takes_newest_finished():
    storage = _storage()
    ix, _, page = _target_indexer([_target("t1", 1), _target("t2", 2)])
    with page:
        with patch.object(idx, "_resolve_lineage_provider", return_value="none"):
            assert ix.seed_if_absent(storage, "from-latest") is True
    assert _checkpoint(storage, provider="none")["timestamp"] == _ts(2)


def test_target_seed_naive_timestamp_is_read_as_local():
    storage = _storage()
    ix, _, _ = _target_indexer([])
    with patch.object(idx, "_resolve_lineage_provider", return_value="none"):
        ix.seed_if_absent(storage, "2026-01-01T00:00:00")
    stored = datetime.fromisoformat(_checkpoint(storage, provider="none")["timestamp"])
    assert stored.tzinfo is not None
    assert stored.replace(tzinfo=None) == datetime(2026, 1, 1)


# -- DBLineageStore.write_job ----------------------------------------------


def test_db_store_write_job_delegates():
    from gbserver.lineage.db_jobstats import DBLineageStore

    store = DBLineageStore(job_storage=MagicMock())
    with patch.object(store, "_write_job") as inner:
        store.write_job({"x": 1}, build_id="b", target_run_uuid="t")
    inner.assert_called_once_with(
        {"x": 1},
        build_id="b",
        target_run_uuid="t",
        extra_tags=None,
        job_store=JobStore.OTHER,
    )


def test_each_source_stamps_its_job_store():
    """job_store names the store to follow for the job's full content.

    Stamped by the indexer, which writes the rows -- WANDB when it read the run
    from W&B, LINEAGE_JOB when it derived the rows from a job record.
    """
    from gbserver.lineage.index_writer import LineageIndexWriter

    rows = MagicMock()
    rows.get_rows_by_job.return_value = []
    rows.get_rows_by_jobs.return_value = []
    indexer = LineageIndexWriter(storage=rows)

    event = _job_record("j1", "x").attributes["entry"]["event"]
    indexer.index_job_entry(
        event, build_id="b", target_run_uuid="t", job_store=JobStore.WANDB
    )
    assert {r.args[0].job_store for r in rows.add.call_args_list} == {JobStore.WANDB}

    rows.add.reset_mock()
    indexer.index_job_record(_job_record("j2", "x"))
    assert {r.args[0].job_store for r in rows.add.call_args_list} == {
        JobStore.LINEAGE_JOB
    }

    rows.add.reset_mock()
    prebuilt = _job_record("j3", "x", entry=False)
    prebuilt.attributes["entry"] = {
        "rows": [{"job_id": "j3", "input": "a", "output": "b", "job_store": "other"}]
    }
    indexer.index_job_records([prebuilt])
    (added,) = rows.add.call_args.args
    assert [r.job_store for r in added] == [JobStore.LINEAGE_JOB]


def test_a_partly_indexed_target_is_completed_on_retry():
    """Rows already present must not short-circuit: the upsert is idempotent."""
    storage = _storage()
    ix, writer, page = _target_indexer([_target("t1", 1)])
    writer.has_rows_for_job.return_value = True
    with page:
        with patch.object(idx, "_resolve_lineage_provider", return_value="none"):
            assert ix.scan_once(storage) == 1
    assert writer.index_job_entry.call_count == 1


def test_a_scan_with_a_checkpoint_reads_only_targets_since_it_in_utc():
    """The SQL prefilter gets the checkpoint as a UTC instant; Python re-checks."""
    storage = SimpleNamespace(target_storage=MagicMock())
    storage.target_storage.get_successful_finished_since.return_value = [
        _target("before", 59),
        _target("after", 61),
    ]
    with patch.object(idx, "_successful_targets_page", side_effect=AssertionError):
        selected = idx.TargetLineageIndexer(
            sink=MagicMock(), writer=MagicMock()
        )._keys_since(
            storage,
            (T0 + timedelta(minutes=60))
            .astimezone(timezone(timedelta(hours=-3)))
            .isoformat(),
        )
    assert [uuid for _, uuid in selected] == ["after"]
    cutoff, page_index, _ = (
        storage.target_storage.get_successful_finished_since.call_args.args
    )
    assert cutoff == T0 + timedelta(minutes=60)
    assert cutoff.tzinfo == timezone.utc
    assert page_index == 0


def test_a_first_scan_reads_every_successful_target():
    storage = SimpleNamespace(target_storage=MagicMock())
    with patch.object(
        idx, "_successful_targets_page", side_effect=lambda storage, i: []
    ) as full:
        idx.TargetLineageIndexer(sink=MagicMock(), writer=MagicMock())._keys_since(
            storage, None
        )
    full.assert_called_once()
    storage.target_storage.get_successful_finished_since.assert_not_called()


# -- No checkpoint: automatic in standalone only ------------------------------


def _job_indexer(jobs, keyset=True):
    storage, kv = _admin_with_jobs(jobs, keyset=keyset)
    writer = MagicMock()
    writer.index_job_records.side_effect = len
    return idx.LineageJobIndexer(sink=MagicMock(), writer=writer), storage, kv, writer


def test_outside_standalone_no_checkpoint_indexes_nothing_until_seeded():
    jobs = [_job_record("j1", "2026-01-01T00:00:00.000000+00:00")]
    ix, storage, kv, writer = _job_indexer(jobs)
    with (
        patch.object(idx, "is_standalone_server", return_value=False),
        patch.object(idx.logger, "info") as info,
    ):
        assert ix.scan_once(storage) == 0
        assert ix.scan_once(storage) == 0
        notices = [c for c in info.call_args_list if "No lineage index" in c.args[0]]
        assert len(notices) == 1
        writer.index_job_records.assert_not_called()
        assert kv == {}
        # Seeded while running: the next scan picks it up, no restart.
        ix.seed_if_absent(storage, "all")
        assert ix.scan_once(storage) == 1


def test_in_standalone_no_checkpoint_still_indexes_everything():
    jobs = [
        _job_record("j1", "2026-01-01T00:00:00.000000+00:00"),
        _job_record("j2", "2026-01-02T00:00:00.000000+00:00"),
    ]
    ix, storage, _, _ = _job_indexer(jobs)
    with patch.object(idx, "is_standalone_server", return_value=True):
        assert ix.scan_once(storage) == 2


def test_the_from_beginning_mark_is_a_full_read():
    ix, storage, _, _ = _job_indexer([])
    ix.seed_if_absent(storage, "all")
    with patch.object(idx, "is_standalone_server", return_value=False):
        ix.scan_once(storage)
    read = storage.lineage_job_storage.get_recorded_after
    assert read.call_args.args[0] is None  # no cutoff


def test_the_from_beginning_mark_is_a_full_read_without_keyset():
    ix, storage, _, _ = _job_indexer([], keyset=False)
    ix.seed_if_absent(storage, "all")
    with (
        patch.object(idx, "is_standalone_server", return_value=False),
        patch.object(ix, "_keys_since", return_value=[]) as since,
    ):
        ix.scan_once(storage)
    assert since.call_args.args[1] is None


def test_standalone_indexer_honours_a_seeded_and_a_forced_checkpoint():
    storage = _storage()
    ix, writer, page = _target_indexer(
        [_target("t1", 1), _target("t2", 2), _target("t3", 3)]
    )
    with (
        page,
        patch.object(idx, "is_standalone_server", return_value=True),
        patch.object(idx, "_resolve_lineage_provider", return_value="none"),
    ):
        assert ix.seed_if_absent(storage, _ts(2)) is True
        assert ix.scan_once(storage) == 2  # t2 (inclusive) and t3
        assert ix.seed_if_absent(storage, _ts(1)) is False
        assert ix.seed_if_absent(storage, _ts(1), force=True) is True
        writer.index_job_entry.reset_mock()
        assert ix.scan_once(storage) == 3


# -- review fixes: settle grace, running runs, fresh Api, storage errors ------


def _event(job_id, sources, targets):
    return {
        "job": {"namespace": "space/build", "name": "t"},
        "job_details": {"job_id": job_id},
        "sources": [{"uri": u} for u in sources],
        "targets": [{"uri": u} for u in targets],
    }


def test_unsettled_job_is_not_taken_so_checkpoint_stays_behind():
    """A job newer than the grace is left for later: rows older than it may still
    commit, and a checkpoint moved past them would skip them for good."""
    now = datetime.now(timezone.utc)
    old = (now - timedelta(hours=1)).isoformat()
    fresh = now.isoformat()
    jobs = [_job_record("j1", old), _job_record("j2", fresh)]
    storage, kv = _admin_with_jobs(jobs)
    writer = MagicMock()
    writer.index_job_records.side_effect = len
    ix = idx.LineageJobIndexer(sink=MagicMock(), writer=writer)
    with patch.object(idx, "_resolve_lineage_provider", return_value="db"):
        assert ix.scan_once(storage) == 1
    assert kv["lineage_index_checkpoint:gb_lineage_job"]["timestamp"] == old


def test_running_wandb_run_is_pending_until_it_finishes_or_ages_out():
    ix, _, _ = _indexer([])
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    assert ix._is_pending(_run("r", now.isoformat(), state="running"))
    assert not ix._is_pending(_run("r", now.isoformat(), state="finished"))
    stale = (now - timedelta(hours=7)).isoformat()
    assert not ix._is_pending(_run("r", stale, state="running"))


def test_a_running_run_that_is_not_lineage_does_not_stall_the_scan():
    """The project is shared: a running training run (no job_id, not the lineage
    job_type) must not block the lineage runs created after it."""
    ix, _, _ = _indexer([])
    now = datetime.now(timezone.utc).replace(tzinfo=None).isoformat()
    assert not ix._is_pending(_run("r", now, state="running", job_id=None))
    marked = _run("r", now, state="running", job_id=None)
    marked.job_type = "gb-lineage-event"
    assert ix._is_pending(marked)


def test_wandb_api_is_fresh_per_scan(monkeypatch):
    """wandb.Api.runs caches by path+filters+order, so one long-lived Api would
    re-iterate the same cached list once caught up and never see new runs."""
    import sys

    created = []
    fake = SimpleNamespace(
        login=MagicMock(), Api=lambda: created.append(object()) or created[-1]
    )
    monkeypatch.setitem(sys.modules, "wandb", fake)
    ix = idx.WandBLineageIndexer(sink=MagicMock())
    first, second = ix._wandb_api(), ix._wandb_api()
    assert first is not second
    fake.login.assert_called_once()


def test_wandb_login_skips_the_network_check(monkeypatch):
    """Newer wandb verifies the key over the network at login by default and
    raises on an unreachable host; the indexer keeps the earlier no-verify login."""
    import sys

    from gbserver.types.constants import (
        GBSERVER_WANDB_API_KEY,
        GBSERVER_WANDB_BASE_URL,
    )

    fake = SimpleNamespace(login=MagicMock(), Api=MagicMock())
    monkeypatch.setitem(sys.modules, "wandb", fake)
    idx.WandBLineageIndexer(sink=MagicMock())._wandb_api()
    fake.login.assert_called_once_with(
        key=GBSERVER_WANDB_API_KEY, host=GBSERVER_WANDB_BASE_URL, verify=False
    )


def test_index_storage_error_propagates_instead_of_advancing():
    from gbserver.lineage.index_writer import LineageIndexWriter

    rows = MagicMock()
    rows.get_rows_by_job.return_value = []
    rows.add.side_effect = ConnectionError("db down")
    indexer = LineageIndexWriter(storage=rows)
    with pytest.raises(ConnectionError):
        indexer.index_job_record(_job_record("j1", "2026-01-01T00:00:00+00:00"))


def test_job_store_error_propagates():
    from gbserver.lineage.db_jobstats import DBLineageStore

    jobs = MagicMock()
    jobs.get_job.return_value = None
    jobs.add.side_effect = ConnectionError("db down")
    store = DBLineageStore(job_storage=jobs)
    with pytest.raises(ConnectionError):
        store.write_job(_event("j1", ["s3://b/in"], ["s3://b/out"]), "b1", "j1")


def test_target_events_are_recorded_in_one_write():
    """Presence of the job_id marks a target recorded, so all its outputs must
    land together; one write per output could leave the rest missing forever."""
    from gbserver.lineage.db_jobstats import DBLineageStore

    jobs = MagicMock()
    jobs.get_job.return_value = None
    store = DBLineageStore(job_storage=jobs)
    events = [
        _event("t1", ["s3://b/in"], ["s3://b/out1"]),
        _event("t1", ["s3://b/in"], ["s3://b/out2"]),
    ]
    store._write_events(events, build_id="b1", target_run_uuid="t1")
    (added,) = [c.args[0] for c in jobs.add.call_args_list]
    assert added.attributes["entry"]["events"] == events


def test_many_to_many_job_is_still_recorded():
    """No index form is an index gap, not a reason to lose the job record."""
    from gbserver.lineage.db_jobstats import DBLineageStore

    jobs = MagicMock()
    jobs.get_job.return_value = None
    store = DBLineageStore(job_storage=jobs)
    store.write_job(
        _event("j1", ["s3://b/a", "s3://b/b"], ["s3://b/c", "s3://b/d"]), "b1", "j1"
    )
    jobs.add.assert_called_once()


def test_over_long_job_id_is_rejected_before_the_db():
    from gbserver.lineage.merge import REJECTED, upsert_job
    from gbserver.storage.stored_lineage_job import StoredLineageJob

    jobs = MagicMock()
    assert upsert_job(jobs, StoredLineageJob(job_id="x" * 257)) == REJECTED
    jobs.add.assert_not_called()


# -- outages, poison records, clocks, concurrent seeds ------------------------


class OperationalError(Exception):
    """Stands in for sqlalchemy's: matched by name, like a driver's subclass."""


def test_storage_outage_never_counts_toward_giving_up():
    """An outage of any length must not skip a job: only its own failures count."""
    storage = _storage()
    ix, _, sink = _indexer([_run("r1", D1), _run("r2", D2)])
    sink.write_job.side_effect = OperationalError("database is locked")
    for _ in range(idx._MAX_JOB_ATTEMPTS * 3):
        assert ix.scan_once(storage) == 0
        assert _checkpoint(storage) is None
    sink.write_job.side_effect = None
    assert ix.scan_once(storage) == 2
    assert _checkpoint(storage)["timestamp"] == D2


@pytest.mark.parametrize(
    "exc, transient",
    [
        (OperationalError("x"), True),
        (ConnectionError("x"), True),
        (TimeoutError("x"), True),
        (RuntimeError("database is locked"), True),
        (RuntimeError("wrapped"), False),
        (ValueError("bad job"), False),
        # Deterministic despite the class: retrying would pin the checkpoint.
        (OperationalError("no such column: tags"), False),
        (OperationalError("canceling statement due to statement timeout"), False),
    ],
)
def test_transient_classification(exc, transient):
    assert idx._is_transient_error(exc) is transient


def test_transient_cause_is_found_through_the_chain():
    try:
        try:
            raise ConnectionError("reset")
        except ConnectionError as inner:
            raise RuntimeError("write failed") from inner
    except RuntimeError as exc:
        assert idx._is_transient_error(exc) is True


def test_db_source_gives_up_on_a_poison_record_alone():
    """One record that always fails is retried, then skipped; the rest index."""
    old = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    older = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
    jobs = [_job_record("bad", older), _job_record("good", old)]
    ix, storage, kv, writer = _job_indexer(jobs)
    writer.index_job_records.side_effect = ValueError("batch failed")
    writer.index_job_record.side_effect = lambda job: (
        (_ for _ in ()).throw(ValueError("poison")) if job.job_id == "bad" else True
    )
    with patch.object(idx, "_resolve_lineage_provider", return_value="db"):
        for _ in range(idx._MAX_JOB_ATTEMPTS - 1):
            assert ix.scan_once(storage) == 0
            assert "lineage_index_checkpoint:gb_lineage_job" not in kv
        assert ix.scan_once(storage) == 1
    assert kv["lineage_index_checkpoint:gb_lineage_job"]["timestamp"] == old


def test_db_source_outage_keeps_the_checkpoint_and_counts_nothing():
    old = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    ix, storage, kv, writer = _job_indexer([_job_record("j1", old)])
    writer.index_job_records.side_effect = OperationalError("could not connect")
    with patch.object(idx, "_resolve_lineage_provider", return_value="db"):
        for _ in range(idx._MAX_JOB_ATTEMPTS * 2):
            assert ix.scan_once(storage) == 0
    assert "lineage_index_checkpoint:gb_lineage_job" not in kv
    assert ix._failed_attempts == {}
    writer.index_job_record.assert_not_called()


def test_db_source_stops_at_an_unsettled_record_instead_of_stepping_past():
    """A settled record behind an unsettled one waits: taking it would move the
    checkpoint over the unsettled one."""
    now = datetime.now(timezone.utc)
    old = (now - timedelta(hours=1)).isoformat()
    fresh = (now - timedelta(seconds=1)).isoformat()
    jobs = [_job_record("j1", old), _job_record("j2", fresh)]
    ix, storage, kv, rows = _job_indexer(jobs)
    with (
        patch.object(idx, "_resolve_lineage_provider", return_value="db"),
        patch.object(ix, "_is_settled_at", side_effect=lambda ts: ts != fresh),
    ):
        assert ix.scan_once(storage) == 1
    assert kv["lineage_index_checkpoint:gb_lineage_job"]["timestamp"] == old


def test_db_source_holds_only_keys_and_loads_records_per_batch(monkeypatch):
    monkeypatch.setattr(idx, "_CHECKPOINT_EVERY", 2)
    base = datetime.now(timezone.utc) - timedelta(hours=5)
    jobs = [
        _job_record(f"j{i}", (base + timedelta(minutes=i)).isoformat())
        for i in range(5)
    ]
    ix, storage, kv, rows = _job_indexer(jobs, keyset=False)
    with patch.object(idx, "_resolve_lineage_provider", return_value="db"):
        assert ix.scan_once(storage) == 5
    loads = storage.lineage_job_storage.get_jobs_by_id.call_args_list
    assert [len(c.args[0]) for c in loads] == [2, 2, 1]


def test_db_source_reads_records_by_keyset_a_page_at_a_time(monkeypatch):
    """Memory is one page: records are read by (recorded_at, job_id) keyset,
    never listed whole, and the checkpoint advances per batch."""
    monkeypatch.setattr(idx, "_CHECKPOINT_EVERY", 2)
    monkeypatch.setattr(idx, "_SCAN_PAGE_SIZE", 2)
    base = datetime.now(timezone.utc) - timedelta(hours=5)
    jobs = [
        _job_record(f"j{i}", (base + timedelta(minutes=i)).isoformat())
        for i in range(5)
    ]
    ix, storage, kv, writer = _job_indexer(jobs)
    with patch.object(idx, "_resolve_lineage_provider", return_value="db"):
        assert ix.scan_once(storage) == 5
    reads = storage.lineage_job_storage.get_recorded_after.call_args_list
    assert [c.args[1] for c in reads] == [
        None,
        (jobs[1].recorded_at, "j1"),
        (jobs[3].recorded_at, "j3"),
    ]
    storage.lineage_job_storage.get_jobs_by_id.assert_not_called()
    storage.lineage_job_storage.get_by_where.assert_not_called()
    assert [len(c.args[0]) for c in writer.index_job_records.call_args_list] == [
        2,
        2,
        1,
    ]


def test_db_source_keyset_reads_a_record_moved_forward_by_a_merge(monkeypatch):
    """A merge moves recorded_at forward: under keyset the record is read later,
    and none behind the cursor is skipped."""
    monkeypatch.setattr(idx, "_CHECKPOINT_EVERY", 10)
    monkeypatch.setattr(idx, "_SCAN_PAGE_SIZE", 2)
    base = datetime.now(timezone.utc) - timedelta(hours=5)
    jobs = [
        _job_record(f"j{i}", (base + timedelta(minutes=i)).isoformat())
        for i in range(4)
    ]
    ix, storage, kv, writer = _job_indexer(jobs)
    real = storage.lineage_job_storage.get_recorded_after.side_effect
    moved = []

    def merge_after_first_page(cutoff, after, limit):
        page = real(cutoff, after, limit)
        if after is None and not moved:
            # j0, already read, is merged and moves past everything else.
            jobs[0].recorded_at = (base + timedelta(minutes=30)).isoformat()
            moved.append(True)
        return page

    storage.lineage_job_storage.get_recorded_after.side_effect = merge_after_first_page
    with patch.object(idx, "_resolve_lineage_provider", return_value="db"):
        ix.scan_once(storage)
    indexed = [
        j.job_id for c in writer.index_job_records.call_args_list for j in c.args[0]
    ]
    assert set(indexed) >= {"j1", "j2", "j3"}


def test_wandb_zoneless_created_at_is_utc_on_any_host_clock(monkeypatch):
    """W&B returns createdAt without an offset; it is UTC, not the host's zone."""
    import time

    monkeypatch.setenv("TZ", "Asia/Tokyo")
    time.tzset()
    try:
        ix, _, _ = _indexer([])
        just_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
        parsed = ix._parse_job_ts(just_now)
        # Read as local Tokyo time it would look 9h old: a running run would
        # pass the 6h cap at once instead of being held.
        assert parsed.utcoffset() == timedelta(0)
        assert abs((datetime.now(timezone.utc) - parsed).total_seconds()) < 60
    finally:
        monkeypatch.delenv("TZ")
        time.tzset()


def test_a_forced_reseed_during_a_scan_is_not_overwritten():
    storage = _storage()
    ix, _, sink = _indexer([_run("r1", D1), _run("r2", D2)])
    reseeded = {"done": False}

    def reseed_mid_scan(job, **kw):
        if not reseeded["done"]:
            reseeded["done"] = True
            other, _, _ = _indexer([])
            other._write_timestamp(storage, "2025-06-01T00:00:00Z")

    sink.write_job.side_effect = reseed_mid_scan
    ix.scan_once(storage)
    assert _checkpoint(storage)["timestamp"] == "2025-06-01T00:00:00Z"


def test_standalone_wandb_without_checkpoint_seeds_latest_instead_of_backfilling():
    storage = _storage()
    runs = [_run("r1", D1), _run("r2", D2)]
    ix, api, sink = _indexer(runs)
    ix._seeds_when_standalone = True
    api.runs.side_effect = lambda path, **kw: (
        [runs[-1]] if kw.get("order") == "-created_at" else runs
    )
    assert ix.scan_once(storage) == 0
    sink.write_job.assert_not_called()
    assert _checkpoint(storage)["timestamp"] == D2


def test_settle_grace_reads_the_environment(monkeypatch):
    monkeypatch.setenv("GBSERVER_LINEAGE_INDEX_SETTLE_GRACE_S", "600")
    assert idx._settle_grace_from_env() == 600.0
    monkeypatch.setenv("GBSERVER_LINEAGE_INDEX_SETTLE_GRACE_S", "nope")
    assert idx._settle_grace_from_env() == 360.0


def test_wandb_indexer_writes_only_the_index_never_gb_lineage_job():
    storage = _storage()
    api = MagicMock()
    api.runs.return_value = [_run("r1", D1, job_id="j1")]
    sink, writer = MagicMock(), MagicMock()
    ix = idx.WandBLineageIndexer(sink=sink, api=api, writer=writer)
    ix._seeds_when_standalone = False
    assert ix.scan_once(storage) == 1
    writer.index_job_entry.assert_called_once()
    assert writer.index_job_entry.call_args.kwargs["job_store"] == idx.JobStore.WANDB
    assert not sink.method_calls


def test_wandb_indexes_a_just_created_finished_run_without_waiting():
    """No settle grace on W&B: createdAt is server-set and the run is listed from
    then on, so a finished run is indexed on the next scan."""
    storage = _storage()
    just_now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
    ix, _, rows = _indexer([_run("r1", just_now, job_id="j1")])
    assert ix.settle_grace_s == 0
    assert ix.scan_once(storage) == 1
    assert _checkpoint(storage)["timestamp"] == just_now


def test_wandb_ignores_the_settle_grace_environment(monkeypatch):
    monkeypatch.setenv("GBSERVER_LINEAGE_INDEX_SETTLE_GRACE_S", "600")
    ix, _, _ = _indexer([])
    assert ix.settle_grace_s == 0


# -- issue 530: checkpoint robustness ------------------------------------------


class CommError(Exception):
    """Stands in for wandb's: the HTTPError it wraps is on ``exc``."""

    def __init__(self, msg, exc=None):
        super().__init__(msg)
        self.exc = exc


def _http_error(status):
    error = Exception(f"HTTP {status}")
    error.response = SimpleNamespace(status_code=status)
    return error


@pytest.mark.parametrize(
    "exc, transient",
    [
        # A deterministic 4xx wrapped in a CommError counts toward the give-up.
        (CommError("HTTP 400", _http_error(400)), False),
        # Expired or revoked credentials are an outage, not a bad job.
        (CommError("HTTP 401", _http_error(401)), True),
        # A 403 may be one forbidden run: it counts, over a longer give-up.
        (CommError("HTTP 403", _http_error(403)), False),
        (CommError("HTTP 404", _http_error(404)), False),
        (CommError("HTTP 429", _http_error(429)), True),
        # The raw HTTPError RunArtifacts pagination re-raises is an outage.
        (_http_error(502), True),
        (_http_error(503), True),
        (_http_error(504), True),
        # Any 5xx is an outage: it must skip nothing.
        (_http_error(500), True),
        (CommError("HTTP 501", _http_error(501)), True),
        # A CommError with no status: what it wraps decides, not its class.
        (CommError("connection reset"), True),
        (CommError("Read timed out", requests.exceptions.ReadTimeout()), True),
        (CommError("x", requests.exceptions.ConnectionError("refused")), True),
        (CommError("x", requests.exceptions.ChunkedEncodingError()), True),
        (CommError("x", requests.exceptions.ConnectTimeout()), True),
        # Any other requests error without a status is the job's, raw or wrapped.
        (CommError("x", requests.exceptions.JSONDecodeError("bad", "", 0)), False),
        (requests.exceptions.JSONDecodeError("bad", "", 0), False),
        (requests.exceptions.InvalidURL("bad"), False),
        (CommError("x", requests.exceptions.TooManyRedirects()), False),
        (requests.exceptions.ReadTimeout(), True),
        # A GraphQL error W&B returns with a 200 is the run's own failure.
        (CommError("permission denied", Exception("permission denied")), False),
        (CommError("project not found", Exception("project not found")), False),
        # Postgres ProgramLimitExceeded arrives as an OperationalError.
        (
            OperationalError(
                "index row size 3240 exceeds btree version 4 maximum 2704"
            ),
            False,
        ),
    ],
)
def test_transient_classification_by_http_status(exc, transient):
    assert idx._is_transient_error(exc) is transient


def test_a_deterministic_wandb_error_is_given_up_on():
    storage = _storage()
    ix, _, sink = _indexer([_run("r1", D1), _run("r2", D2)])
    sink.write_job.side_effect = [CommError("HTTP 404", _http_error(404))] * (
        idx._MAX_JOB_ATTEMPTS
    ) + [None]
    for _ in range(idx._MAX_JOB_ATTEMPTS):
        ix.scan_once(storage)
    assert _checkpoint(storage)["timestamp"] == D2


def test_a_forbidden_wandb_run_is_given_up_on_after_more_attempts():
    """A 403 is waited out past the plain give-up, then skipped, so one run this
    key may not read cannot hold the checkpoint forever."""
    storage = _storage()
    ix, _, sink = _indexer([_run("r1", D1), _run("r2", D2)])
    sink.write_job.side_effect = [CommError("HTTP 403", _http_error(403))] * (
        idx._MAX_SLOW_GIVE_UP_ATTEMPTS
    ) + [None]
    for _ in range(idx._MAX_JOB_ATTEMPTS):
        ix.scan_once(storage)
    assert _checkpoint(storage) is None or _checkpoint(storage)["timestamp"] != D2
    for _ in range(idx._MAX_SLOW_GIVE_UP_ATTEMPTS - idx._MAX_JOB_ATTEMPTS):
        ix.scan_once(storage)
    assert _checkpoint(storage)["timestamp"] == D2


def test_a_403_gets_the_longer_give_up():
    exc = CommError("HTTP 403", _http_error(403))
    assert idx._give_up_after(exc) == idx._MAX_SLOW_GIVE_UP_ATTEMPTS
    assert idx._give_up_after(CommError("HTTP 404", _http_error(404))) == (
        idx._MAX_JOB_ATTEMPTS
    )


def test_a_w_and_b_500_outage_skips_nothing():
    """However long W&B 500s, the run is waited out, never given up on."""
    storage = _storage()
    ix, _, sink = _indexer([_run("r1", D1), _run("r2", D2)])
    sink.write_job.side_effect = [_http_error(500)] * (
        idx._MAX_SLOW_GIVE_UP_ATTEMPTS + 5
    ) + [None, None]
    for _ in range(idx._MAX_SLOW_GIVE_UP_ATTEMPTS + 5):
        ix.scan_once(storage)
    assert _checkpoint(storage) is None or _checkpoint(storage)["timestamp"] != D2
    ix.scan_once(storage)
    assert _checkpoint(storage)["timestamp"] == D2
    assert sink.write_job.call_count == idx._MAX_SLOW_GIVE_UP_ATTEMPTS + 7


def test_a_handled_http_error_does_not_classify_a_later_failure():
    """A 404 already caught (``__context__``) must not turn a DB outage permanent,
    nor a 429 already caught turn a deterministic error transient."""

    def raised_while_handling(handled, exc):
        try:
            try:
                raise handled
            except Exception:
                raise exc
        except Exception as caught:
            return caught

    outage = raised_while_handling(
        CommError("HTTP 404", _http_error(404)),
        OperationalError("server closed the connection unexpectedly"),
    )
    assert idx._http_status(outage) is None
    assert idx._is_transient_error(outage) is True
    # The give-up bound ignores a handled status too.
    assert idx._give_up_after(
        raised_while_handling(
            CommError("HTTP 403", _http_error(403)), ValueError("bad job payload")
        )
    ) == (idx._MAX_JOB_ATTEMPTS)
    # An explicit cause is followed.
    try:
        try:
            raise _http_error(503)
        except Exception as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as wrapped:
        assert idx._http_status(wrapped) == 503


def test_the_failure_itself_decides_before_a_handled_error():
    """Outermost link first: what the failure says wins over a handled error in
    its ``__context__``; the context decides only when the failure says nothing."""

    def raised_while_handling(handled, exc):
        try:
            try:
                raise handled
            except Exception:
                raise exc
        except Exception as caught:
            return caught

    # A "does not exist" carried past must not make an outage look permanent.
    outage = raised_while_handling(
        ValueError("artifact does not exist"),
        OperationalError("server closed the connection unexpectedly"),
    )
    assert idx._is_transient_error(outage) is True
    # A 429 carried past must not make a schema error look transient.
    schema = raised_while_handling(
        _http_error(429), OperationalError("no such column: tags")
    )
    assert idx._is_transient_error(schema) is False
    # A wrapper that re-raises an outage without ``from`` is still an outage.
    wrapped = raised_while_handling(
        ConnectionError("reset"), RuntimeError("write failed")
    )
    assert idx._is_transient_error(wrapped) is True
    # ``from None`` cuts the chain, as it does in a traceback.
    try:
        try:
            raise ConnectionError("reset")
        except ConnectionError:
            raise RuntimeError("write failed") from None
    except RuntimeError as cut:
        assert idx._is_transient_error(cut) is False


def test_the_checkpoint_is_read_once_per_scan():
    """A re-seed between two reads would become this scan's expectation, and
    then be overwritten by it."""
    storage = _storage()
    ix, _, _ = _indexer([_run("r1", D1), _run("r2", D2)])
    ix._write_timestamp(storage, D1)
    reads = []
    original = storage.kv_pair_storage.get_value

    def get_value(key):
        reads.append(key)
        if len(reads) == 2:
            # A --force re-seed lands after the scan's first read.
            storage.kv_pair_storage.set_value(
                key, ix._checkpoint_value("2025-06-01T00:00:00Z", [])
            )
        return original(key)

    storage.kv_pair_storage.get_value = get_value
    ix.scan_once(storage)
    assert _checkpoint(storage)["timestamp"] == "2025-06-01T00:00:00Z"


def test_done_ahead_is_kept_under_the_from_beginning_mark():
    """Under ``all`` a held run at the front must not re-index everything past
    it on every scan."""
    storage = _storage()
    recent = (datetime.now(timezone.utc) - timedelta(minutes=1)).replace(tzinfo=None)
    runs = [
        _run("r1", recent.isoformat(), job_id="j1", state="running"),
        _run("r2", (recent + timedelta(seconds=10)).isoformat(), job_id="j2"),
    ]
    ix, _, sink = _indexer(runs)
    ix.settle_grace_s = 0
    ix.seed_if_absent(storage, idx.SEED_ALL)
    assert ix.scan_once(storage) == 1
    assert set(_checkpoint(storage)["done_ahead"]) == {"r2"}
    sink.write_job.reset_mock()
    assert ix.scan_once(storage) == 0
    sink.write_job.assert_not_called()


def test_build_tags_reraises_an_outage_but_tolerates_a_missing_build():
    storage = SimpleNamespace(build_storage=MagicMock())
    storage.build_storage.get_by_uuid.side_effect = OperationalError("timed out")
    with pytest.raises(OperationalError):
        idx._build_tags(storage, "b1")
    storage.build_storage.get_by_uuid.side_effect = ValueError("gone")
    assert idx._build_tags(storage, "b1") == []
