# SPDX-License-Identifier: Apache-2.0

"""An evaluation pass does not leak into the next training log line.

trl's evaluation (`prediction_step` -> `compute_loss`) runs the trainer's loss on corpus rows,
and `compute_loss` fed train-only accumulators with no `model.training` guard. `log()` reads
and resets them on a training line, so the line after an evaluation averaged the evaluation
batches in: `sampled_opd_loss` was the mean of the training batch and the evaluation batches,
as were `matched_loss`, `unmatched_loss`, `hidden_loss`, and the reward, group, alignment and
region counters. trl's own GOLDTrainer keeps the modes apart with `self._metrics[mode]`; the
rule here is the same: evaluation values go to `self._metrics["eval"]` (logged as `eval_*`) or
nowhere, never into a training accumulator.

The trainer is real and runs on CPU (test_uld_guard_wiring's tiny Llama and character
tokenizer). The teacher is perturbed so the sampled-OPD reward is not exactly zero.
"""

import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("trl")
pytest.importorskip("datasets")

import test_uld_guard_wiring as W  # noqa: E402
from gb_steps_post_training.distillation import custom_gold_trainer as cgt  # noqa: E402

_HYBRID = dict(
    lmbda=1.0,
    uld_use_hybrid_loss=True,
    uld_hybrid_matched_weight=0.5,
    uld_hybrid_unmatched_weight=0.5,
    uld_hybrid_sampled_opd_weight=1.0,
)
_EVAL = dict(eval_strategy="steps", eval_steps=1, per_device_eval_batch_size=2)

_COUNTERS = (int, float)


def _numbers(obj) -> dict:
    """Every numeric attribute of `obj`, and every number inside a flat dict attribute."""
    out = {}
    for name, value in vars(obj).items():
        if isinstance(value, _COUNTERS) and not isinstance(value, bool):
            out[name] = float(value)
        elif (
            isinstance(value, dict)
            and value
            and all(isinstance(v, _COUNTERS) for v in value.values())
        ):
            out.update({f"{name}[{k}]": float(v) for k, v in value.items()})
    return out


def _state(trainer) -> dict:
    out = {f"trainer.{k}": v for k, v in _numbers(trainer).items()}
    if trainer.uld_loss_fn is not None:
        out.update(
            {f"loss_fn.{k}": v for k, v in _numbers(trainer.uld_loss_fn).items()}
        )
    return out


def _run(tmp_path, **config):
    """Train three steps with an evaluation after each. Returns what the probe recorded."""
    trainer = W._trainer(tmp_path, max_steps=3, logging_steps=1, **_EVAL, **config)
    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for p in trainer.teacher_model.parameters():
            p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.5)

    train_batches, eval_batches, changed = [], [], []
    real_loss = trainer.compute_loss

    def compute_loss(model, inputs, *a, **k):
        fn = trainer.uld_loss_fn
        align0 = fn._alignment_total if fn is not None else 0
        groups0 = fn._opd_group_type_accum["total"] if fn is not None else 0
        out = real_loss(model, inputs, *a, **k)
        row = {
            name: (
                None
                if getattr(fn, name, None) is None
                else float(getattr(fn, name).detach())
            )
            for name in (
                "last_sampled_opd_loss",
                "last_matched_loss",
                "last_unmatched_loss",
            )
        }
        if fn is not None:
            row["alignment_total"] = fn._alignment_total - align0
            row["group_total"] = fn._opd_group_type_accum["total"] - groups0
        (train_batches if trainer.model.training else eval_batches).append(row)
        return out

    real_evaluate = trainer.evaluate

    def evaluate(*a, **k):
        before = _state(trainer)
        result = real_evaluate(*a, **k)
        after = _state(trainer)
        changed.append(
            {
                key: (before.get(key, 0.0), value)
                for key, value in after.items()
                if value != before.get(key, 0.0)
            }
        )
        return result

    trainer.compute_loss = compute_loss
    trainer.evaluate = evaluate
    trainer.train()
    history = trainer.state.log_history
    return types.SimpleNamespace(
        trainer=trainer,
        train_batches=train_batches,
        eval_batches=eval_batches,
        changed=changed,
        train_lines=[h for h in history if "loss" in h],
        eval_lines=[h for h in history if "eval_loss" in h],
    )


@pytest.fixture(scope="module")
def hybrid(tmp_path_factory):
    return _run(tmp_path_factory.mktemp("hybrid"), **_HYBRID)


def test_the_probe_saw_what_it_claims(hybrid):
    # Three optimizer steps of one micro-batch, three evaluation passes of two batches each.
    assert len(hybrid.train_batches) == 3
    assert len(hybrid.eval_batches) == 6
    assert len(hybrid.train_lines) == 3
    assert len(hybrid.changed) == 3
    # The leak needs the eval batches to differ from the training ones.
    own = [b["last_sampled_opd_loss"] for b in hybrid.train_batches]
    other = [b["last_sampled_opd_loss"] for b in hybrid.eval_batches]
    assert min(abs(o - e) for o in own for e in other) > 0.05


def test_the_train_line_after_an_evaluation_is_the_training_batches_own_mean(hybrid):
    for line, batch in zip(hybrid.train_lines, hybrid.train_batches):
        assert line["sampled_opd_loss"] == pytest.approx(
            batch["last_sampled_opd_loss"], abs=1e-4
        )
        assert line["matched_loss"] == pytest.approx(
            batch["last_matched_loss"], abs=1e-4
        )
        assert line["unmatched_loss"] == pytest.approx(
            batch["last_unmatched_loss"], abs=1e-4
        )


def test_evaluation_values_are_logged_on_the_evaluation_line(hybrid):
    # trl's convention: the mean of the evaluation batches, prefixed `eval_`. In this single
    # process the cross-rank average in log() is the identity. `unmatched_loss` is 0.0 on both
    # sides here (the character tokenizer shares one vocabulary, so every token is matched);
    # `test_an_evaluation_pass_changes_no_train_accumulator` is what pins it.
    assert len(hybrid.eval_lines) == 3
    for line, i in zip(hybrid.eval_lines, range(0, 6, 2)):
        batches = hybrid.eval_batches[i : i + 2]
        for key, field in (
            ("eval_sampled_opd_loss", "last_sampled_opd_loss"),
            ("eval_matched_loss", "last_matched_loss"),
            ("eval_unmatched_loss", "last_unmatched_loss"),
        ):
            assert line[key] == pytest.approx(
                sum(b[field] for b in batches) / 2, abs=1e-4
            )


def test_the_counters_of_a_train_line_count_the_training_batch_only(hybrid):
    for line, batch in zip(hybrid.train_lines, hybrid.train_batches):
        assert line["train/alignment_total"] == batch["alignment_total"]
        assert line["train/hybrid_opd_group_total"] == batch["group_total"]


def test_an_evaluation_pass_changes_no_train_accumulator(hybrid):
    assert hybrid.changed == [{}, {}, {}]


@pytest.mark.parametrize(
    "config",
    [
        pytest.param(
            dict(
                use_uld_loss=False,
                use_hidden_loss=True,
                lmbda=1.0,
                uld_use_hybrid_loss=False,
                uld_hybrid_matched_weight=0.0,
                uld_hybrid_unmatched_weight=0.0,
                uld_hybrid_sampled_opd_weight=0.0,
            ),
            id="hidden-loss",
        ),
        pytest.param(
            dict(_HYBRID, uld_per_turn_regions=True, last_message_only=False),
            id="per-turn-regions",
        ),
    ],
)
def test_no_train_accumulator_moves_in_an_evaluation_on_the_other_paths(
    tmp_path, config
):
    run = _run(tmp_path, **config)
    assert run.changed == [{}, {}, {}]


def test_the_loss_objects_snapshot_puts_the_counters_back(hybrid):
    fn = hybrid.trainer.uld_loss_fn
    snapshot = fn.snapshot_train_log_stats()
    fn._alignment_total += 5
    fn._opd_group_type_accum["total"] += 5
    fn._opd_reward_stats_accum["mean"] += 5.0
    fn._reward_html_buffer.append("x")
    fn._uld_rows_seen = 7  # created lazily in a real run
    fn.restore_train_log_stats(snapshot)
    assert fn.snapshot_train_log_stats() == snapshot
    assert fn._alignment_total == snapshot["_alignment_total"]
    assert ("_uld_rows_seen" in snapshot) == hasattr(fn, "_uld_rows_seen")


def test_an_evaluation_before_the_first_training_step_leaves_the_first_line_alone(
    tmp_path,
):
    trainer = W._trainer(tmp_path, max_steps=1, logging_steps=1, **_EVAL, **_HYBRID)
    fn = trainer.uld_loss_fn
    trainer.evaluate()
    assert fn._alignment_total == 0
    assert fn._opd_group_type_accum["total"] == 0
    # What the first training batch itself counts (its rows depend on the sampler's RNG, which
    # an earlier evaluation moves, so a control run's line is not comparable).
    seen = []
    real_loss = trainer.compute_loss

    def compute_loss(model, inputs, *a, **k):
        a0, g0 = fn._alignment_total, fn._opd_group_type_accum["total"]
        out = real_loss(model, inputs, *a, **k)
        if trainer.model.training:
            seen.append(
                (fn._alignment_total - a0, fn._opd_group_type_accum["total"] - g0)
            )
        return out

    trainer.compute_loss = compute_loss
    trainer.train()
    first = [h for h in trainer.state.log_history if "loss" in h][0]
    assert len(seen) == 1
    assert first["train/alignment_total"] == seen[0][0]
    assert first["train/hybrid_opd_group_total"] == seen[0][1]


def test_a_loss_that_raises_during_evaluation_still_gets_its_counters_back(
    tmp_path, monkeypatch
):
    trainer = W._trainer(tmp_path, max_steps=1, logging_steps=1, **_EVAL, **_HYBRID)
    fn = trainer.uld_loss_fn
    fn._alignment_total = 3
    fn._opd_group_type_accum["total"] = 4
    before = fn.snapshot_train_log_stats()

    def boom(self, *args, **kwargs):
        fn._alignment_total += 100
        fn._opd_group_type_accum["total"] += 100
        fn._uld_rows_seen = 9  # created by the call, absent before it
        raise RuntimeError("loss failed")

    # `__call__` is looked up on the class
    monkeypatch.setattr(type(fn), "__call__", boom)
    with pytest.raises(RuntimeError, match="loss failed"):
        trainer.evaluate()
    assert fn.snapshot_train_log_stats() == before
    assert fn._alignment_total == 3
    assert not hasattr(fn, "_uld_rows_seen")


def test_the_snapshot_is_not_aliased_to_what_a_restore_hands_back(hybrid):
    fn = hybrid.trainer.uld_loss_fn
    snapshot = fn.snapshot_train_log_stats()
    fn.restore_train_log_stats(snapshot)
    fn._opd_group_type_accum["total"] += 1
    fn._reward_html_buffer.append("x")
    assert (
        snapshot["_opd_group_type_accum"]["total"] != fn._opd_group_type_accum["total"]
    )
    assert "x" not in snapshot["_reward_html_buffer"]
    fn.restore_train_log_stats(snapshot)


def test_the_evaluation_values_are_averaged_over_ranks_in_log(tmp_path, monkeypatch):
    """A second rank is simulated: all_reduce adds that rank's [sums, counts] to the vector.

    The averages are over every batch of every rank (sum / count), and a rank that has no
    value for a key (here `unmatched_loss`) still makes the same call with zeros.
    """
    from accelerate.utils import DistributedType

    trainer = W._trainer(tmp_path, max_steps=1, logging_steps=1, **_EVAL, **_HYBRID)
    calls = []

    def all_reduce(vec, op=None):
        assert op == torch.distributed.ReduceOp.SUM
        calls.append(vec.numel())
        vec += torch.tensor([10.0, 6.0, 0.0, 2.0, 2.0, 0.0], dtype=vec.dtype)

    monkeypatch.setattr(
        type(trainer.accelerator), "distributed_type", DistributedType.MULTI_CPU
    )
    monkeypatch.setattr(cgt.dist, "is_available", lambda: True)
    monkeypatch.setattr(cgt.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(cgt.dist, "all_reduce", all_reduce)
    trainer.model.eval()
    trainer._metrics["eval"]["matched_loss"] = [1.0, 3.0]
    trainer.log({"eval_loss": 1.0})
    line = trainer.state.log_history[-1]
    assert calls == [6]
    assert line["eval_matched_loss"] == pytest.approx((4.0 + 10.0) / 4)
    assert line["eval_unmatched_loss"] == pytest.approx(6.0 / 2)
    assert "eval_sampled_opd_loss" not in line

    # Every rank calls it, with the same length, even with nothing to report.
    trainer.log({"eval_loss": 1.0})
    assert calls == [6, 6]


def _eval_two_ranks_worker(rank, world, rendezvous, out_dir):
    """One rank of test_two_real_ranks_log_the_pooled_evaluation_mean (module level: spawn
    pickles it). Each rank evaluates its own shard on CPU/gloo and records the per-batch
    values it saw and the line trainer.log wrote."""
    import faulthandler
    import json
    import os
    import pathlib

    os.environ.update(
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
        LOCAL_WORLD_SIZE=str(world),
        MASTER_ADDR="127.0.0.1",
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    # A hang becomes a traceback and an exit, not a stuck job.
    faulthandler.dump_traceback_later(90, exit=True)
    trainer = W._trainer(
        pathlib.Path(out_dir) / f"trainer{rank}",
        max_steps=1,
        logging_steps=1,
        eval_strategy="steps",
        eval_steps=1,
        per_device_eval_batch_size=1,
        ddp_timeout=60,
        **_HYBRID,
    )
    gen = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for p in trainer.teacher_model.parameters():
            p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * 0.5)

    batches = []
    real_loss = trainer.compute_loss

    def compute_loss(model, inputs, *a, **k):
        out = real_loss(model, inputs, *a, **k)
        fn = trainer.uld_loss_fn
        if not trainer.model.training:
            batches.append(
                {
                    n: float(getattr(fn, "last_" + n))
                    for n in ("matched_loss", "sampled_opd_loss")
                }
            )
        return out

    trainer.compute_loss = compute_loss
    trainer.evaluate()
    line = [h for h in trainer.state.log_history if "eval_loss" in h][-1]
    (pathlib.Path(out_dir) / f"rank{rank}.json").write_text(
        json.dumps(
            dict(
                batches=batches,
                line={k: line.get(k) for k in line if k.startswith("eval_")},
            )
        )
    )
    faulthandler.cancel_dump_traceback_later()


def test_two_real_ranks_log_the_pooled_evaluation_mean(tmp_path, monkeypatch):
    """Two real gloo ranks run evaluate() on different rows: every rank logs the mean over
    both ranks' batches, not its own, and neither hangs (bounded at 90 s by the worker).
    """
    import json
    import socket

    from test_loss_numerics import _spawn_two_ranks

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    monkeypatch.setenv("MASTER_PORT", str(port))
    _spawn_two_ranks(_eval_two_ranks_worker, tmp_path)

    ranks = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in (0, 1)]
    for key in ("matched_loss", "sampled_opd_loss"):
        values = [b[key] for r in ranks for b in r["batches"]]
        assert len(values) >= 2 and all(len(r["batches"]) >= 1 for r in ranks)
        local = [sum(b[key] for b in r["batches"]) / len(r["batches"]) for r in ranks]
        assert abs(local[0] - local[1]) > 1e-6, "the ranks must see different values"
        for r in ranks:
            assert r["line"]["eval_" + key] == pytest.approx(
                sum(values) / len(values), rel=1e-6
            )


def test_no_eval_sampled_opd_loss_without_the_sampled_term(tmp_path):
    trainer = W._trainer(
        tmp_path,
        max_steps=1,
        logging_steps=1,
        **_EVAL,
        **dict(_HYBRID, uld_hybrid_sampled_opd_weight=0.0),
    )
    trainer.train()
    lines = [h for h in trainer.state.log_history if "eval_loss" in h]
    assert len(lines) == 1
    assert "eval_matched_loss" in lines[0]
    assert "eval_sampled_opd_loss" not in lines[0]
