# SPDX-License-Identifier: Apache-2.0

"""The two lists #810 keeps by hand, checked against the source (needs trl: it imports the trainer).

1. every attribute CustomULDLoss writes after construction is in _TRAIN_LOG_STATS or is named
   below as not a train-log accumulator;
2. every write to self.<x> in CustomGOLDTrainer.compute_loss is under `if self.model.training`
   (or in its else branch), except trl's per-mode `_metrics`.
"""

import ast
import inspect
import textwrap

import pytest

pytest.importorskip("torch")
pytest.importorskip("trl")

from gb_steps_post_training.distillation import custom_gold_trainer as cgt  # noqa: E402

_MUTATORS = {"append", "extend", "clear", "update", "pop", "add"}
# Written after construction, and not something log() reads and resets: the alignment guard's
# counters (it drains them; _alignment_unpredictable must survive an evaluation), per-call
# outputs, the vLLM logprobs of one call, a debug latch, the vocabulary mapping.
_NOT_LOG_ACCUMULATORS = {
    "_alignment_rows",
    "_alignment_unaligned",
    "_alignment_unpredictable",
    "last_matched_loss",
    "last_unmatched_loss",
    "last_sampled_opd_loss",
    "_current_vllm_logprobs",
    "_dbg_done",
    "_vocab_mapping",
    "_teacher_matched_ids",
    "_student_matched_ids",
    "jaccard",
    "mapping_tensor",
}


def _self_attr(node):
    while isinstance(node, ast.Subscript):
        node = node.value
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "self"
    ):
        return node.attr


def _targets(node):
    if isinstance(node, ast.AugAssign):
        return [node.target]
    return node.targets if isinstance(node, ast.Assign) else []


def test_every_attribute_the_loss_writes_after_init_is_snapshotted_or_named_here():
    cls = ast.parse(textwrap.dedent(inspect.getsource(cgt.CustomULDLoss))).body[0]
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef)]
    init = next(m for m in methods if m.name == "__init__")
    init_attrs = {
        a for n in ast.walk(init) for t in _targets(n) if (a := _self_attr(t))
    }
    written = set()
    for fn in (m for m in methods if m is not init):
        for node in ast.walk(fn):
            written |= {a for t in _targets(node) if (a := _self_attr(t))}
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in _MUTATORS
                and (a := _self_attr(node.func.value))
            ):
                written.add(a)
            # reached by name through setattr/getattr (the 1toN / Nto1 / NtoN reward stats)
            if isinstance(node, ast.Constant) and node.value in init_attrs:
                written.add(node.value)
    assert written - set(cgt.CustomULDLoss._TRAIN_LOG_STATS) == _NOT_LOG_ACCUMULATORS


def _is_training_test(test):
    return any(
        isinstance(n, ast.Attribute)
        and n.attr == "training"
        and _self_attr(n.value) == "model"
        for n in ast.walk(test)
    )


def test_compute_loss_writes_self_state_only_under_a_model_training_guard():
    fn = ast.parse(
        textwrap.dedent(inspect.getsource(cgt.CustomGOLDTrainer.compute_loss))
    ).body[0]
    unguarded = []

    def visit(node, guarded):
        if isinstance(node, ast.If) and _is_training_test(node.test):
            for child in node.body:
                visit(child, True)
            for child in node.orelse:  # the evaluation branch
                visit(child, False)
            return
        for t in _targets(node):
            attr = _self_attr(t)
            if attr and attr != "_metrics" and not guarded:
                unguarded.append((attr, node.lineno))
        for child in ast.iter_child_nodes(node):
            visit(child, guarded)

    visit(fn, False)
    assert unguarded == []
