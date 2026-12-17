# SPDX-License-Identifier: Apache-2.0

"""src/openinstruct_rl_model_check.py refuses a model grpo_fast would index past.

The cases are the models checked against the image's tokenizer setup: SmolLM2
(pad == eos, 49152 tokens, 49152 rows) fails its first forward; granite-4.0-350m
(a pad token of its own) and a model with spare rows train.
"""

import importlib.util
import pathlib

_SRC = pathlib.Path(__file__).resolve().parents[1] / "src"
_spec = importlib.util.spec_from_file_location(
    "openinstruct_rl_model_check", _SRC / "openinstruct_rl_model_check.py"
)
assert _spec and _spec.loader
mc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mc)


def test_pad_equal_to_eos_with_no_spare_row_refused():
    msg = mc.pad_problem(pad_id=2, eos_id=2, n_tokens=49152, vocab_size=49152)
    assert msg and "EOS token as pad" in msg and "id 49152" in msg


def test_no_pad_with_no_spare_row_refused():
    msg = mc.pad_problem(pad_id=None, eos_id=0, n_tokens=100, vocab_size=100)
    assert msg and "has no pad token" in msg


def test_added_pad_with_a_spare_row_accepted():
    assert (
        mc.pad_problem(pad_id=None, eos_id=0, n_tokens=151665, vocab_size=151936)
        is None
    )


def test_own_pad_token_accepted():
    assert (
        mc.pad_problem(pad_id=100256, eos_id=100257, n_tokens=100352, vocab_size=100352)
        is None
    )


def test_own_pad_token_outside_the_table_refused():
    msg = mc.pad_problem(pad_id=500, eos_id=1, n_tokens=501, vocab_size=500)
    assert msg and "outside" in msg
