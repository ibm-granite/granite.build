# SPDX-License-Identifier: Apache-2.0

"""Refuse a base model whose pad token grpo_fast would put outside its embeddings.

Run by openinstruct_rl_run.sh before training. open-instruct's tokenizer setup
(get_tokenizer_tulu_v2_2) adds a ``<pad>`` token when the tokenizer has no pad
token or its pad token is the EOS token, and grpo_fast never resizes the model's
embeddings. The new id is ``len(tokenizer)``; when that is not below the model's
``vocab_size``, the learner's first forward (warmup_for_weight_sync, on a pad
token) fails with a CUDA device-side assert (``srcIndex < srcSelectDimSize``).
SmolLM2 is such a model: pad == eos, 49152 tokens, ``vocab_size`` 49152.
"""

import argparse
import json
import pathlib
import sys


def pad_problem(
    pad_id: int | None, eos_id: int | None, n_tokens: int, vocab_size: int
) -> str | None:
    """Return why grpo_fast's pad token would not fit, or None when it fits.

    :param pad_id: the tokenizer's pad token id, or None.
    :param eos_id: the tokenizer's EOS token id, or None.
    :param n_tokens: ``len(tokenizer)``.
    :param vocab_size: the model config's ``vocab_size`` (embedding rows).
    :returns: a message, or None.
    """
    if pad_id is None or pad_id == eos_id:
        if n_tokens >= vocab_size:
            why = "has no pad token" if pad_id is None else "uses its EOS token as pad"
            return (
                f"the tokenizer {why}, so grpo_fast adds <pad> as id {n_tokens}, but the "
                f"model's embeddings have {vocab_size} rows and grpo_fast does not resize "
                "them; use a model whose tokenizer has a separate pad token, or one with "
                "spare embedding rows"
            )
        return None
    if pad_id >= vocab_size:
        return f"the pad token id {pad_id} is outside the model's {vocab_size} embedding rows"
    return None


def main() -> int:
    """Check ``--base-model``; print the reason and exit 1 when it does not fit."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    a = ap.parse_args()
    import transformers  # the image's venv; not needed by the tests

    model = pathlib.Path(a.base_model)
    cfg = json.loads((model / "config.json").read_text())
    vocab = cfg.get("vocab_size") or (cfg.get("text_config") or {}).get("vocab_size")
    if not isinstance(vocab, int):
        print("openinstruct-rl: model check skipped: no vocab_size in config.json")
        return 0
    tok = transformers.AutoTokenizer.from_pretrained(str(model))
    problem = pad_problem(tok.pad_token_id, tok.eos_token_id, len(tok), vocab)
    if problem:
        print(f"openinstruct-rl: ERROR base model {model}: {problem}.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
