# SPDX-License-Identifier: Apache-2.0

"""Build-time patch for upstream open-instruct finetune.py (pinned commit).

Adds ``--reduce_loss mean|sum`` (default ``mean``, upstream's behaviour). Upstream
always uses the model's mean loss, which weights each micro-batch equally: with
gradient accumulation over batches of different lengths, a token in a short batch
counts more than one in a long batch. ``sum`` sums the token cross-entropy
instead, so every target token weighs the same, as older open-instruct releases
offered. Labels of -100 (prompt tokens, padding, and the separators the packing
collator inserts between examples) are ignored, so ``sum`` is correct with
``--packing``. It is refused with ``--sequence_parallel_size`` above 1, whose
branch rebuilds the loss from the per-rank mean, and with ``--use_liger_kernel``,
whose fused linear cross-entropy returns the mean loss and no logits.

Exits non-zero if a target is not found exactly once, so an upstream change fails
the image build instead of silently shipping an unpatched trainer.
"""

import pathlib
import sys

FIELD_OLD = "    packing: bool = field(\n"
FIELD_NEW = (
    "    reduce_loss: str = field(\n"
    '        default="mean",\n'
    "        metadata={\n"
    '            "help": "How to reduce the loss over tokens: mean (upstream) or sum (every target token "\n'
    '            "weighs the same under gradient accumulation). (granite.build patch)"\n'
    "        },\n"
    "    )\n"
    "    packing: bool = field(\n"
)

CHECK_OLD = """    def __post_init__(self):
        if self.dataset_name is None and self.dataset_mixer is None and self.dataset_mixer_list is None:
"""
CHECK_NEW = """    def __post_init__(self):
        if self.reduce_loss not in ("mean", "sum"):
            raise ValueError(f"reduce_loss must be 'mean' or 'sum', not {self.reduce_loss!r}.")
        if self.reduce_loss == "sum" and self.sequence_parallel_size > 1:
            raise ValueError("reduce_loss 'sum' is not supported with sequence_parallel_size > 1.")
        if self.reduce_loss == "sum" and self.use_liger_kernel:
            raise ValueError(
                "reduce_loss 'sum' is not supported with use_liger_kernel: its fused cross-entropy "
                "returns the mean loss and no logits."
            )
        if self.dataset_name is None and self.dataset_mixer is None and self.dataset_mixer_list is None:
"""

LOSS_OLD = """                loss = outputs.loss
                del outputs
"""
LOSS_NEW = """                if args.reduce_loss == "sum":
                    # granite.build patch: sum over target tokens (labels != -100).
                    shift_logits = outputs.logits[..., :-1, :].contiguous()
                    shift_labels = batch["labels"][..., 1:].contiguous().to(shift_logits.device)
                    loss = torch.nn.functional.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)).float(),
                        shift_labels.view(-1),
                        ignore_index=-100,
                        reduction="sum",
                    )
                    del shift_logits, shift_labels
                else:
                    loss = outputs.loss
                del outputs
"""

PAIRS = ((FIELD_OLD, FIELD_NEW), (CHECK_OLD, CHECK_NEW), (LOSS_OLD, LOSS_NEW))


def patch(path: pathlib.Path) -> None:
    """Apply the reduce_loss patch to ``path`` in place.

    :param path: open_instruct/finetune.py.
    :raises SystemExit: If a target is not found exactly once.
    """
    text = path.read_text()
    for old, new in PAIRS:
        if text.count(old) != 1:
            sys.exit(
                "openinstruct-sft: reduce_loss patch target not found exactly once in "
                f"{path}:\n{old}"
            )
        text = text.replace(old, new)
    path.write_text(text)


if __name__ == "__main__":
    patch(pathlib.Path(sys.argv[1]))
