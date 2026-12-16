# SPDX-License-Identifier: Apache-2.0

"""Build-time patch for upstream open-instruct finetune.py (pinned commit).

Adds ``--hf_rungs`` and ``--hf_rungs_dir``: save a servable Hugging Face model at
named points of the run (its rungs) while training continues, so a recipe can
evaluate each one as soon as it is written.

``--hf_rungs`` is ``epoch:<N>[,<N>...]`` or ``step:<N>[,<N>...]``, one unit per
run. ``epoch:2`` is the model after two completed epochs (1-based, unlike
upstream's 0-based ``epoch_<i>`` state dirs); ``step:500`` is the model after
optimizer step 500. Each rung is written to ``<hf_rungs_dir>/epoch_<N>`` or
``step_<N>`` with upstream's own ``save_with_accelerate`` (the save the final
model gets, so FSDP and DeepSpeed state is gathered the same way), and then a
``COMPLETED`` file marks it whole. The step's watcher finalizes and registers a
rung only once that file exists.

Upstream's ``--checkpointing_steps`` is unrelated and unchanged: it saves
``accelerator.save_state`` training state, which no server can load, and its
cleanup (``keep_last_n_checkpoints``, ``clean_checkpoints_at_end``) only touches
``output_dir``. ``hf_rungs_dir`` must be outside ``output_dir``, so that cleanup
can never delete a rung.

A rung the run cannot reach (a step above ``max_train_steps``, or an epoch past
the run's last WHOLE epoch) is refused before the first training step, not
discovered when the rung is never written. Upstream rounds ``num_train_epochs`` up
when ``--max_train_steps`` ends the run mid-epoch, and its epoch loop still ends
that partial epoch normally, so counting by ``num_train_epochs`` would save the
partial last epoch as if it were whole; whole epochs are ``max_train_steps //
num_update_steps_per_epoch``.

Exits non-zero if a target is not found exactly once, so an upstream change fails
the image build instead of silently shipping an unpatched trainer.
"""

import pathlib
import sys

FIELD_OLD = "    checkpointing_steps: str | None = field(\n"
FIELD_NEW = (
    "    hf_rungs: str | None = field(\n"
    "        default=None,\n"
    "        metadata={\n"
    '            "help": "Save a Hugging Face model at these points of the run: epoch:<N>[,<N>...] "\n'
    '            "(after N completed epochs) or step:<N>[,<N>...] (after optimizer step N), into "\n'
    '            "hf_rungs_dir/epoch_<N> or step_<N>. (granite.build patch)"\n'
    "        },\n"
    "    )\n"
    "    hf_rungs_dir: str | None = field(\n"
    "        default=None,\n"
    '        metadata={"help": "Where the hf_rungs models are written. (granite.build patch)"},\n'
    "    )\n"
    "    checkpointing_steps: str | None = field(\n"
)

CHECK_OLD = "    def __post_init__(self):\n"
CHECK_NEW = """    def __post_init__(self):
        # granite.build patch: --hf_rungs.
        self.hf_rung_unit, self.hf_rung_list = parse_hf_rungs(self.hf_rungs)
        if self.hf_rung_list and not self.hf_rungs_dir:
            raise ValueError("hf_rungs is set but hf_rungs_dir is not; name the directory the rungs go to.")
        if self.hf_rung_list and self.output_dir:
            rungs = os.path.realpath(self.hf_rungs_dir)
            out = os.path.realpath(self.output_dir)
            if rungs == out or rungs.startswith(out + os.sep) or out.startswith(rungs + os.sep):
                raise ValueError(
                    f"hf_rungs_dir {self.hf_rungs_dir} overlaps output_dir {self.output_dir}; "
                    "upstream's checkpoint cleanup would delete the rungs."
                )
"""

PARSE_OLD = "@dataclass\nclass FlatArguments:\n"
PARSE_NEW = '''def parse_hf_rungs(spec):
    """granite.build patch: "epoch:1,2" -> ("epoch", [1, 2]); None or "" -> (None, [])."""
    if spec is None or not str(spec).strip():
        return None, []
    unit, sep, rest = str(spec).strip().partition(":")
    if not sep or unit not in ("epoch", "step"):
        raise ValueError(f"hf_rungs must be epoch:<N>[,<N>...] or step:<N>[,<N>...], not {spec!r}.")
    rungs = []
    for word in rest.split(","):
        word = word.strip()
        if not word.isdigit() or int(word) <= 0:
            raise ValueError(f"hf_rungs: {word!r} in {spec!r} is not a positive integer.")
        if int(word) in rungs:
            raise ValueError(f"hf_rungs: {word} is listed twice in {spec!r}.")
        rungs.append(int(word))
    return unit, sorted(rungs)


@dataclass
class FlatArguments:
'''

SETUP_OLD = "        checkpointing_steps = int(checkpointing_steps)\n\n"
SETUP_NEW = """        checkpointing_steps = int(checkpointing_steps)

    # granite.build patch: --hf_rungs. The run's length is final here, so a rung
    # it never reaches fails now rather than leaving its consumers waiting.
    hf_rung_unit, hf_rung_set = args.hf_rung_unit, set(args.hf_rung_list)
    # An epoch rung needs the epoch WHOLE: a --max_train_steps that ends the run
    # mid-epoch leaves num_train_epochs rounded up, so it counts whole epochs only.
    if hf_rung_unit == "epoch":
        hf_rung_limit = args.max_train_steps // num_update_steps_per_epoch
        hf_rung_what = f"{hf_rung_limit} whole epochs"
    else:
        hf_rung_limit = args.max_train_steps
        hf_rung_what = f"{hf_rung_limit} steps"
    hf_rung_unreachable = sorted(n for n in hf_rung_set if n > hf_rung_limit)
    if hf_rung_unreachable:
        raise ValueError(
            f"hf_rungs {hf_rung_unit} {hf_rung_unreachable} lie past the end of the run "
            f"({hf_rung_what})."
        )

    def save_hf_rung(name):
        path = os.path.join(args.hf_rungs_dir, name)
        accelerator.wait_for_everyone()
        save_with_accelerate(
            accelerator, model, tokenizer, path, args.use_lora, chat_template_name=tc.chat_template_name
        )
        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            with open(os.path.join(path, "COMPLETED"), "w") as f:
                f.write("COMPLETED")
            logger.info(f"hf_rungs: saved {path}")
        accelerator.wait_for_everyone()

"""

STEP_OLD = "                if isinstance(checkpointing_steps, int) and completed_steps % checkpointing_steps == 0:\n"
STEP_NEW = (
    '                if hf_rung_unit == "step" and completed_steps in hf_rung_set:\n'
    "                    # granite.build patch: --hf_rungs step:<N>.\n"
    '                    save_hf_rung(f"step_{completed_steps}")\n'
    "                    hf_rung_set.discard(completed_steps)\n"
    "\n" + STEP_OLD
)

EPOCH_OLD = "\n    if args.output_dir is not None:\n        save_with_accelerate(\n"
EPOCH_NEW = (
    '        if hf_rung_unit == "epoch" and epoch + 1 in hf_rung_set:\n'
    "            # granite.build patch: --hf_rungs epoch:<N>, N counted from 1.\n"
    '            save_hf_rung(f"epoch_{epoch + 1}")\n'
    "            hf_rung_set.discard(epoch + 1)\n" + EPOCH_OLD
)

PAIRS = (
    (FIELD_OLD, FIELD_NEW),
    (CHECK_OLD, CHECK_NEW),
    (PARSE_OLD, PARSE_NEW),
    (SETUP_OLD, SETUP_NEW),
    (STEP_OLD, STEP_NEW),
    (EPOCH_OLD, EPOCH_NEW),
)


def patch(path: pathlib.Path) -> None:
    """Apply the hf_rungs patch to ``path`` in place.

    :param path: open_instruct/finetune.py.
    :raises SystemExit: If a target is not found exactly once.
    """
    text = path.read_text()
    if "granite.build patch: --hf_rungs" in text:
        sys.exit(f"openinstruct-sft: hf_rungs patch is already applied to {path}.")
    # SETUP_NEW reads num_update_steps_per_epoch, which upstream sets before it.
    if "    num_update_steps_per_epoch = " not in text.split(SETUP_OLD)[0]:
        sys.exit(
            "openinstruct-sft: hf_rungs patch needs num_update_steps_per_epoch set "
            f"before the checkpointing_steps parse in {path}."
        )
    for old, new in PAIRS:
        if text.count(old) != 1:
            sys.exit(
                "openinstruct-sft: hf_rungs patch target not found exactly once in "
                f"{path}:\n{old}"
            )
        text = text.replace(old, new)
    path.write_text(text)


if __name__ == "__main__":
    patch(pathlib.Path(sys.argv[1]))
