# SPDX-License-Identifier: Apache-2.0

"""The build-time finetune.py patch that saves Hugging Face models at rungs.

``patches/finetune_hf_rungs.py`` (--hf_rungs, --hf_rungs_dir). The stand-in below
keeps the pinned upstream lines the patch targets (open-instruct 26de9960) inside a
training loop just real enough to run them: the accelerator and
``save_with_accelerate`` are faked, so these pin the patched control flow -- which
rungs are saved, when, where, and what is refused before training starts.
test_finetune_flags_in_image.py checks the patch is in the image's real finetune.py.
"""

import importlib.util
import os
import pathlib
import types

import pytest

_PATCH = (
    pathlib.Path(__file__).resolve().parents[1] / "patches" / "finetune_hf_rungs.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("finetune_hf_rungs", _PATCH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_MOD = _load()

# The upstream lines each target sits in, at upstream's indentation.
_UPSTREAM = (
    """import os
from dataclasses import dataclass, field


@dataclass
class FlatArguments:
    output_dir: str | None = None
    num_train_epochs: int = 2
    max_train_steps: int | None = None
    use_lora: bool = False
"""
    + _MOD.FIELD_OLD
    + """        default=None,
    )

"""
    + _MOD.CHECK_OLD
    + """        self.upstream_checked = True


def main(args, accelerator, model, tokenizer, tc, logger, save_with_accelerate, steps_per_epoch):
    num_update_steps_per_epoch = steps_per_epoch
    checkpointing_steps = args.checkpointing_steps
    if checkpointing_steps is not None and str(checkpointing_steps).lower() != "epoch":
"""
    + _MOD.SETUP_OLD
    + """    completed_steps = 0
    for epoch in range(0, args.num_train_epochs):
        for _batch in range(steps_per_epoch):
            if accelerator.sync_gradients:
                completed_steps += 1
"""
    + _MOD.STEP_OLD
    + """                    pass

                if completed_steps >= args.max_train_steps:
                    break
"""
    + _MOD.EPOCH_OLD
    + """            accelerator, model, tokenizer, args.output_dir, args.use_lora, chat_template_name=tc.chat_template_name
        )
"""
)


class _Accelerator:
    sync_gradients = True
    is_main_process = True

    def __init__(self, log):
        self.log = log

    def wait_for_everyone(self):
        self.log.append("barrier")


def _patched(tmp_path):
    f = tmp_path / "finetune.py"
    f.write_text(_UPSTREAM)
    _MOD.patch(f)
    ns = {}
    exec(compile(f.read_text(), str(f), "exec"), ns)  # noqa: S102 - test stand-in
    return ns


def _train(tmp_path, epochs=2, steps_per_epoch=3, max_train_steps=None, **flags):
    """Run the patched stand-in; return (saved dirs in order, barrier/save log)."""
    ns = _patched(tmp_path)
    out = tmp_path / "out"
    flags.setdefault("output_dir", str(out))
    args = ns["FlatArguments"](num_train_epochs=epochs, **flags)
    args.max_train_steps = max_train_steps or epochs * steps_per_epoch
    log, saved = [], []

    def save_with_accelerate(acc, model, tok, path, use_lora, chat_template_name):
        assert chat_template_name == "tmpl"
        os.makedirs(path, exist_ok=True)
        (pathlib.Path(path) / "config.json").write_text("{}")
        saved.append(path)
        log.append(("save", path))

    logger = types.SimpleNamespace(info=lambda msg: log.append(("info", msg)))
    ns["main"](
        args,
        _Accelerator(log),
        object(),
        object(),
        types.SimpleNamespace(chat_template_name="tmpl"),
        logger,
        save_with_accelerate,
        steps_per_epoch,
    )
    return saved, log


def test_no_rungs_saves_only_the_final_model(tmp_path):
    saved, _ = _train(tmp_path)
    assert saved == [str(tmp_path / "out")]


def test_epoch_rungs_are_one_based_and_completed(tmp_path):
    rungs = tmp_path / "rungs"
    saved, _ = _train(tmp_path, epochs=3, hf_rungs="epoch:1,3", hf_rungs_dir=str(rungs))
    assert saved == [
        str(rungs / "epoch_1"),
        str(rungs / "epoch_3"),
        str(tmp_path / "out"),
    ]
    for n in (1, 3):
        assert (rungs / f"epoch_{n}" / "COMPLETED").read_text() == "COMPLETED"
    assert not (rungs / "epoch_2").exists()


def test_step_rungs_land_on_their_optimizer_step(tmp_path):
    rungs = tmp_path / "rungs"
    saved, _ = _train(tmp_path, hf_rungs="step:5,2", hf_rungs_dir=str(rungs))
    assert saved == [
        str(rungs / "step_2"),
        str(rungs / "step_5"),
        str(tmp_path / "out"),
    ]
    assert (rungs / "step_5" / "COMPLETED").is_file()


def test_the_last_step_is_a_rung(tmp_path):
    # The rung is saved before the max_train_steps break.
    rungs = tmp_path / "rungs"
    saved, _ = _train(
        tmp_path, max_train_steps=4, hf_rungs="step:4", hf_rungs_dir=str(rungs)
    )
    assert saved[0] == str(rungs / "step_4")


def test_completed_is_written_after_every_rank_saved(tmp_path):
    rungs = tmp_path / "rungs"
    _, log = _train(tmp_path, hf_rungs="epoch:1", hf_rungs_dir=str(rungs))
    i = log.index(("save", str(rungs / "epoch_1")))
    assert log[i - 1] == "barrier" and log[i + 1] == "barrier"


@pytest.mark.parametrize(
    "spec, epochs, steps, match",
    [
        (
            "epoch:3",
            2,
            3,
            r"epoch \[3\] lie past the end of the run \(2 whole epochs\)",
        ),
        ("step:7", 2, 3, r"step \[7\] lie past the end of the run \(6 steps\)"),
    ],
)
def test_unreachable_rungs_fail_before_training(tmp_path, spec, epochs, steps, match):
    with pytest.raises(ValueError, match=match):
        _train(
            tmp_path,
            epochs=epochs,
            steps_per_epoch=steps,
            hf_rungs=spec,
            hf_rungs_dir=str(tmp_path / "r"),
        )


@pytest.mark.parametrize(
    "spec",
    [
        "epoch",
        "epochs:1",
        "epoch:",
        "epoch:0",
        "step:-1",
        "step:a",
        "epoch:1,,2",
        "epoch:1,1",
    ],
)
def test_malformed_rungs_refused(tmp_path, spec):
    ns = _patched(tmp_path)
    with pytest.raises(ValueError, match="hf_rungs"):
        ns["FlatArguments"](hf_rungs=spec, hf_rungs_dir=str(tmp_path / "r"))


@pytest.mark.parametrize("spec", [None, "", "  "])
def test_empty_rungs_are_off(tmp_path, spec):
    ns = _patched(tmp_path)
    args = ns["FlatArguments"](hf_rungs=spec)
    assert (args.hf_rung_unit, args.hf_rung_list) == (None, [])
    assert args.upstream_checked


def test_rungs_need_a_dir(tmp_path):
    ns = _patched(tmp_path)
    with pytest.raises(ValueError, match="hf_rungs_dir is not"):
        ns["FlatArguments"](hf_rungs="epoch:1")


@pytest.mark.parametrize("where", ["same", "inside", "around"])
def test_rungs_dir_must_not_overlap_output_dir(tmp_path, where):
    out = tmp_path / "out"
    rungs = {"same": out, "inside": out / "rungs", "around": tmp_path}[where]
    ns = _patched(tmp_path)
    with pytest.raises(ValueError, match="overlaps output_dir"):
        ns["FlatArguments"](
            hf_rungs="epoch:1", hf_rungs_dir=str(rungs), output_dir=str(out)
        )


def test_a_sibling_with_a_shared_prefix_is_not_an_overlap(tmp_path):
    ns = _patched(tmp_path)
    ns["FlatArguments"](
        hf_rungs="epoch:1",
        hf_rungs_dir=str(tmp_path / "out.rungs"),
        output_dir=str(tmp_path / "out"),
    )


def test_patch_fails_loudly_when_upstream_changes(tmp_path):
    f = tmp_path / "finetune.py"
    f.write_text(
        _UPSTREAM.replace(
            "completed_steps % checkpointing_steps",
            "completed_steps %checkpointing_steps",
        )
    )
    with pytest.raises(SystemExit):
        _MOD.patch(f)


def test_patch_is_not_applied_twice(tmp_path):
    f = tmp_path / "finetune.py"
    f.write_text(_UPSTREAM)
    _MOD.patch(f)
    with pytest.raises(SystemExit):
        _MOD.patch(f)


def test_an_epoch_cut_short_by_max_train_steps_is_unreachable(tmp_path):
    # Upstream rounds num_train_epochs up (5 steps / 3 per epoch = 2), but the
    # second epoch stops after 2 of its 3 steps: epoch:2 would not be whole.
    with pytest.raises(ValueError, match=r"epoch \[2\] lie past .*\(1 whole epochs\)"):
        _train(
            tmp_path,
            epochs=2,
            steps_per_epoch=3,
            max_train_steps=5,
            hf_rungs="epoch:1,2",
            hf_rungs_dir=str(tmp_path / "r"),
        )


def test_whole_epochs_under_max_train_steps_are_saved(tmp_path):
    rungs = tmp_path / "r"
    saved, _ = _train(
        tmp_path,
        epochs=2,
        steps_per_epoch=3,
        max_train_steps=5,
        hf_rungs="epoch:1",
        hf_rungs_dir=str(rungs),
    )
    assert saved[0] == str(rungs / "epoch_1")


def test_patch_needs_the_steps_per_epoch_before_the_setup(tmp_path):
    f = tmp_path / "finetune.py"
    f.write_text(
        _UPSTREAM.replace("    num_update_steps_per_epoch = steps_per_epoch\n", "")
    )
    with pytest.raises(SystemExit, match="needs num_update_steps_per_epoch"):
        _MOD.patch(f)
