# SPDX-License-Identifier: Apache-2.0

"""src/openinstruct_rl_finalize.py is the openinstruct-sft step's finalize.

The two images are built from separate step dirs, so each carries its own copy.
The copy differs only in the step's name; the SFT step's tests cover what it
does (test_openinstruct_sft_finalize.py), and this keeps the two from drifting.
"""

import pathlib

_TRAIN = pathlib.Path(__file__).resolve().parents[3]


def test_finalize_is_the_sft_steps_with_the_name_changed():
    rl = (
        _TRAIN / "openinstruct-rl" / "skypilot" / "src" / "openinstruct_rl_finalize.py"
    ).read_text()
    sft = (
        _TRAIN
        / "openinstruct-sft"
        / "skypilot"
        / "src"
        / "openinstruct_sft_finalize.py"
    ).read_text()
    renamed = sft.replace("openinstruct-sft", "openinstruct-rl").replace(
        "openinstruct_sft", "openinstruct_rl"
    )
    assert rl == renamed
