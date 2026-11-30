# SPDX-License-Identifier: Apache-2.0

"""Where the bfcl step writes: $output_root/$run_name/$benchmark, and for bfcl-v3 with a
handler other than fc, $benchmark-<handler>. The two v3 handlers write the same
results.json and generation.json, so with the default run_name they must not share a
directory (and so an artifact URI, which is the emitted file's path). The script's own
lines run in bash, as the template."""

import re
import subprocess
from pathlib import Path

import pytest
import yaml

TEMPLATE = Path(__file__).resolve().parent.parent / "step-template.yaml"


def _run(tmp_path, benchmark, options, run_name="", output_dir="", model="/m/granite"):
    step = yaml.safe_load(TEMPLATE.read_text())
    run = step["environment_configs"]["Skypilot"]["launchers"]["granite"]["config"][
        "run"
    ]
    block = re.search(
        r'^\s*OUTPUT_DIR="\{\{ config\.output_dir \}\}"\n.*?^\s*mkdir -p "\$OUTPUT_DIR"\n',
        run,
        re.S | re.M,
    ).group(0)
    for key, value in {
        "{{ config.output_dir }}": output_dir,
        "{{ config.output_root }}": "root",
        "{{ config.run_name }}": run_name,
        "{{ config.model_path }}": model,
        "{{ config.options }}": options,
    }.items():
        block = block.replace(key, value)
    assert "{{" not in block, block
    script = f"set -e\nBENCHMARK={benchmark}\nGB_BUILD_WORKDIR={tmp_path}\n{block}echo $OUTPUT_DIR"
    return subprocess.run(["bash", "-c", script], capture_output=True, text=True)


def _out(tmp_path, *args, **kwargs):
    proc = _run(tmp_path, *args, **kwargs)
    assert proc.returncode == 0, proc.stderr
    return Path(proc.stdout.strip()).relative_to(tmp_path)


@pytest.mark.parametrize(
    "options",
    ["", "handler=fc max_failed_frac=0.05", "temperature=0.5"],
)
def test_v3_fc_keeps_the_path(tmp_path, options):
    assert _out(tmp_path, "bfcl-v3", options) == Path("root/granite/bfcl-v3")


def test_v3_legacy_granite_gets_its_own_dir(tmp_path):
    fc = _out(tmp_path, "bfcl-v3", "handler=fc max_failed_frac=0.05")
    legacy = _out(tmp_path, "bfcl-v3", "handler=legacy-granite max_failed_frac=0.05")
    assert legacy == Path("root/granite/bfcl-v3-legacy-granite")
    assert fc != legacy


def test_the_last_handler_wins_as_option_does(tmp_path):
    # The recipes put handler= first and the user's OPTIONS after it.
    assert _out(tmp_path, "bfcl-v3", "handler=fc handler=legacy-granite") == Path(
        "root/granite/bfcl-v3-legacy-granite"
    )
    assert _out(tmp_path, "bfcl-v3", "handler=legacy-granite handler=fc") == Path(
        "root/granite/bfcl-v3"
    )


def test_v4_and_an_explicit_dir_are_untouched(tmp_path):
    assert _out(tmp_path, "bfcl-v4", "handler=legacy-granite") == Path(
        "root/granite/bfcl-v4"
    )
    assert _out(
        tmp_path, "bfcl-v3", "handler=legacy-granite", output_dir="x/y"
    ) == Path("x/y")


@pytest.mark.parametrize("output_dir", ["", "x/y"])
def test_v3_refuses_an_unknown_handler_before_creating_a_dir(tmp_path, output_dir):
    proc = _run(tmp_path, "bfcl-v3", "handler=legacy_granite", output_dir=output_dir)
    assert proc.returncode == 1
    assert "handler 'legacy_granite' is not one of fc, legacy-granite" in proc.stderr
    assert not any(tmp_path.iterdir())  # nothing was created
