# SPDX-License-Identifier: Apache-2.0

"""bfcl-v3's handler in the bfcl step's run script.

Where a run writes is the shared output-dir macro's business (steps/eval/shared/
output_dir.j2, tested through every family by test/unit/asset/
test_eval_output_dir_block.py): it names the run by its result-changing options, so
handler=legacy-granite lands in a dir of its own, apart from fc's. This checks that
for the two v3 handlers (they write the same results.json and generation.json, so
they must not share a dir or an artifact URI), and the bfcl step's own early refusal
of a handler the harness does not know, which must come before the job starts, not
after the GPU is up. The script is rendered as gbserver renders it and its head run
in bash."""

import subprocess
import tempfile
from pathlib import Path

import pytest
from libgbtest.step_templates import expanded_step_template

TEMPLATE = Path(__file__).resolve().parent.parent / "step-template.yaml"


def _run(tmp_path, benchmark, options, output_dir=""):
    from gbserver.utils.template import fill_template

    step = expanded_step_template(TEMPLATE)
    launcher = step["environment_configs"]["Skypilot"]["launchers"]["granite"]
    ctx = dict(
        step["config"],
        benchmark=benchmark,
        model_path="/m/granite",
        options=options,
        output_root="root",
        output_dir=output_dir,
    )
    script = fill_template(launcher["config"]["run"], {"config": ctx}, strict=True)
    head, made, _ = script.partition("OPTS=()\n")
    assert made, "the run script no longer builds OPTS"
    tmp_path = Path(tempfile.mkdtemp(dir=tmp_path))  # one run, one dir
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "granite-evals"
    stub.write_text("#!/bin/sh\nexit 0\n")
    stub.chmod(0o755)
    work = tmp_path / "work"
    work.mkdir()
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "GB_BUILD_WORKDIR": str(work),
    }

    proc = subprocess.run(
        ["bash", "-c", head + 'echo "OUT=$OUTPUT_DIR"\n'],
        env=env,
        capture_output=True,
        text=True,
    )
    proc.work = work
    return proc


def _out(tmp_path, *args, **kwargs):
    proc = _run(tmp_path, *args, **kwargs)
    assert proc.returncode == 0, proc.stderr
    line = next(ln for ln in proc.stdout.splitlines() if ln.startswith("OUT="))
    return Path(line[4:]).relative_to(proc.work)


def test_the_two_v3_handlers_get_distinct_dirs(tmp_path):
    fc = _out(tmp_path, "bfcl-v3", "handler=fc max_failed_frac=0.05")
    legacy = _out(tmp_path, "bfcl-v3", "handler=legacy-granite max_failed_frac=0.05")
    assert legacy == Path("root/granite/bfcl-v3@handler-legacy-granite")
    assert fc == Path("root/granite/bfcl-v3@handler-fc")
    assert fc != legacy


def test_the_documented_comparison_run_dir(tmp_path):
    # USAGE, README and the recipe name this dir for the Granite 4.0 comparison run. Keys are
    # sorted, so handler comes first; max_failed_frac is operational and stays out of the name.
    for opts in (
        "handler=legacy-granite max_failed_frac=0.05 temperature=0.001",
        "temperature=0.001 handler=legacy-granite",
    ):
        assert _out(tmp_path, "bfcl-v3", opts) == Path(
            "root/granite/bfcl-v3@handler-legacy-granite@temperature-0.001"
        )


def test_the_last_handler_names_the_dir_as_option_reads_it(tmp_path):
    # The recipes put handler= first and the user's OPTIONS after it.
    assert _out(tmp_path, "bfcl-v3", "handler=fc handler=legacy-granite") == Path(
        "root/granite/bfcl-v3@handler-legacy-granite"
    )


@pytest.mark.parametrize("output_dir", ["", "x/y"])
@pytest.mark.parametrize(
    "options, shown",
    [
        ("handler=legacy_granite", "legacy_granite"),
        ("handler=fc handler=nope", "nope"),
        (
            "handler=",
            "",
        ),  # an empty value is not fc: refuse it here, not in the harness
        ("handler=legacy-granite handler=", ""),
    ],
)
def test_v3_refuses_an_unknown_or_empty_handler_early(
    tmp_path, output_dir, options, shown
):
    proc = _run(tmp_path, "bfcl-v3", options, output_dir=output_dir)
    assert proc.returncode == 1
    assert f"handler '{shown}' is not one of fc, legacy-granite" in proc.stderr
    assert "OUT=" not in proc.stdout


@pytest.mark.parametrize("options", ["", "temperature=0.5", "handler=fc"])
def test_v3_without_a_handler_or_with_fc_is_accepted(tmp_path, options):
    assert _run(tmp_path, "bfcl-v3", options).returncode == 0


def test_v4_does_not_read_handler(tmp_path):
    # handler= is a v3 option; v4 leaves whatever it is to the harness.
    assert _run(tmp_path, "bfcl-v4", "handler=legacy_granite").returncode == 0
