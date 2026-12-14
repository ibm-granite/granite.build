# SPDX-License-Identifier: Apache-2.0

"""Contract tests for the repetition-check step-template.yaml.

The run script is rendered with gbserver's own template filler and executed against a
stand-in interpreter that records its argv, so a rung list that does not reach the
script whole (a failure found in a test run) fails here.
"""

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from gbserver.utils.template import fill_template

_DIR = Path(__file__).resolve().parent.parent


def _image_env(tmp_path, step, python=None):
    """Emulate the baked image: DISTILL_HOME/steps/<step> holds this step's scripts, and a
    `python` first on PATH (the image puts its venv there) is the test's own interpreter.
    """
    home = tmp_path / "distill-home"
    (home / "steps").mkdir(parents=True)
    (home / "steps" / step).symlink_to(_DIR / "src")
    shim = tmp_path / "shim"
    shim.mkdir()
    py = shim / "python"
    py.write_text(f'#!/bin/sh\nexec "{python or sys.executable}" "$@"\n')
    py.chmod(0o755)
    return {
        **os.environ,
        "GB_BUILD_WORKDIR": str(tmp_path),
        "DISTILL_HOME": str(home),
        "PATH": f"{shim}{os.pathsep}{os.environ['PATH']}",
    }


_STEP = _DIR / "step-template.yaml"


@pytest.fixture(scope="module")
def step():
    return yaml.safe_load(_STEP.read_text())


@pytest.fixture(scope="module")
def launcher(step):
    return step["environment_configs"]["Skypilot"]["launchers"]["gen_smoke"]["config"]


def test_it_is_a_slurm_skypilot_step(step):
    assert step["name"] == "repetition-check"
    assert step["environment_configs"]["Skypilot"]["subtypes"] == ["lsf", "slurm"]


def test_it_declares_the_output_it_registers(step):
    assert set(step["outputs"]["required"]) == {"repetition_report"}


def test_the_script_is_shipped_with_the_step(launcher):
    assert "file_mounts" not in launcher
    assert (_DIR / "src" / "gen_smoke.py").is_file()


def test_the_default_gates_the_final_rung(step):
    assert step["config"]["gen_smoke_config"]["gate_final_rung"] is True


@pytest.mark.parametrize("gate,flag", [(True, "true"), (False, "false")])
def test_every_rung_reaches_the_script_as_its_own_argument(
    step, launcher, tmp_path, gate, flag
):
    argv_log = tmp_path / "argv.json"
    fake = tmp_path / "python"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"json.dump(sys.argv[1:], open({str(argv_log)!r}, 'w'))\n"
    )
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    rungs = ["25:/w/export-25", "500:/w/export-500", "2000:/w/export-2000"]
    config = {
        "gen_smoke_config": {
            **step["config"]["gen_smoke_config"],
            "rungs": rungs,
            "gate_final_rung": gate,
        }
    }
    script = fill_template(templ=launcher["run"], data={"config": config})

    result = subprocess.run(
        ["bash", "-c", script],
        cwd=_DIR,
        env=_image_env(tmp_path, "repetition-check", python=str(fake)),
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    argv = json.loads(argv_log.read_text())
    assert argv == [
        str(tmp_path / "distill-home" / "steps" / "repetition-check" / "gen_smoke.py"),
        str(tmp_path / "gen-smoke" / "repetition.json"),
        "0.15",
        "256",
        flag,
        *rungs,
    ]


def test_the_slurm_executors_stripped_env_is_restored(launcher):
    """The SLURM executor runs tasks under `env -u PYTHONPATH` with no VIRTUAL_ENV, so the
    image's ENV values for both are gone at run time and each step sets them itself."""
    envs = launcher["envs"]
    assert envs["PYTHONPATH"] == "/opt/distill/src"
    assert envs["VIRTUAL_ENV"] == "/stage/.venv"
