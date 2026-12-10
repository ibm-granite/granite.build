# SPDX-License-Identifier: Apache-2.0

"""scripts/setup-templated-envs.sh (make templated-envs), run against a throwaway GB_HOME_DIR.

Covers when it moves an old (pre-#886) GB home: only once it has something to render.
"""

import os
import pathlib
import subprocess
import sys

_REPO = pathlib.Path(__file__).resolve().parents[3]
_SCRIPT = _REPO / "scripts" / "setup-templated-envs.sh"
_TEMPLATES = _REPO / "configurations" / "templates" / "environments"


def _run(
    tmp_path: pathlib.Path, params_dir: pathlib.Path
) -> subprocess.CompletedProcess:
    """Run the script with params_dir on the GB home tmp_path/gbhome.

    Args:
        tmp_path: The test's tmp dir.
        params_dir: The --env-params-dir to pass.

    Returns:
        The finished process, output captured.
    """
    return subprocess.run(
        ["bash", str(_SCRIPT), "--env-params-dir", str(params_dir)],
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": str(tmp_path),
            "GB_HOME_DIR": str(tmp_path / "gbhome"),
            "GB_PYTHON": sys.executable,
        },
        capture_output=True,
        text=True,
        check=False,
    )


def _old_home(tmp_path: pathlib.Path) -> pathlib.Path:
    """Lay out a pre-#886 home with one rendered environment and a script-written space.

    Returns:
        The old local-space/ directory.
    """
    old = tmp_path / "gbhome" / "local-space"
    env = old / "overlay/home/environments/skypilot-slurm/environment.yaml"
    env.parent.mkdir(parents=True)
    env.write_text("name: old\n")
    (old / "space.yaml").write_text(
        "# Written by scripts/setup-local-space.sh. A standalone space: the\n"
        f"name: public\nbase_uris:\n  - file://{old}/overlay\n"
    )
    return old


def test_a_run_that_renders_nothing_leaves_an_old_home_alone(tmp_path):
    """No parameter file matches a template: the script fails before migrating."""
    old = _old_home(tmp_path)
    params = tmp_path / "params"
    params.mkdir()
    (params / "no-such-template.yaml").write_text("X: y\n")
    proc = _run(tmp_path, params)
    assert proc.returncode != 0
    assert "matches a template" in proc.stderr
    assert (old / "space.yaml").is_file()
    assert (old / "overlay/home/environments/skypilot-slurm/environment.yaml").is_file()
    assert "migrate:" not in proc.stderr


def test_a_run_that_renders_moves_an_old_home_once(tmp_path):
    """With a parameter file, the old home is moved once, then rendered into."""
    old = _old_home(tmp_path)
    params = tmp_path / "params"
    params.mkdir()
    example = _TEMPLATES / "skypilot-slurm" / "example-parameters.yaml"
    (params / "skypilot-slurm.yaml").write_text(example.read_text())
    proc = _run(tmp_path, params)
    assert proc.returncode == 0, proc.stderr
    assert not old.exists()
    assert proc.stderr.count("is the old GB home layout") == 1
    rendered = (
        tmp_path
        / "gbhome/configurations/assets/home/environments/skypilot-slurm/environment.yaml"
    )
    assert "name: old" not in rendered.read_text()
