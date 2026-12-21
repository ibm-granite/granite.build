# SPDX-License-Identifier: Apache-2.0

"""Unit tests for src/openinstruct_rl_setup.sh: the image sanity check.

The real image venv isn't available here, so OPEN_INSTRUCT_PYTHON points at a
stub that records its argv and exits as told.
"""

import pathlib
import stat
import subprocess

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[1] / "src" / "openinstruct_rl_setup.sh"
)


def _stub(path: pathlib.Path, body: str) -> pathlib.Path:
    path.write_text("#!/usr/bin/env bash\n" + body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _run(tmp_path, py_body, with_home=True):
    home = tmp_path / "oi"
    if with_home:
        (home / "open_instruct").mkdir(parents=True)
        (home / "open_instruct" / "grpo_fast.py").write_text("")
    py = _stub(tmp_path / "py", py_body)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _stub(bin_dir / "nvidia-smi", 'echo "NVIDIA A10G, 23028 MiB"\n')
    env = {
        "PATH": f"{bin_dir}:/usr/bin:/bin",
        "HOME": str(tmp_path),
        "OPEN_INSTRUCT_HOME": str(home),
        "OPEN_INSTRUCT_PYTHON": str(py),
    }
    return subprocess.run(
        ["bash", str(_SCRIPT)], capture_output=True, text=True, env=env, check=False
    )


def test_ok_image_passes(tmp_path):
    proc = _run(tmp_path, 'echo "open_instruct ok, vllm 0.19.1"\n')
    assert proc.returncode == 0, proc.stderr
    assert "openinstruct-rl: open_instruct ok, vllm 0.19.1" in proc.stdout
    assert "NVIDIA A10G" in proc.stdout


def test_missing_finetune_py_fails(tmp_path):
    proc = _run(tmp_path, "true\n", with_home=False)
    assert proc.returncode == 1
    assert "grpo_fast.py not found" in proc.stderr


def test_import_failure_fails(tmp_path):
    proc = _run(tmp_path, 'echo "ModuleNotFoundError: vllm" >&2; exit 1\n')
    assert proc.returncode == 1
    assert "cannot import" in proc.stderr


def test_checks_the_rm_patch_and_vllm(tmp_path):
    # The stub saves the -c program it was given (setup prints only its last line).
    prog = tmp_path / "prog.py"
    proc = _run(tmp_path, f'printf "%s\\n" "$2" > {prog}; echo ok\n')
    assert proc.returncode == 0, proc.stderr
    text = prog.read_text()
    assert "import deepspeed, ray, transformers, vllm" in text
    assert "GeneralRMVerifier" in text and "GeneralIdentityRMVerifier" in text
