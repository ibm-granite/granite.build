# SPDX-License-Identifier: Apache-2.0

"""The image's venv holds the versions the Dockerfile installs on top of the lock.

The post-`uv sync` install is requirements-overrides.txt (clearml, the security
pins and what they need), hashed and with --no-deps: nothing resolves at build
time, so these check that every compiled version is the one installed, and that
the venv as a whole is consistent (`uv pip check`), which is what says the
compiled delta missed nothing. The Dockerfile also deletes wandb's wandb-core binary, and the tracking path
the step runs must work without it. They skip where the image's venv is absent
(the repo venv). Run them in the image, with this step directory mounted, after a
build:

    # The image has no uv; `uv pip check` runs the Dockerfile's uv stage, mounted.
    UV=ghcr.io/astral-sh/uv:0.13.5@sha256:\\
32a7bb39b496babbd997b0a39a4d66c126bdaf5661b302bf6f06abda8deca6ff
    podman pull "$UV"
    podman run --rm --platform linux/amd64 --security-opt label=disable \\
      --entrypoint bash \\
      --mount type=image,source="$UV",destination=/opt/gb-uv \\
      -v "$PWD:/step:ro" <IMAGE_REF> \\
      -c 'PATH=/opt/gb-uv:$PATH python -m pytest -p no:cacheprovider \\
            /step/test/test_image_pins_in_image.py'

OPEN_INSTRUCT_HOME (default /opt/open-instruct) points them at another checkout.
"""

import importlib.metadata
import importlib.util
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tomllib

import pytest

_STEP_DIR = pathlib.Path(__file__).resolve().parents[1]
_OI_HOME = pathlib.Path(os.environ.get("OPEN_INSTRUCT_HOME", "/opt/open-instruct"))
_VENV = _OI_HOME / ".venv"

# Every "name==version" in the compiled overrides the Dockerfile installs.
_PINS = dict(
    re.findall(
        r"^([A-Za-z0-9_.-]+)==(\S+) \\$",
        (_STEP_DIR / "requirements-overrides.txt").read_text(),
        re.M,
    )
)


def _security_patches():
    """The security pins test_dockerfile.py keeps, loaded by path: several steps have
    a test_dockerfile.py, so importing it by name could pick another step's."""
    spec = importlib.util.spec_from_file_location(
        "_openinstruct_sft_test_dockerfile", _STEP_DIR / "test" / "test_dockerfile.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._PATCHED


pytestmark = pytest.mark.skipif(
    not _VENV.is_dir(), reason=f"no Open-Instruct venv at {_VENV}"
)


def test_runs_in_the_image_venv():
    assert pathlib.Path(sys.prefix).resolve() == _VENV.resolve()


def test_pins_parsed_from_the_overrides():
    # The compiled file holds the security pins and clearml (and what they need).
    patches = _security_patches()
    assert set(patches) | {"clearml"} <= set(_PINS)
    for pkg, version in patches.items():
        assert _PINS[pkg] == version, pkg


_CHECK_LINE = re.compile(r"The package `([^`]+)` requires `([A-Za-z0-9_.-]+)")


def _canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _unexplained(check_output: str, missing_ok: frozenset = frozenset()) -> list[str]:
    """The `uv pip check` reports no deliberate choice explains.

    Explained: open-instruct requiring a package requirements-overrides.in pins (the
    image moves past upstream's own pin on purpose: litellm, wandb); a package in
    upstream's ``override-dependencies`` (its lock already goes past the bound, as
    transformers does vLLM's); and a ``missing_ok`` package that is not installed.
    Any other report is a gap in the compiled overrides.
    """
    pins = (_STEP_DIR / "requirements-overrides.in").read_text()
    pinned = {_canonical(n) for n in re.findall(r"^([A-Za-z0-9_.-]+)==", pins, re.M)}
    project = tomllib.loads((_OI_HOME / "pyproject.toml").read_text())
    overridden = {
        _canonical(re.split(r"[<>=!~;\s\[]", spec, maxsplit=1)[0])
        for spec in project.get("tool", {})
        .get("uv", {})
        .get("override-dependencies", [])
    }
    bad = []
    for line in check_output.splitlines():
        if "requires" not in line:
            continue
        m = _CHECK_LINE.search(line)
        if not m:
            bad.append(line.strip())
            continue
        by, dep = _canonical(m[1]), _canonical(m[2])
        if by == "open-instruct" and dep in pinned:
            continue
        if dep in overridden:
            continue
        if dep in missing_ok and "not installed" in line:
            continue
        bad.append(line.strip())
    return bad


def _pip_check_problems(
    returncode: int, output: str, missing_ok: frozenset = frozenset()
) -> list[str]:
    """What fails the venv check: a non-zero `uv pip check` with no report (uv itself
    failing, a broken interpreter) or with a report _unexplained does not explain."""
    if returncode == 0:
        return []
    if not any("requires" in line for line in output.splitlines()):
        return [f"uv pip check exited {returncode} without a report"]
    return _unexplained(output, missing_ok)


def test_a_failed_check_needs_a_report():
    assert not _pip_check_problems(0, "")
    assert _pip_check_problems(2, "error: failed to query interpreter") == [
        "uv pip check exited 2 without a report"
    ]
    report = "The package `foo` requires `bar>=2`, but `1.0` is installed"
    assert _pip_check_problems(1, report) == [report]


def test_the_venv_is_consistent():
    # The image carries no uv: the docstring's podman line mounts the build's pinned
    # uv at /opt/gb-uv and puts it on PATH.
    uv = shutil.which("uv")
    assert (
        uv
    ), "no uv on PATH: mount the Dockerfile's uv stage (see this file's docstring)"
    p = subprocess.run(
        [uv, "pip", "check", "--python", sys.executable],
        capture_output=True,
        text=True,
        check=False,
    )
    # vllm is uninstalled on purpose (test_vllm_removed), so a package requiring it
    # is reported too.
    out = p.stdout + p.stderr
    assert not _pip_check_problems(
        p.returncode, out, missing_ok=frozenset({"vllm"})
    ), out


@pytest.mark.parametrize("pkg", sorted(_PINS))
def test_pinned_version_installed(pkg):
    assert importlib.metadata.version(pkg) == _PINS[pkg]


def test_ray_vendored_aiohttp_removed():
    import ray

    agent = (
        pathlib.Path(ray.__file__).parent
        / "_private/runtime_env/agent/thirdparty_files"
    )
    assert agent.is_dir()
    assert not list(agent.glob("aiohttp*"))


def test_vllm_removed():
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        importlib.metadata.version("vllm")


# finetune.py's tracker sequence with ClearML on (openinstruct_sft_run.sh passes
# --with_tracking --report_to wandb clearml --wandb_entity none): accelerate's wandb
# and clearml trackers, init_trackers with finetune.py's init_kwargs, the wandb run's
# URL, a few logs, end_training. With ClearML off the step passes no tracking flags,
# so no tracker starts.
_TRACKING_RUN = """
import pathlib, wandb
from accelerate import Accelerator
assert not (pathlib.Path(wandb.__file__).parent / "bin" / "wandb-core").exists()
acc = Accelerator(log_with=["wandb", "clearml"])
acc.init_trackers(
    "open_instruct_internal",
    {"learning_rate": 2e-5},
    init_kwargs={"wandb": {"name": "exp", "entity": "none", "tags": ["exp"]}},
)
print("url", acc.get_tracker("wandb").run.url)
for step in range(1, 4):
    acc.log({"train/loss": 1.0 / step}, step=step)
acc.end_training()
"""


def test_wandb_core_binary_deleted():
    import wandb

    assert not (pathlib.Path(wandb.__file__).parent / "bin" / "wandb-core").exists()


def test_disabled_wandb_next_to_clearml_runs_without_wandb_core(tmp_path):
    # The step always exports WANDB_MODE=disabled; ClearML runs offline here.
    if pathlib.Path(sys.prefix).resolve() != _VENV.resolve():
        pytest.skip(f"not the image's venv (sys.prefix {sys.prefix})")
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(tmp_path),
        "WANDB_MODE": "disabled",
        "CLEARML_OFFLINE_MODE": "1",
        "CLEARML_PROJECT": "openinstruct-sft",
        "CLEARML_TASK": "finetune",
        "CUDA_VISIBLE_DEVICES": "",
    }
    out = subprocess.run(
        [sys.executable, "-c", _TRACKING_RUN],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert out.returncode == 0, out.stderr
    assert "url None" in out.stdout.splitlines()
    # ClearML's offline session recorded the loss.
    sessions = list((tmp_path / ".clearml/cache/offline").glob("*.zip"))
    assert len(sessions) == 1
    import zipfile

    with zipfile.ZipFile(sessions[0]) as z:
        assert b"train/loss" in z.read("metrics.jsonl")
