# SPDX-License-Identifier: Apache-2.0

"""The image's venv holds the versions the Dockerfile installs on top of the lock.

The post-`uv sync` installs (clearml and the security pins) are pinned on the
command line, outside upstream's lock, so nothing else checks what they resolved
to. They skip where the image's venv is absent (the repo venv). Run them in the
image, with this step directory mounted, after a build:

    podman run --rm --platform linux/amd64 --entrypoint bash \\
      -v "$PWD:/step:ro" <IMAGE_REF> \\
      -c 'python -m pytest -p no:cacheprovider /step/test/test_image_pins_in_image.py'

OPEN_INSTRUCT_HOME (default /opt/open-instruct) points them at another checkout.
"""

import importlib.metadata
import importlib.util
import os
import pathlib
import re
import sys

import pytest

_STEP_DIR = pathlib.Path(__file__).resolve().parents[1]
_OI_HOME = pathlib.Path(os.environ.get("OPEN_INSTRUCT_HOME", "/opt/open-instruct"))
_VENV = _OI_HOME / ".venv"

# Every "name==version" on the Dockerfile's `uv pip install --python .venv/bin/python`
# commands (the continuation lines included), and only those: a quoted pin elsewhere in
# the file, or chained with && or ; after the command, is for another interpreter and
# is not expected in this venv.
_INSTALL_COMMAND = re.compile(
    r"uv pip install --python \.venv/bin/python((?:[^\n\\&;]|\\\n|&(?!&))*)"
)
_PINS = {
    name: version
    for command in _INSTALL_COMMAND.findall((_STEP_DIR / "Dockerfile").read_text())
    for name, version in re.findall(r'"([A-Za-z0-9_.-]+)==([0-9][^"]*)"', command)
}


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


def test_pins_parsed_from_the_dockerfile():
    # The regex found exactly the security pins plus clearml: no more, none missed.
    patches = _security_patches()
    assert set(_PINS) == set(patches) | {"clearml"}
    for pkg, version in patches.items():
        assert _PINS[pkg] == version, pkg


@pytest.mark.parametrize("pkg", sorted(_PINS))
def test_pinned_version_installed(pkg):
    assert importlib.metadata.version(pkg) == _PINS[pkg]


def test_ray_vendored_aiohttp_removed():
    import ray

    agent = pathlib.Path(ray.__file__).parent / "_private/runtime_env/agent/thirdparty_files"
    assert agent.is_dir()
    assert not list(agent.glob("aiohttp*"))


def test_vllm_removed():
    with pytest.raises(importlib.metadata.PackageNotFoundError):
        importlib.metadata.version("vllm")
