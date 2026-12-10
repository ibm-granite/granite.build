# SPDX-License-Identifier: Apache-2.0

"""``scripts/kube/install-prereqs.sh`` skips a pinned tool that is already installed.

The venv defaults to ``<repo>/.venv``, so its path contains whatever the clone's path
does. The "already the pinned version?" check must still work when that path has a
space, or kind and kubectl are downloaded again on every ``make kube-prereqs``.

Runs the real script with fakes ahead on PATH: a venv whose ``kind`` and ``kubectl``
print the pinned versions, ``socat`` and a GNU-style ``nc`` that pass their checks,
and ``curl``/``brew``/``sudo`` that only record that they ran. Nothing is downloaded
or installed.
"""

import os
import re
import subprocess
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "kube" / "install-prereqs.sh"
)


def _pinned(name: str) -> str:
    """The version the script pins for ``name`` (``KIND_VERSION`` or ``KUBECTL_VERSION``)."""
    match = re.search(rf"^{name}=(\S+)$", _SCRIPT.read_text(encoding="utf-8"), re.M)
    assert match, name
    return match.group(1)


def _write_tool(path: Path, body: str) -> None:
    """Write an executable bash script at ``path``."""
    path.write_text(f"#!/usr/bin/env bash\n{body}\n", encoding="utf-8")
    path.chmod(0o755)


def _fake_tools(root: Path, venv: Path, calls: Path) -> Path:
    """Make the fake venv tools and the fake system tools; return the system bin dir.

    Args:
        root: Where to put the fake system bin dir.
        venv: The venv whose ``bin/`` gets ``kind`` and ``kubectl``.
        calls: A file every downloader or installer appends its name and args to.

    Returns:
        The bin dir to put first on PATH.
    """
    (venv / "bin").mkdir(parents=True)
    _write_tool(
        venv / "bin" / "kind",
        f'echo "kind {_pinned("KIND_VERSION")} go1.24 darwin/arm64"',
    )
    _write_tool(
        venv / "bin" / "kubectl", f'echo "Client Version: {_pinned("KUBECTL_VERSION")}"'
    )
    bin_dir = root / "fakebin"
    bin_dir.mkdir()
    _write_tool(bin_dir / "socat", "exit 0")
    _write_tool(bin_dir / "nc", "exit 0")
    for tool in ("curl", "brew", "sudo"):
        _write_tool(bin_dir / tool, f'echo "{tool} $*" >> "{calls}"; exit 1')
    return bin_dir


@pytest.mark.parametrize(
    "clone_dir", ["clone", "my clone"], ids=["plain-path", "path-with-space"]
)
def test_installed_pinned_tools_are_not_downloaded_again(tmp_path, clone_dir):
    venv = tmp_path / clone_dir / ".venv"
    calls = tmp_path / "calls.log"
    bin_dir = _fake_tools(tmp_path, venv, calls)
    env = {**os.environ, "VENV": str(venv), "PATH": f"{bin_dir}:{os.environ['PATH']}"}
    proc = subprocess.run(
        ["bash", str(_SCRIPT)], env=env, capture_output=True, text=True, check=False
    )
    downloads = calls.read_text(encoding="utf-8") if calls.exists() else ""
    assert proc.returncode == 0, proc.stderr
    assert "installing" not in proc.stdout, proc.stdout
    assert not downloads, downloads
