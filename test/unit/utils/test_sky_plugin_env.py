# SPDX-License-Identifier: Apache-2.0

"""``python -m gbserver.utils.sky_plugin_env``: the plugins config for scripts that call ``sky``.

A ``sky`` CLI call made with no API server running starts one, and that server
loads gbserver's ``sky_patches`` plugin only if ``SKYPILOT_SERVER_PLUGINS_CONFIG``
names a config listing it (#937). The setup scripts export the path this command
prints. It also refuses (non-zero, with the fix) when a server is already running
without the plugin, since the variable can't help a server that is already up.
"""

import os
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import yaml

from gbserver.utils import sky_patches, sky_plugin_env

_LIBRARY = Path(__file__).resolve().parents[3] / "scripts" / "sky-plugins.sh"


def _health(status: str) -> SimpleNamespace:
    """A stand-in for ``sky.api_info()``'s response with the given status."""
    return SimpleNamespace(status=SimpleNamespace(value=status))


@pytest.fixture(name="gb_home")
def fixture_gb_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty GB home, with SKYPILOT_SERVER_PLUGINS_CONFIG unset and restored after."""
    home = tmp_path / "gbhome"
    monkeypatch.setenv("GB_HOME_DIR", str(home))
    monkeypatch.delenv("SKYPILOT_SERVER_PLUGINS_CONFIG", raising=False)
    return home


def _run(capsys: pytest.CaptureFixture, *, health=None, error=None, patched=True):
    """Run ``main()`` with a stubbed API server.

    Args:
        capsys: pytest's output capture.
        health: The status ``sky.api_info()`` reports, or None when ``error`` is set.
        error: An exception ``sky.api_info()`` raises (no server running).
        patched: What ``server_has_patches()`` reports.

    Returns:
        (exit code, stdout, stderr).
    """
    api_info = mock.Mock(side_effect=error, return_value=_health(health or "healthy"))
    with (
        mock.patch.object(sky_plugin_env.sky, "api_info", api_info),
        mock.patch.object(sky_patches, "server_has_patches", return_value=patched),
    ):
        code = sky_plugin_env.main()
    out, err = capsys.readouterr()
    return code, out, err


def test_no_server_prints_a_config_that_lists_the_plugin(gb_home, capsys):
    code, out, _ = _run(capsys, error=ConnectionError("refused"))
    assert code == 0
    path = Path(out.strip())
    assert path == gb_home / "sky_plugins.yaml"
    plugins = yaml.safe_load(path.read_text(encoding="utf-8"))["plugins"]
    assert {"class": "gbserver.utils.sky_patches.SkyPatchesPlugin"} in plugins


def test_a_server_with_the_plugin_is_fine(gb_home, capsys):
    code, out, err = _run(capsys, health="healthy", patched=True)
    assert code == 0
    assert Path(out.strip()) == gb_home / "sky_plugins.yaml"
    assert not err


def test_an_unhealthy_server_is_left_for_sky_to_restart(gb_home, capsys):
    # sky starts a fresh server, which then reads the exported config.
    code, out, _ = _run(capsys, health="unhealthy", patched=False)
    assert code == 0
    assert Path(out.strip()) == gb_home / "sky_plugins.yaml"


@pytest.mark.usefixtures("gb_home")
def test_a_running_server_without_the_plugin_is_refused(capsys):
    code, out, err = _run(capsys, health="healthy", patched=False)
    assert code == sky_plugin_env.EXIT_SERVER_WITHOUT_PLUGIN
    assert not out
    assert "sky api stop" in err
    assert "sky_patches" in err


def test_other_plugins_in_the_config_are_kept(gb_home, capsys):
    gb_home.mkdir(parents=True)
    other = {"class": "some.other.Plugin"}
    (gb_home / "sky_plugins.yaml").write_text(
        yaml.safe_dump({"plugins": [other]}), encoding="utf-8"
    )
    code, out, _ = _run(capsys, error=ConnectionError("refused"))
    assert code == 0
    plugins = yaml.safe_load(Path(out.strip()).read_text(encoding="utf-8"))["plugins"]
    assert other in plugins
    assert len(plugins) == 2


def _closed_port() -> int:
    """A loopback port nothing listens on, so a SkyPilot probe gets a refusal."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_the_shell_library_exports_the_config(tmp_path):
    """scripts/sky-plugins.sh exports the path, from a real bash, with no server up."""
    home = tmp_path / "gbhome"
    env = {
        **os.environ,
        "GB_HOME_DIR": str(home),
        "GB_SKY_PLUGINS_PYTHON": sys.executable,
        "SKYPILOT_API_SERVER_ENDPOINT": f"http://127.0.0.1:{_closed_port()}",
    }
    env.pop("SKYPILOT_SERVER_PLUGINS_CONFIG", None)
    script = f'. "{_LIBRARY}" && gb_sky_plugins_env && echo "$SKYPILOT_SERVER_PLUGINS_CONFIG"'
    proc = subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip().splitlines()[-1] == str(home / "sky_plugins.yaml")
