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
import requests
import yaml

from gbserver.utils import sky_patches, sky_plugin_env

_LIBRARY = Path(__file__).resolve().parents[3] / "scripts" / "sky-plugins.sh"


def _health(status: str) -> SimpleNamespace:
    """A stand-in for ``sky.api_info()``'s response with the given status."""
    return SimpleNamespace(status=SimpleNamespace(value=status))


@pytest.fixture(name="gb_home")
def fixture_gb_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An empty GB home, with SKYPILOT_SERVER_PLUGINS_CONFIG unset for the test.

    ``delenv`` only restores a variable that was set, so what ``main()`` sets is
    undone by ``_run``'s ``mock.patch.dict(os.environ)``, not here.
    """
    home = tmp_path / "gbhome"
    monkeypatch.setenv("GB_HOME_DIR", str(home))
    monkeypatch.delenv("SKYPILOT_SERVER_PLUGINS_CONFIG", raising=False)
    return home


def _run(capsys: pytest.CaptureFixture, *, health=None, error=None, patched=True):
    """Run ``main()`` with a stubbed API server, restoring ``os.environ`` after.

    ``main()`` sets ``SKYPILOT_SERVER_PLUGINS_CONFIG`` in this process (through
    ``sky_patches.ensure_plugin_config``), and the ``gb_home`` fixture's ``delenv``
    records no undo when the variable wasn't set, so the run is wrapped in
    ``mock.patch.dict(os.environ)``: later tests on the worker never see it.

    Args:
        capsys: pytest's output capture.
        health: The status ``sky.api_info()`` reports, or None when ``error`` is set.
        error: An exception ``sky.api_info()`` raises (no server running).
        patched: What ``server_has_patches()`` reports, or an exception it raises.

    Returns:
        (exit code, stdout, stderr).
    """
    api_info = mock.Mock(side_effect=error, return_value=_health(health or "healthy"))
    if isinstance(patched, BaseException):
        has_patches = mock.Mock(side_effect=patched)
    else:
        has_patches = mock.Mock(return_value=patched)
    with (
        mock.patch.dict(os.environ),
        mock.patch.object(sky_plugin_env.sky, "api_info", api_info),
        mock.patch.object(sky_patches, "server_has_patches", has_patches),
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


def test_a_run_leaves_the_test_process_environment_alone(gb_home, capsys):
    # main() exports the variable through ensure_plugin_config; a later test on the
    # same worker must not see it, pointing at this test's deleted tmp_path.
    # Read into locals, so a failure shows only this value, never all of os.environ.
    before = os.environ.get("SKYPILOT_SERVER_PLUGINS_CONFIG")
    code, out, _ = _run(capsys, error=ConnectionError("refused"))
    after = os.environ.get("SKYPILOT_SERVER_PLUGINS_CONFIG")
    assert code == 0
    assert Path(out.strip()) == gb_home / "sky_plugins.yaml"
    assert after == before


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


def test_a_running_server_without_the_plugin_is_refused(gb_home, capsys):
    code, out, err = _run(capsys, health="healthy", patched=False)
    assert code == sky_plugin_env.EXIT_SERVER_WITHOUT_PLUGIN
    assert not out
    assert "sky api stop" in err
    assert "sky_patches" in err
    # Refused before the GB home is touched.
    assert not (gb_home / "sky_plugins.yaml").exists()


def test_requests_connection_refused_means_no_server(gb_home, capsys):
    # What sky.api_info() really raises with nothing listening.
    code, out, _ = _run(capsys, error=requests.exceptions.ConnectionError("refused"))
    assert code == 0
    assert Path(out.strip()) == gb_home / "sky_plugins.yaml"


@pytest.mark.parametrize(
    "error",
    [requests.exceptions.ConnectionError("reset"), ValueError("not JSON")],
    ids=["dropped", "bad-response"],
)
def test_a_failed_plugins_probe_is_reported_not_raised(gb_home, capsys, error):
    # /api/health answered, then /api/plugins failed (e.g. a server mid-restart).
    code, out, err = _run(capsys, health="healthy", patched=error)
    assert code == sky_plugin_env.EXIT_PROBE_FAILED
    assert not out
    assert "Traceback" not in err
    assert str(error) in err
    assert "sky api stop" in err
    assert not (gb_home / "sky_plugins.yaml").exists()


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


def _run_library(tmp_path: Path, python_body: str) -> subprocess.CompletedProcess:
    """Source scripts/sky-plugins.sh in bash with a fake Python, and call the helper.

    Args:
        tmp_path: Where to write the fake Python.
        python_body: The fake Python's shell body (what it prints, its exit status).

    Returns:
        The finished bash process; stdout ends with the exported variable's value.
    """
    fake = tmp_path / "fake-python"
    fake.write_text(f"#!/usr/bin/env bash\n{python_body}\n", encoding="utf-8")
    fake.chmod(0o755)
    env = {**os.environ, "GB_SKY_PLUGINS_PYTHON": str(fake)}
    env.pop("SKYPILOT_SERVER_PLUGINS_CONFIG", None)
    script = f'. "{_LIBRARY}" && gb_sky_plugins_env; rc=$?; echo "[$SKYPILOT_SERVER_PLUGINS_CONFIG]"; exit $rc'
    return subprocess.run(
        ["bash", "-c", script], env=env, capture_output=True, text=True, check=False
    )


def test_a_python_without_gbserver_gets_a_venv_hint(tmp_path):
    proc = _run_library(
        tmp_path,
        "echo \"ModuleNotFoundError: No module named 'gbserver'\" >&2; exit 1",
    )
    assert proc.returncode != 0
    assert proc.stdout.strip() == "[]"  # left unset
    assert "source .venv/bin/activate" in proc.stderr
    assert "GB_SKY_PLUGINS_PYTHON" in proc.stderr


@pytest.mark.parametrize(
    "code",
    [sky_plugin_env.EXIT_SERVER_WITHOUT_PLUGIN, sky_plugin_env.EXIT_PROBE_FAILED],
)
def test_a_refusal_keeps_its_own_fix_without_a_venv_hint(tmp_path, code):
    proc = _run_library(tmp_path, f"echo 'stop it with sky api stop' >&2; exit {code}")
    assert proc.returncode != 0
    assert proc.stdout.strip() == "[]"
    assert "sky api stop" in proc.stderr
    assert ".venv" not in proc.stderr
