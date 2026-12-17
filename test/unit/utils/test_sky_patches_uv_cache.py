#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""sky_patches: `slurm.cluster_configs.<cluster>.uv_cache_dir` shares uv's cache.

The patched slurm instance.get_command_runners (applied by test/conftest.py) runs
on a real ClusterInfo. The login-node lookups it makes over SSH (SlurmClient, the
runtime and base dirs) are replaced, so the tests run offline.
"""

import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

pytest.importorskip("sky")
from sky import skypilot_config  # noqa: E402  pylint: disable=wrong-import-position
from sky.provision import common  # noqa: E402  pylint: disable=wrong-import-position
from sky.provision.slurm import (  # noqa: E402  pylint: disable=wrong-import-position
    instance as slurm_instance,
)
from sky.utils import (  # noqa: E402  pylint: disable=wrong-import-position
    command_runner,
    common_utils,
    schemas,
)

from gbserver.utils import (  # noqa: E402  pylint: disable=wrong-import-position
    sky_patches,
)

_CLUSTER = "slurm-docker"


def _env_setup(runner) -> str:
    """The shell a Slurm runner (or the runner class) puts before each command.

    SkyPilot keeps it in the private ``_ENV_SETUP``; read it in one place.

    Args:
        runner: A ``SlurmCommandRunner``, or the class itself for SkyPilot's
            default.

    Returns:
        The runner's ``_ENV_SETUP`` string.
    """
    return getattr(runner, "_ENV_SETUP")


_SKYPILOT_DEFAULT = _env_setup(command_runner.SlurmCommandRunner)


def _runners(
    monkeypatch: pytest.MonkeyPatch,
    cluster_config: Dict[str, Any],
    slurm_user: Optional[str] = None,
    sky_base_dir: str = "/shared",
) -> List[command_runner.SlurmCommandRunner]:
    """The runners get_command_runners builds with ``cluster_config`` set.

    Args:
        monkeypatch: Replaces the SkyPilot config lookup and the login-node
            calls for the test.
        cluster_config: The ``slurm.cluster_configs.<cluster>`` settings the
            config lookup returns, e.g. ``{"uv_cache_dir": "/shared/.sky_uv"}``.
        slurm_user: SkyPilot's submit user (``submit_as_user``), or None to run
            as the login user, ``granitebuild``.
        sky_base_dir: What SkyPilot resolves the cluster's base dir to: the
            ``workdir`` with its ``$VAR``s expanded, when one is set.

    Returns:
        The runners, one per node of a one-node cluster.
    """

    def region_config(*, cloud, region, keys, default_value=None, **_kwargs):
        """``get_effective_region_config``, reading ``cluster_config``.

        Args:
            cloud: Must be ``slurm``.
            region: Must be the test's cluster.
            keys: The setting path; only its first key is read.
            default_value: Returned when the setting is not in ``cluster_config``.
            **_kwargs: Other arguments SkyPilot passes, ignored.

        Returns:
            The setting's value, or ``default_value``.
        """
        assert (cloud, region) == ("slurm", _CLUSTER)
        return cluster_config.get(keys[0], default_value)

    monkeypatch.setattr(skypilot_config, "get_effective_region_config", region_config)
    monkeypatch.setattr(slurm_instance.slurm, "SlurmClient", lambda *a, **k: None)
    monkeypatch.setattr(
        slurm_instance, "_resolve_skypilot_runtime_dir", lambda *a: "/tmp/c"
    )
    monkeypatch.setattr(
        slurm_instance, "_resolve_sky_base_dir", lambda *a: sky_base_dir
    )
    instance = common.InstanceInfo(
        instance_id="job2-c1-0",
        internal_ip="c1",
        external_ip="127.0.0.1",
        tags={"skypilot-cluster-name": "c", "job_id": "2", "node": "c1"},
    )
    cluster_info = common.ClusterInfo(
        instances={"job2-c1-0": [instance]},
        head_instance_id="job2-c1-0",
        provider_name="slurm",
        provider_config={
            "cluster": _CLUSTER,
            "ssh": {"hostname": "127.0.0.1", "user": "granitebuild"},
            **({"slurm_user": slurm_user} if slurm_user else {}),
        },
    )
    return slurm_instance.get_command_runners(cluster_info)


def test_unset_keeps_skypilots_node_local_cache(monkeypatch):
    (runner,) = _runners(monkeypatch, {})
    assert _env_setup(runner) == _SKYPILOT_DEFAULT
    assert "/tmp/uv_cache_$(id -u)" in _env_setup(runner)


def test_set_moves_wheels_and_python_under_the_shared_path(monkeypatch):
    (runner,) = _runners(monkeypatch, {"uv_cache_dir": "/shared/.sky_uv/"})
    setup = _env_setup(runner)
    assert setup == sky_patches.uv_env_setup(
        "/shared/.sky_uv", "granitebuild", _SKYPILOT_DEFAULT
    )
    assert "gb_uv_cache=/shared/.sky_uv/uv_cache_granitebuild;" in setup
    assert "gb_uv_python=/shared/.sky_uv/uv_python_granitebuild;" in setup
    # SkyPilot's export is what runs when the node-side check fails.
    assert setup.endswith(f"{_SKYPILOT_DEFAULT}; fi")
    # Only this runner changes; other clusters keep SkyPilot's default.
    assert _env_setup(command_runner.SlurmCommandRunner) == _SKYPILOT_DEFAULT


def test_the_folders_are_named_after_the_submit_user_when_there_is_one(monkeypatch):
    # With submit_as_user, jobs run as each SkyPilot user's own account, not
    # the login user, so that account owns the folders.
    (runner,) = _runners(
        monkeypatch, {"uv_cache_dir": "/shared/.sky_uv"}, slurm_user="alice"
    )
    assert "/shared/.sky_uv/uv_cache_alice" in _env_setup(runner)
    assert "/shared/.sky_uv/uv_python_alice" in _env_setup(runner)


def test_a_workdir_defaults_the_cache_to_its_sky_uv_folder(monkeypatch):
    (runner,) = _runners(
        monkeypatch, {"workdir": "/shared/gb"}, sky_base_dir="/shared/gb"
    )
    assert _env_setup(runner) == sky_patches.uv_env_setup(
        "/shared/gb/.sky_uv", "granitebuild", _SKYPILOT_DEFAULT
    )


def test_the_default_uses_the_resolved_workdir(monkeypatch):
    # SkyPilot expands the workdir's $VARs on the login node; the default
    # follows the expanded path.
    (runner,) = _runners(
        monkeypatch, {"workdir": "$HOME/sky"}, sky_base_dir="/home/granitebuild/sky/"
    )
    assert "gb_uv_base=/home/granitebuild/sky/.sky_uv;" in _env_setup(runner)


def test_the_default_folders_are_named_after_the_submit_user(monkeypatch):
    (runner,) = _runners(
        monkeypatch,
        {"workdir": "/shared/gb"},
        slurm_user="alice",
        sky_base_dir="/shared/gb",
    )
    assert "gb_uv_cache=/shared/gb/.sky_uv/uv_cache_alice;" in _env_setup(runner)
    assert "gb_uv_python=/shared/gb/.sky_uv/uv_python_alice;" in _env_setup(runner)


def test_an_explicit_uv_cache_dir_wins_over_the_default(monkeypatch):
    (runner,) = _runners(
        monkeypatch,
        {"workdir": "/shared/gb", "uv_cache_dir": "/proj/uv"},
        sky_base_dir="/shared/gb",
    )
    assert _env_setup(runner) == sky_patches.uv_env_setup(
        "/proj/uv", "granitebuild", _SKYPILOT_DEFAULT
    )


def test_false_keeps_the_node_local_cache_with_a_workdir(monkeypatch):
    (runner,) = _runners(
        monkeypatch,
        {"workdir": "/shared/gb", "uv_cache_dir": False},
        sky_base_dir="/shared/gb",
    )
    assert _env_setup(runner) == _SKYPILOT_DEFAULT


def test_an_invalid_default_is_skipped(monkeypatch, caplog):
    # The launch goes on with SkyPilot's node-local cache.
    caplog.set_level(logging.DEBUG, logger=sky_patches.__name__)
    (runner,) = _runners(monkeypatch, {"workdir": "/a/.."}, sky_base_dir="/a/..")
    assert _env_setup(runner) == _SKYPILOT_DEFAULT
    assert "keeping the node-local uv cache" in caplog.text


@pytest.mark.parametrize(
    ("uv_cache_dir", "workdir", "expected"),
    [
        (None, None, None),
        (None, "/shared/gb", "/shared/gb/.sky_uv"),
        (None, "/shared/gb/", "/shared/gb/.sky_uv"),
        (None, "/", "/.sky_uv"),
        (None, "/a/../b", None),
        ("/proj/uv", "/shared/gb", "/proj/uv"),
        ("/proj/uv", None, "/proj/uv"),
        (False, "/shared/gb", None),
        (False, None, None),
    ],
)
def test_uv_cache_dir_for(uv_cache_dir, workdir, expected):
    assert sky_patches.uv_cache_dir_for(uv_cache_dir, workdir) == expected


def test_the_runner_reads_the_export_from_the_instance():
    # The override is an instance attribute, so it only works while SkyPilot
    # reads `self._ENV_SETUP` and never the class attribute by name.
    import inspect  # pylint: disable=import-outside-toplevel

    src = inspect.getsource(command_runner.SlurmCommandRunner)
    assert "self._ENV_SETUP" in src
    assert "SlurmCommandRunner._ENV_SETUP" not in src


# --- The shell, run locally -------------------------------------------------
#
# The checks call GNU `stat -c`. Where `stat` has no `-c` (macOS), a stand-in
# with the same two formats goes first on PATH.

_STAT_SHIM = """\
import os, sys
fmt, path = sys.argv[2], sys.argv[3]
st = os.lstat(path)
print(st.st_uid if fmt == "%u" else format(st.st_mode & 0o7777, "o"))
"""


def _has_gnu_stat() -> bool:
    """Whether the local ``stat`` takes GNU's ``-c FORMAT``.

    Returns:
        True when ``stat -c %u /`` succeeds.
    """
    try:
        return (
            subprocess.run(
                ["stat", "-c", "%u", "/"], capture_output=True, check=False
            ).returncode
            == 0
        )
    except FileNotFoundError:
        return False


@pytest.fixture(name="shell_path")
def _shell_path(tmp_path: Path) -> Path:
    """A folder first on PATH for :func:`_run`, holding stand-in commands.

    Args:
        tmp_path: pytest's per-test folder.

    Returns:
        The folder. It holds a ``stat`` stand-in when the local one is not GNU's.
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    if not _has_gnu_stat():
        shim = bin_dir / "stat"
        shim.write_text(f"#!{sys.executable}\n{_STAT_SHIM}", encoding="utf-8")
        shim.chmod(0o755)
    return bin_dir


def _run(setup: str, bin_dir: Path, env: Optional[Dict[str, str]] = None):
    """Run ``setup`` in bash, then print the two uv variables.

    Args:
        setup: The shell from ``uv_env_setup``.
        bin_dir: Put first on PATH (see the ``shell_path`` fixture).
        env: Extra environment variables for the shell.

    Returns:
        ``(stdout, stderr)``; stdout is ``"$UV_CACHE_DIR|$UV_PYTHON_INSTALL_DIR"``.
    """
    proc = subprocess.run(
        ["bash", "-c", f'{setup} && echo "$UV_CACHE_DIR|$UV_PYTHON_INSTALL_DIR"'],
        capture_output=True,
        text=True,
        check=True,
        env={
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            **(env or {}),
        },
    )
    return proc.stdout.strip(), proc.stderr


_FALLBACK = "export UV_CACHE_DIR=/tmp/uv_cache_fallback"


@pytest.mark.parametrize("name", ["sky_uv", "a b", "$HOME", "it's"])
def test_the_shell_creates_the_folders_and_exports_them(tmp_path, shell_path, name):
    # The folder names are fixed before the command leaves the API server: no
    # `$(id -u)`, which is 0 for every account inside a remapped container.
    base = tmp_path / name
    base.mkdir(mode=0o755)
    setup = sky_patches.uv_env_setup(str(base), "granitebuild", _FALLBACK)
    out, err = _run(setup, shell_path)
    cache, python = base / "uv_cache_granitebuild", base / "uv_python_granitebuild"
    assert out == f"{cache}|{python}"
    assert not err
    assert cache.stat().st_mode & 0o777 == 0o700
    assert python.stat().st_mode & 0o777 == 0o700


def test_the_shell_creates_the_parent_too(tmp_path, shell_path):
    base = tmp_path / "new" / ".sky_uv"
    setup = sky_patches.uv_env_setup(str(base), "granitebuild", _FALLBACK)
    out, _ = _run(setup, shell_path)
    assert out == f"{base}/uv_cache_granitebuild|{base}/uv_python_granitebuild"


@pytest.mark.parametrize("umask", ["002", "022", "077"])
def test_the_shell_creates_a_missing_parent_sticky(tmp_path, shell_path, umask):
    # On a workdir several accounts share, every account must be able to add
    # its own folders, and none may rename another's, whatever the umask of
    # the account that creates `.sky_uv` first.
    base = tmp_path / ".sky_uv"
    setup = sky_patches.uv_env_setup(str(base), "granitebuild", _FALLBACK)
    out, err = _run(f"umask {umask}; {setup}", shell_path)
    assert out == f"{base}/uv_cache_granitebuild|{base}/uv_python_granitebuild"
    assert not err
    assert base.stat().st_mode & 0o7777 == 0o1777


def test_the_shell_keeps_the_mode_of_an_existing_parent(tmp_path, shell_path):
    base = tmp_path / "uv"
    base.mkdir()
    base.chmod(0o750)
    setup = sky_patches.uv_env_setup(str(base), "granitebuild", _FALLBACK)
    _run(setup, shell_path)
    assert base.stat().st_mode & 0o7777 == 0o750


def test_the_shell_keeps_an_existing_python_install_dir(tmp_path, shell_path):
    # An image's `ENV UV_PYTHON_INSTALL_DIR=/python` keeps its Pythons; the
    # wheel cache still moves, as SkyPilot's own export moves it.
    base = tmp_path / "uv"
    setup = sky_patches.uv_env_setup(str(base), "granitebuild", _FALLBACK)
    out, _ = _run(setup, shell_path, env={"UV_PYTHON_INSTALL_DIR": "/python"})
    assert out == f"{base}/uv_cache_granitebuild|/python"


def _assert_falls_back(base: Path, bin_dir: Path) -> None:
    """``uv_env_setup`` for ``base`` warns and runs the fallback export.

    Args:
        base: The ``uv_cache_dir``, prepared by the test.
        bin_dir: The ``shell_path`` fixture.
    """
    setup = sky_patches.uv_env_setup(str(base), "granitebuild", _FALLBACK)
    out, err = _run(setup, bin_dir)
    assert out == "/tmp/uv_cache_fallback|"
    assert "using the node-local uv cache" in err


@pytest.mark.parametrize("folder", ["uv_cache_granitebuild", "uv_python_granitebuild"])
def test_the_shell_falls_back_when_others_can_write_a_folder(
    tmp_path, shell_path, folder
):
    base = tmp_path / "uv"
    base.mkdir()
    (base / folder).mkdir()
    (base / folder).chmod(0o775)
    _assert_falls_back(base, shell_path)


def test_the_shell_falls_back_on_a_symlinked_folder(tmp_path, shell_path):
    # Another account could point the name at a folder it controls.
    base = tmp_path / "uv"
    base.mkdir()
    (tmp_path / "elsewhere").mkdir(mode=0o700)
    (base / "uv_python_granitebuild").symlink_to(tmp_path / "elsewhere")
    _assert_falls_back(base, shell_path)


def test_the_shell_falls_back_on_a_folder_another_account_owns(tmp_path, shell_path):
    # The folders exist and are closed, but the command runs as another uid,
    # as when another account pre-created them.
    base = tmp_path / "uv"
    setup = sky_patches.uv_env_setup(str(base), "granitebuild", _FALLBACK)
    _run(setup, shell_path)
    fake_id = shell_path / "id"
    fake_id.write_text("#!/bin/sh\necho 4242\n", encoding="utf-8")
    fake_id.chmod(0o755)
    _assert_falls_back(base, shell_path)


def test_the_shell_falls_back_when_others_can_rename_the_folders(tmp_path, shell_path):
    base = tmp_path / "uv"
    base.mkdir()
    base.chmod(0o777)
    _assert_falls_back(base, shell_path)


def test_a_group_writable_parent_without_the_sticky_bit_falls_back(
    tmp_path, shell_path
):
    # A `.sky_uv` created earlier with umask 002 is 775: the group can rename
    # the folders.
    base = tmp_path / "uv"
    base.mkdir()
    base.chmod(0o775)
    _assert_falls_back(base, shell_path)


def test_the_warning_is_printed_once_per_runtime_dir(tmp_path, shell_path):
    # SkyPilot exports SKY_RUNTIME_DIR, a folder per cluster on each node,
    # before the runner's env setup; the marker goes in its `.sky` folder.
    base = tmp_path / "uv"
    base.mkdir()
    base.chmod(0o777)
    runtime = tmp_path / "runtime"
    (runtime / ".sky").mkdir(parents=True)
    setup = sky_patches.uv_env_setup(str(base), "granitebuild", _FALLBACK)
    env = {"SKY_RUNTIME_DIR": str(runtime)}
    first = _run(setup, shell_path, env=env)
    second = _run(setup, shell_path, env=env)
    assert "using the node-local uv cache" in first[1]
    assert second == ("/tmp/uv_cache_fallback|", "")


def test_the_warning_repeats_without_a_runtime_dir(tmp_path, shell_path):
    base = tmp_path / "uv"
    base.mkdir()
    base.chmod(0o777)
    _assert_falls_back(base, shell_path)
    _assert_falls_back(base, shell_path)


def test_a_sticky_shared_parent_is_accepted(tmp_path, shell_path):
    # As /tmp: everyone can create a folder, only its owner can rename it.
    base = tmp_path / "uv"
    base.mkdir()
    base.chmod(0o1777)
    setup = sky_patches.uv_env_setup(str(base), "granitebuild", _FALLBACK)
    out, err = _run(setup, shell_path)
    assert out == f"{base}/uv_cache_granitebuild|{base}/uv_python_granitebuild"
    assert not err


def test_the_shell_falls_back_when_it_cannot_create_the_folders(tmp_path, shell_path):
    if os.geteuid() == 0:
        pytest.skip("root can create folders in a read-only parent")
    base = tmp_path / "uv"
    base.mkdir()
    base.chmod(0o555)
    try:
        _assert_falls_back(base, shell_path)
    finally:
        base.chmod(0o755)


# --- The setting's validation ------------------------------------------------

_BAD_PATHS = ["~/.sky_uv", "relative/uv", "/", "//", "/a/../b", "/a/..", "/.."]


def _validate(value: Any) -> None:
    """Validate a config that sets ``uv_cache_dir`` to ``value``.

    Args:
        value: The ``uv_cache_dir`` to check.

    Raises:
        ValueError: If SkyPilot's config schema rejects it.
    """
    common_utils.validate_schema(
        {"slurm": {"cluster_configs": {_CLUSTER: {"uv_cache_dir": value}}}},
        schemas.get_config_schema(),
    )


@pytest.mark.parametrize("path", ["/proj/llmb/.sky_uv", "/a/b..c/", "/a/.uv"])
def test_the_schema_accepts_an_absolute_path(path):
    _validate(path)


def test_the_schema_accepts_false():
    _validate(False)


@pytest.mark.parametrize("value", [True, "", 0])
def test_the_schema_rejects_other_non_paths(value):
    with pytest.raises(ValueError, match="uv_cache_dir"):
        _validate(value)


@pytest.mark.parametrize("path", _BAD_PATHS)
def test_the_schema_rejects_root_relative_and_dotdot_paths(path):
    # A relative or `~` path would resolve against the per-cluster $HOME,
    # which teardown deletes; `/` and `..` are explained at the pattern.
    with pytest.raises(ValueError, match="uv_cache_dir"):
        _validate(path)


@pytest.mark.parametrize("path", _BAD_PATHS)
def test_uv_env_setup_rejects_what_the_schema_rejects(path):
    with pytest.raises(ValueError, match="no '..' segment"):
        sky_patches.uv_env_setup(path, "granitebuild", _FALLBACK)
