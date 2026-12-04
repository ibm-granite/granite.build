#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""sky_patches: `slurm.cluster_configs.<cluster>.uv_cache_dir` shares uv's cache.

The patched slurm instance.get_command_runners (applied by test/conftest.py) runs
on a real ClusterInfo. The login-node lookups it makes over SSH (SlurmClient, the
runtime and base dirs) are replaced, so the tests run offline.
"""

import subprocess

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
    """The export a Slurm runner (or the runner class) puts before each command.

    SkyPilot keeps it in the private ``_ENV_SETUP``; read it in one place.
    """
    return getattr(runner, "_ENV_SETUP")


_SKYPILOT_DEFAULT = _env_setup(command_runner.SlurmCommandRunner)


def _runners(monkeypatch, cluster_config, slurm_user=None):
    """The runners get_command_runners builds with ``cluster_config`` set.

    The login user is ``granitebuild``; ``slurm_user`` is SkyPilot's submit
    user (``submit_as_user``), when there is one.
    """

    def region_config(*, cloud, region, keys, default_value=None, **_kwargs):
        assert (cloud, region) == ("slurm", _CLUSTER)
        return cluster_config.get(keys[0], default_value)

    monkeypatch.setattr(skypilot_config, "get_effective_region_config", region_config)
    monkeypatch.setattr(slurm_instance.slurm, "SlurmClient", lambda *a, **k: None)
    monkeypatch.setattr(
        slurm_instance, "_resolve_skypilot_runtime_dir", lambda *a: "/tmp/c"
    )
    monkeypatch.setattr(slurm_instance, "_resolve_sky_base_dir", lambda *a: "/shared")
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
    assert _env_setup(runner) == (
        "export UV_CACHE_DIR=/shared/.sky_uv/uv_cache_granitebuild "
        "UV_PYTHON_INSTALL_DIR=/shared/.sky_uv/uv_python_granitebuild"
    )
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


def test_the_runner_reads_the_export_from_the_instance():
    # The override is an instance attribute, so it only works while SkyPilot
    # reads `self._ENV_SETUP` and never the class attribute by name.
    import inspect  # pylint: disable=import-outside-toplevel

    src = inspect.getsource(command_runner.SlurmCommandRunner)
    assert "self._ENV_SETUP" in src
    assert "SlurmCommandRunner._ENV_SETUP" not in src


@pytest.mark.parametrize("path", ["/shared/.sky_uv", "/proj/a b/$HOME/uv"])
def test_the_shell_keeps_the_path_whole_and_literal(path):
    # The folder names are fixed before the command leaves the API server: no
    # `$(id -u)`, which is 0 for every account inside a remapped container.
    export = sky_patches.uv_env_setup(path, "granitebuild")
    out = subprocess.run(
        ["bash", "-c", f'{export} && echo "$UV_CACHE_DIR|$UV_PYTHON_INSTALL_DIR"'],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert out == f"{path}/uv_cache_granitebuild|{path}/uv_python_granitebuild"


def test_the_schema_accepts_an_absolute_path_only():
    schema = schemas.get_config_schema()

    def validate(value):
        common_utils.validate_schema(
            {"slurm": {"cluster_configs": {_CLUSTER: {"uv_cache_dir": value}}}},
            schema,
        )

    validate("/proj/data-eng/llmb-read-write/.sky_uv")
    # A relative or `~` path would resolve against the per-cluster $HOME,
    # which teardown deletes.
    with pytest.raises(ValueError):
        validate("~/.sky_uv")
