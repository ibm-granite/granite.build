# SPDX-License-Identifier: Apache-2.0

"""How the SkyPilot environment treats each cloud it supports.

``_SSH_HPC_CLOUDS`` separates the clouds reached over SSH (SLURM) from the cloud
catalogs (AWS, Kubernetes). Each branch that reads it decides behaviour for both
groups: the ``cpus`` and ``memory`` request forms, the teardown cleanup VM, the
infra and zone fallback, autostop, and the poll-failure grace. These tests pin
that behaviour for ``aws``, ``kubernetes`` (and its ``k8s`` alias) and ``slurm``.
"""

import asyncio
from unittest.mock import MagicMock, patch

import pytest
from libgbtest.environments.skypilot_mocks import _make_env, _mock_sky

from gbserver.environment.skypilot import (
    _CLOUDS_NEEDING_MANUAL_TEARDOWN,
    _SSH_HPC_CLOUDS,
    Skypilot,
    _cpus_floor,
    _resolve_infra_and_zone,
)
from gbserver.types.buildevent import EntityRunMetadata

CATALOG_CLOUDS = ["aws", "kubernetes", "k8s"]

_COMPUTE = {"num_cpus_per_node": 3, "total_memory_per_node": "2Gi"}


@pytest.mark.parametrize("cloud", CATALOG_CLOUDS)
def test_catalog_clouds_are_not_ssh_hpc(cloud):
    assert cloud not in _SSH_HPC_CLOUDS
    assert cloud not in _CLOUDS_NEEDING_MANUAL_TEARDOWN


def test_slurm_is_ssh_hpc():
    assert "slurm" in _SSH_HPC_CLOUDS
    assert "slurm" in _CLOUDS_NEEDING_MANUAL_TEARDOWN


class TestCpusFloor:
    @pytest.mark.parametrize("cloud", CATALOG_CLOUDS)
    def test_catalog_clouds_get_a_minimum(self, cloud):
        assert _cpus_floor(cloud, 3) == "3+"

    def test_slurm_gets_a_bare_int(self):
        assert _cpus_floor("slurm", 3) == 3


class TestResourcesFromComputeConfig:
    @pytest.mark.parametrize("cloud", CATALOG_CLOUDS)
    @pytest.mark.parametrize("memory_tracked", [True, False])
    def test_catalog_clouds_get_cpus_and_memory_minimums(self, cloud, memory_tracked):
        env = Skypilot(event_q=asyncio.Queue())
        assert env._resources_from_compute_config(
            _COMPUTE, cloud=cloud, memory_tracked=memory_tracked
        ) == {"cpus": "3+", "memory": "2+"}

    def test_slurm_tracking_memory_gets_the_memory_floor(self):
        env = Skypilot(event_q=asyncio.Queue())
        assert env._resources_from_compute_config(
            _COMPUTE, cloud="slurm", memory_tracked=True
        ) == {"cpus": 3, "memory": "2+"}

    def test_slurm_not_tracking_memory_gets_no_memory_floor(self):
        env = Skypilot(event_q=asyncio.Queue())
        assert env._resources_from_compute_config(
            _COMPUTE, cloud="slurm", memory_tracked=False
        ) == {"cpus": 3}


async def _teardown_cleanup_vm(cloud):
    """Run teardown_skypilot for one setup and return the mocked ``sky``."""
    env = _make_env({"default_cloud": cloud, "shared_workdir": "/shared"})
    setup_id = "3168aa02-1234-5678-9abc-def012345678"
    await env.setup_skypilot(
        setup_id,
        runmetadata=EntityRunMetadata(
            build_id="9f3ac1d2-aaaa-bbbb-cccc-ddddeeeeffff",
            target_name="train",
            targetrun_id="run-1",
        ),
    )
    mock_sky = MagicMock()
    mock_sky.Resources = MagicMock(return_value=MagicMock())
    mock_sky.Task = MagicMock(return_value=MagicMock())
    mock_sky.launch = MagicMock(return_value="req-td")
    mock_sky.stream_and_get = MagicMock(return_value=None)
    with (
        patch("gbserver.environment.skypilot.sky", mock_sky),
        patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
    ):
        await env.teardown_skypilot(setup_id)
    return mock_sky


class TestTeardownCleanupVm:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("cloud", CATALOG_CLOUDS)
    async def test_catalog_clouds_get_cpu_and_memory_minimums(self, cloud):
        mock_sky = await _teardown_cleanup_vm(cloud)
        res_kwargs = mock_sky.Resources.call_args.kwargs
        assert res_kwargs["infra"] == cloud
        assert res_kwargs["cpus"] == "1+"
        assert res_kwargs["memory"] == "2+"
        # The td- cluster is left to autostop/autodown.
        mock_sky.down.assert_not_called()

    @pytest.mark.asyncio
    async def test_slurm_gets_a_bare_cpu_and_an_explicit_down(self):
        mock_sky = await _teardown_cleanup_vm("slurm")
        res_kwargs = mock_sky.Resources.call_args.kwargs
        assert res_kwargs["infra"] == "slurm"
        assert res_kwargs["cpus"] == 1
        assert "memory" not in res_kwargs
        td_name = mock_sky.launch.call_args.kwargs["cluster_name"]
        mock_sky.down.assert_called_once_with(td_name, purge=True)


class TestResolveInfraAndZone:
    _ENV = {"cluster": "env-cluster", "zone": "env-zone"}

    def test_slurm_falls_back_to_the_env_cluster_and_zone(self):
        assert _resolve_infra_and_zone("slurm", {}, {}, self._ENV) == (
            "slurm/env-cluster/env-zone",
            None,
        )

    def test_slurm_zone_without_a_cluster_is_an_error(self):
        with pytest.raises(ValueError, match="requires a cluster"):
            _resolve_infra_and_zone("slurm", {"zone": "gpu"}, {}, {})

    @pytest.mark.parametrize("cloud", CATALOG_CLOUDS)
    def test_catalog_clouds_ignore_the_env_cluster_and_zone(self, cloud):
        assert _resolve_infra_and_zone(cloud, {}, {}, self._ENV) == (cloud, None)

    @pytest.mark.parametrize("cloud", CATALOG_CLOUDS)
    def test_catalog_clouds_fold_a_zone_into_the_infra(self, cloud):
        assert _resolve_infra_and_zone(cloud, {"zone": "us-east-1a"}, {}, {}) == (
            f"{cloud}/us-east-1a",
            None,
        )


async def _launch(cloud):
    """Run one mocked launch; return the env and the ``sky.launch`` kwargs."""
    env = _make_env({"default_cloud": cloud, "idle_minutes_to_autostop": 5})
    mock_sky = _mock_sky()
    with (
        patch("gbserver.environment.skypilot.sky", mock_sky),
        patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
    ):
        env._get_launch_ready_event("cg-1")
        await env.launch_skypilot(
            launch_id="cg-1",
            launcher_config={"run": "hostname"},
            config={"poll_interval_seconds": 5},
        )
    mock_sky.launch.assert_called_once()
    return env, mock_sky.launch.call_args.kwargs


class TestLaunch:
    @pytest.mark.asyncio
    async def test_aws_keeps_autostop_and_no_poll_grace(self):
        env, kwargs = await _launch("aws")
        assert kwargs["idle_minutes_to_autostop"] == 5
        assert kwargs["down"] is False
        assert "cg-1" not in env._ssh_hpc_launches

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cloud", ["kubernetes", "k8s"])
    async def test_kubernetes_autodowns_with_no_poll_grace(self, cloud):
        env, kwargs = await _launch(cloud)
        assert kwargs["idle_minutes_to_autostop"] == 5
        assert kwargs["down"] is True
        assert "cg-1" not in env._ssh_hpc_launches

    @pytest.mark.asyncio
    async def test_slurm_has_no_idle_action_and_gets_the_poll_grace(self):
        env, kwargs = await _launch("slurm")
        assert kwargs["idle_minutes_to_autostop"] is None
        assert kwargs["down"] is False
        assert "cg-1" in env._ssh_hpc_launches
