# SPDX-License-Identifier: Apache-2.0

"""When a failing job-status poll means the cluster is gone, and when it does not.

The rule used to be three failed polls, or ONE poll saying "does not exist". At a
30 s poll interval that is a ~90 s SSH blip, and on a SLURM site it tore down healthy
training runs: gbserver ran ``sky.down`` against a job that was still training.
Now, on SLURM, the failures have to last a grace period.
"""

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from gbserver.environment import skypilot as skypilot_mod
from gbserver.environment.skypilot import Skypilot
from gbserver.types.environmentconfig import EnvironmentConfig
from gbserver.types.errors import WorkloadFailedException


@pytest.fixture
def slurm_env():
    config = EnvironmentConfig(
        name="test-slurm", type="Skypilot", config={"default_cloud": "slurm"}
    )
    env = Skypilot(event_q=asyncio.Queue(), environment_config=config)
    env._cluster_names["l1"] = "gb-train-l1"
    env._job_ids["l1"] = 1
    env._ssh_hpc_launches.add("l1")
    return env


@pytest.fixture
def cloud_env():
    """A launch on a non-HPC cloud (AWS, Kubernetes): no SSH login node."""
    config = EnvironmentConfig(
        name="test-aws", type="Skypilot", config={"default_cloud": "aws"}
    )
    env = Skypilot(event_q=asyncio.Queue(), environment_config=config)
    env._cluster_names["l1"] = "gb-train-l1"
    env._job_ids["l1"] = 1
    return env


class _Clock:
    """A monotonic clock each poll advances by ``step`` seconds."""

    def __init__(self, step):
        self.now = 1000.0
        self.step = step

    def __call__(self):
        return self.now

    def tick(self):
        self.now += self.step


def _sky(outcomes, clock):
    """A fake ``sky`` whose job_status replays ``outcomes``: an Exception raises,
    anything else is returned as the job's status."""
    sky = MagicMock()
    succeeded = MagicMock()
    succeeded.is_terminal.return_value = True
    succeeded.__str__ = lambda self: "JobStatus.SUCCEEDED"
    failed = MagicMock()
    failed.is_terminal.return_value = True
    failed.__str__ = lambda self: "JobStatus.FAILED"
    sky.JobStatus.SUCCEEDED = succeeded
    sky.JobStatus.FAILED = failed
    queue = list(outcomes)

    def job_status(*_a, **_k):
        clock.tick()
        outcome = queue.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    sky.job_status.side_effect = job_status
    sky.get.side_effect = lambda status: {1: status}
    return sky, succeeded


async def _poll(env, sky, clock, **monitor):
    # Only the poll-failure tracker's clock is faked: asyncio's loop.time()
    # still reads the real time.monotonic, so timeouts in the loop behave.
    with (
        patch.object(skypilot_mod, "sky", sky),
        patch.object(skypilot_mod, "HAS_SKYPILOT", True),
        patch.object(skypilot_mod, "_poll_failure_clock", clock),
        patch.object(env, "_download_and_parse_logs", MagicMock()),
    ):
        await env._poll_skypilot_job(launch_id="l1", poll_interval=0, **monitor)


SSH = RuntimeError("Command ... failed with return code 255.")
MISSING = RuntimeError("Cluster 'gb-train-l1' does not exist.")


class TestGracePeriod:
    @pytest.mark.asyncio
    async def test_failures_inside_the_grace_do_not_fail_the_step(self, slurm_env):
        """Twenty failures 30 s apart are ten minutes: inside the 15-minute
        default, so the run the old rule killed at failure three survives."""
        clock = _Clock(step=30)
        sky, ok = _sky([SSH] * 20 + [None], clock)
        sky.get.side_effect = lambda status: {1: ok}
        await _poll(slurm_env, sky, clock)
        assert sky.job_status.call_count == 21

    @pytest.mark.asyncio
    async def test_cluster_is_gone_after_the_grace(self, slurm_env):
        """FAILED once the grace is over."""
        clock = _Clock(step=60)
        sky, _ = _sky([SSH] * 100, clock)
        with pytest.raises(WorkloadFailedException):
            await _poll(slurm_env, sky, clock, poll_failure_grace_seconds=300)
        # 300 s of failures at 60 s per poll: the step fails on about the sixth,
        # not the third.
        assert 5 <= sky.job_status.call_count <= 7

    @pytest.mark.asyncio
    async def test_at_least_three_failures_even_with_zero_grace(self, slurm_env):
        clock = _Clock(step=1)
        sky, _ = _sky([SSH] * 10, clock)
        with pytest.raises(WorkloadFailedException):
            await _poll(slurm_env, sky, clock, poll_failure_grace_seconds=0)
        assert sky.job_status.call_count == 3

    @pytest.mark.asyncio
    async def test_slurm_does_not_exist_is_not_final(self, slurm_env):
        """The old rule failed the step on the first poll."""
        clock = _Clock(step=30)
        sky, ok = _sky([MISSING, MISSING, None], clock)
        sky.get.side_effect = lambda status: {1: ok}
        await _poll(slurm_env, sky, clock)
        assert sky.job_status.call_count == 3

    @pytest.mark.asyncio
    async def test_slurm_is_gone_after_the_default_grace(self, slurm_env):
        clock = _Clock(step=60)
        sky, _ = _sky([MISSING] * 100, clock)
        with pytest.raises(WorkloadFailedException):
            await _poll(slurm_env, sky, clock)
        # The 900 s default grace at 60 s per poll.
        assert 15 <= sky.job_status.call_count <= 17

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad", ["nan", "inf", float("nan"), "-5", "soon", True])
    async def test_a_bad_grace_falls_back_to_the_default(self, slurm_env, bad):
        """``nan`` would make every ``>=`` test False: a monitor that never
        gives up, with nothing else on SLURM to end it."""
        clock = _Clock(step=60)
        sky, _ = _sky([SSH] * 100, clock)
        with pytest.raises(WorkloadFailedException):
            await _poll(slurm_env, sky, clock, poll_failure_grace_seconds=bad)
        assert 15 <= sky.job_status.call_count <= 17


@pytest.mark.asyncio
async def test_poll_failure_max_seconds_is_ignored(slurm_env, caplog):
    """A monitor config that sets ``poll_failure_max_seconds`` gets the plain
    SLURM grace: the setting is ignored."""
    clock = _Clock(step=60)
    sky, _ = _sky([SSH] * 100, clock)
    with pytest.raises(WorkloadFailedException):
        await _poll(slurm_env, sky, clock, poll_failure_max_seconds=0)
    assert 15 <= sky.job_status.call_count <= 17
    assert "poll_failure_max_seconds is ignored" in caplog.text


class TestOtherClouds:
    """Off SLURM a lost cluster is usually a real preemption: the
    RetryHandler should see FAILED at once, not after the 15-minute grace."""

    @pytest.mark.asyncio
    async def test_does_not_exist_is_still_final(self, cloud_env):
        clock = _Clock(step=30)
        sky, _ = _sky([MISSING] * 10, clock)
        with pytest.raises(WorkloadFailedException):
            await _poll(cloud_env, sky, clock)
        assert sky.job_status.call_count == 1

    @pytest.mark.asyncio
    async def test_no_grace_by_default(self, cloud_env):
        """Three failures 30 s apart are 90 s: final, as before this change."""
        clock = _Clock(step=30)
        sky, _ = _sky([SSH] * 10, clock)
        with pytest.raises(WorkloadFailedException):
            await _poll(cloud_env, sky, clock)
        assert sky.job_status.call_count == 3

    @pytest.mark.asyncio
    async def test_an_explicit_grace_still_applies(self, cloud_env):
        clock = _Clock(step=60)
        sky, _ = _sky([SSH] * 100, clock)
        with pytest.raises(WorkloadFailedException):
            await _poll(cloud_env, sky, clock, poll_failure_grace_seconds=300)
        assert 5 <= sky.job_status.call_count <= 7


@pytest.mark.asyncio
async def test_recovery_resets_the_clock(slurm_env):
    """Two ten-minute outages separated by one good poll never add up to the
    15-minute grace."""
    clock = _Clock(step=60)
    running = MagicMock()
    running.is_terminal.return_value = False
    running.__str__ = lambda self: "JobStatus.RUNNING"
    sky, ok = _sky([SSH] * 10 + [running] + [SSH] * 10 + [None], clock)
    sky.get.side_effect = lambda status: {1: status if status is running else ok}
    await _poll(slurm_env, sky, clock)
    assert sky.job_status.call_count == 22


@pytest.mark.asyncio
async def test_cleanup_forgets_the_hpc_registration(slurm_env):
    """A relaunch re-registers from its own infra; a stale entry would give a
    k8s relaunch the SLURM grace."""
    with (
        patch.object(skypilot_mod, "HAS_SKYPILOT", True),
        patch.object(skypilot_mod, "sky", MagicMock()),
        patch.object(slurm_env, "_teardown", MagicMock(side_effect=_async_none)),
    ):
        await slurm_env.cleanup_skypilot(launch_id="l1")
    assert "l1" not in slurm_env._ssh_hpc_launches


async def _async_none(*_a, **_k):
    return None
