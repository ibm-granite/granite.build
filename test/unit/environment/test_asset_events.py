#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Pulls wait on per-URI asset events; ``mark_asset_available`` pre-sets one.

A pull waits for its URI's event in ``Environment._thread_local.asset_events``,
which a push in the same run creates and sets. An asset no push in this run will
produce (a literal input, or a reused target's output on ``gb build restart``)
is marked available instead. These tests use a bare Bash environment and the
default ``mem://`` store, so no store config or cluster is needed.
"""

import asyncio

import pytest

from gbcommon.uri.uri import URI
from gbserver.environment.bash import Bash
from gbserver.environment.environment import Environment
from gbserver.types.buildevent import EntityRunMetadata

# Bash refuses to run outside STANDALONE; these tests construct it directly.
pytestmark = pytest.mark.usefixtures("allow_bash_environment")

_URI = "mem://asset-events-test"


@pytest.fixture
def bash_env():
    """A Bash environment with an empty asset-event map, holding ``_URI``.

    Yields:
        Bash: the environment; the value at ``_URI`` is already in its memstore.
    """
    Environment._thread_local.asset_events = {}
    env = Bash(event_q=asyncio.Queue())
    env.shared_mem_store[_URI] = "value"
    yield env
    Environment._thread_local.asset_events = {}
    env.shared_mem_store.pop(_URI, None)


async def _pull(env: Bash):
    """Pull ``_URI``, failing rather than hanging if the pull waits.

    Args:
        env: the environment to pull through.

    Returns:
        tuple: the pull's ``(binding_config, step_config)``.
    """
    return await asyncio.wait_for(
        env.pullasset(task_group=None, uri=URI.get_uri(_URI)), timeout=5
    )


@pytest.mark.asyncio
async def test_pull_of_unmarked_uri_raises_clear_error(bash_env):
    """A URI nothing pushed or marked fails at once, naming the cause."""
    with pytest.raises(RuntimeError, match="no target in this run produced it"):
        await _pull(bash_env)


@pytest.mark.asyncio
async def test_pull_of_marked_uri_does_not_wait(bash_env):
    """A URI marked available is pulled without any push setting its event."""
    Environment.mark_asset_available(URI.get_uristr(URI.get_uri(_URI)))
    binding_config, step = await _pull(bash_env)
    assert binding_config["binding"]["state"] == "value"
    assert step is None


@pytest.mark.asyncio
async def test_mark_sets_existing_event_and_releases_waiter(bash_env):
    """Marking a URI whose unset event a pull awaits releases that pull."""
    uristr = URI.get_uristr(URI.get_uri(_URI))
    pending = asyncio.Event()
    Environment._thread_local.asset_events[uristr] = pending
    pull = asyncio.ensure_future(_pull(bash_env))
    await asyncio.sleep(0)
    assert not pull.done()

    Environment.mark_asset_available(uristr)

    assert Environment._thread_local.asset_events[uristr] is pending
    binding_config, _ = await pull
    assert binding_config["binding"]["state"] == "value"


@pytest.mark.asyncio
async def test_failed_push_releases_waiters_and_pull_raises(bash_env):
    """A push handler that raises sets the event; a pull then fails fast."""

    async def failing_push(self, **kwargs):
        raise RuntimeError("push exploded")

    bash_env.pushasset_types = {"memstore": failing_push}
    push = bash_env.pushasset(
        task_group=None,
        binding="value",
        uristr=_URI,
        binding_id="out",
        run_metadata=EntityRunMetadata(targetsteprun_id="tsr1"),
    )
    uristr = URI.get_uristr(URI.get_uri(_URI))
    event = Environment._thread_local.asset_events[uristr]
    with pytest.raises(RuntimeError, match="push exploded"):
        await asyncio.wait_for(push, timeout=5)
    assert event.is_set()
    with pytest.raises(RuntimeError, match="push.*failed"):
        await _pull(bash_env)


@pytest.mark.asyncio
async def test_unsupported_push_store_releases_waiters(bash_env):
    """Handler lookup failure also sets the event instead of hanging waiters."""
    bash_env.pushasset_types = {}
    push = bash_env.pushasset(
        task_group=None,
        binding="value",
        uristr=_URI,
        binding_id="out",
        run_metadata=EntityRunMetadata(targetsteprun_id="tsr1"),
    )
    uristr = URI.get_uristr(URI.get_uri(_URI))
    event = Environment._thread_local.asset_events[uristr]
    with pytest.raises(ValueError, match="does not support push"):
        await asyncio.wait_for(push, timeout=5)
    assert event.is_set()


@pytest.mark.asyncio
async def test_successful_retry_after_failed_push_clears_error(bash_env):
    """A later successful push of the same URI makes it pullable again."""

    async def failing_push(self, **kwargs):
        raise RuntimeError("push exploded")

    bash_env.pushasset_types = {"memstore": failing_push}
    with pytest.raises(RuntimeError, match="push exploded"):
        await bash_env.pushasset(
            task_group=None,
            binding="value",
            uristr=_URI,
            binding_id="out",
            run_metadata=EntityRunMetadata(targetsteprun_id="tsr1"),
        )
    bash_env.pushasset_types = bash_env._get_fns_with_prefix(prefix="pushasset_")
    await bash_env.pushasset(
        task_group=None,
        binding={"state": "value"},
        uristr=_URI,
        binding_id="out",
        run_metadata=EntityRunMetadata(targetsteprun_id="tsr2"),
    )
    binding_config, _ = await _pull(bash_env)
    assert binding_config["binding"]["state"] == "value"
