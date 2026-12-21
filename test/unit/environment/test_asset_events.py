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
