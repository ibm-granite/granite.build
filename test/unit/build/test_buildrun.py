#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""
Tests for build run.
The directory cannot be named 'build' because pytest ignores it.
See https://docs.pytest.org/en/stable/reference/reference.html#confval-norecursedirs
"""

import asyncio
import threading
from dataclasses import asdict

from gbserver.build.buildrun import (
    _mark_reused_outputs_pushed,
    get_key_from_dict,
    match_event_selectors_against_payload,
)
from gbserver.environment.environment import Environment
from gbserver.types.buildconfig import (
    BuildTargetOutputConfig,
    BuildTargetOutputEventSelectorsConfig,
)
from gbserver.types.buildevent import ArtifactEventPayload


class TestBuildRun:
    """
    Tests for build run.
    """

    def test_get_key_from_dict(self):
        test_cases = [
            {"key": "a.b.c", "value": None, "data": {}},
            {"key": "a.b.c", "value": "foo", "data": {"a": {"b": {"c": "foo"}}}},
            {"key": "a.b.c", "value": 42, "data": {"a": {"b": {"c": 42}}}},
            {"key": "a.b.d", "value": None, "data": {"a": {"b": {"c": 42}}}},
            {"key": "a.b.0.c", "value": 42, "data": {"a": {"b": [{"c": 42}]}}},
            {"key": "a.b.10.c", "value": None, "data": {"a": {"b": [{"c": 42}]}}},
        ]
        for test_case in test_cases:
            k = test_case["key"]
            d = test_case["data"]
            expected = test_case["value"]
            actual = get_key_from_dict(k=k, d=d)
            assert actual == expected, f"failed on test_case {test_case}"

    def test_match_event_selectors_against_payload(self):
        test_cases = [
            {
                "output": BuildTargetOutputConfig(
                    event_selectors=[
                        BuildTargetOutputEventSelectorsConfig(
                            field_name="binding.path",
                            field_value="/path/to/outputs/step_1",
                        )
                    ]
                ),
                "payload": ArtifactEventPayload(
                    binding={"path": "/path/to/outputs/step_1"},
                ),
                "matched": True,
            },
            {
                "output": BuildTargetOutputConfig(
                    event_selectors=[
                        BuildTargetOutputEventSelectorsConfig(
                            field_name="binding.path",
                            field_value_regex="step_.*",
                        )
                    ]
                ),
                "payload": ArtifactEventPayload(
                    binding={"path": "/path/to/outputs/step_1234"},
                ),
                "matched": True,
            },
            {
                "output": BuildTargetOutputConfig(
                    event_selectors=[
                        BuildTargetOutputEventSelectorsConfig(
                            field_name="binding.path",
                            field_value_regex="step_.*",
                        )
                    ]
                ),
                "payload": ArtifactEventPayload(
                    binding={"path": "/path/to/outputs/checkpoint_10"},
                ),
                "matched": False,
            },
            {
                "output": BuildTargetOutputConfig(
                    event_selectors=[
                        BuildTargetOutputEventSelectorsConfig(
                            field_name="binding.path",
                            field_value_regex="^/proj/data-eng/step_.*$",
                        )
                    ]
                ),
                "payload": ArtifactEventPayload(
                    binding={"path": "/path/to/outputs/step_1234"},
                ),
                "matched": False,
            },
            {
                "output": BuildTargetOutputConfig(
                    event_selectors=[
                        BuildTargetOutputEventSelectorsConfig(
                            field_name="binding.path",
                            field_value_regex="^/proj/data-eng/step_.*$",
                        )
                    ]
                ),
                "payload": ArtifactEventPayload(
                    binding={"path": "/proj/data-eng/step_1234"},
                ),
                "matched": True,
            },
            {
                "output": BuildTargetOutputConfig(
                    event_selectors=[
                        BuildTargetOutputEventSelectorsConfig(
                            field_name="binding.path",
                            field_value_regex="step_.*",
                        ),
                        BuildTargetOutputEventSelectorsConfig(
                            field_name="binding_id",
                            field_value="final_checkpoint",
                        ),
                    ]
                ),
                "payload": ArtifactEventPayload(
                    binding_id="final_checkpoint",
                    binding={"path": "/proj/data-eng/checkpoint-10"},
                ),
                "matched": True,
            },
            {
                "output": BuildTargetOutputConfig(
                    event_selectors=[
                        BuildTargetOutputEventSelectorsConfig(
                            field_name="binding.path",
                            field_value_regex="step_.*",
                        ),
                        BuildTargetOutputEventSelectorsConfig(
                            field_name="binding_id",
                            field_value="intermediate_checkpoint",
                        ),
                    ]
                ),
                "payload": ArtifactEventPayload(
                    binding_id="final_checkpoint",
                    binding={"path": "/proj/data-eng/checkpoint-10"},
                ),
                "matched": False,
            },
        ]
        for test_case in test_cases:
            o = test_case["output"]
            payload = test_case["payload"]
            expected = test_case["matched"]
            payload_dict = asdict(payload)
            actual = match_event_selectors_against_payload(o, payload_dict)
            assert actual == expected, f"failed on test_case {test_case}"


class TestMarkReusedOutputsPushed:
    """A reused target's outputs must be pullable in a fresh runner thread."""

    # pylint: disable=protected-access

    def test_fresh_thread_gets_set_events(self):
        """``gb build restart`` runs in a new thread with no asset events at all."""
        seen: dict = {}

        def fresh_runner_thread():
            seen["fresh"] = not hasattr(Environment._thread_local, "asset_events")
            _mark_reused_outputs_pushed(["env:///a", "hf://huggingface.co/o/r"])
            events = Environment._thread_local.asset_events
            seen.update({uri: event.is_set() for uri, event in events.items()})

        thread = threading.Thread(target=fresh_runner_thread)
        thread.start()
        thread.join()
        assert seen == {
            "fresh": True,
            "env:///a": True,
            "hf://huggingface.co/o/r": True,
        }

    def test_existing_event_is_set_not_replaced(self):
        """A waiter already holding the event must be released."""
        seen: dict = {}

        def fresh_runner_thread():
            pending = asyncio.Event()
            Environment._thread_local.asset_events = {"env:///a": pending}
            _mark_reused_outputs_pushed(["env:///a"])
            seen["same"] = Environment._thread_local.asset_events["env:///a"] is pending
            seen["set"] = pending.is_set()

        thread = threading.Thread(target=fresh_runner_thread)
        thread.start()
        thread.join()
        assert seen == {"same": True, "set": True}
