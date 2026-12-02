#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""
Unit tests for RetryHandler.
"""

import asyncio
import json
from typing import Optional, Self
from unittest.mock import AsyncMock

import pytest

from gbserver.resilience import (
    RetryHandler,
    RetryStrategy,
    UnhealthyInsufficientPodsRetryStrategy,
)
from gbserver.types.buildevent import (
    BuildEvent,
    BuildEventType,
    BuildEventWorkloadStatusPayload,
    EntityRunMetadata,
    EventPayload,
)
from gbserver.types.errors import WorkloadFailedException
from gbserver.types.status import Status


class MockEnvironment:
    """Mock environment for testing RetryHandler."""

    def __init__(self: Self) -> None:
        self.retry_called = False
        self.retry_launch_id: Optional[str] = None
        self.retry_nodes_to_avoid: Optional[list] = None
        self.retry_call_count = 0

    async def retry_workload(
        self: Self,
        launch_id: str,
        nodes_to_avoid: Optional[list] = None,
        **kwargs,
    ) -> None:
        """Mock retry_workload method."""
        self.retry_called = True
        self.retry_launch_id = launch_id
        self.retry_nodes_to_avoid = nodes_to_avoid
        self.retry_call_count += 1


class AlwaysRetryStrategy(RetryStrategy):
    """Test strategy that always recommends retry."""

    def should_retry(
        self: Self,
        event: BuildEvent,
    ) -> bool:
        return True

    def extract_nodes_to_avoid(self: Self, event: BuildEvent) -> set:
        return {"test-node"}


class NeverRetryStrategy(RetryStrategy):
    """Test strategy that never recommends retry."""

    def should_retry(
        self: Self,
        event: BuildEvent,
    ) -> bool:
        return False


def create_test_event(msg: str = "test message") -> BuildEvent:
    """Create a simple test BuildEvent."""
    payload = EventPayload.payload_parser(
        event_type=BuildEventType.MESSAGE_EVENT,
        data={"msg": msg},
    )
    return BuildEvent(
        run_metadata=EntityRunMetadata(build_id="test-build-id"),
        type=BuildEventType.MESSAGE_EVENT,
        payload=payload,
    )


def create_unhealthy_event(node_name: str = "worker-node-1") -> BuildEvent:
    """Create an unhealthy event for integration testing."""
    events = [
        {
            "object_type": "AppWrapper",
            "object_name": "test-appwrapper",
            "reason": "Unhealthy",
            "message": "InsufficientPodsReady: 0/1 pods are ready",
        },
        {
            "object_type": "Pod",
            "object_name": "test-pod-1",
            "reason": "FailedMount",
            "message": "Unable to attach or mount volumes",
        },
    ]

    pod_placement = {"test-pod-1": node_name}
    data = {"events": events, "state": "Unhealthy", "pod_placement": pod_placement}
    msg = f"```json\n{json.dumps(data, indent=2)}\n```"

    payload = EventPayload.payload_parser(
        event_type=BuildEventType.MESSAGE_EVENT,
        data={"msg": msg},
    )
    return BuildEvent(
        run_metadata=EntityRunMetadata(build_id="test-build-id"),
        type=BuildEventType.MESSAGE_EVENT,
        payload=payload,
    )


def create_quota_exhaustion_event(state: str = "Running") -> BuildEvent:
    """A still-live AppWrapper (``state``) whose pod is stuck in FailedScheduling
    due to cluster-wide GPU exhaustion -- transient scheduling backpressure, not
    a terminal failure. Matches UnhealthyInsufficientPodsRetryStrategy."""
    events = [
        {
            "object_type": "Pod",
            "object_name": "gbtest-0-0",
            "reason": "FailedScheduling",
            "message": "0/179 nodes are available: 156 Insufficient nvidia.com/gpu.",
        }
    ]
    data = {"appwrapper": "gbtest", "state": state, "events": events}
    msg = f"```json\n{json.dumps(data, indent=2)}\n```"
    payload = EventPayload.payload_parser(
        event_type=BuildEventType.MESSAGE_EVENT,
        data={"msg": msg},
    )
    return BuildEvent(
        run_metadata=EntityRunMetadata(build_id="test-build-id"),
        type=BuildEventType.MESSAGE_EVENT,
        payload=payload,
    )


class TestRetryHandler:
    """Tests for RetryHandler orchestration logic."""

    @pytest.mark.asyncio
    async def test_retry_handler_triggers_retry(self: Self) -> None:
        """Test that RetryHandler triggers retry when strategy recommends it."""
        downstream_queue = asyncio.Queue()
        env = MockEnvironment()
        strategy = AlwaysRetryStrategy()

        handler = RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=downstream_queue,
            environment=env,
            max_retries=3,
            strategies=[strategy],
        )

        event = create_test_event()
        retry_triggered = await handler._evaluate_and_retry(event)

        assert retry_triggered is True
        assert env.retry_called is True
        assert env.retry_launch_id == "test-launch-123"
        assert "test-node" in env.retry_nodes_to_avoid

    @pytest.mark.asyncio
    async def test_retry_handler_forwards_non_retryable_event(self: Self) -> None:
        """Test that RetryHandler does not trigger retry when strategy doesn't recommend it."""
        downstream_queue = asyncio.Queue()
        env = MockEnvironment()
        strategy = NeverRetryStrategy()

        handler = RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=downstream_queue,
            environment=env,
            max_retries=3,
            strategies=[strategy],
        )

        event = create_test_event()
        retry_triggered = await handler._evaluate_and_retry(event)

        assert retry_triggered is False
        assert env.retry_called is False

    @pytest.mark.asyncio
    async def test_retry_handler_respects_max_retries(self: Self) -> None:
        """Test that RetryHandler stops retrying after max_retries is reached."""
        downstream_queue = asyncio.Queue()
        env = MockEnvironment()
        strategy = AlwaysRetryStrategy()

        handler = RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=downstream_queue,
            environment=env,
            max_retries=2,
            strategies=[strategy],
        )

        event = create_test_event()

        # First retry should succeed
        retry_1 = await handler._evaluate_and_retry(event)
        assert retry_1 is True
        assert handler.retry_count == 1

        # Second retry should succeed
        retry_2 = await handler._evaluate_and_retry(event)
        assert retry_2 is True
        assert handler.retry_count == 2

        # Third retry should fail (max_retries=2)
        retry_3 = await handler._evaluate_and_retry(event)
        assert retry_3 is False
        assert handler.retry_count == 2  # Should not increment

    @pytest.mark.asyncio
    async def test_retry_handler_accumulates_nodes_to_avoid(self: Self) -> None:
        """Test that RetryHandler accumulates nodes across multiple retries."""
        downstream_queue = asyncio.Queue()
        env = MockEnvironment()

        # Strategy that returns different nodes
        class NodeIncrementingStrategy(RetryStrategy):
            def __init__(self):
                self.call_count = 0

            def should_retry(self, event):
                return True

            def extract_nodes_to_avoid(self, event):
                self.call_count += 1
                return {f"node-{self.call_count}"}

        strategy = NodeIncrementingStrategy()

        handler = RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=downstream_queue,
            environment=env,
            max_retries=3,
            strategies=[strategy],
        )

        # First retry
        event1 = create_test_event("event1")
        await handler._evaluate_and_retry(event1)
        assert "node-1" in handler.nodes_to_avoid

        # Second retry
        event2 = create_test_event("event2")
        await handler._evaluate_and_retry(event2)
        assert "node-1" in handler.nodes_to_avoid
        assert "node-2" in handler.nodes_to_avoid

        # Third retry
        event3 = create_test_event("event3")
        await handler._evaluate_and_retry(event3)
        assert len(handler.nodes_to_avoid) == 3
        assert env.retry_call_count == 3

    @pytest.mark.asyncio
    async def test_retry_handler_uses_default_strategy(self: Self) -> None:
        """Test that RetryHandler uses default strategies when none provided."""
        from gbserver.resilience.strategies import NCCLErrorRetryStrategy

        downstream_queue = asyncio.Queue()
        env = MockEnvironment()

        handler = RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=downstream_queue,
            environment=env,
            max_retries=3,
            # No strategies parameter
        )

        # Default includes UnhealthyInsufficientPodsRetryStrategy and NCCLErrorRetryStrategy
        assert len(handler.strategies) == 2
        assert any(
            isinstance(s, UnhealthyInsufficientPodsRetryStrategy)
            for s in handler.strategies
        )
        assert any(isinstance(s, NCCLErrorRetryStrategy) for s in handler.strategies)

    @pytest.mark.asyncio
    async def test_retry_handler_empty_strategies_list_uses_default(self: Self) -> None:
        """Test that RetryHandler uses default strategies when given empty list."""
        from gbserver.resilience.strategies import NCCLErrorRetryStrategy

        downstream_queue = asyncio.Queue()
        env = MockEnvironment()

        handler = RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=downstream_queue,
            environment=env,
            max_retries=3,
            strategies=[],  # Empty list should fall back to default
        )

        # Default includes UnhealthyInsufficientPodsRetryStrategy and NCCLErrorRetryStrategy
        assert len(handler.strategies) == 2
        assert any(
            isinstance(s, UnhealthyInsufficientPodsRetryStrategy)
            for s in handler.strategies
        )
        assert any(isinstance(s, NCCLErrorRetryStrategy) for s in handler.strategies)

    @pytest.mark.asyncio
    async def test_wrapper_queue_pattern(self: Self) -> None:
        """Test the wrapper queue pattern for event interception."""
        downstream_queue = asyncio.Queue()
        env = MockEnvironment()
        strategy = UnhealthyInsufficientPodsRetryStrategy(object_types=["AppWrapper"])

        handler = RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=downstream_queue,
            environment=env,
            max_retries=3,
            strategies=[strategy],
        )

        # Start event processor
        processor_task = asyncio.create_task(handler.process_events())

        # Get wrapper queue
        wrapper_queue = handler.get_wrapper_queue()

        # Put a retryable event (unhealthy)
        retry_event = create_unhealthy_event(node_name="worker-node-1")
        await wrapper_queue.put(retry_event)

        # Put a normal event (non-retryable)
        normal_event = create_test_event("normal status")
        await wrapper_queue.put(normal_event)

        # Wait for all events to be processed and forwarded to downstream queue.
        # _execute_retry emits a MESSAGE_EVENT before forwarding the retryable event,
        # so we expect 3 events total: message + retryable + normal.
        for _ in range(100):  # Max 1 second wait (100 * 0.01s)
            if downstream_queue.qsize() >= 3:
                break
            await asyncio.sleep(0.01)

        # Stop processor
        handler.stop()
        await processor_task

        # Verify retry was triggered
        assert env.retry_called is True
        assert env.retry_launch_id == "test-launch-123"
        assert "worker-node-1" in env.retry_nodes_to_avoid

        # Verify all three events were forwarded to downstream queue:
        # 1. MESSAGE_EVENT from _execute_retry, 2. retryable event, 3. normal event
        assert downstream_queue.qsize() == 3

        # Get the retry message event (first) — emitted by _execute_retry
        retry_message_event = await downstream_queue.get()
        assert retry_message_event.type == BuildEventType.MESSAGE_EVENT
        assert retry_message_event.payload is not None
        assert "Retrying workload" in retry_message_event.payload.msg
        assert "1/3" in retry_message_event.payload.msg

        # Get the retryable event (second) — forwarded with retry metadata
        retry_forwarded_event = await downstream_queue.get()
        assert retry_forwarded_event.payload is not None
        assert hasattr(retry_forwarded_event.payload, "data")
        assert retry_forwarded_event.payload.data is not None
        # Verify retry metadata was added
        assert retry_forwarded_event.payload.data["retry_triggered"] is True
        assert retry_forwarded_event.payload.data["retry_count"] == 1
        assert retry_forwarded_event.payload.data["max_retries"] == 3
        assert "worker-node-1" in retry_forwarded_event.payload.data["nodes_to_avoid"]

        # Get the normal event (third)
        normal_forwarded_event = await downstream_queue.get()
        # Verify normal event was forwarded without retry metadata
        if normal_forwarded_event.payload and hasattr(
            normal_forwarded_event.payload, "data"
        ):
            assert (
                normal_forwarded_event.payload.data is None
                or "retry_triggered" not in normal_forwarded_event.payload.data
            )

    @pytest.mark.asyncio
    async def test_multiple_strategies_first_match_wins(self: Self) -> None:
        """Test that when multiple strategies match, the first one is used."""
        downstream_queue = asyncio.Queue()
        env = MockEnvironment()

        class Strategy1(RetryStrategy):
            def should_retry(self, event):
                return True

            def extract_nodes_to_avoid(self, event):
                return {"strategy1-node"}

        class Strategy2(RetryStrategy):
            def should_retry(self, event):
                return True

            def extract_nodes_to_avoid(self, event):
                return {"strategy2-node"}

        strategy1 = Strategy1()
        strategy2 = Strategy2()

        handler = RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=downstream_queue,
            environment=env,
            max_retries=3,
            strategies=[strategy1, strategy2],
        )

        event = create_test_event()
        await handler._evaluate_and_retry(event)

        # Should use first strategy
        assert "strategy1-node" in handler.nodes_to_avoid
        # Second strategy should not be evaluated since first one matched
        assert "strategy2-node" not in handler.nodes_to_avoid

    @pytest.mark.asyncio
    async def test_get_wrapper_queue(self: Self) -> None:
        """Test that get_wrapper_queue returns the correct queue."""
        downstream_queue = asyncio.Queue()
        env = MockEnvironment()

        handler = RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=downstream_queue,
            environment=env,
        )

        wrapper_queue = handler.get_wrapper_queue()

        assert wrapper_queue is handler.wrapper_queue
        assert isinstance(wrapper_queue, asyncio.Queue)

    @pytest.mark.asyncio
    async def test_stop_event_processing(self: Self) -> None:
        """Test that stop() properly terminates event processing."""
        downstream_queue = asyncio.Queue()
        env = MockEnvironment()

        handler = RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=downstream_queue,
            environment=env,
        )

        # Start processor
        processor_task = asyncio.create_task(handler.process_events())

        # Stop it (tests that stop works immediately)
        handler.stop()
        await processor_task

        # Verify it stopped
        assert handler.stop_processing is True

    @pytest.mark.asyncio
    async def test_retry_handler_respects_backoff_delay(self: Self) -> None:
        """Test that RetryHandler calls sleep with the strategy's backoff delay."""
        downstream_queue = asyncio.Queue()
        env = MockEnvironment()
        mock_sleep = AsyncMock()

        class BackoffStrategy(RetryStrategy):
            """Strategy that returns a specific backoff delay."""

            def should_retry(self, event):
                return True

            def extract_nodes_to_avoid(self, event):
                return set()

            def get_retry_delay(self, retry_count):
                return 30.0 * (2**retry_count)

        strategy = BackoffStrategy()

        handler = RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=downstream_queue,
            environment=env,
            max_retries=3,
            strategies=[strategy],
            sleep_fn=mock_sleep,
        )

        event = create_test_event()
        await handler._evaluate_and_retry(event)

        # Should have called sleep with 30.0 (30 * 2^0, retry_count=0 at time of delay)
        mock_sleep.assert_called_once_with(30.0)

    @pytest.mark.asyncio
    async def test_retry_handler_no_backoff_for_zero_delay(self: Self) -> None:
        """Test that RetryHandler skips sleep when strategy returns 0 delay."""
        downstream_queue = asyncio.Queue()
        env = MockEnvironment()
        mock_sleep = AsyncMock()

        handler = RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=downstream_queue,
            environment=env,
            max_retries=3,
            strategies=[AlwaysRetryStrategy()],
            sleep_fn=mock_sleep,
        )

        event = create_test_event()
        await handler._evaluate_and_retry(event)

        # AlwaysRetryStrategy inherits default get_retry_delay() returning 0.0
        # so sleep should NOT be called at all.
        mock_sleep.assert_not_called()

    @pytest.mark.asyncio
    async def test_terminal_failure_raises_with_zero_max_retries(self: Self) -> None:
        """Test that a Failed AppWrapper raises WorkloadFailedException even with max_retries=0.

        This verifies the fix for issue #1810: when retry is disabled, the
        RetryHandler is still created with max_retries=0 so that terminal
        failures are detected and raised instead of being silently ignored.
        """
        from gbserver.types.errors import WorkloadFailedException

        downstream_queue = asyncio.Queue()
        env = MockEnvironment()

        handler = RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=downstream_queue,
            environment=env,
            max_retries=0,
            strategies=[NeverRetryStrategy()],
        )

        # Create a terminal failure event (AppWrapper Failed state)
        failed_payload = {
            "appwrapper": "test-aw",
            "state": "Failed",
            "previous_state": "Running",
            "events": [],
            "failed_pods": {},
        }
        failed_event = create_test_event(
            f"\n```json\n{json.dumps(failed_payload, indent=4)}\n```\n"
        )

        # Start processor
        processor_task = asyncio.create_task(handler.process_events())

        # Put the terminal failure event
        await handler.get_wrapper_queue().put(failed_event)

        # The processor should raise WorkloadFailedException
        with pytest.raises(WorkloadFailedException):
            await processor_task

        # Event should still be forwarded downstream before the exception
        assert downstream_queue.qsize() == 1
        assert env.retry_called is False


def create_workload_failed_event() -> BuildEvent:
    """Create a WORKLOAD_STATUS_EVENT with status=FAILED (the Skypilot terminal shape)."""
    from gbserver.types.buildevent import BuildEventWorkloadStatusPayload
    from gbserver.types.status import Status

    return BuildEvent(
        run_metadata=EntityRunMetadata(build_id="test-build-id"),
        type=BuildEventType.WORKLOAD_STATUS_EVENT,
        payload=BuildEventWorkloadStatusPayload(status=Status.FAILED),
    )


class TestWorkloadStatusTerminalFailure:
    """A WORKLOAD_STATUS_EVENT(FAILED) must be a terminal verdict so the handler
    raises instead of leaving the monitor's deferred stop_event wait hanging
    (the Skypilot retry-handler deadlock)."""

    def _handler(self, max_retries: int, strategy: RetryStrategy) -> RetryHandler:
        return RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=asyncio.Queue(),
            environment=MockEnvironment(),
            max_retries=max_retries,
            strategies=[strategy],
        )

    def test_workload_status_failed_is_terminal(self: Self) -> None:
        handler = self._handler(0, NeverRetryStrategy())
        assert (
            handler._is_terminal_failure_event(create_workload_failed_event()) is True
        )

    @pytest.mark.asyncio
    async def test_process_events_raises_when_retry_disabled(self: Self) -> None:
        # Retry disabled (max_retries=0): a failed workload event must raise
        # WorkloadFailedException rather than be forwarded-and-looped forever.
        handler = self._handler(0, NeverRetryStrategy())
        await handler.get_wrapper_queue().put(create_workload_failed_event())
        with pytest.raises(WorkloadFailedException):
            await asyncio.wait_for(handler.process_events(), timeout=5.0)

    @pytest.mark.asyncio
    async def test_retry_takes_precedence_over_terminal_raise(self: Self) -> None:
        # When retries are available, the failed event triggers a retry (no raise).
        handler = self._handler(3, AlwaysRetryStrategy())
        retry_triggered = await handler._evaluate_and_retry(
            create_workload_failed_event()
        )
        assert retry_triggered is True
        assert handler.environment.retry_called is True


def create_disrupted_failed_event(**overrides) -> BuildEvent:
    """A terminal AppWrapper 'Failed' snapshot whose only failed pod was
    disrupted by the cluster -- the shape the classifier must judge a disruption."""
    data = {
        "appwrapper": "gbtest",
        "state": "Failed",
        "previous_state": "Running",
        "workload_status": [],
        "events": [],
        "failed_pods": {"gbtest-0": {"failure-reason": "exit code 137", "logs": {}}},
        "disrupted_pods": {"gbtest-0": "PreemptionByScheduler"},
    }
    data.update(overrides)
    return create_test_event(f"\n```json\n{json.dumps(data, indent=4)}\n```\n")


class FailingRetryEnvironment(MockEnvironment):
    """retry_workload raises, as a failed helm reinstall does."""

    async def retry_workload(self: Self, launch_id: str, **kwargs) -> None:
        await super().retry_workload(launch_id, **kwargs)
        raise RuntimeError("helm reinstall failed")


class TestDisruptionRelaunch:
    """A `Failed` AppWrapper whose pods the cluster disrupted is relaunched on
    PodEvictionRetryStrategy's own max_preemptions budget -- even when step
    retries are disabled -- and otherwise fails the step. It is never left
    neither relaunched nor failed: on Failed the monitor stops, so that would
    end the launch as if it had succeeded.

    These run the *real* PodEvictionRetryStrategy through process_events.
    """

    def _handler(
        self, max_retries: int, max_preemptions: int = 5, environment=None
    ) -> RetryHandler:
        from gbserver.resilience.strategies import PodEvictionRetryStrategy

        return RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=asyncio.Queue(),
            environment=environment or MockEnvironment(),
            max_retries=max_retries,
            strategies=[PodEvictionRetryStrategy(max_preemptions=max_preemptions)],
        )

    async def _run_once(self, handler: RetryHandler, event: BuildEvent) -> None:
        """Feed one event through process_events; stop cooperatively if it does
        not raise. Leaves the handler reusable for a subsequent call."""
        await handler.get_wrapper_queue().put(event)
        processor = asyncio.create_task(handler.process_events())
        await asyncio.sleep(0.2)
        handler.stop()
        await asyncio.wait_for(processor, timeout=5.0)
        handler.stop_processing = False  # reusable for the next _run_once

    @pytest.mark.asyncio
    async def test_disruption_relaunches_with_retry_disabled(self: Self) -> None:
        handler = self._handler(max_retries=0)
        await self._run_once(handler, create_disrupted_failed_event())
        assert handler.environment.retry_call_count == 1
        assert handler.downstream_queue.qsize() == 2  # retry message + the event

    @pytest.mark.asyncio
    async def test_genuine_failed_still_raises_with_retry_disabled(self: Self) -> None:
        handler = self._handler(max_retries=0)
        event = create_disrupted_failed_event(disrupted_pods={})
        await handler.get_wrapper_queue().put(event)
        with pytest.raises(WorkloadFailedException):
            await asyncio.wait_for(handler.process_events(), timeout=5.0)
        assert handler.environment.retry_called is False

    @pytest.mark.asyncio
    async def test_failed_relaunch_raises(self: Self) -> None:
        # A relaunch that raises (e.g. helm reinstall error) leaves nothing
        # running, so the Failed is terminal rather than swallowed.
        handler = self._handler(max_retries=0, environment=FailingRetryEnvironment())
        await handler.get_wrapper_queue().put(create_disrupted_failed_event())
        with pytest.raises(WorkloadFailedException):
            await asyncio.wait_for(handler.process_events(), timeout=5.0)
        assert handler.environment.retry_call_count == 1

    @pytest.mark.asyncio
    async def test_relaunch_budget_then_raises(self: Self) -> None:
        # Each relaunched workload can be disrupted again; after max_preemptions
        # relaunches the next disruption fails the step instead of relaunching.
        handler = self._handler(max_retries=0, max_preemptions=3)
        for _ in range(3):
            await self._run_once(handler, create_disrupted_failed_event())
        assert handler.environment.retry_call_count == 3
        await handler.get_wrapper_queue().put(create_disrupted_failed_event())
        with pytest.raises(WorkloadFailedException):
            await asyncio.wait_for(handler.process_events(), timeout=5.0)
        assert handler.environment.retry_call_count == 3

    @pytest.mark.asyncio
    async def test_disruption_ignores_shared_retry_budget(self: Self) -> None:
        # max_retries is spent, but disruption relaunches have their own budget.
        handler = self._handler(max_retries=1)
        handler.retry_count = 1
        assert await handler._evaluate_and_retry(create_disrupted_failed_event())
        assert handler.environment.retry_call_count == 1

    def test_disruption_matched_once_per_event(self: Self) -> None:
        # should_retry/is_exhausted are evaluated once per event, so one event
        # consumes exactly one unit of the relaunch budget.
        handler = self._handler(max_retries=0)
        strategy, exhausted = handler._match_retry_strategy(
            create_disrupted_failed_event()
        )
        assert strategy is handler.strategies[0] and exhausted is False
        assert handler.strategies[0].preemption_count == 1


class TestExhaustedRetriableIsTerminal:
    """A retriable failure with no retries left is itself terminal.

    Without this the handler would neither relaunch nor raise on such an event,
    leaving a monitor's deferred wait (e.g. LSF's _retry_pending_after_monitor)
    hanging forever. The event need not carry a terminal-shaped ```json block --
    a plain MESSAGE_EVENT that a strategy recognizes is enough.
    """

    def _handler(self, max_retries: int, strategy: RetryStrategy) -> RetryHandler:
        return RetryHandler(
            launch_id="test-launch-123",
            downstream_queue=asyncio.Queue(),
            environment=MockEnvironment(),
            max_retries=max_retries,
            strategies=[strategy],
        )

    def test_match_retry_strategy_reflects_strategy(self: Self) -> None:
        """_match_retry_strategy finds the strategy regardless of retry_count, and
        reports it exhausted once the shared budget is spent."""
        event = create_test_event("Cannot open your job file")
        always = AlwaysRetryStrategy()
        assert self._handler(0, always)._match_retry_strategy(event) == (always, True)
        assert self._handler(1, always)._match_retry_strategy(event) == (
            always,
            False,
        )
        assert self._handler(0, NeverRetryStrategy())._match_retry_strategy(event) == (
            None,
            False,
        )

    @pytest.mark.asyncio
    async def test_retriable_but_exhausted_raises(self: Self) -> None:
        """max_retries reached + a strategy would retry + no terminal json block
        -> raise WorkloadFailedException instead of silently forwarding."""
        handler = self._handler(0, AlwaysRetryStrategy())
        event = create_test_event("transient error")
        # Coupling that preserves #254: a stateless event (no json state block) is
        # not a live non-terminal state, so the exhausted-retriable escalation is
        # allowed to fire and unblock a monitor's deferred wait (e.g. LSF).
        assert handler._is_live_nonterminal_state(event) is False
        await handler.get_wrapper_queue().put(event)
        with pytest.raises(WorkloadFailedException):
            await asyncio.wait_for(handler.process_events(), timeout=5.0)
        # The event is still forwarded downstream before the exception is raised.
        assert handler.downstream_queue.qsize() == 1
        assert handler.environment.retry_called is False

    @pytest.mark.asyncio
    async def test_non_retriable_non_terminal_does_not_raise(self: Self) -> None:
        """A benign event no strategy recognizes must NOT raise when exhausted --
        it is forwarded and the loop continues (guards against over-raising)."""
        handler = self._handler(0, NeverRetryStrategy())
        await handler.get_wrapper_queue().put(create_test_event("just a log line"))
        processor_task = asyncio.create_task(handler.process_events())
        for _ in range(100):
            if handler.downstream_queue.qsize() >= 1:
                break
            await asyncio.sleep(0.01)
        handler.stop()
        await processor_task  # completes without raising
        assert handler.downstream_queue.qsize() == 1

    @pytest.mark.asyncio
    async def test_running_appwrapper_with_quota_exhaustion_does_not_raise(
        self: Self,
    ) -> None:
        """Regression for #335: a retriable quota-exhaustion event on a still-live
        (state=Running) AppWrapper must NOT be failed as terminal even when retries
        are disabled (max_retries=0). The workload is alive and merely waiting for
        GPU capacity; the exhausted-retriable escalation is only meant to unblock a
        monitor deferred-waiting for a retry (e.g. LSF), not to fail a running one."""
        handler = self._handler(
            0, UnhealthyInsufficientPodsRetryStrategy(object_types=["AppWrapper"])
        )
        await handler.get_wrapper_queue().put(create_quota_exhaustion_event("Running"))
        processor_task = asyncio.create_task(handler.process_events())
        for _ in range(100):
            if handler.downstream_queue.qsize() >= 1:
                break
            await asyncio.sleep(0.01)
        handler.stop()
        await processor_task  # completes without raising
        assert handler.downstream_queue.qsize() == 1
        assert handler.environment.retry_called is False

    def test_is_live_nonterminal_state(self: Self) -> None:
        """A present, non-terminal state (Running/Unhealthy) is live; a terminal
        state (Failed) or a stateless event is not -- so LSF-style plain failure
        events still escalate when retries are exhausted."""
        h = self._handler(0, NeverRetryStrategy())
        assert (
            h._is_live_nonterminal_state(create_quota_exhaustion_event("Running"))
            is True
        )
        assert (
            h._is_live_nonterminal_state(create_quota_exhaustion_event("Unhealthy"))
            is True
        )
        failed = create_test_event('\n```json\n{"state": "Failed"}\n```\n')
        assert h._is_live_nonterminal_state(failed) is False
        exception = create_test_event('\n```json\n{"state": "Exception: boom"}\n```\n')
        assert h._is_live_nonterminal_state(exception) is False
        assert (
            h._is_live_nonterminal_state(create_test_event("transient error")) is False
        )


def create_lsf_failed_event(
    job_id: str = "1636559",
    error: str = "Job 1636559 failed with return code 1 (LSF state EXIT)",
) -> BuildEvent:
    """Terminal LSF failure event as emitted by LSFBsubMonitor: a ```json block
    with job_id/state/error and NO ``appwrapper`` key."""
    data = {"job_id": job_id, "state": "Failed", "error": error}
    msg = f"\n```json\n{json.dumps(data, indent=4)}\n```\n"
    payload = EventPayload.payload_parser(
        event_type=BuildEventType.MESSAGE_EVENT,
        data={"msg": msg},
    )
    return BuildEvent(
        run_metadata=EntityRunMetadata(build_id="test-build-id"),
        type=BuildEventType.MESSAGE_EVENT,
        payload=payload,
    )


def create_appwrapper_failed_event(
    name: str = "gbtest", error: str = "pod OOMKilled"
) -> BuildEvent:
    """Terminal k8s AppWrapper failure event: carries BOTH ``appwrapper`` and
    ``error`` (as AppWrapperMonitor emits), so it must still get the AppWrapper
    wording, not the LSF wording."""
    data = {
        "appwrapper": name,
        "state": "Failed",
        "previous_state": "Running",
        "error": error,
    }
    msg = f"\n```json\n{json.dumps(data, indent=4)}\n```\n"
    payload = EventPayload.payload_parser(
        event_type=BuildEventType.MESSAGE_EVENT,
        data={"msg": msg},
    )
    return BuildEvent(
        run_metadata=EntityRunMetadata(build_id="test-build-id"),
        type=BuildEventType.MESSAGE_EVENT,
        payload=payload,
    )


class TestExtractFailureMessage:
    """_extract_failure_message picks wording from the event's payload shape:
    AppWrapper (`appwrapper` key) keeps the k8s wording; a plain `error`
    (LSF) surfaces that error; neither -> generic fallback."""

    def _handler(self: Self) -> RetryHandler:
        return RetryHandler(
            launch_id="2c26a9c0",
            downstream_queue=asyncio.Queue(),
            environment=MockEnvironment(),
            max_retries=0,
        )

    def test_lsf_surfaces_error_and_job_id(self: Self) -> None:
        msg = self._handler()._extract_failure_message(create_lsf_failed_event())
        assert "Job 1636559 failed with return code 1 (LSF state EXIT)" in msg
        assert "LSF job 1636559 failed" in msg
        # The misleading k8s wording must NOT appear for an LSF job.
        assert "appwrapper" not in msg.lower()
        assert "failed_pods" not in msg
        assert "is in a Failed state" not in msg

    def test_lsf_without_job_id_still_uses_error(self: Self) -> None:
        event = create_test_event(
            '\n```json\n{"state": "Failed", "error": "boom on the node"}\n```\n'
        )
        msg = self._handler()._extract_failure_message(event)
        assert "boom on the node" in msg
        assert "appwrapper" not in msg.lower()
        assert "LSF job" not in msg

    def test_appwrapper_wording_unchanged(self: Self) -> None:
        handler = self._handler()
        msg = handler._extract_failure_message(create_appwrapper_failed_event())
        # Byte-identical to the legacy k8s message (and the `error` did not leak in).
        assert msg == (
            f"[RetryHandler launch_id {handler.launch_id}] gbtest is in a Failed state. "
            "Build will stop because of an appwrapper workload error. "
            "The `failed_pods` and `events` sections in the message above have more error details."
        )
        assert "pod OOMKilled" not in msg

    def test_json_with_only_state_names_the_state(self: Self) -> None:
        # Neither appwrapper nor error, but a parseable state -> keep concrete
        # wording (name the state) rather than degrade to the generic fallback.
        event = create_test_event('\n```json\n{"state": "Failed"}\n```\n')
        msg = self._handler()._extract_failure_message(event)
        assert msg == "[RetryHandler launch_id 2c26a9c0] workload is in a Failed state."

    def test_workload_status_failed_surfaces_payload_error(self: Self) -> None:
        # SkyPilot's FAILED WORKLOAD_STATUS_EVENT carries the job-log tail in
        # payload.data["error"]; it must replace the bare generic fallback.
        event = BuildEvent(
            run_metadata=EntityRunMetadata(build_id="test-build-id"),
            type=BuildEventType.WORKLOAD_STATUS_EVENT,
            payload=BuildEventWorkloadStatusPayload(
                status=Status.FAILED, data={"error": "Traceback: boom"}
            ),
        )
        msg = self._handler()._extract_failure_message(event)
        assert msg == "[RetryHandler launch_id 2c26a9c0] Traceback: boom"

    def test_payload_error_wins_over_a_non_json_message(self: Self) -> None:
        # An event carrying both a free-text msg and a structured
        # payload.data["error"] must surface the structured detail, not the
        # generic "See event message" fallback.
        event = create_test_event("some plain failure text, not json")
        event.payload.data = {"error": "Traceback: boom"}
        msg = self._handler()._extract_failure_message(event)
        assert msg == "[RetryHandler launch_id 2c26a9c0] Traceback: boom"

    def test_non_json_message_falls_back_to_generic(self: Self) -> None:
        # A message with no ```json``` block at all -> the generic fallback.
        event = create_test_event("some plain failure text, not json")
        msg = self._handler()._extract_failure_message(event)
        assert msg == (
            "[RetryHandler launch_id 2c26a9c0] Workload failed. "
            "See event message for details."
        )
