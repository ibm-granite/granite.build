# SPDX-License-Identifier: Apache-2.0

"""
Mock tests for node failure detection by the retry strategies.

Simulates K8s failure events (NCCL errors, pod evictions, volume mount failures)
and checks that each strategy identifies the failure and the node it happened on.

The event factories below are public: test_node_failure_storage.py feeds these
events through NodeHealthTracker and RetryHandler into storage.
"""

import json

from gbserver.resilience.strategies import (
    NCCLErrorRetryStrategy,
    PodEvictionRetryStrategy,
    UnhealthyInsufficientPodsRetryStrategy,
)
from gbserver.types.buildevent import (
    BuildEvent,
    BuildEventMessagePayload,
    BuildEventType,
    EntityRunMetadata,
)

# ── BuildEvent factory helpers ──────────────────────────────────────


def _make_run_metadata(build_id: str = "test-build-001") -> EntityRunMetadata:
    return EntityRunMetadata(build_id=build_id, target_name="test-target")


def _wrap_json_in_markdown(data: dict) -> str:
    """Wrap a dict as a ```json markdown code block, matching monitor output format."""
    return f"```json\n{json.dumps(data)}\n```"


def make_unhealthy_mount_event(
    node_name: str = "worker-node-1",
    pod_name: str = "test-pod-1",
    build_id: str = "test-build-001",
) -> BuildEvent:
    """Create a BuildEvent matching UnhealthyInsufficientPodsRetryStrategy."""
    msg_data = {
        "state": "Unhealthy",
        "previous_state": "Running",
        "events": [
            {
                "object_type": "AppWrapper",
                "reason": "Unhealthy",
                "message": "InsufficientPodsReady: 0/1 pods are ready",
                "object_name": "test-appwrapper",
            },
            {
                "object_type": "Pod",
                "reason": "FailedMount",
                "object_name": pod_name,
                "message": "Unable to attach or mount volumes",
            },
        ],
        "pod_placement": {pod_name: node_name},
    }
    return BuildEvent(
        run_metadata=_make_run_metadata(build_id),
        type=BuildEventType.MESSAGE_EVENT,
        payload=BuildEventMessagePayload(msg=_wrap_json_in_markdown(msg_data)),
    )


def make_pod_eviction_event(
    node_name: str = "worker-node-2",
    pod_name: str = "test-pod-2",
    build_id: str = "test-build-002",
) -> BuildEvent:
    """Create a BuildEvent matching PodEvictionRetryStrategy."""
    msg_data = {
        "state": "Failed",
        "previous_state": "Running",
        "events": [
            {
                "object_type": "AppWrapper",
                "reason": "Unhealthy",
                "message": "Pod evicted due to resource pressure",
                "object_name": "test-appwrapper",
            },
            {
                "object_type": "Pod",
                "reason": "Evicted",
                "object_name": pod_name,
                "message": "The node was low on resource: memory",
            },
        ],
        "pod_placement": {pod_name: node_name},
    }
    return BuildEvent(
        run_metadata=_make_run_metadata(build_id),
        type=BuildEventType.MESSAGE_EVENT,
        payload=BuildEventMessagePayload(msg=_wrap_json_in_markdown(msg_data)),
    )


def make_nccl_error_event(
    node_name: str = "gpu-node-1",
    build_id: str = "test-build-003",
) -> BuildEvent:
    """Create a BuildEvent matching NCCLErrorRetryStrategy with node in JSON payload."""
    msg_data = {
        "node_name": node_name,
        "error": "RuntimeError: NCCL Error 3: internal error",
    }
    # NCCL strategy checks msg directly for patterns, then parses JSON for node extraction.
    msg = f"RuntimeError: NCCL Error 3: internal error\n{_wrap_json_in_markdown(msg_data)}"
    return BuildEvent(
        run_metadata=_make_run_metadata(build_id),
        type=BuildEventType.MESSAGE_EVENT,
        payload=BuildEventMessagePayload(msg=msg),
    )


def make_cuda_error_event(
    node_name: str = "gpu-node-2",
    build_id: str = "test-build-004",
) -> BuildEvent:
    """Create a BuildEvent for CUDA illegal memory access."""
    msg_data = {"node_name": node_name}
    msg = f"RuntimeError: CUDA error: an illegal memory access was encountered\n{_wrap_json_in_markdown(msg_data)}"
    return BuildEvent(
        run_metadata=_make_run_metadata(build_id),
        type=BuildEventType.MESSAGE_EVENT,
        payload=BuildEventMessagePayload(msg=msg),
    )


def make_non_retryable_event(build_id: str = "test-build-000") -> BuildEvent:
    """Create a BuildEvent that should NOT trigger any retry strategy."""
    msg_data = {
        "state": "Running",
        "events": [
            {
                "object_type": "AppWrapper",
                "reason": "Running",
                "message": "All pods are ready",
            }
        ],
    }
    return BuildEvent(
        run_metadata=_make_run_metadata(build_id),
        type=BuildEventType.MESSAGE_EVENT,
        payload=BuildEventMessagePayload(msg=_wrap_json_in_markdown(msg_data)),
    )


# ── Layer 1: Strategy Detection Tests ───────────────────────────────


class TestUnhealthyInsufficientPodsStrategy:
    """Tests for UnhealthyInsufficientPodsRetryStrategy detection and node extraction."""

    def test_should_retry_on_failed_mount(self):
        strategy = UnhealthyInsufficientPodsRetryStrategy(object_types=["AppWrapper"])
        event = make_unhealthy_mount_event()
        assert strategy.should_retry(event) is True

    def test_extract_nodes_on_failed_mount(self):
        strategy = UnhealthyInsufficientPodsRetryStrategy(object_types=["AppWrapper"])
        event = make_unhealthy_mount_event(node_name="bad-node-1", pod_name="pod-abc")
        nodes = strategy.extract_nodes_to_avoid(event)
        assert nodes == {"bad-node-1"}

    def test_should_not_retry_on_non_matching_event(self):
        strategy = UnhealthyInsufficientPodsRetryStrategy(object_types=["AppWrapper"])
        event = make_non_retryable_event()
        assert strategy.should_retry(event) is False


class TestPodEvictionStrategy:
    """Tests for PodEvictionRetryStrategy detection and node extraction."""

    def test_should_retry_on_eviction(self):
        strategy = PodEvictionRetryStrategy(
            object_types=["AppWrapper"], avoid_eviction_nodes=True
        )
        event = make_pod_eviction_event()
        assert strategy.should_retry(event) is True

    def test_extract_nodes_when_avoid_enabled(self):
        strategy = PodEvictionRetryStrategy(
            object_types=["AppWrapper"], avoid_eviction_nodes=True
        )
        event = make_pod_eviction_event(node_name="evict-node-1", pod_name="pod-xyz")
        nodes = strategy.extract_nodes_to_avoid(event)
        assert nodes == {"evict-node-1"}

    def test_extract_no_nodes_when_avoid_disabled(self):
        strategy = PodEvictionRetryStrategy(
            object_types=["AppWrapper"], avoid_eviction_nodes=False
        )
        event = make_pod_eviction_event(node_name="evict-node-1")
        nodes = strategy.extract_nodes_to_avoid(event)
        assert nodes == set()

    def test_should_not_retry_on_non_matching_event(self):
        strategy = PodEvictionRetryStrategy(object_types=["AppWrapper"])
        event = make_non_retryable_event()
        assert strategy.should_retry(event) is False


class TestNCCLErrorStrategy:
    """Tests for NCCLErrorRetryStrategy detection and node extraction."""

    def test_should_retry_on_nccl_error(self):
        strategy = NCCLErrorRetryStrategy()
        event = make_nccl_error_event()
        assert strategy.should_retry(event) is True

    def test_should_retry_on_cuda_error(self):
        strategy = NCCLErrorRetryStrategy()
        event = make_cuda_error_event()
        assert strategy.should_retry(event) is True

    def test_extract_node_from_json_payload(self):
        strategy = NCCLErrorRetryStrategy()
        event = make_nccl_error_event(node_name="gpu-bad-1")
        nodes = strategy.extract_nodes_to_avoid(event)
        assert nodes == {"gpu-bad-1"}

    def test_should_not_retry_on_non_matching_event(self):
        strategy = NCCLErrorRetryStrategy()
        event = make_non_retryable_event()
        assert strategy.should_retry(event) is False
