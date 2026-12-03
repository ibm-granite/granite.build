# SPDX-License-Identifier: Apache-2.0

"""Node failure events reach node-failure storage, through NodeHealthTracker and RetryHandler.

Two layers, on top of the strategy tests in test_node_failure_strategies.py
(whose event factories these reuse):

1. Tracker → Storage: record_failure() persists the failure.
2. RetryHandler → Storage: a simulated K8s failure event flows through the retry
   pipeline into storage, and a non-retryable one does not.

The bodies are mixins that run on SQLite (Test*), and on the local test
PostgreSQL when it is set up (Test*Postgres, ``make postgres-setup``).
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from integration.standalone.node_health.test_node_failure_strategies import (
    make_nccl_error_event,
    make_non_retryable_event,
    make_pod_eviction_event,
    make_unhealthy_mount_event,
)
from libgbtest.local_postgres import LOCAL_POSTGRES_TEST_MARKS
from libgbtest.storage.postgres_storage import PostgresStorageTestMixin
from libgbtest.utils import AbstractSingletonStorageUsingTest

from gbserver.resilience.node_health_tracker import NodeHealthTracker
from gbserver.resilience.retry_handler import RetryHandler
from gbserver.resilience.strategies import (
    NCCLErrorRetryStrategy,
    PodEvictionRetryStrategy,
    UnhealthyInsufficientPodsRetryStrategy,
)
from gbserver.storage.sqlite.storage_factory import SqliteStorageFactory

pytestmark = pytest.mark.standalone


# ── Tracker → Storage ───────────────────────────────────────────────


@pytest.mark.asyncio
class TrackerStorageTests(AbstractSingletonStorageUsingTest):
    """NodeHealthTracker.record_failure() persists to node-failure storage (mixin)."""

    @classmethod
    def _get_storage_factory(cls):
        return SqliteStorageFactory()

    @pytest_asyncio.fixture(autouse=True)
    async def _tracker(self):
        """Create a NodeHealthTracker wired to the test's node-failure storage."""
        storage = self.storage.node_failure_storage
        self._tracker_instance = NodeHealthTracker(
            metrics_client=MagicMock(),
            alert_threshold=5,
            alert_window_minutes=30,
            node_failure_storage=storage,
        )
        await self._tracker_instance.start()
        yield
        await self._tracker_instance.stop()

    async def test_record_unhealthy_mount_failure(self):
        await self._tracker_instance.record_failure(
            node_name="worker-node-1",
            build_id="build-100",
            launch_id="launch-100",
            failure_type="UnhealthyInsufficientPodsRetryStrategy",
            retry_count=0,
            metadata={
                "strategy": "UnhealthyInsufficientPodsRetryStrategy",
                "event_type": "message_event",
            },
            namespace="test-ns",
            cluster="test-cluster",
        )

        results = self.storage.node_failure_storage.get_by_where(
            {"node_name": "worker-node-1"}
        )
        assert len(results) == 1
        stored = results[0]
        assert stored.node_name == "worker-node-1"
        assert stored.build_id == "build-100"
        assert stored.launch_id == "launch-100"
        assert stored.failure_type == "UnhealthyInsufficientPodsRetryStrategy"
        assert stored.retry_count == 0
        assert stored.metadata["strategy"] == "UnhealthyInsufficientPodsRetryStrategy"
        assert stored.metadata["namespace"] == "test-ns"
        assert stored.metadata["cluster"] == "test-cluster"
        assert stored.resolved is False

    async def test_record_pod_eviction_failure(self):
        await self._tracker_instance.record_failure(
            node_name="worker-node-2",
            build_id="build-200",
            launch_id="launch-200",
            failure_type="PodEvictionRetryStrategy",
            retry_count=1,
            metadata={
                "strategy": "PodEvictionRetryStrategy",
                "event_type": "message_event",
            },
        )

        results = self.storage.node_failure_storage.get_by_where(
            {"node_name": "worker-node-2"}
        )
        assert len(results) == 1
        stored = results[0]
        assert stored.failure_type == "PodEvictionRetryStrategy"
        assert stored.retry_count == 1

    async def test_record_nccl_error_failure(self):
        await self._tracker_instance.record_failure(
            node_name="gpu-node-1",
            build_id="build-300",
            launch_id="launch-300",
            failure_type="NCCLErrorRetryStrategy",
            retry_count=0,
            metadata={
                "strategy": "NCCLErrorRetryStrategy",
                "event_type": "message_event",
            },
        )

        results = self.storage.node_failure_storage.get_by_where(
            {"node_name": "gpu-node-1"}
        )
        assert len(results) == 1
        assert results[0].failure_type == "NCCLErrorRetryStrategy"

    async def test_multi_failure_same_node(self):
        for i in range(3):
            await self._tracker_instance.record_failure(
                node_name="flaky-node",
                build_id=f"build-{400 + i}",
                launch_id=f"launch-{400 + i}",
                failure_type="UnhealthyInsufficientPodsRetryStrategy",
                retry_count=i,
            )

        results = self.storage.node_failure_storage.get_by_where(
            {"node_name": "flaky-node"}
        )
        assert len(results) == 3
        build_ids = {r.build_id for r in results}
        assert build_ids == {"build-400", "build-401", "build-402"}


# ── RetryHandler → Storage Integration Tests ───────────────


@pytest.mark.asyncio
class RetryHandlerStorageTests(AbstractSingletonStorageUsingTest):
    """RetryHandler flows simulated K8s failure events to storage (mixin)."""

    @classmethod
    def _get_storage_factory(cls):
        return SqliteStorageFactory()

    @pytest_asyncio.fixture(autouse=True)
    async def _tracker(self):
        """Create a NodeHealthTracker wired to the test's node-failure storage."""
        storage = self.storage.node_failure_storage
        self._tracker_instance = NodeHealthTracker(
            metrics_client=MagicMock(),
            alert_threshold=5,
            alert_window_minutes=30,
            node_failure_storage=storage,
        )
        await self._tracker_instance.start()
        yield
        await self._tracker_instance.stop()

    def _make_mock_env(self, namespace="prod-ns", cluster="prod-cluster"):
        mock_env = MagicMock()
        mock_env.retry_workload = AsyncMock()
        mock_env.namespace = namespace
        mock_env.kube_context = cluster
        return mock_env

    async def test_unhealthy_mount_event_persisted(self):
        mock_env = self._make_mock_env(namespace="prod-ns", cluster="prod-cluster")
        handler = RetryHandler(
            launch_id="launch-rh-1",
            downstream_queue=asyncio.Queue(),
            environment=mock_env,
            max_retries=3,
            strategies=[
                UnhealthyInsufficientPodsRetryStrategy(object_types=["AppWrapper"])
            ],
            node_health_tracker=self._tracker_instance,
            build_id="build-rh-1",
        )

        event = make_unhealthy_mount_event(
            node_name="bad-mount-node", pod_name="pod-rh-1", build_id="build-rh-1"
        )
        retry_triggered = await handler._evaluate_and_retry(event)

        assert retry_triggered is True
        mock_env.retry_workload.assert_awaited_once()

        results = self.storage.node_failure_storage.get_by_where(
            {"node_name": "bad-mount-node"}
        )
        assert len(results) == 1
        stored = results[0]
        assert stored.build_id == "build-rh-1"
        assert stored.launch_id == "launch-rh-1"
        assert stored.failure_type == "UnhealthyInsufficientPodsRetryStrategy"
        assert stored.metadata["namespace"] == "prod-ns"
        assert stored.metadata["cluster"] == "prod-cluster"

    async def test_pod_eviction_event_persisted(self):
        mock_env = self._make_mock_env(
            namespace="staging-ns", cluster="staging-cluster"
        )
        handler = RetryHandler(
            launch_id="launch-rh-2",
            downstream_queue=asyncio.Queue(),
            environment=mock_env,
            max_retries=3,
            strategies=[
                PodEvictionRetryStrategy(
                    object_types=["AppWrapper"], avoid_eviction_nodes=True
                )
            ],
            node_health_tracker=self._tracker_instance,
            build_id="build-rh-2",
        )

        event = make_pod_eviction_event(
            node_name="evict-node", pod_name="pod-rh-2", build_id="build-rh-2"
        )
        retry_triggered = await handler._evaluate_and_retry(event)

        assert retry_triggered is True

        results = self.storage.node_failure_storage.get_by_where(
            {"node_name": "evict-node"}
        )
        assert len(results) == 1
        assert results[0].failure_type == "PodEvictionRetryStrategy"

    async def test_nccl_error_event_persisted(self):
        mock_env = self._make_mock_env(namespace="gpu-ns", cluster="gpu-cluster")
        handler = RetryHandler(
            launch_id="launch-rh-3",
            downstream_queue=asyncio.Queue(),
            environment=mock_env,
            max_retries=3,
            strategies=[NCCLErrorRetryStrategy()],
            node_health_tracker=self._tracker_instance,
            build_id="build-rh-3",
        )

        event = make_nccl_error_event(node_name="gpu-bad-node", build_id="build-rh-3")
        retry_triggered = await handler._evaluate_and_retry(event)

        assert retry_triggered is True

        results = self.storage.node_failure_storage.get_by_where(
            {"node_name": "gpu-bad-node"}
        )
        assert len(results) == 1
        stored = results[0]
        assert stored.failure_type == "NCCLErrorRetryStrategy"
        assert stored.metadata["namespace"] == "gpu-ns"

    async def test_non_retryable_event_not_persisted(self):
        mock_env = self._make_mock_env(namespace="test-ns", cluster="test-cluster")
        handler = RetryHandler(
            launch_id="launch-rh-4",
            downstream_queue=asyncio.Queue(),
            environment=mock_env,
            max_retries=3,
            node_health_tracker=self._tracker_instance,
            build_id="build-rh-4",
        )

        event = make_non_retryable_event(build_id="build-rh-4")
        retry_triggered = await handler._evaluate_and_retry(event)

        assert retry_triggered is False
        mock_env.retry_workload.assert_not_awaited()

        # Nothing should be persisted
        results = self.storage.node_failure_storage.get_by_where({})
        assert len(results) == 0


class TestTrackerStorage(TrackerStorageTests):
    """On SQLite: no database server needed."""


class TestTrackerStoragePostgres(PostgresStorageTestMixin, TrackerStorageTests):
    """On the local test PostgreSQL; skipped without it."""

    pytestmark = LOCAL_POSTGRES_TEST_MARKS


class TestRetryHandlerStorage(RetryHandlerStorageTests):
    """On SQLite: no database server needed."""


class TestRetryHandlerStoragePostgres(
    PostgresStorageTestMixin, RetryHandlerStorageTests
):
    """On the local test PostgreSQL; skipped without it."""

    pytestmark = LOCAL_POSTGRES_TEST_MARKS
