#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""
The environment where the workloads run.
"""

import asyncio
import glob
import hashlib
import importlib
import inspect
import json
import os
import re
import tempfile
import threading
import traceback
from abc import ABC, abstractmethod
from asyncio import Event, Queue, StreamReader, Task, TaskGroup
from asyncio.subprocess import Process
from contextlib import asynccontextmanager
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    List,
    Mapping,
    Optional,
    Self,
    Set,
    Tuple,
    Type,
    Union,
)

if TYPE_CHECKING:
    from gbserver.resilience.retry_handler import RetryHandler, RetryStrategy
    from gbserver.types.stepconfig import StepEnvironmentTypeConfig

from pydantic import Field

from gbcommon.types.testing import (
    get_exported_gbtest_env_vars,
    is_failure_simulated,
)
from gbcommon.uri.file import absolutize_file_uri
from gbcommon.uri.uri import URI, RemovedURIScheme
from gbserver.asset.asset import Asset
from gbserver.asset.assetstore import Assetstore
from gbserver.messaging.messaging_base import MessagingBase
from gbserver.types.artifact import ArtifactType
from gbserver.types.buildconfig import BuildTargetOutputConfig, BuildTargetStepConfig
from gbserver.types.buildevent import (
    ArtifactEventPayload,
    ArtifactPushedEventPayload,
    BuildEvent,
    BuildEventMessagePayload,
    BuildEventStatusPayload,
    BuildEventType,
    CreatedArtifactEventPayload,
    EntityRunMetadata,
    EventPayload,
)
from gbserver.types.config import Config
from gbserver.types.constants import (
    FULL_CONFIG_RUN_METADATA_KEY,
    GBSERVER_ENABLE_STEP_RETRY,
    UNIQUE_HASH_KEY,
)
from gbserver.types.environment.environment import (
    EnvironmentVariableConfig,
    StepConfigSection,
)
from gbserver.types.environmentconfig import (
    ENVIRONMENT_FILENAME,
    AssetStoreEnvironmentConfig,
    EnvironmentConfig,
    StoreLoad,
    StorePush,
)
from gbserver.types.status import Status
from gbserver.utils.logger import get_logger
from gbserver.utils.template import fill_template
from gbserver.utils.utils import get_uuid

logger = get_logger(__name__)

BINDING_KEY = "binding"

# Standard env vars injected into EVERY launched step, keyed by the run_metadata
# field they read. Add a line here (e.g. "GB_TARGETRUN_ID": "targetrun_id") to
# roll a var out to all environments at once. Each is emitted only when its
# run_metadata value is non-empty, and str-coerced. Subclass launch methods
# obtain these (and their own env) via Environment.get_launch_env_vars().
STANDARD_STEP_ENV_FROM_RUN_METADATA: Dict[str, str] = {
    "GB_BUILD_ID": "build_id",
}

# ANSI escape sequences (colour codes, cursor moves, etc.). Some environments'
# retrieved logs colourise their line prefixes — SkyPilot, for example, wraps its
# `(name, pid=N)` worker prefix in a cyan SGR sequence (`\x1b[36m(...)\x1b[0m`).
# Left in place these would (a) defeat a `^`-anchored line_regex, since the line no
# longer starts with the marker, and (b) leak into a captured field value (e.g. a
# trailing reset folded onto a commit hash). We strip them once, centrally, in
# get_events_from_log_line so every monitor sees clean text and no per-environment
# regex has to account for ANSI — the handling is uniform across all environments.
# Pattern covers both CSI sequences (`\x1b[...<final>`) and two-char escapes.
_ANSI_ESCAPE_RE = re.compile(r"\x1b(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")


def _strip_ansi(text: str) -> str:
    """Remove ANSI escape sequences (colour codes, cursor moves) from a log line.

    :param text: a raw log line that may carry terminal escape sequences.
    :returns: the line with all ANSI escape sequences removed.
    """
    return _ANSI_ESCAPE_RE.sub("", text)


class EventFieldRegexLogParserConfig(Config):
    """Details of a single field in the event payload."""

    field_name: str
    field_value_template: Optional[str] = None
    field_regex: Optional[str] = None
    is_json: Optional[bool] = False
    is_data: Optional[bool] = False
    # Private fields
    _field_pattern: Optional[re.Pattern] = None


class EventLogLineParserConfig(Config):
    """Details on constructing the event payload from the log line."""

    event_type: str = Field(
        ..., description="Event type generated after parsing log line"
    )
    line_regex: str = Field(
        ..., description="Primary regex pattern for extracting text of interest"
    )
    is_json: Optional[bool] = False
    event_fields: List[EventFieldRegexLogParserConfig] = Field(
        default_factory=list,
        description="List of field names and associated regex patterns for further extracting data",
    )
    # Private fields
    _line_pattern: Optional[re.Pattern] = None

    def __init__(self: Self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.compile()

    def compile(self: Self) -> None:
        """Compile the regexes to make sure they are valid"""
        self._line_pattern = re.compile(self.line_regex)
        for event_field in self.event_fields:
            if event_field.field_regex is not None:
                event_field._field_pattern = re.compile(event_field.field_regex)
            else:
                event_field._field_pattern = None


class UnknownEnvironmentType(Exception):
    """Unknown Environment Type exception"""


class RetryArtifactFilterQueue(asyncio.Queue):
    """An asyncio.Queue proxy that filters NEWARTIFACT events in real-time.

    Wraps an outer event_q and forwards events to it as they are put(),
    applying retry_transparently dedup logic inline with no post-iteration drain.

    - ``retry_transparently=True`` (default): deduplicate NEWARTIFACT events by
      the basename of the binding path across all retry iterations; first occurrence
      is forwarded, duplicates are dropped.
    - ``retry_transparently=False``: all events are forwarded without filtering.

    Usage::

        filtering_q = RetryArtifactFilterQueue(event_q=event_q, retry_transparently=retry_transparently)
        while True:
            logfile_monitor = LogFileMonitor(..., event_queue=filtering_q, ...)
            await asyncio.gather(job_monitor.monitor(), logfile_monitor.monitor())
            if retry_complete_event.is_set():
                ...
                continue
            break
    """

    def __init__(self, event_q: Optional[Queue], retry_transparently: bool) -> None:
        super().__init__()
        self._event_q = event_q
        self.retry_transparently = retry_transparently
        self._seen: Set[str] = set()

    def _should_forward(self, ev: Any) -> bool:
        if not self.retry_transparently:
            return True
        if ev.type == BuildEventType.NEWARTIFACT_IN_ENVIRONMENT_EVENT:
            payload = ev.payload
            if isinstance(payload, ArtifactEventPayload):
                binding_path = (payload.binding or {}).get("path", "")
                dedup_key = os.path.basename(binding_path) if binding_path else ""
                if dedup_key and dedup_key in self._seen:
                    logger.info(
                        "Skipping duplicate NEWARTIFACT for binding path basename %s "
                        "(already seen in a previous try)",
                        dedup_key,
                    )
                    return False
                if dedup_key:
                    self._seen.add(dedup_key)
        return True

    async def put(self, item: Any) -> None:  # type: ignore[override]
        if self._should_forward(item) and self._event_q is not None:
            await self._event_q.put(item)

    def put_nowait(self, item: Any) -> None:
        if self._should_forward(item) and self._event_q is not None:
            self._event_q.put_nowait(item)


def select_assetstore(
    stores: Mapping[Assetstore, AssetStoreEnvironmentConfig], uri: URI
) -> Tuple[Optional[Assetstore], Optional[AssetStoreEnvironmentConfig]]:
    """Pick the store in ``stores`` whose base_uri/uri_regex matches ``uri`` longest.

    The one routing rule pull/push dispatch (:meth:`Environment._get_storeconfig`)
    and existence checks (:func:`asset_uri_exists`) share.

    :param stores: store -> its environment.yaml entry.
    :param uri: the URI to route.
    :returns: ``(store, entry)``, or ``(None, None)`` when nothing matches.
    """
    longest_match = 0
    chosen: Tuple[Optional[Assetstore], Optional[AssetStoreEnvironmentConfig]] = (
        None,
        None,
    )
    for assetstore, assetstoreenv_config in stores.items():
        curr_len = assetstore.can_handle_len(uri)
        if curr_len > longest_match:
            longest_match = curr_len
            chosen = (assetstore, assetstoreenv_config)
    return chosen


def asset_uri_exists(stores: Mapping[Assetstore, Any], uri: URI) -> bool:
    """Return whether ``uri`` exists, checked by the store ``stores`` route it to.

    Stores whose URIs need store settings to be checked (e.g. S3/COS endpoint and
    credentials, the hf token secret name) answer via ``Assetstore.uri_exists``.
    Falls back to ``uri.exists()`` when no store matches.

    :param stores: an environment's assetstores (store -> entry).
    :param uri: the URI to check.
    :returns: whether it exists.
    """
    assetstore, _ = select_assetstore(stores, uri)
    if assetstore is None:
        return uri.exists()
    return assetstore.uri_exists(uri)


class Environment(ABC):
    """
    An environment where the workloads can run.
    Supports environment setup and teardown (setup id), and cleanup launch and monitor for individual workloads (launch ids).
    Multiple launches can be issued between setup and teardown. 1 or more launchers can be defined
    within this class idendified by a suffix on the launch_SUFFIX/cleanup_SUFFIX.  These suffixes are then referenced
    in the step.yaml file for a given environment in which the step might run.
    1 or more monitor methods can be defined as monitor_SUFFIX() methods.  These suffixes (usually not the same suffixes
    as are using with luanch and cleanup) are then referenced/set in the environment.yaml, corresponding to the
    sub-class implementation of the Environment class, indicating which monitors should run for which launch suffixes.

    Calls to setup_SUFFIX/teardown_SUFFIX are grouped by a common setup id.
    Calls to cleanup_SUFFIX/launch_SUFFIX/monitor_SUFFIX (from targetsteprun) are grouped by a common launch id.
    For a given setup and launch id, there is an enforced synchronization of these methods.

    * setup_xyz(setup_id) called from setup(setupid) is generally the first function called
    * launch_xyz(launch_id) called from launch(launch_id),  will not be called until setup_xyz() has completed.
    launch_xyz() may return before the workload is completed, but should then call release_monitor(launch_id) to
    enable monitoring.  If launch_xyz() throws an exception, monitoring of that launch_id will not be triggered.
    * cleanup_xyz(launch_id) called from cleanup(launch_id), will not be called until launch_xyz() has completed
    * teardown_xyz(setup_id) called from teardown(setupid), will not be called until all setup, launch and cleanup
    calls have been completed.
    * monitor_abc(launch_id) called from monitor(launch_ic), is not called until release_monitor(launch_id) is called,
    usually by launch_xyz(launch_id).

    launch and monitor methods can make use of the event provided by _get_launch_stopped_event(launch_id)
    to signal that the workload running in the launch is completed.  Often there is 1 monitor that simply
    sets this event when workload completion is detected.  launch_xyz() or other monitors can then use this event
    to determine when they should terminate/return.


    """

    # class attributes
    _thread_local = threading.local()
    environment_types: Dict[str, Type[Self]] = {}
    # instance attributes
    __setup_done_events: Dict[str, Event]
    __launch_ready_events: Dict[str, Event]
    __launch_done_events: Dict[str, Event]
    __launch_failed_events: Dict[str, Event]
    __cleanup_done_events: Dict[str, Event]
    pullasset_types: Dict[str, Callable]
    pushasset_types: Dict[str, Callable]
    __launch_stopped_events: Dict[
        str, asyncio.Event
    ]  # stop events to exit monitoring, one per launch_id

    def __init__(
        self: Self,
        event_q: Queue,
        environment_config: Optional[EnvironmentConfig] = None,
        context: Optional[str] = None,
        secrets: Optional[dict] = None,
        environment_asset: Optional[Asset] = None,
        **kwargs,
    ) -> None:
        self.type = self.__class__.__name__
        self.event_q = event_q
        self.config = environment_config
        self.context = context
        self.secrets = secrets
        self.environment_asset = environment_asset
        self.__setup_done_events: Dict[str, Event] = {}
        self.__launch_done_events: Dict[str, Event] = {}
        self.__launch_failed_events: Dict[str, Event] = {}
        self.__launch_ready_events: Dict[str, Event] = {}
        self.__cleanup_done_events: Dict[str, Event] = {}
        self.__teardown_started_events: Dict[str, Event] = {}
        self.setup_ids: Dict[str, list[str]] = {}
        self.__launch_stopped_events: Dict[str, asyncio.Event] = (
            {}
        )  # stop events to exit monitoring, one per launch_id
        self.asset_bindings: Dict[str, Dict] = {}
        self.tasks: List[Task] = []
        self.launch_tasks: List[Task] = []
        self.monitor_tasks: List[Task] = []
        self.setup_tasks: List[Task] = []
        self.teardown_tasks: List[Task] = []
        self.launch_types = self._get_fns_with_prefix(prefix="launch_")
        self.cleanup_types = self._get_fns_with_prefix(prefix="cleanup_")
        self.monitor_types = self._get_fns_with_prefix(prefix="monitor_")
        self.setup_types = self._get_fns_with_prefix(prefix="setup_")
        self.teardown_types = self._get_fns_with_prefix(prefix="teardown_")
        self.pullasset_types = self._get_fns_with_prefix(prefix="pullasset_")
        self.pushasset_types = self._get_fns_with_prefix(prefix="pushasset_")
        self.shared_mem_store: Dict[str, Any] = {}
        self.supported_assetstores: Dict[Assetstore, AssetStoreEnvironmentConfig] = {}
        self._load_assetstores()

    @property
    def environment_dir_uri(self: Self) -> Optional[str]:
        """URI of the directory that contains this env's environment.yaml.

        Used by the SpaceURI resolver, when this env is the active target's
        env, to find its own ``steps/`` (the one next to this
        ``environment.yaml``, which serves only this env) and to enable the
        space-root lookup.  Returned with no trailing slash.  Returns ``None``
        when the env was constructed without an asset (e.g. some unit tests).
        The resolver then skips the space-root lookup, and, since no folder is
        this env's, excludes every env-owned ``steps/`` (one next to an
        ``environment.yaml``): only shared copies and builtins whose
        ``environment_configs`` admit the env's class can match.
        """
        if self.environment_asset is None:
            return None
        uristr = self.environment_asset.uristr
        if not uristr:
            return None
        return uristr.rstrip("/")

    async def retry_workload(
        self: Self,
        launch_id: str,
        nodes_to_avoid: Optional[List[str]] = None,
        retry_count: int = 0,
        **kwargs,
    ) -> None:
        """
        Retry a failed workload with optional node avoidance.

        This method should be implemented by subclasses to provide
        environment-specific retry logic. The default implementation
        does nothing (no retry support).

        Args:
            launch_id: The launch identifier for the workload
            nodes_to_avoid: Optional list of node names to avoid (K8s-specific)
            retry_count: 1-based relaunch attempt number from ``RetryHandler``.
                Environments may use it to disambiguate retries (e.g. SkyPilot
                derives a fresh cluster name per attempt); ignored otherwise.
            **kwargs: Additional environment-specific parameters

        Raises:
            NotImplementedError: If the environment doesn't support retries
        """
        logger.warning(
            "[Environment %s launch_id %s] retry_workload not implemented, no retry will be attempted",
            self.__class__.__name__,
            launch_id,
        )
        raise NotImplementedError(
            f"retry_workload not implemented for {self.__class__.__name__}"
        )

    def _is_retry_enabled_at_environment_level(self: Self) -> bool:
        """Return True when the environment config has not explicitly disabled retry.

        Retry is enabled by default (backwards compatible). It can be turned off
        by setting ``retry.enabled: false`` in the environment YAML.
        """
        if self.config is None:
            return True
        retry_config = self.config.config.get("retry", {})
        return retry_config.get("enabled", True)

    def _get_default_retry_strategies(self: Self) -> List["RetryStrategy"]:
        """Return the built-in retry strategies for this environment type.

        Called by _get_retry_strategies() when the environment YAML does not
        specify an explicit ``retry.strategies`` list. Override in subclasses
        to provide environment-specific defaults.
        """
        return []

    def _get_retry_strategies(self: Self) -> List["RetryStrategy"]:
        """Return active retry strategies, honouring the environment config.

        Resolution order:
        1. If ``retry.enabled: false``, return [].
        2. If ``retry.strategies`` is present in the YAML, build from that list.
        3. Otherwise fall back to ``_get_default_retry_strategies()``.
        """
        if not self._is_retry_enabled_at_environment_level():
            return []
        if self.config is not None:
            retry_config = self.config.config.get("retry", {})
            if "strategies" in retry_config:
                from gbserver.resilience import build_retry_strategies_from_config

                return build_retry_strategies_from_config(
                    config=retry_config["strategies"],
                    object_types=retry_config.get("object_types"),
                )
        return self._get_default_retry_strategies()

    def _get_retry_max_retries(self: Self) -> int:
        """Return the maximum number of retries for this environment.

        Reads ``retry.max_retries`` from the environment config when present,
        falling back to 3. Subclasses do not need to override this unless they
        require a different fallback.
        """
        if self.config is not None:
            return self.config.config.get("retry", {}).get("max_retries", 3)
        return 3

    def _get_retry_test_scenario(self: Self) -> Optional[str]:
        """Return the scenario name used by _inject_event_to_trigger_retry_when_testing.

        Override in subclasses to enable simulated failure injection during testing.
        Returns None (no injection) by default.
        """
        return None

    def _create_retry_handler_for_launch(
        self: Self,
        launch_id: str,
        event_q: asyncio.Queue,
        build_id: Optional[str] = None,
        node_health_tracker=None,
        entityrun_metadata=None,
    ) -> Optional["RetryHandler"]:
        """Create a RetryHandler for a launch using this environment's strategies.

        Returns None when _get_retry_strategies() returns an empty list.
        """
        strategies = self._get_retry_strategies()
        if not strategies:
            return None
        from gbserver.resilience import RetryHandler  # avoid circular import

        max_retries = self._get_retry_max_retries()
        logger.info(
            "[%s launch_id %s] Creating RetryHandler with %d strategies: %s (max_retries=%d)",
            self.__class__.__name__,
            launch_id,
            len(strategies),
            [s.__class__.__name__ for s in strategies],
            max_retries,
        )
        return RetryHandler(
            launch_id=launch_id,
            downstream_queue=event_q,
            environment=self,
            max_retries=max_retries,
            strategies=strategies,
            node_health_tracker=node_health_tracker,
            build_id=build_id or launch_id,
            entityrun_metadata=entityrun_metadata,
        )

    def _get_step_retry_config(
        self: Self,
        launch_params_for_id: dict,
    ) -> tuple[bool, bool]:
        """Resolve the retry config for a step launch.

        ``GBSERVER_ENABLE_STEP_RETRY`` is the global gate: if False, retries are
        disabled immediately regardless of any per-step or per-run config.

        When the gate is open, priority chains are:

          ``enabled``:
            1. build.yaml per-step ``retry_enabled``
            2. step.yaml ``retry_enabled_default``
            3. False (retries disabled unless explicitly configured at step level)

          ``retry_transparently``:
            1. build.yaml per-step ``retry_transparently``
            2. step.yaml ``retry_transparently_default``

        Args:
            launch_params_for_id: The full params dict for this launch_id
                                  (``self._launch_params[launch_id]`` or
                                  ``self._launch_kwargs[launch_id]``).

        Returns:
            ``(enabled, retry_transparently)`` — the resolved retry enabled flag
            and the resolved retry_transparently flag.
        """
        if not GBSERVER_ENABLE_STEP_RETRY:
            return False, False
        # `config` may be absent or explicitly None (e.g. a launch with no step
        # config section); both mean "no per-step config", so coalesce to {}.
        # `.get("config", {})` alone is insufficient — it returns None when the
        # key is present with a None value, which StepConfigSection rejects.
        launch_config = launch_params_for_id.get("config") or {}
        step_config = StepConfigSection.model_validate(launch_config)
        run_retry_transparently = launch_params_for_id.get("retry_transparently")
        if run_retry_transparently is not None:
            retry_transparently = run_retry_transparently
        else:
            retry_transparently = step_config.retry_transparently_default
        run_retry_enabled = launch_params_for_id.get("retry_enabled")
        if run_retry_enabled is not None:
            enabled = run_retry_enabled
        elif step_config.retry_enabled_default is not None:
            enabled = step_config.retry_enabled_default
        else:
            enabled = False
        return enabled, retry_transparently

    @asynccontextmanager
    async def _with_retry_handler(
        self: Self,
        launch_id: str,
        event_q: Optional[asyncio.Queue],
        build_id: Optional[str] = None,
        node_health_tracker=None,
        enabled: bool = True,
        entityrun_metadata=None,
        retry_transparently: Optional[bool] = None,
    ):
        """Async context manager for the full RetryHandler lifecycle.

        Creates the RetryHandler and its ``process_events`` task, yields the queue
        and task for monitors to use, and on exit stops and awaits the task (see
        Yields/Raises).

        Args:
            launch_id: The launch identifier
            event_q: Downstream event queue
            build_id: Build ID for tracking (defaults to launch_id)
            node_health_tracker: Optional node health tracker (K8s-specific)
            enabled: When False, disables retry attempts (max_retries=0) and test event injection,
                     but still detects terminal failures and raises WorkloadFailedException.
            entityrun_metadata: Optional metadata for the entity run (used for retry messages).
            retry_transparently: When not None, wraps event_q in a RetryArtifactFilterQueue
                with this flag before creating the handler. Pass None (default) to skip
                wrapping (e.g. when there are no artifact events to filter).

        Yields:
            tuple[asyncio.Queue, Optional[asyncio.Task]]: ``(monitor_queue, handler_task)``.

            - ``monitor_queue``: the queue every monitor must publish events to. When
              a handler exists it is the handler's wrapper queue (events flow through
              the handler, which evaluates retries and forwards downstream); when no
              handler is created (no retry strategies) it is the downstream ``event_q``
              (or its ``RetryArtifactFilterQueue`` wrapper) directly.
            - ``handler_task``: the ``asyncio.Task`` running ``handler.process_events()``,
              or ``None`` when no handler was created. While the ``async with`` body
              runs, this task completes only by raising ``WorkloadFailedException`` (its
              terminal no-retry verdict); a monitor may race its polling against this
              task to surface that verdict promptly. Do not ``await``/cancel it directly
              — the context manager owns its lifecycle (see Raises).

        Raises:
            WorkloadFailedException: Propagated on ``__aexit__`` from ``await task`` when
                the handler reaches a terminal no-retry verdict. This is the normal way
                a failed workload fails the step, so callers should let it propagate.

        Usage::

            async with self._with_retry_handler(launch_id, event_q, build_id) as (
                monitor_q,
                handler_task,
            ):
                # pass monitor_q to all monitors
        """
        if event_q is None:
            raise ValueError(
                f"_with_retry_handler requires an event queue for launch_id={launch_id}"
            )
        downstream: Optional[asyncio.Queue] = event_q
        if retry_transparently is not None:
            downstream = RetryArtifactFilterQueue(
                event_q=event_q, retry_transparently=retry_transparently
            )
        handler = self._create_retry_handler_for_launch(
            launch_id, downstream, build_id, node_health_tracker, entityrun_metadata  # type: ignore[arg-type]
        )
        if handler is None:
            yield downstream, None
            return
        # When retry is disabled, still create the handler with max_retries=0
        # so that terminal failures (e.g. Failed AppWrapper) are detected and
        # raised as WorkloadFailedException instead of being silently ignored.
        if not enabled:
            handler.max_retries = 0
        task = asyncio.create_task(handler.process_events())
        if enabled:
            await self._inject_event_to_trigger_retry_when_testing(
                handler, self._get_retry_test_scenario()
            )
        try:
            yield handler.get_wrapper_queue(), task
        finally:
            handler.stop()
            await task

    def _dispatch_event(self: Self, event: Event) -> None:
        """Dispatch an event if the event queue exists."""
        if self.event_q is None:
            logger.debug("Environment._dispatch_event no event_q")
            return
        self.event_q.put_nowait(event)

    def _send_message(self: Self, msg: str, **kwargs) -> None:
        """Create and dispatch a MESSAGE_EVENT with the given text.

        Args:
            msg: Human-readable message text to include in the event payload.
            **kwargs: Must contain 'run_metadata' as a dict; if absent or not a
                dict, the message is silently dropped.
        """
        logger.info("msg: %s", msg)
        _run_metadata = kwargs.get("run_metadata", None)
        if not isinstance(_run_metadata, dict):
            return
        run_metadata = EntityRunMetadata.from_dict(_run_metadata)
        event = BuildEvent(
            type=BuildEventType.MESSAGE_EVENT,
            run_metadata=run_metadata,
            payload=BuildEventMessagePayload(msg=msg),
        )
        self._dispatch_event(event=event)

    def _load_assetstores(self: Self) -> None:
        """Load the asset stores specified in the environment.yaml.

        Declared stores are loaded first; then :meth:`_register_default_envstore`
        and :meth:`_register_default_memstore` ensure the ``env://`` (Envstore)
        and ``mem://`` (Memstore) stores are available even when they are not
        declared, so env:// / mem:// input/output work on all backends without an
        ``assetstores`` entry in each ``environment.yaml``. The ``file:``
        (Filestore) store is NOT auto-registered — an environment that supports
        it declares ``space://assetstores/file`` in its ``environment.yaml`` with
        only the modes it implements (e.g. bash: load+push; docker: push only),
        so it never advertises a transfer direction it can't service.
        """
        if self.config is not None and self.config.assetstores is not None:
            for storeenv in self.config.assetstores:
                try:
                    assetstore = Asset.get_assetstore_from_store_uri(
                        store_uri=storeenv.store_uri, context=self.context
                    )
                except RemovedURIScheme as e:
                    # A declared store for a removed scheme (lh://) is skipped, not
                    # fatal, so builds that never touch it keep working.
                    logger.warning("Skipping asset store %s: %s", storeenv.store_uri, e)
                    continue
                self.supported_assetstores[assetstore] = storeenv
        else:
            logger.warning("No asset stores found!")
        # Run after the declared stores so an explicit declaration wins.
        self._register_default_envstore()
        self._register_default_memstore()

    def _register_default_envstore(self: Self) -> None:
        """Ensure the ``env://`` (Envstore) asset store is registered for this env.

        env:// artifacts already live on a filesystem the environment can reach,
        so push/pull are no-ops (see ``pullasset_envstore`` / ``pushasset_envstore``).
        Registering the store implicitly makes env:// universally supported without
        a per-environment ``environment.yaml`` entry. Resolution order:

        1. If an ``environment.yaml`` store already handles ``env://``, do nothing —
           the explicit declaration wins.
        2. Otherwise prefer a space-provided ``space://assetstores/env-local`` store
           if one exists — an optional customization hook that **no shipped space
           defines**, so this is normally a miss.
        3. Fall back to the bundled ``builtins/assetstores/env-local`` default —
           the effective out-of-the-box store.

        Failures are logged and swallowed so a problem loading the store never
        breaks environment construction.
        """
        if any(
            s.config.base_uri and s.config.base_uri.startswith("env://")
            for s in self.supported_assetstores
        ):
            return  # an explicit environment.yaml env:// store takes precedence
        assetstore = self._resolve_env_assetstore()
        if assetstore is None:
            return
        self.supported_assetstores[assetstore] = AssetStoreEnvironmentConfig(
            store_uri="env://",
            pull=[StoreLoad(mode="default")],
            push=[StorePush(mode="default")],
        )

    def _resolve_env_assetstore(self: Self) -> Optional[Assetstore]:
        """Resolve the ``env://`` asset store: optional space store, else bundled default.

        A space *may* define its own ``space://assetstores/env-local`` store to
        override the default, but **no shipped space does** — so in practice this
        falls through to the bundled ``builtins/assetstores/env-local`` default,
        which is the effective out-of-the-box store. The space lookup is a
        best-effort customization hook: an *absent* store (the common, expected
        path) is logged at ``debug``, while a store that is present but *fails to
        load* (malformed yaml/config) is logged at ``warning`` so it is debuggable
        instead of silently masked as absent. Both still fall back to the bundled
        default.

        :returns: The space's ``env-local`` Assetstore if the active space defines
            one, else the bundled ``builtins/assetstores/env-local`` default, or
            ``None`` if neither can be loaded.
        """
        # 1) Prefer a space-provided env-local store if one exists (optional
        #    customization hook; not shipped by default -> normally a miss).
        try:
            return Asset.get_assetstore_from_store_uri(
                store_uri="space://assetstores/env-local", context=self.context
            )
        except Exception as e:
            # Distinguish two failure modes so a real problem isn't masked as a
            # routine miss (both still fall back to the bundled default):
            #  - No space defines env-local: SpaceURI.__new__ can't resolve it and
            #    raises ValueError("Unresolvable space uri ..."). This is the
            #    expected common path -> debug (no log noise on every build).
            #  - A space DOES define env-local but it fails to load (malformed
            #    yaml/config): any other error -> warning, so it's debuggable
            #    rather than silently swallowed.
            if isinstance(e, ValueError) and "Unresolvable space uri" in str(e):
                logger.debug(
                    "no space env-local store (%s); using bundled default env:// store",
                    e,
                )
            else:
                logger.warning(
                    "space env-local store failed to load (%s); using bundled "
                    "default env:// store",
                    e,
                )
        # 2) Fall back to the bundled builtin default.
        try:
            env_store_dir = (
                Path(__file__).parent.parent / "builtins" / "assetstores" / "env-local"
            )
            return Assetstore.load_asset_store(env_store_dir, context=self.context)
        except Exception as e:
            logger.warning("Failed to load bundled default env:// assetstore: %s", e)
            return None

    def _register_default_memstore(self: Self) -> None:
        """Ensure the ``mem://`` (Memstore) asset store is registered for this env.

        A ``mem://`` URI is an opaque key into the build's in-memory
        ``shared_mem_store`` dict: a producer target's binding ``state`` value is
        passed to a consumer verbatim (see ``pullasset_memstore`` /
        ``pushasset_memstore``), so there is no filesystem transfer. Registering
        the store implicitly makes mem:// universally supported without a
        per-environment ``environment.yaml`` entry. Resolution order mirrors
        :meth:`_register_default_envstore`:

        1. If an ``environment.yaml`` store already handles ``mem://``, do nothing —
           the explicit declaration wins.
        2. Otherwise prefer a space-provided ``space://assetstores/mem-local`` store
           if one exists — an optional customization hook that **no shipped space
           defines**, so this is normally a miss.
        3. Fall back to the bundled ``builtins/assetstores/mem-local`` default —
           the effective out-of-the-box store.

        Failures are logged and swallowed so a problem loading the store never
        breaks environment construction.
        """
        if any(
            s.config.base_uri and s.config.base_uri.startswith("mem://")
            for s in self.supported_assetstores
        ):
            return  # an explicit environment.yaml mem:// store takes precedence
        assetstore = self._resolve_mem_assetstore()
        if assetstore is None:
            return
        self.supported_assetstores[assetstore] = AssetStoreEnvironmentConfig(
            store_uri="mem://",
            pull=[StoreLoad(mode="default")],
            push=[StorePush(mode="default")],
        )

    def _resolve_mem_assetstore(self: Self) -> Optional[Assetstore]:
        """Resolve the ``mem://`` asset store: optional space store, else bundled default.

        A space *may* define its own ``space://assetstores/mem-local`` store to
        override the default, but **no shipped space does** — so in practice this
        falls through to the bundled ``builtins/assetstores/mem-local`` default,
        which is the effective out-of-the-box store. The space lookup is a
        best-effort customization hook: an *absent* store (the common, expected
        path) is logged at ``debug``, while a store that is present but *fails to
        load* (malformed yaml/config) is logged at ``warning`` so it is debuggable
        instead of silently masked as absent. Both still fall back to the bundled
        default.

        :returns: The space's ``mem-local`` Assetstore if the active space defines
            one, else the bundled ``builtins/assetstores/mem-local`` default, or
            ``None`` if neither can be loaded.
        """
        # 1) Prefer a space-provided mem-local store if one exists (optional
        #    customization hook; not shipped by default -> normally a miss).
        try:
            return Asset.get_assetstore_from_store_uri(
                store_uri="space://assetstores/mem-local", context=self.context
            )
        except Exception as e:
            # Distinguish two failure modes so a real problem isn't masked as a
            # routine miss (both still fall back to the bundled default):
            #  - No space defines mem-local: SpaceURI.__new__ can't resolve it and
            #    raises ValueError("Unresolvable space uri ..."). This is the
            #    expected common path -> debug (no log noise on every build).
            #  - A space DOES define mem-local but it fails to load (malformed
            #    yaml/config): any other error -> warning, so it's debuggable
            #    rather than silently swallowed.
            if isinstance(e, ValueError) and "Unresolvable space uri" in str(e):
                logger.debug(
                    "no space mem-local store (%s); using bundled default mem:// store",
                    e,
                )
            else:
                logger.warning(
                    "space mem-local store failed to load (%s); using bundled "
                    "default mem:// store",
                    e,
                )
        # 2) Fall back to the bundled builtin default.
        try:
            mem_store_dir = (
                Path(__file__).parent.parent / "builtins" / "assetstores" / "mem-local"
            )
            return Assetstore.load_asset_store(mem_store_dir, context=self.context)
        except Exception as e:
            logger.warning("Failed to load bundled default mem:// assetstore: %s", e)
            return None

    @classmethod
    def load_environment_config(
        cls: Type[Self],
        environment_uri: str,
        context: Optional[str] = None,
        force_fetch: bool = False,
    ) -> Tuple[EnvironmentConfig, Asset]:
        """Sync the environment asset and parse its environment.yaml.

        Returns the parsed EnvironmentConfig plus the synced Asset.
        Shared by get_environment (buildwatcher) and the build-files REST API,
        which only needs the parsed config and not a constructed Environment.
        """
        if not hasattr(cls._thread_local, "environmentcache_dir"):
            cls._thread_local.environmentcache_dir = Path(tempfile.mkdtemp())
        environment_asset = Asset(environment_uri, context=context)
        th_env_dir = cls._thread_local.environmentcache_dir
        assert isinstance(th_env_dir, Path)
        environmentasset_dir = th_env_dir / environment_asset.urihash()
        environment_asset.sync(dest=environmentasset_dir, force=force_fetch)
        files = glob.glob(
            str(environmentasset_dir / "**" / ENVIRONMENT_FILENAME), recursive=True
        )
        if len(files) == 0:
            raise UnknownEnvironmentType(
                f"{ENVIRONMENT_FILENAME} not found in {environmentasset_dir}"
            )
        env_yaml_path = Path(files[0])
        if len(files) > 1:
            logger.warning(
                "more than one %s found, using %s", ENVIRONMENT_FILENAME, env_yaml_path
            )
        environment_config = EnvironmentConfig.from_yaml(env_yaml_path, context=context)
        return environment_config, environment_asset

    @classmethod
    def get_environment(
        cls: Type[Self],
        environment_uri: str,
        event_q: Queue,
        context: Optional[str] = None,
        secrets: Optional[dict] = None,
        force_fetch: bool = False,
    ) -> Self:
        """Resolve environment uri to environment"""
        if not hasattr(cls._thread_local, "environments"):
            cls._thread_local.environments = {}
        if not hasattr(cls._thread_local, "asset_events"):
            cls._thread_local.asset_events = {}  # URI to event map
        if environment_uri in cls._thread_local.environments:
            return cls._thread_local.environments[environment_uri]
        environment_config, environment_asset = cls.load_environment_config(
            environment_uri, context=context, force_fetch=force_fetch
        )
        # Set environment_uri again after any templates get filled
        environment_uri = environment_asset.uristr
        if (
            environment_config.type is None
            or environment_config.type == ""
            or environment_config.type not in cls.environment_types
        ):
            raise UnknownEnvironmentType(
                f"Environment Type `{environment_config.type}` from {environment_uri} is unknown"
            )
        env_class = cls.environment_types[environment_config.type]
        env = env_class(
            event_q=event_q,
            environment_config=environment_config,
            context=context,
            secrets=secrets,
            environment_asset=environment_asset,
        )
        cls._thread_local.environments[environment_uri] = env
        return env

    def __cancel_monitoring(self, launch_id: str):
        """Tells monitors that launch has stopped and they should not proceed."""
        self._get_launch_stopped_event(launch_id).set()

    def get_launch_env_vars(
        self: Self,
        run_metadata: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> Dict[str, str]:
        """Compose the full env dict to inject into a launched step.

        This is the **single, non-overridden** strategy every environment uses:
        precedence, least-privilege secret resolution, and the ``LLMB_``->``GB_``
        aliasing are therefore uniform. Each environment contributes only two
        small data-producing hooks — :meth:`_declared_secret_mappings` and
        :meth:`_launch_env_layers` — never its own version of this method.

        Layers are applied lowest to highest (a later layer overrides an earlier
        one of the same name):

        1. **Declared secrets** (lowest) — the mappings from
           :meth:`_declared_secret_mappings`, resolved once against
           ``self.secrets`` via :meth:`_resolve_declared_secret_env_vars`
           (validated, least-privilege: only the secrets a step declares). This
           covers every environment that injects secret *values*; K8s inherits
           the empty default because it emits ``secretKeyRef`` *names* for the
           kubelet to mount rather than resolving values here.
        2. **Environment layers** (mid) — the dicts from
           :meth:`_launch_env_layers`, applied in the returned order (e.g.
           launcher ``envs``, ``config`` env overrides, built-in
           ``LLMB_*``/``GB_*`` launcher vars).
        3. **Standard cross-environment set** (highest, always applied) — the
           ``GBTEST_`` test-control vars from the server's own environment
           (e.g. GBTEST_MOCK_HF, forwarded so a step in a detached env mocks the
           same HF ops the server would) plus the run_metadata-derived standard
           vars (currently GB_BUILD_ID; see STANDARD_STEP_ENV_FROM_RUN_METADATA).
           It is applied last so it wins over any config/secret/launcher value
           of the same name.

        Aliasing runs unconditionally as the final step: it is a no-op unless a
        layer produced an ``LLMB_``-prefixed var, so environments that emit no
        legacy names (e.g. K8s) are unaffected. Called with only ``run_metadata``
        (both hooks returning empty) it yields exactly the standard set — the
        shape environments that build their env elsewhere (e.g. K8s
        ``--set-string`` values) rely on.

        :param run_metadata: the launch's run_metadata dict; source of the
            run_metadata-derived standard values, and forwarded to both hooks.
            May be None/empty, in which case no run_metadata-derived vars are
            emitted.
        :param kwargs: launch-time context (e.g. ``config``, ``launcher_config``,
            ``launch_id``); forwarded verbatim, alongside ``run_metadata``, to
            both hooks so each environment can pluck what it needs.
        :returns: a ``{name: str_value}`` dict; each run_metadata-derived var is
            included only when its value is truthy, coerced with ``str()``.
        :raises ValueError: if a declared-secret mapping omits ``env_name`` or
            names a secret absent from ``self.secrets`` (secret values are never
            included in the message).
        """
        hook_kwargs = {"run_metadata": run_metadata, **kwargs}
        env: Dict[str, str] = {}
        # (lowest) Declared secrets, resolved once and validated.
        mappings = self._declared_secret_mappings(**hook_kwargs)
        if mappings:
            env.update(self._resolve_declared_secret_env_vars(mappings, self.secrets))
        # (mid) Environment layers, applied low->high in the returned order.
        for layer in self._launch_env_layers(**hook_kwargs):
            env.update(layer)
        # (highest) Standard cross-environment set: GBTEST_ vars then
        # run_metadata-derived vars (e.g. GB_BUILD_ID). Applied last so it wins.
        env.update(get_exported_gbtest_env_vars())
        rm = run_metadata or {}
        for env_name, meta_key in STANDARD_STEP_ENV_FROM_RUN_METADATA.items():
            if rm.get(meta_key):
                env[env_name] = str(rm[meta_key])
        # Mirror legacy LLMB_* launcher vars onto GB_* twins as the final step.
        return self._add_gb_aliases(env)

    def _declared_secret_mappings(
        self: Self, **kwargs: Any
    ) -> List[EnvironmentVariableConfig]:
        """Declared secret->env-var mappings for this launch (composer hook).

        The lowest layer of :meth:`get_launch_env_vars`. Environments that
        inject secret *values* (LSF, SkyPilot, Docker) override this to parse
        their own ``config.<env>.secrets`` allow-list; the base returns none, so
        value-less environments (K8s emits ``secretKeyRef`` names; Bash/RunPod
        inject no declared secrets) inherit it unchanged.

        :param kwargs: the launch context (``run_metadata`` plus whatever the
            caller passed, e.g. ``config``); each override plucks what it needs.
        :returns: the declared ``EnvironmentVariableConfig`` mappings; empty by
            default.
        """
        return []

    def _launch_env_layers(self: Self, **kwargs: Any) -> List[Dict[str, str]]:
        """Environment-specific env layers for this launch (composer hook).

        The mid layers of :meth:`get_launch_env_vars`, applied lowest-to-highest
        in the returned order (above declared secrets, below the standard set).
        Environments override this to contribute launcher ``env``/``envs``,
        config env overrides, and their built-in ``LLMB_*``/``GB_*`` launcher
        vars; the base returns none.

        :param kwargs: the launch context (``run_metadata`` plus whatever the
            caller passed, e.g. ``launcher_config``, ``launch_id``); each
            override plucks what it needs.
        :returns: the env dicts to layer in, lowest-to-highest; empty by default.
        """
        return []

    @staticmethod
    def _add_gb_aliases(env: Dict[str, str]) -> Dict[str, str]:
        """Add a ``GB_``-prefixed twin for every ``LLMB_``-prefixed var.

        Launcher-injected env vars are standardized on the ``GB_`` prefix, but
        the legacy ``LLMB_`` names are kept for backwards compatibility with
        existing/external step implementations that read them. Subclass
        ``get_launch_env_vars`` overrides call this as their final step so every
        ``LLMB_<X>`` they set gains a ``GB_<X>`` twin with the same value.

        Uses ``setdefault`` so an already-present ``GB_`` key is never
        overwritten — the authoritative standard set (e.g. ``GB_BUILD_ID`` from
        ``STANDARD_STEP_ENV_FROM_RUN_METADATA``) always wins over a twin.

        :param env: the assembled launch-env dict; mutated in place.
        :returns: the same dict, with ``GB_`` twins added.
        """
        # NOTE: Lsf._get_secret_env_keys mirrors this LLMB_->GB_ transform to keep
        # the GB_ twin of a user-named secret masked in redaction; keep them in sync.
        for name, value in list(env.items()):
            if name.startswith("LLMB_"):
                env.setdefault("GB_" + name[len("LLMB_") :], value)
        return env

    @staticmethod
    def _require_declared_env_name(env_name: Optional[str]) -> str:
        """Validate a declared secret mapping carries an ``env_name``; return it.

        The single validation point shared by every environment's secret
        handling, so a malformed ``secret_names_to_use_as_env_variable`` entry
        fails identically on all backends (LSF/SkyPilot resolution and K8s
        ``secretKeyRef`` generation) rather than diverging.

        :param env_name: the mapping's ``env_name`` field (may be ``None``).
        :returns: the validated, non-empty ``env_name``.
        :raises ValueError: if ``env_name`` is missing/empty (a config error
            surfaced at launch time; no secret values are involved).
        """
        if not env_name:
            raise ValueError(
                "secret_names_to_use_as_env_variable entry is missing 'env_name'"
            )
        return env_name

    @staticmethod
    def _resolve_declared_secret_env_vars(
        mappings: List[EnvironmentVariableConfig],
        secrets: Optional[Dict[str, str]],
    ) -> Dict[str, str]:
        """Resolve declared secret->env-var mappings against a secret bag.

        The shared, least-privilege path every environment uses to hand a step
        *only* the secrets it explicitly declares (its
        ``secret_names_to_use_as_env_variable``), rather than exposing the whole
        secret bag. Each mapping names the env var to expose (``env_name``) and
        the secret to read (``secret_name``, defaulting to ``env_name`` for the
        common case where they match).

        :param mappings: the step's declared secret-to-env-var mappings.
        :param secrets: the resolved secret bag (merged space + user secrets).
        :returns: a ``{env_name: secret_value}`` dict for the declared mappings.
        :raises ValueError: if a mapping omits ``env_name`` or a declared secret
            is absent from ``secrets`` (a config error surfaced at launch time;
            secret *values* are never included in the message).
        """
        secrets = secrets or {}
        resolved: Dict[str, str] = {}
        for mapping in mappings:
            env_name = Environment._require_declared_env_name(mapping.env_name)
            secret_name = mapping.secret_name or env_name
            if secret_name not in secrets:
                raise ValueError(
                    f"declared secret '{secret_name}' for env var '{env_name}' "
                    f"was not found among the {len(secrets)} available secret(s)"
                )
            resolved[env_name] = secrets[secret_name]
        return resolved

    def get_launch_secret_values(self: Self, launch_id: str) -> List[str]:
        """Values of the secrets a launch declared, for redacting its log output.

        Resolves the launch's :meth:`_declared_secret_mappings` (from the kwargs
        the environment stashed in ``_launch_kwargs`` at launch) against
        ``self.secrets``. Used to mask those exact values in a failure log tail
        (:func:`gbserver.utils.redaction.sanitize_log_tail`). Never raises: a
        launch it can't resolve yields ``[]`` and the pattern-based redaction
        still applies.

        :param launch_id: the launch whose declared secrets to look up.
        :returns: the declared secret values (possibly empty).
        """
        launch_kwargs = getattr(self, "_launch_kwargs", {}).get(launch_id) or {}
        try:
            mappings = self._declared_secret_mappings(**launch_kwargs)
            resolved = self._resolve_declared_secret_env_vars(mappings, self.secrets)
        except Exception as e:  # pylint: disable=broad-except
            logger.debug("no declared secrets to redact for %s: %s", launch_id, e)
            return []
        return [v for v in resolved.values() if v]

    @staticmethod
    def _declared_secret_env_key_names(
        mappings: List[EnvironmentVariableConfig],
    ) -> Set[str]:
        """Env-var names to mask in redacted logs for declared secret mappings.

        Includes every declared ``env_name`` plus, for any declared with the
        legacy ``LLMB_`` prefix, the ``GB_``-prefixed twin ``_add_gb_aliases``
        mints — so the twin's value is masked by name too. Keep this transform
        in sync with ``_add_gb_aliases``.

        :param mappings: the step's declared secret-to-env-var mappings.
        :returns: the set of env-var names (declared + ``GB_`` twins) to redact.
        """
        declared = {m.env_name for m in mappings if m.env_name}
        twins = {
            "GB_" + name[len("LLMB_") :]
            for name in declared
            if name.startswith("LLMB_")
        }
        return declared | twins

    def validate_launch_config(  # pylint: disable=unused-argument
        self: Self,
        step_env_config: "StepEnvironmentTypeConfig",
        launcher_config: Dict,
        config: Dict,
    ) -> None:
        """Check a step's filled launch configs at step creation.

        ``TargetStepRun.__init__`` calls this right after the strict launcher
        fill, so an error fails the step "on creation", before anything is
        launched or provisioned. An environment that resolves launch settings a
        step can constrain overrides it; this default refuses the constraint
        rather than ignore it.

        :param step_env_config: The step's environment config for this env.
        :param launcher_config: The filled launcher block ``config``.
        :param config: The filled step config (step and build layers).
        :raises ValueError: If the step sets ``single_node``, which this
            environment does not enforce.
        """
        if getattr(step_env_config, "single_node", False):
            raise ValueError(
                f"The step sets single_node, but the {self.type} environment does "
                "not enforce it; only the SkyPilot environments do."
            )

    def launch(
        self: Self,
        launcher_type: str,
        setup_ids: list[str],
        task_group: Optional[TaskGroup],
        **kwargs,
    ) -> Task:
        """Launch the workload in the environment."""
        if task_group is None:
            task_group = asyncio.TaskGroup()
        launch_id = get_uuid()
        self.setup_ids[launch_id] = setup_ids  # Made available for retries
        self._get_launch_ready_event(launch_id)  # Preload this

        async def launch_helper():
            # Let the monitor know it can proceed.
            launch_done_event = self.__get_launch_done_event(launch_id)
            if not self.__any_events_set_from_dict(
                setup_ids, self.__teardown_started_events
            ):
                try:
                    await self.launch_types[launcher_type](self, launch_id, **kwargs)
                except Exception as e:
                    self.__get_launch_failed_event(launch_id).set()
                    raise e
                finally:
                    launch_done_event.set()
            launch_done_event.set()

        task = task_group.create_task(launch_helper())
        task.launch_id = launch_id  # type: ignore[attr-defined]
        return task

    async def _inject_event_to_trigger_retry_when_testing(
        self: Self, retry_handler: Optional["RetryHandler"], scenario: Optional[str]
    ):
        """Can be placed in mainline code when a RetryHandler is installed to trigger the simulation
        of a named scenario that will trigger a retry in the given RetryHandler by placing the simulated
        event on its event queue.

        This will only install 1 event per launch id (attached to the RetryHandler) so can be called
        more than once within an Environment, including the retries that are triggered.

        We are considered to be testing when the GBTEST_SIMULATE_FAILURE_SCENARIO env var is set (only be build tests?)

        Args:
            retry_handler (RetryHandler): may be None
            scenario (str): a scenario from resilience.simulate.py
        """
        if (
            retry_handler
            and scenario
            and GBSERVER_ENABLE_STEP_RETRY
            and is_failure_simulated()
        ):
            from gbserver.resilience.simulate import inject_simulated_failure

            await asyncio.sleep(
                5
            )  # Let the build run for a bit and generate some of its own events.
            await inject_simulated_failure(retry_handler, scenario)

    def __cleanup_gc(self, launch_id: str):
        self.__launch_done_events.pop(launch_id, None)
        # can't gc cleanup_done_events since teardown waits on them

    def cleanup(
        self: Self,
        launch_type: Optional[str] = None,
        launch_id: Optional[str] = None,
        setup_ids: list[str] = [],
        tg: Optional[TaskGroup] = None,
        **kwargs,
    ) -> Optional[Task]:
        """Cleanup the workload from the environment.

        The cleanup task is scheduled as an independent future (not under a
        TaskGroup) so that it survives cancellation of the caller's scope.
        This ensures destructive cleanup (e.g. sky.down) actually runs during
        build cancellation.

        IDEMPOTENCY CONTRACT: every concrete ``cleanup_*`` implementation MUST
        be idempotent and must tolerate a resource that was never created or is
        already gone. Build cancellation now propagates promptly (see
        ``BuildRun._cancel_inflight_tasks``), so a cleanup can fire *before*
        the matching launch has recorded its backing resource, *during*
        provisioning, or *after* the resource is already torn down. Treat
        "resource does not exist" as success — do NOT raise or retry-storm on
        it. Examples: k8s treats helm's "release: not found" as done rather than
        retrying at backoff; SkyPilot cancels by a deterministic name because
        its launch_id->resource map is only populated after provisioning
        returns. When the launch_id->resource bookkeeping may be empty on the
        cancel path, tear down by the deterministic resource name instead.
        """
        assert launch_type
        assert launch_id

        if launch_type not in self.cleanup_types:
            logger.info(
                "cleanup: launch_type=%s not in cleanup_types, returning None",
                launch_type,
            )
            return None

        logger.info(
            "cleanup: scheduling cleanup_helper for launch_id=%s launch_type=%s",
            launch_id,
            launch_type,
        )

        async def cleanup_helper():
            logger.info("cleanup_helper: started for launch_id=%s", launch_id)
            launch_event = self.__get_launch_done_event(launch_id)
            logger.info("cleanup_helper: waiting on launch_done_event (5s timeout)")
            try:
                await asyncio.wait_for(launch_event.wait(), timeout=5.0)
                logger.debug("Sync got launch done")
            except asyncio.TimeoutError:
                logger.warning(
                    "Launch did not complete within timeout for launch_id=%s. "
                    "Proceeding with cleanup anyway (likely due to cancellation).",
                    launch_id,
                )
            cleanup_event = self.__get_cleanup_done_event(launch_id)
            if not self.__any_events_set_from_dict(
                setup_ids, self.__teardown_started_events
            ):
                try:
                    await self.cleanup_types[launch_type](
                        self, launch_id=launch_id, **kwargs
                    )
                except Exception as e:
                    raise e
                finally:
                    cleanup_event.set()
            cleanup_event.set()

        task = asyncio.ensure_future(cleanup_helper())
        return task

    def _monitoring_cleanup(self: Self, launch_id: str):
        """Set the launch-stopped event so the launch's log monitor stops.

        Called from environment cleanup handlers (e.g. Bash.cleanup_nohup,
        Docker.cleanup_docker) so the monitor's tail loop exits promptly on step
        finish or cancellation instead of waiting on a launch that will never
        report done.
        """
        logger.info(
            "Setting the stop_event to cleanup monitoring for launch_id %s", launch_id
        )
        stop_event = self._get_launch_stopped_event(launch_id=launch_id)
        stop_event.set()

    def monitor(
        self: Self,
        type: str,
        launch_id: str,
        task_group: TaskGroup,
        event_q: Optional[Queue] = None,
        entityrun_metadata: Optional[EntityRunMetadata] = None,
        build_id: str = "",
        **kwargs,
    ) -> Task:
        """Monitor the launch/workload status and logs.
        Actual monitoring for the launch will not proceed until the _release_monitors()
        has been called by the launch associated launch_id.
        """
        asyncio_runner = task_group if task_group is not None else asyncio
        launch_ready_event = self._get_launch_ready_event(launch_id)
        launch_failed_event = self.__get_launch_failed_event(launch_id)

        async def monitor_helper():
            logger.debug("Sync waiting on launch ready or failed event")
            await self.__wait_any_events([launch_ready_event, launch_failed_event])
            logger.debug("Sync got on launch ready or failed event")
            if launch_failed_event.is_set():
                logger.warning(
                    "Launch failed, aborting monitor for launch_id %s", launch_id
                )
                return  # No need to monitor it.
            await self.monitor_types[type](
                self,
                launch_id=launch_id,
                event_q=event_q,
                entityrun_metadata=entityrun_metadata,
                build_id=build_id,
                **kwargs,
            )

        return asyncio_runner.create_task(monitor_helper())

    def setup(self: Self, type: str, task_group: TaskGroup, **kwargs) -> Task:
        """Setup the environment to run a workload."""
        setup_id = get_uuid()

        async def setup_helper() -> Dict:
            setup_event = self.__get_setup_done_event(setup_id)
            teardown_event = self.__get_teardown_started_event(setup_id)
            try:
                if not teardown_event.is_set():
                    config = await self.setup_types[type](
                        self, setup_id=setup_id, **kwargs
                    )
                else:
                    config = {}
                return config
            finally:
                setup_event.set()  # always unblock teardown, even if setup raised

        task = task_group.create_task(setup_helper())
        task.setup_id = setup_id  # type: ignore[attr-defined]
        return task

    async def __wait_all_events(self, event_dict: dict[str, Event]) -> None:
        task_list = []
        for event in event_dict.values():
            task = asyncio.create_task(event.wait())
            task_list.append(task)
        await asyncio.gather(*task_list)

    async def __wait_any_events(self, event_list: list[Event]) -> None:
        while True:
            if self.__any_events_set_from_list(event_list):
                return
            await asyncio.sleep(1)

    def __any_events_set_from_list(self, event_list: list[Event]) -> bool:
        for event in event_list:
            if event and event.is_set():
                return True
        return False

    def __any_events_set_from_dict(
        self, ids: list[str], event_dict: dict[str, Event]
    ) -> bool:
        event_list = [event_dict[id] for id in ids if id in event_dict]
        return self.__any_events_set_from_list(event_list)

    #        for id in ids:
    #            event = event_dict.get(id,None)
    #            if event and event.is_set():
    #                return True
    #        return False

    def __teardown_gc(self, setup_id: str):
        self.__cleanup_done_events.pop(setup_id, None)
        self.__teardown_started_events.pop(setup_id, None)

    def teardown(self: Self, type: str, setup_id: str, **kwargs) -> Task:
        """Teardown the setup from the environment.

        IDEMPOTENCY CONTRACT: every concrete ``teardown_*`` implementation MUST
        be idempotent and must tolerate a setup that was never fully created or
        is already gone. Because build cancellation now propagates promptly, a
        teardown can run after a setup was only partially provisioned (or after
        a cleanup already removed the resource). Treat "resource does not exist"
        as success — do NOT raise or retry-storm on it. See the ``cleanup``
        docstring above for the same contract on the per-launch path.
        """

        async def teardown_helper():
            logger.debug("Sync waiting on setup done")
            await self.__get_setup_done_event(setup_id).wait()
            logger.debug("Sync got on setup done")
            teardown_event = self.__get_teardown_started_event(setup_id)
            teardown_event.set()  # Lock out future launches or cleanups
            logger.debug("Sync waiting on launch done")
            await self.__wait_all_events(self.__launch_done_events)
            logger.debug("Sync got launch done")
            logger.debug("Sync waiting on cleanup done")
            await self.__wait_all_events(self.__cleanup_done_events)
            logger.debug("Sync got cleanup done")
            await asyncio.create_task(
                self.teardown_types[type](self, setup_id=setup_id, **kwargs)
            )
            # self.__teardown_gc(setup_id)

        return asyncio.create_task(teardown_helper())

    @staticmethod
    async def _drain_thread_future(
        pending_fut: "asyncio.Future",
        description: str,
        timeout: float = 60.0,
    ) -> Any:
        """Wait up to ``timeout`` for a shielded ``to_thread`` future to finish
        so its OS thread is retired, without blocking indefinitely.

        A ``to_thread`` future only completes when its blocking call returns;
        the thread cannot be interrupted. After a caller aborts an in-flight
        request the thread should unblock quickly, but if the abort was rejected
        or did not take effect the call would otherwise run to natural
        completion (e.g. the full provisioning time, or never). Bounding the
        wait ensures whatever runs next — teardown, cleanup — is never gated on
        that. If the future is still pending at the deadline we stop waiting and
        attach a callback that retrieves its eventual result, so asyncio does
        not log "Future exception was never retrieved" when the orphaned thread
        finally finishes (its result is discarded).

        Args:
            pending_fut: The shielded ``to_thread`` future to drain.
            description: Human-readable label for the timeout log message.
            timeout: Maximum seconds to wait for the thread to retire.

        Returns:
            The future's result if it completed within ``timeout``, else None.
        """
        _, pending = await asyncio.wait({pending_fut}, timeout=timeout)
        if pending:
            logger.warning(
                "%s did not retire within %ss after abort; proceeding without it",
                description,
                timeout,
            )
            # Swallow the eventual result/exception (guard cancelled: .exception()
            # would raise CancelledError on a cancelled future).
            pending_fut.add_done_callback(
                lambda f: None if f.cancelled() else f.exception()
            )
            return None
        try:
            return pending_fut.result()
        except BaseException:
            return None

    def input_exists(self: Self, uri: URI) -> bool:
        """Return whether input ``uri`` exists, checked against this env's store.

        Uses :func:`asset_uri_exists` over this environment's own assetstores, so
        the check runs against the store this environment pulls from -- not a
        process-wide registry, which may be unpopulated on this thread or hold
        another environment's store for the same prefix.

        :param uri: the input URI.
        :returns: whether it exists.
        """
        return asset_uri_exists(self.supported_assetstores, uri)

    def unsupported_store_error(self: Self, uri: URI, direction: str) -> Optional[str]:
        """Say why this environment can't pull/push ``uri``, if its store has no handler.

        Lets build validation reject an unsupported store (e.g. ``cos://`` on
        K8s/LSF) when the build is submitted, rather than when the target starts
        (pull) or after its workload finishes (push). Resolves the store as
        dispatch does (:meth:`_get_storeconfig`) and reuses the dispatch error
        (:meth:`_asset_handler`), so the two can't drift apart.

        :param uri: the input or output URI.
        :param direction: ``"pull"`` (an input) or ``"push"`` (an output).
        :returns: the unsupported-store message, or None when the store has a
            handler or no declared store matches ``uri`` (left to dispatch).
        :raises ValueError: if ``direction`` is neither ``"pull"`` nor ``"push"``.
        """
        handlers = {"pull": self.pullasset_types, "push": self.pushasset_types}
        if direction not in handlers:
            raise ValueError(f"direction must be 'pull' or 'push', not {direction!r}")
        assetstore, _ = self._get_storeconfig(uri)
        if assetstore is None:
            return None
        try:
            Environment._asset_handler(
                handlers[direction],
                assetstore.type.lower(),
                direction,
                type(self).__name__,
            )
        except ValueError as e:
            return str(e)
        return None

    @classmethod
    def load_declared_assetstores(
        cls: Type[Self], environment_uri: str, context: Optional[str] = None
    ) -> Dict[Assetstore, AssetStoreEnvironmentConfig]:
        """Load the assetstores an environment.yaml declares, without building the env.

        For callers that need an environment's store routing (e.g. to check an
        artifact against the store its build used) but not a live environment,
        whose construction may have side effects. The implicit ``env://`` /
        ``mem://`` stores are not included; their URIs answer ``exists()`` alone.
        ``space://`` store URIs resolve against the space set on this thread.

        :param environment_uri: the environment's URI (e.g. a target's stored one).
        :param context: optional template context for the URIs.
        :returns: store -> its environment.yaml entry.
        """
        config, _ = cls.load_environment_config(environment_uri, context=context)
        stores: Dict[Assetstore, AssetStoreEnvironmentConfig] = {}
        for s in config.assetstores or []:
            try:
                store = Asset.get_assetstore_from_store_uri(
                    store_uri=s.store_uri, context=context
                )
            except RemovedURIScheme as e:
                logger.warning("Skipping asset store %s: %s", s.store_uri, e)
                continue
            stores[store] = s
        return stores

    def _get_storeconfig(
        self: Self, uri: URI, raise_exceptions: bool = False
    ) -> Tuple[Optional[Assetstore], Optional[AssetStoreEnvironmentConfig]]:
        """Returns the asset store and config that matches the longest prefix of the URI."""
        t1, t2 = select_assetstore(self.supported_assetstores, uri)
        if t1 is None or t2 is None:
            if raise_exceptions:
                uristr = URI.get_uristr(uri)
                raise ValueError(
                    f"failed to get an assetstore and config for the URI {uristr}."
                    + f" Check {ENVIRONMENT_FILENAME} file(s) in your space repo."
                )
        return t1, t2

    def _warn_non_default_mode(self: Self, store_config: Any, uri: Any) -> None:
        """Warn (do not fail) when a non-k8s assetstore declares a special mode.

        Outside k8s the assetstore ``mode`` field is not meaningful: dispatch is
        by store *type*, not ``mode``, so any value behaves identically. The
        preferred value is ``"default"`` (or unset); anything else is accepted for
        backwards compatibility with existing space configs (which may still carry
        legacy values like ``hf_pull``/``cos_pull``) but logs a
        deprecation warning recommending ``"default"``. K8s handlers skip this
        warning to keep legacy k8s configs quiet.

        :param store_config: the StoreLoad/StorePush entry (or None).
        :param uri: the asset uri, for the warning message.
        """
        if store_config is not None and store_config.mode not in (None, "default"):
            logger.warning(
                "assetstore '%s' declares mode '%s', which %s ignores (dispatch is "
                "by store type, not mode). Set mode to 'default' (or omit it); "
                "non-default modes are deprecated outside k8s.",
                uri,
                store_config.mode,
                type(self).__name__,
            )

    @classmethod
    def mark_asset_available(cls, uristr: str) -> None:
        """Record that the asset at ``uristr`` exists, so a pull of it need not wait.

        A pull waits for the URI's event in this thread's ``asset_events``, which a
        push creates and sets. An asset no push in this run will produce (a literal
        input URI, or the output of a target reused from an earlier run) gets an
        already-set event here instead. An event the URI already has is set rather
        than replaced, so a pull already waiting on it is released, not orphaned.

        Args:
            uristr: The normalised URI (``URI.get_uristr``).
        """
        events = cls._thread_local.__dict__.setdefault("asset_events", {})
        event = events.get(uristr)
        if event is None:
            event = events[uristr] = asyncio.Event()
        cls._thread_local.__dict__.setdefault("asset_push_errors", {}).pop(uristr, None)
        event.set()

    @classmethod
    def raise_if_asset_push_failed(cls, uristr: str) -> None:
        """Raise if the push that set ``uristr``'s event failed.

        A failed push sets its event so waiters are released; this turns that
        wake-up into an error instead of a pull of a missing asset.

        Args:
            uristr: The normalised URI (``URI.get_uristr``).
        """
        error = getattr(cls._thread_local, "asset_push_errors", {}).get(uristr)
        if error is not None:
            raise RuntimeError(
                f"push of asset {uristr} failed; not pulling a missing asset"
            ) from error

    @staticmethod
    def _is_cached_uri(uristr: str) -> bool:
        """Whether ``asset_bindings`` caches pushes and pulls of *uristr*.

        Every URI but ``env://`` is cached. An ``env://`` asset already sits on
        a reachable filesystem, so the cache saves no transfer; skipping it
        sends every pull to the store's pull function. A cached producer
        binding would also hand the consumer the producer's view of the path.
        """
        return not uristr.startswith("env://")

    def _caches_pulled_binding(self: Self, uristr: str) -> bool:
        """Whether :meth:`pullasset` caches (and reuses) the pulled binding of *uristr*.

        A cached pull is handed to later consumers on this instance without
        pulling again. An environment whose pull does per-consumer work (e.g.
        Skypilot's s3pull takes a reader lease for the consuming target run)
        overrides this to opt out. Defaults to :meth:`_is_cached_uri`.

        :param uristr: the URI being pulled.
        :returns: whether the binding is cached.
        """
        return Environment._is_cached_uri(uristr)

    def _caches_pushed_binding(self: Self, uristr: str, binding: Any) -> bool:
        """Whether :meth:`pushasset` caches the producer *binding* of *uristr*.

        A cached binding is handed as is to later consumers on this instance,
        so an environment whose producer bindings hold a path only the producer
        can see overrides this to opt out (Docker: a container path). Defaults
        to :meth:`_is_cached_uri`.
        """
        return Environment._is_cached_uri(uristr)

    def pullasset(
        self: Self,
        task_group: TaskGroup,
        uri: URI,
        binding: Optional[Any] = None,
        setup_config: Optional[Dict] = None,
    ) -> Task[Tuple[Dict, Optional[BuildTargetStepConfig]]]:
        """Pull an asset and make it available in the environment for the workload.

        An ``env://`` URI always goes to the store's pull function, never to the
        ``asset_bindings`` cache (see :meth:`_is_cached_uri`): its pull is
        no-transfer, and an environment may need to act on every pull of it
        (Docker mounts the path into the consumer's container).

        :param task_group: the task group to run the pull in (or None).
        :param uri: the asset to pull.
        :param binding: an existing binding, if any.
        :param setup_config: the consuming target's setup config, forwarded to
            the store's ``pullasset_*`` (e.g. Skypilot binds s3:// inputs under
            the run's workdir from it).
        :returns: a task yielding ``(binding_config, pull step config or None)``.
        """

        async def pullasset_as_binding() -> (
            Tuple[Dict, Optional[BuildTargetStepConfig]]
        ):
            uristr = URI.get_uristr(uri)
            if self._caches_pulled_binding(uristr) and uristr in self.asset_bindings:
                return self.asset_bindings[uristr], None
            asset_event = getattr(Environment._thread_local, "asset_events", {}).get(
                uristr
            )
            if asset_event is None:
                # Nothing in this run pushed the asset or marked it available
                # (mark_asset_available): a bare KeyError here named only the URI.
                raise RuntimeError(
                    f"cannot pull {uristr}: no target in this run produced it and it "
                    "was not marked available (an upstream output reused from an "
                    "earlier run must be)"
                )
            await asset_event.wait()
            Environment.raise_if_asset_push_failed(uristr)
            assetstore, assetstoreenv_config = self._get_storeconfig(
                uri, raise_exceptions=True
            )
            assert assetstore is not None
            assert assetstoreenv_config is not None
            assetstore_type = assetstore.type.lower()
            # Outside the try: an unsupported store is a config error whose own
            # message says what to fix, so it is not re-wrapped below.
            pull_fn = Environment._asset_handler(
                self.pullasset_types, assetstore_type, "pull", type(self).__name__
            )
            try:
                storeload_config = (
                    assetstoreenv_config.pull[0]
                    if (
                        assetstoreenv_config.pull is not None
                        and len(assetstoreenv_config.pull) > 0
                    )
                    else None
                )
                local_binding, targetrun_config = await pull_fn(
                    self,
                    uri=uri,
                    binding=binding,
                    storeload_config=storeload_config,
                    assetstore=assetstore,
                    secrets=assetstore.get_secrets(),
                    setup_config=setup_config,
                )
                if self._caches_pulled_binding(uristr):
                    self.asset_bindings[uristr] = local_binding
                return local_binding, targetrun_config
            except Exception as e:
                raise RuntimeError(
                    f"failed to load the asset uri '{uristr}' from the assetstore of type {assetstore.type}"
                ) from e

        asyncio_runner = task_group if task_group is not None else asyncio
        return asyncio_runner.create_task(pullasset_as_binding())

    def pushasset(
        self: Self,
        task_group: TaskGroup,
        binding: Any,
        uristr: str,
        binding_id: Optional[str] = None,
        additional_targetsteps_queue: Optional[Queue] = None,
        run_metadata: Optional[EntityRunMetadata] = None,
        output_config: Optional[BuildTargetOutputConfig] = None,
        unique_hash: Optional[str] = None,
    ) -> Task[URI]:
        """Push an asset from the environment to an asset store."""
        uristr = URI.get_uristr(uristr)
        config = {BINDING_KEY: binding, FULL_CONFIG_RUN_METADATA_KEY: run_metadata}
        if unique_hash is not None:
            config[UNIQUE_HASH_KEY] = unique_hash
        space_variables = URI.get_space_config()
        if space_variables is not None:
            config = config | space_variables
        uri = URI.get_uri(fill_template(uristr, config, strict=True))
        # Register a relative file: output URI as an absolute path so the stored
        # artifact URI matches where the push physically writes it (cwd-relative).
        uri = absolutize_file_uri(uri)
        assetstore, assetstoreenv_config = self._get_storeconfig(
            uri=uri, raise_exceptions=True
        )
        assert assetstore is not None
        assert assetstoreenv_config is not None
        assetstore_type = assetstore.type.lower()
        uristr = URI.get_uristr(uri)
        assert run_metadata is not None, "run_metadata is None"
        # The artifact type from the output's build.yaml config. The BuildRunner
        # prefers the type implied by the URI scheme (e.g. hf) and only falls
        # back to this when the scheme implies nothing (e.g. env_local), so a
        # `type` set on a typed-store output is ignored, not conflicting.
        artifact_type = (
            output_config.type
            if output_config is not None and output_config.type is not None
            else ArtifactType.UNDEFINED
        )
        Environment._thread_local.asset_events[uristr] = Event()
        Environment._thread_local.__dict__.setdefault("asset_push_errors", {}).pop(
            uristr, None
        )
        event = BuildEvent(
            run_metadata=run_metadata,
            type=BuildEventType.ARTIFACT_EVENT,
            payload=CreatedArtifactEventPayload(
                uri=uristr, binding_id=binding_id, type=artifact_type
            ),
        )

        async def pushasset_as_uri() -> URI:
            try:
                storepush_config = (
                    assetstoreenv_config.push[0]
                    if (
                        assetstoreenv_config.push is not None
                        and len(assetstoreenv_config.push) > 0
                    )
                    else None
                )
                push_fn = Environment._asset_handler(
                    self.pushasset_types, assetstore_type, "push", type(self).__name__
                )
                result = await push_fn(
                    self,
                    binding=binding,
                    binding_id=binding_id,
                    storepush_config=storepush_config,
                    uri=uri,
                    assetstore=assetstore,
                    secrets=assetstore.get_secrets(),
                    run_metadata=run_metadata,
                    output_config=output_config,
                )
                if isinstance(result, BuildTargetStepConfig):
                    assert (
                        additional_targetsteps_queue is not None
                    ), "additional_targetsteps_queue is None"
                    await additional_targetsteps_queue.put(result)
            except Exception as error:
                # Release waiters on this URI and record why, so a pull that
                # wakes raises instead of pulling a missing asset or hanging
                # until an outer cancellation reaches it.
                errors = Environment._thread_local.__dict__.setdefault(
                    "asset_push_errors", {}
                )
                errors[uristr] = error
                asset_event = Environment._thread_local.asset_events.get(uristr)
                if asset_event is not None:
                    asset_event.set()
                raise
            if not isinstance(result, BuildTargetStepConfig):
                Environment._thread_local.asset_events[uristr].set()
            await self.event_q.put(event)
            if self._caches_pushed_binding(uristr, binding):
                self.asset_bindings[uristr] = {BINDING_KEY: binding}
            # For inline pushes (no separate push step), emit ARTIFACT_PUSHED_EVENT
            # so the artifact transitions from pending to success.
            if not isinstance(result, BuildTargetStepConfig):
                pushed_event = BuildEvent(
                    run_metadata=run_metadata,
                    type=BuildEventType.ARTIFACT_PUSHED_EVENT,
                    payload=ArtifactPushedEventPayload(
                        uri=uristr, binding_id=binding_id or "", type=artifact_type
                    ),
                )
                await self.event_q.put(pushed_event)
            return uri

        asyncio_runner = task_group if task_group is not None else asyncio
        return asyncio_runner.create_task(pushasset_as_uri())

    @staticmethod
    def _asset_handler(
        handlers: Dict[str, Callable],
        assetstore_type: str,
        direction: str,
        environment_name: str,
    ) -> Callable:
        """Return the ``pullasset_*`` / ``pushasset_*`` handler for a store type.

        A static method so callers that drive :meth:`pullasset` /
        :meth:`pushasset` on a stand-in ``self`` still work.

        :param handlers: ``pullasset_types`` or ``pushasset_types``.
        :param assetstore_type: the lowercased store type, e.g. ``cosstore``.
        :param direction: ``"pull"`` or ``"push"``, for the error message.
        :param environment_name: the environment class name, for the message.
        :returns: the unbound handler (pass ``self`` explicitly).
        :raises ValueError: when this environment has no handler for the type,
            naming the environment, the direction and the supported types.
        """
        handler = handlers.get(assetstore_type)
        if handler is None:
            raise ValueError(
                f"the {environment_name} environment does not support {direction} "
                f"for the assetstore type '{assetstore_type}'; supported types: "
                f"{sorted(handlers)}. Remove that assetstore from the "
                f"environment's {ENVIRONMENT_FILENAME}, or use an environment "
                "that supports it."
            )
        return handler

    def _get_fns_with_prefix(self: Self, prefix: str) -> dict[str, Callable]:
        """
        Returns all methods on this instance that
        have names starting with the given prefix.

        NOTE:
        - The dict keys will be the lowercased method name with the prefix removed.
        - The methods are unbound so you will need to pass in self explicitly.

        Returns: a dict of name -> function/method
        """
        logger.info("Environment._get_fns_with_prefix start")
        functions = inspect.getmembers(self.__class__, inspect.isfunction)
        name_to_fn: dict[str, Callable] = {}
        my_name = "_get_fns_with_prefix"
        for fn_name, fn in functions:
            if not fn_name.startswith(prefix) or fn_name == my_name:
                continue
            key = fn_name.removeprefix(prefix).lower()
            name_to_fn[key] = fn
        logger.info("Environment._get_fns_with_prefix end name_to_fn: %s", name_to_fn)
        return name_to_fn

    @classmethod
    def _load_environment_types(cls: Type[Self]) -> None:
        """Discover and register every environment type, rebuilding the registry.

        Rebuilds ``cls.environment_types`` from scratch on each call via the
        shared :func:`~gbcommon.plugins.rebuild_registry` contract, so the method
        is idempotent and reload-safe (see that helper for why clearing first
        matters).
        """
        from gbcommon.plugins import (
            GROUP_ENVIRONMENTS,
            PluginRegistrar,
            keys_by_name,
            rebuild_registry,
        )

        # Files each environment under both cased forms of its name (module name
        # in-tree, entry-point name for plugins), mirroring the historical
        # behavior. Both passes register through this one registrar.
        registrar = PluginRegistrar(
            cls.environment_types, "Environment type", keys_by_name
        )
        package_dir = os.path.dirname(__file__)

        def populate() -> None:
            for filename in os.listdir(package_dir):
                if (
                    filename.endswith(".py")
                    and filename != "__init__.py"
                    and filename != "environment_sync.py"
                    and filename != os.path.basename(__file__)
                ):
                    environment_type_modulename = filename[:-3]
                    environment_type_name = environment_type_modulename.capitalize()
                    try:
                        module = importlib.import_module(
                            f".{environment_type_modulename}",
                            package="gbserver.environment",
                        )
                        if hasattr(module, environment_type_name):
                            handler_class = getattr(module, environment_type_name)
                            if isinstance(handler_class, type) and issubclass(
                                handler_class, cls
                            ):
                                registrar.add(handler_class, environment_type_name)
                            else:
                                logger.warning(
                                    "Ignoring %s since it is not a subclass of Environment class",
                                    environment_type_name,
                                )
                        else:
                            logger.warning(
                                "Module %s does not contain expected environment type class %s",
                                environment_type_modulename,
                                environment_type_name,
                            )
                    except ImportError as e:
                        logger.debug(
                            "Optional environment module %s not available: %s",
                            environment_type_name,
                            e,
                        )
                    except Exception as e:
                        logger.error(
                            "Error loading Environment type from %s: %s",
                            environment_type_name,
                            e,
                        )

            # Discover environments shipped by separately-installed plugin packages.
            # Runs after the in-tree scan so the core-wins rule protects built-ins.
            # The entry-point *name* is the type key (e.g. ``k8s``).
            registrar.discover(GROUP_ENVIRONMENTS, cls)

        rebuild_registry(cls.environment_types, populate)

    async def _read_stream_and_create_event_all(
        self: Self,
        stream: Optional[StreamReader],
        stream_name: str,
        event_q: Queue,
        event_parser_configs: List[EventLogLineParserConfig],
        entityrun_metadata: EntityRunMetadata,
    ):
        if stream is None:
            return
        while True:
            try:
                linebytes = await stream.readline()
                if not linebytes:
                    break
                line = linebytes.decode("utf-8")
                await self.get_events_from_log_line(
                    log_line=line,
                    event_configs=event_parser_configs,
                    event_q=event_q,
                    entityrun_metadata=entityrun_metadata,
                )
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(
                    "failed to read and process events from the stream %s: %s",
                    stream_name,
                    e,
                )
                break

    async def _monitor_logs_of_async_subprocess_all(
        self,
        process: Process,
        event_q: Queue,
        event_configs: List[EventLogLineParserConfig],
        entityrun_metadata: EntityRunMetadata,
    ):
        stdout_task = asyncio.create_task(
            self._read_stream_and_create_event_all(
                process.stdout, "stdout", event_q, event_configs, entityrun_metadata
            )
        )
        stderr_task = asyncio.create_task(
            self._read_stream_and_create_event_all(
                process.stderr, "stderr", event_q, event_configs, entityrun_metadata
            )
        )
        await asyncio.gather(stdout_task, stderr_task)

    @staticmethod
    async def get_events_from_log_line(
        log_line: str,
        event_configs: List[EventLogLineParserConfig],
        event_q: Optional[Queue] = None,
        entityrun_metadata: Optional[EntityRunMetadata] = None,
        messenger: Optional[MessagingBase] = None,
        line_num: Optional[int] = None,
    ) -> Union[List[BuildEvent], List[Dict]]:
        """
        Parse events out of the log line according to the given event_configs.
        By default we add the events into the provided event_q.
        We also return the same list of build events that we parsed.
        If a 'messenger' is provided, then it will be used to send
        the events instead of the 'event_q' event queue. Also
        the events will be plain dicts instead of BuildEvent
        to allow sending over the network.
        """
        # Normalise away terminal colour codes before any rule runs, so anchored
        # markers still match and captured values never absorb a stray escape. Done
        # once here rather than per-monitor, keeping ANSI handling uniform across all
        # environments (SkyPilot's retrieved logs colourise their line prefix; bash
        # and docker stream raw stdout and are unaffected).
        log_line = _strip_ansi(log_line)
        logger.debug("Running get_events_from_log_line for line: %s", log_line)
        if event_q is None:
            event_q = asyncio.Queue()
        if entityrun_metadata is None:
            entityrun_metadata = EntityRunMetadata()
        build_events: Union[List[BuildEvent], List[Dict]] = []
        for event_config in event_configs:
            try:
                assert (
                    event_config._line_pattern is not None
                ), "event_config._line_pattern is None"
                match = event_config._line_pattern.search(log_line)
                if match is None:
                    continue
                logger.info(
                    "Running get_events_from_log_line for line%s: %s",
                    f" {str(line_num)}" if line_num is not None else "",
                    log_line,
                )
                log_line = match[0]
                event_data: Dict[str, Any] = {}
                event_data["data"] = {}
                if event_config.is_json:
                    event_data["data"] = json.loads(log_line)
                for event_field in event_config.event_fields:
                    if event_field._field_pattern is not None:
                        field_match = event_field._field_pattern.search(log_line)
                        if field_match is not None:
                            value = field_match.group(0)
                            if event_field.is_json:
                                try:
                                    value = json.loads(value)
                                except Exception as e:
                                    raise ValueError(
                                        f"failed to decode the event field '{event_field}' value '{value}' as JSON"
                                    ) from e
                            if event_field.is_data:
                                event_data["data"][event_field.field_name] = value
                            else:
                                event_data[event_field.field_name] = value
                        else:
                            logger.warning(
                                "failed to match event_field._field_pattern: %s against %s",
                                event_field,
                                log_line,
                            )
                for event_field in event_config.event_fields:
                    if event_field.field_value_template is not None:
                        value = ""
                        try:
                            template_data = {"fields": event_data}
                            value = fill_template(
                                event_field.field_value_template,
                                template_data,
                                strict=True,
                            )
                        except Exception as e:
                            raise ValueError(
                                f"failed to fill the {event_field} template with {template_data}"
                            ) from e
                        if event_field.is_json:
                            try:
                                value = json.loads(value)
                            except Exception as e:
                                raise ValueError(
                                    f"failed to decode the event field '{event_field}' value '{value}' as JSON"
                                ) from e
                        if event_field.is_data:
                            event_data["data"][event_field.field_name] = value
                        else:
                            event_data[event_field.field_name] = value
                if messenger is not None:

                    def _make_event_id(
                        event_type: str,
                        event_data: Dict[str, Any],
                        line_num: Optional[int] = None,
                    ) -> str:
                        """Generate an idempotency key for the event"""
                        if line_num is None:
                            line_num = -1
                        canonical_data = json.dumps(
                            event_data, sort_keys=True, separators=(",", ":")
                        )
                        seed = f"{event_type}|{canonical_data}|{line_num}"
                        return hashlib.sha256(seed.encode("utf-8")).hexdigest()

                    event_id = _make_event_id(
                        event_config.event_type, event_data, line_num
                    )
                    build_event = {
                        "type": event_config.event_type,
                        "event_id": event_id,
                        "data": event_data,
                    }
                    build_events.append(build_event)  # type: ignore[arg-type]
                    logger.info(
                        "Publishing build event : %s", json.dumps(build_event, indent=2)
                    )
                    await messenger.publish(
                        payload=build_event, suffix=event_config.event_type
                    )
                else:
                    logger.info("JSON Log Event : %s", event_data)
                    build_event_type = BuildEventType(event_config.event_type.lower())
                    build_event = BuildEvent(  # type: ignore[assignment]
                        run_metadata=entityrun_metadata,
                        type=build_event_type,
                        payload=EventPayload.payload_parser(
                            event_type=build_event_type,
                            data=event_data,
                        ),
                    )
                    build_events.append(build_event)  # type: ignore[arg-type]
                    await event_q.put(build_event)
            except Exception as e:
                logger.error("%s", traceback.format_exc())
                logger.error("for log line '%s' got error: %s", log_line, e)
                continue
        return build_events

    def __get_event(self, id: str, event_dict: dict) -> asyncio.Event:
        event = event_dict.get(id)
        if event is None:
            event = asyncio.Event()
            event_dict[id] = event
        return event

    def __get_setup_done_event(self, setup_id: str) -> asyncio.Event:
        return self.__get_event(setup_id, self.__setup_done_events)

    def __get_teardown_started_event(self, setup_id: str) -> asyncio.Event:
        return self.__get_event(setup_id, self.__teardown_started_events)

    def _get_launch_ready_event(self, launch_id: str) -> asyncio.Event:
        """
        Gets an event for the given launch id that should be set once the launch is ready to be monitored.
        This must be set by the underlying launch_XYZ() method in order for the monitor methods to proceed.
        Once set, the corresponding monitors for the given launch id will be called.

        NOTE: This is deprecated in favor of _release_monitors()
        """
        return self.__get_event(launch_id, self.__launch_ready_events)

    def _release_monitors(self, launch_id: str):
        """
        Set the state to allow the waiting monitors to proceed to begin monitoring the given launch.
        Generally called from a launch_XYZ implementation once the monitor can start monitoring it.
        """
        self._get_launch_ready_event(launch_id).set()

    def __get_launch_done_event(self, launch_id: str) -> asyncio.Event:
        return self.__get_event(launch_id, self.__launch_done_events)

    def __get_launch_failed_event(self, launch_id: str) -> asyncio.Event:
        return self.__get_event(launch_id, self.__launch_failed_events)

    def __get_cleanup_done_event(self, launch_id: str) -> asyncio.Event:
        return self.__get_event(launch_id, self.__cleanup_done_events)

    def _get_launch_stopped_event(self, launch_id: str) -> asyncio.Event:
        """Get an event that should be used by monitors or other mechanism to indicate
        when the launch with the given launch id has completed.
        It is usually set by a monitor that detects the launch is completed.
        This will notify others that the launch is completed
        and other monitors or anything else associated with the launch also should stop.
        """
        return self.__get_event(launch_id, self.__launch_stopped_events)

    def set_shared_memstore(self: Self, shared_mem_store: Dict[str, Any]):
        self.shared_mem_store = shared_mem_store

    async def pullasset_memstore(
        self: Self,
        uri: Optional[Union[str, URI]] = None,
        binding: Optional[Any] = None,
        storeload_config=None,
        **kwargs,
    ) -> Tuple[Dict, Optional[Any]]:
        """Pull asset for the mem:// store.

        Reads the producer's verbatim ``state`` value out of the build's shared
        in-memory dict (keyed by the mem:// URI), so a value like a service URL
        survives intact — unlike env://, which reconstructs the path from the
        URI string and would mangle it. Returns the consumer-facing binding.
        """
        self._warn_non_default_mode(storeload_config, uri)
        state = self.shared_mem_store.get(str(uri))
        logger.info("pullasset_memstore: uri=%s state=%s", uri, state)
        binding_config = {"binding": {"state": state}}
        return binding_config, None

    async def pushasset_memstore(
        self: Self,
        binding: Any,
        binding_id: Optional[str] = "",
        storepush_config=None,
        uri: Optional[Union[str, URI]] = None,
        assetstore=None,
        secrets: Optional[Dict[str, str]] = None,
        run_metadata: Optional[Any] = None,
        output_config: Optional[Any] = None,
        **kwargs,
    ) -> URI:
        """Push asset to the build's shared in-memory dict.

        Stores the producer binding's ``state`` value keyed by the mem:// URI so
        a consumer target can read it back verbatim via pullasset_memstore. Used
        to pass values (e.g. a service URL) that must not go through filesystem
        URI normalisation.
        """
        self._warn_non_default_mode(storepush_config, uri)
        if not uri:
            raise ValueError(
                f"pushasset_memstore: empty uri for binding={binding_id!r}; "
                "a mem:// store push requires a concrete artifact state."
            )
        self.shared_mem_store[str(uri)] = binding.get("state")
        logger.info(
            "pushasset_memstore: registering binding_id=%s at uri=%s binding=%s",
            binding_id,
            uri,
            binding,
        )
        return URI.get_uri(str(uri))

    async def pullasset_envstore(
        self: Self,
        uri: Optional[Union[str, URI]] = None,
        binding: Optional[Any] = None,
        storeload_config=None,
        **kwargs,
    ) -> Tuple[Dict, Optional[Any]]:
        """Pull an asset from the env:// store — artifact already on a reachable FS.

        The env:// store models an artifact that already lives on a filesystem the
        environment can reach, so the pull is a no-op: parse the URI to an
        ``EnvURI`` and return its path in the consumer-facing binding. No transfer
        is performed. Inherited by every environment so all backends support
        env:// pull.

        :param uri: The ``env://`` URI (string or already-parsed ``URI``).
        :param binding: Unused; present for dispatcher signature parity.
        :param storeload_config: Unused; present for dispatcher signature parity.
        :returns: ``(binding_config, None)`` where ``binding_config`` carries the
            reconstructed path under ``BINDING_KEY``; the second element is ``None``
            because no build step is queued for the no-op pull.
        :raises AssertionError: If the URI is not a valid ``EnvURI`` with a path.
        :raises ValueError: If the resolved path is relative — a no-transfer env://
            reference must be an absolute path (config validation normally rejects
            these at load; this guards paths reaching the store another way).
        """
        # Local import: gbcommon.uri.env has no dependency on this module, so this
        # avoids any import-order risk and matches the lazy-import style used here.
        from gbcommon.uri.env import EnvURI

        self._warn_non_default_mode(storeload_config, uri)
        assert uri is not None, "pullasset_envstore requires a non-empty env:// uri"
        envuri = uri if isinstance(uri, URI) else URI.get_uri(uri)
        assert isinstance(envuri, EnvURI), f"invalid envuri: {envuri}"
        assert envuri.uri, f"invalid envuri: {envuri}"
        final_binding_path = envuri.uri.path
        assert final_binding_path, f"invalid envuri: {envuri}"
        if not Path(final_binding_path).is_absolute():
            raise ValueError(
                f"pullasset_envstore: relative env:// path {final_binding_path!r} "
                f"(uri={uri}) is not supported — use an absolute path (env:///...)."
            )
        binding_config = {BINDING_KEY: {"path": final_binding_path}}
        logger.info(
            "pullasset_envstore: loaded env uri %s at binding %s",
            uri,
            binding_config,
        )
        return binding_config, None

    async def pushasset_envstore(
        self: Self,
        binding: Any,
        binding_id: Optional[str] = "",
        storepush_config=None,
        uri: Optional[Union[str, URI]] = None,
        assetstore=None,
        secrets: Optional[Dict[str, str]] = None,
        run_metadata: Optional[Any] = None,
        output_config: Optional[Any] = None,
        **kwargs,
    ) -> URI:
        """Push an asset to the env:// store — artifact already on a reachable FS.

        No-op push: the artifact path is directly accessible on the shared/reachable
        filesystem, so nothing is transferred; the concrete URI is simply
        registered and returned. Inherited by every environment so all backends
        support env:// push.

        :param binding: The producer binding for the artifact (logged only).
        :param binding_id: Output binding id being pushed (used in errors/logs).
        :param uri: The concrete ``env://`` artifact URI. Required.
        :returns: The registered artifact URI.
        :raises ValueError: If ``uri`` is empty, or resolves to a relative path — a
            no-transfer env:// reference must be an absolute path (config validation
            normally rejects these at load; this guards paths reaching the store
            another way).
        """
        self._warn_non_default_mode(storepush_config, uri)
        if not uri:
            raise ValueError(
                f"pushasset_envstore: empty uri for binding={binding_id!r}; "
                "an env:// store push requires a concrete artifact path."
            )
        envuri = uri if isinstance(uri, URI) else URI.get_uri(uri)
        if envuri.uri is not None and not Path(envuri.uri.path).is_absolute():
            raise ValueError(
                f"pushasset_envstore: relative env:// path {envuri.uri.path!r} "
                f"(uri={uri}) is not supported — use an absolute path (env:///...)."
            )
        logger.info(
            "pushasset_envstore: registering artifact %s at uri=%s binding=%s",
            binding_id,
            uri,
            binding,
        )
        return URI.get_uri(str(uri))
