#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""
The build run.
"""

import asyncio
import fnmatch
import hashlib
import json
import re
from asyncio import Queue, Task, TaskGroup
from dataclasses import asdict
from typing import Any, Coroutine, Dict, List, Optional, Self, Set

from gbcommon.uri.uri import URI
from gbserver.build.build import Build, unanchor_file_uri
from gbserver.build.run import Run, RunFailed
from gbserver.build.target import BindingInfo, Target
from gbserver.build.targetrun import TargetRun
from gbserver.build.targetstep import referenced_environment_variables
from gbserver.environment.environment import BINDING_KEY, Environment
from gbserver.types.buildconfig import (
    BuildConfig,
    BuildTargetConfig,
    BuildTargetOutputConfig,
)
from gbserver.types.buildevent import (
    ArtifactEventPayload,
    ArtifactPushedEventPayload,
    BuildEvent,
    BuildEventStatusPayload,
    BuildEventType,
    EntityRunMetadata,
    MultiArtifactEventPayload,
)
from gbserver.types.constants import truncate
from gbserver.types.status import Status
from gbserver.utils.logger import get_logger
from gbserver.utils.utils import get_uuid, short_alphanumeric_lower_hash

# Matches {{ target_hash }} with any surrounding whitespace.
_TARGET_HASH_RE = re.compile(r"\{\{\s*target_hash\s*\}\}")

# Upper bound (seconds) for draining cancelled in-flight run tasks in _cleanup.
# Generous: a child's cleanup chain can include sky.down, helm uninstall backoff
# (~70s) and RayCluster deletion, all of which we want to let finish normally.
# The bound only exists so a wedged cleanup (e.g. a hung sky.down) cannot block
# the CANCELLED transition indefinitely — stragglers are left to finish in the
# background, mirroring Environment._drain_thread_future.
_INFLIGHT_CANCEL_DRAIN_TIMEOUT = 300.0

logger = get_logger(__name__)


def get_key_from_dict(k: str, d: Dict) -> Any:
    """
    Get the value of a nested key from a dict. e.g.
    "a.b.c" from {"a": {"b": {"c": 42}}} gives 42
    """
    if k == "":
        return None
    k_parts = k.split(".")
    if len(k_parts) == 0:
        return None
    dd = d
    for k_part in k_parts[:-1]:
        if isinstance(dd, dict):
            if k_part not in dd:
                return None
            dd = dd[k_part]
            continue
        if isinstance(dd, list):
            k_idx = int(k_part, base=10)
            if k_idx >= len(dd):
                return None
            dd = dd[k_idx]
            continue
        return None
    k_part = k_parts[-1]
    if k_part not in dd:
        return None
    return dd[k_part]


def _mark_reused_outputs_pushed(uristrs: List[str]) -> None:
    """Record a reused target's outputs as already pushed.

    A consumer's pull waits on ``Environment._thread_local.asset_events[uri]``
    (see ``Environment.pullasset``), an event that ``Environment.pushasset``
    creates when the producer pushes. A reused (skipped) target pushes nothing,
    so in a fresh runner thread (``gb build restart``) there is no event for its
    outputs, and the consumer's pull failed with a ``KeyError``. Its outputs were
    pushed and registered by the earlier run (reuse requires that), so mark them
    as pushed.

    An event that already exists is set rather than replaced, so a waiter that
    holds it is released too.

    Args:
        uristrs: The reused outputs' normalised URI strings (``URI.get_uristr``).
    """
    if not hasattr(Environment._thread_local, "asset_events"):
        Environment._thread_local.asset_events = {}  # URI to event map
    asset_events = Environment._thread_local.asset_events
    for uristr in uristrs:
        event = asset_events.get(uristr)
        if event is None:
            event = asyncio.Event()
            asset_events[uristr] = event
        event.set()


def match_event_selectors_against_payload(o: BuildTargetOutputConfig, p: dict) -> bool:
    """Returns True if the event payload matches the event selectors."""
    for es in o.event_selectors:
        pp = get_key_from_dict(es.field_name, p)
        if not isinstance(pp, str):
            continue
        if es.field_value:
            if es.field_value == pp:
                return True
        if es._field_value_regex:
            if es._field_value_regex.search(pp):
                return True
    return False


class BuildRun(Run):
    """Represents a single build run."""

    # instance attributes
    starting_targets: List[Target]
    targetruns: Dict[str, TargetRun]
    targetrun_additionaljobs_queue: Dict[str, Queue]
    # Per-targetrun barrier: set once BuildRun has processed all of a target's
    # output-artifact events and enqueued every resulting push step. TargetRun
    # waits on this before declaring its steps done, so queued push steps can't
    # be orphaned by the additional-steps consumer exiting early.
    targetrun_pushes_enqueued: Dict[str, asyncio.Event]
    targets_queue: Queue[BuildEvent]
    binding_to_target_mapping: Dict[BindingInfo, List[Target]]
    input_status_update_lock: asyncio.Lock
    cancel_on_error: bool
    shared_mem_state: Dict[
        str, Any
    ]  # shared state between targets, coming from mem:// URI

    def __init__(
        self: Self,
        build: Build,
        event_q: Optional[Queue] = None,
        cancel_on_error: bool = False,
        dry_run: bool = False,
    ) -> None:
        self.starting_targets = []
        self.targetruns = {}
        self.targetrun_additionaljobs_queue = {}
        self.targetrun_pushes_enqueued = {}
        self.targets_queue = Queue()
        self.binding_to_target_mapping = {}
        self.tasks: Set[asyncio.Task] = set()
        self.input_status_update_lock: asyncio.Lock = asyncio.Lock()
        self.cancel_on_error = cancel_on_error
        self.shared_mem_state = {}
        super().__init__(
            entity=build,
            event_q=event_q,
            base_dir=build.dir,
            id=build.build_id,
            dry_run=dry_run,
        )
        logger.info(
            "BuildRun %s after super().__init__ self.event_q: %s %s",
            self.id,
            id(self.event_q),
            self.event_q,
        )

    async def _run(
        self: Self,
        tg: Optional[TaskGroup] = None,
        **kwargs,
    ) -> None:
        logger.debug("BuildRun._run %s start", self.id)
        self.starting_targets = []
        self.targets_queue = Queue()
        self.binding_to_target_mapping = {}
        self_entity = self.entity
        assert isinstance(self_entity, Build)
        if self.dry_run:
            logger.warning("dry_run flag is set for the build: %s", self_entity)
        logger.info("find targets to start with and binding information")
        for my_target_name, target in self_entity.targets.items():
            target_config = target.config
            assert isinstance(target_config, BuildTargetConfig)
            if target_config.inputs is None or len(target_config.inputs) == 0:
                logger.info(
                    "%s is a starting target because it has no inputs", my_target_name
                )
                if self.dry_run and not target.is_dry_run_compatible():
                    logger.warning(
                        "skipping the target '%s' because it's not dry run compatible: %s",
                        target.name,
                        target.config,
                    )
                else:
                    self.starting_targets.append(target)
                continue
            target_has_dependencies = False
            for binding_id, t_input in target_config.inputs.items():
                if t_input.binding:
                    target_has_dependencies = True
                    binding_target_name, binding_target_output_name = (
                        t_input.get_binding_parts()
                    )
                    binding_info = BindingInfo(
                        target_name=binding_target_name,
                        binding_id=binding_target_output_name,
                        wait_for_push=t_input.wait_for_push,  # type: ignore[arg-type]
                    )
                    if binding_info not in self.binding_to_target_mapping:
                        self.binding_to_target_mapping[binding_info] = []
                    self.binding_to_target_mapping[binding_info].append(target)
                elif t_input.uri:
                    event = asyncio.Event()
                    event.set()
                    if not hasattr(Environment._thread_local, "asset_events"):
                        Environment._thread_local.asset_events = {}  # URI to event map
                    normalized_uri = URI.get_uristr(URI.get_uri(t_input.uri))
                    Environment._thread_local.asset_events[normalized_uri] = event
                    binding_info = BindingInfo(binding_id=binding_id)
                    if binding_info not in self.binding_to_target_mapping:
                        self.binding_to_target_mapping[binding_info] = []
                    self.binding_to_target_mapping[binding_info].append(target)
                elif t_input.event:
                    target_has_dependencies = True
                    logger.error(
                        "unsupported input.event being used: %s", t_input.event
                    )
            if not target_has_dependencies:
                logger.info(
                    "%s is a starting target because it has no dependencies",
                    my_target_name,
                )
                if self.dry_run and not target.is_dry_run_compatible():
                    logger.warning(
                        "skipping the target '%s' because it's not dry run compatible: %s",
                        target.name,
                        target.config,
                    )
                else:
                    self.starting_targets.append(target)
        if tg is not None:
            logger.warning("ignoring the provided task group, we will create a new one")
        if self.cancel_on_error:
            async with TaskGroup() as build_taskgroup:
                await self._run_targets_of_build(tg=build_taskgroup)
        else:
            await self._run_targets_of_build()
        logger.debug("BuildRun._run %s end", self.id)

    def __compute_target_def_hash(self: Self, target: Target) -> str:
        """
        Computes a comprehensive SHA-256 hash of the target's definition:
        environment URI, step URIs, step configs, resolved input URIs, and the
        values of the environment variables the step configs reference.
        This hash encodes "the exact work this target performs" and is stored
        in gb_targets for skip detection across builds.

        The referenced environment variables are part of it because a step config
        that says ``{{ environment.variables.GPU_TYPE }}`` does different work when
        the environment's value changes, though the build.yaml text does not. A
        target that references none hashes exactly as before.

        Env and step URIs found relative to the build.yaml were anchored to the
        build's per-run copy (see ``build._anchor_relative_file_uris``); they are
        hashed as written, since that path changes with every build.
        """
        target_config = target.config
        assert isinstance(target_config, BuildTargetConfig)
        build_dir = self.entity.dir
        env_uri = unanchor_file_uri(target_config.environment_uri, build_dir) or ""
        steps = [
            s.model_copy(update={"step_uri": unanchor_file_uri(s.step_uri, build_dir)})
            for s in target_config.steps
        ]
        step_uris = [s.step_uri or "" for s in steps]
        step_configs = [s.model_dump_json() for s in steps]
        input_uris = sorted(uri for bi in target.inputs_status for uri in bi.uris)
        hash_input = (
            env_uri
            + "|"
            + "|".join(step_uris)
            + "|"
            + "|".join(step_configs)
            + "|"
            + "|".join(input_uris)
        )
        env_variables = self.__referenced_environment_variable_values(target)
        if env_variables:
            hash_input += "|" + json.dumps(env_variables, sort_keys=True)
        return hashlib.sha256(hash_input.encode()).hexdigest()

    @staticmethod
    def __referenced_environment_variable_values(target: Target) -> dict:
        """The environment variables a target's step configs reference, with their values.

        Args:
            target: An assimilated target (its environment is loaded).

        Returns:
            ``{name: value}`` for each ``{{ environment.variables.NAME }}`` the target's
            steps use, in build.yaml or step.yaml; a name the environment lacks maps
            to None (that target fails before it runs). Empty when none are referenced.
        """
        target_config = target.config
        assert isinstance(target_config, BuildTargetConfig)
        names = set()
        for step in target_config.steps:
            names |= referenced_environment_variables(step.config or {})
        # step.yaml references, collected when each step's configs were merged.
        for targetstep in getattr(target, "targetsteps", None) or []:
            names |= set(getattr(targetstep, "environment_variable_refs", ()))
        if not names:
            return {}
        environment = getattr(target, "environment", None)
        env_config = getattr(environment, "config", None)
        variables = getattr(env_config, "variables", None) or {}
        return {name: variables.get(name) for name in sorted(names)}

    def __propagate_binding(
        self: Self,
        binding_info: BindingInfo,
        uris: list[str],
        tg: Optional[TaskGroup],
    ) -> None:
        """Mark a binding as available for all downstream targets and dispatch any that are ready.

        Must be called while holding self.input_status_update_lock.
        uris must already be normalised URI strings (via URI.get_uristr).
        """
        if binding_info not in self.binding_to_target_mapping:
            return
        for target_to_consider in self.binding_to_target_mapping[binding_info]:
            if binding_info in target_to_consider.inputs_status:
                for bi in target_to_consider.inputs_status:
                    if bi == binding_info:
                        bi.available = True
                        for uri_str in uris:
                            bi.uris.append(uri_str)
            if not all(b.available for b in target_to_consider.inputs_status):
                logger.info(
                    "not all inputs of target %s are available yet",
                    target_to_consider.name,
                )
                continue
            logger.info(
                "all inputs of target %s are available, executing...",
                target_to_consider.name,
            )
            self.__dispatch_target(target_to_consider, tg)

    async def __handle_skipped_target(
        self: Self,
        target: Target,
        resolved_outputs: dict[str, list[str]],
        tg: Optional[TaskGroup],
    ) -> None:
        """
        Handles a target that already succeeded earlier in this same build (in-place
        retry reuses the build id): skips execution and pre-resolves the input
        bindings of any downstream targets so they can proceed. No StoredTargetRun
        is created — the existing SUCCESS run from the earlier attempt is what the
        API/CLI report.

        resolved_outputs maps binding_id to the list of artifact URIs from that run.
        """
        target_name = target.name
        logger.info(
            "Skipping target '%s' — already succeeded earlier in this build",
            target_name,
        )
        target_config = target.config
        assert isinstance(target_config, BuildTargetConfig)

        # Pre-resolve downstream bindings using the earlier run's artifact URIs.
        async with self.input_status_update_lock:
            for binding_id, uris in resolved_outputs.items():
                out_config = (target_config.outputs or {}).get(binding_id)
                binding_info = BindingInfo(
                    binding_id=binding_id,
                    target_name=target_name,
                    output=out_config,
                )
                uristrs = [URI.get_uristr(URI.get_uri(uri_str)) for uri_str in uris]
                _mark_reused_outputs_pushed(uristrs)
                self.__propagate_binding(binding_info, uristrs, tg)

    def __resolve_output_uris(self: Self, target: Target) -> None:
        """
        Substitutes {{ target_hash }} in all output URIs of the target, in-place.
        target_hash is a deterministic hash of the target's step URIs and its resolved input URIs.
        URIs with no {{ are left unchanged. URIs that still contain {{ after substitution
        (because they reference variables other than target_hash) are left as-is; the actual
        artifact URIs from the original run are used for downstream binding pre-resolution.
        """
        target_config = target.config
        assert isinstance(target_config, BuildTargetConfig)
        outputs = target_config.outputs
        if not outputs:
            return
        has_template = any(
            out.uri is not None and "{{" in out.uri for out in outputs.values()
        )
        if not has_template:
            return
        step_uris = [s.step_uri for s in target_config.steps if s.step_uri]
        input_uris = sorted(uri for bi in target.inputs_status for uri in bi.uris)
        hash_input = "|".join(step_uris) + "|" + "|".join(input_uris)
        target_hash = short_alphanumeric_lower_hash(hash_input)
        for out_config in outputs.values():
            if out_config.uri is not None and "{{" in out_config.uri:
                # Use regex instead of template filling here to allow both
                # pre- and post- substitutions in the URI
                out_config.uri = _TARGET_HASH_RE.sub(target_hash, out_config.uri)

    def __dispatch_target(
        self: Self,
        target: Target,
        tg: Optional[TaskGroup],
    ) -> None:
        """
        Dispatches a target: schedules it to be skipped (if the same configuration has
        been run successfully before) or creates a TargetRun and schedules it.
        Adds the task to self.tasks.
        """
        self.__resolve_output_uris(target)
        self_entity = self.entity
        assert isinstance(self_entity, Build)
        target_already_run_fn = self_entity.target_already_run_fn
        target_def_hash = self.__compute_target_def_hash(target)
        skip_result = (
            target_already_run_fn(target_def_hash) if target_already_run_fn else None
        )
        asyncio_runner = tg if tg is not None else asyncio
        if skip_result is not None:
            resolved_outputs = skip_result
            self.tasks.add(
                asyncio_runner.create_task(
                    self.__handle_skipped_target(target, resolved_outputs, tg)
                )
            )
            return
        targetrun = TargetRun(
            target=target,
            event_q=self.targets_queue,
            cancel_on_error=self.cancel_on_error,
            dry_run=self.dry_run,
            target_hash=target_def_hash,
            shared_mem_state=self.shared_mem_state,
        )
        self.targetruns[targetrun.id] = targetrun
        if targetrun.id not in self.targetrun_additionaljobs_queue:
            self.targetrun_additionaljobs_queue[targetrun.id] = Queue()
        if targetrun.id not in self.targetrun_pushes_enqueued:
            self.targetrun_pushes_enqueued[targetrun.id] = asyncio.Event()
        # NOTE: leave this TargetRun task *untagged* (no ``.targetrun_id``
        # attribute). _release_target_pushes filters in-flight tasks by that tag
        # and must never await this one — it blocks on the pushes-enqueued
        # barrier, so awaiting it would deadlock. Only the per-event tasks created
        # in _run_targets_of_build are tagged.
        self.tasks.add(
            asyncio_runner.create_task(
                targetrun.run(
                    tg=tg,
                    additional_targetsteps_queue=self.targetrun_additionaljobs_queue[
                        targetrun.id
                    ],
                    pushes_enqueued=self.targetrun_pushes_enqueued[targetrun.id],
                )
            )
        )

    async def _run_targets_of_build(self: Self, tg: Optional[TaskGroup] = None) -> None:
        logger.debug("BuildRun._run_targets_of_build %s start", self.id)
        if len(self.starting_targets) == 0:
            logger.warning("there are no starting targets")
        logger.info("run the %d starting targets", len(self.starting_targets))
        self.tasks = set()
        for target in self.starting_targets:
            self.__dispatch_target(target, tg)
        logger.info("loop waiting for targets to finish")
        while True:
            event = None
            try:
                # Not wait_for: on 3.11 it can swallow a racing cancel (gh-86296).
                async with asyncio.timeout(1.0):
                    event = await self.targets_queue.get()
                asyncio_runner = tg if tg is not None else asyncio
                event_task = asyncio_runner.create_task(
                    self._process_event(event=event, tg=tg)  # type: ignore[arg-type]
                )
                # Tag with the originating targetrun so the artifacts-done
                # sentinel handler can await this target's in-flight event
                # processing (see _process_event) without a separate index.
                event_task.targetrun_id = event.run_metadata.targetrun_id  # type: ignore[union-attr]
                self.tasks.add(event_task)
            except TimeoutError:
                if all(task.done() for task in self.tasks):
                    logger.info("all tasks are done")
                    break
        exceptions = []
        for task in self.tasks:
            if task.done():
                exception = task.exception()
                if exception:
                    exceptions.append(exception)
        if len(exceptions) > 0:
            raise RunFailed(status_updated=False, exceptions=exceptions)
        logger.debug("BuildRun._run_targets_of_build %s end", self.id)

    async def _release_target_pushes(self: Self, targetrun_id: Optional[str]) -> None:
        """Release the pushes-enqueued barrier for a target.

        Handles the TARGET_ARTIFACTS_DONE_EVENT sentinel emitted by a TargetRun
        once it has finished its explicit steps. Because that sentinel rides the
        same FIFO ``targets_queue`` as the target's artifact events (and the
        dequeue loop creates+tags one ``_process_event`` task per event before
        pulling the next), every NEWARTIFACT event for this target has already
        been dequeued and has a tagged task in ``self.tasks`` by the time we get
        here. Awaiting those tasks guarantees each ``pushasset`` has enqueued its
        push step before we set the barrier, so TargetRun's additional-steps
        consumer cannot exit early and orphan a queued push.

        Correctness rests on two invariants:

        * Synchronous emit: a target's NEWARTIFACT events are all put on the
          event queue *before* its sentinel — i.e. emitted synchronously within
          ``targetstep_run.run()``, not from a detached monitor that outlives it.
          Otherwise the sentinel could overtake a real artifact event and we'd
          release the barrier before that artifact's push is enqueued.
        * A real sentinel always carries a truthy ``targetrun_id`` (set by
          ``TargetRun.get_runmetadata``). This is load-bearing: the in-flight
          filter below matches tasks by tag, and the TargetRun coroutine task
          (created untagged in ``__dispatch_target``) is itself blocked on this
          barrier. A falsy id would match that untagged task and deadlock on its
          own release, so we assert it rather than silently tolerate an empty id.

        Args:
            targetrun_id: The targetrun whose artifact processing to await.
        """
        assert targetrun_id, "TARGET_ARTIFACTS_DONE_EVENT requires a targetrun_id"
        current = asyncio.current_task()
        in_flight = [
            t
            for t in self.tasks
            if t is not current and not t.done()
            # Tag match. Given the truthy-id assert above this can never match the
            # untagged (tag=None) TargetRun task, which is blocked on this very
            # barrier — matching it would deadlock.
            and getattr(t, "targetrun_id", None) == targetrun_id
        ]
        try:
            if in_flight:
                await asyncio.gather(*in_flight, return_exceptions=True)
        finally:
            # Always release the TargetRun, even if an event task errored — the
            # exception still surfaces via the self.tasks aggregation below.
            event = self.targetrun_pushes_enqueued.get(targetrun_id)
            if event is not None:
                event.set()

    async def _process_event(self: Self, event: BuildEvent, tg: TaskGroup) -> None:
        event_str = truncate(str(event))
        logger.info(
            "build %s received event: %s : %s", self.build_id, event.type, event_str
        )
        if event.type is BuildEventType.TARGET_ARTIFACTS_DONE_EVENT:
            # Purely internal coordination sentinel (no payload) — release the
            # target's push barrier and return BEFORE dispatch_event so it is
            # never forwarded to the BuildRunner/event store, which can't
            # serialize a payload-less event.
            await self._release_target_pushes(event.run_metadata.targetrun_id)
            return
        if event.type is BuildEventType.ARTIFACT_PUSHED_EVENT:
            event_payload = event.payload
            assert isinstance(event_payload, ArtifactPushedEventPayload)
            assert event_payload.uri is not None, "event_payload.uri is None"
            uristr = URI.get_uristr(event_payload.uri)
            if uristr in Environment._thread_local.asset_events:
                Environment._thread_local.asset_events[uristr].set()
            else:
                logger.error("Unable to find asset_event for %s", uristr)
        self.dispatch_event(event=event)
        if not event.type.is_internal_event():
            return
        self_entity = self.entity
        assert isinstance(self_entity, Build)
        self_entity_config = self_entity.config
        assert isinstance(self_entity_config, BuildConfig)
        target_name = event.run_metadata.target_name
        assert target_name is not None, "the event.run_metadata.target_name is None"
        target = self_entity.targets[target_name]
        target_config = target.config
        assert isinstance(target_config, BuildTargetConfig)
        if event.type is BuildEventType.TERMINATE_EVENT:
            event_payload = event.payload
            logger.warning("TERMINATING %s", event_payload)
            self.cancel()
            return
        # The wrapper below gets a new timestamp; unique_hash uses the source event's.
        source_event = event
        if event.type is BuildEventType.NEWARTIFACT_IN_ENVIRONMENT_EVENT:
            event_payload = event.payload
            assert isinstance(event_payload, ArtifactEventPayload)
            event = BuildEvent(
                run_metadata=event.run_metadata,
                type=BuildEventType.NEW_MULTIARTIFACT_IN_ENVIRONMENT_EVENT,
                payload=MultiArtifactEventPayload(artifacts=[event_payload]),
            )
        push_tasks: List[Task[URI]] = []
        event_payload = event.payload
        assert isinstance(event_payload, MultiArtifactEventPayload)
        for artifact in event_payload.artifacts:
            targetrun_id = event.run_metadata.targetrun_id
            assert targetrun_id is not None, "expected targetrun_id to not be empty"
            art_bind_id = artifact.binding_id
            self.targetruns[targetrun_id].bindings[art_bind_id] = {
                BINDING_KEY: artifact.binding
            }  # TODO: should we even set this if target_config.outputs is None ?
            if target_config.outputs is None:
                logger.warning(
                    "failed to find output binding %s, the target %s has no outputs. Ignoring.",
                    art_bind_id,
                    target_name,
                )
                continue
            found_key = ""
            found_value: Optional[BuildTargetOutputConfig] = None

            if art_bind_id in target_config.outputs:
                found_key = art_bind_id
                found_value = target_config.outputs[art_bind_id]
            else:
                logger.warning(
                    "failed to find output binding %s, in the outputs of the target %s . trying event selectors...",
                    art_bind_id,
                    target_name,
                )
                for out_name, out in target_config.outputs.items():
                    payload_dict = asdict(artifact)
                    matched = match_event_selectors_against_payload(out, payload_dict)
                    if matched:
                        found_key = out_name
                        found_value = out
                        # art_bind_id = output_name_glob
                        # self.targetruns[targetrun_id].bindings[art_bind_id] = {
                        #     BINDING_KEY: artifact.binding
                        # }
                        logger.info(
                            "matched out_name: %s out: %s",
                            out_name,
                            out,
                        )
                        break
                if found_value is None:
                    logger.warning(
                        "failed to find output binding %s using event selectors in the outputs of the target %s . trying glob...",
                        art_bind_id,
                        target_name,
                    )
                    for output_name_glob, out in target_config.outputs.items():
                        matching = fnmatch.filter(
                            names=[art_bind_id], pat=output_name_glob
                        )
                        if len(matching) > 0:
                            found_key = output_name_glob
                            found_value = out
                            logger.info(
                                "matched glob out_name: %s out: %s",
                                out_name,
                                out,
                            )
                            break
            if found_value is None:
                logger.warning(
                    "failed to find output binding %s, in the outputs of the target %s . Ignoring.",
                    art_bind_id,
                    target_name,
                )
                continue
            _artifact_uri_str = found_value.uri
            _artifact_uri_str = "" if _artifact_uri_str is None else _artifact_uri_str
            additional_targetsteps_queue = self.targetrun_additionaljobs_queue[
                targetrun_id
            ]
            _space_name = (
                self_entity.space.space_config.name if self_entity.space else None
            )
            task = target.environment.pushasset(
                task_group=tg,
                binding=artifact.binding,
                uristr=_artifact_uri_str,
                binding_id=art_bind_id,
                additional_targetsteps_queue=additional_targetsteps_queue,
                run_metadata=event.run_metadata,
                output_config=found_value.model_copy(
                    update={"space_name": _space_name}
                ),
                unique_hash=source_event.unique_hash(art_bind_id),
            )
            task.binding_id = art_bind_id  # type: ignore[attr-defined]
            task.binding_id_glob = found_key  # type: ignore[attr-defined]
            push_tasks.append(task)
        uris = await asyncio.gather(*push_tasks, return_exceptions=True)
        if target_config.outputs is None:
            logger.error(
                "the target %s has no outputs, ignoring the uris from push tasks: %s",
                target_name,
                uris,
            )
            return
        async with self.input_status_update_lock:
            exceptions = []
            for task, uri in zip(push_tasks, uris):
                if isinstance(uri, BaseException):
                    exceptions.append(uri)
                    continue
                task_binding_id = task.binding_id  # type: ignore[attr-defined]
                assert isinstance(task_binding_id, str)
                task_binding_id_glob = task.binding_id_glob  # type: ignore[attr-defined]
                assert isinstance(
                    task_binding_id_glob, str
                ), f"invalid task_binding_id_glob: {task_binding_id_glob}"
                binfo_output = target_config.outputs.get(task_binding_id)
                if binfo_output is None:
                    logger.info(
                        "failed to find a binding %s , looking with glob",
                        task_binding_id,
                    )
                    binfo_output = target_config.outputs.get(task_binding_id_glob)
                if binfo_output is None:
                    raise ValueError(
                        f"failed to find a binding {task_binding_id} {task_binding_id_glob}"
                    )
                binding_info = BindingInfo(
                    binding_id=task_binding_id,
                    target_name=event.run_metadata.target_name,
                    output=binfo_output,
                )
                self.__propagate_binding(
                    binding_info,
                    [URI.get_uristr(uri)],
                    tg,
                )
            if len(exceptions) > 0:
                raise RunFailed(status_updated=False, exceptions=exceptions)

    def get_runmetadata(self: Self) -> EntityRunMetadata:
        return EntityRunMetadata(
            build_id=self.build_id,
            username=self.entity.username,
            type=type(self.entity).__name__,
        )

    async def _cleanup(self: Self, tg: Optional[TaskGroup] = None) -> None:
        logger.info("BuildRun._cleanup start")
        self_entity = self.entity
        assert isinstance(self_entity, Build)
        # On cancellation, abort any still-running detached run tasks before
        # tearing down. They are created detached (asyncio.create_task) so
        # build_run.cancel() — which cancels only the BuildRun task — never
        # reaches them; without this they run their environment launch (e.g.
        # SkyPilot provisioning) to completion, and target.teardown() blocks on
        # the launch-done barrier for the full provisioning time. On the success
        # path these tasks are already done, so this is a no-op.
        await self._cancel_inflight_tasks()
        teardown_tasks: set[Task] = set()
        for target in self_entity.targets.values():
            teardown_tasks.add(asyncio.create_task(target.teardown()))
        if len(teardown_tasks) > 0:
            await asyncio.wait(teardown_tasks)
        logger.info("BuildRun._cleanup end")

    async def _cancel_inflight_tasks(self: Self) -> None:
        """Cancel and drain any still-running tasks tracked in ``self.tasks``.

        ``self.tasks`` holds two kinds of task and this cancels *both*:

        * The detached ``TargetRun`` coroutine tasks (untagged), created via
          ``asyncio.create_task`` in ``__dispatch_target``/
          ``_run_targets_of_build``. Cancelling the BuildRun task does not
          propagate to them, so during a build cancellation they stay blocked in
          the environment launch (e.g. an uninterruptible ``sky.stream_and_get``
          provisioning call). Cancelling them here propagates ``CancelledError``
          down to that launch so it aborts promptly (SkyPilot request api_cancel
          + partial-cluster teardown) instead of provisioning a cluster only to
          tear it down.
        * The tagged ``_process_event`` tasks, which do artifact registration and
          DB writes. Cancelling one mid-flight is acceptable on the cancel path:
          asyncio delivers ``CancelledError`` only at an ``await`` boundary, not
          mid-statement, and the build is being torn down regardless. They are
          cancelled+drained here (rather than filtered out) so they are not left
          as orphaned pending tasks.

        Draining the cancelled tasks lets each run's own cleanup (e.g. ``sky.down``)
        complete before the build finishes, so clusters are not leaked. The drain
        is *bounded* (``_INFLIGHT_CANCEL_DRAIN_TIMEOUT``): this runs ahead of
        teardown in ``_cleanup``, so a wedged child cleanup (a hung ``sky.down``,
        an endless helm backoff) would otherwise block the CANCELLED transition
        indefinitely. ``asyncio.wait`` does not kill the tasks on timeout, so any
        straggler keeps running in the background while the build proceeds.
        """
        inflight = [t for t in self.tasks if not t.done()]
        if not inflight:
            return
        logger.info("BuildRun._cleanup cancelling %d in-flight task(s)", len(inflight))
        for t in inflight:
            t.cancel()
        done, pending = await asyncio.wait(
            inflight, timeout=_INFLIGHT_CANCEL_DRAIN_TIMEOUT
        )
        # Consume each drained task's result. A child may finish carrying a real
        # exception (Run.run raises RunFailed; TargetRun._run re-raises ValueError)
        # rather than CancelledError; the previous gather(return_exceptions=True)
        # retrieved those implicitly, but asyncio.wait does not — without this the
        # exception is logged as an unretrieved task exception when the task is
        # GC'd. Skip cancelled tasks: .exception() would re-raise their
        # CancelledError, and a cancelled task never triggers that warning anyway.
        for t in done:
            if not t.cancelled():
                t.exception()
        if pending:
            logger.warning(
                "BuildRun._cleanup: %d in-flight task(s) did not drain within "
                "%ss after cancel; proceeding with teardown",
                len(pending),
                _INFLIGHT_CANCEL_DRAIN_TIMEOUT,
            )
            # Consume each straggler's eventual result so it is not later logged
            # as an unretrieved task exception when it finally completes.
            for t in pending:
                t.add_done_callback(lambda f: None if f.cancelled() else f.exception())
