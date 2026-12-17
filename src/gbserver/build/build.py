#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""
The build.
"""

import asyncio
import tempfile
import traceback
from copy import deepcopy
from pathlib import Path
from typing import Callable, Dict, List, Optional, Self, Tuple
from urllib.parse import urlparse

import yaml

from gbcommon.uri.space import SpaceURI
from gbcommon.uri.uri import URI
from gbserver.build.buildentity import BuildEntity
from gbserver.build.space import Space
from gbserver.build.target import Target
from gbserver.types.buildconfig import (
    BUILD_FILENAME,
    BuildConfig,
    BuildFailure,
    has_jinja_syntax,
    may_be_file_uri,
)
from gbserver.types.constants import FILE_SCHEME
from gbserver.types.stepconfig import (
    StepConfig,
    StepEnvironmentTypeConfig,
    StepInputsAcceptEnum,
    StepLauncherConfig,
)
from gbserver.types.validation import GBValidationErrors, GBValidationErrorType
from gbserver.utils.filesystem import sync_or_copy
from gbserver.utils.logger import get_logger
from gbserver.utils.utils import get_uuid

logger = get_logger(__name__)

BUILD_DIR = "build"


def _step_monitor_ref_errors(
    env_cfg: StepEnvironmentTypeConfig, launcher: StepLauncherConfig
) -> Tuple[List[str], List[str]]:
    """Resolve the monitors a launcher selects; return (fatal errors, warnings).

    Mirrors run-time monitor selection (``TargetStepRun``): only the monitors the
    launcher names, looked up in the active env class's ``env_cfg.monitors``, are
    resolved. Resolving each ``StepMonitorConfig`` via ``resolve_monitor_config``
    surfaces problems at build-validation time instead of at step-run time.

    The result separates *structural* problems from *transient* ones so build
    validation doesn't permanently invalidate a build on a flaky fetch:

    - **Fatal errors** (return[0]): a dangling/typo'd local ref, a ref cycle, a
      cross-type ref, an inline ``extra_event_configs`` misuse, or a launcher
      naming an undefined monitor — deterministic, so fail fast (build INVALID).
    - **Warnings** (return[1]): a :class:`MonitorFetchError` — a *remote* (e.g.
      git-hosted) monitor space that could not be fetched, which may be transient
      (network). These do not invalidate the build; the run retries the fetch.

    Args:
        env_cfg: The step's resolved environment-type config (active env class).
        launcher: The selected launcher, whose ``monitors`` names which monitors
            run.

    Returns:
        A ``(errors, warnings)`` pair of human-readable strings (no target/step
        prefix — the caller adds one).
    """
    # Local import avoids a build.py <-> targetsteprun.py import cycle
    # (targetsteprun imports build.target / build.targetstep).
    from gbserver.build.targetsteprun import MonitorFetchError, resolve_monitor_config

    errors: List[str] = []
    warnings: List[str] = []
    # Shared launcher->monitor selection (StepEnvironmentTypeConfig) — the same
    # rule TargetStepRun uses at run time, so validation can't drift from it.
    pairs, missing = env_cfg.select_launcher_monitors(launcher)
    for name in missing:
        errors.append(
            f"launcher requires monitor `{name}` not defined in the "
            "environment config"
        )
    for name, monitor in pairs:
        try:
            resolve_monitor_config(monitor)
        except MonitorFetchError as e:
            # Transient/remote fetch failure — don't permanently invalidate; the
            # run will retry. Structurally-bad refs (below) still fail fast.
            warnings.append(
                f"monitor `{name}` could not be fetched at validation ({e}); "
                "will retry at run time"
            )
        except ValueError as e:
            errors.append(f"monitor `{name}`: {e}")
    return errors, warnings


def _relative_file_path(uri: Optional[str]) -> Optional[str]:
    """Return the path of a relative ``file:`` (or bare-path) URI, else ``None``.

    Only plain relative paths qualify: absolute paths, ``file://host/...``
    forms, other schemes (``space://``, ``git+ssh://``, ...) and URIs with Jinja
    (whose real value is only known once rendered) are left alone.

    Args:
        uri: A build.yaml ``environment_uri`` or ``step_uri`` value.

    Returns:
        The relative path, or ``None`` when ``uri`` is not a plain relative path.
    """
    if not uri or has_jinja_syntax(uri) or not may_be_file_uri(uri, FILE_SCHEME):
        return None
    parsed = urlparse(uri, FILE_SCHEME)
    if parsed.netloc:
        return None
    path = parsed.path
    if not path or Path(path).is_absolute():
        return None
    return path


def _untemplated_prefix_uri(uristr: Optional[str]) -> Optional[URI]:
    """Parse the literal part of a (possibly templated) URI, for store routing.

    Output URIs are Jinja templates rendered at push time (e.g.
    ``cos://bucket/run/{{ unique_hash }}``), and parsing one renders it
    strictly, so an unrendered template fails to parse. Cutting it at the first
    template tag leaves a prefix that still routes to the same store.

    :param uristr: the URI string, or None.
    :returns: the parsed prefix, or None when there is none, or it doesn't parse
        (e.g. ``{{ ROOT }}/x``, whose scheme is itself templated).
    """
    if not uristr:
        return None
    tags = [i for i in (uristr.find("{{"), uristr.find("{%")) if i >= 0]
    prefix = uristr[: min(tags)] if tags else uristr
    # No scheme in the literal part: URI.get_uri would guess one (git).
    if ":" not in prefix:
        return None
    try:
        return URI.get_uri(prefix)
    except Exception:  # pylint: disable=broad-exception-caught
        logger.info("not routing output uri %s: no parseable literal prefix", uristr)
        return None


def _build_dir_candidate(path: str, build_dir: Path) -> Optional[Path]:
    """Return ``build_dir / path`` resolved, if it exists and stays inside ``build_dir``.

    Args:
        path: A relative path from a build.yaml URI.
        build_dir: The build's working copy of the build.yaml's directory.

    Returns:
        The resolved path, or ``None`` when it doesn't exist or resolves outside
        ``build_dir`` (e.g. through a symlink).
    """
    candidate = (build_dir / path).resolve()
    if build_dir.resolve() not in (candidate, *candidate.parents):
        return None
    return candidate if candidate.exists() else None


def _anchor_relative_file_uri(uri: Optional[str], build_dir: Path) -> Optional[str]:
    """Return ``uri`` resolved against ``build_dir`` when that's where it exists.

    A relative ``file:`` (or bare-path) URI is looked up from the current
    directory first, exactly as before, so every build that already resolves
    keeps its meaning.  Only when it doesn't exist there is it looked up in
    ``build_dir`` (the build's copy of the build.yaml's directory).  When it
    exists in both, the current directory's wins and a warning is logged: on a
    server the current directory is wherever gbserver started, so this explains
    a build's shipped environment or step being ignored.  ``..``
    segments are rejected by the build config's own validation, and a candidate
    that resolves outside ``build_dir`` (e.g. through a symlink) is ignored.

    The one exception is ``file:.`` (or ``.`` / ``./``), which always means
    ``build_dir`` itself: "." always exists from the current directory, so the
    current-directory-first rule would otherwise make it name wherever the
    process happened to start, never the build.  This lets a build keep its
    ``environment.yaml`` right next to its build.yaml and reference it as
    ``environment_uri: file:.``.

    Args:
        uri: A build.yaml ``environment_uri`` or ``step_uri`` value.
        build_dir: The build's working copy of the build.yaml's directory.

    Returns:
        The absolute ``file://`` URI of the copy in ``build_dir``, or ``None``
        when ``uri`` isn't a relative path, exists from the current directory,
        or isn't found in ``build_dir`` either.
    """
    path = _relative_file_path(uri)
    if path is None:
        return None
    if Path(path) == Path("."):
        return f"{FILE_SCHEME}://{build_dir.resolve()}"
    candidate = _build_dir_candidate(path, build_dir)
    if Path(path).exists():
        if candidate is not None and candidate != Path(path).resolve():
            logger.warning(
                "%s exists both in the current directory (%s) and next to the "
                "build.yaml (%s); using the current directory's",
                uri,
                Path(path).resolve(),
                candidate,
            )
        return None
    return f"{FILE_SCHEME}://{candidate}" if candidate is not None else None


def _anchor_relative_file_uris(config: BuildConfig, build_dir: Path) -> None:
    """Resolve the build's relative ``file:`` env and step URIs, in place.

    Each target's ``environment_uri`` and each step's ``step_uri`` that is a
    relative path found only in the build's own directory is rewritten to that
    absolute ``file://`` path (see :func:`_anchor_relative_file_uri`).  This lets
    a build ship its own environment or step next to its build.yaml (e.g. a step
    build test) and reference it as ``file:environments/<name>`` or
    ``file:steps/<name>``.  Anything else is left unchanged, so a path found
    nowhere still fails the existing "doesn't exist" validation.

    Args:
        config: The loaded build config; its URIs may be rewritten.
        build_dir: The build's working copy of the build.yaml's directory.
    """
    for target_name, target in config.targets.items():
        target.environment_uri = _anchor(
            f"target {target_name}: environment_uri", target.environment_uri, build_dir
        )
        for i, step in enumerate(target.steps):
            if step.step_uri is None:
                continue
            step.step_uri = _anchor(
                f"target {target_name} step {i}: step_uri", step.step_uri, build_dir
            )


def _anchor(label: str, uri: str, build_dir: Path) -> str:
    """Return ``uri`` anchored to ``build_dir`` if it should be, logging the change.

    Args:
        label: Names the URI in the log message (target, step, field).
        uri: The ``environment_uri`` or ``step_uri`` as loaded.
        build_dir: The build's working copy of the build.yaml's directory.

    Returns:
        The anchored ``file://`` URI (see :func:`_anchor_relative_file_uri`), or
        ``uri`` unchanged.
    """
    anchored = _anchor_relative_file_uri(uri, build_dir)
    if anchored is None:
        return uri
    logger.info("%s %s found relative to the build.yaml: %s", label, uri, anchored)
    return anchored


def unanchor_file_uri(uri: Optional[str], build_dir: Optional[Path]) -> Optional[str]:
    """Undo :func:`_anchor_relative_file_uri`: return ``uri`` as the build.yaml wrote it.

    An absolute ``file://`` URI inside ``build_dir`` is turned back into the
    build-relative ``file:<path>`` (``file:.`` for ``build_dir`` itself).  The
    anchored form names the build's per-run copy, whose path changes with every
    build, so anything compared across builds (e.g. the target definition hash
    used to skip targets that already ran) must use this form instead.

    Args:
        uri: An ``environment_uri`` or ``step_uri``, possibly anchored.
        build_dir: The build's working copy of the build.yaml's directory, or
            ``None`` when the build has none.

    Returns:
        The build-relative URI, or ``uri`` unchanged when it isn't inside
        ``build_dir``.
    """
    if not uri or build_dir is None:
        return uri
    prefix = f"{FILE_SCHEME}://"
    if not uri.startswith(prefix):
        return uri
    path = Path(uri[len(prefix) :])
    root = build_dir.resolve()
    if path != root and root not in path.parents:
        return uri
    return f"{FILE_SCHEME}:{path.relative_to(root)}"


class Build(BuildEntity):
    """Represents a single build."""

    # instance attributes
    build_id: str
    context: Optional[str] = None
    space: Optional[Space] = None
    event_q: asyncio.Queue
    targets: Dict[str, Target]
    allow_partial_builds: bool = False

    def __init__(
        self: Self,
        build_dir: Optional[Path] = None,
        build_id: Optional[str] = None,
        username: str = "",
        space: Optional[Space] = None,
        workspace_dir: Optional[Path] = None,
        event_q: Optional[asyncio.Queue] = None,
        targets: Optional[List[str]] = None,
        allow_partial_builds: bool = False,
        target_already_run_fn: Optional[
            Callable[[str], Optional[dict[str, list[str]]]]
        ] = None,
        **kwargs,
    ) -> None:
        if build_id is None:
            build_id = get_uuid()
        if event_q is None:
            logger.info("build %s No event queue was provided, creating...", build_id)
            event_q = asyncio.Queue()
        if targets is None:
            targets = []
        if build_dir is None:
            self.context = None
        self.build_id = build_id
        self.space = space
        self.event_q = event_q
        self.targets = {}
        self.allow_partial_builds = allow_partial_builds
        self.target_already_run_fn: Optional[
            Callable[[str], Optional[dict[str, list[str]]]]
        ] = target_already_run_fn
        logger.info(
            "build %s self.event_q: %s %s",
            self.build_id,
            id(self.event_q),
            self.event_q,
        )
        build_workspace_dir = (
            Path(tempfile.mkdtemp()) / self.build_id
            if workspace_dir is None
            else workspace_dir / self.build_id
        )
        new_build_dir = build_workspace_dir / BUILD_DIR
        logger.info("build %s final targets: %s", self.build_id, targets)
        try:
            if build_dir is None:
                logger.warning("build_dir was not specified")
            else:
                if not build_dir.is_dir():
                    raise ValueError(f"build_dir {build_dir} is not a valid directory")
                logger.info(
                    "loading build %s from a local directory %s",
                    self.build_id,
                    build_dir,
                )
                copied = sync_or_copy(str(build_dir) + "/", new_build_dir)
                if not copied:
                    raise BuildFailure(
                        f"failed to copy build directory from {build_dir} to {new_build_dir}"
                    )
            build_yaml_path = new_build_dir / BUILD_FILENAME
            logger.info("loading %s from path %s", BUILD_FILENAME, build_yaml_path)
            config = BuildConfig.from_yaml(
                build_yaml_path,
                context=self.context,
            )
            _anchor_relative_file_uris(config, new_build_dir)
            config = self.prune_build(config, targets)
            logger.info("Running with targets : %s", list(config.targets.keys()))
            super().__init__(
                build_id=self.build_id,
                event_q=event_q,
                build_workspace_dir=build_workspace_dir,
                username=username,
                type="build",
                config=config,
                dir=new_build_dir,
                **kwargs,
            )
            logger.info(
                "build %s after super.__init__ self.event_q: %s %s",
                self.build_id,
                id(self.event_q),
                self.event_q,
            )
        except Exception as e:
            logger.error("%s", traceback.format_exc())
            logger.error("error: %s", e)
            raise ValueError(f"Build {self.build_id} failed on creation") from e

    def assimilate(self: Self) -> None:
        """Processes a build"""
        self.targets = {}
        unresolvable_targets = []
        self_config = self.config
        assert isinstance(
            self_config, BuildConfig
        ), f"invalid build_config: {self_config}"
        for target_name, target_config in self_config.targets.items():
            try:
                self.targets[target_name] = Target(
                    build_id=self.build_id,
                    event_q=self.event_q,
                    target_name=target_name,
                    build_config_name=self_config.name,
                    config=target_config,
                    build_workspace_dir=self.build_workspace_dir,
                    space=self.space,
                    username=self.username,
                    context=self.context,
                    force_fetch=self.force_fetch,
                )
            except Exception as e:
                if self.allow_partial_builds:
                    logger.error("%s", traceback.format_exc())
                    logger.error(
                        "failed to load the target %s for build %s : %s",
                        target_name,
                        self.build_id,
                        e,
                    )
                    unresolvable_targets.append(target_name)
                    continue
                raise ValueError(
                    f"failed to load the target {target_name} for build {self.build_id} :"
                ) from e
        if len(unresolvable_targets) > 0:
            logger.error("Unresolvable targets : %s", unresolvable_targets)

    def prune_build(
        self: Self, config: BuildConfig, targets: Optional[List[str]] = None
    ) -> BuildConfig:
        """
        Prunes the build config based on the target and its dependencies.
        """
        if targets is None or len(targets) == 0:
            logger.info("no targets specified, not pruning the build")
            return config
        updated_config = deepcopy(config)
        updated_config.targets = {}
        pruned_targets: set[str] = set()
        to_crawl_targets = set(targets)
        while True:
            if len(to_crawl_targets) == 0:
                break
            target = to_crawl_targets.pop()
            if target in pruned_targets:
                continue
            pruned_targets.add(target)
            dependencies = self.get_dependencies(config, target)
            to_crawl_targets.update(dependencies)
        for target in pruned_targets:
            if target not in config.targets:
                raise ValueError(f"Unknown Target in dependencies : {target}")
            updated_config.targets[target] = config.targets[target]
        return updated_config

    def get_dependencies(self: Self, config: BuildConfig, target_name: str) -> set[str]:
        """Get the targets that the given target depends on."""
        if target_name not in config.targets:
            return set()
        inputs = config.targets[target_name].inputs
        if inputs is None:
            return set()
        dependencies: set[str] = set()
        for t_input in inputs.values():
            if t_input.binding is not None:
                binding_target_name, _ = t_input.get_binding_parts()
                dependencies.add(binding_target_name)
        return dependencies

    def __validate_step_uris(self: Self) -> GBValidationErrors:
        logger.info("validating the step URIs of the build")
        errors = GBValidationErrors()
        build_config = self.config
        assert isinstance(
            build_config, BuildConfig
        ), f"invalid build_config: {build_config}"
        for target_name, target in build_config.targets.items():
            err_prefix = f"Target `{target_name}`:"
            logger.info("checking env of: %s %s", err_prefix, target)
            target_env_uri: Optional[URI] = None
            try:
                target_env_uri = URI.get_uri(target.environment_uri)
                if not target_env_uri.exists():
                    err = f"{err_prefix} the env URI {target.environment_uri} doesn't exist"
                    errors.add(err=err, type=GBValidationErrorType.NOT_EXIST)
                # elif not target_env_uri.is_accessible():
                #     err = f"{err_prefix} the env URI {target.environment_uri} is not accessible"
                #     errors.add(err=err, type=GBValidationErrorType.NOT_EXIST)
            except Exception as e:
                err = (
                    f"{err_prefix} the env URI {target.environment_uri} is invalid: {e}"
                )
                errors.add(err=err)
            # Read the env's `type`, dir, and sub-type so step resolution (the
            # env-folder ownership check, env-class match and sub-type filter)
            # runs during validation as it does at build time.  The validator
            # runs before any TargetStep is instantiated, so without this scope
            # the thread-local has no env context and `space://steps/<name>` URIs
            # whose only on-disk variants live in the env dir tree or env-keyed
            # subdirs would be reported as unresolvable.
            env_class_name, env_subtype = self._read_env_types(target_env_uri)
            env_dir_uri = self.__env_dir_uri(target_env_uri)
            logger.info("checking the steps of the target: %s %s", target_name, target)
            with SpaceURI.with_current_env_class_name(
                env_class_name,
                env_dir_uri=env_dir_uri,
                env_subtype=env_subtype,
            ):
                for i, step in enumerate(target.steps):
                    err_prefix = f"Target `{target_name}` Step `{i}`:"
                    try:
                        target_step_uri = URI.get_uri(step.step_uri)  # type: ignore[arg-type]
                        if not target_step_uri.exists():
                            err = f"{err_prefix} the step URI {step.step_uri} doesn't exist"
                            errors.add(err=err, type=GBValidationErrorType.NOT_EXIST)
                            continue
                        # if not target_step_uri.is_accessible():
                        #     err = f"{err_prefix} the step URI {step.step_uri} is not accessible"
                        #     errors.add(err=err, type=GBValidationErrorType.NOT_EXIST)
                        #     continue
                    except Exception as e:
                        err = (
                            f"{err_prefix} the step URI {step.step_uri} is invalid: {e}"
                        )
                        errors.add(err=err)
        return errors

    def __validate_step_monitors(self: Self) -> GBValidationErrors:
        """Resolve each step's launcher-selected monitor refs at build creation.

        Restores fail-fast for monitor ``ref``s: a dangling/typo'd ref, a ref
        cycle, a cross-type ref, or a launcher naming an undefined monitor is
        reported here (build INVALID) instead of surfacing at step-run time. Only
        the monitors the selected launcher names in the target's active env class
        are checked, matching what ``TargetStepRun`` resolves at run time (no false
        positives). Iterates the materialized ``TargetStep``s, whose
        ``step_environment_config``/``launcher`` are set during assimilation.
        """
        logger.info("validating the step monitors of the build")
        errors = GBValidationErrors()
        for target_name, target in self.targets.items():
            for i, targetstep in enumerate(target.targetsteps):
                env_cfg = targetstep.step_environment_config
                launcher = targetstep.launcher
                # A missing env config / launcher is a distinct failure handled by
                # environment/launcher resolution — nothing to check here.
                if env_cfg is None or launcher is None:
                    continue
                fatal, transient = _step_monitor_ref_errors(env_cfg, launcher)
                for msg in fatal:
                    errors.add(
                        err=f"Target `{target_name}` Step `{i}`: {msg}",
                        type=GBValidationErrorType.NOT_EXIST,
                    )
                # Transient/remote fetch failures are warnings, not errors — they
                # must not turn a valid build INVALID on a network blip.
                for msg in transient:
                    errors.add_warning(
                        warning=f"Target `{target_name}` Step `{i}`: {msg}"
                    )
        return errors

    @staticmethod
    def __env_dir_path(target_env_uri: Optional[URI]) -> Optional[Path]:
        """Return the local directory ``Path`` for the target's env URI, or ``None``.

        Central guard for the validator's env-yaml reads: yields ``None`` when the
        env URI is unavailable or can't be materialized locally.  Both
        :meth:`__env_dir_uri` and :meth:`_read_env_types` build on this instead of
        re-deriving the path.

        A local (``file://`` / bare) env URI carries its directory directly in
        ``uri.path``.  A **git-backed** space, though, resolves
        ``space://environments/...`` to a ``GitURI`` whose ``uri.path`` is the repo
        *URL* path (e.g. ``/owner/repo.git@branch``), not a local clone — using it
        verbatim makes the validator miss ``environment.yaml`` and drop the env
        class, which in turn makes builtin ``space://steps/<name>`` URIs
        unresolvable.  So for such URIs we materialize the already-cached clone via
        ``get_path_in_repo_from_cache`` (honors any ``#subdirectory=`` fragment, no
        re-clone), mirroring :meth:`SpaceURI._uri_to_local_path`.

        Args:
            target_env_uri: The target's resolved ``environment_uri``, or ``None``.

        Returns:
            The env directory ``Path`` (local dir, or the reused git clone),
            or ``None`` when the URI is unavailable or can't be materialized.
        """
        if target_env_uri is None or target_env_uri.uri is None:
            return None
        # Local file:// (or bare) env URIs carry their dir directly in .path.
        env_path_str = target_env_uri.uri.path
        if env_path_str and Path(env_path_str).is_dir():
            return Path(env_path_str)
        # Git-backed space: materialize the (cached) clone, honoring any
        # #subdirectory= fragment — the same helper SpaceURI uses, so no re-clone.
        get_path_in_repo = getattr(target_env_uri, "get_path_in_repo_from_cache", None)
        if get_path_in_repo is not None:
            try:
                return get_path_in_repo()
            except Exception:  # pylint: disable=broad-except
                # A clone failure (network/auth) is non-fatal: degrade to
                # "can't inspect" so the facet is silently skipped, as before.
                return None
        return Path(env_path_str) if env_path_str else None

    @staticmethod
    def __env_dir_uri(target_env_uri: Optional[URI]) -> Optional[str]:
        """Return a ``file://`` URI for the resolved env directory, or ``None``.

        Feeds ``SpaceURI``'s env-folder ownership check during validation, so
        steps in the env's own ``steps/`` folder resolve, alongside shared ones
        (any ``steps/`` with no ``environment.yaml`` beside it).
        Builds on
        :meth:`__env_dir_path`, so a git-backed env resolves to its reused local
        clone; returns ``None`` only when the env URI is unavailable or can't be
        materialized locally.
        """
        env_path = Build.__env_dir_path(target_env_uri)
        return f"file://{env_path}" if env_path is not None else None

    @staticmethod
    def _read_env_types(
        target_env_uri: Optional[URI],
    ) -> Tuple[Optional[str], Optional[str]]:
        """Read ``type`` and ``subtype`` from the target's env yaml.

        Returns ``(class_name, subtype)`` for scoping step URI validation: the
        class name (e.g. ``"K8s"``, ``"Skypilot"``) drives the env-class-match
        tier, and the sub-type drives the per-step ``subtypes`` filter.  Either
        element is ``None`` when the env URI is unavailable, can't be materialized
        locally (:meth:`__env_dir_path` handles both ``file://`` and git-backed
        env dirs), or its yaml can't be parsed — that facet is then silently
        skipped.

        Lightweight on purpose: skips the full ``Environment.get_environment``
        instantiation (which requires an event_q and runs side effects); the
        validator only needs these fields.
        """
        env_path = Build.__env_dir_path(target_env_uri)
        if env_path is None:
            return None, None
        env_yaml = env_path / "environment.yaml"
        if not env_yaml.is_file():
            return None, None
        try:
            with open(env_yaml, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError):
            return None, None
        if not isinstance(data, dict):
            return None, None
        type_val = data.get("type")
        class_name = type_val if isinstance(type_val, str) and type_val else None
        subtype_val = data.get("subtype")
        subtype = subtype_val if isinstance(subtype_val, str) and subtype_val else None
        return class_name, subtype

    def __input_exists(self: Self, target_name: str, uri: URI) -> bool:
        """Check an input against the store its target's environment pulls from.

        Uses the target's loaded environment (:meth:`Environment.input_exists`)
        so stores needing settings or credentials (e.g. S3/COS) are checked as
        that environment will use them. Falls back to ``uri.exists()`` when the
        target has no environment (e.g. it failed to load).

        :param target_name: the target the input belongs to.
        :param uri: the input URI.
        :returns: whether the input exists.
        """
        target = (getattr(self, "targets", None) or {}).get(target_name)
        environment = getattr(target, "environment", None)
        if environment is None:
            return uri.exists()
        return environment.input_exists(uri)

    def __unsupported_store_error(
        self: Self, target_name: str, uri: URI, direction: str
    ) -> Optional[str]:
        """Say why the target's environment can't pull/push ``uri``, if it can't.

        :param target_name: the target the input or output belongs to.
        :param uri: the input or output URI.
        :param direction: ``"pull"`` (an input) or ``"push"`` (an output).
        :returns: the unsupported-store message, or None when supported, or when
            the target has no loaded environment (it failed to load; that error
            is reported elsewhere).
        """
        target = (getattr(self, "targets", None) or {}).get(target_name)
        environment = getattr(target, "environment", None)
        if environment is None:
            return None
        return environment.unsupported_store_error(uri, direction)

    def __validate_target_outputs(self: Self) -> GBValidationErrors:
        """Reject outputs whose store the target's environment can't push to.

        Without this, the error surfaces only when the push runs, after the
        target's workload has finished. Output URIs are templates rendered at
        push time, so the store is matched on the literal prefix before the
        first template tag (see :func:`_untemplated_prefix_uri`); an output
        with no usable prefix (e.g. ``{{ ROOT }}/x``) is still checked when it
        is pushed.

        :returns: the validation errors.
        """
        errors = GBValidationErrors()
        build_config = self.config
        assert isinstance(build_config, BuildConfig), f"invalid: {build_config}"
        for target_name, target in build_config.targets.items():
            for output_name, output in (target.outputs or {}).items():
                output_uri = _untemplated_prefix_uri(output.uri)
                if output_uri is None:
                    continue
                message = self.__unsupported_store_error(
                    target_name, output_uri, "push"
                )
                if message is not None:
                    errors.add(
                        f"Target `{target_name}` Output `{output_name}`: {message}"
                    )
        return errors

    def __validate_target_inputs(self: Self) -> GBValidationErrors:
        logger.info("validating the inputs of the build")
        errors = GBValidationErrors()
        build_config = self.config
        assert isinstance(
            build_config, BuildConfig
        ), f"invalid build_config: {build_config}"
        for target_name, target in build_config.targets.items():
            logger.info("checking inputs of the target: %s %s", target_name, target)
            if target.inputs is None:
                continue
            for target_input_name, target_input in target.inputs.items():
                err_prefix = f"Target `{target_name}` Input `{target_input_name}`:"
                logger.info("checking: %s %s", err_prefix, target_input)
                if target_input.uri is None:
                    continue
                logger.info("checking if input URI is valid: %s", target_input.uri)
                try:
                    target_input_uri = URI.get_uri(
                        target_input.uri,
                        secrets=self.space.get_secrets() if self.space else None,
                    )
                    # Before the existence check, which for an unsupported store
                    # would give a misleading store/network error instead.
                    message = self.__unsupported_store_error(
                        target_name, target_input_uri, "pull"
                    )
                    if message is not None:
                        errors.add(err=f"{err_prefix} {message}")
                        continue
                    if not self.__input_exists(target_name, target_input_uri):
                        err = f"{err_prefix} the input URI {target_input.uri} doesn't exist"
                        errors.add(err=err, type=GBValidationErrorType.NOT_EXIST)
                        continue
                    # if not target_input_uri.is_accessible():
                    #     err = f"{err_prefix} the input URI {target_input.uri} is not accessible"
                    #     errors.add(err=err, type=GBValidationErrorType.NOT_EXIST)
                    #     continue
                except Exception as e:
                    err = (
                        f"{err_prefix} the input URI {target_input.uri} is invalid: {e}"
                    )
                    errors.add(err=err)
        return errors

    def __validate_step_inputs_and_outputs(self: Self) -> GBValidationErrors:
        logger.info("validating the inputs and outputs to each step")
        errors = GBValidationErrors()
        build_config = self.config
        assert isinstance(
            build_config, BuildConfig
        ), f"invalid build_config: {build_config}"
        for target_name, target in build_config.targets.items():
            logger.info(
                "checking inputs/outputs of the target: %s %s", target_name, target
            )
            err_prefix = f"Target `{target_name}`"
            target_inputs = target.inputs
            target_outputs = target.outputs
            if target_inputs is None and target_outputs is None:
                errors.add_warning(f"Target `{target_name}` has no inputs or outputs")
                continue
            if len(target.steps) == 0:
                errors.add_warning(f"Target `{target_name}` has no steps")
                continue
            curr_target = self.targets[target_name]
            for i, targetstep in enumerate(curr_target.targetsteps):
                step_err_prefix = f"{err_prefix} Step `{i}`"
                step_yaml = targetstep.step.config
                assert isinstance(
                    step_yaml, StepConfig
                ), f"invalid step_yaml: {step_yaml}"
                logger.info("validating against step.yaml inputs")
                for req_input, expected_input in step_yaml.inputs.required.items():
                    err_prefix1 = f"{step_err_prefix} Required input `{req_input}` of type `{expected_input.type}`"
                    if target_inputs is None or req_input not in target_inputs:
                        errors.add(f"{err_prefix1} is missing")
                        continue
                    errors.add(expected_input.validation, prefix=err_prefix1 + " ")
                    actual_input = target_inputs[req_input]
                    # Truthiness, not `!= ""`: an unset uri is None, and None != "" would
                    # flag every bound input as a uri -- refusing a binding-only input.
                    if actual_input.uri:
                        if StepInputsAcceptEnum.URI not in expected_input.accept:
                            errors.add(f"{err_prefix1} does not accept uri")
                    elif actual_input.binding:
                        if StepInputsAcceptEnum.BINDING not in expected_input.accept:
                            errors.add(f"{err_prefix1} does not accept binding")
                for opt_input, expected_input in step_yaml.inputs.optional.items():
                    err_prefix1 = f"{step_err_prefix} Optional input `{opt_input}` of type `{expected_input.type}`"
                    if target_inputs is None or opt_input not in target_inputs:
                        continue
                    errors.add(expected_input.validation, prefix=err_prefix1 + " ")
                    actual_input = target_inputs[opt_input]
                    if actual_input.uri:
                        if StepInputsAcceptEnum.URI not in expected_input.accept:
                            errors.add(f"{err_prefix1} does not accept uri")
                    elif actual_input.binding:
                        if StepInputsAcceptEnum.BINDING not in expected_input.accept:
                            errors.add(f"{err_prefix1} does not accept binding")
                if not step_yaml.inputs.allow_unknown:
                    if target_inputs is not None:
                        x1 = set(step_yaml.inputs.required.keys())
                        x2 = set(step_yaml.inputs.optional.keys())
                        x3 = x1.union(x2)
                        y1 = set(target_inputs.keys())
                        extras = y1 - x3
                        if len(extras) > 0:
                            errors.add(
                                f"{step_err_prefix} found extra inputs that are not allowed: {extras}"
                            )
                logger.info("validating against step.yaml outputs")
                target_outputs_keys: set[str] = (
                    set() if target_outputs is None else set(target_outputs.keys())
                )
                all_target_outputs = set(target_outputs_keys)
                for req_output, expected_output in step_yaml.outputs.required.items():
                    err_prefix1 = f"{step_err_prefix} Required output `{req_output}` of type `{expected_output.type}`"
                    if req_output not in target_outputs_keys:
                        errors.add(f"{err_prefix1} is missing")
                        continue
                    errors.add(expected_output.validation, prefix=err_prefix1 + " ")
                    all_target_outputs.remove(req_output)
                for opt_output, expected_output in step_yaml.outputs.optional.items():
                    err_prefix1 = f"{step_err_prefix} Optional output `{opt_output}` of type `{expected_output.type}`"
                    if opt_output not in target_outputs_keys:
                        continue
                    errors.add(expected_output.validation, prefix=err_prefix1 + " ")
                    all_target_outputs.discard(opt_output)
                if len(all_target_outputs) > 0:
                    outputs_str = ", ".join(f"`{x}`" for x in all_target_outputs)
                    errors.add_warning(
                        f"{err_prefix} The outputs {outputs_str} are not provided by any of the target's steps."
                        + " This could be because some steps do not have an I/O schema defined.",
                    )
                if not step_yaml.outputs.allow_unknown:
                    if target_outputs is not None:
                        x1 = set(step_yaml.outputs.required.keys())
                        x2 = set(step_yaml.outputs.optional.keys())
                        x3 = x1.union(x2)
                        y1 = set(target_outputs.keys())
                        extras = y1 - x3
                        if len(extras) > 0:
                            errors.add(
                                f"{step_err_prefix} found extra outputs that are not allowed: {extras}"
                            )
        return errors

    def validate(self: Self) -> GBValidationErrors:
        """Validate the build."""
        logger.info("validating the build")
        errors = GBValidationErrors()
        build_config = self.config
        if not isinstance(build_config, BuildConfig):
            errors.add(f"the build config is invalid: {type(build_config)}")
            return errors
        # In case build_config was changed after __init__
        errors.add(build_config.my_validate())
        errors.add(self.__validate_step_uris())
        errors.add(self.__validate_step_monitors())
        errors.add(self.__validate_target_inputs())
        errors.add(self.__validate_target_outputs())
        errors.add(self.__validate_step_inputs_and_outputs())
        for t in self.targets.values():
            errors.add(t.val_errors)  # propagate warnings from child entities
        logger.info(
            "validated the build and found %d errors %d warnings",
            len(errors),
            len(errors.warnings),
        )
        return errors
