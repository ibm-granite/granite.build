#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""
The step inside a Target.
"""

import os
import shutil
import tempfile
from asyncio import Queue
from copy import deepcopy
from enum import Enum
from glob import glob
from pathlib import Path
from typing import Any, Dict, List, Optional, Self, Set

import yaml

from gbcommon.uri.space import SpaceURI
from gbcommon.uri.uri import URI
from gbcommon.utils.template_refs import missing_variables, referenced_variables
from gbserver.build.buildentity import BuildEntity
from gbserver.build.step import STEP_FILE_NAME, Step
from gbserver.environment.environment import Environment
from gbserver.types.buildconfig import BuildTargetConfig, BuildTargetStepConfig
from gbserver.types.constants import (
    CODE_GBSERVER_BUILTINS_STEPS_GBSTEP_DIR,
    GB_ENVIRONMENT,
    GBSERVER_SIDECAR_MONITORING_IMAGE_TAG,
)
from gbserver.types.stepconfig import (
    StepConfig,
    StepEnvironmentTypeConfig,
    StepLauncherConfig,
    StepMonitorConfig,
)
from gbserver.types.validation import GBValidationErrors, GBValidationWarningType
from gbserver.utils.filesystem import (
    fill_templates_in_dir,
    merge_config_dirs,
    merge_dicts,
    sync_or_copy,
)
from gbserver.utils.logger import get_logger
from gbserver.utils.redaction import redact_sensitive
from gbserver.utils.step_image import get_sidecar_image, get_step_image
from gbserver.utils.template import fill_template
from gbserver.utils.utils import random_string
from gbserver.validators.validator import GBValidator

CONFIG_KEY = "config"
LAUNCHER_CONFIG = "launcher_config"
ENVIRONMENT_CONFIG = "environment_config"
ENVIRONMENT_CONFIGS = "environment_configs"
MONITOR_CONFIG = "monitor_config"
LAUNCHER_KEY = "launchers"
STEP_CONFIG_KEY_GB = "gb"
STEP_CONFIG_KEY_USE_BASESTEP = "use_basestep"
MONITORING_IMAGE_TAG = "monitoring_image_tag"
MONITORING_SIDECAR_IMAGE = "monitoring_sidecar_image"
GB_ENV = "gb_environment"
STEP_IMAGE = "step_image"
# The render-context key for the target's environment: build and step configs
# reference its variables as {{ environment.variables.NAME }}.
ENVIRONMENT_KEY = "environment"

logger = get_logger(__name__)


class UndefinedEnvironmentVariable(ValueError):
    """A step config references an environment variable its environment doesn't define."""


# Step-config values a render does not fill (skip_keys in TargetStepRun).
_UNRENDERED_KEYS = frozenset({"field_value_template"})


def _template_strings(obj: Any) -> List[str]:
    """Every string value in a nested config that a step-config render fills.

    Args:
        obj: A config value: a mapping, a list or tuple, or a scalar.

    Returns:
        The string values found, in no particular order. Mapping keys are not
        included (the render leaves them as written), nor values under a key the
        render skips (``field_value_template``).
    """
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [
            s
            for k, v in obj.items()
            if k not in _UNRENDERED_KEYS
            for s in _template_strings(v)
        ]
    if isinstance(obj, (list, tuple)):
        return [s for item in obj for s in _template_strings(item)]
    return []


def referenced_environment_variables(config: Any) -> Set[str]:
    """The environment variables a step config references.

    Args:
        config: An unrendered step config (build.yaml or step.yaml), as loaded.

    Returns:
        The names used as ``{{ environment.variables.NAME }}``, excluding
        references guarded by a ``default`` filter or a method call (see
        ``gbcommon.utils.template_refs``).
    """
    return referenced_variables(_template_strings(config), ENVIRONMENT_KEY)


def missing_environment_variables(
    config: Any, variables: Optional[Dict[str, str]]
) -> List[str]:
    """The environment variables a config references that ``variables`` doesn't define.

    Step configs are rendered leniently (an unknown name is left as written for a
    later pass), so without this check a missing variable would reach the launcher
    as a literal ``{{ environment.variables.NAME }}``.

    Args:
        config: An unrendered step config (build.yaml or step.yaml), as loaded.
        variables: The environment's ``variables``, or None when it defines none.

    Returns:
        The missing names, sorted and without duplicates.
    """
    return missing_variables(
        _template_strings(config), ENVIRONMENT_KEY, variables or {}
    )


def _convert_enums_to_values(obj: Any) -> Any:
    """Recursively convert enum values to their string representation for YAML serialization."""
    if isinstance(obj, Enum):
        return obj.value
    if isinstance(obj, dict):
        return {k: _convert_enums_to_values(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_convert_enums_to_values(item) for item in obj)
    return obj


# The gbstep scaffold's backend template dirs that a launch may read.
_LSF_SCAFFOLD_DIR = "lsf_scripts"
_K8S_SCAFFOLD_DIR = "helm-charts"
_BACKEND_SCAFFOLD_DIRS = (_LSF_SCAFFOLD_DIR, _K8S_SCAFFOLD_DIR)

# Maps a known environment type to the single scaffold dir its backend reads at
# launch (or None when the backend reads neither). env_type may arrive
# capitalized (from environment.type, e.g. "K8s"/"Lsf"), lowercase (from an
# environment_configs dict key, e.g. "k8s"/"lsf" — see env_type resolution in
# merge_handle_configs), or as a backend-equivalent alias (e.g. "kubernetes",
# which several real cluster environment.yaml files use for the K8s backend) —
# so keys are lowercase and aliases are enumerated. A type listed with None is a
# known backend that reads no scaffold dir (Bash/Docker/RunPod/Skypilot): both
# lsf_scripts and helm-charts are pruned. A type NOT listed at all is unknown
# and prunes nothing — see _copy_basestep_scaffold.
_ENV_TYPE_KEEP_DIR = {
    "lsf": _LSF_SCAFFOLD_DIR,
    "k8s": _K8S_SCAFFOLD_DIR,
    "kubernetes": _K8S_SCAFFOLD_DIR,
    "bash": None,
    "docker": None,
    "runpod": None,
    "skypilot": None,
    "skypilot_managed": None,
}


def _step_slug_from_uri(step_uri: Optional[str]) -> str:
    """Return the step-TYPE slug from a step URI.

    The slug is the last non-empty path segment, e.g.
    ``space://steps/hfpull`` -> ``"hfpull"``. A bare slug is returned as-is.

    The leaf is used *by design*, even for a nested (multi-segment) step:
    ``space://steps/distill/foo`` -> ``"foo"``. This slug keys the
    environment.yaml ``config.steps.<type>`` per-step-type override lookup (see
    :func:`_env_step_config`), which supplies type-level defaults (``zone``,
    ``launcher_config``, ...), not per-instance ones. The leaf is the step's
    *type* identity: it is also what feeds ``STEP_NAME`` and hence
    ``IMAGE_NAME``/``SPACE_NAME`` in ``steps/common.mk`` (both of which must be
    slash-free). So a nested ``distill/foo`` and a flat ``steps/foo``
    deliberately share the same ``config.steps.foo`` env defaults, as do
    ``a/foo`` and ``b/foo`` — steps sharing a leaf share this type identity. The
    full slash-preserving nesting is still preserved end-to-end for the step's
    *identity* URI and publish path (``space://steps/distill/foo``); only this
    env-level type-override key is intentionally the leaf.

    :param step_uri: the step URI (``self.step_uri``), or ``None``.
    :returns: the slug, or ``""`` when ``step_uri`` is empty/``None``.
    """
    if not step_uri:
        return ""
    return step_uri.rstrip("/").rsplit("/", 1)[-1]


def _env_step_config(env_config: Optional[dict], step_slug: str) -> dict:
    """Return the top-level ``config`` override for ``step_slug``.

    Reads ``env_config["steps"][step_slug]`` (the environment.yaml
    ``config.steps.<type>`` map) and returns its top-level keys. The
    ``environment_configs`` sibling is intentionally dropped: it belongs to the
    Phase-2 launcher/resources subtree, not the top-level ``config`` subtree.

    :param env_config: the environment.yaml ``config:`` block
        (``self.environment.config.config``), or ``None``.
    :param step_slug: the step-type slug from :func:`_step_slug_from_uri`.
    :returns: a deep-copied dict of top-level config keys (possibly empty), safe
        to mutate without affecting the live environment config. Never ``None``.
        Logs at INFO when an override is applied, and at DEBUG (with the
        configured slugs) when ``config.steps`` is set but has no entry for
        ``step_slug`` — so a silently-unmatched override (e.g. a typo, or the
        ``gbstep`` default-step slug) is diagnosable.
    """
    if not isinstance(env_config, dict):
        return {}
    steps = env_config.get("steps")
    if not isinstance(steps, dict) or not steps:
        return {}
    entry = steps.get(step_slug)
    if not isinstance(entry, dict):
        # ``config.steps`` is configured, but has no (dict) entry for this step
        # type. Log the miss with the configured slugs so an override that
        # silently did not apply — a typo, or an attempt to steer the default
        # base step (whose slug is ``gbstep``: an omitted ``step_uri`` defaults
        # there, not to ``command``/``hfpull``/…) — is diagnosable. Fires once
        # per unlisted step, so it is DEBUG, not INFO.
        logger.debug(
            "No config.steps override for step slug '%s'; configured slugs: %s",
            step_slug,
            sorted(steps.keys()),
        )
        return {}
    # Deep-copy the values: they are held by reference on the long-lived
    # ``self.environment.config.config``. ``merge_dicts`` copies base-only keys
    # by reference, so returning the live nested dicts (e.g. ``launcher_config``)
    # would let a later step's in-place mutation corrupt the environment config
    # for every subsequent step in the run.
    overrides = {k: deepcopy(v) for k, v in entry.items() if k != "environment_configs"}
    logger.info(
        "Applying environment config.steps['%s'] defaults (keys: %s)",
        step_slug,
        sorted(overrides.keys()),
    )
    return overrides


def _seed_step_config_with_env_defaults(
    env_config: Optional[dict],
    step_uri: Optional[str],
    step_default_config: dict,
) -> dict:
    """Seed the step-config merge base with environment per-step-type defaults.

    The environment per-step-type override is the lowest precedence layer; the
    ``step_default.yaml`` config is merged on top of it (and the caller then
    layers step.yaml and build.yaml above that). Returns a new dict.

    :param env_config: the environment.yaml ``config:`` block, or ``None``.
    :param step_uri: the step URI used to derive the step-type slug.
    :param step_default_config: the ``config`` block from ``step_default.yaml``.
    :returns: the merged base dict (env defaults overridden by step defaults).
    """
    env_defaults = _env_step_config(env_config, _step_slug_from_uri(step_uri))
    return merge_dicts(env_defaults, step_default_config)


def _copy_basestep_scaffold(temp_path: Path, env_type: str) -> None:
    """Copy the gbstep base-step scaffold into ``temp_path`` for ``env_type``,
    then drop the backend template dirs the active environment won't use.

    The gbstep scaffold ships every backend's launch templates side by side
    (bash_scripts/, lsf_scripts/, helm-charts/), but only the active
    environment's backend reads its own dir at launch (Lsf -> lsf_scripts,
    K8s -> helm-charts); the others are dead files for this run. Worse,
    helm-charts/ values-default.yaml embeds the monitor config
    via ``{{ monitor_config | to_yaml }}``, which carries the
    intentionally-unfilled ``{{ fields.data.path }}`` template (resolved later
    at log-parse time). When a later strict templating pass renders a dir the
    active environment doesn't use, it re-evaluates that template with no
    ``fields`` in scope and fails the whole step on creation. So e.g. a bash
    standalone build must never materialize or render LSF/Helm at all.

    Ideally we wouldn't copy the unused backends' dirs in the first place. But
    the copy is a single recursive sync of the whole scaffold, and trimming it
    up front risks subtle breakage for environments that may rely on incidental
    scaffold contents. To stay safe against those existing per-environment
    behaviors, we do a post-copy deletion of the inactive backend dirs here
    instead — a smaller, reversible change than reworking what gets copied.

    When ``env_type`` isn't a *known* type we prune *nothing*: an unrecognized
    env must not silently delete every backend's scaffold dir (which previously
    wiped helm-charts — and its bundled gbstepbase library subchart — for a K8s
    build whose env declared the "kubernetes" alias, breaking the helm render
    with `no template "gbstepbase.app"`). Keeping a dir the active backend never
    reads is harmless; deleting one it needs is not.
    """
    base_step_src = CODE_GBSERVER_BUILTINS_STEPS_GBSTEP_DIR
    sync_or_copy(str(base_step_src) + "/", temp_path, delete=False)

    key = env_type.lower()
    if key not in _ENV_TYPE_KEEP_DIR:
        # Unknown env type — don't risk deleting a dir the active backend may
        # depend on. Leave the scaffold intact.
        return

    # Known backend: keep its one dir (or none) and prune the rest.
    keep_dir = _ENV_TYPE_KEEP_DIR[key]
    for dir_name in _BACKEND_SCAFFOLD_DIRS:
        if dir_name == keep_dir:
            continue
        stale_dir = temp_path / dir_name
        if stale_dir.is_dir():
            shutil.rmtree(stale_dir, ignore_errors=True)


class TargetStep(BuildEntity):
    """A single step in a target of a build."""

    step: Step
    step_environment_config: StepEnvironmentTypeConfig
    launcher: StepLauncherConfig
    monitors: Dict[
        str, StepMonitorConfig
    ]  # to keep a map of launcher's monitor name to the StepMonitorConfig class
    validator_map: Dict[str, GBValidator]
    parent_target_config: Optional[BuildTargetConfig] = None
    target_step_index: int = -1
    # The environment variables the step's build.yaml and step.yaml configs
    # reference, set when the configs are merged (_check_environment_variables).
    environment_variable_refs: frozenset = frozenset()

    def __init__(
        self: Self,
        build_id: str,
        event_q: Queue,
        targetstep: BuildTargetStepConfig,
        target_name: str,
        environment: Environment,
        build_workspace_dir: Path,
        target_dir: Path,
        username: Optional[str] = "",
        context: Optional[str] = None,
        force_fetch: bool = False,
        parent_target_config: Optional[BuildTargetConfig] = None,
        target_step_index: int = -1,
        **kwargs,
    ) -> None:
        """Checks if a step is valid and loads it"""
        self.validator_map = {}
        self.monitors = {}
        self.parent_target_config = parent_target_config
        # Scope the active env's step-discovery context on SpaceURI so that
        # any `space://steps/...` URIs resolved during step assimilation pick
        # a copy that matches this env, from the earliest base_uri holding one
        # (the space's own steps/<name> first; within a base, the env's own
        # steps/ over shared copies, then the most specific shared copy), else
        # the env-agnostic fallback location.
        with SpaceURI.with_current_env(environment):
            self.step = Step(
                stepuri=targetstep.step_uri, context=context, force_fetch=force_fetch  # type: ignore[arg-type]
            )
            self.step_uri = targetstep.step_uri
            self.target_name = target_name
            self.target_step_index = target_step_index
            self.environment = environment
            targetstep_dir = target_dir / os.path.basename(self.step.dir) / random_string()  # type: ignore[arg-type]
            self.context = context
            sync_or_copy(str(self.step.dir) + "/", targetstep_dir)
            merge_config_dirs(self.step.dir, targetstep.config_dir, targetstep_dir)  # type: ignore[arg-type]
            self.step = Step(str(targetstep_dir))
        super().__init__(
            build_id=build_id,
            event_q=event_q,
            build_workspace_dir=build_workspace_dir,
            username=username,  # type: ignore[arg-type]
            type="targetstep",
            config=targetstep,
            dir=targetstep_dir,
            force_fetch=force_fetch,
            **kwargs,
        )

    def __get_validator_context(self: Self) -> dict:
        step_dir = self.step.step_yaml_path.parent
        context = {
            "dir": step_dir,
        }
        return context

    def is_dry_run_compatible(self: Self) -> bool:
        """
        Returns True if the step supports dry run.
        """
        step_config = self.step.config
        assert isinstance(step_config, StepConfig)
        return step_config.is_dry_run_compatible

    def init_validators(self):
        step_config = self.step.config
        self.validator_map = {}
        context = self.__get_validator_context()

        if len(step_config.validators) > 0:
            logger.info(
                "initializing %d env agnostic validators", len(step_config.validators)
            )
            for validator_name, validator_config in step_config.validators.items():
                try:
                    if validator_name in self.validator_map:
                        logger.warning(
                            "the validator name %s already exists, replacing...",
                            validator_name,
                        )
                    validator = GBValidator.get_validator(
                        validator_config=validator_config, context=context
                    )
                    self.validator_map[validator_name] = validator
                    logger.info(
                        "initialized validator %s %s", validator_name, validator
                    )
                except Exception as e:
                    raise ValueError(
                        f"failed to load the validator {validator_name} {validator_config} :"
                    ) from e
        # env specific validators
        # Only run if step_environment_config has been resolved (i.e., after merged config)
        if (
            self.step_environment_config is not None
            and len(getattr(self.step_environment_config, "validators", {})) > 0
        ):
            logger.info(
                "initializing %d env specific validators",
                len(self.step_environment_config.validators),
            )
            for (
                validator_name,
                validator_config,
            ) in self.step_environment_config.validators.items():
                try:
                    if validator_name in self.validator_map:
                        logger.warning(
                            "the validator name %s already exists, replacing...",
                            validator_name,
                        )
                    validator = GBValidator.get_validator(
                        validator_config=validator_config, context=context
                    )
                    self.validator_map[validator_name] = validator
                except Exception as e:
                    raise ValueError(
                        f"failed to load the validator {validator_name} {validator_config} :"
                    ) from e

    def load_step_default_config(self, step_default_file_path: Path, full_config: dict):
        """
        Load, render, and return a StepConfig object from a step_default.yaml file.
        This is used when a step.yaml is missing.
        """
        if not step_default_file_path.exists():
            raise FileNotFoundError(
                f"step_default.yaml not found at {step_default_file_path}"
            )

        # --- Render template ---
        raw_text = step_default_file_path.read_text()
        rendered_text = fill_template(
            raw_text, full_config, strict=False, source=str(step_default_file_path)
        )
        step_cfg_base = yaml.safe_load(rendered_text) or {}

        self.step_default_file_path = step_default_file_path

        return step_cfg_base

    def _resolve_environment_and_launcher(self, step_config):
        """Resolve environment config and launcher based on current environment type."""
        if not getattr(self.environment, "type", None):
            logger.warning(
                "No environment type found — skipping environment resolution."
            )
            self.step_environment_config = None
            self.launcher = None
            self.launcher_name = ""
            return

        env_type = self.environment.type
        env_configs = step_config.environment_configs or {}

        self.step_environment_config = env_configs.get(env_type) or env_configs.get(
            env_type.lower()
        )
        if self.step_environment_config is None:
            logger.warning(
                f"The environment '{env_type}' was not found in step config; "
                f"falling back to default environment config (if any)."
            )
            if "default" in env_configs:
                self.step_environment_config = env_configs["default"]
            elif len(env_configs) > 0:
                first_env = next(iter(env_configs.keys()))
                logger.warning(
                    f"Using first available environment config: '{first_env}'"
                )
                self.step_environment_config = env_configs[first_env]
            else:
                raise ValueError(
                    f"No usable environment configs found for step {self.step_uri}"
                )

        if len(self.step_environment_config.launchers) == 0:
            raise ValueError(
                f"The environment '{env_type}' has no launchers: {self.step_environment_config}"
            )

        self_config = self.config
        assert isinstance(self_config, BuildTargetStepConfig)

        launcher_name = self_config.launcher
        if not launcher_name:
            launcher_name = self.step_environment_config.default_launcher
        if not launcher_name:
            launcher_names = sorted(self.step_environment_config.launchers.keys())
            launcher_name = launcher_names[0]
        if launcher_name not in self.step_environment_config.launchers:
            raise ValueError(
                f"Failed to find the launcher '{launcher_name}' in "
                f"{self.step_environment_config.launchers.keys()}"
            )

        self.launcher_name = launcher_name
        self.launcher = self.step_environment_config.launchers[launcher_name]

    def assimilate(self):
        # Merge step configurations
        self._merge_step_configs()
        step_config = self.step.config

        self._resolve_environment_and_launcher(step_config)

        # Initialize validators after final config is ready
        self.init_validators()

        logger.info(
            "for the target %s step %s using the launcher %s : %s",
            self.target_name,
            self.step_uri,
            self.launcher_name,
            self.launcher,
        )

    def merge_handle_configs(
        self,
        step_default_file_path,
        full_config,
        targetstep_config_unfilled,
        step_config_from_step=None,
        step_file_path=None,
        use_basestep=True,
        step_file_exists=False,
    ):
        """
        Merge configs in order:
            base_step (step_default.yaml) <- step.yaml <- build.yaml
        Returns merged and unfilled step and build config dicts, merged environment configs, and merged step dir and other metadata.
        """

        step_cfg_base = self.load_step_default_config(
            step_default_file_path, full_config
        )

        base_step_config = dict(step_cfg_base)
        base_step_config["config"] = step_cfg_base.get("config", {})

        # --- Merge configs ---
        # Base layer: environment.yaml per-step-type defaults (config.steps.<type>),
        # overridden by the step_default.yaml config merged on top. The step.yaml and
        # build.yaml layers below then override this base (see the per-step env config
        # design spec). env_cfg_block comes from the active environment's config
        # block; guard defensively since self.environment can be unset in some
        # code paths. (Named distinctly from the env_config launcher entry below.)
        env_cfg_block = (
            self.environment.config.config
            if getattr(self, "environment", None) is not None
            and getattr(self.environment, "config", None) is not None
            else None
        )
        merged_inner_config = _seed_step_config_with_env_defaults(
            env_cfg_block,
            getattr(self, "step_uri", None),
            dict(base_step_config.get(CONFIG_KEY, {})),
        )

        # If step config exists, merge base step config with step config
        # (for same keys, priority given to step config)
        if step_config_from_step:
            merged_inner_config = merge_dicts(
                merged_inner_config, step_config_from_step
            )

        # If build config exists, merge base step config + step config with build config
        # (for same keys, priority given to build config)
        if targetstep_config_unfilled:
            merged_inner_config = merge_dicts(
                merged_inner_config, targetstep_config_unfilled
            )

        full_config[CONFIG_KEY] = merged_inner_config
        self._merged_step_build_config_unfilled = merged_inner_config

        # --- Merge step-default + step.yaml (non-config keys) ---
        merged_step_config = dict(base_step_config)
        if step_file_exists and step_file_path:
            with open(step_file_path, "r") as f:
                step_file_data = yaml.safe_load(f) or {}
            for key, val in step_file_data.items():
                if key == "config":
                    continue
                if isinstance(val, dict):
                    merged_step_config[key] = merge_dicts(
                        merged_step_config.get(key, {}), val
                    )
                else:
                    merged_step_config[key] = val

        merged_step_config["config"] = merged_inner_config

        # --- Write merged step.yaml into temp_path ---
        temp_path = Path(tempfile.mkdtemp())
        final_step_yaml_path = temp_path / STEP_FILE_NAME
        with open(final_step_yaml_path, "w") as f:
            yaml.safe_dump(
                _convert_enums_to_values(merged_step_config),
                f,
                default_flow_style=False,
                sort_keys=False,
            )

        # --- Merge environment configs ---
        default_step_env_configs = merged_step_config.get(ENVIRONMENT_CONFIGS, {})

        # Preserve env.yaml configs, but replace step-default part with each new run
        base_env_configs = full_config.get(ENVIRONMENT_CONFIG, {})
        merged_env_configs = dict(
            base_env_configs
        )  # config coming from environment.yaml
        merged_env_configs.update(
            default_step_env_configs
        )  # overlay environment configs from step
        full_config[ENVIRONMENT_CONFIG] = merged_env_configs
        merged_env_configs = full_config[ENVIRONMENT_CONFIG]

        # --- Determine environment type ---
        # The active environment's class-derived type (e.g. "Lsf", "K8s") is the
        # authoritative backend selector — the same source used in
        # _resolve_environment_and_launcher. It must win here because the env's
        # environment_config is keyed by config sections (workload,
        # authentication, …), so iterating its keys can yield a non-backend like
        # "workload"; that then makes _copy_basestep_scaffold drop the correct
        # launch scaffold (e.g. lsf_scripts) and keep only bash_scripts. Fall
        # back to the legacy resolution only when the env has no type.
        env_type = getattr(self.environment, "type", None)
        if not env_type:
            if "environment" in full_config and getattr(
                full_config["environment"], "type", None
            ):
                env_type = full_config["environment"].type
            elif merged_env_configs:
                env_type = next(iter(merged_env_configs.keys()))
        if not env_type:
            raise ValueError(
                "No environment type could be resolved (missing 'type' and empty environment_configs)."
            )

        env_config = merged_env_configs.get(env_type) or merged_env_configs.get(
            env_type.lower()
        )
        if not env_config:
            raise ValueError(
                f"Environment config for '{env_type}' not found in environment_configs"
            )

        # --- Prepare step directories ---
        if use_basestep:
            _copy_basestep_scaffold(temp_path, env_type)
            fill_templates_in_dir(
                temp_path,
                full_config,
                ignore_paths=[temp_path / "step_default.yaml"],
                strict=False,
                fill_paths=True,
                fill_files=False,
            )

        if step_file_exists and step_file_path:
            # copies everything present at the step.yaml's parent path to temp_path
            sync_or_copy(str(step_file_path.parent) + "/", temp_path, delete=False)
        else:
            # first takes the subdir (which contains step's repo contents) inside current self.dir
            # then copy contents of subdir into temp_path
            subdir = next(self.dir.iterdir())
            sync_or_copy(str(subdir) + "/", temp_path, delete=False)

        step_yaml_path = temp_path / STEP_FILE_NAME
        ignore_paths = []

        # if fallback is not used -> maintain the default behaviour -> ignore filling step.yaml
        # if fallback is used -> we should NOT ignore filling step.yaml
        # because it is actually default step that is used
        logger.info(
            f"\n==== Step fallback to default step used: {self.step.step_fallback_used}====\n"
        )
        if not (self.step.step_fallback_used):
            ignore_paths = [step_yaml_path] if step_yaml_path.exists() else []

        return {
            "base_step_config": base_step_config,
            "merged_inner_config": merged_inner_config,
            "merged_env_configs": merged_env_configs,
            "env_type": env_type,
            "env_config": env_config,
            "merged_step_dir": temp_path,
            "ignore_paths_final_fill": ignore_paths,
        }

    def _merge_step_configs(self):

        targetstep_step_config = self.step.config

        assert isinstance(targetstep_step_config, StepConfig)
        self.full_config = {
            "step": {"name": targetstep_step_config.name},
            ENVIRONMENT_CONFIG: self.environment.config.config,
            MONITORING_IMAGE_TAG: GBSERVER_SIDECAR_MONITORING_IMAGE_TAG,
            MONITORING_SIDECAR_IMAGE: get_sidecar_image(),
            GB_ENV: GB_ENVIRONMENT,
            STEP_IMAGE: get_step_image(),
            ENVIRONMENT_KEY: {"variables": self._environment_variables()},
        }
        targetstep_config = self.config
        assert isinstance(targetstep_config, BuildTargetStepConfig)
        try:

            space_variables = URI.get_space_config()
            if space_variables is not None:
                self.full_config |= space_variables

            # Load build config without filling it yet because of runtime fields - should only merge in targetstep
            targetstep_config_unfilled = deepcopy(targetstep_config.config or {})

            # 3. Load configs from step.yaml and base step
            step_file_paths = glob(
                str(self.dir / "**" / STEP_FILE_NAME), recursive=True
            )
            step_file_exists = len(step_file_paths) > 0
            step_config_from_step = {}
            if step_file_exists:
                step_file_path = Path(step_file_paths[0])
                step_cfg = StepConfig.from_yaml(step_file_path)
                # DO NOT FILL step config at this point — it may refer runtime-only values like `bindings`
                step_config_from_step = step_cfg.config or {}

            self._check_environment_variables(
                targetstep_config_unfilled, step_config_from_step
            )

            # Decide if base step should be used
            use_basestep = True
            if step_file_exists:
                step_cfg_gb = step_config_from_step.get(STEP_CONFIG_KEY_GB, {})
                if (
                    STEP_CONFIG_KEY_USE_BASESTEP in step_cfg_gb
                    and not step_cfg_gb[STEP_CONFIG_KEY_USE_BASESTEP]
                ):
                    use_basestep = False

            if use_basestep:
                step_default_file_path = (
                    CODE_GBSERVER_BUILTINS_STEPS_GBSTEP_DIR / "step_default.yaml"
                )
                self.step_default_file_path = step_default_file_path
                if step_default_file_path.exists():
                    # if step.yaml exists in the step dir
                    if targetstep_step_config is not None:
                        self.is_step_file_exists = True
                        # handle merging the step configs here itself else we do it in targetsteprun
                        # after resolving runtime values (step-default contains runtime placeholders)
                        result = self.merge_handle_configs(
                            step_default_file_path,
                            self.full_config,
                            targetstep_config_unfilled,
                            step_config_from_step=step_config_from_step,
                            step_file_path=step_file_path if step_file_exists else None,
                            use_basestep=use_basestep,
                            step_file_exists=step_file_exists,
                        )
                        self.full_config[CONFIG_KEY] = result["merged_inner_config"]
                        self.step_environment_config = result["env_config"]
                        self.env_type = result["env_type"]
                        self.merged_step_dir = result["merged_step_dir"]
                        self.ignore_paths_final_fill = result["ignore_paths_final_fill"]
                        self._merged_step_build_config_unfilled = result[
                            "merged_inner_config"
                        ]

            logger.warning(
                "Step URI uri: %s contains step.yaml  =  %s",
                self.step_uri,
                self.is_step_file_exists,
            )

        except Exception as e:
            logger.exception("Failed during TargetStep._merge_step_configs()")
            raise

    def _check_environment_variables(self: Self, *configs: Any) -> None:
        """Record the environment variables the step config uses, and fail the target
        clearly when one is undefined.

        The names are kept as ``environment_variable_refs``: the target's reuse hash
        includes their values (see ``BuildRun``), so a step.yaml reference counts
        as well as a build.yaml one.

        Args:
            configs: The unrendered configs that are rendered with the
                ``environment`` context: the build.yaml step config and step.yaml's.

        Raises:
            UndefinedEnvironmentVariable: A config references
                ``environment.variables.NAME`` and the environment defines no ``NAME``.
        """
        variables = self._environment_variables()
        self.environment_variable_refs = frozenset(
            referenced_environment_variables(list(configs))
        )
        missing = sorted(self.environment_variable_refs - set(variables))
        if not missing:
            return
        env_config = self.environment.config
        env_name = env_config.name if env_config is not None else "?"
        defined = ", ".join(sorted(variables)) or "none"
        raise UndefinedEnvironmentVariable(
            f"Target {self.target_name!r}, step {self.step_uri!r}: the step config uses "
            f"the environment variable(s) {', '.join(missing)}, which environment "
            f"{env_name!r} does not define (it defines: {defined}). Add them to "
            "the environment's `variables:`."
        )

    def _environment_variables(self: Self) -> Dict[str, str]:
        """The target environment's ``variables``.

        Returns:
            A copy of them, or an empty dict when the environment defines none.
        """
        env_config = self.environment.config
        if env_config is None:
            return {}
        return dict(env_config.variables or {})

    def _get_validation_context(self: Self) -> Dict:
        """Get context for use with validators."""
        context = {
            "target_name": self.target_name,
            "target_step_index": self.target_step_index,
        }
        # ------------------
        env_asset = self.environment.environment_asset
        if env_asset is None:
            logger.warning("the environment_asset is None")
        else:
            context["environment_uri"] = env_asset.uristr
        # ------------------
        if self.parent_target_config is not None:
            bt_inputs = self.parent_target_config.inputs
            if bt_inputs is not None:
                step_inputs = {}
                for k, v in bt_inputs.items():
                    step_inputs[k] = v.model_dump()
                context["step_inputs"] = step_inputs
            bt_outputs = self.parent_target_config.outputs
            if bt_outputs is not None:
                step_outputs = {}
                for k, v in bt_outputs.items():  # type: ignore[assignment]
                    step_outputs[k] = v.model_dump()
                context["step_outputs"] = step_outputs
        # ------------------
        return context

    def validate(self: Self) -> GBValidationErrors:
        errors = GBValidationErrors()
        self_config = self.config
        assert isinstance(self_config, BuildTargetStepConfig)
        build_yaml_step_config = self_config.config
        if build_yaml_step_config is None:
            logger.warning("there is no step config to validate")
            return errors
        # redact_sensitive masks secret-named keys (e.g. launcher_config.envs.HF_TOKEN)
        # before the config reaches the log; see gbserver.utils.redaction.
        logger.info(
            "validating the step config: %s", redact_sensitive(build_yaml_step_config)
        )
        # ------------------
        if "gb" in build_yaml_step_config:
            errors.add_warning(
                "overiding internal section 'gb'",
                type=GBValidationWarningType.DEPRECATED,
            )
        # ------------------
        context = self._get_validation_context()
        for validator_name, validator in self.validator_map.items():
            if not validator.is_static():
                logger.info("skipping non-static validator %s", validator_name)
                continue
            logger.info("running validator %s", validator_name)
            curr_errors = validator.validate(
                data=build_yaml_step_config, context=context
            )
            errors.add(curr_errors)
        errors.add(self.step.val_errors)  # propagate warnings from child entities
        return errors
