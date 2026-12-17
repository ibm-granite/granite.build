# SPDX-License-Identifier: Apache-2.0

"""Environment variables: an environment.yaml's ``variables``, referenced from step
configs as ``{{ environment.variables.NAME }}``.

TargetStep puts them in the render context (``full_config["environment"]``) and fails
the target when a step config names one the environment doesn't define; TargetStepRun
renders them into the step config with the rest of the context.
"""

import asyncio
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from gbserver.build.buildrun import BuildRun
from gbserver.build.targetstep import (
    ENVIRONMENT_KEY,
    TargetStep,
    UndefinedEnvironmentVariable,
    missing_environment_variables,
)
from gbserver.build.targetsteprun import TargetStepRun
from gbserver.types.buildconfig import BuildTargetConfig
from gbserver.types.buildevent import EntityRunMetadata
from gbserver.types.environmentconfig import EnvironmentConfig
from gbserver.types.stepconfig import (
    StepEnvironmentTypeConfig,
    StepLauncherConfig,
    StepMonitorConfig,
)

_VARIABLES = {"CPU_PARTITION": "cpu", "GPU_TYPE": "A100"}
_ZONE_REF = "{{ environment.variables.CPU_PARTITION }}"

_METADATA = EntityRunMetadata(
    build_id="b",
    username="u",
    type="TargetStep",
    target_name="t",
    targetrun_id="tr",
    targetsteprun_id="tsr",
    targetstep_uri="space://steps/command",
    target_step_index=0,
)


def _env_config(variables=None) -> EnvironmentConfig:
    """An environment config with the given variables (None: no ``variables`` key)."""
    raw = {"name": "slurm-example", "type": "Skypilot"}
    if variables is not None:
        raw["variables"] = variables
    return EnvironmentConfig.model_validate(raw)


class TestEnvironmentConfigVariables:
    def test_variables_are_parsed(self):
        assert _env_config(_VARIABLES).variables == _VARIABLES

    def test_an_environment_without_variables_still_loads(self):
        assert _env_config().variables is None


class TestMissingEnvironmentVariables:
    def test_a_defined_reference_is_not_missing(self):
        config = {"launcher_config": {"resources": {"zone": _ZONE_REF}}}
        assert missing_environment_variables(config, _VARIABLES) == []

    def test_undefined_references_are_named_once_sorted(self):
        config = {
            "a": "{{ environment.variables.ZONE }}",
            "b": [
                "{{ environment.variables['QUEUE'] }}:2",
                "{{ environment.variables.ZONE }}",
            ],
        }
        assert missing_environment_variables(config, _VARIABLES) == ["QUEUE", "ZONE"]

    def test_no_variables_and_no_references_is_fine(self):
        assert missing_environment_variables({"zone": "cpu", "n": 2}, None) == []

    def test_other_templates_are_ignored(self):
        config = {"x": "{{ space.variables.X }} {{ bindings.model.binding.path }}"}
        assert missing_environment_variables(config, None) == []

    def test_keys_are_not_checked(self):
        """A step-config render leaves mapping keys as written, so a key is not a reference."""
        config = {"{{ environment.variables.KEY }}": "value"}
        assert missing_environment_variables(config, None) == []

    def test_field_value_templates_are_not_checked(self):
        """The step-config render skips field_value_template, so its text is not a reference."""
        config = {"events": [{"field_value_template": "{{ environment.variables.X }}"}]}
        assert missing_environment_variables(config, None) == []

    def test_a_default_filter_guards_a_reference(self):
        config = {"zone": "{{ environment.variables.ZONE | default('cpu') }}"}
        assert missing_environment_variables(config, None) == []


def _hash_target(zone_ref: bool, variables, step_yaml_ref: bool = False) -> MagicMock:
    """A target whose one step uses (or not) an environment variable, for the hash.

    Args:
        zone_ref: Whether the build.yaml step config references CPU_PARTITION.
        variables: The environment's variables.
        step_yaml_ref: Whether the step's step.yaml config references it, as
            recorded when the step's configs are merged.
    """
    config = {"zone": _ZONE_REF} if zone_ref else {"zone": "cpu"}
    target = MagicMock()
    targetstep = _bare_targetstep(variables)
    targetstep._check_environment_variables(
        config, {"zone": _ZONE_REF} if step_yaml_ref else {}
    )
    target.targetsteps = [targetstep]
    target.config = BuildTargetConfig.model_validate(
        {
            "environment_uri": "space://home/environments/x",
            "steps": [{"step_uri": "space://steps/command", "config": config}],
        }
    )
    target.environment.config = _env_config(variables)
    return target


class TestTargetHashVariables:
    """The skip-detection hash includes the values of the referenced variables."""

    _values = staticmethod(BuildRun._BuildRun__referenced_environment_variable_values)

    def test_referenced_values_are_included(self):
        target = _hash_target(True, {"CPU_PARTITION": "cpu", "GPU_TYPE": "A100"})
        assert self._values(target) == {"CPU_PARTITION": "cpu"}

    def test_a_changed_value_changes_what_is_hashed(self):
        before = self._values(_hash_target(True, {"CPU_PARTITION": "cpu"}))
        after = self._values(_hash_target(True, {"CPU_PARTITION": "cpu-big"}))
        assert before != after

    def test_a_target_without_references_adds_nothing(self):
        assert self._values(_hash_target(False, {"CPU_PARTITION": "cpu"})) == {}

    def test_a_step_yaml_reference_is_included(self):
        """A reference only in step.yaml counts: changing its value changes the hash."""
        before = _hash_target(False, {"CPU_PARTITION": "cpu"}, step_yaml_ref=True)
        after = _hash_target(False, {"CPU_PARTITION": "cpu-big"}, step_yaml_ref=True)
        assert self._values(before) == {"CPU_PARTITION": "cpu"}
        assert self._values(after) == {"CPU_PARTITION": "cpu-big"}


def _bare_targetstep(variables) -> TargetStep:
    """A TargetStep with only what ``_check_environment_variables`` reads."""
    ts = TargetStep.__new__(TargetStep)
    ts.target_name = "train"
    ts.step_uri = "space://steps/command"
    ts.environment = MagicMock()
    ts.environment.config = _env_config(variables)
    return ts


class TestTargetStepCheck:
    def test_a_missing_variable_fails_the_target(self):
        ts = _bare_targetstep(_VARIABLES)
        build_config = {
            "launcher_config": {
                "resources": {"zone": "{{ environment.variables.ZONE }}"}
            }
        }
        with pytest.raises(UndefinedEnvironmentVariable) as exc:
            ts._check_environment_variables(build_config, {})
        message = str(exc.value)
        for part in ("ZONE", "slurm-example", "train", "CPU_PARTITION, GPU_TYPE"):
            assert part in message, message

    def test_a_step_yaml_reference_is_checked_too(self):
        ts = _bare_targetstep(None)
        with pytest.raises(UndefinedEnvironmentVariable, match="defines: none"):
            ts._check_environment_variables({}, {"zone": _ZONE_REF})

    def test_the_check_records_the_references(self):
        ts = _bare_targetstep(_VARIABLES)
        ts._check_environment_variables(
            {"zone": _ZONE_REF},
            {"accelerators": "{{ environment.variables.GPU_TYPE }}:1"},
        )
        assert ts.environment_variable_refs == {"CPU_PARTITION", "GPU_TYPE"}

    def test_defined_variables_pass(self):
        _bare_targetstep(_VARIABLES)._check_environment_variables(
            {"zone": _ZONE_REF}, {}
        )


def _targetstep_mock(tmp_path: Path, unfilled_config: dict) -> MagicMock:
    """A TargetStep as TargetStepRun reads it, with environment variables in its context."""
    ts = MagicMock()
    ts.build_id = "b"
    ts.build_workspace_dir = tmp_path
    ts.full_config = {
        "environment_config": {},
        "step": {"name": "command"},
        ENVIRONMENT_KEY: {"variables": dict(_VARIABLES)},
    }
    ts.is_step_file_exists = True
    ts._merged_step_build_config_unfilled = unfilled_config
    ts.step_environment_config = StepEnvironmentTypeConfig(
        default_launcher=None,
        launchers={
            "command": StepLauncherConfig(type="docker", monitors=["log"], config={})
        },
        monitors={"log": StepMonitorConfig(type="docker_log", config={})},
    )
    ts.env_type = "Docker"
    ts.launcher_name = ""
    ts.merged_step_dir = tmp_path
    return ts


def test_targetsteprun_renders_environment_variables(tmp_path):
    unfilled = {
        "launcher_config": {
            "resources": {
                "zone": _ZONE_REF,
                "accelerators": "{{ environment.variables.GPU_TYPE }}:2",
            }
        }
    }
    ts = _targetstep_mock(tmp_path, unfilled)
    with patch.object(TargetStepRun, "get_runmetadata", return_value=_METADATA):
        run = TargetStepRun(
            target=MagicMock(),
            targetstep=ts,
            targetrun_id="tr",
            event_q=asyncio.Queue(),
        )
    resources = run.full_config["config"]["launcher_config"]["resources"]
    assert resources == {"zone": "cpu", "accelerators": "A100:2"}
