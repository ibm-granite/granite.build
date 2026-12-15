# SPDX-License-Identifier: Apache-2.0

"""The builds this step ships stay consistent with the step contract.

Renders the run block of every build.yaml (the exemplar a user copies and the
cluster fixture) with the build's own step config, through the template's
render-time validation, so a fixture cannot drift from the step without a fast
test failing.
"""

import re
from pathlib import Path

import pytest
import yaml
from libgbtest.step_templates import expanded_step_template

from gbserver.utils.template import fill_template

_HERE = Path(__file__).resolve().parent
_DATA = _HERE.parent / "test-data"
_TEMPLATE = expanded_step_template(_HERE.parent / "step-template.yaml")
_RUN = _TEMPLATE["environment_configs"]["Skypilot"]["launchers"]["openinstruct_rl"][
    "config"
]["run"]
_DEFAULTS = _TEMPLATE["config"]["openinstruct_rl_config"]
_PARAM_RE = re.compile(r"\$\$\{([A-Z0-9_]+)\}")
BUILDS = ["build.yaml", "slurm-templated/build.yaml"]


def _load(name):
    text = (_DATA / name).read_text()
    if name == "build.yaml":
        params = yaml.safe_load((_DATA / "parameters.yaml").read_text())
        text = _PARAM_RE.sub(lambda m: str(params[m.group(1)]), text)
    return yaml.safe_load(text)


def _target(build):
    targets = build["granite.build"]["targets"]
    assert len(targets) == 1
    return next(iter(targets.values()))


def _step(target):
    assert len(target["steps"]) == 1
    return target["steps"][0]


@pytest.mark.parametrize("build", BUILDS)
def test_step_uri(build):
    step = _step(_target(_load(build)))
    assert step["step_uri"] == "space://steps/train/openinstruct-rl"


@pytest.mark.parametrize("build", BUILDS)
def test_renders_through_validation(build):
    target = _target(_load(build))
    config = _step(target)["config"]
    cfg = dict(_DEFAULTS, image_id="docker:quay.io/x/img:t")
    cfg.update(config["openinstruct_rl_config"])
    bindings = {n: {"binding": {"path": f"/staged/{n}"}} for n in target["inputs"]}
    ctx = {
        "config": {
            "openinstruct_rl_config": cfg,
            "compute_config": config.get("compute_config", {"num_nodes": 1}),
            "launcher_config": config["launcher_config"],
        },
        "bindings": bindings,
    }
    assert "openinstruct_rl_run.sh" in fill_template(_RUN, ctx, strict=True)


@pytest.mark.parametrize("build", BUILDS)
def test_output_and_rungs_are_declared(build):
    target = _target(_load(build))
    cfg = _step(target)["config"]["openinstruct_rl_config"]
    output = cfg.get("output", _DEFAULTS["output"])
    assert target["outputs"][output]["type"] == "model"
    rungs = cfg.get("hf_rungs", "")
    for n in rungs[len("step:") :].split(",") if rungs else []:
        assert target["outputs"][f"{output}_step_{n}"]["type"] == "model"


def test_templated_fixture_asks_for_the_environments_gpu():
    target = _target(_load("slurm-templated/build.yaml"))
    assert target["environment_uri"] == "space://home/environments/skypilot-slurm"
    acc = _step(target)["config"]["launcher_config"]["resources"]["accelerators"]
    assert acc.startswith("{{ environment.variables.GPU_TYPE }}:"), acc


def test_every_referenced_param_is_defined():
    referenced = set(_PARAM_RE.findall((_DATA / "build.yaml").read_text()))
    params = yaml.safe_load((_DATA / "parameters.yaml").read_text())
    assert not referenced - set(params), sorted(referenced - set(params))
