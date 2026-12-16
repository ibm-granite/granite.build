# SPDX-License-Identifier: Apache-2.0

"""The gbstep monitoring-sidecar image comes from the deployment settings (#992).

It sits beside the gbserver image: GBSERVER_IMAGE_REPOSITORY's parent plus
`gb-sidecar-monitoring`, tagged GBSERVER_SIDECAR_MONITORING_IMAGE_TAG. targetstep
passes it to the gbstep templates as `monitoring_sidecar_image`.
Both values-default.yaml files render it as is; nothing about a registry is built in.
When it's unset, the Helm charts refuse to render a sidecar (`required`).
"""

import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from gbserver.build.targetstep import MONITORING_SIDECAR_IMAGE
from gbserver.types import constants
from gbserver.types.deployment import GBServerDeploymentSettings
from gbserver.utils.filesystem import fill_templates_in_dir
from gbserver.utils.step_image import get_sidecar_image, image_without_tag
from gbserver.utils.template import fill_template

_GBSTEP = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "gbserver"
    / "builtins"
    / "steps"
    / "gbstep"
)
_VALUES_DEFAULT = sorted(_GBSTEP.glob("*/*/values-default.yaml"))
_CHART = next(_GBSTEP.glob("helm-charts/*/charts"))
_SIDECAR_TEMPLATES = [
    _CHART / "gbstepbase" / "templates" / "_sidecar.tpl",
    _CHART / "gbraystepbase" / "templates" / "_helpers.tpl",
]
_IMAGE = "reg.example/ns/gb-sidecar-monitoring:t1"


def test_both_backends_have_a_values_default():
    assert {p.parents[1].name for p in _VALUES_DEFAULT} == {
        "helm-charts",
        "lsf_scripts",
    }


@pytest.mark.parametrize("path", _VALUES_DEFAULT, ids=lambda p: p.parents[1].name)
@pytest.mark.parametrize("image", [_IMAGE, ""])
def test_values_default_renders_the_configured_image(path, image):
    data = {"run_metadata": {}, "environment_config": {}, "setup_config": {}}
    if image:
        data[MONITORING_SIDECAR_IMAGE] = image
    values = yaml.safe_load(fill_template(path.read_text(encoding="utf-8"), data))
    assert values["k8s"]["monitoring_sidecar_image"] == image


@pytest.mark.parametrize("path", _SIDECAR_TEMPLATES, ids=lambda p: p.parent.parent.name)
def test_charts_require_the_sidecar_image(path):
    text = path.read_text(encoding="utf-8")
    assert "monitoring_sidecar_image" in text
    # Every use goes through `required`, so an unset image fails the render clearly.
    for line in text.splitlines():
        if "monitoring_sidecar_image" in line:
            assert "required" in line and "GBSERVER_IMAGE_REPOSITORY" in line


@pytest.mark.parametrize(
    "repository,tag,expected",
    [
        ("quay.io/my-org/gbserver", "t1", "quay.io/my-org/gb-sidecar-monitoring:t1"),
        ("localhost:5000/gbserver", "t1", "localhost:5000/gb-sidecar-monitoring:t1"),
        (
            "reg.example/a/gb-dev/gbserver",
            "latest",
            "reg.example/a/gb-dev/gb-sidecar-monitoring:latest",
        ),
        ("gbserver", "t1", "gb-sidecar-monitoring:t1"),
        ("", "t1", ""),  # no repository, no image: a tag alone doesn't make one up
    ],
)
def test_sidecar_image_sits_beside_the_gbserver_image(
    monkeypatch, repository, tag, expected
):
    monkeypatch.setattr(
        constants,
        "DEPLOYMENT_SETTINGS",
        GBServerDeploymentSettings(image_repository=repository),
    )
    monkeypatch.setattr(constants, "GBSERVER_SIDECAR_MONITORING_IMAGE_TAG", tag)
    assert get_sidecar_image() == expected


@pytest.mark.parametrize(
    "image,expected",
    [
        ("quay.io/o/gbserver:t1", "quay.io/o/gbserver"),
        ("localhost:5000/o/gbserver:t1", "localhost:5000/o/gbserver"),
        ("localhost:5000/o/gbserver", "localhost:5000/o/gbserver"),
        ("quay.io/o/gbserver@sha256:abc", "quay.io/o/gbserver"),
        ("quay.io/o/gbserver:t1@sha256:abc", "quay.io/o/gbserver"),
        ("gbserver", "gbserver"),
    ],
)
def test_image_without_tag_keeps_a_registry_port(image, expected):
    """BuildRunnerJob re-tags its image with it; a plain split(':') broke on a port."""
    assert image_without_tag(image) == expected


def _helm_template(tmp_path, image, monitor="sidecar_monitor"):
    """Fill the gbstep chart as gbserver does, then `helm template` it.

    The chart always renders gbstepbase (appwrapper.yaml fixes `$jobType` to "job"), so
    gbraystepbase's sidecar is covered by test_charts_require_the_sidecar_image only.
    """
    src = next((_GBSTEP / "helm-charts").iterdir())
    shutil.copytree(src, tmp_path / src.name)
    data = {
        "step": {"name": "gbtest"},
        "run_metadata": {
            "target_name": "gbtest",
            "build_id": "b1",
            "targetsteprun_id": "t1",
        },
        "environment_config": {
            "messaging": {
                "type": "rabbitmq",
                "config": {"exchange": "ex"},
                "authentication_secret_name": "auth",
            }
        },
        "setup_config": {"space": {"secret": "space-secret"}},
        "config": {},
        "bindings": {},
    }
    if monitor:
        data["monitor_config"] = {monitor: [{"name": "m"}]}
    if image:
        data[MONITORING_SIDECAR_IMAGE] = image
    fill_templates_in_dir(tmp_path, data)
    chart = tmp_path / "gbtest"
    cmd = ["helm", "template", "rel", str(chart)]
    for name in ("values-default.yaml", "values.yaml", "values-config.yaml"):
        if (chart / name).exists():
            cmd += ["-f", str(chart / name)]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120)


@pytest.mark.skipif(shutil.which("helm") is None, reason="needs the helm CLI")
@pytest.mark.parametrize("monitor", ["sidecar_monitor", "event_monitor"])
def test_helm_renders_the_sidecar_image_or_refuses(tmp_path, monitor):
    ok = _helm_template(tmp_path / "set", _IMAGE, monitor)
    assert ok.returncode == 0, ok.stderr
    assert f'image: "{_IMAGE}"' in ok.stdout

    unset = _helm_template(tmp_path / "unset", "", monitor)
    assert unset.returncode != 0
    assert "no monitoring sidecar image" in unset.stderr
    assert "GBSERVER_IMAGE_REPOSITORY" in unset.stderr


@pytest.mark.skipif(shutil.which("helm") is None, reason="needs the helm CLI")
def test_helm_needs_no_sidecar_image_without_a_sidecar_monitor(tmp_path):
    res = _helm_template(tmp_path, "", monitor=None)
    assert res.returncode == 0, res.stderr
    assert "gb-sidecar-monitoring" not in res.stdout
