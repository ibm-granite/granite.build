# SPDX-License-Identifier: Apache-2.0

"""The build-runner Job takes its image pull secrets from the deployment settings.

`k8s/dep-build-runner.yaml` builds no registry in: it lists
GBSERVER_IMAGE_PULL_SECRETS (the Helm chart fills that from
`deployments.imagePullSecrets`) and leaves `imagePullSecrets` out when there are none.
"""

import re
from pathlib import Path

import pytest
import yaml

from gbserver.utils.template import fill_template

_TEMPLATE = Path(__file__).resolve().parents[3] / "k8s" / "dep-build-runner.yaml"

_TEMPLATE_DATA = {
    "build_runner_name": "gb-build-runner-test",
    "build_runner_namespace": "test-ns",
    "build_runner_image": "test-image",
    "build_runner_command": ["gbserver"],
    "main_secret_name": "test-secret",
    "build_workspace_pvc_name": "test-pvc",
    "configmap_name": "test-configmap",
    "build_runner_labels": {},
    "build_runner_annotations": {},
    "build_runner_extra_env_vars": {},
    "is_metrics_enabled": False,
    "is_metrics_auth_enabled": False,
    "termination_grace_period_seconds": 60,
    "db_ca_cert_key": "",
}


def _pod_spec(image_pull_secrets):
    rendered = fill_template(
        templ=_TEMPLATE.read_text(encoding="utf-8"),
        data={**_TEMPLATE_DATA, "image_pull_secrets": image_pull_secrets},
        strict=True,
    )
    return yaml.safe_load(rendered)["spec"]["template"]["spec"]


@pytest.mark.parametrize("secrets", [[], ["one"], ["one", "two"]])
def test_template_lists_the_configured_pull_secrets(secrets):
    spec = _pod_spec(secrets)
    if secrets:
        assert spec["imagePullSecrets"] == [{"name": s} for s in secrets]
    else:
        assert "imagePullSecrets" not in spec


def test_template_names_no_registry_secret():
    """No deployment's registry or secret is built in (#992's grep)."""
    assert not re.search(r"icr\.io|cil15", _TEMPLATE.read_text(encoding="utf-8"))
