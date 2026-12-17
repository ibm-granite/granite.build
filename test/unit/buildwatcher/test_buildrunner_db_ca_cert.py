# SPDX-License-Identifier: Apache-2.0

"""The build-runner Job mounts the database CA certificate only when a key is set."""

import re
from pathlib import Path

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
    "image_pull_secrets": [],
}


def _container(db_ca_cert_key):
    rendered = fill_template(
        templ=_TEMPLATE.read_text(encoding="utf-8"),
        data={**_TEMPLATE_DATA, "db_ca_cert_key": db_ca_cert_key},
        strict=True,
    )
    spec = yaml.safe_load(rendered)["spec"]["template"]["spec"]
    return spec["containers"][0]


def _cert_env(container):
    return [
        e for e in container["env"] if e["name"] == "GBSERVER_SQL_SSLROOT_CERT_FILE"
    ]


def test_no_key_mounts_no_certificate():
    container = _container("")
    assert _cert_env(container) == []
    assert not [
        m for m in container["volumeMounts"] if m["mountPath"].startswith("/app/")
    ]


def test_key_mounts_the_certificate_and_sets_the_env():
    container = _container("db-ca.cert")
    assert _cert_env(container) == [
        {"name": "GBSERVER_SQL_SSLROOT_CERT_FILE", "value": "/app/db-ca.cert"}
    ]
    assert {
        "mountPath": "/app/db-ca.cert",
        "name": "secret-volume",
        "readOnly": True,
        "subPath": "db-ca.cert",
    } in container["volumeMounts"]


def test_template_names_no_cloud_provider_resources():
    """No provider-specific certificate name or topology key."""
    assert not re.search(
        r"ibm-cloud|spectrumscale", _TEMPLATE.read_text(encoding="utf-8"), re.I
    )
