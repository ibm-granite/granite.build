# SPDX-License-Identifier: Apache-2.0

import json
import os
import ssl
import urllib.request

from gbserver.types import constants
from gbserver.types.constants import GBSERVER_BUILTIN_STEP_IMAGE
from gbserver.types.deployment import is_standalone_server
from gbserver.utils.logger import get_logger

logger = get_logger(__name__)

# The monitoring-sidecar image's repository name, beside gbserver's (Makefile
# SIDECAR_IMAGE_NAME; `make publish-sidecar-image` pushes it there).
SIDECAR_IMAGE_NAME = "gb-sidecar-monitoring"


def image_without_tag(image: str) -> str:
    """``image`` without its tag or digest; a registry port is kept.

    ``localhost:5000/ns/gbserver:t1`` -> ``localhost:5000/ns/gbserver``.
    """
    name = image.split("@", 1)[0]
    slash, colon = name.rfind("/"), name.rfind(":")
    return name[:colon] if colon > slash else name


def sibling_repository(repository: str, name: str) -> str:
    """The repository ``name`` in the same parent as ``repository``.

    ``quay.io/my-org/gbserver`` -> ``quay.io/my-org/<name>``; a bare ``gbserver``
    gives a bare ``<name>``.
    """
    parent = repository.rpartition("/")[0]
    return f"{parent}/{name}" if parent else name


def get_sidecar_image() -> str:
    """The monitoring-sidecar image of k8s steps.

    It sits beside the gbserver image: GBSERVER_IMAGE_REPOSITORY's parent plus
    ``gb-sidecar-monitoring``, tagged GBSERVER_SIDECAR_MONITORING_IMAGE_TAG. Empty
    when GBSERVER_IMAGE_REPOSITORY is unset; the gbstep charts then refuse a step
    that needs the sidecar. Read at call time, not import time.
    """
    repository = constants.DEPLOYMENT_SETTINGS.image_repository
    if not repository:
        return ""
    sidecar = sibling_repository(repository, SIDECAR_IMAGE_NAME)
    return f"{sidecar}:{constants.GBSERVER_SIDECAR_MONITORING_IMAGE_TAG}"


_SA_TOKEN_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/token"
_SA_NAMESPACE_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"
_SA_CA_CERT_PATH = "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"


def _get_image_from_k8s_pod() -> str:
    """Read the current pod's first container image via the K8s API."""
    try:
        if not os.path.isfile(_SA_TOKEN_PATH):
            return ""

        with open(_SA_TOKEN_PATH, "r", encoding="utf-8") as f:
            token = f.read().strip()
        with open(_SA_NAMESPACE_PATH, "r", encoding="utf-8") as f:
            namespace = f.read().strip()

        pod_name = os.environ.get("HOSTNAME", "")
        if not pod_name:
            return ""

        api_host = os.environ.get("KUBERNETES_SERVICE_HOST", "kubernetes.default.svc")
        api_port = os.environ.get("KUBERNETES_SERVICE_PORT", "443")
        url = (
            f"https://{api_host}:{api_port}"
            f"/api/v1/namespaces/{namespace}/pods/{pod_name}"
        )

        ctx = ssl.create_default_context(cafile=_SA_CA_CERT_PATH)
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
        with urllib.request.urlopen(req, context=ctx, timeout=5) as resp:
            pod = json.loads(resp.read())

        containers = pod.get("spec", {}).get("containers", [])
        if containers:
            image = containers[0].get("image", "")
            if image:
                logger.info("Detected pod image from K8s API: %s", image)
                return image
    except Exception as e:
        logger.debug("Could not detect pod image from K8s API: %s", e)
    return ""


def get_step_image() -> str:
    """Resolve the image to use for built-in step pods.

    Priority:
    1. GBSERVER_BUILTIN_STEP_IMAGE, else GBSERVER_IMAGE_REPOSITORY (+ tag)
    2. Current pod's container image via K8s API
    """
    if GBSERVER_BUILTIN_STEP_IMAGE:
        logger.info("Using step image from env var: %s", GBSERVER_BUILTIN_STEP_IMAGE)
        return GBSERVER_BUILTIN_STEP_IMAGE

    k8s_image = _get_image_from_k8s_pod()
    if k8s_image:
        return k8s_image

    # Rendered into every step; only steps that run it in a container need it,
    # which a standalone server rarely does.
    log = logger.debug if is_standalone_server() else logger.warning
    log(
        "No image for built-in steps: set GBSERVER_BUILTIN_STEP_IMAGE or "
        "GBSERVER_IMAGE_REPOSITORY."
    )
    return ""
