#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""
Static constants for gbserver tests.

This module contains only static constants that do not depend on environment
variables being set at import time. This allows safe importing during pytest
collection before pytest_sessionstart sets up the test environment.
"""

import os

import pytest

from gbserver.types.constants import (
    DEPLOYMENT_SETTINGS,
    ENV_VAR_GBSERVER_IMAGE_TAG,
    ENV_VAR_SIDECAR_MONITORING_IMAGE_TAG,
)
from gbserver.types.deployment import ENV_VARS as DEPLOYMENT_ENV_VARS

TEST_ENV_VAR_PREFIX = "GBTEST_"

# Environment variable names for GB cluster configuration
ENV_VAR_GBTEST_GB_CLUSTER_SERVER_URI = TEST_ENV_VAR_PREFIX + "GB_CLUSTER_SERVER_URI"
ENV_VAR_GBTEST_GB_CLUSTER_API_KEY = TEST_ENV_VAR_PREFIX + "GB_CLUSTER_API_KEY"
ENV_VAR_GBTEST_GB_CLUSTER_TOKEN = TEST_ENV_VAR_PREFIX + "GB_CLUSTER_TOKEN"

# Environment variable name for build teardown skip
ENV_VAR_GBTEST_SKIP_BUILD_TEARDOWN = TEST_ENV_VAR_PREFIX + "SKIP_BUILD_TEARDOWN"

# Environment variable names for compute cluster configuration
ENV_VAR_GBTEST_COMPUTE_CLUSTER_SERVER_URI = (
    TEST_ENV_VAR_PREFIX + "COMPUTE_CLUSTER_SERVER_URI"
)
ENV_VAR_GBTEST_COMPUTE_CLUSTER_PROJECT = TEST_ENV_VAR_PREFIX + "COMPUTE_CLUSTER_PROJECT"
ENV_VAR_GBTEST_COMPUTE_CLUSTER_API_KEY = TEST_ENV_VAR_PREFIX + "COMPUTE_CLUSTER_API_KEY"
ENV_VAR_GBTEST_COMPUTE_CLUSTER_TOKEN = TEST_ENV_VAR_PREFIX + "COMPUTE_CLUSTER_TOKEN"
ENV_VAR_GBTEST_ADMIN_GITHUB_TOKEN = TEST_ENV_VAR_PREFIX + "ADMIN_GITHUB_TOKEN"
ENV_VAR_GBTEST_NON_ADMIN_GITHUB_TOKEN = TEST_ENV_VAR_PREFIX + "NON_ADMIN_GITHUB_TOKEN"

# Environment variable name for job termination timeout
ENV_VAR_GBTEST_JOB_TERMINATION_TIMEOUT_SECONDS = (
    TEST_ENV_VAR_PREFIX + "JOB_TERMINATION_TIMEOUT_SECONDS"
)

# Environment variable name for enabling manual-only tests (see manual_testing_only)
ENV_VAR_GBTEST_ENABLE_MANUAL_TESTS = TEST_ENV_VAR_PREFIX + "ENABLE_MANUAL_TESTS"

# Static test configuration
GBTEST_SPACE_NAME = "public"
GBTEST_USER_NAME = "Granite-Dot-Build-Test"

# GB cluster configuration and settings - where gb servers and buildrunnerjob pod are run.
# No default: the cluster is site-specific (set it in the environment, .env.test or a
# pytest_gbtest_load_test_env plugin; see libgbtest.live_env).
GBTEST_GB_CLUSTER_SERVER_URI = os.getenv(ENV_VAR_GBTEST_GB_CLUSTER_SERVER_URI)
GBTEST_GB_CLUSTER_PROJECT = DEPLOYMENT_SETTINGS.default_pod_namespace
GBTEST_GB_CLUSTER_API_KEY = os.getenv(ENV_VAR_GBTEST_GB_CLUSTER_API_KEY)
GBTEST_GB_CLUSTER_TOKEN = os.getenv(ENV_VAR_GBTEST_GB_CLUSTER_TOKEN)

GBTEST_SKIP_BUILD_TEARDOWN = (
    os.getenv(ENV_VAR_GBTEST_SKIP_BUILD_TEARDOWN, "false").lower() == "true"
)

# Compute cluster configuration and settings (e.g., Openshift) - where build steps are run.
# No default, like the GB cluster's.
GBTEST_COMPUTE_CLUSTER_SERVER_URI = os.getenv(ENV_VAR_GBTEST_COMPUTE_CLUSTER_SERVER_URI)
GBTEST_COMPUTE_CLUSTER_PROJECT = os.getenv(
    ENV_VAR_GBTEST_COMPUTE_CLUSTER_PROJECT, "granite-build"
)
GBTEST_COMPUTE_CLUSTER_API_KEY = os.getenv(ENV_VAR_GBTEST_COMPUTE_CLUSTER_API_KEY)
GBTEST_COMPUTE_CLUSTER_TOKEN = os.getenv(ENV_VAR_GBTEST_COMPUTE_CLUSTER_TOKEN)
GBTEST_ADMIN_GITHUB_TOKEN = os.getenv(ENV_VAR_GBTEST_ADMIN_GITHUB_TOKEN)
GBTEST_NON_ADMIN_GITHUB_TOKEN = os.getenv(ENV_VAR_GBTEST_NON_ADMIN_GITHUB_TOKEN)

GBTEST_JOB_TERMINATION_TIMEOUT_SECONDS = int(
    os.getenv(ENV_VAR_GBTEST_JOB_TERMINATION_TIMEOUT_SECONDS, "300"), base=10
)

# Regex pattern to extract build ID from assertion messages formatted by failed_build_assert_message
BUILD_ID_PATTERN = r"\[Build: ([^\]]+)\]"

# Marker for slow / real-infra tests that should run only in the extended CI suite.
# It is a plain pytest marker (not a skipif): the quick suite deselects these via
# `-m "not extended"`, while the extended suite (make extended-tests) includes them.
# Apply to any test class or method that should only run in the extended suite.
#
# Usage:
#   @extended_testing_only
#   class TestMySlowTest(unittest.TestCase): ...
#
#   @extended_testing_only
#   def test_something_slow(self): ...

extended_testing_only = pytest.mark.extended


# kubernetes_asyncio ships in the optional ``thirdparty`` extra and is absent from
# a ``standalone``-only venv. Probe it once here so any test that imports
# the K8s environment (or the kubernetes_asyncio client directly) can be gated
# to skip cleanly there instead of erroring at import.
#
# Usage:
#   from libgbtest.constants import HAS_K8S, requires_k8s
#
#   @requires_k8s
#   class TestNeedingK8s: ...
#
#   if HAS_K8S:  # for module-level symbols that only exist with the extra
#       from kubernetes_asyncio.client.api_client import ApiClient
try:
    import kubernetes_asyncio  # noqa: F401

    HAS_K8S = True
except ImportError:
    HAS_K8S = False

# An ``optional_module`` mark: test/conftest.py skips the test when the module is missing.
requires_k8s = pytest.mark.optional_module("kubernetes_asyncio")


# Marker for manual-only tests that depend on external, possibly-unpushed
# resources (private repos, unpushed assets steps, cluster SSH, real secrets)
# and must never run in any automated suite. It is a skipif, not a selection
# marker: it skips unless GBTEST_ENABLE_MANUAL_TESTS=1 is set
# explicitly by a human. Test-specific prerequisites go in the test's docstring.
#
# Usage:
#   from libgbtest.constants import manual_testing_only
#
#   @manual_testing_only
#   class TestSomethingManual: ...
GBTEST_ENABLE_MANUAL_TESTS = os.getenv(ENV_VAR_GBTEST_ENABLE_MANUAL_TESTS, "") == "1"

manual_testing_only = pytest.mark.skipif(
    not GBTEST_ENABLE_MANUAL_TESTS,
    reason="manual-only test: set GBTEST_ENABLE_MANUAL_TESTS=1 to run (depends on "
    "external, possibly-unpushed resources — see the test docstring)",
)


# Skip for K8s/BuildRunnerJob build tests, which launch the gbserver build-runner
# image and the monitoring sidecar image and so need both image tags set, and
# GBSERVER_IMAGE_REPOSITORY, which places both images (no registry is built in, #992). Like
# manual_testing_only it reads the env at import time; a blank value counts as
# unset (`make .test` may export the vars empty). Use `make info` in the dev or
# main branch to get the tag values.
#
# Usage:
#   from libgbtest.constants import requires_k8s_image_tags
#
#   @requires_k8s_image_tags
#   class TestK8sBuild: ...
K8S_IMAGE_TAGS_MISSING = [
    name
    for name in (ENV_VAR_GBSERVER_IMAGE_TAG, ENV_VAR_SIDECAR_MONITORING_IMAGE_TAG)
    if not os.getenv(name, "").strip()
]
# The resolved setting, so a repository from GBSERVER_DEPLOYMENT_CONFIG counts too.
if not DEPLOYMENT_SETTINGS.image_repository:
    K8S_IMAGE_TAGS_MISSING.append(DEPLOYMENT_ENV_VARS["image_repository"])

requires_k8s_image_tags = pytest.mark.skipif(
    bool(K8S_IMAGE_TAGS_MISSING),
    reason=f"K8s build test needs the gbserver/sidecar image tags and the image "
    f"repository; "
    f"{', '.join(K8S_IMAGE_TAGS_MISSING)} not set (use 'make info')",
)


def failed_build_assert_message(build_id: str, message: str) -> str:
    """Format an assertion message with the build ID for easier debugging."""
    return f"[Build: {build_id}] {message}"
