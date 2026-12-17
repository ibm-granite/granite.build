# SPDX-License-Identifier: Apache-2.0

"""
All of the common constants.
"""

import logging
import os
from sys import platform

from gbcommon.utils.env import getenv_boolean

logger = logging.getLogger(__name__)

PROJECT_NAME = "LLM.build"


def hf_token() -> str:
    HF_TOKEN = os.environ.get("HF_TOKEN")

    return HF_TOKEN


# templates
TEMPLATES_REPO_BRANCH = "main"
TEMPLATES_REPO_FOLDER = "templates"

# steps
STEPS_REPO_BRANCH = "main"
STEPS_REPO_FOLDER = "steps"

# build
BUILD_FILENAME = "build.yaml"
CURRENT_BUILD_YAML_KEY = "granite.build"
CURRENT_BUILD_YAML_VERSION_KEY = "version"
CURRENT_BUILD_YAML_VERSION = "0.0.1"
BUILD_PARAMETERS_FILE = "parameters.yaml"
BUILD_PARAMETERS_APPLIED_FILE = "parameters-applied.yaml"
# Implicit base parameters layer next to an environment template
# (gb environment generate), the counterpart of BUILD_PARAMETERS_FILE.
ENVIRONMENT_PARAMETERS_FILE = "environment-parameters.yaml"
BUILD_RUN_FILE = "run.yaml"
BUILD_RUN_YAML_KEY = "targets_to_run"
BUILD_START_IGNORE = [
    ".gbconfig",
    ".gitignore",
    ".git",
    ".DS_Store",
    "*~",
    BUILD_RUN_FILE,
]
BUILD_LOGALL_PAGE_SIZE = 1000
BUILD_LOG_FOLLOW_SLEEP_TIME = 20
BUILD_LOG_SECONDS_IN_A_DAY = 86400
BUILD_LOG_DEFAULT_QUERY_RANGE = 7
BUILD_LOG_MAX_QUERY_RANGE = 8
BUILD_LOG_MAX_LOG_LIFESPAN = 14

# spaces
SPACE_REPO_BUILD_FOLDER = "experiments"
SPACE_DEFAULT_NAME = "public"

HF_REVISION_DEFAULT = "main"

# Error message
USER_NOT_LOGGED_IN_ERROR_MESSAGE = (
    "Error: User not logged in. Obtain a new token with 'auth login'"
)

# Appended to "can't reach the server" errors.
SERVER_CONNECTION_HINT = (
    "Check that the server is running and reachable, and that "
    "'gb config view' shows the right server."
)

ORIGIN_CERTIFY_MESSAGE = """❌ An artifact needs origin information, so its lineage can be tracked. Provide one of:
1. --origin or --origin-list: the registered artifacts (UUID or URI) this one was created from. 'gb artifact push' also picks up an origin file that 'gb artifact download' left in --from-local.
2. --certify-no-restrictions: certify that this artifact was not created from a model with restricted use. Your certification is recorded.
See 'gb artifact push --help' or 'gb artifact register --help' for details. Questions: https://github.com/ibm-granite/granite.build/discussions"""


ARTIFACT_LIST_HEADERS = [
    "UUID",
    "NAME",
    "URI",
    "TYPE",
    "TAGS",
    "STATUS",
    "CREATED_BY_BUILD_ID",
    "USERNAME",
    "CREATED_AT",
]

BUILD_LINEAGE_DEFAULT_HEADERS = [
    "BUILD_ID",
    "JOB_NAME",
    "JOB_ID",
    "JOB_STATUS",
    "SOURCE",
    "TARGET",
]

BUILD_LINEAGE_FULL_HEADERS = [
    "BUILD_ID",
    "CATEGORY",
    "JOB_NAME",
    "JOB_ID",
    "JOB_TYPE",
    "JOB_STARTED_AT",
    "JOB_COMPLETED_AT",
    "JOB_STATUS",
    "OWNER",
    "SOURCE",
    "SOURCE_TYPE",
    "SOURCE_OBJECT",
    "TARGET",
    "TARGET_TYPE",
    "TARGET_OBJECT",
    "SOURCE_CODE_DETAILS",
    "JOB_INPUT_PARAMS",
    "EXECUTION_STATS",
    "JOB_OUTPUT_STATS",
]

BUILD_LIST_HEADERS = ["BUILD_ID", "NAME", "USER", "TAGS", "STATUS", "START_TIME"]

BUILD_STATUS_ARTIFACTS_HEADERS = ["ARTIFACT_ID", "URI"]
BUILD_STATUS_STEPS_HEADERS = ["STEP_ID", "NAME", "STATUS", "URI"]
BUILD_STATUS_HISTORY_HEADERS = ["TIME", "DESCRIPTION"]

SPACE_LIST_HEADERS = [
    "NAME",
    "GIT REPO URI",
    "HF DEFAULT RG",
    "HF DEFAULT RG ID",
    "ROLE",
]

STEP_LIST_HEADERS = ["STEP NAME", "DESCRIPTION", "URI"]
STEP_DESCRIBE_HEADERS = ["CONFIG", "PROPERTIES"]
STEP_FILENAME = "step.yaml"
STEP_README_FILENAME = "README.md"

TEMPLATE_LIST_HEADERS = ["TEMPLATE NAME", "DESCRIPTION"]

BUILD_DESCRIBE_ARTIFACTS_HEADERS = ["NAME", "URI"]
BUILD_DESCRIBE_STEPS_HEADERS = ["URI", "CONFIG"]


SECRET_SPACE_ADMIN_ERROR = "Only space admin can perform this operation. Run 'gb space list --all --refresh' if the space role was recently updated."

# time delta for comparison against saved timestamp
SPACE_TIMESTAMP_DELTA_HOURS = 2


def to_int(value: str, type: str) -> str:
    if value:
        try:
            return int(value)
        except ValueError as e:
            logger.error(f"{type} does not have a valid value.")

    return None


# git
HTTP_POST_BUFFER = to_int(
    os.environ.get("GB_GIT_HTTP_POST_BUFFER"),
    "Environment variable GB_GIT_HTTP_POST_BUFFER",
)

# character compatibility
CLIPBOARD_CHAR = "📋 " if platform == "darwin" else ""

# Loopback port for `gb auth login --sso`; must match the SSO provider's registration.
SSO_REDIRECT_PORT = 48731

# (connect, read) for gbserver's /oidc/refresh. The read outlasts gbserver's 10s
# budget for the provider, so a rotated refresh token always arrives.
SSO_REFRESH_TIMEOUT_S = (5, 20)
