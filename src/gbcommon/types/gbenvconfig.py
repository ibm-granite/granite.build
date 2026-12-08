#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Deprecated: the per-environment tables are gone (deployment settings live in
``gbserver.types.deployment``; the CLI reads them from the server). Kept so
``parse_boolean``/``getenv_boolean`` imports keep working for one release.
"""

from gbcommon.utils.env import getenv_boolean, parse_boolean  # noqa: F401
