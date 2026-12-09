#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""``--server-runtime-config <file>``: an alias for ``GBSERVER_DEPLOYMENT_CONFIG``."""

import argparse
import os
from pathlib import Path

from gbserver.types.deployment import ENV_VAR_DEPLOYMENT_CONFIG

_LOADED = False


def load_extra_server_runtime_configs() -> None:
    """Point ``GBSERVER_DEPLOYMENT_CONFIG`` at ``--server-runtime-config`` if given.

    Runs before the click CLI parses argv (settings load at import), so it scans
    ``sys.argv`` itself; an explicit ``GBSERVER_DEPLOYMENT_CONFIG`` wins.
    """
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    # No abbreviations: this scans any process's argv (gb's --server included).
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--server-runtime-config", type=Path, default=None)
    try:
        known_args, _ = parser.parse_known_args()
    except SystemExit:
        return
    path = known_args.server_runtime_config
    if path is None:
        return
    if not path.is_file():
        raise FileNotFoundError(f"--server-runtime-config: no such file: '{path}'")
    os.environ.setdefault(ENV_VAR_DEPLOYMENT_CONFIG, str(path))
