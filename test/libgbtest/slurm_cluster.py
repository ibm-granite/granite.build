# SPDX-License-Identifier: Apache-2.0

"""Shell access to the local Docker SLURM cluster, for tests that clear what a build
left on its shared filesystem."""

import os
import shlex
import subprocess

from libgbtest.shared_paths import require_below_shared


def on_cluster(script: str) -> str:
    """Run a shell script on the Docker SLURM login node; return its stdout.

    Same SSH endpoint and key as the skip gate
    (``integration.environment.test_skypilot_slurm_e2e._slurm_cluster_reachable``).
    """
    proc = subprocess.run(
        [
            "ssh",
            "-i",
            os.path.expanduser("~/.ssh/slurm_docker_key"),
            "-p",
            os.environ.get("SLURM_SSH_PORT", "2222"),
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "LogLevel=ERROR",
            f"root@{os.environ.get('SLURM_SSH_HOST', '127.0.0.1')}",
            script,
        ],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"cluster command failed: {proc.stderr}"
    return proc.stdout


def remove_from_shared(path: str) -> None:
    """Remove ``path`` (under ``/shared/``) from the cluster's shared filesystem.

    For build tests whose outputs live at fixed ``/shared`` paths: a later run would
    otherwise find the earlier run's output there.

    :param path: Absolute path below ``/shared/``; ``/shared`` itself is refused.
    :raises ValueError: If ``path`` is not strictly below ``/shared/``.
    """
    on_cluster(f"rm -rf -- {shlex.quote(require_below_shared(path))}")
