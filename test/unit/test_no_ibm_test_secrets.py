# SPDX-License-Identifier: Apache-2.0

"""The test harness carries no IBM-specific secret loading or hosts (issue #891).

The live tests take their secrets from the environment, ``.env.test`` or a
``pytest_gbtest_load_test_env`` plugin (``libgbtest.live_env``). A site's own secret store,
such as IBM's, is wired in by its plugin, outside this repo.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[2]

# This file names the patterns.
_THIS_FILE = ":!test/unit/test_no_ibm_test_secrets.py"

# The product's own IBM Cloud Secrets Manager backend documents and configures its
# service URL; that is not the test harness. Only the URL pattern exempts them.
_SECRETS_MANAGER_URL_ALLOWED = [
    ":!docs/secrets/ibmcloud-secrets-manager.md",
    ":!docs/secrets/local-secrets-manager.md",
    ":!k8s/chart/values.yaml",
]

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or not (_REPO_ROOT / ".git").exists(),
    reason="needs git and a git checkout",
)


def _git_grep(pattern: str, *pathspecs: str) -> list[str]:
    """Return the tracked lines matching extended regex ``pattern``, as ``file:line:text``."""
    proc = subprocess.run(
        ["git", "grep", "-nE", pattern, "--", *pathspecs],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode in (0, 1), proc.stderr  # 1: no match
    return proc.stdout.splitlines()


def test_no_ibm_secret_manager_test_loading() -> None:
    """No IBM SPS test-secret loading: its variables, secret group or service URL."""
    hits = _git_grep(r"GBTEST_SPS_|SPS-Secret-Group", ".", _THIS_FILE)
    hits += _git_grep(
        r"secrets-manager\.appdomain", ".", _THIS_FILE, *_SECRETS_MANAGER_URL_ALLOWED
    )
    assert (
        not hits
    ), "Site-specific test-secret loading belongs in a plugin:\n" + "\n".join(hits)


def test_libgbtest_has_no_ibm_hosts() -> None:
    """The shared test library names no IBM host."""
    hits = _git_grep(r"\.ibm\.com|github\.ibm", "test/libgbtest")
    assert not hits, "IBM hosts in libgbtest:\n" + "\n".join(hits)
