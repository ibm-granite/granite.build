# SPDX-License-Identifier: Apache-2.0

"""Skip gates for build tests that run on BlueVela via the pluggable environments.

The pluggable ``space://pluggable/environments/skypilot/slurm-gpu`` and ``.../lsf-gpu``
environments currently hold BlueVela. Running against them needs the
``granitebuild`` SSH key (and, for ``IdentityKey`` environments, the
``BV_SSH_PRIVATE_KEY`` secret in the space), which SPS CI/CD hosts don't have.
"""

import os
from pathlib import Path
from typing import TypeVar, cast

import pytest

# The key a developer with BlueVela access holds locally; its presence is the
# signal that BlueVela tests can run on this host.
BLUEVELA_KEY = Path("~/.ssh/ibm-bluevela.key").expanduser()

_T = TypeVar("_T")


def requires_bluevela(test: _T) -> _T:
    """Skip a test (class or function) unless BlueVela is usable from this host.

    Applies two skips: the BlueVela SSH key must exist at ``BLUEVELA_KEY``, and
    the run must not be on an SPS CI/CD host (``RUNNING_IN_CICD=true``).

    Args:
        test: The test class or function to decorate.

    Returns:
        The same object with both ``skipif`` marks applied.
    """
    marks = (
        pytest.mark.skipif(
            not BLUEVELA_KEY.is_file(),
            reason=f"BlueVela granitebuild SSH key not found at {BLUEVELA_KEY}",
        ),
        pytest.mark.skipif(
            os.environ.get("RUNNING_IN_CICD", "False").lower() == "true",
            reason="No BlueVela SSH key on SPS CI/CD hosts",
        ),
    )
    for mark in marks:
        test = cast(_T, mark(test))
    return test
