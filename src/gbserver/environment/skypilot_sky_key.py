#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Install the Slurm login key as SkyPilot's ``sky-key``.

SkyPilot's Slurm setup appends ``sky-key.pub`` to the cluster's
``authorized_keys`` unless already listed. Build-runner pods start with an
empty ``~/.sky``, so each build would add a new key; reusing the login key
(already listed) avoids that. Active only when ``SKYPILOT_USER_ID`` is set.
"""

import os
import re
from pathlib import Path
from typing import Optional, Tuple

from cryptography.hazmat.primitives import serialization
from filelock import FileLock

from gbserver.utils.logger import get_logger
from gbserver.utils.ssh_keys import write_private_key_file

logger = get_logger(__name__)

SKYPILOT_USER_ID_ENV_VAR = "SKYPILOT_USER_ID"
BUILD_RUNNER_SKYPILOT_USER_ID = "gb-runner"

# Same rule as SkyPilot's common_utils.is_valid_user_hash.
_VALID_USER_ID = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9-]*$")


def _sky_key_dir(user_id: str, home: Path) -> Path:
    """SkyPilot's key directory (``auth_utils._SSH_KEY_PATH_PREFIX``)."""
    return home / ".sky" / "clients" / user_id / "ssh"


def _public_key_line(private_key: str) -> Optional[str]:
    """Return ``<type> <base64>`` for ``private_key``, or None if unreadable.

    No comment: SkyPilot greps ``authorized_keys`` for the whole ``.pub``.
    """
    data = private_key.encode("utf-8")
    for load in (
        serialization.load_ssh_private_key,
        serialization.load_pem_private_key,
    ):
        try:
            key = load(data, password=None)
        except (ValueError, TypeError):
            continue
        try:
            return (
                key.public_key()
                .public_bytes(
                    serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
                )
                .decode("ascii")
            )
        except (ValueError, TypeError):
            return None
    return None


def _read_login_key(identity_file: str) -> Optional[Tuple[str, str]]:
    """Return ``(private, public)`` for the login key, or None if unusable."""
    src = Path(os.path.expanduser(identity_file))
    try:
        private_key = src.read_text(encoding="utf-8")
    except OSError as e:
        logger.warning("Cannot read login key %s (%s); not installing sky-key.", src, e)
        return None
    public_key = _public_key_line(private_key)
    if public_key is None:
        logger.warning(
            "Login key %s is not a readable unencrypted private key; "
            "not installing sky-key.",
            src,
        )
        return None
    return private_key, public_key


def install_sky_key(identity_file: Optional[str], home: Optional[Path] = None) -> bool:
    """Copy ``identity_file`` to ``~/.sky/clients/<SKYPILOT_USER_ID>/ssh/sky-key``.

    Call before ``sky.launch``. A different existing ``sky-key`` is kept, since
    clusters already launched (e.g. a Kubernetes step) still use it; the launch
    then appends once. An unusable login key is logged, not raised.

    :param identity_file: The launch target's login ``IdentityFile``; None for
        hosts without one (e.g. ``IdentityStepCert``).
    :param home: Home dir override (tests).
    :returns: True if ``sky-key`` now holds the login key.
    """
    user_id = os.environ.get(SKYPILOT_USER_ID_ENV_VAR)
    if not user_id or not identity_file:
        return False
    if not _VALID_USER_ID.match(user_id):
        logger.warning(
            "%s=%r is not a valid SkyPilot user id; not installing sky-key.",
            SKYPILOT_USER_ID_ENV_VAR,
            user_id,
        )
        return False
    login_key = _read_login_key(identity_file)
    if login_key is None:
        return False
    private_key, public_key = login_key

    key_dir = _sky_key_dir(user_id, home if home is not None else Path.home())
    key_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    private_path = key_dir / "sky-key"
    public_path = key_dir / "sky-key.pub"
    # SkyPilot's lock, so get_or_generate_keys never sees a half-written pair.
    with FileLock(str(key_dir / ".__internal-sky-key.lock"), timeout=10):
        if private_path.exists():
            try:
                current = public_path.read_text(encoding="utf-8").strip()
            except OSError:
                current = None
            if current != public_key:
                logger.info(
                    "SkyPilot sky-key in %s is a different key; keeping it, so "
                    "this launch may add it to the cluster's authorized_keys.",
                    key_dir,
                )
            return current == public_key
        # .pub first: SkyPilot takes an existing private key as the pair.
        public_path.write_text(public_key + "\n", encoding="utf-8")
        os.chmod(public_path, 0o644)
        write_private_key_file(private_key, private_path)
    logger.info(
        "Installed login key %s as SkyPilot sky-key (%s).", identity_file, key_dir
    )
    return True
