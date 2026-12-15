#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Install the Slurm login key as SkyPilot's ``sky-key``.

SkyPilot's Slurm setup appends ``sky-key.pub`` to the cluster's
``authorized_keys`` unless already listed. Build-runner pods start with an
empty ``~/.sky``, so each build would add a new key; reusing the login key
(already listed) avoids that. On by default, standalone included, so no setup
adds its own key; ``GBSERVER_SKYPILOT_REUSE_LOGIN_KEY=false`` opts out.
"""

import base64
import hashlib
import os
from pathlib import Path
from typing import Optional, Tuple

from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from filelock import FileLock

from gbcommon.utils.env import getenv_boolean
from gbserver.utils.logger import get_logger
from gbserver.utils.ssh_keys import write_private_key_file

logger = get_logger(__name__)

REUSE_LOGIN_KEY_ENV_VAR = "GBSERVER_SKYPILOT_REUSE_LOGIN_KEY"


def _sky_key_dir(home: Path) -> Path:
    """SkyPilot's key directory for this process's user hash.

    The hash is SkyPilot's own (per pod in build runners), not a fixed id: it
    also names the managed-jobs controller, which runners must not share.
    """
    # Lazy: buildrunnerjob imports this module without needing sky.
    from sky.utils import common_utils  # pylint: disable=import-outside-toplevel

    return home / ".sky" / "clients" / common_utils.get_user_hash() / "ssh"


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
        except (ValueError, TypeError, UnsupportedAlgorithm):
            continue
        try:
            return (
                key.public_key()
                .public_bytes(
                    serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
                )
                .decode("ascii")
            )
        except (ValueError, TypeError, UnsupportedAlgorithm):
            return None
    return None


def _fingerprint(public_key: Optional[str]) -> str:
    """``ssh-keygen -l`` style SHA256 fingerprint of a ``.pub`` line."""
    try:
        blob = base64.b64decode((public_key or "").split()[1], validate=True)
    except (IndexError, ValueError):
        return "unreadable"
    digest = base64.b64encode(hashlib.sha256(blob).digest()).decode().rstrip("=")
    return f"SHA256:{digest}"


def _read_login_key(identity_file: str) -> Optional[Tuple[str, str]]:
    """Return ``(private, public)`` for the login key, or None if unusable."""
    src = Path(os.path.expanduser(identity_file))
    try:
        private_key = src.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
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
    """Copy ``identity_file`` to ``~/.sky/clients/<user_hash>/ssh/sky-key``.

    Call before ``sky.launch``. A different existing ``sky-key`` is kept, since
    clusters already launched (e.g. a Kubernetes step) still use it; the launch
    then appends once. Failures are logged, not raised.

    :param identity_file: The launch target's login ``IdentityFile``; None for
        hosts without one (e.g. ``IdentityStepCert``).
    :param home: Home dir override (tests).
    :returns: True if ``sky-key`` now holds the login key.
    """
    if not getenv_boolean(REUSE_LOGIN_KEY_ENV_VAR, True) or not identity_file:
        return False
    try:
        return _install_sky_key(
            identity_file, home if home is not None else Path.home()
        )
    except Exception:  # pylint: disable=broad-exception-caught
        # Best-effort: on any failure SkyPilot just uses its own key.
        logger.warning(
            "Could not install %s as SkyPilot sky-key.", identity_file, exc_info=True
        )
        return False


def _install_sky_key(identity_file: str, home: Path) -> bool:
    """Body of :func:`install_sky_key`; may raise."""
    login_key = _read_login_key(identity_file)
    if login_key is None:
        return False
    return _write_sky_key(_sky_key_dir(home), *login_key, source=identity_file)


def _write_sky_key(
    key_dir: Path, private_key: str, public_key: str, source: str
) -> bool:
    """Write the pair unless a ``sky-key`` exists; True if it holds ``public_key``."""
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
                # Kept, not replaced: live clusters may still use it.
                logger.warning(
                    "SkyPilot sky-key %s (%s) is not the login key %s (%s); "
                    "keeping it, so this launch adds it to the cluster's "
                    "authorized_keys unless already listed. To switch, move %s "
                    "aside while no SkyPilot clusters are up (see "
                    "docs/environments/skypilot-slurm.md), or set %s=false to "
                    "keep SkyPilot's own key without this warning.",
                    private_path,
                    _fingerprint(current),
                    source,
                    _fingerprint(public_key),
                    key_dir,
                    REUSE_LOGIN_KEY_ENV_VAR,
                )
            return current == public_key
        # .pub first: SkyPilot takes an existing private key as the pair.
        public_path.write_text(public_key + "\n", encoding="utf-8")
        os.chmod(public_path, 0o644)
        write_private_key_file(private_key, private_path)
    logger.info("Installed the login key as SkyPilot sky-key in %s.", key_dir)
    return True
