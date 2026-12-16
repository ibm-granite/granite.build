# SPDX-License-Identifier: Apache-2.0

"""SSO id_token refresh: ``gb auth refresh``, and automatic refresh within
``GB_AUTH_REFRESH_MARGIN_MINUTES`` of expiry (off with ``GB_AUTH_AUTO_REFRESH``).

Expiry is the id_token's own ``exp``, read unverified (gbserver verifies);
``expires_in`` is the access token's.
"""

import base64
import binascii
import json
import logging
import os
import sys
import time
from typing import Optional

from gbcli.utils.gbcredentials import GBCredentials
from gbcommon.utils.env import getenv_boolean

logger = logging.getLogger(__name__)

ENV_AUTO_REFRESH = "GB_AUTH_AUTO_REFRESH"
ENV_REFRESH_MARGIN_MINUTES = "GB_AUTH_REFRESH_MARGIN_MINUTES"
DEFAULT_REFRESH_MARGIN_MINUTES = 15

# Don't retry a failed automatic refresh of the same token sooner than this.
_RETRY_AFTER_S = 60

# sso_section -> (id_token, monotonic time) of the last failed auto-refresh.
_last_failure: dict[str, tuple[str, float]] = {}
_warned_bad_margin = False


def id_token_expiry(id_token: Optional[str]) -> Optional[float]:
    """The id_token's ``exp`` (epoch seconds), or None if it can't be read."""
    if not id_token:
        return None
    parts = id_token.split(".")
    if len(parts) != 3:
        return None
    payload = parts[1]
    try:
        claims = json.loads(
            base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4))
        )
    except (binascii.Error, ValueError):
        return None
    exp = claims.get("exp") if isinstance(claims, dict) else None
    if isinstance(exp, bool) or not isinstance(exp, (int, float)):
        return None
    return float(exp)


def auto_refresh_enabled() -> bool:
    return getenv_boolean(ENV_AUTO_REFRESH, default=True)


def refresh_margin_seconds() -> int:
    """The margin in seconds; an invalid value warns once and uses the default."""
    global _warned_bad_margin
    raw = os.environ.get(ENV_REFRESH_MARGIN_MINUTES, "").strip()
    if not raw:
        return DEFAULT_REFRESH_MARGIN_MINUTES * 60
    try:
        minutes = int(raw)
        if minutes < 0:
            raise ValueError
    except ValueError:
        if not _warned_bad_margin:
            _warned_bad_margin = True
            print(
                f"⚠️  Ignoring {ENV_REFRESH_MARGIN_MINUTES}={raw!r} (expected a "
                f"non-negative integer); using {DEFAULT_REFRESH_MARGIN_MINUTES}.",
                file=sys.stderr,
            )
        return DEFAULT_REFRESH_MARGIN_MINUTES * 60
    return minutes * 60


def needs_refresh(id_token: Optional[str], margin_s: int) -> bool:
    """True if the id_token expires within *margin_s* or has no readable exp.

    gbserver rejects an id_token without exp, so refreshing is its only fix.
    """
    exp = id_token_expiry(id_token)
    return exp is None or exp - time.time() <= margin_s


def format_expiry(exp: float) -> str:
    """*exp* in the user's locale date-time format (``%c``)."""
    import locale

    # Python starts in the C locale; switch LC_TIME only while formatting.
    saved = locale.setlocale(locale.LC_TIME)
    try:
        locale.setlocale(locale.LC_TIME, "")
    except locale.Error:
        pass  # unknown locale setting: C format
    try:
        return time.strftime("%c", time.localtime(exp))
    finally:
        locale.setlocale(locale.LC_TIME, saved)


def store_sso_identity(
    creds: GBCredentials,
    id_token: str,
    username: str,
    user_info,
    keep_missing: bool = False,
) -> str:
    """Set the id_token and profile on *creds* (not saved); returns the login.

    With *keep_missing* (refresh), absent claims keep their stored values: a
    refreshed id_token may omit profile claims.
    """
    section = creds.sso_section
    creds.set("id_token", id_token, section=section)
    # The server's username; older servers don't send it, so guess.
    login_name = (
        username or user_info.preferred_username or user_info.email or user_info.sub
    )
    for key, value in (
        ("login", login_name),
        ("email", user_info.email),
        ("name", user_info.name),
    ):
        if value or not keep_missing:
            creds.set(key, value, section=section)
    return login_name


class NoRefreshToken(Exception):
    """The login has no refresh token (none issued, or dropped after rejection)."""

    def __init__(self):
        super().__init__("no refresh token")


def refresh_sso_login(force: bool, margin_s: int = 0) -> tuple[bool, str]:
    """Refresh the active context's SSO login under the credentials lock;
    returns ``(refreshed, id_token)``.

    Without *force*, a token with more than *margin_s* left (e.g. another
    process just refreshed) is kept. ``SSORefreshRejected`` also drops the
    refresh token.
    """
    from gbcli.utils.sso_auth import SSOLoginClient, SSORefreshRejected

    def _refresh(creds: GBCredentials):
        section = creds.sso_section
        id_token = creds.get("id_token", section=section) or ""
        if not force and not needs_refresh(id_token, margin_s):
            return False, id_token, None
        refresh_token = creds.get("refresh_token", section=section)
        if not refresh_token:
            return False, id_token, NoRefreshToken()
        try:
            result = SSOLoginClient().refresh(refresh_token)
        except SSORefreshRejected as e:
            creds.unset("refresh_token", section)
            return False, id_token, e
        store_sso_identity(
            creds, result.id_token, result.username, result.user_info, keep_missing=True
        )
        if result.refresh_token:
            creds.set("refresh_token", result.refresh_token, section=section)
        # Not rotated: the old one stays valid (RFC 6749 section 6).
        return True, result.id_token, None

    refreshed, id_token, error = GBCredentials().update(_refresh)
    if error is not None:
        raise error
    return refreshed, id_token


def auto_refresh(creds: GBCredentials, id_token: str) -> str:
    """*id_token*, or a refreshed one if it's within the margin of expiry.

    Runs on every credentialed command: cheap when no refresh is due, never
    prompts, and reports only on stderr.
    """
    if not auto_refresh_enabled():
        return id_token
    if not creds.get("refresh_token", section=creds.sso_section):
        return id_token
    margin_s = refresh_margin_seconds()
    if not needs_refresh(id_token, margin_s):
        return id_token
    failed = _last_failure.get(creds.sso_section)
    if (
        failed
        and failed[0] == id_token
        and time.monotonic() - failed[1] < _RETRY_AFTER_S
    ):
        return id_token

    from gbcli.utils.gbcredentials import ConfigLockException
    from gbcli.utils.sso_auth import SSORefreshError, SSORefreshRejected

    exp = id_token_expiry(id_token)
    valid_until = exp if exp is not None and exp > time.time() else None
    try:
        refreshed, new_token = refresh_sso_login(force=False, margin_s=margin_s)
        _last_failure.pop(creds.sso_section, None)
        # format_expiry switches the process locale: only when it's logged.
        if logger.isEnabledFor(logging.DEBUG):
            new_exp = id_token_expiry(new_token)
            logger.debug(
                "SSO login %s automatically; id_token valid until %s",
                "refreshed" if refreshed else "already refreshed by another process",
                format_expiry(new_exp) if new_exp is not None else "unknown",
            )
        return new_token
    except (SSORefreshRejected, NoRefreshToken) as e:
        _last_failure[creds.sso_section] = (id_token, time.monotonic())
        if valid_until is None:
            sys.exit(
                f"❌ Your SSO login has expired and can't be renewed ({e}). "
                "Run 'gb auth login --sso'."
            )
        print(
            f"⚠️  Your SSO login can't be renewed ({e}). Run 'gb auth login --sso' "
            f"before {format_expiry(valid_until)}.",
            file=sys.stderr,
        )
    except (SSORefreshError, ConfigLockException, OSError) as e:
        _last_failure[creds.sso_section] = (id_token, time.monotonic())
        logger.debug("SSO auto-refresh failed: %s", e)
        if valid_until is None:
            print(
                f"⚠️  Your SSO login has expired and couldn't be renewed: {e}",
                file=sys.stderr,
            )
    return id_token
