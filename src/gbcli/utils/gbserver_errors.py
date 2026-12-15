# SPDX-License-Identifier: Apache-2.0

"""HTTP error types raised by the CLI's gbserver client helpers.

Owned by gbcli (rather than reusing fastapi's ``HTTPException``) so the CLI does
not import the web framework at startup.
"""

import json
import os
from typing import Any

# Keyed by default_provider; not imported from gbcredentials to stay light.
_RELOGIN_COMMANDS = {
    "github": "gb auth login",
    "sso": "gb auth login --sso",
    "apikey": "gb auth login --api-key",
}


def relogin_hint() -> str:
    """Re-login instruction for the configured auth provider.

    Bare ``gb auth login`` is the GitHub flow (and makes GitHub the default), so an
    SSO or API-key user must be pointed at their own flow instead.
    """
    from gbcli.utils.cli_config import get_local_gb_config
    from gbcli.utils.context import cli_config, credential_sections
    from gbcli.utils.gbcredentials import GBTomlConfig

    # Never exits: this runs while an error is being reported (e.g. in gbmcp).
    try:
        standalone = cli_config().api_key_only
    except (SystemExit, OSError, ValueError):  # no usable context
        standalone = False
    if standalone:
        provider = "apikey"
    else:
        # GBTomlConfig, not GBCredentials: the latter sys.exit()s on a corrupt file.
        try:
            creds = GBTomlConfig(os.path.join(get_local_gb_config(), "credentials"))
            s = credential_sections()
            provider = creds.get(s.provider_key, section=s.provider_section) or "github"
        except (KeyError, OSError, ValueError):  # no GB_CONFIG, unreadable, bad TOML
            provider = "github"
    command = _RELOGIN_COMMANDS.get(provider, _RELOGIN_COMMANDS["github"])
    return f"Run '{command}' to re-authenticate."


def format_detail(detail: Any) -> str:
    """gbserver's error ``detail`` as text for a user.

    Usually a string, but FastAPI's validation errors (422) are a list of
    ``{"loc": [...], "msg": ...}`` dicts, and any JSON value is possible.
    """
    if isinstance(detail, str):
        return detail
    if isinstance(detail, list) and all(
        isinstance(d, dict) and "msg" in d for d in detail
    ):
        parts = []
        for d in detail:
            loc = d.get("loc")
            loc = list(loc) if isinstance(loc, (list, tuple)) else []
            if loc and loc[0] == "body":  # FastAPI's "where": request body, query...
                loc = loc[1:]
            loc = ".".join(str(p) for p in loc)
            parts.append(f"{loc}: {d['msg']}" if loc else str(d["msg"]))
        return "; ".join(parts)
    try:
        return json.dumps(detail)
    except (TypeError, ValueError):
        return str(detail)


class GBServerHTTPError(Exception):
    """A 4xx/5xx response from gbserver; mirrors ``HTTPException``'s fields."""

    def __init__(self, status_code: int, detail: Any = ""):
        super().__init__(f"{status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail


class GBServerAuthError(GBServerHTTPError):
    """gbserver rejected the credentials (401).

    The CLI no longer pre-validates the token against GitHub on every command, so
    this is where an expired or revoked token surfaces. The re-login hint is part
    of ``detail`` so it survives callers that re-wrap ``status_code``/``detail``.
    """

    def __init__(self, detail: Any = ""):
        # gbserver's detail is usually a string but may be any JSON value.
        text = str(detail).rstrip(". ") if detail else ""
        hint = relogin_hint()
        super().__init__(401, f"{text}. {hint}" if text else hint)


def gbserver_http_error(status_code: int, detail: Any = "") -> GBServerHTTPError:
    """Build the error for a failed gbserver response, picking the 401 subclass."""
    if status_code == 401:
        return GBServerAuthError(detail)
    return GBServerHTTPError(status_code, detail)
