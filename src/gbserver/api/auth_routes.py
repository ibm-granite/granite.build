#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Token exchange proxy for SSO (OIDC) login.

The CLI is a public client and must not hold secrets. These endpoints
let gbserver act as the confidential client that holds the
``GBSERVER_OIDC_CLIENT_SECRET`` and performs the token exchange on
behalf of the CLI.

Stateless flow (``/oidc/*``), used by the CLI:
1. ``/oidc/authorize`` redirects to the provider, passing the PKCE challenge through.
2. The provider redirects with the code to the CLI's loopback listener or, for
   ``--remote``, to ``/oidc/remote-callback``, which shows it for pasting.
3. ``/oidc/token`` redeems the code with the client secret; the provider checks the
   CLI's verifier.
4. ``/oidc/refresh`` trades the refresh token for a new id_token.
Nothing is stored, so any worker or pod can serve any step.

Legacy polling flow, kept for older CLIs:
1. CLI opens browser to ``/authorize`` with a PKCE code_challenge and
   a random ``state``.
2. This endpoint redirects the browser to the provider's authorize URL.
3. After the user authenticates, the provider redirects to ``/callback``.
4. The callback exchanges the authorization code for tokens (using the
   server-side client_secret) and stores them in an in-memory session.
5. The CLI polls ``/status`` with the ``state`` and ``code_verifier``.
   Once the PKCE proof is verified, the tokens are returned (one-time).

The legacy flow's in-memory sessions assume a single worker process.
"""

import base64
import hashlib
import html
import json
import os
import re
import time
import urllib.parse
from time import monotonic
from typing import Optional

import jwt
import requests
from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field

from gbserver.api.auth_providers import resolve_oidc_username
from gbserver.api.oidc_discovery import OIDCDiscoveryError, oidc_endpoints
from gbserver.types.constants_base import (
    ENV_VAR_OIDC_CALLBACK_URL,
    ENV_VAR_OIDC_CLIENT_ID,
    ENV_VAR_OIDC_CLIENT_SECRET,
    ENV_VAR_OIDC_REMOTE_CALLBACK_URL,
    oidc_setting,
)
from gbserver.utils.logger import get_logger

logger = get_logger(__name__)

auth_api = FastAPI()

# ---------------------------------------------------------------------------
# Session store
# ---------------------------------------------------------------------------

SESSION_TTL_SECONDS = 300  # 5 minutes


class _AuthSession:
    __slots__ = (
        "code_challenge",
        "status",
        "created_at",
        "access_token",
        "id_token",
        "refresh_token",
        "expires_in",
        "user_info",
        "error_detail",
    )

    def __init__(self, code_challenge: str):
        self.code_challenge = code_challenge
        self.status = "pending"  # "pending" | "complete" | "error"
        self.created_at: float = time.time()
        self.access_token: str = ""
        self.id_token: str = ""
        self.refresh_token: str = ""
        self.expires_in: int = 0
        self.user_info: Optional[dict] = None
        self.error_detail: str = ""


_sessions: dict[str, _AuthSession] = {}


def _cleanup_expired() -> None:
    now = time.time()
    expired = [
        k for k, v in _sessions.items() if now - v.created_at > SESSION_TTL_SECONDS
    ]
    for k in expired:
        del _sessions[k]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_AUTH_COMPLETE_HTML = (
    "<html><body>"
    "<h2>SSO login successful.</h2>"
    "<p>You may close this tab and return to the terminal.</p>"
    "</body></html>"
)

_AUTH_ERROR_HTML_TEMPLATE = (
    "<html><body>"
    "<h2>Authentication failed</h2>"
    "<p>{detail}</p>"
    "<p>Please close this tab and try again.</p>"
    "</body></html>"
)


def _verify_pkce_s256(code_verifier: str, code_challenge: str) -> bool:
    """Verify that ``SHA256(code_verifier)`` matches ``code_challenge``."""
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    computed = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    return computed == code_challenge


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@auth_api.get("/authorize")
def authorize(
    code_challenge: str = Query(...),
    code_challenge_method: str = Query(...),
    state: str = Query(...),
):
    """Start the legacy SSO flow via the proxy.

    Stores the PKCE challenge and redirects the browser to the provider.
    """
    if code_challenge_method != "S256":
        return JSONResponse(
            status_code=400,
            content={"detail": "Only S256 code_challenge_method is supported."},
        )

    if state in _sessions:
        return JSONResponse(
            status_code=409,
            content={"detail": "state value already in use."},
        )

    # Read config at request time (not import time).
    client_id = oidc_setting(ENV_VAR_OIDC_CLIENT_ID)
    callback_url = oidc_setting(ENV_VAR_OIDC_CALLBACK_URL)

    if not client_id:
        return JSONResponse(
            status_code=500,
            content={"detail": "GBSERVER_OIDC_CLIENT_ID is not configured."},
        )
    if not callback_url:
        return JSONResponse(
            status_code=500,
            content={"detail": "GBSERVER_OIDC_CALLBACK_URL is not configured."},
        )
    try:
        authorize_url = oidc_endpoints().authorization_endpoint
    except OIDCDiscoveryError as e:
        return _discovery_failed(e)

    _sessions[state] = _AuthSession(code_challenge=code_challenge)

    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": callback_url,
        "scope": "openid profile email",
        "state": state,
    }
    provider_url = f"{authorize_url}?{urllib.parse.urlencode(params)}"
    return RedirectResponse(url=provider_url, status_code=302)


@auth_api.get("/callback")
def callback(
    state: str = Query(...),
    code: Optional[str] = Query(None),
    error: Optional[str] = Query(None),
    error_description: Optional[str] = Query(None),
):
    """The provider redirects here after the user authenticates.

    Exchanges the authorization code for tokens and stores them in the
    session so the CLI can retrieve them via ``/status``.
    """
    _cleanup_expired()

    session = _sessions.get(state)
    if session is None:
        return HTMLResponse(
            content=_AUTH_ERROR_HTML_TEMPLATE.format(
                detail="Session not found or expired. Please try again."
            ),
            status_code=200,
        )

    if error:
        session.status = "error"
        session.error_detail = error_description or error
        return HTMLResponse(
            content=_AUTH_ERROR_HTML_TEMPLATE.format(
                detail=html.escape(
                    f"The SSO provider returned an error: {error_description or error}"
                )
            ),
            status_code=200,
        )

    if not code:
        session.status = "error"
        session.error_detail = "No authorization code received."
        return HTMLResponse(
            content=_AUTH_ERROR_HTML_TEMPLATE.format(
                detail="No authorization code received from the SSO provider."
            ),
            status_code=200,
        )

    # Exchange the code for tokens (server-side, with client_secret).
    client_id = oidc_setting(ENV_VAR_OIDC_CLIENT_ID)
    client_secret = oidc_setting(ENV_VAR_OIDC_CLIENT_SECRET)
    callback_url = oidc_setting(ENV_VAR_OIDC_CALLBACK_URL)

    # Token exchange
    try:
        token_url = oidc_endpoints().token_endpoint
        token_data = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": callback_url,
            "client_id": client_id,
            "client_secret": client_secret,
        }
        token_resp = requests.post(token_url, data=token_data, timeout=30)
        if token_resp.status_code != 200:
            body = {}
            try:
                body = token_resp.json()
            except Exception:
                pass
            desc = body.get("error_description", body.get("error", token_resp.text))
            session.status = "error"
            session.error_detail = f"Token exchange failed: {desc}"
            logger.error(
                "SSO token exchange failed (%s): %s", token_resp.status_code, desc
            )
            return HTMLResponse(
                content=_AUTH_ERROR_HTML_TEMPLATE.format(
                    detail="Token exchange with the SSO provider failed. Please try again."
                ),
                status_code=200,
            )

        tokens = token_resp.json()
        session.access_token = tokens.get("access_token", "")
        session.id_token = tokens.get("id_token", "")
        session.refresh_token = tokens.get("refresh_token", "")
        session.expires_in = tokens.get("expires_in", 0)
    except Exception as e:
        session.status = "error"
        session.error_detail = f"Token exchange error: {e}"
        logger.exception("SSO token exchange error")
        return HTMLResponse(
            content=_AUTH_ERROR_HTML_TEMPLATE.format(
                detail="An error occurred during token exchange. Please try again."
            ),
            status_code=200,
        )

    claims, error = _id_token_claims(session.id_token)
    if claims is None:
        logger.warning("SSO login has no usable id_token: %s", error)
    session.user_info = _user_info(claims or {})
    session.status = "complete"
    return HTMLResponse(content=_AUTH_COMPLETE_HTML, status_code=200)


@auth_api.get("/status")
def status(
    state: str = Query(...),
    code_verifier: Optional[str] = Query(None),
):
    """CLI polls this endpoint to retrieve tokens after the browser flow.

    Returns ``{"status": "pending"}`` until the callback completes.
    Once complete, the CLI must provide ``code_verifier`` to prove it
    initiated the flow (PKCE).  Tokens are returned once and the
    session is deleted.
    """
    _cleanup_expired()

    session = _sessions.get(state)
    if session is None:
        return JSONResponse(
            status_code=404,
            content={"detail": "Auth session not found or expired."},
        )

    if session.status == "pending":
        return {"status": "pending"}

    if session.status == "error":
        detail = session.error_detail
        del _sessions[state]
        return {"status": "error", "error": detail}

    # status == "complete"
    if not code_verifier:
        return JSONResponse(
            status_code=400,
            content={
                "detail": "code_verifier is required to retrieve completed auth result."
            },
        )

    if not _verify_pkce_s256(code_verifier, session.code_challenge):
        return JSONResponse(
            status_code=401,
            content={"detail": "PKCE verification failed."},
        )

    result = {
        "status": "complete",
        "access_token": session.access_token,
        "id_token": session.id_token,
        "refresh_token": session.refresh_token,
        "expires_in": session.expires_in,
        "user_info": session.user_info or {},
    }

    # One-time retrieval: delete the session.
    del _sessions[state]

    return result


# ---------------------------------------------------------------------------
# Stateless flow: /oidc/authorize, /oidc/remote-callback, /oidc/token
# ---------------------------------------------------------------------------

# The CLI's loopback listener (RFC 8252). The provider's registration pins the port.
_LOOPBACK_REDIRECT_RE = re.compile(r"http://127\.0\.0\.1:([1-9]\d{0,4})/callback")


def _is_loopback_redirect(uri: str) -> bool:
    m = _LOOPBACK_REDIRECT_RE.fullmatch(uri)
    return m is not None and int(m.group(1)) <= 65535


_REMOTE_CALLBACK_PATH = "/oidc/remote-callback"

# Code collapsed so it stays off screen; Copy works regardless and expands it
# if the clipboard is unavailable. Braces doubled for str.format.
_REMOTE_CODE_HTML_TEMPLATE = (
    "<html><body>"
    "<h2>Sign-in complete</h2>"
    "<p>Copy the verification code and paste it into the gb CLI that is "
    "waiting for it.</p>"
    '<p><button id="copy" type="button">Copy verification code</button> '
    '<span id="status"></span></p>'
    "<details><summary>Show code</summary>"
    '<pre id="code" style="white-space:pre-wrap;word-break:break-all;'
    'padding:8px;border:1px solid #888">{code}</pre></details>'
    "<p><b>Only paste it into a gb CLI you started yourself. Never share it "
    "with anyone.</b></p>"
    "<script>"
    "document.getElementById('copy').onclick = function () {{"
    "  var status = document.getElementById('status');"
    "  function manual() {{"
    "    document.querySelector('details').open = true;"
    "    status.textContent = 'Copy failed: copy the code below by hand.';"
    "  }}"
    "  try {{"
    "    navigator.clipboard"
    "      .writeText(document.getElementById('code').textContent)"
    "      .then(function () {{ status.textContent = 'Copied.'; }}, manual);"
    "  }} catch (e) {{ manual(); }}"
    "}};"
    "</script>"
    "</body></html>"
)


def _remote_callback_url() -> str:
    """The ``--remote`` redirect URI: the env override, else derived from the
    legacy callback URL so deployments need no new setting."""
    url = oidc_setting(ENV_VAR_OIDC_REMOTE_CALLBACK_URL)
    if url:
        return url
    legacy = oidc_setting(ENV_VAR_OIDC_CALLBACK_URL).rstrip("/")
    if legacy.endswith("/callback"):
        return legacy[: -len("/callback")] + _REMOTE_CALLBACK_PATH
    return ""


def _resolve_redirect_uri(redirect_uri: Optional[str]) -> Optional[str]:
    """The redirect URI to use, or None if not allowed. Omitted means
    ``--remote``, so the CLI needn't know the registered URL."""
    remote = _remote_callback_url()
    if redirect_uri is None:
        return remote or None
    if _is_loopback_redirect(redirect_uri) or (remote and redirect_uri == remote):
        return redirect_uri
    return None


def _bad_redirect_uri(redirect_uri: Optional[str]) -> JSONResponse:
    if redirect_uri is None:  # --remote, but no URL to derive it from
        return JSONResponse(
            status_code=500,
            content={
                "detail": "GBSERVER_OIDC_REMOTE_CALLBACK_URL (or _CALLBACK_URL) "
                "is not configured."
            },
        )
    return JSONResponse(
        status_code=400, content={"detail": "redirect_uri is not allowed."}
    )


def encode_remote_code(state: str, code: str) -> str:
    """The string the user pastes: ``state`` plus ``code``, so the CLI can
    reject a code from another login."""
    raw = json.dumps({"s": state, "c": code}, separators=(",", ":"))
    return base64.urlsafe_b64encode(raw.encode("utf-8")).rstrip(b"=").decode("ascii")


@auth_api.get("/oidc/authorize")
def oidc_authorize(
    # An S256 challenge is always 43 base64url characters (RFC 7636 section 4.2).
    code_challenge: str = Query(..., pattern=r"^[A-Za-z0-9_-]{43}$"),
    code_challenge_method: str = Query(...),
    state: str = Query(...),
    redirect_uri: Optional[str] = Query(None),
):
    """Redirect the browser to the SSO provider, passing the PKCE challenge through."""
    if code_challenge_method != "S256":
        return JSONResponse(
            status_code=400,
            content={"detail": "Only S256 code_challenge_method is supported."},
        )
    resolved = _resolve_redirect_uri(redirect_uri)
    if resolved is None:
        return _bad_redirect_uri(redirect_uri)
    client_id = oidc_setting(ENV_VAR_OIDC_CLIENT_ID)
    if not client_id:
        return JSONResponse(
            status_code=500,
            content={"detail": "GBSERVER_OIDC_CLIENT_ID is not configured."},
        )
    try:
        authorize_url = oidc_endpoints().authorization_endpoint
    except OIDCDiscoveryError as e:
        return _discovery_failed(e)
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": resolved,
        "scope": "openid profile email",
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
    }
    return RedirectResponse(
        url=f"{authorize_url}?{urllib.parse.urlencode(params)}", status_code=302
    )


@auth_api.get(_REMOTE_CALLBACK_PATH)
def oidc_remote_callback(
    state: Optional[str] = Query(None),
    code: Optional[str] = Query(None),
    error: Optional[str] = Query(None),
    error_description: Optional[str] = Query(None),
):
    """``--remote`` landing page: show the code for the user to paste."""
    if error or not code or not state:
        detail = (
            f"The SSO provider returned an error: {error_description or error}"
            if error
            else "No authorization code received from the SSO provider."
        )
        return HTMLResponse(
            content=_AUTH_ERROR_HTML_TEMPLATE.format(detail=html.escape(detail)),
            status_code=200,
            headers={"Cache-Control": "no-store"},
        )
    return HTMLResponse(
        content=_REMOTE_CODE_HTML_TEMPLATE.format(
            code=html.escape(encode_remote_code(state, code))
        ),
        status_code=200,
        headers={"Cache-Control": "no-store"},
    )


_ERROR_DESCRIPTION_MAX = 200


def _provider_error_summary(body: dict, code: str) -> str:
    """``error`` plus a capped ``error_description``, with the submitted code
    redacted (some providers echo it)."""
    error = str(body.get("error") or "")[:64]
    desc = str(body.get("error_description") or "").replace(code, "[code]")
    if len(desc) > _ERROR_DESCRIPTION_MAX:
        desc = desc[:_ERROR_DESCRIPTION_MAX] + "…"
    return ": ".join(part for part in (error, desc) if part)


def _json_object(resp) -> dict:
    """``resp``'s JSON object body, or {} if it isn't one (e.g. an HTML page)."""
    try:
        body = resp.json()
    except Exception:
        return {}
    return body if isinstance(body, dict) else {}


class OIDCTokenRequest(BaseModel):
    code: str = Field(min_length=1, max_length=2048)
    # RFC 7636 section 4.1.
    code_verifier: str = Field(min_length=43, max_length=128)
    # Omitted for --remote.
    redirect_uri: Optional[str] = None


class _ErrorReply(Exception):
    """Ends the request with *response*."""

    def __init__(self, response: JSONResponse):
        super().__init__(response.status_code)
        self.response = response


def _client_credentials() -> tuple[str, str]:
    """gbserver's ``(client_id, client_secret)``; a 500 if either is unset."""
    client_id = oidc_setting(ENV_VAR_OIDC_CLIENT_ID)
    client_secret = oidc_setting(ENV_VAR_OIDC_CLIENT_SECRET)
    if not client_id or not client_secret:
        raise _ErrorReply(
            JSONResponse(
                status_code=500,
                content={
                    "detail": "GBSERVER_OIDC_CLIENT_ID / _CLIENT_SECRET is not configured."
                },
            )
        )
    return client_id, client_secret


# Less than this left after discovery: fail rather than call the provider.
_MIN_PROVIDER_CALL_S = 2

# /oidc/refresh's whole budget for the provider; the CLI's read timeout
# (SSO_REFRESH_TIMEOUT_S in gbcli) must exceed it.
_REFRESH_TIMEOUT_S = 10


def _provider_token_call(
    data: dict,
    redact: str,
    failure: str,
    rejected: Optional[dict] = None,
    budget: Optional[float] = None,
) -> dict:
    """The provider token endpoint's JSON body for *data*.

    A provider 4xx is a 400, except ``invalid_client``: gbserver's own
    credentials are wrong (502). With *rejected*, only ``invalid_grant`` is a
    400 (body *rejected*); other errors, e.g. a 429, are 502s. *redact* is kept
    out of error text; some providers echo it.

    *budget*, if given, bounds discovery plus the token call; else the call gets
    30s to connect and 30s per read.
    """
    deadline = None if budget is None else monotonic() + budget
    try:
        token_url = oidc_endpoints().token_endpoint
    except OIDCDiscoveryError as e:
        raise _ErrorReply(_discovery_failed(e)) from e
    timeout: tuple[float, float] = (30, 30)
    if deadline is not None:
        remaining = deadline - monotonic()
        if remaining < _MIN_PROVIDER_CALL_S:
            # Don't start a call whose answer (e.g. a rotated token) can't be delivered.
            logger.error(
                "SSO %s skipped: provider discovery used the time budget", failure
            )
            raise _ErrorReply(
                JSONResponse(
                    status_code=502,
                    content={"detail": "The SSO provider's discovery was too slow."},
                )
            )
        # Connecting is quick; the answer gets the rest. requests' read timeout
        # is per socket read, so this bounds a stall, not the total.
        connect = min(3, remaining / 3)
        timeout = (connect, remaining - connect)
    try:
        token_resp = requests.post(token_url, data=data, timeout=timeout)
    except Exception as e:
        logger.exception("SSO %s error", failure)
        raise _ErrorReply(
            JSONResponse(
                status_code=502,
                content={
                    "detail": f"{failure.capitalize()} with the SSO provider failed."
                },
            )
        ) from e
    if token_resp.status_code != 200:
        body_json = _json_object(token_resp)
        desc = _provider_error_summary(body_json, redact)
        logger.error("SSO %s failed (%s): %s", failure, token_resp.status_code, desc)
        client_error = 400 <= token_resp.status_code < 500
        if body_json.get("error") == "invalid_client" or token_resp.status_code == 401:
            client_error = False
        if rejected is not None:
            client_error = body_json.get("error") == "invalid_grant"
        detail = {
            "detail": f"{failure.capitalize()} failed: {desc or token_resp.status_code}"
        }
        raise _ErrorReply(
            JSONResponse(
                status_code=400 if client_error else 502,
                content=(rejected or detail) if client_error else detail,
            )
        )
    tokens = _json_object(token_resp)
    if not tokens:
        logger.error("SSO %s response is not a JSON object", failure)
        raise _ErrorReply(
            JSONResponse(
                status_code=502,
                content={"detail": "The SSO provider's token response is unreadable."},
            )
        )
    return tokens


def _id_token_identity(id_token: str, failure: str) -> tuple[dict, str]:
    """The id_token's claims and gbserver username; 502 without a usable
    username (the middleware would reject every request)."""
    claims, error = _id_token_claims(id_token)
    username = None
    if claims is not None:
        username, error = resolve_oidc_username(claims)
    if claims is None or username is None:
        logger.error("SSO %s has no usable username: %s", failure, error)
        raise _ErrorReply(
            JSONResponse(
                status_code=502,
                content={"detail": f"SSO {failure} failed: {error}."},
            )
        )
    return claims, username


# RFC 6749 section 5.1: token responses must not be cached.
_NO_STORE = {"Cache-Control": "no-store", "Pragma": "no-cache"}


@auth_api.post("/oidc/token")
def oidc_token(body: OIDCTokenRequest):
    """Redeem the code with the client secret; the provider checks the verifier."""
    redirect_uri = _resolve_redirect_uri(body.redirect_uri)
    if redirect_uri is None:
        return _bad_redirect_uri(body.redirect_uri)
    try:
        client_id, client_secret = _client_credentials()
        tokens = _provider_token_call(
            {
                "grant_type": "authorization_code",
                "code": body.code,
                "redirect_uri": redirect_uri,
                "code_verifier": body.code_verifier,
                "client_id": client_id,
                "client_secret": client_secret,
            },
            redact=body.code,
            failure="token exchange",
        )
        access_token = tokens.get("access_token", "")
        if not access_token:
            logger.error("SSO token response had no access_token")
            return JSONResponse(
                status_code=502,
                content={"detail": "The SSO provider returned no access token."},
            )
        id_token = tokens.get("id_token", "")
        claims, username = _id_token_identity(id_token, "login")
    except _ErrorReply as e:
        return e.response
    return JSONResponse(
        headers=_NO_STORE,
        content={
            "access_token": access_token,
            "id_token": id_token,
            "refresh_token": tokens.get("refresh_token", ""),
            "expires_in": tokens.get("expires_in", 0),
            "user_info": _user_info(claims),
            # What gbserver will see as this user's username.
            "username": username,
        },
    )


# 400 codes from /oidc/refresh: the CLI drops its refresh token on either.
REFRESH_REJECTED = "invalid_grant"
REFRESH_UNSUPPORTED = "refresh_unsupported"


class OIDCRefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=1, max_length=8192)


@auth_api.post("/oidc/refresh")
def oidc_refresh(body: OIDCRefreshRequest):
    """Trade a refresh token for a new id_token. A 400 (with ``code``) means
    the refresh token is spent; a 502 may succeed on retry."""
    try:
        client_id, client_secret = _client_credentials()
        tokens = _provider_token_call(
            {
                "grant_type": "refresh_token",
                "refresh_token": body.refresh_token,
                "client_id": client_id,
                "client_secret": client_secret,
            },
            redact=body.refresh_token,
            failure="token refresh",
            rejected={
                "detail": "The SSO provider rejected the refresh token.",
                "code": REFRESH_REJECTED,
            },
            # Within the CLI's timeout: a rotated token it never receives is lost.
            budget=_REFRESH_TIMEOUT_S,
        )
        id_token = tokens.get("id_token", "")
        if not id_token:
            # Optional per OIDC Core 12.2, but gbserver only accepts id_tokens.
            logger.error("SSO refresh response had no id_token")
            return JSONResponse(
                status_code=400,
                content={
                    "detail": "The SSO provider returns no id_token on refresh.",
                    "code": REFRESH_UNSUPPORTED,
                },
            )
        claims, username = _id_token_identity(id_token, "refresh")
    except _ErrorReply as e:
        return e.response
    return JSONResponse(
        headers=_NO_STORE,
        content={
            "id_token": id_token,
            # Empty unless the provider rotated it.
            "refresh_token": tokens.get("refresh_token", ""),
            "user_info": _user_info(claims),
            "username": username,
        },
    )


def _discovery_failed(error: OIDCDiscoveryError) -> JSONResponse:
    logger.error("SSO provider discovery failed: %s", error)
    return JSONResponse(
        status_code=502,
        content={"detail": "The SSO provider's configuration can't be loaded."},
    )


def _id_token_claims(id_token: str) -> tuple[Optional[dict], str]:
    """Claims of an id_token fresh from the provider's token endpoint. Received
    over TLS, so its signature isn't checked here (OIDC Core 3.1.3.7); the
    middleware verifies it on every request."""
    if not id_token:
        return (None, "the SSO provider returned no id_token")
    try:
        return (jwt.decode(id_token, options={"verify_signature": False}), "")
    except jwt.InvalidTokenError as e:
        return (None, f"the SSO provider's id_token can't be decoded ({e})")


def _user_info(claims: dict) -> dict:
    """The profile claims the CLI shows and stores; read from the id_token, so
    no userinfo request is needed."""
    return {
        k: claims[k]
        for k in ("sub", "email", "name", "preferred_username")
        if isinstance(claims.get(k), str)
    }
