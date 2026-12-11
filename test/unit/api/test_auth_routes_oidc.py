#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Tests for the stateless SSO flow: /oidc/authorize, /oidc/remote-callback,
/oidc/token, /oidc/refresh."""

import base64
import json
import os
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlparse

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import gbserver.api.auth_routes as auth_routes
from gbserver.api import oidc_discovery
from gbserver.api.auth_routes import auth_api, encode_remote_code

ISSUER = "https://idp.example.com"
ENDPOINTS = oidc_discovery.OIDCEndpoints(
    ISSUER, f"{ISSUER}/jwks", f"{ISSUER}/authorize", f"{ISSUER}/token"
)
ENV = {
    "GBSERVER_OIDC_ISSUER": ISSUER,
    "GBSERVER_OIDC_CLIENT_ID": "test-client-id",
    "GBSERVER_OIDC_CLIENT_SECRET": "test-client-secret",
    "GBSERVER_OIDC_CALLBACK_URL": "https://gbserver.example.com/api/v1/auth/callback",
}
REMOTE_CALLBACK = "https://gbserver.example.com/api/v1/auth/oidc/remote-callback"
LOOPBACK = "http://127.0.0.1:48731/callback"
VERIFIER = "v" * 43  # RFC 7636 minimum length
CHALLENGE = "c" * 43  # an S256 challenge is 43 base64url characters


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    # The issuer's endpoints, as if already fetched from its discovery document.
    monkeypatch.setitem(oidc_discovery._endpoints, ISSUER, ENDPOINTS)
    with patch.dict(os.environ, ENV, clear=False):
        os.environ.pop("GBSERVER_OIDC_REMOTE_CALLBACK_URL", None)
        yield


@pytest.fixture(autouse=True)
def _no_legacy_state():
    """The stateless flow must never touch the legacy in-memory sessions."""
    auth_routes._sessions.clear()
    yield
    assert auth_routes._sessions == {}


def _client():
    return TestClient(auth_api, follow_redirects=False)


def _authorize(**overrides):
    params = {
        "code_challenge": CHALLENGE,
        "code_challenge_method": "S256",
        "state": "state-1",
        "redirect_uri": LOOPBACK,
    }
    params.update(overrides)
    params = {k: v for k, v in params.items() if v is not None}
    return _client().get("/oidc/authorize", params=params)


ID_CLAIMS = {
    "sub": "user-1",
    "email": "user@example.com",
    "email_verified": True,
    "preferred_username": "u1",
}


def _id_token(**overrides):
    """An id_token as the provider returns it; /oidc/token doesn't check its
    signature, so any key does."""
    claims = {k: v for k, v in {**ID_CLAIMS, **overrides}.items() if v is not None}
    return jwt.encode(claims, "test-key", algorithm="HS256")


def _provider_token_ok(id_token=None):
    resp = MagicMock()
    resp.status_code = 200
    resp.json.return_value = {
        "access_token": "at_test",
        "id_token": id_token or _id_token(),
        "refresh_token": "rt_test",
        "expires_in": 3600,
    }
    return resp


# ---------------------------------------------------------------------------
# /oidc/authorize
# ---------------------------------------------------------------------------


class TestOIDCAuthorize:
    @pytest.mark.parametrize("port", [1, 65535])
    def test_accepts_loopback_port_bounds(self, port):
        resp = _authorize(redirect_uri=f"http://127.0.0.1:{port}/callback")
        assert resp.status_code == 302

    def test_redirects_to_provider_with_pkce_passed_through(self):
        resp = _authorize()

        assert resp.status_code == 302
        loc = urlparse(resp.headers["location"])
        assert loc.hostname == "idp.example.com"
        qs = parse_qs(loc.query)
        assert qs["client_id"] == ["test-client-id"]
        assert qs["redirect_uri"] == [LOOPBACK]
        assert qs["state"] == ["state-1"]
        assert qs["code_challenge"] == [CHALLENGE]
        assert qs["code_challenge_method"] == ["S256"]
        assert qs["response_type"] == ["code"]
        assert "client_secret" not in qs

    def test_omitted_redirect_uri_uses_remote_callback(self):
        resp = _authorize(redirect_uri=None)

        assert resp.status_code == 302
        qs = parse_qs(urlparse(resp.headers["location"]).query)
        assert qs["redirect_uri"] == [REMOTE_CALLBACK]

    def test_remote_callback_derived_despite_trailing_slash(self):
        with patch.dict(
            os.environ,
            {"GBSERVER_OIDC_CALLBACK_URL": ENV["GBSERVER_OIDC_CALLBACK_URL"] + "/"},
        ):
            resp = _authorize(redirect_uri=None)
        qs = parse_qs(urlparse(resp.headers["location"]).query)
        assert qs["redirect_uri"] == [REMOTE_CALLBACK]

    def test_explicit_remote_callback_env_wins(self):
        with patch.dict(
            os.environ,
            {"GBSERVER_OIDC_REMOTE_CALLBACK_URL": "https://other.example.com/rc"},
        ):
            resp = _authorize(redirect_uri=None)

        qs = parse_qs(urlparse(resp.headers["location"]).query)
        assert qs["redirect_uri"] == ["https://other.example.com/rc"]

    def test_remote_without_any_callback_config_is_a_config_error(self):
        with patch.dict(os.environ, {"GBSERVER_OIDC_CALLBACK_URL": ""}):
            resp = _authorize(redirect_uri=None)
        assert resp.status_code == 500
        assert "not configured" in resp.json()["detail"]

    @pytest.mark.parametrize(
        "redirect_uri",
        [
            "https://evil.example.com/callback",
            "http://127.0.0.1.evil.example.com:48731/callback",
            "http://127.0.0.1:48731/other",
            "http://127.0.0.1:48731/callback?x=1",
            "https://127.0.0.1:48731/callback",
            "http://localhost:48731/callback",
            "http://127.0.0.1:48731/callback\n",
            "http://127.0.0.1:0/callback",
            "http://127.0.0.1:65536/callback",
            "http://127.0.0.1:99999/callback",
            "http://127.0.0.1:048731/callback",
            # The legacy callback: its handler expects an in-memory session.
            "https://gbserver.example.com/api/v1/auth/callback",
        ],
    )
    def test_rejects_disallowed_redirect_uri(self, redirect_uri):
        resp = _authorize(redirect_uri=redirect_uri)
        assert resp.status_code == 400
        assert "redirect_uri" in resp.json()["detail"]

    def test_rejects_non_s256(self):
        resp = _authorize(code_challenge_method="plain")
        assert resp.status_code == 400

    @pytest.mark.parametrize("challenge", ["", "short", "c" * 44, "c" * 42 + "="])
    def test_rejects_malformed_code_challenge(self, challenge):
        assert _authorize(code_challenge=challenge).status_code == 422

    def test_requires_code_challenge(self):
        resp = _authorize(code_challenge=None)
        assert resp.status_code == 422

    def test_fails_without_client_id(self):
        with patch.dict(os.environ, {"GBSERVER_OIDC_CLIENT_ID": ""}):
            resp = _authorize()
        assert resp.status_code == 500


# ---------------------------------------------------------------------------
# /oidc/remote-callback
# ---------------------------------------------------------------------------


class TestOIDCRemoteCallback:
    def test_shows_code_bound_to_state(self):
        resp = _client().get(
            "/oidc/remote-callback", params={"state": "state-1", "code": "auth-code"}
        )

        assert resp.status_code == 200
        expected = encode_remote_code("state-1", "auth-code")
        assert expected in resp.text
        assert "Never share it" in resp.text
        raw = base64.urlsafe_b64decode(expected + "=" * (-len(expected) % 4))
        assert json.loads(raw) == {"s": "state-1", "c": "auth-code"}

    def test_provider_error_is_shown_escaped(self):
        resp = _client().get(
            "/oidc/remote-callback",
            params={
                "state": "state-1",
                "error": "access_denied",
                "error_description": "<script>x</script>",
            },
        )

        assert resp.status_code == 200
        assert "Authentication failed" in resp.text
        assert "<script>" not in resp.text

    def test_missing_code(self):
        resp = _client().get("/oidc/remote-callback", params={"state": "state-1"})
        assert "No authorization code" in resp.text

    def test_missing_state_shows_error_page(self):
        resp = _client().get(
            "/oidc/remote-callback",
            params={"error": "access_denied", "error_description": "denied"},
        )
        assert resp.status_code == 200
        assert "denied" in resp.text

    @pytest.mark.parametrize(
        "params",
        [{"state": "s", "code": "c"}, {"state": "s", "error": "access_denied"}],
    )
    def test_page_is_not_cached(self, params):
        resp = _client().get("/oidc/remote-callback", params=params)
        assert resp.headers["cache-control"] == "no-store"

    def test_never_calls_provider(self):
        with patch("gbserver.api.auth_routes.requests.post") as post:
            _client().get("/oidc/remote-callback", params={"state": "s", "code": "c"})
        post.assert_not_called()


# ---------------------------------------------------------------------------
# /oidc/token
# ---------------------------------------------------------------------------


class TestOIDCToken:
    def _post(self, **body):
        payload = {"code": "auth-code", "code_verifier": VERIFIER}
        payload.update(body)
        payload = {k: v for k, v in payload.items() if v is not None}
        return _client().post("/oidc/token", json=payload)

    def test_redeems_with_secret_and_verifier(self):
        with (
            patch(
                "gbserver.api.auth_routes.requests.post",
                return_value=_provider_token_ok(),
            ) as post,
        ):
            resp = self._post(redirect_uri=LOOPBACK)

        assert resp.status_code == 200
        assert resp.json() == {
            "access_token": "at_test",
            "id_token": _id_token(),
            "refresh_token": "rt_test",
            "expires_in": 3600,
            # The profile claims, read from the id_token.
            "user_info": {
                "sub": "user-1",
                "email": "user@example.com",
                "preferred_username": "u1",
            },
            "username": "user@example.com",
        }
        assert post.call_args.args[0] == ENDPOINTS.token_endpoint
        # Login has no budget: 30s to connect, 30s per read, as before refresh.
        assert post.call_args.kwargs["timeout"] == (30, 30)
        sent = post.call_args.kwargs["data"]
        assert sent == {
            "grant_type": "authorization_code",
            "code": "auth-code",
            "redirect_uri": LOOPBACK,
            "code_verifier": VERIFIER,
            "client_id": "test-client-id",
            "client_secret": "test-client-secret",
        }

    def _redeem_with(self, id_token):
        with (
            patch(
                "gbserver.api.auth_routes.requests.post",
                return_value=_provider_token_ok(id_token),
            ),
        ):
            return self._post(redirect_uri=LOOPBACK)

    def test_username_from_configured_attribute(self, monkeypatch):
        monkeypatch.setenv("GBSERVER_OIDC_USERNAME_ATTRIBUTE", "preferred_username")
        resp = self._redeem_with(_id_token())
        assert resp.status_code == 200
        assert resp.json()["username"] == "u1"

    @pytest.mark.parametrize(
        "id_token, reason",
        [
            (_id_token(email=None), "no 'email' claim"),
            (_id_token(email_verified=False), "not verified"),
            ("not-a-jwt", "can't be decoded"),
        ],
    )
    def test_no_usable_username_fails_login(self, id_token, reason):
        """Login fails up front rather than leaving the CLI with a token every
        request would reject."""
        resp = self._redeem_with(id_token)
        assert resp.status_code == 502
        assert reason in resp.json()["detail"]

    def test_omitted_redirect_uri_uses_remote_callback(self):
        with (
            patch(
                "gbserver.api.auth_routes.requests.post",
                return_value=_provider_token_ok(),
            ) as post,
        ):
            resp = self._post()

        assert resp.status_code == 200
        assert post.call_args.kwargs["data"]["redirect_uri"] == REMOTE_CALLBACK

    def test_rejects_disallowed_redirect_uri_without_calling_provider(self):
        with patch("gbserver.api.auth_routes.requests.post") as post:
            resp = self._post(redirect_uri="https://evil.example.com/callback")

        assert resp.status_code == 400
        post.assert_not_called()

    def test_provider_rejection_maps_to_400(self):
        bad = MagicMock()
        bad.status_code = 400
        bad.json.return_value = {
            "error": "invalid_grant",
            "error_description": "PKCE verification failed",
        }
        with patch("gbserver.api.auth_routes.requests.post", return_value=bad):
            resp = self._post(redirect_uri=LOOPBACK)

        assert resp.status_code == 400
        assert "PKCE verification failed" in resp.json()["detail"]

    def test_provider_server_error_maps_to_502(self):
        bad = MagicMock()
        bad.status_code = 503
        bad.json.side_effect = ValueError("not json")
        with patch("gbserver.api.auth_routes.requests.post", return_value=bad):
            resp = self._post(redirect_uri=LOOPBACK)
        assert resp.status_code == 502

    def test_provider_unreachable_maps_to_502(self):
        with patch(
            "gbserver.api.auth_routes.requests.post",
            side_effect=ConnectionError("down"),
        ):
            resp = self._post(redirect_uri=LOOPBACK)
        assert resp.status_code == 502
        assert "down" not in resp.text

    def test_provider_error_is_capped_and_redacted(self, caplog):
        bad = MagicMock()
        bad.status_code = 400
        bad.json.return_value = {
            "error": "invalid_grant",
            "error_description": "code auth-code was rejected " + "x" * 500,
        }
        with patch("gbserver.api.auth_routes.requests.post", return_value=bad):
            resp = self._post(redirect_uri=LOOPBACK)

        detail = resp.json()["detail"]
        assert detail.startswith("Token exchange failed: invalid_grant: code [code]")
        assert len(detail) < 300
        for text in (detail, caplog.text):
            assert "auth-code" not in text
            assert "x" * 300 not in text

    def test_invalid_client_is_a_server_error(self):
        """The provider rejecting gbserver's own credentials isn't the user's fault."""
        bad = MagicMock()
        bad.status_code = 401
        bad.json.return_value = {"error": "invalid_client"}
        with patch("gbserver.api.auth_routes.requests.post", return_value=bad):
            resp = self._post(redirect_uri=LOOPBACK)
        assert resp.status_code == 502

    def test_user_info_has_only_profile_claims(self):
        """Other id_token claims (e.g. groups) aren't passed to the CLI, and no
        userinfo request is made."""
        token = _id_token(name="User", groups=["g"], email_verified=True)
        with (
            patch(
                "gbserver.api.auth_routes.requests.post",
                return_value=_provider_token_ok(token),
            ),
            patch("gbserver.api.auth_routes.requests.get") as get,
        ):
            resp = self._post(redirect_uri=LOOPBACK)
        assert resp.status_code == 200
        assert resp.json()["user_info"] == {
            "sub": "user-1",
            "email": "user@example.com",
            "name": "User",
            "preferred_username": "u1",
        }
        get.assert_not_called()

    def test_token_response_is_not_cacheable(self):
        with (
            patch(
                "gbserver.api.auth_routes.requests.post",
                return_value=_provider_token_ok(),
            ),
        ):
            resp = self._post(redirect_uri=LOOPBACK)
        assert resp.headers["cache-control"] == "no-store"

    def test_discovery_failure_is_a_server_error(self, monkeypatch):
        """A provider whose configuration can't be loaded fails the login
        without contacting its token endpoint."""
        monkeypatch.delitem(oidc_discovery._endpoints, ISSUER)
        with (
            patch(
                "gbserver.api.oidc_discovery.requests.get",
                side_effect=oidc_discovery.requests.ConnectionError("down"),
            ),
            patch("gbserver.api.auth_routes.requests.post") as post,
        ):
            resp = self._post(redirect_uri=LOOPBACK)
        assert resp.status_code == 502
        post.assert_not_called()

    @pytest.mark.parametrize(
        "unset", ["GBSERVER_OIDC_CLIENT_ID", "GBSERVER_OIDC_CLIENT_SECRET"]
    )
    def test_missing_client_credentials_is_a_config_error(self, unset):
        with (
            patch.dict(os.environ, {unset: ""}),
            patch("gbserver.api.auth_routes.requests.post") as post,
        ):
            resp = self._post(redirect_uri=LOOPBACK)
        assert resp.status_code == 500
        post.assert_not_called()

    def test_remote_without_callback_config_is_a_config_error(self):
        with (
            patch.dict(os.environ, {"GBSERVER_OIDC_CALLBACK_URL": ""}),
            patch("gbserver.api.auth_routes.requests.post") as post,
        ):
            resp = self._post()
        assert resp.status_code == 500
        post.assert_not_called()

    def test_token_response_without_access_token_is_an_error(self):
        empty = MagicMock()
        empty.status_code = 200
        empty.json.return_value = {"id_token": "idt"}
        with patch("gbserver.api.auth_routes.requests.post", return_value=empty):
            resp = self._post(redirect_uri=LOOPBACK)
        assert resp.status_code == 502

    @pytest.mark.parametrize("verifier", ["x" * 42, "x" * 129])
    def test_rejects_verifier_outside_rfc7636_length(self, verifier):
        with patch("gbserver.api.auth_routes.requests.post") as post:
            resp = self._post(redirect_uri=LOOPBACK, code_verifier=verifier)
        assert resp.status_code == 422
        post.assert_not_called()

    def test_rejects_oversized_code(self):
        resp = self._post(redirect_uri=LOOPBACK, code="c" * 2049)
        assert resp.status_code == 422

    @pytest.mark.parametrize("status", [200, 400])
    @pytest.mark.parametrize("body", [ValueError("not json"), ["a", "list"]])
    def test_non_object_provider_body_is_a_clean_error(self, status, body):
        resp_obj = MagicMock()
        resp_obj.status_code = status
        if isinstance(body, Exception):
            resp_obj.json.side_effect = body
        else:
            resp_obj.json.return_value = body
        with patch("gbserver.api.auth_routes.requests.post", return_value=resp_obj):
            resp = self._post(redirect_uri=LOOPBACK)
        assert resp.status_code == (502 if status == 200 else 400)

    def test_requires_verifier(self):
        resp = _client().post(
            "/oidc/token", json={"code": "c", "redirect_uri": LOOPBACK}
        )
        assert resp.status_code == 422

    def test_secret_never_in_response_or_logs(self, caplog):
        bad = MagicMock()
        bad.status_code = 400
        bad.json.return_value = {"error": "invalid_grant"}
        with patch("gbserver.api.auth_routes.requests.post", return_value=bad):
            resp = self._post(redirect_uri=LOOPBACK)

        for text in (resp.text, caplog.text):
            assert "test-client-secret" not in text
            assert VERIFIER not in text
            assert "auth-code" not in text


# ---------------------------------------------------------------------------
# Stateless across workers
# ---------------------------------------------------------------------------


def test_steps_on_separate_app_instances():
    """Authorize in one worker, redeem in another with its own copy of
    auth_routes, so no module-level state carries over."""
    import importlib.util

    worker_a = FastAPI()
    worker_a.mount("/auth", auth_routes.auth_api)

    resp = TestClient(worker_a, follow_redirects=False).get(
        "/auth/oidc/authorize",
        params={
            "code_challenge": CHALLENGE,
            "code_challenge_method": "S256",
            "state": "s",
            "redirect_uri": LOOPBACK,
        },
    )
    assert resp.status_code == 302

    # Worker B: a separate module object, as in another process.
    spec = importlib.util.spec_from_file_location(
        "auth_routes_worker_b", auth_routes.__file__
    )
    worker_b_routes = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker_b_routes)
    assert worker_b_routes.auth_api is not auth_routes.auth_api

    worker_b = FastAPI()
    worker_b.mount("/auth", worker_b_routes.auth_api)
    # Patching requests reaches both copies.
    with (patch("requests.post", return_value=_provider_token_ok()),):
        resp = TestClient(worker_b).post(
            "/auth/oidc/token",
            json={"code": "x", "code_verifier": VERIFIER, "redirect_uri": LOOPBACK},
        )
    assert resp.status_code == 200


# ---------------------------------------------------------------------------
# /oidc/refresh
# ---------------------------------------------------------------------------


def _provider_resp(status_code, body):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = body
    return resp


class TestOIDCRefresh:
    def _refresh(self, provider_resp=None, side_effect=None, refresh_token="rt_old"):
        with patch(
            "gbserver.api.auth_routes.requests.post",
            return_value=provider_resp,
            side_effect=side_effect,
        ) as post:
            resp = _client().post(
                "/oidc/refresh", json={"refresh_token": refresh_token}
            )
        return resp, post

    def test_refreshes_with_client_secret(self):
        resp, post = self._refresh(
            _provider_resp(
                200,
                {
                    "access_token": "at_new",
                    "id_token": _id_token(),
                    "refresh_token": "rt_new",
                    "expires_in": 300,
                },
            )
        )

        assert resp.status_code == 200
        assert resp.headers["cache-control"] == "no-store"
        # No access_token or expires_in: the CLI sends and times the id_token.
        assert resp.json() == {
            "id_token": _id_token(),
            "refresh_token": "rt_new",
            "user_info": {
                "sub": "user-1",
                "email": "user@example.com",
                "preferred_username": "u1",
            },
            "username": "user@example.com",
        }
        assert post.call_args.args[0] == ENDPOINTS.token_endpoint
        # Within the 10s budget, mostly for the provider's answer.
        connect, read = post.call_args.kwargs["timeout"]
        assert connect + read <= 10 and connect <= 3 and read > 6
        # No scope: the provider keeps the login's.
        assert post.call_args.kwargs["data"] == {
            "grant_type": "refresh_token",
            "refresh_token": "rt_old",
            "client_id": "test-client-id",
            "client_secret": "test-client-secret",
        }

    def test_unrotated_refresh_token_comes_back_empty(self):
        resp, _ = self._refresh(_provider_resp(200, {"id_token": _id_token()}))
        assert resp.status_code == 200
        assert resp.json()["refresh_token"] == ""

    def test_no_id_token_is_unsupported(self):
        """OIDC Core 12.2 lets a provider omit it; that's not worth retrying."""
        resp, _ = self._refresh(_provider_resp(200, {"access_token": "at_new"}))
        assert resp.status_code == 400
        assert resp.json()["code"] == "refresh_unsupported"

    def test_rejected_refresh_token(self):
        resp, _ = self._refresh(
            _provider_resp(
                400,
                {
                    "error": "invalid_grant",
                    "error_description": "token rt_old has expired",
                },
            )
        )
        assert resp.status_code == 400
        assert resp.json()["code"] == "invalid_grant"
        assert "rt_old" not in resp.text

    def test_rejected_refresh_token_is_not_logged(self, caplog):
        self._refresh(
            _provider_resp(
                400,
                {"error": "invalid_grant", "error_description": "rt_old is revoked"},
            )
        )
        assert "rt_old" not in caplog.text

    @pytest.mark.parametrize(
        "provider_resp",
        [
            _provider_resp(503, {}),
            _provider_resp(401, {"error": "invalid_client"}),
            _provider_resp(400, {"error": "invalid_client"}),
            # Not the refresh token's fault: it must survive these.
            _provider_resp(429, {"error": "slow_down"}),
            _provider_resp(403, {}),
            _provider_resp(400, {"error": "unauthorized_client"}),
            _provider_resp(400, {"error": "invalid_request"}),
        ],
    )
    def test_provider_or_client_failure_is_retryable(self, provider_resp):
        resp, _ = self._refresh(provider_resp)
        assert resp.status_code == 502
        assert "code" not in resp.json()

    def test_unreadable_provider_response_is_retryable(self):
        provider_resp = _provider_resp(200, None)
        provider_resp.json.side_effect = ValueError("not JSON")
        resp, _ = self._refresh(provider_resp)
        assert resp.status_code == 502
        assert "code" not in resp.json()

    def test_unreachable_provider_is_retryable(self):
        resp, _ = self._refresh(side_effect=ConnectionError("down"))
        assert resp.status_code == 502

    def test_slow_discovery_skips_the_provider_call(self):
        """No time left for the CLI to get a rotated token: don't spend it."""
        clock = iter([100.0, 109.0])
        with patch.object(auth_routes, "monotonic", lambda: next(clock)):
            resp, post = self._refresh(_provider_resp(200, {"id_token": _id_token()}))
        assert resp.status_code == 502
        assert "code" not in resp.json()
        post.assert_not_called()

    def test_discovery_time_counts_against_the_budget(self):
        clock = iter([100.0, 104.0])
        with patch.object(auth_routes, "monotonic", lambda: next(clock)):
            resp, post = self._refresh(_provider_resp(200, {"id_token": _id_token()}))
        assert resp.status_code == 200
        # 6s left: a third to connect, the rest to read.
        assert post.call_args.kwargs["timeout"] == (2.0, 4.0)

    def test_no_usable_username(self):
        resp, _ = self._refresh(
            _provider_resp(200, {"id_token": _id_token(email=None)})
        )
        assert resp.status_code == 502
        assert "no 'email' claim" in resp.json()["detail"]

    def test_empty_refresh_token_is_invalid(self):
        resp, post = self._refresh(refresh_token="")
        assert resp.status_code == 422
        post.assert_not_called()


# ---------------------------------------------------------------------------
# Auth middleware exemption
# ---------------------------------------------------------------------------


class TestMiddlewareExemption:
    def _app(self):
        from gbserver.api.auth import AuthMiddleware

        app = FastAPI()
        app.add_middleware(AuthMiddleware)
        app.mount("/api/v1/auth", auth_api)

        @app.post("/api/v1/builds/something")
        def protected_post():
            return {"ok": True}

        return app

    def test_token_post_needs_no_bearer(self):
        client = TestClient(self._app())
        with (
            patch.dict(os.environ, {"GBSERVER_AUTH_MODE": "oidc"}),
            patch(
                "gbserver.api.auth_routes.requests.post",
                return_value=_provider_token_ok(),
            ),
        ):
            resp = client.post(
                "/api/v1/auth/oidc/token",
                json={"code": "x", "code_verifier": VERIFIER, "redirect_uri": LOOPBACK},
            )
        assert resp.status_code == 200

    def test_refresh_post_needs_no_bearer(self):
        client = TestClient(self._app())
        with (
            patch.dict(os.environ, {"GBSERVER_AUTH_MODE": "oidc"}),
            patch(
                "gbserver.api.auth_routes.requests.post",
                return_value=_provider_token_ok(),
            ),
        ):
            resp = client.post(
                "/api/v1/auth/oidc/refresh", json={"refresh_token": "rt"}
            )
        assert resp.status_code == 200

    @pytest.mark.parametrize(
        "path",
        [
            "/api/v1/builds/something",
            # Only the exact token path is exempt, not the whole auth prefix.
            "/api/v1/auth/oidc/authorize",
            "/api/v1/auth/oidc/token/extra",
            "/api/v1/auth/oidc/refresh/extra",
        ],
    )
    def test_other_posts_still_need_auth(self, path):
        client = TestClient(self._app())
        with patch.dict(os.environ, {"GBSERVER_AUTH_MODE": "oidc"}):
            resp = client.post(path, json={})
        assert resp.status_code == 401


# ---------------------------------------------------------------------------
# Legacy /callback
# ---------------------------------------------------------------------------


def test_legacy_callback_escapes_error_description():
    """The legacy page renders the provider's error text; it must not be markup."""
    auth_routes._sessions["xss-state"] = auth_routes._AuthSession(code_challenge="c")
    resp = _client().get(
        "/callback",
        params={
            "state": "xss-state",
            "error": "x",
            "error_description": "<script>alert(1)</script>",
        },
    )
    auth_routes._sessions.clear()
    assert "<script>" not in resp.text
    assert "&lt;script&gt;" in resp.text


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------


class TestOIDCSetting:
    @pytest.fixture(autouse=True)
    def _clean(self, monkeypatch):
        for var in (
            "GBSERVER_OIDC_CLIENT_ID",
            "GBSERVER_OIDC_USERNAME_ATTRIBUTE",
        ):
            monkeypatch.delenv(var, raising=False)

    def test_reads_the_variable(self, monkeypatch):
        from gbserver.types.constants_base import ENV_VAR_OIDC_CLIENT_ID, oidc_setting

        monkeypatch.setenv("GBSERVER_OIDC_CLIENT_ID", "id")
        assert oidc_setting(ENV_VAR_OIDC_CLIENT_ID) == "id"

    @pytest.mark.parametrize("blank", ["", "   "])
    def test_blank_counts_as_unset(self, monkeypatch, blank):
        from gbserver.types.constants_base import (
            ENV_VAR_OIDC_USERNAME_ATTRIBUTE,
            oidc_setting,
        )

        monkeypatch.setenv("GBSERVER_OIDC_USERNAME_ATTRIBUTE", blank)
        assert oidc_setting(ENV_VAR_OIDC_USERNAME_ATTRIBUTE) == "email"

    def test_default_when_unset(self):
        from gbserver.types.constants_base import (
            ENV_VAR_OIDC_CLIENT_ID,
            ENV_VAR_OIDC_USERNAME_ATTRIBUTE,
            oidc_setting,
        )

        assert oidc_setting(ENV_VAR_OIDC_CLIENT_ID) == ""
        assert oidc_setting(ENV_VAR_OIDC_USERNAME_ATTRIBUTE) == "email"
