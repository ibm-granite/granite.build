#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

import base64
import json
import os
import time
from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from gbserver.api.auth import AuthMiddleware
from gbserver.api.auth_providers import (
    GitHubAuthProvider,
    OIDCAuthProvider,
    _is_jwt_shaped,
    _peek_jwt_issuer,
    build_provider_list,
    get_auth_mode,
    resolve_oidc_username,
)
from gbserver.types.auth import User

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_rsa_keypair():
    """Generate an RSA private/public key pair for test JWT signing."""
    private_key = rsa.generate_private_key(
        public_exponent=65537,
        key_size=2048,
    )
    return private_key


def _make_test_jwt(private_key, claims: dict, headers: dict = None) -> str:
    """Create a signed JWT with the given claims."""
    return jwt.encode(claims, private_key, algorithm="RS256", headers=headers)


def _make_app() -> FastAPI:
    """Build a minimal FastAPI app with AuthMiddleware and a /test endpoint.

    AuthMiddleware authenticates everything except an explicit allow-list
    (see _is_public_path in gbserver.api.auth) — /test deliberately isn't on
    that list, and doesn't need to live under /api/ to be protected: auth is
    the default everywhere now, not just under /api/.
    """
    app = FastAPI()
    app.add_middleware(AuthMiddleware)

    @app.get("/test")
    async def test_endpoint(request: Request):
        user = request.state.data["user"]
        return JSONResponse(
            content={
                "login": user.login,
                "email": user.email,
                "auth_provider": user.auth_provider,
            }
        )

    @app.get("/docs")
    async def docs_endpoint():
        return JSONResponse(content={"docs": True})

    @app.get("/dashboard")
    async def frontend_page_endpoint():
        return JSONResponse(content={"page": True})

    @app.post("/dashboard")
    async def frontend_page_post_endpoint(request: Request):
        user = request.state.data["user"]
        return JSONResponse(content={"login": user.login})

    @app.get("/some/unregistered/path")
    async def unregistered_endpoint(request: Request):
        user = request.state.data["user"]
        return JSONResponse(content={"login": user.login})

    return app


# ---------------------------------------------------------------------------
# Token format detection tests
# ---------------------------------------------------------------------------


class TestTokenFormatDetection:
    """Test _is_jwt_shaped and _peek_jwt_issuer helpers."""

    def test_opaque_github_token_not_jwt(self):
        assert _is_jwt_shaped("ghp_abc123def456") is False

    def test_random_string_not_jwt(self):
        assert _is_jwt_shaped("some-random-token-value") is False

    def test_empty_string_not_jwt(self):
        assert _is_jwt_shaped("") is False

    def test_valid_jwt_structure_detected(self):
        # Create a minimal JWT-like structure
        header = (
            base64.urlsafe_b64encode(json.dumps({"alg": "RS256"}).encode())
            .rstrip(b"=")
            .decode()
        )
        payload = (
            base64.urlsafe_b64encode(json.dumps({"sub": "test"}).encode())
            .rstrip(b"=")
            .decode()
        )
        sig = base64.urlsafe_b64encode(b"fakesig").rstrip(b"=").decode()
        token = f"{header}.{payload}.{sig}"
        assert _is_jwt_shaped(token) is True

    def test_two_dots_but_invalid_base64_not_jwt(self):
        assert _is_jwt_shaped("not.valid!base64.token") is False

    def test_peek_issuer_from_jwt_payload(self):
        header = (
            base64.urlsafe_b64encode(json.dumps({"alg": "RS256"}).encode())
            .rstrip(b"=")
            .decode()
        )
        payload = (
            base64.urlsafe_b64encode(
                json.dumps({"iss": "https://idp.example.com/oidc"}).encode()
            )
            .rstrip(b"=")
            .decode()
        )
        sig = base64.urlsafe_b64encode(b"fakesig").rstrip(b"=").decode()
        token = f"{header}.{payload}.{sig}"
        assert _peek_jwt_issuer(token) == "https://idp.example.com/oidc"

    def test_peek_issuer_returns_none_for_opaque(self):
        assert _peek_jwt_issuer("ghp_abc123") is None


# ---------------------------------------------------------------------------
# GitHubAuthProvider tests
# ---------------------------------------------------------------------------


class TestGitHubAuthProvider:
    def test_identify_opaque_token(self):
        provider = GitHubAuthProvider()
        assert provider.identify_token("ghp_abc123def456") is True

    def test_identify_rejects_jwt(self):
        header = (
            base64.urlsafe_b64encode(json.dumps({"alg": "RS256"}).encode())
            .rstrip(b"=")
            .decode()
        )
        payload = (
            base64.urlsafe_b64encode(json.dumps({"sub": "test"}).encode())
            .rstrip(b"=")
            .decode()
        )
        sig = base64.urlsafe_b64encode(b"fakesig").rstrip(b"=").decode()
        token = f"{header}.{payload}.{sig}"
        provider = GitHubAuthProvider()
        assert provider.identify_token(token) is False

    def test_provider_name(self):
        provider = GitHubAuthProvider()
        assert provider.provider_name == "github"

    def test_validate_success(self):
        provider = GitHubAuthProvider(gh_domain="github.example.com")
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "login": "testuser",
            "id": 12345,
            "url": "https://api.github.example.com/users/testuser",
            "html_url": "https://github.example.com/testuser",
            "name": "Test User",
            "email": "user@example.com",
        }
        mock_response.raise_for_status = MagicMock()

        with patch("gbserver.api.auth_providers.requests") as mock_requests:
            mock_requests.get.return_value = mock_response
            # Need to use the correct import path
            user, error = provider.validate_token("ghp_validtoken")

        assert user is not None
        assert user.login == "testuser"
        assert user.email == "user@example.com"
        assert user.auth_provider == "github"
        assert error == ""

    def test_validate_failure(self):
        provider = GitHubAuthProvider(gh_domain="github.example.com")
        mock_response = MagicMock()
        mock_response.raise_for_status.side_effect = Exception("401 Unauthorized")

        with patch("gbserver.api.auth_providers.requests") as mock_requests:
            mock_requests.get.return_value = mock_response
            user, error = provider.validate_token("ghp_invalidtoken")

        assert user is None
        assert "401" in error or "Unauthorized" in error


# ---------------------------------------------------------------------------
# OIDCAuthProvider tests
# ---------------------------------------------------------------------------


class TestOIDCAuthProvider:
    @pytest.fixture
    def rsa_keypair(self):
        return _make_rsa_keypair()

    @pytest.fixture
    def issuer_url(self):
        return "https://idp.example.com/oidc"

    def _make_provider(self, rsa_keypair, issuer):
        """Create an OIDCAuthProvider with mocked JWKS."""
        provider = OIDCAuthProvider(
            issuer=issuer,
            jwks_uri="https://idp.example.com/oidc/jwks",
            client_id="test-client-id",
        )
        return provider

    def test_provider_name(self, rsa_keypair, issuer_url):
        provider = self._make_provider(rsa_keypair, issuer_url)
        assert provider.provider_name == "oidc"

    def test_identify_valid_oidc_jwt(self, rsa_keypair, issuer_url):
        provider = self._make_provider(rsa_keypair, issuer_url)
        token = _make_test_jwt(
            rsa_keypair,
            {"iss": issuer_url, "sub": "testuser", "exp": int(time.time()) + 3600},
        )
        assert provider.identify_token(token) is True

    def test_identify_rejects_wrong_issuer(self, rsa_keypair, issuer_url):
        provider = self._make_provider(rsa_keypair, issuer_url)
        token = _make_test_jwt(
            rsa_keypair,
            {
                "iss": "https://other-issuer.com",
                "sub": "testuser",
                "exp": int(time.time()) + 3600,
            },
        )
        assert provider.identify_token(token) is False

    def test_identify_rejects_opaque_token(self, rsa_keypair, issuer_url):
        provider = self._make_provider(rsa_keypair, issuer_url)
        assert provider.identify_token("ghp_abc123def456") is False

    def test_validate_valid_jwt(self, rsa_keypair, issuer_url):
        provider = self._make_provider(rsa_keypair, issuer_url)

        now = int(time.time())
        token = _make_test_jwt(
            rsa_keypair,
            {
                "iss": issuer_url,
                "sub": "user-12345",
                "email": "user@example.com",
                "name": "Test User",
                "preferred_username": "testuser",
                "aud": "test-client-id",
                "exp": now + 3600,
                "iat": now,
            },
        )

        # Mock the JWKS client to return our test key
        public_key = rsa_keypair.public_key()
        mock_signing_key = MagicMock()
        mock_signing_key.key = public_key

        with patch.object(
            provider._jwk_client,
            "get_signing_key_from_jwt",
            return_value=mock_signing_key,
        ):
            user, error = provider.validate_token(token)

        assert user is not None
        # The default username attribute is email, even with preferred_username set.
        assert user.login == "user@example.com"
        assert user.email == "user@example.com"
        assert user.name == "Test User"
        assert user.auth_provider == "oidc"
        assert error == ""

    def test_validate_expired_jwt(self, rsa_keypair, issuer_url):
        provider = self._make_provider(rsa_keypair, issuer_url)

        token = _make_test_jwt(
            rsa_keypair,
            {
                "iss": issuer_url,
                "sub": "user-12345",
                "email": "user@example.com",
                "aud": "test-client-id",
                "exp": int(time.time()) - 3600,  # expired
                "iat": int(time.time()) - 7200,
            },
        )

        public_key = rsa_keypair.public_key()
        mock_signing_key = MagicMock()
        mock_signing_key.key = public_key

        with patch.object(
            provider._jwk_client,
            "get_signing_key_from_jwt",
            return_value=mock_signing_key,
        ):
            user, error = provider.validate_token(token)

        assert user is None
        assert "expired" in error.lower()

    def test_validate_wrong_signature(self, rsa_keypair, issuer_url):
        """Token signed with a different key should fail validation."""
        provider = self._make_provider(rsa_keypair, issuer_url)

        # Sign with a different key
        other_key = _make_rsa_keypair()
        token = _make_test_jwt(
            other_key,
            {
                "iss": issuer_url,
                "sub": "user-12345",
                "email": "user@example.com",
                "aud": "test-client-id",
                "exp": int(time.time()) + 3600,
                "iat": int(time.time()),
            },
        )

        # Return the *correct* public key (different from the signing key)
        public_key = rsa_keypair.public_key()
        mock_signing_key = MagicMock()
        mock_signing_key.key = public_key

        with patch.object(
            provider._jwk_client,
            "get_signing_key_from_jwt",
            return_value=mock_signing_key,
        ):
            user, error = provider.validate_token(token)

        assert user is None
        assert "validation failed" in error.lower() or "signature" in error.lower()


# ---------------------------------------------------------------------------
# Username from GBSERVER_OIDC_USERNAME_ATTRIBUTE
# ---------------------------------------------------------------------------


class TestResolveOIDCUsername:
    CLAIMS = {
        "sub": "user-1",
        "email": "User@Example.com",
        "email_verified": True,
        "preferred_username": "u1",
    }

    @pytest.fixture(autouse=True)
    def _default_attribute(self, monkeypatch):
        monkeypatch.delenv("GBSERVER_OIDC_USERNAME_ATTRIBUTE", raising=False)

    def test_default_is_email_as_received(self):
        assert resolve_oidc_username(self.CLAIMS) == ("User@Example.com", "")

    def test_configured_attribute(self, monkeypatch):
        monkeypatch.setenv("GBSERVER_OIDC_USERNAME_ATTRIBUTE", "preferred_username")
        assert resolve_oidc_username(self.CLAIMS) == ("u1", "")

    @pytest.mark.parametrize("value", [None, "", "  ", 123])
    def test_missing_claim_has_no_fallback(self, value):
        claims = {**self.CLAIMS, "email": value}
        if value is None:
            del claims["email"]
        username, error = resolve_oidc_username(claims)
        assert username is None
        assert "GBSERVER_OIDC_USERNAME_ATTRIBUTE" in error

    def test_unverified_email_refused(self):
        username, error = resolve_oidc_username(
            {**self.CLAIMS, "email_verified": False}
        )
        assert username is None
        assert "not verified" in error

    def test_email_verified_absent_is_accepted(self):
        claims = {k: v for k, v in self.CLAIMS.items() if k != "email_verified"}
        assert resolve_oidc_username(claims) == ("User@Example.com", "")


# ---------------------------------------------------------------------------
# build_provider_list tests
# ---------------------------------------------------------------------------


class TestBuildProviderList:
    @pytest.fixture
    def oidc_configured(self, monkeypatch):
        monkeypatch.setenv("GBSERVER_OIDC_ISSUER", "https://idp.example.com")

    def test_github_mode(self):
        providers = build_provider_list("github")
        assert len(providers) == 1
        assert providers[0].provider_name == "github"

    def test_oidc_mode(self, oidc_configured):
        providers = build_provider_list("oidc")
        assert len(providers) == 1
        assert providers[0].provider_name == "oidc"

    def test_multi_mode(self, oidc_configured):
        providers = build_provider_list("multi")
        assert len(providers) == 2
        # The OIDC provider comes first (JWT providers checked first)
        assert providers[0].provider_name == "oidc"
        assert providers[1].provider_name == "github"

    def test_unknown_mode_has_no_providers(self):
        assert build_provider_list("unknown_mode") == []

    def test_unconfigured_oidc_has_no_providers(self, monkeypatch):
        """oidc without an issuer rejects tokens; it doesn't switch to github."""
        monkeypatch.delenv("GBSERVER_OIDC_ISSUER", raising=False)
        assert build_provider_list("oidc") == []


class TestGetAuthMode:
    @pytest.mark.parametrize("value", [None, "", "  "])
    def test_unset_or_blank_is_github(self, monkeypatch, value):
        monkeypatch.delenv("GBSERVER_AUTH_MODE", raising=False)
        if value is not None:
            monkeypatch.setenv("GBSERVER_AUTH_MODE", value)
        assert get_auth_mode() == "github"

    def test_other_values_are_returned_as_is(self, monkeypatch):
        monkeypatch.setenv("GBSERVER_AUTH_MODE", "not-a-mode")
        assert get_auth_mode() == "not-a-mode"


# ---------------------------------------------------------------------------
# User model auth_provider field tests
# ---------------------------------------------------------------------------


class TestUserAuthProvider:
    def test_default_auth_provider_is_github(self):
        user = User(
            login="test", id=1, url="", html_url="", name="Test", email="t@t.com"
        )
        assert user.auth_provider == "github"

    def test_auth_provider_can_be_set(self):
        user = User(
            login="test",
            id=1,
            url="",
            html_url="",
            name="Test",
            email="t@t.com",
            auth_provider="oidc",
        )
        assert user.auth_provider == "oidc"

    def test_github_api_response_without_auth_provider_defaults(self):
        """Simulate a GitHub API response that doesn't include auth_provider."""
        data = {
            "login": "testuser",
            "id": 12345,
            "url": "https://api.github.example.com/users/testuser",
            "html_url": "https://github.example.com/testuser",
            "name": "Test User",
            "email": "user@example.com",
        }
        user = User.model_validate(data)
        assert user.auth_provider == "github"


# ---------------------------------------------------------------------------
# AuthMiddleware integration tests (multi-provider)
# ---------------------------------------------------------------------------


class TestAuthMiddlewareMultiProvider:
    def test_github_mode_with_github_token(self):
        """Default github mode should validate opaque tokens via GitHub API."""
        env = {"GBSERVER_AUTH_MODE": "github"}
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "login": "testuser",
            "id": 12345,
            "url": "https://api.github.example.com/users/testuser",
            "html_url": "https://github.example.com/testuser",
            "name": "Test User",
            "email": "user@example.com",
        }
        mock_response.raise_for_status = MagicMock()

        with patch.dict(os.environ, env, clear=False):
            app = _make_app()
            client = TestClient(app)
            with patch("gbserver.api.auth_providers.requests") as mock_requests:
                mock_requests.get.return_value = mock_response
                response = client.get(
                    "/test",
                    headers={"Authorization": "Bearer ghp_validtoken123"},
                )

        assert response.status_code == 200
        data = response.json()
        assert data["login"] == "testuser"
        assert data["auth_provider"] == "github"

    def test_missing_auth_header_returns_401(self):
        """Missing Authorization header should return 401."""
        env = {"GBSERVER_AUTH_MODE": "github"}
        with patch.dict(os.environ, env, clear=False):
            app = _make_app()
            client = TestClient(app)
            response = client.get("/test")
        assert response.status_code == 401

    def test_analytics_path_requires_auth(self):
        """/api/analytics/* must be authenticated like any other /api/ path —
        it must NOT be bypassed. These routes are included directly into
        root_api (see gbserver/api/root_api.py), so they get no special
        treatment from AuthMiddleware."""
        env = {"GBSERVER_AUTH_MODE": "github"}
        with patch.dict(os.environ, env, clear=False):
            app = _make_app()
            client = TestClient(app)
            response = client.get("/api/analytics/builds/failure-trends/history")
        assert response.status_code == 401

    def test_known_frontend_path_bypasses_auth(self):
        """Known frontend page paths (/dashboard and friends) are public
        regardless of auth mode — the client needs to load the page before
        it has a token. This is an explicit allow-list entry, not
        "everything outside /api/" — see test_unlisted_non_api_path_requires_auth
        below for the contrast."""
        env = {"GBSERVER_AUTH_MODE": "github"}
        with patch.dict(os.environ, env, clear=False):
            app = _make_app()
            client = TestClient(app)
            response = client.get("/dashboard")  # no Authorization header
        assert response.status_code == 200
        assert response.json() == {"page": True}

    def test_unlisted_non_api_path_requires_auth(self):
        """A non-/api/ path that ISN'T on the allow-list must still require
        auth — this is the regression test for the deny-by-default fix.
        Under the old "not /api/" bypass, this would have been public."""
        env = {"GBSERVER_AUTH_MODE": "github"}
        with patch.dict(os.environ, env, clear=False):
            app = _make_app()
            client = TestClient(app)
            response = client.get("/some/unregistered/path")
        assert response.status_code == 401

    def test_post_to_public_frontend_path_requires_auth(self):
        """A non-GET/HEAD request to an otherwise-public path must still
        require auth — the allow-list is GET/HEAD-only by design."""
        env = {"GBSERVER_AUTH_MODE": "github"}
        with patch.dict(os.environ, env, clear=False):
            app = _make_app()
            client = TestClient(app)
            response = client.post("/dashboard")
        assert response.status_code == 401

    def test_docs_allowed_without_auth(self):
        """Docs endpoint should work without authentication in any mode."""
        env = {"GBSERVER_AUTH_MODE": "multi"}
        with patch.dict(os.environ, env, clear=False):
            app = _make_app()
            client = TestClient(app)
            response = client.get("/docs")
        assert response.status_code == 200


# ---------------------------------------------------------------------------
# AuthMiddleware rejection responses
# ---------------------------------------------------------------------------

_ISSUER = "https://idp.example.com/oidc"
_INVALID_BODY = {
    "detail": "Invalid or expired credentials.",
    "code": "invalid_credentials",
}


def _oidc_claims(**overrides) -> dict:
    now = int(time.time())
    claims = {
        "iss": _ISSUER,
        "sub": "user-12345",
        "email": "user@example.com",
        "aud": "test-client-id",
        "exp": now + 3600,
        "iat": now,
    }
    claims.update(overrides)
    return claims


class TestAuthMiddlewareRejections:
    """Every rejected credential gets the same 401, so a caller can't tell
    an expired token from a forged one; only a missing header differs."""

    @pytest.fixture
    def key(self):
        return _make_rsa_keypair()

    @pytest.fixture
    def provider(self, key):
        provider = OIDCAuthProvider(
            issuer=_ISSUER,
            jwks_uri=f"{_ISSUER}/jwks",
            client_id="test-client-id",
        )
        signing_key = MagicMock()
        signing_key.key = key.public_key()
        with patch.object(
            provider._jwk_client, "get_signing_key_from_jwt", return_value=signing_key
        ):
            yield provider

    @pytest.fixture
    def oidc_client(self, provider):
        with (
            patch.dict(os.environ, {"GBSERVER_AUTH_MODE": "oidc"}),
            patch("gbserver.api.auth.build_provider_list", return_value=[provider]),
        ):
            yield TestClient(_make_app())

    @staticmethod
    def _assert_invalid(response):
        assert response.status_code == 401
        assert response.json() == _INVALID_BODY
        assert response.headers["WWW-Authenticate"] == 'Bearer error="invalid_token"'

    def test_expired_token(self, oidc_client, key):
        token = _make_test_jwt(key, _oidc_claims(exp=int(time.time()) - 60))
        self._assert_invalid(
            oidc_client.get("/test", headers={"Authorization": f"Bearer {token}"})
        )

    def test_forged_token(self, oidc_client):
        token = _make_test_jwt(_make_rsa_keypair(), _oidc_claims())
        self._assert_invalid(
            oidc_client.get("/test", headers={"Authorization": f"Bearer {token}"})
        )

    def test_unrecognized_token(self, oidc_client):
        self._assert_invalid(
            oidc_client.get("/test", headers={"Authorization": "Bearer ghp_opaque"})
        )

    def test_wrong_api_key(self):
        with patch.dict(
            os.environ, {"GBSERVER_AUTH_MODE": "apikey", "GBSERVER_API_KEY": "right"}
        ):
            response = TestClient(_make_app()).get(
                "/test", headers={"Authorization": "Bearer wrong"}
            )
        self._assert_invalid(response)

    def test_unknown_auth_mode(self):
        """An unknown mode rejects every token; nothing falls back to GitHub."""
        with (
            patch.dict(os.environ, {"GBSERVER_AUTH_MODE": "not-a-mode"}),
            patch("gbserver.api.auth_providers.requests") as mock_requests,
        ):
            response = TestClient(_make_app()).get(
                "/test", headers={"Authorization": "Bearer ghp_opaque"}
            )
        self._assert_invalid(response)
        mock_requests.get.assert_not_called()

    def test_missing_header(self, oidc_client):
        response = oidc_client.get("/test")
        assert response.status_code == 401
        assert response.json()["code"] == "missing_credentials"
        assert response.headers["WWW-Authenticate"] == "Bearer"

    def test_cache_does_not_outlive_token(self, oidc_client, provider, key):
        """A cached user is dropped once its token expires, even within the
        cache lifetime, so the token is validated (and rejected) again."""
        exp = int(time.time()) + 60
        token = _make_test_jwt(key, _oidc_claims(exp=exp))
        headers = {"Authorization": f"Bearer {token}"}
        assert oidc_client.get("/test", headers=headers).status_code == 200

        after_exp = datetime.fromtimestamp(exp + 1, timezone.utc)
        with (
            patch("gbserver.api.auth.get_time", return_value=after_exp),
            patch.object(
                provider, "validate_token", return_value=(None, "expired")
            ) as revalidate,
        ):
            self._assert_invalid(oidc_client.get("/test", headers=headers))
        revalidate.assert_called_once()
