#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""SSO provider endpoints from the issuer's OIDC discovery document."""

import time
from unittest.mock import MagicMock, patch

import jwt
import pytest
import requests
from cryptography.hazmat.primitives.asymmetric import rsa

from gbserver.api import oidc_discovery
from gbserver.api.auth_providers import OIDCAuthProvider
from gbserver.api.oidc_discovery import OIDCDiscoveryError, oidc_endpoints

ISSUER = "https://idp.example.com/oidc/endpoint/default"
DOC = {
    "issuer": ISSUER,
    "jwks_uri": "https://idp.example.com/v1.0/endpoint/default/jwks",
    "authorization_endpoint": "https://idp.example.com/v1.0/endpoint/default/authorize",
    "token_endpoint": "https://idp.example.com/v1.0/endpoint/default/token",
    "userinfo_endpoint": "https://idp.example.com/v1.0/endpoint/default/userinfo",
}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setattr(oidc_discovery, "_endpoints", {})
    monkeypatch.setenv("GBSERVER_OIDC_ISSUER", ISSUER)


def _doc_response(doc):
    resp = MagicMock()
    resp.json.return_value = doc
    return resp


def test_endpoints_from_discovery_cached():
    with patch(
        "gbserver.api.oidc_discovery.requests.get", return_value=_doc_response(DOC)
    ) as get:
        first = oidc_endpoints()
        second = oidc_endpoints()

    assert first == second
    assert first.jwks_uri == DOC["jwks_uri"]
    assert first.authorization_endpoint == DOC["authorization_endpoint"]
    assert first.token_endpoint == DOC["token_endpoint"]
    get.assert_called_once()
    assert get.call_args.args[0] == f"{ISSUER}/.well-known/openid-configuration"


def test_trailing_slash_on_issuer(monkeypatch):
    monkeypatch.setenv("GBSERVER_OIDC_ISSUER", ISSUER + "/")
    with patch(
        "gbserver.api.oidc_discovery.requests.get",
        return_value=_doc_response({**DOC, "issuer": ISSUER + "/"}),
    ) as get:
        oidc_endpoints()
    assert get.call_args.args[0] == f"{ISSUER}/.well-known/openid-configuration"


def test_unset_issuer(monkeypatch):
    monkeypatch.delenv("GBSERVER_OIDC_ISSUER")
    with pytest.raises(OIDCDiscoveryError, match="GBSERVER_OIDC_ISSUER is not set"):
        oidc_endpoints()


@pytest.mark.parametrize(
    "doc, reason",
    [
        ({**DOC, "issuer": "https://other.example.com"}, "names issuer"),
        ({k: v for k, v in DOC.items() if k != "jwks_uri"}, "has no jwks_uri"),
        ({**DOC, "token_endpoint": ""}, "has no token_endpoint"),
        (["not", "an", "object"], "not a JSON object"),
    ],
)
def test_unusable_document(doc, reason):
    with patch(
        "gbserver.api.oidc_discovery.requests.get", return_value=_doc_response(doc)
    ):
        with pytest.raises(OIDCDiscoveryError, match=reason):
            oidc_endpoints()
    assert oidc_discovery._endpoints == {}


def test_failure_is_retried_not_cached():
    with patch(
        "gbserver.api.oidc_discovery.requests.get",
        side_effect=[requests.ConnectionError("down"), _doc_response(DOC)],
    ) as get:
        with pytest.raises(OIDCDiscoveryError, match="can't fetch"):
            oidc_endpoints()
        assert oidc_endpoints().jwks_uri == DOC["jwks_uri"]
    assert get.call_count == 2


class TestProviderUsesDiscovery:
    def test_identify_needs_no_network(self):
        provider = OIDCAuthProvider(issuer=ISSUER)
        with patch("gbserver.api.oidc_discovery.requests.get") as get:
            assert provider.identify_token("ghp_opaque") is False
        get.assert_not_called()

    def test_validate_fetches_keys_from_discovered_jwks_uri(self):
        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        now = int(time.time())
        token = jwt.encode(
            {
                "iss": ISSUER,
                "sub": "s",
                "email": "user@example.com",
                "aud": "client",
                "exp": now + 60,
                "iat": now,
            },
            key,
            algorithm="RS256",
        )
        signing_key = MagicMock()
        signing_key.key = key.public_key()
        with (
            patch(
                "gbserver.api.oidc_discovery.requests.get",
                return_value=_doc_response(DOC),
            ),
            patch("gbserver.api.auth_providers.PyJWKClient") as jwk_client,
        ):
            jwk_client.return_value.get_signing_key_from_jwt.return_value = signing_key
            user, error = OIDCAuthProvider(
                issuer=ISSUER, client_id="client"
            ).validate_token(token)

        assert error == ""
        assert user.login == "user@example.com"
        assert jwk_client.call_args.args[0] == DOC["jwks_uri"]

    def test_discovery_failure_rejects_token(self):
        with patch(
            "gbserver.api.oidc_discovery.requests.get",
            side_effect=requests.ConnectionError("down"),
        ):
            user, error = OIDCAuthProvider(issuer=ISSUER).validate_token("a.b.c")
        assert user is None
        assert "can't fetch" in error

    def test_requires_issuer(self):
        with pytest.raises(ValueError):
            OIDCAuthProvider(issuer="")
