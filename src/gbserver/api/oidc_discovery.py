#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""The SSO provider's endpoints, from its OIDC discovery document.

Only ``GBSERVER_OIDC_ISSUER`` is configured; the JWKS, authorization and token
endpoints come from ``{issuer}/.well-known/openid-configuration`` (OIDC
Discovery 1.0).
"""

from dataclasses import dataclass

import requests

from gbserver.types.constants_base import ENV_VAR_OIDC_ISSUER, oidc_setting
from gbserver.utils.logger import get_logger

logger = get_logger(__name__)

_DISCOVERY_TIMEOUT_S = 10


class OIDCDiscoveryError(Exception):
    """The issuer is unset, or its discovery document can't be used."""


@dataclass(frozen=True)
class OIDCEndpoints:
    issuer: str
    jwks_uri: str
    authorization_endpoint: str
    token_endpoint: str


# issuer -> endpoints. Only successes are cached, so a provider outage is
# retried on the next call rather than remembered.
_endpoints: dict[str, OIDCEndpoints] = {}


def oidc_endpoints() -> OIDCEndpoints:
    """The configured issuer's endpoints, fetched once per issuer.

    Raises:
        OIDCDiscoveryError: no issuer is set, or the document can't be fetched,
            is incomplete, or names a different issuer.
    """
    issuer = oidc_setting(ENV_VAR_OIDC_ISSUER)
    if not issuer:
        raise OIDCDiscoveryError(f"{ENV_VAR_OIDC_ISSUER} is not set")
    cached = _endpoints.get(issuer)
    if cached is not None:
        return cached

    url = issuer.rstrip("/") + "/.well-known/openid-configuration"
    try:
        resp = requests.get(url, timeout=_DISCOVERY_TIMEOUT_S)
        resp.raise_for_status()
        doc = resp.json()
    except (requests.RequestException, ValueError) as e:
        raise OIDCDiscoveryError(f"can't fetch {url}: {e}") from e
    if not isinstance(doc, dict):
        raise OIDCDiscoveryError(f"{url} is not a JSON object")
    # OIDC Discovery 1.0 section 4.3: the document must name this issuer.
    if doc.get("issuer") != issuer:
        raise OIDCDiscoveryError(
            f"{url} names issuer {doc.get('issuer')!r}, not {issuer!r}"
        )
    fields = ("jwks_uri", "authorization_endpoint", "token_endpoint")
    missing = [f for f in fields if not isinstance(doc.get(f), str) or not doc[f]]
    if missing:
        raise OIDCDiscoveryError(f"{url} has no {', '.join(missing)}")

    endpoints = OIDCEndpoints(issuer, *(doc[f] for f in fields))
    _endpoints[issuer] = endpoints
    logger.info("OIDC discovery for %s: %s", issuer, endpoints)
    return endpoints
