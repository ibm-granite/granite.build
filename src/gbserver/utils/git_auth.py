#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""
Per-host git transport and token selection.

Each GitHub instance (github.com or an enterprise host) has its own token,
looked up by a slug of its hostname, so a token is only ever sent to the host
it belongs to:

- service token (deployment env): ``GBSERVER_GIT_TOKEN_<SLUG>``; for
  ``DEFAULT_GH_DOMAIN`` also the legacy ``GBSERVER_GITHUB_TOKEN`` (or
  ``GITHUB_TOKEN``).
- build token (user secret, else space secret): ``GIT_TOKEN_<SLUG>``.

``GBSERVER_GIT_TRANSPORT`` picks how a ``git+ssh`` URI is cloned: ``ssh_then_https``
(default: SSH, then HTTPS if SSH fails), ``https`` (skip SSH) or ``ssh``.
"""

import base64
import functools
import os
import string
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Mapping, Optional

from gbcommon.types.constants import DEFAULT_GH_DOMAIN
from gbserver.types.constants import (
    ENV_VAR_DEFAULT_GITHUB_TOKEN,
    ENV_VAR_GIT_TOKEN_PREFIX,
    ENV_VAR_GIT_TRANSPORT,
)
from gbserver.utils.logger import get_logger

logger = get_logger(__name__)

SECRET_TOKEN_PREFIX = "GIT_TOKEN_"

_LABEL_CHARS = frozenset(string.ascii_lowercase + string.digits + "-")


class GitTransport(str, Enum):
    """How a ``git+ssh`` URI is cloned."""

    SSH = "ssh"
    SSH_THEN_HTTPS = "ssh_then_https"
    HTTPS = "https"


DEFAULT_GIT_TRANSPORT = GitTransport.SSH_THEN_HTTPS


def get_git_transport() -> GitTransport:
    """The transport from ``GBSERVER_GIT_TRANSPORT``, read at call time."""
    value = os.getenv(ENV_VAR_GIT_TRANSPORT, "").strip().lower()
    if not value:
        return DEFAULT_GIT_TRANSPORT
    try:
        return GitTransport(value)
    except ValueError:
        logger.warning(
            "ignoring invalid %s=%r (expected one of %s); using %s",
            ENV_VAR_GIT_TRANSPORT,
            value,
            ", ".join(t.value for t in GitTransport),
            DEFAULT_GIT_TRANSPORT.value,
        )
        return DEFAULT_GIT_TRANSPORT


def is_hostname(host: str) -> bool:
    """True for an RFC 1123 hostname (lowercase, without a trailing dot).

    At most 253 characters; dot-separated labels of 1-63 characters from
    ``[a-z0-9-]``, not starting or ending with ``-``.
    """
    if not 0 < len(host) <= 253:
        return False
    return all(
        0 < len(label) <= 63
        and set(label) <= _LABEL_CHARS
        and not label.startswith("-")
        and not label.endswith("-")
        for label in host.split(".")
    )


def host_slug(host: str) -> str:
    """``git.example.com`` -> ``GIT_EXAMPLE_COM``; ``my-git.com`` -> ``MY__GIT_COM``.

    "-" becomes "__" so that look-alike hosts (``a-b.com``, ``a.b.com``) never
    share a token name; that is one-to-one only on hostnames, so anything else
    returns "".
    """
    host = host.strip().lower()
    if not is_hostname(host):
        return ""
    return host.replace("-", "__").replace(".", "_").upper()


@dataclass(frozen=True)
class GitToken:
    """A token plus a label naming where it came from (safe to log)."""

    label: str
    token: str = field(repr=False)


def service_token(host: str) -> Optional[GitToken]:
    """The deployment token for ``host``, most specific name first."""
    slug = host_slug(host)
    if not slug:
        return None
    names = [ENV_VAR_GIT_TOKEN_PREFIX + slug]
    if host.strip().lower() == DEFAULT_GH_DOMAIN.lower():
        names += [ENV_VAR_DEFAULT_GITHUB_TOKEN, "GITHUB_TOKEN"]
    for name in names:
        value = os.getenv(name, "")
        if value:
            return GitToken(label=f"service:{name}", token=value)
    return None


def secret_token(host: str, secrets: Optional[Mapping[str, str]]) -> Optional[GitToken]:
    """The build's token for ``host``: user secrets already override space ones."""
    slug = host_slug(host)
    if not slug:
        return None
    name = SECRET_TOKEN_PREFIX + slug
    value = (secrets or {}).get(name) or ""
    return GitToken(label=f"secret:{name}", token=value) if value else None


@functools.lru_cache(maxsize=256)
def _warn_not_hostname(host: str) -> None:
    """Warn once per host (per process), not on every clone."""
    logger.warning(
        "%r is not an RFC 1123 hostname, so no git token is used for it", host
    )


def get_token_candidates(
    host: str, secrets: Optional[Mapping[str, str]] = None
) -> List[GitToken]:
    """Tokens to try for ``host`` on the server: service first, then the build's.

    The service token is the HTTPS stand-in for the server's SSH identity; the
    build's token covers repos the service account can't read.
    """
    if not host_slug(host):
        _warn_not_hostname(host)
        return []
    service, build = service_token(host), secret_token(host, secrets)
    if service and build and service.token == build.token:
        build = None
    return [t for t in (service, build) if t]


def git_auth_env(
    host: str, token: Optional[str], base_env: Optional[Mapping[str, str]] = None
) -> Dict[str, str]:
    """Env vars that make git send ``token`` to ``https://host/`` only.

    The token goes into an ``http.<url>.extraHeader`` set through
    ``GIT_CONFIG_*``, so it stays out of the URL, argv and ``.git/config``.
    Entries already in ``base_env`` (default: ``os.environ``) are kept.
    Returns no entries without a token.
    """
    if not token:
        return {}
    base = os.environ if base_env is None else base_env
    try:
        count = int(base.get("GIT_CONFIG_COUNT", "0") or "0")
    except ValueError:
        count = 0
    basic = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    return {
        "GIT_CONFIG_COUNT": str(count + 1),
        f"GIT_CONFIG_KEY_{count}": f"http.https://{host}/.extraHeader",
        f"GIT_CONFIG_VALUE_{count}": f"Authorization: Basic {basic}",
    }
