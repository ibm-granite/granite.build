# SPDX-License-Identifier: Apache-2.0

"""Open-Instruct's code-execution API behind a bearer token.

``app`` is upstream's ``open_instruct.code_utils.api:app`` wrapped in an ASGI
middleware that answers 401 to every HTTP request except ``GET /health`` unless it
carries ``Authorization: Bearer <token>``. The token is read once, at import, from
the file named by ``CODE_SERVER_TOKEN_FILE`` (written 0600 by code_server.sh); the
openinstruct-rl image's patched CodeVerifier sends it.

/health stays open: service.sh probes it before publishing the URL, and it answers
nothing but a status.
"""

import hmac
import os

from open_instruct.code_utils.api import app as upstream_app

_UNAUTHORIZED = b'{"detail":"missing or wrong bearer token"}'


def read_token(path: str) -> bytes:
    """Return the token in ``path``, stripped, as bytes.

    :param path: the token file.
    :raises SystemExit: If ``path`` is empty, unreadable or holds no token, so the
        server fails to start rather than running open.
    """
    if not path:
        raise SystemExit("code-server: FATAL: CODE_SERVER_TOKEN_FILE is not set")
    try:
        with open(path, encoding="utf-8") as f:
            token = f.read().strip()
    except OSError as e:
        raise SystemExit(f"code-server: FATAL: cannot read {path}: {e}") from e
    if not token:
        raise SystemExit(f"code-server: FATAL: {path} holds no token")
    return token.encode()


class BearerTokenMiddleware:
    """Refuse HTTP requests without the bearer token, except GET /health."""

    def __init__(self, app, token: bytes) -> None:
        """Wrap ``app``.

        :param app: the ASGI app to protect.
        :param token: the token a request must present.
        """
        self.app = app
        self.expected = b"Bearer " + token

    async def __call__(self, scope, receive, send):
        """Pass an authorised request (or a non-HTTP event) on; answer 401 otherwise."""
        if scope["type"] == "http" and not (
            scope.get("method") == "GET" and scope.get("path") == "/health"
        ):
            got = b""
            for name, value in scope.get("headers", []):
                if name.lower() == b"authorization":
                    got = value
                    break
            if not hmac.compare_digest(got, self.expected):
                await send(
                    {
                        "type": "http.response.start",
                        "status": 401,
                        "headers": [
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(_UNAUTHORIZED)).encode()),
                            (b"www-authenticate", b"Bearer"),
                        ],
                    }
                )
                await send({"type": "http.response.body", "body": _UNAUTHORIZED})
                return
        await self.app(scope, receive, send)


app = BearerTokenMiddleware(
    upstream_app, read_token(os.environ.get("CODE_SERVER_TOKEN_FILE", ""))
)
