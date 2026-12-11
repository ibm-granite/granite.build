# Multi-Provider Authentication

## Overview

gbserver supports multiple OAuth / token-based authentication providers for its REST API. The system uses a pluggable provider abstraction that can validate tokens from different identity providers and map them to a common `User` model used throughout the API.

Currently supported providers:

| Provider | Token Format | Mode Value | Description |
|----------|-------------|------------|-------------|
| **GitHub Enterprise** | Opaque (`ghp_*`, `gho_*`) | `github` | GitHub Enterprise tokens validated via `/user` API (default) |
| **SSO (OIDC)** | JWT (RS256) | `oidc` | OIDC tokens validated via JWKS signature verification |
| **API Key** | Static string | `apikey` | Static key for standalone / local development |

The server can run with a single provider or multiple providers simultaneously. When multiple providers are active (`multi` mode), the server auto-detects the token type using format heuristics — JWT tokens are routed to JWT-based providers, opaque tokens are routed to GitHub.

---

## Architecture

### Provider Abstraction

Defined in `src/gbserver/api/auth_providers.py`:

```python
class AuthProvider(ABC):
    @property
    def provider_name(self) -> str: ...
    def identify_token(self, token: str) -> bool: ...
    def validate_token(self, token: str) -> Tuple[Optional[User], str]: ...
```

- **`identify_token()`** — fast heuristic check to determine if a token belongs to this provider (no network calls)
- **`validate_token()`** — full validation including signature verification or API calls; returns a `User` or an error message

### Token Format Detection

The system distinguishes tokens by their format:

1. **JWT detection**: A token containing exactly two `.` separators with valid Base64url segments is classified as JWT-shaped
2. **Issuer matching**: For JWT tokens, the `iss` claim is extracted (without signature verification) and matched against registered providers
3. **Opaque fallback**: Non-JWT tokens are routed to the GitHub provider

This is reliable because GitHub tokens are always opaque strings, while SSO tokens are always RS256-signed JWTs.

### Auth Middleware

`AuthMiddleware` in `src/gbserver/api/auth.py` intercepts all requests (except `/docs`, `/openapi.json`, and `/api/v1/auth/*`). It reads `GBSERVER_AUTH_MODE` at request time and delegates to the appropriate dispatch method:

- `apikey` → static API key validation (unchanged from original)
- `github` / `oidc` / `multi` → provider-based OAuth validation via `_dispatch_oauth()`

Validated users are cached for 10 minutes, or until the token expires if that is sooner (SSO tokens carry their expiry). The cache is keyed by `"{provider_name}:{token}"` to avoid cross-provider collisions.

### Rejected Requests

Every rejected credential gets the same response, whether the token is expired, forged, in a format no configured provider accepts, or a wrong API key:

```http
HTTP/1.1 401 Unauthorized
WWW-Authenticate: Bearer error="invalid_token"

{"detail": "Invalid or expired credentials.", "code": "invalid_credentials"}
```

The response doesn't say which, so a caller can't probe a token; the reason is in the server log. A request with no `Authorization: Bearer` header gets `"code": "missing_credentials"` and `WWW-Authenticate: Bearer`. In either case the client should ask the user to log in again.

### Token Exchange Proxy

The CLI is a public client and must not embed secrets. To support SSO (OIDC) authentication, gbserver acts as a token exchange proxy — it holds the `GBSERVER_OIDC_CLIENT_SECRET` and performs the OAuth token exchange on behalf of the CLI.

Unauthenticated endpoints in `src/gbserver/api/auth_routes.py` implement this: a stateless flow used by the CLI, and a legacy polling flow kept for older CLIs.

**Stateless flow** (`gb auth login --sso`, `--sso --remote`):

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/auth/oidc/authorize` | Redirects the browser to the SSO provider, passing the CLI's PKCE `code_challenge` and `state` through. `redirect_uri` is optional. |
| `GET /api/v1/auth/oidc/remote-callback` | `--remote` only: the provider redirects here; the page shows a verification code (the `state` and authorization code, base64url-encoded) to paste into the CLI. |
| `POST /api/v1/auth/oidc/token` | Redeems `code` with the provider, adding `client_secret`; the provider checks `code_verifier`. Returns the tokens and `user_info`. Exempt from auth. |
| `POST /api/v1/auth/oidc/refresh` | Trades `refresh_token` for a new id_token (`grant_type=refresh_token`), adding `client_secret`. Returns `id_token`, `refresh_token` (empty unless the provider rotated it), `username` and `user_info`. Exempt from auth, since the caller's id_token may have expired. |

`redirect_uri` is the CLI's loopback listener (`http://127.0.0.1:<port>/callback`), or omitted for `--remote`, meaning gbserver's remote-callback URL. Anything else is rejected, and the provider's client registration must list the exact URIs used.

Nothing is stored server-side, so any worker or replica can serve each request. A code can be redeemed only with the PKCE verifier of the CLI that started the login.

`/oidc/refresh` answers 400 with a `code` when the refresh token can't be used again: `invalid_grant` (the provider answered `invalid_grant`, e.g. the token expired or was revoked) or `refresh_unsupported` (the provider returned no id_token, which OIDC Core 12.2 allows). The CLI then drops its refresh token. Any other provider error (e.g. a 429 rate limit, `unauthorized_client`, an outage or an unreadable response) is a 502, which the CLI retries on a later command. gbserver gives provider discovery and the token call 10s together (at most 3s to connect, the rest for the answer), and doesn't call the provider at all if discovery leaves too little of it. The CLI waits 20s for gbserver's answer, so gbserver gives up first and a rotated refresh token it receives isn't lost in between. `requests` read timeouts apply per socket read, so this bounds a stalled provider, not a slow trickle. A 400 without one of these codes (e.g. from a proxy) is treated like a 502. The CLI reads the id_token's expiry from its `exp` claim; the token response's `expires_in` is the access token's.

Because `/oidc/refresh` adds gbserver's client secret, a refresh token alone is enough to get new id_tokens through any reachable gbserver until the provider ends the session. A confidential client's refresh token is normally useless without its secret; `/oidc/token` has no such exposure, since it also needs the PKCE verifier. The CLI keeps the refresh token in `~/.gbcli/credentials`, readable only by its owner (0600). Enable refresh-token rotation with reuse detection at the provider, so reuse of a stolen token revokes the session.

`POST /oidc/token` and `POST /oidc/refresh` are unauthenticated, and each call sends gbserver's client credentials to the provider. A call needs a valid code or refresh token to succeed, but anyone who can reach gbserver can make the provider see failing requests under gbserver's `client_id`, which may count against provider-side rate limits or lockouts for all users. gbserver doesn't rate-limit these endpoints; rely on network exposure and ingress limits.

The `--remote` verification code is read with hidden input, which macOS terminals cap at 1024 bytes per line. The code is base64 of the `state` and the provider's code, so a provider code longer than about 700 characters is cut off and rejected as "not valid". (The server accepts codes up to 2048 characters.)

**Legacy polling flow** (CLIs before the stateless flow):

| Endpoint | Purpose |
|---|---|
| `GET /api/v1/auth/authorize` | CLI opens this in the browser. Stores the PKCE challenge and redirects to the SSO provider. |
| `GET /api/v1/auth/callback` | The SSO provider redirects here after the user authenticates. Exchanges the code for tokens (server-side, with `client_secret`), stores them in a short-lived session, and shows a "close this tab" HTML page. |
| `GET /api/v1/auth/status` | CLI polls this with `state` and `code_verifier`. Once PKCE is verified, returns the tokens (one-time retrieval). |

Sessions are in-memory with a 5-minute TTL, so this flow needs a single-worker server: with `GBSERVER_REST_SERVER_WORKERS` above 1, a step can land on a worker without the session.

### User Model

`User` in `src/gbserver/types/auth.py`:

```python
class User(BaseModel):
    login: str          # Username / identifier
    id: int             # Numeric ID (GitHub ID or hash of the OIDC sub)
    url: str            # API URL (empty for SSO)
    html_url: str       # Profile URL (empty for SSO)
    name: str           # Display name
    email: str          # Email (used for space-access checks)
    auth_provider: str  # "github", "oidc", or "apikey"
    gbserver_created_at: datetime
    token_expires_at: Optional[datetime]  # The token's expiry, when it has one (SSO); bounds caching
```

The `auth_provider` field defaults to `"github"` for backward compatibility. Downstream code uses it to determine provider-specific behavior.

---

## Server Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `GBSERVER_AUTH_MODE` | `github` | Auth mode: `github`, `oidc`, `multi`, or `apikey`. Unset or empty means `github`; any other value is rejected: the REST server won't start, and the middleware rejects every token. |
| `GBSERVER_API_KEY` | (empty) | Static API key for `apikey` mode |
| `GBSERVER_API_USER` | `standalone` | Username for synthetic user in `apikey` mode |
| `GBSERVER_OIDC_ISSUER` | (empty) | The SSO provider's issuer: the expected `iss` of its tokens, and where its endpoints are discovered (see [Provider Discovery](#provider-discovery)) |
| `GBSERVER_OIDC_CLIENT_ID` | (empty) | OIDC client ID for audience validation and authorization requests |
| `GBSERVER_OIDC_CLIENT_SECRET` | (empty) | OIDC client secret for server-side token exchange (required for `--sso`) |
| `GBSERVER_OIDC_CALLBACK_URL` | (empty) | Legacy-flow callback URL registered with the SSO provider (e.g., `https://<gbserver-host>/api/v1/auth/callback`) |
| `GBSERVER_OIDC_REMOTE_CALLBACK_URL` | derived | `--remote` callback URL registered with the SSO provider. Defaults to `GBSERVER_OIDC_CALLBACK_URL` with `/callback` replaced by `/oidc/remote-callback`. |
| `GBSERVER_OIDC_USERNAME_ATTRIBUTE` | `email` | The id_token claim used as the gbserver username (see [SSO Username](#sso-username)) |

The `GBSERVER_OIDC_*` variables are read by `oidc_setting()` in `src/gbserver/types/constants_base.py`. An empty value counts as unset. In the `oidc` and `multi` modes the REST server won't start without the issuer, client ID, client secret and callback URL.

### Provider Discovery

Only the issuer is configured. gbserver reads the provider's `jwks_uri`, `authorization_endpoint` and `token_endpoint` from `{issuer}/.well-known/openid-configuration` (OIDC Discovery 1.0) the first time it needs one, and keeps them for the life of the process (`src/gbserver/api/oidc_discovery.py`). The document must name the configured issuer. If it can't be fetched or used, SSO tokens are rejected and SSO logins fail with a 502, and the next request tries again; GitHub and API-key requests are unaffected. Identifying a token's provider reads only its `iss`, so a GitHub token in `multi` mode never triggers discovery.

gbserver doesn't call the provider's userinfo endpoint: the profile claims it returns at login (`sub`, `email`, `name`, `preferred_username`) come from the id_token.

### SSO Username

An SSO user's gbserver username (`User.login`: the owner of their builds and secrets) is the id_token claim named by `GBSERVER_OIDC_USERNAME_ATTRIBUTE`, `email` by default, exactly as the provider sends it. No other claim is tried: if the token lacks it, the request is rejected (and `/oidc/token` fails the login), so one person can't end up with two usernames. With `email`, a token whose `email_verified` is `false` is rejected too.

Changing the setting on a running deployment changes every SSO user's username, so builds and secrets created before keep the old one as owner.

### Mode Details

**`github` (default)** — Only GitHub Enterprise tokens accepted. This is the original behavior. No configuration changes needed for existing deployments.

**`oidc`** — Only SSO (OIDC) JWT tokens accepted. Requires `GBSERVER_OIDC_ISSUER`; `GBSERVER_OIDC_CLIENT_ID` is also the expected audience.

**`multi`** — Both GitHub and SSO tokens accepted simultaneously. The server auto-detects the token type. The SSO provider is checked first (JWT detection), then GitHub (opaque fallback).

**`apikey`** — Static API key or localhost-only access. Used for standalone / local development.

---

## CLI Authentication

### Prerequisites

SSO authentication requires:

1. An OIDC client registration with the SSO provider (confidential client type) with the `authorization_code` grant type enabled, and the `refresh_token` grant for [SSO refresh](../cli/gb-cli-reference.md#sso-refresh)
2. Register the redirect URIs: `http://127.0.0.1:48731/callback` and `https://<gbserver-host>/api/v1/auth/oidc/remote-callback` (plus `https://<gbserver-host>/api/v1/auth/callback` for older CLIs)
3. Configure the gbserver with `GBSERVER_OIDC_ISSUER`, `GBSERVER_OIDC_CLIENT_ID`, `GBSERVER_OIDC_CLIENT_SECRET`, and `GBSERVER_OIDC_CALLBACK_URL`

The CLI itself requires no OIDC configuration — it only needs the gbserver URL (`GBSERVER_HOST`), which is already configured per environment. The client secret is held exclusively on the server.

### Login Commands

```bash
# GitHub Enterprise (default -- OAuth Device Code flow)
gbcli auth login

# GitHub Enterprise (provide token directly)
gbcli auth login --token

# SSO (browser-based Authorization Code + PKCE via gbserver proxy)
gbcli auth login --sso
gbcli auth login --sso --remote # CLI can't receive the browser redirect (e.g. over SSH)
gbcli auth refresh              # renew the SSO login now (also done automatically near expiry)

# Standalone gbserver (static API key)
gbcli auth login --api-key
```

The `--token`, `--gbserver`, and `--sso` options are mutually exclusive. `--remote` and `--redirect-port` require `--sso` and exclude each other.

### Provider Management

The `auth provider` subcommand shows or changes the default authentication provider without re-logging in. This is useful when credentials for multiple providers are stored and you want to switch between them.

```bash
# Show current provider and login identity
gbcli auth provider

# Switch to a different provider
gbcli auth provider --set github
gbcli auth provider --set sso
gbcli auth provider --set apikey     # or --set gbserver
```

The `--set` option validates that credentials exist for the target provider before switching. If not, it prints an error with the appropriate `auth login` command to run first.

Provider name mapping (synonyms resolve to the same internal value):

| CLI Value | Internal Value | Description |
|-----------|---------------|-------------|
| `github` | `github` | GitHub Enterprise token |
| `sso` | `sso` | SSO (OIDC) id_token |
| `gbserver`, `apikey` | `apikey` | Static API key |

### SSO Login Flow (Proxy-Based)

`gbcli auth login --sso`:

First the CLI checks that gbserver has the `/oidc/*` login: without parameters, `GET /api/v1/auth/oidc/authorize` answers 422, while an older server answers 404 and the CLI stops with an upgrade message. Then:

1. CLI generates a PKCE `code_verifier`, its `code_challenge` (SHA-256), and a random `state`
2. CLI listens on `http://127.0.0.1:48731/callback` (`--redirect-port` overrides the port)
3. CLI opens the browser (after a prompt; if declined, it prints the URL) to `/api/v1/auth/oidc/authorize`
4. gbserver redirects to the SSO provider, adding its `client_id` and passing `code_challenge` through
5. The user signs in; the provider redirects the browser to the CLI's listener with an authorization code
6. CLI checks `state`, then POSTs the code, `code_verifier` and `redirect_uri` to `/api/v1/auth/oidc/token`
7. gbserver redeems the code with `client_secret` (the provider checks the verifier), and returns the tokens, the profile claims from the id_token, and the `username` it will see for this id_token (see [SSO Username](#sso-username))
8. CLI stores the `id_token`, `refresh_token`, `username` (as `login`) and user info in `~/.gbcli/credentials` and sets `default_provider` to `sso`. The access token isn't stored: the CLI never sends it. From a server that sends no `username`, the CLI takes `preferred_username`, else `email`, else `sub`.

With `--remote`, the CLI prints the URL instead of listening, and the provider redirects to `/api/v1/auth/oidc/remote-callback`. That page has a **Copy verification code** button (the code itself is under a collapsed **Show code**); the user pastes the code into the CLI, which checks its `state` and continues at step 6.

`client_secret` never leaves the server, and gbserver keeps no login state. A code intercepted in transit can't be redeemed without the `code_verifier`, which only the CLI's memory holds. PKCE doesn't help if someone else starts the login: an attacker who runs `--sso --remote` and gets a victim to sign in through the printed URL and send back the verification code can redeem it as the victim. The remote-callback page warns against sharing the code; the default loopback flow isn't exposed this way, since the code goes straight to the CLI that started the login.

### Credential Storage

Credentials are stored in `~/.gbcli/credentials` (TOML format, `0600` permissions):

```toml
[user]
default_provider = "sso"     # "github", "sso", or "apikey" — set automatically on login

[user.github]
token = "ghp_..."
login = "username"
email = "user@example.com"

[user.sso]
id_token = "eyJhbG..."
refresh_token = "..."
login = "user@example.com"
email = "user@example.com"
name = "John Doe"

[user.gbserver]
api_key = "..."
login = "standalone"
```

The `default_provider` key determines which token `get_user_token()` returns when making API calls:

- `github` → returns `[user.github] token`
- `sso` → returns `[user.sso] id_token` (the JWT identity token, not the access token)
- `apikey` → returns `[user.gbserver] api_key`

It is set automatically by each `auth login` command and can be changed manually with `auth provider --set`. Any other value, such as `ibmid` with a `[user.ibmid]` section written by an older CLI, isn't read: the CLI asks the user to log in again (`gb auth login --sso`). `gb cleanup --credentials` removes the old file. The CLI doesn't check token expiry itself: gbserver rejects an expired token with a 401 (see [Rejected Requests](#rejected-requests)), and the CLI then prints the login command for the current provider.

---

## Adding a New Provider

To add a new OAuth provider:

1. **Create a provider class** in `src/gbserver/api/auth_providers.py` that extends `AuthProvider`:
   - Implement `provider_name`, `identify_token()`, and `validate_token()`
   - Map the provider's user claims to the `User` model fields

2. **Register the provider** in `build_provider_list()` — add it to the appropriate auth modes

3. **Add environment variables** for any provider-specific configuration to `constants_base.py` and `constants.py`

4. **Add CLI support** (if needed):
   - Create an OIDC client module in `src/gbcli/utils/`
   - Add a login function to `src/gbcli/services/service_auth.py`
   - Add a new `--sso` choice value to `src/gbcli/commands/command_auth.py`
   - Add credential storage section to `src/gbcli/utils/gbcredentials.py`
   - Add the provider name to `_PROVIDER_TO_INTERNAL` / `_INTERNAL_TO_DISPLAY` in `command_auth.py` and the `--set` choices for `auth provider`

---

## Testing

```bash
# Server-side auth proxy tests (authorize, callback, status endpoints)
make py-test ARGS=test/unit/api/test_auth_routes.py

# Server-side stateless flow tests
make py-test ARGS=test/unit/api/test_auth_routes_oidc.py

# Server-side auth provider tests (token detection, validation, middleware)
make py-test ARGS=test/unit/api/test_auth_providers.py

# CLI SSO auth tests (PKCE, loopback and --remote flows, credentials, CLI options)
make py-test ARGS=test/unit/gbcli/utils/test_sso_auth.py

# Existing auth middleware tests (backward compatibility)
make py-test ARGS=test/unit/api/test_auth.py
```
