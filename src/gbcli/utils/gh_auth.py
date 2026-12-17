# SPDX-License-Identifier: Apache-2.0

# import time is required here, even the it is not referenced in the code explicitly
import time
from functools import lru_cache
from typing import List, Optional, Tuple
from urllib.parse import parse_qs

import requests
from pydantic import BaseModel, field_validator

from gbcli.utils.context import github_domain
from gbcommon.types.constants import (
    get_gh_api_base,
    get_gh_credentials_section,
    get_gh_web_base,
)

# https://github.com/cli/cli/blob/8288011149e71d5658b80ebef393522ba2d0e7cc/internal/authflow/flow.go#L24-L27
# The "GitHub CLI" OAuth app — works on both public GitHub and GitHub Enterprise.
# The device flow needs only its client ID, not its secret.
oauthClientID = "178c6fc778ccc68e1d6a"
ContentTypeAppFormUrlEncoded = "application/x-www-form-urlencoded"
DeviceGrantType = "urn:ietf:params:oauth:grant-type:device_code"


def _login_url(path: str) -> str:
    """``https://<the context's GitHub host>/login/<path>``, resolved per call."""
    return f"{get_gh_web_base(github_domain())}/login/{path}"


class DeviceCodeURLResponse(BaseModel):
    device_code: List[str]
    expires_in: List[int]
    interval: List[int]
    user_code: List[str]
    verification_uri: List[str]

    def model_post_init(self, _):
        assert len(self.device_code) == 1
        assert len(self.user_code) == 1
        assert len(self.verification_uri) == 1


class TokenURLResponse(BaseModel):
    access_token: List[str]
    token_type: List[str]
    scope: Optional[List[str]] = None

    def model_post_init(self, _):
        assert len(self.access_token) == 1
        assert len(self.token_type) == 1


class TokenCodeObject(BaseModel):
    device_code: str
    verification_uri: str
    user_code: str


class UserInfoResponse(BaseModel):
    """User info from GitHub"""

    login: str
    id: int
    url: str
    html_url: str
    name: str
    email: str

    @field_validator("name", "email", mode="before")
    @classmethod
    def _null_as_empty(cls, value):
        # GitHub returns null for an unset name or a private email.
        return "" if value is None else value


def get_device_code() -> DeviceCodeURLResponse:
    minimumScopes = ["repo", "read:org", "notifications"]
    data = {"client_id": oauthClientID, "scope": " ".join(minimumScopes)}
    headers = {"Content-Type": ContentTypeAppFormUrlEncoded}
    response = requests.post(_login_url("device/code"), headers=headers, data=data)
    response.raise_for_status()
    data = response.text
    data_obj = parse_qs(data)
    data_obj_parsed = DeviceCodeURLResponse.model_validate(data_obj)
    return data_obj_parsed


def get_token_using_device_code(
    device_code: str,
) -> Tuple[Optional[TokenURLResponse], bool]:
    data = {
        "client_id": oauthClientID,
        "device_code": device_code,
        "grant_type": DeviceGrantType,
    }
    headers = {"Content-Type": ContentTypeAppFormUrlEncoded}
    response = requests.post(
        _login_url("oauth/access_token"), headers=headers, data=data
    )
    response.raise_for_status()
    data = response.text
    data_obj = parse_qs(data)
    if "error" in data_obj:
        assert len(data_obj["error"]) > 0, "invalid error"
        error_type = data_obj["error"][0]
        error_description = error_type
        if "error_description" in data_obj:
            error_description = data_obj["error_description"][0]
        if error_type == "authorization_pending":
            # waiting for the user to authorize
            return None, False
        if error_type == "slow_down":
            # polling too fast, need to slow down
            return None, True
        if error_type == "access_denied":
            raise Exception("the user denied access")
        if error_type == "expired_token":
            raise Exception("the code has expired")
        raise Exception(f"auth error: {error_description}")
    data_obj_parsed = TokenURLResponse.model_validate(data_obj)
    return data_obj_parsed, False


def get_user(token: str, verify: bool = False) -> UserInfoResponse:
    """Identity for ``token``. ``verify=True`` always asks GitHub (used at login)."""
    import os

    from gbcli.utils.context import cli_config
    from gbcli.utils.gbcredentials import SSO_PROVIDER, GBCredentials

    if cli_config().api_key_only:
        creds = GBCredentials()
        login = creds.get("login", section=creds.apikey_section) or os.environ.get(
            "GBSERVER_API_USER", "standalone"
        )
        return UserInfoResponse(
            login=login, id=0, url="", html_url="", name=login, email=""
        )

    creds = GBCredentials()
    default_provider = creds.provider

    if default_provider == SSO_PROVIDER:
        login = creds.get("login", section=creds.sso_section) or ""
        name = creds.get("name", section=creds.sso_section) or login
        email = creds.get("email", section=creds.sso_section) or ""
        return UserInfoResponse(
            login=login, id=0, url="", html_url="", name=name, email=email
        )

    if default_provider == "apikey":
        login = creds.get("login", section=creds.apikey_section) or os.environ.get(
            "GBSERVER_API_USER", ""
        )
        return UserInfoResponse(
            login=login, id=0, url="", html_url="", name=login, email=""
        )

    if verify:
        return _request_github_user(token)

    # The stored token's identity was recorded by `gb auth login`; reuse it instead
    # of a GitHub round-trip on every command. gbserver still authenticates the
    # token itself (a bad one surfaces as GBServerAuthError).
    gh_section = get_gh_credentials_section(github_domain())
    if token and token == creds.get("token", section=gh_section):
        login = creds.get("login", section=gh_section)
        if login:
            email = creds.get("email", section=gh_section) or ""
            return UserInfoResponse(
                login=login, id=0, url="", html_url="", name=login, email=email
            )

    return _fetch_github_user(token)


def _request_github_user(token: str) -> UserInfoResponse:
    headers = {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    response = requests.get(f"{get_gh_api_base(github_domain())}/user", headers=headers)
    response.raise_for_status()
    data_obj = response.json()
    data_obj_parsed = UserInfoResponse.model_validate(data_obj)
    return data_obj_parsed


# A token with no stored identity (e.g. one passed in by gbmcp) costs one /user
# request per process.
_fetch_github_user = lru_cache(maxsize=8)(_request_github_user)


def get_token() -> TokenCodeObject:
    device_code_obj = get_device_code()
    verification_uri = device_code_obj.verification_uri[0]
    user_code = device_code_obj.user_code[0]

    return TokenCodeObject.model_validate(
        {
            "device_code": device_code_obj.device_code[0],
            "verification_uri": verification_uri,
            "user_code": user_code,
        }
    )

    # print("Open this link in the browser:", verification_uri)
    # print("and enter this code:", user_code)
    # answer = input("Open the browser? [y/n]: ")

    # if answer == "" or answer.lower() == "y" or answer.lower() == "yes":
    #     # https://docs.python.org/3/library/webbrowser.html
    #     webbrowser.open(verification_uri)

    # device_code = device_code_obj.device_code[0]
    # # ------------------
    # interval = 5
    # while True:
    #     time.sleep(interval)
    #     try:
    #         token, slow = get_token_using_device_code(device_code)
    #         if token is not None:
    #             return token
    #         if slow:
    #             # https://datatracker.ietf.org/doc/html/rfc8628#section-3.5
    #             # increase polling interval by 5 seconds
    #             interval += 5
    #     except Exception as e:
    #         raise Exception("Login failed") from e
    # # ------------------
