# SPDX-License-Identifier: Apache-2.0

import os
from typing import Optional

from requests.exceptions import ConnectionError

from gbcli.utils.context import (
    github_domain,
    server_api,
)
from gbcli.utils.gbconstants import (
    RITS_LIST_URL,
    VPN_TUNNELALL_CONNECTION_ERROR_MESSAGE,
)
from gbcli.utils.gbcredentials import SSO_PROVIDER, GBCredentials
from gbcli.utils.gbserver import gbserver_get, make_gbserver_call
from gbcli.utils.gh_auth import *
from gbcli.utils.gh_auth import _request_github_user
from gbcli.utils.spaceutil import resolve_space
from gbcommon.types.constants import get_gh_credentials_section


def gh_token():
    return get_token()


def gh_token_verify(device_code: str) -> TokenURLResponse:
    interval = 5
    while True:
        time.sleep(interval)
        try:
            token, slow = get_token_using_device_code(device_code)
            if token is not None:
                return token
            if slow:
                # https://datatracker.ietf.org/doc/html/rfc8628#section-3.5
                # increase polling interval by 5 seconds
                interval += 5
        except Exception as e:
            raise Exception("Login failed") from e


def gh_login(gh_access_token: str):
    from gbcli.utils.context import cli_config

    # Record the token's own GitHub identity, whatever default_provider this
    # login replaces. Standalone has no GitHub: keep its synthetic user.
    if cli_config().api_key_only:
        user_obj = get_user(token=gh_access_token)
    else:
        user_obj = _request_github_user(gh_access_token)
    gh_section = get_gh_credentials_section(github_domain())
    credentials = GBCredentials()
    credentials.set("token", gh_access_token, section=gh_section)
    credentials.set("login", user_obj.login, section=gh_section)
    credentials.set("email", user_obj.email, section=gh_section)
    credentials.set_provider("github")
    credentials.save()

    return user_obj.login


def lh_artifact_token(github_token: str, callback=None) -> str:
    url = f"{server_api("secrets")}lakehouse/artifact_token"
    token = make_gbserver_call(
        lambda: gbserver_get(github_token, url),
        callback,
    )

    if (
        not token
        or not token["lakehouse_token"]
        or not token["lakehouse_token"]["token"]
    ):
        raise Exception("Error getting Lakehouse Token.")
    return token["lakehouse_token"]["token"]


def lh_user_token(github_token: str, callback=None) -> str:
    url = f"{server_api("secrets")}lakehouse/user_token"
    token = make_gbserver_call(
        lambda: gbserver_get(github_token, url),
        callback,
    )

    if (
        not token
        or not token["lakehouse_token"]
        or not token["lakehouse_token"]["token"]
    ):
        raise Exception("Error getting Lakehouse Token.")
    return token["lakehouse_token"]["token"]


def lakehouse_token_for_space(
    github_token: str, space: str = None, callback=None
) -> str:
    global_space = resolve_space(github_token, space, callback=callback)
    namespace = global_space.get("lakehouse_namespace")
    public = global_space.get("name") == "public"

    if public:
        return lh_artifact_token(github_token, callback)
    else:
        return lh_user_token(github_token, callback)


def gbserver_login(api_user: str, api_key: str) -> str:
    """Store gbserver API credentials under [user.gbserver] in credentials file."""
    credentials = GBCredentials()
    credentials.set("api_key", api_key, section=credentials.apikey_section)
    credentials.set("login", api_user, section=credentials.apikey_section)
    credentials.set_provider("apikey")
    credentials.save()
    return api_user


def sso_login(
    open_browser=None,
    remote: bool = False,
    read_code=None,
    redirect_port: Optional[int] = None,
) -> str:
    """Log in via SSO through gbserver and store credentials. With *remote*,
    *open_browser* only shows the URL and *read_code* returns the paste."""
    from gbcli.utils.sso_auth import SSOLoginClient

    client = SSOLoginClient()
    if remote:
        result = client.login_remote(show_url=open_browser, read_code=read_code)
    else:
        result = client.login_loopback(open_browser=open_browser, port=redirect_port)

    credentials = GBCredentials()
    # Only the id_token is sent; the access token isn't stored.
    credentials.set("id_token", result.id_token, section=credentials.sso_section)
    if result.refresh_token:
        credentials.set(
            "refresh_token", result.refresh_token, section=credentials.sso_section
        )
    else:
        # Drop a previous login's refresh token.
        credentials.unset("refresh_token", credentials.sso_section)
    # The server's username; older servers don't send it, so guess.
    login_name = (
        result.username
        or result.user_info.preferred_username
        or result.user_info.email
        or result.user_info.sub
    )
    credentials.set("login", login_name, section=credentials.sso_section)
    credentials.set("email", result.user_info.email, section=credentials.sso_section)
    credentials.set("name", result.user_info.name, section=credentials.sso_section)
    credentials.set_provider(SSO_PROVIDER)
    credentials.save()

    return login_name


def rits_user_api_key():
    return os.environ.get("RITS_API_KEY", None)


def verify_rits_api_key(rits_api_key, callback=None):
    try:
        response = requests.get(
            RITS_LIST_URL,
            headers={"RITS_API_KEY": rits_api_key},
            timeout=10,
        )
        if response.status_code == 200:
            return True
        else:
            return False
    except ConnectionError:
        if callback is not None:
            callback(
                callback_event="error",
                callback_args={
                    "reason": f"RITS connection error. {VPN_TUNNELALL_CONNECTION_ERROR_MESSAGE}"
                },
            )
        return None
