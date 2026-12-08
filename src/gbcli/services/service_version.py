# SPDX-License-Identifier: Apache-2.0

from gbcli.utils.context import is_standalone_context
from gbcli.utils.gbconstants import USER_NOT_LOGGED_IN_ERROR_MESSAGE, gbserver_instance
from gbcli.utils.gbserver import get_server_version, make_gbserver_call


def get_gbserver_version(github_token: str, quiet: bool, callback=None) -> str:
    # In standalone mode an empty token is legitimate (the local gbserver allows
    # localhost access when no GBSERVER_API_KEY is configured), so only require a
    # non-empty token outside standalone mode.
    if not github_token and not is_standalone_context():
        raise Exception(USER_NOT_LOGGED_IN_ERROR_MESSAGE)

    if callback and not quiet:
        callback(callback_event="fetching_server_version", callback_args={})

    version_commit = make_gbserver_call(
        lambda: get_server_version(github_token, gbserver_instance())["git_commit"],
        callback,
    )

    return version_commit
