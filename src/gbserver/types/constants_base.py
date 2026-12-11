#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Environment variable prefix and some basic stuff"""

import os

from gbcommon.utils.env import getenv_boolean  # noqa: F401

ENV_VAR_PREFIX = "GBSERVER"


# SSO (OIDC) authentication. Read these only through oidc_setting().
_OIDC_PREFIX = ENV_VAR_PREFIX + "_OIDC_"
# The provider's other endpoints come from its discovery document.
ENV_VAR_OIDC_ISSUER = _OIDC_PREFIX + "ISSUER"
ENV_VAR_OIDC_CLIENT_ID = _OIDC_PREFIX + "CLIENT_ID"
ENV_VAR_OIDC_CLIENT_SECRET = _OIDC_PREFIX + "CLIENT_SECRET"
ENV_VAR_OIDC_CALLBACK_URL = _OIDC_PREFIX + "CALLBACK_URL"
ENV_VAR_OIDC_REMOTE_CALLBACK_URL = _OIDC_PREFIX + "REMOTE_CALLBACK_URL"
# The id_token claim used as the gbserver username.
ENV_VAR_OIDC_USERNAME_ATTRIBUTE = _OIDC_PREFIX + "USERNAME_ATTRIBUTE"

_OIDC_DEFAULTS = {
    ENV_VAR_OIDC_USERNAME_ATTRIBUTE: "email",
}


def oidc_setting(env_var: str) -> str:
    """An ``ENV_VAR_OIDC_*`` setting, else its default; blank counts as unset."""
    value = (os.environ.get(env_var) or "").strip()
    return value or _OIDC_DEFAULTS.get(env_var, "")
