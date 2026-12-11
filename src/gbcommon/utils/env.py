# SPDX-License-Identifier: Apache-2.0

"""Parsing environment-variable values."""

import logging
import os

logger = logging.getLogger(__name__)

# The single source of truth for what counts as "false"/"true" when parsing a
# boolean from an environment-variable string. Anything set but not falsy is
# treated as true; the truthy set is used only to warn on unrecognized input.
_FALSY_TOKENS = frozenset({"false", "null", "undefined", "no", "off", "0", ""})
_TRUTHY_TOKENS = frozenset({"true", "yes", "on", "1"})


def parse_boolean(
    value: object | None, default: bool = False, *, strict: bool = False
) -> bool:
    """Parse an env-var-style string (or already-typed value) into a boolean.

    ``None`` (unset) → ``default``. Otherwise falsy tokens (``_FALSY_TOKENS``) →
    ``False``. For any other set value the two modes differ:

    - lenient (default): anything not falsy → ``True``; an unrecognized value (a
      likely typo, e.g. ``on-prod``) still → ``True`` but logs a warning.
    - ``strict=True``: only a recognized truthy token → ``True``; an unrecognized
      value → ``False`` with no warning. Use when a typo must fail *closed* — a
      flag whose safe default and safe failure mode are both ``False`` (e.g. an
      opt-in like making a HuggingFace repo ``public``).

    Accepts non-string input because YAML/JSON yields real ``bool``/``int``;
    ``str()`` maps those onto the same token sets, so a value and its quoted form
    resolve identically. Never raises — the single place the string→bool rule
    lives, shared by ``getenv_boolean`` and any caller holding the value.
    """
    if value is None:
        return default
    normalized = str(value).strip().lower()
    if normalized in _FALSY_TOKENS:
        return False
    if normalized not in _TRUTHY_TOKENS:
        if strict:
            return False
        logger.warning(
            "Unrecognized boolean value %r — treating as true; use one of %s / %s",
            value,
            sorted(_TRUTHY_TOKENS),
            sorted(_FALSY_TOKENS),
        )
    return True


def getenv_boolean(envname: str, default: bool = False) -> bool:
    """Evaluate the environment variable and return as a boolean value."""
    return parse_boolean(os.getenv(envname), default)
