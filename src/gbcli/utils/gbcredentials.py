# SPDX-License-Identifier: Apache-2.0

import copy
import logging
import os
import sys
import tempfile
from contextlib import contextmanager, suppress

import toml
from toml import TomlDecodeError

from gbcli.utils.cli_config import get_local_gb_config
from gbcli.utils.context import cli_config, github_domain
from gbcli.utils.gbconstants import (
    SSO_REFRESH_TIMEOUT_S,
    USER_NOT_LOGGED_IN_ERROR_MESSAGE,
)
from gbcommon.types.constants import get_gh_credentials_section

logger = logging.getLogger(__name__)

# SSO login's default_provider value and credentials section.
SSO_PROVIDER = "sso"
SSO_SECTION = "user.sso"

# Every default_provider value this gbcli writes.
_KNOWN_PROVIDERS = ("github", SSO_PROVIDER, "apikey")


# Outlasts an SSO refresh, which holds the credentials lock during its HTTP call.
_LOCK_TIMEOUT_S = sum(SSO_REFRESH_TIMEOUT_S) + 5


class ConfigLockException(Exception):
    """Custom exception for locking errors."""

    pass


class GBTomlConfig:
    """
    The utility class that supports read/write of a config file in TOML format.
    It can be a base class for any config file in this format.

    Writes are safe against concurrent gb processes. ``save()`` re-reads the file
    under a lock and replays only this instance's ``set``/``unset`` calls, so
    another process's changes to other keys survive. The file is replaced
    atomically, so a reader (readers never lock) sees the old or the new content,
    never an empty or partial file.
    """

    def __init__(self, config_path):
        self._config = {}
        self._config_path = config_path
        self._config_dir = os.path.dirname(config_path)
        # (op, section, key, value) from set/unset, replayed by save().
        self._pending = []
        self.load()

    def load(self):
        if os.path.isfile(self._config_path):
            self._config = toml.load(self._config_path)
        else:
            self._config = {}

    @contextmanager
    def _locked(self):
        import portalocker  # pulls in redis; only needed on write

        os.makedirs(self._config_dir, exist_ok=True)
        # Sidecar lock: the file itself is replaced on every write, so a lock on
        # its inode would not exclude the next writer.
        lock = portalocker.Lock(f"{self._config_path}.lock", "a")
        try:
            try:
                lock.acquire(timeout=0, fail_when_locked=True)
            except portalocker.AlreadyLocked:
                # The holder may be an SSO refresh: say why this may take a while.
                print(
                    f"Waiting for another gb process to update {self._config_path}...",
                    file=sys.stderr,
                )
                lock.acquire(timeout=_LOCK_TIMEOUT_S, fail_when_locked=False)
        except portalocker.LockException as e:
            raise ConfigLockException(
                f"Error: {self._config_path} is being modified by another process: {str(e)}"
            )
        try:
            yield
        finally:
            lock.release()

    def _write_atomic(self):
        if self._config_path.endswith("credentials"):
            mode = 0o600  # -rw------- for credentials only
        elif os.path.isfile(self._config_path):
            mode = os.stat(self._config_path).st_mode & 0o777
        else:
            mode = 0o644
        fd, tmp_path = tempfile.mkstemp(
            dir=self._config_dir, prefix=f".{os.path.basename(self._config_path)}."
        )
        try:
            with os.fdopen(fd, "w") as tmp:
                os.fchmod(tmp.fileno(), mode)
                toml.dump(self._config, tmp)
                tmp.flush()
                os.fsync(tmp.fileno())
            os.replace(tmp_path, self._config_path)
        except BaseException:
            with suppress(FileNotFoundError):
                os.unlink(tmp_path)
            raise

    def save(self):
        """Write this instance's ``set``/``unset`` calls onto the file's current content."""
        with self._locked():
            pending, self._pending = self._pending, []
            self.load()
            for op, section, key, value in pending:
                self._apply(op, section, key, value)
            self._write_atomic()

    def update(self, fn):
        """Run ``fn(self)`` on freshly read content under the lock, then write it.

        For read-modify-write changes that must not interleave with another
        process; ``save()`` alone is last-writer-wins per key. Nothing is
        written if ``fn`` raises or changes nothing.
        """
        with self._locked():
            self._pending = []
            self.load()
            before = copy.deepcopy(self._config)
            result = fn(self)
            self._pending = []
            if self._config != before:
                self._write_atomic()
        return result

    def _apply(self, op, section, key, value):
        s = self._config
        parts = section.split(".")
        if op == "unset":
            for x in parts:
                s = s.get(x)
                if not isinstance(s, dict):
                    return
            s.pop(key, None)
            return
        for x in parts:
            if not isinstance(s.get(x), dict):
                s[x] = {}
            s = s[x]
        s[key] = value

    @property
    def data(self) -> dict:
        """The parsed document; mutate it only inside ``update()``."""
        return self._config

    def get(self, key, section="default"):
        # TODO: replace with more advanced toml parser to handle nested section names
        s = self._config
        try:
            for x in section.split("."):
                s = s[x]
            return s[key]
        except KeyError:
            return None

    def get_section(self, section):
        """
        return a dictionary for all values defined in a section
        """
        # TODO: replace with more advanced toml parser to handle nested section names
        s = self._config
        try:
            for x in section.split("."):
                s = s[x]
            return s
        except KeyError:
            return None

    def set(self, key, value, section="default"):
        # TODO: replace with more advanced toml parser to handle nested section names
        self._apply("set", section, key, value)
        self._pending.append(("set", section, key, value))

    def unset(self, key, section="default"):
        """Remove ``key`` from ``section`` (no-op if absent)."""
        self._apply("unset", section, key, None)
        self._pending.append(("unset", section, key, None))


class GBCredentials(GBTomlConfig):
    """
    The utility class that supports read/write of the per-user GB_CONFIG credential config file (default i.e. ~/.gbcli/credentials).
    """

    def __init__(self, sections=None):
        from gbcli.utils.context import credential_sections

        credential_path = os.path.abspath(
            os.path.join(get_local_gb_config(), "credentials")
        )
        try:
            super().__init__(credential_path)
        except TomlDecodeError as e:
            sys.exit(
                f"❌ Error: {credential_path} can't be parsed: {str(e)}\nPlease run 'gb cleanup --credentials' and try again."
            )
        # The active context's sections (GitHub tokens stay keyed by domain).
        s = sections or credential_sections()
        self.provider_section = s.provider_section
        self.provider_key = s.provider_key
        self.sso_section = s.sso
        self.apikey_section = s.apikey

    @property
    def provider(self):
        return self.get(self.provider_key, section=self.provider_section)

    def set_provider(self, provider):
        self.set(self.provider_key, provider, section=self.provider_section)

    def check_permissions(self):
        if sys.platform.startswith("linux"):
            st = os.stat(self._config_path)
            oct_perm = oct(st.st_mode)[-3:]

            if int(oct_perm) > 600:
                logger.warning(
                    f"Warning: the permissions of the LLM.build credentials file are too open. Run 'chmod 600 {self._config_path}', or redo 'gb login auth'."
                )

    def check_gbserver_values(self):
        credentials = [
            self.get("api_key", section=self.apikey_section),
            self.get("login", section=self.apikey_section),
        ]
        return all(val is not None for val in credentials)

    def check_sso_values(self):
        """Return True if SSO credentials are present.

        Local only: gbserver checks the id_token's expiry.
        """
        credentials = [
            self.get("id_token", section=self.sso_section),
            self.get("login", section=self.sso_section),
            self.get("email", section=self.sso_section),
        ]
        return all(val is not None for val in credentials)

    def check_values(self):
        """Return True if GitHub credentials are present.

        Local only: the token is not validated against GitHub here, since that cost
        a round-trip on every command. gbserver authenticates it on each request and
        an invalid or revoked token surfaces as ``GBServerAuthError``.
        """
        gh_section = get_gh_credentials_section(github_domain())
        credentials = [
            self.get("token", section=gh_section),
            self.get("login", section=gh_section),
            self.get("email", section=gh_section),
        ]
        return all(val is not None for val in credentials)


def get_user_token() -> str:
    """Get the user token for API authentication.

    Uses the active context's credentials. A standalone server takes the stored
    API key, else ``GBSERVER_API_KEY``; otherwise the context's provider picks the
    token (SSO, API key or GitHub).
    """
    creds = GBCredentials()
    if cli_config().api_key_only:
        api_key = creds.get("api_key", section=creds.apikey_section)
        if api_key:
            return api_key
        return os.environ.get("GBSERVER_API_KEY", "")

    default_provider = creds.provider

    if default_provider is not None and default_provider not in _KNOWN_PROVIDERS:
        # E.g. from an older gbcli. Don't fall back to another provider's token.
        sys.exit(
            f"❌ Error: unknown login provider '{default_provider}' in "
            f"{os.path.join(get_local_gb_config(), 'credentials')}. Log in again "
            "with 'gb auth login --sso' (or 'gb auth login' for GitHub)."
        )

    if default_provider == SSO_PROVIDER:
        if creds.check_sso_values():
            creds.check_permissions()
            token = creds.get("id_token", section=creds.sso_section) or ""
            from gbcli.utils.sso_refresh import auto_refresh

            return auto_refresh(creds, token)

    if default_provider == "apikey":
        if creds.check_gbserver_values():
            creds.check_permissions()
            token = creds.get("api_key", section=creds.apikey_section)
            return token or ""

    # Default: GitHub
    if not creds.check_values():
        sys.exit(f"❌ {USER_NOT_LOGGED_IN_ERROR_MESSAGE}")

    creds.check_permissions()

    token = creds.get("token", section=get_gh_credentials_section(github_domain()))
    return token or ""


class GBConfig(GBTomlConfig):
    """
    The utility class that supports read/write of the per-user GB_CONFIG config file (i.e. defaults to ~/.gbcli/config).

    seperate from credentials, this stores user-specifc data such as user spaces
    """

    def __init__(self):
        credential_path = os.path.abspath(os.path.join(get_local_gb_config(), "config"))
        try:
            super().__init__(credential_path)
        except TomlDecodeError as e:
            sys.exit(
                f"❌ Error: {credential_path} can't be parsed: {str(e)}\nPlease run 'gb cleanup --config' and try again."
            )
