# SPDX-License-Identifier: Apache-2.0

"""Unit tests for installing the Slurm login key as SkyPilot's sky-key."""

import base64
import hashlib
import logging
import stat
from pathlib import Path

import pytest
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ed25519, rsa

from gbserver.environment.skypilot import _LoginNodeRotator
from gbserver.environment.skypilot_sky_key import (
    REUSE_LOGIN_KEY_ENV_VAR,
    install_sky_key,
)

USER_HASH = "abc12345"


def _ed25519_key() -> tuple[str, str]:
    key = ed25519.Ed25519PrivateKey.generate()
    private = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.OpenSSH,
        serialization.NoEncryption(),
    ).decode()
    public = (
        key.public_key()
        .public_bytes(
            serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
        )
        .decode()
    )
    return private, public


def _rsa_pem_key() -> tuple[str, str]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ).decode()
    public = (
        key.public_key()
        .public_bytes(
            serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
        )
        .decode()
    )
    return private, public


def _key_dir(home: Path) -> Path:
    return home / ".sky" / "clients" / USER_HASH / "ssh"


def _write_login_key(tmp_path: Path, private: str, name: str = "login.key") -> Path:
    path = tmp_path / name
    path.write_text(private)
    path.chmod(0o600)
    return path


@pytest.fixture(name="home")
def fixture_home(tmp_path, monkeypatch) -> Path:
    monkeypatch.delenv(REUSE_LOGIN_KEY_ENV_VAR, raising=False)
    monkeypatch.setattr("sky.utils.common_utils.get_user_hash", lambda: USER_HASH)
    h = tmp_path / "home"
    h.mkdir()
    return h


@pytest.mark.parametrize("make_key", [_ed25519_key, _rsa_pem_key])
def test_installs_login_key_as_sky_key(home, tmp_path, make_key):
    private, public = make_key()
    login = _write_login_key(tmp_path, private)

    assert install_sky_key(str(login), home=home) is True

    key_dir = _key_dir(home)
    assert (key_dir / "sky-key").read_text() == private.rstrip("\n") + "\n"
    # Type and data only: SkyPilot greps authorized_keys for the whole file.
    assert (key_dir / "sky-key.pub").read_text() == public + "\n"
    assert len(public.split()) == 2
    assert stat.S_IMODE((key_dir / "sky-key").stat().st_mode) == 0o600
    assert stat.S_IMODE(key_dir.stat().st_mode) == 0o700


def test_noop_when_opted_out(home, tmp_path, monkeypatch):
    monkeypatch.setenv(REUSE_LOGIN_KEY_ENV_VAR, "false")
    login = _write_login_key(tmp_path, _ed25519_key()[0])

    assert install_sky_key(str(login), home=home) is False
    assert not (home / ".sky").exists()


def test_write_failure_does_not_raise(home, tmp_path):
    login = _write_login_key(tmp_path, _ed25519_key()[0])
    (home / ".sky").write_text("not a directory")

    assert install_sky_key(str(login), home=home) is False


@pytest.mark.parametrize("identity_file", [None, ""])
def test_noop_without_identity_file(home, identity_file):
    assert install_sky_key(identity_file, home=home) is False
    assert not (home / ".sky").exists()


def test_missing_login_key_does_not_raise(home, tmp_path):
    assert install_sky_key(str(tmp_path / "absent.key"), home=home) is False
    assert not _key_dir(home).exists()


def test_unreadable_key_material_does_not_raise(home, tmp_path):
    login = _write_login_key(tmp_path, "not a key\n")

    assert install_sky_key(str(login), home=home) is False
    assert not _key_dir(home).exists()


def test_encrypted_key_is_skipped(home, tmp_path):
    key = ed25519.Ed25519PrivateKey.generate()
    private = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.OpenSSH,
        serialization.BestAvailableEncryption(b"secret"),
    ).decode()
    login = _write_login_key(tmp_path, private)

    assert install_sky_key(str(login), home=home) is False
    assert not (_key_dir(home) / "sky-key").exists()


def test_unsupported_key_type_is_skipped(home, tmp_path, monkeypatch):
    """e.g. FIDO ``sk-ssh-ed25519`` keys: cryptography raises UnsupportedAlgorithm."""

    def unsupported(*_args, **_kwargs):
        raise UnsupportedAlgorithm("sk-ssh-ed25519 private keys cannot be loaded")

    monkeypatch.setattr(serialization, "load_ssh_private_key", unsupported)
    monkeypatch.setattr(serialization, "load_pem_private_key", unsupported)
    login = _write_login_key(tmp_path, _ed25519_key()[0])

    assert install_sky_key(str(login), home=home) is False
    assert not _key_dir(home).exists()


def test_binary_identity_file_is_skipped(home, tmp_path):
    login = tmp_path / "login.key"
    login.write_bytes(b"\xff\xfe\x00binary")

    assert install_sky_key(str(login), home=home) is False
    assert not _key_dir(home).exists()


def test_user_hash_failure_does_not_raise(home, tmp_path, monkeypatch):
    def boom():
        raise RuntimeError("no user hash")

    monkeypatch.setattr("sky.utils.common_utils.get_user_hash", boom)
    login = _write_login_key(tmp_path, _ed25519_key()[0])

    assert install_sky_key(str(login), home=home) is False
    assert not (home / ".sky").exists()


def test_same_key_is_idempotent(home, tmp_path):
    private, _ = _ed25519_key()
    login = _write_login_key(tmp_path, private)
    assert install_sky_key(str(login), home=home) is True
    sky_key = _key_dir(home) / "sky-key"
    mtime = sky_key.stat().st_mtime_ns

    assert install_sky_key(str(login), home=home) is True
    assert sky_key.stat().st_mtime_ns == mtime


def test_existing_different_key_is_kept(home, tmp_path, caplog):
    """A key SkyPilot already uses (e.g. for a Kubernetes step) must survive,
    with a warning naming both keys, since the launch will append it."""
    key_dir = _key_dir(home)
    key_dir.mkdir(parents=True)
    old_private, old_public = _rsa_pem_key()
    (key_dir / "sky-key").write_text(old_private)
    (key_dir / "sky-key.pub").write_text(old_public + " skypilot\n")
    login_private, login_public = _ed25519_key()
    login = _write_login_key(tmp_path, login_private)

    with caplog.at_level(logging.WARNING):
        assert install_sky_key(str(login), home=home) is False
    assert (key_dir / "sky-key").read_text() == old_private
    assert (key_dir / "sky-key.pub").read_text() == old_public + " skypilot\n"

    [warning] = [r for r in caplog.records if r.levelno == logging.WARNING]
    message = warning.getMessage()
    assert str(login) in message
    assert REUSE_LOGIN_KEY_ENV_VAR in message
    for public in (old_public, login_public):
        assert _ssh_keygen_fingerprint(public) in message


def _ssh_keygen_fingerprint(public: str) -> str:
    """The SHA256 fingerprint ``ssh-keygen -l`` prints for ``public``."""
    digest = hashlib.sha256(base64.b64decode(public.split()[1])).digest()
    return "SHA256:" + base64.b64encode(digest).decode().rstrip("=")


def test_existing_equal_key_counts_as_installed(home, tmp_path):
    private, public = _ed25519_key()
    key_dir = _key_dir(home)
    key_dir.mkdir(parents=True)
    (key_dir / "sky-key").write_text(private)
    (key_dir / "sky-key.pub").write_text(public + "\n")
    login = _write_login_key(tmp_path, private)

    assert install_sky_key(str(login), home=home) is True


def test_tilde_identity_file_is_expanded(home, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    private, _ = _ed25519_key()
    _write_login_key(tmp_path, private, name="id_test")

    assert install_sky_key("~/id_test", home=home) is True


def _rotator(selected, target_alias, secrets=None):
    return _LoginNodeRotator(
        "slurm",
        "env",
        secrets or {},
        selected,
        [],
        target_alias=target_alias,
    )


def test_rotator_target_identity_file():
    selected = {
        "a": {"Host": "a", "HostName": "h1", "IdentityFile": "/keys/a.key"},
        "b": {"Host": "b", "HostName": "h2", "IdentityFile": "/keys/b.key"},
    }
    assert _rotator(selected, "b").target_identity_file == "/keys/b.key"


def test_rotator_target_identity_file_resolves_secret():
    selected = {"a": {"Host": "a", "HostName": "h", "IdentityFile": "KEY_PATH"}}
    rotator = _rotator(selected, "a", {"KEY_PATH": "/keys/a.key"})
    assert rotator.target_identity_file == "/keys/a.key"


@pytest.mark.parametrize(
    "selected, target",
    [
        ({"a": {"Host": "a", "HostName": "h", "IdentityFile": "/k"}}, None),
        ({"a": {"Host": "a", "HostName": "h", "IdentityFile": "/k"}}, "other"),
        ({"a": {"Host": "a", "HostName": "h"}}, "a"),
    ],
)
def test_rotator_target_identity_file_none(selected, target):
    assert _rotator(selected, target).target_identity_file is None
