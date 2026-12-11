#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Tests for SSO login refresh: ``gb auth refresh`` and the automatic refresh
in ``get_user_token()``."""

import base64
import json
import time
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
import toml
from click.testing import CliRunner

import gbcli.utils.sso_refresh as sso_refresh
from gbcli.utils.sso_auth import (
    RefreshResult,
    SSORefreshError,
    SSORefreshRejected,
    SSOUserInfo,
)
from gbcommon.types.deploymentconfig import DeploymentConfig


def _jwt(exp=None, **claims):
    """An unsigned JWT-shaped token; the CLI never checks the signature."""

    def seg(obj):
        raw = json.dumps(obj).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    if exp is not None:
        claims["exp"] = exp
    return f"{seg({'alg': 'RS256'})}.{seg(claims)}.sig"


def _expiring_in(seconds):
    return _jwt(exp=int(time.time()) + seconds, sub="user-1")


# Relative to now, so rebuilt per test (_tokens): collection can run long before.
FRESH = NEAR = EXPIRED = NEW = ""


@pytest.fixture(autouse=True)
def _tokens():
    global FRESH, NEAR, EXPIRED, NEW
    FRESH = _expiring_in(2 * 3600)
    NEAR = _expiring_in(5 * 60)  # inside the 15-minute default
    EXPIRED = _expiring_in(-60)
    NEW = _expiring_in(2 * 3600 + 60)


def _result(id_token=None, refresh_token=""):
    return RefreshResult(
        id_token=id_token or NEW,
        refresh_token=refresh_token,
        user_info=SSOUserInfo(email="user@example.com", name="User"),
        username="user@example.com",
    )


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv(sso_refresh.ENV_AUTO_REFRESH, raising=False)
    monkeypatch.delenv(sso_refresh.ENV_REFRESH_MARGIN_MINUTES, raising=False)
    sso_refresh._last_failure.clear()
    monkeypatch.setattr(sso_refresh, "_warned_bad_margin", False)


@pytest.fixture
def gbhome(tmp_path):
    with (
        patch(
            "gbcli.utils.gbcredentials.get_local_gb_config", return_value=str(tmp_path)
        ),
        patch.object(
            DeploymentConfig,
            "api_key_only",
            new_callable=PropertyMock,
            return_value=False,
        ),
    ):
        yield tmp_path


def _write_creds(home, id_token, refresh_token="rt_old", provider="sso"):
    sso = {"id_token": id_token, "login": "user@example.com", "email": "e", "name": "n"}
    if refresh_token is not None:
        sso["refresh_token"] = refresh_token
    path = home / "credentials"
    path.write_text(toml.dumps({"user": {"default_provider": provider, "sso": sso}}))
    path.chmod(0o600)  # else check_permissions() warns on stderr


def _sso(home):
    return toml.load(home / "credentials")["user"]["sso"]


@pytest.fixture
def server():
    """SSOLoginClient().refresh, as gbserver answers it."""
    with patch("gbcli.utils.sso_auth.SSOLoginClient") as client:
        yield client.return_value.refresh


def _get_user_token():
    from gbcli.utils.gbcredentials import get_user_token

    return get_user_token()


# ---------------------------------------------------------------------------
# Expiry and settings
# ---------------------------------------------------------------------------


def test_cli_outwaits_gbserver_on_refresh():
    """gbserver must give up first, or a rotated refresh token it got is lost."""
    from gbcli.utils.gbconstants import SSO_REFRESH_TIMEOUT_S
    from gbserver.api.auth_routes import _REFRESH_TIMEOUT_S

    assert SSO_REFRESH_TIMEOUT_S[1] > _REFRESH_TIMEOUT_S


class TestExpiry:
    def test_reads_exp(self):
        assert sso_refresh.id_token_expiry(_jwt(exp=1234)) == 1234.0

    @pytest.mark.parametrize(
        "token",
        [
            "",
            None,
            "opaque",
            "a.b",
            "a.!!!.c",
            _jwt(),
            _jwt(exp="soon"),
            _jwt(exp=True),
        ],
    )
    def test_unreadable_exp(self, token):
        assert sso_refresh.id_token_expiry(token) is None

    def test_unreadable_exp_counts_as_expiring(self):
        assert sso_refresh.needs_refresh("opaque", 0)

    def test_margin_boundary(self):
        assert not sso_refresh.needs_refresh(FRESH, 15 * 60)
        assert sso_refresh.needs_refresh(NEAR, 15 * 60)
        assert not sso_refresh.needs_refresh(NEAR, 0)
        assert sso_refresh.needs_refresh(EXPIRED, 0)


class TestFormatExpiry:
    def test_uses_the_locale_format(self, monkeypatch):
        """``%c`` under the user's LC_TIME, not a fixed notation."""
        import locale

        exp = time.mktime((2026, 12, 10, 13, 28, 0, 0, 0, -1))
        monkeypatch.setenv("LC_ALL", "C")
        assert sso_refresh.format_expiry(exp) == time.strftime(
            "%c", time.localtime(exp)
        )
        assert locale.setlocale(locale.LC_TIME) == "C"  # restored

    def test_unknown_locale_falls_back(self, monkeypatch):
        monkeypatch.setenv("LC_ALL", "xx_NOPE.UTF-8")
        assert "2026" in sso_refresh.format_expiry(
            time.mktime((2026, 12, 10, 13, 28, 0, 0, 0, -1))
        )


class TestSettings:
    def test_margin_default(self):
        assert sso_refresh.refresh_margin_seconds() == 15 * 60

    @pytest.mark.parametrize("value, seconds", [("30", 1800), ("0", 0), (" 5 ", 300)])
    def test_margin_from_env(self, monkeypatch, value, seconds):
        monkeypatch.setenv(sso_refresh.ENV_REFRESH_MARGIN_MINUTES, value)
        assert sso_refresh.refresh_margin_seconds() == seconds

    @pytest.mark.parametrize("value", ["-1", "1.5", "soon"])
    def test_bad_margin_warns_once_and_uses_default(self, monkeypatch, capsys, value):
        monkeypatch.setenv(sso_refresh.ENV_REFRESH_MARGIN_MINUTES, value)
        assert sso_refresh.refresh_margin_seconds() == 15 * 60
        assert sso_refresh.refresh_margin_seconds() == 15 * 60
        err = capsys.readouterr().err
        assert err.count(sso_refresh.ENV_REFRESH_MARGIN_MINUTES) == 1

    def test_auto_refresh_on_by_default(self):
        assert sso_refresh.auto_refresh_enabled()

    @pytest.mark.parametrize("value", ["0", "false", "No", "OFF", ""])
    def test_auto_refresh_off(self, monkeypatch, value):
        monkeypatch.setenv(sso_refresh.ENV_AUTO_REFRESH, value)
        assert not sso_refresh.auto_refresh_enabled()

    @pytest.mark.parametrize("value", ["1", "true", "on", "yes"])
    def test_auto_refresh_on(self, monkeypatch, value):
        monkeypatch.setenv(sso_refresh.ENV_AUTO_REFRESH, value)
        assert sso_refresh.auto_refresh_enabled()


# ---------------------------------------------------------------------------
# Automatic refresh in get_user_token()
# ---------------------------------------------------------------------------


class TestAutoRefresh:
    def test_fresh_token_sent_without_refresh(self, gbhome, server):
        _write_creds(gbhome, FRESH)
        assert _get_user_token() == FRESH
        server.assert_not_called()

    def test_near_expiry_refreshes_and_keeps_unrotated_token(
        self, gbhome, server, capsys
    ):
        _write_creds(gbhome, NEAR)
        server.return_value = _result()

        assert _get_user_token() == NEW
        server.assert_called_once()
        assert server.call_args.args[0] == "rt_old"
        sso = _sso(gbhome)
        assert sso["id_token"] == NEW
        assert sso["refresh_token"] == "rt_old"
        assert sso["login"] == "user@example.com"
        out = capsys.readouterr()
        # Other warnings (e.g. a deprecated env var) may still appear.
        assert out.out == "" and "SSO login" not in out.err

    def test_missing_profile_claims_keep_stored_values(self, gbhome, server):
        """A refreshed id_token may omit profile claims."""
        _write_creds(gbhome, NEAR)
        server.return_value = RefreshResult(
            id_token=NEW, user_info=SSOUserInfo(), username="user@example.com"
        )
        assert _get_user_token() == NEW
        sso = _sso(gbhome)
        assert (sso["email"], sso["name"]) == ("e", "n")

    def test_implicit_refresh_logs_at_debug(self, gbhome, server, caplog):
        _write_creds(gbhome, NEAR)
        server.return_value = _result()
        with caplog.at_level("DEBUG", logger=sso_refresh.__name__):
            _get_user_token()
        (record,) = [r for r in caplog.records if r.name == sso_refresh.__name__]
        assert record.levelname == "DEBUG"
        assert "SSO login refreshed automatically" in record.getMessage()
        assert NEW not in record.getMessage() and "rt_old" not in caplog.text

    def test_no_expiry_formatting_unless_debug(self, gbhome, server, caplog):
        """format_expiry switches the process locale; skip it when not logged."""
        _write_creds(gbhome, NEAR)
        server.return_value = _result()
        with (
            caplog.at_level("INFO", logger=sso_refresh.__name__),
            patch.object(sso_refresh, "format_expiry") as fmt,
        ):
            assert _get_user_token() == NEW
        fmt.assert_not_called()

    def test_rotated_refresh_token_is_stored(self, gbhome, server):
        _write_creds(gbhome, EXPIRED)
        server.return_value = _result(refresh_token="rt_new")
        assert _get_user_token() == NEW
        assert _sso(gbhome)["refresh_token"] == "rt_new"

    def test_custom_margin(self, gbhome, server, monkeypatch):
        monkeypatch.setenv(sso_refresh.ENV_REFRESH_MARGIN_MINUTES, "0")
        _write_creds(gbhome, NEAR)
        assert _get_user_token() == NEAR
        server.assert_not_called()

    def test_disabled(self, gbhome, server, monkeypatch):
        monkeypatch.setenv(sso_refresh.ENV_AUTO_REFRESH, "off")
        _write_creds(gbhome, EXPIRED)
        assert _get_user_token() == EXPIRED
        server.assert_not_called()

    def test_no_refresh_token(self, gbhome, server):
        _write_creds(gbhome, EXPIRED, refresh_token=None)
        assert _get_user_token() == EXPIRED
        server.assert_not_called()

    def test_another_process_refreshed_first(self, gbhome, server):
        """The lock holder re-reads: a token refreshed meanwhile is used as is."""
        from gbcli.utils.gbcredentials import GBCredentials

        _write_creds(gbhome, NEAR)
        creds = GBCredentials()  # read before the other process wrote
        _write_creds(gbhome, NEW, refresh_token="rt_rotated")

        assert sso_refresh.auto_refresh(creds, NEAR) == NEW
        server.assert_not_called()
        assert _sso(gbhome)["refresh_token"] == "rt_rotated"

    def test_rejected_while_valid_warns_and_drops_refresh_token(
        self, gbhome, server, capsys
    ):
        _write_creds(gbhome, NEAR)
        server.side_effect = SSORefreshRejected("rejected")

        assert _get_user_token() == NEAR
        assert "refresh_token" not in _sso(gbhome)
        out = capsys.readouterr()
        assert out.out == ""
        assert "gb auth login --sso" in out.err and "before" in out.err

    def test_rejected_after_expiry_exits(self, gbhome, server):
        _write_creds(gbhome, EXPIRED)
        server.side_effect = SSORefreshRejected("rejected")

        with pytest.raises(SystemExit) as exc:
            _get_user_token()
        assert "gb auth login --sso" in str(exc.value)
        assert "refresh_token" not in _sso(gbhome)

    def test_transient_failure_keeps_everything(self, gbhome, server, capsys):
        _write_creds(gbhome, NEAR)
        server.side_effect = SSORefreshError("gbserver returned 502")

        assert _get_user_token() == NEAR
        assert _sso(gbhome)["refresh_token"] == "rt_old"
        # Still valid: nothing to report.
        assert "SSO login" not in capsys.readouterr().err

    def test_transient_failure_after_expiry_warns(self, gbhome, server, capsys):
        _write_creds(gbhome, EXPIRED)
        server.side_effect = SSORefreshError(
            "this gbserver doesn't support SSO refresh"
        )

        assert _get_user_token() == EXPIRED
        assert "couldn't be renewed" in capsys.readouterr().err

    def test_failure_not_retried_within_the_same_command(self, gbhome, server, capsys):
        _write_creds(gbhome, EXPIRED)
        server.side_effect = SSORefreshError("down")

        _get_user_token()
        _get_user_token()
        server.assert_called_once()
        assert capsys.readouterr().err.count("couldn't be renewed") == 1

    def test_busy_lock_is_transient(self, gbhome, server):
        from gbcli.utils.gbcredentials import ConfigLockException

        _write_creds(gbhome, NEAR)
        with patch(
            "gbcli.utils.gbcredentials.GBCredentials.update",
            side_effect=ConfigLockException("busy"),
        ):
            assert _get_user_token() == NEAR

    def test_github_login_untouched(self, gbhome, server):
        from gbcommon.types.constants import get_gh_credentials_section

        (gbhome / "credentials").write_text(
            f'[{get_gh_credentials_section()}]\ntoken = "ghp"\n'
            'login = "u"\nemail = "e"\n'
        )
        assert _get_user_token() == "ghp"
        server.assert_not_called()


# ---------------------------------------------------------------------------
# gb auth refresh
# ---------------------------------------------------------------------------


def _invoke(*args):
    from gbcli.commands.command_auth import refresh

    return CliRunner().invoke(refresh, list(args))


class TestAuthRefreshCommand:
    def test_always_refreshes(self, gbhome, server):
        _write_creds(gbhome, FRESH)
        server.return_value = _result(refresh_token="rt_new")

        result = _invoke()

        assert result.exit_code == 0, result.output
        server.assert_called_once()
        assert "Refreshed SSO login for user@example.com" in result.output
        assert "valid until" in result.output
        sso = _sso(gbhome)
        assert sso["id_token"] == NEW and sso["refresh_token"] == "rt_new"

    def test_non_sso_login(self, gbhome, server):
        _write_creds(gbhome, FRESH, provider="github")
        result = _invoke()
        assert result.exit_code == 1
        assert "only to SSO logins" in result.output
        server.assert_not_called()

    def test_api_key_only_server(self, gbhome, server):
        _write_creds(gbhome, FRESH)
        with patch.object(
            DeploymentConfig,
            "api_key_only",
            new_callable=PropertyMock,
            return_value=True,
        ):
            result = _invoke()
        assert result.exit_code == 1
        assert "apikey" in result.output

    def test_not_logged_in(self, gbhome, server):
        (gbhome / "credentials").write_text('[user]\ndefault_provider = "sso"\n')
        result = _invoke()
        assert result.exit_code == 1
        assert "No SSO credentials" in result.output

    def test_no_refresh_token(self, gbhome, server):
        _write_creds(gbhome, FRESH, refresh_token=None)
        result = _invoke()
        assert result.exit_code == 1
        assert "no refresh token" in result.output
        server.assert_not_called()

    def test_rejected_drops_refresh_token(self, gbhome, server):
        _write_creds(gbhome, FRESH)
        server.side_effect = SSORefreshRejected("The SSO provider rejected it.")
        result = _invoke()
        assert result.exit_code == 1
        assert "gb auth login --sso" in result.output
        assert "refresh_token" not in _sso(gbhome)

    def test_transient_failure(self, gbhome, server):
        _write_creds(gbhome, FRESH)
        server.side_effect = SSORefreshError("gbserver returned 502: down")
        result = _invoke()
        assert result.exit_code == 1
        assert "SSO refresh failed" in result.output
        assert _sso(gbhome)["id_token"] == FRESH


class TestAuthRefreshJson:
    def test_success(self, gbhome, server):
        from datetime import datetime

        _write_creds(gbhome, FRESH)
        server.return_value = _result()

        result = _invoke("--format", "json")

        assert result.exit_code == 0, result.output
        out = json.loads(result.output)
        assert out["success"] is True
        assert out["login"] == "user@example.com"
        # ISO 8601 with the UTC offset, for the new token's exp.
        expires_at = datetime.fromisoformat(out["expires_at"])
        assert expires_at.utcoffset() is not None
        assert expires_at.timestamp() == sso_refresh.id_token_expiry(NEW)

    @pytest.mark.parametrize(
        "setup, side_effect, reason",
        [
            ({"provider": "github"}, None, "not_sso"),
            ({"refresh_token": None}, None, "no_refresh_token"),
            ({}, SSORefreshRejected("rejected"), "rejected"),
            ({}, SSORefreshError("gbserver returned 502"), "failed"),
        ],
    )
    def test_failure(self, gbhome, server, setup, side_effect, reason):
        _write_creds(gbhome, FRESH, **setup)
        server.side_effect = side_effect

        result = _invoke("--format", "json")

        assert result.exit_code == 1
        # Only the JSON object on stdout.
        out = json.loads(result.stdout)
        assert out["success"] is False
        assert out["reason"] == reason
        assert out["error"]

    def test_not_logged_in(self, gbhome, server):
        (gbhome / "credentials").write_text('[user]\ndefault_provider = "sso"\n')
        out = json.loads(_invoke("--format", "json").stdout)
        assert (out["success"], out["reason"]) == (False, "not_logged_in")


# ---------------------------------------------------------------------------
# SSOLoginClient.refresh
# ---------------------------------------------------------------------------


def _http(status_code, body):
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = body
    resp.reason = ""
    return resp


class TestClientRefresh:
    BASE = "https://gbserver.example.com/api/v1/auth"

    def _refresh(self, resp=None, side_effect=None):
        from gbcli.utils.sso_auth import SSOLoginClient

        with patch(
            "gbcli.utils.sso_auth.requests.post",
            return_value=resp,
            side_effect=side_effect,
        ) as post:
            return SSOLoginClient(self.BASE).refresh("rt"), post

    def test_success(self):
        result, post = self._refresh(
            _http(200, {"id_token": NEW, "refresh_token": "", "username": "u"})
        )
        assert result.id_token == NEW and result.refresh_token == ""
        assert post.call_args.args[0] == f"{self.BASE}/oidc/refresh"
        assert post.call_args.kwargs["json"] == {"refresh_token": "rt"}

    def test_timeout_outlasts_the_server_budget(self):
        _, post = self._refresh(_http(200, {"id_token": NEW}))
        connect, read = post.call_args.kwargs["timeout"]
        assert read > 10  # gbserver's budget for the provider

    @pytest.mark.parametrize("code", ["invalid_grant", "refresh_unsupported"])
    def test_400_with_spent_code_is_rejected(self, code):
        with pytest.raises(SSORefreshRejected):
            self._refresh(_http(400, {"detail": "no", "code": code}))

    @pytest.mark.parametrize(
        "body", [{"detail": "Request Header Too Large"}, {"code": "other"}, None]
    )
    def test_400_without_spent_code_is_transient(self, body):
        """E.g. a proxy's 400: the refresh token must survive it."""
        resp = _http(400, body)
        if body is None:
            resp.json.side_effect = ValueError("HTML page")
        with pytest.raises(SSORefreshError) as exc:
            self._refresh(resp)
        assert not isinstance(exc.value, SSORefreshRejected)

    @pytest.mark.parametrize("status", [401, 404])
    def test_older_server(self, status):
        """An older server: no route (404), or auth required on it (401)."""
        with pytest.raises(SSORefreshError) as exc:
            self._refresh(_http(status, {"detail": "x"}))
        assert not isinstance(exc.value, SSORefreshRejected)
        assert "doesn't support SSO refresh" in str(exc.value)

    @pytest.mark.parametrize(
        "body", [ValueError("HTML page"), ["a list"], {"refresh_token": "no id_token"}]
    )
    def test_unreadable_200_is_transient(self, body):
        resp = _http(200, None)
        if isinstance(body, Exception):
            resp.json.side_effect = body
        else:
            resp.json.return_value = body
        with pytest.raises(SSORefreshError) as exc:
            self._refresh(resp)
        assert not isinstance(exc.value, SSORefreshRejected)

    def test_422_is_rejected(self):
        """gbserver's own validation (e.g. an over-long token) never passes."""
        with pytest.raises(SSORefreshRejected):
            self._refresh(_http(422, {"detail": [{"msg": "too long"}]}))

    @pytest.mark.parametrize("status", [404, 500, 502])
    def test_other_errors_are_transient(self, status):
        with pytest.raises(SSORefreshError) as exc:
            self._refresh(_http(status, {"detail": "x"}))
        assert not isinstance(exc.value, SSORefreshRejected)

    def test_unreachable_is_transient(self):
        import requests

        with pytest.raises(SSORefreshError):
            self._refresh(side_effect=requests.ConnectionError("down"))
