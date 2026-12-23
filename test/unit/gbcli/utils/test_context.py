#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Context selection, server URLs, config resolution and credentials layout."""

from unittest.mock import patch

import pytest
import toml

from gbcli.utils import context as ctxmod
from gbcli.utils.context import (
    ContextError,
    active_context,
    credential_sections,
    normalize_server_url,
    save_context,
    set_cli_context,
    set_current_context,
)
from gbcommon.types.deploymentconfig import (
    AuthInfo,
    DeploymentConfig,
    DeploymentInfo,
)

pytestmark = pytest.mark.standalone

SERVER_A = "https://a.example.com"
SERVER_B = "https://b.example.com"


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path):
    for name in ("GBSERVER_HOST", "GB_CONTEXT", "GB_ENVIRONMENT", "GB_WEB_UI_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GB_CONFIG", str(tmp_path))
    ctxmod.reset_cli_context()
    yield tmp_path
    ctxmod.reset_cli_context()


def _shared(name="a"):
    return DeploymentConfig(
        deployment=DeploymentInfo(name=name, mode="shared"),
        auth=AuthInfo(providers=["sso"], default_provider="sso"),
    )


def _select():
    ctxmod.reset_cache()
    return active_context()


class TestNormalizeServerUrl:
    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("https://a.example.com/", SERVER_A),
            ("https://a.example.com/api/v1", SERVER_A),
            ("http://localhost:8080/", "http://localhost:8080"),
            ("http://127.0.0.1:9", "http://127.0.0.1:9"),
        ],
    )
    def test_accepts(self, raw, expected):
        assert normalize_server_url(raw) == expected

    @pytest.mark.parametrize(
        "raw", ["a.example.com", "ftp://a", "http://a.example.com"]
    )
    def test_rejects(self, raw):
        with pytest.raises(ContextError):
            normalize_server_url(raw)


class TestSelection:
    def test_fresh_install_is_implicit_local(self, env):
        ctx = _select()
        assert (ctx.name, ctx.is_saved) == ("local", False)
        assert ctx.config.is_standalone  # no server running: standalone fallback
        assert not (env / "config").exists()  # nothing written

    def test_precedence(self, monkeypatch):
        save_context("a", SERVER_A)
        save_context("b", SERVER_B)
        set_current_context("a")
        assert _select().name == "a"  # current-context

        monkeypatch.setenv("GB_ENVIRONMENT", "STANDALONE")
        assert _select().name == "local"  # deprecated env over current-context

        monkeypatch.setenv("GBSERVER_HOST", SERVER_B)
        assert _select().name == "b"  # host matching a saved context

        monkeypatch.setenv("GB_CONTEXT", "a")
        assert _select().name == "a"  # GB_CONTEXT over host

        set_cli_context("b")
        assert _select().name == "b"  # --context wins

    def test_unknown_host_is_ephemeral(self, monkeypatch):
        monkeypatch.setenv("GBSERVER_HOST", "https://other.example.com")
        ctx = _select()
        assert (ctx.is_saved, ctx.server) == (False, "https://other.example.com")

    def test_host_env_accepts_plain_http(self, monkeypatch):
        """GBSERVER_HOST is taken as given (e.g. a server on a container network)."""
        monkeypatch.setenv("GBSERVER_HOST", "http://gbserver:8080")
        assert _select().server == "http://gbserver:8080"

    def test_unknown_name_fails(self):
        set_cli_context("nope")
        with pytest.raises(ContextError, match="Known: local"):
            _select()

    def test_conflicting_context_flags_fail(self):
        set_cli_context("a")
        with pytest.raises(ContextError, match="Conflicting"):
            set_cli_context("b")

    def test_gb_environment_picks_the_context_with_that_deployment(
        self, monkeypatch, capsys
    ):
        monkeypatch.setattr(ctxmod, "_warned_gb_environment", False)
        save_context("a", SERVER_A, _shared("production"))
        save_context("b", SERVER_B, _shared("staging"))
        set_current_context("b")
        monkeypatch.setenv("GB_ENVIRONMENT", "prod")  # aliases resolve both ways
        assert _select().name == "a"
        assert "deprecated; using context 'a'" in capsys.readouterr().err

    def test_gb_environment_matches_a_migrated_context_by_legacy_env(self, monkeypatch):
        save_context("p", SERVER_A, legacy_env="PROD")  # not fetched yet
        monkeypatch.setenv("GB_ENVIRONMENT", "PROD")
        assert _select().name == "p"
        save_context("p", SERVER_A, _shared("gb-main"))  # fetched: still matches
        assert _select().name == "p"

    def test_gb_environment_without_a_unique_match_fails(self, monkeypatch):
        monkeypatch.setenv("GB_ENVIRONMENT", "DEV")
        save_context("dev", SERVER_A)  # name alone doesn't match
        with pytest.raises(ContextError, match="no longer supported"):
            _select()
        save_context("a", SERVER_A.replace("a.", "a1."), _shared("dev"))
        save_context("b", SERVER_B, _shared("dev"))
        with pytest.raises(ContextError, match="no longer supported"):
            _select()  # ambiguous: no pick

    def test_gb_environment_standalone_is_tolerated(self, monkeypatch, capsys):
        monkeypatch.setattr(ctxmod, "_warned_gb_environment", False)
        monkeypatch.setenv("GB_ENVIRONMENT", "local")
        assert _select().name == "local"
        assert "standalone is the default" in capsys.readouterr().err

    def test_ephemeral_context_caches_spaces_per_host(self, monkeypatch):
        monkeypatch.setenv("GBSERVER_HOST", "https://Other.example.com")
        ctxmod.reset_cache()
        assert ctxmod.spaces_section() == "ephemeral.other-example-com.spaces"

    def test_legacy_shared_server_user_without_url_source_fails_closed(self, env):
        (env / "config").write_text("[gb.spaces]\nexpiration_timestamp = 1.0\n")
        with patch.object(ctxmod, "legacy_server_url", return_value=None):
            with pytest.raises(ContextError, match="gb auth login --server"):
                _select()


class TestLocalNameIsReserved:
    """`local` names only a server on this machine, so gbmcp's pin stays local."""

    def test_saving_local_for_a_remote_server_fails(self):
        with pytest.raises(ContextError, match="reserved"):
            save_context("local", SERVER_A)
        save_context("local", "http://127.0.0.1:9")  # loopback is fine

    def test_renaming_to_local_fails(self):
        save_context("prod", SERVER_A)
        with pytest.raises(ContextError, match="reserved"):
            ctxmod.rename_context("prod", "local")

    def test_login_as_local_fails(self):
        with patch.object(ctxmod, "fetch_deployment_config", return_value=_shared()):
            with pytest.raises(ContextError, match="reserved"):
                ctxmod.login_target(SERVER_A, "local")

    def test_a_saved_remote_local_is_never_selected(self, env):
        (env / "config").write_text(
            'config_version = 2\n[contexts.local]\nserver = "https://a.example.com"\n'
        )
        set_cli_context("local")
        with pytest.raises(ContextError, match="reserved"):
            _select()


class TestConfig:
    def test_saved_context_uses_its_cache(self):
        save_context("a", SERVER_A, _shared())
        set_current_context("a")
        with patch.object(ctxmod, "fetch_deployment_config") as fetch:
            assert _select().config.deployment.name == "a"
        fetch.assert_not_called()

    def test_refresh_persists(self, env):
        save_context("a", SERVER_A)
        set_current_context("a")
        with patch.object(ctxmod, "fetch_deployment_config", return_value=_shared("x")):
            assert _select().config.deployment.name == "x"
        cached = toml.load(env / "config")["contexts"]["a"]["deployment_config"]
        assert cached["source"] == "server" and cached["deployment"]["name"] == "x"

    def test_unreachable_saved_context_without_fallback_fails(self):
        save_context("a", SERVER_A)
        set_current_context("a")
        with pytest.raises(ContextError):
            _select().config

    def test_saved_context_config_is_read_once(self):
        save_context("a", SERVER_A, _shared())
        set_current_context("a")
        ctx = _select()
        with patch.object(ctxmod, "saved_contexts", wraps=ctxmod.saved_contexts) as spy:
            for _ in range(5):
                assert ctx.raw_config.deployment.name == "a"
        assert spy.call_count == 1

    def test_local_fallback_lasts_until_the_next_command(self):
        """One command keeps one config; the next one retries the local server."""
        ctx = _select()  # implicit local; the unit fixture makes fetches fail
        assert ctx.raw_config.is_standalone and ctx.config_source == "fallback"
        with patch.object(
            ctxmod, "fetch_deployment_config", return_value=_shared()
        ) as fetch:
            assert ctx.raw_config.is_standalone
            fetch.assert_not_called()
            ctxmod.reset_cli_context()
            assert ctxmod.active_context() is ctx
            assert ctx.raw_config.deployment.name == "a"
            assert ctx.config_source == "server"

    def test_unknown_keys_and_missing_fields_load(self):
        cfg = DeploymentConfig.model_validate(
            {
                "schema_version": 1,
                "future": {"x": 1},
                "deployment": {"mode": "shared"},
            }
        )
        assert cfg.auth.providers == [] and not cfg.is_standalone

    def test_save_refuses_a_different_server_for_a_name(self):
        save_context("a", SERVER_A)
        with pytest.raises(ContextError, match="already points"):
            save_context("a", SERVER_B)


class TestCredentialSections:
    def test_saved_context_has_its_own_sections(self):
        save_context("a", SERVER_A)
        set_current_context("a")
        ctxmod.reset_cache()
        s = credential_sections()
        assert (s.provider_section, s.provider_key) == ("contexts.a", "provider")
        assert (s.sso, s.apikey) == ("contexts.a.sso", "contexts.a.gbserver")

    def test_other_contexts_use_legacy_sections(self):
        ctxmod.reset_cache()
        assert credential_sections() == ctxmod.LEGACY_CREDENTIAL_SECTIONS

    def test_get_user_token_reads_the_context(self, env):
        from gbcli.utils.gbcredentials import get_user_token

        save_context("a", SERVER_A, _shared())
        set_current_context("a")
        (env / "credentials").write_text(
            '[user.sso]\nid_token = "legacy"\nlogin = "l"\nemail = "e"\n'
            '[contexts.a]\nprovider = "sso"\n'
            '[contexts.a.sso]\nid_token = "mine"\nlogin = "l"\nemail = "e"\n'
        )
        ctxmod.reset_cache()
        assert get_user_token() == "mine"


def test_context_presets_plugin(monkeypatch):
    monkeypatch.setattr(
        "gbcommon.plugins.iter_entry_point_objects",
        lambda group: [("site", lambda: {"Prod": "https://p.example.com"})],
    )
    assert ctxmod.load_context_presets() == {"prod": "https://p.example.com"}
    assert ctxmod.legacy_server_url("PROD") == "https://p.example.com"


class TestCapabilities:
    """Call sites ask what the server offers, not which mode it runs in."""

    def _use(self, **sections):
        from gbcommon.types.deploymentconfig import SpacesInfo

        cfg = DeploymentConfig(
            deployment=DeploymentInfo(mode=sections.pop("mode", "shared")),
            auth=AuthInfo(**sections.pop("auth", {})),
            spaces=SpacesInfo(**sections.pop("spaces", {})),
        )
        save_context("a", SERVER_A, cfg)
        set_current_context("a")
        ctxmod.reset_cache()

    def test_unknown_values_are_conservative(self):
        self._use()
        assert ctxmod.cli_config().requires_token
        assert not ctxmod.cli_config().spaces_from_server
        assert not ctxmod.cli_config().api_key_only
        assert not ctxmod.cli_config().has_github

    def test_shared_api_key_server_without_github(self):
        self._use(auth={"providers": ["apikey"], "requires_token": True})
        assert not ctxmod.cli_config().is_standalone
        assert ctxmod.cli_config().api_key_only and ctxmod.cli_config().requires_token
        assert not ctxmod.cli_config().has_github

    def test_standalone_server_with_github(self):
        self._use(
            mode="standalone",
            auth={"providers": ["apikey", "github"], "requires_token": False},
            spaces={"source": "server"},
        )
        assert ctxmod.cli_config().is_standalone
        assert not ctxmod.cli_config().api_key_only and ctxmod.cli_config().has_github
        assert (
            not ctxmod.cli_config().requires_token
            and ctxmod.cli_config().spaces_from_server
        )

    def test_github_domain_alone_means_github(self):
        self._use(auth={"providers": ["sso"], "github_domain": "github.example.com"})
        assert ctxmod.cli_config().has_github


class TestLocalFindsTheTrackedServer:
    """The built-in `local` follows `gb server`, whatever port it got."""

    @pytest.fixture
    def tracked(self, monkeypatch, tmp_path):
        from gbcommon.utils import server_service as ss

        monkeypatch.delenv("GBSERVER_PORT", raising=False)
        monkeypatch.setenv("GB_SERVER_DIR", str(tmp_path / "server"))
        paths = ss.ServicePaths.resolve()
        lock = ss.acquire_server_lock(paths)
        ss.record_started(paths, port=8093)
        yield
        lock.release()

    def test_default_is_8080(self, monkeypatch, tmp_path):
        monkeypatch.delenv("GBSERVER_PORT", raising=False)
        monkeypatch.setenv("GB_SERVER_DIR", str(tmp_path / "none"))
        assert _select().server == "http://127.0.0.1:8080"

    def test_uses_the_running_tracked_server(self, tracked):
        ctx = _select()
        assert (ctx.name, ctx.server) == ("local", "http://127.0.0.1:8093")

    def test_gbserver_port_wins(self, tracked, monkeypatch):
        monkeypatch.setenv("GBSERVER_PORT", "9001")
        assert _select().server == "http://127.0.0.1:9001"

    def test_login_saves_local_without_pinning_its_url(self, tracked, env):
        from gbcommon.utils import server_service as ss

        target = ctxmod.login_target()
        assert target.pending and target.follows_local
        ctxmod.save_pending(target)
        entry = toml.load(env / "config")["contexts"]["local"]
        assert "server" not in entry and entry[ctxmod.FOLLOW_LOCAL_KEY] is True
        ctx = _select()
        assert ctx.is_saved and ctx.follows_local
        assert ctx.server == "http://127.0.0.1:8093"
        assert credential_sections(ctx).apikey == "contexts.local.gbserver"
        # It keeps following: a restart onto another port is picked up.
        paths = ss.ServicePaths.resolve()
        ss.record_started(paths, port=8094)
        ctxmod.follow_local_server()
        assert active_context().server == "http://127.0.0.1:8094"
        with pytest.raises(ContextError, match="can't be renamed"):
            ctxmod.rename_context("local", "other")

    def test_saved_contexts_are_unaffected(self, tracked):
        save_context("a", SERVER_A)
        set_current_context("a")
        assert _select().server == SERVER_A


def test_follow_local_server_drops_a_moved_local(monkeypatch, tmp_path):
    """gbmcp's per-call refresh: re-resolve `local` only when its server moved."""
    from gbcommon.utils import server_service as ss

    monkeypatch.delenv("GBSERVER_PORT", raising=False)
    monkeypatch.setenv("GB_SERVER_DIR", str(tmp_path / "server"))
    ctxmod.reset_cache()
    first = active_context()
    assert first.server == "http://127.0.0.1:8080"
    ctxmod.follow_local_server()
    assert active_context() is first  # unchanged: kept

    paths = ss.ServicePaths.resolve()
    lock = ss.acquire_server_lock(paths)
    try:
        ss.record_started(paths, port=8093)
        assert active_context() is first  # cached until told to follow
        ctxmod.follow_local_server()
        assert active_context().server == "http://127.0.0.1:8093"
    finally:
        lock.release()
