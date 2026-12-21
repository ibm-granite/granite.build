#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the environment-files REST API (``/api/v1/files``).

These stub out ``open_lsf_tunnel`` (no SSH / IBM Cloud) and inject a fake
authenticated user onto ``request.state`` via a tiny middleware, so no real
auth stack is required.

The emphasis is the security core that makes this API different from
build-files:

  * an unsupported environment, a non-member, a nonexistent folder/group, and a
    malformed folder name all return the SAME 404 body (no existence leak);
  * NO data-read command (``readlink``/``ls``/``find``/``grep``/``stat``) is
    ever issued for a non-member — only the two ``getent`` authorization
    lookups;
  * for a member, data commands run AFTER the getent calls, in order.

The generic file-op request/response surface (listing shapes, traversal
rejection, peek modes, download caps) is covered thoroughly by
test_build_files.py and directly by test_remote_files_ops.py against the shared
``remote_files_ops`` code; here we port the security-relevant subset plus
getent-parser and environment-resolution unit tests.
"""

from contextlib import asynccontextmanager
from pathlib import PurePosixPath
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from gbserver.api import environment_files as environment_files_mod
from gbserver.api import environment_files_paths as epaths_mod
from gbserver.api import environment_files_resolver as resolver_mod
from gbserver.api.environment_files import files_api
from gbserver.api.environment_files_paths import (
    parse_gecos_email,
    parse_group_members,
)
from gbserver.api.environment_files_resolver import FolderLocation, FolderResolver
from gbserver.api.login_tunnel import LsfTunnelConfig
from gbserver.types import constants as constants_mod
from gbserver.types.constants import EnvironmentFilesConfig

# The supported environment (GBSERVER_FILES_ENVIRONMENT) and a configured
# stand-in for it.
ENVIRONMENT = "lsf-cluster"
TEST_ENV_CONFIG = EnvironmentFilesConfig(space_name="public", environment_uri="env://x")


class _TestFolderResolver(FolderResolver):
    """``/shared/{folder}``, guarded by the group ``grp_{folder}``."""

    def resolve(self, environment, folder):
        base = PurePosixPath("/shared")
        return FolderLocation(base=base, root=base / folder, group=f"grp_{folder}")


@pytest.fixture(autouse=True)
def _files_environment(monkeypatch):
    """Configure ENVIRONMENT as the supported one (unset by default), with
    ``_TestFolderResolver`` as its resolver."""
    registry = {ENVIRONMENT: EnvironmentFilesConfig(space_name="public")}
    for mod in (constants_mod, epaths_mod):
        monkeypatch.setattr(mod, "SUPPORTED_ENV_FOR_FILES", ENVIRONMENT)
        monkeypatch.setattr(mod, "ENVIRONMENT_FILES_REGISTRY", registry)
    _set_resolver(monkeypatch, _TestFolderResolver)


def _set_resolver(monkeypatch, cls):
    """Register ``cls`` (or nothing, for None) as ENVIRONMENT's resolver."""
    monkeypatch.setattr(resolver_mod, "_loaded", True)
    monkeypatch.setattr(
        resolver_mod, "folder_resolver_types", {ENVIRONMENT: cls} if cls else {}
    )


# getent-passwd shape from a login node (GECOS: email;serial;full name):
#   alice:*:1001:2001:alice@example.com;NNNNNN;Alice Example:/u/alice:/bin/bash
MEMBER_EMAIL = "alice@example.com"
MEMBER_USER = "alice"
GROUP_LINE = f"grp_demo:*:2001:{MEMBER_USER},otheruser\n"
PASSWD_LINES = (
    f"{MEMBER_USER}:*:1001:2001:{MEMBER_EMAIL};NNNNNN;Alice Example:"
    "/u/alice:/bin/bash\n"
    "otheruser:*:1002:2001:other.user@example.com;NNNNNN;Other User:"
    "/u/otheruser:/bin/bash\n"
)


def _url(folder: str, suffix: str = "files") -> str:
    """Build an API path: /api/v1/files/{environment}/{folder}/{suffix}."""
    return f"/api/v1/files/{ENVIRONMENT}/{folder}/{suffix}"


# --------------------------------------------------------------------- fixtures


def _make_app(email: str) -> FastAPI:
    """Mount only files_api, with a middleware that injects a fake user.

    AuthMiddleware is replaced by a trivial middleware that sets
    ``request.state.data`` the same shape the real middleware produces:
    ``{"user": User-like}``. ``email`` is what the requester presents.
    """
    app = FastAPI()

    @app.middleware("http")
    async def _inject_user(request: Request, call_next):
        request.state.data = {"user": SimpleNamespace(login="requester", email=email)}
        return await call_next(request)

    app.mount("/api/v1/files", files_api)
    return app


def _client(email: str = MEMBER_EMAIL) -> TestClient:
    return TestClient(_make_app(email))


def _fake_tunnel_cm(tunnel_mock):
    """Async CM yielding (tunnel, LsfTunnelConfig) — cfg is ignored by handlers."""

    @asynccontextmanager
    async def _cm(space_name: str, environment_uri: str):
        yield tunnel_mock, LsfTunnelConfig(workspace_remote_dir="/ws")

    return _cm


def _patch_tunnel(tunnel_mock):
    """Patch open_lsf_tunnel + pin resolve_environment to a configured env.

    ``resolve_environment`` would otherwise 503 for ENVIRONMENT (its
    ``environment_uri`` is unset in the test env), so we pin it to a config
    with a dummy URI.
    """
    return (
        patch.object(
            environment_files_mod, "open_lsf_tunnel", _fake_tunnel_cm(tunnel_mock)
        ),
        patch.object(
            environment_files_mod,
            "resolve_environment",
            return_value=TEST_ENV_CONFIG,
        ),
    )


class _RecordingTunnel:
    """A tunnel mock whose run_remote dispatches on the command string and
    records every command in call order.

    Defaults model an authorized member of ``grp_demo`` with one file
    ``notes.txt`` under ``/shared/demo``.
    """

    def __init__(
        self,
        *,
        group_stdout: str = GROUP_LINE,
        group_rc: int = 0,
        passwd_stdout: str = PASSWD_LINES,
        ls_stdout: str = "notes.txt\n",
        find_stdout: str = "",
        grep_stdout: str = "",
        grep_rc: int = 0,
        stat_stdout: str = "10\tregular file\n",
        stat_rc: int = 0,
        readlink_map: dict | None = None,
    ):
        self.commands: list[str] = []
        self._group_stdout = group_stdout
        self._group_rc = group_rc
        self._passwd_stdout = passwd_stdout
        self._ls_stdout = ls_stdout
        self._find_stdout = find_stdout
        self._grep_stdout = grep_stdout
        self._grep_rc = grep_rc
        self._stat_stdout = stat_stdout
        self._stat_rc = stat_rc
        # Maps a `readlink -f` target to its resolved path; defaults to identity.
        self._readlink_map = readlink_map or {}
        self.run_remote = AsyncMock(side_effect=self._run_remote)
        self.start_sftp = AsyncMock()

    async def _run_remote(self, cmd, raise_on_error=True):
        self.commands.append(cmd)
        if cmd.startswith("getent group"):
            return (self._group_rc, self._group_stdout, "")
        if cmd.startswith("getent passwd"):
            return (0, self._passwd_stdout, "")
        if cmd.startswith("readlink -f"):
            target = cmd.split("--", 1)[1].strip().strip("'\"")
            resolved = self._readlink_map.get(target, target)
            return (0, resolved + "\n", "")
        if cmd.startswith("stat -c"):
            return (self._stat_rc, self._stat_stdout, "")
        if "grep " in cmd and "getent" not in cmd:
            return (self._grep_rc, self._grep_stdout, "")
        if "find " in cmd:
            return (0, self._find_stdout, "")
        if cmd.startswith("ls -1A") or "ls -1A" in cmd:
            return (0, self._ls_stdout, "")
        return (0, "", "")

    # Convenience predicates over recorded commands.
    def getent_calls(self):
        return [c for c in self.commands if c.startswith("getent")]

    def data_calls(self):
        """Any command that reads the folder (i.e. not a getent lookup)."""
        return [c for c in self.commands if not c.startswith("getent")]


# ----------------------------------------------------------- getent-parser tests


class TestParseGroupMembers:
    def test_normal(self):
        assert parse_group_members("grp_x:*:600:alice,bob,carol\n") == [
            "alice",
            "bob",
            "carol",
        ]

    def test_single_member(self):
        assert parse_group_members("grp_x:*:600:alice\n") == ["alice"]

    def test_empty_member_field(self):
        assert parse_group_members("grp_x:*:600:\n") == []

    def test_empty_output(self):
        assert parse_group_members("") == []
        assert parse_group_members("\n\n") == []

    def test_malformed_too_few_fields(self):
        assert parse_group_members("grp_x:*:600\n") == []

    def test_drops_empty_members_between_commas(self):
        assert parse_group_members("grp_x:*:600:alice,,bob,\n") == ["alice", "bob"]

    def test_takes_first_nonempty_line(self):
        assert parse_group_members("\ngrp_x:*:600:alice\ngrp_y:*:601:bob\n") == [
            "alice"
        ]


class TestParseGecosEmail:
    def test_full_gecos_shape(self):
        line = (
            "alice:*:1001:2001:alice@example.com;NNNNNN;Alice Example:"
            "/u/alice:/bin/bash"
        )
        assert parse_gecos_email(line) == "alice@example.com"

    def test_email_only_gecos(self):
        line = "u:*:1:1:person@example.com:/home/u:/bin/bash"
        assert parse_gecos_email(line) == "person@example.com"

    def test_gecos_without_email_returns_none(self):
        # First GECOS sub-field is a name, not an email.
        line = "u:*:1:1:Full Name;serial;more:/home/u:/bin/bash"
        assert parse_gecos_email(line) is None

    def test_empty_gecos_returns_none(self):
        line = "u:*:1:1::/home/u:/bin/bash"
        assert parse_gecos_email(line) is None

    def test_too_few_fields_returns_none(self):
        assert parse_gecos_email("u:*:1:1") is None

    def test_empty_line_returns_none(self):
        assert parse_gecos_email("") is None


# ------------------------------------------------------ environment resolution


class TestEnvironmentResolution:
    def test_unsupported_environment_same_404_no_command(self):
        # An unsupported {environment} is denied with the SAME uniform 404 as a
        # missing folder, and issues NO command at all — a caller can't
        # enumerate which environments exist by observing side effects.
        tunnel = _RecordingTunnel()
        with patch.object(
            environment_files_mod, "open_lsf_tunnel", _fake_tunnel_cm(tunnel)
        ):
            r = TestClient(_make_app(MEMBER_EMAIL)).get("/api/v1/files/gpfs/demo/files")
        assert r.status_code == 404
        assert r.json()["detail"] == "not found"
        assert tunnel.commands == []


# ---------------------------------------------------------- folder resolution


class _RaisingResolver(FolderResolver):
    def resolve(self, environment, folder):
        raise RuntimeError("boom")


class _NoneResolver(FolderResolver):
    def resolve(self, environment, folder):
        return (
            None
            if folder == "hidden"
            else _TestFolderResolver().resolve(environment, folder)
        )


def _bad_location_resolver(location):
    class _Bad(FolderResolver):
        def resolve(self, environment, folder):
            return location

    return _Bad


class TestFolderResolution:
    def _get(self, folder="demo"):
        tunnel = _RecordingTunnel()
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url(folder))
        return r, tunnel

    def test_no_resolver_resolves_nothing(self, monkeypatch):
        # The default: an environment with no plugin serves no folder, and no
        # getent or data command runs.
        _set_resolver(monkeypatch, None)
        r, tunnel = self._get()
        assert r.status_code == 404
        assert r.json()["detail"] == "not found"
        assert tunnel.commands == []

    def test_unmapped_folder_same_404(self, monkeypatch):
        _set_resolver(monkeypatch, _NoneResolver)
        r, tunnel = self._get("hidden")
        assert r.status_code == 404
        assert r.json()["detail"] == "not found"
        assert tunnel.commands == []
        assert self._get("demo")[0].status_code == 200

    def test_raising_resolver_same_404(self, monkeypatch):
        _set_resolver(monkeypatch, _RaisingResolver)
        r, tunnel = self._get()
        assert r.status_code == 404
        assert r.json()["detail"] == "not found"
        assert tunnel.commands == []

    @pytest.mark.parametrize(
        "location",
        [
            FolderLocation(PurePosixPath("shared"), PurePosixPath("shared/x"), "g"),
            FolderLocation(PurePosixPath("/shared"), PurePosixPath("x"), "g"),
            FolderLocation(PurePosixPath("/shared"), PurePosixPath("/other/x"), "g"),
            FolderLocation(
                PurePosixPath("/shared"), PurePosixPath("/shared/../x"), "g"
            ),
            FolderLocation(PurePosixPath("/shared"), PurePosixPath("/shared/x"), ""),
            FolderLocation(
                PurePosixPath("/shared/.."), PurePosixPath("/shared/../x"), "g"
            ),
        ],
    )
    def test_unusable_location_same_404(self, monkeypatch, location):
        _set_resolver(monkeypatch, _bad_location_resolver(location))
        r, tunnel = self._get()
        assert r.status_code == 404
        assert r.json()["detail"] == "not found"
        assert tunnel.commands == []

    @pytest.mark.parametrize(
        "url",
        [_url("demo"), _url("demo", "files/search"), _url("demo", "file/download")],
    )
    @pytest.mark.parametrize(
        "build",
        [
            # Not a FolderLocation, a non-path base, a non-str group.
            lambda: "/shared/demo",
            lambda: FolderLocation(1, "/shared/demo", "g"),
            lambda: FolderLocation("/shared", "/shared/demo", None),
        ],
    )
    def test_wrong_types_same_404_not_500(self, monkeypatch, url, build):
        class _WrongTypes(FolderResolver):
            def resolve(self, environment, folder):
                return build()

        _set_resolver(monkeypatch, _WrongTypes)
        tunnel = _RecordingTunnel()
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(
                url, params={"pattern": "x", "path": "notes.txt", "head": "1"}
            )
        assert r.status_code == 404
        assert r.json()["detail"] == "not found"
        assert tunnel.commands == []

    def test_string_paths_are_converted(self, monkeypatch):
        class _Strings(FolderResolver):
            def resolve(self, environment, folder):
                return FolderLocation("/shared", f"/shared/{folder}", f"grp_{folder}")

        _set_resolver(monkeypatch, _Strings)
        location = _Strings().resolve(ENVIRONMENT, "demo")
        assert location.root == PurePosixPath("/shared/demo")
        assert self._get()[0].status_code == 200

    @pytest.mark.parametrize("cls", [None, _TestFolderResolver])
    def test_no_resolver_skips_the_tunnel(self, monkeypatch, cls):
        # With no resolver every folder is the 404, so the SSH login is skipped;
        # with one, the tunnel opens (for mapped and unmapped folders alike).
        _set_resolver(monkeypatch, cls)
        opener = MagicMock(side_effect=_fake_tunnel_cm(_RecordingTunnel()))
        with (
            patch.object(environment_files_mod, "open_lsf_tunnel", opener),
            patch.object(
                epaths_mod, "get_supported_env_for_files_uri", return_value="env://x"
            ),
        ):
            r = _client().get(_url("demo"))
        assert r.status_code == (200 if cls else 404)
        assert opener.called is bool(cls)

    def test_resolver_gets_environment_and_folder(self, monkeypatch):
        seen = []

        class _Recording(_TestFolderResolver):
            def resolve(self, environment, folder):
                seen.append((environment, folder))
                return super().resolve(environment, folder)

        _set_resolver(monkeypatch, _Recording)
        assert self._get()[0].status_code == 200
        assert seen == [(ENVIRONMENT, "demo")]


class TestFolderResolverDiscovery:
    def test_plugin_registered_by_environment_name(self, monkeypatch):
        from gbcommon import plugins

        monkeypatch.setattr(resolver_mod, "folder_resolver_types", {})
        monkeypatch.setattr(
            plugins,
            "iter_entry_point_classes",
            lambda group, base: (
                [("My-Cluster", _TestFolderResolver)]
                if group == plugins.GROUP_ENVIRONMENT_FILES_RESOLVERS
                else []
            ),
        )
        resolver_mod.load_folder_resolvers(force=True)
        assert isinstance(
            resolver_mod.get_folder_resolver("My-Cluster"), _TestFolderResolver
        )
        assert isinstance(
            resolver_mod.get_folder_resolver("my-cluster"), _TestFolderResolver
        )
        assert type(resolver_mod.get_folder_resolver("other")) is FolderResolver

    def test_missing_resolver_warns_once(self, monkeypatch):
        monkeypatch.setattr(resolver_mod, "_warned_unresolved", set())
        with patch.object(resolver_mod.logger, "warning") as warning:
            resolver_mod.get_folder_resolver("unregistered")
            resolver_mod.get_folder_resolver("unregistered")
        warning.assert_called_once()

    def test_base_resolver_resolves_nothing(self):
        assert FolderResolver().resolve(ENVIRONMENT, "demo") is None


# ------------------------------------------------------------ authorization flow


class TestAuthorization:
    def test_member_can_list(self):
        tunnel = _RecordingTunnel()
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url("demo"))
        assert r.status_code == 200, r.text
        assert r.json() == ["notes.txt"]

    def test_member_getent_runs_before_data(self):
        tunnel = _RecordingTunnel()
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url("demo"))
        assert r.status_code == 200, r.text
        # The two getent lookups come first, in order, then data commands.
        cmds = tunnel.commands
        assert cmds[0].startswith("getent group")
        assert cmds[1].startswith("getent passwd")
        # Every getent call precedes every data (readlink/ls/...) call.
        first_data_idx = next(
            i for i, c in enumerate(cmds) if not c.startswith("getent")
        )
        assert all(cmds[i].startswith("getent") for i in range(first_data_idx))

    def test_group_name_convention(self):
        tunnel = _RecordingTunnel()
        t, env = _patch_tunnel(tunnel)
        with t, env:
            _client().get(_url("demo"))
        assert any("getent group" in c and "grp_demo" in c for c in tunnel.commands)

    def test_non_member_gets_404(self):
        # Requester email not present in the resolved passwd emails.
        tunnel = _RecordingTunnel()
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client(email="stranger@example.com").get(_url("demo"))
        assert r.status_code == 404
        assert r.json()["detail"] == "not found"

    def test_non_member_no_data_read(self):
        # THE security invariant: a non-member triggers ONLY getent, never a
        # data-touching command against /shared.
        tunnel = _RecordingTunnel()
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client(email="stranger@example.com").get(_url("demo"))
        assert r.status_code == 404
        assert tunnel.data_calls() == []
        for c in tunnel.commands:
            assert c.startswith("getent")
            assert "/shared" not in c

    def test_non_member_no_data_read_all_endpoints(self):
        for url in (
            _url("demo"),
            _url("demo", "files/search") + "?pattern=x",
            _url("demo", "file/download") + "?path=notes.txt",
        ):
            tunnel = _RecordingTunnel()
            t, env = _patch_tunnel(tunnel)
            with t, env:
                r = _client(email="stranger@example.com").get(url)
            assert r.status_code == 404, url
            assert tunnel.data_calls() == [], url

    def test_nonexistent_group_same_404_as_non_member(self):
        # getent group rc != 0 (group/folder does not exist) → identical 404,
        # and no getent passwd / data command follows.
        tunnel = _RecordingTunnel(group_rc=2, group_stdout="")
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url("demo"))
        assert r.status_code == 404
        assert r.json()["detail"] == "not found"
        assert tunnel.data_calls() == []
        # Short-circuits after the failed group lookup — no passwd call.
        assert not any(c.startswith("getent passwd") for c in tunnel.commands)

    def test_empty_group_same_404(self):
        tunnel = _RecordingTunnel(group_stdout="grp_demo:*:600:\n")
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url("demo"))
        assert r.status_code == 404
        assert r.json()["detail"] == "not found"
        assert tunnel.data_calls() == []

    def test_empty_requester_email_short_circuits(self):
        # No requester identity → 404 before ANY command runs.
        tunnel = _RecordingTunnel()
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client(email="").get(_url("demo"))
        assert r.status_code == 404
        assert r.json()["detail"] == "not found"
        assert tunnel.commands == []

    def test_email_match_is_case_insensitive(self):
        # GECOS email is mixed-case; requester presents lowercase.
        tunnel = _RecordingTunnel()
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client(email=MEMBER_EMAIL.lower()).get(_url("demo"))
        assert r.status_code == 200, r.text


class TestGetentBatching:
    """A group larger than the getent-passwd batch cap is resolved in chunks,
    and emails from every chunk are unioned — a member who only resolves in a
    later chunk is still authorized (guards against ARG_MAX overflow / partial
    lookups)."""

    def test_member_in_later_chunk_is_authorized(self):
        from gbserver.api import environment_files_paths as epaths

        # Cap batches at 2; build a 5-member group whose target sits in the
        # third chunk. Each getent-passwd chunk returns only its own members'
        # passwd lines, so authz only succeeds if every chunk is queried.
        target_email = "eve@example.com"
        members = ["u1", "u2", "u3", "u4", "eve"]
        group_line = f"grp_demo:*:2001:{','.join(members)}\n"
        passwd_by_user = {
            "u1": "u1:*:1:2001:u1@example.com;N;U1:/u/u1:/bin/bash",
            "u2": "u2:*:2:2001:u2@example.com;N;U2:/u/u2:/bin/bash",
            "u3": "u3:*:3:2001:u3@example.com;N;U3:/u/u3:/bin/bash",
            "u4": "u4:*:4:2001:u4@example.com;N;U4:/u/u4:/bin/bash",
            "eve": f"eve:*:5:2001:{target_email};N;Eve:/u/eve:/bin/bash",
        }
        passwd_calls: list[str] = []

        async def run_remote(cmd, raise_on_error=True):
            if cmd.startswith("getent group"):
                return (0, group_line, "")
            if cmd.startswith("getent passwd"):
                passwd_calls.append(cmd)
                # Return passwd lines only for the users named in this chunk.
                lines = [v for u, v in passwd_by_user.items() if f" {u}" in f" {cmd}"]
                return (0, "\n".join(lines) + "\n" if lines else "", "")
            return (0, "", "")

        tunnel = SimpleNamespace(run_remote=AsyncMock(side_effect=run_remote))

        with patch.object(epaths, "ENV_FILES_GETENT_BATCH_MAX", 2):
            import asyncio

            emails = asyncio.run(epaths._authorized_emails_for_group(tunnel, "demo"))

        # 5 members / batch of 2 → 3 passwd round-trips, all emails unioned.
        assert len(passwd_calls) == 3
        assert target_email in emails
        assert "u1@example.com" in emails


class TestFolderNameValidation:
    @pytest.mark.parametrize(
        "folder",
        ["a b", "foo$bar", "foo;rm", "foo/bar", "foo`x`", "..", "."],
    )
    def test_malformed_folder_same_404_no_command(self, folder):
        # A bad folder name is rejected identically to "not a member", and
        # crucially issues NO command at all (not even getent) — so a
        # well-formed-but-forbidden name can't be told apart from a malformed
        # one by observing side effects.
        tunnel = _RecordingTunnel()
        t, env = _patch_tunnel(tunnel)
        with t, env:
            # "foo/bar" is caught by FastAPI routing (path segment) → 404;
            # the rest hit validate_folder_name → AccessDenied 404.
            r = _client().get(_url(folder))
        assert r.status_code == 404
        assert tunnel.commands == []

    def test_valid_folder_with_allowed_charset(self):
        tunnel = _RecordingTunnel(group_stdout="grp_demo.v2:*:600:alice\n")
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url("demo.v2"))
        assert r.status_code == 200, r.text
        assert any("grp_demo.v2" in c for c in tunnel.getent_calls())


# --------------------------------------------------------- request/response port


class TestListing:
    def test_recursive_listing(self):
        tunnel = _RecordingTunnel(
            find_stdout="/shared/demo/a.txt\n/shared/demo/sub/b.txt\n"
        )
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url("demo"), params={"recursive": "true"})
        assert r.status_code == 200, r.text
        assert r.json() == ["a.txt", "sub/b.txt"]

    def test_stat_returns_file_entries(self):
        tunnel = _RecordingTunnel(find_stdout="notes.txt\tf\t10\t1700000000.5\n")
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url("demo"), params={"stat": "true"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body == [
            {"path": "notes.txt", "type": "file", "size": 10, "mtime": 1700000000}
        ]

    def test_path_traversal_rejected(self):
        tunnel = _RecordingTunnel()
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url("demo"), params={"path": "../../etc"})
        assert r.status_code == 400
        # Auth ran (getent) but the traversal target never reached a shell cmd.
        for c in tunnel.commands:
            assert "etc/passwd" not in c

    def test_symlinked_root_rebases_containment(self):
        # If the folder root is itself a symlink, the effective sandbox boundary
        # becomes wherever `readlink -f` resolves it to — NOT the literal
        # /shared/demo. The resolved root must still be under the env base (/shared);
        # here /shared/demo -> /shared/real/demo, and a user path under it is
        # containment-checked against the RESOLVED root.
        tunnel = _RecordingTunnel(
            find_stdout="/shared/real/demo/a.txt\n",
            readlink_map={"/shared/demo": "/shared/real/demo"},
        )
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url("demo"), params={"recursive": "true"})
        assert r.status_code == 200, r.text
        # The listing re-anchors against the resolved root, not /shared/demo.
        assert r.json() == ["a.txt"]
        # The first readlink -f targets the literal /shared/demo root, proving the
        # root itself was canonicalized before use as the containment base.
        readlinks = [c for c in tunnel.commands if c.startswith("readlink -f")]
        assert any("/shared/demo" in c for c in readlinks)

    def test_symlinked_root_escaping_base_is_rejected(self):
        # A folder root symlink that resolves OUTSIDE the environment base
        # (/shared) is rejected with the uniform 404: the resolved root must still
        # be contained by the base. This is the guard the re-basing test relies
        # on — resolution can move the boundary, but never out of the base.
        tunnel = _RecordingTunnel(
            find_stdout="",
            readlink_map={"/shared/demo": "/etc"},
        )
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url("demo"), params={"recursive": "true"})
        assert r.status_code == 404


class TestSearch:
    def test_search_returns_hits(self):
        tunnel = _RecordingTunnel(
            grep_stdout="/shared/demo/notes.txt\x0012:hello world\n"
        )
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url("demo", "files/search"), params={"pattern": "hello"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body == [
            {
                "path": "notes.txt",
                "line": 12,
                "text": "hello world",
                "is_match": True,
                "size": None,
                "mtime": None,
            }
        ]

    def test_search_pattern_control_char_rejected(self):
        tunnel = _RecordingTunnel()
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url("demo", "files/search"), params={"pattern": "a\nb"})
        assert r.status_code == 400
        # Pure validation happens before any tunnel command.
        assert tunnel.commands == []


class TestDownloadAndPeek:
    def test_download_streams_file(self):
        tunnel = _RecordingTunnel(stat_stdout="4\tregular file\n")
        sftp = MagicMock()
        fh = MagicMock()

        reads = iter([b"data", b""])

        async def read_seq(n):
            return next(reads)

        fh.read = AsyncMock(side_effect=read_seq)
        fh.__aenter__ = AsyncMock(return_value=fh)
        fh.__aexit__ = AsyncMock(return_value=None)
        sftp.open = MagicMock(return_value=fh)
        sftp.exit = MagicMock(return_value=None)
        tunnel.start_sftp = AsyncMock(return_value=sftp)

        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(
                _url("demo", "file/download"), params={"path": "notes.txt"}
            )
        assert r.status_code == 200, r.text
        assert r.content == b"data"
        assert r.headers["content-length"] == "4"

    def test_download_directory_returns_400(self):
        tunnel = _RecordingTunnel(stat_stdout="4096\tdirectory\n")
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(_url("demo", "file/download"), params={"path": "."})
        assert r.status_code == 400

    def test_download_too_large_returns_413(self):
        tunnel = _RecordingTunnel(stat_stdout=f"{2 * 1024**3}\tregular file\n")
        t, env = _patch_tunnel(tunnel)
        with (
            t,
            env,
            patch.object(
                environment_files_mod, "ENV_FILES_DOWNLOAD_MAX_BYTES", 1 * 1024**3
            ),
        ):
            r = _client().get(_url("demo", "file/download"), params={"path": "big.bin"})
        assert r.status_code == 413

    def test_peek_head_returns_text_plain(self):
        tunnel = _RecordingTunnel(stat_stdout="100\tregular file\n")

        # The peek text comes from _peek_text's run_remote; make the head/sed
        # producer return known text. Override run_remote to add peek handling.
        async def run_remote(cmd, raise_on_error=True):
            tunnel.commands.append(cmd)
            if cmd.startswith("getent group"):
                return (0, GROUP_LINE, "")
            if cmd.startswith("getent passwd"):
                return (0, PASSWD_LINES, "")
            if cmd.startswith("readlink -f"):
                target = cmd.split("--", 1)[1].strip().strip("'\"")
                return (0, target + "\n", "")
            if cmd.startswith("stat -c"):
                return (0, "100\tregular file\n", "")
            if "head -n" in cmd:
                return (0, "line1\nline2\n", "")
            return (0, "", "")

        tunnel.run_remote = AsyncMock(side_effect=run_remote)

        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(
                _url("demo", "file/download"),
                params={"path": "notes.txt", "head": "2"},
            )
        assert r.status_code == 200, r.text
        assert r.headers["content-type"].startswith("text/plain")
        assert r.text == "line1\nline2\n"

    def test_peek_mutual_exclusion_returns_400(self):
        tunnel = _RecordingTunnel()
        t, env = _patch_tunnel(tunnel)
        with t, env:
            r = _client().get(
                _url("demo", "file/download"),
                params={"path": "notes.txt", "head": "2", "tail": "2"},
            )
        assert r.status_code == 400
        # Mutual-exclusion is pure validation → no command issued.
        assert tunnel.commands == []


class TestNotConfigured:
    def test_missing_environment_uri_returns_503(self):
        # 503 requires that the environment URI can't be derived (from the public
        # space config repo). We simulate that by pinning the resolver to "" — the
        # single decision point resolve_environment consults. Patch only the tunnel
        # besides that; leave the registry real.
        from gbserver.api import environment_files_paths as epaths

        tunnel = _RecordingTunnel()
        with (
            patch.object(
                environment_files_mod, "open_lsf_tunnel", _fake_tunnel_cm(tunnel)
            ),
            patch.object(epaths, "get_supported_env_for_files_uri", return_value=""),
        ):
            r = _client().get(_url("demo"))
        assert r.status_code == 503
        assert tunnel.commands == []

    def test_github_error_during_derivation_returns_503_not_500(self, monkeypatch):
        # End-to-end: a GitHub failure in the derivation must surface as the
        # documented 503, not an unhandled 500. Exercise the real resolve_environment
        # + get_supported_env_for_files_uri (public space set), and make the
        # config-branch probe seam raise. No folder data is touched.
        from gbcommon.uri.git import GitURI
        from gbserver.types import constants as c

        monkeypatch.setattr(
            c, "PUBLIC_SPACE_GIT_URI", "https://example.com/org/gbspace-public"
        )
        c._DERIVED_ENV_FOR_FILES_URI_CACHE.clear()

        def _raising(*_a, **_k):
            raise RuntimeError("github down")

        monkeypatch.setattr(GitURI, "get_gb_space_config_uri", staticmethod(_raising))
        tunnel = _RecordingTunnel()
        with patch.object(
            environment_files_mod, "open_lsf_tunnel", _fake_tunnel_cm(tunnel)
        ):
            r = _client().get(_url("demo"))
        assert r.status_code == 503
        assert tunnel.commands == []
        c._DERIVED_ENV_FOR_FILES_URI_CACHE.clear()


class TestEnvironmentUriResolution:
    """get_supported_env_for_files_uri: derive from the public space, else empty."""

    @pytest.fixture(autouse=True)
    def _clear_derive_cache(self):
        # The derived URI is memoized per public-space URI at module scope; clear
        # it around each test so a monkeypatched PUBLIC_SPACE_GIT_URI never reads
        # or leaves a stale entry.
        from gbserver.types import constants as c

        c._DERIVED_ENV_FOR_FILES_URI_CACHE.clear()
        yield
        c._DERIVED_ENV_FOR_FILES_URI_CACHE.clear()

    def test_derived_from_public_space(self, monkeypatch):
        from gbcommon.uri.git import GitURI
        from gbserver.types import constants as c

        monkeypatch.setattr(
            c, "PUBLIC_SPACE_GIT_URI", "https://example.com/org/gbspace-public"
        )
        # Patch the actual seam (the space-config-URI conversion) rather than the
        # token: get_gb_space_config_uri binds its token default at import time, so
        # patching the module attribute would be a no-op and the real call could
        # hit the network. Here we return the branchless base (no config branch
        # found) to confirm append_path still targets environments/<ENVIRONMENT>.
        monkeypatch.setattr(
            GitURI,
            "get_gb_space_config_uri",
            staticmethod(
                lambda uri, *a, **k: "git+ssh://example.com/org/gbspace-public.git"
            ),
        )
        uri = c.get_supported_env_for_files_uri()
        assert uri.startswith("git+ssh://example.com/org/gbspace-public.git")
        # subdirectory fragment points at environments/<ENVIRONMENT> (URL-encoded '/').
        assert f"subdirectory=environments%2F{ENVIRONMENT}" in uri

    def test_derived_preserves_config_branch_suffix(self, monkeypatch):
        from gbcommon.uri.git import GitURI
        from gbserver.types import constants as c

        monkeypatch.setattr(
            c, "PUBLIC_SPACE_GIT_URI", "https://example.com/org/gbspace-public"
        )
        # When a config branch WAS found, get_gb_space_config_uri returns the repo
        # with @<branch> appended and NO fragment; append_path then creates the
        # single #subdirectory= fragment while preserving the @<branch> ref.
        monkeypatch.setattr(
            GitURI,
            "get_gb_space_config_uri",
            staticmethod(
                lambda uri, *a, **k: (
                    "git+ssh://example.com/org/gbspace-public.git@gbspace-config"
                )
            ),
        )
        uri = c.get_supported_env_for_files_uri()
        assert "@gbspace-config" in uri
        assert uri.count("#") == 1  # single fragment, not two
        assert f"subdirectory=environments%2F{ENVIRONMENT}" in uri

    def test_derived_from_file_public_space(self, monkeypatch):
        from gbserver.types import constants as c

        # A file:// public space (standalone / local dev): get_gb_space_config_uri
        # returns it unmodified, and append_path extends the path. No network.
        monkeypatch.setattr(c, "PUBLIC_SPACE_GIT_URI", "file:///tmp/gbspace-public")
        uri = c.get_supported_env_for_files_uri()
        assert uri == f"file:///tmp/gbspace-public/environments/{ENVIRONMENT}"

    def test_empty_when_no_public_space(self, monkeypatch):
        from gbserver.types import constants as c

        monkeypatch.setattr(c, "PUBLIC_SPACE_GIT_URI", "")
        assert c.get_supported_env_for_files_uri() == ""

    def test_derived_uri_is_memoized(self, monkeypatch):
        from gbcommon.uri.git import GitURI
        from gbserver.types import constants as c

        monkeypatch.setattr(
            c, "PUBLIC_SPACE_GIT_URI", "https://example.com/org/gbspace-public"
        )
        calls = {"n": 0}

        def _counting(uri, *a, **k):
            calls["n"] += 1
            # Branch-bearing result → stable → cacheable.
            return "git+ssh://example.com/org/gbspace-public.git@gbspace-config"

        monkeypatch.setattr(GitURI, "get_gb_space_config_uri", staticmethod(_counting))
        first = c.get_supported_env_for_files_uri()
        second = c.get_supported_env_for_files_uri()
        assert first == second
        # The live-GitHub-probing conversion ran once despite two resolutions.
        assert calls["n"] == 1

    def test_branchless_derivation_not_cached(self, monkeypatch):
        from gbcommon.uri.git import GitURI
        from gbserver.types import constants as c

        monkeypatch.setattr(
            c, "PUBLIC_SPACE_GIT_URI", "https://example.com/org/gbspace-public"
        )
        # No config branch found → branchless URI (points at the default branch).
        # It's returned, but not cached, so a later request re-probes for the
        # branch rather than serving the branchless URI for the process lifetime.
        calls = {"n": 0}

        def _branchless(uri, *a, **k):
            calls["n"] += 1
            return "git+ssh://example.com/org/gbspace-public.git"

        monkeypatch.setattr(
            GitURI, "get_gb_space_config_uri", staticmethod(_branchless)
        )
        first = c.get_supported_env_for_files_uri()
        second = c.get_supported_env_for_files_uri()
        assert first == second
        assert f"subdirectory=environments%2F{ENVIRONMENT}" in first
        assert calls["n"] == 2  # re-derived, not memoized
        assert c.PUBLIC_SPACE_GIT_URI not in c._DERIVED_ENV_FOR_FILES_URI_CACHE

    def test_github_error_during_derivation_yields_empty_uncached(self, monkeypatch):
        from gbcommon.uri.git import GitURI
        from gbserver.types import constants as c

        monkeypatch.setattr(
            c, "PUBLIC_SPACE_GIT_URI", "https://example.com/org/gbspace-public"
        )
        # The config-branch probe raising (expired token → ValueError, GitHub
        # down → RuntimeError) must degrade to "" (→ 503), not propagate as a 500.
        calls = {"n": 0}

        def _raising(uri, *a, **k):
            calls["n"] += 1
            raise RuntimeError("github unreachable")

        monkeypatch.setattr(GitURI, "get_gb_space_config_uri", staticmethod(_raising))
        assert c.get_supported_env_for_files_uri() == ""
        # Not cached: a later request retries rather than serving a stuck failure.
        assert c.get_supported_env_for_files_uri() == ""
        assert calls["n"] == 2


def test_resolve_environment_runs_off_the_event_loop():
    """It may read the public space row and unpack its snapshot, so it must not
    block the loop that serves every other request."""
    import asyncio
    import threading

    seen = {}

    def fake_resolve(environment):
        seen["thread"] = threading.current_thread()
        return TEST_ENV_CONFIG

    async def call():
        seen["loop_thread"] = threading.current_thread()
        return await environment_files_mod._resolve_environment(ENVIRONMENT)

    with patch.object(environment_files_mod, "resolve_environment", fake_resolve):
        assert asyncio.run(call()) is TEST_ENV_CONFIG
    assert seen["thread"] is not seen["loop_thread"]
