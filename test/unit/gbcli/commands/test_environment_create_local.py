# SPDX-License-Identifier: Apache-2.0

"""``gb environment create --local``: into the GB home's assets, with no server;
and the --local / --remote / --space target flags shared with render-templates."""

import json
import os
import stat
from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

import gbcli.services.service_environment as service
from gbcli.commands.command_environment import cli as environment_cli

_ENV = "name: e\ntype: bash\nconfig: {}\n"


@pytest.fixture(name="home")
def _home(tmp_path, monkeypatch):
    """A temp GB home; any gbserver call fails the test."""
    home = tmp_path / "gbhome"
    monkeypatch.setenv("GB_HOME_DIR", str(home))
    with patch.object(service, "put_space_environment") as put:
        yield home
    put.assert_not_called()


def _run(*args):
    return CliRunner(mix_stderr=False).invoke(environment_cli, list(args))


def _file(tmp_path: Path, text: str = _ENV, name: str = "env.yaml") -> str:
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def _dest(home: Path, env_path: str) -> Path:
    return (
        home / "configurations/assets/home/environments" / env_path / "environment.yaml"
    )


def test_local_create_writes_the_gb_home_owner_only(home, tmp_path):
    result = _run("create", "--local", "-f", _file(tmp_path), "--path", "a/b")
    assert result.exit_code == 0, result.stderr
    assert "space://home/environments/a/b" in result.stdout
    dest = _dest(home, "a/b")
    assert dest.read_text() == _ENV
    assert stat.S_IMODE(os.stat(dest).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(dest.parent).st_mode) == 0o700


def test_local_create_refuses_a_used_path_unless_force(home, tmp_path):
    args = ["create", "--local", "-f", _file(tmp_path), "--path", "a"]
    assert _run(*args).exit_code == 0
    result = _run(*args)
    assert result.exit_code == 1
    assert "already exists" in result.stderr
    replaced = _run(*args, "--force", "--format", "json")
    assert replaced.exit_code == 0, replaced.stderr
    assert json.loads(replaced.stdout)["replaced"] is True


def test_local_create_refuses_a_duplicate_name_and_nesting(home, tmp_path):
    assert (
        _run("create", "--local", "-f", _file(tmp_path), "--path", "a").exit_code == 0
    )
    dup = _run("create", "--local", "-f", _file(tmp_path), "--path", "b")
    assert dup.exit_code == 1 and "already has the name" in dup.stderr
    other = _file(tmp_path, "name: other\ntype: bash\nconfig: {}\n", "o.yaml")
    nested = _run("create", "--local", "-f", other, "--path", "a/inner")
    assert nested.exit_code == 1 and "nests" in nested.stderr


def test_local_create_dry_run_writes_nothing(home, tmp_path):
    result = _run(
        "create", "--local", "-f", _file(tmp_path), "--path", "a", "--dry-run"
    )
    assert result.exit_code == 0, result.stderr
    assert "dry run" in result.stdout
    assert not _dest(home, "a").exists()


def test_local_create_accepts_its_home_uri(home, tmp_path):
    uri = "space://home/environments/x/y"
    result = _run("create", "--local", "-f", _file(tmp_path), "--path", uri)
    assert result.exit_code == 0, result.stderr
    assert _dest(home, "x/y").is_file()


@pytest.mark.parametrize(
    "flags, message",
    [
        ([], "exactly one of --local or --remote"),
        (["--local", "--remote", "--space", "s"], "exactly one of --local or --remote"),
        (["--remote"], "--remote needs --space"),
        (["--local", "--space", "s"], "--space is only used with --remote"),
    ],
)
@pytest.mark.parametrize("command", ["create", "render-templates"])
def test_the_target_flags_must_fit(home, tmp_path, command, flags, message):
    if command == "create":
        args = ["create", "-f", _file(tmp_path), "--path", "a"]
    else:
        args = ["render-templates", "--env-params-dir", str(tmp_path)]
    result = _run(*args, *flags)
    assert result.exit_code == 2
    assert message in result.stderr
