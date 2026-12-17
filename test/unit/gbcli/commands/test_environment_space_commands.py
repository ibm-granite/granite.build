# SPDX-License-Identifier: Apache-2.0

"""``gb environment create/remove/list/describe`` with gbserver mocked."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner

import gbcli.services.service_environment as service
from gbcli.commands.command_environment import cli as environment_cli
from gbcli.utils.gbserver_errors import GBServerHTTPError

_ENV = "name: e\ntype: bash\nconfig: {}\n"
_CHANGE = {
    "path": "a/b",
    "uri": "space://environments/a/b",
    "replaced": False,
    "dry_run": False,
    "warnings": ["environment 'a/b' overrides the one inherited from base:0"],
}


@pytest.fixture
def server():
    """Mock the space lookup, the token and the four gbserver calls."""
    with (
        patch.object(service, "resolve_space", return_value={"name": "sp"}),
        patch("gbcli.commands.command_environment.get_user_token", return_value="tok"),
        patch(
            "gbcli.commands.command_environment.cli_config",
            return_value=SimpleNamespace(has_github=False),
        ),
        patch.object(service, "put_space_environment", return_value=_CHANGE) as put,
        patch.object(
            service, "delete_space_environment", return_value=_CHANGE
        ) as delete,
        patch.object(service, "list_space_environments") as lister,
        patch.object(service, "get_space_environment") as getter,
    ):
        yield {"put": put, "delete": delete, "list": lister, "get": getter}


def _run(*args, input=None):
    return CliRunner(mix_stderr=False).invoke(environment_cli, list(args), input=input)


def _env_file(tmp_path: Path, text: str = _ENV) -> str:
    path = tmp_path / "anything.yml"
    path.write_text(text)
    return str(path)


def test_create_uploads_file_and_reports(server, tmp_path):
    result = _run(
        "create", "-f", _env_file(tmp_path), "--path", "space://environments/a/b/"
    )
    assert result.exit_code == 0, result.stderr
    server["put"].assert_called_once_with("tok", "sp", "a/b", _ENV, False, False)
    assert "created space://environments/a/b" in result.stdout
    assert "overrides" in result.stderr


def test_create_validates_locally_before_calling_server(server, tmp_path):
    result = _run("create", "-f", _env_file(tmp_path, "name: x\n"), "--path", "a")
    assert result.exit_code == 1
    assert "not a valid environment" in result.stderr
    server["put"].assert_not_called()


def test_create_reports_server_refusal(server, tmp_path):
    server["put"].side_effect = GBServerHTTPError(409, "environment 'a' already exists")
    result = _run(
        "create", "-f", _env_file(tmp_path), "--path", "a", "--force", "--dry-run"
    )
    assert result.exit_code == 1
    assert "409" in result.stderr and "already exists" in result.stderr
    server["put"].assert_called_once_with("tok", "sp", "a", _ENV, True, True)


def test_create_json(server, tmp_path):
    result = _run(
        "create", "-f", _env_file(tmp_path), "--path", "a/b", "--format", "json"
    )
    assert json.loads(result.stdout) == _CHANGE


def test_remove_asks_for_confirmation(server):
    result = _run("remove", "--path", "a/b", input="n\n")
    assert result.exit_code == 1
    server["delete"].assert_not_called()
    result = _run("remove", "--path", "a/b", "--yes", "--recursive")
    assert result.exit_code == 0, result.stderr
    server["delete"].assert_called_once_with("tok", "sp", "a/b", True, False)
    assert "removed space://environments/a/b" in result.stdout


def test_remove_dry_run_needs_no_confirmation(server):
    server["delete"].return_value = dict(_CHANGE, dry_run=True, warnings=[])
    result = _run("remove", "--path", "a/b", "--dry-run")
    assert result.exit_code == 0, result.stderr
    assert "dry run" in result.stdout


def test_list_table_and_inherited_columns(server):
    server["list"].return_value = {
        "environments": [
            {
                "path": "a/b",
                "name": "e",
                "type": "bash",
                "subtype": None,
                "source": "space",
                "shadowed": False,
            },
            {
                "path": "a/b",
                "name": "x",
                "type": "docker",
                "subtype": None,
                "source": "base:0",
                "shadowed": True,
            },
        ],
        "unscanned_base_uris": ["git+ssh://git@example.com/o/r.git"],
    }
    result = _run("list", "--all")
    assert result.exit_code == 0, result.stderr
    server["list"].assert_called_once_with("tok", "sp", True)
    assert (
        "SOURCE" in result.stdout
        and "base:0" in result.stdout
        and "yes" in result.stdout
    )
    assert "not scanned" in result.stderr


def test_describe_prints_content(server):
    server["get"].return_value = {"path": "a/b", "source": "base:0", "content": _ENV}
    result = _run("describe", "--path", "a/b")
    assert result.exit_code == 0, result.stderr
    assert result.stdout == _ENV
    assert "base:0" in result.stderr


def test_unknown_space(server, tmp_path):
    with patch.object(service, "resolve_space", return_value=None):
        result = _run("list", "--space", "nope")
    assert result.exit_code == 1
    assert "'nope' not found" in result.stderr


def test_generate_create_writes_then_uploads(server, tmp_path):
    out = tmp_path / "environment.yaml"
    result = _run(
        "generate",
        "-f",
        _env_file(tmp_path),
        "-o",
        str(out),
        "--create",
        "--path",
        "a/b",
    )
    assert result.exit_code == 0, result.stderr
    assert out.read_text() == _ENV
    server["put"].assert_called_once_with("tok", "sp", "a/b", _ENV, False, False)


def test_generate_create_needs_output_and_path(server, tmp_path):
    result = _run("generate", "-f", _env_file(tmp_path), "--create", "--path", "a")
    assert result.exit_code == 1
    assert "--output" in result.stderr
    server["put"].assert_not_called()


def test_generate_create_only_options_need_create(server, tmp_path):
    out = tmp_path / "environment.yaml"
    result = _run("generate", "-f", _env_file(tmp_path), "-o", str(out), "--path", "a")
    assert result.exit_code == 1
    assert "--path: only used with --create" in result.stderr
    assert not out.exists()


def test_create_non_utf8_file_is_a_clean_error(server, tmp_path):
    path = tmp_path / "latin1.yaml"
    path.write_bytes("name: caf\xe9\n".encode("latin-1"))
    result = _run("create", "-f", str(path), "--path", "a")
    assert result.exit_code == 1
    assert "not UTF-8" in result.stderr
    server["put"].assert_not_called()
