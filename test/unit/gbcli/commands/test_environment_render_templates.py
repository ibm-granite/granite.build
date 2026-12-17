# SPDX-License-Identifier: Apache-2.0

"""``gb environment render-templates``: every template with a parameter file,
rendered and created --local (the GB home's assets) or --remote (one space)."""

import json
import os
import shutil
import stat
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from click.testing import CliRunner

import gbcli.services.service_environment as service
from gbcli.commands.command_environment import cli as environment_cli
from gbcli.services.service_environment_templates import default_templates_dir
from gbcli.utils.gbserver_errors import GBServerHTTPError

_TEMPLATE = "name: $${NAME}\ntype: bash\nconfig:\n  where: $${WHERE}\n"


def _run(*args):
    return CliRunner(mix_stderr=False).invoke(environment_cli, list(args))


@pytest.fixture(name="layout")
def _layout(tmp_path, monkeypatch):
    """Templates a (with steps/ and an example) and b, params for a and a stray, a GB home."""
    templates, params, home = tmp_path / "t", tmp_path / "p", tmp_path / "home"
    for name in ("a", "b"):
        (templates / name).mkdir(parents=True)
        (templates / name / "environment.yaml").write_text(_TEMPLATE)
        (templates / name / "example-parameters.yaml").write_text("NAME: x\n")
    (templates / "a" / "steps" / "s").mkdir(parents=True)
    (templates / "a" / "steps" / "s" / "step.yaml").write_text("name: s\n")
    params.mkdir()
    (params / "a.yaml").write_text("NAME: env-a\nWHERE: here\n")
    (params / "stray.yaml").write_text("NAME: z\n")
    monkeypatch.setenv("GB_HOME_DIR", str(home))
    return SimpleNamespace(templates=templates, params=params, home=home)


def _envs(home: Path) -> Path:
    return home / "configurations/assets/home/environments"


def _local(layout, *extra):
    return _run(
        "render-templates",
        "--local",
        "--env-params-dir",
        str(layout.params),
        "--templates-dir",
        str(layout.templates),
        *extra,
    )


def test_local_renders_matched_templates_and_reports_the_rest(layout):
    result = _local(layout)
    assert result.exit_code == 0, result.stderr
    assert "space://home/environments/a" in result.stdout
    dest = _envs(layout.home) / "a"
    assert "where: here" in (dest / "environment.yaml").read_text()
    assert stat.S_IMODE(os.stat(dest / "environment.yaml").st_mode) == 0o600
    assert (dest / "steps/s/step.yaml").is_file()
    assert not (dest / "example-parameters.yaml").exists()
    assert not (_envs(layout.home) / "b").exists()
    assert "skipped b" in result.stderr
    assert "stray.yaml matches no template" in result.stderr


def test_local_re_run_replaces(layout):
    assert _local(layout).exit_code == 0
    (layout.params / "a.yaml").write_text("NAME: env-a\nWHERE: there\n")
    assert _local(layout).exit_code == 0
    assert "where: there" in (_envs(layout.home) / "a/environment.yaml").read_text()


def test_nothing_matched_fails(layout):
    for p in layout.params.glob("a.yaml"):
        p.unlink()
    result = _local(layout)
    assert result.exit_code == 1
    assert "no parameter file" in result.stderr


def test_a_template_that_does_not_render_writes_nothing(layout):
    (layout.params / "b.yaml").write_text("NAME: env-b\n")  # no WHERE
    result = _local(layout)
    assert result.exit_code == 1
    assert "WHERE" in result.stderr
    assert not _envs(layout.home).exists()


def test_local_dry_run_writes_nothing(layout):
    result = _local(layout, "--dry-run")
    assert result.exit_code == 0, result.stderr
    assert "would be created" in result.stderr
    assert not _envs(layout.home).exists()


def test_local_warns_about_the_old_home_layout(layout):
    (layout.home / "local-space" / "overlay").mkdir(parents=True)
    result = _local(layout)
    assert result.exit_code == 0, result.stderr
    assert "old layout" in result.stderr


def test_the_shipped_templates_render_from_their_examples(tmp_path, monkeypatch):
    monkeypatch.setenv("GB_HOME_DIR", str(tmp_path / "home"))
    params = tmp_path / "params"
    params.mkdir()
    shipped = sorted(
        p.parent for p in default_templates_dir().glob("*/environment.yaml")
    )
    assert "skypilot-slurm" in [d.name for d in shipped]
    for d in shipped:
        shutil.copy(d / "example-parameters.yaml", params / f"{d.name}.yaml")
    result = _run("render-templates", "--local", "--env-params-dir", str(params))
    assert result.exit_code == 0, result.stderr
    for d in shipped:
        assert f"space://home/environments/{d.name}" in result.stdout


@pytest.fixture(name="server")
def _server():
    """A mocked gbserver: space lookup, token, context, and the PUT."""
    change = lambda name: {  # noqa: E731
        "path": name,
        "uri": f"space://environments/{name}",
        "replaced": False,
        "dry_run": False,
        "warnings": [],
    }
    with (
        patch.object(service, "resolve_space", return_value={"name": "ibm"}),
        patch("gbcli.commands.command_environment.get_user_token", return_value="tok"),
        patch(
            "gbcli.commands.command_environment.cli_config",
            return_value=SimpleNamespace(has_github=False),
        ),
        patch(
            "gbcli.commands.command_environment.active_context",
            return_value=SimpleNamespace(name="staging"),
        ),
        patch.object(
            service,
            "put_space_environment",
            side_effect=lambda tok, sp, name, content, force, dry: change(name),
        ) as put,
    ):
        yield put


def _remote(layout, *extra):
    return _run(
        "render-templates",
        "--remote",
        "--space",
        "ibm",
        "--env-params-dir",
        str(layout.params),
        "--templates-dir",
        str(layout.templates),
        *extra,
    )


def test_remote_creates_each_match_with_force(layout, server):
    result = _remote(layout)
    assert result.exit_code == 0, result.stderr
    (call,) = server.call_args_list
    tok, space, name, content, force, dry_run = call.args
    assert (tok, space, name, force, dry_run) == ("tok", "ibm", "a", True, False)
    assert "where: here" in content
    assert "space 'ibm' on context 'staging'" in result.stderr
    assert "space://environments/a" in result.stdout
    assert "not uploaded" in result.stderr and "steps" in result.stderr
    assert not _envs(layout.home).exists()


def test_remote_dry_run_passes_through(layout, server):
    assert _remote(layout, "--dry-run").exit_code == 0
    assert server.call_args.args[5] is True


def test_remote_names_the_space_variable(layout, server):
    (layout.templates / "a").rename(layout.templates / "skypilot-slurm")
    (layout.params / "a.yaml").rename(layout.params / "skypilot-slurm.yaml")
    result = _remote(layout, "--format", "json")
    assert result.exit_code == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["space_variables"] == [
        "SKYPILOT_SLURM_ENVIRONMENT_URI: space://environments/skypilot-slurm"
    ]


def test_remote_failure_names_what_was_created(layout, server):
    (layout.params / "b.yaml").write_text("NAME: env-b\nWHERE: x\n")
    calls = []

    def put(tok, sp, name, content, force, dry):
        calls.append(name)
        if name == "b":
            raise GBServerHTTPError(
                400, "environments in git-backed spaces must be committed"
            )
        return {"path": name, "uri": f"space://environments/{name}", "warnings": []}

    server.side_effect = put
    result = _remote(layout)
    assert result.exit_code == 1
    assert calls == ["a", "b"]
    assert "b:" in result.stderr and "git-backed" in result.stderr
    assert "already created: a" in result.stderr
