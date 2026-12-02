# SPDX-License-Identifier: Apache-2.0

"""``gb environment generate``: render and validate an environment.yaml offline."""

import json
import os
import stat
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from gbcli.cli import gbcli
from gbcli.commands.command_environment import cli as environment_cli
from gbcli.services.service_environment import environment_generate
from gbserver.types.environmentconfig import EnvironmentConfig

_TEMPLATE = "name: $${ENV_NAME}\ntype: bash\nconfig:\n  region: $${REGION}\n"


def _template(tmp_path: Path, text: str = _TEMPLATE, base: str = "") -> str:
    path = tmp_path / "my-template.yaml"
    path.write_text(text, encoding="utf-8")
    if base:
        (tmp_path / "environment-parameters.yaml").write_text(base, encoding="utf-8")
    return str(path)


def _invoke(*args):
    return CliRunner(mix_stderr=False).invoke(environment_cli, ["generate", *args])


def test_generate_to_stdout_uses_base_layer(tmp_path):
    tmpl = _template(tmp_path, base="ENV_NAME: from-base\nREGION: r0\n")
    result = _invoke("-f", tmpl, "--param", "REGION=us-east-1")
    assert result.exit_code == 0, result.output
    doc = yaml.safe_load(result.stdout)
    assert doc == {
        "name": "from-base",
        "type": "bash",
        "config": {"region": "us-east-1"},
    }


def test_generate_param_file_layers_over_base(tmp_path):
    tmpl = _template(tmp_path, base="ENV_NAME: from-base\nREGION: r0\n")
    layer = tmp_path / "site.yaml"
    layer.write_text("REGION: from-layer\n")
    result = _invoke("-t", tmpl, "--param-file", str(layer))
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(result.stdout)["config"]["region"] == "from-layer"


def test_generate_writes_output_owner_only(tmp_path):
    tmpl = _template(tmp_path)
    out = tmp_path / "environment.yaml"
    args = ["-f", tmpl, "--param", "ENV_NAME=e", "--param", "REGION=r"]
    result = _invoke(*args, "-o", str(out))
    assert result.exit_code == 0, result.output
    assert "wrote" in result.stderr
    assert stat.S_IMODE(os.stat(out).st_mode) == 0o600
    assert _invoke(*args, "-o", str(out)).exit_code == 1
    assert _invoke(*args, "-o", str(out), "--overwrite").exit_code == 0


def test_generate_missing_params_fail_and_name_them(tmp_path):
    result = _invoke("-f", _template(tmp_path))
    assert result.exit_code == 1
    assert "ENV_NAME, REGION" in result.stderr
    assert result.stdout == ""


def test_generate_rejects_invalid_environment(tmp_path):
    tmpl = _template(tmp_path, text="name: n\nconfig: {}\n")
    result = _invoke("-f", tmpl)
    assert result.exit_code == 1
    assert "not a valid environment" in result.stderr


def test_generate_json_format(tmp_path):
    tmpl = _template(tmp_path, base="ENV_NAME: e\nREGION: r\n")
    result = _invoke("-f", tmpl, "--format", "json")
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert yaml.safe_load(payload["environment"])["name"] == "e"


def test_env_alias_resolves_to_environment_group(tmp_path):
    tmpl = _template(tmp_path, base="ENV_NAME: e\nREGION: r\n")
    result = CliRunner().invoke(gbcli, ["env", "generate", "-f", tmpl])
    assert result.exit_code == 0, result.output
    assert "name: e" in result.stdout


_REPO = Path(__file__).resolve().parents[4]
_SLURM_TEMPLATE = _REPO / "recipes" / "environments" / "skypilot-slurm.template.yaml"


@pytest.mark.parametrize(
    "site",
    [
        "recipes/distill/site.example.yaml",
        "recipes/granite-switch/skypilot/slurm/answerability-lora/site.example.yaml",
    ],
)
def test_generate_renders_the_shared_slurm_template(site):
    # The SLURM recipes' template (loops over lists, optional EVAL_* settings
    # under `| default`) with each shipped site file, which also holds keys the
    # template does not use: the same input scripts/render_env_template.py takes.
    text = environment_generate(str(_SLURM_TEMPLATE), [str(_REPO / site)])
    EnvironmentConfig.model_validate(yaml.safe_load(text))
