# SPDX-License-Identifier: Apache-2.0

"""scripts/setup-templated-envs.sh: --hf-enterprise-org reaches the home space.

The script renders every template that has a parameter file into
$GB_HOME/local-space/overlay/home/environments/<name>/ (via setup-local-space.sh);
these tests render the skypilot-slurm template from its example parameters into a
temporary GB home.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from libgbtest.site_template import EXAMPLE_PARAMETERS_FILE, REPO_ROOT, SLURM_TEMPLATE

_SCRIPT = REPO_ROOT / "scripts" / "setup-templated-envs.sh"


def _run(tmp_path: Path, *args: str) -> subprocess.CompletedProcess:
    params = tmp_path / "params"
    params.mkdir(exist_ok=True)
    shutil.copy(
        SLURM_TEMPLATE.parent / EXAMPLE_PARAMETERS_FILE, params / "skypilot-slurm.yaml"
    )
    return subprocess.run(
        ["bash", str(_SCRIPT), "--env-params-dir", str(params), *args],
        capture_output=True,
        text=True,
        check=False,
        env={
            **os.environ,
            "GB_PYTHON": sys.executable,
            "GB_HOME_DIR": str(tmp_path / "gbhome"),
            "GB_ENVIRONMENT": "STANDALONE",
        },
    )


def _overlay(tmp_path: Path) -> Path:
    return tmp_path / "gbhome" / "local-space" / "overlay"


def test_hf_enterprise_orgs_reach_the_home_space_hf_store(tmp_path):
    proc = _run(
        tmp_path, "--hf-enterprise-org", "org-a", "--hf-enterprise-org", "org-b"
    )
    assert proc.returncode == 0, proc.stderr
    env = _overlay(tmp_path) / "home/environments/skypilot-slurm/environment.yaml"
    assert yaml.safe_load(env.read_text(encoding="utf-8"))["type"] == "Skypilot"
    store = yaml.safe_load(
        (_overlay(tmp_path) / "assetstores/hf/store.yaml").read_text(encoding="utf-8")
    )
    orgs = store["config"]["enterprise_organizations"]
    assert {"org-a", "org-b"} <= set(orgs), orgs


def test_without_the_flag_no_hf_store_is_written(tmp_path):
    proc = _run(tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert not (_overlay(tmp_path) / "assetstores").exists()


@pytest.mark.parametrize("org", ["my org", "-"])
def test_a_bad_org_fails_the_render(tmp_path, org):
    proc = _run(tmp_path, "--hf-enterprise-org", org)
    assert proc.returncode != 0
    assert "could not render" in proc.stderr
