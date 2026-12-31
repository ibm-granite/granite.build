# SPDX-License-Identifier: Apache-2.0

"""The SkyPilot-on-AWS environment template, configurations/templates/environments/skypilot-aws/.

It replaces the committed skypilot/aws environment (#931). It is rendered with its
example parameters, as ``make templated-envs`` renders it from a developer's own, in
each of its forms: plain EC2 (the example), BYO EFS (EFS_FILE_SYSTEM_ID and REGION
set) and BYO EFS through an access point. Each must load as an EnvironmentConfig.
The template and its example parameters must hold no site values, and the example
must give every key the template reads.
"""

import re
from pathlib import Path
from typing import Any, Dict

import pytest
import yaml
from libgbtest.site_template import (
    EXAMPLE_PARAMETERS_FILE,
    TEMPLATE_FILE,
    TEMPLATES_DIR,
    leak_hits,
    render,
    render_templated_env,
    undeclared_keys,
)
from libgbtest.templated_envs import AWS_EC2, AWS_EFS, AWS_EFS_AP, aws_form

from gbserver.types.environmentconfig import EnvironmentConfig

_NAME = "skypilot-aws"
_TEMPLATE = TEMPLATES_DIR / _NAME / TEMPLATE_FILE
_EXAMPLE = TEMPLATES_DIR / _NAME / EXAMPLE_PARAMETERS_FILE
# The auto-queued I/O steps REGION pins (a build can't configure them).
_IO_STEPS = ("hfpull", "hfpush", "s3pull", "s3push")
# The repo's stand-in ids (test/unit/environment/test_shared_fs.py guards real ones).
_EFS = {"REGION": "us-east-1", "EFS_FILE_SYSTEM_ID": "fs-0abc123"}
_AP = {**_EFS, "EFS_ACCESS_POINT_ID": "fsap-0abc123"}
_CREDENTIALS = [
    {
        "profile": "gb-skypilot",
        "aws_access_key_id": "GB_AWS_ACCESS_KEY_ID",
        "aws_secret_access_key": "GB_AWS_SECRET_ACCESS_KEY",
    }
]


def _example() -> Dict[str, Any]:
    """The template's example parameters, parsed."""
    return yaml.safe_load(_EXAMPLE.read_text(encoding="utf-8"))


def _render_with(params: Dict[str, Any], tmp_path: Path) -> Dict[str, Any]:
    """Render the template from ``params``.

    Args:
        params: The parameter values.
        tmp_path: A scratch directory.

    Returns:
        The rendered environment.yaml, parsed.

    Raises:
        AssertionError: The template did not render.
    """
    site = tmp_path / f"{_NAME}.yaml"
    site.write_text(yaml.safe_dump(params), encoding="utf-8")
    out = tmp_path / TEMPLATE_FILE
    proc = render(site, out, template=_TEMPLATE)
    assert proc.returncode == 0, proc.stderr
    return yaml.safe_load(out.read_text(encoding="utf-8"))


def _hf_pull_config(env: Dict[str, Any]) -> Dict[str, Any]:
    """The hf assetstore's pull config in a rendered environment."""
    (hf,) = [
        s for s in env["assetstores"] if s["store_uri"] == "space://assetstores/hf"
    ]
    return hf["pull"][0]["config"]


@pytest.fixture(name="rendered")
def fixture_rendered(tmp_path: Path) -> Dict[str, Any]:
    """The template rendered with its example parameters, as make templated-envs does."""
    out_dir = render_templated_env(_NAME, tmp_path / _NAME)
    return yaml.safe_load((out_dir / TEMPLATE_FILE).read_text(encoding="utf-8"))


def test_example_renders_the_plain_ec2_form(rendered: Dict[str, Any]) -> None:
    """The example is the committed skypilot/aws environment it replaces."""
    cfg = EnvironmentConfig(**rendered)
    assert (cfg.type, cfg.subtype, cfg.name) == (
        "Skypilot",
        "aws",
        _example()["ENV_NAME"],
    )
    assert aws_form(rendered) == AWS_EC2
    assert "variables" not in rendered
    config = rendered["config"]
    assert config["default_cloud"] == "aws"
    assert config["idle_minutes_to_autostop"] == 5
    assert config["retry"] == {"max_retries": 10, "delay_seconds": 1800}
    assert config["aws_credentials"] == _CREDENTIALS
    assert config["cloud_config"] == {
        "workspaces": {"default": {"aws": {"profile": "gb-skypilot"}}}
    }
    for key in ("steps", "shared_workdir", "shared_filesystem"):
        assert key not in config, key
    assert [s["store_uri"] for s in rendered["assetstores"]] == [
        "space://assetstores/s3/",
        "space://assetstores/hf",
    ]
    # Inline, cached on the consuming step's instance: no hfpull step on plain EC2.
    assert _hf_pull_config(rendered) == {"cache_path": "/tmp/hf_cache", "inline": True}


def test_credentials_default_to_the_shipped_names(tmp_path: Path) -> None:
    """A parameter file may leave the credential keys out."""
    params = {k: v for k, v in _example().items() if not k.startswith("AWS_")}
    config = _render_with(params, tmp_path)["config"]
    assert config["aws_credentials"] == _CREDENTIALS
    assert (
        config["cloud_config"]["workspaces"]["default"]["aws"]["profile"]
        == "gb-skypilot"
    )


def test_credential_keys_name_the_profile_and_secrets(tmp_path: Path) -> None:
    """The profile is written and selected under the given name; secrets stay names."""
    params = {
        **_example(),
        "AWS_PROFILE": "my-profile",
        "AWS_ACCESS_KEY_ID_SECRET": "MY_KEY_ID",
        "AWS_SECRET_ACCESS_KEY_SECRET": "MY_SECRET_KEY",
    }
    config = _render_with(params, tmp_path)["config"]
    assert config["aws_credentials"] == [
        {
            "profile": "my-profile",
            "aws_access_key_id": "MY_KEY_ID",
            "aws_secret_access_key": "MY_SECRET_KEY",
        }
    ]
    assert (
        config["cloud_config"]["workspaces"]["default"]["aws"]["profile"]
        == "my-profile"
    )


def test_region_pins_the_io_steps_and_is_a_variable(tmp_path: Path) -> None:
    """REGION alone: the I/O steps launch there, builds read it, hf stays inline."""
    env = _render_with({**_example(), "REGION": "us-west-2"}, tmp_path)
    assert env["variables"] == {"REGION": "us-west-2"}
    steps = env["config"]["steps"]
    assert sorted(steps) == sorted(_IO_STEPS)
    for slug in _IO_STEPS:
        assert steps[slug] == {
            "launcher_config": {"resources": {"infra": "aws/us-west-2"}}
        }, slug
    assert aws_form(env) == AWS_EC2
    assert _hf_pull_config(env)["inline"] is True
    EnvironmentConfig.model_validate(env)


def test_efs_form(tmp_path: Path) -> None:
    """EFS_FILE_SYSTEM_ID + REGION: the mount, the workdir on it, hfpull on EFS."""
    env = _render_with({**_example(), **_EFS}, tmp_path)
    config = env["config"]
    assert aws_form(env) == AWS_EFS
    assert config["shared_workdir"] == "/mnt/gb-shared/gbroot"
    assert config["shared_filesystem"] == {
        "provider": "efs",
        "mount_point": "/mnt/gb-shared",
        "efs": {"file_system_id": "fs-0abc123", "region": "us-east-1", "tls": True},
    }
    # hfpull runs as its own step and caches on the shared workdir.
    assert _hf_pull_config(env) == {}
    assert env["variables"] == {"REGION": "us-east-1"}
    assert sorted(config["steps"]) == sorted(_IO_STEPS)
    cfg = EnvironmentConfig.model_validate(env)
    workdir = cfg.config["shared_workdir"]
    mount = cfg.config["shared_filesystem"]["mount_point"]
    assert workdir == mount or workdir.startswith(mount.rstrip("/") + "/")


def test_efs_mount_keys(tmp_path: Path) -> None:
    """The mount point, workdir and TLS come from their keys."""
    params = {
        **_example(),
        **_EFS,
        "EFS_MOUNT_POINT": "/mnt/efs",
        "SHARED_WORKDIR": "/mnt/efs/runs",
        "EFS_TLS": False,
    }
    config = _render_with(params, tmp_path)["config"]
    assert config["shared_workdir"] == "/mnt/efs/runs"
    assert config["shared_filesystem"]["mount_point"] == "/mnt/efs"
    assert config["shared_filesystem"]["efs"]["tls"] is False


def test_shared_workdir_defaults_below_the_mount_point(tmp_path: Path) -> None:
    """Without SHARED_WORKDIR, the workdir is <EFS_MOUNT_POINT>/gbroot."""
    params = {**_example(), **_EFS, "EFS_MOUNT_POINT": "/mnt/efs"}
    params.pop("SHARED_WORKDIR")
    env = _render_with(params, tmp_path)
    assert env["config"]["shared_workdir"] == "/mnt/efs/gbroot"
    EnvironmentConfig.model_validate(env)


def test_access_point_and_cleanup_zone(tmp_path: Path) -> None:
    """EFS_ACCESS_POINT_ID and EFS_CLEANUP_ZONE land in the efs block."""
    env = _render_with(
        {**_example(), **_AP, "EFS_CLEANUP_ZONE": "us-east-1a"}, tmp_path
    )
    efs = env["config"]["shared_filesystem"]["efs"]
    assert efs["access_point_id"] == "fsap-0abc123"
    assert efs["cleanup_zone"] == "us-east-1a"
    assert aws_form(env) == AWS_EFS_AP
    EnvironmentConfig.model_validate(env)


@pytest.mark.parametrize("region", ["", None], ids=["empty", "null"])
def test_efs_with_an_empty_region_is_refused(tmp_path: Path, region: Any) -> None:
    """An EFS id with REGION "" or null (a blank ``REGION:``) renders, but does not load."""
    params = {**_example(), "EFS_FILE_SYSTEM_ID": "fs-0abc123", "REGION": region}
    env = _render_with(params, tmp_path)
    assert env["config"]["shared_filesystem"]["efs"]["region"] == ""
    with pytest.raises(ValueError, match="region"):
        EnvironmentConfig.model_validate(env)


def test_efs_without_a_region_key_is_a_render_error(tmp_path: Path) -> None:
    """An EFS id and no REGION key at all fails the render (exit 2), naming REGION."""
    params = {k: v for k, v in {**_example(), **_EFS}.items() if k != "REGION"}
    site = tmp_path / f"{_NAME}.yaml"
    site.write_text(yaml.safe_dump(params), encoding="utf-8")
    proc = render(site, tmp_path / TEMPLATE_FILE, template=_TEMPLATE)
    assert proc.returncode == 2, proc.stderr
    assert "REGION" in proc.stderr


def test_free_text_values_stay_strings(tmp_path: Path) -> None:
    """Values YAML would retype, or that hold YAML syntax, render as the same string."""
    params = {
        **_example(),
        "ENV_NAME": "0123",
        "AWS_PROFILE": "on",
        "AWS_ACCESS_KEY_ID_SECRET": "a: b #c",
    }
    env = _render_with(params, tmp_path)
    assert env["name"] == "0123"
    assert env["config"]["aws_credentials"][0]["profile"] == "on"
    assert env["config"]["aws_credentials"][0]["aws_access_key_id"] == "a: b #c"


def test_example_gives_every_key() -> None:
    """The example parameters name exactly the keys the template reads."""
    assert set(_example()) == undeclared_keys(_TEMPLATE)


def test_no_site_values() -> None:
    """Neither the template nor its example parameters name a real site or EFS."""
    assert not leak_hits([_TEMPLATE, _EXAMPLE])
    for path in (_TEMPLATE, _EXAMPLE):
        ids = set(
            re.findall(r"\b(?:fs|fsap)-[0-9a-f]+\b", path.read_text(encoding="utf-8"))
        )
        assert ids <= {"fs-0abc123", "fsap-0abc123"}, (path, ids)
