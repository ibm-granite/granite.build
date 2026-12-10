#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

import logging
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from gbserver.types.environmentconfig import ClusterSshConfigs, EnvironmentConfig


def _sf():
    return {
        "provider": "efs",
        "mount_point": "/mnt/gb-shared",
        "efs": {"file_system_id": "fs-1", "region": "us-east-1"},
    }


def _aws_env(config):
    return {
        "name": "e",
        "type": "Skypilot",
        "subtype": "aws",
        "config": config,
        "assetstores": [],
    }


_SF = {
    "provider": "efs",
    "mount_point": "/mnt/gb-shared",
    "efs": {"file_system_id": "fs-0abc123", "region": "us-east-1"},
}


# --- Task 8: multi-mount shared_filesystem gate + workdir-mount selection (#404) ---


def _cfg(**over):
    base = {
        "default_cloud": "aws",
        "shared_filesystem": [
            {
                "provider": "efs",
                "mount_point": "/mnt/a",
                "efs": {"file_system_id": "fs-a", "region": "us-east-1"},
            },
            {
                "provider": "efs",
                "mount_point": "/mnt/b",
                "efs": {"provision": "ephemeral", "region": "us-east-1"},
            },
        ],
        "shared_workdir": "/mnt/a/work",
    }
    base.update(over)
    return base


def _mk(cfg):
    return EnvironmentConfig(name="e", type="Skypilot", subtype="aws", config=cfg)


def test_gate_accepts_multi_mount_list():
    _mk(_cfg())  # no raise


def test_gate_accepts_lone_object_backcompat():
    cfg = {
        "default_cloud": "aws",
        "shared_workdir": "/mnt/a/work",
        "shared_filesystem": {
            "provider": "efs",
            "mount_point": "/mnt/a",
            "efs": {"file_system_id": "fs-a", "region": "us-east-1"},
        },
    }
    _mk(cfg)


def test_gate_rejects_workdir_under_no_mount():
    with pytest.raises(
        ValueError, match="under .*mount_point|no shared_filesystem mount"
    ):
        _mk(_cfg(shared_workdir="/mnt/z/work"))


def test_gate_rejects_nested_mounts():
    with pytest.raises(ValueError, match="nested"):
        _mk(
            _cfg(
                shared_filesystem=[
                    {
                        "provider": "efs",
                        "mount_point": "/mnt/a",
                        "efs": {"file_system_id": "fs-a", "region": "us-east-1"},
                    },
                    {
                        "provider": "efs",
                        "mount_point": "/mnt/a/b",
                        "efs": {"file_system_id": "fs-b", "region": "us-east-1"},
                    },
                ]
            )
        )


def test_gate_still_requires_skypilot_aws():
    with pytest.raises(ValueError, match="Skypilot/aws"):
        EnvironmentConfig(name="e", type="K8s", subtype=None, config=_cfg())


def test_shared_filesystem_allowed_on_skypilot_aws():
    cfg = EnvironmentConfig.model_validate(
        {
            "name": "e",
            "type": "Skypilot",
            "subtype": "aws",
            "config": {
                "default_cloud": "aws",
                "shared_workdir": "/mnt/gb-shared/gbroot",
                "shared_filesystem": _sf(),
            },
        }
    )
    assert cfg.config["shared_filesystem"]["mount_point"] == "/mnt/gb-shared"


def test_shared_filesystem_requires_shared_workdir():
    cfg = {"default_cloud": "aws", "shared_filesystem": _SF}
    with pytest.raises(ValidationError, match="requires 'shared_workdir'"):
        EnvironmentConfig.model_validate(_aws_env(cfg))


def test_shared_workdir_must_be_under_mount_point():
    cfg = {
        "default_cloud": "aws",
        "shared_workdir": "/somewhere/else",
        "shared_filesystem": _SF,
    }
    with pytest.raises(
        ValidationError, match="not under any shared_filesystem mount_point"
    ):
        EnvironmentConfig.model_validate(_aws_env(cfg))


def test_shared_workdir_must_be_absolute():
    cfg = {
        "default_cloud": "aws",
        "shared_workdir": "gbroot",
        "shared_filesystem": _SF,
    }
    with pytest.raises(ValidationError, match="must be absolute"):
        EnvironmentConfig.model_validate(_aws_env(cfg))


def test_valid_shared_filesystem_with_workdir_subdir():
    cfg = {
        "default_cloud": "aws",
        "shared_workdir": "/mnt/gb-shared/gbroot",
        "shared_filesystem": _SF,
    }
    env = EnvironmentConfig.model_validate(_aws_env(cfg))
    assert (env.config or {}).get("shared_workdir") == "/mnt/gb-shared/gbroot"


def test_shared_workdir_may_equal_mount_point():
    cfg = {
        "default_cloud": "aws",
        "shared_workdir": "/mnt/gb-shared",
        "shared_filesystem": _SF,
    }
    EnvironmentConfig.model_validate(_aws_env(cfg))  # no raise


def test_legacy_shared_workdir_alone_still_valid():
    env = EnvironmentConfig.model_validate(
        {
            "name": "e",
            "type": "Skypilot",
            "subtype": "slurm",
            "config": {"shared_workdir": "/shared"},
            "assetstores": [],
        }
    )
    assert (env.config or {}).get("shared_workdir") == "/shared"


def test_committed_fixture_env_validates():
    p = (
        Path(__file__).parents[3]
        / "test-data/integration/standalone/buildrunner/skypilot_aws/shared-fs/space"
        / "environments/skypilot/aws-shared-fs/environment.yaml"
    )
    data = yaml.safe_load(p.read_text(encoding="utf-8"))
    env = EnvironmentConfig.model_validate(data)
    wd = (env.config or {}).get("shared_workdir")
    mp = env.config["shared_filesystem"]["mount_point"]
    assert wd and (wd == mp or wd.startswith(mp.rstrip("/") + "/"))


def test_shared_filesystem_rejected_off_aws():
    with pytest.raises(ValueError, match="only supported on a Skypilot/aws"):
        EnvironmentConfig.model_validate(
            {"name": "e", "type": "K8s", "config": {"shared_filesystem": _sf()}}
        )


def test_shared_filesystem_rejected_when_default_cloud_not_aws():
    # subtype gate passes but default_cloud (what mount/teardown actually key on)
    # is non-aws -> reject at load rather than mounting/tearing down on k8s.
    with pytest.raises(ValueError, match="requires 'default_cloud: aws'"):
        EnvironmentConfig.model_validate(
            {
                "name": "e",
                "type": "Skypilot",
                "subtype": "aws",
                "config": {
                    "default_cloud": "kubernetes",
                    "shared_workdir": "/mnt/gb-shared/gbroot",
                    "shared_filesystem": _sf(),
                },
            }
        )


def test_shared_filesystem_rejected_when_default_cloud_unset():
    # Unset default_cloud => skypilot _get_cloud() falls back to k8s, so the
    # gate must reject it too (not just an explicit non-aws value).
    with pytest.raises(ValueError, match="requires 'default_cloud: aws'"):
        EnvironmentConfig.model_validate(
            {
                "name": "e",
                "type": "Skypilot",
                "subtype": "aws",
                "config": {
                    "shared_workdir": "/mnt/gb-shared/gbroot",
                    "shared_filesystem": _sf(),
                },
            }
        )


def test_hf_inline_coexist_warns(caplog):
    with caplog.at_level(logging.WARNING):
        EnvironmentConfig.model_validate(
            {
                "name": "e",
                "type": "Skypilot",
                "subtype": "aws",
                "config": {
                    "default_cloud": "aws",
                    "shared_workdir": "/mnt/gb-shared/gbroot",
                    "shared_filesystem": _sf(),
                },
                "assetstores": [
                    {
                        "store_uri": "space://assetstores/hf",
                        "pull": [
                            {
                                "mode": "default",
                                "config": {
                                    "inline": True,
                                    "cache_path": "/tmp/hf_cache",
                                },
                            }
                        ],
                    }
                ],
            }
        )
    assert "will not cache to the shared filesystem" in caplog.text


def test_hf_local_cache_path_coexist_warns(caplog):
    with caplog.at_level(logging.WARNING):
        EnvironmentConfig.model_validate(
            {
                "name": "e",
                "type": "Skypilot",
                "subtype": "aws",
                "config": {
                    "default_cloud": "aws",
                    "shared_workdir": "/mnt/gb-shared/gbroot",
                    "shared_filesystem": _sf(),
                },
                "assetstores": [
                    {
                        "store_uri": "space://assetstores/hf",
                        "pull": [
                            {
                                "mode": "default",
                                "config": {
                                    "cache_path": "/tmp/hf_cache",
                                },
                            }
                        ],
                    }
                ],
            }
        )
    assert "will not cache to the shared filesystem" in caplog.text


def test_hf_cache_path_under_mount_point_no_warn(caplog):
    with caplog.at_level(logging.WARNING):
        EnvironmentConfig.model_validate(
            {
                "name": "e",
                "type": "Skypilot",
                "subtype": "aws",
                "config": {
                    "default_cloud": "aws",
                    "shared_workdir": "/mnt/gb-shared/gbroot",
                    "shared_filesystem": _sf(),
                },
                "assetstores": [
                    {
                        "store_uri": "space://assetstores/hf",
                        "pull": [
                            {
                                "mode": "default",
                                "config": {
                                    "cache_path": "/mnt/gb-shared/hf_cache",
                                },
                            }
                        ],
                    }
                ],
            }
        )
    assert "will not cache to the shared filesystem" not in caplog.text


def test_hf_cache_path_sibling_prefix_still_warns(caplog):
    """Boundary-safe under-mount check (PR #422 review): a cache_path that merely
    shares a string prefix with the mount (e.g. /mnt/gb-shared-data vs mount
    /mnt/gb-shared) is NOT on the shared filesystem, so the local-cache warning
    must still fire -- a bare startswith would wrongly suppress it."""
    with caplog.at_level(logging.WARNING):
        EnvironmentConfig.model_validate(
            {
                "name": "e",
                "type": "Skypilot",
                "subtype": "aws",
                "config": {
                    "default_cloud": "aws",
                    "shared_workdir": "/mnt/gb-shared/gbroot",
                    "shared_filesystem": _sf(),
                },
                "assetstores": [
                    {
                        "store_uri": "space://assetstores/hf",
                        "pull": [
                            {
                                "mode": "default",
                                "config": {"cache_path": "/mnt/gb-shared-data/hf"},
                            }
                        ],
                    }
                ],
            }
        )
    assert "will not cache to the shared filesystem" in caplog.text


# --- #396: BYO EFS access_point_id through EnvironmentConfig ---


def _ap_env(efs):
    return _aws_env(
        {
            "default_cloud": "aws",
            "shared_workdir": "/mnt/gb-shared/gbroot",
            "shared_filesystem": {
                "provider": "efs",
                "mount_point": "/mnt/gb-shared",
                "efs": efs,
            },
        }
    )


def test_access_point_byo_env_round_trips_id():
    from gbserver.environment.shared_fs.config import parse_shared_filesystems

    env = EnvironmentConfig.model_validate(
        _ap_env(
            {
                "file_system_id": "fs-0abc123",
                "region": "us-east-1",
                "access_point_id": "fsap-0abc123",
            }
        )
    )
    sf = (env.config or {})["shared_filesystem"]
    assert sf["efs"]["access_point_id"] == "fsap-0abc123"
    (mount,) = parse_shared_filesystems(sf)
    assert mount.efs is not None and mount.efs.access_point_id == "fsap-0abc123"


def test_access_point_env_rejected_for_ephemeral():
    with pytest.raises(ValidationError, match="access_point_id.*ephemeral"):
        EnvironmentConfig.model_validate(
            _ap_env(
                {
                    "provision": "ephemeral",
                    "region": "us-east-1",
                    "access_point_id": "fsap-0abc123",
                }
            )
        )


def test_access_point_env_rejected_with_tls_false():
    with pytest.raises(ValidationError, match="requires tls"):
        EnvironmentConfig.model_validate(
            _ap_env(
                {
                    "file_system_id": "fs-0abc123",
                    "region": "us-east-1",
                    "access_point_id": "fsap-0abc123",
                    "tls": False,
                }
            )
        )


def test_cluster_ssh_identity_step_cert_rejects_non_bool():
    # A quoted "no" is a truthy non-empty string: it would ENABLE the
    # step-cert check instead of disabling it. Same for "0"/1-style values —
    # only a real YAML boolean (or unset) is meaningful.
    for bad in ("no", "false", "0", "yes", 1):
        with pytest.raises(ValidationError, match="IdentityStepCert"):
            ClusterSshConfigs.model_validate(
                {"slurm": [{"Host": "mycluster", "IdentityStepCert": bad}]}
            )


def test_cluster_ssh_lsf_hosts_are_ignored(caplog):
    """An ``lsf`` section is dropped, not validated."""
    ssh = ClusterSshConfigs.model_validate(
        {"lsf": [{"Host": "mycluster", "IdentityStepCert": "no"}]}
    )
    assert not hasattr(ssh, "lsf")
    assert "cluster_ssh_configs.lsf is ignored" in caplog.text


def test_cluster_ssh_identity_step_cert_accepts_bool_or_unset():
    for good in (True, False, None):
        ClusterSshConfigs.model_validate(
            {"slurm": [{"Host": "mycluster", "IdentityStepCert": good}]}
        )
    ClusterSshConfigs.model_validate({"slurm": [{"Host": "mycluster"}]})


@pytest.mark.parametrize(
    "env_type, subtype, config",
    [
        ("Skypilot", "lsf", {}),
        ("Skypilot", "LSF", {}),
        ("Skypilot", None, {"default_cloud": "lsf"}),
        ("Skypilot", "slurm", {"default_cloud": "lsf/mycluster"}),
        ("skypilot", "lsf", {}),
        ("Skypilot_managed", "lsf", {}),
        ("skypilot_managed", None, {"default_cloud": "lsf"}),
        ("Skypilot", "slurm", {"cloud_config": {"lsf": {"clusters": ["c"]}}}),
        ("Skypilot", "slurm", {"cloud_config": {"allowed_clouds": ["slurm", "lsf"]}}),
        ("Skypilot", "slurm", {"cloud_config": {"allowed_clouds": ["LSF"]}}),
        (
            "Skypilot",
            "slurm",
            {"cloud_config": {"workspaces": {"default": {"lsf": {}}}}},
        ),
    ],
)
def test_skypilot_lsf_is_rejected_at_load(env_type, subtype, config):
    with pytest.raises(
        ValidationError, match="SkyPilot environments do not run on LSF"
    ):
        EnvironmentConfig(name="old", type=env_type, subtype=subtype, config=config)


def test_skypilot_lsf_error_names_every_field():
    with pytest.raises(ValidationError) as exc:
        EnvironmentConfig(
            name="old",
            type="Skypilot",
            subtype="slurm",
            config={
                "default_cloud": "slurm",
                "cloud_config": {"allowed_clouds": ["lsf"], "lsf": {}},
            },
        )
    msg = str(exc.value)
    assert "LSF is named in config.cloud_config.lsf, " in msg
    assert "config.cloud_config.allowed_clouds" in msg
    assert "subtype" not in msg.split("LSF is named in", 1)[1].split(")", 1)[0]


@pytest.mark.parametrize(
    "env_type, subtype, config",
    [
        ("Skypilot", "slurm", {"default_cloud": "slurm"}),
        ("Skypilot", "aws", {"default_cloud": "aws"}),
        ("Skypilot", "kubernetes", {"default_cloud": "kubernetes"}),
        ("Skypilot", None, {}),
        ("Skypilot", "slurm", {"cloud_config": {"allowed_clouds": ["slurm"]}}),
        ("Skypilot", "slurm", {"cloud_config": {"slurm": {"lsf_like": 1}}}),
        ("Lsf", None, {}),
        ("Lsf", "lsf", {}),
        ("Lsf", None, {"cloud_config": {"lsf": {}, "allowed_clouds": ["lsf"]}}),
    ],
)
def test_other_environments_still_load(env_type, subtype, config):
    EnvironmentConfig(name="ok", type=env_type, subtype=subtype, config=config)
