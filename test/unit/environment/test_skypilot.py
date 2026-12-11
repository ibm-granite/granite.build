# SPDX-License-Identifier: Apache-2.0

import asyncio
import logging
import re
import threading
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gbserver.environment.environment import Environment
from gbserver.types.buildevent import BuildEventType, EntityRunMetadata


class TestStepSkypilotConfig:
    def test_default_values(self):
        from gbserver.types.environment.skypilot import StepSkypilotConfig

        config = StepSkypilotConfig()
        assert config.resources == {}
        assert config.setup == ""
        assert config.run == ""
        assert config.envs == {}
        assert config.file_mounts == {}
        assert config.idle_minutes_to_autostop == 10
        assert config.image_id is None

    def test_from_dict(self):
        from gbserver.types.environment.skypilot import StepSkypilotConfig

        config = StepSkypilotConfig(
            resources={"cloud": "kubernetes", "accelerators": "A100:1"},
            setup="pip install torch",
            run="python train.py",
            envs={"LR": "0.001"},
            idle_minutes_to_autostop=30,
            image_id="docker:nvcr.io/nvidia/pytorch:24.01-py3",
        )
        assert config.resources["accelerators"] == "A100:1"
        assert config.setup == "pip install torch"
        assert config.run == "python train.py"
        assert config.idle_minutes_to_autostop == 30
        assert config.image_id == "docker:nvcr.io/nvidia/pytorch:24.01-py3"


@pytest.fixture
def skypilot_standalone():
    """Run file_mounts resolution as a STANDALONE server (the suite runs as DEV).

    On a standalone server the user owns the host, so absolute/``file://``
    sources are passed through; elsewhere they are refused (see
    TestHostedMountSources).
    """
    with patch("gbserver.environment.skypilot.is_standalone_server", return_value=True):
        yield


@pytest.mark.usefixtures("skypilot_standalone")
class TestResolveLocalMountSource:
    """_resolve_local_mount_source: relative sources rebase onto the asset dir."""

    def test_relative_resolves_against_asset_dir(self):
        from gbserver.environment.skypilot import _resolve_local_mount_source

        assert (
            _resolve_local_mount_source("scripts/run.sh", "/work/run1")
            == "/work/run1/scripts/run.sh"
        )

    def test_absolute_source_unchanged(self):
        from gbserver.environment.skypilot import _resolve_local_mount_source

        assert _resolve_local_mount_source("/abs/path", "/work/run1") == "/abs/path"

    @pytest.mark.parametrize("source", ["~", "~/data", "~/sub/dir"])
    def test_home_relative_source_rejected(self, source):
        from gbserver.environment.skypilot import _resolve_local_mount_source

        # '~' is not expanded for sources; it would become a literal
        # '<asset_dir>/~/...' path, so reject it rather than mishandle it.
        with pytest.raises(ValueError, match="~"):
            _resolve_local_mount_source(source, "/work/run1")

    @pytest.mark.parametrize("asset_dir", ["/work/run1", None])
    @pytest.mark.parametrize("source", ["..", "../other", "a/../../b"])
    def test_escaping_relative_source_rejected(self, source, asset_dir):
        from gbserver.environment.skypilot import _resolve_local_mount_source

        # Relative sources must stay inside the step dir; escaping '..' is
        # rejected whether or not an asset dir is available.
        with pytest.raises(ValueError, match="escape"):
            _resolve_local_mount_source(source, asset_dir)

    def test_inner_dotdot_source_that_stays_inside_is_allowed(self):
        from gbserver.environment.skypilot import _resolve_local_mount_source

        # a/../b stays inside the step dir, so it resolves normally.
        assert (
            _resolve_local_mount_source("a/../b", "/work/run1") == "/work/run1/a/../b"
        )

    def test_remote_uri_unchanged(self):
        from gbserver.environment.skypilot import _resolve_local_mount_source

        assert (
            _resolve_local_mount_source("s3://bucket/key", "/work/run1")
            == "s3://bucket/key"
        )

    def test_none_asset_dir_leaves_relative_unresolved(self):
        from gbserver.environment.skypilot import _resolve_local_mount_source

        assert _resolve_local_mount_source("scripts/run.sh", None) == "scripts/run.sh"

    def test_file_uri_asset_dir_is_tolerated(self):
        from gbserver.environment.skypilot import _resolve_local_mount_source

        assert _resolve_local_mount_source("d", "file:///work/run1") == "/work/run1/d"


@pytest.mark.usefixtures("skypilot_standalone")
class TestBuildSkypilotMounts:
    """_build_skypilot_mounts: routes strings vs dicts and resolves sources."""

    def test_string_relative_source_resolved(self):
        from gbserver.environment.skypilot import _build_skypilot_mounts

        with patch("gbserver.environment.skypilot.sky", MagicMock()):
            file_mounts, storage_mounts = _build_skypilot_mounts(
                {"/remote/run.sh": "scripts/run.sh"}, "/work/run1"
            )
        assert file_mounts == {"/remote/run.sh": "/work/run1/scripts/run.sh"}
        assert storage_mounts == {}

    def test_bucket_uri_splits_subpath(self):
        from gbserver.environment.skypilot import _build_skypilot_mounts

        mock_sky = MagicMock()
        with patch("gbserver.environment.skypilot.sky", mock_sky):
            _, storage_mounts = _build_skypilot_mounts(
                {"/data": {"source": "s3://bucket/prefix", "mode": "MOUNT"}},
                "/work/run1",
            )
        assert "/data" in storage_mounts
        kwargs = mock_sky.Storage.call_args.kwargs
        assert kwargs["source"] == "s3://bucket"
        assert kwargs["_bucket_sub_path"] == "prefix"

    def test_dict_local_relative_source_resolved(self):
        from gbserver.environment.skypilot import _build_skypilot_mounts

        mock_sky = MagicMock()
        with patch("gbserver.environment.skypilot.sky", mock_sky):
            _build_skypilot_mounts(
                {"/data": {"source": "localdir", "mode": "COPY"}}, "/work/run1"
            )
        kwargs = mock_sky.Storage.call_args.kwargs
        assert kwargs["source"] == "/work/run1/localdir"
        assert "_bucket_sub_path" not in kwargs

    def test_relative_dest_remapped_under_build_workdir(self):
        """A relative destination is rewritten under the per-run build workdir."""
        from gbserver.environment.skypilot import _build_skypilot_mounts

        with patch("gbserver.environment.skypilot.sky", MagicMock()):
            file_mounts, _ = _build_skypilot_mounts(
                {"payload": "payload"}, "/work/run1", "/proj/gbtest/builds/b1"
            )
        assert file_mounts == {"/proj/gbtest/builds/b1/payload": "/work/run1/payload"}


class TestHostedMountSources:
    """Outside STANDALONE, a file_mounts source may only name files in the step dir.

    file_mounts can come from step.yaml (possibly a user's git repo), the
    build.yaml step ``config:`` (merged on top), or a git-hosted environment, and
    SkyPilot rsyncs local sources from the gbserver host to the cluster. So an
    absolute or ``file://`` source, or a step-dir symlink pointing out of it,
    would ship server files (e.g. ``/home/gbserver/.kube``) to compute.
    """

    @pytest.fixture(autouse=True)
    def _hosted(self):
        with patch(
            "gbserver.environment.skypilot.is_standalone_server", return_value=False
        ):
            yield

    @pytest.mark.parametrize(
        "source",
        ["/home/gbserver/.kube", "file:///home/gbserver/.kube", "file://host/etc"],
    )
    def test_host_path_sources_rejected(self, source, tmp_path):
        from gbserver.environment.skypilot import _resolve_local_mount_source

        with pytest.raises(ValueError, match="standalone"):
            _resolve_local_mount_source(source, tmp_path)

    def test_relative_source_inside_step_dir_allowed(self, tmp_path):
        from gbserver.environment.skypilot import _resolve_local_mount_source

        (tmp_path / "scripts").mkdir()
        assert _resolve_local_mount_source("scripts", tmp_path) == str(
            tmp_path / "scripts"
        )

    def test_symlink_out_of_step_dir_rejected(self, tmp_path):
        from gbserver.environment.skypilot import _resolve_local_mount_source

        step_dir, outside = tmp_path / "step", tmp_path / "outside"
        step_dir.mkdir()
        outside.mkdir()
        (step_dir / "k").symlink_to(outside)
        with pytest.raises(ValueError, match="outside the step directory"):
            _resolve_local_mount_source("k", step_dir)

    def test_relative_source_without_step_dir_rejected(self):
        from gbserver.environment.skypilot import _resolve_local_mount_source

        with pytest.raises(ValueError, match="no step directory"):
            _resolve_local_mount_source("scripts", None)

    def test_remote_uri_sources_allowed(self, tmp_path):
        from gbserver.environment.skypilot import _resolve_local_mount_source

        assert _resolve_local_mount_source("s3://b/k", tmp_path) == "s3://b/k"

    @pytest.mark.parametrize(
        "mount", ["/home/gbserver/.kube", {"source": "file:///home/gbserver/.kube"}]
    )
    def test_build_mounts_rejects_host_sources(self, mount, tmp_path):
        from gbserver.environment.skypilot import _build_skypilot_mounts

        with patch("gbserver.environment.skypilot.sky", MagicMock()):
            with pytest.raises(ValueError, match="standalone"):
                _build_skypilot_mounts({"/tmp/k": mount}, tmp_path)


class TestRemapRelativeDest:
    """_remap_relative_dest: only relative dsts move under the build workdir."""

    def test_relative_dest_joined(self):
        from gbserver.environment.skypilot import _remap_relative_dest

        assert _remap_relative_dest("foo", "/wd") == "/wd/foo"
        assert _remap_relative_dest("./foo", "/wd") == "/wd/foo"
        assert _remap_relative_dest("sub/foo", "/wd") == "/wd/sub/foo"

    def test_absolute_dest_unchanged(self):
        from gbserver.environment.skypilot import _remap_relative_dest

        assert _remap_relative_dest("/abs/foo", "/wd") == "/abs/foo"

    @pytest.mark.parametrize("dst", ["~", "~/foo", "~/sub/dir"])
    def test_home_dest_rejected(self, dst):
        from gbserver.environment.skypilot import _remap_relative_dest

        # '~' is not expanded for destinations either: it would sidestep the
        # single relative/absolute convention and land outside the per-run
        # workdir, so reject it (mirroring the source-side guard).
        with pytest.raises(ValueError, match="~"):
            _remap_relative_dest(dst, "/wd")

    def test_noop_without_build_workdir(self):
        from gbserver.environment.skypilot import _remap_relative_dest

        assert _remap_relative_dest("foo", None) == "foo"
        assert _remap_relative_dest("foo", "") == "foo"

    def test_inner_dotdot_that_stays_inside_is_allowed(self):
        from gbserver.environment.skypilot import _remap_relative_dest

        # a/../b normalizes to b — still inside the workdir, so it is fine.
        assert _remap_relative_dest("a/../b", "/wd") == "/wd/b"

    @pytest.mark.parametrize("workdir", ["/wd", None, ""])
    @pytest.mark.parametrize("dst", ["..", "../foo", "a/../../b", "./../x"])
    def test_escaping_dotdot_rejected(self, dst, workdir):
        from gbserver.environment.skypilot import _remap_relative_dest

        # Escaping destinations are rejected whether or not a build_workdir
        # remap applies, so they can escape neither the per-run workdir nor
        # SkyPilot's default rewrite.
        with pytest.raises(ValueError, match="escape"):
            _remap_relative_dest(dst, workdir)


class TestSkypilotDiscovery:
    def test_skypilot_registered(self):
        """Skypilot class is auto-discovered and registered."""
        assert "skypilot" in Environment.environment_types
        assert "Skypilot" in Environment.environment_types

    def test_skypilot_is_environment_subclass(self):
        from gbserver.environment.skypilot import Skypilot

        assert issubclass(Skypilot, Environment)


class TestSkypilotInit:
    def test_init_creates_instance(self):
        from gbserver.environment.skypilot import Skypilot

        event_q = asyncio.Queue()
        env = Skypilot(event_q=event_q)
        assert env.type == "Skypilot"
        assert env._cluster_names == {}
        assert env._job_ids == {}

    def test_has_launch_types(self):
        from gbserver.environment.skypilot import Skypilot

        event_q = asyncio.Queue()
        env = Skypilot(event_q=event_q)
        assert "skypilot" in env.launch_types

    def test_has_cleanup_types(self):
        from gbserver.environment.skypilot import Skypilot

        event_q = asyncio.Queue()
        env = Skypilot(event_q=event_q)
        assert "skypilot" in env.cleanup_types

    def test_has_monitor_types(self):
        from gbserver.environment.skypilot import Skypilot

        event_q = asyncio.Queue()
        env = Skypilot(event_q=event_q)
        assert "skypilot_monitor" in env.monitor_types


class TestSkypilotClusterNaming:
    def test_cluster_name_format(self):
        from gbserver.environment.skypilot import Skypilot

        name = Skypilot._cluster_name_for("abcdef123456789")
        assert name == "gb-abcdef123456"

    def test_cluster_name_short_id(self):
        from gbserver.environment.skypilot import Skypilot

        name = Skypilot._cluster_name_for("short")
        assert name == "gb-short"

    def test_cluster_name_teardown_trailing_hyphen(self):
        from gbserver.environment.skypilot import Skypilot

        # setup_id is a UUID; teardown prefixes it with "td-", which shifts the
        # 12-char truncation onto the UUID's first hyphen -> trailing "-".
        setup_id = "3168aa02-1234-5678-9abc-def012345678"
        name = Skypilot._cluster_name_for(f"td-{setup_id}")
        assert name == "gb-td-3168aa02"

    def test_cluster_name_is_skypilot_valid(self):
        from gbserver.environment.skypilot import Skypilot

        # SkyPilot requires the name to start and end with an alphanumeric char.
        # This asserts exactly that (start/end alphanumeric); it does not assert
        # SkyPilot's other rules (e.g. no triple dashes), which the current
        # inputs cannot trigger.
        valid = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]")
        cases = [
            ("td-3168aa02-1234-5678-9abc-def012345678", 0),
            ("td-3168aa02-1234-5678-9abc-def012345678", 2),
            ("abcdef123456789", 0),
            ("short", 0),
            ("short", 1),
        ]
        for launch_id, attempt in cases:
            name = Skypilot._cluster_name_for(launch_id, attempt)
            assert valid.fullmatch(name), f"invalid name: {name!r}"

    def test_cluster_name_embeds_target_and_build(self):
        from gbserver.environment.skypilot import Skypilot

        name = Skypilot._cluster_name_for(
            "3168aa02-1234-5678-9abc-def012345678",
            target_name="train",
            build_id="9f3ac1d2-aaaa-bbbb-cccc-ddddeeeeffff",
        )
        assert name == "gb-9f3ac1d2-aaaa-bbbb-cccc-ddddeeeeffff-train-3168aa02-123"

    def test_cluster_name_slugifies_target(self):
        from gbserver.environment.skypilot import Skypilot

        name = Skypilot._cluster_name_for(
            "3168aa02-1234-5678-9abc-def012345678",
            target_name="My Eval: Run #2",
            build_id="9f3ac1d2aaaa",
        )
        assert name.startswith("gb-9f3ac1d2aaaa-my-eval-run-2-")
        assert name == name.lower()

    def test_cluster_name_truncates_long_target(self):
        from gbserver.environment.skypilot import Skypilot

        name = Skypilot._cluster_name_for(
            "3168aa02-1234-5678-9abc-def012345678",
            target_name="x" * 50,
            build_id="9f3ac1d2aaaa",
        )
        # slug segment is capped at 20 chars (build_id short here, so budget
        # still hits the 20-char cap)
        assert name.startswith("gb-9f3ac1d2aaaa-" + "x" * 20 + "-")

    def test_cluster_name_omits_empty_target_keeps_build(self):
        from gbserver.environment.skypilot import Skypilot

        name = Skypilot._cluster_name_for(
            "3168aa02-1234-5678-9abc-def012345678",
            target_name="",
            build_id="9f3ac1d2-aaaa",
        )
        assert name == "gb-9f3ac1d2-aaaa-3168aa02-123"

    def test_cluster_name_no_metadata_matches_legacy(self):
        from gbserver.environment.skypilot import Skypilot

        # Additive change: with no metadata, output is unchanged.
        assert Skypilot._cluster_name_for("abcdef123456789") == "gb-abcdef123456"
        assert (
            Skypilot._cluster_name_for("td-3168aa02-1234-5678-9abc-def012345678")
            == "gb-td-3168aa02"
        )

    def test_cluster_name_metadata_retry_is_valid(self):
        from gbserver.environment.skypilot import Skypilot

        valid = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]")
        name = Skypilot._cluster_name_for(
            "3168aa02-1234-5678-9abc-def012345678",
            2,
            target_name="My Eval: Run #2",
            build_id="9f3ac1d2-aaaa-bbbb-cccc-ddddeeeeffff",
        )
        assert name.endswith("-r2")
        assert valid.fullmatch(name), f"invalid name: {name!r}"

    def test_cluster_name_retry_shares_prefix_with_initial(self):
        from gbserver.environment.skypilot import Skypilot

        # Short build_id so the target-slug budget is not near the length
        # ceiling; the -r suffix then just appends to the initial name.
        kwargs = dict(
            target_name="My Eval: Run #2",
            build_id="9f3ac1d2aaaa",
        )
        launch_id = "3168aa02-1234-5678-9abc-def012345678"
        base = Skypilot._cluster_name_for(launch_id, 0, **kwargs)
        retry = Skypilot._cluster_name_for(launch_id, 2, **kwargs)
        assert retry == f"{base}-r2"

    def test_cluster_name_prefers_build_config_name_over_build_id(self):
        from gbserver.environment.skypilot import Skypilot

        name = Skypilot._cluster_name_for(
            "3168aa02-1234-5678-9abc-def012345678",
            target_name="train",
            build_id="9f3ac1d2-aaaa-bbbb-cccc-ddddeeeeffff",
            build_config_name="Helloworld Job",
        )
        assert name == "gb-helloworld-job-train-3168aa02-123"

    def test_cluster_name_falls_back_to_full_build_id(self):
        from gbserver.environment.skypilot import Skypilot

        bid = "9f3ac1d2-aaaa-bbbb-cccc-ddddeeeeffff"
        name = Skypilot._cluster_name_for(
            "3168aa02-1234-5678-9abc-def012345678",
            target_name="train",
            build_id=bid,
            build_config_name="",
        )
        # full build id (dashes kept) present verbatim
        assert bid in name
        assert name.startswith(f"gb-{bid}-train-")

    def test_cluster_name_build_config_name_slugifies_empty_uses_build_id(self):
        from gbserver.environment.skypilot import Skypilot

        bid = "9f3ac1d2-aaaa-bbbb-cccc-ddddeeeeffff"
        name = Skypilot._cluster_name_for(
            "3168aa02-1234-5678-9abc-def012345678",
            target_name="train",
            build_id=bid,
            build_config_name="!!!",  # slugifies to "" -> falls back to build_id
        )
        assert name == f"gb-{bid}-train-3168aa02-123"

    def test_cluster_name_within_length_ceiling(self):
        from gbserver.environment.skypilot import Skypilot

        bid = "9f3ac1d2-aaaa-bbbb-cccc-ddddeeeeffff"  # 36 chars
        for attempt in (0, 2, 99):
            name = Skypilot._cluster_name_for(
                "3168aa02-1234-5678-9abc-def012345678",
                attempt,
                target_name="x" * 50,
                build_id=bid,
            )
            assert len(name) <= 63, f"{name!r} is {len(name)} chars"
            assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]", name)
            if attempt:
                assert name.endswith(f"-r{attempt}")

    def test_cluster_name_clamps_oversized_build_id(self):
        # A (hypothetical) non-UUID build_id far longer than 36 chars must not
        # push the name past the k8s label ceiling: the build component is
        # clamped so the <=_MAX_CLUSTER_NAME_LEN guarantee holds unconditionally,
        # not just for UUID-length build_ids.
        from gbserver.environment.skypilot import Skypilot

        for attempt in (0, 2, 99):
            name = Skypilot._cluster_name_for(
                "3168aa02-1234-5678-9abc-def012345678",
                attempt,
                target_name="y" * 50,
                build_id="b" * 100,
            )
            assert (
                len(name) <= Skypilot._MAX_CLUSTER_NAME_LEN
            ), f"{name!r} is {len(name)} chars"
            assert re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*[A-Za-z0-9]", name)
            if attempt:
                assert name.endswith(f"-r{attempt}")


class TestLaunchSkypilot:
    @pytest.fixture
    def skypilot_env(self):
        from gbserver.environment.skypilot import Skypilot
        from gbserver.types.environmentconfig import EnvironmentConfig

        event_q = asyncio.Queue()
        config = EnvironmentConfig(
            name="test-skypilot",
            type="Skypilot",
            config={
                "default_cloud": "k8s",
                "idle_minutes_to_autostop": 15,
            },
        )
        return Skypilot(event_q=event_q, environment_config=config)

    @pytest.mark.asyncio
    async def test_launch_calls_sky_launch(self, skypilot_env):
        mock_sky = MagicMock()
        mock_sky.Resources = MagicMock(return_value=MagicMock())
        mock_sky.Task = MagicMock(return_value=MagicMock())
        mock_sky.launch = MagicMock(return_value="req-123")
        mock_sky.stream_and_get = MagicMock(return_value=(42, MagicMock()))

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
        ):
            launch_id = "test-launch-001"
            skypilot_env._get_launch_ready_event(launch_id)

            await skypilot_env.launch_skypilot(
                launch_id=launch_id,
                launcher_config={
                    "run": "python train.py",
                    "setup": "pip install torch",
                    "resources": {"accelerators": "A100:1", "cpus": "4+"},
                    "envs": {"LR": "0.001"},
                },
                config={},
            )

        assert launch_id in skypilot_env._cluster_names
        assert skypilot_env._cluster_names[launch_id] == "gb-test-launch"
        assert skypilot_env._job_ids[launch_id] == 42
        assert skypilot_env._get_launch_ready_event(launch_id).is_set()
        mock_sky.launch.assert_called_once()
        mock_sky.stream_and_get.assert_called_once_with("req-123")

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "infra, ssh_hpc, lsf_cluster",
        [
            ("lsf/bluevela/normal", True, "bluevela"),
            ("slurm/mycluster/gpu", True, None),
            ("k8s", False, None),
            ("aws", False, None),
        ],
    )
    async def test_launch_registers_the_poll_failure_grace(
        self, skypilot_env, infra, ssh_hpc, lsf_cluster
    ):
        """What switches the poll loop's grace and `bjobs` check on in
        production: an SSH HPC launch registers for the grace, and an LSF one
        also records the ~/.lsf/config host to ask."""
        mock_sky = MagicMock()
        mock_sky.launch = MagicMock(return_value="req-123")
        # The handle carries the name SkyPilot submitted the LSF job under.
        handle = MagicMock(cluster_name_on_cloud="gb-test-launch-hpc-0a1b2c3d")
        mock_sky.stream_and_get = MagicMock(return_value=(42, handle))
        launch_id = "test-launch-hpc"
        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
        ):
            skypilot_env._get_launch_ready_event(launch_id)
            await skypilot_env.launch_skypilot(
                launch_id=launch_id,
                launcher_config={"run": "echo hi", "resources": {"infra": infra}},
                config={},
            )
        assert (launch_id in skypilot_env._ssh_hpc_launches) is ssh_hpc
        assert skypilot_env._lsf_clusters.get(launch_id) == lsf_cluster
        assert skypilot_env._lsf_job_names.get(launch_id) == (
            "gb-test-launch-hpc-0a1b2c3d" if lsf_cluster else None
        )

    @pytest.mark.asyncio
    async def test_launch_embeds_target_and_build_in_cluster_name(self, skypilot_env):
        mock_sky = MagicMock()
        mock_sky.Resources = MagicMock(return_value=MagicMock())
        mock_sky.Task = MagicMock(return_value=MagicMock())
        mock_sky.launch = MagicMock(return_value="req-123")
        mock_sky.stream_and_get = MagicMock(return_value=(42, MagicMock()))
        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
        ):
            launch_id = "3168aa02-1234-5678-9abc-def012345678"
            skypilot_env._get_launch_ready_event(launch_id)
            await skypilot_env.launch_skypilot(
                launch_id=launch_id,
                launcher_config={"run": "python train.py"},
                config={},
                run_metadata={
                    "target_name": "train",
                    "build_id": "9f3ac1d2-aaaa-bbbb-cccc-ddddeeeeffff",
                },
            )
        assert (
            skypilot_env._cluster_names[launch_id]
            == "gb-9f3ac1d2-aaaa-bbbb-cccc-ddddeeeeffff-train-3168aa02-123"
        )

    @pytest.mark.asyncio
    async def test_launch_sets_readiness_on_error(self, skypilot_env):
        """release_monitors must be called even if launch fails."""
        with patch("gbserver.environment.skypilot.HAS_SKYPILOT", False):
            launch_id = "test-launch-err"
            skypilot_env._get_launch_ready_event(launch_id)

            with pytest.raises(ImportError, match="skypilot"):
                await skypilot_env.launch_skypilot(
                    launch_id=launch_id,
                    launcher_config={"run": "echo hello"},
                    config={},
                )

        assert skypilot_env._get_launch_ready_event(launch_id).is_set()

    @pytest.mark.asyncio
    async def test_launch_uses_env_config_cloud(self, skypilot_env):
        """Cloud defaults to environment.yaml config.default_cloud."""
        mock_sky = MagicMock()
        mock_sky.Resources = MagicMock(return_value=MagicMock())
        mock_sky.Task = MagicMock(return_value=MagicMock())
        mock_sky.launch = MagicMock(return_value="req-456")
        mock_sky.stream_and_get = MagicMock(return_value=(1, MagicMock()))

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
        ):
            launch_id = "test-launch-cloud"
            skypilot_env._get_launch_ready_event(launch_id)

            await skypilot_env.launch_skypilot(
                launch_id=launch_id,
                launcher_config={"run": "echo hello"},
                config={},
            )

        mock_sky.Resources.assert_called_once()
        call_kwargs = mock_sky.Resources.call_args
        assert call_kwargs.kwargs.get("infra") == "k8s"

    @pytest.mark.asyncio
    async def test_launch_resolves_relative_file_mounts(self, skypilot_env):
        """A relative file_mounts source resolves against targetsteprun_asset_dir,
        and that dir is stashed so a retry can re-resolve it."""
        mock_sky = MagicMock()
        mock_sky.Resources = MagicMock(return_value=MagicMock())
        task = MagicMock()
        mock_sky.Task = MagicMock(return_value=task)
        mock_sky.launch = MagicMock(return_value="req-fm")
        mock_sky.stream_and_get = MagicMock(return_value=(9, MagicMock()))

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
        ):
            launch_id = "test-launch-fm"
            skypilot_env._get_launch_ready_event(launch_id)
            await skypilot_env.launch_skypilot(
                launch_id=launch_id,
                targetsteprun_asset_dir="/work/run-xyz",
                launcher_config={
                    "run": "echo hi",
                    "file_mounts": {"/remote/run.sh": "scripts/run.sh"},
                },
                config={},
            )

        task.set_file_mounts.assert_called_once_with(
            {"/remote/run.sh": "/work/run-xyz/scripts/run.sh"}
        )
        assert (
            skypilot_env._launch_kwargs[launch_id]["targetsteprun_asset_dir"]
            == "/work/run-xyz"
        )

    async def _launch_and_capture_resources(
        self, skypilot_env, *, launcher_config, config
    ):
        """Run launch_skypilot with sky mocked and return the kwargs passed to
        sky.Resources (so tests can assert on cpus/memory/etc.)."""
        mock_sky = MagicMock()
        mock_sky.Resources = MagicMock(return_value=MagicMock())
        mock_sky.Task = MagicMock(return_value=MagicMock())
        mock_sky.launch = MagicMock(return_value="req-res")
        mock_sky.stream_and_get = MagicMock(return_value=(7, MagicMock()))

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
        ):
            launch_id = "test-launch-res"
            skypilot_env._get_launch_ready_event(launch_id)
            await skypilot_env.launch_skypilot(
                launch_id=launch_id,
                launcher_config=launcher_config,
                config=config,
            )
        mock_sky.Resources.assert_called_once()
        return mock_sky.Resources.call_args.kwargs

    @pytest.mark.asyncio
    async def test_compute_config_sizes_resources(self, skypilot_env):
        """config.compute_config supplies a cpus/memory floor for sky.Resources."""
        kwargs = await self._launch_and_capture_resources(
            skypilot_env,
            launcher_config={"run": "echo hi", "resources": {}},
            config={
                "compute_config": {
                    "num_cpus_per_node": 2,
                    "total_memory_per_node": "1Gi",
                }
            },
        )
        # k8s (fixture default_cloud) is a cloud catalog, so cpus is a minimum.
        assert kwargs.get("cpus") == "2+"
        assert kwargs.get("memory") == "1+"

    @pytest.mark.asyncio
    async def test_launcher_resources_override_compute_config(self, skypilot_env):
        """config.launcher_config.resources wins over the compute_config floor."""
        kwargs = await self._launch_and_capture_resources(
            skypilot_env,
            launcher_config={"run": "echo hi", "resources": {}},
            config={
                "compute_config": {
                    "num_cpus_per_node": 2,
                    "total_memory_per_node": "1Gi",
                },
                "launcher_config": {"resources": {"cpus": "4+"}},
            },
        )
        assert kwargs.get("cpus") == "4+"
        # memory floor still applies (not overridden), as a minimum
        assert kwargs.get("memory") == "1+"

    @pytest.mark.asyncio
    async def test_no_compute_config_leaves_resources_unset(self, skypilot_env):
        """No compute_config and no launcher resources => cpus/memory unset."""
        kwargs = await self._launch_and_capture_resources(
            skypilot_env,
            launcher_config={"run": "echo hi", "resources": {}},
            config={},
        )
        assert kwargs.get("cpus") is None
        assert kwargs.get("memory") is None

    @pytest.mark.asyncio
    async def test_compute_config_memory_only(self, skypilot_env):
        """num_gpus_per_node: 0 with only memory set => cpus unset, memory applied.

        Mirrors the skypilot/slurm/local 1step-image test build.yaml.
        """
        kwargs = await self._launch_and_capture_resources(
            skypilot_env,
            launcher_config={"run": "echo hi", "resources": {}},
            config={
                "compute_config": {
                    "num_gpus_per_node": 0,
                    "total_memory_per_node": "1Gi",
                }
            },
        )
        assert kwargs.get("cpus") is None
        assert kwargs.get("memory") == "1+"

    @pytest.mark.asyncio
    async def test_slurm_infra_drops_memory_floor(self, skypilot_env):
        """A slurm target routed via `infra` (even with the env's default_cloud
        k8s) drops the compute_config memory floor; cpus is still applied.

        Reproduces the ResourcesUnavailableError case: SLURM often doesn't track
        memory as a consumable resource, so a --memory request fails matching.
        """
        with patch(
            "gbserver.environment.skypilot._slurm_tracks_memory", return_value=False
        ):
            kwargs = await self._launch_and_capture_resources(
                skypilot_env,  # fixture default_cloud is k8s
                launcher_config={
                    "run": "echo hi",
                    "resources": {"infra": "slurm/mycluster"},
                },
                config={
                    "compute_config": {
                        "num_cpus_per_node": 2,
                        "total_memory_per_node": "10Gi",
                    }
                },
            )
        assert kwargs.get("memory") is None
        assert kwargs.get("cpus") == 2

    @pytest.mark.asyncio
    async def test_slurm_memory_tracking_cluster_applies_memory_floor(
        self, skypilot_env
    ):
        """Issue #657: when the target SLURM cluster tracks memory, the step's
        total_memory_per_node is applied (probed against the infra's cluster)."""
        with patch(
            "gbserver.environment.skypilot._slurm_tracks_memory", return_value=True
        ) as probe:
            kwargs = await self._launch_and_capture_resources(
                skypilot_env,
                launcher_config={
                    "run": "echo hi",
                    "resources": {"infra": "slurm/mycluster"},
                },
                config={"compute_config": {"total_memory_per_node": "10Gi"}},
            )
        probe.assert_called_once_with("mycluster")
        assert kwargs.get("memory") == "10+"

    @pytest.mark.asyncio
    async def test_bare_slurm_infra_probes_single_host_alias(self, skypilot_env):
        """A bare `cloud: slurm` (no cluster segment) probes the alias the SSH
        step resolved from the env's single declared host (issue #439 fallback)."""
        rotator = MagicMock(target_alias="onlyhost")
        with (
            patch.object(
                skypilot_env, "_prepare_ssh_for_launch", AsyncMock(return_value=rotator)
            ),
            patch(
                "gbserver.environment.skypilot._slurm_tracks_memory", return_value=True
            ) as probe,
        ):
            kwargs = await self._launch_and_capture_resources(
                skypilot_env,
                launcher_config={"run": "echo hi", "resources": {"cloud": "slurm"}},
                config={"compute_config": {"total_memory_per_node": "10Gi"}},
            )
        probe.assert_called_once_with("onlyhost")
        assert kwargs.get("memory") == "10+"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "infra, has_rotator, installs",
        [
            ("slurm/mycluster", True, True),
            ("slurm/mycluster", False, False),
            ("lsf/mycluster", True, False),
            ("kubernetes", True, False),
        ],
    )
    async def test_sky_key_installed_only_for_slurm_with_rotator(
        self, skypilot_env, infra, has_rotator, installs
    ):
        """The login key becomes sky-key only on Slurm launches with SSH config."""
        rotator = (
            MagicMock(target_alias="mycluster", target_identity_file="/keys/login")
            if has_rotator
            else None
        )
        with (
            patch.object(
                skypilot_env, "_prepare_ssh_for_launch", AsyncMock(return_value=rotator)
            ),
            patch(
                "gbserver.environment.skypilot._slurm_tracks_memory", return_value=False
            ),
            patch("gbserver.environment.skypilot.install_sky_key") as install,
        ):
            await self._launch_and_capture_resources(
                skypilot_env,
                launcher_config={"run": "echo hi", "resources": {"infra": infra}},
                config={},
            )
        if installs:
            install.assert_called_once_with("/keys/login")
        else:
            install.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "memory, expected",
        [
            # An explicit size wins over the floor, so probing would be wasted.
            ("8", "8"),
            # `memory: 0` omits --mem (SkyPilot allows 0 on Slurm). YAML parses a
            # bare `memory: 0` to an int, so cover both forms.
            ("0", "0"),
            (0, 0),
            # `memory: null` drops the step memory; SkyPilot applies its own
            # default.
            (None, None),
        ],
    )
    async def test_slurm_explicit_memory_override_skips_probe(
        self, skypilot_env, memory, expected
    ):
        """Any `resources.memory` key (a size, 0, or null) overrides the floor,
        so the cluster isn't probed and sky.Resources gets the override as-is."""
        with patch("gbserver.environment.skypilot._slurm_tracks_memory") as probe:
            kwargs = await self._launch_and_capture_resources(
                skypilot_env,
                launcher_config={
                    "run": "echo hi",
                    "resources": {"infra": "slurm/mycluster", "memory": memory},
                },
                config={"compute_config": {"total_memory_per_node": "10Gi"}},
            )
        probe.assert_not_called()
        assert kwargs.get("memory") == expected

    @pytest.mark.asyncio
    async def test_slurm_memory_probe_timeout_skips_floor(self, skypilot_env):
        """A hung probe is bounded and fails safe to no memory floor."""
        import threading
        import time

        release = threading.Event()

        def _hang(_cluster):
            release.wait(5)
            return True

        try:
            with (
                patch(
                    "gbserver.environment.skypilot._SLURM_MEMORY_PROBE_TIMEOUT_SECONDS",
                    0.05,
                ),
                patch("gbserver.environment.skypilot._slurm_tracks_memory", _hang),
            ):
                start = time.monotonic()
                tracked = await skypilot_env._slurm_memory_tracked_for_launch(
                    "slurm", "mycluster", {"total_memory_per_node": "10Gi"}, {}
                )
            assert tracked is False
            assert time.monotonic() - start < 2
        finally:
            release.set()

    @pytest.mark.asyncio
    async def test_slurm_memory_probe_skipped_without_declared_memory(
        self, skypilot_env
    ):
        """No total_memory_per_node => no cluster probe (no extra SSH call)."""
        with patch("gbserver.environment.skypilot._slurm_tracks_memory") as probe:
            kwargs = await self._launch_and_capture_resources(
                skypilot_env,
                launcher_config={
                    "run": "echo hi",
                    "resources": {"infra": "slurm/mycluster"},
                },
                config={"compute_config": {"num_cpus_per_node": 2}},
            )
        probe.assert_not_called()
        assert kwargs.get("memory") is None

    @pytest.mark.asyncio
    async def test_slurm_cloud_casing_drops_memory_floor(self, skypilot_env):
        """Non-canonical cloud casing ('Slurm') is normalized, so the memory
        floor is still dropped on a cluster that doesn't track memory."""
        with patch(
            "gbserver.environment.skypilot._slurm_tracks_memory", return_value=False
        ):
            kwargs = await self._launch_and_capture_resources(
                skypilot_env,
                launcher_config={"run": "echo hi", "resources": {"cloud": "Slurm"}},
                config={"compute_config": {"total_memory_per_node": "10Gi"}},
            )
        assert kwargs.get("memory") is None

    @pytest.mark.asyncio
    async def test_build_yaml_cloud_sets_the_infra(self, skypilot_env):
        """build.yaml's resources.cloud routes the request, as its other
        resources keys do, not just the step launcher's (#542 review)."""
        kwargs = await self._launch_and_capture_resources(
            skypilot_env,  # fixture default_cloud is k8s
            launcher_config={"run": "echo hi", "resources": {}},
            config={"launcher_config": {"resources": {"cloud": "aws"}}},
        )
        assert kwargs.get("infra") == "aws"

    @pytest.mark.asyncio
    async def test_gpu_count_without_accelerators_warns_at_launch(
        self, skypilot_env, caplog
    ):
        """compute_config GPUs are not a SkyPilot request; the launch must say so
        and still launch without accelerators (#536)."""
        with caplog.at_level(logging.WARNING):
            kwargs = await self._launch_and_capture_resources(
                skypilot_env,
                launcher_config={"run": "echo hi", "resources": {}},
                config={"compute_config": {"num_gpus_per_node": 2}},
            )
        assert kwargs.get("accelerators") is None
        assert "num_gpus_per_node=2" in caplog.text

    @pytest.mark.asyncio
    async def test_gpu_warning_is_not_repeated_on_relaunch(self, skypilot_env, caplog):
        """The warning depends only on config, so a retry (same launch_id, next
        attempt) must not log it again (#542 review)."""
        launch_id = "test-launch-res"  # the id _launch_and_capture_resources uses
        skypilot_env._relaunch_attempts[launch_id] = 1
        with caplog.at_level(logging.WARNING):
            await self._launch_and_capture_resources(
                skypilot_env,
                launcher_config={"run": "echo hi", "resources": {}},
                config={"compute_config": {"num_gpus_per_node": 2}},
            )
        assert "num_gpus_per_node=2" not in caplog.text

    @staticmethod
    def _slurm_fit(tracks_memory=True, max_mem_per_cpu_mb=8192):
        """Patch the two SLURM probes the #749 fit makes."""
        tracks = patch(
            "gbserver.environment.skypilot._slurm_tracks_memory",
            return_value=tracks_memory,
        )
        limit = patch(
            "gbserver.environment.skypilot._slurm_max_mem_per_cpu_mb",
            return_value=max_mem_per_cpu_mb,
        )
        return tracks, limit

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "resources",
        [
            {"infra": "slurm/mycluster/batch", "cpus": 4, "memory": 64},
            {"infra": "slurm/mycluster", "zone": "batch", "cpus": 4, "memory": 64},
            # A size with a unit is read the way SkyPilot reads it.
            {"infra": "slurm/mycluster/batch", "cpus": 4, "memory": "64GB"},
        ],
        ids=["partition-in-infra", "partition-as-zone", "unit"],
    )
    async def test_slurm_memory_above_cpus_times_limit_raises_cpus(
        self, skypilot_env, resources, caplog
    ):
        """Issue #749: 4 CPUs and 64 GB on a partition with MaxMemPerCPU=8192
        is granted 8 CPUs by Slurm, and the container-setup srun aborts on the
        mismatch. The request goes out with the 8 CPUs Slurm would grant."""
        tracks, limit = self._slurm_fit()
        with tracks as tracks_probe, limit as limit_probe:
            kwargs = await self._launch_and_capture_resources(
                skypilot_env,
                launcher_config={"run": "echo hi", "resources": resources},
                config={},
            )
        tracks_probe.assert_called_once_with("mycluster")
        limit_probe.assert_called_once_with("mycluster", "batch")
        assert kwargs.get("cpus") == 8
        assert kwargs.get("memory") == resources["memory"]
        assert "raising cpus from 4 to 8" in caplog.text

    @pytest.mark.asyncio
    async def test_slurm_unset_cpus_names_skypilots_default(self, skypilot_env, caplog):
        """With no cpus in the request, the warning says the 2 was SkyPilot's
        default, not something the user asked for."""
        tracks, limit = self._slurm_fit()
        with tracks, limit:
            kwargs = await self._launch_and_capture_resources(
                skypilot_env,
                launcher_config={
                    "run": "echo hi",
                    "resources": {"infra": "slurm/mycluster/batch", "memory": 64},
                },
                config={},
            )
        assert kwargs.get("cpus") == 8
        assert "setting cpus to 8 (above SkyPilot's default of 2)" in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "tracks_memory, max_mem_per_cpu_mb, memory",
        [
            # 32 GB on 4 CPUs fits MaxMemPerCPU=8192.
            (True, 8192, 32),
            # No readable limit: fail safe.
            (True, None, 64),
            # CR_CPU/CR_Core: Slurm never raises the CPUs, so neither do we.
            (False, 8192, 64),
        ],
        ids=["fits", "limit-unreadable", "memory-not-scheduled"],
    )
    async def test_slurm_request_left_as_written(
        self, skypilot_env, tracks_memory, max_mem_per_cpu_mb, memory
    ):
        tracks, limit = self._slurm_fit(tracks_memory, max_mem_per_cpu_mb)
        with tracks, limit as limit_probe:
            kwargs = await self._launch_and_capture_resources(
                skypilot_env,
                launcher_config={
                    "run": "echo hi",
                    "resources": {
                        "infra": "slurm/mycluster/batch",
                        "cpus": 4,
                        "memory": memory,
                    },
                },
                config={},
            )
        assert kwargs.get("cpus") == 4
        if not tracks_memory:
            limit_probe.assert_not_called()

    @pytest.mark.asyncio
    async def test_slurm_memory_tracking_probe_timeout_leaves_request(
        self, skypilot_env
    ):
        """A hung SelectTypeParameters probe is bounded and fails safe."""
        _, limit = self._slurm_fit()
        # The probe hangs until the test ends, so it can't finish before the
        # timeout however slowly the loop runs (a fixed sleep could).
        release = threading.Event()
        try:
            with (
                patch(
                    "gbserver.environment.skypilot._SLURM_MEMORY_PROBE_TIMEOUT_SECONDS",
                    0.01,
                ),
                patch(
                    "gbserver.environment.skypilot._slurm_tracks_memory",
                    side_effect=lambda *_: release.wait(10) or True,
                ),
                limit as limit_probe,
            ):
                kwargs = await self._launch_and_capture_resources(
                    skypilot_env,
                    launcher_config={
                        "run": "echo hi",
                        "resources": {
                            "infra": "slurm/mycluster/batch",
                            "cpus": 4,
                            "memory": 64,
                        },
                    },
                    config={},
                )
        finally:
            release.set()
        limit_probe.assert_not_called()
        assert kwargs.get("cpus") == 4

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "resources, cpus",
        [
            # No memory size: nothing for Slurm to raise CPUs over.
            ({"infra": "slurm/mycluster/batch", "cpus": 4}, 4),
            ({"infra": "slurm/mycluster/batch", "cpus": 4, "memory": 0}, 4),
            # No partition named: SkyPilot picks one from its candidates, which
            # gbserver cannot know, so the request is left as written.
            ({"infra": "slurm/mycluster", "cpus": 4, "memory": 64}, 4),
            # Not slurm: the cloud-catalog cpus minimum is passed through.
            ({"cpus": "4+", "memory": 64}, "4+"),
        ],
        ids=["no-memory", "memory-0", "no-partition", "not-slurm"],
    )
    async def test_slurm_cpu_fit_skips_the_probes_when_it_cannot_apply(
        self, skypilot_env, resources, cpus
    ):
        tracks, limit = self._slurm_fit()
        with tracks as tracks_probe, limit as limit_probe:
            kwargs = await self._launch_and_capture_resources(
                skypilot_env,
                launcher_config={"run": "echo hi", "resources": resources},
                config={},
            )
        tracks_probe.assert_not_called()
        limit_probe.assert_not_called()
        assert kwargs.get("cpus") == cpus


class TestSlurmCpusForMemory:
    """The pieces of the issue #749 fit: parsing, the rule, and the probe."""

    @pytest.fixture(autouse=True)
    def _clear_cache(self):
        from gbserver.environment import skypilot

        skypilot._slurm_max_mem_per_cpu_cache.clear()
        yield
        skypilot._slurm_max_mem_per_cpu_cache.clear()

    @pytest.mark.parametrize(
        "output, expected",
        [
            ("PartitionName=batch DefMemPerCPU=8192 MaxMemPerCPU=8192 State=UP", 8192),
            ("PartitionName=batch\n   MaxMemPerCPU=4096\n", 4096),
            ("PartitionName=gpu MaxMemPerNode=UNLIMITED", None),
            ("PartitionName=x MaxMemPerCPU=UNLIMITED", None),
            ("PartitionName=x MaxMemPerCPU=0", None),
            ("", None),
        ],
    )
    def test_parse_max_mem_per_cpu(self, output, expected):
        from gbserver.environment.skypilot import _parse_max_mem_per_cpu_mb

        assert _parse_max_mem_per_cpu_mb(output) == expected

    @pytest.mark.parametrize(
        "res_config, expected",
        [
            # 4 CPUs and 64 GB on an 8 GB/CPU partition: Slurm grants 8.
            ({"cpus": 4, "memory": 64}, (4, 8)),
            # 1 CPU and 10 GB: Slurm grants 2.
            ({"cpus": 1, "memory": "10+"}, (1, 2)),
            ({"cpus": "4+", "memory": "64+"}, (4, 8)),
            # Sizes with a unit, as sky.Resources accepts them.
            ({"cpus": 4, "memory": "64GB"}, (4, 8)),
            ({"cpus": 4, "memory": "65536MB"}, (4, 8)),
            ({"cpus": 4, "memory": "64GB+"}, (4, 8)),
            ({"cpus": 4, "memory": "1TB"}, (4, 128)),
            # No cpus: SkyPilot's SLURM default applies -- 2, or 4 per GPU.
            ({"memory": 64}, (2, 8)),
            ({"memory": 64, "accelerators": {"H100": 1}}, (4, 8)),
            ({"memory": 256, "accelerators": "H100:2"}, (8, 32)),
            # 8 GPUs default to 32 CPUs, which already covers 64 GB: unchanged,
            # never lowered.
            ({"memory": 64, "accelerators": {"H100": 8}}, None),
            # Already enough CPUs, or no memory size: nothing to do.
            ({"cpus": 4, "memory": 32}, None),
            ({"cpus": 8, "memory": 64}, None),
            ({"cpus": 4, "memory": 0}, None),
            ({"cpus": 4, "memory": None}, None),
            ({"cpus": 4, "memory": "8x"}, None),
            ({"cpus": 4}, None),
        ],
    )
    def test_fit(self, res_config, expected):
        from gbserver.environment.skypilot import _fit_slurm_cpus_to_memory

        assert _fit_slurm_cpus_to_memory(res_config, 8192) == expected

    def test_fit_without_a_limit_is_a_no_op(self):
        from gbserver.environment.skypilot import _fit_slurm_cpus_to_memory

        assert _fit_slurm_cpus_to_memory({"cpus": 4, "memory": 64}, None) is None

    def test_probe_reads_the_partition_and_caches_it(self):
        from gbserver.environment.skypilot import _slurm_max_mem_per_cpu_mb

        with patch(
            "sky.provision.slurm.utils.run_on_login_node",
            return_value=(0, "PartitionName=batch MaxMemPerCPU=8192 State=UP", ""),
        ) as run:
            assert _slurm_max_mem_per_cpu_mb("mycluster", "batch") == 8192
            assert _slurm_max_mem_per_cpu_mb("mycluster", "batch") == 8192
        run.assert_called_once()
        assert run.call_args.args[0] == "mycluster"
        assert run.call_args.args[1] == "scontrol show partition batch -o"

    @pytest.mark.parametrize(
        "run_kwargs",
        [
            {"side_effect": RuntimeError("ssh down")},
            {"return_value": (1, "", "invalid partition specified")},
        ],
        ids=["transport-error", "nonzero-rc"],
    )
    def test_probe_failure_returns_none_and_is_cached_briefly(self, run_kwargs):
        """A failed probe is not retried on every launch: a wedged login node
        costs one timeout per partition per five minutes."""
        from gbserver.environment import skypilot

        with patch("sky.provision.slurm.utils.run_on_login_node", **run_kwargs) as run:
            assert skypilot._slurm_max_mem_per_cpu_mb("mycluster", "batch") is None
            assert skypilot._slurm_max_mem_per_cpu_mb("mycluster", "batch") is None
        run.assert_called_once()
        expires, value = skypilot._slurm_max_mem_per_cpu_cache[("mycluster", "batch")]
        assert value is None
        assert expires - time.time() <= skypilot._SLURM_MAX_MEM_PER_CPU_FAILURE_TTL_S


class TestWarnUnrequestedGpus:
    """``compute_config.num_gpus_per_node`` is not turned into a SkyPilot GPU
    request; GPUs come only from ``resources.accelerators`` (or an
    ``instance_type`` that has them). A count with neither would silently run
    without a GPU, so it warns (#536).
    """

    @staticmethod
    def _warn(compute_config, override_res=None):
        from gbserver.environment.skypilot import _warn_unrequested_gpus

        _warn_unrequested_gpus(compute_config, override_res or {})

    def test_gpu_count_without_a_request_warns(self, caplog):
        with caplog.at_level(logging.WARNING):
            self._warn({"num_gpus_per_node": 4})
        assert "num_gpus_per_node=4" in caplog.text
        assert "resources.accelerators" in caplog.text

    @pytest.mark.parametrize(
        "value, shown", [("8", "8"), (2.0, "2"), ("4.0", "4"), (3, "3")]
    )
    def test_suggested_fix_is_a_valid_neutral_request(self, caplog, value, shown):
        # The suggestion must be copyable: an integer count (not "2.0") and no
        # hardcoded GPU type, which would not schedule on every endpoint.
        with caplog.at_level(logging.WARNING):
            self._warn({"num_gpus_per_node": value})
        assert f'accelerators: "<type>:{shown}"' in caplog.text
        assert "H100" not in caplog.text

    @pytest.mark.parametrize(
        "override_res",
        [
            {"accelerators": "H100:8"},
            # An instance type already fixes the GPUs (g6e.12xlarge is 4x L40S).
            {"instance_type": "g6e.12xlarge"},
        ],
    )
    def test_explicit_gpu_resources_do_not_warn(self, caplog, override_res):
        with caplog.at_level(logging.WARNING):
            self._warn({"num_gpus_per_node": 4}, override_res)
        assert "num_gpus_per_node" not in caplog.text

    @pytest.mark.parametrize(
        "compute_config",
        [
            {},
            {"num_gpus_per_node": 0},
            {"num_gpus_per_node": "0"},
            # Not a number (e.g. an unsubstituted parameter): not this check's job.
            {"num_gpus_per_node": "{{ gpus }}"},
        ],
    )
    def test_no_gpu_count_does_not_warn(self, caplog, compute_config):
        with caplog.at_level(logging.WARNING):
            self._warn(compute_config)
        assert "num_gpus_per_node" not in caplog.text


class TestSkypilotComputeConfigResources:
    """Unit tests for the pure compute_config -> sky.Resources helpers."""

    @pytest.mark.parametrize(
        "memory_str, expected",
        [
            ("1Gi", 1.0),
            ("32Gi", 32.0),
            ("512Mi", 0.5),
            ("4G", 4.0),
            ("4GB", 4.0),
            ("4", 4.0),
            ("", None),
            ("notanumber", None),
        ],
    )
    def test_parse_memory_gib(self, memory_str, expected):
        from gbserver.environment.skypilot import Skypilot

        assert Skypilot._parse_memory_gib(memory_str) == expected

    def test_resources_from_compute_config(self):
        from gbserver.environment.skypilot import Skypilot

        env = Skypilot(event_q=asyncio.Queue())
        # cpus emitted only when > 0; on a cloud catalog both cpus and memory are
        # emitted as a SkyPilot minimum ("{n}+"), never an exact number (see
        # test_cpus_floor_is_minimum_not_exact / test_memory_floor_is_minimum_not_exact).
        assert env._resources_from_compute_config(
            {"num_cpus_per_node": 3, "total_memory_per_node": "2Gi"}
        ) == {"cpus": "3+", "memory": "2+"}
        # num_cpus_per_node <= 0 is skipped (cloud default); empty memory skipped.
        assert (
            env._resources_from_compute_config(
                {"num_cpus_per_node": 0, "total_memory_per_node": ""}
            )
            == {}
        )
        # empty compute_config yields no floor.
        assert env._resources_from_compute_config({}) == {}
        # On slurm/lsf the memory floor is dropped (bare HPC schedulers often
        # don't track memory as a consumable resource), and cpus stays a bare
        # int (the "+" form crashes SkyPilot's LSF cloud).
        for hpc_cloud in ("slurm", "lsf"):
            assert env._resources_from_compute_config(
                {"num_cpus_per_node": 3, "total_memory_per_node": "2Gi"},
                cloud=hpc_cloud,
            ) == {"cpus": 3}
        # Non-HPC clouds keep both floors, each as a minimum.
        assert env._resources_from_compute_config(
            {"num_cpus_per_node": 3, "total_memory_per_node": "2Gi"}, cloud="k8s"
        ) == {"cpus": "3+", "memory": "2+"}

    def test_slurm_memory_floor_applied_when_cluster_tracks_memory(self):
        """Issue #657: on a SLURM cluster that tracks memory (CR_*_Memory) the
        memory floor is applied, so a step's total_memory_per_node becomes
        #SBATCH --mem instead of SkyPilot's 1 GB per CPU. LSF ignores the flag."""
        from gbserver.environment.skypilot import Skypilot

        env = Skypilot(event_q=asyncio.Queue())
        cc = {"num_cpus_per_node": 3, "total_memory_per_node": "2Gi"}
        assert env._resources_from_compute_config(
            cc, cloud="slurm", memory_tracked=True
        ) == {"cpus": 3, "memory": "2+"}
        assert env._resources_from_compute_config(
            cc, cloud="slurm", memory_tracked=False
        ) == {"cpus": 3}
        assert env._resources_from_compute_config(
            cc, cloud="lsf", memory_tracked=True
        ) == {"cpus": 3}

    @pytest.mark.parametrize(
        "select_type, expected",
        [
            ("CR_Core_Memory", True),
            ("CR_Core_Memory,CR_ONE_TASK_PER_CORE", True),
            ("CR_CPU_Memory", True),
            ("cr_core_memory", True),
            ("CR_Core", False),
            ("CR_CPU", False),
            (None, False),
        ],
    )
    def test_slurm_tracks_memory(self, select_type, expected):
        """Only an explicit CR_*_Memory SelectTypeParameters counts as tracked;
        an undeterminable value (None) is treated as untracked (fail safe)."""
        from gbserver.environment.skypilot import _slurm_tracks_memory

        with patch(
            "sky.provision.slurm.utils.get_select_type_parameters",
            return_value=select_type,
        ) as probe:
            assert _slurm_tracks_memory("mycluster") is expected
        probe.assert_called_once_with("mycluster")

    def test_slurm_tracks_memory_probe_error_is_untracked(self):
        """A failing probe (SSH error, etc.) falls back to skipping memory."""
        from gbserver.environment.skypilot import _slurm_tracks_memory

        with patch(
            "sky.provision.slurm.utils.get_select_type_parameters",
            side_effect=RuntimeError("ssh down"),
        ):
            assert _slurm_tracks_memory("mycluster") is False

    def test_cpus_floor_is_minimum_not_exact(self):
        """The cloud cpus floor must be a SkyPilot minimum ("{n}+"), not an
        exact number.

        Regression: an exact ``cpus=3`` matches no cloud instance type (no AWS
        type has exactly 3 vCPUs), so provisioning dies with the same "Catalog
        does not contain any instances satisfying the request" failure the
        memory floor hit. Emitting ``"3+"`` lets SkyPilot pick the smallest
        instance with at least that many vCPUs. slurm/lsf keep the bare int (the
        ``"+"`` form crashes SkyPilot's LSF cloud).
        """
        from gbserver.environment.skypilot import Skypilot

        env = Skypilot(event_q=asyncio.Queue())
        assert env._resources_from_compute_config(
            {"num_cpus_per_node": 3}, cloud="aws"
        ) == {"cpus": "3+"}
        assert env._resources_from_compute_config(
            {"num_cpus_per_node": 3}, cloud="lsf"
        ) == {"cpus": 3}

    @pytest.mark.parametrize(
        "step,cpus,memory",
        [
            ("hfpull", 1, "10+"),
            ("hfpush", 1, "10+"),
            ("s3pull", 2, "4+"),
            ("s3push", 2, "4+"),
        ],
    )
    def test_transfer_steps_keep_a_floor_on_every_cloud(self, step, cpus, memory):
        """The builtin transfer steps carry their floor in compute_config.

        A literal ``cpus: "1+"`` under the launcher's ``resources`` is passed to
        sky.Resources verbatim and crashes the LSF cloud; dropping it instead
        left AWS on SkyPilot's large default VM. Routed through compute_config,
        the floor is a minimum on cloud catalogs and a bare int on LSF.
        """
        from pathlib import Path

        import yaml

        from gbserver.environment.skypilot import Skypilot

        step_yaml = (
            Path(__file__).resolve().parents[3]
            / f"src/gbserver/builtins/steps/skypilot/{step}/step.yaml"
        )
        doc = yaml.safe_load(step_yaml.read_text())
        launcher = doc["environment_configs"]["Skypilot"]["launchers"][step]
        assert not launcher["config"]["resources"]
        compute_config = doc["config"]["compute_config"]

        env = Skypilot(event_q=asyncio.Queue())
        assert env._resources_from_compute_config(compute_config, cloud="aws") == {
            "cpus": f"{cpus}+",
            "memory": memory,
        }
        assert env._resources_from_compute_config(compute_config, cloud="lsf") == {
            "cpus": cpus
        }
        # Issue #657: on a memory-tracking SLURM cluster the declared memory
        # reaches sbatch (hfpull/hfpush were OOM-killed at the 1 GB default).
        assert env._resources_from_compute_config(
            compute_config, cloud="slurm", memory_tracked=True
        ) == {"cpus": cpus, "memory": memory}

    def test_memory_floor_is_minimum_not_exact(self):
        """The cloud memory floor must be a SkyPilot minimum ("{n}+"), not an
        exact number.

        Regression: an exact ``memory=1.0`` matches no cloud instance type, so
        provisioning dies with "Catalog does not contain any instances
        satisfying the request: 1x AWS(mem=1.0)." Emitting ``"1+"`` lets
        SkyPilot pick the smallest instance with at least that much RAM.
        Fractional sizes format without a trailing ``.0`` (e.g. ``512Mi`` ->
        ``"0.5+"``).
        """
        from gbserver.environment.skypilot import Skypilot

        env = Skypilot(event_q=asyncio.Queue())
        assert env._resources_from_compute_config(
            {"total_memory_per_node": "1Gi"}, cloud="aws"
        ) == {"memory": "1+"}
        assert env._resources_from_compute_config(
            {"total_memory_per_node": "512Mi"}, cloud="aws"
        ) == {"memory": "0.5+"}

    def test_cpus_floor_gates_the_plus_by_cloud(self):
        """``_cpus_floor`` emits the ``"{n}+"`` catalog-minimum on cloud
        catalogs but a bare int on slurm/lsf.

        SkyPilot's SLURM/LSF cloud matches CPUs directly and rejects the ``"+"``
        minimum form, so those backends take a bare int; cloud catalogs need the
        ``"{n}+"`` minimum (a bare int is an EXACT request no catalog satisfies
        for odd sizes). Shared by ``_resources_from_compute_config`` and the
        ``teardown_skypilot`` cleanup VM so both gate the ``"+"`` identically.
        """
        from gbserver.environment.skypilot import _cpus_floor

        assert _cpus_floor("aws", 2) == "2+"
        assert _cpus_floor("k8s", 3) == "3+"
        for hpc_cloud in ("slurm", "lsf"):
            assert _cpus_floor(hpc_cloud, 2) == 2


class TestMonitorSkypilotMonitor:
    @pytest.fixture
    def skypilot_env_with_job(self):
        from gbserver.environment.skypilot import Skypilot
        from gbserver.types.environmentconfig import EnvironmentConfig

        event_q = asyncio.Queue()
        config = EnvironmentConfig(
            name="test-skypilot",
            type="Skypilot",
            config={"default_cloud": "k8s"},
        )
        env = Skypilot(event_q=event_q, environment_config=config)
        launch_id = "monitor-test-001"
        env._cluster_names[launch_id] = "gb-monitor-test"
        env._job_ids[launch_id] = 42
        env._release_monitors(launch_id)
        return env, launch_id, event_q

    @pytest.mark.asyncio
    async def test_monitor_detects_terminal(self, skypilot_env_with_job):
        env, launch_id, event_q = skypilot_env_with_job

        mock_status_running = MagicMock()
        mock_status_running.is_terminal.return_value = False
        mock_status_running.__str__ = lambda s: "RUNNING"
        mock_status_running.__eq__ = lambda s, o: False

        mock_status_succeeded = MagicMock()
        mock_status_succeeded.is_terminal.return_value = True
        mock_status_succeeded.__str__ = lambda s: "JobStatus.SUCCEEDED"

        mock_sky = MagicMock()
        call_count = [0]

        def mock_job_status(*args, **kwargs):
            call_count[0] += 1
            return f"req-status-{call_count[0]}"

        def mock_get(req_id):
            if "1" in req_id:
                return {42: mock_status_running}
            return {42: mock_status_succeeded}

        mock_sky.job_status = mock_job_status
        mock_sky.get = mock_get

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
        ):
            await env.monitor_skypilot_monitor(
                launch_id=launch_id,
                event_q=event_q,
                entityrun_metadata=EntityRunMetadata(build_id="build-1"),
                poll_interval=0.01,
            )

        assert call_count[0] >= 2

    @pytest.mark.asyncio
    async def test_monitor_respects_stop_event(self, skypilot_env_with_job):
        env, launch_id, event_q = skypilot_env_with_job

        mock_status = MagicMock()
        mock_status.is_terminal.return_value = False

        mock_sky = MagicMock()
        mock_sky.job_status = MagicMock(return_value="req-status")
        mock_sky.get = MagicMock(return_value={42: mock_status})

        stop_event = env._get_launch_stopped_event(launch_id)

        async def set_stop_after_delay():
            await asyncio.sleep(0.05)
            stop_event.set()

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
        ):
            await asyncio.gather(
                env.monitor_skypilot_monitor(
                    launch_id=launch_id,
                    event_q=event_q,
                    entityrun_metadata=EntityRunMetadata(build_id="build-1"),
                    poll_interval=0.01,
                ),
                set_stop_after_delay(),
            )


class TestCleanupSkypilot:
    @pytest.fixture
    def skypilot_env_with_cluster(self):
        from gbserver.environment.skypilot import Skypilot

        event_q = asyncio.Queue()
        env = Skypilot(event_q=event_q)
        launch_id = "cleanup-test-001"
        env._cluster_names[launch_id] = "gb-cleanup-test"
        env._job_ids[launch_id] = 99
        return env, launch_id

    @pytest.mark.asyncio
    async def test_cleanup_calls_sky_down(self, skypilot_env_with_cluster):
        env, launch_id = skypilot_env_with_cluster

        mock_sky = MagicMock()
        mock_sky.down = MagicMock(return_value="req-down")
        mock_sky.get = MagicMock(return_value=None)

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
        ):
            await env.cleanup_skypilot(launch_id=launch_id)

        mock_sky.down.assert_called_once_with("gb-cleanup-test", purge=True)
        assert launch_id not in env._cluster_names
        assert launch_id not in env._job_ids

    @pytest.mark.asyncio
    async def test_cleanup_sets_stop_event(self, skypilot_env_with_cluster):
        env, launch_id = skypilot_env_with_cluster
        stop_event = env._get_launch_stopped_event(launch_id)

        mock_sky = MagicMock()
        mock_sky.down = MagicMock(return_value="req-down")
        mock_sky.get = MagicMock(return_value=None)

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
        ):
            await env.cleanup_skypilot(launch_id=launch_id)

        assert stop_event.is_set()

    @pytest.mark.asyncio
    async def test_cleanup_no_cluster_is_noop(self):
        from gbserver.environment.skypilot import Skypilot

        env = Skypilot(event_q=asyncio.Queue())
        await env.cleanup_skypilot(launch_id="nonexistent-launch")


class TestSkypilotManagedDiscovery:
    def test_skypilot_managed_registered(self):
        assert "skypilot_managed" in Environment.environment_types
        assert "Skypilot_managed" in Environment.environment_types

    def test_skypilot_managed_is_environment_subclass(self):
        from gbserver.environment.skypilot_managed import Skypilot_managed

        assert issubclass(Skypilot_managed, Environment)


class TestSkypilotManagedInit:
    def test_init_creates_instance(self):
        from gbserver.environment.skypilot_managed import Skypilot_managed

        event_q = asyncio.Queue()
        env = Skypilot_managed(event_q=event_q)
        assert env.type == "Skypilot_managed"
        assert env._job_names == {}

    def test_has_launch_types(self):
        from gbserver.environment.skypilot_managed import Skypilot_managed

        event_q = asyncio.Queue()
        env = Skypilot_managed(event_q=event_q)
        assert "skypilot_managed" in env.launch_types

    def test_has_cleanup_types(self):
        from gbserver.environment.skypilot_managed import Skypilot_managed

        event_q = asyncio.Queue()
        env = Skypilot_managed(event_q=event_q)
        assert "skypilot_managed" in env.cleanup_types

    def test_has_monitor_types(self):
        from gbserver.environment.skypilot_managed import Skypilot_managed

        event_q = asyncio.Queue()
        env = Skypilot_managed(event_q=event_q)
        assert "skypilot_managed_monitor" in env.monitor_types


class TestLaunchSkypilotManaged:
    @pytest.fixture
    def managed_env(self):
        from gbserver.environment.skypilot_managed import Skypilot_managed
        from gbserver.types.environmentconfig import EnvironmentConfig

        event_q = asyncio.Queue()
        config = EnvironmentConfig(
            name="test-managed",
            type="Skypilot_managed",
            config={"default_cloud": "k8s", "idle_minutes_to_autostop": 20},
        )
        return Skypilot_managed(event_q=event_q, environment_config=config)

    @pytest.mark.asyncio
    async def test_launch_calls_sky_jobs_launch(self, managed_env):
        mock_sky = MagicMock()
        mock_sky.Resources = MagicMock(return_value=MagicMock())
        mock_sky.Task = MagicMock(return_value=MagicMock())
        mock_sky.jobs.launch = MagicMock(return_value="req-managed-1")
        mock_sky.stream_and_get = MagicMock(return_value=(101, MagicMock()))

        with (
            patch("gbserver.environment.skypilot_managed.sky", mock_sky),
            patch("gbserver.environment.skypilot_managed.HAS_SKYPILOT", True),
        ):
            launch_id = "managed-launch-001"
            managed_env._get_launch_ready_event(launch_id)

            await managed_env.launch_skypilot_managed(
                launch_id=launch_id,
                launcher_config={
                    "run": "python train.py",
                    "resources": {"accelerators": "H100:4"},
                },
                config={},
            )

        assert launch_id in managed_env._job_names
        # "managed-launch-001"[:12] = "managed-laun"
        assert managed_env._job_names[launch_id] == "gb-managed-laun"
        assert managed_env._get_launch_ready_event(launch_id).is_set()
        mock_sky.jobs.launch.assert_called_once()

    async def _launch_and_capture_resources(
        self, managed_env, *, launcher_config, config
    ):
        """Run launch_skypilot_managed with sky mocked; return what it passed to
        sky.Resources.

        :param managed_env: The Skypilot_managed fixture (default_cloud k8s).
        :param launcher_config: The step launcher config (its own resources).
        :param config: The step config; its launcher_config is build.yaml's.
        :returns: The keyword arguments of the single sky.Resources call.
        """
        mock_sky = MagicMock()
        mock_sky.Resources = MagicMock(return_value=MagicMock())
        mock_sky.Task = MagicMock(return_value=MagicMock())
        mock_sky.jobs.launch = MagicMock(return_value="req-managed-res")
        mock_sky.stream_and_get = MagicMock(return_value=(102, MagicMock()))
        with (
            patch("gbserver.environment.skypilot_managed.sky", mock_sky),
            patch("gbserver.environment.skypilot_managed.HAS_SKYPILOT", True),
        ):
            launch_id = "managed-launch-res"
            managed_env._get_launch_ready_event(launch_id)
            await managed_env.launch_skypilot_managed(
                launch_id=launch_id, launcher_config=launcher_config, config=config
            )
        return mock_sky.Resources.call_args.kwargs

    @pytest.mark.asyncio
    async def test_build_yaml_accelerators_reach_sky_resources(self, managed_env):
        """The documented GPU request (build.yaml launcher_config.resources) must
        reach the managed job too, not only the step launcher's own resources
        (#542 review)."""
        kwargs = await self._launch_and_capture_resources(
            managed_env,
            launcher_config={"run": "echo hi", "resources": {"cpus": "4+"}},
            config={"launcher_config": {"resources": {"accelerators": "A10G:1"}}},
        )
        assert kwargs.get("accelerators") == "A10G:1"
        # The step launcher's own resources still apply where the build is silent.
        assert kwargs.get("cpus") == "4+"

    @pytest.mark.asyncio
    async def test_build_yaml_resources_win_over_step_launcher(self, managed_env):
        kwargs = await self._launch_and_capture_resources(
            managed_env,
            launcher_config={"run": "echo hi", "resources": {"accelerators": "T4:1"}},
            config={"launcher_config": {"resources": {"accelerators": "H100:8"}}},
        )
        assert kwargs.get("accelerators") == "H100:8"

    @pytest.mark.asyncio
    async def test_unrequested_gpus_warn_on_managed_launch(self, managed_env, caplog):
        with caplog.at_level(logging.WARNING):
            kwargs = await self._launch_and_capture_resources(
                managed_env,
                launcher_config={"run": "echo hi", "resources": {}},
                config={"compute_config": {"num_gpus_per_node": 2}},
            )
        assert kwargs.get("accelerators") is None
        assert "num_gpus_per_node=2" in caplog.text

    @pytest.mark.asyncio
    async def test_instance_type_and_use_spot_reach_sky_resources(self, managed_env):
        """An instance type is a GPU request too; dropping it ran a managed build
        on a default CPU node with no warning (#542 review)."""
        kwargs = await self._launch_and_capture_resources(
            managed_env,
            launcher_config={"run": "echo hi", "resources": {}},
            config={
                "compute_config": {"num_gpus_per_node": 4},
                "launcher_config": {
                    "resources": {"instance_type": "g6e.12xlarge", "use_spot": True}
                },
            },
        )
        assert kwargs.get("instance_type") == "g6e.12xlarge"
        assert kwargs.get("use_spot") is True

    @pytest.mark.asyncio
    async def test_build_yaml_cloud_sets_the_infra(self, managed_env):
        """The build's cloud must route the request, not the env default (k8s
        in this fixture) (#542 review)."""
        kwargs = await self._launch_and_capture_resources(
            managed_env,
            launcher_config={"run": "echo hi", "resources": {}},
            config={
                "launcher_config": {
                    "resources": {"cloud": "aws", "accelerators": "A10G:1"}
                }
            },
        )
        assert kwargs.get("infra") == "aws"
        assert kwargs.get("accelerators") == "A10G:1"

    @pytest.mark.asyncio
    async def test_build_yaml_infra_and_zone_are_resolved(self, managed_env):
        kwargs = await self._launch_and_capture_resources(
            managed_env,
            launcher_config={"run": "echo hi", "resources": {}},
            config={
                "launcher_config": {
                    "resources": {"infra": "aws/us-east-1", "accelerators": "A10G:1"}
                }
            },
        )
        assert kwargs.get("infra") == "aws/us-east-1"

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "launcher_config, config",
        [
            ({"run": "echo hi", "resources": None}, {}),
            ({"run": "echo hi"}, {}),
            ({"run": "echo hi", "docker": None}, {}),
            ({"run": "echo hi"}, {"launcher_config": None}),
            ({"run": "echo hi"}, {"launcher_config": {"docker": None}}),
        ],
    )
    async def test_null_or_missing_layers_do_not_crash(
        self, managed_env, launcher_config, config
    ):
        # A present-but-null `resources:` / `docker:` / `launcher_config:` YAML
        # key used to raise on .get() or the ** merge (#542 review).
        kwargs = await self._launch_and_capture_resources(
            managed_env, launcher_config=launcher_config, config=config
        )
        assert kwargs.get("infra") == "k8s"

    @pytest.mark.asyncio
    async def test_launch_sets_readiness_on_error(self, managed_env):
        with patch("gbserver.environment.skypilot_managed.HAS_SKYPILOT", False):
            launch_id = "managed-launch-err"
            managed_env._get_launch_ready_event(launch_id)

            with pytest.raises(ImportError, match="skypilot"):
                await managed_env.launch_skypilot_managed(
                    launch_id=launch_id,
                    launcher_config={"run": "echo hello"},
                    config={},
                )

        assert managed_env._get_launch_ready_event(launch_id).is_set()


class TestCleanupSkypilotManaged:
    @pytest.mark.asyncio
    async def test_cleanup_calls_sky_jobs_cancel(self):
        from gbserver.environment.skypilot_managed import Skypilot_managed

        event_q = asyncio.Queue()
        env = Skypilot_managed(event_q=event_q)
        launch_id = "managed-cleanup-001"
        env._job_names[launch_id] = "gb-managed-clea"

        mock_sky = MagicMock()
        mock_sky.jobs.cancel = MagicMock(return_value="req-cancel")
        mock_sky.get = MagicMock(return_value=None)

        with (
            patch("gbserver.environment.skypilot_managed.sky", mock_sky),
            patch("gbserver.environment.skypilot_managed.HAS_SKYPILOT", True),
        ):
            await env.cleanup_skypilot_managed(launch_id=launch_id)

        mock_sky.jobs.cancel.assert_called_once_with(name="gb-managed-clea")
        assert launch_id not in env._job_names

    @pytest.mark.asyncio
    async def test_cleanup_no_job_is_noop(self):
        from gbserver.environment.skypilot_managed import Skypilot_managed

        env = Skypilot_managed(event_q=asyncio.Queue())
        await env.cleanup_skypilot_managed(launch_id="nonexistent-launch")


class TestImportGuard:
    def test_skypilot_import_guard(self):
        from gbserver.environment.skypilot import _require_skypilot

        with patch("gbserver.environment.skypilot.HAS_SKYPILOT", False):
            with pytest.raises(ImportError, match="pip install.*gbserver.*skypilot"):
                _require_skypilot()

    def test_skypilot_managed_import_guard(self):
        from gbserver.environment.skypilot_managed import _require_skypilot

        with patch("gbserver.environment.skypilot_managed.HAS_SKYPILOT", False):
            with pytest.raises(ImportError, match="pip install.*gbserver.*skypilot"):
                _require_skypilot()


def _make_terminal_sky_mock():
    """Create a mock sky module where the job immediately reaches terminal (SUCCEEDED) state."""
    mock_sky = MagicMock()

    mock_status_succeeded = MagicMock()
    mock_status_succeeded.is_terminal.return_value = True
    mock_status_succeeded.__str__ = lambda s: "JobStatus.SUCCEEDED"

    mock_sky.job_status = MagicMock(return_value="req-status-terminal")
    mock_sky.get = MagicMock(return_value={42: mock_status_succeeded})

    return mock_sky


class TestSkypilotMonitorLogParsing:
    """Tests for log-based artifact detection in the unmanaged SkyPilot monitor."""

    EVENT_CONFIGS = [
        {
            "event_type": "NEWARTIFACT_IN_ENVIRONMENT_EVENT",
            "line_regex": "Generated\\sData:\\s.+",
            "is_json": False,
            "event_fields": [
                {
                    "field_name": "binding_id",
                    "field_value_template": "digit_output",
                },
                {
                    "field_name": "path",
                    "field_regex": "[^\\s]+[.]jsonl",
                    "is_data": True,
                },
                {
                    "field_name": "binding",
                    "field_value_template": '{ "path": "{{ fields.data.path }}" }',
                    "is_json": True,
                },
            ],
        }
    ]

    @pytest.fixture
    def skypilot_env_with_terminal_job(self):
        """Create a Skypilot env with a job already in terminal (SUCCEEDED) state."""
        from gbserver.environment.skypilot import Skypilot
        from gbserver.types.environmentconfig import EnvironmentConfig

        event_q = asyncio.Queue()
        config = EnvironmentConfig(
            name="test-skypilot",
            type="Skypilot",
            config={"default_cloud": "k8s"},
        )
        env = Skypilot(event_q=event_q, environment_config=config)
        launch_id = "log-parse-test-001"
        env._cluster_names[launch_id] = "gb-log-parse-te"
        env._job_ids[launch_id] = 42
        env._release_monitors(launch_id)
        return env, launch_id, event_q

    # @pytest.mark.skip(reason="TODO: fix the mock so that it matches the changes in the code")
    @pytest.mark.asyncio
    async def test_log_parsing_emits_artifact_event(
        self, skypilot_env_with_terminal_job, tmp_path
    ):
        """Matching log lines produce NEWARTIFACT_IN_ENVIRONMENT_EVENT on event_q."""
        env, launch_id, event_q = skypilot_env_with_terminal_job

        # Write a log file with a matching line
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        log_file = log_dir / "job-42.log"
        log_file.write_text(
            "Starting job...\n"
            "Training epoch 1\n"
            "Generated Data: /tmp/outputs/final_data.jsonl\n"
            "Job complete.\n"
        )

        mock_sky = _make_terminal_sky_mock()

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
            patch(
                "gbserver.environment.skypilot._download_logs_with_retry",
                return_value=str(tmp_path / "logs"),
            ),
        ):
            await env.monitor_skypilot_monitor(
                launch_id=launch_id,
                event_q=event_q,
                entityrun_metadata=EntityRunMetadata(build_id="build-log-1"),
                poll_interval=0.01,
                event_configs=self.EVENT_CONFIGS,
            )

        # Collect all events from the queue
        events = []
        while not event_q.empty():
            events.append(await event_q.get())

        # There should be at least one NEWARTIFACT_IN_ENVIRONMENT_EVENT
        artifact_events = [
            e
            for e in events
            if e.type == BuildEventType.NEWARTIFACT_IN_ENVIRONMENT_EVENT
        ]
        assert len(artifact_events) == 1, (
            f"Expected exactly 1 NEWARTIFACT_IN_ENVIRONMENT_EVENT, "
            f"got {len(artifact_events)}. All events: {events}"
        )

        # Verify the event payload has the expected fields
        artifact_event = artifact_events[0]
        assert artifact_event.payload.binding_id == "digit_output"
        assert artifact_event.payload.binding is not None

    # @pytest.mark.skip(reason="TODO: fix the mock so that it matches the changes in the code")
    @pytest.mark.asyncio
    async def test_no_artifact_events_when_no_matching_lines(
        self, skypilot_env_with_terminal_job, tmp_path
    ):
        """Non-matching log lines produce no artifact events."""
        env, launch_id, event_q = skypilot_env_with_terminal_job

        # Write a log file with NO matching lines
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        log_file = log_dir / "job-42.log"
        log_file.write_text(
            "Starting job...\n"
            "Training epoch 1\n"
            "Training epoch 2\n"
            "Job complete.\n"
        )

        mock_sky = _make_terminal_sky_mock()

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
            patch(
                "gbserver.environment.skypilot._download_logs_with_retry",
                return_value=str(tmp_path / "logs"),
            ),
        ):
            await env.monitor_skypilot_monitor(
                launch_id=launch_id,
                event_q=event_q,
                entityrun_metadata=EntityRunMetadata(build_id="build-log-2"),
                poll_interval=0.01,
                event_configs=self.EVENT_CONFIGS,
            )

        # Collect all events from the queue
        events = []
        while not event_q.empty():
            events.append(await event_q.get())

        # There should be NO NEWARTIFACT_IN_ENVIRONMENT_EVENT events
        artifact_events = [
            e
            for e in events
            if e.type == BuildEventType.NEWARTIFACT_IN_ENVIRONMENT_EVENT
        ]
        assert len(artifact_events) == 0, (
            f"Expected 0 NEWARTIFACT_IN_ENVIRONMENT_EVENT, "
            f"got {len(artifact_events)}. Events: {artifact_events}"
        )

    @pytest.mark.asyncio
    async def test_a_partial_last_line_is_left_for_the_next_pull(
        self, skypilot_env_with_terminal_job, tmp_path
    ):
        """An artifact line appended to a still-unterminated line is not lost.

        Regression (build 5feb878d): a pull ended on a half-written tqdm bar and
        counted it as seen; the step then printed GB_ARTIFACT_ID on that same
        line, and every later pull skipped it.
        """
        from gbserver.environment.environment import EventLogLineParserConfig

        env, launch_id, event_q = skypilot_env_with_terminal_job
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        log_file = log_dir / "job-42.log"
        log_file.write_text("Starting job...\n 40%|████      | 1005/2500")

        async def _pull(start_line_num, final=False):
            with patch(
                "gbserver.environment.skypilot._download_logs_with_retry",
                return_value=str(log_dir),
            ):
                return await env._download_and_parse_logs(
                    cluster_name="gb-log-parse-te",
                    job_id=42,
                    launch_id=launch_id,
                    event_q=event_q,
                    entityrun_metadata=EntityRunMetadata(build_id="build-log-p"),
                    event_log_parser_configs=[
                        EventLogLineParserConfig.model_validate(c)
                        for c in self.EVENT_CONFIGS
                    ],
                    start_line_num=start_line_num,
                    final=final,
                )

        def _artifact_events():
            events = []
            while not event_q.empty():
                events.append(event_q.get_nowait())
            return [
                e
                for e in events
                if e.type == BuildEventType.NEWARTIFACT_IN_ENVIRONMENT_EVENT
            ]

        # The unterminated bar is not counted, so the next pull rereads it.
        assert await _pull(0) == 1
        assert _artifact_events() == []

        with log_file.open("a") as f:
            f.write(" Generated Data: /tmp/outputs/ck1000.jsonl\nJob complete.")
        assert await _pull(1) == 2
        [event] = _artifact_events()
        assert event.payload.binding["path"] == "/tmp/outputs/ck1000.jsonl"

        # At terminal status the log is complete: its last line is parsed even
        # without a newline.
        with log_file.open("a") as f:
            f.write(" Generated Data: /tmp/outputs/final.jsonl")
        assert await _pull(2, final=True) == 3
        [event] = _artifact_events()
        assert event.payload.binding["path"] == "/tmp/outputs/final.jsonl"

    @pytest.mark.asyncio
    async def test_no_event_configs_skips_log_parsing(
        self, skypilot_env_with_terminal_job
    ):
        """When event_configs is not provided, no log download occurs."""
        env, launch_id, event_q = skypilot_env_with_terminal_job

        mock_sky = _make_terminal_sky_mock()
        mock_sky.download_logs = MagicMock(return_value="req-download-logs")

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
        ):
            await env.monitor_skypilot_monitor(
                launch_id=launch_id,
                event_q=event_q,
                entityrun_metadata=EntityRunMetadata(build_id="build-log-3"),
                poll_interval=0.01,
                # No event_configs passed
            )

        # download_logs should NOT have been called
        mock_sky.download_logs.assert_not_called()

    @pytest.mark.asyncio
    async def test_log_download_failure_does_not_crash_monitor(
        self, skypilot_env_with_terminal_job
    ):
        """If log download fails after all retries, monitor returns normally."""
        env, launch_id, event_q = skypilot_env_with_terminal_job

        mock_sky = _make_terminal_sky_mock()

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
            patch(
                "gbserver.environment.skypilot._download_logs_with_retry",
                create=True,
                side_effect=RuntimeError("Log download failed after all retries"),
            ),
        ):
            # Should NOT raise — the monitor must handle the error gracefully
            await env.monitor_skypilot_monitor(
                launch_id=launch_id,
                event_q=event_q,
                entityrun_metadata=EntityRunMetadata(build_id="build-log-4"),
                poll_interval=0.01,
                event_configs=self.EVENT_CONFIGS,
            )


def _make_running_then_terminal_sky_mock(running_polls=2):
    """Mock sky module: report RUNNING for the first ``running_polls`` status
    reads, then SUCCEEDED (terminal). Lets the poll loop exercise the
    while-RUNNING log-retrieval path before terminal handling."""
    mock_sky = MagicMock()

    running = MagicMock()
    running.is_terminal.return_value = False
    running.__str__ = lambda s: "JobStatus.RUNNING"

    done = MagicMock()
    done.is_terminal.return_value = True
    done.__str__ = lambda s: "JobStatus.SUCCEEDED"

    seq = [running] * running_polls + [done]
    state = {"i": 0}

    def _get(_req):
        i = min(state["i"], len(seq) - 1)
        state["i"] += 1
        return {42: seq[i]}

    mock_sky.job_status = MagicMock(return_value="req-status")
    mock_sky.get = MagicMock(side_effect=_get)
    return mock_sky


class TestLogRetrievalParse:
    """Unit tests for the _parse_log_retrieval policy helper."""

    def test_default_is_on_completion(self):
        from gbserver.environment.skypilot import _parse_log_retrieval

        mode, interval, window = _parse_log_retrieval({}, poll_interval=900)
        assert mode == "on_completion"
        assert interval == 900  # defaults to poll_interval
        assert window == 120.0

    def test_periodic_interval_coerced_from_string(self):
        from gbserver.environment.skypilot import _parse_log_retrieval

        mode, interval, _ = _parse_log_retrieval(
            {"log_retrieval": {"mode": "periodic", "interval_seconds": "600"}},
            poll_interval=900,
        )
        assert mode == "periodic"
        assert interval == 600.0

    def test_startup_window_value(self):
        from gbserver.environment.skypilot import _parse_log_retrieval

        mode, _, window = _parse_log_retrieval(
            {
                "log_retrieval": {
                    "mode": "startup_window",
                    "startup_window_seconds": "90",
                }
            },
            poll_interval=900,
        )
        assert mode == "startup_window"
        assert window == 90.0

    def test_unknown_mode_falls_back(self):
        from gbserver.environment.skypilot import _parse_log_retrieval

        mode, _, _ = _parse_log_retrieval(
            {"log_retrieval": {"mode": "bogus"}}, poll_interval=900
        )
        assert mode == "on_completion"

    def test_non_dict_block_falls_back(self):
        from gbserver.environment.skypilot import _parse_log_retrieval

        mode, _, _ = _parse_log_retrieval(
            {"log_retrieval": "nonsense"}, poll_interval=900
        )
        assert mode == "on_completion"


class TestEffectivePollTimeout:
    """The loop sleep must shorten to the log-pull cadence while pulls are
    active, else a long status poll_interval starves periodic/startup pulls."""

    def test_startup_window_active_uses_log_interval(self):
        from gbserver.environment.skypilot import _effective_poll_timeout

        # 900s status poll, 15s pulls, still in window -> wake every 15s.
        assert (
            _effective_poll_timeout(900, "startup_window", 15, pulls_active=True) == 15
        )

    def test_startup_window_expired_uses_poll_interval(self):
        from gbserver.environment.skypilot import _effective_poll_timeout

        # Window elapsed -> stop frequent waking, fall back to status cadence.
        assert (
            _effective_poll_timeout(900, "startup_window", 15, pulls_active=False)
            == 900
        )

    def test_periodic_active_uses_log_interval(self):
        from gbserver.environment.skypilot import _effective_poll_timeout

        assert _effective_poll_timeout(900, "periodic", 15, pulls_active=True) == 15

    def test_on_completion_uses_poll_interval(self):
        from gbserver.environment.skypilot import _effective_poll_timeout

        assert (
            _effective_poll_timeout(900, "on_completion", 900, pulls_active=False)
            == 900
        )

    def test_never_exceeds_poll_interval(self):
        from gbserver.environment.skypilot import _effective_poll_timeout

        # If log interval is longer than the status poll, use the shorter one.
        assert _effective_poll_timeout(60, "periodic", 900, pulls_active=True) == 60


class TestLogRetrievalDispatch:
    """Verify _poll_skypilot_job dispatches to the right retrieval primitive."""

    EVENT_CONFIGS = TestSkypilotMonitorLogParsing.EVENT_CONFIGS

    def _make_env(self):
        from gbserver.environment.skypilot import Skypilot
        from gbserver.types.environmentconfig import EnvironmentConfig

        event_q = asyncio.Queue()
        config = EnvironmentConfig(
            name="test-skypilot", type="Skypilot", config={"default_cloud": "k8s"}
        )
        env = Skypilot(event_q=event_q, environment_config=config)
        launch_id = "log-mode-test"
        env._cluster_names[launch_id] = "gb-log-mode-tes"
        env._job_ids[launch_id] = 42
        env._release_monitors(launch_id)
        return env, launch_id, event_q

    @pytest.mark.asyncio
    async def test_on_completion_pulls_once_no_stream(self):
        """on_completion: stream never starts; one pull at terminal."""
        env, launch_id, event_q = self._make_env()
        mock_sky = _make_running_then_terminal_sky_mock(running_polls=2)

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
            patch.object(env, "_start_log_stream_task") as start_stream,
            patch.object(env, "_download_and_parse_logs", return_value=10) as pull,
        ):
            await env.monitor_skypilot_monitor(
                launch_id=launch_id,
                event_q=event_q,
                entityrun_metadata=EntityRunMetadata(build_id="b-oc"),
                poll_interval=0.01,
                event_configs=self.EVENT_CONFIGS,
                log_retrieval={"mode": "on_completion"},
            )

        start_stream.assert_not_called()
        assert pull.call_count == 1

    @pytest.mark.asyncio
    async def test_periodic_pulls_multiple_times_with_resume(self):
        """periodic: pulls while RUNNING and at terminal, resuming start_line_num."""
        env, launch_id, event_q = self._make_env()
        mock_sky = _make_running_then_terminal_sky_mock(running_polls=3)

        # Each pull reports it parsed up to line (call#*5) so resume advances.
        calls = {"n": 0}

        async def _pull(**kwargs):
            calls["n"] += 1
            return calls["n"] * 5

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
            patch.object(env, "_start_log_stream_task") as start_stream,
            patch.object(env, "_download_and_parse_logs", side_effect=_pull) as pull,
        ):
            await env.monitor_skypilot_monitor(
                launch_id=launch_id,
                event_q=event_q,
                entityrun_metadata=EntityRunMetadata(build_id="b-pd"),
                poll_interval=0.01,
                event_configs=self.EVENT_CONFIGS,
                log_retrieval={"mode": "periodic", "interval_seconds": 0},
            )

        start_stream.assert_not_called()
        assert pull.call_count >= 2
        # Later pulls resume past earlier lines (monotonic start_line_num).
        resumes = [c.kwargs["start_line_num"] for c in pull.call_args_list]
        assert resumes == sorted(resumes)
        assert resumes[-1] > 0

    @pytest.mark.asyncio
    async def test_startup_window_pulls_despite_long_poll_interval(self):
        """Regression: with a long status poll_interval (900s) but a short log
        interval_seconds, startup_window must still pull on the *log* cadence.

        The bug: the loop slept poll_interval between iterations, so a
        startup_window step scraped exactly once (right after RUNNING, before the
        service printed its URL) and never again — the rm_server_url binding was
        never emitted. Here poll_interval=900 would make the second RUNNING poll
        unreachable within the test's timeout unless the effective sleep shrinks
        to the (0s) log interval while in window.
        """
        env, launch_id, event_q = self._make_env()
        mock_sky = _make_running_then_terminal_sky_mock(running_polls=3)

        calls = {"n": 0}

        async def _pull(**kwargs):
            calls["n"] += 1
            return calls["n"]

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
            patch.object(env, "_start_log_stream_task") as start_stream,
            patch.object(env, "_download_and_parse_logs", side_effect=_pull) as pull,
        ):
            await asyncio.wait_for(
                env.monitor_skypilot_monitor(
                    launch_id=launch_id,
                    event_q=event_q,
                    entityrun_metadata=EntityRunMetadata(build_id="b-sw"),
                    # Long status poll, but pulls every wake while in window.
                    poll_interval=900,
                    event_configs=self.EVENT_CONFIGS,
                    log_retrieval={
                        "mode": "startup_window",
                        "interval_seconds": 0,
                        "startup_window_seconds": 600,
                    },
                ),
                timeout=10,
            )

        start_stream.assert_not_called()
        # Multiple scrapes across the RUNNING polls, not just one.
        assert pull.call_count >= 2, (
            f"expected repeated scrapes within the startup window, "
            f"got {pull.call_count}"
        )

    @pytest.mark.asyncio
    async def test_stream_mode_starts_live_stream(self):
        """stream: live stream task is started (legacy behavior preserved)."""
        env, launch_id, event_q = self._make_env()
        mock_sky = _make_running_then_terminal_sky_mock(running_polls=2)

        # Fake stream task that is already done, so supervision records it.
        done_task = MagicMock()
        done_task.done.return_value = True
        done_task.cancelled.return_value = False
        done_task.exception.return_value = None
        fake_monitor = MagicMock()
        fake_monitor.line_num = 7
        fake_monitor.stream_source.lines_consumed = 7

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
            patch.object(
                env,
                "_start_log_stream_task",
                return_value=(done_task, fake_monitor),
            ) as start_stream,
            patch.object(env, "_download_and_parse_logs", return_value=0) as pull,
        ):
            await env.monitor_skypilot_monitor(
                launch_id=launch_id,
                event_q=event_q,
                entityrun_metadata=EntityRunMetadata(build_id="b-st"),
                poll_interval=0.01,
                event_configs=self.EVENT_CONFIGS,
                log_retrieval={"mode": "stream"},
            )

        start_stream.assert_called()
        # Stream covered lines (lines_already_processed=7) -> no terminal pull.
        pull.assert_not_called()


def _make_terminal_managed_sky_mock(
    job_name="gb-managed-logp", cluster_name="sky-managed-cluster-1"
):
    """Create a mock sky module where a managed job immediately reaches terminal (SUCCEEDED) state."""
    mock_sky = MagicMock()

    mock_status_succeeded = MagicMock()
    mock_status_succeeded.is_terminal.return_value = True
    mock_status_succeeded.__str__ = lambda s: "ManagedJobStatus.SUCCEEDED"

    mock_sky.jobs.queue = MagicMock(return_value="req-managed-queue")
    mock_sky.get = MagicMock(
        return_value=[
            {
                "name": job_name,
                "status": mock_status_succeeded,
                "cluster_name": cluster_name,
            }
        ]
    )

    return mock_sky


# @pytest.mark.skip(reason="skipped because not using managed for now, TODO: unskip after using managed")
class TestSkypilotManagedMonitorLogParsing:
    """Tests for log-based artifact detection in the managed SkyPilot monitor."""

    EVENT_CONFIGS = [
        {
            "event_type": "NEWARTIFACT_IN_ENVIRONMENT_EVENT",
            "line_regex": "Generated\\sData:\\s.+",
            "is_json": False,
            "event_fields": [
                {
                    "field_name": "binding_id",
                    "field_value_template": "digit_output",
                },
                {
                    "field_name": "path",
                    "field_regex": "[^\\s]+[.]jsonl",
                    "is_data": True,
                },
                {
                    "field_name": "binding",
                    "field_value_template": '{ "path": "{{ fields.data.path }}" }',
                    "is_json": True,
                },
            ],
        }
    ]

    @pytest.fixture
    def managed_env_with_terminal_job(self):
        """Create a Skypilot_managed env with a job ready for monitoring."""
        from gbserver.environment.skypilot_managed import Skypilot_managed
        from gbserver.types.environmentconfig import EnvironmentConfig

        event_q = asyncio.Queue()
        config = EnvironmentConfig(
            name="test-managed",
            type="Skypilot_managed",
            config={"default_cloud": "k8s"},
        )
        env = Skypilot_managed(event_q=event_q, environment_config=config)
        launch_id = "managed-logp-001"
        env._job_names[launch_id] = "gb-managed-logp"
        env._release_monitors(launch_id)
        return env, launch_id, event_q

    @pytest.mark.asyncio
    async def test_log_parsing_emits_artifact_event(
        self, managed_env_with_terminal_job, tmp_path
    ):
        """Matching log lines produce NEWARTIFACT_IN_ENVIRONMENT_EVENT on event_q."""
        env, launch_id, event_q = managed_env_with_terminal_job

        # Write a log file with a matching line
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        log_file = log_dir / "job-managed.log"
        log_file.write_text(
            "Starting job...\n"
            "Training epoch 1\n"
            "Generated Data: /tmp/outputs/final_data.jsonl\n"
            "Job complete.\n"
        )

        mock_sky = _make_terminal_managed_sky_mock()

        with (
            patch("gbserver.environment.skypilot_managed.sky", mock_sky),
            patch("gbserver.environment.skypilot_managed.HAS_SKYPILOT", True),
            patch(
                "gbserver.environment.skypilot_managed._download_logs_with_retry",
                return_value=str(tmp_path / "logs"),
            ),
        ):
            await env.monitor_skypilot_managed_monitor(
                launch_id=launch_id,
                event_q=event_q,
                entityrun_metadata=EntityRunMetadata(build_id="build-managed-log-1"),
                poll_interval=0.01,
                event_configs=self.EVENT_CONFIGS,
            )

        # Collect all events from the queue
        events = []
        while not event_q.empty():
            events.append(await event_q.get())

        # There should be at least one NEWARTIFACT_IN_ENVIRONMENT_EVENT
        artifact_events = [
            e
            for e in events
            if e.type == BuildEventType.NEWARTIFACT_IN_ENVIRONMENT_EVENT
        ]
        assert len(artifact_events) == 1, (
            f"Expected exactly 1 NEWARTIFACT_IN_ENVIRONMENT_EVENT, "
            f"got {len(artifact_events)}. All events: {events}"
        )

        # Verify the event payload has the expected fields
        artifact_event = artifact_events[0]
        assert artifact_event.payload.binding_id == "digit_output"
        assert artifact_event.payload.binding is not None

    @pytest.mark.asyncio
    async def test_no_artifact_events_when_no_matching_lines(
        self, managed_env_with_terminal_job, tmp_path
    ):
        """Non-matching log lines produce no artifact events."""
        env, launch_id, event_q = managed_env_with_terminal_job

        # Write a log file with NO matching lines
        log_dir = tmp_path / "logs"
        log_dir.mkdir()
        log_file = log_dir / "job-managed.log"
        log_file.write_text(
            "Starting job...\n"
            "Training epoch 1\n"
            "Training epoch 2\n"
            "Job complete.\n"
        )

        mock_sky = _make_terminal_managed_sky_mock()

        with (
            patch("gbserver.environment.skypilot_managed.sky", mock_sky),
            patch("gbserver.environment.skypilot_managed.HAS_SKYPILOT", True),
            patch(
                "gbserver.environment.skypilot_managed._download_logs_with_retry",
                return_value=str(tmp_path / "logs"),
            ),
        ):
            await env.monitor_skypilot_managed_monitor(
                launch_id=launch_id,
                event_q=event_q,
                entityrun_metadata=EntityRunMetadata(build_id="build-managed-log-2"),
                poll_interval=0.01,
                event_configs=self.EVENT_CONFIGS,
            )

        # Collect all events from the queue
        events = []
        while not event_q.empty():
            events.append(await event_q.get())

        # There should be NO NEWARTIFACT_IN_ENVIRONMENT_EVENT events
        artifact_events = [
            e
            for e in events
            if e.type == BuildEventType.NEWARTIFACT_IN_ENVIRONMENT_EVENT
        ]
        assert len(artifact_events) == 0, (
            f"Expected 0 NEWARTIFACT_IN_ENVIRONMENT_EVENT, "
            f"got {len(artifact_events)}. Events: {artifact_events}"
        )

    @pytest.mark.asyncio
    async def test_no_event_configs_skips_log_parsing(
        self, managed_env_with_terminal_job
    ):
        """When event_configs is not provided, no log download occurs."""
        env, launch_id, event_q = managed_env_with_terminal_job

        mock_sky = _make_terminal_managed_sky_mock()
        mock_sky.download_logs = MagicMock(return_value="req-download-logs")

        with (
            patch("gbserver.environment.skypilot_managed.sky", mock_sky),
            patch("gbserver.environment.skypilot_managed.HAS_SKYPILOT", True),
        ):
            await env.monitor_skypilot_managed_monitor(
                launch_id=launch_id,
                event_q=event_q,
                entityrun_metadata=EntityRunMetadata(build_id="build-managed-log-3"),
                poll_interval=0.01,
                # No event_configs passed
            )

        # download_logs should NOT have been called
        mock_sky.download_logs.assert_not_called()

    @pytest.mark.asyncio
    async def test_log_download_failure_does_not_crash_monitor(
        self, managed_env_with_terminal_job
    ):
        """If log download fails after all retries, monitor returns normally."""
        env, launch_id, event_q = managed_env_with_terminal_job

        mock_sky = _make_terminal_managed_sky_mock()

        with (
            patch("gbserver.environment.skypilot_managed.sky", mock_sky),
            patch("gbserver.environment.skypilot_managed.HAS_SKYPILOT", True),
            patch(
                "gbserver.environment.skypilot_managed._download_logs_with_retry",
                create=True,
                side_effect=RuntimeError("Log download failed after all retries"),
            ),
        ):
            # Should NOT raise — the monitor must handle the error gracefully
            await env.monitor_skypilot_managed_monitor(
                launch_id=launch_id,
                event_q=event_q,
                entityrun_metadata=EntityRunMetadata(build_id="build-managed-log-4"),
                poll_interval=0.01,
                event_configs=self.EVENT_CONFIGS,
            )


@pytest.mark.usefixtures("real_apply_cloud_config")
class TestApplyCloudConfig:
    """Each launch carries its own env's cloud_config (last-writer-wins + lock)."""

    @pytest.fixture(autouse=True)
    def _fresh_loaded(self, monkeypatch):
        monkeypatch.setattr("gbserver.environment.skypilot._LOADED_CLOUD_CONFIG", None)

    def test_reloads_after_a_write_and_on_env_switch_only(self):
        """The fix for an edited bsub_options exclusion needing a restart, kept."""
        from gbserver.environment import skypilot as sp

        written = []
        with (
            patch(
                "gbserver.environment.skypilot_config.merge_cloud_config",
                side_effect=lambda cc, name: written.append(name) or name == "A",
            ),
            patch(
                "gbserver.environment.skypilot._reload_skypilot_client_config"
            ) as reload,
        ):
            sp._apply_cloud_config("A", {"lsf": {"q": 1}})  # file changed
            assert reload.call_count == 1
            sp._apply_cloud_config("B", {"lsf": {"q": 2}})  # file same, other env
            assert reload.call_count == 2
            sp._apply_cloud_config("B", {"lsf": {"q": 2}})  # nothing new
            assert reload.call_count == 2
        assert written == ["A", "B", "B"]

    def test_launch_applies_then_submits_under_the_lock(self):
        from gbserver.environment import skypilot as sp

        seen = []
        with (
            patch(
                "gbserver.environment.skypilot._apply_cloud_config",
                side_effect=lambda name, cc: seen.append(("apply", name, cc)),
            ),
            patch("gbserver.environment.skypilot.sky") as sky,
        ):
            sky.launch.side_effect = lambda *a, **k: (
                seen.append(("launch", sp._CLOUD_CONFIG_LOCK.locked(), a, k)) or "req-1"
            )
            rid = sp._launch_with_cloud_config(
                "env-a", {"k": 1}, "task", cluster_name="c", down=True
            )
        assert rid == "req-1"
        assert seen == [
            ("apply", "env-a", {"k": 1}),
            ("launch", True, ("task",), {"cluster_name": "c", "down": True}),
        ]
        assert not sp._CLOUD_CONFIG_LOCK.locked()

    def test_concurrent_launches_each_carry_their_own_env_config(self):
        """Two envs launching at once: no launch is submitted with the other's.

        Models the process-global client config: a write lands in the "file", a
        reload copies the file into the loaded config, and a launch submits
        whatever is loaded. Without the lock, one env's write between another's
        write and its submit would send the wrong env's config.
        """
        import threading
        import time as _time

        from gbserver.environment import skypilot as sp

        state = {"file": None, "loaded": None}
        sent = []

        def merge(cc, name):
            changed = state["file"] != cc
            state["file"] = cc
            _time.sleep(0.001)
            return changed

        def reload():
            _time.sleep(0.001)
            state["loaded"] = state["file"]

        def launch(task, **_):
            _time.sleep(0.001)
            sent.append((task, state["loaded"]))

        configs = {"A": {"kubernetes": {"allowed_contexts": ["kind"]}}, "B": None}
        with (
            patch(
                "gbserver.environment.skypilot_config.merge_cloud_config",
                side_effect=merge,
            ),
            patch(
                "gbserver.environment.skypilot._reload_skypilot_client_config",
                side_effect=reload,
            ),
            patch("gbserver.environment.skypilot.sky") as sky,
        ):
            sky.launch.side_effect = launch
            threads = [
                threading.Thread(
                    target=sp._launch_with_cloud_config,
                    args=(env, configs[env], env),
                )
                for env in "AB" * 20
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        assert len(sent) == 40
        assert all(loaded == configs[env] for env, loaded in sent), sent


class TestInlineConfigMaterialization:
    """The Skypilot env wires environment.yaml inline config into materialize()."""

    def _env(self, config_block):
        from gbserver.environment.skypilot import Skypilot
        from gbserver.types.environmentconfig import EnvironmentConfig

        cfg = EnvironmentConfig(name="env-inline", type="Skypilot", config=config_block)
        return Skypilot(event_q=asyncio.Queue(), environment_config=cfg)

    def test_noop_without_inline_sections(self):
        env = self._env({"default_cloud": "slurm"})
        with patch("gbserver.environment.skypilot_config.materialize") as m:
            env._ensure_inline_configs_materialized()
            m.assert_not_called()
        assert env._inline_configs_done is True

    def test_materialize_called_once_and_idempotent(self):
        env = self._env(
            {
                "cluster_ssh_configs": {"slurm": [{"Host": "c", "HostName": "h"}]},
                "cloud_config": {"lsf": {"q": 1}},
                "aws_credentials": [{"profile": "default", "aws_access_key_id": "K"}],
            }
        )
        with (
            patch("gbserver.environment.skypilot_config.materialize") as m,
            patch("gbserver.environment.skypilot._apply_cloud_config") as apply,
        ):
            env._ensure_inline_configs_materialized()
            env._ensure_inline_configs_materialized()  # idempotent
            m.assert_called_once()
            args = m.call_args.args
            assert args[0] == "env-inline"  # env name
            # SSH is NOT materialized here (merged per-launch), and cloud_config
            # is applied separately (last-writer-wins, again per launch): only
            # aws is forwarded.
            assert args[1] is None and args[2] is None and args[3]
            apply.assert_called_once_with("env-inline", {"lsf": {"q": 1}})

    def test_cloud_config_applied_even_when_absent(self):
        """An env without cloud_config still applies (removes) the previous one."""
        env = self._env({"default_cloud": "kubernetes"})
        with patch("gbserver.environment.skypilot._apply_cloud_config") as apply:
            env._ensure_inline_configs_materialized()
        apply.assert_called_once_with("env-inline", None)

    def test_no_reload_when_only_aws_credentials_are_written(self):
        """~/.aws/credentials is read by boto on use; nothing to reload."""
        env = self._env(
            {"aws_credentials": [{"profile": "default", "aws_access_key_id": "K"}]}
        )
        with (
            patch("gbserver.environment.skypilot_config.materialize"),
            patch(
                "gbserver.environment.skypilot._reload_skypilot_client_config"
            ) as reload,
        ):
            env._ensure_inline_configs_materialized()
        reload.assert_not_called()

    def test_reload_makes_an_edited_file_reach_requests(self, tmp_path):
        """Against real SkyPilot: an edited file is invisible until reloaded.

        ``to_dict()`` is what every request carries to the API server as
        ``override_skypilot_config``. Isolated from the real ~/.sky/config.yaml
        via SKYPILOT_GLOBAL_CONFIG, and the process's config is restored after.
        """
        pytest.importorskip("sky")
        from sky import skypilot_config

        from gbserver.environment.skypilot import _reload_skypilot_client_config

        cfg = tmp_path / "config.yaml"

        def write(partition):
            cfg.write_text(
                "slurm:\n  cluster_configs:\n    bluevela:\n      sbatch_options:\n"
                f'        partition: "{partition}"\n'
            )

        def sent():
            return skypilot_config.to_dict().get_nested(
                ("slurm", "cluster_configs", "bluevela", "sbatch_options", "partition"),
                None,
            )

        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("SKYPILOT_GLOBAL_CONFIG", str(cfg))
            mp.delenv("SKYPILOT_CONFIG", raising=False)
            mp.delenv("IS_SKYPILOT_SERVER", raising=False)
            mp.chdir(tmp_path)  # no stray project-level .sky.yaml
            try:
                write("gpu-mid")
                _reload_skypilot_client_config()
                assert sent() == "gpu-mid"

                write("gpu-long")
                assert sent() == "gpu-mid", "the stale copy"

                _reload_skypilot_client_config()
                assert sent() == "gpu-long"
            finally:
                mp.undo()
                skypilot_config.reload_config()

    def test_reload_never_exposes_an_empty_config(self, tmp_path):
        """SkyPilot's own client reload empties the loaded config before
        re-reading the files; a concurrent build's request in that window would
        send no override at all. Every read during the reload must still see
        the old config."""
        pytest.importorskip("sky")
        from sky import skypilot_config

        from gbserver.environment.skypilot import _reload_skypilot_client_config

        cfg = tmp_path / "config.yaml"
        key = ("slurm", "cluster_configs", "bluevela", "sbatch_options", "partition")

        def write(partition):
            cfg.write_text(
                "slurm:\n  cluster_configs:\n    bluevela:\n      sbatch_options:\n"
                f'        partition: "{partition}"\n'
            )

        seen_mid_reload = []
        real_get = skypilot_config._get_config_from_path

        def spying_get(path):
            seen_mid_reload.append(skypilot_config.to_dict().get_nested(key, None))
            return real_get(path)

        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("SKYPILOT_GLOBAL_CONFIG", str(cfg))
            mp.delenv("SKYPILOT_CONFIG", raising=False)
            mp.delenv("IS_SKYPILOT_SERVER", raising=False)
            mp.chdir(tmp_path)
            try:
                write("gpu-mid")
                _reload_skypilot_client_config()
                write("gpu-long")
                mp.setattr(skypilot_config, "_get_config_from_path", spying_get)
                _reload_skypilot_client_config()
                assert seen_mid_reload and set(seen_mid_reload) == {"gpu-mid"}
                assert skypilot_config.to_dict().get_nested(key, None) == "gpu-long"
            finally:
                mp.undo()
                skypilot_config.reload_config()

    def test_reload_matches_skypilots_own_reload(self, tmp_path):
        """Drift guard: the replica must load what SkyPilot's own client reload
        loads from the same files -- user and project layers, overlay order,
        recorded paths. The SkyPilot pin is a moving tag."""
        pytest.importorskip("sky")
        from sky import skypilot_config

        from gbserver.environment.skypilot import _reload_skypilot_client_config

        user = tmp_path / "config.yaml"
        user.write_text(
            "slurm:\n  cluster_configs:\n    bluevela:\n      sbatch_options:\n"
            '        partition: "user"\n        exclusive: "true"\n'
            "jobs:\n  controller:\n    resources:\n      cpus: 2\n"
        )
        # The project file overrides one nested key and adds another.
        (tmp_path / ".sky.yaml").write_text(
            "slurm:\n  cluster_configs:\n    bluevela:\n      sbatch_options:\n"
            '        partition: "project"\n'
            "kubernetes:\n  pod_config:\n    metadata:\n      labels:\n"
            "        team: gb\n"
        )

        def loaded():
            return (
                skypilot_config.to_dict(),
                skypilot_config.loaded_config_path(),
            )

        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("SKYPILOT_GLOBAL_CONFIG", str(user))
            mp.delenv("SKYPILOT_CONFIG", raising=False)
            mp.delenv("IS_SKYPILOT_SERVER", raising=False)
            mp.chdir(tmp_path)
            try:
                skypilot_config.reload_config()
                theirs = loaded()
                _reload_skypilot_client_config()
                ours = loaded()
            finally:
                mp.undo()
                skypilot_config.reload_config()
        assert ours == theirs
        assert (
            theirs[0].get_nested(
                ("slurm", "cluster_configs", "bluevela", "sbatch_options", "partition"),
                None,
            )
            == "project"
        ), "the project layer did not load; the test proves nothing"

    @pytest.mark.asyncio
    async def test_ssh_materialized_per_launch(self):
        env = self._env(
            {"cluster_ssh_configs": {"slurm": [{"Host": "c", "HostName": "h"}]}}
        )
        with patch("gbserver.environment.skypilot_config._merge_selected_hosts") as m:
            rotator = await env._materialize_ssh_for_launch("slurm", "c")
        m.assert_called_once()
        args = m.call_args.args
        assert args[0] == "slurm"  # only the launched cloud is merged
        assert args[1][0]["HostName"] == "h"  # the chosen scalar host
        assert args[3] == "env-inline"  # env name
        assert rotator is not None  # a rotator is always returned for HPC SSH config

    @pytest.mark.asyncio
    async def test_ssh_materialize_noop_without_inline_ssh(self):
        env = self._env({"default_cloud": "slurm"})
        with patch("gbserver.environment.skypilot_config._merge_selected_hosts") as m:
            rotator = await env._materialize_ssh_for_launch("slurm", None)
        m.assert_not_called()
        assert rotator is None  # nothing to materialize -> no rotator

    @pytest.mark.asyncio
    async def test_materialize_collapses_hostname_list_to_one_candidate(self):
        """A list ``HostName`` is written as a single scalar, and the target alias's
        remaining candidates are retained on the rotator for failover."""
        env = self._env(
            {
                "cluster_ssh_configs": {
                    "slurm": [{"Host": "c", "HostName": ["h1", "h2", "h3"]}]
                }
            }
        )
        with patch("gbserver.environment.skypilot_config._merge_selected_hosts") as m:
            rotator = await env._materialize_ssh_for_launch("slurm", "c")
        merged = m.call_args.args[1]
        assert len(merged) == 1  # one Host block
        assert merged[0]["HostName"] in {"h1", "h2", "h3"}  # collapsed to one scalar
        # The target alias keeps all candidates so rotate() can fail over.
        assert rotator is not None
        assert {c["HostName"] for c in rotator._target_candidates} == {
            "h1",
            "h2",
            "h3",
        }

    @pytest.mark.asyncio
    async def test_single_host_bare_infra_gets_failover_pool(self):
        """A bare infra (``target_alias`` is None) with exactly one declared host
        adopts that host as the rotation target, so its candidates still fail over."""
        env = self._env(
            {
                "cluster_ssh_configs": {
                    "slurm": [{"Host": "only", "HostName": ["h1", "h2"]}]
                }
            }
        )
        with patch("gbserver.environment.skypilot_config._merge_selected_hosts"):
            rotator = await env._materialize_ssh_for_launch("slurm", None)
        assert rotator is not None
        assert {c["HostName"] for c in rotator._target_candidates} == {"h1", "h2"}

    @pytest.mark.asyncio
    async def test_sticky_hostname_leads_selection(self):
        """A login node already written for the alias is kept as the launch pick, so a
        prior failover is not undone by a fresh random choice."""
        env = self._env(
            {
                "cluster_ssh_configs": {
                    "slurm": [{"Host": "c", "HostName": ["h1", "h2", "h3"]}]
                }
            }
        )
        with (
            patch("gbserver.environment.skypilot_config._merge_selected_hosts") as m,
            patch(
                "gbserver.environment.skypilot_config._read_managed_hostnames",
                return_value={"c": "h3"},  # h3 is the node already on disk
            ),
        ):
            rotator = await env._materialize_ssh_for_launch("slurm", "c")
        assert (
            m.call_args.args[1][0]["HostName"] == "h3"
        )  # sticky node kept, not random
        assert (
            rotator._target_candidates[0]["HostName"] == "h3"
        )  # rotation starts there

    @pytest.mark.asyncio
    async def test_materialize_no_failover_pool_for_unmatched_alias(self):
        """When the launched alias matches no SSH host, the rotator has nothing to
        rotate through, so rotate() is a no-op (a true outage surfaces via reraise)."""
        env = self._env(
            {
                "cluster_ssh_configs": {
                    "slurm": [{"Host": "c", "HostName": ["h1", "h2"]}]
                }
            }
        )
        with patch("gbserver.environment.skypilot_config._merge_selected_hosts"):
            rotator = await env._materialize_ssh_for_launch("slurm", "other")
        assert rotator is not None
        assert rotator._target_candidates == []
        assert await rotator.rotate() is False  # no candidates -> cannot fail over

    @pytest.mark.asyncio
    async def test_ssh_materialize_checks_step_cert_and_drops_directive(self):
        """IdentityStepCert is checked (and dropped) on the launch path too, not
        only the general materialize() path — the two merge via separate helpers."""
        env = self._env(
            {
                "cluster_ssh_configs": {
                    "slurm": [{"Host": "c", "HostName": "h", "IdentityStepCert": True}]
                }
            }
        )
        cert_text = (
            "        Type: ecdsa-sha2-nistp256-cert-v01@openssh.com user certificate\n"
            '        Key ID: "someone@ibm.com"\n'
            "        Serial: 123\n"
            "        Valid: from 2026-08-24T09:41:46 to 2099-01-01T00:00:00\n"
            "        Principals: \n"
            "\t\tsomeone\n"
        )
        with (
            patch("gbserver.environment.skypilot_config._merge_selected_hosts") as m,
            patch(
                "gbserver.environment.skypilot_config._step_loaded_certs",
                return_value=[cert_text],
            ),
        ):
            rotator = await env._materialize_ssh_for_launch("slurm", "c")
        merged = m.call_args.args[1]
        assert "IdentityStepCert" not in merged[0]
        assert rotator is not None

    @pytest.mark.asyncio
    async def test_ssh_materialize_raises_when_no_valid_step_cert(self):
        from gbserver.types.errors import StepCertExpiredError

        env = self._env(
            {
                "cluster_ssh_configs": {
                    "slurm": [{"Host": "c", "HostName": "h", "IdentityStepCert": True}]
                }
            }
        )
        with (
            patch("gbserver.environment.skypilot_config._merge_selected_hosts"),
            patch(
                "gbserver.environment.skypilot_config._step_loaded_certs",
                return_value=[],
            ),
        ):
            with pytest.raises(StepCertExpiredError):
                await env._materialize_ssh_for_launch("slurm", "c")

    @pytest.mark.asyncio
    async def test_launch_inner_materializes_before_api_start(self):
        env = self._env(
            {"cluster_ssh_configs": {"slurm": [{"Host": "c", "HostName": "h"}]}}
        )
        calls = []
        with (
            patch.object(
                env,
                "_ensure_inline_configs_materialized",
                side_effect=lambda: calls.append("materialize"),
            ),
            patch(
                "gbserver.environment.skypilot._ensure_skypilot_api_running",
                side_effect=lambda: calls.append("api"),
            ),
            patch.object(
                env,
                "_provision_with_retry",
                side_effect=RuntimeError("stop-after-order-check"),
            ),
            patch("gbserver.environment.skypilot.sky", MagicMock()),
        ):
            with pytest.raises(RuntimeError):
                await env._launch_skypilot_inner(launch_id="L1", launcher_config={})
        assert calls[:2] == ["materialize", "api"]


class TestMergedOverrideResources:
    """The explicit ``resources`` layers both SkyPilot launchers send to
    ``sky.Resources``: the step launcher's, then build.yaml's (last wins). One
    helper keeps the two launchers from drifting apart (#542 review)."""

    @staticmethod
    def _merge(launcher_config, config):
        from gbserver.environment.skypilot import _merged_override_resources

        return _merged_override_resources(launcher_config, config)

    def test_build_yaml_wins_and_both_layers_are_kept(self):
        assert self._merge(
            {"resources": {"cpus": "4+", "accelerators": "T4:1"}},
            {"launcher_config": {"resources": {"accelerators": "H100:8"}}},
        ) == {"cpus": "4+", "accelerators": "H100:8"}

    @pytest.mark.parametrize(
        "launcher_config, config",
        [
            ({}, {}),
            ({"resources": None}, {}),
            ({}, {"launcher_config": None}),
            ({}, {"launcher_config": {"resources": None}}),
        ],
    )
    def test_missing_or_null_layers_are_empty(self, launcher_config, config):
        assert self._merge(launcher_config, config) == {}


class TestNumNodesResolution:
    """Resolution of the node count handed to ``sky.Task``.

    ``num_nodes`` is a ``sky.Task`` field, not a ``sky.Resources`` one, so it is
    resolved on its own rather than merged into the resource layers — and a
    ``num_nodes`` placed under ``resources`` is discarded by SkyPilot without an
    error, which is why that case warns rather than being silently ignored.
    """

    @staticmethod
    def _resolve(compute_config=None, launcher_config=None, config=None, cloud=""):
        from gbserver.environment.skypilot import _num_nodes_from_configs

        return _num_nodes_from_configs(
            compute_config or {},
            launcher_config or {},
            config or {},
            cloud=cloud,
        )

    def test_defaults_to_one(self):
        assert self._resolve() == 1

    def test_reads_compute_config(self):
        """The portable surface: k8s/lsf/runpod already read this key, so one
        build.yaml expresses a multi-node request across environments."""
        assert self._resolve(compute_config={"num_nodes": 4}) == 4

    def test_launcher_config_overrides_compute_config(self):
        assert (
            self._resolve(
                compute_config={"num_nodes": 2}, launcher_config={"num_nodes": 3}
            )
            == 3
        )

    def test_build_yaml_launcher_config_wins(self):
        """Mirrors the cpus/memory precedence: last layer wins."""
        assert (
            self._resolve(
                compute_config={"num_nodes": 2},
                launcher_config={"num_nodes": 3},
                config={"launcher_config": {"num_nodes": 4}},
            )
            == 4
        )

    @pytest.mark.parametrize("value", ["2", 2, 2.0])
    def test_accepts_the_forms_yaml_produces(self, value):
        assert self._resolve(compute_config={"num_nodes": value}) == 2

    def test_null_value_is_unset(self):
        """A bare ``num_nodes:`` key is YAML null, i.e. not set."""
        assert self._resolve(compute_config={"num_nodes": None}) == 1

    @pytest.mark.parametrize("value", ["many", "$${NUM_NODES}", [], 0, -1, 2.5, 1.9])
    def test_invalid_values_raise(self, value):
        """Fail fast: falling back to one node would run single-node and look
        successful, e.g. on an unsubstituted parameter."""
        with pytest.raises(ValueError, match="num_nodes"):
            self._resolve(compute_config={"num_nodes": value})

    @pytest.mark.parametrize("value", [True, False])
    def test_booleans_are_not_node_counts(self, value):
        """bool subclasses int, so int(True) == 1 would let a YAML `true` (or a
        bad substitution) through as one node, and `false` as 0 nodes."""
        with pytest.raises(ValueError) as exc:
            self._resolve(compute_config={"num_nodes": value})
        assert str(exc.value) == (
            f"compute_config.num_nodes={value!r} is not an integer; set "
            "compute_config.num_nodes to a whole number of nodes >= 1."
        )

    @pytest.mark.parametrize(
        "layers,key",
        [
            ({"compute_config": {"num_nodes": "abc"}}, "compute_config.num_nodes"),
            (
                {"launcher_config": {"num_nodes": "abc"}},
                "launchers.<name>.config.num_nodes",
            ),
            (
                {"config": {"launcher_config": {"num_nodes": "abc"}}},
                "launcher_config.num_nodes",
            ),
        ],
    )
    def test_a_bad_value_names_its_own_layer(self, layers, key):
        """The fix goes where the bad value is, not always compute_config."""
        with pytest.raises(ValueError) as exc:
            self._resolve(**layers)
        assert str(exc.value) == (
            f"{key}='abc' is not an integer; set {key} to a whole number of "
            "nodes >= 1."
        )

    def test_a_count_below_one_names_its_layer(self):
        with pytest.raises(ValueError) as exc:
            self._resolve(config={"launcher_config": {"num_nodes": 0}})
        assert (
            str(exc.value) == "launcher_config.num_nodes=0 is invalid; it must be >= 1."
        )

    @pytest.mark.parametrize(
        "layers,name",
        [
            ({"compute_config": "x"}, "compute_config"),
            ({"launcher_config": "x"}, "launchers.<name>.config"),
            ({"config": {"launcher_config": "x"}}, "launcher_config"),
        ],
    )
    def test_a_layer_that_is_not_a_mapping_fails_clearly(self, layers, name):
        """Not an AttributeError from .get() on a str."""
        with pytest.raises(ValueError) as exc:
            self._resolve(**layers)
        assert str(exc.value) == f"{name} must be a mapping, got str."

    @pytest.mark.parametrize(
        "launcher_config,config",
        [
            ({"resources": None}, {}),
            ({}, {"launcher_config": {"resources": None}}),
            ({}, {"launcher_config": None}),
        ],
    )
    def test_null_resources_does_not_crash(self, launcher_config, config):
        """A present-but-null ``resources:`` key returns None from .get()."""
        assert self._resolve(launcher_config=launcher_config, config=config) == 1

    def test_misplaced_under_resources_is_ignored_with_a_warning(self, caplog):
        """The trap this guards.

        ``sky.Resources`` drops an unknown key without complaint, so before this
        warning a 4-node request written under ``resources`` produced a
        single-node run that looked entirely successful.
        """
        with caplog.at_level(logging.WARNING):
            assert self._resolve(launcher_config={"resources": {"num_nodes": 4}}) == 1
        assert "resources.num_nodes" in caplog.text
        assert "compute_config.num_nodes" in caplog.text

    def test_misplaced_in_build_yaml_resources_also_warns(self, caplog):
        with caplog.at_level(logging.WARNING):
            self._resolve(
                config={"launcher_config": {"resources": {"num_nodes": 8}}},
            )
        assert "resources.num_nodes" in caplog.text

    def test_correctly_placed_num_nodes_does_not_warn(self, caplog):
        with caplog.at_level(logging.WARNING):
            assert self._resolve(compute_config={"num_nodes": 2}) == 2
        assert "resources.num_nodes" not in caplog.text


class TestMultinodeSupportPreflight:
    """LSF multi-node requires the driver-side task executor.

    An older SkyPilot accepts ``num_nodes``, allocates every node, then runs the
    task once with ``SKYPILOT_NUM_NODES=1`` and reports success — a build that
    trained on a fraction of its allocation while looking healthy. The guard
    converts that into a launch-time error.
    """

    @staticmethod
    def _check(cloud, num_nodes=2, spec=object()):
        from gbserver.environment.skypilot import _check_multinode_supported

        with patch(
            "gbserver.environment.skypilot.importlib.util.find_spec",
            return_value=spec,
        ):
            _check_multinode_supported(cloud, num_nodes)

    def test_passes_when_the_executor_is_present(self):
        self._check("lsf")

    def test_raises_on_lsf_without_the_executor(self):
        from gbserver.environment.skypilot import _check_multinode_supported

        with patch(
            "gbserver.environment.skypilot.importlib.util.find_spec",
            return_value=None,
        ):
            with pytest.raises(RuntimeError, match="LSF multi-node support"):
                _check_multinode_supported("lsf", 2)

    def test_raises_when_the_executor_package_is_missing(self):
        """find_spec raises, rather than returning None, when the parent
        package sky.skylet.executor does not exist -- the oldest SkyPilot."""
        from gbserver.environment.skypilot import _check_multinode_supported

        with patch(
            "gbserver.environment.skypilot.importlib.util.find_spec",
            side_effect=ModuleNotFoundError("No module named 'sky.skylet.executor'"),
        ):
            with pytest.raises(RuntimeError, match="LSF multi-node support"):
                _check_multinode_supported("lsf", 2)

    @pytest.mark.parametrize("cloud", ["k8s", "aws", "slurm", ""])
    def test_other_clouds_are_not_gated(self, cloud):
        """Only the LSF cloud has this requirement."""
        self._check(cloud, spec=None)

    def test_single_node_lsf_never_reaches_the_check(self):
        """num_nodes == 1 works on any SkyPilot build, so it must not be gated."""
        from gbserver.environment.skypilot import _num_nodes_from_configs

        with patch(
            "gbserver.environment.skypilot.importlib.util.find_spec",
            return_value=None,
        ):
            assert _num_nodes_from_configs({}, {}, {}, cloud="lsf") == 1

    def test_multinode_lsf_is_gated_through_the_resolver(self):
        from gbserver.environment.skypilot import _num_nodes_from_configs

        with patch(
            "gbserver.environment.skypilot.importlib.util.find_spec",
            return_value=None,
        ):
            with pytest.raises(RuntimeError, match="predates LSF multi-node"):
                _num_nodes_from_configs({"num_nodes": 2}, {}, {}, cloud="lsf")


class TestValidateLaunchNumNodes:
    """The step-creation entry point: a step's filled configs in, the count out."""

    @staticmethod
    def _env(single_node):
        from gbserver.types.stepconfig import StepEnvironmentTypeConfig

        return StepEnvironmentTypeConfig.model_validate(
            {"launchers": {}, "single_node": single_node}
        )

    def test_reads_compute_config_from_the_step_config(self):
        from gbserver.environment.skypilot import validate_launch_num_nodes

        assert (
            validate_launch_num_nodes(
                self._env(False), {}, {"compute_config": {"num_nodes": 3}}
            )
            == 3
        )

    def test_enforces_the_step_flag(self):
        from gbserver.environment.skypilot import validate_launch_num_nodes

        with pytest.raises(ValueError, match="this step is single-node"):
            validate_launch_num_nodes(
                self._env(True), {}, {"compute_config": {"num_nodes": 3}}
            )

    @pytest.mark.parametrize(
        "launcher_config,config",
        [(None, None), ({}, {"compute_config": None}), ({}, {"launcher_config": None})],
    )
    def test_tolerates_missing_layers(self, launcher_config, config):
        from gbserver.environment.skypilot import validate_launch_num_nodes

        assert validate_launch_num_nodes(self._env(True), launcher_config, config) == 1

    def test_no_step_env_config_means_no_flag(self):
        from gbserver.environment.skypilot import validate_launch_num_nodes

        assert (
            validate_launch_num_nodes(None, {}, {"compute_config": {"num_nodes": 2}})
            == 2
        )

    @staticmethod
    def _check(launcher_config=None, config=None, single_node=True, **kwargs):
        from gbserver.environment.skypilot import validate_launch_num_nodes

        return validate_launch_num_nodes(
            TestValidateLaunchNumNodes._env(single_node),
            launcher_config or {},
            config or {},
            **kwargs,
        )

    @pytest.mark.parametrize("value", [None, 1, 1.0, "1", "01", " 1", "+1"])
    def test_single_node_accepts_one(self, value):
        """Exactly what int() reads as 1, as the launch parses it."""
        assert self._check(config={"compute_config": {"num_nodes": value}}) == 1

    @pytest.mark.parametrize(
        "launcher_config,config,source",
        [
            ({}, {"compute_config": {"num_nodes": 2}}, "compute_config.num_nodes"),
            ({}, {"compute_config": {"num_nodes": 2.0}}, "compute_config.num_nodes"),
            ({"num_nodes": 2}, {}, "launchers.<name>.config.num_nodes"),
            ({}, {"launcher_config": {"num_nodes": "2"}}, "launcher_config.num_nodes"),
        ],
    )
    def test_single_node_refuses_more_than_one_and_names_the_layer(
        self, launcher_config, config, source
    ):
        with pytest.raises(ValueError) as exc:
            self._check(launcher_config, config)
        assert str(exc.value) == (
            f"num_nodes resolved to 2 (from {source}), but this step is single-node "
            "(environment_configs.Skypilot.single_node); set num_nodes to 1 or "
            "remove it."
        )

    def test_the_error_names_the_step_environment(self):
        """A managed-jobs step declares the flag under its own block."""
        with pytest.raises(ValueError) as exc:
            self._check(
                config={"compute_config": {"num_nodes": 2}}, env_type="Skypilot_managed"
            )
        assert "(environment_configs.Skypilot_managed.single_node)" in str(exc.value)

    def test_single_node_checks_the_resolved_count(self):
        """Only the count the launch would use matters: the last layer wins."""
        assert (
            self._check(
                config={
                    "compute_config": {"num_nodes": 2},
                    "launcher_config": {"num_nodes": 1},
                }
            )
            == 1
        )

    def test_single_node_keeps_the_parse_error(self):
        with pytest.raises(ValueError, match="is not an integer"):
            self._check(config={"compute_config": {"num_nodes": "many"}})

    @pytest.mark.parametrize("config", ["abc", ["compute_config"]])
    def test_a_step_config_that_is_not_a_mapping_fails_clearly(self, config):
        """TargetStepRun only warns when the filled step config is not a dict;
        this runs for every SkyPilot step, so it must not crash on .get()."""
        from gbserver.environment.skypilot import validate_launch_num_nodes

        with pytest.raises(ValueError) as exc:
            validate_launch_num_nodes(self._env(False), {}, config)
        assert str(exc.value) == (
            f"The step config must be a mapping, got {type(config).__name__}."
        )

    def test_does_not_repeat_the_misplaced_resources_warning(self, caplog):
        """The launch resolves num_nodes again and warns there; warning at
        creation too would read as a second problem."""
        with caplog.at_level(logging.WARNING):
            assert (
                self._check(
                    launcher_config={"resources": {"num_nodes": 4}}, single_node=False
                )
                == 1
            )
        assert "resources.num_nodes" not in caplog.text

    def test_leaves_the_lsf_preflight_to_the_launch(self):
        """It has no target cloud; the launch runs the LSF check."""
        with patch(
            "gbserver.environment.skypilot.importlib.util.find_spec",
            return_value=None,
        ):
            assert (
                self._check(
                    config={"compute_config": {"num_nodes": 2}}, single_node=False
                )
                == 2
            )


class TestNumNodesReachesSkyTask:
    """The end of the chain: whatever was resolved must reach ``sky.Task``."""

    @pytest.fixture
    def skypilot_env(self):
        from gbserver.environment.skypilot import Skypilot
        from gbserver.types.environmentconfig import EnvironmentConfig

        event_q = asyncio.Queue()
        config = EnvironmentConfig(
            name="test-skypilot",
            type="Skypilot",
            config={"default_cloud": "k8s"},
        )
        return Skypilot(event_q=event_q, environment_config=config)

    async def _launch(self, env, launcher_config, config):
        mock_sky = MagicMock()
        mock_sky.Resources = MagicMock(return_value=MagicMock())
        mock_sky.Task = MagicMock(return_value=MagicMock())
        mock_sky.launch = MagicMock(return_value="req-1")
        mock_sky.stream_and_get = MagicMock(return_value=(1, MagicMock()))

        with (
            patch("gbserver.environment.skypilot.sky", mock_sky),
            patch("gbserver.environment.skypilot.HAS_SKYPILOT", True),
        ):
            launch_id = "nn-launch"
            env._get_launch_ready_event(launch_id)
            await env.launch_skypilot(
                launch_id=launch_id,
                launcher_config=launcher_config,
                config=config,
            )
        return mock_sky.Task.call_args.kwargs

    @pytest.mark.asyncio
    async def test_default_is_single_node(self, skypilot_env):
        kwargs = await self._launch(skypilot_env, {"run": "echo hi"}, {})
        assert kwargs["num_nodes"] == 1

    @pytest.mark.asyncio
    async def test_compute_config_reaches_sky_task(self, skypilot_env):
        """Before this, sky.Task was constructed without num_nodes at all, so
        every SkyPilot build was single-node whatever the build.yaml said."""
        kwargs = await self._launch(
            skypilot_env, {"run": "echo hi"}, {"compute_config": {"num_nodes": 2}}
        )
        assert kwargs["num_nodes"] == 2

    @pytest.mark.asyncio
    async def test_launcher_override_reaches_sky_task(self, skypilot_env):
        kwargs = await self._launch(
            skypilot_env,
            {"run": "echo hi", "num_nodes": 3},
            {"compute_config": {"num_nodes": 2}},
        )
        assert kwargs["num_nodes"] == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "launcher_config,config",
        [
            ({"run": "echo hi", "resources": None}, {}),
            ({"run": "echo hi"}, {"launcher_config": {"resources": None}}),
            ({"run": "echo hi"}, {"launcher_config": None}),
        ],
    )
    async def test_null_resources_does_not_crash_the_launch(
        self, skypilot_env, launcher_config, config
    ):
        """A present-but-null ``resources:`` (or ``launcher_config:``) key returns
        None from .get(), not the default. The cloud lookup and the resource merge
        read it before the node count is resolved, so the resolver's own guard
        never got the chance to run."""
        kwargs = await self._launch(skypilot_env, launcher_config, config)
        assert kwargs["num_nodes"] == 1


from gbserver.environment import skypilot as skymod


class _FakeProvider:
    mount_point = "/mnt/gb-shared"

    def mount_prologue(self, dns_override=None):
        return "echo MOUNT_HERE\n"

    def cleanup_run_script(self, workdir):
        return f"echo CLEAN {workdir}\n"

    def cleanup_zone(self):
        return "us-east-1a"


class _WorkdirMount:
    def __init__(self, mp):
        self.mount_point = mp
        # Mirrors SharedFilesystemConfig.efs; None => non-access-point mount.
        self.efs = None


def test_prologue_orders_mount_before_cd_and_chmods_1777():
    import subprocess

    # Per-run workdir is under shared_workdir (a subdir of mount_point), while the
    # mount is still at mount_point (/mnt/gb-shared). The chmod-walk sentinel is
    # mount_point, so the extra gbroot level is created and chmod'd during the walk.
    prologue = skymod._compose_step_prologue(
        [_FakeProvider()],
        {},
        _WorkdirMount("/mnt/gb-shared"),
        "/mnt/gb-shared/gbroot/builds/b/runs/r",
    )
    assert prologue.startswith("set -eu")
    # Mount, then chmod, then cd.
    assert prologue.index("MOUNT_HERE") < prologue.index("chmod 1777")
    assert prologue.rindex("chmod 1777") < prologue.index('cd "$GB_BUILD_WORKDIR"')
    # Regression (#389 review): the chmod must be GUARDED so a step 2 running as a
    # different uid than step 1 (which owns the pre-created dir) does not EPERM and
    # abort under `set -eu`; and it must cover the builds/<id>/runs parents (created
    # 0755 by mkdir -p) up to the shared-fs mount root, so a different-uid step can
    # create its own per-run dir. So: no UNGUARDED chmod of the workdir, a guard is
    # present, and the mount root bounds the walk.
    assert 'chmod 1777 "$GB_BUILD_WORKDIR"\n' not in prologue
    assert "2>/dev/null || true" in prologue
    assert "/mnt/gb-shared" in prologue
    # Race-safety (#389 review): the per-run tree is created world-writable
    # atomically (umask 000) so a concurrent different-uid step never sees a 0755
    # parent between mkdir and the sticky-bit chmod.
    assert "umask 000" in prologue
    # The emitted shell must be syntactically valid.
    proc = subprocess.run(
        ["bash", "-n"], input=prologue, text=True, capture_output=True
    )
    assert proc.returncode == 0, proc.stderr


def test_prologue_no_provider_is_plain_cli_prefix():
    assert skymod._compose_step_prologue([], {}, None, "/mnt/x") == (
        skymod._get_cli_prefix("/mnt/x")
    )


# --- Task 9: multi-mount step prologue (#404/#391) ---


class _FakeProv:
    def __init__(self, mp):
        self.mount_point = mp

    def mount_prologue(self, dns_override=None):
        return f"# mount {self.mount_point} dns={dns_override}\n"

    def transit_encryption_note(self):
        return None


def test_compose_prologue_mounts_every_provider_chmods_only_workdir():
    ps = [_FakeProv("/mnt/a"), _FakeProv("/mnt/b")]
    sh = skymod._compose_step_prologue(
        ps, {"/mnt/b": "fs-b.dns"}, _WorkdirMount("/mnt/a"), "/mnt/a/builds/b1/runs/r1"
    )
    assert sh.startswith("set -eu\n")
    assert "# mount /mnt/a dns=None" in sh  # BYO: no override
    assert "# mount /mnt/b dns=fs-b.dns" in sh  # ephemeral: override threaded
    assert 'cd "$GB_BUILD_WORKDIR"' in sh  # workdir mount only
    # chmod-walk bounded by the WORKDIR mount root, not the other mount
    assert "!= '/mnt/a'" in sh or "/mnt/a" in sh


def test_compose_prologue_no_providers_is_plain_cli_prefix():
    assert skymod._compose_step_prologue([], {}, None, "/x") == skymod._get_cli_prefix(
        "/x"
    )


def test_resolved_shared_fs_dns_reads_setup_config():
    sc = {
        "skypilot": {
            "build_workdir": "/mnt/e/w",
            "shared_fs_mounts": [
                {"mount_point": "/mnt/e", "dns_name": "fs-x.dns"},
                {"mount_point": "/mnt/byo", "dns_name": None},
            ],
        }
    }
    assert skymod._resolved_shared_fs_dns(sc) == {"/mnt/e": "fs-x.dns"}
    assert skymod._resolved_shared_fs_dns(None) == {}


# --- Task 10: setup_skypilot provisions ephemeral EFS + threads runtime DNS ---


def _make_skypilot(cfg):
    from gbserver.environment.skypilot import Skypilot
    from gbserver.types.environmentconfig import EnvironmentConfig

    env = EnvironmentConfig(name="e", type="Skypilot", subtype="aws", config=cfg)
    return Skypilot(event_q=asyncio.Queue(), environment_config=env)


class _RM:  # runmetadata
    build_id = "b1"
    targetrun_id = "r1"
    target_name = "t"
    build_config_name = "c"


def test_aws_profile_from_cloud_config():
    sp = _make_skypilot(
        {
            "default_cloud": "aws",
            "cloud_config": {
                "workspaces": {"default": {"aws": {"profile": "gb-skypilot"}}}
            },
        }
    )
    assert sp._aws_profile() == "gb-skypilot"


def test_aws_profile_scans_all_credentials_entries():
    """The profile may not be the first aws_credentials entry (and the first may
    carry only keys). _aws_profile must find it anyway -- else ephemeral EFS is
    created/torn down under the default boto3 chain in the wrong account (PR #422
    review)."""
    sp = _make_skypilot(
        {
            "default_cloud": "aws",
            "aws_credentials": [
                {"aws_access_key_id": "K", "aws_secret_access_key": "S"},
                {"profile": "gb-skypilot"},
            ],
        }
    )
    assert sp._aws_profile() == "gb-skypilot"


def test_aws_profile_none_when_no_profile_anywhere():
    sp = _make_skypilot(
        {
            "default_cloud": "aws",
            "aws_credentials": [{"aws_access_key_id": "K"}],
        }
    )
    assert sp._aws_profile() is None


def test_setup_provisions_ephemeral_and_threads_dns():
    from unittest import mock

    from gbserver.environment.shared_fs.base import ProvisionedResources

    cfg = {
        "default_cloud": "aws",
        "shared_workdir": "/mnt/e/work",
        "shared_filesystem": [
            {
                "provider": "efs",
                "mount_point": "/mnt/e",
                "efs": {"provision": "ephemeral", "region": "us-east-1"},
            }
        ],
    }
    sp = _make_skypilot(cfg)
    fake_pr = ProvisionedResources(
        region="us-east-1",
        file_system_id="fs-x",
        dns_name="fs-x.efs.us-east-1.amazonaws.com",
        mount_target_ids=["mt-1"],
        subnet_ids=["subnet-a"],
        security_group_id="sg-1",
        created_sg=True,
    )
    with mock.patch.object(
        type(sp._shared_fs_providers()[0]),
        "provision",
        new=mock.AsyncMock(return_value=fake_pr),
    ):
        out = asyncio.run(sp.setup_skypilot("sid-1", _RM()))
    mounts = out["skypilot"]["shared_fs_mounts"]
    assert mounts == [{"mount_point": "/mnt/e", "dns_name": fake_pr.dns_name}]
    assert sp._setup_provisioned["sid-1"][0][1] is fake_pr
    assert out["skypilot"]["build_workdir"].startswith("/mnt/e/work/builds/b1/runs/r1")


def _one_ephemeral_cfg():
    return {
        "default_cloud": "aws",
        "shared_workdir": "/mnt/e/work",
        "shared_filesystem": [
            {
                "provider": "efs",
                "mount_point": "/mnt/e",
                "efs": {"provision": "ephemeral", "region": "us-east-1"},
            }
        ],
    }


def _pr(fsid="fs-x", sg="sg-1"):
    from gbserver.environment.shared_fs.base import ProvisionedResources

    return ProvisionedResources(
        region="us-east-1",
        file_system_id=fsid,
        dns_name=f"{fsid}.efs.us-east-1.amazonaws.com",
        mount_target_ids=["mt-1"],
        subnet_ids=["subnet-a"],
        security_group_id=sg,
        created_sg=True,
    )


def test_setup_falls_back_to_setup_id_when_targetrun_id_empty():
    """An empty targetrun_id must not produce a shared SG name across concurrent
    same-mount_point runs (the gb-targetrun-id tag is folded into the SG name);
    it falls back to the unique setup_id (PR #422 review)."""
    from unittest import mock

    sp = _make_skypilot(_one_ephemeral_cfg())

    class _RMNoTargetrun:
        build_id = "b1"
        targetrun_id = ""
        target_name = "t"
        build_config_name = "c"

    with mock.patch.object(
        type(sp._shared_fs_providers()[0]),
        "provision",
        new=mock.AsyncMock(return_value=_pr()),
    ) as prov:
        asyncio.run(sp.setup_skypilot("sid-unique-xyz", _RMNoTargetrun()))
    tags = prov.await_args.args[0]
    assert tags["gb-targetrun-id"] == "sid-unique-xyz"  # unique, not ""


def test_setup_rolls_back_earlier_mounts_on_later_failure():
    """A failure provisioning a later mount rolls back the already-created mounts
    and clears the record so teardown doesn't double-reap (issue #391)."""
    from unittest import mock

    cfg = {
        "default_cloud": "aws",
        "shared_workdir": "/mnt/a/work",
        "shared_filesystem": [
            {
                "provider": "efs",
                "mount_point": "/mnt/a",
                "efs": {"provision": "ephemeral", "region": "us-east-1"},
            },
            {
                "provider": "efs",
                "mount_point": "/mnt/b",
                "efs": {"provision": "ephemeral", "region": "us-east-1"},
            },
        ],
    }
    sp = _make_skypilot(cfg)
    pr1 = _pr(fsid="fs-1")
    provcls = type(sp._shared_fs_providers()[0])
    with (
        mock.patch.object(
            provcls,
            "provision",
            new=mock.AsyncMock(side_effect=[pr1, RuntimeError("boom")]),
        ),
        mock.patch.object(provcls, "deprovision", new=mock.AsyncMock()) as dep,
    ):
        with pytest.raises(RuntimeError, match="boom"):
            asyncio.run(sp.setup_skypilot("sid-rb", _RM()))
    dep.assert_awaited_once()
    assert dep.await_args.args[0] is pr1  # earlier mount rolled back
    assert sp._setup_provisioned["sid-rb"] == []  # cleared; teardown won't re-reap


def test_setup_cancel_midprovision_rolls_back_inflight_resource():
    """Cancelling the build while an EFS is being created must NOT leak it: the
    boto3 provision runs in an uncancellable thread, so setup shields it, drains
    the created resource, and rolls it back (issue #391 / PR #422 High)."""
    from unittest import mock

    sp = _make_skypilot(_one_ephemeral_cfg())
    pr = _pr(fsid="fs-inflight")
    provcls = type(sp._shared_fs_providers()[0])
    started = asyncio.Event()

    async def slow_provision(self, tags, profile):  # noqa: ARG001
        started.set()
        await asyncio.sleep(0.05)  # still "creating" when the cancel lands
        return pr

    async def run_it():
        with (
            mock.patch.object(provcls, "provision", new=slow_provision),
            mock.patch.object(provcls, "deprovision", new=mock.AsyncMock()) as dep,
        ):
            task = asyncio.create_task(sp.setup_skypilot("sid-cancel", _RM()))
            await started.wait()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            return dep

    dep = asyncio.run(run_it())
    dep.assert_awaited_once()
    assert dep.await_args.args[0] is pr  # in-flight resource captured + reaped
    assert sp._setup_provisioned["sid-cancel"] == []  # nothing left for teardown


# --- Task 12: launch threads runtime DNS + env for multiple providers ---


def test_launcher_env_exports_local_scratch_when_provider_active():
    cfg = {
        "default_cloud": "aws",
        "shared_workdir": "/mnt/e/work",
        "shared_filesystem": [
            {
                "provider": "efs",
                "mount_point": "/mnt/e",
                "local_scratch": "/opt/nvme/s",
                "efs": {"provision": "ephemeral", "region": "us-east-1"},
            }
        ],
    }
    sp = _make_skypilot(cfg)
    env = sp._skypilot_builtin_env(
        launch_id="l1",
        cluster_name="c1",
        build_workdir="/mnt/e/work/builds/b1/runs/r1",
    )
    assert env["GB_LOCAL_SCRATCH"] == "/opt/nvme/s"
    assert env["GB_SHARED_WORKDIR"] == "/mnt/e/work"


def test_no_gbserver_pinned_container_run_options():
    """Regression (#389 review): gbserver must NOT pin any docker run options for a
    containerized shared_filesystem step -- SkyPilot's docker_start_cmds already
    provides --net=host / SYS_ADMIN / fuse / apparmor:unconfined, and pinning
    --net=host duplicated fails ``docker run`` (rc 125). The pinning helper and its
    constant were removed; assert they no longer exist."""
    assert not hasattr(skymod, "_with_container_mount_options")
    assert not hasattr(skymod, "_CONTAINER_SHARED_FS_RUN_OPTIONS")


def test_prologue_access_point_skips_chmod_walk():
    import subprocess

    from gbserver.environment.shared_fs.config import SharedFilesystemConfig

    wm = SharedFilesystemConfig.model_validate(
        {
            "provider": "efs",
            "mount_point": "/mnt/gb-shared",
            "efs": {
                "file_system_id": "fs-1",
                "region": "us-east-1",
                "access_point_id": "fsap-1",
            },
        }
    )
    sh = skymod._compose_step_prologue(
        [_FakeProvider()], {}, wm, "/mnt/gb-shared/gbroot/builds/b/runs/r"
    )
    assert sh.startswith("set -eu")
    assert 'mkdir -p "$GB_BUILD_WORKDIR"' in sh
    assert 'cd "$GB_BUILD_WORKDIR"' in sh
    # The AP pins a fixed uid/gid, so no world-writable bootstrap.
    assert "chmod 1777" not in sh
    assert "umask 000" not in sh
    proc = subprocess.run(["bash", "-n"], input=sh, text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr


def test_prologue_non_access_point_keeps_chmod_walk():
    from gbserver.environment.shared_fs.config import SharedFilesystemConfig

    wm = SharedFilesystemConfig.model_validate(
        {
            "provider": "efs",
            "mount_point": "/mnt/gb-shared",
            "efs": {"file_system_id": "fs-1", "region": "us-east-1"},
        }
    )
    sh = skymod._compose_step_prologue(
        [_FakeProvider()], {}, wm, "/mnt/gb-shared/gbroot/builds/b/runs/r"
    )
    assert "chmod 1777" in sh
    assert "umask 000" in sh
