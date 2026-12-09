#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Build restart where a reused upstream target feeds a downstream target that runs again.

The companion of ``test_buildrunner_restart.py``, which restarts a single-target
build. Here the build has two targets: ``prepare`` emits an env:// output and
``train`` binds it. The first run ends FAILED (``prepare`` SUCCESS, ``train``
FAILED, as after a transient failure). ``gb build restart`` then continues the same
build in a fresh BuildRunner, in its own thread as BuildWatcher runs it, which must
reuse ``prepare`` without re-running it and hand its output to the re-run of
``train``, which must pull it and succeed.

Fixture: test-data/.../bash/restart-downstream/.
"""

from typing import Self

import pytest
from libgbtest.buildrunner.buildtest import (
    AbstractBuildTest,
    BuildTestSpecification,
    ClassTestedEnum,
    get_test_data_dir_for,
)
from libgbtest.buildrunner.utils import ExceptionRaisingThread
from libgbtest.constants import GBTEST_USER_NAME

from gbserver.buildrunner.buildrunner import BuildRunner
from gbserver.storage.stored_build import StoredBuild, reopen_finished_build
from gbserver.storage.stored_target_run import StoredTargetRun
from gbserver.types.status import Status

# These run the Bash environment in-process, which refuses to start outside
# STANDALONE; the test suite runs as GB_ENVIRONMENT=DEV.
pytestmark = [
    pytest.mark.standalone,
    pytest.mark.usefixtures("allow_bash_environment"),
]


@pytest.mark.xdist_group(name="buildrunner_bash_restart_downstream")
class TestBuildRunnerRestartDownstreamBash(AbstractBuildTest):
    """A restart feeds a reused target's output to a re-run downstream target."""

    def setup_method(self, method):
        # Run in-process via the local Bash environment — no cluster login.
        self.run_locally = True
        super().setup_method(method)

    def test_buildrunner_restart_feeds_a_reused_target_to_a_rerun(self: Self):
        spec = BuildTestSpecification.from_yaml(
            get_test_data_dir_for(__file__) / "restart-downstream" / "buildtest.yaml"
        )
        space = self._check_and_setup_space(spec)
        timeout_seconds = spec.timeout_minutes * 60
        build = StoredBuild.create(
            name="test-restart-downstream",
            space_name=space.name,
            source_uri="",
            username=GBTEST_USER_NAME,
            build_yaml_path=spec.build_yaml,
            status=Status.PENDING,
        )
        self._run_build_test_build(
            stored_build=build,
            tested_class=ClassTestedEnum.TEST_BUILDRUNNER,
            test_cancel=False,
            expected_status=Status.FAILED,
            timeout_seconds=timeout_seconds,
            space_uri=spec.space_uri,
        )
        first = self._target_runs_by_name(build.uuid)
        assert first["prepare"][0].status == Status.SUCCESS
        assert first["train"][0].status == Status.FAILED

        finished = self.storage.build_storage.get_by_uuid(build.uuid)
        assert isinstance(finished, StoredBuild)
        self._restart_in_fresh_runner(finished, spec, timeout_seconds)

        after = self._target_runs_by_name(build.uuid)
        # prepare was reused: still its one SUCCESS run, not re-run.
        assert [t.uuid for t in after["prepare"]] == [first["prepare"][0].uuid]
        assert any(
            t.status == Status.SUCCESS for t in after["train"]
        ), self._failed_build_msg(build.uuid, "Expected the re-run of train to succeed")

    def _restart_in_fresh_runner(
        self: Self,
        finished: StoredBuild,
        spec: BuildTestSpecification,
        timeout_seconds: float,
    ) -> None:
        """Restart a finished build in place and run it in a new BuildRunner thread.

        reopen_finished_build flips the build to SUBMITTED with retry_count reset,
        exactly as POST /builds/continue (``gb build restart``) does. The
        BuildWatcher would then flip SUBMITTED -> PENDING and dispatch a runner in a
        new thread; here the test makes that transition and starts the runner's
        thread itself, so the runner starts with none of the first run's
        per-thread state.

        Args:
            finished: The finished build to restart.
            spec: Its build-test specification (for the space URI).
            timeout_seconds: How long to wait for the restarted build to finish.

        Raises:
            AssertionError: The build was not re-opened in place, or the restart
                did not reach SUCCESS (a FAILED restart fails at once).
        """
        reopened = reopen_finished_build(self.storage.build_storage, finished)
        assert isinstance(reopened, StoredBuild)
        assert reopened.uuid == finished.uuid
        assert reopened.status == Status.SUBMITTED
        reopened.status = Status.PENDING
        self.storage.build_storage.update(reopened)

        runner = BuildRunner(reopened, space_uri=spec.space_uri, create_pr=False)
        runner_thread = ExceptionRaisingThread(
            name="Run restarted build", target=runner.start_and_wait, args=()
        )
        runner_thread.start()
        try:
            self._wait_for_build_status(
                finished.uuid,
                [Status.SUCCESS],
                timeout_seconds,
                failed_statuses=[Status.FAILED],
            )
        finally:
            runner_thread.join(timeout=60)

    def _target_runs_by_name(self: Self, build_id: str) -> dict:
        """The build's target runs, grouped by target name.

        Args:
            build_id: The build's id.

        Returns:
            ``{target name: [StoredTargetRun, ...]}``.
        """
        runs: dict = {}
        for run in self.storage.target_storage.get_by_where({"build_id": build_id}):
            assert isinstance(run, StoredTargetRun)
            runs.setdefault(run.name, []).append(run)
        return runs
