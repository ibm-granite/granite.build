#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""A restarted build re-runs a consumer whose producer it reuses.

``gb build restart`` continues a finished build in a **fresh** runner (a new
thread), reusing the targets that already succeeded. A reused producer's
outputs are re-propagated from the stored run, so the consumer that failed on
the first run is dispatched again and must pull those outputs.

Model, run for real on the in-process Bash environment:

* ``t`` emits ``out`` (an ``env://`` path) and succeeds.
* ``e`` binds ``t.out`` and fails on its first execution only.

Run 1 ends ``FAILED`` (no auto-retry). The build is then re-opened, as the
restart API does, and run by a new ``BuildRunner`` in a new thread: ``t`` is
reused and ``e`` must re-run and succeed.
"""

from pathlib import Path
from typing import Self

import pytest
import yaml
from libgbtest.buildrunner.buildtest import AbstractBuildTest, BuildTestSpecification
from libgbtest.buildrunner.utils import ExceptionRaisingThread
from libgbtest.constants import GBTEST_USER_NAME

from gbserver.buildrunner.buildrunner import BuildRunner
from gbserver.storage.stored_build import StoredBuild, reopen_finished_build
from gbserver.storage.stored_target_run import StoredTargetRun
from gbserver.types.status import Status

# The Bash environment refuses to start outside STANDALONE.
pytestmark = [
    pytest.mark.standalone,
    pytest.mark.usefixtures("allow_bash_environment"),
]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SPACE_URI = f"file://{_REPO_ROOT / 'configurations' / 'spaces' / 'local'}"

# Keyed off GB_BUILD_ID: unique per build, stable across its restart.
_DIR = "/tmp/gbrestart_$GB_BUILD_ID"


def _target(command: str, binding: str = "") -> dict:
    target: dict = {
        "allow_unknown": True,
        "environment_uri": "space://environments/bash",
        "outputs": {"out": {"uri": "env://{{ binding.path }}", "type": "model"}},
        "steps": [
            {
                "step_uri": "space://steps/command",
                "config": {
                    "command_config": {"command": command},
                    "compute_config": {"num_nodes": 1},
                },
            }
        ],
    }
    if binding:
        target["inputs"] = {"src": {"binding": binding}}
    return target


def _build_yaml() -> dict:
    emit = f'echo "GB_ARTIFACT_ID:out GB_ARTIFACT_PATH:{_DIR}/{{name}}"'
    producer = f"mkdir -p {_DIR}; echo x >> {_DIR}/t.runs; " + emit.format(name="t")
    consumer = (
        f"mkdir -p {_DIR}; echo x >> {_DIR}/e.runs; "
        f"if [ ! -f {_DIR}/e.failed ]; then touch {_DIR}/e.failed; exit 1; fi; "
        + emit.format(name="e")
    )
    return {
        "granite.build": {
            "name": "restart-reused-producer",
            "retries": {"max_retries": 0, "target_reuse_enabled": True},
            "targets": {
                "t": _target(producer),
                "e": _target(consumer, binding="t.out"),
            },
        }
    }


@pytest.mark.xdist_group(name="buildrunner_bash_restart_reuse")
class TestRestartReusedProducerPull(AbstractBuildTest):
    """A restart's consumer pulls outputs of a producer reused from run 1."""

    def setup_method(self, method):
        self.run_locally = True
        super().setup_method(method)

    def _run_once(self: Self, stored_build: StoredBuild, spec, status: Status) -> None:
        """Run ``stored_build`` in a fresh runner and thread, as the watcher does."""
        runner = BuildRunner(stored_build, space_uri=spec.space_uri, create_pr=False)
        thread = ExceptionRaisingThread(
            name="restart build", target=runner.start_and_wait, args=()
        )
        thread.start()
        try:
            self._wait_for_build_status(
                stored_build.uuid,
                [status],
                120,
                failed_statuses=[
                    s for s in (Status.FAILED, Status.SUCCESS) if s != status
                ],
            )
        finally:
            thread.join(timeout=60)

    def test_restart_reruns_consumer_of_reused_producer(self, tmp_path):
        build_yaml = tmp_path / "build.yaml"
        build_yaml.write_text(yaml.safe_dump(_build_yaml(), sort_keys=False))
        spec = BuildTestSpecification(
            build_yaml=str(build_yaml),
            space_uri=_SPACE_URI,
            target_expectations=[],
            simulate_step_failure=False,
        )
        space = self._check_and_setup_space(spec)
        stored_build = StoredBuild.create(
            name="test-restart-reuse",
            space_name=space.name,
            source_uri="",
            username=GBTEST_USER_NAME,
            build_yaml_path=spec.build_yaml,
            status=Status.PENDING,
        )
        build_id = stored_build.uuid
        self.storage.build_storage.add(stored_build)

        self._run_once(stored_build, spec, Status.FAILED)

        finished = self.storage.build_storage.get_by_uuid(build_id)
        assert isinstance(finished, StoredBuild)
        reopened = reopen_finished_build(self.storage.build_storage, finished)
        assert reopened is not None
        # The BuildWatcher moves a re-SUBMITTED build to PENDING before handing it
        # to a fresh runner.
        reopened.status = Status.PENDING
        self.storage.build_storage.update(reopened)
        self._run_once(reopened, spec, Status.SUCCESS)

        runs: dict[str, list[Status]] = {"t": [], "e": []}
        for r in self.storage.target_storage.get_by_where({"build_id": build_id}):
            assert isinstance(r, StoredTargetRun)
            runs[r.name].append(r.status)
        work = Path(f"/tmp/gbrestart_{build_id}")
        execs = {
            name: len((work / f"{name}.runs").read_text().splitlines())
            for name in ("t", "e")
        }
        assert runs["t"] == [Status.SUCCESS], runs  # reused, not re-run
        assert sorted(runs["e"]) == sorted([Status.FAILED, Status.SUCCESS]), runs
        assert execs == {"t": 1, "e": 2}, execs
