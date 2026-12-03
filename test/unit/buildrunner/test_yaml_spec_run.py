# SPDX-License-Identifier: Apache-2.0

"""AbstractYamlBuildRunnerTest._run_yaml_spec: what the build runner is handed.

The build itself is stubbed out; these tests pin the preparation around it:
hf:// push names filled and cleaned up, requirements skipping, and
--keep-build-dir.
"""

from pathlib import Path

import pytest
from _pytest.outcomes import Skipped
from libgbtest import hfpush
from libgbtest.buildrunner.buildtest import AbstractYamlBuildRunnerTest
from libgbtest.skip_guard import SkipGuard

_SPEC = (
    "target_expectations:\n"
    "  - {target_name: t, step_count: 1, input_artifact_count: 0, "
    "output_artifact_count: 0}\n"
    "space_uri: .\n"
    "tests: [runner]\n"
)
_BUILD = (
    "environment_uri: space://environments/bash\n"
    "out: hf://huggingface.co/datasets/__GBTEST_HF_PUSH_ORG__/o___GBTEST_HF_PUSH_RUN__\n"
)


class _Recorder(AbstractYamlBuildRunnerTest):
    """Records the build.yaml it would run instead of running it."""

    def __init__(self, spec_dir: Path):
        self.spec_dir = spec_dir
        self.ran = []

    def _get_yaml_spec_dir(self) -> Path:
        return self.spec_dir

    def _run_build_test(self, tested_class, test_spec, test_cancel):
        path = Path(test_spec.build_yaml)
        self.ran.append((path, path.read_text(), test_cancel))


def _fixture(tmp_path: Path, spec_extra: str = "") -> Path:
    d = tmp_path / "fx"
    d.mkdir()
    (d / "build.yaml").write_text(_BUILD)
    (d / "buildtest.yaml").write_text(_SPEC + spec_extra)
    return d


@pytest.fixture
def hf_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(hfpush.HfPushRun, "verify", lambda self: calls.append("verify"))
    monkeypatch.setattr(
        hfpush.HfPushRun, "cleanup", lambda self: calls.append(("cleanup", self.repos))
    )
    return calls


def test_without_hooks_the_runner_gets_the_fixture(tmp_path):
    t = _Recorder(_fixture(tmp_path))
    t._run_yaml_spec("runner", test_cancel=False)
    ((path, text, _),) = t.ran
    assert path == tmp_path / "fx" / "build.yaml" and text == _BUILD


def test_a_prepared_build_is_removed_after_the_run(tmp_path, hf_calls):
    t = _Recorder(_fixture(tmp_path, "hf_push_cleanup: true\n"))
    t._run_yaml_spec("runner", test_cancel=False)
    ((path, _, _),) = t.ran
    assert path != tmp_path / "fx" / "build.yaml"
    assert not path.exists()


def test_hf_push_cleanup_fills_names_verifies_and_deletes(tmp_path, hf_calls):
    t = _Recorder(_fixture(tmp_path, "hf_push_cleanup: true\n"))
    t._run_yaml_spec("runner", test_cancel=False)
    ((_, text, _),) = t.ran
    assert hfpush.ORG_PLACEHOLDER not in text and hfpush.RUN_PLACEHOLDER not in text
    assert hf_calls[0] == "verify"
    assert hf_calls[1][0] == "cleanup" and len(hf_calls[1][1]) == 1


def test_a_cancelled_run_cleans_up_without_verifying(tmp_path, hf_calls):
    d = _fixture(tmp_path, "hf_push_cleanup: true\n")
    (d / "buildtest.yaml").write_text(
        (d / "buildtest.yaml").read_text().replace("[runner]", "[runner_cancellation]")
    )
    t = _Recorder(d)
    t._run_yaml_spec("runner_cancellation", test_cancel=True)
    assert [c[0] if isinstance(c, tuple) else c for c in hf_calls] == ["cleanup"]


def test_the_mixin_flag_turns_cleanup_on(tmp_path, hf_calls):
    class _Mixed(hfpush.HfPushCleanupMixin, _Recorder):
        pass

    t = _Mixed(_fixture(tmp_path))
    t._run_yaml_spec("runner", test_cancel=False)
    assert "verify" in hf_calls


def test_an_unmet_requirement_skips_before_building(tmp_path, monkeypatch):
    monkeypatch.delenv("NEEDED_FOR_TEST", raising=False)
    t = _Recorder(_fixture(tmp_path, "requires: {env: [NEEDED_FOR_TEST]}\n"))
    with pytest.raises(Skipped, match="NEEDED_FOR_TEST"):
        t._run_yaml_spec("runner", test_cancel=False)
    assert t.ran == []


def test_keep_build_dir_keeps_the_prepared_build(tmp_path, hf_calls):
    t = _Recorder(_fixture(tmp_path, "hf_push_cleanup: true\n"))
    t._keep_build_dir = str(tmp_path / "kept")
    t._test_node_name = "test_runner[slurm-x]"
    t._run_yaml_spec("runner", test_cancel=False)
    ((path, _, _),) = t.ran
    assert path.is_file()
    assert path.parent.parent.parent == tmp_path / "kept"
    assert path.parent.parent.name.startswith("test_runner_slurm-x_-")


# ---- --fail-if-all-skipped ---------------------------------------------------


class _Report:
    def __init__(self, outcome: str, when: str = "call"):
        self.skipped = outcome == "skipped"
        self.passed = outcome == "passed"
        self.when = when


class _Session:
    def __init__(self):
        self.exitstatus = pytest.ExitCode.OK

        class _PM:
            @staticmethod
            def get_plugin(name):
                return None

        class _Config:
            pluginmanager = _PM()

        self.config = _Config()


def _finish(*outcomes) -> int:
    guard = SkipGuard()
    for outcome, when in outcomes:
        guard.pytest_runtest_logreport(_Report(outcome, when))
    session = _Session()
    guard.pytest_sessionfinish(session, pytest.ExitCode.OK)
    return session.exitstatus


def test_all_skipped_fails_the_session():
    assert _finish(("skipped", "setup"), ("skipped", "call")) == (
        pytest.ExitCode.TESTS_FAILED
    )


def test_a_pass_next_to_a_skip_is_fine():
    assert _finish(("passed", "call"), ("skipped", "call")) == pytest.ExitCode.OK


def test_nothing_run_is_left_alone():
    assert _finish() == pytest.ExitCode.OK
