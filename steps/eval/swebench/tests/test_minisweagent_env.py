"""The mini-swe-agent environment's submission check, with a fake sandbox."""

import pytest

pytest.importorskip("minisweagent")

from minisweagent.exceptions import Submitted  # noqa: E402

from granite_evals.sandbox import ExecResult, minisweagent_env  # noqa: E402
from granite_evals.sandbox.minisweagent_env import SUBMIT_MARKER, SandboxEnvironment  # noqa: E402

# The druid images' BASH_ENV output, as every tool output of the smoke3-druid-20261126
# trajectories starts (apache__druid-14092, message 305, verbatim).
DRUID_NOISE = "/root/.bashrc: line 1: /opt/miniconda3/etc/profile.d/conda.sh: No such file or directory\n" * 3
DRUID_DIFF = (
    "diff --git a/server/src/main/java/org/apache/druid/discovery/DruidLeaderClient.java "
    "b/server/src/main/java/org/apache/druid/discovery/DruidLeaderClient.java\n"
)
# Startup output not in bash's "file: line N:" form: conda's EnvironmentNameNotFound
# (stderr, blank lines around it), stty and tput without a terminal, a banner.
OTHER_NOISE = (
    "\nEnvironmentNameNotFound: Could not find conda environment: testbed\n"
    "You can list all discoverable environments with `conda info --envs`.\n\n"
    "stty: 'standard input': Inappropriate ioctl for device\n"
    "tput: No value for $TERM and no -T specified\n"
    "Welcome to the testbed\n"
)
PATCH = "diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-a\n+b\n"


class NoisySandbox:
    """Prints ``noise`` ahead of every command's output, as a BASH_ENV file does."""

    def __init__(self, noise=""):
        self.noise, self.commands = noise, []

    def start(self):
        pass

    def close(self):
        pass

    def execute(self, command, *, cwd="/", timeout=None, env=None, stdin=None):
        self.commands.append(command)
        return ExecResult(self.noise, 0)


@pytest.fixture
def make_env(monkeypatch):
    def make(noise=""):
        box = NoisySandbox(noise)
        monkeypatch.setattr(minisweagent_env, "make_sandbox", lambda *a, **k: box)
        return SandboxEnvironment(image="img", cwd="/testbed"), box

    return make


def submission(env, output, returncode=0):
    """The submission _check_finished raises for ``output``, or None."""
    try:
        env._check_finished({"output": output, "returncode": returncode, "exception_info": ""})
    except Submitted as e:
        (msg,) = e.messages
        assert msg["role"] == "exit" and msg["extra"]["exit_status"] == "Submitted"
        assert msg["content"] == msg["extra"]["submission"]
        return msg["content"]
    return None


def test_marker_first_submits_what_follows_without_probing(make_env):
    env, box = make_env()
    assert submission(env, f"\n{SUBMIT_MARKER}\n{PATCH}") == PATCH
    assert box.commands == []


def test_marker_after_bash_env_noise_submits(make_env):
    env, box = make_env(DRUID_NOISE)
    assert submission(env, f"{DRUID_NOISE}{SUBMIT_MARKER}\n{PATCH}") == PATCH
    assert box.commands == [":"]


def test_druid_trajectory_submission_is_recorded(make_env):
    # apache__druid-14092's first `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT && cat patch.txt`
    # (message 305): the noise, the marker, then the diff, which was never recorded.
    env, _ = make_env(DRUID_NOISE)
    output = f"{DRUID_NOISE}{SUBMIT_MARKER}\n{DRUID_DIFF}"
    assert submission(env, output) == DRUID_DIFF


def test_noise_not_in_bash_error_form_does_not_hide_the_submission(make_env):
    env, _ = make_env(OTHER_NOISE)
    assert submission(env, f"{OTHER_NOISE}{SUBMIT_MARKER}\n{PATCH}") == PATCH


@pytest.mark.parametrize("noise", ["", DRUID_NOISE])
def test_marker_inside_ordinary_output_does_not_submit(make_env, noise):
    # e.g. `cat notes.txt`, a file that holds the marker on a line of its own
    env, _ = make_env(noise)
    assert submission(env, f"{noise}some notes\n{SUBMIT_MARKER}\n{PATCH}") is None


def test_marker_needs_the_whole_noise_before_it(make_env):
    env, _ = make_env(DRUID_NOISE)
    first_line = DRUID_NOISE.splitlines(keepends=True)[0]
    assert submission(env, f"{first_line}{SUBMIT_MARKER}\n{PATCH}") is None


@pytest.mark.parametrize("noise", ["", DRUID_NOISE])
def test_failed_command_does_not_submit(make_env, noise):
    env, _ = make_env(noise)
    assert submission(env, f"{noise}{SUBMIT_MARKER}\n{PATCH}", returncode=1) is None


def test_no_marker_never_probes(make_env):
    env, box = make_env(DRUID_NOISE)
    assert submission(env, f"{DRUID_NOISE}{PATCH}") is None
    assert box.commands == []
