"""The mini-swe-agent environment's submission check, with a fake sandbox."""

import logging

import pytest

pytest.importorskip("minisweagent")

from minisweagent.exceptions import Submitted  # noqa: E402

from granite_evals.sandbox import ExecResult, minisweagent_env  # noqa: E402
from granite_evals.sandbox.minisweagent_env import SUBMIT_MARKER, SandboxEnvironment  # noqa: E402

# The druid images' BASH_ENV output, as every tool output of the smoke3-druid-20261126
# trajectories starts (apache__druid-14092, message 305, verbatim).
DRUID_NOISE = "/root/.bashrc: line 1: /opt/miniconda3/etc/profile.d/conda.sh: No such file or directory\n" * 3
# Startup output of the same length but different text, as one that differs between
# runs ($$, $RANDOM): cutting the preamble's length off it would reach the marker.
DRUID_NOISE_OTHER = DRUID_NOISE.replace("miniconda3", "miniconda4")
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
    """Prints ``noise`` ahead of every command's output, as a BASH_ENV file does.

    ``probe`` overrides the no-op probe command's (``:``) result: an ``ExecResult``
    to return (a timeout, a nonzero return code) or an exception to raise (the
    container exec's ``OSError``).
    """

    def __init__(self, noise="", probe=None):
        self.noise, self.probe, self.commands = noise, probe, []

    def start(self):
        pass

    def close(self):
        pass

    def execute(self, command, *, cwd="/", timeout=None, env=None, stdin=None):
        self.commands.append(command)
        if command == ":" and self.probe is not None:
            if isinstance(self.probe, Exception):
                raise self.probe
            return self.probe
        return ExecResult(self.noise, 0)


@pytest.fixture
def make_env(monkeypatch):
    def make(noise="", probe=None):
        box = NoisySandbox(noise, probe)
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


def test_marker_after_same_length_startup_output_that_differs_does_not_submit(make_env):
    # startup output that differs between runs ($$, $RANDOM): the same length as
    # the measured preamble but other text, so it is not something to cut off
    env, _ = make_env(DRUID_NOISE)
    assert submission(env, f"{DRUID_NOISE_OTHER}{SUBMIT_MARKER}\n{PATCH}") is None


def test_blank_lines_between_the_startup_output_and_the_marker_submit(make_env):
    env, box = make_env(DRUID_NOISE)
    assert submission(env, f"{DRUID_NOISE}\n\n{SUBMIT_MARKER}\n{PATCH}") == PATCH
    assert box.commands == [":"]


@pytest.mark.parametrize("noise", ["", DRUID_NOISE])
def test_marker_inside_a_longer_line_does_not_submit(make_env, noise):
    # `echo before <marker> after`: the marker is not alone on the first line,
    # without startup output (upstream's check) and after it (the probe's)
    env, _ = make_env(noise)
    line = f"echo before {SUBMIT_MARKER} after\n"
    assert submission(env, f"{noise}{line}{PATCH}") is None


def test_a_probe_that_times_out_does_not_submit(make_env):
    # the probe timed out after printing the startup output: that partial output
    # must not become the preamble
    env, _ = make_env(DRUID_NOISE, probe=ExecResult(DRUID_NOISE, -1, timed_out=True))
    assert submission(env, f"{DRUID_NOISE}{SUBMIT_MARKER}\n{PATCH}") is None


def test_a_probe_that_raises_does_not_escape_into_the_agent_loop(make_env):
    # an OSError from the container exec: _check_finished used to raise nothing
    # but Submitted, so this escaped into the agent loop
    env, _ = make_env(DRUID_NOISE, probe=OSError("enroot exec failed"))
    assert submission(env, f"{DRUID_NOISE}{SUBMIT_MARKER}\n{PATCH}") is None


def test_a_probe_with_a_nonzero_return_code_does_not_submit(make_env):
    env, _ = make_env(DRUID_NOISE, probe=ExecResult(DRUID_NOISE, 1))
    assert submission(env, f"{DRUID_NOISE}{SUBMIT_MARKER}\n{PATCH}") is None


def test_a_refused_submission_warns_with_the_output_and_the_preamble(make_env, caplog):
    # a refused submission leaves no other trace, which is how the original bug
    # went unnoticed (a whole smoke run scored 0.0); the warning carries the start
    # of the output and of the measured preamble
    env, _ = make_env(DRUID_NOISE)
    output = f"{DRUID_NOISE_OTHER}{SUBMIT_MARKER}\n{PATCH}"
    with caplog.at_level(logging.WARNING, logger=minisweagent_env.log.name):
        assert submission(env, output) is None
    (record,) = caplog.records
    message = record.getMessage()
    # %r escapes the newlines, so assert on whole lines
    assert DRUID_NOISE_OTHER.splitlines()[0] in message
    assert DRUID_NOISE.splitlines()[0] in message
