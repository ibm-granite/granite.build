# SPDX-License-Identifier: Apache-2.0

"""The Lsf ``command`` builtin step and the LSF job-submit script it runs under.

No LSF cluster is needed: the scripts are rendered with gbserver's own template
filler (strict, as ``TargetStepRun`` renders a step dir), checked with ``bash -n``,
and the rendered ``command.sh`` is run locally to check that the command's output
and exit status pass through.
"""

import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

import pytest
import yaml

import gbserver
from gbserver.utils.template import fill_template

_BUILTINS = Path(gbserver.__file__).parent / "builtins"
_STEP_DIR = _BUILTINS / "steps" / "lsf" / "command"
_COMMAND_SH = _STEP_DIR / "lsf_scripts" / "command" / "command.sh"
_JOBSUB_SH = next(
    (_BUILTINS / "steps" / "gbstep" / "lsf_scripts").glob("*/llmb_lsf_jobsub.sh")
)

# Quotes, $VARs, ;, a backquote and a heredoc-looking line: all must reach bash -c
# verbatim, not be expanded while command.sh itself is parsed.
_TRICKY = (
    "X='single \"double\"'; echo \"$X\"; echo '$HOME `stays`'; "
    'printf "%s\\n" "EOF"; exit 3'
)


def _render(path: Path, context: Dict[str, Any]) -> str:
    """Render a step script as gbserver does before staging it.

    Args:
        path: The script template.
        context: The template data.

    Returns:
        The rendered script text.
    """
    return fill_template(path.read_text(encoding="utf-8"), context, strict=True)


def _bash_syntax_ok(script: str, tmp_path: Path) -> None:
    """Assert ``bash -n`` accepts a rendered script.

    Args:
        script: The rendered script text.
        tmp_path: A scratch directory.

    Raises:
        AssertionError: bash reports a syntax error.
    """
    path = tmp_path / "check.sh"
    path.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        ["bash", "-n", str(path)], capture_output=True, text=True, check=False
    )
    assert proc.returncode == 0, proc.stderr


def _jobsub_context(env_bsub: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The minimal template data ``llmb_lsf_jobsub.sh`` needs for a command step.

    Args:
        env_bsub: The environment's ``config.lsf.bsub`` mapping.

    Returns:
        The template data.
    """
    return {
        "step": {"name": "command"},
        "run_metadata": {
            "target_name": "t",
            "build_id": "b",
            "targetrun_id": "tr",
            "targetsteprun_id": "tsr",
            "username": "someone",
        },
        "environment_config": {
            "authentication": {"login_node_username": "svc"},
            "lsf": {"bsub": env_bsub or {}},
        },
        "config": {
            "command_config": {"command": "true"},
            "compute_config": {"num_gpus_per_node": 0},
        },
        "launcher_config": {},
    }


class TestCommandStepYaml:
    """The builtin's step.yaml."""

    def test_declares_bsub_launcher_with_shared_monitor(self) -> None:
        """It runs on the bsub launcher with the shared LSF monitor."""
        spec = yaml.safe_load((_STEP_DIR / "step.yaml").read_text(encoding="utf-8"))
        assert spec["name"] == "command"
        assert spec["config"]["command_config"] == {"command": ""}
        lsf = spec["environment_configs"]["Lsf"]
        launcher = lsf["launchers"]["command"]
        assert launcher["type"] == "bsub"
        assert launcher["monitors"] == ["bsub_monitor"]
        assert lsf["monitors"]["bsub_monitor"] == {"ref": "space://monitors/lsf"}

    def test_command_sh_is_executable(self) -> None:
        """The job-submit script refuses a non-executable workload script."""
        assert _COMMAND_SH.stat().st_mode & 0o111


def _render_command_sh(command: str) -> str:
    """Render command.sh for a step whose command is ``command``.

    Args:
        command: The step's ``config.command_config.command``.

    Returns:
        The rendered script text.
    """
    return _render(_COMMAND_SH, {"config": {"command_config": {"command": command}}})


def _run_command_sh(command: str, tmp_path: Path) -> subprocess.CompletedProcess:
    """Render command.sh for ``command`` and run it with bash, as the LSF job does.

    Args:
        command: The step's ``config.command_config.command``.
        tmp_path: A scratch directory to write the script to.

    Returns:
        The finished process, with text stdout and stderr.
    """
    path = tmp_path / "command.sh"
    path.write_text(_render_command_sh(command), encoding="utf-8")
    return subprocess.run(
        ["bash", str(path)], capture_output=True, text=True, check=False
    )


class TestCommandSh:
    """The rendered lsf_scripts/command/command.sh."""

    def test_renders_to_valid_bash(self, tmp_path: Path) -> None:
        """A tricky command renders into a script bash can parse."""
        _bash_syntax_ok(_render_command_sh(_TRICKY), tmp_path)

    def test_command_runs_verbatim_and_exit_status_passes_through(
        self, tmp_path: Path
    ) -> None:
        """The command's output is unexpanded by the wrapper and its status is kept."""
        proc = _run_command_sh(_TRICKY, tmp_path)
        assert proc.returncode == 3, proc.stderr
        lines = proc.stdout.splitlines()
        assert lines == [
            "command step start",
            'single "double"',
            "$HOME `stays`",
            "EOF",
        ]

    def test_success_exits_zero(self, tmp_path: Path) -> None:
        """A succeeding command makes the step succeed."""
        proc = _run_command_sh("echo ok", tmp_path)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.splitlines()[-1] == "ok"

    def test_unbalanced_parentheses(self, tmp_path: Path) -> None:
        """A `case` arm and a `(` in a comment don't confuse the command capture."""
        proc = _run_command_sh("case x in x) echo hi;; esac # (note", tmp_path)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.splitlines()[-1] == "hi"

    @pytest.mark.parametrize("command", ["", "  \n "])
    def test_empty_command_fails(self, command: str, tmp_path: Path) -> None:
        """A step with no command fails instead of passing as a no-op."""
        proc = _run_command_sh(command, tmp_path)
        assert proc.returncode == 2
        assert "no command given" in proc.stderr

    def test_command_text_is_not_logged(self, tmp_path: Path) -> None:
        """An artifact marker inside the command appears once: from running it.

        The LSF monitor's artifact rules are unanchored, so an echo of the command
        text would register the artifact a second time.
        """
        marker = "GB_ARTIFACT_ID:out GB_ARTIFACT_PATH:/tmp/out"
        proc = _run_command_sh(f'echo "{marker}"', tmp_path)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.count("GB_ARTIFACT_ID") == 1


class TestJobsubJobsGroup:
    """``-G`` is passed only when a jobs group is configured."""

    def test_no_jobs_group_omits_flag(self, tmp_path: Path) -> None:
        """Without lsf.bsub.jobs_group, bsub gets no -G and no site default."""
        script = _render(_JOBSUB_SH, _jobsub_context())
        _bash_syntax_ok(script, tmp_path)
        assert '-G "${LLMB_LSF_JOBS_GROUP}"' not in script
        assert "LLMB_LSF_JOBS_GROUP=''" in script
        assert "grp_" not in script
        assert "no jobs group set" in script

    def test_env_jobs_group_sets_flag(self, tmp_path: Path) -> None:
        """The environment's lsf.bsub.jobs_group becomes -G."""
        script = _render(_JOBSUB_SH, _jobsub_context({"jobs_group": "my-group"}))
        _bash_syntax_ok(script, tmp_path)
        assert '-G "${LLMB_LSF_JOBS_GROUP}"' in script
        assert "LLMB_LSF_JOBS_GROUP='my-group'" in script
        assert "no jobs group set" not in script

    def test_step_jobs_group_overrides_env(self) -> None:
        """A step's config.lsf.bsub.jobs_group wins over the environment's."""
        context = _jobsub_context({"jobs_group": "env-group"})
        context["config"]["lsf"] = {"bsub": {"jobs_group": "step-group"}}
        script = _render(_JOBSUB_SH, context)
        assert "LLMB_LSF_JOBS_GROUP='step-group'" in script


@pytest.mark.parametrize("queue", ["", "short"])
def test_jobsub_queue_default_and_override(queue: str) -> None:
    """The queue defaults to `normal`; the environment's lsf.bsub.queue overrides it."""
    script = _render(_JOBSUB_SH, _jobsub_context({"queue": queue}))
    assert f"LLMB_LSF_QUEUE='{queue or 'normal'}'" in script
