# SPDX-License-Identifier: Apache-2.0

"""The Lsf ``command`` builtin step and the LSF job-submit script it runs under.

No LSF cluster is needed: the scripts are rendered with gbserver's own template
filler (strict, as ``TargetStepRun`` renders a step dir), checked with ``bash -n``,
and the rendered ``command.sh`` is run locally to check that the command's output
and exit status pass through. ``command.sh`` runs under every bash found: the one on
PATH and, where it is a 3.x (macOS), ``/bin/bash``.
"""

import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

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
# Per subprocess: a hang fails the test quickly, not at pytest's global timeout.
_TIMEOUT_S = 30
_G_FLAG = '-G "${LLMB_LSF_JOBS_GROUP}"'

# Quotes, $VARs, ;, a backquote and a heredoc-looking line: all must reach bash -c
# verbatim, not be expanded while command.sh itself is parsed.
_TRICKY = (
    "X='single \"double\"'; echo \"$X\"; echo '$HOME `stays`'; "
    'printf "%s\\n" "EOF"; exit 3'
)


def _bashes() -> List[str]:
    """The bash binaries to run command.sh with.

    Returns:
        ``bash`` from PATH, plus ``/bin/bash`` when it is a different, 3.x bash
        (macOS ships 3.2, whose parser and string handling differ from 4+).
    """
    found = ["bash"]
    system = Path("/bin/bash")
    on_path = shutil.which("bash")
    if system.exists() and (on_path is None or not system.samefile(on_path)):
        version = subprocess.run(
            [str(system), "-c", "echo ${BASH_VERSINFO[0]}"],
            capture_output=True,
            text=True,
            check=False,
            timeout=_TIMEOUT_S,
        ).stdout.strip()
        if version == "3":
            found.append(str(system))
    elif system.exists():
        # PATH's bash is /bin/bash: still run it, labeled by its path.
        found = [str(system)]
    return found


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
        ["bash", "-n", str(path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=_TIMEOUT_S,
    )
    assert proc.returncode == 0, proc.stderr


def _render_command_sh(command: str) -> str:
    """Render command.sh for a step whose command is ``command``.

    Args:
        command: The step's ``config.command_config.command``.

    Returns:
        The rendered script text.
    """
    return _render(_COMMAND_SH, {"config": {"command_config": {"command": command}}})


def _run_command_sh(
    command: str, tmp_path: Path, bash: str = "bash"
) -> subprocess.CompletedProcess:
    """Render command.sh for ``command`` and run it with bash, as the LSF job does.

    Args:
        command: The step's ``config.command_config.command``.
        tmp_path: A scratch directory to write the script to.
        bash: The bash binary to run it with.

    Returns:
        The finished process, with text stdout and stderr.
    """
    path = tmp_path / "command.sh"
    path.write_text(_render_command_sh(command), encoding="utf-8")
    return subprocess.run(
        [bash, str(path)],
        capture_output=True,
        text=True,
        check=False,
        timeout=_TIMEOUT_S,
    )


def _step_config() -> Dict[str, Any]:
    """The builtin step's own ``config`` defaults, from its step.yaml.

    Returns:
        The step.yaml ``config`` mapping.
    """
    spec = yaml.safe_load((_STEP_DIR / "step.yaml").read_text(encoding="utf-8"))
    return spec["config"]


def _jobsub_context(env_bsub: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The template data ``llmb_lsf_jobsub.sh`` gets for a ``command`` step.

    Args:
        env_bsub: The environment's ``config.lsf.bsub`` mapping.

    Returns:
        The template data, with the step's own config defaults.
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
        "config": {**_step_config(), "command_config": {"command": "true"}},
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

    def test_retry_enabled_by_default(self) -> None:
        """Like the other LSF builtins, so the environment's `retry:` block applies."""
        assert _step_config()["retry_enabled_default"] is True

    def test_requests_one_cpu(self) -> None:
        """A CPU-only job asks for 1 CPU, not the derived num_gpus * 8 = 0."""
        script = _render(_JOBSUB_SH, _jobsub_context())
        assert "export LLMB_LSF_NUM_CPUS='1'" in script
        assert "export LLMB_LSF_NUM_GPUS='0'" in script

    @pytest.mark.parametrize(
        "script",
        sorted((_BUILTINS / "steps" / "lsf").glob("*/lsf_scripts/*/command.sh")),
        ids=lambda p: p.parts[-4],
    )
    def test_lsf_step_scripts_are_executable(self, script: Path) -> None:
        """The LSF job wrapper exits 1 on a non-executable workload script, so every
        builtin LSF step's command.sh (this one, s3pull, s3push, …) must be +x."""
        assert script.stat().st_mode & 0o111, f"{script} is not executable"


class TestCommandSh:
    """The rendered lsf_scripts/command/command.sh."""

    def test_renders_to_valid_bash(self, tmp_path: Path) -> None:
        """A tricky command renders into a script bash can parse."""
        _bash_syntax_ok(_render_command_sh(_TRICKY), tmp_path)

    def test_templates_in_the_command_are_not_rendered_again(self) -> None:
        """Jinja in the (already rendered) command reaches the shell untouched."""
        script = _render_command_sh("echo '{{ x }}' '{% raw %}'")
        assert "{{ x }}" not in script  # only its base64 form is in the script

    @pytest.mark.parametrize("bash", _bashes())
    def test_command_runs_verbatim_and_exit_status_passes_through(
        self, bash: str, tmp_path: Path
    ) -> None:
        """The command's output is unexpanded by the wrapper and its status is kept."""
        proc = _run_command_sh(_TRICKY, tmp_path, bash)
        assert proc.returncode == 3, proc.stderr
        assert proc.stdout.splitlines() == [
            "command step start",
            'single "double"',
            "$HOME `stays`",
            "EOF",
        ]

    @pytest.mark.parametrize("bash", _bashes())
    def test_success_exits_zero(self, bash: str, tmp_path: Path) -> None:
        """A succeeding command makes the step succeed."""
        proc = _run_command_sh("echo ok", tmp_path, bash)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.splitlines()[-1] == "ok"

    @pytest.mark.parametrize("bash", _bashes())
    def test_unbalanced_parentheses(self, bash: str, tmp_path: Path) -> None:
        """A `case` arm and a `(` in a comment don't confuse the command capture."""
        proc = _run_command_sh("case x in x) echo hi;; esac # (note", tmp_path, bash)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.splitlines()[-1] == "hi"

    @pytest.mark.parametrize("bash", _bashes())
    def test_heredoc_terminator_line_is_just_text(
        self, bash: str, tmp_path: Path
    ) -> None:
        """A line that looks like a heredoc terminator doesn't cut the command short."""
        command = "echo first\n: <<'GB_LSF_COMMAND_EOF'\nGB_LSF_COMMAND_EOF\necho last; exit 7"
        proc = _run_command_sh(command, tmp_path, bash)
        assert proc.returncode == 7, proc.stderr
        assert proc.stdout.splitlines() == ["command step start", "first", "last"]

    @pytest.mark.parametrize("bash", _bashes())
    def test_large_command(self, bash: str, tmp_path: Path) -> None:
        """A ~20 KB command runs promptly (the empty check is linear on bash 3.2)."""
        command = "; ".join(f"x{i}={i}" for i in range(2500)) + "; echo $x2499"
        assert len(command) > 20_000
        proc = _run_command_sh(command, tmp_path, bash)
        assert proc.returncode == 0, proc.stderr
        assert proc.stdout.splitlines()[-1] == "2499"

    @pytest.mark.parametrize("bash", _bashes())
    @pytest.mark.parametrize("command", ["", "  \n "])
    def test_empty_command_fails(self, bash: str, command: str, tmp_path: Path) -> None:
        """A step with no command fails instead of passing as a no-op."""
        proc = _run_command_sh(command, tmp_path, bash)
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
        assert _G_FLAG not in script
        assert "LLMB_LSF_JOBS_GROUP=''" in script
        assert "grp_" not in script
        assert "no jobs group set" in script

    def test_env_jobs_group_sets_flag(self, tmp_path: Path) -> None:
        """The environment's lsf.bsub.jobs_group becomes -G."""
        script = _render(_JOBSUB_SH, _jobsub_context({"jobs_group": "my-group"}))
        _bash_syntax_ok(script, tmp_path)
        assert _G_FLAG in script
        assert "LLMB_LSF_JOBS_GROUP='my-group'" in script
        assert "no jobs group set" not in script

    def test_step_jobs_group_overrides_env(self) -> None:
        """A step's config.lsf.bsub.jobs_group wins over the environment's."""
        context = _jobsub_context({"jobs_group": "env-group"})
        context["config"]["lsf"] = {"bsub": {"jobs_group": "step-group"}}
        script = _render(_JOBSUB_SH, context)
        assert "LLMB_LSF_JOBS_GROUP='step-group'" in script
        assert _G_FLAG in script

    def test_empty_step_jobs_group_keeps_env_group(self) -> None:
        """A step's `jobs_group: ""` does not clear the environment's group."""
        context = _jobsub_context({"jobs_group": "env-group"})
        context["config"]["lsf"] = {"bsub": {"jobs_group": ""}}
        script = _render(_JOBSUB_SH, context)
        assert "LLMB_LSF_JOBS_GROUP='env-group'" in script
        assert _G_FLAG in script

    @pytest.mark.parametrize("group", ["", "my-group"])
    def test_user_mapping_bsubmit_path(self, group: str, tmp_path: Path) -> None:
        """With a user mapping file, bsubmit --user is used, with -G only if set."""
        bsub = {"user_mapping_file": "/shared/map.json", "use_functional_id": False}
        if group:
            bsub["jobs_group"] = group
        script = _render(_JOBSUB_SH, _jobsub_context(bsub))
        _bash_syntax_ok(script, tmp_path)
        assert 'bsubmit --user "$LLMB_LSF_BSUBMIT_USER"' in script
        assert (_G_FLAG in script) is bool(group)

    def test_unmanaged_bsub_args(self, tmp_path: Path) -> None:
        """Explicit config.lsf.bsub.args are passed as given, with no generated -G."""
        context = _jobsub_context({"jobs_group": "env-group"})
        context["config"]["lsf"] = {"bsub": {"args": "-q short -J mine run.sh"}}
        script = _render(_JOBSUB_SH, context)
        _bash_syntax_ok(script, tmp_path)
        assert "bsub -q short -J mine run.sh" in script
        assert _G_FLAG not in script


@pytest.mark.parametrize("queue", ["", "short"])
def test_jobsub_queue_default_and_override(queue: str) -> None:
    """The queue defaults to `normal`; the environment's lsf.bsub.queue overrides it."""
    script = _render(_JOBSUB_SH, _jobsub_context({"queue": queue}))
    assert f"LLMB_LSF_QUEUE='{queue or 'normal'}'" in script
