"""mini-swe-agent ``Environment`` backed by a granite ``Sandbox``.

mini-swe-agent resolves ``environment_class`` by dotted path, so this plugs in
without patching it: the agent loop, prompts and submission protocol stay
upstream, only the place commands run changes (enroot).
"""

from __future__ import annotations

from typing import Any

from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge
from pydantic import BaseModel

from granite_evals.sandbox import make_sandbox

SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"


class SandboxEnvironmentConfig(BaseModel):
    image: str
    backend: str = ""
    cwd: str = "/"
    env: dict[str, str] = {}
    timeout: int = 60
    interpreter: list[str] = ["bash", "-c"]
    """Accepted for config compatibility with swebench.yaml; always bash -c."""


class SandboxEnvironment:
    def __init__(self, **kwargs):
        self.config = SandboxEnvironmentConfig(**kwargs)
        self.sandbox = make_sandbox(self.config.image, backend=self.config.backend, env=self.config.env)
        self.sandbox.start()

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        r = self.sandbox.execute(
            action.get("command", ""),
            cwd=cwd or self.config.cwd,
            timeout=timeout or self.config.timeout,
        )
        output = {"output": r.output, "returncode": r.returncode, "exception_info": ""}
        if r.timed_out:
            output["exception_info"] = f"Command timed out after {timeout or self.config.timeout}s"
        self._check_finished(output)
        return output

    def _check_finished(self, output: dict) -> None:
        # Upstream's protocol (its docker/singularity environments): the output's
        # first line is the marker, and the submission is everything after it.
        # But swebench.yaml sets BASH_ENV=/root/.bashrc, and in some images that
        # file prints on every shell start, ahead of the command's own output
        # (stderr shares the pipe): the SWE-bench_Multilingual druid images print
        # three "conda.sh: No such file or directory" lines. So that exact text,
        # measured as a no-op command's output once a marker is seen, is skipped
        # first. Not a pattern for noise lines: conda's own errors, stty, tput
        # and banners are not in bash's "file: line N:" form, and a missed line
        # would hide the submission. A marker after any other output (a cat of a
        # file holding it) still does not submit.
        if output["returncode"] != 0:
            return
        text = output.get("output", "").lstrip()
        lines = text.splitlines(keepends=True)
        if not (lines and lines[0].strip() == SUBMIT_MARKER):
            if SUBMIT_MARKER not in text:
                return
            preamble = self._preamble()
            if not preamble or not text.startswith(preamble):
                return
            lines = text[len(preamble) :].lstrip().splitlines(keepends=True)
            if not (lines and lines[0].strip() == SUBMIT_MARKER):
                return
        submission = "".join(lines[1:])
        raise Submitted(
            {
                "role": "exit",
                "content": submission,
                "extra": {"exit_status": "Submitted", "submission": submission},
            }
        )

    def _preamble(self) -> str:
        """What the sandbox's shell prints before any command runs (BASH_ENV's
        output, stderr included), as the output of a no-op command."""
        r = self.sandbox.execute(":", cwd=self.config.cwd, timeout=self.config.timeout)
        return "" if r.timed_out else r.output.lstrip()

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(self.config.model_dump(), kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                }
            }
        }

    def cleanup(self) -> None:
        self.sandbox.close()
