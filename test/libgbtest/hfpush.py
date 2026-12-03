# SPDX-License-Identifier: Apache-2.0

"""Build tests whose ``hf://`` outputs are verified on the Hub, then deleted.

A fixture's build.yaml names its pushed datasets with two placeholders:

  ``hf://huggingface.co/datasets/__GBTEST_HF_PUSH_ORG__/<name>___GBTEST_HF_PUSH_RUN__``

Before the build runs, :class:`HfPushCleanupMixin` (or ``hf_push_cleanup: true``
in the buildtest.yaml, for a fixture with no wrapper) replaces them with the push
org (``GBTEST_HF_PUSH_ORG``, default ``ibm-research`` — the org the nightly's
token writes, as the slurm tests' pushes do) and a fresh per-run suffix, and runs
the rendered copy. So the test knows each dataset's exact id: after a successful
build it asserts each one exists — proof the push landed, not just that the push
step exited 0 — and, pass or fail, it deletes whichever exist, so runs do not pile
datasets up in the org.

Pushing needs an ``HF_TOKEN`` that can write the org, and deleting needs one that
can delete there. Locally, to push to your own namespace with your own token::

    GBTEST_HF_PUSH_ORG=<your-hf-user> GBTEST_SPS_ENABLE_ENV_VAR_OVERRIDE=true \\
        HF_TOKEN=<token> pytest ...

(the override keeps the secret manager's ``hf-token`` from replacing yours). A
token that may push but not delete only logs a warning: cleanup is best effort.
"""

import logging
import os
import re
import uuid
from pathlib import Path
from typing import Self

from libgbtest.buildrunner.buildtest import AbstractYamlBuildRunnerTest

logger = logging.getLogger(__name__)

ENV_VAR_GBTEST_HF_PUSH_ORG = "GBTEST_HF_PUSH_ORG"
DEFAULT_GBTEST_HF_PUSH_ORG = "ibm-research"

ORG_PLACEHOLDER = "__GBTEST_HF_PUSH_ORG__"
RUN_PLACEHOLDER = "__GBTEST_HF_PUSH_RUN__"

_DATASET_URI = re.compile(r"hf://huggingface\.co/datasets/([\w.-]+/[\w.-]+)")


def hf_push_org() -> str:
    """The HF org (or user namespace) the fixtures push to."""
    return os.environ.get(ENV_VAR_GBTEST_HF_PUSH_ORG) or DEFAULT_GBTEST_HF_PUSH_ORG


def fill_push_placeholders(text: str, source: str) -> tuple[str, list[str]]:
    """Fill a build.yaml's push placeholders with the org and a fresh run suffix.

    :param text: The build.yaml text.
    :param source: Where the text came from, for the error message.
    :returns: The filled text and the dataset ids it pushes to.
    :raises AssertionError: If the text pushes to no placeholder-named dataset.
    """
    run = uuid.uuid4().hex[:8]
    text = text.replace(ORG_PLACEHOLDER, hf_push_org()).replace(RUN_PLACEHOLDER, run)
    repos = sorted({m for m in _DATASET_URI.findall(text) if m.endswith(run)})
    assert repos, f"{source} has no hf:// dataset output named with {RUN_PLACEHOLDER}"
    return text, repos


def render_push_build_yaml(src: Path, dest_dir: Path) -> tuple[Path, list[str]]:
    """Write ``src`` with the push placeholders filled into ``dest_dir``.

    :param src: The fixture's build.yaml.
    :param dest_dir: Directory for the rendered copy.
    :returns: The rendered build.yaml and the dataset ids it pushes to.
    :raises AssertionError: If ``src`` pushes to no placeholder-named dataset.
    """
    text, repos = fill_push_placeholders(src.read_text(encoding="utf-8"), str(src))
    dest = dest_dir / src.name
    dest.write_text(text, encoding="utf-8")
    return dest, repos


class HfPushRun:
    """One build test run's ``hf://`` pushes: fill the names, verify, then delete.

    ``render`` is a text hook for ``build_prep.prepare_build_dir``. After the build,
    ``verify`` asserts every pushed dataset exists, and ``cleanup`` deletes them.
    """

    def __init__(self: Self, source: str) -> None:
        """Create an empty run.

        :param source: The fixture's build.yaml path, for error messages.
        """
        self.source = source
        self.repos: list[str] = []

    def render(self: Self, text: str) -> str:
        """Fill the push placeholders in ``text`` and record the dataset ids."""
        text, self.repos = fill_push_placeholders(text, self.source)
        return text

    def _api(self: Self):
        from huggingface_hub import HfApi

        return HfApi(token=os.environ.get("HF_TOKEN") or None)

    def verify(self: Self) -> None:
        """Assert each pushed dataset is on the Hub (a full, uncancelled run only).

        :raises AssertionError: If a dataset is missing.
        """
        api = self._api()
        missing = [r for r in self.repos if not api.repo_exists(r, repo_type="dataset")]
        assert not missing, f"hf:// outputs not on the Hub: {missing}"

    def cleanup(self: Self) -> None:
        """Delete the pushed datasets; a failed delete only logs a warning."""
        if not self.repos:
            return
        api = self._api()
        for repo in self.repos:
            try:
                api.delete_repo(repo, repo_type="dataset", missing_ok=True)
            except Exception as e:  # pylint: disable=broad-exception-caught
                logger.warning("could not delete test dataset %s: %s", repo, e)


class HfPushCleanupMixin(AbstractYamlBuildRunnerTest):
    """Verify and delete a YAML build test's ``hf://`` dataset outputs.

    Put it before the test's base class. The fixture's build.yaml must name its
    pushed datasets with :data:`ORG_PLACEHOLDER` and :data:`RUN_PLACEHOLDER`.
    The same behavior is available without a wrapper class through
    ``hf_push_cleanup: true`` in the buildtest.yaml.
    """

    HF_PUSH_CLEANUP = True
