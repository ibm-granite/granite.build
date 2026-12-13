# SPDX-License-Identifier: Apache-2.0

"""Build-test fixture rendering: resolve ``__GBTEST_REPO_ROOT__`` in build.yaml.

Fixtures may reference files that live with the step tests (``test-data/``) but
must hand them to the SkyPilot launcher as an absolute ``file://`` path. Hard-
coding a laptop path breaks on every other checkout, so fixtures name the source
with a placeholder::

    file_mounts:
      gbtest/chat_template.jinja: \\
        __GBTEST_REPO_ROOT__/steps/train/distill/tokenizer-align/skypilot/test-data/granite_4_role_generation.jinja

Before the test runs this module replaces the placeholder with the actual
repository root, producing a ``file://``-equivalent absolute path the launcher
accepts on a STANDALONE server (``_resolve_local_mount_source`` /
``_reject_host_mount_source`` in ``src/gbserver/environment/skypilot.py``).

The only supported destination is the repo-relative one above: a single source
of truth for all six SLURM-templated distill fixtures. No copies.

A fixture that does not contain the placeholder passes through unchanged.
"""

import os
import tempfile
from pathlib import Path
from typing import Self

from libgbtest.buildrunner.buildtest import AbstractYamlBuildRunnerTest

ENV_VAR_GBTEST_REPO_ROOT = "GBTEST_REPO_ROOT"

# Repo root of THIS checkout – the canonical one inside the project. Fixtures
# are files IN this repo (not in the GB home's local/space copy) so repo root
# is correct even when a test overrides GB_HOME_DIR elsewhere.
_REPO_ROOT = Path(__file__).resolve().parents[2]

REPO_ROOT_PLACEHOLDER = "__GBTEST_REPO_ROOT__"


def repo_root() -> str:
    """The repository root the fixture's ``__GBTEST_REPO_ROOT__`` placeholder resolves to.

    Honors ``GBTEST_REPO_ROOT`` when set (e.g. a caller running against a worktree at a
    different location); otherwise the repository this file lives in.
    """
    override = os.environ.get(ENV_VAR_GBTEST_REPO_ROOT, "").strip()
    return override or str(_REPO_ROOT)


def render_repo_root_build_yaml(src: Path, dest_dir: Path) -> Path:
    """Write ``src`` with ``__GBTEST_REPO_ROOT__`` filled into ``dest_dir``.

    :param src: The fixture's ``build.yaml``.
    :param dest_dir: Directory for the rendered copy.
    :returns: The rendered ``build.yaml`` (``dest_dir / src.name``).
    """
    text = src.read_text(encoding="utf-8")
    text = text.replace(REPO_ROOT_PLACEHOLDER, repo_root())
    dest = dest_dir / src.name
    dest.write_text(text, encoding="utf-8")
    return dest


class RepoRootFixtureMixin(AbstractYamlBuildRunnerTest):
    """Render ``__GBTEST_REPO_ROOT__`` in a YAML build test's ``build.yaml``.

    Put it before the test's base class, as ``HfPushCleanupMixin`` is used::

        class Test(RepoRootFixtureMixin, AbstractYamlBuildRunnerTest):
            def _get_yaml_spec_dir(self) -> Path: ...

    The fixture's ``build.yaml`` must name its file-mount source as
    ``__GBTEST_REPO_ROOT__/<repo-relative path>``. Before the test runs the mixin
    replaces the placeholder with the repo root and runs the rendered copy (via
    ``_build_yaml_override``), so the launcher's ``file_mounts`` source resolves on
    the STANDALONE host. A fixture that does not contain the placeholder is still
    rendered (the base class's ``from_yaml`` re-resolves ``space_uri`` against the
    rendered copy's directory, so running the copy directly would point at the
    wrong space) — the rendered copy is identical in that case.

    MRO note: ``HfPushCleanupMixin`` and this mixin both override
    ``_run_yaml_spec`` and both set ``_build_yaml_override``. Their cooperation
    matters only if a fixture uses BOTH ``__GBTEST_REPO_ROOT__`` and the push
    placeholders. The repo-root is inner-most and push is outer-most, so a
    stacking of ``(RepoRootFixtureMixin, HfPushCleanupMixin, AbstractYamlBuildRunnerTest)``
    would apply repo-root first, then push, and delegate to the base runner —
    both placeholder families are replaced in one rendered file regardless of
    which mixin the test lists first, because inner renders against ``src/build.yaml``
    and outer renders against the already-rendered file. The tests that use
    ``__GBTEST_REPO_ROOT__`` do not push anywhere, so either order passes.
    """

    def _run_yaml_spec(self: Self, test_key: str, test_cancel: bool) -> None:
        with tempfile.TemporaryDirectory(prefix="gbtest-repo-root-") as tmp:
            src = self._get_yaml_spec_dir() / "build.yaml"
            text = src.read_text(encoding="utf-8")
            if REPO_ROOT_PLACEHOLDER in text:
                rendered = render_repo_root_build_yaml(src, Path(tmp))
                self._build_yaml_override = str(rendered)
                try:
                    super()._run_yaml_spec(test_key, test_cancel)
                finally:
                    del self._build_yaml_override
            else:
                # No placeholder — run as-is (a single in-memory replace would add
                # nothing and would still need the indirection; just delegate).
                super()._run_yaml_spec(test_key, test_cancel)
