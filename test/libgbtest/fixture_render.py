# SPDX-License-Identifier: Apache-2.0

"""Build-test fixture rendering: resolve ``__GBTEST_REPO_ROOT__`` in build.yaml.

Fixtures may reference files that live with the step tests (``test-data/``) but
must hand them to the SkyPilot launcher as an absolute path. Hard-coding a
laptop path breaks on every other checkout, so fixtures name the source with a
placeholder::

    file_mounts:
      gbtest/chat_template.jinja: __GBTEST_REPO_ROOT__/steps/train/distill/tokenizer-align/skypilot/test-data/granite_4_role_generation.jinja

At run time :meth:`libgbtest.buildrunner.buildtest.AbstractBuildTest._run_build_test`
replaces the placeholder with the actual repository root (see :func:`repo_root`),
producing an absolute path the launcher accepts on a STANDALONE server
(``_resolve_local_mount_source`` / ``_reject_host_mount_source`` in
``src/gbserver/environment/skypilot.py``). The rendered copy lives in a
temporary directory that mirrors the original's siblings so relative ``file://``
URIs inside the build.yaml keep resolving identically; it is removed after the
build.

The only supported destination is the repo-relative one above: a single source
of truth for all six SLURM-templated distill fixtures. No copies.

A fixture that does not contain the placeholder passes through unchanged.
"""

import os
import shutil
import tempfile
from pathlib import Path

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


def maybe_render_repo_root_build_yaml(
    src: Path,
) -> tuple[Path, tempfile.TemporaryDirectory | None]:
    """Return a build.yaml path with ``__GBTEST_REPO_ROOT__`` resolved if needed.

    Checked by :meth:`libgbtest.buildrunner.buildtest.AbstractBuildTest._run_build_test`
    before creating the build. If ``src`` contains the placeholder, a rendered
    copy is written to a temporary directory; otherwise ``src`` is returned
    unchanged. A nonexistent ``src`` also passes through unchanged (the build
    creation reports it), but an unreadable one raises — the caller would only
    hit the same error later in ``StoredBuild.create``, without the path in the
    exception. The caller must clean up the returned :class:`TemporaryDirectory`
    after the build (it owns the rendered file's parent directory).

    Relative ``file://`` URIs inside the build.yaml are preserved: when the
    source is ``build.yaml`` the temporary directory is populated with the
    original parent's siblings, so the archived build directory still contains
    them and :func:`gbserver.build.build._anchor_relative_file_uris` resolves
    identically. For non-standard names (e.g. an ``-f`` override) only the
    single file is rendered, matching :class:`gbserver.storage.stored_build.StoredBuild`
    which archives a single file in that case.

    :param src: Absolute path to the fixture's ``build.yaml`` (or an already-
        rendered copy handed through ``_build_yaml_override`` by a mixin).
    :returns: ``(effective_path, tmpdir)`` where ``tmpdir`` is the owning temp
        dir when rendered, else ``None``.
    """
    if not src.is_file():
        return src, None
    text = src.read_text(encoding="utf-8")
    if REPO_ROOT_PLACEHOLDER not in text:
        return src, None
    tmp = tempfile.TemporaryDirectory(prefix="gbtest-repo-root-")
    try:
        tmp_path = Path(tmp.name)
        if src.name == "build.yaml":
            for item in src.parent.iterdir():
                if item.name == src.name:
                    continue
                dest = tmp_path / item.name
                if item.is_dir():
                    shutil.copytree(item, dest, symlinks=True)
                else:
                    shutil.copy2(item, dest)
        rendered = tmp_path / src.name
        rendered.write_text(
            text.replace(REPO_ROOT_PLACEHOLDER, repo_root()), encoding="utf-8"
        )
    except BaseException:
        # The caller only cleans up the returned TemporaryDirectory; if
        # populating it raises, ``tmp`` is never handed over, so clean it up
        # here before re-raising.
        tmp.cleanup()
        raise
    return rendered, tmp
