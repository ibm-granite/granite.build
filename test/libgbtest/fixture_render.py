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

Other ``__GBTEST_<NAME>__`` placeholders are filled by the test class that runs the
fixture (the hf-push and S3 mixins, or
:mod:`libgbtest.buildrunner.fixture_placeholder`), not here. A build.yaml that
still holds one when the build is about to be created is refused by
:func:`check_no_unfilled_placeholders`, so a run that bypassed the class (such as
the ``gbtest`` CLI) fails before launch rather than on the cluster.
"""

import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import yaml

ENV_VAR_GBTEST_REPO_ROOT = "GBTEST_REPO_ROOT"

REPO_ROOT_PLACEHOLDER = "__GBTEST_REPO_ROOT__"

GBTEST_PLACEHOLDER = re.compile(r"__GBTEST_[A-Z0-9_]+__")
"""Any harness placeholder: ``__GBTEST_<NAME>__``."""


def _is_repo_root(path: Path) -> bool:
    """Whether ``path`` looks like a granite.build checkout.

    Both markers are required on purpose: ``steps/`` alone also matches the
    published ``test-data/steps/`` and ``test/steps/`` subtrees (and any
    intermediate directory containing one of them), while ``pyproject.toml``
    alone matches unrelated projects.
    """
    return (path / "steps").is_dir() and (path / "pyproject.toml").is_file()


def _find_repo_root(start: Path) -> Path | None:
    """Walk up from ``start`` to the enclosing granite.build checkout, if any."""
    for candidate in (start, *start.parents):
        if _is_repo_root(candidate):
            return candidate
    return None


def repo_root(src: Path | None = None) -> str:
    """The repository root the fixture's ``__GBTEST_REPO_ROOT__`` placeholder resolves to.

    Honors ``GBTEST_REPO_ROOT`` when set (e.g. a caller running against a worktree at a
    different location). Otherwise the root is located from the fixture being rendered
    (``src``) by walking up to the enclosing checkout — this module is packaged into the
    wheel, so with a non-editable install its own location is ``site-packages``, not the
    checkout the fixture lives in. With no ``src`` (or none enclosed by a checkout), the
    repository this module's source tree lives in is used; if that is not a checkout
    either (non-editable install), an error naming ``GBTEST_REPO_ROOT`` is raised rather
    than rendering a path that does not exist.
    """
    override = os.environ.get(ENV_VAR_GBTEST_REPO_ROOT, "").strip()
    if override:
        return override
    if src is not None:
        found = _find_repo_root(src.resolve().parent)
        if found is not None:
            return str(found)
    # Source-checkout fallback: this module sits at <repo>/test/libgbtest/.
    fallback = Path(__file__).resolve().parents[2]
    if _is_repo_root(fallback):
        return str(fallback)
    raise RuntimeError(
        "could not locate a granite.build checkout to resolve "
        f"{REPO_ROOT_PLACEHOLDER} (rendered from {src!r}, module at {__file__}); "
        f"set {ENV_VAR_GBTEST_REPO_ROOT} to the checkout's absolute path"
    )


def render_repo_root_build_yaml(src: Path, dest_dir: Path) -> Path:
    """Write ``src`` with ``__GBTEST_REPO_ROOT__`` filled into ``dest_dir``.

    :param src: The fixture's ``build.yaml``.
    :param dest_dir: Directory for the rendered copy.
    :returns: The rendered ``build.yaml`` (``dest_dir / src.name``).
    """
    text = src.read_text(encoding="utf-8")
    text = text.replace(REPO_ROOT_PLACEHOLDER, repo_root(src))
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
        rendered = render_repo_root_build_yaml(src, tmp_path)
    except BaseException:
        # The caller only cleans up the returned TemporaryDirectory; if
        # populating it raises, ``tmp`` is never handed over, so clean it up
        # here before re-raising.
        tmp.cleanup()
        raise
    return rendered, tmp


def _placeholders_in(value: Any) -> set[str]:
    """The ``__GBTEST_<NAME>__`` placeholders in a loaded YAML value's strings.

    :param value: A value from ``yaml.safe_load``; dict keys are searched too.
    :returns: The placeholders found.
    """
    if isinstance(value, str):
        return set(GBTEST_PLACEHOLDER.findall(value))
    if isinstance(value, dict):
        found: set[str] = set()
        for k, v in value.items():
            found |= _placeholders_in(k) | _placeholders_in(v)
        return found
    if isinstance(value, list):
        found = set()
        for v in value:
            found |= _placeholders_in(v)
        return found
    return set()


def unfilled_placeholders(build_yaml: Path) -> list[str]:
    """The ``__GBTEST_<NAME>__`` placeholders left in ``build_yaml``'s keys and values.

    Comments are not searched, so a fixture may mention a placeholder in one. A file
    that doesn't exist or isn't valid YAML gives none: build creation reports those.

    :param build_yaml: The build.yaml about to be run.
    :returns: The placeholders, sorted.
    """
    if not build_yaml.is_file():
        return []
    try:
        data = yaml.safe_load(build_yaml.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        return []
    return sorted(_placeholders_in(data))


def check_no_unfilled_placeholders(build_yaml: Path) -> None:
    """Refuse a build.yaml that still holds a ``__GBTEST_<NAME>__`` placeholder.

    Called by :meth:`libgbtest.buildrunner.buildtest.AbstractBuildTest._run_build_test`
    after :func:`maybe_render_repo_root_build_yaml`, before the build is created.

    :param build_yaml: The build.yaml about to be run.
    :raises ValueError: Naming the placeholders, if any are left.
    """
    left = unfilled_placeholders(build_yaml)
    if left:
        raise ValueError(
            f"{build_yaml} still has {', '.join(left)}: the pytest class that runs "
            "this fixture fills it in before the build (the gbtest CLI doesn't), so "
            "run the fixture through that class. See "
            "docs/testing/README.md#build-test-fixture-placeholders."
        )
