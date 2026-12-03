# SPDX-License-Identifier: Apache-2.0

"""Prepare the build a YAML build test runs, and check its requirements.

A build test hands the build runner a build.yaml path, and the runner archives that
build.yaml's whole directory (``StoredBuild.create``), so sibling files matter:
data dirs, ``file:steps/...`` helpers, a ``file:.`` ``environment.yaml``. When the
build.yaml's text must change before it runs (e.g. the ``hf://`` push placeholders
of ``hf_push_cleanup``), :func:`prepare_build_dir` writes the changed build.yaml
into a temp copy of that directory, so the siblings travel with it and nothing is
written to the fixture. A build that needs no change runs from the fixture as is.

:func:`spec_skip_reason` checks a spec's ``requires`` before the build starts.
"""

import os
import shutil
from pathlib import Path
from typing import Callable, Optional, Sequence

from libgbtest.buildrunner.buildtest import BuildTestSpecification

TextHook = Callable[[str], str]
"""Rewrites the build.yaml text (e.g. fills the hf:// push placeholders)."""

BUILD_FILENAME = "build.yaml"
_IGNORED = shutil.ignore_patterns("__pycache__", "*.pyc")


def prepare_build_dir(
    spec: BuildTestSpecification,
    workdir: Path,
    text_hooks: Sequence[TextHook] = (),
) -> Path:
    """Return the build.yaml the spec's build should run, preparing it if needed.

    Args:
        spec: The loaded spec.
        workdir: An empty directory the prepared build may be written to. The
            caller owns it (and deletes it unless it is being kept for inspection).
        text_hooks: Rewrites applied, in order, to the build.yaml text.

    Returns:
        ``spec.build_yaml`` unchanged when there are no hooks; otherwise the
        prepared ``<workdir>/build/build.yaml``, next to copies of its siblings.
    """
    source = Path(spec.build_yaml)
    if not text_hooks:
        return source
    build_dir = Path(workdir) / "build"
    shutil.copytree(source.parent, build_dir, ignore=_IGNORED)
    text = source.read_text(encoding="utf-8")
    for hook in text_hooks:
        text = hook(text)
    target = build_dir / BUILD_FILENAME
    target.write_text(text, encoding="utf-8")
    return target


def _secret_present(name: str, space_name: str) -> bool:
    """Whether the local build-test space holds secret ``name``.

    Args:
        name: The secret's name.
        space_name: The space whose local secrets are read (``space.yaml`` ``name``).

    Returns:
        True if the secret is set; False if it is missing or the store is unreadable.
    """
    from gbserver.spacesecretmanager.localspacesecretmanager import (
        LocalSpaceSecretManager,
    )

    try:
        manager = LocalSpaceSecretManager(uri="local", space_name=space_name)
        return bool(manager.get_secrets().get(name))
    except Exception:  # pylint: disable=broad-except  # an unreadable store == absent
        return False


def spec_skip_reason(spec: BuildTestSpecification) -> Optional[str]:
    """Why a spec's build test can't run here, or None if its requirements are met.

    Args:
        spec: The loaded spec.

    Returns:
        A skip reason naming what is missing, or None.
    """
    req = spec.requires
    if req.not_in_cicd and os.environ.get("RUNNING_IN_CICD", "").lower() == "true":
        return "requires.not_in_cicd: skipped on CI/CD hosts (RUNNING_IN_CICD=true)"
    missing_env = [name for name in req.env if not os.environ.get(name)]
    if missing_env:
        return f"requires.env: {', '.join(missing_env)} not set"
    missing = [s for s in req.secrets if not _secret_present(s, spec.space_name)]
    if missing:
        return (
            f"requires.secrets: no {', '.join(missing)} secret in the local "
            f"'{spec.space_name}' space (gb secret create <name> --from-file <file>)"
        )
    return None
