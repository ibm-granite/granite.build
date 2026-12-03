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
from typing import Callable, Dict, Optional, Sequence, Tuple

from libgbtest.buildrunner.buildtest import BuildTestSpecification

TextHook = Callable[[str], str]
"""Rewrites the build.yaml text (e.g. fills the hf:// push placeholders)."""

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
        prepared ``<workdir>/build/<its file name>``, next to copies of its
        siblings.
    """
    source = Path(spec.build_yaml)
    if not text_hooks:
        return source
    build_dir = Path(workdir) / "build"
    shutil.copytree(source.parent, build_dir, ignore=_IGNORED)
    text = source.read_text(encoding="utf-8")
    for hook in text_hooks:
        text = hook(text)
    # Same name as the source: a variant (build_yaml: build-variant.yaml) must not
    # overwrite its sibling build.yaml in the copy.
    target = build_dir / source.name
    target.write_text(text, encoding="utf-8")
    return target


def _space_secrets(space_uri: str) -> Tuple[str, Dict[str, str]]:
    """The secrets the build's space provides, read the way the build reads them.

    Loads the space's ``space.yaml`` and asks its own secret manager (``local``
    with or without a ``secrets_dir``, ``ibmcloud``, ``hybrid``, ...), so a check
    agrees with what the build will see.

    Args:
        space_uri: The spec's ``space_uri``.

    Returns:
        The space.yaml ``name`` and its secrets by name.

    Raises:
        RuntimeError: If the space or its secret manager can't be loaded or read;
            a broken space fails the test instead of skipping it.
    """
    # Imported here: gbserver is heavy, and only specs with requires.secrets need it.
    # pylint: disable=import-outside-toplevel
    from gbserver.spaces.local_secrets_isolation import load_space_config
    from gbserver.spacesecretmanager.spacesecretmanager import SpaceSecretManager

    try:
        config = load_space_config(space_uri)
        manager = SpaceSecretManager.get_spacesecretmanager(
            secret_manager_type=config.secret_manager.type,
            uri=space_uri,
            space_name=config.name,
            **(config.secret_manager.config or {}),
        )
        return config.name, manager.get_secrets() or {}
    except Exception as e:  # pylint: disable=broad-except  # re-raised with context
        raise RuntimeError(
            f"requires.secrets: could not read the secrets of the space at "
            f"{space_uri}: {e}"
        ) from e


def spec_skip_reason(spec: BuildTestSpecification) -> Optional[str]:
    """Why a spec's build test can't run here, or None if its requirements are met.

    Args:
        spec: The loaded spec.

    Returns:
        A skip reason naming what is missing, or None.

    Raises:
        RuntimeError: If ``requires.secrets`` is set and the space's secrets can't
            be read (see :func:`_space_secrets`).
    """
    req = spec.requires
    if req.not_in_cicd and os.environ.get("RUNNING_IN_CICD", "").lower() == "true":
        return "requires.not_in_cicd: skipped on CI/CD hosts (RUNNING_IN_CICD=true)"
    missing_env = [name for name in req.env if not os.environ.get(name)]
    if missing_env:
        return f"requires.env: {', '.join(missing_env)} not set"
    if not req.secrets:
        return None
    space_name, secrets = _space_secrets(spec.space_uri)
    missing = [s for s in req.secrets if not secrets.get(s)]
    if missing:
        return (
            f"requires.secrets: no {', '.join(missing)} secret in the "
            f"'{space_name}' space's secret manager (for a local one: "
            "gb secret create <name> --from-file <file>)"
        )
    return None
