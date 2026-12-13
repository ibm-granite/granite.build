# SPDX-License-Identifier: Apache-2.0

"""Pytest harness for build-test fixture rendering.

An autouse fixture that replaces the ``__GBTEST_REPO_ROOT__`` placeholder in any
YAML-driven build test's ``build.yaml`` before the build runs. The fixture lives
here (not in ``test/conftest.py``) so it also applies to step-local tests under
``steps/`` (via ``steps/conftest.py``'s delegation), without touching
``libgbtest/buildrunner/buildtest.py``. It is a no-op for fixtures that do not
use the placeholder.
"""

import tempfile
from pathlib import Path

import pytest
from libgbtest.buildrunner.buildtest import AbstractYamlBuildRunnerTest
from libgbtest.fixture_render import (
    REPO_ROOT_PLACEHOLDER,
    render_repo_root_build_yaml,
)


@pytest.fixture(autouse=True)
def _render_gbtest_repo_root_placeholder(request: pytest.FixtureRequest):
    """Render ``__GBTEST_REPO_ROOT__`` in a YAML build test's ``build.yaml``.

    Applies to any test class that inherits from ``AbstractYamlBuildRunnerTest``
    and whose fixture ``build.yaml`` contains the placeholder. The rendered copy
    is handed to the runner via ``_build_yaml_override`` (the same mechanism
    ``libgbtest.hfpush.HfPushCleanupMixin`` and ``libgbtest.s3.S3BuildTestMixin``
    use), so the spec's ``space_uri`` is re-resolved against the rendered copy's
    directory and remains valid.

    When the placeholder is not present the fixture is a no-op. When it is, the
    override is set for the duration of the test's ``setup_method`` (i.e. its
    ``GB_HOME_DIR`` and space) and cleared afterwards.

    Uses the ``setup_method``/``teardown_method`` pair rather than wrapping
    ``_run_yaml_spec`` so it composes with the HF-push/S3 mixins regardless of
    MRO: those mixins override ``_run_yaml_spec`` and set the same attribute,
    while this fixture's setup happens before any of them run.
    """
    instance = getattr(request, "instance", None)
    if not isinstance(instance, AbstractYamlBuildRunnerTest):
        yield
        return
    spec_dir = getattr(instance, "_get_yaml_spec_dir", None)
    if not callable(spec_dir):
        yield
        return
    try:
        build_yaml = spec_dir() / "build.yaml"
    except Exception:
        yield
        return
    if not build_yaml.is_file():
        yield
        return
    try:
        text = build_yaml.read_text(encoding="utf-8")
    except OSError:
        yield
        return
    if REPO_ROOT_PLACEHOLDER not in text:
        yield
        return
    tmp = tempfile.TemporaryDirectory(prefix="gbtest-repo-root-")
    try:
        rendered = render_repo_root_build_yaml(build_yaml, Path(tmp.name))
        # ``AbstractYamlBuildRunnerTest._get_test_specification`` reads this attr
        # to override the spec's ``build_yaml`` path.
        prior = getattr(instance, "_build_yaml_override", None)
        instance._build_yaml_override = str(rendered)
        yield
        # Restore: if a mixin already deleted the attr (e.g. its own teardown),
        # leave it absent.
        if hasattr(instance, "_build_yaml_override"):
            if prior is None:
                try:
                    del instance._build_yaml_override
                except AttributeError:
                    pass
            else:
                instance._build_yaml_override = prior
    finally:
        tmp.cleanup()
