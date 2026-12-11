# SPDX-License-Identifier: Apache-2.0

"""Every step build.yaml that uses ``$${NAME}`` renders with its parameters.yaml.

A step's exemplar build.yaml (e.g. ``steps/train/<name>/skypilot/test-data/``) is
what a user copies and runs with ``gb build start``, which renders its
placeholders with the ``parameters.yaml`` beside it. The whole text is rendered,
comments included, so a ``$${...}`` in a comment is a syntax error, and a
placeholder with no default fails. This renders each one with gbcli's own code, at
unit-test time.
"""

import pathlib

import pytest
import yaml

from gbcli.services.service_build import load_layered_params
from gbcli.utils.buildutil import apply_parameters

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]


def _parameterized_builds():
    """Step build.yaml files with a placeholder and a parameters.yaml beside them."""
    return sorted(
        build
        for build in (REPO_ROOT / "steps").glob("**/test-data/**/build.yaml")
        if "$${" in build.read_text() and (build.parent / "parameters.yaml").is_file()
    )


BUILDS = _parameterized_builds()


def test_parameterized_builds_were_found():
    """Guard against the scan silently matching nothing (the train exemplars)."""
    assert len(BUILDS) >= 4, [str(b) for b in BUILDS]


@pytest.mark.parametrize(
    "build", BUILDS, ids=[str(b.relative_to(REPO_ROOT)) for b in BUILDS]
)
def test_the_build_renders_with_its_parameters(build, tmp_path):
    params = load_layered_params(str(build), None)
    rendered = apply_parameters(build.read_text(), [], params, str(tmp_path))
    assert "$${" not in rendered
    assert yaml.safe_load(rendered), "the rendered build is empty"
