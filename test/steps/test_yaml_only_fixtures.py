# SPDX-License-Identifier: Apache-2.0

"""Mode 2: run the published YAML-only step fixtures (no pytest wrapper).

``make publish-step`` copies a step's fixtures to ``test-data/steps/<path>/<env>/``
and its wrappers to ``test/steps/<path>/<env>/``. A published fixture with no
wrapper is collected here, one test per fixture, by
``libgbtest.buildrunner.yaml_only_runner`` (see its docstring). Like every test
under ``test/steps/``, these are marked ``extended``.

Nothing is collected when no published fixture is YAML-only.
"""

from pathlib import Path

from libgbtest.buildrunner.yaml_only_runner import yaml_only_fixtures

_REPO_ROOT = Path(__file__).resolve().parents[2]
YAML_FIXTURE_ROOT = _REPO_ROOT / "test-data" / "steps"
YAML_FIXTURE_WRAPPER_ROOT = _REPO_ROOT / "test" / "steps"

if yaml_only_fixtures(YAML_FIXTURE_ROOT, YAML_FIXTURE_WRAPPER_ROOT):
    from libgbtest.buildrunner.yaml_only_runner import (  # noqa: F401
        TestYamlOnlyFixture,
        pytest_generate_tests,
    )
