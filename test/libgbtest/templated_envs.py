# SPDX-License-Identifier: Apache-2.0

"""Skip gates for build tests that run on a templated environment.

A templated environment (configurations/templates/environments/<name>/) exists
only once the developer renders it from their own parameter file into the home space
with ``make templated-envs ENV_PARAMS_DIR=<dir>``. Builds reference it as
``space://home/environments/<name>``, resolved through the spaces'
``file://$GB_HOME/local-space/overlay`` base. A test on one skips, saying how to
create it, when it has not been rendered, and on SPS CI/CD hosts, which have no
cluster credentials.
"""

import os
from pathlib import Path
from typing import TypeVar, cast

import pytest

from gbcommon.types.constants import get_gb_home_dir

_T = TypeVar("_T")


def templated_env_dir(name: str) -> Path:
    """The home-space directory a templated environment is rendered into.

    Args:
        name: The template's basename, e.g. ``"skypilot-slurm"``.

    Returns:
        ``$GB_HOME/local-space/overlay/home/environments/<name>``.
    """
    return (
        Path(get_gb_home_dir())
        / "local-space"
        / "overlay"
        / "home"
        / "environments"
        / name
    )


def requires_templated_env(name: str):
    """Decorator: skip a test (class or function) unless ``name`` is rendered.

    Applies two skips: the environment must exist in the home space, and the run
    must not be on an SPS CI/CD host (``RUNNING_IN_CICD=true``).

    Args:
        name: The template's basename, e.g. ``"skypilot-slurm"``.

    Returns:
        A decorator applying both ``skipif`` marks.
    """
    env_yaml = templated_env_dir(name) / "environment.yaml"
    marks = (
        pytest.mark.skipif(
            not env_yaml.is_file(),
            reason=(
                f"templated environment {name} not rendered ({env_yaml} missing): "
                "run `make templated-envs ENV_PARAMS_DIR=<dir>` with a parameter file "
                f"<dir>/{name}.yaml (see configurations/templates/environments/README.md)"
            ),
        ),
        pytest.mark.skipif(
            os.environ.get("RUNNING_IN_CICD", "False").lower() == "true",
            reason="No cluster credentials on SPS CI/CD hosts",
        ),
    )

    def decorate(test: _T) -> _T:
        for mark in marks:
            test = cast(_T, mark(test))
        return test

    return decorate


def load_templated_env(name: str) -> dict:
    """The rendered templated environment ``name``, parsed; skip the test if absent.

    For tests that check a fixture against the site's real environment values (which
    only the developer's rendered environment has, not the template).

    Args:
        name: The template's basename, e.g. ``"skypilot-slurm"``.

    Returns:
        The rendered ``environment.yaml`` as a mapping.
    """
    import yaml

    env_yaml = templated_env_dir(name) / "environment.yaml"
    if not env_yaml.is_file():
        pytest.skip(
            f"templated environment {name} not rendered ({env_yaml} missing): "
            "run `make templated-envs ENV_PARAMS_DIR=<dir>`"
        )
    return yaml.safe_load(env_yaml.read_text(encoding="utf-8"))
