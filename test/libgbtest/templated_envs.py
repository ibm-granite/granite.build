# SPDX-License-Identifier: Apache-2.0

"""Skip gates for build tests that run on a templated environment.

A templated environment (configurations/templates/environments/<name>/) exists
only once the developer renders it from their own parameter file into the home space
with ``make templated-envs ENV_PARAMS_DIR=<dir>``. Builds reference it as
``space://home/environments/<name>``, resolved through the spaces'
``file://$GB_HOME/local-space/overlay`` base. A test on one skips, saying how to
create it, when it has not been rendered (checked at test setup, against the
``GB_HOME_DIR`` the build will use), and on SPS CI/CD hosts, which have no cluster
credentials.
"""

import functools
import os
from pathlib import Path
from typing import Any, Callable, Optional, TypeVar, cast

import pytest

from gbcommon.types.constants import get_gb_home_dir

_T = TypeVar("_T")


def templated_env_dir(name: str) -> Path:
    """The home-space directory a templated environment is rendered into.

    Args:
        name: The template's basename, e.g. ``"skypilot-slurm"``.

    Returns:
        ``$GB_HOME/local-space/overlay/home/environments/<name>``, with the GB home
        made absolute as gbserver expands ``file://$GB_HOME`` (``~`` expanded, a
        relative ``GB_HOME_DIR`` taken against the current directory).
    """
    home = os.path.abspath(os.path.expanduser(get_gb_home_dir()))
    return Path(home) / "local-space" / "overlay" / "home" / "environments" / name


def skip_unless_templated_env(name: str) -> None:
    """Skip the running test unless the templated environment ``name`` is rendered.

    Checked when called, against ``GB_HOME_DIR`` at that moment: the same value
    gbserver expands ``file://$GB_HOME`` from when the test's build runs.

    Args:
        name: The template's basename, e.g. ``"skypilot-slurm"``.

    Raises:
        pytest.skip.Exception: The environment's ``environment.yaml`` is missing.
    """
    env_yaml = templated_env_dir(name) / "environment.yaml"
    if not env_yaml.is_file():
        pytest.skip(
            f"templated environment {name} not rendered ({env_yaml} missing): run "
            "`make templated-envs ENV_PARAMS_DIR=<dir>` with a parameter file "
            f"<dir>/{name}.yaml (see configurations/templates/environments/README.md)"
        )


def requires_templated_env(name: str):
    """Decorator: skip a test (class or function) unless ``name`` is rendered.

    The rendered-environment check runs at test setup, not at import: for a class,
    before its ``setup_method`` (so a skipped build test creates no storage); for a
    function, before its body. It then sees the ``GB_HOME_DIR`` the test's build
    will use, even when a fixture or the conftest changed it after import. Runs on
    SPS CI/CD hosts (``RUNNING_IN_CICD=true``) are skipped too.

    Args:
        name: The template's basename, e.g. ``"skypilot-slurm"``.

    Returns:
        The decorator.
    """
    cicd = pytest.mark.skipif(
        os.environ.get("RUNNING_IN_CICD", "False").lower() == "true",
        reason="No cluster credentials on SPS CI/CD hosts",
    )

    def decorate(test: _T) -> _T:
        if isinstance(test, type):
            _check_before_setup(test, name)
            return cast(_T, cicd(test))
        func = cast(Callable[..., Any], test)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            skip_unless_templated_env(name)
            return func(*args, **kwargs)

        return cast(_T, cicd(wrapper))

    return decorate


def _check_before_setup(cls: type, name: str) -> None:
    """Make ``cls.setup_method`` check the environment before the original runs.

    Args:
        cls: The test class.
        name: The template's basename.
    """
    original = getattr(cls, "setup_method", None)
    # pytest passes ``method`` only to a setup_method with a named parameter after
    # ``self`` (``*args`` doesn't count), so the wrapper declares one, and forwards it
    # only when the original takes it, by the same rule.
    pass_method = original is not None and _takes_method(original)

    def setup_method(self: Any, method: Any = None) -> None:
        skip_unless_templated_env(name)
        if original is None:
            return
        if pass_method:
            original(self, method)
        else:
            original(self)

    setup_method.__doc__ = getattr(original, "__doc__", None)
    cls.setup_method = setup_method  # type: ignore[attr-defined]


def _takes_method(setup: Callable[..., Any]) -> bool:
    """Whether an unbound ``setup_method`` accepts pytest's ``method`` argument.

    Args:
        setup: The class's original ``setup_method`` function.

    Returns:
        True when it has a positional parameter after ``self`` (pytest's own rule).
    """
    return getattr(setup, "__code__", None) is None or setup.__code__.co_argcount > 1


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

    skip_unless_templated_env(name)
    env_yaml = templated_env_dir(name) / "environment.yaml"
    return yaml.safe_load(env_yaml.read_text(encoding="utf-8"))


def gpu_constraint(env: dict) -> Optional[str]:
    """The ``#SBATCH --constraint`` a rendered SLURM environment pins every job to.

    Args:
        env: A rendered environment, as ``load_templated_env`` returns it.

    Returns:
        The constraint, lower-cased, or None when the environment sets none (the
        template leaves ``sbatch_options`` out when ``GPU_CONSTRAINT`` is "").
    """
    options = (env.get("config") or {}).get("sbatch_options") or {}
    constraint = options.get("constraint")
    return str(constraint).lower() if constraint else None


def skip_unless_gpu_fits_env(gpu_type: str, fixture: str, name: str) -> None:
    """Skip unless a fixture's GPU type can run on the rendered environment ``name``.

    The step build test fixtures ask for BlueVela's GPU (#876), while the rendered
    environment carries the developer's own parameters. With no constraint any GPU
    type fits; with a different one the fixture's build test could not run there
    either, so the check skips rather than fails.

    Args:
        gpu_type: The GPU type the fixture requests (e.g. ``"H200"``).
        fixture: The fixture's name, for the skip message.
        name: The templated environment's basename, e.g. ``"skypilot-slurm"``.

    Raises:
        pytest.skip.Exception: The environment is not rendered, or pins another GPU.
    """
    constraint = gpu_constraint(load_templated_env(name))
    if constraint is not None and gpu_type.lower() != constraint:
        pytest.skip(
            f"{fixture} requests {gpu_type}, but your rendered {name} environment pins "
            f"jobs to {constraint} (GPU_CONSTRAINT): the fixture targets BlueVela "
            "until its resources are generalized (#876)"
        )
