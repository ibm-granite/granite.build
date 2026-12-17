# SPDX-License-Identifier: Apache-2.0

"""Skip gates for build tests that run on a templated environment.

A templated environment (configurations/templates/environments/<name>/) exists
only once the developer renders it from their own parameter file into the GB home's assets
with ``make templated-envs ENV_PARAMS_DIR=<dir>``. Builds reference it as
``space://home/environments/<name>``, resolved through the spaces'
``file://$GB_HOME/configurations/assets`` base. A test on one skips, saying how to
create it, when it has not been rendered (checked at test setup, against the
``GB_HOME_DIR`` the build will use), and on CI/CD hosts (``RUNNING_IN_CICD=true``),
which have no cluster credentials.
"""

import functools
import os
from pathlib import Path
from typing import Any, Callable, TypeVar, cast

import pytest

from gbcommon.types.constants import get_gb_home_dir

_T = TypeVar("_T")


def templated_env_dir(name: str) -> Path:
    """The GB home assets directory a templated environment is rendered into.

    Args:
        name: The template's basename, e.g. ``"skypilot-slurm"``.

    Returns:
        ``$GB_HOME/configurations/assets/home/environments/<name>``, with the GB home
        made absolute as gbserver expands ``file://$GB_HOME`` (``~`` expanded, a
        relative ``GB_HOME_DIR`` taken against the current directory).
    """
    home = os.path.abspath(os.path.expanduser(get_gb_home_dir()))
    return Path(home) / "configurations" / "assets" / "home" / "environments" / name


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
            + _old_layout_hint(name)
        )


def _old_layout_hint(name: str) -> str:
    """A skip-reason suffix for a GB home still in the old (pre-#886) layout.

    Args:
        name: The template's basename, e.g. ``"skypilot-slurm"``.

    Returns:
        A sentence naming the old copy when
        ``$GB_HOME/local-space/overlay/home/environments/<name>/environment.yaml``
        exists (re-running ``make templated-envs`` moves it), else ``""``.
    """
    home = os.path.abspath(os.path.expanduser(get_gb_home_dir()))
    old = Path(home) / "local-space/overlay/home/environments" / name
    if not (old / "environment.yaml").is_file():
        return ""
    return (
        f". It was rendered in the old GB home layout, {old}: re-running "
        "`make templated-envs` moves it (see 'Moving an existing home' in that README)"
    )


def requires_templated_env(name: str):
    """Decorator: mark a test ``templated_cluster``, skip it until ``name`` is rendered.

    Applies to a test class or a test function. The ``templated_cluster`` mark keeps
    the test out of ``-m "not templated_cluster"`` selections, so the test module
    needs no ``pytestmark`` for it.

    The rendered-environment check runs at test setup, not at import: for a class,
    before its ``setup_method`` (so a skipped build test creates no storage); for a
    function, before its body. It then sees the ``GB_HOME_DIR`` the test's build
    will use, even when a fixture or the conftest changed it after import. Runs on
    CI/CD hosts (``RUNNING_IN_CICD=true``) are skipped too.

    Args:
        name: The template's basename, e.g. ``"skypilot-slurm"``.

    Returns:
        The decorator.
    """
    cicd = pytest.mark.skipif(
        os.environ.get("RUNNING_IN_CICD", "False").lower() == "true",
        reason="No cluster credentials on CI/CD hosts",
    )
    templated_cluster = pytest.mark.templated_cluster

    def decorate(test: _T) -> _T:
        if isinstance(test, type):
            _check_before_setup(test, name)
            return cast(_T, templated_cluster(cicd(test)))
        func = cast(Callable[..., Any], test)

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            skip_unless_templated_env(name)
            return func(*args, **kwargs)

        return cast(_T, templated_cluster(cicd(wrapper)))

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


def templated_env_identity_key(name: str) -> str | None:
    """The secret name the rendered environment's SSH config uses as ``IdentityKey``.

    Safe to call at import time (e.g. inside ``pytest.mark.skipif``): unlike
    :func:`load_templated_env` it never skips, so an unrendered environment gives
    ``None`` rather than a collection-time skip.

    Args:
        name: The template's basename, e.g. ``"skypilot-slurm"``.

    Returns:
        The first ``IdentityKey`` under ``config.cluster_ssh_configs`` (any cloud),
        i.e. the value of the parameter file's ``SSH_KEY_SECRET``; ``None`` when the
        environment is not rendered or no host sets one.
    """
    import yaml

    env_yaml = templated_env_dir(name) / "environment.yaml"
    if not env_yaml.is_file():
        return None
    env = yaml.safe_load(env_yaml.read_text(encoding="utf-8")) or {}
    ssh_configs = (env.get("config") or {}).get("cluster_ssh_configs") or {}
    for hosts in ssh_configs.values():
        for host in hosts or []:
            key = host.get("IdentityKey") if isinstance(host, dict) else None
            if key:
                return str(key)
    return None
