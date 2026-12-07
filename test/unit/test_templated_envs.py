# SPDX-License-Identifier: Apache-2.0

"""``requires_templated_env`` decides its skip at test setup, not at import.

gbserver expands ``file://$GB_HOME`` from ``GB_HOME_DIR`` when a build runs, so the
skip must read ``GB_HOME_DIR`` at the same moment: these tests decorate first, then
change ``GB_HOME_DIR``, and check the decision follows the change.
"""

from pathlib import Path

import pytest
import yaml
from libgbtest.site_template import (
    EXAMPLE_PARAMETERS_FILE,
    SLURM_TEMPLATE,
    render,
    render_templated_home,
)
from libgbtest.templated_envs import (
    gpu_constraint,
    requires_templated_env,
    skip_unless_gpu_fits_env,
    skip_unless_templated_env,
    templated_env_dir,
)

_NAME = "skypilot-slurm"

# pytester runs a test file through pytest itself, so pytest calls setup_method.
pytest_plugins = ["pytester"]

# Run by pytest below. ``_Base.setup_method`` requires ``method``, as
# AbstractYamlBuildRunnerTest's does (libgbtest/utils.py).
_PYTEST_FILE = """
from libgbtest.templated_envs import requires_templated_env


class _Base:
    def setup_method(self, method):
        assert method is not None
        self.method_name = method.__name__


@requires_templated_env("skypilot-slurm")
class TestRequiresMethod(_Base):
    def test_it(self):
        assert self.method_name == "test_it"


@requires_templated_env("skypilot-slurm")
class TestNoMethodArg:
    def setup_method(self):
        self.ready = True

    def test_it(self):
        assert self.ready


@requires_templated_env("skypilot-slurm")
class TestNoSetup:
    def test_it(self):
        pass
"""


@requires_templated_env(_NAME)
class _Decorated:
    """A test class whose setup records that it ran."""

    def setup_method(self, method=None):
        """Record that the original setup ran.

        Args:
            method: The test method, as pytest passes it.
        """
        self.set_up = True


@requires_templated_env(_NAME)
class _NoSetup:
    """A test class with no setup_method of its own."""


@requires_templated_env(_NAME)
def _decorated_func(value):
    """Return ``value``, to show the wrapped function still runs.

    Args:
        value: Anything.

    Returns:
        ``value``.
    """
    return value


@pytest.fixture(name="empty_home")
def fixture_empty_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point GB_HOME_DIR at an empty home, after the decorators above ran.

    Returns:
        The home directory.
    """
    home = tmp_path / "empty"
    home.mkdir()
    monkeypatch.setenv("GB_HOME_DIR", str(home))
    return home


@pytest.fixture(name="rendered_home")
def fixture_rendered_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Point GB_HOME_DIR at a home with the templated environments rendered.

    Returns:
        The home directory.
    """
    home = tmp_path / "rendered"
    render_templated_home(home)
    monkeypatch.setenv("GB_HOME_DIR", str(home))
    return home


def test_class_skips_before_setup_when_not_rendered(empty_home: Path) -> None:
    """The class skips at setup, before its own setup_method creates anything."""
    obj = _Decorated()
    with pytest.raises(pytest.skip.Exception, match="make templated-envs"):
        obj.setup_method(None)
    assert not hasattr(obj, "set_up")


def test_class_runs_setup_when_rendered(rendered_home: Path) -> None:
    """With the environment rendered, the original setup_method runs."""
    obj = _Decorated()
    obj.setup_method(None)
    assert obj.set_up


def test_class_without_setup_method(empty_home: Path) -> None:
    """A class with no setup_method still gets the setup-time check."""
    with pytest.raises(pytest.skip.Exception):
        _NoSetup().setup_method(None)  # type: ignore[attr-defined]
    render_templated_home(empty_home)
    _NoSetup().setup_method(None)  # type: ignore[attr-defined]


def test_function_follows_gb_home_dir(empty_home: Path) -> None:
    """A decorated function skips or runs by GB_HOME_DIR at call time."""
    with pytest.raises(pytest.skip.Exception, match=_NAME):
        _decorated_func(1)
    render_templated_home(empty_home)
    assert _decorated_func(1) == 1


def test_skip_message_names_the_missing_file(empty_home: Path) -> None:
    """The skip says which file is missing and how to create it."""
    with pytest.raises(pytest.skip.Exception) as info:
        skip_unless_templated_env(_NAME)
    message = str(info.value)
    assert str(empty_home) in message
    assert f"<dir>/{_NAME}.yaml" in message


def test_pytest_runs_decorated_classes_when_rendered(
    pytester: pytest.Pytester, rendered_home: Path
) -> None:
    """Through pytest, each class's own setup_method gets the arguments it declares."""
    pytester.makepyfile(_PYTEST_FILE)
    pytester.runpytest("-p", "no:cacheprovider").assert_outcomes(passed=3)


def test_pytest_skips_decorated_classes_when_not_rendered(
    pytester: pytest.Pytester, empty_home: Path
) -> None:
    """Through pytest, every decorated class skips at setup."""
    pytester.makepyfile(_PYTEST_FILE)
    pytester.runpytest("-p", "no:cacheprovider").assert_outcomes(skipped=3)


def _write_env(config: dict) -> None:
    """Write a rendered skypilot-slurm environment with ``config`` into GB_HOME_DIR.

    Args:
        config: The environment's ``config`` mapping.
    """
    env_dir = templated_env_dir(_NAME)
    env_dir.mkdir(parents=True, exist_ok=True)
    env = {"name": "x", "type": "Skypilot", "config": config}
    (env_dir / "environment.yaml").write_text(yaml.safe_dump(env), encoding="utf-8")


@pytest.mark.parametrize(
    "config",
    [{}, {"sbatch_options": None}, {"sbatch_options": {"constraint": None}}],
)
def test_gpu_fits_an_environment_without_a_constraint(
    empty_home: Path, config: dict
) -> None:
    """No constraint pins nothing: any GPU fits, and nothing raises KeyError."""
    _write_env(config)
    skip_unless_gpu_fits_env("H200", "f/build.yaml", _NAME)


def test_gpu_fits_a_matching_constraint_in_any_case(empty_home: Path) -> None:
    """The fixture's GPU type matches the constraint case-insensitively."""
    _write_env({"sbatch_options": {"constraint": "H200"}})
    skip_unless_gpu_fits_env("h200", "f/build.yaml", _NAME)


def test_gpu_skips_on_another_constraint(empty_home: Path) -> None:
    """A different pinned GPU skips, naming both GPU types and #876."""
    _write_env({"sbatch_options": {"constraint": "a100"}})
    with pytest.raises(pytest.skip.Exception) as info:
        skip_unless_gpu_fits_env("H200", "f/build.yaml", _NAME)
    message = str(info.value)
    assert "H200" in message and "a100" in message and "#876" in message


def test_empty_gpu_constraint_renders_no_constraint(tmp_path: Path) -> None:
    """GPU_CONSTRAINT "" leaves sbatch_options out of the rendered environment."""
    params = yaml.safe_load(
        (SLURM_TEMPLATE.parent / EXAMPLE_PARAMETERS_FILE).read_text(encoding="utf-8")
    )
    params["GPU_CONSTRAINT"] = ""
    site = tmp_path / "params.yaml"
    site.write_text(yaml.safe_dump(params), encoding="utf-8")
    out = tmp_path / "environment.yaml"
    proc = render(site, out)
    assert proc.returncode == 0, proc.stderr
    env = yaml.safe_load(out.read_text(encoding="utf-8"))
    assert "sbatch_options" not in env["config"]
    assert gpu_constraint(env) is None
