# SPDX-License-Identifier: Apache-2.0

"""The live tests' environment: .env.test, the pytest_gbtest_load_test_env hook, requires_env."""

import os
from pathlib import Path

import libgbtest.local_postgres
import pluggy
import pytest
from libgbtest import hookspecs, live_env

_REPO_ROOT = Path(__file__).resolve().parents[2]

pytest_plugins = ["pytester"]


@pytest.fixture
def no_env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Point the default env file at a missing one, and unset GBTEST_ENV_FILE."""
    monkeypatch.delenv(live_env.ENV_VAR_GBTEST_ENV_FILE, raising=False)
    monkeypatch.setattr(live_env, "DEFAULT_ENV_FILE", tmp_path / "missing.env.test")


def _unset(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Unset ``name`` for this test, and unset it again afterwards whatever the test set.

    ``monkeypatch.delenv`` of an unset variable records nothing to undo, so a value set
    later by the code under test would leak into later tests.
    """
    monkeypatch.setenv(name, "")
    monkeypatch.delenv(name)


def _hook_with(*plugins: object) -> pluggy.HookRelay:
    """Return the hook relay of a plugin manager with the gbtest hooks and ``plugins``."""
    pm = pluggy.PluginManager("pytest")
    pm.add_hookspecs(hookspecs)
    for plugin in plugins:
        pm.register(plugin)
    return pm.hook


class _SetPlugin:
    """A plugin that records the hook's arguments and sets one variable."""

    def __init__(self, name: str, value: str) -> None:
        self.name, self.value = name, value
        self.required: tuple[str, ...] = ()
        self.placeholders: tuple[str, ...] = ()

    @pytest.hookimpl
    def pytest_gbtest_load_test_env(self, config, required, placeholders) -> None:
        self.required = tuple(required)
        self.placeholders = tuple(placeholders)
        os.environ[self.name] = self.value


def test_env_file_fills_only_unset_variables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A variable already set in the environment wins over the env file."""
    env_file = tmp_path / ".env.test"
    env_file.write_text("GBTEST_X_SET=from-file\nGBTEST_X_UNSET=from-file\n")
    monkeypatch.setenv("GBTEST_X_SET", "from-env")
    _unset(monkeypatch, "GBTEST_X_UNSET")

    assert live_env.load_env_file(env_file) == env_file
    assert os.environ["GBTEST_X_SET"] == "from-env"
    assert os.environ["GBTEST_X_UNSET"] == "from-file"


def test_env_file_fills_blank_and_replaceable_variables(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A blank value counts as unset, and a replaceable placeholder is replaced."""
    env_file = tmp_path / ".env.test"
    env_file.write_text("GBTEST_X_BLANK=from-file\nGBTEST_X_PLACEHOLDER=from-file\n")
    monkeypatch.setenv("GBTEST_X_BLANK", " ")
    monkeypatch.setenv("GBTEST_X_PLACEHOLDER", "mock-value")

    live_env.load_env_file(env_file, replaceable={"GBTEST_X_PLACEHOLDER"})
    assert os.environ["GBTEST_X_BLANK"] == "from-file"
    assert os.environ["GBTEST_X_PLACEHOLDER"] == "from-file"


def test_env_file_values_are_taken_as_written(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """``${VAR}`` in a value is not expanded."""
    env_file = tmp_path / ".env.test"
    env_file.write_text("GBTEST_X_DOLLAR=pa${HOME}ss\n")
    _unset(monkeypatch, "GBTEST_X_DOLLAR")

    live_env.load_env_file(env_file)
    assert os.environ["GBTEST_X_DOLLAR"] == "pa${HOME}ss"


@pytest.mark.skipif(
    not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads any file"
)
def test_unreadable_env_file_is_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An env file that can't be read is logged and skipped, not an error."""
    env_file = tmp_path / ".env.test"
    env_file.write_text("GBTEST_X_UNREADABLE=1\n")
    env_file.chmod(0)
    try:
        with caplog.at_level("WARNING", logger=live_env.__name__):
            assert live_env.load_env_file(env_file) is None
    finally:
        env_file.chmod(0o600)
    assert "can't read it" in caplog.text
    assert "GBTEST_X_UNREADABLE" not in os.environ


def test_env_file_that_is_not_utf8_is_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """An env file that isn't UTF-8 is logged and skipped, not an error."""
    env_file = tmp_path / ".env.test"
    env_file.write_bytes("GBTEST_X_LATIN1=caf\u00e9\n".encode("latin-1"))
    with caplog.at_level("WARNING", logger=live_env.__name__):
        assert live_env.load_env_file(env_file) is None
    assert "can't read it (UnicodeDecodeError)" in caplog.text
    assert "GBTEST_X_LATIN1" not in os.environ


@pytest.mark.parametrize("ignore_file", [".gitignore", ".dockerignore"])
def test_secret_files_are_ignored(ignore_file: str) -> None:
    """Kept out of commits and out of image build contexts (Dockerfile.monitoring
    copies the whole context)."""
    lines = (_REPO_ROOT / ignore_file).read_text().splitlines()
    assert ".env.test" in lines
    if ignore_file == ".dockerignore":
        assert ".secrets/" in lines


def test_env_file_named_by_gbtest_env_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_env_file: None
) -> None:
    """``GBTEST_ENV_FILE`` names the env file to load instead of ``.env.test``."""
    env_file = tmp_path / "custom.env"
    env_file.write_text("GBTEST_X_NAMED=yes\n")
    monkeypatch.setenv(live_env.ENV_VAR_GBTEST_ENV_FILE, str(env_file))
    _unset(monkeypatch, "GBTEST_X_NAMED")

    assert live_env.load_env_file() == env_file
    assert os.environ["GBTEST_X_NAMED"] == "yes"


def test_missing_env_file_loads_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, no_env_file: None
) -> None:
    """Neither a missing ``.env.test`` nor a missing named file loads anything."""
    assert live_env.load_env_file() is None
    monkeypatch.setenv(live_env.ENV_VAR_GBTEST_ENV_FILE, str(tmp_path / "nope"))
    assert live_env.load_env_file() is None


def test_load_test_env_without_plugins_or_file_changes_nothing(
    no_env_file: None,
) -> None:
    """With no env file and no plugin, nothing changes and no reload is needed."""
    before = dict(os.environ)
    assert live_env.load_test_env(_hook_with(), config=None) is False
    assert dict(os.environ) == before


def test_load_test_env_reports_a_change_from_the_env_file_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The env file alone changing the environment still triggers the module reload."""
    env_file = tmp_path / ".env.test"
    env_file.write_text("GBTEST_X_FILE_ONLY=from-file\n")
    monkeypatch.setenv(live_env.ENV_VAR_GBTEST_ENV_FILE, str(env_file))
    _unset(monkeypatch, "GBTEST_X_FILE_ONLY")

    assert live_env.load_test_env(_hook_with(), config=None) is True
    assert os.environ["GBTEST_X_FILE_ONLY"] == "from-file"


def test_load_test_env_calls_plugins_with_the_required_names(
    monkeypatch: pytest.MonkeyPatch, no_env_file: None
) -> None:
    """The hook gets the required names; a value it sets needs a reload."""
    _unset(monkeypatch, "GBTEST_X_PLUGIN")
    plugin = _SetPlugin("GBTEST_X_PLUGIN", "from-plugin")

    assert live_env.load_test_env(_hook_with(plugin), config=None) is True
    assert os.environ["GBTEST_X_PLUGIN"] == "from-plugin"
    assert plugin.required == tuple(live_env.TEST_REQUIRED_ENV_VARS)
    assert "HF_TOKEN" in plugin.required
    assert not plugin.placeholders


def test_load_test_env_passes_the_placeholders_the_env_file_left(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A plugin learns which values are still mock placeholders, so it can replace them."""
    env_file = tmp_path / ".env.test"
    env_file.write_text("GBTEST_X_REPLACED=from-file\n")
    monkeypatch.setenv(live_env.ENV_VAR_GBTEST_ENV_FILE, str(env_file))
    monkeypatch.setenv("GBTEST_X_REPLACED", "mock-replaced")
    monkeypatch.setenv("GBTEST_X_LEFT", "mock-left")
    _unset(monkeypatch, "GBTEST_X_PLUGIN")
    plugin = _SetPlugin("GBTEST_X_PLUGIN", "from-plugin")

    live_env.load_test_env(
        _hook_with(plugin),
        config=None,
        replaceable={"GBTEST_X_REPLACED", "GBTEST_X_LEFT"},
    )
    assert plugin.placeholders == ("GBTEST_X_LEFT",)


def test_local_postgres_settings_win_over_a_plugin(
    monkeypatch: pytest.MonkeyPatch, no_env_file: None
) -> None:
    """A plugin can't replace the local test PostgreSQL's ``GBSERVER_SQL_*`` settings."""
    monkeypatch.setattr(libgbtest.local_postgres, "GBTEST_LOCAL_POSTGRES", True)
    monkeypatch.setenv("GBSERVER_SQL_PASSWD", "local")
    plugin = _SetPlugin("GBSERVER_SQL_PASSWD", "from-plugin")

    live_env.load_test_env(_hook_with(plugin), config=None)
    assert os.environ["GBSERVER_SQL_PASSWD"] == "local"


_CONFTEST = f"""
# Loads granite.build's test setup the way another repository does: through
# steps/conftest.py, by path.
import importlib.util

_spec = importlib.util.spec_from_file_location(
    "gb_steps_conftest", {str(_REPO_ROOT / "steps" / "conftest.py")!r}
)
_bridge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_bridge)
pytest_addoption = _bridge.pytest_addoption
"""

_PLUGIN = """
import os

import pytest


@pytest.hookimpl(optionalhook=True)
def pytest_gbtest_load_test_env(config, required):
    assert "HF_TOKEN" in required
    os.environ.setdefault("HF_TOKEN", "from-plugin")
"""

_TESTS = """
import os

import pytest
from libgbtest.live_env import requires_env


def test_plugin_value():
    assert os.environ["HF_TOKEN"] == "from-plugin"


def test_env_file_value():
    assert os.environ["GITHUB_TOKEN"] == "from-env-file"


@requires_env("HF_TOKEN", "GITHUB_TOKEN")
def test_runs_when_set():
    pass


@pytest.mark.requires_env("GBTEST_X_NEVER_SET")
def test_skips_when_unset():
    pass


@requires_env("GBTEST_X_BLANK")
def test_skips_when_blank():
    pass
"""


def test_a_plugin_supplies_secrets_through_the_steps_bridge(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plugin from another repo fills the environment; requires_env skips the rest."""
    pytester.makeconftest(_CONFTEST)
    pytester.makepyfile(site_secrets=_PLUGIN, test_site=_TESTS)
    env_file = pytester.path / "site.env"
    env_file.write_text("GITHUB_TOKEN=from-env-file\n")

    for name in [*live_env.TEST_REQUIRED_ENV_VARS, "PYTEST_ADDOPTS"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(live_env.ENV_VAR_GBTEST_ENV_FILE, str(env_file))
    # Only the plugin named below: a site plugin installed in this venv (e.g. one that
    # loads secrets from a secret manager) would otherwise replace the test's values.
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("GBTEST_X_BLANK", " ")
    monkeypatch.setenv("GBTEST_MODE", "live")
    # A standalone server, the default.
    for name in ("GB_ENVIRONMENT", "GBSERVER_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(
            [str(pytester.path), str(_REPO_ROOT / "src"), str(_REPO_ROOT / "test")]
        ),
    )

    result = pytester.runpytest_subprocess(
        "-p", "site_secrets", "-p", "no:cacheprovider", "-rs"
    )
    result.assert_outcomes(passed=3, skipped=2)
    result.stdout.fnmatch_lines(
        ["*GBTEST_X_NEVER_SET not set*", "*GBTEST_X_BLANK not set*"]
    )


_MOCK_TESTS = """
import os


def test_env_file_replaces_the_mock_placeholder():
    assert os.environ["GITHUB_TOKEN"] == "from-env-file"


def test_other_placeholders_stay():
    assert os.environ["GBTEST_ADMIN_GITHUB_TOKEN"] == "mock-admin-token"
"""


def test_live_secrets_in_mock_mode_replace_the_placeholders(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """GBTEST_LIVE_SECRETS=true: the env file replaces the mock placeholders it sets."""
    pytester.makeconftest(_CONFTEST)
    pytester.makepyfile(test_mock_site=_MOCK_TESTS)
    env_file = pytester.path / "site.env"
    env_file.write_text("GITHUB_TOKEN=from-env-file\n")

    for name in [*live_env.TEST_REQUIRED_ENV_VARS, "PYTEST_ADDOPTS"]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(live_env.ENV_VAR_GBTEST_ENV_FILE, str(env_file))
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("GBTEST_MODE", "mock")
    monkeypatch.setenv("GBTEST_LIVE_SECRETS", "true")
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(
            [str(pytester.path), str(_REPO_ROOT / "src"), str(_REPO_ROOT / "test")]
        ),
    )

    result = pytester.runpytest_subprocess("-p", "no:cacheprovider")
    result.assert_outcomes(passed=2)


_RECORDING_PLUGIN = """
import os

import pytest


@pytest.hookimpl(optionalhook=True)
def pytest_gbtest_load_test_env(config, required):
    os.environ["GBTEST_X_PLUGIN_CALLED"] = "yes"
"""

_MOCK_DEFAULT_TESTS = """
import os


def test_env_file_and_plugins_are_not_loaded():
    assert os.environ["GITHUB_TOKEN"] == "mock-github-token"
    assert "GBTEST_X_PLUGIN_CALLED" not in os.environ
"""


def test_mock_mode_loads_neither_the_env_file_nor_plugins(
    pytester: pytest.Pytester, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without GBTEST_LIVE_SECRETS, mock mode keeps its placeholders and calls no plugin."""
    pytester.makeconftest(_CONFTEST)
    pytester.makepyfile(
        recording=_RECORDING_PLUGIN, test_mock_default=_MOCK_DEFAULT_TESTS
    )
    env_file = pytester.path / "site.env"
    env_file.write_text("GITHUB_TOKEN=from-env-file\n")

    for name in [
        *live_env.TEST_REQUIRED_ENV_VARS,
        "PYTEST_ADDOPTS",
        "GBTEST_LIVE_SECRETS",
        "GBTEST_X_PLUGIN_CALLED",
    ]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(live_env.ENV_VAR_GBTEST_ENV_FILE, str(env_file))
    monkeypatch.setenv("PYTEST_DISABLE_PLUGIN_AUTOLOAD", "1")
    monkeypatch.setenv("GBTEST_MODE", "mock")
    # A standalone server, the default.
    for name in ("GB_ENVIRONMENT", "GBSERVER_MODE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(
            [str(pytester.path), str(_REPO_ROOT / "src"), str(_REPO_ROOT / "test")]
        ),
    )

    result = pytester.runpytest_subprocess("-p", "recording", "-p", "no:cacheprovider")
    result.assert_outcomes(passed=1)
