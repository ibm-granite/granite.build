# SPDX-License-Identifier: Apache-2.0

"""Every published step build-test fixture's ``step_uri`` resolves in its space.

``make publish-step`` copies each framework step's build tests to
``test-data/steps/<category>/<name>/<env>/<cluster>/``, with a ``build.yaml``
and a ``buildtest.yaml`` whose ``space_uri`` names the space the test runs in.
Those builds only run in the extended / live suites, so a ``step_uri`` that no
longer resolves (e.g. after a change to how ``space://steps/...`` URIs resolve)
would otherwise surface only in an integration run.  This resolves each
target's environment and each of its steps the way a build does, against that
space, and fails at unit-test time instead.

A ``build.yaml`` with no ``buildtest.yaml`` beside it is checked against the
shared local space, which is what every published fixture uses today.
"""

import pathlib
import re
from typing import Iterator, List, Optional, Tuple

import pytest
import yaml
from libgbtest.site_env import SITE_ENV_URI
from libgbtest.site_template import SLURM_TEMPLATE

from gbcommon.uri.space import SpaceURI
from gbcommon.uri.uri import URI
from gbserver.build.space import Space

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
FIXTURES = REPO_ROOT / "test-data" / "steps"
DEFAULT_SPACE = REPO_ROOT / "configurations" / "spaces" / "local"
_BUILD_KEYS = ("granite.build", "llm.build")
_TL_ATTRS = (
    "base_uris",
    "space_secrets",
    "current_env_dir_uri",
    "current_env_class_name",
    "current_env_subtype",
)


@pytest.fixture(autouse=True)
def _isolate_thread_local() -> Iterator[None]:
    """Save and restore the resolver's thread-local around each test."""
    tl = SpaceURI._thread_local
    saved = {a: getattr(tl, a, None) for a in _TL_ATTRS}
    try:
        yield
    finally:
        for attr, value in saved.items():
            if value is None:
                if hasattr(tl, attr):
                    delattr(tl, attr)
            else:
                setattr(tl, attr, value)


def _space_dir(build_yaml: pathlib.Path) -> pathlib.Path:
    """Return the space a fixture's build runs in, from its ``buildtest.yaml``.

    Args:
        build_yaml: The fixture's ``build.yaml``.

    Returns:
        The space directory: ``space_uri`` resolved against the fixture dir, or
        the shared local space when there is no ``buildtest.yaml``.
    """
    buildtest = build_yaml.with_name("buildtest.yaml")
    if not buildtest.is_file():
        return DEFAULT_SPACE
    space_uri = (yaml.safe_load(buildtest.read_text()) or {}).get("space_uri")
    assert space_uri, f"{buildtest} has no space_uri"
    rel = space_uri.removeprefix("file://")
    return (build_yaml.parent / rel).resolve()


def _targets(build_yaml: pathlib.Path) -> List[Tuple[str, str, List[str]]]:
    """Return ``(target, environment_uri, step_uris)`` for each target.

    Args:
        build_yaml: The fixture's ``build.yaml``.

    Returns:
        One entry per target that names an environment and steps.
    """
    data = yaml.safe_load(build_yaml.read_text()) or {}
    build = next((data[k] for k in _BUILD_KEYS if k in data), {}) or {}
    found = []
    for name, target in (build.get("targets") or {}).items():
        target = target or {}
        env_uri = target.get("environment_uri")
        steps = [s["step_uri"] for s in target.get("steps") or [] if s.get("step_uri")]
        if env_uri and steps:
            found.append((name, env_uri, steps))
    return found


def _cases() -> List[Tuple[str, pathlib.Path, str, str, List[str]]]:
    """Return one case per fixture target, for parametrization."""
    cases = []
    for build_yaml in sorted(FIXTURES.glob("**/build.yaml")):
        for target, env_uri, steps in _targets(build_yaml):
            fixture = build_yaml.parent.relative_to(FIXTURES)
            cases.append((f"{fixture}:{target}", build_yaml, target, env_uri, steps))
    return cases


def _env_dir(env_uri: str, build_dir: pathlib.Path) -> Optional[pathlib.Path]:
    """Return the environment's directory, as resolved for the build.

    Args:
        env_uri: The target's ``environment_uri``.
        build_dir: The fixture dir, which a relative ``file:`` URI is under.

    Returns:
        The directory holding the environment's ``environment.yaml``, or
        ``None`` when the URI doesn't resolve to a local directory.
    """
    if env_uri.startswith("file:") and not env_uri.startswith("file://"):
        rel = env_uri.removeprefix("file:")
        return (build_dir / rel).resolve()
    resolved = URI.get_uri(env_uri, default_scheme="file", secrets={})
    if resolved.uri is None:
        return None
    return pathlib.Path(resolved.uri.path).resolve()


def _env_types(env_dir: pathlib.Path) -> Tuple[Optional[str], Optional[str]]:
    """Return the environment's ``type`` and ``subtype``.

    Args:
        env_dir: The environment's directory.

    Returns:
        ``(type, subtype)`` from its ``environment.yaml``.
    """
    data = yaml.safe_load((env_dir / "environment.yaml").read_text()) or {}
    return data.get("type"), data.get("subtype")


def _template_types(
    template: pathlib.Path = SLURM_TEMPLATE,
) -> Tuple[Optional[str], Optional[str]]:
    """Return the top-level ``type`` and ``subtype`` of an environment template.

    The template's ``<% %>`` lines are not YAML, so it is read line by line.

    Args:
        template: The environment template ``make test-env`` renders.

    Returns:
        ``(type, subtype)`` from its top-level ``type:`` and ``subtype:`` lines.
    """
    text = template.read_text(encoding="utf-8")

    def _key(name: str) -> Optional[str]:
        m = re.search(rf"""^{name}:\s*["']?([^\s"'#]+)""", text, re.MULTILINE)
        return m.group(1) if m else None

    return _key("type"), _key("subtype")


def _fixture_env_types(
    env_uri: str, env_dir: pathlib.Path
) -> Tuple[Optional[str], Optional[str]]:
    """Return a target's environment ``type`` and ``subtype``.

    A ``file:site-env`` environment is rendered by ``make test-env`` from a private
    site file and is git-ignored, so it is absent in CI. Until it is rendered, take
    the class from the SLURM template it is rendered from by default.

    Args:
        env_uri: The target's ``environment_uri``.
        env_dir: The directory the URI resolves to.

    Returns:
        ``(type, subtype)`` of the environment.
    """
    if env_uri == SITE_ENV_URI and not (env_dir / "environment.yaml").is_file():
        return _template_types()
    return _env_types(env_dir)


CASES = _cases()


def test_fixtures_were_found():
    """Guard against the glob silently matching nothing."""
    assert len(CASES) >= 20, f"found only {len(CASES)} fixture targets"


@pytest.mark.parametrize(
    "build_yaml, target, env_uri, step_uris",
    [c[1:] for c in CASES],
    ids=[c[0] for c in CASES],
)
def test_fixture_step_uris_resolve(build_yaml, target, env_uri, step_uris):
    """Each step of each target resolves for that target's environment."""
    Space(_space_dir(build_yaml).as_uri())
    env_dir = _env_dir(env_uri, build_yaml.parent)
    assert env_dir is not None and (
        (env_dir / "environment.yaml").is_file() or env_uri == SITE_ENV_URI
    ), f"{target}: environment {env_uri} doesn't resolve to an environment"
    env_class, env_subtype = _fixture_env_types(env_uri, env_dir)
    assert env_class, f"{target}: environment {env_uri} has no type"

    with SpaceURI.with_current_env_class_name(
        env_class, env_dir_uri=env_dir.as_uri(), env_subtype=env_subtype
    ):
        for step_uri in step_uris:
            resolved = URI.get_uri(step_uri, default_scheme="file", secrets={})
            assert resolved.exists(), f"{target}: {step_uri} resolved but is missing"


def test_the_slurm_template_names_a_skypilot_slurm_environment():
    """The fallback class for an unrendered site-env is the template's."""
    assert _template_types() == ("Skypilot", "slurm")


def test_an_unrendered_site_env_falls_back_to_the_template(tmp_path):
    """No rendered environment.yaml (as in CI): the template supplies the class."""
    assert _fixture_env_types(SITE_ENV_URI, tmp_path / "site-env") == (
        "Skypilot",
        "slurm",
    )


def test_a_rendered_site_env_is_read(tmp_path):
    """A rendered environment.yaml wins over the template."""
    env_dir = tmp_path / "site-env"
    env_dir.mkdir()
    (env_dir / "environment.yaml").write_text("type: Other\nsubtype: x\n")
    assert _fixture_env_types(SITE_ENV_URI, env_dir) == ("Other", "x")


def test_some_published_fixtures_use_the_site_env():
    """The fallback is exercised: published fixtures on file:site-env exist."""
    assert any(c[3] == SITE_ENV_URI for c in CASES)
