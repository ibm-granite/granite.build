# SPDX-License-Identifier: Apache-2.0

"""Fill a fixture placeholder that a build test's own class supplies.

A fixture can name a value the tester provides, such as a container image, with
a ``__GBTEST_<NAME>__`` placeholder in its ``build.yaml`` and ``buildtest.yaml``.
The test class fills it in before the build runs: :func:`build_yaml_override`
renders the ``build.yaml`` into a temporary directory and points the harness at
the copy, and :func:`replace_placeholder_in_expected_configs` fills the expected
step configs from the loaded ``buildtest.yaml``. A placeholder that reaches the
build still unfilled (for example, when the ``gbtest`` CLI runs the fixture) is
refused before launch by
:func:`libgbtest.fixture_render.check_no_unfilled_placeholders`.

The rendered ``build.yaml`` sits alone in its temporary directory, so a fixture
filled this way can't use relative ``file://`` URIs. The value is substituted into
the YAML text as is, not quoted, so it should be a plain scalar (an image
reference, a name); a value with `` #`` or a leading YAML indicator would parse
differently.
"""

import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from libgbtest.buildrunner.buildtest import (
    AbstractYamlBuildRunnerTest,
    BuildTestSpecification,
)


def render_placeholder_build_yaml(
    src: Path, dest_dir: Path, placeholder: str, value: str
) -> Path:
    """Write ``src`` with ``placeholder`` replaced by ``value`` into ``dest_dir``.

    :param src: The fixture's build.yaml.
    :param dest_dir: Directory for the rendered copy.
    :param placeholder: The token to replace, e.g. ``__GBTEST_<NAME>__``.
    :param value: What to replace it with.
    :returns: The rendered build.yaml (``dest_dir / src.name``).
    :raises AssertionError: If ``src`` doesn't contain the placeholder.
    """
    text = src.read_text(encoding="utf-8")
    assert placeholder in text, f"{src} doesn't name {placeholder}"
    dest = dest_dir / src.name
    dest.write_text(text.replace(placeholder, value), encoding="utf-8")
    return dest


@contextmanager
def build_yaml_override(
    test: AbstractYamlBuildRunnerTest, placeholder: str, value: str
) -> Iterator[Path]:
    """Run ``test``'s build from a copy of its build.yaml with ``placeholder`` filled.

    The source is the build.yaml the test would otherwise run: an override already
    set (for example by another mixin, or the gbtest runner's ``--build-yaml``), else
    the ``build_yaml`` its buildtest.yaml names (``build.yaml`` beside it by
    default). For the duration of the block, ``test._build_yaml_override`` names the
    rendered copy, which ``_get_test_specification`` passes to the spec loader.
    Afterwards the copy is removed and the previous override, if any, restored. Use
    it around ``super()._run_yaml_spec``::

        with build_yaml_override(self, PLACEHOLDER, value):
            super()._run_yaml_spec(test_key, test_cancel)

    :param test: The running test.
    :param placeholder: The token to replace.
    :param value: What to replace it with.
    :returns: A context manager yielding the rendered build.yaml.
    """
    # pylint: disable=protected-access
    unset = object()
    previous = getattr(test, "_build_yaml_override", unset)
    src = Path(
        BuildTestSpecification.from_yaml(
            test._get_yaml_spec_dir() / "buildtest.yaml",
            build_yaml_override=None if previous is unset else previous,
        ).build_yaml
    )
    with tempfile.TemporaryDirectory(prefix="gbtest-placeholder-") as tmp:
        rendered = render_placeholder_build_yaml(src, Path(tmp), placeholder, value)
        test._build_yaml_override = str(rendered)
        try:
            yield rendered
        finally:
            if previous is unset:
                del test._build_yaml_override
            else:
                test._build_yaml_override = previous


def _replace_in(value: Any, placeholder: str, replacement: str) -> Any:
    """``value`` with ``placeholder`` replaced in every string it holds.

    Recurses into dicts (values only, not keys) and lists, returning new
    containers; anything else is returned unchanged.

    :param value: A config value from a loaded buildtest.yaml.
    :param placeholder: The token to replace.
    :param replacement: What to replace it with.
    :returns: The value with the placeholder replaced.
    """
    if isinstance(value, str):
        return value.replace(placeholder, replacement)
    if isinstance(value, dict):
        return {k: _replace_in(v, placeholder, replacement) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_in(v, placeholder, replacement) for v in value]
    return value


def replace_placeholder_in_expected_configs(
    spec: BuildTestSpecification, placeholder: str, value: str
) -> BuildTestSpecification:
    """``spec`` with ``placeholder`` replaced in its expected step configs.

    :param spec: The loaded buildtest.yaml.
    :param placeholder: The token to replace.
    :param value: What the build ran with.
    :returns: A copy of ``spec``; ``spec`` itself is unchanged.
    """
    targets = [
        target.model_copy(
            update={
                "expected_steps": [
                    step.model_copy(
                        update={"config": _replace_in(step.config, placeholder, value)}
                    )
                    for step in target.expected_steps
                ]
            }
        )
        for target in spec.target_expectations
    ]
    return spec.model_copy(update={"target_expectations": targets})
