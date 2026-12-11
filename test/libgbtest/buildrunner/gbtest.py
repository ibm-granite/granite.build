# SPDX-License-Identifier: Apache-2.0

"""``gbtest`` CLI: run a single buildtest.yaml via the pytest harness.

Installed as a console script via ``[project.scripts]`` in pyproject.toml::

    gbtest path/to/buildtest.yaml [extra pytest args...]

``main()`` invokes ``pytest.main(...)`` against the sibling
``gbtest_runner.py`` (which defines ``TestYamlRunnerCli``) with
``--buildtest-yaml`` set to the supplied path.  Any extra args after the
YAML path are forwarded to pytest (e.g. ``-k test_runner_cancellation`` to
pick a single test method, ``-vv`` for more verbose output).

Two defaults gbtest adds, each overridable:

* ``--timeout=<timeout_minutes * 60 + 300>`` from the spec, so a long build is
  not killed by pytest's 20-minute ini default (pass ``--timeout=N`` to override);
* ``--fail-if-all-skipped``, so a run whose every test skipped (an unmet
  ``requires``) exits non-zero (pass ``--allow-skips`` to accept it).

This module is intentionally kept free of test-infrastructure imports so
that ``main()`` can run pytest in-process without prematurely loading
``lib.test_utils`` (which would freeze ``GBSERVER_GITHUB_TOKEN`` to its
pre-secrets value before ``pytest_sessionstart`` fires).  The heavy imports
live in ``gbtest_runner.py`` and are only triggered when pytest collects
that file — i.e. AFTER sessionstart.
"""

import sys
from pathlib import Path
from typing import Any, List, Optional, Tuple

import pytest
import yaml


def _split_build_yaml_flag(extra: List[str]) -> Tuple[Optional[str], List[str]]:
    """Pull a ``-f <path>`` / ``--build-yaml <path>`` override out of the run args.

    ``pytest`` has no ``-f`` option, so the gbtest CLI translates it into the
    ``--build-yaml`` pytest option (see ``main``). Returns
    ``(override_path_or_None, remaining_args)``.

    Raises:
        ValueError: if ``-f`` / ``--build-yaml`` is given without a path (e.g. a
            trailing bare ``-f``) — a usage error rather than a silent no-op.
    """
    override: Optional[str] = None
    rest: List[str] = []
    i = 0
    while i < len(extra):
        arg = extra[i]
        if arg in ("-f", "--build-yaml"):
            if i + 1 < len(extra):
                override = extra[i + 1]
                i += 2
                continue
            raise ValueError(f"{arg} requires a build.yaml path")
        if arg.startswith("--build-yaml="):
            override = arg.split("=", 1)[1]
            i += 1
            continue
        rest.append(arg)
        i += 1
    return override, rest


def _render_main(args: list[str]) -> int:
    """``gbtest render <build.yaml> [-o out]`` — print/write a skeleton buildtest.yaml.

    Kept out of ``main`` so the generator (and its gbcommon deps) is imported
    lazily, preserving this module's import-light property.
    """
    import argparse

    from libgbtest.buildrunner.buildtest_gen import generate_skeleton

    parser = argparse.ArgumentParser(prog="gbtest render")
    parser.add_argument("build_yaml")
    parser.add_argument("-o", "--out")
    ns = parser.parse_args(args)
    bp = Path(ns.build_yaml)
    if not bp.is_file():
        sys.stderr.write(f"gbtest render: not a file: {bp}\n")
        return 1
    text = generate_skeleton(bp)
    if ns.out:
        Path(ns.out).write_text(text, encoding="utf-8")
        sys.stderr.write(f"wrote {ns.out}\n")
    else:
        sys.stdout.write(text)
    return 0


def main() -> int:
    """Entry point for the ``gbtest`` console script.

    Returns:
        Exit code from pytest (0 for success, non-zero for failure).
    """
    if len(sys.argv) < 2:
        sys.stderr.write(
            "Usage: gbtest path/to/buildtest.yaml [extra pytest args...]\n"
            "       gbtest render path/to/build.yaml [-o out]\n"
        )
        return 2
    if sys.argv[1] == "render":
        if len(sys.argv) < 3:
            sys.stderr.write("Usage: gbtest render path/to/build.yaml [-o out]\n")
            return 2
        return _render_main(sys.argv[2:])
    yaml_path = Path(sys.argv[1]).resolve()
    if not yaml_path.is_file():
        sys.stderr.write(f"gbtest: not a file: {yaml_path}\n")
        return 1
    extra = sys.argv[2:]
    try:
        build_yaml_override, extra = _split_build_yaml_flag(extra)
    except ValueError as e:
        sys.stderr.write(f"gbtest: {e}\n")
        return 2
    try:
        args = _pytest_args(yaml_path, extra, build_yaml_override)
    except (OSError, ValueError, yaml.YAMLError) as e:
        sys.stderr.write(f"gbtest: {yaml_path}: {e}\n")
        return 1
    return pytest.main(args)


DEFAULT_TIMEOUT_MINUTES = 30
"""``BuildTestSpecification.timeout_minutes``'s default (not imported, to keep this
module import-light; a unit test checks the two agree)."""

TIMEOUT_MARGIN_SECONDS = 300
"""Room past the spec's build timeout for setup, the wait margin and teardown."""

ALLOW_SKIPS = "--allow-skips"
"""gbtest's own flag: accept a run in which every test skipped."""


def spec_timeout_seconds(data: Any) -> int:
    """pytest-timeout for a raw (parsed, unvalidated) spec: its build timeout plus a margin.

    Shared by gbtest and the YAML-only runner, which both need the value before
    the spec is validated.

    Args:
        data: The parsed buildtest.yaml (None for an empty file).

    Returns:
        ``timeout_minutes * 60 + TIMEOUT_MARGIN_SECONDS`` (``timeout_minutes``
        defaults to ``DEFAULT_TIMEOUT_MINUTES``).

    Raises:
        ValueError: if the spec is not a mapping, or ``timeout_minutes`` is not a
            whole number of minutes.
    """
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"the spec must be a mapping, got {type(data).__name__}")
    minutes = data.get("timeout_minutes", DEFAULT_TIMEOUT_MINUTES)
    if isinstance(minutes, bool):
        raise ValueError(f"timeout_minutes must be a number, got {minutes!r}")
    try:
        return int(minutes) * 60 + TIMEOUT_MARGIN_SECONDS
    except (TypeError, ValueError) as e:
        raise ValueError(f"timeout_minutes must be a number, got {minutes!r}") from e


def default_timeout_seconds(yaml_path: Path) -> int:
    """pytest-timeout for a spec file: its ``timeout_minutes`` plus a margin.

    pytest's ini default (``timeout = 1200``) would otherwise kill any build test
    whose ``timeout_minutes`` is over 15, and pytest-timeout's timer starts before
    the test reads the spec, so the value has to be on the command line.

    Args:
        yaml_path: The buildtest.yaml.

    Returns:
        ``timeout_minutes * 60 + TIMEOUT_MARGIN_SECONDS``.

    Raises:
        OSError: if the file can't be read.
        ValueError: if the spec is not a mapping or ``timeout_minutes`` is not a
            number (see :func:`spec_timeout_seconds`).
        yaml.YAMLError: if the file is not valid YAML.
    """
    return spec_timeout_seconds(yaml.safe_load(yaml_path.read_text(encoding="utf-8")))


def _has_option(args: List[str], name: str) -> bool:
    """Whether ``args`` already holds ``name`` or ``name=<value>``.

    Args:
        args: The pytest arguments.
        name: An option, e.g. ``--timeout``.

    Returns:
        True if the option is present, with or without ``=<value>``.
    """
    return any(a == name or a.startswith(f"{name}=") for a in args)


def _pytest_args(
    yaml_path: Path, extra: List[str], build_yaml_override: Optional[str]
) -> List[str]:
    """The pytest arguments gbtest runs a spec with.

    Adds a ``--timeout`` from the spec unless one is given, and
    ``--fail-if-all-skipped`` unless ``--allow-skips`` is given (an unmet
    ``requires`` would otherwise make a run of only skips exit 0).

    Args:
        yaml_path: The buildtest.yaml (absolute).
        extra: The user's extra pytest args (``-f`` already removed).
        build_yaml_override: The ``-f`` build.yaml, or None.

    Returns:
        The argument list for ``pytest.main``.

    Raises:
        OSError, ValueError, yaml.YAMLError: from reading the spec's timeout.
    """
    allow_skips = ALLOW_SKIPS in extra
    extra = [a for a in extra if a != ALLOW_SKIPS]
    runner_module = Path(__file__).resolve().parent / "gbtest_runner.py"
    args = ["-s", str(runner_module), f"--buildtest-yaml={yaml_path}"]
    if not _has_option(extra, "--timeout"):
        args.append(f"--timeout={default_timeout_seconds(yaml_path)}")
    if not allow_skips:
        args.append("--fail-if-all-skipped")
    args.extend(extra)
    if build_yaml_override:
        args.append(f"--build-yaml={Path(build_yaml_override).resolve()}")
    return args


if __name__ == "__main__":
    sys.exit(main())
