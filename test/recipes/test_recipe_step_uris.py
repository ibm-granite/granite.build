#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Every recipe's ``step_uri`` names a step that exists.

Renaming or moving a step leaves no error behind in a recipe that still uses the
old name, and the recipe's own tests do not catch it either: they check the
rendered config, not that the URI resolves. Three recipes kept
``space://steps/distill-sft-baseline`` for weeks after the step became
``distill-sft``. The reference sat behind ``INCLUDE_SFT``, off by default, so it
would only have failed on the first run that turned SFT on.

This scans the raw build.yaml text rather than a rendered build, so URIs inside
template branches that are off by default are checked too.
"""

import pathlib
import re

import pytest

_REPO = pathlib.Path(__file__).resolve().parents[2]
_ASSETS = _REPO / "configurations" / "assets"
# A templated environment's own steps (its steps/ directory), copied beside it
# when it is rendered into the GB home's assets.
_TEMPLATES = _REPO / "configurations" / "templates" / "environments"
_BUILTINS = _REPO / "src" / "gbserver" / "builtins" / "steps"
# Steps under the AWS environment's folder (subtypes: [aws]): a recipe gets one of
# these only when its build targets the skypilot-aws template.
_AWS_STEPS = _ASSETS / "environments" / "skypilot" / "aws" / "steps"
_AWS_ENV = re.compile(
    r"environment_uri:\s*[\"']?space://home/environments/skypilot-aws(?=[\"'\s]|$)",
    re.M,
)
_STEP_URI = re.compile(r"step_uri:\s*[\"']?space://steps/([\w./-]+?)[\"']?\s*$", re.M)
# Known references to steps this repository does not publish:
# (build.yaml relative to the repo root, step path) -> reason.
_DISTILL_REASON = "sage and bfcl steps are not in this repository; the recipe moves to steps/eval (#664)"
_LSF_REASON = "sage and bfcl steps are not in this repository"
_LSF_EVAL_RECIPES = {
    "bfcl-eval": ("bfcl-eval",),
    "code-eval": ("sage-eval",),
    "full-eval": ("sage-eval", "bfcl-eval"),
    "general-eval": ("sage-eval",),
    "math-eval": ("sage-eval",),
    "multilingual-eval": ("sage-eval",),
    "safety-eval": ("sage-eval",),
    "sft-10k-eval-test": ("sage-eval", "bfcl-eval"),
    "sft-eval-full-dataset": ("sage-eval", "bfcl-eval"),
    "export-results": ("bfcl-export", "sage-export"),
}
_KNOWN_MISSING = {
    **{
        (f"recipes/granite4-350m/lsf/{recipe}/build.yaml", step): _LSF_REASON
        for recipe, steps in _LSF_EVAL_RECIPES.items()
        for step in steps
    },
    **{
        (f"recipes/distill/{recipe}/build.yaml", step): _DISTILL_REASON
        for recipe in ("distill", "distill-eval")
        for step in (
            "sage-eval",
            "bfcl-eval",
            "sage-export",
            "bfcl-export",
            "combined-export",
        )
    },
}


def _recipe_step_uris():
    for build in sorted((_REPO / "recipes").glob("**/build.yaml")):
        rel = build.relative_to(_REPO).as_posix()
        for path in sorted(set(_STEP_URI.findall(build.read_text(encoding="utf-8")))):
            marks = []
            if (rel, path) in _KNOWN_MISSING:
                marks.append(
                    pytest.mark.xfail(reason=_KNOWN_MISSING[(rel, path)], strict=True)
                )
            yield pytest.param(
                build, path, id=f"{build.parent.name}:{path}", marks=marks
            )


def _step_exists(path: str, on_aws: bool) -> bool:
    """A published step at any environment level, or a gbserver builtin.

    Args:
        path: The step path below ``space://steps/``.
        on_aws: Whether the build targets the skypilot-aws template; only a
            Skypilot/aws environment gets the copies under
            ``environments/skypilot/aws/steps/`` (``subtypes: [aws]``).

    Returns:
        Whether a copy the build can resolve exists.
    """
    return (
        any(
            on_aws or not copy.is_relative_to(_AWS_STEPS)
            for copy in _ASSETS.glob(f"**/steps/{path}/step.yaml")
        )
        or any(_TEMPLATES.glob(f"*/steps/{path}/step.yaml"))
        or any(_BUILTINS.glob(f"*/{path}/step.yaml"))
    )


def test_recipes_are_scanned():
    """The regex still matches the recipes' format, or the check below is empty."""
    assert len(list(_recipe_step_uris())) > 50


@pytest.mark.parametrize("build, path", _recipe_step_uris())
def test_step_uri_names_an_existing_step(build, path):
    on_aws = bool(_AWS_ENV.search(build.read_text(encoding="utf-8")))
    assert _step_exists(path, on_aws), (
        f"{build.relative_to(_REPO)} uses space://steps/{path}, but no "
        f"steps/{path}/step.yaml is published under configurations/assets/ or "
        f"src/gbserver/builtins/steps/"
    )
