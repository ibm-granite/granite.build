# SPDX-License-Identifier: Apache-2.0

"""A recipe that declares ENVIRONMENT_URI routes every target through it.

The parameter exists so moving a recipe to another environment is a one-line change in
its parameters.yaml, or in the site file a recipe copies from its site.example.yaml (in
the recipe's directory or any directory above it, up to recipes/). A target that still
spells the URI literally
would stay behind on the old environment, silently, after that change.
"""

import pathlib
import re

import pytest

_RECIPES = pathlib.Path(__file__).resolve().parents[3] / "recipes"


def _declares(path):
    """True if path is a file with a top-level ENVIRONMENT_URI key."""
    return path.is_file() and bool(
        re.search(r"^ENVIRONMENT_URI:", path.read_text(encoding="utf-8"), re.M)
    )


def _site_example_declares(recipe):
    """True if a site.example.yaml in recipe or a directory above it, up to
    recipes/, declares ENVIRONMENT_URI."""
    for d in (recipe, *recipe.parents):
        if _declares(d / "site.example.yaml"):
            return True
        if d == _RECIPES:
            return False
    return False


_DECLARING = sorted(
    p.parent
    for p in _RECIPES.glob("**/build.yaml")
    if _declares(p.parent / "parameters.yaml") or _site_example_declares(p.parent)
)


def test_at_least_one_recipe_declares_it():
    assert _DECLARING


@pytest.mark.parametrize(
    "recipe", _DECLARING, ids=lambda p: str(p.relative_to(_RECIPES))
)
def test_every_target_uses_the_parameter(recipe):
    uris = re.findall(
        r"^\s*environment_uri:\s*(.+?)\s*$",
        (recipe / "build.yaml").read_text(encoding="utf-8"),
        re.M,
    )
    assert uris
    assert set(uris) == {'"$${ENVIRONMENT_URI}"'}


# A recipe may take its environment from a space variable
# (`ENVIRONMENT_URI: "{{ space.variables.NAME }}"`), so each space can name its own:
# the in-repo local space sets the developer's templated environment, a shared space
# its own. The variable must then be defined in the in-repo local space, or the
# recipe fails there with an undefined-variable error.
_REPO = _RECIPES.parent
_LOCAL_SPACE = _REPO / "configurations" / "spaces" / "local"
_SPACE_VAR = re.compile(r"space\.variables\.([A-Za-z_]\w*)")


def _space_variables(recipe):
    """The space variables a recipe's parameters.yaml ENVIRONMENT_URI references."""
    params = recipe / "parameters.yaml"
    if not params.is_file():
        return set()
    m = re.search(
        r"^ENVIRONMENT_URI:\s*(.+?)\s*$", params.read_text(encoding="utf-8"), re.M
    )
    return set(_SPACE_VAR.findall(m.group(1))) if m else set()


_SPACE_VAR_RECIPES = [r for r in _DECLARING if _space_variables(r)]


def test_eval_recipes_take_their_environment_from_the_space():
    assert any("evals" in r.parts for r in _SPACE_VAR_RECIPES)


@pytest.mark.parametrize(
    "recipe", _SPACE_VAR_RECIPES, ids=lambda p: str(p.relative_to(_RECIPES))
)
def test_space_variable_is_defined_in_the_local_space(recipe):
    import yaml

    space = yaml.safe_load((_LOCAL_SPACE / "space.yaml").read_text(encoding="utf-8"))
    missing = _space_variables(recipe) - set(space.get("variables") or {})
    assert not missing, f"configurations/spaces/local doesn't define {sorted(missing)}"


@pytest.fixture(name="space_resolver")
def _space_resolver():
    """Save and restore the URI resolver's thread-local state around a test."""
    from gbcommon.uri.space import SpaceURI
    from gbcommon.uri.uri import URI

    saved = [(tl, dict(vars(tl))) for tl in (SpaceURI._thread_local, URI._thread_local)]
    try:
        yield
    finally:
        for tl, state in saved:
            for attr in list(vars(tl)):
                delattr(tl, attr)
            for attr, value in state.items():
                setattr(tl, attr, value)


def test_local_space_variable_resolves_to_the_templated_environment(
    tmp_path, monkeypatch, space_resolver
):
    """Through the local space, the variable names the developer's rendered
    skypilot-slurm environment (in ~/.granite.build), as a build resolves it."""
    from libgbtest.site_template import render_templated_home

    from gbcommon.uri.uri import URI
    from gbserver.build.space import Space

    home = render_templated_home(tmp_path / "gb_home")
    monkeypatch.setenv("GB_HOME_DIR", str(home))
    Space(_LOCAL_SPACE.as_uri())
    env = URI.get_uri(
        "{{ space.variables.SKYPILOT_SLURM_ENVIRONMENT_URI }}",
        default_scheme="file",
        secrets={},
    )
    path = pathlib.Path(env.uri.path)
    assert path.parts[-3:] == ("home", "environments", "skypilot-slurm")
    assert (path / "environment.yaml").is_file()
    assert str(path).startswith(str(home))
