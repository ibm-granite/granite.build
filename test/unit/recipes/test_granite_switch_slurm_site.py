# SPDX-License-Identifier: Apache-2.0

"""recipes/granite-switch/skypilot/slurm/: the example site file.

The recipe runs on the templated skypilot-slurm environment, named by the space
variable SKYPILOT_SLURM_ENVIRONMENT_URI, and its site file holds only the
recipe's own site values. These tests check that the example holds exactly the
keys build.yaml reads that parameters.yaml doesn't default, that the two together
give the recipe every key, that it agrees with the environment template's example
parameters, and that nothing site-specific is committed under
recipes/granite-switch/skypilot/slurm/.
"""

import pathlib
import re

import pytest
import yaml
from libgbtest.site_template import (
    EXAMPLE_PARAMETERS_FILE,
    LEAK,
    REPO_ROOT,
    SLURM_TEMPLATE,
    leak_hits,
    undeclared_keys,
)

from gbcli.services.service_build import get_params_from_file, load_layered_params
from gbcli.utils.buildutil import apply_parameters

_SLURM = REPO_ROOT / "recipes" / "granite-switch" / "skypilot" / "slurm"
_RECIPE = _SLURM / "answerability-lora"
_BUILD = _RECIPE / "build.yaml"
_PARAMS = _RECIPE / "parameters.yaml"
_SITE = _RECIPE / "site.example.yaml"
# The environment template's own example parameters: the example environment the
# example site file pairs with.
_ENV_EXAMPLE = SLURM_TEMPLATE.parent / EXAMPLE_PARAMETERS_FILE
_LOCAL_SPACE = REPO_ROOT / "configurations" / "spaces" / "local" / "space.yaml"
_SPACE_VARIABLE = "SKYPILOT_SLURM_ENVIRONMENT_URI"

# The keys parameters.yaml used to default to one cluster's values (the GPU
# model, not the count, which stays the recipe's NUM_GPUS), and the CPU
# partition prepare runs on.
_RECIPE_SITE_KEYS = {
    "ENVIRONMENT_URI",
    "SOURCE_DATA_URI",
    "DATA_ROOT",
    "ADAPTER_ROOT",
    "GPU_ACCELERATOR",
    "CPU_PARTITION",
}


def _site():
    """The example site file, as a dict."""
    with open(_SITE, encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_example_site_is_a_flat_mapping():
    site = _site()
    assert isinstance(site, dict)
    for key in site:
        assert re.fullmatch(r"[A-Z][A-Z0-9_]*", key), key


def test_example_site_holds_only_the_recipes_own_keys():
    """No environment-template keys: the cluster comes from the templated
    environment, so the site file has exactly the recipe keys build.yaml reads."""
    site = set(_site())
    assert site == _RECIPE_SITE_KEYS, sorted(site ^ _RECIPE_SITE_KEYS)
    assert site <= undeclared_keys(_BUILD), sorted(site - undeclared_keys(_BUILD))


def test_environment_is_the_spaces_slurm_environment():
    """ENVIRONMENT_URI is the space variable, which the local space defines."""
    assert _site()["ENVIRONMENT_URI"] == f"{{{{ space.variables.{_SPACE_VARIABLE} }}}}"
    space = yaml.safe_load(_LOCAL_SPACE.read_text(encoding="utf-8"))
    assert _SPACE_VARIABLE in (space.get("variables") or {})


def test_example_site_agrees_with_the_example_environment():
    """CPU_PARTITION is both a recipe key and an environment value: the two
    examples name the same partition."""
    env = yaml.safe_load(_ENV_EXAMPLE.read_text(encoding="utf-8"))
    assert _site()["CPU_PARTITION"] == env["CPU_PARTITION"]


def test_site_keys_are_in_the_site_file_only():
    site = set(_site())
    params = set(get_params_from_file(str(_PARAMS)))
    assert _RECIPE_SITE_KEYS <= site, sorted(_RECIPE_SITE_KEYS - site)
    assert not site & params, sorted(site & params)


def test_site_and_parameters_give_the_recipe_every_key():
    reads = undeclared_keys(_BUILD)
    given = set(load_layered_params(str(_BUILD), [str(_SITE)]))
    assert _RECIPE_SITE_KEYS <= reads
    assert reads <= given, sorted(reads - given)


def test_example_site_uris_are_full_uris():
    site = _site()
    for key, value in site.items():
        # ENVIRONMENT_URI is a space-variable reference, checked above.
        if key.endswith("_URI") and key != "ENVIRONMENT_URI":
            assert re.match(r"[a-z][a-z0-9+]*://", str(value)), (key, value)
    # Plain paths: build.yaml prefixes them with env://.
    for key in ("DATA_ROOT", "ADAPTER_ROOT"):
        assert site[key].startswith("/"), (key, site[key])


def test_output_roots_are_visible_in_the_container():
    """prepare and train run in containers, which see only the environment's
    mounts and cluster workdir: the example's roots are under one of the example
    environment's."""
    site = _site()
    env = yaml.safe_load(_ENV_EXAMPLE.read_text(encoding="utf-8"))
    roots = [m["container_path"] for m in env["CONTAINER_MOUNTS"]]
    roots.append(env["CLUSTER_WORKDIR"])
    for key in ("DATA_ROOT", "ADAPTER_ROOT"):
        path = pathlib.PurePosixPath(site[key])
        assert any(path.is_relative_to(r) for r in roots), (key, site[key])


def test_every_target_runs_on_the_space_variable(tmp_path):
    """Rendered with the example site file, both targets name the space's SLURM
    environment, for gbserver to resolve through the space."""
    text = apply_parameters(
        _BUILD.read_text(encoding="utf-8"),
        [],
        load_layered_params(str(_BUILD), [str(_SITE)]),
        str(tmp_path),
    )
    targets = yaml.safe_load(text)["granite.build"]["targets"]
    assert {t["environment_uri"] for t in targets.values()} == {
        f"{{{{ space.variables.{_SPACE_VARIABLE} }}}}"
    }


def test_no_site_specific_tokens_under_the_slurm_recipes():
    files = [p for p in _SLURM.rglob("*") if p.is_file()]
    assert _SITE in files
    hits = leak_hits(files)
    assert not hits, "\n".join(hits)


@pytest.mark.parametrize(
    # Built from parts so the old values stay out of `git grep`.
    "line",
    [
        'DATA_ROOT: "/pr' + 'oj/x/data"',
        "User: granite" + "build",
    ],
)
def test_leak_guard_catches_the_old_defaults(line):
    """The guard is not vacuous: it catches the kinds of value the recipe and
    its environment used to name (a shared path, the user). The old site name
    itself is covered by test_templated_envs.py's leak-guard test."""
    assert LEAK.search(line), line


def test_leak_guard_allows_the_public_image_org():
    assert "quay.io/granitebuild/" in _PARAMS.read_text(encoding="utf-8")
    assert not leak_hits([_PARAMS])
