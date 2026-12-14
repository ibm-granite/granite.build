# SPDX-License-Identifier: Apache-2.0

"""The build-runner pod inherits gbserver's forwarded environment settings.

The runner, not the watcher, executes builds, so a setting applied only to the
watcher would look set and do nothing. ``BuildRunnerJob`` forwards a small set of
knobs via ``build_runner_extra_env_vars``, which ``k8s/dep-build-runner.yaml``
renders into the runner pod's env.

Asserted against the source, not a live ``BuildRunnerJob``: its constructor reads the
deployment YAML off disk and resolves an image tag, neither of which this needs.
"""

import ast
from pathlib import Path

import pytest

_BUILDRUNNERJOB = (
    Path(__file__).resolve().parents[3]
    / "src"
    / "gbserver"
    / "buildrunnerjob"
    / "buildrunnerjob.py"
)
_TEMPLATE = Path(__file__).resolve().parents[3] / "k8s" / "dep-build-runner.yaml"

# The (env-var-name constant -> value constant) pairs BuildRunnerJob must forward.
_FORWARDED_PAIRS = {
    "ENV_VAR_GH_DOMAIN": "DEFAULT_GH_DOMAIN",
    "ENV_VAR_WANDB_BASE_URL": "GBSERVER_WANDB_BASE_URL",
    "ENV_VAR_WANDB_PROJECT": "GBSERVER_WANDB_PROJECT",
}


def _extra_env_pairs() -> dict:
    """Extract the ``build_runner_extra_env_vars`` dict literal as name->name pairs.

    Parsed from the AST rather than matched as text so reformatting cannot break it
    and a commented-out line cannot satisfy it.

    :returns: Mapping of the dict's key ``Name`` ids to their value ``Name`` ids.
    :raises AssertionError: If the dict literal is not found in the source.
    """
    tree = ast.parse(_BUILDRUNNERJOB.read_text(encoding="utf-8"))
    dict_nodes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "build_runner_extra_env_vars"
        and isinstance(node.value, ast.Dict)
    ]
    assert dict_nodes, "build_runner_extra_env_vars dict literal not found"
    return {
        key.id: value.id
        for node in dict_nodes
        for key, value in zip(node.value.keys, node.value.values)
        if isinstance(key, ast.Name) and isinstance(value, ast.Name)
    }


def test_forwarded_settings_are_in_the_extra_env_dict():
    """Each forwarded knob is a value in the extra-env dict, keyed by its name const."""
    pairs = _extra_env_pairs()
    for key_const, value_const in _FORWARDED_PAIRS.items():
        assert (
            pairs.get(key_const) == value_const
        ), f"{key_const} not forwarded to the build runner; found {pairs}"


@pytest.mark.parametrize(
    "name", sorted(set(_FORWARDED_PAIRS) | set(_FORWARDED_PAIRS.values()))
)
def test_forwarded_names_are_imported(name):
    """A name used in the dict must be imported, or the module fails at import."""
    tree = ast.parse(_BUILDRUNNERJOB.read_text(encoding="utf-8"))
    imported = {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    assert name in imported


def test_lineage_provider_is_forwarded():
    """The runner records lineage with the provider this server resolved."""
    tree = ast.parse(_BUILDRUNNERJOB.read_text(encoding="utf-8"))
    keys = {
        key.id
        for node in ast.walk(tree)
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
        and node.target.id == "build_runner_extra_env_vars"
        and isinstance(node.value, ast.Dict)
        for key in node.value.keys
        if isinstance(key, ast.Name)
    }
    assert "ENV_VAR_LINEAGE_PROVIDER" in keys


def test_template_does_not_hardcode_lineage_settings():
    """Hardcoded entries would override, or duplicate, the forwarded values."""
    template = _TEMPLATE.read_text(encoding="utf-8")
    for name in (
        "GBSERVER_LINEAGE_PROVIDER",
        "GBSERVER_WANDB_BASE_URL",
        "GBSERVER_WANDB_PROJECT",
    ):
        assert f"- name: {name}" not in template


def test_template_renders_the_extra_env_vars():
    """The forwarding is inert unless the template still loops over the dict."""
    template = _TEMPLATE.read_text(encoding="utf-8")
    assert "build_runner_extra_env_vars.items()" in template
    assert "- name: '{{ k }}'" in template
