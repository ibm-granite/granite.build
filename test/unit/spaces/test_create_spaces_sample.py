#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""samples/config/create-spaces.yaml loads as a `gbserver create-spaces` file."""

import re
from pathlib import Path

import yaml

from gbserver.commands.command_create_spaces import CLICreateSpacesConfig
from gbserver.storage.stored_space import StoredSpace

_SAMPLE = Path(__file__).resolve().parents[3] / "samples/config/create-spaces.yaml"


def _sample_with_optional_fields() -> dict:
    """The sample with its commented-out optional fields turned on."""
    text = re.sub(
        r"^(\s*)# (hf_default_\w+:)", r"\1\2", _SAMPLE.read_text(), flags=re.M
    )
    return yaml.safe_load(text)


def test_sample_loads_as_create_spaces_config():
    config = CLICreateSpacesConfig.model_validate(yaml.safe_load(_SAMPLE.read_text()))
    assert [s.name for s in config.spaces] == ["public", "testspace"]
    for space in config.spaces:
        assert space.git_repo_uri.startswith("https://github.example.com/"), space


def test_sample_optional_fields_are_real_fields():
    """StoredSpace ignores unknown keys, so check the names before validating."""
    data = _sample_with_optional_fields()
    public = data["spaces"][0]
    assert {"hf_default_resource_group_id", "hf_default_resource_group_name"} <= set(
        public
    ), public
    for space in data["spaces"]:
        assert set(space) <= set(StoredSpace.model_fields), space
    config = CLICreateSpacesConfig.model_validate(data)
    assert config.spaces[0].hf_default_resource_group_name == "gbspace-public"
