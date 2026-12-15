#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""samples/config/create-spaces.yaml loads as a `gbserver create-spaces` file."""

from pathlib import Path

import yaml

from gbserver.commands.command_create_spaces import CLICreateSpacesConfig

_SAMPLE = Path(__file__).resolve().parents[3] / "samples/config/create-spaces.yaml"


def test_sample_loads_as_create_spaces_config():
    with open(_SAMPLE, "r", encoding="utf-8") as f:
        config = CLICreateSpacesConfig.model_validate(yaml.safe_load(f))
    assert [s.name for s in config.spaces] == ["public", "testspace"]
    for space in config.spaces:
        assert space.git_repo_uri.startswith("https://github.example.com/"), space
