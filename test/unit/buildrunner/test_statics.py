# SPDX-License-Identifier: Apache-2.0

import pytest

from gbserver.buildrunner.buildrunner import BuildRunner


class TestBuildRunnerStatics:

    def test_get_normalized_uri(self):
        rev = "v2"

        uri = "hf://huggingface.co/models/org/repo"
        new_uri = BuildRunner._get_normalized_uri(uri)
        assert new_uri.endswith("repo")

        uri = f"hf://huggingface.co/models/org/repo/{rev}"
        new_uri = BuildRunner._get_normalized_uri(uri)
        assert new_uri.endswith(rev)
