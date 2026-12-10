#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Unit tests for gbcli utils pure functions.

Ported from gbcli-upstream test/unit_tests/utils/test_utils.py. Pure functions —
no mocks and no IBM infrastructure required.
"""

import unittest

import pytest

from gbcli.utils.utils import (
    generate_unique_id,
    remove_prefix,
    remove_suffix,
)

pytestmark = pytest.mark.standalone


class TestUtils(unittest.TestCase):
    def test__remove_prefix(self):
        """Test remove_prefix()"""

        x = remove_prefix("https://", "https://github.example.com/my-org/assets")
        assert x == "github.example.com/my-org/assets"

    def test__remove_suffix(self):
        """Test remove_suffix()"""

        x = remove_suffix("github.example.com/my-org/assets", "/assets")
        assert x == "github.example.com/my-org"

    def test__generate_unique_id(self):
        """Test generate_unique_id()"""

        x = generate_unique_id()
        assert len(x) == 8
