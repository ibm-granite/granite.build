#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Unit tests for gbcli utils pure functions.

Ported from gbcli-upstream test/unit_tests/utils/test_utils.py. Pure functions —
no mocks and no IBM infrastructure required.
"""

import unittest
from unittest.mock import patch

import pytest

from gbcli.utils.utils import (
    generate_unique_id,
    remove_prefix,
    remove_suffix,
    resolve_canonical_expression_to_url,
    resolve_url_to_canonical_expression,
)

pytestmark = pytest.mark.standalone


class TestUtils(unittest.TestCase):
    def test__remove_prefix(self):
        """Test remove_prefix()"""

        x = remove_prefix("https://", "https://github.ibm.com/granite-dot-build/assets")
        assert x == "github.ibm.com/granite-dot-build/assets"

    def test__remove_suffix(self):
        """Test remove_suffix()"""

        x = remove_suffix("github.ibm.com/granite-dot-build/assets", "/assets")
        assert x == "github.ibm.com/granite-dot-build"

    def test__generate_unique_id(self):
        """Test generate_unique_id()"""

        x = generate_unique_id()
        assert len(x) == 8

    @patch("gbcli.utils.utils.github_domain", return_value="ghe.example.com")
    def test_resolve_canonical_expression_to_url(self, _domain):
        """test resolve_canonical_expression_to_url with multiple cases"""

        test_cases = [
            {
                "expression": "space-abc",
                "expected": "https://ghe.example.com/granite-dot-build/space-abc",
            },
            {
                "expression": "granite-dot-build/space-abc",
                "expected": "https://ghe.example.com/granite-dot-build/space-abc",
            },
            {
                "expression": "ghe.example.com/granite-dot-build/space-abc",
                "expected": "https://ghe.example.com/granite-dot-build/space-abc",
            },
            {
                "expression": "https://ghe.example.com/granite-dot-build/space-abc",
                "expected": "https://ghe.example.com/granite-dot-build/space-abc",
            },
            {
                "expression": "/space-abc",
                "expected": "https://ghe.example.com/granite-dot-build/space-abc",
            },
        ]

        for case in test_cases:
            with self.subTest(case=case):
                result = resolve_canonical_expression_to_url(
                    case["expression"], addSuffix=False
                )
                self.assertEqual(result, case["expected"])

    @patch("gbcli.utils.utils.github_domain", return_value="ghe.example.com")
    def test_resolve_url_to_canonical_expression(self, _domain):
        """test resolve_url_to_canonical_expression"""

        test_cases = [
            {
                "url": "https://ghe.example.com/granite-dot-build/space-abc",
                "expected": "space-abc",
            },
            {
                "url": "https://ghe.example.com/project-org/space-abc",
                "expected": "project-org/space-abc",
            },
        ]

        for case in test_cases:
            with self.subTest(case=case):
                result = resolve_url_to_canonical_expression(
                    case["url"], removeSuffix=True
                )
                self.assertEqual(result, case["expected"])
