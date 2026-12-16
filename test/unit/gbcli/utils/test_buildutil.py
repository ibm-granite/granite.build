#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Unit tests for gbcli buildutil: get_yaml_patches_in_steps (pure function with
get_yaml_diff mocked) and apply_parameters. No external services required.
"""

import unittest
from unittest.mock import patch

import jinja2
import pytest

from gbcli.utils import buildutil

pytestmark = pytest.mark.standalone


class TestGetYamlPatchesInSteps(unittest.TestCase):
    def test_sets_updated_yaml_when_patch_applies(self):
        """A successful patch must populate validation['updated_yaml'].

        Regression test: the guard previously read an unbound ``updated_yaml``
        local, raising UnboundLocalError on the first iteration.
        """
        validations = [{"json_patch": [{"op": "add", "path": "/x", "value": 1}]}]
        with patch.object(
            buildutil, "get_yaml_diff", return_value={"x": 1, "version": 1}
        ):
            buildutil.get_yaml_patches_in_steps({"version": 1}, validations)

        self.assertIn("updated_yaml", validations[0])
        self.assertIn("x: 1", validations[0]["updated_yaml"])

    def test_no_updated_yaml_when_no_patch(self):
        """No patch (get_yaml_diff returns None) leaves updated_yaml unset."""
        validations = [{"json_patch": []}]
        with patch.object(buildutil, "get_yaml_diff", return_value=None):
            buildutil.get_yaml_patches_in_steps({"version": 1}, validations)

        self.assertNotIn("updated_yaml", validations[0])

    def test_no_updated_yaml_when_patch_errors(self):
        """A failed patch (error sentinel) must not be recorded or propagated."""
        validations = [
            {"json_patch": [{"op": "add", "path": "/x", "value": 1}]},
            {"json_patch": [{"op": "add", "path": "/y", "value": 2}]},
        ]
        original = {"version": 1}
        with patch.object(
            buildutil,
            "get_yaml_diff",
            return_value={"error": "Could not apply patches to build file: boom"},
        ) as mocked:
            buildutil.get_yaml_patches_in_steps(original, validations)

        # No validation gets an updated_yaml, and the failed result is never
        # advanced as the next build state (every call sees the original dict).
        self.assertNotIn("updated_yaml", validations[0])
        self.assertNotIn("updated_yaml", validations[1])
        for call in mocked.call_args_list:
            self.assertEqual(call.args[0], original)


# The same build text rendered repeatedly, as a test grid or `gb build start` does; a
# loop, a branch and a variable, in the build file's delimiters.
_BUILD_TEXT = (
    "name: $${NAME}\n"
    "<% for n in RUNGS %>rung-$${n}: $${n * SCALE}\n<% endfor %>"
    "<% if FLAG %>flag: on<% else %>flag: off<% endif %>\n"
)


def test_repeated_renders_with_different_params_are_independent(tmp_path):
    """The compiled template is cached on the text; renders must not share state."""
    buildutil._build_template.cache_clear()
    first = buildutil.apply_parameters(
        _BUILD_TEXT, ["FLAG="], {"NAME": "a", "RUNGS": [1, 2], "SCALE": 10}, tmp_path
    )
    second = buildutil.apply_parameters(
        _BUILD_TEXT, ["FLAG=yes"], {"NAME": "b", "RUNGS": [3], "SCALE": 2}, tmp_path
    )
    again = buildutil.apply_parameters(
        _BUILD_TEXT, ["FLAG="], {"NAME": "a", "RUNGS": [1, 2], "SCALE": 10}, tmp_path
    )

    # Jinja drops the text's final newline (keep_trailing_newline is off).
    assert first == "name: a\nrung-1: 10\nrung-2: 20\nflag: off"
    assert second == "name: b\nrung-3: 6\nflag: on"
    assert again == first
    info = buildutil._build_template.cache_info()
    assert (info.misses, info.hits) == (1, 2)


def test_an_undefined_name_still_fails_after_a_cached_render(tmp_path):
    """StrictUndefined survives the cache: a missing parameter is an error every time."""
    buildutil._build_template.cache_clear()
    params = {"NAME": "a", "RUNGS": [], "SCALE": 1, "FLAG": ""}
    buildutil.apply_parameters(_BUILD_TEXT, [], dict(params), tmp_path)
    del params["SCALE"]
    params["RUNGS"] = [1]

    with pytest.raises(jinja2.exceptions.UndefinedError, match="SCALE"):
        buildutil.apply_parameters(_BUILD_TEXT, [], params, tmp_path)


if __name__ == "__main__":
    unittest.main()
