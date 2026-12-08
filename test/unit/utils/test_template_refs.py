# SPDX-License-Identifier: Apache-2.0

"""gbcommon.utils.template_refs: which ``<namespace>.variables`` references count.

The space and environment variable checks share these helpers, so a reference a
render would not evaluate (or that supplies its own fallback) must not be reported
as missing.
"""

import pytest

from gbcommon.utils.template_refs import missing_variables, referenced_variables


@pytest.mark.parametrize(
    "text,expected",
    [
        ("{{ environment.variables.ZONE }}", {"ZONE"}),
        ("{{environment.variables['ZONE']}}:2", {"ZONE"}),
        ("a {{ environment.variables.A }} b {{ environment.variables.B }}", {"A", "B"}),
        ("{{ environment.variables.ZONE | upper }}", {"ZONE"}),
    ],
    ids=["attribute", "item", "two", "other-filter"],
)
def test_evaluated_references_are_found(text, expected):
    assert referenced_variables([text], "environment") == expected


@pytest.mark.parametrize(
    "text",
    [
        "environment.variables.ZONE",  # plain text, no expression
        "{{ environment.variables.ZONE | default('cpu') }}",
        "{{ environment.variables.ZONE | d('cpu') }}",
        "{{ environment.variables.get('ZONE') }}",
        "{% raw %}{{ environment.variables.ZONE }}{% endraw %}",
        "{# {{ environment.variables.ZONE }} #}",
        "{{ my_environment.variables.ZONE }}",
        "{{ space.variables.ZONE }}",
    ],
    ids=[
        "plain-text",
        "default",
        "d",
        "get",
        "raw",
        "comment",
        "other-name",
        "other-namespace",
    ],
)
def test_guarded_or_unevaluated_references_are_ignored(text):
    assert referenced_variables([text], "environment") == set()


def test_missing_names_are_sorted_and_unique():
    texts = [
        "{{ space.variables.B }}",
        "{{ space.variables.A }}/{{ space.variables.B }}",
        "{{ space.variables.C }}",
    ]
    assert missing_variables(texts, "space", {"C": "x"}) == ["A", "B"]
