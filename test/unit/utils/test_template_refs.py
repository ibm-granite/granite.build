# SPDX-License-Identifier: Apache-2.0

"""gbcommon.utils.template_refs: which ``<namespace>.variables`` references count.

The space and environment variable checks share these helpers, so a reference a
render would not evaluate (or that supplies its own fallback) must not be reported
as missing.
"""

import pytest

from gbcommon.uri.uri import missing_space_variables
from gbcommon.utils.template_refs import missing_variables, referenced_variables


@pytest.mark.parametrize(
    "text,expected",
    [
        ("{{ environment.variables.ZONE }}", {"ZONE"}),
        ("{{environment.variables['ZONE']}}:2", {"ZONE"}),
        ("a {{ environment.variables.A }} b {{ environment.variables.B }}", {"A", "B"}),
        ("{{ environment.variables.ZONE | upper }}", {"ZONE"}),
        ("{% if environment.variables.ZONE %}a{% endif %}", {"ZONE"}),
        ("{% if x %}a{% elif environment.variables.Z == 'b' %}b{% endif %}", {"Z"}),
        ("{% for p in environment.variables.PARTS %}{{ p }}{% endfor %}", {"PARTS"}),
    ],
    ids=["attribute", "item", "two", "other-filter", "if", "elif", "for"],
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
        "{% if environment.variables.ZONE is defined %}a{% endif %}",
        "{% if environment.variables.ZONE is not defined %}a{% endif %}",
        "{% if environment.variables.ZONE | default(false) %}a{% endif %}",
        "{% raw %}{% if environment.variables.ZONE %}a{% endif %}{% endraw %}",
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
        "is-defined",
        "is-not-defined",
        "if-default",
        "raw-statement",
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


def test_the_space_check_sees_a_reference_in_an_if():
    """A {% if %} on an undefined space variable is reported, as on main: a lenient
    render would treat it as false and silently take the other branch."""
    space_config = {"space": {"name": "s", "variables": {"A": "a"}}}
    uri = "hf:///org/{% if space.variables.X %}x{% else %}y{% endif %}"
    assert missing_space_variables(uri, space_config) == ["X"]
