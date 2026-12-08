#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Find the ``<namespace>.variables.NAME`` references in Jinja template text.

Spaces and environments both expose string ``variables`` to templates, as
``{{ space.variables.NAME }}`` and ``{{ environment.variables.NAME }}``. A build that
names one its space or environment doesn't define should fail with a message naming
it, rather than with a generic template error or, in a lenient render, a literal
``{{ ... }}`` passed on. These helpers find the references statically, before rendering.

Only references a render would evaluate count:

- inside a ``{{ ... }}`` expression or a ``{% ... %}`` statement (such as
  ``{% if space.variables.NAME %}``), not in plain text, a ``{% raw %}`` block or a
  ``{# ... #}`` comment;
- not in an expression or statement with a ``default`` filter, which supplies a
  value when the variable is missing, nor in one that tests ``is defined`` /
  ``is not defined``, which guards against it;
- not a method call such as ``.get('NAME')``, which handles a missing name itself.

A lenient render turns an undefined name in a ``{% if %}`` into false, so missing
such a reference would silently take the other branch.
"""

import re
from typing import Iterable, List, Set

_RAW_BLOCK = re.compile(r"{%-?\s*raw\s*-?%}.*?{%-?\s*endraw\s*-?%}", re.S)
_COMMENT = re.compile(r"{#.*?#}", re.S)
# A {{ expression }} (group 1) or a {% statement %} (group 2).
_TEMPLATE_CODE = re.compile(r"{{(.*?)}}|{%(.*?)%}", re.S)
# Code that handles a missing variable itself: a default filter or a defined test.
_GUARDED = re.compile(r"\|\s*(?:default|d)\b|\bis\s+(?:not\s+)?defined\b")


def _reference_pattern(namespace: str) -> "re.Pattern[str]":
    """The regex for ``<namespace>.variables.NAME`` or ``<namespace>.variables['NAME']``.

    Args:
        namespace: The context name, e.g. ``"space"`` or ``"environment"``.

    Returns:
        A pattern whose groups 1 or 2 hold the variable name. An attribute followed
        by ``(`` (a method call) does not match.
    """
    ns = re.escape(namespace)
    return re.compile(
        rf"(?<![\w.]){ns}\.variables"
        r"(?:\.([A-Za-z_]\w*)\b(?!\s*\()|\[\s*['\"]([^'\"]+)['\"]\s*\])"
    )


def referenced_variables(texts: Iterable[str], namespace: str) -> Set[str]:
    """The ``<namespace>.variables`` names the template texts would evaluate.

    Args:
        texts: Template strings, as written (unrendered).
        namespace: The context name, e.g. ``"space"`` or ``"environment"``.

    Returns:
        The variable names referenced, excluding guarded ones (see the module doc).
    """
    pattern = _reference_pattern(namespace)
    names: Set[str] = set()
    for text in texts:
        if "{{" not in text and "{%" not in text:
            continue
        text = _COMMENT.sub("", _RAW_BLOCK.sub("", text))
        for expression, statement in _TEMPLATE_CODE.findall(text):
            code = expression or statement
            if _GUARDED.search(code):
                continue
            names.update(a or b for a, b in pattern.findall(code))
    return names


def missing_variables(
    texts: Iterable[str], namespace: str, defined: Iterable[str]
) -> List[str]:
    """The referenced ``<namespace>.variables`` names that ``defined`` lacks.

    Args:
        texts: Template strings, as written (unrendered).
        namespace: The context name, e.g. ``"space"`` or ``"environment"``.
        defined: The names the space or environment defines.

    Returns:
        The missing names, sorted and without duplicates.
    """
    return sorted(referenced_variables(texts, namespace) - set(defined))
