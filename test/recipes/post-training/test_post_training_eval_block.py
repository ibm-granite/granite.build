# SPDX-License-Identifier: Apache-2.0

"""The text the post-training recipes share, held equal.

`gb build start` uploads build.yaml alone (ibm-granite/granite.build#628), so the
sft, sft-eval, rl and rl-eval recipes cannot include a shared file. They carry the
same catalog checks and eval targets between markers instead, and the results
target carries results.py inline. These tests fail as soon as one copy changes
without the others.
"""

import re

import pytest
from libgbtest.site_template import REPO_ROOT

_ROOT = REPO_ROOT / "recipes" / "post-training"
_BUILDS = [_ROOT / r / "build.yaml" for r in ("sft", "sft-eval", "rl", "rl-eval")]
_RESULTS_PY = _ROOT / "results.py"

_SHARED = {
    "catalog": re.compile(
        r"^# ─── catalog \(shared by sft, sft-eval, rl and rl-eval\) ───\n.*?^# ─── end catalog ───\n",
        re.M | re.S,
    ),
    "evals": re.compile(
        r"^    # ─── evals \(shared by sft, sft-eval, rl and rl-eval\) ───\n.*?^    # ─── end evals ───\n",
        re.M | re.S,
    ),
}
_HEREDOC = re.compile(
    r"cat > results\.py <<'GB_RESULTS_PY'\n(.*?)\n\s*GB_RESULTS_PY\n", re.S
)


def _text(path):
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize("block", sorted(_SHARED))
def test_the_shared_block_is_byte_identical(block):
    copies = [_SHARED[block].findall(_text(b)) for b in _BUILDS]
    for build, found in zip(_BUILDS, copies):
        assert (
            len(found) == 1
        ), f"{build.relative_to(REPO_ROOT)} holds {len(found)} {block} blocks"
    for build, found in zip(_BUILDS[1:], copies[1:]):
        assert (
            found[0] == copies[0][0]
        ), f"the {block} block of {build.parent.name} differs from sft's"


@pytest.mark.parametrize("build", _BUILDS, ids=lambda b: b.parent.name)
def test_the_inline_results_py_is_the_file(build):
    found = _HEREDOC.findall(_text(build))
    assert len(found) == 1
    lines = found[0].split("\n")
    indent = 16
    unindented = "\n".join(line[indent:] if line.strip() else "" for line in lines)
    assert unindented + "\n" == _text(_RESULTS_PY)


def test_results_py_survives_both_template_layers():
    """The CLI renders $${ and <% %>, and {# opens a comment there; gbserver then
    renders {{ and {% in every config value, the command included."""
    text = _text(_RESULTS_PY)
    for token in ("$${", "<%", "%>", "{#", "{{", "{%"):
        assert token not in text, token
    assert "GB_RESULTS_PY" not in text
