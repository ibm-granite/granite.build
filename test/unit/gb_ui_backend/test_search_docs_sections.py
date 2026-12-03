#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""search_docs serves a doc over _MAX_DOC_CHARS one section at a time (#807).

Before this, a long doc was cut at the cap, so the build_yaml_reference topic
(docs/builds/build-yaml-specification.md, ~86K) never reached the field-level
specification it exists for.
"""

from __future__ import annotations

import pytest

from gb_ui_backend.services.chat_agents import dashboard_tools
from gb_ui_backend.services.chat_agents.dashboard_tools import (
    _MAX_DOC_CHARS,
    DashboardToolError,
    _doc_headings,
    _docs_root,
    _resolve_doc,
    search_docs,
)

_FILLER = "Lorem ipsum dolor sit amet, consectetur adipiscing elit.\n"


def _filler(chars: int) -> str:
    return _FILLER * (chars // len(_FILLER) + 1)


@pytest.fixture(name="docs")
def fixture_docs(tmp_path, monkeypatch):
    """Point search_docs at a temp docs/ dir; returns a writer for topic files."""
    topics: dict[str, str] = {}
    monkeypatch.setattr(dashboard_tools, "_docs_root", lambda: tmp_path)
    monkeypatch.setattr(dashboard_tools, "DOC_TOPICS", topics)

    def write(topic: str, text: str) -> None:
        (tmp_path / f"{topic}.md").write_text(text, encoding="utf-8")
        topics[topic] = f"{topic}.md"

    return write


def _long_spec() -> str:
    return (
        "# The `build.yaml` Specification\n\nIntro.\n\n"
        "## I. Background\n\n" + _filler(6_000) + "\n"
        "## II. The specification\n\nOverview of II.\n\n"
        "### II.1 Targets\n\n" + _filler(5_000) + "\n"
        "### II.4 Steps\n\nSTEPS-BODY\n\n"
        "```yaml\n# Not a heading\nsteps: []\n```\n\n"
        "#### II.4.1 Step config\n\nCONFIG-BODY\n\n"
        "### II.5 Overrides\n\nOVERRIDES-BODY\n\n"
        "## III. SkyPilot environment specifics\n\n" + _filler(12_000) + "\n"
    )


def test_short_doc_is_returned_unchanged(docs):
    text = "# Short\n\nA small page.\n\n## Part\n\nBody.\n"
    docs("short", text)
    assert search_docs("short") == text


def test_long_doc_returns_note_and_outline_within_cap(docs):
    text = _long_spec()
    assert len(text) > _MAX_DOC_CHARS
    docs("spec", text)

    result = search_docs("spec")

    assert len(result) <= _MAX_DOC_CHARS
    assert "call search_docs again" in result
    assert "`section`" in result
    # Outline covers levels 1–3, not the level-4 heading or the fenced comment.
    for title in (
        "- The `build.yaml` Specification",
        "  - I. Background",
        "    - II.4 Steps",
        "  - III. SkyPilot environment specifics",
    ):
        assert title in result
    assert "II.4.1 Step config" not in result.split("---")[0]
    # Followed by the doc's opening.
    assert "# The `build.yaml` Specification\n\nIntro." in result


@pytest.mark.parametrize(
    "section",
    ["II.4 Steps", "ii.4 STEPS", "II.4", "steps"],
    ids=["exact", "exact-case", "prefix", "fragment"],
)
def test_section_selects_the_right_part(docs, section):
    docs("spec", _long_spec())
    result = search_docs("spec", section=section)
    assert result.startswith("### II.4 Steps\n")
    assert "STEPS-BODY" in result


def test_section_match_ignores_backticks(docs):
    docs("spec", _long_spec())
    result = search_docs("spec", section="build.yaml specification")
    assert result.startswith("# The `build.yaml` Specification")


def test_exact_match_beats_an_earlier_prefix_match(docs):
    docs("doc", "# Doc\n\n## Steps overview\n\nA\n\n## Steps\n\nB\n")
    assert search_docs("doc", section="steps") == "## Steps\n\nB\n"


def test_part_ends_at_next_heading_of_same_or_higher_level(docs):
    docs("spec", _long_spec())

    steps = search_docs("spec", section="II.4")
    assert "CONFIG-BODY" in steps  # deeper subsection is included
    assert "OVERRIDES-BODY" not in steps  # next ### ends it

    overrides = search_docs("spec", section="II.5")
    assert "OVERRIDES-BODY" in overrides
    assert "SkyPilot" not in overrides  # the next ## ends it, too


def test_fenced_hash_lines_are_not_headings():
    text = (
        "# Title\n\n"
        "```yaml\n# a yaml comment\n## another\n```\n\n"
        "~~~~\n# tilde fence\n```\n# still inside: ``` doesn't close ~~~~\n~~~~\n\n"
        "## Real\n"
    )
    assert [h.title for h in _doc_headings(text)] == ["Title", "Real"]


def test_fenced_hash_line_does_not_split_a_section(docs):
    docs("spec", _long_spec())
    with pytest.raises(DashboardToolError):
        search_docs("spec", section="Not a heading")
    assert "steps: []" in search_docs("spec", section="II.4")


def test_unknown_section_raises_with_outline(docs):
    docs("spec", _long_spec())
    with pytest.raises(DashboardToolError) as exc_info:
        search_docs("spec", section="no such heading")
    message = str(exc_info.value)
    assert "no such heading" in message
    assert "II.4 Steps" in message
    assert "III. SkyPilot environment specifics" in message


def test_section_over_cap_is_truncated_and_names_its_subsections(docs):
    docs("spec", _long_spec())
    result = search_docs("spec", section="The `build.yaml` Specification")
    assert len(result) <= _MAX_DOC_CHARS
    assert result.startswith("# The `build.yaml` Specification")
    assert "...[truncated]" in result
    assert "I. Background; II. The specification; III. SkyPilot" in result


def test_blank_section_reads_the_whole_page(docs):
    text = "# Short\n\nBody.\n"
    docs("short", text)
    assert search_docs("short", section="  ") == text


def test_every_real_topic_fits_the_cap_and_its_sections_resolve():
    """Against the shipped docs/: every topic, and every section its outline
    offers, comes back within the cap."""
    if _docs_root() is None:
        pytest.skip("docs/ not available")
    for topic in dashboard_tools.DOC_TOPICS:
        assert len(search_docs(topic)) <= _MAX_DOC_CHARS, topic
        path = _resolve_doc(topic)
        text = path.read_text(encoding="utf-8", errors="replace")
        if len(text) <= _MAX_DOC_CHARS:
            continue
        for heading in _doc_headings(text):
            if heading.level <= 3:
                part = search_docs(topic, section=heading.title)
                assert len(part) <= _MAX_DOC_CHARS, (topic, heading.title)
