#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""search_docs serves a doc over _MAX_DOC_CHARS one section at a time (#807).

Before this, a long doc was cut at the cap, so the build_yaml_reference topic
(docs/builds/build-yaml-specification.md, ~86K) never reached the field-level
specification it exists for.
"""

from __future__ import annotations

import re
from typing import Optional

import pytest

from gb_ui_backend.services.chat_agents import dashboard_tools
from gb_ui_backend.services.chat_agents.dashboard_tools import (
    _MAX_DOC_CHARS,
    _TRUNCATED_MARKER,
    DashboardToolError,
    _doc_headings,
    _docs_root,
    _find_headings,
    _heading_path,
    _resolve_doc,
    _section_end,
)

_FILLER = "Lorem ipsum dolor sit amet, consectetur adipiscing elit.\n"


def _filler(chars: int) -> str:
    return _FILLER * (chars // len(_FILLER) + 1)


def search_docs(topic: str, **kwargs) -> str:
    """dashboard_tools.search_docs, checking the cap on every result."""
    result = dashboard_tools.search_docs(topic, **kwargs)
    assert len(result) <= _MAX_DOC_CHARS, (topic, kwargs, len(result))
    return result


def _read_all(topic: str, section: Optional[str] = None) -> str:
    """Read a section (or the whole page) to its end by following the offset
    each truncation note gives, and return the chunks joined."""
    chunks: list[str] = []
    offset = 0
    for _ in range(100):
        result = search_docs(topic, section=section, offset=offset)
        body, marker, note = result.rpartition(_TRUNCATED_MARKER)
        if not marker:
            return "".join(chunks) + result
        chunks.append(body)
        next_offset = int(re.search(r"offset=(\d+)", note).group(1))
        assert next_offset > offset, "no progress"
        offset = next_offset
    raise AssertionError("did not reach the end")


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
        "#### Example\n\nSTEPS-EXAMPLE\n\n"
        "### II.5 Overrides\n\nOVERRIDES-BODY\n\n"
        "#### Example\n\nOVERRIDES-EXAMPLE\n\n"
        "### II.10 Notes\n\nNOTES-BODY\n\n"
        "## III. SkyPilot environment specifics\n\n" + _filler(12_000) + "\n"
    )


# ── whole page ───────────────────────────────────────────────────────────────


def test_short_doc_is_returned_unchanged(docs):
    text = "# Short\n\nA small page.\n\n## Part\n\nBody.\n"
    docs("short", text)
    assert search_docs("short") == text


def test_long_doc_returns_note_and_outline_within_cap(docs):
    text = _long_spec()
    assert len(text) > _MAX_DOC_CHARS
    docs("spec", text)

    result = search_docs("spec")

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
    # Followed by the doc's opening, and how to read on past it.
    assert "# The `build.yaml` Specification\n\nIntro." in result
    assert "offset=" in result.rpartition(_TRUNCATED_MARKER)[2]


def test_long_page_reads_to_the_end_by_offset(docs):
    text = _long_spec()
    docs("spec", text)
    assert _read_all("spec") == text


def test_page_without_headings_reads_to_the_end_by_offset(docs):
    text = _filler(45_000)
    docs("flat", text)
    assert _TRUNCATED_MARKER in search_docs("flat")
    assert _read_all("flat") == text


def test_huge_outline_stays_within_cap_and_leaves_room_for_text(docs):
    headings = "".join(f"## Heading number {i}\n\nBody {i}.\n\n" for i in range(800))
    docs("many", headings)
    result = search_docs("many")
    assert "Sections:" in result
    # The outline is cut at a line and says so; the page text still follows
    # after the separator.
    outline, separator, rest = result.partition("\n\n---\n\n")
    assert separator
    assert re.search(r"\(…[\d,]+ more sections not listed", outline)
    assert outline.splitlines()[-2].startswith("  - Heading number ")
    assert "…[cut]" not in outline
    assert rest.startswith("## Heading number 0\n")
    assert len(rest.rpartition(_TRUNCATED_MARKER)[0]) > _MAX_DOC_CHARS // 8
    assert _read_all("many") == headings


@pytest.mark.parametrize("offset", [-1, 10**6])
def test_offset_outside_the_text_raises(docs, offset):
    docs("spec", _long_spec())
    with pytest.raises(DashboardToolError, match="outside"):
        search_docs("spec", offset=offset)
    with pytest.raises(DashboardToolError, match="outside"):
        search_docs("spec", section="II.4", offset=offset)


@pytest.mark.parametrize("offset", ["5", " 5 ", 5.0])
def test_offset_given_as_a_string_or_float_is_read_as_a_number(docs, offset):
    docs("spec", _long_spec())
    assert search_docs("spec", offset=offset) == search_docs("spec", offset=5)


@pytest.mark.parametrize("offset", ["abc", "5.5", 5.5, True, [5]])
def test_offset_that_is_not_a_whole_number_raises(docs, offset):
    docs("spec", _long_spec())
    with pytest.raises(DashboardToolError, match="whole number"):
        search_docs("spec", section="II.4", offset=offset)


# ── choosing a section ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "section",
    ["II.4 Steps", "ii.4 STEPS", "II.4", "steps"],
    ids=["exact", "exact-case", "number", "fragment"],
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


def test_exact_match_beats_a_partial_match(docs):
    docs("doc", "# Doc\n\n## Steps overview\n\nA\n\n## Steps\n\nB\n")
    assert search_docs("doc", section="steps") == "## Steps\n\nB\n"


def test_number_matches_only_at_a_boundary(docs):
    docs("spec", _long_spec())
    # "II.1" is II.1 Targets, not II.10 Notes.
    assert search_docs("spec", section="II.1").startswith("### II.1 Targets\n")
    assert search_docs("spec", section="II.10").startswith("### II.10 Notes\n")
    # No II.2 heading: an error, not II.2x or II.2.y.
    docs("gaps", "# Doc\n\n## II.20 Twenty\n\nA\n\n### II.2.1 Sub\n\nB\n")
    with pytest.raises(DashboardToolError, match="No section matching"):
        search_docs("gaps", section="II.2")


def test_repeated_title_is_ambiguous_and_lists_paths(docs):
    docs("spec", _long_spec())
    with pytest.raises(DashboardToolError) as exc_info:
        search_docs("spec", section="Example")
    message = str(exc_info.value)
    assert "matches 2 headings" in message
    assert "II.4 Steps > Example" in message
    assert "II.5 Overrides > Example" in message


@pytest.mark.parametrize(
    ("section", "body"),
    [
        ("II.4 > Example", "STEPS-EXAMPLE"),
        ("II.5 Overrides > example", "OVERRIDES-EXAMPLE"),
        (
            "The build.yaml Specification > II. The specification > II.5 > Example",
            "OVERRIDES-EXAMPLE",
        ),
    ],
)
def test_path_reaches_each_copy_of_a_repeated_title(docs, section, body):
    docs("spec", _long_spec())
    result = search_docs("spec", section=section)
    assert result.startswith("#### Example\n")
    assert body in result


def test_same_title_twice_under_one_parent_is_reached_by_rank(docs):
    doc = "# Top\n## II.4 Steps\n### Example\na\n### Example\nb\n"
    docs("doc", doc)
    with pytest.raises(DashboardToolError) as exc_info:
        search_docs("doc", section="Example")
    message = str(exc_info.value)
    assert "Top > II.4 Steps > Example [1]" in message
    assert "Top > II.4 Steps > Example [2]" in message
    assert search_docs("doc", section="Top > II.4 Steps > Example [2]").endswith("b\n")
    assert search_docs("doc", section="II.4 > Example [1]").endswith("a\n")
    assert search_docs("doc", section="Example [2]").endswith("b\n")
    headings = _doc_headings(doc)
    for i in range(len(headings)):
        assert _find_headings(headings, _heading_path(headings, i)) == [i]


def test_title_with_brackets_or_separator_matches_literally(docs):
    docs(
        "doc",
        "# Doc\n\n## Settings > Advanced\n\nA\n\n## Footnote [1]\n\nB\n",
    )
    assert search_docs("doc", section="Settings > Advanced").endswith("A\n")
    assert search_docs("doc", section="footnote [1]").endswith("B\n")


def test_path_separator_needs_surrounding_spaces(docs):
    docs("doc", "# Doc\n\n## Target -> Output\n\nA\n\n## `config.<type>`\n\nB\n")
    assert search_docs("doc", section="Target -> Output").endswith("A\n")
    assert search_docs("doc", section="config.<type>").endswith("B\n")


def test_unknown_section_raises_with_outline(docs):
    docs("spec", _long_spec())
    with pytest.raises(DashboardToolError) as exc_info:
        search_docs("spec", section="no such heading")
    message = str(exc_info.value)
    assert "no such heading" in message
    assert "II.4 Steps" in message
    assert "III. SkyPilot environment specifics" in message


def test_blank_section_reads_the_whole_page(docs):
    text = "# Short\n\nBody.\n"
    docs("short", text)
    assert search_docs("short", section="  ") == text


# ── reading a section ────────────────────────────────────────────────────────


def test_part_ends_at_next_heading_of_same_or_higher_level(docs):
    docs("spec", _long_spec())

    steps = search_docs("spec", section="II.4")
    assert "CONFIG-BODY" in steps  # deeper subsection is included
    assert "OVERRIDES-BODY" not in steps  # next ### ends it

    notes = search_docs("spec", section="II.10")
    assert "NOTES-BODY" in notes
    assert "SkyPilot" not in notes  # the next ## ends it, too


def test_section_over_cap_names_its_subsections_and_reads_on(docs):
    docs("spec", _long_spec())
    title = "The `build.yaml` Specification"
    result = search_docs("spec", section=title)
    assert result.startswith(f"# {title}")
    note = result.rpartition(_TRUNCATED_MARKER)[2]
    assert "offset=" in note
    assert "I. Background; II. The specification; III. SkyPilot" in note
    assert _read_all("spec", title) == _long_spec().rstrip() + "\n"


def test_leaf_section_over_cap_reads_to_the_end_by_offset(docs):
    # A section with no subsections used to end at the cap with no way on.
    leaf = "### III.2 Config keys\n\n" + _filler(30_000) + "THE-LAST-KEY\n"
    docs("leaf", "# Doc\n\n## III. Config\n\n" + leaf + "## IV. Next\n\nX\n")
    first = search_docs("leaf", section="III.2")
    assert "THE-LAST-KEY" not in first
    assert _read_all("leaf", "III.2") == leaf


def test_many_subsections_keep_the_note_within_cap(docs):
    children = "".join(f"### Child heading {i}\n\n{_filler(60)}\n" for i in range(1500))
    docs("wide", "# Doc\n\n## Parent\n\n" + children)
    result = search_docs("wide", section="Parent")
    # The read-on instruction comes before the (cut) list of names.
    assert re.search(r"To read on, .* offset=\d+", result)
    assert _read_all("wide", "Parent") == "## Parent\n\n" + children.rstrip() + "\n"


# ── finding headings ─────────────────────────────────────────────────────────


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


def test_setext_headings_are_found():
    text = (
        "Title\n=====\n\nIntro.\n\n"
        "A two-line\nsection title\n---\n\nBody.\n\n"
        "---\n\n"  # a horizontal rule, not a heading
        "- a list item\n---\n"
    )
    headings = _doc_headings(text)
    assert [(h.level, h.title) for h in headings] == [
        (1, "Title"),
        (2, "A two-line section title"),
    ]
    assert text[headings[1].start :].startswith("A two-line\n")


def test_front_matter_and_comments_are_skipped():
    text = (
        "---\ntitle: x\n# not a heading\n---\n\n"
        "# Real\n\n"
        "<!--\n# commented out\n-->\n\n"
        "<!-- one line --> \n\n"
        "## Also real\n"
    )
    assert [h.title for h in _doc_headings(text)] == ["Real", "Also real"]


# ── against the shipped docs/ ────────────────────────────────────────────────


def test_every_real_topic_and_heading_reads_in_full():
    """Every topic reads to its end, and every heading in it — at any level,
    repeated titles included — is reachable, starts at its own line, and reads
    in full by offset."""
    if _docs_root() is None:
        pytest.skip("docs/ not available")
    for topic in dashboard_tools.DOC_TOPICS:
        text = _resolve_doc(topic).read_text(encoding="utf-8", errors="replace")
        assert _read_all(topic) == text, topic
        headings = _doc_headings(text)
        for i, heading in enumerate(headings):
            section = heading.title
            if _find_headings(headings, section) != [i]:
                section = _heading_path(headings, i)
            assert _find_headings(headings, section) == [i], (topic, section)
            part = text[heading.start : _section_end(text, headings, i)]
            first_line = text[heading.start :].split("\n", 1)[0]
            assert search_docs(topic, section=section).startswith(first_line)
            assert _read_all(topic, section) == part.rstrip() + "\n", (topic, section)
