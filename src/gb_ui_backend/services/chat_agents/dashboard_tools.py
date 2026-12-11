# SPDX-License-Identifier: Apache-2.0

"""Framework-agnostic dashboard data tools — parallel to ui_actions.py.

None of these touch gbmcp or its allowlist; they wrap gb_ui_backend's own
existing services directly (GbserverSource, cloud_logs, gbd_meta/AI analysis,
local docs, gbserver's REST artifacts API). All ten are read-only — there is
no mutation path through any function in this module.

Each function raises DashboardToolError (never a bare exception) when it
can't run — the wrapper in tool_registry.py's build_dashboard_tools() turns
that into a tool error result the model can react to, rather than letting an
unrelated exception surface.
"""

from __future__ import annotations

import asyncio
import difflib
import re
from collections import Counter
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from itertools import takewhile
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import UUID

import httpx
import regex
from sqlalchemy import select

from gb_ui_backend.config import get_config
from gb_ui_backend.services.cloud_logs import get_cloud_logs_client
from gb_ui_backend.services.db_schema import GbdMeta, _get_session_factory
from gb_ui_backend.services.gbserver_source import get_gbserver_source


class DashboardToolError(RuntimeError):
    """Raised when a tool can't run (not configured, not found, bad input)."""


# ── search_docs ──────────────────────────────────────────────────────────────
# Mirrors the curated reading-path index in docs/README.md and the gb-docs
# skill (.claude/skills/gb-docs/SKILL.md) — same topic keys, not a second index.

DOC_TOPICS: dict[str, str] = {
    "getting_started": "getting-started.md",
    "builds_overview": "builds/README.md",
    "build_yaml_reference": "builds/build-yaml-specification.md",
    "gb_cli_reference": "cli/gb-cli-reference.md",
    "templates": "templates/README.md",
    "steps": "steps/README.md",
    "monitoring_and_artifact_events": "steps/monitoring-and-artifact-events.md",
    "hf_push": "builds/hf-push.md",
    "bring_your_own_step": "steps/bring-your-own-step.md",
    "custom_code_steps": "steps/custom-code-steps.md",
    "bring_your_own_image": "steps/bring-your-own-image.md",
    "faq": "help/faq.md",
    "glossary": "glossary.md",
    "demos": "demos/README.md",
    "build_retry": "builds/build-retry.md",
    "target_reuse": "builds/target-reuse.md",
    "step_retry": "builds/step-retry-configuration.md",
    "retry_overview": "builds/retry.md",
    "lineage": "builds/lineage.md",
    "event_notifications": "builds/event-notifications.md",
    "gbserver_cli_reference": "cli/gbserver-cli-reference.md",
    "configuration": "configuration/README.md",
    "spaces": "spaces/README.md",
    "environments": "environments/README.md",
    "step_resolution": "environments/step-resolution.md",
    "asset_stores": "asset-stores/README.md",
    "secrets": "secrets/README.md",
    "rest_api": "rest-api/README.md",
    "troubleshooting": "help/troubleshooting.md",
    "architecture": "architecture/README.md",
    "architecture_diagram": "architecture/arch-diagram.md",
    "environment_classes": "architecture/environment-classes.md",
    "testing": "testing/README.md",
}

# Per-call cap on what search_docs returns, so one long page can't flood the
# agent's context. A doc over it is served a section, and a chunk, at a time.
_MAX_DOC_CHARS = 20_000

# ATX headings: up to three spaces of indent (four is an indented code block),
# one to six `#`, then the title, minus any closing `#` run.
_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
# Setext headings: a paragraph line underlined with `=` (level 1) or `-` (level 2).
_SETEXT_RE = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
# Lines that start something other than a paragraph, so can't be a setext title.
_NOT_PARAGRAPH_RE = re.compile(r"^(?: {4}|\t| {0,3}(?:[>|<]|[-*+][ \t]|\d+[.)][ \t]))")
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
_COMMENT_OPEN_RE = re.compile(r"^ {0,3}<!--")
_OUTLINE_MAX_LEVEL = 3
# Separates the parts of a section path, e.g. "II.4 Steps > Example". Needs
# whitespace on both sides so titles like "A -> B" or "`<type>`" aren't split.
_PATH_SEP_RE = re.compile(r"\s+>\s+")
# Starts the note on a result that stops short of the end of its section or page.
_TRUNCATED_MARKER = "\n\n...[truncated] "
# A path part naming one of several same-titled siblings, e.g. "Example [2]".
_RANK_RE = re.compile(r"^(.*?)\s*\[(\d+)\]$")


@dataclass(frozen=True)
class _Heading:
    """One markdown heading of a doc.

    Attributes:
        level: 1–6, the number of `#` (setext: 1 for `===`, 2 for `---`).
        title: The heading text, without its markup.
        start: Offset in the doc text of the heading's first line.
        parent: Index of the enclosing heading, or None at the top.
        rank: 1-based position among the siblings (same parent) with the same
            title, so a repeated title can be named as "Example [2]".
        repeated: Whether another sibling has the same title.
    """

    level: int
    title: str
    start: int
    parent: Optional[int] = None
    rank: int = 1
    repeated: bool = False


def _docs_root() -> Optional[Path]:
    """Resolve docs/ the same way constants.py's find_configurations_root()
    resolves configurations/ — repo-root relative. Editable-install only, same
    as that function; fine, since this only ever runs from a checkout."""
    candidates = (Path.cwd() / "docs", Path(__file__).resolve().parents[4] / "docs")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _resolve_doc(topic: str) -> Path:
    """Find the doc file for a search_docs topic.

    Args:
        topic: A key of DOC_TOPICS, or else a fragment of a doc's filename.

    Returns:
        Path of the markdown file.

    Raises:
        DashboardToolError: docs/ isn't available, or no doc matches `topic`.
    """
    root = _docs_root()
    if root is None:
        raise DashboardToolError(
            "Local docs/ directory not found — only available when running from a granite.build checkout."
        )

    rel_path = DOC_TOPICS.get(topic)
    target = root / rel_path if rel_path else None
    if target is None:
        # Fuzzy fallback: substring match against every doc's filename.
        needle = topic.lower().replace(" ", "-").replace("_", "-")
        matches = [p for p in sorted(root.rglob("*.md")) if needle in p.stem.lower()]
        target = matches[0] if matches else None

    if target is None or not target.is_file():
        raise DashboardToolError(
            f"No doc found for topic {topic!r}. Known topics: {', '.join(sorted(DOC_TOPICS))}"
        )
    return target


def _closes_fence(line: str, opening: str) -> bool:
    """Whether `line` closes a code block opened with the fence run `opening`:
    a run of the same character, at least as long, with nothing after it."""
    m = _FENCE_RE.match(line)
    return bool(
        m
        and m.group(1)[0] == opening[0]
        and len(m.group(1)) >= len(opening)
        and not line[m.end() :].strip()
    )


def _doc_headings(text: str) -> list[_Heading]:
    """Find the markdown headings of a doc, ATX (`## Title`) and setext (a title
    underlined with `===` or `---`).

    Skips fenced code blocks, a leading `---` front-matter block and `<!-- -->`
    comments, so a `# comment` in a YAML example isn't read as a heading.

    Args:
        text: The doc's markdown.

    Returns:
        Its headings, in document order.
    """
    headings: list[_Heading] = []
    closes: Optional[Callable[[str], bool]] = None  # set while inside a skipped block
    paragraph: Optional[tuple[str, int]] = None  # (text, start) of an open paragraph
    offset = 0
    for number, raw in enumerate(text.splitlines(keepends=True)):
        line = raw.rstrip("\r\n")
        start, offset = offset, offset + len(raw)
        if closes is not None:
            if closes(line):
                closes = None
            continue
        fence = _FENCE_RE.match(line)
        if number == 0 and line == "---":
            closes = lambda s: s in ("---", "...")
        elif fence:
            closes = lambda s, run=fence.group(1): _closes_fence(s, run)
        elif _COMMENT_OPEN_RE.match(line) and "-->" not in line.split("<!--", 1)[1]:
            closes = lambda s: "-->" in s
        elif (atx := _HEADING_RE.match(line)) is not None:
            if atx.group(2):
                headings.append(
                    _Heading(len(atx.group(1)), atx.group(2).strip(), start)
                )
        elif (underline := _SETEXT_RE.match(line)) is not None:
            # Without a paragraph above, a `---` is a horizontal rule.
            if paragraph is not None:
                level = 1 if underline.group(1)[0] == "=" else 2
                headings.append(_Heading(level, paragraph[0], paragraph[1]))
        elif line.strip() and not _NOT_PARAGRAPH_RE.match(line):
            paragraph = (
                (f"{paragraph[0]} {line.strip()}", paragraph[1])
                if paragraph
                else (line.strip(), start)
            )
            continue
        paragraph = None
    return _link_headings(headings)


def _link_headings(headings: list[_Heading]) -> list[_Heading]:
    """Fill in each heading's parent, and its rank among same-titled siblings."""
    stack: list[int] = []  # indexes of the headings enclosing the current one
    parents: list[Optional[int]] = []
    for i, h in enumerate(headings):
        while stack and headings[stack[-1]].level >= h.level:
            stack.pop()
        parents.append(stack[-1] if stack else None)
        stack.append(i)
    keys = [(parents[i], _normalize_heading(h.title)) for i, h in enumerate(headings)]
    totals = Counter(keys)
    seen: Counter[tuple[Optional[int], str]] = Counter()
    linked = []
    for h, parent, key in zip(headings, parents, keys):
        seen[key] += 1
        linked.append(
            replace(h, parent=parent, rank=seen[key], repeated=totals[key] > 1)
        )
    return linked


def _doc_outline(headings: list[_Heading], limit: int = _MAX_DOC_CHARS) -> str:
    """Render headings of level 1–3 as an indented bullet list.

    Args:
        headings: The doc's headings, from _doc_headings.
        limit: Most characters to use. A longer outline is cut at a line and
            ends by saying how many headings it leaves out.

    Returns:
        The outline, or "" if there are no headings of level 1–3.
    """
    lines = [
        "  " * (h.level - 1) + "- " + h.title
        for h in headings
        if h.level <= _OUTLINE_MAX_LEVEL
    ]
    outline = "\n".join(lines)
    if len(outline) <= limit:
        return outline
    kept: list[str] = []
    used = 120  # room for the line saying what's left out
    for line in lines:
        if used + len(line) + 1 > limit:
            break
        kept.append(line)
        used += len(line) + 1
    left = len(lines) - len(kept)
    kept.append(
        f"(…{left:,} more sections not listed — read a section above to see its "
        f"subsections, or read on by offset)"
    )
    return _clip("\n".join(kept), limit)


def _normalize_heading(title: str) -> str:
    """Lowercase `title` and drop backticks, leading `#` and extra whitespace."""
    return " ".join(title.replace("`", "").lstrip("#").lower().split())


def _contains(title: str, wanted: str) -> bool:
    """Whether normalized `title` contains `wanted` at word and number
    boundaries, so "ii.1" matches "ii.1 targets" but not "ii.10" or "ii.1.2"."""
    return re.search(rf"(?<![\w.]){re.escape(wanted)}(?!\w|\.\d)", title) is not None


def _ancestors(headings: list[_Heading], index: int) -> list[int]:
    """Indexes of the headings that enclose headings[index], outermost first."""
    found: list[int] = []
    parent = headings[index].parent
    while parent is not None:
        found.append(parent)
        parent = headings[parent].parent
    return found[::-1]


def _heading_path(headings: list[_Heading], index: int) -> str:
    """The " > "-joined titles from the outermost enclosing heading down to
    headings[index] — a `section` value that names it even if its title repeats.
    A title its siblings share gets its rank, as "Example [2]"."""
    return " > ".join(
        headings[i].title + (f" [{headings[i].rank}]" if headings[i].repeated else "")
        for i in [*_ancestors(headings, index), index]
    )


def _find_headings(headings: list[_Heading], section: str) -> list[int]:
    """Find the headings a search_docs `section` names.

    `section` is a title, a number like "II.4", or a distinctive part of a
    title; optionally preceded by enclosing headings, as "II.4 > Example", and
    followed by a rank among same-titled siblings, as "Example [2]". The whole
    of `section` is tried as an exact title first, so a title that itself
    contains " > " still matches. Then exact title matches are tried, then
    matches at word boundaries. Case and backticks are ignored.

    Args:
        headings: The doc's headings, from _doc_headings.
        section: What the agent asked for.

    Returns:
        Indexes of the matching headings: none, one, or (if `section` is
        ambiguous) several, in document order.
    """
    titles = [_normalize_heading(h.title) for h in headings]
    literal = _normalize_heading(section)
    hits = [i for i, t in enumerate(titles) if t == literal]
    if hits:
        return hits

    parts: list[tuple[str, Optional[int]]] = []
    for raw in _PATH_SEP_RE.split(section):
        m = _RANK_RE.match(raw.strip())
        title, rank = (m.group(1), int(m.group(2))) if m else (raw, None)
        parts.append((_normalize_heading(title), rank))
    *outer, (wanted, wanted_rank) = parts
    if not wanted or not all(title for title, _ in outer):
        return []

    def named(index: int, title: str, rank: Optional[int], test) -> bool:
        return test(titles[index], title) and rank in (None, headings[index].rank)

    def enclosed(index: int) -> bool:
        # Each outer part matches an enclosing heading, in order.
        chain = iter(_ancestors(headings, index))
        return all(
            any(named(j, title, rank, _contains) for j in chain)
            for title, rank in outer
        )

    for test in (str.__eq__, _contains):
        hits = [
            i
            for i in range(len(headings))
            if named(i, wanted, wanted_rank, test) and enclosed(i)
        ]
        if hits:
            return hits
    return []


def _section_end(text: str, headings: list[_Heading], index: int) -> int:
    """Offset where headings[index]'s section ends: the next heading at the same
    or a higher level (fewer or as many `#`), or the end of the doc."""
    level = headings[index].level
    return next((h.start for h in headings[index + 1 :] if h.level <= level), len(text))


def _clip(text: str, limit: int) -> str:
    """`text`, cut to at most `limit` characters with a marker if it's longer."""
    marker = " …[cut]"
    return text if len(text) <= limit else text[: max(limit - len(marker), 0)] + marker


def _fit_doc(
    part: str,
    offset: int,
    read_on: str,
    *,
    extra: str = "",
    head: str = "",
    limit: int = _MAX_DOC_CHARS,
) -> str:
    """Return `part` from `offset` on, with `head` before it, in at most `limit`
    characters.

    What doesn't fit is cut at a line break where one is reasonably close, and
    a note after it gives the offset to read on from. `head` may use up to half
    of `limit` and the note a quarter, so every call returns a real chunk.

    Args:
        part: The section, or whole page, being read.
        offset: Where in `part` this chunk starts.
        read_on: How to ask for the next chunk, with `{offset}` to fill in.
        extra: More for the note, after the read-on instruction (trimmed first).
        head: Text to put before the chunk, such as the page outline.
        limit: Cap on the length of the result.

    Returns:
        The chunk, ending in a note starting with _TRUNCATED_MARKER if `part`
        goes on past it.
    """
    head = _clip(head, limit // 2)
    rest = part[offset:]
    if len(head) + len(rest) <= limit:
        return head + rest
    note_limit = limit // 4
    budget = limit - len(head) - note_limit
    cut = rest.rfind("\n", 0, budget) + 1  # keep the line break with this chunk
    if cut < budget // 2:
        cut = budget
    end = offset + cut
    note = (
        f"{_TRUNCATED_MARKER}Shown up to offset {end:,} of {len(part):,} characters. "
        f"To read on, {read_on.format(offset=end)}.{extra}"
    )
    return head + rest[:cut] + _clip(note, note_limit)


def _subsection_note(headings: list[_Heading], index: int) -> str:
    """Name a section's top-level subsections, for its truncation note."""
    level = headings[index].level
    children = list(takewhile(lambda h: h.level > level, headings[index + 1 :]))
    if not children:
        return ""
    child_level = min(h.level for h in children)
    names = "; ".join(h.title for h in children if h.level == child_level)
    return f" Or read one subsection on its own, as `section`: {names}"


def _read_section(
    topic: str, text: str, headings: list[_Heading], section: str, offset: int
) -> str:
    """search_docs for one section: the part of the doc under the heading that
    `section` names.

    Raises:
        DashboardToolError: No heading, or more than one, matches `section`.
    """
    hits = _find_headings(headings, section)
    if not hits:
        outline = _doc_outline(headings, limit=_MAX_DOC_CHARS - 500)
        raise DashboardToolError(
            f"No section matching {section!r} in topic {topic!r}. "
            f"Its sections are:\n{outline or '(this page has no headings)'}"
        )
    if len(hits) > 1:
        paths = "\n".join(f"- {_heading_path(headings, i)}" for i in hits)
        raise DashboardToolError(
            _clip(
                f"{section!r} matches {len(hits)} headings in topic {topic!r}. "
                f"Pass one of these as `section` instead:\n{paths}",
                _MAX_DOC_CHARS,
            )
        )
    index = hits[0]
    start = headings[index].start
    part = text[start : _section_end(text, headings, index)].rstrip() + "\n"
    _check_offset(offset, part)
    return _fit_doc(
        part,
        offset,
        f"call search_docs again with the same topic and section and offset={{offset}}",
        extra=_subsection_note(headings, index) if offset == 0 else "",
    )


def _as_offset(value: Any) -> Optional[int]:
    """Read search_docs' `offset` argument, which comes from the model unchecked:
    a whole number, or a string or float holding one.

    Raises:
        DashboardToolError: It's anything else.
    """
    if value is None or (isinstance(value, int) and not isinstance(value, bool)):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value)
    raise DashboardToolError(
        f"offset must be a whole number of characters, not {value!r}."
    )


def _check_offset(offset: int, part: str) -> None:
    """Raise DashboardToolError unless `offset` is a position inside `part`."""
    if offset < 0 or (offset and offset >= len(part)):
        raise DashboardToolError(
            f"offset {offset} is outside this text, which is {len(part):,} characters."
        )


def search_docs(
    topic: str, section: Optional[str] = None, offset: Optional[int] = None
) -> str:
    """Read a granite.build doc page, a section or chunk at a time if it's long.

    A page under _MAX_DOC_CHARS comes back whole. A longer one comes back as
    its outline followed by its opening; ask for one `section` of it, and use
    `offset` (from a truncation note) to read on past the cap.

    Args:
        topic: A key of DOC_TOPICS (or a fragment of a doc's filename).
        section: A heading to read on its own, up to the next heading at the
            same level; see _find_headings for what it accepts.
        offset: Character position in the section (or page) to start from.
            Given, the page outline is left out.

    Returns:
        The text read, at most _MAX_DOC_CHARS characters.

    Raises:
        DashboardToolError: Unknown topic or section, an ambiguous section,
            or an offset that isn't a whole number inside the text.
    """
    offset = _as_offset(offset)
    section = None if section is None else str(section)
    target = _resolve_doc(topic)
    text = target.read_text(encoding="utf-8", errors="replace")
    headings = _doc_headings(text)

    if section is not None and section.strip():
        return _read_section(topic, text, headings, section, offset or 0)

    _check_offset(offset or 0, text)
    read_on = (
        "call search_docs again with the same topic, no section, and offset={offset}"
    )
    if offset is not None or len(text) <= _MAX_DOC_CHARS or not headings:
        return _fit_doc(text, offset or 0, read_on)
    intro = (
        f"[This page is {len(text):,} characters, over the {_MAX_DOC_CHARS:,}-character "
        f"limit, so it is shown as its list of sections followed by as much of its "
        f"opening as fits. To read one part, call search_docs again with "
        f"topic={topic!r} and `section` set to a heading below — its full title, its "
        f'number (e.g. "II.4") or a distinctive part of it.]\n\nSections:\n'
    )
    separator = "\n\n---\n\n"
    # The outline gets what's left of the head's half of the cap (see _fit_doc).
    outline = _doc_outline(
        headings, limit=_MAX_DOC_CHARS // 2 - len(intro) - len(separator)
    )
    if not outline:  # headings, but none of level 1–3
        return _fit_doc(text, 0, read_on)
    return _fit_doc(
        text,
        0,
        read_on,
        head=intro + outline + separator,
        extra=" Or ask for a section, as above.",
    )


# ── search_builds ─────────────────────────────────────────────────────────────


async def search_builds(
    query: Optional[str] = None,
    status: Optional[str] = None,
    user: Optional[str] = None,
    space_name: Optional[str] = None,
    days_back: int = 30,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    limit: int = 50,
) -> list[dict[str, Any]]:
    source = get_gbserver_source()
    if source is None:
        raise DashboardToolError(
            "gbserver's build database isn't connected (GB_UI_GBSERVER_DB_URL not set)."
        )

    builds = await source.list_builds(
        days_back=days_back,
        date_from=date_from,
        date_to=date_to,
        status=status,
        space_name=space_name,
        username=user,
        limit=min(limit, 200),
    )
    if query:
        q = query.lower()
        builds = [b for b in builds if q in (b.get("name") or "").lower()]
    return builds


# ── search_build_yaml ──────────────────────────────────────────────────────────

_MAX_YAML_SCAN_LIMIT = 200  # mirrors search_builds' own cap
_REGEX_MATCH_TIMEOUT_SECONDS = 2.0


async def search_build_yaml(
    pattern: str, days_back: int = 5, limit: int = 200
) -> dict[str, Any]:
    source = get_gbserver_source()
    if source is None:
        raise DashboardToolError(
            "gbserver's build database isn't connected (GB_UI_GBSERVER_DB_URL not set)."
        )
    try:
        compiled_pattern = regex.compile(pattern, regex.IGNORECASE)
    except regex.error as exc:
        raise DashboardToolError(f"Invalid regex pattern: {exc}") from exc

    # pattern is model-chosen, not developer-written — clamp like
    # search_builds does rather than trusting an arbitrary limit.
    limit = min(max(limit, 1), _MAX_YAML_SCAN_LIMIT)

    # No indexed search exists — build.yaml lives inside a zipped archive
    # column, so this is fetch-and-unzip-per-build, O(N) bounded by limit/days_back.
    builds, warning = await source.list_builds_for_dp_scan(
        days_back=days_back, limit=limit
    )

    matches = []
    timed_out_for = []
    for b in builds:
        yaml_content = b.get("yaml_content")
        if not yaml_content:
            continue
        try:
            # `timeout=` here is a real, hard bound enforced inside the
            # `regex` module's own matching loop (it checks elapsed time
            # during backtracking and raises TimeoutError itself) — unlike
            # stdlib `re`, which never releases the GIL during a match, so
            # asyncio.wait_for's timeout couldn't actually preempt a
            # catastrophically backtracking pattern (it would just block the
            # whole single-threaded server, for every session, until the
            # match finally returned on its own — which could be effectively
            # forever). asyncio.to_thread + the outer wait_for stay as a
            # belt-and-suspenders backstop and to keep this off the event
            # loop for the duration of a match; the worker thread itself
            # can't be killed on timeout, but that's an acceptable one-off
            # cost bounded by `limit`, not a growing leak.
            found = await asyncio.wait_for(
                asyncio.to_thread(
                    compiled_pattern.search,
                    yaml_content,
                    timeout=_REGEX_MATCH_TIMEOUT_SECONDS,
                ),
                timeout=_REGEX_MATCH_TIMEOUT_SECONDS + 1,
            )
        except TimeoutError:
            # Covers both: regex's own internal timeout (the expected case
            # — see the comment above) and asyncio.wait_for's outer one
            # (the backstop) — asyncio.TimeoutError has been an alias for
            # the builtin TimeoutError since Python 3.11, so one except
            # clause catches either.
            timed_out_for.append(b["uuid"])
            continue
        if found:
            matches.append(
                {
                    "uuid": b["uuid"],
                    "name": b["name"],
                    "status": b["status"],
                    "username": b.get("username"),
                }
            )

    result: dict[str, Any] = {"matches": matches, "scanned": len(builds)}
    if warning:
        result["warning"] = warning
    if timed_out_for:
        result["timed_out_for"] = timed_out_for
    return result


# ── search_build_errors ────────────────────────────────────────────────────────

# Shared with compare_builds below — both take a model-supplied days_back
# with no schema-level minimum/maximum, so an arbitrarily large value must
# be clamped here rather than trusted (an unbounded window on
# search_build_errors materializes the whole matching table into Python
# objects in one request; on compare_builds it widens an
# archive-fetch-and-unzip scan over that many days' builds).
_MAX_DAYS_BACK = 365
_MAX_SEARCH_ERRORS_LIMIT = 200  # mirrors search_builds' own cap


async def search_build_errors(
    query: str, days_back: int = 7, limit: int = 200
) -> list[dict[str, Any]]:
    config = get_config()
    if not config.db_enabled:
        raise DashboardToolError(
            "AI analysis database isn't configured (GB_UI_DATABASE_URL not set)."
        )

    days_back = min(max(days_back, 1), _MAX_DAYS_BACK)
    limit = min(max(limit, 1), _MAX_SEARCH_ERRORS_LIMIT)

    since = datetime.now(timezone.utc) - timedelta(days=days_back)
    q = query.lower()
    async with _get_session_factory()() as session:
        stmt = (
            select(GbdMeta)
            .where(GbdMeta.created_at >= since)
            .order_by(GbdMeta.created_at.desc())
            .limit(limit)
        )
        result = await session.execute(stmt)
        rows = result.scalars().all()

    return [
        {
            "build_id": str(m.build_id),
            "summary": m.summary,
            "root_cause": m.root_cause,
            "error_category_1": m.error_category_1,
            "created_at": m.created_at.isoformat(),
        }
        for m in rows
        if q in (m.summary or "").lower() or q in (m.root_cause or "").lower()
    ]


# ── get_ai_analysis ────────────────────────────────────────────────────────────


async def get_ai_analysis(build_id: str) -> list[dict[str, Any]]:
    config = get_config()
    if not config.db_enabled:
        raise DashboardToolError(
            "AI analysis database isn't configured (GB_UI_DATABASE_URL not set)."
        )
    try:
        build_uuid = UUID(build_id)
    except ValueError as exc:
        raise DashboardToolError(f"Invalid build ID: {build_id!r}") from exc

    async with _get_session_factory()() as session:
        stmt = (
            select(GbdMeta)
            .where(GbdMeta.build_id == build_uuid)
            .order_by(GbdMeta.created_at.desc())
            .limit(10)
        )
        result = await session.execute(stmt)
        rows = result.scalars().all()

    return [
        {
            "summary": m.summary,
            "root_cause": m.root_cause,
            "suggested_action": m.suggested_action,
            "confidence": m.confidence,
            "error_category_1": m.error_category_1,
            "error_category_2": m.error_category_2,
            "created_at": m.created_at.isoformat(),
        }
        for m in rows
    ]


# ── search_build_logs ──────────────────────────────────────────────────────────


async def search_build_logs(
    build_id: str, search: Optional[str] = None, tail: int = 500
) -> list[str]:
    config = get_config()
    if not (config.cloud_logs_url and config.cloud_logs_api_key):
        raise DashboardToolError(
            "Cloud logs aren't configured (GB_UI_CLOUD_LOGS_URL/API_KEY not set)."
        )

    # Clamped separately from the slice below: the API's page_size wants at
    # least 1, but the slice must preserve tail=0 meaning "return nothing"
    # — `lines[-0:]` is `lines[0:]` (the whole list, since `-0 == 0`), which
    # is why this used the raw, unclamped `tail` for the slice before.
    page_size = min(max(tail, 1), 2000)
    clamped_tail = min(max(tail, 0), 2000)
    client = get_cloud_logs_client(config.cloud_logs_url, config.cloud_logs_api_key)
    response = await client.query_logs(build_id=build_id, page_size=page_size)
    lines = client.parse_logs(response)
    if search:
        needle = search.lower()
        lines = [line for line in lines if needle in line.lower()]
    return lines[-clamped_tail:] if clamped_tail else []


# ── compare_builds ─────────────────────────────────────────────────────────────


async def compare_builds(build_ids: list[str], days_back: int = 30) -> dict[str, Any]:
    if len(build_ids) < 2:
        raise DashboardToolError("Need at least two build IDs to compare.")
    source = get_gbserver_source()
    if source is None:
        raise DashboardToolError(
            "gbserver's build database isn't connected (GB_UI_GBSERVER_DB_URL not set)."
        )

    days_back = min(max(days_back, 1), _MAX_DAYS_BACK)

    # Concurrent, not sequential — these are independent network/DB round
    # trips, so N of them cost roughly one round trip's latency instead of
    # N. Checked back in list order afterward so the error for multiple
    # missing builds still names the first one, matching the old sequential
    # behavior exactly.
    fetched = await asyncio.gather(*(source.get_build(bid) for bid in build_ids))
    builds: dict[str, dict[str, Any]] = {}
    for bid, b in zip(build_ids, fetched):
        if b is None:
            raise DashboardToolError(f"Build {bid} not found.")
        builds[bid] = b

    # GbserverSource has no single-build YAML fetch — list_builds_for_dp_scan's
    # archive-extraction is the only path that decodes YAML at all, so this
    # widens the scan to days_back and matches by ID. Builds older than that
    # window won't have YAML available here; the structured-field diff below
    # still works regardless.
    scanned, _warning = await source.list_builds_for_dp_scan(
        days_back=days_back, limit=5000
    )
    yaml_by_id = {b["uuid"]: b.get("yaml_content") for b in scanned}

    fields = ["name", "space_name", "username", "status"]
    comparison = {f: {bid: builds[bid].get(f) for bid in build_ids} for f in fields}

    ids_with_yaml = [bid for bid in build_ids if yaml_by_id.get(bid)]
    yaml_diffs: dict[str, str] = {}
    for i in range(len(ids_with_yaml)):
        for j in range(i + 1, len(ids_with_yaml)):
            id_a, id_b = ids_with_yaml[i], ids_with_yaml[j]
            diff = difflib.unified_diff(
                (yaml_by_id[id_a] or "").splitlines(),
                (yaml_by_id[id_b] or "").splitlines(),
                fromfile=id_a,
                tofile=id_b,
                lineterm="",
            )
            yaml_diffs[f"{id_a}_vs_{id_b}"] = "\n".join(diff) or "(identical)"

    result: dict[str, Any] = {"fields": comparison, "yaml_diffs": yaml_diffs}
    missing_yaml = [bid for bid in build_ids if bid not in ids_with_yaml]
    if missing_yaml:
        result["yaml_unavailable_for"] = missing_yaml
    return result


# ── wait_for_build ─────────────────────────────────────────────────────────────

_TERMINAL_STATUSES = {"success", "failed", "cancelled", "invalid", "error"}


async def wait_for_build(
    build_id: str, timeout_minutes: int = 15, poll_interval_seconds: int = 15
) -> dict[str, Any]:
    # Capped well below gb_dashboard's 360 min — this runs inside a chat
    # turn's async context, don't let one call hold a session open for hours.
    timeout_minutes = min(max(timeout_minutes, 1), 30)
    poll_interval_seconds = max(poll_interval_seconds, 10)
    source = get_gbserver_source()
    if source is None:
        raise DashboardToolError(
            "gbserver's build database isn't connected (GB_UI_GBSERVER_DB_URL not set)."
        )

    loop = asyncio.get_event_loop()
    deadline = loop.time() + timeout_minutes * 60
    while True:
        build = await source.get_build(build_id)
        if build is None:
            raise DashboardToolError(f"Build {build_id} not found.")
        if build["status"] in _TERMINAL_STATUSES:
            return {"build_id": build_id, "status": build["status"], "timed_out": False}
        if loop.time() >= deadline:
            return {"build_id": build_id, "status": build["status"], "timed_out": True}
        await asyncio.sleep(poll_interval_seconds)


# ── list_artifacts / describe_artifact ────────────────────────────────────────
# No existing Python wrapper for gbserver REST calls to copy — modeled on
# ai_prompts.py's per-call `async with httpx.AsyncClient(...)` shape, but
# caching the client across calls the way cloud_logs.py's CloudLogsClient
# does, rather than opening a fresh one (and its connection pool) per call.
# No auth header needed, per frontend/api/gbserver.ts's own usage of these
# endpoints.

_artifacts_http_client: Optional[httpx.AsyncClient] = None


def _get_artifacts_http_client() -> httpx.AsyncClient:
    global _artifacts_http_client
    if _artifacts_http_client is None:
        _artifacts_http_client = httpx.AsyncClient(timeout=30.0)
    return _artifacts_http_client


async def list_artifacts(
    build_id: Optional[str] = None,
    space_name: Optional[str] = None,
    tag: Optional[str] = None,
    username: Optional[str] = None,
) -> list[dict[str, Any]]:
    config = get_config()
    params: dict[str, Any] = {}
    if build_id:
        params["build_id"] = build_id
    if space_name:
        params["space_name"] = space_name
    if username:
        params["username"] = username
    if tag:
        params["tag"] = tag

    client = _get_artifacts_http_client()
    resp = await client.get(f"{config.gbserver_url}/api/v1/artifacts/", params=params)
    resp.raise_for_status()
    data = resp.json()
    return data.get("artifacts", [])


async def describe_artifact(artifact_id: str) -> dict[str, Any]:
    config = get_config()
    client = _get_artifacts_http_client()
    resp = await client.get(f"{config.gbserver_url}/api/v1/artifacts/{artifact_id}")
    if resp.status_code == 404:
        raise DashboardToolError(f"Artifact {artifact_id} not found.")
    resp.raise_for_status()
    data = resp.json()
    return data.get("artifact", data)
