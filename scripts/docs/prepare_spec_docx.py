#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Prepare a Word-ready copy of the build.yaml specification Markdown.

Rewrites diagram SVG references to PNG renders sized for Word, and turns relative Markdown links
into absolute GitHub URLs, because neither resolves inside a .docx file. Fenced code blocks and
inline code spans are left exactly as written.

Usage: python3 -I scripts/docs/prepare_spec_docx.py <source.md> <out.md> <png_dir>

Normally run by scripts/docs/build-spec-docx.sh.

:param source.md: path to docs/builds/build-yaml-specification.md
:param out.md: path for the rewritten Markdown copy
:param png_dir: directory holding <name>.png renders of the diagrams
:raises FileNotFoundError: if a referenced PNG render is missing
:raises ValueError: if a diagram reference is left that the rewrite did not recognise
"""

import os
import posixpath
import re
import sys
from typing import Callable
from urllib.parse import urlparse

REPO_BLOB_URL = "https://github.com/ibm-granite/granite.build/blob/main/"
SPEC_DIR = (
    "docs/builds"  # repository directory of the specification; links are relative to it
)

# Printed width of each diagram in the .docx (needs pandoc -f gfm+attributes).
IMAGE_WIDTHS = {
    "space-entities": "6.0in",  # dagre layout, about 1.35:1
    "build-target-flow": "6.0in",
    "build-yaml-containment": "4.8in",
}
DEFAULT_WIDTH = "4in"

# An <img> tag, either alone in a <p …>…</p> wrapper (e.g. <p align="center"> for centering),
# which is consumed too, or bare. Inside an HTML block Pandoc would not parse the Markdown image
# and would drop it from the .docx.
IMG_TAG_RE = re.compile(r"<p\b[^>]*>\s*(<img\b[^>]*>)\s*</p>|(<img\b[^>]*>)", re.S)
ATTR_RE = re.compile(r"""(\w+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")
DIAGRAM_SRC_RE = re.compile(r"\.\./images/([\w-]+)\.svg")
MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(\.\./images/([\w-]+)\.svg\)", re.S)
LINK_RE = re.compile(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")
INLINE_CODE_RE = re.compile(r"(`+)[^\n]*?(?<!`)\1(?!`)")


def docx_image(name: str, alt: str, png_dir: str) -> str:
    """Build a Pandoc image referencing a diagram's PNG render at its Word width.

    :param name: diagram base name, e.g. "space-entities"
    :param alt: alt text for the image
    :param png_dir: directory with the PNG renders
    :returns: Markdown image with a width attribute
    :raises FileNotFoundError: if the PNG render does not exist
    """
    png = os.path.join(png_dir, name + ".png")
    if not os.path.exists(png):
        raise FileNotFoundError(png)
    alt = " ".join(alt.split())
    return f"![{alt}]({png}){{width={IMAGE_WIDTHS.get(name, DEFAULT_WIDTH)}}}"


def img_tag_image(match: re.Match, png_dir: str) -> str:
    """Replace one <img> tag with a diagram's PNG image, if its src is a diagram SVG.

    :param match: IMG_TAG_RE match (with or without its <p> wrapper)
    :param png_dir: directory with the PNG renders
    :returns: the Markdown image, or the matched text unchanged if it is not a diagram
    :raises FileNotFoundError: if the PNG render does not exist
    """
    attrs = {
        m.group(1).lower(): next(g for g in m.groups()[1:] if g is not None)
        for m in ATTR_RE.finditer(match.group(1) or match.group(2))
    }
    diagram = DIAGRAM_SRC_RE.fullmatch(attrs.get("src", ""))
    if not diagram:
        return match.group(0)
    return docx_image(diagram.group(1), attrs.get("alt", ""), png_dir)


def rewrite_images(text: str, png_dir: str) -> str:
    """Replace diagram references with PNG images sized for Word.

    Handles both <img src="../images/<name>.svg" …> tags (attributes in any order and quoting,
    with or without a <p> wrapper) and plain ![alt](../images/<name>.svg).

    :param text: Markdown prose (no code)
    :param png_dir: directory with the PNG renders
    :returns: Markdown with every diagram as a sized PNG image
    :raises FileNotFoundError: if a PNG render does not exist
    :raises ValueError: if a diagram SVG reference is still left afterwards
    """
    text = IMG_TAG_RE.sub(lambda m: img_tag_image(m, png_dir), text)
    text = MD_IMAGE_RE.sub(lambda m: docx_image(m.group(2), m.group(1), png_dir), text)
    leftover = DIAGRAM_SRC_RE.search(text)
    if leftover:
        raise ValueError(
            f"diagram reference not converted for Word: {leftover.group(0)}"
        )
    return text


def absolute_link(target: str) -> str:
    """Turn one relative link target into an absolute GitHub URL.

    URLs with a scheme (https:, mailto:, …), in-page anchors and targets outside the repository
    are returned unchanged. Root-relative targets ("/README.md") resolve from the repository root.

    :param target: the link target as written in the Markdown
    :returns: the absolute URL, or the target unchanged
    """
    if target.startswith("#") or urlparse(target).scheme:
        return target
    if target.startswith("/"):
        path = posixpath.normpath(target.lstrip("/"))
    else:
        path = posixpath.normpath(posixpath.join(SPEC_DIR, target))
    if path == ".." or path.startswith("../"):
        return target
    return REPO_BLOB_URL + path


def rewrite_links(text: str) -> str:
    """Turn relative Markdown links into absolute GitHub URLs (see absolute_link).

    :param text: Markdown prose (no code)
    :returns: Markdown with relative links made absolute
    """
    return LINK_RE.sub(lambda m: f"[{m.group(1)}]({absolute_link(m.group(2))})", text)


def split_fences(text: str) -> list[tuple[bool, str]]:
    """Split Markdown into fenced code blocks and the text between them.

    :param text: Markdown source
    :returns: (is_code, chunk) pairs that join back to text
    """
    chunks: list[tuple[bool, str]] = []
    current: list[str] = []
    fence = ""
    for line in text.splitlines(keepends=True):
        match = FENCE_RE.match(line)
        if not fence:
            if match:  # opening fence: the line starts a code chunk
                chunks.append((False, "".join(current)))
                current, fence = [], match.group(1)
            current.append(line)
            continue
        current.append(line)
        # A closing fence uses the same character, at least as many, and nothing else.
        if (
            match
            and match.group(1).startswith(fence)
            and not line.strip(fence[0] + " \t\r\n")
        ):
            chunks.append((True, "".join(current)))
            current, fence = [], ""
    chunks.append((bool(fence), "".join(current)))
    return chunks


def map_prose(text: str, func: Callable[[str], str]) -> str:
    """Apply a rewrite to the prose of Markdown, leaving fenced blocks and inline code intact.

    :param text: Markdown source
    :param func: rewrite applied to each run of prose
    :returns: the rewritten Markdown
    """
    out = []
    for is_code, chunk in split_fences(text):
        if is_code:
            out.append(chunk)
            continue
        pos = 0
        for match in INLINE_CODE_RE.finditer(chunk):
            out.append(func(chunk[pos : match.start()]))
            out.append(match.group(0))
            pos = match.end()
        out.append(func(chunk[pos:]))
    return "".join(out)


def main() -> None:
    """Read the source, apply both rewrites to its prose, and write the copy.

    :raises SystemExit: with a usage message if the arguments are wrong
    """
    if len(sys.argv) != 4:
        sys.exit(f"usage: {sys.argv[0]} <source.md> <out.md> <png_dir>")
    source, out, png_dir = sys.argv[1:4]
    with open(source, encoding="utf-8") as handle:
        text = handle.read()
    text = map_prose(text, lambda prose: rewrite_links(rewrite_images(prose, png_dir)))
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(text)


if __name__ == "__main__":
    main()
