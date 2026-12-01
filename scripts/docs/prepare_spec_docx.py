#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Prepare a Word-ready copy of the build.yaml specification Markdown.

Rewrites diagram SVG references to PNG renders sized for Word, and turns relative Markdown links
into absolute GitHub URLs, because neither resolves inside a .docx file.

Usage: python3 -I scripts/docs/prepare_spec_docx.py <source.md> <out.md> <png_dir>

Normally run by scripts/docs/build-spec-docx.sh.

:param source.md: path to docs/builds/build-yaml-specification.md
:param out.md: path for the rewritten Markdown copy
:param png_dir: directory holding <name>.png renders of the diagrams
:raises FileNotFoundError: if a referenced PNG render is missing
"""

import os
import re
import sys

REPO_URL = "https://github.com/ibm-granite/granite.build/blob/main/docs/builds/"

# Printed width of each diagram in the .docx (needs pandoc -f gfm+attributes).
IMAGE_WIDTHS = {
    "space-entities": "6.0in",  # dagre layout, about 1.35:1
    "build-target-flow": "6.0in",
    "build-yaml-containment": "4.8in",
}
DEFAULT_WIDTH = "4in"

# An optional <p …>…</p> wrapper (e.g. <p align="center"> for centering) is consumed too:
# inside an HTML block Pandoc would not parse the Markdown image and would drop it from the .docx.
IMG_TAG_RE = re.compile(
    r'(?:<p\b[^>]*>\s*)?<img\s+src="\.\./images/([\w-]+)\.svg"[^>]*?alt="([^"]*)"[^>]*>'
    r"(?:\s*</p>)?",
    re.S,
)
MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(\.\./images/([\w-]+)\.svg\)", re.S)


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


def rewrite_images(text: str, png_dir: str) -> str:
    """Replace diagram references with PNG images sized for Word.

    Handles both the <img src="../images/<name>.svg" width=… alt=…> tags the Markdown uses
    (with or without a <p> wrapper) and plain ![alt](../images/<name>.svg).

    :param text: Markdown source
    :param png_dir: directory with the PNG renders
    :returns: Markdown with every diagram as a sized PNG image
    :raises FileNotFoundError: if a PNG render does not exist
    """
    text = IMG_TAG_RE.sub(lambda m: docx_image(m.group(1), m.group(2), png_dir), text)
    return MD_IMAGE_RE.sub(lambda m: docx_image(m.group(2), m.group(1), png_dir), text)


def rewrite_links(text: str) -> str:
    """Turn relative Markdown links into absolute GitHub URLs.

    Links that are already absolute (http/https), in-page anchors (#...) and image paths are
    left alone.

    :param text: Markdown source
    :returns: Markdown with relative links made absolute
    """

    def repl(match: re.Match) -> str:
        label, target = match.group(1), match.group(2)
        if target.startswith(("http://", "https://", "#", "/")):
            return match.group(0)
        return f"[{label}]({REPO_URL}{os.path.normpath(target)})"

    return re.sub(r"(?<!!)\[([^\]]+)\]\(([^)\s]+)\)", repl, text)


def main() -> None:
    """Read the source, apply both rewrites, and write the copy."""
    source, out, png_dir = sys.argv[1:4]
    with open(source, encoding="utf-8") as handle:
        text = handle.read()
    text = rewrite_links(rewrite_images(text, png_dir))
    with open(out, "w", encoding="utf-8") as handle:
        handle.write(text)


if __name__ == "__main__":
    main()
