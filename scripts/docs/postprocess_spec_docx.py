#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Post-process a Pandoc-generated .docx in place: smaller code blocks, centered diagrams.

Pandoc writes each code-block line as a paragraph with style "SourceCode" whose runs carry
syntax-highlighting character styles. Inline code in ordinary paragraphs shares those base
styles, so instead of editing styles this sets a direct font size on every run inside a
SourceCode paragraph only. Paragraphs holding an image are centered, matching the Markdown's
<p align="center"> wrappers. The file is left readable (0644).

OOXML requires the children of <w:pPr> and <w:rPr> in a fixed order, so new properties are
inserted at their schema position (replacing any existing one) rather than prepended.

Usage: python3 -I scripts/docs/postprocess_spec_docx.py <file.docx> [half_points]

Normally run by scripts/docs/build-spec-docx.sh.

:param file.docx: the .docx to modify in place
:param half_points: code font size in half-points, a positive integer (default 16 = 8 pt)
:raises KeyError: if the file has no word/document.xml
"""

import os
import re
import shutil
import sys
import tempfile
import zipfile

PARA_RE = re.compile(
    r"<w:p>(?:(?!</w:p>).)*?w:pStyle w:val=\"SourceCode\".*?</w:p>", re.S
)
IMAGE_PARA_RE = re.compile(r"<w:p>(?:(?!</w:p>).)*?<w:drawing>.*?</w:p>", re.S)
# A run, with its optional properties block (group 1 is the properties' content).
RUN_RE = re.compile(r"<w:r>(?:<w:rPr>(.*?)</w:rPr>)?", re.S)
# A paragraph's own properties block, which must be its first child.
PPR_RE = re.compile(r"^<w:p>\s*<w:pPr>(.*?)</w:pPr>", re.S)
# One child element of a properties block: self-closing, or with content.
CHILD_RE = re.compile(r"\s*(<w:(\w+)\b(?:[^>]*?/>|[^>]*>.*?</w:\2>))", re.S)

# Child order of <w:pPr> (CT_PPr) and <w:rPr> (CT_RPr) from the OOXML schema.
PPR_ORDER = (
    "pStyle keepNext keepLines pageBreakBefore framePr widowControl numPr "
    "suppressLineNumbers pBdr shd tabs suppressAutoHyphens kinsoku wordWrap overflowPunct "
    "topLinePunct autoSpaceDE autoSpaceDN bidi adjustRightInd snapToGrid spacing ind "
    "contextualSpacing mirrorIndents suppressOverlap jc textDirection textAlignment "
    "textboxTightWrap outlineLvl divId cnfStyle rPr sectPr pPrChange"
).split()
RPR_ORDER = (
    "rStyle rFonts b bCs i iCs caps smallCaps strike dstrike outline shadow emboss imprint "
    "noProof snapToGrid vanish webHidden color spacing w kern position sz szCs highlight u "
    "effect bdr shd fitText vertAlign rtl cs em lang eastAsianLayout specVanish oMath"
).split()


def set_properties(inner: str, elements: dict[str, str], order: list[str]) -> str:
    """Set child elements of a <w:pPr> or <w:rPr> block, keeping the schema order.

    Existing children with the same names are replaced; other children are kept as they are.

    :param inner: XML content of the properties block (without its own tags)
    :param elements: element XML to set, keyed by local name (e.g. "sz")
    :param order: schema order of the block's child local names
    :returns: the new content of the properties block
    :raises ValueError: if the content is not a sequence of w: elements
    """
    children, pos = [], 0
    while pos < len(inner.rstrip()):
        match = CHILD_RE.match(inner, pos)
        if not match:
            raise ValueError(f"unexpected properties XML: {inner[pos:pos + 80]!r}")
        if match.group(2) not in elements:
            children.append((match.group(2), match.group(1)))
        pos = match.end()
    for name, xml in sorted(elements.items(), key=lambda item: order.index(item[0])):
        rank = order.index(name)
        # Insert before the first child that the schema places after this one.
        index = next(
            (i for i, (other, _) in enumerate(children) if _rank(other, order) > rank),
            len(children),
        )
        children.insert(index, (name, xml))
    return "".join(xml for _, xml in children)


def _rank(name: str, order: list[str]) -> int:
    """Position of a child element in the schema order; unknown names sort last.

    :param name: local name of the child element
    :param order: schema order of the block's child local names
    :returns: index into order, or len(order) if the name is not listed
    """
    return order.index(name) if name in order else len(order)


def shrink_paragraph(paragraph: str, size: str) -> str:
    """Set the font size on every run in one code paragraph.

    :param paragraph: XML of a single SourceCode <w:p> element
    :param size: font size in half-points
    :returns: the paragraph XML with sizes applied
    """
    sizes = {"sz": f'<w:sz w:val="{size}" />', "szCs": f'<w:szCs w:val="{size}" />'}

    def repl(match: re.Match) -> str:
        inner = set_properties(match.group(1) or "", sizes, RPR_ORDER)
        return f"<w:r><w:rPr>{inner}</w:rPr>"

    return RUN_RE.sub(repl, paragraph)


def center_paragraph(paragraph: str) -> str:
    """Center one paragraph that holds an image, unless it already sets a justification.

    :param paragraph: XML of a single <w:p> element that holds an image
    :returns: the paragraph XML with centered justification
    """
    jc = {"jc": '<w:jc w:val="center" />'}
    match = PPR_RE.match(paragraph)
    if not match:
        return paragraph.replace("<w:p>", f"<w:p><w:pPr>{jc['jc']}</w:pPr>", 1)
    if re.search(r"<w:jc\b", match.group(1)):
        return paragraph
    inner = set_properties(match.group(1), jc, PPR_ORDER)
    return f"<w:p><w:pPr>{inner}</w:pPr>{paragraph[match.end():]}"


def rewrite_docx(path: str, size: str) -> int:
    """Rewrite word/document.xml with smaller code and centered images.

    :param path: the .docx file
    :param size: code font size in half-points
    :returns: number of code paragraphs changed
    :raises KeyError: if word/document.xml is missing
    """
    fd, tmp = tempfile.mkstemp(suffix=".docx")
    os.close(fd)
    try:
        with zipfile.ZipFile(path) as src:
            xml = src.read("word/document.xml").decode("utf-8")
            new_xml, count = PARA_RE.subn(
                lambda m: shrink_paragraph(m.group(0), size), xml
            )
            new_xml = IMAGE_PARA_RE.sub(lambda m: center_paragraph(m.group(0)), new_xml)
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
                for item in src.infolist():
                    data = src.read(item.filename)
                    if item.filename == "word/document.xml":
                        data = new_xml.encode("utf-8")
                    dst.writestr(item, data)
        shutil.move(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    # mkstemp (and this environment) create 0600; make it readable
    os.chmod(path, 0o644)
    return count


def main() -> None:
    """Check the arguments and post-process the file.

    :raises SystemExit: with a usage message if the arguments are invalid
    """
    if len(sys.argv) not in (2, 3):
        sys.exit(f"usage: {sys.argv[0]} <file.docx> [half_points]")
    path = sys.argv[1]
    size = sys.argv[2] if len(sys.argv) > 2 else "16"
    if not size.isdigit() or int(size) == 0:
        sys.exit(f"half_points must be a positive integer, got {size!r}")
    if not os.path.isfile(path):
        sys.exit(f"no such file: {path}")
    print(f"code paragraphs resized: {rewrite_docx(path, size)}")


if __name__ == "__main__":
    main()
