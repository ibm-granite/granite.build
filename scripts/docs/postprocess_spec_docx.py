#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Post-process a Pandoc-generated .docx in place: smaller code blocks, centered diagrams.

Pandoc writes each code-block line as a paragraph with style "SourceCode" whose runs carry
syntax-highlighting character styles. Inline code in ordinary paragraphs shares those base
styles, so instead of editing styles this sets a direct font size on every run inside a
SourceCode paragraph only. Paragraphs holding an image are centered, matching the Markdown's
<p align="center"> wrappers. The file is left readable (0644).

Usage: python3 -I scripts/docs/postprocess_spec_docx.py <file.docx> [half_points]

Normally run by scripts/docs/build-spec-docx.sh.

:param file.docx: the .docx to modify in place
:param half_points: code font size in half-points (default 16 = 8 pt)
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


def shrink_paragraph(paragraph: str, size: str) -> str:
    """Add a font size to every run's properties in one code paragraph.

    :param paragraph: XML of a single SourceCode <w:p> element
    :param size: font size in half-points
    :returns: the paragraph XML with sizes applied
    """
    sz = f'<w:sz w:val="{size}" /><w:szCs w:val="{size}" />'
    paragraph = re.sub(r"<w:rPr>", "<w:rPr>" + sz, paragraph)
    return re.sub(r"<w:r>(?!<w:rPr>)", "<w:r><w:rPr>" + sz + "</w:rPr>", paragraph)


def center_paragraph(paragraph: str) -> str:
    """Center one paragraph that holds an image.

    :param paragraph: XML of a single <w:p> element that holds an image
    :returns: the paragraph XML with centered justification
    """
    if "<w:jc " in paragraph:
        return paragraph
    if "<w:pPr>" in paragraph:
        return paragraph.replace("<w:pPr>", '<w:pPr><w:jc w:val="center" />', 1)
    return paragraph.replace("<w:p>", '<w:p><w:pPr><w:jc w:val="center" /></w:pPr>', 1)


def rewrite_docx(path: str, size: str) -> int:
    """Rewrite word/document.xml with smaller code and centered images.

    :param path: the .docx file
    :param size: code font size in half-points
    :returns: number of code paragraphs changed
    :raises KeyError: if word/document.xml is missing
    """
    with zipfile.ZipFile(path) as src:
        xml = src.read("word/document.xml").decode("utf-8")
        new_xml, count = PARA_RE.subn(lambda m: shrink_paragraph(m.group(0), size), xml)
        new_xml = IMAGE_PARA_RE.sub(lambda m: center_paragraph(m.group(0)), new_xml)
        fd, tmp = tempfile.mkstemp(suffix=".docx")
        os.close(fd)
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as dst:
            for item in src.infolist():
                data = src.read(item.filename)
                if item.filename == "word/document.xml":
                    data = new_xml.encode("utf-8")
                dst.writestr(item, data)
    shutil.move(tmp, path)
    # mkstemp (and this environment) create 0600; make it readable
    os.chmod(path, 0o644)
    return count


def main() -> None:
    """Parse arguments and post-process the file."""
    path = sys.argv[1]
    size = sys.argv[2] if len(sys.argv) > 2 else "16"
    print(f"code paragraphs resized: {rewrite_docx(path, size)}")


if __name__ == "__main__":
    main()
