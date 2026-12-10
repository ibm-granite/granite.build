#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0

# build-spec-docx.sh -- Build a Word version of docs/builds/build-yaml-specification.md.
#
# Steps:
#   1. render the D2 diagrams to PNG (render-diagrams.sh --png), since Word shows PNGs everywhere;
#   2. rewrite a copy of the Markdown for Word (prepare_spec_docx.py): diagrams become sized PNG
#      images and relative links become GitHub URLs;
#   3. convert it with Pandoc;
#   4. post-process the .docx (postprocess_spec_docx.py): 8 pt code blocks, centered diagrams.
#
# Usage:
#   scripts/docs/build-spec-docx.sh [OUTPUT.docx]
#     OUTPUT.docx defaults to build-yaml-specification.docx at the top of the repository.
#     That file is listed in .gitignore: it is a generated artifact, not part of the repository.
#
# Requires d2 and pandoc on the PATH, and python3. Run from the repository root.

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
SOURCE="docs/builds/build-yaml-specification.md"
OUTPUT=${1:-build-yaml-specification.docx}
WORK=""  # scratch directory; global so the EXIT trap can still see it after main returns

cleanup() {
    if [ -n "$WORK" ]; then
        rm -rf "$WORK"
    fi
}

main() {
    local tool
    for tool in d2 pandoc python3; do
        command -v "$tool" >/dev/null || { echo "$tool not found on PATH" >&2; exit 1; }
    done
    [ -f "$SOURCE" ] || { echo "run from the repository root ($SOURCE not found)" >&2; exit 1; }
    [ -d "$(dirname "$OUTPUT")" ] || { echo "output directory $(dirname "$OUTPUT") does not exist" >&2; exit 1; }

    WORK=$(mktemp -d)
    trap cleanup EXIT

    local out_abs
    out_abs="$(cd "$(dirname "$OUTPUT")" && pwd)/$(basename "$OUTPUT")"
    echo "building $out_abs from $SOURCE"

    bash "$SCRIPT_DIR/render-diagrams.sh" --png "$WORK"
    python3 -I "$SCRIPT_DIR/prepare_spec_docx.py" "$SOURCE" "$WORK/spec.md" "$WORK"
    pandoc -f gfm+attributes -t docx --dpi=192 -o "$OUTPUT" "$WORK/spec.md"
    python3 -I "$SCRIPT_DIR/postprocess_spec_docx.py" "$OUTPUT" 16
    echo "wrote $out_abs"
}

main "$@"
