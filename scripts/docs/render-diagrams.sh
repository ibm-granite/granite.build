#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0

# render-diagrams.sh -- Render the D2 diagram sources under docs/images to images.
#
# Each docs/images/<name>.d2 records how it is rendered in a "# Render:" comment, e.g.
#   # Render: d2 --layout dagre --dagre-nodesep 120 docs/images/x.d2 docs/images/x.svg
# This script passes every option in that comment (the words between "d2" and the .d2 path) to
# d2, so a diagram that needs a particular layout engine or spacing keeps it. A comment with no
# options uses d2's defaults; a file with no such comment is rendered with "--layout elk".
# A "# Render:" comment that does not end in "<file>.d2 <output>" is an error.
#
# Usage:
#   scripts/docs/render-diagrams.sh                     # every .d2 -> docs/images/<name>.svg
#   scripts/docs/render-diagrams.sh --png OUT_DIR       # every .d2 -> OUT_DIR/<name>.png (2x)
#
# Requires d2 (https://d2lang.com) on the PATH. Run from the repository root.

set -euo pipefail

IMAGES_DIR="docs/images"

# Set the D2_OPTS array to the d2 options recorded in a .d2 file's "# Render:" comment
# (the words between "d2" and the two file paths), or to "--layout elk" if there is no comment.
# Words are split without glob expansion; trailing whitespace and CRs are ignored.
#   $1: path to the .d2 file
# Exits 1 if the comment does not end in "<file>.d2 <output>".
options_for() {
    local line n
    local -a words
    D2_OPTS=()
    line=$(grep -m 1 -E '^# Render: d2([[:space:]]|$)' "$1" | tr -d '\r' || true)
    if [ -z "$line" ]; then
        D2_OPTS=(--layout elk)
        return
    fi
    read -ra words <<< "$line"
    n=${#words[@]}
    if [ "$n" -lt 5 ] || [[ ${words[n-2]} != *.d2 ]]; then
        echo "$1: malformed '# Render:' comment: $line" >&2
        exit 1
    fi
    if [ "$n" -gt 5 ]; then
        D2_OPTS=("${words[@]:3:n-5}")
    fi
}

# Render one diagram.
#   $1: path to the .d2 file
#   $2: output file (.svg or .png)
#   $3..: extra d2 options
render() {
    local src=$1 out=$2 log
    shift 2
    options_for "$src"
    # d2 reports success on stderr; keep its output only when the render fails.
    # ${D2_OPTS[@]+...} keeps an empty array from tripping set -u in bash 3.2 (macOS).
    if ! log=$(d2 ${D2_OPTS[@]+"${D2_OPTS[@]}"} "$@" "$src" "$out" 2>&1); then
        echo "$log" >&2
        echo "failed to render $src" >&2
        exit 1
    fi
    chmod 644 "$out"
    echo "rendered $out (${D2_OPTS[*]:-d2 defaults})"
}

main() {
    command -v d2 >/dev/null || { echo "d2 not found on PATH (brew install d2)" >&2; exit 1; }
    [ -d "$IMAGES_DIR" ] || { echo "run from the repository root" >&2; exit 1; }

    local png_dir=""
    if [ "${1:-}" = "--png" ]; then
        png_dir=${2:?--png needs an output directory}
        mkdir -p "$png_dir"
    fi

    local src name
    local -a sources
    shopt -s nullglob
    sources=("$IMAGES_DIR"/*.d2)
    shopt -u nullglob
    [ "${#sources[@]}" -gt 0 ] || { echo "no .d2 files in $IMAGES_DIR" >&2; exit 1; }
    for src in "${sources[@]}"; do
        name=$(basename "$src" .d2)
        if [ -n "$png_dir" ]; then
            render "$src" "$png_dir/$name.png" --scale 2
        else
            render "$src" "$IMAGES_DIR/$name.svg"
        fi
    done
}

main "$@"
