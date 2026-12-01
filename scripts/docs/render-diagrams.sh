#!/usr/bin/env bash

# SPDX-License-Identifier: Apache-2.0

# render-diagrams.sh -- Render the D2 diagram sources under docs/images to images.
#
# Each docs/images/<name>.d2 records how it is rendered in a "# Render:" comment, e.g.
#   # Render: d2 --layout dagre --dagre-nodesep 120 docs/images/x.d2 docs/images/x.svg
# This script passes every option in that comment (the words between "d2" and the .d2 path) to
# d2, so a diagram that needs a particular layout engine or spacing keeps it. A file with no
# such comment is rendered with "--layout elk".
#
# Usage:
#   scripts/docs/render-diagrams.sh                     # every .d2 -> docs/images/<name>.svg
#   scripts/docs/render-diagrams.sh --png OUT_DIR       # every .d2 -> OUT_DIR/<name>.png (2x)
#
# Requires d2 (https://d2lang.com) on the PATH. Run from the repository root.

set -euo pipefail

IMAGES_DIR="docs/images"

# Print the d2 options recorded in a .d2 file's "# Render:" comment, or "--layout elk".
# Only option words (starting with "-") and their values are printed; the file paths are not.
#   $1: path to the .d2 file
options_for() {
    local opts
    opts=$(sed -n 's/^# Render: d2 \(.*\) [^ ]*\.d2 [^ ]*$/\1/p' "$1" | head -n 1)
    echo "${opts:---layout elk}"
}

# Render one diagram.
#   $1: path to the .d2 file
#   $2: output file (.svg or .png)
#   $3..: extra d2 options
render() {
    local src=$1 out=$2 log opts
    shift 2
    opts=$(options_for "$src")
    # d2 reports success on stderr; keep its output only when the render fails.
    # $opts is split on spaces on purpose: it holds several options.
    # shellcheck disable=SC2086
    if ! log=$(d2 $opts "$@" "$src" "$out" 2>&1); then
        echo "$log" >&2
        echo "failed to render $src" >&2
        exit 1
    fi
    chmod 644 "$out"
    echo "rendered $out ($opts)"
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
    for src in "$IMAGES_DIR"/*.d2; do
        name=$(basename "$src" .d2)
        if [ -n "$png_dir" ]; then
            render "$src" "$png_dir/$name.png" --scale 2
        else
            render "$src" "$IMAGES_DIR/$name.svg"
        fi
    done
}

main "$@"
