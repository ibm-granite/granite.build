#!/bin/sh
# SPDX-License-Identifier: Apache-2.0

# usage: image-whiteouts.sh <image.tar>
#
# Fail (exit 1) when any layer of a saved container image carries an overlay
# whiteout entry: a path component starting `.wh.` (an opaque one is
# `.wh..wh..opq`). SLURM's unprivileged image import (Pyxis, unsquashfs)
# cannot apply whiteouts, so a container built from such an image would not
# start; the eval family images may only ADD to their base
# (steps/eval/Makefile, scan-image). Prints each offending layer and path.
#
# Handles both layouts `docker save` writes: the docker-archive (manifest.json
# + <layer>/layer.tar) and the OCI image layout (index.json + blobs/). Every
# regular file in the archive that is itself a tar is treated as a layer
# candidate; the small JSON and metadata files are not tars, so tar refuses
# them and they drop out. tar auto-detects compression, so gzipped OCI blobs
# work too.

set -u

[ $# -eq 1 ] || { echo "usage: $0 <image.tar>" >&2; exit 2; }
tar=$1
[ -f "$tar" ] || { echo "$0: $tar: no such file" >&2; exit 2; }

# Extract beside the input tar (under the caller's SCAN_CACHE), not into
# $TMPDIR or /tmp: the saved images are multi-GB and /tmp is often a small tmpfs.
d=$(mktemp -d "$(dirname "$tar")/whiteouts.XXXXXX") || exit 2
trap 'rm -rf "$d"' EXIT INT TERM
tar -xf "$tar" -C "$d" || { echo "$0: $tar: could not unpack (not a tar archive, or out of space)" >&2; exit 2; }

status=0
layers=0
# Word splitting over find's output is the point (POSIX sh has no -print0
# consumers here); no path in a saved image archive carries a space.
for layer in $(find "$d" -type f | LC_ALL=C sort); do
    case "$layer" in
        */manifest.json | */index.json | */oci-layout | */repositories) continue ;;
    esac
    # grep -c is avoided on purpose: the matches themselves are the report,
    # and a layer can carry more than one whiteout.
    # A file tar cannot list is metadata (JSON configs and manifests, VERSION) or a
    # layer this host cannot read: the second must fail the gate, never pass it.
    if ! listing=$(tar -tf "$layer" 2>/dev/null); then
        case "${layer##*/}" in VERSION | json) continue ;; esac
        case "$(head -c 1 "$layer")" in "{" | "[") continue ;; esac
        echo "$0: ${layer#"$d"/}: not readable as a tar layer; refusing to pass it" >&2
        exit 2
    fi
    matches=$(printf '%s\n' "$listing" | grep -E '(^|/)\.wh\.' || true)
    [ -n "$matches" ] || continue
    layers=$((layers + 1))
    status=1
    echo "${layer#"$d"/}:"
    echo "$matches" | sed 's/^/  /'
done

if [ "$status" -ne 0 ]; then
    echo "$0: $layers layer(s) of $tar carry overlay whiteout entries (listed above)" >&2
    exit 1
fi
echo "$0: no whiteout entries in any layer of $tar"
