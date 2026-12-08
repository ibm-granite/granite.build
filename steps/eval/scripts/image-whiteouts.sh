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
# Reads the docker-archive layout `podman save` / `docker save` write (the
# Makefile's scan macro saves the image with `$(DOCKER) save -o`): the
# archive-root manifest.json lists, for every image in the archive, the member
# paths of its layers. Each listed layer is STREAMED out of the archive --
# `tar -xOf <tar> <member> | tar -tf -` -- and listed in flight, so nothing is
# ever written to disk: the gate needs no space beside the saved tar itself
# (a GPU family image is well over 9 GB). manifest.json is parsed with
# python3, which the Makefile's gate recipes already run on the build host
# (PYTHON3 ?= python3; scripts/trivy-ignore.py at scan time).
#
# Exit codes: 0 = no whiteouts, 1 = whiteouts found, 2 = could not read
# (manifest.json missing or unparseable, a listed layer absent from the
# archive, or a layer that cannot be listed). Fails closed: no layer listed in
# manifest.json is ever skipped silently. No temp files are created, so there
# are no traps: an INT/TERM terminates the script as-is, and the Makefile's
# scan macro reads any exit that is neither 0 nor 1 as "could not read".

set -u

[ $# -eq 1 ] || { echo "usage: $0 <image.tar>" >&2; exit 2; }
tar=$1
[ -f "$tar" ] || { echo "$0: $tar: no such file" >&2; exit 2; }

# manifest.json sits at the archive root in the docker-archive layout.
if ! manifest=$(tar -xOf "$tar" manifest.json); then
    echo "$0: $tar: no readable manifest.json (not a docker-archive saved image?)" >&2
    exit 2
fi

# The layer member paths out of the manifest: a JSON list whose entries carry
# a Layers array of member paths. Any deviation -- unparseable JSON, not a
# list, an entry without a non-empty Layers array of strings -- fails the
# gate rather than scanning nothing.
if ! layers=$(printf '%s\n' "$manifest" | python3 -c '
import json, sys

def bad(msg):
    sys.stderr.write("manifest.json: %s\n" % msg)
    sys.exit(1)

try:
    manifest = json.load(sys.stdin)
except ValueError as e:
    bad("not valid JSON (%s)" % e)
if not isinstance(manifest, list) or not manifest:
    bad("not a non-empty JSON list")
layers = []
for entry in manifest:
    if not isinstance(entry, dict):
        bad("an entry is not a JSON object")
    members = entry.get("Layers")
    if not isinstance(members, list) or not members:
        bad("an entry has no Layers array")
    for member in members:
        if not isinstance(member, str) or not member:
            bad("a Layers entry is not a non-empty string")
    layers.extend(members)
for member in layers:
    print(member)
'); then
    echo "$0: $tar: could not parse manifest.json as a docker-archive manifest" >&2
    exit 2
fi

# Every layer the manifest lists must be present in the archive: tar -xOf
# writes nothing for an absent member, and an empty stream lists as an empty
# archive (exit 0), so streaming alone would silently skip it.
if ! members=$(tar -tf "$tar"); then
    echo "$0: $tar: could not list the archive members" >&2
    exit 2
fi

status=0
offending=0
# Word splitting over the manifest's layer paths is the point (POSIX sh has
# no -print0 consumers here); no member path in a docker-archive carries a
# space.
for layer in $layers; do
    if ! printf '%s\n' "$members" | grep -Fx -- "$layer" >/dev/null; then
        echo "$0: $tar: layer $layer is listed in manifest.json but absent from the archive; refusing to pass it" >&2
        exit 2
    fi
    # A layer tar cannot list is not a tar at all; a saved image's manifest
    # only names real layers, so this must fail the gate, never pass it.
    if ! listing=$(tar -xOf "$tar" "$layer" | tar -tf -); then
        echo "$0: $layer: not readable as a tar layer; refusing to pass it" >&2
        exit 2
    fi
    # grep -c is avoided on purpose: the matches themselves are the report,
    # and a layer can carry more than one whiteout.
    matches=$(printf '%s\n' "$listing" | grep -E '(^|/)\.wh\.' || true)
    [ -n "$matches" ] || continue
    offending=$((offending + 1))
    status=1
    echo "$layer:"
    echo "$matches" | sed 's/^/  /'
done

if [ "$status" -ne 0 ]; then
    echo "$0: $offending layer(s) of $tar carry overlay whiteout entries (listed above)" >&2
    exit 1
fi
echo "$0: no whiteout entries in any layer of $tar"
