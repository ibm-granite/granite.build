# SPDX-License-Identifier: Apache-2.0
"""Fail (exit 1) when any layer of a saved container image carries an overlay
whiteout entry: a path component starting `.wh.` (an opaque one is
`.wh..wh..opq`). SLURM's unprivileged image import (Pyxis, unsquashfs) cannot
apply whiteouts, so a container built from such an image would not start; the
eval family images may only ADD to their base (steps/eval/Makefile,
scan-image). Prints each offending layer and path.

    image_whiteouts.py <image.tar>

Reads the docker-archive layout `podman save` / `docker save` write (the
Makefile's scan macro saves the image with `$(DOCKER) save -o`): the
archive-root manifest.json lists, for every image in the archive, the member
paths of its layers. The manifest can sit anywhere in the archive (docker
save writes it last), so the whole gate is ONE streaming pass over the outer
tar (tarfile mode "r|*"): every regular-file member is opened as a nested tar
stream as it goes by and its entry names collected in flight, and
manifest.json's bytes are kept when they pass by. Nothing is ever written to
disk and no layer is ever buffered in memory -- only the whiteout paths are
kept -- so the gate's I/O is one read of the saved tar however many layers it
has (a GPU family image is well over 9 GB; the shell version this replaces
ran `tar -xOf` per layer, N+1 scans). python3 is already a dependency of the
gate (the Makefile's recipes run it on the build host: PYTHON3 ?= python3;
scripts/trivy-ignore.py at scan time).

The legacy `docker save` layout (moby `tarexport`) writes a layer that
duplicates one already saved (the same diffID, e.g. repeated empty layers)
not as a second copy but as a LINK: a symlink `<id>/layer.tar ->
../<other>/layer.tar`, or a hardlink whose linkname is the first copy's
archive path. manifest.json still lists the linked path, so the pass also
records link members with their targets -- a symlink resolves against its
own member's directory, a hardlink's linkname is an archive path, and a
target that escapes the archive root is unreadable -- and every listed
layer is mapped through them afterwards, chains followed up to
MAX_LINK_DEPTH hops (a loop never ends, so it counts as too deep). A
whiteout found in the target counts for the linking layer too, reported
under the listed name with an "(→ target)" suffix.

Exit codes: 0 = no whiteouts, 1 = whiteouts found, 2 = could not read. Fails
closed: any read error -- a truncated archive, an I/O or compression error --
is exit 2, never a silently skipped layer, and every layer manifest.json
lists must have been seen in the archive AND parsed as a tar -- directly or
through its link chain; a listed layer that is absent or unreadable is
exit 2. A member that is not a listed layer and does not parse as a tar is
fine (docker archives carry non-layer members, e.g. the config JSON). The
outer stream is sequential, so each nested layer is fully consumed before
the pass moves on (tarfile's stream mode skips what a nested stream left
unread).
"""

import json
import posixpath
import sys
import tarfile
import zlib

EXIT_NO_WHITEOUTS = 0
EXIT_WHITEOUTS = 1
EXIT_UNREADABLE = 2

# How many link members a listed layer may be mapped through before the
# chain counts as unreadable (a symlink loop never terminates, so it hits
# this too).
MAX_LINK_DEPTH = 8

# The exception faces of "could not read": tarfile's own errors (ReadError for
# a truncated or non-tar stream, CompressionError, StreamError), I/O and EOF,
# and zlib's (a corrupt gzip layer decompresses to a raw zlib.error).
READ_ERRORS = (tarfile.TarError, OSError, EOFError, zlib.error)


def fail(prog, message):
    sys.stderr.write("%s: %s\n" % (prog, message))
    sys.exit(EXIT_UNREADABLE)


def has_whiteout_component(name):
    """Does `name` have a path component starting `.wh.`?"""
    return any(part.startswith(".wh.") for part in name.split("/"))


def link_target(member):
    """The archive path a symlink/hardlink member points at, or None.

    A symlink resolves relative to the directory of its own member name; a
    hardlink's linkname is an archive path. Both are normalised, and a
    target that escapes the archive root (absolute, or above it via `..`)
    is unreadable: None.
    """
    if member.islnk():
        target = posixpath.normpath(member.linkname)
    else:
        target = posixpath.normpath(
            posixpath.join(posixpath.dirname(member.name), member.linkname)
        )
    if target.startswith("/") or target == ".." or target.startswith("../"):
        return None
    return target


def scan_archive(prog, tar):
    """One streaming pass over `tar`.

    Returns (manifest_bytes, layer_state, links): manifest.json's content
    (None when the archive has no such member); per regular-file member,
    either the list of whiteout entries it carries (it parsed as a tar) or
    False (it did not); and per symlink/hardlink member, the archive path it
    points at (None when it escapes the archive root). Any error reading the
    OUTER archive is exit 2; a member that does not parse as a nested tar
    only fails the gate later, if the manifest lists it as a layer.
    """
    manifest = None
    layer_state = {}
    links = {}
    try:
        with tarfile.open(tar, mode="r|*") as archive:
            for member in archive:
                if member.name == "manifest.json":
                    if member.isreg():
                        manifest = archive.extractfile(member).read()
                    continue
                if member.issym() or member.islnk():
                    links[member.name] = link_target(member)
                    continue
                if not member.isreg():
                    continue
                stream = archive.extractfile(member)
                entries = []
                try:
                    with tarfile.open(fileobj=stream, mode="r|*") as layer:
                        for entry in layer:
                            if has_whiteout_component(entry.name):
                                entries.append(entry.name)
                except READ_ERRORS:
                    layer_state[member.name] = False
                else:
                    layer_state[member.name] = entries
    except READ_ERRORS as e:
        fail(prog, "%s: could not read the archive (%s)" % (tar, e))
    return manifest, layer_state, links


def manifest_layers(prog, tar, manifest):
    """The layer member paths manifest.json lists, validated on the way out."""
    where = "%s: manifest.json" % tar
    if manifest is None:
        fail(
            prog,
            "%s: no readable manifest.json (not a docker-archive saved image?)" % tar,
        )
    try:
        doc = json.loads(manifest)
    except ValueError as e:
        fail(prog, "%s: not valid JSON (%s)" % (where, e))
    if not isinstance(doc, list) or not doc:
        fail(prog, "%s: not a non-empty JSON list" % where)
    layers = []
    for image in doc:
        if not isinstance(image, dict):
            fail(prog, "%s: an entry is not a JSON object" % where)
        members = image.get("Layers")
        if not isinstance(members, list) or not members:
            fail(prog, "%s: an entry has no Layers array" % where)
        for member in members:
            if not isinstance(member, str) or not member:
                fail(prog, "%s: a Layers entry is not a non-empty string" % where)
        layers.extend(members)
    return layers


def resolve_layer(prog, tar, layer, layer_state, links):
    """Map a manifest-listed layer to its recorded state, following links.

    Returns (entries, target): the whiteout list of the regular member the
    layer resolves to (False when that member did not parse as a tar), and
    that member's name when `layer` is itself a link (None when it is a
    regular member, so callers can name it as-is). Exit 2 when the layer is
    absent, when a link chain is longer than MAX_LINK_DEPTH hops (a loop
    never ends, so it counts as too deep) or escapes the archive root, or
    when the final target is absent.
    """
    if layer not in links:
        if layer not in layer_state:
            fail(
                prog,
                "%s: layer %s is listed in manifest.json but absent from the "
                "archive; refusing to pass it" % (tar, layer),
            )
        return layer_state[layer], None
    current = layer
    for _ in range(MAX_LINK_DEPTH):
        target = links[current]
        if target is None:
            fail(
                prog,
                "%s: layer %s is a link escaping the archive root; refusing "
                "to pass it" % (tar, layer),
            )
        if target in layer_state:
            return layer_state[target], target
        if target not in links:
            fail(
                prog,
                "%s: layer %s links to %s, which is absent from the archive; "
                "refusing to pass it" % (tar, layer, target),
            )
        current = target
    fail(
        prog,
        "%s: layer %s is a link chain longer than %d hops (or a loop); "
        "refusing to pass it" % (tar, layer, MAX_LINK_DEPTH),
    )


def main(argv):
    prog = argv[0]
    if len(argv) != 2:
        sys.stderr.write("usage: %s <image.tar>\n" % prog)
        return EXIT_UNREADABLE
    tar = argv[1]

    manifest, layer_state, links = scan_archive(prog, tar)
    layers = manifest_layers(prog, tar, manifest)

    offending = []
    for layer in layers:
        entries, target = resolve_layer(prog, tar, layer, layer_state, links)
        where = layer if target is None else "%s (→ %s)" % (layer, target)
        if entries is False:
            fail(
                prog,
                "%s: %s: not readable as a tar layer; refusing to pass it"
                % (tar, where),
            )
        if entries:
            offending.append((where, entries))

    if offending:
        for layer, entries in offending:
            print(layer + ":")
            for name in entries:
                print("  " + name)
        sys.stderr.write(
            "%s: %d layer(s) of %s carry overlay whiteout entries (listed above)\n"
            % (prog, len(offending), tar)
        )
        return EXIT_WHITEOUTS
    print("%s: no whiteout entries in any layer of %s" % (prog, tar))
    return EXIT_NO_WHITEOUTS


if __name__ == "__main__":
    sys.exit(main(sys.argv))
