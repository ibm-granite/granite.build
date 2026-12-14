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

A nested layer is read through MemberReader/LayerReader (below), which is
what makes the gate fail closed on corrupt input. tarfile ends a stream-mode
iteration just as quietly at a header with a bad checksum, or at an early end
of the stream, as at the real end-of-archive marker -- so parsing alone
cannot tell a clean layer from a corrupt one -- and an archive cut short
inside a member can surface in that member's reads either as an error or as
a quiet early end of its bytes. The readers close both holes: every byte of
the layer (its
decompressed bytes when it is a gzip/bzip2/xz member, which are opened here
rather than left to a "r|*" tarfile.open so the check sees what the layer tar
actually parses) passes through a counting reader, and a layer only counts as
fully read when it parsed, when nothing non-zero follows its last entry's
data, when at least one end-of-archive block was served after that entry,
and when its member's declared size was served in full. Read errors are
also told apart by where they came from: an error reading the outer archive's
bytes (including one raised while a layer member was being read) is reported
against the archive, and only an error in the layer's own tar or compression
counts as "layer not readable as a tar".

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
is exit 2, never a silently skipped layer, and any exception the pass does not
recognise is caught at the top level and also exit 2, so no outcome can leave
the 0/1/2 contract (a bare traceback would exit 1, which means "whiteouts
found"). Every layer manifest.json
lists must have been seen in the archive AND fully read as a tar -- parsed,
with nothing non-zero after its last entry and an end-of-archive block
after it -- directly or through its link
chain; a listed layer that is absent, unreadable or corrupt is exit 2. A
member that is not a listed layer and does not parse as a tar is fine (docker
archives carry non-layer members, e.g. the config JSON). The outer stream is
sequential, so each nested layer is fully consumed before the pass moves on
(tarfile's stream mode skips what a nested stream left unread).
"""

import bz2
import gzip
import json
import lzma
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

# What the stdlib's streaming decompressors raise on a corrupt or cut-off
# gzip/bzip2/xz stream. tarfile's own stream mode turns these into
# tarfile.ReadError; LayerReader below does the same, so a compressed layer
# that does not decompress counts as "not readable as a tar layer".
DECOMPRESS_ERRORS = (OSError, EOFError, zlib.error, lzma.LZMAError)

# The drain (LayerReader.drain) reads a member's leftover bytes in chunks of
# this many bytes.
DRAIN_CHUNK = 1 << 20


class OuterArchiveError(Exception):
    """An error reading the OUTER archive's bytes while a layer member was
    being read.

    Deliberately none of READ_ERRORS' faces, so the nested layer reader's
    except clause cannot catch and misreport it: it is raised through
    MemberReader and handled only by scan_archive, which names the archive.
    """


class MemberReader:
    """One member's bytes, as the outer archive serves them.

    Wraps what archive.extractfile(member) returns so that every read error
    from the outer archive -- I/O, a compression error of the saved tar
    itself, a stream cut short -- surfaces as OuterArchiveError instead of
    one of READ_ERRORS' faces, which the nested layer reader catches for
    itself: without this, an archive truncated inside a layer member would
    be misreported as that layer's own parse failure. The member's declared
    size is enforced too: a read that comes up empty before that many bytes
    were served means the archive ends inside this member (an archive cut
    short may show up that way, as a quiet early end of the member's bytes,
    rather than as an error), which is an archive read error as well.
    """

    def __init__(self, member, fileobj):
        self._member = member
        self._fileobj = fileobj
        self.served = 0

    def read(self, size=-1):
        if size is None:
            size = -1
        try:
            data = self._fileobj.read(size)
        except READ_ERRORS as e:
            raise OuterArchiveError("%s" % (e,)) from e
        if not data and size != 0 and self.served < self._member.size:
            raise OuterArchiveError(
                "the archive ends inside %s's %d bytes (%d served)"
                % (self._member.name, self._member.size, self.served)
            )
        self.served += len(data)
        return data


class PrefixReader:
    """Serves the magic bytes probed from a member, then reads on."""

    def __init__(self, prefix, fileobj):
        self._prefix = prefix
        self._fileobj = fileobj

    def read(self, size=-1):
        if size is None:
            size = -1
        if self._prefix:
            if size < 0:
                size = len(self._prefix)
            data, self._prefix = self._prefix[:size], self._prefix[size:]
            return data
        return self._fileobj.read(size)


class LayerReader:
    """The counting reader a nested layer tar is opened over.

    Sits above the member's decompression when it is compressed (the magic
    bytes are probed exactly the way tarfile's own stream mode probes them,
    and the matching stdlib decompressor is opened here rather than left to
    a "r|*" tarfile.open, so this reader sees the bytes the layer tar
    actually parses and a corrupt header cannot hide inside a compressed
    member). Decompression errors are re-raised as tarfile.ReadError, the
    same face tarfile's stream mode gives them.

    Tracks `served`, the bytes handed out, and `last_nonzero`, the offset of
    the last non-zero byte seen -- read-ahead included, because whatever the
    nested reader leaves unread is drained through here once it finishes, so
    the member's (decompressed) bytes pass through in full either way.
    """

    def __init__(self, fileobj):
        self._fileobj = fileobj
        self.served = 0
        self.last_nonzero = -1

    def read(self, size=-1):
        if size is None:
            size = -1
        try:
            data = self._fileobj.read(size)
        except DECOMPRESS_ERRORS as e:
            raise tarfile.ReadError("invalid compressed data (%s)" % e) from e
        self.served += len(data)
        tail = data.rstrip(b"\x00")
        if tail:
            self.last_nonzero = self.served - len(data) + len(tail) - 1
        return data

    def drain(self):
        """Read the member's leftover bytes through to its end."""
        while self.read(DRAIN_CHUNK):
            pass


def stream_compression(prefix):
    """The decompressor to wrap `prefix`'s member in, or None for a tar.

    Probes the same magic prefixes tarfile's own stream mode probes when
    opened "r|*" (its _StreamProxy.getcomptype, over the first block of
    the stream): gzip by its magic plus its compression method (8,
    deflate), bzip2 by "BZh" + level digit with the pi block magic
    "1AY&SY" at bytes 4-9, xz by either container magic tarfile accepts
    (the xz container's, or lzma-alone's), and everything else is a
    plain tar. Matching the full magics is what keeps an uncompressed
    layer whose first entry name merely starts like one (e.g. "BZ...")
    out of the decompressors: docker save writes plain layer tars and
    podman save gzipped ones, and bzip2/xz are kept for parity with the
    "r|*" this gate used to hand the whole job to.
    """
    if prefix.startswith(b"\x1f\x8b\x08"):
        return lambda fileobj: gzip.GzipFile(fileobj=fileobj, mode="rb")
    if prefix[:3] == b"BZh" and prefix[4:10] == b"1AY&SY":
        return lambda fileobj: bz2.BZ2File(fileobj, "rb")
    if prefix.startswith((b"\x5d\x00\x00\x80", b"\xfd7zXZ")):
        return lambda fileobj: lzma.LZMAFile(fileobj, "rb")
    return None


def open_layer(archive, member):
    """A LayerReader over `member`'s bytes, decompressed when compressed."""
    raw = MemberReader(member, archive.extractfile(member))
    # Probe the first block the way tarfile's own stream mode does (its
    # _StreamProxy reads one block, then serves it back), keeping the
    # peek non-consuming: PrefixReader hands the probed bytes out first.
    magic = raw.read(tarfile.BLOCKSIZE)
    fileobj = PrefixReader(magic, raw)
    decompress = stream_compression(magic)
    if decompress is not None:
        fileobj = decompress(fileobj)
    return LayerReader(fileobj)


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
    either the list of whiteout entries it carries (it parsed as a tar AND
    ended cleanly -- nothing non-zero after its last entry, and at least
    one end-of-archive block after it) or False (it did
    not); and per symlink/hardlink member, the archive path it points at
    (None when it escapes the archive root). Any error reading the OUTER
    archive -- raised while reading a layer member's bytes just as directly
    -- is exit 2; a member that does not parse as a nested tar only fails
    the gate later, if the manifest lists it as a layer.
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
                reader = open_layer(archive, member)
                entries = []
                try:
                    with tarfile.open(fileobj=reader, mode="r|") as layer:
                        for entry in layer:
                            if has_whiteout_component(entry.name):
                                entries.append(entry.name)
                        end = layer.offset
                    reader.drain()
                except READ_ERRORS:
                    layer_state[member.name] = False
                else:
                    # tarfile ends a stream-mode iteration just as quietly
                    # at a header with a bad checksum, or at an early end of
                    # the stream, as at the real end-of-archive marker, so
                    # parsing alone cannot tell a clean layer from a corrupt
                    # one: the layer only counts as fully read when nothing
                    # non-zero follows its last entry's data AND the member
                    # served at least one end-of-archive block past that
                    # entry. That second check is what catches a layer cut
                    # at an entry's block boundary with no zero blocks
                    # after it: the iteration stops just as quietly at the
                    # end of the bytes, so `end` alone cannot tell the two
                    # apart. An outer archive error is different: it
                    # surfaces as OuterArchiveError, none of READ_ERRORS'
                    # faces, and so reaches scan_archive's own handler,
                    # which reports it against the archive.
                    layer_state[member.name] = (
                        entries
                        if reader.last_nonzero < end
                        and reader.served >= end + tarfile.BLOCKSIZE
                        else False
                    )
    except READ_ERRORS + (OuterArchiveError,) as e:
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
    try:
        sys.exit(main(sys.argv))
    except Exception as e:  # pylint: disable=broad-except
        # An error outside READ_ERRORS/OuterArchiveError (a malformed header
        # raising ValueError/struct.error, a MemoryError, ...) must not fall
        # out of the script: CPython would exit 1, which this gate's contract
        # reserves for "whiteouts found" -- the scan still fails closed, but
        # the operator would be told the image has overlay whiteout entries
        # when it does not. Every outcome keeps the 0/1/2 contract instead.
        sys.stderr.write("%s: unexpected error (%r)\n" % (sys.argv[0], e))
        sys.exit(EXIT_UNREADABLE)
