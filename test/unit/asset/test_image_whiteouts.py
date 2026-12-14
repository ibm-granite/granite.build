# SPDX-License-Identifier: Apache-2.0

"""The overlay whiteout gate over synthetic docker-archive tars.

steps/eval/scripts/image_whiteouts.py is the gate the eval image scan runs
right after `$(DOCKER) save -o` (the Makefile's scan-image macro): one
streaming pass over the saved archive that fails when any layer manifest.json
lists carries a `.wh.` path component, and fails closed on corrupt input -- a
corrupt layer never passes as clean, and an error reading the archive is
reported against the archive, not the layer. These tests build that
docker-archive layout with tarfile -- including the legacy `docker save`
duplicate layers, written as a symlink `b/layer.tar -> ../a/layer.tar` or a
hardlink instead of a second copy -- and run the module as a subprocess,
asserting its 0/1/2 exit contract: 0 = no whiteouts, 1 = whiteouts found,
2 = could not read -- including for an error the pass does not recognise, which
the __main__ guard maps to 2 rather than letting a traceback exit 1.
"""

import bz2
import gzip
import io
import json
import lzma
import runpy
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

_SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "steps"
    / "eval"
    / "scripts"
    / "image_whiteouts.py"
)


def _run(tar):
    return subprocess.run(
        [sys.executable, str(_SCRIPT), str(tar)],
        capture_output=True,
        text=True,
    )


def _layer_tar(entries=("opt/evals/file.txt",), fill=0):
    """A nested layer tar carrying `entries` (a `.wh.` name is a whiteout).

    `fill` pads the layer with one `fill`-byte file, so a truncation test can
    cut the archive mid-member.
    """
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as layer:
        for name in entries:
            info = tarfile.TarInfo(name)
            info.size = 0
            layer.addfile(info, io.BytesIO(b""))
        if fill:
            info = tarfile.TarInfo("opt/evals/blob.bin")
            info.size = fill
            layer.addfile(info, io.BytesIO(b"\0" * fill))
    return buf.getvalue()


def _add_file(archive, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    archive.addfile(info, io.BytesIO(data))


def _add_link(archive, name, linkname, kind):
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = linkname
    archive.addfile(info)


def _add_manifest(archive, layers):
    doc = json.dumps([{"Config": "config.json", "Layers": layers}])
    _add_file(archive, "manifest.json", doc.encode())


def test_a_layer_with_a_whiteout_entry_is_exit_1(tmp_path):
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(
            archive,
            "a/layer.tar",
            _layer_tar(["opt/evals/.wh.deleted", "opt/evals/.wh..wh..opq"]),
        )
        _add_manifest(archive, ["a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 1
    assert "a/layer.tar:" in result.stdout
    assert "opt/evals/.wh.deleted" in result.stdout
    assert "opt/evals/.wh..wh..opq" in result.stdout


def test_a_gzip_compressed_layer_with_a_whiteout_is_exit_1(tmp_path):
    # The nested r|* open must see through the compression: a whiteout inside
    # a gzip layer counts exactly like one in a plain layer.
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(
            archive,
            "a/layer.tar",
            gzip.compress(_layer_tar(["opt/evals/.wh.deleted"])),
        )
        _add_manifest(archive, ["a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 1
    assert "a/layer.tar:" in result.stdout
    assert "opt/evals/.wh.deleted" in result.stdout


@pytest.mark.parametrize("compress", [bz2.compress, lzma.compress])
def test_a_bzip2_or_xz_compressed_layer_with_a_whiteout_is_exit_1(tmp_path, compress):
    # bzip2 and xz layers must be picked up by their FULL magic prefixes
    # (bzip2's "BZh" + level digit + the block magic at bytes 4-9, xz's
    # container magic), the way tarfile's own stream mode probes them --
    # not by the first two bytes alone.
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(
            archive,
            "a/layer.tar",
            compress(_layer_tar(["opt/evals/.wh.deleted"])),
        )
        _add_manifest(archive, ["a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 1
    assert "a/layer.tar:" in result.stdout
    assert "opt/evals/.wh.deleted" in result.stdout


def test_a_plain_layer_whose_first_entry_name_starts_with_BZ_is_clean(tmp_path):
    # The other side of the full-magic probing: an uncompressed layer's
    # first bytes are its first entry's NAME, so a layer whose first path
    # starts "BZ" is a plain tar, not a bzip2 stream. Probing only the
    # first two bytes would send it to BZ2File and fail a clean image
    # with exit 2.
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar(["BZtools/file.txt"]))
        _add_manifest(archive, ["a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 0
    assert "no whiteout entries" in result.stdout


def test_clean_layers_are_exit_0(tmp_path):
    # One layer listed twice: the manifest may repeat a path (the legacy
    # layout's duplicate diffIDs).
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar())
        _add_file(archive, "b/layer.tar", _layer_tar())
        _add_manifest(archive, ["a/layer.tar", "b/layer.tar", "a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 0
    assert "no whiteout entries" in result.stdout


def test_a_layer_absent_from_the_archive_is_exit_2(tmp_path):
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar())
        _add_manifest(archive, ["a/layer.tar", "missing/layer.tar"])
    result = _run(tar)
    assert result.returncode == 2
    assert "missing/layer.tar" in result.stderr


def test_a_truncated_archive_is_exit_2(tmp_path):
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar(fill=65536))
        _add_manifest(archive, ["a/layer.tar"])
    # Cut mid-member (the layer's blob, well past its header). The error is
    # the OUTER archive's -- raised while the layer's bytes were being read,
    # which is why the reader chain keeps it apart from the layer's own
    # parse errors -- so the message names the archive, not the layer.
    data = tar.read_bytes()
    tar.write_bytes(data[: len(data) // 2])
    result = _run(tar)
    assert result.returncode == 2
    assert "could not read" in result.stderr
    assert str(tar) in result.stderr


def test_an_archive_cut_within_the_first_member_header_is_exit_2(tmp_path):
    # The other truncation point: not even the first member's 512-byte header
    # is whole, so the outer stream itself does not open.
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar())
        _add_manifest(archive, ["a/layer.tar"])
    tar.write_bytes(tar.read_bytes()[:100])
    result = _run(tar)
    assert result.returncode == 2
    assert "could not read" in result.stderr


def test_an_archive_without_a_manifest_is_exit_2(tmp_path):
    # Layers present and clean, but no manifest.json member at all: the gate
    # cannot know what is a layer, so it refuses rather than pass.
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar())
    result = _run(tar)
    assert result.returncode == 2
    assert "no readable manifest.json" in result.stderr


def test_an_unparseable_manifest_is_exit_2(tmp_path):
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar())
        _add_file(archive, "manifest.json", b"not json")
    result = _run(tar)
    assert result.returncode == 2
    assert "not valid JSON" in result.stderr


def test_a_manifest_entry_without_layers_is_exit_2(tmp_path):
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar())
        _add_file(
            archive, "manifest.json", json.dumps([{"Config": "config.json"}]).encode()
        )
    result = _run(tar)
    assert result.returncode == 2
    assert "no Layers array" in result.stderr


def test_a_truncated_layer_is_exit_2(tmp_path):
    # A listed layer that is present but does not parse as a tar (cut in half
    # mid-member of the NESTED tar): the entries-is-False branch in main.
    layer = _layer_tar(fill=65536)
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", layer[: len(layer) // 2])
        _add_manifest(archive, ["a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 2
    assert "not readable as a tar layer" in result.stderr


def test_a_layer_cut_at_an_entry_boundary_is_exit_2(tmp_path):
    # The fail-open case the end-of-archive block check closes: a plain
    # layer that stops exactly on a 512-byte block boundary right after
    # an entry's data, with no end-of-archive zero blocks after it. The
    # stream iteration ends just as quietly at the end of the bytes as
    # at the real end marker, the entry's declared data is all there
    # and nothing non-zero follows it -- only the missing end-of-archive
    # block tells this layer from a clean one.
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as layer:
        info = tarfile.TarInfo("opt/evals/blob.bin")
        info.size = 1000
        layer.addfile(info, io.BytesIO(b"\xa5" * 1000))
    data = buf.getvalue()
    # The entry ends at its header (512 bytes) plus its data padded to a
    # block boundary (1000 -> 1024); everything past that point in a
    # well-formed layer is end-of-archive zero padding.
    cut = 512 + ((1000 + 511) // 512) * 512
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", data[:cut])
        _add_manifest(archive, ["a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 2
    assert "not readable as a tar layer" in result.stderr


def test_a_layer_whose_second_header_is_corrupt_is_exit_2(tmp_path):
    # tarfile ends a stream-mode iteration just as quietly at a header with
    # a bad checksum (or at an early end of the stream) as at the real
    # end-of-archive marker, so parsing alone would pass this layer as
    # clean: one readable entry, no whiteouts. The strict tail check is what
    # catches it -- the garbage that replaced the second entry's header is
    # a non-zero byte after the first entry's data.
    layer = bytearray(_layer_tar(["opt/evals/a.txt", "opt/evals/b.txt"]))
    layer[512:1024] = b"\xde\xad\xbe\xef" * 128
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", bytes(layer))
        _add_manifest(archive, ["a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 2
    assert "not readable as a tar layer" in result.stderr


def test_a_gzip_layer_whose_second_header_is_corrupt_is_exit_2(tmp_path):
    # The same corrupt header, hidden inside a compressed member: the gate
    # has to see the DECOMPRESSED bytes (the counting reader sits above the
    # decompression), or a corrupt header could pass by compressing it.
    layer = bytearray(_layer_tar(["opt/evals/a.txt", "opt/evals/b.txt"]))
    layer[512:1024] = b"\xde\xad\xbe\xef" * 128
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", gzip.compress(bytes(layer)))
        _add_manifest(archive, ["a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 2
    assert "not readable as a tar layer" in result.stderr


def test_a_gzip_layer_cut_inside_its_compressed_stream_is_exit_2(tmp_path):
    # Attribution the other way round from the truncated archive: the
    # member's bytes are all there, but the gzip stream itself is cut --
    # the layer's error, not the archive's.
    blob = gzip.compress(_layer_tar(fill=65536))
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", blob[: len(blob) // 2])
        _add_manifest(archive, ["a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 2
    assert "not readable as a tar layer" in result.stderr


def test_garbage_after_a_layers_end_marker_is_exit_2(tmp_path):
    # Non-zero bytes after the last entry, past the end-of-archive marker
    # and the zero padding: unreadable, even though every entry parsed.
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar() + b"\xde\xad" * 512)
        _add_manifest(archive, ["a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 2
    assert "not readable as a tar layer" in result.stderr


def test_non_zero_entry_data_is_as_clean_as_empty_files(tmp_path):
    # The strict tail check bounds at the END of the last entry's data, not
    # its header: a layer whose files hold non-zero bytes is as clean as one
    # whose files are empty, and normal zero padding after the last entry
    # (blocking factor, end-of-archive marker) stays fine.
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as layer:
        info = tarfile.TarInfo("opt/evals/blob.bin")
        info.size = 1000
        layer.addfile(info, io.BytesIO(b"\xa5" * 1000))
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", buf.getvalue())
        _add_manifest(archive, ["a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 0
    assert "no whiteout entries" in result.stdout


def test_a_non_layer_member_that_is_not_a_tar_is_fine(tmp_path):
    # docker archives carry regular members that are not layers and not
    # tars at all (the config JSON the manifest's Config names); they do
    # not fail the gate when the layers are clean.
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar())
        _add_file(archive, "config.json", b'{"architecture": "arm64", "os": "linux"}')
        _add_manifest(archive, ["a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 0
    assert "no whiteout entries" in result.stdout


def test_a_symlinked_layer_resolves_to_its_clean_target(tmp_path):
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar())
        _add_link(archive, "b/layer.tar", "../a/layer.tar", tarfile.SYMTYPE)
        _add_manifest(archive, ["b/layer.tar"])
    result = _run(tar)
    assert result.returncode == 0
    assert "no whiteout entries" in result.stdout


def test_a_symlinked_layer_reports_the_target_whiteout(tmp_path):
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar(["opt/evals/.wh.deleted"]))
        _add_link(archive, "b/layer.tar", "../a/layer.tar", tarfile.SYMTYPE)
        _add_manifest(archive, ["b/layer.tar"])
    result = _run(tar)
    assert result.returncode == 1
    assert "b/layer.tar (→ a/layer.tar):" in result.stdout
    assert "opt/evals/.wh.deleted" in result.stdout


def test_a_hardlinked_layer_resolves_by_content(tmp_path):
    # The same hardlink is clean or offending exactly by its target's
    # content.
    clean = tmp_path / "clean.tar"
    with tarfile.open(clean, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar())
        _add_link(archive, "b/layer.tar", "a/layer.tar", tarfile.LNKTYPE)
        _add_manifest(archive, ["b/layer.tar"])
    result = _run(clean)
    assert result.returncode == 0

    offending = tmp_path / "offending.tar"
    with tarfile.open(offending, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar(["opt/evals/.wh.deleted"]))
        _add_link(archive, "b/layer.tar", "a/layer.tar", tarfile.LNKTYPE)
        _add_manifest(archive, ["b/layer.tar"])
    result = _run(offending)
    assert result.returncode == 1
    assert "b/layer.tar (→ a/layer.tar):" in result.stdout


def test_a_symlink_to_a_missing_target_is_exit_2(tmp_path):
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar())
        _add_link(archive, "b/layer.tar", "../c/layer.tar", tarfile.SYMTYPE)
        _add_manifest(archive, ["b/layer.tar"])
    result = _run(tar)
    assert result.returncode == 2
    assert "b/layer.tar" in result.stderr


def test_a_symlink_loop_is_exit_2(tmp_path):
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_link(archive, "a/layer.tar", "../b/layer.tar", tarfile.SYMTYPE)
        _add_link(archive, "b/layer.tar", "../a/layer.tar", tarfile.SYMTYPE)
        _add_manifest(archive, ["a/layer.tar"])
    result = _run(tar)
    assert result.returncode == 2
    assert "a/layer.tar" in result.stderr


def test_a_symlink_escaping_the_archive_root_is_exit_2(tmp_path):
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_link(archive, "b/layer.tar", "../../x", tarfile.SYMTYPE)
        _add_manifest(archive, ["b/layer.tar"])
    result = _run(tar)
    assert result.returncode == 2
    assert "b/layer.tar" in result.stderr


def test_an_error_the_pass_does_not_recognise_is_exit_2(tmp_path, monkeypatch, capsys):
    # The contract reserves 1 for "whiteouts found"; an exception outside
    # READ_ERRORS/OuterArchiveError (here: a ValueError from the outer open,
    # standing in for a malformed header's struct.error or a MemoryError)
    # must not fall out of the script as a traceback, which CPython would
    # exit with 1. The __main__ guard maps it to 2, so the operator gets
    # "could not read", not "has overlay whiteout entries".
    tar = tmp_path / "image.tar"
    with tarfile.open(tar, "w") as archive:
        _add_file(archive, "a/layer.tar", _layer_tar())
        _add_manifest(archive, ["a/layer.tar"])

    def boom(*args, **kwargs):
        raise ValueError("not a read error the pass recognises")

    monkeypatch.setattr(tarfile, "open", boom)
    monkeypatch.setattr(sys, "argv", [str(_SCRIPT), str(tar)])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(_SCRIPT), run_name="__main__")
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "unexpected error" in err
    assert "not a read error the pass recognises" in err
