# SPDX-License-Identifier: Apache-2.0

"""The overlay whiteout gate over synthetic docker-archive tars.

steps/eval/scripts/image_whiteouts.py is the gate the eval image scan runs
right after `$(DOCKER) save -o` (the Makefile's scan-image macro): one
streaming pass over the saved archive that fails when any layer manifest.json
lists carries a `.wh.` path component. These tests build that docker-archive
layout with tarfile -- including the legacy `docker save` duplicate layers,
written as a symlink `b/layer.tar -> ../a/layer.tar` or a hardlink instead of
a second copy -- and run the module as a subprocess, asserting its 0/1/2
exit contract: 0 = no whiteouts, 1 = whiteouts found, 2 = could not read.
"""

import gzip
import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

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
    # Cut mid-member (the layer's blob, well past its header).
    data = tar.read_bytes()
    tar.write_bytes(data[: len(data) // 2])
    result = _run(tar)
    assert result.returncode == 2
    assert "could not read" in result.stderr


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
