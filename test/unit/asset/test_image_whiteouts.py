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
