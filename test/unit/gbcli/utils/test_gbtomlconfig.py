#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Concurrency and atomicity of ``GBTomlConfig`` writes (``~/.gbcli/config``/``credentials``)."""

import multiprocessing
import os
import stat
import threading
from unittest.mock import patch

import pytest
import toml

from gbcli.utils.gbcredentials import GBTomlConfig

pytestmark = pytest.mark.standalone


def _path(tmp_path, name="config"):
    return str(tmp_path / name)


def test_save_keeps_another_writers_keys(tmp_path):
    """Two instances loaded before either saves: neither save drops the other's key."""
    path = _path(tmp_path)
    a = GBTomlConfig(path)
    b = GBTomlConfig(path)
    a.set("current-context", "prod", section="top")
    b.set("expiration_timestamp", 1.0, section="gb.spaces")
    a.save()
    b.save()
    on_disk = toml.load(path)
    assert on_disk["top"]["current-context"] == "prod"
    assert on_disk["gb"]["spaces"]["expiration_timestamp"] == 1.0


def test_unset_is_replayed(tmp_path):
    path = _path(tmp_path)
    seed = GBTomlConfig(path)
    seed.set("refresh_token", "old", section="user.sso")
    seed.set("id_token", "t", section="user.sso")
    seed.save()

    c = GBTomlConfig(path)
    c.unset("refresh_token", section="user.sso")
    c.unset("missing", section="no.such.section")  # no-op, no error
    c.save()
    assert toml.load(path)["user"]["sso"] == {"id_token": "t"}


def test_update_is_read_modify_write(tmp_path):
    path = _path(tmp_path)
    stale = GBTomlConfig(path)  # loaded before the other writer
    other = GBTomlConfig(path)
    other.set("n", 1, section="counter")
    other.save()

    def bump(cfg):
        cfg.set("n", (cfg.get("n", section="counter") or 0) + 1, section="counter")

    stale.update(bump)
    assert toml.load(path)["counter"]["n"] == 2


def _bump_many(path, times):
    cfg = GBTomlConfig(path)
    for _ in range(times):
        cfg.update(
            lambda c: c.set("n", (c.get("n", section="counter") or 0) + 1, "counter")
        )


def test_update_serializes_processes(tmp_path):
    path = _path(tmp_path)
    ctx = multiprocessing.get_context("spawn")
    procs = [ctx.Process(target=_bump_many, args=(path, 20)) for _ in range(3)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    assert toml.load(path)["counter"]["n"] == 60


def test_reader_never_sees_partial_file(tmp_path):
    """Readers don't lock; atomic replace means every read parses to a full document."""
    path = _path(tmp_path)
    big = {"spaces": [{"name": f"s{i}", "uri": "x" * 200} for i in range(200)]}
    seed = GBTomlConfig(path)
    seed.set("spaces", big["spaces"], section="gb.spaces")
    seed.save()

    stop = threading.Event()
    errors = []

    def reader():
        while not stop.is_set():
            try:
                data = toml.load(path)
                if len(data["gb"]["spaces"]["spaces"]) != 200:
                    errors.append("short read")
            except Exception as e:  # empty file, decode error, missing key
                errors.append(repr(e))

    t = threading.Thread(target=reader)
    t.start()
    try:
        for i in range(50):
            w = GBTomlConfig(path)
            w.set("expiration_timestamp", float(i), section="gb.spaces")
            w.save()
    finally:
        stop.set()
        t.join()
    assert errors == []


def test_modes(tmp_path):
    creds = GBTomlConfig(_path(tmp_path, "credentials"))
    creds.set("token", "t", section="user.github")
    creds.save()
    assert stat.S_IMODE(os.stat(_path(tmp_path, "credentials")).st_mode) == 0o600

    cfg_path = _path(tmp_path)
    cfg = GBTomlConfig(cfg_path)
    cfg.set("k", "v")
    cfg.save()
    assert stat.S_IMODE(os.stat(cfg_path).st_mode) == 0o644
    os.chmod(cfg_path, 0o640)
    cfg.set("k", "w")
    cfg.save()
    assert stat.S_IMODE(os.stat(cfg_path).st_mode) == 0o640  # existing mode kept


def test_no_temp_files_left(tmp_path):
    cfg = GBTomlConfig(_path(tmp_path))
    cfg.set("k", "v")
    cfg.save()
    leftovers = [p.name for p in tmp_path.iterdir() if p.name.startswith(".config.")]
    assert leftovers == []


def test_update_without_changes_does_not_write(tmp_path):
    path = _path(tmp_path)
    cfg = GBTomlConfig(path)
    cfg.set("n", 1, section="counter")
    cfg.save()
    inode = os.stat(path).st_ino

    GBTomlConfig(path).update(lambda c: c.get("n", section="counter"))

    # Writes replace the file, so an unchanged inode means no write.
    assert os.stat(path).st_ino == inode


def test_busy_lock_says_why_it_waits(tmp_path, capsys):
    import portalocker

    path = _path(tmp_path)
    with (
        patch.object(
            portalocker.Lock,
            "acquire",
            side_effect=[portalocker.AlreadyLocked("busy"), None],
        ) as acquire,
        patch.object(portalocker.Lock, "release"),
    ):
        GBTomlConfig(path).update(lambda c: c.set("n", 1, section="counter"))

    assert acquire.call_count == 2
    assert "Waiting for another gb process" in capsys.readouterr().err
