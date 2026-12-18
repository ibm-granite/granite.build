# SPDX-License-Identifier: Apache-2.0

"""Create / remove / list / describe environments in file:// and db:// spaces."""

import io
import os
import stat
import threading
import time
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional

import pytest

import gbserver.spaces.environment_store as environment_store
import gbserver.storage.singleton_storage as singleton_storage
from gbserver.spaces.db_space import make_db_uri
from gbserver.spaces.environment_store import SpaceTreeError, UnsupportedSpaceBackend
from gbserver.spaces.space_environments import (
    EnvironmentConflict,
    EnvironmentContentError,
    EnvironmentNotFound,
    EnvironmentPathError,
    create_environment,
    describe_environment,
    list_environments,
    normalize_env_path,
    remove_environment,
)
from gbserver.storage.stored_space import RepoSnapshot, StoredSpace

SPACE_YAML = "name: s\nsecret_manager:\n  type: env\n  config: {}\n"


def _env(name: str, env_type: str = "bash") -> str:
    return f"name: {name}\ntype: {env_type}\nconfig: {{}}\n"


def _write(root: Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


# --- file:// spaces ---------------------------------------------------------


@pytest.fixture
def base_dir(tmp_path) -> Path:
    """A local base with environments/skypilot/aws."""
    base = tmp_path / "base"
    _write(base, "environments/skypilot/aws/environment.yaml", _env("base-aws"))
    return base


@pytest.fixture
def space_dir(tmp_path, base_dir) -> Path:
    """A file:// space with one environment, inheriting base_dir and a git base."""
    space = tmp_path / "space"
    _write(
        space,
        "space.yaml",
        SPACE_YAML
        + f"base_uris:\n  - {base_dir.as_uri()}\n  - git+ssh://git@example.com/o/r.git\n",
    )
    _write(space, "environments/local/one/environment.yaml", _env("one"))
    return space


@pytest.fixture
def file_row(space_dir) -> StoredSpace:
    return StoredSpace(name="s", git_repo_uri=space_dir.as_uri())


def _env_file(space: Path, path: str) -> Path:
    return space / "environments" / path / "environment.yaml"


def test_normalize_env_path_accepts_uri_and_rejects_bad_segments():
    assert normalize_env_path("space://environments/a/b/") == "a/b"
    bad_paths = ["", "/", "../x", "a/../b", "a//b", "a/b c", "a/./b", "ä"]
    # Hidden segments: scan_environments' glob would never see them.
    bad_paths += [".x/env", "a/.b", "...", ".env"]
    for bad in bad_paths:
        with pytest.raises(EnvironmentPathError):
            normalize_env_path(bad)


def test_create_writes_owner_only_file(file_row, space_dir):
    change = create_environment(file_row, "skypilot/mine", _env("mine"))
    assert change.uri == "space://environments/skypilot/mine"
    assert not change.replaced and change.warnings == []
    target = _env_file(space_dir, "skypilot/mine")
    assert target.read_text() == _env("mine")
    assert stat.S_IMODE(os.stat(target).st_mode) == 0o600


def test_create_existing_needs_force(file_row, space_dir):
    with pytest.raises(EnvironmentConflict, match="already exists"):
        create_environment(file_row, "local/one", _env("one"))
    change = create_environment(
        file_row, "local/one", _env("one", "docker"), force=True
    )
    assert change.replaced
    assert "docker" in _env_file(space_dir, "local/one").read_text()


def test_create_rejects_duplicate_name_even_with_force(file_row):
    with pytest.raises(EnvironmentConflict, match="already has the name"):
        create_environment(file_row, "other", _env("one"), force=True)


@pytest.mark.parametrize("path", ["local", "local/one/inner"])
def test_create_rejects_nesting_with_own_environment(file_row, path):
    with pytest.raises(EnvironmentPathError, match="nests"):
        create_environment(file_row, path, _env("n"))


def test_create_rejects_invalid_content(file_row):
    with pytest.raises(EnvironmentContentError, match="type"):
        create_environment(file_row, "x", "name: x\nconfig: {}\n")
    with pytest.raises(EnvironmentContentError, match="mapping"):
        create_environment(file_row, "x", "- a\n")


def test_create_dry_run_writes_nothing(file_row, space_dir):
    change = create_environment(file_row, "dry/one", _env("dry"), dry_run=True)
    assert change.dry_run
    assert not (space_dir / "environments" / "dry").exists()


def test_create_overriding_base_environment_warns(file_row):
    change = create_environment(file_row, "skypilot/aws", _env("mine"))
    assert change.warnings and "base:0" in change.warnings[0]


def test_create_inside_base_environment_is_refused(file_row):
    with pytest.raises(EnvironmentPathError, match="would hide"):
        create_environment(file_row, "skypilot/aws/mine", _env("mine"))


def test_git_backed_space_is_unsupported():
    row = StoredSpace(name="g", git_repo_uri="git+ssh://git@example.com/o/r.git")
    with pytest.raises(UnsupportedSpaceBackend, match="git"):
        create_environment(row, "x", _env("x"))
    with pytest.raises(UnsupportedSpaceBackend):
        list_environments(row)


def test_remove_and_prune_empty_dirs(file_row, space_dir):
    change = remove_environment(file_row, "local/one")
    assert change.warnings == []
    assert not (space_dir / "environments" / "local").exists()
    assert (space_dir / "environments").is_dir()


def test_remove_missing_or_inherited_is_not_found(file_row):
    with pytest.raises(EnvironmentNotFound):
        remove_environment(file_row, "nope")
    with pytest.raises(EnvironmentNotFound):
        remove_environment(file_row, "skypilot/aws")


def test_remove_with_other_files_needs_recursive(file_row, space_dir):
    _write(space_dir, "environments/local/one/steps/s/step.yaml", "x: 1\n")
    with pytest.raises(EnvironmentConflict, match="recursive"):
        remove_environment(file_row, "local/one")
    remove_environment(file_row, "local/one", recursive=True)
    assert not (space_dir / "environments" / "local").exists()


def test_remove_dry_run_keeps_file(file_row, space_dir):
    remove_environment(file_row, "local/one", dry_run=True)
    assert _env_file(space_dir, "local/one").is_file()


def test_remove_warns_when_base_takes_over(file_row):
    create_environment(file_row, "skypilot/aws", _env("mine"))
    change = remove_environment(file_row, "skypilot/aws")
    assert change.warnings and "base:0" in change.warnings[0]


def test_list_own_and_inherited(file_row):
    create_environment(file_row, "skypilot/aws", _env("mine"))
    own, skipped = list_environments(file_row)
    assert [(i.path, i.name, i.source) for i in own] == [
        ("local/one", "one", "space"),
        ("skypilot/aws", "mine", "space"),
    ]
    assert skipped == []
    every, skipped = list_environments(file_row, include_inherited=True)
    base = [i for i in every if i.source == "base:0"]
    assert [(i.path, i.shadowed) for i in base] == [("skypilot/aws", True)]
    assert skipped == ["git+ssh://git@example.com/o/r.git"]


def test_describe_resolves_space_then_base(file_row):
    content, source = describe_environment(file_row, "skypilot/aws")
    assert (source, "base-aws" in content) == ("base:0", True)
    create_environment(file_row, "skypilot/aws", _env("mine"))
    content, source = describe_environment(
        file_row, "space://environments/skypilot/aws"
    )
    assert (source, "mine" in content) == ("space", True)
    with pytest.raises(EnvironmentNotFound):
        describe_environment(file_row, "nope")


# --- db:// spaces -----------------------------------------------------------


def _zip(files: Dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)
    return buf.getvalue()


def _unzip(archive: bytes) -> Dict[str, str]:
    with zipfile.ZipFile(io.BytesIO(archive)) as zf:
        return {n: zf.read(n).decode() for n in zf.namelist() if not n.endswith("/")}


def _snapshot(files: Dict[str, str]) -> RepoSnapshot:
    snap = RepoSnapshot(source_uri="https://example.com/o/r", source_commit="abc")
    snap.save_archive(_zip(files))
    return snap


class _FakeSpaceStorage:
    """In-memory gb_spaces: get_by_name returns copies, as a real read would."""

    def __init__(self, row: StoredSpace):
        self.row = row
        self.updates = 0
        self.tamper: Optional[int] = None  # bump the archive on this many reads

    def get_by_name(self, name: str) -> Optional[StoredSpace]:
        if name != self.row.name:
            return None
        if self.tamper:
            # A concurrent writer: each read sees a different snapshot.
            self.tamper -= 1
            assert self.row.space is not None
            files = {"space.yaml": SPACE_YAML, "x": f"y{self.tamper}"}
            self.row.space.save_archive(_zip(files))
        return self.row.model_copy(deep=True)

    def update(self, item: StoredSpace) -> None:
        self.updates += 1
        self.row = item.model_copy(deep=True)


@pytest.fixture
def db_storage(monkeypatch):
    base_files = {"environments/skypilot/aws/environment.yaml": _env("base-aws")}
    row = StoredSpace(
        name="d",
        git_repo_uri="https://example.com/o/r",
        space_uri=make_db_uri("d"),
        space=_snapshot(
            {
                "space.yaml": SPACE_YAML + "base_uris:\n  - db://spaces/d/base_uri_0\n",
                "environments/local/one/environment.yaml": _env("one"),
            }
        ),
        base_uris=[_snapshot(base_files)],
    )
    storage = _FakeSpaceStorage(row)
    fake = SimpleNamespace(space_storage=storage)
    monkeypatch.setattr(singleton_storage, "get_admin_storage", lambda: fake)
    return storage


def test_db_create_stores_edited_snapshot(db_storage):
    base_before = db_storage.row.base_uris[0].archive
    change = create_environment(
        db_storage.row.model_copy(deep=True), "new/env", _env("new")
    )
    assert change.uri == "space://environments/new/env"
    assert db_storage.updates == 1
    files = _unzip(db_storage.row.space.load_archive())
    assert files["environments/new/env/environment.yaml"] == _env("new")
    assert "environments/local/one/environment.yaml" in files
    assert db_storage.row.space.modified_time is not None
    assert db_storage.row.base_uris[0].archive == base_before


def test_db_list_sees_inherited_snapshot(db_storage):
    infos, skipped = list_environments(db_storage.row, include_inherited=True)
    assert [(i.path, i.source) for i in infos] == [
        ("local/one", "space"),
        ("skypilot/aws", "base:0"),
    ]
    assert skipped == []


def test_db_create_inside_base_environment_is_refused(db_storage):
    with pytest.raises(EnvironmentPathError, match="would hide"):
        create_environment(db_storage.row, "skypilot/aws/x", _env("x"))
    assert db_storage.updates == 0


def test_db_dry_run_stores_nothing(db_storage):
    create_environment(db_storage.row, "new/env", _env("new"), dry_run=True)
    remove_environment(db_storage.row, "local/one", dry_run=True)
    assert db_storage.updates == 0


def test_db_remove(db_storage):
    remove_environment(db_storage.row.model_copy(deep=True), "local/one")
    files = _unzip(db_storage.row.space.load_archive())
    assert not any(n.startswith("environments/local") for n in files)


def test_db_concurrent_change_is_retried_once(db_storage):
    db_storage.tamper = 1  # the first commit sees a changed snapshot
    create_environment(db_storage.row.model_copy(deep=True), "new/env", _env("new"))
    files = _unzip(db_storage.row.space.load_archive())
    assert files["x"] == "y0" and "environments/new/env/environment.yaml" in files


def test_db_repeated_concurrent_change_conflicts(db_storage):
    db_storage.tamper = 10
    with pytest.raises(EnvironmentConflict, match="concurrently"):
        create_environment(db_storage.row.model_copy(deep=True), "new/env", _env("new"))
    assert db_storage.updates == 0


def test_non_local_space_message_names_its_scheme():
    row = StoredSpace(name="h", git_repo_uri="hf://datasets/org/space")
    with pytest.raises(UnsupportedSpaceBackend, match="hf://") as e:
        create_environment(row, "x", _env("x"))
    assert "git" not in str(e.value)


def test_remove_recursive_never_removes_a_nested_environment(file_row, space_dir):
    # create refuses nesting, but a space from its repo can hold it.
    _write(space_dir, "environments/local/one/inner/environment.yaml", _env("inner"))
    with pytest.raises(
        EnvironmentConflict, match="contains environment 'local/one/inner'"
    ):
        remove_environment(file_row, "local/one", recursive=True)
    assert _env_file(space_dir, "local/one/inner").is_file()


def test_invalid_space_yaml_is_a_space_error(file_row, space_dir):
    (space_dir / "space.yaml").write_text("base_uris: [unclosed\n")
    with pytest.raises(SpaceTreeError, match="space.yaml is not valid"):
        list_environments(file_row, include_inherited=True)


def test_db_base_of_a_space_whose_name_needs_quoting(db_storage):
    # The unpacked dir name is percent-quoted; its file:// URI must be decoded.
    row = db_storage.row.model_copy(deep=True)
    row.name = "my space"
    row.space_uri = make_db_uri("my space")
    space_yaml = SPACE_YAML.replace("name: s", "name: my space")
    files = {
        "space.yaml": space_yaml + "base_uris:\n  - db://spaces/my%20space/base_uri_0\n"
    }
    row.space = _snapshot(files)
    db_storage.row = row
    infos, _ = list_environments(row, include_inherited=True)
    assert [(i.path, i.source) for i in infos] == [("skypilot/aws", "base:0")]


def test_db_edit_over_the_snapshot_limits_is_refused(db_storage, monkeypatch):
    monkeypatch.setattr(environment_store, "SNAPSHOT_MAX_ENTRIES", 2)
    with pytest.raises(SpaceTreeError, match="over the"):
        create_environment(db_storage.row.model_copy(deep=True), "new/env", _env("new"))
    assert db_storage.updates == 0


def test_db_snapshot_over_the_limits_is_a_space_error(db_storage, monkeypatch):
    monkeypatch.setattr(environment_store, "SNAPSHOT_MAX_ENTRIES", 1)
    with pytest.raises(SpaceTreeError, match="cannot be unpacked"):
        list_environments(db_storage.row)


def test_db_concurrent_creates_in_one_server_both_land(db_storage):
    # Two edits racing in one process: the lock makes the later compare see the
    # earlier write, so it retries instead of overwriting it.
    real_update = db_storage.update

    def slow_update(item):
        time.sleep(0.05)
        real_update(item)

    db_storage.update = slow_update
    start = db_storage.row.model_copy(deep=True)
    errors = []

    def create(path):
        try:
            create_environment(
                start.model_copy(deep=True), path, _env(path.replace("/", "-"))
            )
        except Exception as e:  # pragma: no cover - reported below
            errors.append(e)

    threads = [threading.Thread(target=create, args=(p,)) for p in ("a/one", "b/two")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    files = _unzip(db_storage.row.space.load_archive())
    assert "environments/a/one/environment.yaml" in files
    assert "environments/b/two/environment.yaml" in files
