# SPDX-License-Identifier: Apache-2.0

"""Routes for /spaces/{space}/environments: access checks and error mapping."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from unit.api._space_scoping_test_helpers import ALICE, ALICE_SPACE
from unit.api._space_scoping_test_helpers import fake_request as _fake_request

from gbserver.api import space_environments as api
from gbserver.api import spaces as spaces_module
from gbserver.storage.stored_space import StoredSpace

_ENV = "name: e\ntype: bash\nconfig: {}\n"


@pytest.fixture
def space_row(tmp_path) -> StoredSpace:
    space = tmp_path / "space"
    (space / "environments").mkdir(parents=True)
    (space / "space.yaml").write_text(
        "name: s\nsecret_manager:\n  type: env\n  config: {}\n"
    )
    return StoredSpace(name=ALICE_SPACE, git_repo_uri=space.as_uri())


def _request():
    return _fake_request(ALICE, f"{ALICE}@example.com")


@pytest.fixture
def as_admin(space_row):
    storage = SimpleNamespace(
        space_storage=SimpleNamespace(get_by_name=lambda n: space_row)
    )
    with (
        patch.object(spaces_module, "get_admin_storage", return_value=storage),
        patch.object(spaces_module, "is_space_admin", return_value=True),
        patch.object(
            spaces_module, "scope_space_name_filter", return_value=ALICE_SPACE
        ),
    ):
        yield space_row


def _status(fn, *args, **kwargs) -> int:
    with pytest.raises(HTTPException) as e:
        fn(*args, **kwargs)
    return e.value.status_code


def test_router_paths():
    paths = {getattr(r, "path", "") for r in api.router.routes}
    assert paths == {
        "/{space_name}/environments",
        "/{space_name}/environments/{env_path:path}",
    }


def test_create_list_describe_remove_round_trip(as_admin):
    body = api.CreateEnvironmentRequest(content=_ENV)
    change = api.create_space_environment(_request(), ALICE_SPACE, "a/b", body)
    assert change.uri == "space://environments/a/b"
    listed = api.list_space_environments(_request(), ALICE_SPACE)
    assert [e.path for e in listed.environments] == ["a/b"]
    described = api.describe_space_environment(_request(), ALICE_SPACE, "a/b")
    assert (described.source, described.content) == ("space", _ENV)
    api.remove_space_environment(_request(), ALICE_SPACE, "a/b")
    assert api.list_space_environments(_request(), ALICE_SPACE).environments == []


def test_error_mapping(as_admin):
    body = api.CreateEnvironmentRequest(content=_ENV)
    api.create_space_environment(_request(), ALICE_SPACE, "a", body)
    assert (
        _status(api.create_space_environment, _request(), ALICE_SPACE, "a", body) == 409
    )
    assert (
        _status(api.create_space_environment, _request(), ALICE_SPACE, "../x", body)
        == 400
    )
    bad = api.CreateEnvironmentRequest(content="- not a mapping\n")
    assert (
        _status(api.create_space_environment, _request(), ALICE_SPACE, "b", bad) == 400
    )
    assert _status(api.remove_space_environment, _request(), ALICE_SPACE, "nope") == 404
    assert (
        _status(api.describe_space_environment, _request(), ALICE_SPACE, "nope") == 404
    )


def test_error_detail_has_no_server_paths(as_admin, tmp_path):
    with pytest.raises(HTTPException) as e:
        api.remove_space_environment(_request(), ALICE_SPACE, "nope")
    assert str(tmp_path) not in str(e.value.detail)


def test_git_backed_space_answers_400():
    row = StoredSpace(
        name=ALICE_SPACE, git_repo_uri="git+ssh://git@example.com/o/r.git"
    )
    storage = SimpleNamespace(space_storage=SimpleNamespace(get_by_name=lambda n: row))
    with (
        patch.object(spaces_module, "get_admin_storage", return_value=storage),
        patch.object(
            spaces_module, "scope_space_name_filter", return_value=ALICE_SPACE
        ),
    ):
        assert _status(api.list_space_environments, _request(), ALICE_SPACE) == 400


def test_writes_need_space_admin(space_row):
    storage = SimpleNamespace(
        space_storage=SimpleNamespace(get_by_name=lambda n: space_row)
    )
    body = api.CreateEnvironmentRequest(content=_ENV)
    with (
        patch.object(spaces_module, "get_admin_storage", return_value=storage),
        patch.object(spaces_module, "is_space_admin", return_value=False),
        patch.object(spaces_module, "is_super_admin", return_value=False),
    ):
        assert (
            _status(api.create_space_environment, _request(), ALICE_SPACE, "a", body)
            == 401
        )
        assert (
            _status(api.remove_space_environment, _request(), ALICE_SPACE, "a") == 401
        )
    assert not (
        Path(space_row.git_repo_uri[len("file://") :]) / "environments" / "a"
    ).exists()


def test_reads_need_space_visibility(space_row):
    with patch.object(
        spaces_module,
        "scope_space_name_filter",
        return_value=spaces_module.NO_ACCESSIBLE_SPACE,
    ):
        assert _status(api.list_space_environments, _request(), ALICE_SPACE) == 404
        assert (
            _status(api.describe_space_environment, _request(), ALICE_SPACE, "a") == 404
        )


def test_list_all_query_parameter(as_admin):
    """?all=true reaches list_environments as include_inherited."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    app = FastAPI()
    app.include_router(api.router)
    with (
        patch.object(api, "require_space_visible", return_value=as_admin),
        patch.object(api, "list_environments", return_value=([], [])) as lister,
    ):
        assert (
            TestClient(app).get(f"/{ALICE_SPACE}/environments?all=true").status_code
            == 200
        )
        assert TestClient(app).get(f"/{ALICE_SPACE}/environments").status_code == 200
    assert [c.kwargs["include_inherited"] for c in lister.call_args_list] == [
        True,
        False,
    ]
