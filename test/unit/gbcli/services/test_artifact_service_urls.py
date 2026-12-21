# SPDX-License-Identifier: Apache-2.0

"""The artifact service builds its server URLs without shadowing ``server_api``.

The command tests mock ``GBClient``, so they never reach these functions; a local
``server_api = server_api(...)`` there raised ``UnboundLocalError`` on every call.
Only the HTTP layer is mocked here.
"""

from unittest.mock import MagicMock, patch

import pytest

import gbcli.services.service_artifact as sa

_BASE = "https://gb.example/api/v1/artifacts/"


@pytest.fixture
def http():
    with (
        patch.object(sa, "server_api", return_value=_BASE),
        patch.object(sa, "make_gbserver_call", side_effect=lambda f, cb: f()),
        patch.object(sa, "gbserver_get") as get,
        patch.object(sa, "gb_server_request") as request,
        patch.object(sa, "archive_artifact") as archive,
        patch.object(sa, "unarchive_artifact") as unarchive,
        patch.object(sa, "get_user", return_value=MagicMock(login="u")),
        patch.object(sa, "cli_config"),
    ):
        yield get, request, archive, unarchive


def test_get_artifact(http):
    get, *_ = http
    get.return_value = {"artifact": {"uuid": "a1"}}
    assert sa.get_artifact("tok", "a1") == {"uuid": "a1"}
    get.assert_called_once_with("tok", f"{_BASE}a1")


def test_get_artifact_uri(http):
    get, *_ = http
    get.return_value = {"artifacts": [{"uuid": "a1"}]}
    assert sa.get_artifact_uri("tok", "hf:///o/r") == {"uuid": "a1"}
    get.assert_called_once_with("tok", f"{_BASE}?uri=hf:///o/r")


def _register_hf(**kwargs):
    return sa.register_artifact_gbserver_hf(
        "tok",
        artifact_name="r",
        type="model",
        description="",
        checksum="",
        tags=[],
        status="success",
        hf_organization="o",
        **kwargs,
    )


@pytest.mark.parametrize(
    "status_code, conflict", [(409, True), (400, False), (500, False)]
)
def test_register_conflict_is_typed_by_status_code(http, status_code, conflict):
    """Only a 409 is a conflict, even when other errors' text contains "409"."""
    from gbcli.utils.gbserver_errors import GBServerHTTPError

    _, request, *_ = http
    request.side_effect = GBServerHTTPError(status_code, "uri hf:///o/r-409")
    with patch.object(sa, "resolve_space", return_value={"name": "dflt"}):
        with pytest.raises(ValueError) as excinfo:
            _register_hf()
    assert isinstance(excinfo.value, sa.ArtifactRegistrationConflict) is conflict


def test_register_artifact_gbserver_hf(http):
    _, request, *_ = http
    request.return_value = {"registered": {"uuid": "a1", "uri": "hf:///o/r"}}
    with patch.object(sa, "resolve_space", return_value={"name": "dflt"}):
        result = _register_hf()
    assert result == {"uuid": "a1", "uri": "hf:///o/r"}
    assert request.call_args.kwargs["url"] == f"{_BASE}hf/model"
    assert "env" not in request.call_args.kwargs["body"]


@pytest.mark.parametrize(
    "space, resolved, expected",
    [
        # no --space: default space
        (None, {"name": "my-default"}, "my-default"),
        # --space: canonical name
        ("alias", {"name": "real-space"}, "real-space"),
        # unresolved --space: sent as-is
        ("raw-space", None, "raw-space"),
        # nothing resolvable: public
        (None, None, "public"),
    ],
)
def test_register_artifact_gbserver_hf_space(http, space, resolved, expected):
    _, request, *_ = http
    request.return_value = {"registered": {"uuid": "a1", "uri": "hf:///o/r"}}
    with patch.object(sa, "resolve_space", return_value=resolved) as rs:
        _register_hf(space=space)
    assert rs.call_args.args[:2] == ("tok", space)
    assert request.call_args.kwargs["body"]["space_name"] == expected


@pytest.mark.parametrize("archive_flag", [True, False])
def test_artifact_archive(http, archive_flag):
    _, _, archive, unarchive = http
    sa.artifact_archive("tok", "a1", archive_flag)
    called = archive if archive_flag else unarchive
    called.assert_called_once_with("tok", "a1", _BASE)
