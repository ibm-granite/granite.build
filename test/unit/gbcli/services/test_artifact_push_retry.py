# SPDX-License-Identifier: Apache-2.0

"""``find_retryable_hf_artifact``: which registration ``push --retry`` may reuse.

Only the HTTP layer, the login and the space lookup are mocked.
"""

from unittest.mock import MagicMock, patch

import pytest

import gbcli.services.service_artifact as sa

_BASE = "https://gb.example/api/v1/artifacts/"


@pytest.fixture
def env():
    with (
        patch.object(sa, "server_api", return_value=_BASE),
        patch.object(sa, "gb_server_request") as request,
        patch.object(sa, "get_user", return_value=MagicMock(login="me")),
        patch.object(sa, "resolve_space", return_value={"name": "sp"}),
        patch.object(sa, "user_is_space_admin", return_value=False) as is_admin,
        patch.object(sa, "cli_config"),
    ):
        yield request, is_admin


def _row(**overrides):
    row = {"uuid": "a1", "status": "failed", "username": "me", "space_name": "sp"}
    row.update(overrides)
    return row


def _find(**kwargs):
    kwargs.setdefault("hf_organization", "o")
    return sa.find_retryable_hf_artifact(
        "tok", artifact_name="r", type="model", **kwargs
    )


@pytest.mark.parametrize("status", ["pending", "failed", "cancelled"])
def test_owner_reuses_unfinished_registration(env, status):
    request, _ = env
    request.return_value = {"artifacts": [_row(status=status)]}
    assert _find()["uuid"] == "a1"


@pytest.mark.parametrize(
    "type, label, expected_uri",
    [
        ("model", None, "hf://huggingface.co/models/o/r"),
        ("dataset", None, "hf://huggingface.co/datasets/o/r"),
        ("bucket", None, "hf://huggingface.co/buckets/o/r"),
        # --label/--repo names the repo, as in a plain push.
        ("model", "other", "hf://huggingface.co/models/o/other"),
    ],
)
def test_looks_up_the_uri_a_push_registers(env, type, label, expected_uri):
    request, _ = env
    request.return_value = {"artifacts": [_row()]}
    sa.find_retryable_hf_artifact(
        "tok", artifact_name="r", type=type, label=label, hf_organization="o"
    )
    assert request.call_args.kwargs["url"] == _BASE
    assert request.call_args.kwargs["params"] == {
        "uri": expected_uri,
        "space_name": "sp",
    }
    assert request.call_args.kwargs["timeout"] == sa.RETRY_LOOKUP_TIMEOUT_S


@pytest.mark.parametrize("status", ["pending", "failed"])
def test_build_created_registration_fails(env, status):
    """--retry is for manual pushes; a build's outputs belong to the build."""
    request, _ = env
    request.return_value = {
        "artifacts": [_row(status=status, created_by_build_id="b1")]
    }
    with pytest.raises(sa.ArtifactRetryError, match="created by build b1"):
        _find()


def test_no_registration_fails(env):
    request, _ = env
    request.return_value = {"artifacts": []}
    with pytest.raises(sa.ArtifactRetryError, match="push without --retry"):
        _find()


def test_successful_registration_is_not_overwritten(env):
    request, _ = env
    request.return_value = {"artifacts": [_row(status="success")]}
    with pytest.raises(sa.ArtifactRetryError, match="does not overwrite"):
        _find()


def test_unknown_status_fails(env):
    request, _ = env
    request.return_value = {"artifacts": [_row(status="weird")]}
    with pytest.raises(sa.ArtifactRetryError, match="cannot reuse"):
        _find()


def test_other_users_registration_fails(env):
    request, is_admin = env
    request.return_value = {"artifacts": [_row(username="someone-else")]}
    with pytest.raises(sa.ArtifactRetryError, match="owner or an admin"):
        _find()
    assert is_admin.call_args.args[:2] == ("tok", "sp")


def test_space_admin_reuses_other_users_registration(env):
    request, is_admin = env
    request.return_value = {"artifacts": [_row(username="someone-else")]}
    is_admin.return_value = True
    assert _find()["uuid"] == "a1"


def test_archived_registration_fails(env):
    request, _ = env
    request.return_value = {"artifacts": [_row(is_archived=True)]}
    with pytest.raises(sa.ArtifactRetryError, match="gb artifact unarchive a1"):
        _find()


def test_no_organization_fails_before_lookup(env):
    request, _ = env
    sa.cli_config.return_value.huggingface.organization = None
    with pytest.raises(sa.ArtifactRetryError, match="--hf-organization"):
        _find(hf_organization=None)
    request.assert_not_called()
