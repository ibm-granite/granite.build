#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Unit tests for POST /builds/ and POST /builds/validate identity binding.

req.username is the identity a submitted or validated build runs/resolves
secrets as (HackerOne 3875452 for submit_build; the same pattern was found
unfixed in validate_build during a follow-up audit — validate_build had no
Request param at all, so it couldn't check identity, and its space_uri path
bypasses space storage entirely). Both must reject a caller acting under a
DIFFERENT username unless the caller is a space/super admin explicitly
impersonating that user — the same confirm_existing_item_write_access gate
PUT /builds/{id}/update already applies.

test/conftest.py's autouse `_mock_space_access` fixture stubs both
confirm_existing_item_write_access (in this module) and
_has_existing_item_write_access (in utils) to an unconditional no-op/pass in
mock mode, which would make every test here trivially pass regardless of the
fix under test. `_real_authz` restores both real functions for the duration
of each test below.
"""

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException
from unit.api._space_scoping_test_helpers import (
    ALICE,
    ALICE_SPACE,
    BOB_SPACE,
)
from unit.api._space_scoping_test_helpers import fake_request as _fake_request
from unit.api._space_scoping_test_helpers import row_matches as _row_matches
from unit.api._space_scoping_test_helpers import set_alice_access as _set_alice_access

from gbserver.api import builds as builds_module
from gbserver.api.builds import (
    BuildRestartRequest,
    BuildSubmitRequest,
    BuildValidateRequest,
    BuildValidation,
    count_builds,
    get_build_archive,
    list_build_tags,
    list_builds,
    read_build,
    request_cancellation,
    restart_build,
    submit_build,
    validate_build,
)
from gbserver.api.utils import (
    _has_existing_item_write_access as _real_has_existing_item_write_access,
)
from gbserver.api.utils import (
    confirm_existing_item_write_access as _real_confirm_existing_item_write_access,
)
from gbserver.storage.storage import Like
from gbserver.storage.stored_build import StoredBuild
from gbserver.storage.stored_space import StoredSpace
from gbserver.types.status import Status

SPACE = "space-B"
VICTIM = "victim_b"
ATTACKER = "attacker_a"


@contextmanager
def _real_authz():
    """Restore the real confirm_existing_item_write_access AND
    _has_existing_item_write_access, undoing the autouse `_mock_space_access`
    fixture's unconditional bypass."""
    with (
        patch(
            "gbserver.api.builds.confirm_existing_item_write_access",
            side_effect=_real_confirm_existing_item_write_access,
        ),
        patch(
            "gbserver.api.utils._has_existing_item_write_access",
            side_effect=_real_has_existing_item_write_access,
        ),
    ):
        yield


@pytest.fixture(autouse=True)
def _space_member():
    """Make the caller a member of every space by default.

    Adding a new item to a space (confirm_can_add_to_space) requires space
    membership on top of identity binding. Tests that exercise identity and
    ownership rules start from a member caller; the non-member tests override
    this with a nested patch.
    """
    with patch("gbserver.api.utils.space_access_check", return_value=True):
        yield


def _submit_req(username: str) -> BuildSubmitRequest:
    return BuildSubmitRequest(
        name="poc",
        build_archive="dGVzdA==",
        space_name=SPACE,
        username=username,
        tags=[],
    )


def _patched_storage():
    space = StoredSpace(name=SPACE, git_repo_uri="")
    fake_storage = SimpleNamespace(
        space_storage=SimpleNamespace(
            get_by_name=lambda name: space if name == SPACE else None
        ),
        build_storage=SimpleNamespace(add=lambda b: b.uuid),
    )
    return patch.object(builds_module, "get_admin_storage", return_value=fake_storage)


def test_submit_build_rejects_forged_username():
    with (
        _patched_storage(),
        _real_authz(),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.is_space_admin", return_value=False),
    ):
        with pytest.raises(HTTPException) as exc:
            submit_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                _submit_req(VICTIM),
            )
        assert exc.value.status_code == 401


def test_submit_build_allows_self_submission():
    with (
        _patched_storage(),
        _real_authz(),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.is_space_admin", return_value=False),
    ):
        resp = submit_build(
            _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
            _submit_req(ATTACKER),
        )
    assert resp.build_id


def test_submit_build_rejects_non_member_self_submission():
    """Submitting under your own username is not enough: the caller must also
    belong to the space whose compute and secrets the build will use."""
    with (
        _patched_storage(),
        _real_authz(),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.is_space_admin", return_value=False),
        patch("gbserver.api.utils.space_access_check", return_value=False),
    ):
        with pytest.raises(HTTPException) as exc:
            submit_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                _submit_req(ATTACKER),
            )
        assert exc.value.status_code == 401


def test_submit_build_allows_admin_impersonation():
    with (
        _patched_storage(),
        _real_authz(),
        patch("gbserver.api.utils.is_super_admin", return_value=True),
        patch("gbserver.api.utils.is_space_admin", return_value=True),
    ):
        resp = submit_build(
            _fake_request("admin_x", "admin_x@example.com"),
            _submit_req(VICTIM),
        )
    assert resp.build_id


def _oversized_zip_b64() -> str:
    import base64
    import io
    import zipfile

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("build.yaml", b"0" * 1000)
    return base64.b64encode(buf.getvalue()).decode()


def test_submit_build_rejects_oversized_archive_413():
    """Archive caps apply at submit, so an oversized build is never stored."""
    added = []
    req = _submit_req(ATTACKER)
    req.build_archive = _oversized_zip_b64()
    with (
        _patched_storage() as get_storage,
        patch.object(builds_module, "MAX_ZIP_UNCOMPRESSED_BYTES", 100),
    ):
        get_storage.return_value.build_storage.add = added.append
        with pytest.raises(HTTPException) as exc:
            submit_build(_fake_request(ATTACKER, f"{ATTACKER}@example.com"), req)
    assert exc.value.status_code == 413
    assert added == []


# ------------------------------------------------------------------ validate_build

_NO_OP_VALIDATION = patch.object(
    BuildValidation,
    "validate_build_archive",
    return_value=MagicMock(is_valid=lambda: True, model_dump=lambda: {}),
)


def _validate_req(username: str, space_name: str = "", space_uri: str = ""):
    return BuildValidateRequest(
        build_archive="dGVzdA==",
        username=username,
        space_name=space_name,
        space_uri=space_uri,
    )


def test_validate_build_rejects_forged_username_via_space_name():
    with (
        _patched_storage(),
        _real_authz(),
        _NO_OP_VALIDATION,
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.is_space_admin", return_value=False),
    ):
        with pytest.raises(HTTPException) as exc:
            validate_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                _validate_req(VICTIM, space_name=SPACE),
            )
        assert exc.value.status_code == 401


def test_validate_build_rejects_forged_username_via_space_uri():
    """space_uri bypasses space storage entirely, so there is no space to
    check admin-ness against — only super-admin can impersonate here. This
    path calls is_super_admin directly (bound into builds.py's own namespace
    at import time, not utils.py's), so that's what must be patched."""
    with (
        _patched_storage(),
        patch("gbserver.api.builds.is_super_admin", return_value=False),
        _NO_OP_VALIDATION,
    ):
        with pytest.raises(HTTPException) as exc:
            validate_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                _validate_req(VICTIM, space_uri="git://example/space.git"),
            )
        assert exc.value.status_code == 401


def test_validate_build_allows_self_validation_via_space_uri():
    with (
        _patched_storage(),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        _NO_OP_VALIDATION,
    ):
        resp = validate_build(
            _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
            _validate_req(ATTACKER, space_uri="git://example/space.git"),
        )
    assert resp.status_code == 200


def test_validate_build_rejects_non_member_via_space_name():
    with (
        _patched_storage(),
        _real_authz(),
        _NO_OP_VALIDATION,
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.is_space_admin", return_value=False),
        patch("gbserver.api.utils.space_access_check", return_value=False),
    ):
        with pytest.raises(HTTPException) as exc:
            validate_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                _validate_req(ATTACKER, space_name=SPACE),
            )
        assert exc.value.status_code == 401


def test_validate_build_rejects_oversized_archive_413():
    req = _validate_req(ATTACKER, space_uri="git://example/space.git")
    req.build_archive = _oversized_zip_b64()
    with (
        _patched_storage(),
        _NO_OP_VALIDATION,
        patch.object(builds_module, "MAX_ZIP_UNCOMPRESSED_BYTES", 100),
    ):
        with pytest.raises(HTTPException) as exc:
            validate_build(_fake_request(ATTACKER, f"{ATTACKER}@example.com"), req)
    assert exc.value.status_code == 413


def test_validate_build_allows_admin_impersonation_via_space_name():
    with (
        _patched_storage(),
        _real_authz(),
        _NO_OP_VALIDATION,
        patch("gbserver.api.utils.is_super_admin", return_value=True),
        patch("gbserver.api.utils.is_space_admin", return_value=True),
    ):
        resp = validate_build(
            _fake_request("admin_x", "admin_x@example.com"),
            _validate_req(VICTIM, space_name=SPACE),
        )
    assert resp.status_code == 200


# ------------------------------------------------------------------ read_build / get_build_archive
#
# Regression coverage for the asymmetry fixed here: read_build and
# get_build_archive used to call the owner/admin-only authorize_build_access
# (via #201's confirm_existing_item_write_access), while get_build_status/
# get_buildevents from that same PR correctly used the broader
# authorize_build_read_access (any space member). A build's owner is VICTIM
# throughout; MEMBER is a different user who is a member of SPACE but not its
# owner, and OUTSIDER is a user with no relationship to SPACE at all.
#
# Both endpoints' current (fixed) path is authorize_build_read_access ->
# confirm_space_member_access -> has_space_member_access, which only consults
# is_super_admin and space_access_check — not confirm_existing_item_write_access,
# _has_existing_item_write_access, or is_space_admin. _real_authz() and the
# is_space_admin patch below don't affect that path today; they're kept as a
# tripwire so that if either endpoint ever regresses back onto the
# owner/admin-only authorize_build_access, the non_owner_space_member case
# (which _mock_space_access would otherwise mock into an unconditional pass)
# fails instead of silently succeeding.

MEMBER = "member_c"
OUTSIDER = "outsider_d"

# Base64 of an empty (but structurally valid) zip, so get_build_archive's
# zipfile.ZipFile() call succeeds and returns {"files": {}}.
_EMPTY_ZIP_B64 = "UEsFBgAAAAAAAAAAAAAAAAAAAAAAAA=="


def _stored_build(owner: str) -> StoredBuild:
    return StoredBuild.create(
        name="poc",
        space_name=SPACE,
        source_uri="",
        username=owner,
        build_archive=_EMPTY_ZIP_B64,
    )


def _patched_build_storage(build: StoredBuild):
    fake_storage = SimpleNamespace(
        build_storage=SimpleNamespace(
            get_by_uuid=lambda uuid: build if uuid == build.uuid else None
        ),
    )
    return patch.object(builds_module, "get_admin_storage", return_value=fake_storage)


def _assert_read_build_ok(resp, build: StoredBuild) -> None:
    assert resp.build.uuid == build.uuid


def _assert_get_build_archive_ok(resp, build: StoredBuild) -> None:
    assert resp == {"files": {}}


@pytest.mark.parametrize(
    "endpoint,assert_ok",
    [
        (read_build, _assert_read_build_ok),
        (get_build_archive, _assert_get_build_archive_ok),
    ],
    ids=["read_build", "get_build_archive"],
)
@pytest.mark.parametrize(
    "caller,space_access,should_succeed",
    [
        (VICTIM, False, True),  # owner
        (MEMBER, True, True),  # non-owner space member — the fix
        (OUTSIDER, False, False),  # non-member
    ],
    ids=["owner", "non_owner_space_member", "non_member"],
)
def test_read_access_by_space_membership(
    endpoint, assert_ok, caller, space_access, should_succeed
):
    build = _stored_build(VICTIM)
    with (
        _patched_build_storage(build),
        _real_authz(),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.is_space_admin", return_value=False),
        patch("gbserver.api.utils.space_access_check", return_value=space_access),
    ):
        if should_succeed:
            resp = endpoint(_fake_request(caller, f"{caller}@example.com"), build.uuid)
            assert_ok(resp, build)
        else:
            with pytest.raises(HTTPException) as exc:
                endpoint(_fake_request(caller, f"{caller}@example.com"), build.uuid)
            assert exc.value.status_code == 401


# --- request_cancellation: FAILED-with-retries window (regression) ------------
#
# After an attempt fails, the build sits in FAILED until the retry loop flips it
# back to RUNNING. A cancel landing in that window must be honored (set to
# CANCELLED) rather than rejected as "already finished". See
# gbserver.api.builds.request_cancellation.


def _cancel_build(status: Status, has_retries: bool, uuid: str = "build-1"):
    """A minimal stand-in for StoredBuild exposing only what request_cancellation
    reads: uuid, status, and has_retries_remaining()."""
    return SimpleNamespace(
        uuid=uuid,
        status=status,
        has_retries_remaining=lambda: has_retries,
    )


class _FakeBuildStorage:
    """Fake IStoredBuildStorage whose update_fields honors the should_update guard
    against the build as it currently exists in storage (stored_status)."""

    def __init__(self, stored_status: Status):
        self._stored_status = stored_status

    def update_fields(self, uuid, fields, should_update=None):
        # Emulate the atomic guard: check against the live stored status.
        current = SimpleNamespace(status=self._stored_status)
        if should_update is not None and not should_update(current):
            return None
        return SimpleNamespace(uuid=uuid, status=fields["status"])


def test_cancel_failed_with_retries_sets_cancelled():
    build = _cancel_build(Status.FAILED, has_retries=True)
    storage = _FakeBuildStorage(stored_status=Status.FAILED)
    result = request_cancellation(storage, build)  # type: ignore[arg-type]
    assert result.status == Status.CANCELLED


def test_cancel_failed_without_retries_rejected_412():
    build = _cancel_build(Status.FAILED, has_retries=False)
    storage = _FakeBuildStorage(stored_status=Status.FAILED)
    with pytest.raises(HTTPException) as exc:
        request_cancellation(storage, build)  # type: ignore[arg-type]
    assert exc.value.status_code == 412


def test_cancel_failed_with_retries_races_running_409():
    # The runner flipped FAILED -> RUNNING (re-running the retry in place) before
    # the cancel's write, so the should_update guard rejects the CANCELLED write
    # and the client gets a 409.
    build = _cancel_build(Status.FAILED, has_retries=True)
    storage = _FakeBuildStorage(stored_status=Status.RUNNING)
    with pytest.raises(HTTPException) as exc:
        request_cancellation(storage, build)  # type: ignore[arg-type]
    assert exc.value.status_code == 409


def test_cancel_running_sets_cancel_requested():
    build = _cancel_build(Status.RUNNING, has_retries=True)
    storage = _FakeBuildStorage(stored_status=Status.RUNNING)
    result = request_cancellation(storage, build)  # type: ignore[arg-type]
    assert result.status == Status.CANCEL_REQUESTED


# ------------------------------------------------------------------ restart_build
#
# Option A: a restart reuses the SAME build id. restart_build re-opens a
# finished build in place (status -> SUBMITTED, retry_count reset) so the
# BuildWatcher re-dispatches it onto a fresh runner. There is no retry chain and
# no new build id.


def _restart_build_storage(builds: dict):
    """A build_storage mock backed by a {uuid: StoredBuild} dict, supporting the
    get_by_uuid / update_fields surface restart_build + reopen_finished_build
    use. update_fields honors the should_update guard against the build as it
    currently exists in storage (so a race can be simulated by pre-seeding a
    non-finished status)."""

    def _update_fields(uuid, fields, should_update=None):
        current = builds.get(uuid)
        if current is None:
            return None
        if should_update is not None and not should_update(current):
            return None
        updated = current.model_copy(update=fields)
        builds[uuid] = updated
        return updated

    return SimpleNamespace(get_by_uuid=builds.get, update_fields=_update_fields)


def _patched_restart_storage(builds: dict):
    space = StoredSpace(name=SPACE, git_repo_uri="")
    fake_storage = SimpleNamespace(
        space_storage=SimpleNamespace(
            get_by_name=lambda name: space if name == SPACE else None
        ),
        build_storage=_restart_build_storage(builds),
    )
    return patch.object(builds_module, "get_admin_storage", return_value=fake_storage)


def _prior_build(username: str, status: Status = Status.FAILED) -> StoredBuild:
    return StoredBuild(
        name="poc",
        space_name=SPACE,
        source_uri="",
        username=username,
        build_archive="dGVzdA==",
        status=status,
        targets=["a", "b"],
        retry_count=3,
    )


def test_restart_build_missing_build_returns_404():
    with _patched_restart_storage({}):
        with pytest.raises(HTTPException) as exc:
            restart_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                BuildRestartRequest(build_id="does-not-exist"),
            )
    assert exc.value.status_code == 404


def test_restart_build_rejects_active_build_409():
    prior = _prior_build(ATTACKER, status=Status.RUNNING)
    with _patched_restart_storage({prior.uuid: prior}):
        with pytest.raises(HTTPException) as exc:
            restart_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                BuildRestartRequest(build_id=prior.uuid),
            )
    assert exc.value.status_code == 409


def test_restart_build_reopens_same_build_in_place():
    prior = _prior_build(ATTACKER, status=Status.FAILED)
    builds = {prior.uuid: prior}
    with (
        _patched_restart_storage(builds),
        _real_authz(),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.is_space_admin", return_value=False),
    ):
        resp = restart_build(
            _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
            BuildRestartRequest(build_id=prior.uuid),
        )
    # Same build id — no new build created.
    assert resp.build_id == prior.uuid
    reopened = builds[prior.uuid]
    # Re-opened in place: SUBMITTED for re-dispatch, fresh retry budget.
    assert reopened.status == Status.SUBMITTED
    assert reopened.retry_count == 0
    # Definition/targets are untouched (already on the build).
    assert reopened.build_archive == prior.build_archive
    assert reopened.targets == prior.targets


def test_restart_build_rejects_owner_no_longer_in_space_404():
    """Owning the build is not enough to restart it: the re-run uses the
    space's compute and secrets, so an owner who has left the space gets the
    same not-found as any other unauthorized caller, and the build is untouched."""
    prior = _prior_build(ATTACKER, status=Status.FAILED)
    builds = {prior.uuid: prior}
    with (
        _patched_restart_storage(builds),
        _real_authz(),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.is_space_admin", return_value=False),
        patch("gbserver.api.utils.space_access_check", return_value=False),
    ):
        with pytest.raises(HTTPException) as exc:
            restart_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                BuildRestartRequest(build_id=prior.uuid),
            )
    assert exc.value.status_code == 404
    assert builds[prior.uuid].status == Status.FAILED


def test_restart_build_rejects_succeeded_build_409():
    """A fully-succeeded build has nothing to restart (every target already
    succeeded), so it is rejected with 409 and left untouched — even for an
    authorized owner. This is the SUCCESS carve-out on top of is_finished()."""
    prior = _prior_build(ATTACKER, status=Status.SUCCESS)
    builds = {prior.uuid: prior}
    with (
        _patched_restart_storage(builds),
        _real_authz(),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.is_space_admin", return_value=False),
    ):
        with pytest.raises(HTTPException) as exc:
            restart_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                BuildRestartRequest(build_id=prior.uuid),
            )
    assert exc.value.status_code == 409
    # Not re-opened: the build stays SUCCESS, no flip to SUBMITTED.
    assert builds[prior.uuid].status == Status.SUCCESS


def test_restart_build_reopen_race_returns_409():
    # The build read as FAILED, but a concurrent writer flipped it to RUNNING
    # before the guarded flip's write, so the should_update guard rejects it and
    # the client gets a 409 rather than a fresh runner attaching to a live build.
    prior = _prior_build(ATTACKER, status=Status.FAILED)

    class _RacingStorage:
        def get_by_uuid(self, uuid):
            return prior if uuid == prior.uuid else None

        def update_fields(self, uuid, fields, should_update=None):
            live = SimpleNamespace(status=Status.RUNNING)
            if should_update is not None and not should_update(live):
                return None
            return prior.model_copy(update=fields)

    space = StoredSpace(name=SPACE, git_repo_uri="")
    storage = SimpleNamespace(
        space_storage=SimpleNamespace(
            get_by_name=lambda name: space if name == SPACE else None
        ),
        build_storage=_RacingStorage(),
    )
    with (
        patch.object(builds_module, "get_admin_storage", return_value=storage),
        _real_authz(),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.is_space_admin", return_value=False),
    ):
        with pytest.raises(HTTPException) as exc:
            restart_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                BuildRestartRequest(build_id=prior.uuid),
            )
    assert exc.value.status_code == 409


def test_restart_build_rejects_forged_username_as_404():
    """An unauthorized caller gets 404, identical to a nonexistent build — not a
    401/409 that would confirm the id is real or leak its liveness. Collapsing
    them removes the id oracle across spaces the caller cannot reach."""
    prior = _prior_build(VICTIM, status=Status.FAILED)
    with (
        _patched_restart_storage({prior.uuid: prior}),
        _real_authz(),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.is_space_admin", return_value=False),
    ):
        with pytest.raises(HTTPException) as exc:
            restart_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                BuildRestartRequest(build_id=prior.uuid),
            )
    assert exc.value.status_code == 404
    assert exc.value.detail == f"Build {prior.uuid} not found"


def test_restart_build_authz_precedes_status_disclosure():
    """An unauthorized caller must not learn a build's liveness: authz is enforced
    BEFORE the is_finished() 409, so restarting another user's *active* build
    returns the not-found 404, not a 409 that would leak that it is live."""
    prior = _prior_build(VICTIM, status=Status.RUNNING)
    with (
        _patched_restart_storage({prior.uuid: prior}),
        _real_authz(),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.is_space_admin", return_value=False),
    ):
        with pytest.raises(HTTPException) as exc:
            restart_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                BuildRestartRequest(build_id=prior.uuid),
            )
    assert exc.value.status_code == 404


# ------------------------------------------------------------------ list_builds / count_builds / list_build_tags
#
# Regression coverage for the cross-space list-endpoint disclosure: list_builds,
# count_builds, and list_build_tags built their row_filter straight from query
# params and called storage.get_by_where()/count() with no authorization check
# at all, so any authenticated user could enumerate builds from every space
# regardless of membership -- unlike read_build/get_build_archive above, which
# were already scoped. scope_space_name_filter() (api/utils.py) closes the gap
# by intersecting the space_name filter with the caller's real space
# memberships; these tests exercise it through the three endpoints that call it.


def _stored_build_in(
    space_name: str, owner: str, tags: Optional[list] = None
) -> StoredBuild:
    return StoredBuild.create(
        name="poc",
        space_name=space_name,
        source_uri="",
        username=owner,
        build_archive="dGVzdA==",
        status=Status.SUCCESS,
        targets=[],
        tags=tags or [],
    )


def _filtering_build_storage(builds: list):
    """A build_storage stand-in whose get_by_where()/count() actually apply the
    row_filter (list values match-any, scalar values match exactly) -- unlike a
    plain MagicMock, this lets the tests prove the space_name value computed by
    scope_space_name_filter() is what narrows the result set, not a mock that
    would return everything regardless."""
    return SimpleNamespace(
        get_by_where=lambda where=None, query_control=None: [
            b for b in builds if _row_matches(b, where or {})
        ],
        count=lambda where=None: len(
            [b for b in builds if _row_matches(b, where or {})]
        ),
    )


def _patched_list_storage(builds: list):
    fake_storage = SimpleNamespace(build_storage=_filtering_build_storage(builds))
    return patch.object(builds_module, "get_admin_storage", return_value=fake_storage)


def test_list_builds_excludes_other_spaces_for_non_admin():
    alice_build = _stored_build_in(ALICE_SPACE, ALICE)
    bob_build = _stored_build_in(BOB_SPACE, "bob")
    with (
        _patched_list_storage([alice_build, bob_build]),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.get_space_access_manager") as manager,
    ):
        _set_alice_access(manager)
        resp = list_builds(_fake_request(ALICE, f"{ALICE}@example.com"))
    assert {b.space_name for b in resp.builds} == {ALICE_SPACE}


def test_list_builds_rejects_explicit_cross_space_request():
    """Even an explicit space_name=space-B (bob's space, not alice's) must
    return nothing -- not bob's builds. This is the exact PoC from the report:
    the caller-supplied space_name must be checked against real membership,
    not trusted outright."""
    bob_build = _stored_build_in(BOB_SPACE, "bob")
    with (
        _patched_list_storage([bob_build]),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.get_space_access_manager") as manager,
    ):
        _set_alice_access(manager)
        resp = list_builds(
            _fake_request(ALICE, f"{ALICE}@example.com"), space_name=BOB_SPACE
        )
    assert resp.builds == []


def test_list_builds_unrestricted_for_super_admin():
    alice_build = _stored_build_in(ALICE_SPACE, ALICE)
    bob_build = _stored_build_in(BOB_SPACE, "bob")
    with (
        _patched_list_storage([alice_build, bob_build]),
        patch("gbserver.api.utils.is_super_admin", return_value=True),
        patch("gbserver.api.utils.get_space_access_manager") as manager,
    ):
        resp = list_builds(_fake_request("admin_x", "admin_x@example.com"))
    assert {b.space_name for b in resp.builds} == {ALICE_SPACE, BOB_SPACE}
    manager.assert_not_called()


def test_count_builds_excludes_other_spaces_for_non_admin():
    alice_build = _stored_build_in(ALICE_SPACE, ALICE)
    bob_build = _stored_build_in(BOB_SPACE, "bob")
    with (
        _patched_list_storage([alice_build, bob_build]),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.get_space_access_manager") as manager,
    ):
        _set_alice_access(manager)
        resp = count_builds(_fake_request(ALICE, f"{ALICE}@example.com"))
    assert resp.count == 1


def test_list_build_tags_excludes_other_spaces_for_non_admin():
    alice_build = _stored_build_in(ALICE_SPACE, ALICE, tags=["alpha"])
    bob_build = _stored_build_in(BOB_SPACE, "bob", tags=["beta"])
    with (
        _patched_list_storage([alice_build, bob_build]),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        patch("gbserver.api.utils.get_space_access_manager") as manager,
    ):
        _set_alice_access(manager)
        tags = list_build_tags(_fake_request(ALICE, f"{ALICE}@example.com"))
    assert tags == ["alpha"]


def test_validate_build_rejects_db_space_uri():
    """db:// names a registered space's snapshot; only space_name (membership
    checked) may reach it."""
    with (
        _patched_storage(),
        patch("gbserver.api.utils.is_super_admin", return_value=False),
        _NO_OP_VALIDATION,
    ):
        with pytest.raises(HTTPException) as exc:
            validate_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                _validate_req(ATTACKER, space_uri="db://spaces/private-team"),
            )
        assert exc.value.status_code == 400


@pytest.mark.parametrize("space_uri", ["file:///srv/gb-home", "/srv/gb-home"])
def test_validate_build_rejects_host_file_space_uri(space_uri):
    """A file: space_uri would load a gbserver-host directory as a local space."""
    with (
        _patched_storage(),
        patch("gbserver.types.buildconfig.is_standalone", return_value=False),
        _NO_OP_VALIDATION,
    ):
        with pytest.raises(HTTPException) as exc:
            validate_build(
                _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
                _validate_req(ATTACKER, space_uri=space_uri),
            )
        assert exc.value.status_code == 400
        assert "standalone" in exc.value.detail


def test_validate_build_allows_file_space_uri_on_standalone():
    with (
        _patched_storage(),
        patch("gbserver.types.buildconfig.is_standalone", return_value=True),
        _NO_OP_VALIDATION,
    ):
        resp = validate_build(
            _fake_request(ATTACKER, f"{ATTACKER}@example.com"),
            _validate_req(ATTACKER, space_uri="file:///home/me/space"),
        )
    assert resp.status_code == 200


def _recording_storage(seen: list):
    storage = SimpleNamespace(
        get_by_where=lambda where=None, query_control=None: seen.append(where) or [],
        count=lambda where=None: seen.append(where) or 0,
    )
    return patch.object(
        builds_module,
        "get_admin_storage",
        return_value=SimpleNamespace(build_storage=storage),
    )


def test_list_and_count_builds_turn_a_name_wildcard_into_like():
    """Both endpoints get the same Like() filter on name, so the paginated list
    and its total come from one WHERE clause."""
    seen: list = []
    with (
        _recording_storage(seen),
        patch("gbserver.api.utils.is_super_admin", return_value=True),
    ):
        req = _fake_request("admin_x", "admin_x@example.com")
        list_builds(req, name="*sft*")
        count_builds(req, name="*sft*")
    assert [w["name"] for w in seen] == [Like("%sft%"), Like("%sft%")]


def test_name_without_wildcard_stays_exact():
    seen: list = []
    with (
        _recording_storage(seen),
        patch("gbserver.api.utils.is_super_admin", return_value=True),
    ):
        req = _fake_request("admin_x", "admin_x@example.com")
        list_builds(req, name="granite-sft")
        count_builds(req, name="a\\*b")  # an escaped star: exact match on "a*b"
        list_builds(req)
    assert [w.get("name") for w in seen] == ["granite-sft", "a*b", None]


def test_name_with_control_characters_is_a_400():
    with (
        _recording_storage([]),
        patch("gbserver.api.utils.is_super_admin", return_value=True),
        pytest.raises(HTTPException) as exc,
    ):
        list_builds(_fake_request("admin_x", "admin_x@example.com"), name="a\x00b")
    assert exc.value.status_code == 400
