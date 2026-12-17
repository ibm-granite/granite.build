# SPDX-License-Identifier: Apache-2.0

"""The artifact status changes PUT /artifacts/{id}/update allows."""

import pytest

from gbserver.api.artifacts import _status_change_allowed
from gbserver.storage.artifact_registration import ArtifactRegistrationStatus as S

_ALLOWED = {
    (S.PENDING, S.SUCCESS),
    (S.PENDING, S.FAILED),
    (S.PENDING, S.CANCELLED),
    (S.FAILED, S.PENDING),
    (S.CANCELLED, S.PENDING),
}


@pytest.mark.parametrize("current", list(S))
@pytest.mark.parametrize("new", list(S))
def test_status_transitions(current, new):
    expected = current == new or (current, new) in _ALLOWED
    assert _status_change_allowed(current, new) is expected


@pytest.mark.parametrize("new", [S.PENDING, S.FAILED, S.CANCELLED])
def test_success_is_final(new):
    assert not _status_change_allowed(S.SUCCESS, new)
