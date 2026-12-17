# SPDX-License-Identifier: Apache-2.0

"""``_finalize_artifact_status`` only finalizes artifacts still PENDING when written."""

from unittest.mock import MagicMock

import pytest

from gbserver.buildrunner.build_utils import _finalize_artifact_status
from gbserver.storage.artifact_registration import ArtifactRegistrationStatus as S
from gbserver.types.status import Status


@pytest.mark.parametrize(
    "build_status, expected",
    [(Status.FAILED, S.FAILED), (Status.CANCELLED, S.CANCELLED)],
)
def test_write_is_guarded_on_still_pending(build_status, expected):
    artifact = MagicMock(uuid="a1", status=S.PENDING)
    storage = MagicMock()
    storage.artifact_registry.get_by_where.return_value = [artifact]

    _finalize_artifact_status("b1", storage, build_status)

    call = storage.artifact_registry.update_fields.call_args
    assert call.args == ("a1", {"status": expected})
    should_update = call.kwargs["should_update"]
    assert should_update(MagicMock(status=S.PENDING))
    # Finished meanwhile (e.g. SUCCESS, which is final): left alone.
    for other in (S.SUCCESS, S.FAILED, S.CANCELLED):
        assert not should_update(MagicMock(status=other))
