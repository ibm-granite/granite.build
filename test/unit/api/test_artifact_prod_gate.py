#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the PROD artifact-registration gate in ``register_artifact``.

The gate admits an artifact in the PROD environment iff its URI type is
production-safe (``URI.is_prod_safe()``). HfURI is always safe; all other URI
types are rejected. These tests exercise the gate directly without any storage
or secret infrastructure — rejection paths raise before storage is touched, and
the one allow path mocks the downstream storage.
"""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException, status

from gbserver.api import artifacts as artifacts_module
from gbserver.api.artifacts import register_artifact
from gbserver.storage.artifact_registration import ArtifactRegistration
from gbserver.types.artifact import ArtifactType


def _registration(uri: str, art_type: ArtifactType = ArtifactType.MODEL):
    return ArtifactRegistration(
        type=art_type,
        uri=uri,
        space_name="sn",
        username="un",
    )


def _call_gate(uri: str, art_type: ArtifactType = ArtifactType.MODEL):
    """Invoke register_artifact with the prod-safe gate on and a dummy request."""
    request = MagicMock()
    with patch.object(artifacts_module, "REQUIRE_PROD_SAFE_ARTIFACTS", True):
        return register_artifact(request, _registration(uri, art_type))


class TestRegisterArtifactProdGate:
    def test_hf_uri_allowed_in_prod(self):
        """HF artifacts register in PROD (the feature this gate enables)."""
        with patch.object(artifacts_module, "is_super_admin", return_value=True):
            with patch.object(artifacts_module, "confirm_can_add_to_space"):
                with patch.object(
                    artifacts_module, "get_admin_storage"
                ) as mock_storage:
                    mock_storage.return_value.artifact_registry.add = MagicMock()
                    resp = _call_gate("hf://huggingface.co/models/ibm-granite/granite")

        assert resp.registered.uri == "hf://huggingface.co/models/ibm-granite/granite"

    def test_lh_uri_rejected(self):
        """lh:// URIs are rejected: Lakehouse storage has been removed."""
        with pytest.raises(HTTPException) as exc:
            _call_gate("lh://prod/namespace0/models/table0/label0/rev0")
        assert exc.value.status_code == status.HTTP_400_BAD_REQUEST

    def test_file_uri_rejected_in_prod(self):
        """A file:// artifact has no prod-safety notion and is rejected in PROD.

        Pins the default-deny behavior: only explicitly prod-safe URI types are
        admitted, so non-environment URI types stay blocked in PROD.
        """
        with pytest.raises(HTTPException) as exc:
            _call_gate("file:///tmp/some/artifact")
        assert exc.value.status_code == status.HTTP_400_BAD_REQUEST

    @pytest.mark.parametrize("prod_safe", [True, False])
    @pytest.mark.parametrize(
        "uri", ["lh://prod/ns0/tables/model_shared", "LH://prod/ns0/tables/t"]
    )
    def test_register_artifact_rejects_lh_uri(self, prod_safe, uri):
        """An lh:// URI (any case) is a 400, not a 500, with or without the gate."""
        with patch.object(artifacts_module, "REQUIRE_PROD_SAFE_ARTIFACTS", prod_safe):
            with pytest.raises(HTTPException) as exc:
                register_artifact(MagicMock(), _registration(uri, ArtifactType.TABLE))
        assert exc.value.status_code == status.HTTP_400_BAD_REQUEST
        assert "no longer supported" in exc.value.detail
