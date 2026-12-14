#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""Tests for HfURI, covering the pull(), push(), exists(), and delete() methods."""

import json
import os
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
from pydantic import BaseModel

from gbcommon.types.testing import (
    ENV_VAR_GBTEST_MOCK_HF,
    ENV_VAR_GBTEST_STANDALONE_ENVIRONMENT,
    disable_hf_mocks,
    enable_hf_mocks,
    standalone_rg_environment,
)
from gbcommon.uri.hf import (
    DEFAULT_REVISION,
    HF_ERR_AUTH,
    HF_ERR_NOT_FOUND,
    HF_ERR_OTHER,
    HF_ERR_RATE_LIMIT,
    HF_ERR_SERVER,
    HF_HOST,
    HfType,
    HfURI,
    _log_hf_api_error,
)
from gbcommon.uri.uri import URI
from gbserver.types.artifact import ArtifactType


@pytest.fixture(autouse=True)
def _disable_hf_op_mocking(monkeypatch):
    """Disable HF-op mocking for this module.

    These unit tests exercise the *real* HfURI methods (pull/push/exists/delete
    and resource-group resolution) against a mocked HfApi / snapshot_download.
    A suite-level GBTEST_MOCK_HF (forced true in mock mode) would otherwise
    short-circuit those methods before they call the mocked Hub, so clear it
    here; monkeypatch restores the prior value after each test.
    """
    monkeypatch.delenv(ENV_VAR_GBTEST_MOCK_HF, raising=False)


# ---------------------------------------------------------------------------
# Unit tests – snapshot_download is mocked, no network required
# ---------------------------------------------------------------------------


class TestHfURIPullUnit:
    """Verify pull() arguments without hitting the network."""

    def test_model_forwards_correct_args(self, tmp_path, monkeypatch):
        """pull() passes repo_id, repo_type, revision, local_dir, and token."""
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(
            owner="ibm-granite", repo="granite-3.3-2b-instruct", hf_type=HfType.MODEL
        )
        with patch("gbcommon.uri.hf.snapshot_download") as mock_dl:
            result = uri.pull(tmp_path)

        assert result is True
        mock_dl.assert_called_once_with(
            repo_id="ibm-granite/granite-3.3-2b-instruct",
            repo_type="model",
            revision=DEFAULT_REVISION,
            local_dir=str(tmp_path),
            token=None,
            force_download=False,
            endpoint=None,
            allow_patterns=None,
        )

    def test_dataset_sets_repo_type(self, tmp_path):
        """HfType.DATASET maps to repo_type='dataset'."""
        uri = HfURI.from_parts(
            owner="wikitext", repo="wikitext-103-v1", hf_type=HfType.DATASET
        )
        with patch("gbcommon.uri.hf.snapshot_download") as mock_dl:
            uri.pull(tmp_path)

        _, kwargs = mock_dl.call_args
        assert kwargs["repo_type"] == "dataset"

    def test_model_type_uses_model_repo_type(self, tmp_path):
        """HfType.MODEL maps to repo_type='model'."""
        uri = HfURI.from_parts(owner="owner", repo="repo", hf_type=HfType.MODEL)
        with patch("gbcommon.uri.hf.snapshot_download") as mock_dl:
            uri.pull(tmp_path)

        _, kwargs = mock_dl.call_args
        assert kwargs["repo_type"] == "model"

    def test_token_from_secrets(self, tmp_path):
        """Token is resolved from secrets dict when HF_TOKEN is present."""
        uri = HfURI.from_parts(owner="owner", repo="repo", hf_type=HfType.MODEL)
        uri.secrets = {"HF_TOKEN": "secret-token"}

        with patch("gbcommon.uri.hf.snapshot_download") as mock_dl:
            uri.pull(tmp_path)

        _, kwargs = mock_dl.call_args
        assert kwargs["token"] == "secret-token"

    def test_token_from_env(self, tmp_path, monkeypatch):
        """Token falls back to the HF_TOKEN environment variable."""
        monkeypatch.setenv("HF_TOKEN", "env-token")
        uri = HfURI.from_parts(owner="owner", repo="repo", hf_type=HfType.MODEL)

        with patch("gbcommon.uri.hf.snapshot_download") as mock_dl:
            uri.pull(tmp_path)

        _, kwargs = mock_dl.call_args
        assert kwargs["token"] == "env-token"

    def test_blank_token_treated_as_none(self, tmp_path):
        """A whitespace-only token in secrets is treated as no token."""
        uri = HfURI.from_parts(owner="owner", repo="repo", hf_type=HfType.MODEL)
        uri.secrets = {"HF_TOKEN": "   "}

        with patch("gbcommon.uri.hf.snapshot_download") as mock_dl:
            uri.pull(tmp_path)

        _, kwargs = mock_dl.call_args
        assert kwargs["token"] is None

    def test_force_flag_forwarded(self, tmp_path):
        """force=True is forwarded as force_download=True."""
        uri = HfURI.from_parts(owner="owner", repo="repo", hf_type=HfType.MODEL)

        with patch("gbcommon.uri.hf.snapshot_download") as mock_dl:
            uri.pull(tmp_path, force=True)

        _, kwargs = mock_dl.call_args
        assert kwargs["force_download"] is True

    def test_custom_host_sets_endpoint(self, tmp_path):
        """A non-default host is forwarded as an HTTPS endpoint URL."""
        uri = HfURI.from_parts(
            owner="owner",
            repo="repo",
            hf_type=HfType.MODEL,
            host="internal-hub.example.com",
        )
        with patch("gbcommon.uri.hf.snapshot_download") as mock_dl:
            uri.pull(tmp_path)

        _, kwargs = mock_dl.call_args
        assert kwargs["endpoint"] == "https://internal-hub.example.com"

    def test_default_host_sends_none_endpoint(self, tmp_path):
        """The default huggingface.co host results in endpoint=None."""
        uri = HfURI.from_parts(
            owner="owner", repo="repo", hf_type=HfType.MODEL, host=HF_HOST
        )

        with patch("gbcommon.uri.hf.snapshot_download") as mock_dl:
            uri.pull(tmp_path)

        _, kwargs = mock_dl.call_args
        assert kwargs["endpoint"] is None

    def test_returns_false_on_exception(self, tmp_path):
        """pull() catches any exception and returns False."""
        uri = HfURI.from_parts(owner="owner", repo="repo", hf_type=HfType.MODEL)

        with patch(
            "gbcommon.uri.hf.snapshot_download", side_effect=RuntimeError("boom")
        ):
            result = uri.pull(tmp_path)

        assert result is False


# ---------------------------------------------------------------------------
# Unit tests – HfApi is mocked, no network required
# ---------------------------------------------------------------------------


class TestHfURIPushUnit:
    """Verify push() behaviour without hitting the network."""

    def _make_api(self):
        return MagicMock()

    def test_push_file_calls_upload_file(self, tmp_path):
        """push() calls upload_file with correct args for a single file."""
        src = tmp_path / "weights.bin"
        src.write_bytes(b"data")
        uri = HfURI.from_parts(owner="org", repo="my-model", hf_type=HfType.MODEL)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src)

        MockApi.return_value.upload_file.assert_called_once_with(
            path_or_fileobj=src,
            path_in_repo="weights.bin",  # defaults to filename
            repo_id="org/my-model",
            repo_type="model",
            revision=DEFAULT_REVISION,
            commit_message="Upload via gbserver",
        )

    def test_push_directory_calls_upload_folder(self, tmp_path):
        """push() calls upload_folder for a directory source."""
        src_dir = tmp_path / "checkpoint"
        src_dir.mkdir()
        (src_dir / "f.bin").write_bytes(b"x")
        uri = HfURI.from_parts(owner="org", repo="my-model", hf_type=HfType.MODEL)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src_dir)

        MockApi.return_value.upload_folder.assert_called_once_with(
            folder_path=str(src_dir),
            path_in_repo="",
            repo_id="org/my-model",
            repo_type="model",
            revision=DEFAULT_REVISION,
            commit_message="Upload via gbserver",
        )

    def test_push_uri_path_in_repo_used_for_file(self, tmp_path):
        """path_in_repo encoded in the URI is used as the file destination."""
        src = tmp_path / "config.json"
        src.write_text("{}")
        uri = HfURI.from_parts(
            owner="org",
            repo="my-model",
            hf_type=HfType.MODEL,
            path_in_repo="configs/config.json",
        )

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src)

        _, kwargs = MockApi.return_value.upload_file.call_args
        assert kwargs["path_in_repo"] == "configs/config.json"

    def test_push_uri_path_in_repo_used_for_directory(self, tmp_path):
        """path_in_repo encoded in the URI is used as the folder prefix."""
        src_dir = tmp_path / "ckpt"
        src_dir.mkdir()
        (src_dir / "f.bin").write_bytes(b"x")
        uri = HfURI.from_parts(
            owner="org",
            repo="my-model",
            hf_type=HfType.MODEL,
            path_in_repo="checkpoints/v1",
        )

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src_dir)

        _, kwargs = MockApi.return_value.upload_folder.call_args
        assert kwargs["path_in_repo"] == "checkpoints/v1"

    def test_push_custom_commit_message(self, tmp_path):
        """commit_message is forwarded to the Hub API."""
        src = tmp_path / "model.bin"
        src.write_bytes(b"x")
        uri = HfURI.from_parts(owner="org", repo="my-model", hf_type=HfType.MODEL)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src, commit_message="Add fine-tuned weights")

        _, kwargs = MockApi.return_value.upload_file.call_args
        assert kwargs["commit_message"] == "Add fine-tuned weights"

    def test_push_dataset_repo_type(self, tmp_path):
        """HfType.DATASET is passed as repo_type='dataset'."""
        src_dir = tmp_path / "data"
        src_dir.mkdir()
        (src_dir / "f.bin").write_bytes(b"x")
        uri = HfURI.from_parts(owner="org", repo="my-dataset", hf_type=HfType.DATASET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src_dir)

        _, kwargs = MockApi.return_value.upload_folder.call_args
        assert kwargs["repo_type"] == "dataset"

    def test_push_passes_token_to_api(self, tmp_path):
        """Token from secrets is forwarded to HfApi constructor."""
        src = tmp_path / "f.txt"
        src.write_text("hi")
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.MODEL)
        uri.secrets = {"HF_TOKEN": "push-token"}

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src)

        MockApi.assert_called_once_with(endpoint=None, token="push-token")

    def test_push_custom_host_sets_endpoint(self, tmp_path, monkeypatch):
        """A non-default host is forwarded as an HTTPS endpoint to HfApi."""
        monkeypatch.delenv("HF_TOKEN", raising=False)
        src = tmp_path / "f.txt"
        src.write_text("hi")
        uri = HfURI.from_parts(
            owner="org", repo="repo", hf_type=HfType.MODEL, host="hub.example.com"
        )

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src)

        MockApi.assert_called_once_with(endpoint="https://hub.example.com", token=None)

    def test_push_raises_on_exception(self, tmp_path):
        """push() propagates exceptions from the Hub API."""
        src = tmp_path / "f.bin"
        src.write_bytes(b"x")
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.MODEL)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            MockApi.return_value.upload_file.side_effect = RuntimeError("network error")
            with pytest.raises(RuntimeError, match="network error"):
                uri.push(src)

    def test_push_rejects_zero_length_file(self, tmp_path):
        """A zero-length file is rejected before any Hub API call."""
        src = tmp_path / "empty.json"
        src.touch()  # 0 bytes
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.DATASET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            with pytest.raises(ValueError, match="zero-length file"):
                uri.push(src)
        MockApi.return_value.upload_file.assert_not_called()

    def test_push_rejects_directory_with_only_empty_files(self, tmp_path):
        """A directory whose files are all zero-length is rejected."""
        src_dir = tmp_path / "ckpt"
        src_dir.mkdir()
        (src_dir / "empty.bin").touch()  # 0 bytes
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.MODEL)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            with pytest.raises(ValueError, match="no non-empty files"):
                uri.push(src_dir)
        MockApi.return_value.upload_folder.assert_not_called()

    def test_push_rejects_unreadable_file_in_directory(self, tmp_path):
        """An unreadable file is named up front, before any Hub API call.

        This is the failure mode from a producing step that wrote its output
        ``0600`` while running as a different UID: ``upload_folder`` would only
        hit it mid-commit and surface a ``PermissionError`` with no HTTP status,
        which reads like a Hub outage.

        ``os.access`` is patched rather than using ``chmod``: the test process
        owns the files it creates, and the owner (like root) is granted access
        regardless of the mode bits, so a real ``chmod(0o600)`` here would not
        reproduce the failure at all.
        """
        src_dir = tmp_path / "ckpt"
        src_dir.mkdir()
        good = src_dir / "config.json"
        good.write_text("{}")
        bad = src_dir / "adapter_model.safetensors"
        bad.write_bytes(b"x" * 32)
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.MODEL)

        real_access = os.access

        def fake_access(path, mode, **kwargs):
            if str(path) == str(bad):
                return False
            return real_access(path, mode, **kwargs)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            with patch("gbcommon.uri.hf.os.access", side_effect=fake_access):
                with pytest.raises(PermissionError, match="adapter_model.safetensors"):
                    uri.push(src_dir)
        MockApi.return_value.upload_folder.assert_not_called()

    def test_push_rejects_untraversable_subdirectory(self, tmp_path):
        """A subdirectory that cannot be traversed is reported, not silently skipped.

        ``rglob`` cannot see through a directory missing ``r-x``, so without an
        explicit check an unreadable subtree looks merely empty.
        """
        src_dir = tmp_path / "ckpt"
        src_dir.mkdir()
        (src_dir / "top.bin").write_bytes(b"y" * 8)
        sub = src_dir / "sub"
        sub.mkdir()
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.MODEL)

        real_access = os.access

        def fake_access(path, mode, **kwargs):
            if str(path) == str(sub):
                return False
            return real_access(path, mode, **kwargs)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            with patch("gbcommon.uri.hf.os.access", side_effect=fake_access):
                with pytest.raises(PermissionError, match="sub"):
                    uri.push(src_dir)
        MockApi.return_value.upload_folder.assert_not_called()

    def test_push_unreadable_report_is_capped_but_counts_all(self, tmp_path):
        """Every unreadable path is counted; the listing itself is truncated."""
        src_dir = tmp_path / "ckpt"
        src_dir.mkdir()
        for i in range(25):
            (src_dir / f"f{i:02d}.bin").write_bytes(b"z" * 4)
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.MODEL)

        with patch("gbcommon.uri.hf.HfApi"):
            with patch("gbcommon.uri.hf.os.access", return_value=False):
                with pytest.raises(PermissionError) as excinfo:
                    uri.push(src_dir)

        msg = str(excinfo.value)
        assert "25 path(s)" in msg
        assert "and 15 more" in msg
        assert msg.count(".bin") == HfURI._MAX_UNREADABLE_REPORTED

    def test_push_rejects_unreadable_single_file(self, tmp_path):
        """The single-file push path checks readability too."""
        src = tmp_path / "solo.bin"
        src.write_bytes(b"w" * 8)
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.MODEL)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            with patch("gbcommon.uri.hf.os.access", return_value=False):
                with pytest.raises(PermissionError, match="solo.bin"):
                    uri.push(src)
        MockApi.return_value.upload_file.assert_not_called()

    def test_push_accepts_group_readable_directory(self, tmp_path):
        """The readability gate does not reject a normal, readable tree."""
        src_dir = tmp_path / "ckpt"
        src_dir.mkdir()
        (src_dir / "model.safetensors").write_bytes(b"v" * 16)
        (src_dir / "config.json").write_text("{}")
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.MODEL)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src_dir)
        MockApi.return_value.upload_folder.assert_called_once()

    def test_push_normalizes_adapter_local_base_model(self, tmp_path):
        """A LoRA adapter's pod-local base_model path is rewritten to owner/repo."""
        src_dir = tmp_path / "adapter"
        src_dir.mkdir()
        config = src_dir / "adapter_config.json"
        config.write_text(
            json.dumps(
                {
                    "peft_type": "LORA",
                    "base_model_name_or_path": (
                        "/gb-read-write/hfcache/ibm-granite/granite-4.1-3b/"
                        "ec5a9d0c8f2e4a1b9c3d5e7f0a2b4c6d8e0f1a2b"
                    ),
                }
            )
        )
        uri = HfURI.from_parts(owner="myorg", repo="my-lora", hf_type=HfType.MODEL)

        with patch("gbcommon.uri.hf.HfApi"):
            uri.push(src_dir)

        rewritten = json.loads(config.read_text())
        assert rewritten["base_model_name_or_path"] == "ibm-granite/granite-4.1-3b"

    def test_push_leaves_valid_base_model_untouched(self, tmp_path):
        """A base_model that is already an owner/repo id is not rewritten."""
        src_dir = tmp_path / "adapter"
        src_dir.mkdir()
        config = src_dir / "adapter_config.json"
        config.write_text(
            json.dumps({"base_model_name_or_path": "ibm-granite/granite-4.1-3b"})
        )
        uri = HfURI.from_parts(owner="myorg", repo="my-lora", hf_type=HfType.MODEL)

        with patch("gbcommon.uri.hf.HfApi"):
            uri.push(src_dir)

        assert (
            json.loads(config.read_text())["base_model_name_or_path"]
            == "ibm-granite/granite-4.1-3b"
        )

    def test_hf_repo_id_from_cache_path(self):
        """The cache-path parser strips a trailing commit hash to owner/repo."""
        assert (
            HfURI._hf_repo_id_from_cache_path(
                "/gb-read-write/hfcache/ibm-granite/granite-4.1-3b/"
                "ec5a9d0c8f2e4a1b9c3d5e7f0a2b4c6d8e0f1a2b"
            )
            == "ibm-granite/granite-4.1-3b"
        )
        # Without a trailing hash, the last two segments are owner/repo.
        assert (
            HfURI._hf_repo_id_from_cache_path("/cache/ibm-granite/granite-4.1-3b")
            == "ibm-granite/granite-4.1-3b"
        )
        # Too few segments to derive an id.
        assert HfURI._hf_repo_id_from_cache_path("/onlyone") is None

    def test_hf_repo_id_from_cache_path_default_revision(self):
        """pull_dest's trailing default revision (main) is stripped too."""
        assert (
            HfURI._hf_repo_id_from_cache_path(
                "/work/hf_cache/ibm-granite/granite-4.1-3b/main"
            )
            == "ibm-granite/granite-4.1-3b"
        )

    def test_push_normalizes_adapter_base_model_from_pull_dest(self, tmp_path):
        """A base model bound at pull_dest (Bash/Docker/SkyPilot) maps to owner/repo.

        A URI with no revision is pulled to ``<cache>/<owner>/<repo>/main``; the
        adapter must not be published with ``<repo>/main`` as its base model.
        """
        base = HfURI.parse("hf:///ibm-granite/granite-4.1-3b").pull_dest(
            tmp_path / "hf_cache"
        )
        src_dir = tmp_path / "adapter"
        src_dir.mkdir()
        config = src_dir / "adapter_config.json"
        config.write_text(
            json.dumps({"peft_type": "LORA", "base_model_name_or_path": str(base)})
        )
        uri = HfURI.from_parts(owner="myorg", repo="my-lora", hf_type=HfType.MODEL)

        with patch("gbcommon.uri.hf.HfApi"):
            uri.push(src_dir)

        rewritten = json.loads(config.read_text())
        assert rewritten["base_model_name_or_path"] == "ibm-granite/granite-4.1-3b"


# ---------------------------------------------------------------------------
# Unit tests – repo_exists / revision_exists are mocked, no network required
# ---------------------------------------------------------------------------


class ExistsExpection(BaseModel):
    host: str
    type: HfType
    owner: str
    repo_name: str
    revision: Optional[str] = DEFAULT_REVISION
    path_in_repo: Optional[str] = ""


class TestHfURIPartsUnit:
    """Verify exists() behaviour without hitting the network."""

    def test_hf_parts(self):
        self._helper(
            "hf://huggingface.co/datasets/owner/repo_name",
            ExistsExpection(
                host="huggingface.co",
                type=HfType.DATASET,
                owner="owner",
                repo_name="repo_name",
            ),
        )
        self._helper(
            "hf:///models/owner/repo_name",
            ExistsExpection(
                host="huggingface.co",
                type=HfType.MODEL,
                owner="owner",
                repo_name="repo_name",
            ),
        )
        self._helper(
            "hf:///owner/repo_name",  # Without 'models'
            ExistsExpection(
                host="huggingface.co",
                type=HfType.MODEL,
                owner="owner",
                repo_name="repo_name",
            ),
        )
        self._helper(
            "hf://huggingface.co/datasets/ibm-research/vira-intents-live",
            ExistsExpection(
                host="huggingface.co",
                type=HfType.DATASET,
                owner="ibm-research",
                repo_name="vira-intents-live",
            ),
        )
        self._helper(
            "hf:///datasets/ibm-research/test-output2_xyz",
            ExistsExpection(
                host="huggingface.co",
                type=HfType.DATASET,
                owner="ibm-research",
                repo_name="test-output2_xyz",
            ),
        )
        self._helper(
            "hf:///datasets/ibm-research/test-output2_xyz/revision/path/a/b",
            ExistsExpection(
                host="huggingface.co",
                type=HfType.DATASET,
                owner="ibm-research",
                repo_name="test-output2_xyz",
                revision="revision",
                path_in_repo="path/a/b",
            ),
        )

    def test_hf_uri_is_prod_safe(self):
        """HF URIs carry no environment information (all envs use huggingface.co),
        so HfURI is always prod-safe. The artifact registration gate relies on
        this to allow HF artifacts in every environment, including PROD.
        """
        uri = URI.get_uri("hf://huggingface.co/datasets/owner/repo_name")
        assert isinstance(uri, HfURI)
        assert uri.is_prod_safe() is True

    def test_two_slash_type_segment_warns(self, caplog):
        """hf://models/... (two slashes) parses the type as the host and warns."""
        with caplog.at_level("WARNING"):
            uri = HfURI.parse("hf://models/ibm-research/my-model")
            # host is the mis-parsed "models"; the warning tells the user to use
            # three slashes.
            assert uri.get_host() == "models"
        assert any(
            "three slashes" in record.message for record in caplog.records
        ), caplog.text

    def _helper(self, hfuri: str, expectations: ExistsExpection) -> None:
        uri = URI.get_uri(hfuri)
        assert isinstance(uri, HfURI)
        assert uri.get_host() == expectations.host
        assert uri.get_hf_type() == expectations.type
        assert uri.get_owner() == expectations.owner
        assert uri.get_repo() == expectations.repo_name
        assert uri.get_revision() == expectations.revision
        assert uri.get_path_in_repo() == expectations.path_in_repo


# ---------------------------------------------------------------------------
# Integration test – real network download of a tiny public HF model
# ---------------------------------------------------------------------------


def test_pull_downloads_tiny_public_model(tmp_path):
    """Download a tiny public model from huggingface.co and verify files land in dest.

    Uses hf-internal-testing/tiny-random-bert — a minimal fixture model
    maintained by HuggingFace specifically for CI/testing (< 1 MB).
    No token is required; the repo is public. This is a pure HF-API integration
    test (it verifies real downloaded files), so it runs only under a live-HF
    run (GBTEST_LIVE_HF=true or GBTEST_MODE=live) and is skipped otherwise —
    it belongs to the extended/live suite, not mock CI.
    """
    from libgbtest.mode import is_live

    if not is_live("hf"):
        pytest.skip("HF not live — skipping real pull integration test")

    uri = HfURI.from_parts(
        owner="hf-internal-testing",
        repo="tiny-random-bert",
        hf_type=HfType.MODEL,
    )

    try:
        result = uri.pull(tmp_path)
    except Exception as exc:
        pytest.skip(f"HuggingFace Hub not reachable: {exc}")

    assert result is True, "pull() should return True on success"

    downloaded = [f for f in tmp_path.rglob("*") if f.is_file()]
    assert downloaded, f"Expected files in {tmp_path}, found none"


# ---------------------------------------------------------------------------
# Integration test – real network upload to HuggingFace
# ---------------------------------------------------------------------------


def test_push_uploads_file_to_huggingface(tmp_path):
    """Upload a small file to a temporary HF repo and verify it lands there.

    This is a pure HF-API integration test: it does a real push and then asserts
    the file exists on the Hub, which is meaningless (and would fail) when HF is
    mocked. It runs only under a live-HF run (GBTEST_LIVE_HF=true or
    GBTEST_MODE=live) and requires HF_TOKEN with write access to the
    authenticated user's namespace; otherwise it is skipped. It creates a
    throwaway repo, pushes one file, asserts it appears in the repo's file
    listing, then deletes the repo. Belongs to the extended/live suite.
    """
    import os

    from huggingface_hub import HfApi
    from libgbtest.mode import is_live

    if not is_live("hf"):
        pytest.skip("HF not live — skipping real push integration test")

    token = os.getenv("HF_TOKEN")
    if not token:
        pytest.skip("HF_TOKEN not set — skipping push integration test")

    api = HfApi(token=token)

    try:
        username = api.whoami()["name"]
    except Exception as exc:
        pytest.skip(f"HuggingFace Hub not reachable: {exc}")

    repo_name = "gbserver-push-integ-test"
    repo_id = f"{username}/{repo_name}"

    try:
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    except Exception as exc:
        pytest.skip(f"Could not create temporary test repo {repo_id}: {exc}")

    try:
        src = tmp_path / "hello.txt"
        src.write_text("gbserver push integration test")

        uri = HfURI.from_parts(owner=username, repo=repo_name, hf_type=HfType.MODEL)
        uri.secrets = {"HF_TOKEN": token}

        uri.push(src, commit_message="CI: push integration test")

        assert "hello.txt" in list(api.list_repo_files(repo_id=repo_id))
    finally:
        try:
            api.delete_repo(repo_id=repo_id, repo_type="model")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Bucket – artifact type mapping
# ---------------------------------------------------------------------------


class TestHfURIBucketArtifactType:
    def test_bucket_maps_to_bucket(self):
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)
        assert uri.get_artifact_type() == ArtifactType.BUCKET

    def test_model_still_maps_to_model(self):
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.MODEL)
        assert uri.get_artifact_type() == ArtifactType.MODEL

    def test_dataset_still_maps_to_dataset(self):
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.DATASET)
        assert uri.get_artifact_type() == ArtifactType.DATASET


# ---------------------------------------------------------------------------
# Bucket – URI parsing
# ---------------------------------------------------------------------------


class TestHfURIBucketParts:
    def test_bucket_uri_parts(self):
        uri = HfURI.parse("hf://huggingface.co/buckets/org/my-bucket")
        assert uri.get_hf_type() == HfType.BUCKET
        assert uri.get_owner() == "org"
        assert uri.get_repo() == "my-bucket"
        assert uri.get_host() == "huggingface.co"

    def test_bucket_uri_round_trips(self):
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)
        reparsed = HfURI.parse(str(uri))
        assert reparsed.get_hf_type() == HfType.BUCKET
        assert reparsed.get_owner() == "org"
        assert reparsed.get_repo() == "my-bucket"

    def test_bucket_uri_with_path_in_repo(self):
        uri = HfURI.parse("hf://huggingface.co/buckets/org/my-bucket/subdir/file.bin")
        assert uri.get_hf_type() == HfType.BUCKET
        assert uri.get_path_in_repo() == "subdir/file.bin"
        assert uri.get_revision() == ""


# ---------------------------------------------------------------------------
# Bucket – pull (mocked)
# ---------------------------------------------------------------------------


class TestHfURIBucketPullUnit:
    def test_calls_sync_bucket(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            result = uri.pull(tmp_path)

        assert result is True
        MockApi.return_value.sync_bucket.assert_called_once_with(
            source="hf://buckets/org/my-bucket",
            dest=str(tmp_path),
        )

    def test_with_path_in_repo(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(
            owner="org",
            repo="my-bucket",
            hf_type=HfType.BUCKET,
            path_in_repo="data/train",
        )

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.pull(tmp_path)

        _, kwargs = MockApi.return_value.sync_bucket.call_args
        assert kwargs["source"] == "hf://buckets/org/my-bucket/data/train"

    def test_does_not_call_snapshot_download(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)

        with (
            patch("gbcommon.uri.hf.snapshot_download") as mock_dl,
            patch("gbcommon.uri.hf.HfApi"),
        ):
            uri.pull(tmp_path)

        mock_dl.assert_not_called()

    def test_returns_false_on_error(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            MockApi.return_value.sync_bucket.side_effect = RuntimeError("fail")
            result = uri.pull(tmp_path)

        assert result is False

    def test_custom_host_sets_endpoint(self, tmp_path, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(
            owner="org", repo="my-bucket", hf_type=HfType.BUCKET, host="hub.example.com"
        )

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.pull(tmp_path)

        MockApi.assert_called_once_with(endpoint="https://hub.example.com", token=None)


# ---------------------------------------------------------------------------
# Bucket – push (mocked)
# ---------------------------------------------------------------------------


class TestHfURIBucketPushUnit:
    def test_file_calls_batch_bucket_files(self, tmp_path):
        src = tmp_path / "data.bin"
        src.write_bytes(b"content")
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src)

        MockApi.return_value.batch_bucket_files.assert_called_once_with(
            bucket_id="org/my-bucket",
            add=[(src, "data.bin")],
        )

    def test_file_with_path_in_repo(self, tmp_path):
        src = tmp_path / "data.bin"
        src.write_bytes(b"x")
        uri = HfURI.from_parts(
            owner="org",
            repo="my-bucket",
            hf_type=HfType.BUCKET,
            path_in_repo="subdir/data.bin",
        )

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src)

        _, kwargs = MockApi.return_value.batch_bucket_files.call_args
        assert kwargs["add"] == [(src, "subdir/data.bin")]

    def test_folder_calls_sync_bucket(self, tmp_path):
        src_dir = tmp_path / "output"
        src_dir.mkdir()
        (src_dir / "f.bin").write_bytes(b"x")
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src_dir)

        MockApi.return_value.sync_bucket.assert_called_once_with(
            source=str(src_dir),
            dest="hf://buckets/org/my-bucket",
        )

    def test_folder_with_path_in_repo(self, tmp_path):
        src_dir = tmp_path / "output"
        src_dir.mkdir()
        (src_dir / "f.bin").write_bytes(b"x")
        uri = HfURI.from_parts(
            owner="org",
            repo="my-bucket",
            hf_type=HfType.BUCKET,
            path_in_repo="prefix/v1",
        )

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src_dir)

        _, kwargs = MockApi.return_value.sync_bucket.call_args
        assert kwargs["dest"] == "hf://buckets/org/my-bucket/prefix/v1"

    def test_creates_bucket_first(self, tmp_path):
        src = tmp_path / "f.txt"
        src.write_text("x")
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src)

        MockApi.return_value.create_bucket.assert_called_once_with(
            bucket_id="org/my-bucket",
            private=None,
            resource_group_id=None,
            exist_ok=True,
        )

    def test_passes_private_and_resource_group(self, tmp_path):
        src = tmp_path / "f.txt"
        src.write_text("x")
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src, private=True, resource_group_id="rg-123")

        MockApi.return_value.create_bucket.assert_called_once_with(
            bucket_id="org/my-bucket",
            private=True,
            resource_group_id="rg-123",
            exist_ok=True,
        )

    def test_does_not_call_create_repo(self, tmp_path):
        src = tmp_path / "f.txt"
        src.write_text("x")
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.push(src)

        MockApi.return_value.create_repo.assert_not_called()

    def test_raises_on_missing_src(self, tmp_path):
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)
        with pytest.raises(ValueError, match="does not exist"):
            uri.push(tmp_path / "nonexistent")


# ---------------------------------------------------------------------------
# Bucket – exists (mocked)
# ---------------------------------------------------------------------------


class TestHfURIBucketExistsUnit:
    def test_calls_bucket_info(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            result = uri.exists()

        assert result is True
        MockApi.return_value.bucket_info.assert_called_once_with(
            bucket_id="org/my-bucket"
        )

    def test_returns_false_when_missing(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="org", repo="gone", hf_type=HfType.BUCKET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            MockApi.return_value.bucket_info.side_effect = RuntimeError("not found")
            result = uri.exists()

        assert result is False

    def test_does_not_call_repo_exists(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)

        with (
            patch("gbcommon.uri.hf.repo_exists") as mock_re,
            patch("gbcommon.uri.hf.HfApi"),
        ):
            uri.exists()

        mock_re.assert_not_called()


# ---------------------------------------------------------------------------
# Bucket – delete (mocked)
# ---------------------------------------------------------------------------


class TestHfURIBucketDeleteUnit:
    def test_deletes_entire_bucket(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            result = uri.delete()

        assert result is True
        MockApi.return_value.delete_bucket.assert_called_once_with(
            bucket_id="org/my-bucket"
        )

    def test_deletes_file_from_bucket(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(
            owner="org",
            repo="my-bucket",
            hf_type=HfType.BUCKET,
            path_in_repo="old/data.bin",
        )

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            result = uri.delete()

        assert result is True
        MockApi.return_value.batch_bucket_files.assert_called_once_with(
            bucket_id="org/my-bucket", delete=["old/data.bin"]
        )

    def test_does_not_call_delete_repo(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            uri.delete()

        MockApi.return_value.delete_repo.assert_not_called()

    def test_returns_false_on_error(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="org", repo="my-bucket", hf_type=HfType.BUCKET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            MockApi.return_value.delete_bucket.side_effect = RuntimeError("fail")
            result = uri.delete()

        assert result is False


# ---------------------------------------------------------------------------
# space_name_to_resource_group_name — environment suffix logic
# ---------------------------------------------------------------------------


class TestSpaceNameToResourceGroupName:
    def test_no_suffix(self, monkeypatch):
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "")
        monkeypatch.setenv("GBSERVER_MODE", "shared")
        assert HfURI.space_name_to_resource_group_name("public") == "gbspace-public"

    def test_staging_suffix(self, monkeypatch):
        monkeypatch.setattr(
            "gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "staging"
        )
        assert (
            HfURI.space_name_to_resource_group_name("public")
            == "gbspace-public-staging"
        )

    def test_dev_suffix(self, monkeypatch):
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "DEV")
        assert HfURI.space_name_to_resource_group_name("public") == "gbspace-public-dev"

    def test_standalone_uses_write_rg_suffix(self, monkeypatch):
        # STANDALONE test mode targets the configured write resource group
        # (GBTEST_STANDALONE_ENVIRONMENT) so test
        # artifacts have a real RG to push to.
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "")
        monkeypatch.setenv("GBSERVER_MODE", "standalone")
        monkeypatch.setenv(ENV_VAR_GBTEST_STANDALONE_ENVIRONMENT, "STAGING")
        assert (
            HfURI.space_name_to_resource_group_name("public")
            == "gbspace-public-staging"
        )

    @pytest.mark.parametrize("alias", ["standalone", "local", "public"])
    def test_standalone_space_resolves_to_gbspace_public(self, monkeypatch, alias):
        """The behavior real standalone users get: "gbspace-public", no suffix.

        On a standalone server the three space names `gbserver
        standalone --space-dir` registers ("public", "standalone", "local") are
        one space sharing one resource group, and the group provisioned for it is
        the production `gbspace-public`. Community and internal users have no
        access to `gbspace-public-staging` / `-dev`, so resolution must not land
        on those.

        GBTEST_STANDALONE_ENVIRONMENT is set empty here explicitly. That is
        also its default, so this is what an unset var produces too (see
        test_standalone_default_is_production_group); setting it makes the test
        independent of the default.
        """
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "")
        monkeypatch.setenv("GBSERVER_MODE", "standalone")
        monkeypatch.setenv(ENV_VAR_GBTEST_STANDALONE_ENVIRONMENT, "")
        assert HfURI.space_name_to_resource_group_name(alias) == "gbspace-public"

    def test_conftest_defaults_the_session_to_staging(self):
        """The pytest session itself must be redirected away from production.

        test/conftest.py setdefault()s GBTEST_STANDALONE_ENVIRONMENT=STAGING at
        session start, so every pytest entry point — not just the extended-tests
        Makefile target — aims a live standalone push at a group the CI token
        owns. This asserts that wiring is in place; the source default is empty
        (see test_standalone_default_is_production_group), so losing the conftest
        line would silently point live test pushes at gbspace-public.

        Read from os.environ, not via monkeypatch: the point is the ambient
        session value.
        """
        assert os.environ.get(ENV_VAR_GBTEST_STANDALONE_ENVIRONMENT) == "STAGING"

    def test_standalone_default_is_production_group(self, monkeypatch):
        """An UNSET GBTEST_STANDALONE_ENVIRONMENT must give the production group.

        This is the real-user path: nobody outside CI sets a GBTEST_ variable, so
        the default alone decides which group a standalone push targets. A
        non-empty default (this was "STAGING") silently sends real users to
        gbspace-public-staging, which they cannot write. Deleting the var rather
        than setting it empty is the point of this test.
        """
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "")
        monkeypatch.setenv("GBSERVER_MODE", "standalone")
        monkeypatch.delenv(ENV_VAR_GBTEST_STANDALONE_ENVIRONMENT, raising=False)
        assert standalone_rg_environment() == ""
        assert HfURI.space_name_to_resource_group_name("public") == "gbspace-public"

    @pytest.mark.parametrize(
        "redirect,expected",
        [
            ("STAGING", "gbspace-public-staging"),
            ("DEV", "gbspace-public-dev"),
        ],
    )
    def test_standalone_alias_honors_test_redirection(
        self, monkeypatch, redirect, expected
    ):
        """A test run redirects the standalone space to a group it owns.

        GBTEST_STANDALONE_ENVIRONMENT exists so a test run pushes into a
        non-production group instead of the real one. Alias folding happens first,
        so "standalone" redirects to that environment's *public* group.
        """
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "")
        monkeypatch.setenv("GBSERVER_MODE", "standalone")
        monkeypatch.setenv(ENV_VAR_GBTEST_STANDALONE_ENVIRONMENT, redirect)
        assert HfURI.space_name_to_resource_group_name("standalone") == expected

    @pytest.mark.parametrize("alias", ["standalone", "local"])
    def test_standalone_aliases_fold_onto_public(self, monkeypatch, alias):
        """ "standalone"/"local" name the same space as "public".

        `gbserver standalone --space-dir` registers all three as rows pointing at
        one directory, and only "public" has a provisioned HF resource group, so
        deriving "gbspace-standalone"/"gbspace-local" would name a group that
        does not exist on the Hub.
        """
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "")
        monkeypatch.setenv("GBSERVER_MODE", "shared")
        assert HfURI.space_name_to_resource_group_name(alias) == "gbspace-public"

    @pytest.mark.parametrize("alias", ["STANDALONE", "Local", "  local  "])
    def test_alias_match_is_case_and_whitespace_insensitive(self, monkeypatch, alias):
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "")
        monkeypatch.setenv("GBSERVER_MODE", "shared")
        assert HfURI.space_name_to_resource_group_name(alias) == "gbspace-public"

    def test_alias_folding_still_gets_the_env_suffix(self, monkeypatch):
        """Folding happens before the suffix, so the two compose."""
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "DEV")
        assert (
            HfURI.space_name_to_resource_group_name("standalone")
            == "gbspace-public-dev"
        )

    def test_non_alias_space_name_is_not_rewritten(self, monkeypatch):
        """Only the standalone aliases fold; a real space keeps its own group."""
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "")
        monkeypatch.setenv("GBSERVER_MODE", "shared")
        assert (
            HfURI.space_name_to_resource_group_name("my-team-space")
            == "gbspace-my-team-space"
        )

    def test_empty_space_name_returns_empty(self, monkeypatch):
        monkeypatch.setattr(
            "gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "staging"
        )
        monkeypatch.setenv("GBSERVER_MODE", "shared")
        assert HfURI.space_name_to_resource_group_name("") == ""

    def test_none_space_name_returns_empty(self, monkeypatch):
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "DEV")
        assert HfURI.space_name_to_resource_group_name(None) == ""

    def test_custom_space_name(self, monkeypatch):
        monkeypatch.setattr(
            "gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "staging"
        )
        monkeypatch.setenv("GBSERVER_MODE", "shared")
        assert (
            HfURI.space_name_to_resource_group_name("my-team")
            == "gbspace-my-team-staging"
        )
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "")
        monkeypatch.setenv("GBSERVER_MODE", "shared")
        assert HfURI.space_name_to_resource_group_name("my-team") == "gbspace-my-team"


# ---------------------------------------------------------------------------
# resolve_resource_group_id with environment-derived names (mocked)
# ---------------------------------------------------------------------------


class TestResolveResourceGroupIdWithEnvironment:
    """Test that resolve_resource_group_id uses the environment-aware
    resource group name when space_name is provided."""

    def _mock_hf_api_response(self, groups):
        """Patch the HF HTTP session to return the given resource groups list."""
        mock_session = MagicMock()
        mock_response = MagicMock()
        mock_response.json.return_value = groups
        mock_session.get.return_value = mock_response
        return mock_session

    def test_staging_env_resolves_suffixed_name(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr(
            "gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "staging"
        )
        monkeypatch.setenv("GBSERVER_MODE", "shared")
        uri = HfURI.from_parts(owner="ibm-research", repo="dummy")
        groups = [{"name": "gbspace-public-staging", "id": "staging-id-123"}]

        with patch("gbcommon.uri.hf.HfApi"):
            with patch(
                "huggingface_hub.utils._http.get_session",
                return_value=self._mock_hf_api_response(groups),
            ):
                with patch("huggingface_hub.utils._http.hf_raise_for_status"):
                    result = uri.resolve_resource_group_id(
                        token="fake-token",
                        space_name="public",
                    )

        assert result == "staging-id-123"

    def test_prod_env_resolves_unsuffixed_name(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "")
        monkeypatch.setenv("GBSERVER_MODE", "shared")
        uri = HfURI.from_parts(owner="ibm-research", repo="dummy")
        groups = [{"name": "gbspace-public", "id": "prod-id-456"}]

        with patch("gbcommon.uri.hf.HfApi"):
            with patch(
                "huggingface_hub.utils._http.get_session",
                return_value=self._mock_hf_api_response(groups),
            ):
                with patch("huggingface_hub.utils._http.hf_raise_for_status"):
                    result = uri.resolve_resource_group_id(
                        token="fake-token",
                        space_name="public",
                    )

        assert result == "prod-id-456"

    def test_dev_env_resolves_suffixed_name(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr("gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "dev")
        monkeypatch.setenv("GBSERVER_MODE", "shared")
        uri = HfURI.from_parts(owner="ibm-research", repo="dummy")
        groups = [{"name": "gbspace-public-dev", "id": "dev-id-789"}]

        with patch("gbcommon.uri.hf.HfApi"):
            with patch(
                "huggingface_hub.utils._http.get_session",
                return_value=self._mock_hf_api_response(groups),
            ):
                with patch("huggingface_hub.utils._http.hf_raise_for_status"):
                    result = uri.resolve_resource_group_id(
                        token="fake-token",
                        space_name="public",
                    )

        assert result == "dev-id-789"

    def test_explicit_name_ignores_environment(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr(
            "gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "staging"
        )
        monkeypatch.setenv("GBSERVER_MODE", "shared")
        uri = HfURI.from_parts(owner="ibm-research", repo="dummy")
        groups = [{"name": "my-custom-group", "id": "custom-id"}]

        with patch("gbcommon.uri.hf.HfApi"):
            with patch(
                "huggingface_hub.utils._http.get_session",
                return_value=self._mock_hf_api_response(groups),
            ):
                with patch("huggingface_hub.utils._http.hf_raise_for_status"):
                    result = uri.resolve_resource_group_id(
                        token="fake-token",
                        resource_group_name="my-custom-group",
                    )

        assert result == "custom-id"

    def test_raises_when_group_not_found(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr(
            "gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "staging"
        )
        monkeypatch.setenv("GBSERVER_MODE", "shared")
        uri = HfURI.from_parts(owner="ibm-research", repo="dummy")
        groups = [{"name": "gbspace-other", "id": "other-id"}]

        with patch("gbcommon.uri.hf.HfApi"):
            with patch(
                "huggingface_hub.utils._http.get_session",
                return_value=self._mock_hf_api_response(groups),
            ):
                with patch("huggingface_hub.utils._http.hf_raise_for_status"):
                    with pytest.raises(ValueError, match="Could not resolve"):
                        uri.resolve_resource_group_id(
                            token="fake-token",
                            space_name="public",
                        )


# ---------------------------------------------------------------------------
# HF API error classification + differentiated logging (mocked, no network)
#
# These guard the hardening that makes transient/rate-limit conditions visible
# in logs instead of being flattened into one generic failure line — the root
# cause of nightly flakiness where a silent 403/429 looked identical to a
# genuinely-missing artifact.
# ---------------------------------------------------------------------------


def _http_error(status: int, retry_after: Optional[str] = None) -> Exception:
    """Build a fake HfHubHTTPError carrying the given HTTP status.

    Mirrors the real exception shape (``.response.status_code``,
    ``.response.headers``, ``.request_id``) that ``_classify_hf_error`` /
    ``_log_hf_api_error`` inspect, without performing any network call.
    """
    from huggingface_hub.errors import HfHubHTTPError
    from requests import Response

    resp = Response()
    resp.status_code = status
    resp.headers["x-request-id"] = "req-test-123"
    if retry_after is not None:
        resp.headers["Retry-After"] = retry_after
    return HfHubHTTPError("boom", response=resp)


class TestLogHfApiError:
    """_log_hf_api_error classifies failures and logs at a matched severity."""

    @pytest.mark.parametrize(
        "exc, expected_category, expected_level",
        [
            (_http_error(429), HF_ERR_RATE_LIMIT, "WARNING"),
            (_http_error(503), HF_ERR_SERVER, "WARNING"),
            (_http_error(500), HF_ERR_SERVER, "WARNING"),
            (_http_error(403), HF_ERR_AUTH, "ERROR"),
            (_http_error(401), HF_ERR_AUTH, "ERROR"),
            (_http_error(404), HF_ERR_NOT_FOUND, "ERROR"),
            (RuntimeError("network blip"), HF_ERR_OTHER, "ERROR"),
        ],
    )
    def test_classification_and_level(
        self, exc, expected_category, expected_level, caplog
    ):
        with caplog.at_level("DEBUG", logger="gbcommon.uri.hf"):
            category = _log_hf_api_error("push", "org/repo", exc)
        assert category == expected_category
        assert any(r.levelname == expected_level for r in caplog.records)

    def test_rate_limit_log_is_prominent(self, caplog):
        with caplog.at_level("DEBUG", logger="gbcommon.uri.hf"):
            _log_hf_api_error("push", "org/repo", _http_error(429, retry_after="30"))
        assert "RATE LIMIT" in caplog.text
        assert "429" in caplog.text
        assert "Retry-After=30" in caplog.text
        assert "req-test-123" in caplog.text  # request id surfaced

    def test_404_benign_logs_at_debug(self, caplog):
        """When the caller treats absence as expected (exists() probe), a 404 is
        a DEBUG line rather than an ERROR."""
        with caplog.at_level("DEBUG", logger="gbcommon.uri.hf"):
            category = _log_hf_api_error(
                "exists", "org/repo", _http_error(404), not_found_is_benign=True
            )
        assert category == HF_ERR_NOT_FOUND
        assert not any(r.levelname == "ERROR" for r in caplog.records)
        assert any(r.levelname == "DEBUG" for r in caplog.records)


class TestHfURIPushErrorVisibility:
    """push() surfaces a classified error and re-raises (no silent failure)."""

    def test_rate_limit_on_upload_is_logged_and_raised(self, tmp_path, caplog):
        src = tmp_path / "f.bin"
        src.write_bytes(b"data")
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.DATASET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            MockApi.return_value.upload_file.side_effect = _http_error(429)
            with caplog.at_level("WARNING", logger="gbcommon.uri.hf"):
                with pytest.raises(Exception):
                    uri.push(src)

        assert "RATE LIMIT" in caplog.text
        assert "429" in caplog.text

    def test_create_repo_failure_stops_before_upload(self, tmp_path, caplog):
        """A failed repo creation aborts the push and never attempts the upload."""
        src = tmp_path / "f.bin"
        src.write_bytes(b"data")
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.DATASET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            MockApi.return_value.create_repo.side_effect = _http_error(403)
            with caplog.at_level("ERROR", logger="gbcommon.uri.hf"):
                with pytest.raises(Exception):
                    uri.push(src)

        MockApi.return_value.upload_file.assert_not_called()
        assert "auth error" in caplog.text
        assert "403" in caplog.text

    def test_mocked_push_short_circuits(self, tmp_path):
        """With HF mocked, push() returns without touching HfApi."""
        src = tmp_path / "f.bin"
        src.write_bytes(b"data")
        uri = HfURI.from_parts(owner="org", repo="repo", hf_type=HfType.DATASET)

        enable_hf_mocks()
        try:
            with patch("gbcommon.uri.hf.HfApi") as MockApi:
                uri.push(src)
            MockApi.assert_not_called()
        finally:
            disable_hf_mocks()


class TestHfURIDeleteErrorVisibility:
    """delete() returns False but logs the failure category (403 vs 429)."""

    def test_auth_error_logged_and_returns_false(self, monkeypatch, caplog):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="ibm-research", repo="ds", hf_type=HfType.DATASET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            MockApi.return_value.delete_repo.side_effect = _http_error(403)
            with caplog.at_level("DEBUG", logger="gbcommon.uri.hf"):
                result = uri.delete()

        assert result is False
        assert "auth error" in caplog.text
        assert "403" in caplog.text

    def test_rate_limit_logged_and_returns_false(self, monkeypatch, caplog):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="ibm-research", repo="ds", hf_type=HfType.DATASET)

        with patch("gbcommon.uri.hf.HfApi") as MockApi:
            MockApi.return_value.delete_repo.side_effect = _http_error(429)
            with caplog.at_level("DEBUG", logger="gbcommon.uri.hf"):
                result = uri.delete()

        assert result is False
        assert "RATE LIMIT" in caplog.text


class TestHfURIExistsErrorVisibility:
    """exists() distinguishes a transient failure from a genuinely-absent repo."""

    def test_rate_limit_logs_warning_and_returns_false(self, monkeypatch, caplog):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="ibm-research", repo="ds", hf_type=HfType.DATASET)

        with patch("gbcommon.uri.hf.repo_exists", side_effect=_http_error(429)):
            with caplog.at_level("DEBUG", logger="gbcommon.uri.hf"):
                result = uri.exists()

        assert result is False
        assert "RATE LIMIT" in caplog.text
        assert any(r.levelname == "WARNING" for r in caplog.records)

    def test_not_found_logs_debug_not_error(self, monkeypatch, caplog):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="ibm-research", repo="ds", hf_type=HfType.DATASET)

        with patch("gbcommon.uri.hf.repo_exists", side_effect=_http_error(404)):
            with caplog.at_level("DEBUG", logger="gbcommon.uri.hf"):
                result = uri.exists()

        assert result is False
        assert not any(r.levelname == "ERROR" for r in caplog.records)

    def test_true_when_repo_exists(self, monkeypatch):
        monkeypatch.delenv("HF_TOKEN", raising=False)
        uri = HfURI.from_parts(owner="ibm-research", repo="ds", hf_type=HfType.DATASET)

        with patch("gbcommon.uri.hf.repo_exists", return_value=True):
            assert uri.exists() is True


class TestResolveResourceGroupIdErrorVisibility:
    """A rate-limit on the resource-group lookup is visible, not hidden."""

    def test_rate_limit_on_lookup_is_logged(self, monkeypatch, caplog):
        # A 429 on the resource-group list call means the inner lookup cannot
        # resolve an id: it logs RATE LIMIT and returns None, and the caller then
        # raises (it cannot proceed without a resolved group). The point of the
        # hardening is that the 429 is now visible in the log rather than hidden
        # behind a generic "could not list" warning.
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.setattr(
            "gbserver.types.constants.HF_RESOURCE_GROUP_SUFFIX", "staging"
        )
        monkeypatch.setenv("GBSERVER_MODE", "shared")
        uri = HfURI.from_parts(owner="ibm-research", repo="dummy")

        mock_session = MagicMock()
        mock_session.get.return_value = MagicMock()

        with patch("gbcommon.uri.hf.HfApi"):
            with patch(
                "huggingface_hub.utils._http.get_session", return_value=mock_session
            ):
                with patch(
                    "huggingface_hub.utils._http.hf_raise_for_status",
                    side_effect=_http_error(429),
                ):
                    with caplog.at_level("WARNING", logger="gbcommon.uri.hf"):
                        with pytest.raises(ValueError, match="Could not resolve"):
                            uri.resolve_resource_group_id(
                                token="fake-token",
                                space_name="public",
                            )

        assert "RATE LIMIT" in caplog.text
        assert "list_resource_groups" in caplog.text
