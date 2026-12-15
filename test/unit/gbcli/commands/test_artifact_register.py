#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""CLI-level tests for `gb artifact register`, focused on the HuggingFace path.

The command decodes a `--uri` through the shared URI layer and treats
`--label`/`--repo` as the model name (the HF repo), distinct from
`--artifact-name` (the registry name). These tests mock every collaborator that
would touch infrastructure so the command's argument handling can be exercised in
isolation.
"""

import logging
from unittest.mock import MagicMock, PropertyMock, patch

import pytest
from click.testing import CliRunner

from gbcli.commands.command_artifact import cli
from gbcommon.types.deploymentconfig import DeploymentConfig

# These tests exercise a @reject_standalone command; patch is_standalone -> False.


def _runner_with_stderr():
    """A CliRunner whose result keeps stderr separate (click < 8.2 needs
    mix_stderr=False; 8.2 removed it and always separates)."""
    try:
        return CliRunner(mix_stderr=False)
    except TypeError:
        return CliRunner()


@pytest.fixture
def register_env():
    """Patch out infra collaborators and yield the mocked `register_artifact`.

    Returns the MagicMock standing in for `GBClient.Artifact.register_artifact`
    so tests can assert on the arguments the command derived.
    """
    with (
        patch.object(
            DeploymentConfig,
            "is_standalone",
            new_callable=PropertyMock,
            return_value=False,
        ),
        patch(
            "gbcli.commands.command_artifact.enforce_version_check",
            return_value=None,
        ),
        patch("gbcli.commands.command_artifact.get_user_token", return_value="tok"),
        patch(
            "gbcli.commands.command_artifact.validate_tags",
            return_value=["sys-official"],
        ),
        patch("gbcli.commands.command_artifact.GBClient") as gbclient,
    ):
        artifact_client = MagicMock()
        artifact_client.github_token = "tok"
        artifact_client.register_artifact.return_value = {
            "uuid": "uuid-1",
            "uri": "hf://huggingface.co/models/org/repo",
        }
        gbclient.Artifact.return_value = artifact_client
        yield artifact_client.register_artifact


def _invoke(args, stdin=""):
    runner = CliRunner()
    return runner.invoke(cli, ["register", *args], input=stdin, catch_exceptions=False)


def test_hf_uri_infers_store_type_org_and_label(register_env):
    """`--uri hf:///org/repo` (no -t) → type=model, no prompt."""
    result = _invoke(
        [
            "--uri",
            "hf:///ibm-granite/granite-4.2-3b",
            "--artifact-name",
            "granite-4.2-3b",
            "--certify-no-restrictions",
            "--tag",
            "sys-official",
        ]
    )
    assert result.exit_code == 0, result.output
    kwargs = register_env.call_args.kwargs
    assert kwargs["type"] == "model"
    assert kwargs["hf_organization"] == "ibm-granite"
    assert kwargs["label"] == "granite-4.2-3b"
    assert kwargs["artifact_name"] == "granite-4.2-3b"
    # The revision comes solely from the URI; when omitted it decodes to the
    # "main" default, which the CLI forwards as-is.
    assert kwargs["revision"] == "main"
    # No interactive prompt should have been shown.
    assert "Model table" not in result.output
    assert "Revision" not in result.output


def test_hf_uri_dataset(register_env):
    result = _invoke(
        [
            "--uri",
            "hf:///datasets/org/my-dataset",
            "--artifact-name",
            "my-dataset",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code == 0, result.output
    kwargs = register_env.call_args.kwargs
    assert kwargs["type"] == "dataset"
    assert kwargs["hf_organization"] == "org"
    assert kwargs["label"] == "my-dataset"
    assert "Dataset name" not in result.output
    assert "Table" not in result.output


def test_hf_uri_bucket(register_env):
    result = _invoke(
        [
            "--uri",
            "hf:///buckets/org/my-bucket",
            "--artifact-name",
            "my-bucket",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code == 0, result.output
    kwargs = register_env.call_args.kwargs
    assert kwargs["type"] == "bucket"
    assert kwargs["label"] == "my-bucket"
    # A bucket URI decodes revision to "", which the CLI normalizes to None so
    # the service defaults it to "main" (matching the --store hf -t bucket path)
    # rather than forwarding an empty string.
    assert kwargs["revision"] is None


def test_hf_uri_explicit_revision(register_env):
    result = _invoke(
        [
            "--uri",
            "hf:///org/repo/v1.2",
            "--artifact-name",
            "repo",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code == 0, result.output
    assert register_env.call_args.kwargs["revision"] == "v1.2"


def test_hf_dataset_uri_preserves_revision(register_env):
    """A revision in a dataset URI must survive the dataset type-handling block."""
    result = _invoke(
        [
            "--uri",
            "hf:///datasets/org/ds/v2",
            "--artifact-name",
            "ds",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code == 0, result.output
    kwargs = register_env.call_args.kwargs
    assert kwargs["type"] == "dataset"
    assert kwargs["revision"] == "v2"


# The type, org, repo and revision live in the hf:// URI; the flags that would
# otherwise supply them (--type, --hf-organization, --label/--repo, --revision)
# are rejected outright when a URI is given, whether or not they agree with it.
_URI_FLAG_REJECTED = "cannot be used with an hf:// URI"


@pytest.mark.parametrize(
    "extra_args",
    [
        pytest.param(["-t", "model"], id="type-mismatch"),
        pytest.param(["-t", "dataset"], id="type-matching"),
        pytest.param(["--hf-organization", "other-org"], id="org-mismatch"),
        pytest.param(["--hf-organization", "org"], id="org-matching"),
        pytest.param(["--repo", "other-repo"], id="repo-mismatch"),
        pytest.param(["--repo", "ds"], id="repo-matching"),
        pytest.param(["--revision", "v9"], id="revision-uri-has-none"),
    ],
)
def test_uri_flags_rejected(register_env, extra_args):
    """--type/--hf-organization/--repo/--revision are all rejected alongside a URI."""
    result = _invoke(
        [
            "--uri",
            "hf:///datasets/org/ds",
            "--artifact-name",
            "ds",
            "--certify-no-restrictions",
            *extra_args,
        ]
    )
    assert result.exit_code != 0
    assert _URI_FLAG_REJECTED in result.output
    register_env.assert_not_called()


def test_revision_flag_rejected_when_uri_has_revision(register_env):
    """--revision alongside a URI that also carries one is still a flag rejection."""
    result = _invoke(
        [
            "--uri",
            "hf:///org/repo/v1",
            "--revision",
            "v2",
            "--artifact-name",
            "repo",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code != 0
    assert _URI_FLAG_REJECTED in result.output
    register_env.assert_not_called()


def test_revision_flag_rejected_on_bucket_uri(register_env):
    """A bucket URI plus --revision is rejected by the same flag guard."""
    result = _invoke(
        [
            "--uri",
            "hf:///buckets/org/b",
            "--revision",
            "v1",
            "--artifact-name",
            "b",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code != 0
    assert _URI_FLAG_REJECTED in result.output
    register_env.assert_not_called()


def test_malformed_hf_uri_clean_error(register_env):
    """A malformed hf:// URI produces a clean CLI error, not a traceback."""
    result = _invoke(
        [
            "--uri",
            "hf:///onlyowner",
            "--artifact-name",
            "x",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code != 0
    assert "invalid artifact URI" in result.output
    register_env.assert_not_called()


def test_hf_uri_undefined_template_var_clean_error(register_env):
    """An unresolved template var in the URI raises RuntimeError in the URI
    layer's strict templating; it must still surface as a clean CLI error, not
    a traceback (a malformed template string raises ValueError; both are
    caught).

    The strict-template failure logs at ERROR; silence logging so those
    handlers don't write to CliRunner's captured stream after it is torn down.
    """
    logging.disable(logging.CRITICAL)
    try:
        result = _invoke(
            [
                "--uri",
                "hf:///org/{{missing}}",
                "--artifact-name",
                "x",
                "--certify-no-restrictions",
            ]
        )
    finally:
        logging.disable(logging.NOTSET)
    assert result.exit_code != 0
    assert "invalid artifact URI" in result.output
    register_env.assert_not_called()


def test_lh_uri_rejected(register_env):
    """lh:// URIs are rejected: Lakehouse storage has been removed."""
    result = _invoke(
        [
            "--uri",
            "lh://prod/ns/models/model_shared/my-model/v3",
            "--artifact-name",
            "my-model",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code != 0
    assert "no longer supported" in result.output
    register_env.assert_not_called()


def test_hf_space_uri_rejected(register_env):
    result = _invoke(
        [
            "--uri",
            "hf:///spaces/org/some-space",
            "--artifact-name",
            "x",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code != 0
    assert "'model', 'dataset', 'bucket'" in result.output
    register_env.assert_not_called()


def test_repo_is_a_synonym_for_label(register_env):
    """`--repo` binds the same value as `--label` (a true click synonym)."""
    result = _invoke(
        [
            "-t",
            "model",
            "--hf-organization",
            "org",
            "--repo",
            "a",
            "--artifact-name",
            "x",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code == 0, result.output
    assert register_env.call_args.kwargs["label"] == "a"


def test_hf_model_without_repo_is_ok(register_env):
    """`--store hf -t model` with no --repo succeeds; repo falls back in the service.

    The CLI leaves `label` unset (no prompt, no requirement for the HF store) and
    the service layer applies `repo_id = label or artifact_name`.
    """
    result = _invoke(
        [
            "-t",
            "model",
            "--hf-organization",
            "org",
            "--artifact-name",
            "x",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code == 0, result.output
    # No interactive "Model label" prompt on the HF path.
    assert "Model label" not in result.output


def test_hf_dataset_without_repo_is_ok(register_env):
    """HF dataset without --repo succeeds too (symmetric with model/bucket)."""
    result = _invoke(
        [
            "-t",
            "dataset",
            "--hf-organization",
            "org",
            "--artifact-name",
            "x",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code == 0, result.output
    assert "Dataset name" not in result.output


def test_hf_bucket_without_repo_is_ok(register_env):
    result = _invoke(
        [
            "-t",
            "bucket",
            "--hf-organization",
            "org",
            "--artifact-name",
            "x",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code == 0, result.output


def test_store_hf_still_accepted_with_warning(register_env):
    result = _invoke(
        [
            "--store",
            "hf",
            "-t",
            "model",
            "--hf-organization",
            "org",
            "--artifact-name",
            "x",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code == 0, result.output
    assert "--store is deprecated" in result.output
    register_env.assert_called_once()


def test_store_lh_rejected(register_env):
    result = _invoke(
        [
            "--store",
            "lh",
            "-t",
            "model",
            "--artifact-name",
            "x",
            "--certify-no-restrictions",
        ]
    )
    assert result.exit_code != 0
    assert "no longer supported" in result.output
    register_env.assert_not_called()


def test_no_origin_and_no_certify_prints_origin_message(register_env):
    """register shares push's origin requirement and message (#1024)."""
    result = _runner_with_stderr().invoke(
        cli,
        ["register", "--uri", "hf:///org/repo", "--artifact-name", "x"],
        catch_exceptions=False,
    )
    assert result.exit_code == 1, result.output
    # An error, so it goes to stderr like the other ❌ messages (#1028).
    assert "--certify-no-restrictions" in result.stderr
    assert "gb artifact register --help" in result.stderr
    assert "An artifact needs origin information" not in result.stdout
    register_env.assert_not_called()
