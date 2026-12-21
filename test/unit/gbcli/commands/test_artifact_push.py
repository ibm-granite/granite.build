#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

"""CLI-level tests for `gb artifact push`, focused on the `--uri` option.

`push` shares its `--uri` handling with `register` via `_resolve_uri`: the
identity flags (`--type`, `--hf-organization`, `--label`/`--repo`) are rejected
alongside a URI because the URI already encodes them. These tests mock every
collaborator that would touch infrastructure so the command's argument handling
is exercised in isolation.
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
def push_env():
    """Patch out infra collaborators and yield the mocked Artifact client.

    Returns the MagicMock standing in for `GBClient.Artifact(...)` so tests can
    assert on the arguments the command derived (esp. `push.call_args`).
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
        patch("gbcli.commands.command_artifact.origins_from_local", return_value=[]),
        # A non-enterprise org short-circuits resource-group resolution.
        patch(
            "gbcli.commands.command_artifact.is_enterprise_hf_org", return_value=False
        ),
        patch("gbcli.commands.command_artifact.GBClient") as gbclient,
    ):
        artifact_client = MagicMock()
        artifact_client.github_token = "tok"
        artifact_client.validate_origins.return_value = ["origin-1"]
        artifact_client.register_artifact.return_value = {"uuid": "uuid-1"}
        artifact_client.push.return_value = {"uuid": "uuid-1"}
        artifact_client.update_artifact.return_value = {
            "uuid": "uuid-1",
            "uri": "hf://huggingface.co/models/org/repo",
            "checksum": "",
            "status": "success",
        }
        gbclient.Artifact.return_value = artifact_client
        # Tokens must be truthy so the flow doesn't early-return.
        gbclient.Auth.return_value.hf_token.return_value = "hf-tok"
        yield artifact_client


def _invoke(tmp_path, args, stdin=""):
    runner = CliRunner()
    from_local = tmp_path / "artifact"
    from_local.mkdir(exist_ok=True)
    return runner.invoke(
        cli,
        [
            "push",
            "--from-local",
            str(from_local),
            "--certify-no-restrictions",
            "--yes",
            "--quiet",
            *args,
        ],
        input=stdin,
        catch_exceptions=False,
    )


# --- hf:// happy paths -----------------------------------------------------------


def test_hf_uri_infers_store_type_org_and_label(push_env, tmp_path):
    """`--uri hf:///org/repo` (no --store, no -t) → store=hf, type=model."""
    result = _invoke(
        tmp_path,
        [
            "--uri",
            "hf:///ibm-granite/granite-4.2-3b",
            "--artifact-name",
            "granite-4.2-3b",
        ],
    )
    assert result.exit_code == 0, result.output
    kwargs = push_env.push.call_args.kwargs
    args = push_env.push.call_args.args
    # push() takes type/label positionally: (from_local, type, label, artifact_name, ...).
    assert args[1] == "model"  # type
    assert args[2] == "granite-4.2-3b"  # label (repo)
    assert kwargs["hf_organization"] == "ibm-granite"


def test_hf_uri_dataset(push_env, tmp_path):
    result = _invoke(
        tmp_path,
        ["--uri", "hf:///datasets/org/my-dataset", "--artifact-name", "my-dataset"],
    )
    assert result.exit_code == 0, result.output
    args = push_env.push.call_args.args
    kwargs = push_env.push.call_args.kwargs
    assert args[1] == "dataset"
    assert kwargs["hf_organization"] == "org"


def test_hf_uri_bucket(push_env, tmp_path):
    result = _invoke(
        tmp_path,
        ["--uri", "hf:///buckets/org/my-bucket", "--artifact-name", "my-bucket"],
    )
    assert result.exit_code == 0, result.output
    args = push_env.push.call_args.args
    assert args[1] == "bucket"


def test_hf_dataset_uri_does_not_trip_label_guard(push_env, tmp_path):
    """A dataset URI sets label from the repo; the `and not uri` guard must not fire.

    Without the guard, line "The --label option is not valid for dataset
    artifacts" would falsely reject a URI-derived label.
    """
    result = _invoke(
        tmp_path,
        ["--uri", "hf:///datasets/org/ds", "--artifact-name", "ds"],
    )
    assert result.exit_code == 0, result.output
    assert "not valid for dataset" not in result.output
    push_env.push.assert_called_once()


def test_repo_synonym(push_env, tmp_path):
    """`--repo` binds the same value as `--label` on push too."""
    result = _invoke(
        tmp_path,
        [
            "-t",
            "model",
            "--hf-organization",
            "org",
            "--repo",
            "a",
            "--artifact-name",
            "x",
        ],
    )
    assert result.exit_code == 0, result.output
    assert push_env.push.call_args.args[2] == "a"  # label


# --- hf:// rejections ------------------------------------------------------------


def test_lh_uri_rejected(push_env, tmp_path):
    """lh:// URIs are rejected: Lakehouse storage has been removed."""
    result = _invoke(
        tmp_path,
        ["--uri", "lh://prod/ns/models/model_shared/m/v1", "--artifact-name", "m"],
    )
    assert result.exit_code != 0
    assert "no longer supported" in result.output
    push_env.push.assert_not_called()


_URI_FLAG_REJECTED = "cannot be used with an hf:// URI"


@pytest.mark.parametrize(
    "extra_args",
    [
        pytest.param(["-t", "model"], id="type"),
        pytest.param(["--hf-organization", "other-org"], id="org"),
        pytest.param(["--repo", "other-repo"], id="repo"),
    ],
)
def test_uri_flags_rejected(push_env, tmp_path, extra_args):
    """--type/--hf-organization/--repo are rejected alongside an hf:// URI.

    push has no --revision flag, so (unlike register) it is not parametrized here.
    """
    result = _invoke(
        tmp_path,
        ["--uri", "hf:///datasets/org/ds", "--artifact-name", "ds", *extra_args],
    )
    assert result.exit_code != 0
    assert _URI_FLAG_REJECTED in result.output
    push_env.push.assert_not_called()


def test_malformed_hf_uri_clean_error(push_env, tmp_path):
    result = _invoke(tmp_path, ["--uri", "hf:///onlyowner", "--artifact-name", "x"])
    assert result.exit_code != 0
    assert "invalid artifact URI" in result.output
    push_env.push.assert_not_called()


def test_hf_uri_undefined_template_var_clean_error(push_env, tmp_path):
    """An unresolved template var surfaces as a clean CLI error, not a traceback."""
    logging.disable(logging.CRITICAL)
    try:
        result = _invoke(
            tmp_path, ["--uri", "hf:///org/{{missing}}", "--artifact-name", "x"]
        )
    finally:
        logging.disable(logging.NOTSET)
    assert result.exit_code != 0
    assert "invalid artifact URI" in result.output
    push_env.push.assert_not_called()


def test_hf_space_uri_rejected(push_env, tmp_path):
    """`hf:///spaces/...` decodes to type=space, rejected by the type-compat guard."""
    result = _invoke(
        tmp_path, ["--uri", "hf:///spaces/org/some-space", "--artifact-name", "x"]
    )
    assert result.exit_code != 0
    assert "'model', 'dataset', 'bucket'" in result.output
    push_env.push.assert_not_called()


# --- backward compatibility ------------------------------------------------------


def test_plain_hf_model_push_unchanged(push_env, tmp_path):
    """No --uri, plain -t model still pushes as before."""
    result = _invoke(
        tmp_path,
        [
            "-t",
            "model",
            "--hf-organization",
            "org",
            "--artifact-name",
            "x",
        ],
    )
    assert result.exit_code == 0, result.output
    assert push_env.push.call_args.args[1] == "model"


def test_missing_type_without_uri_errors(push_env, tmp_path):
    """No --uri and no -t → the relaxed 'type or uri required' error."""
    result = _invoke(tmp_path, ["--artifact-name", "x"])
    assert result.exit_code != 0
    assert "Artifact type or artifact uri is required" in result.output
    push_env.push.assert_not_called()


# --- origin requirement ------------------------------------------------------------


def test_no_origin_and_no_certify_prints_origin_message(push_env, tmp_path):
    """Neither --origin/--origin-list nor --certify-no-restrictions (and no origin
    file) → the origin message, exit 1, nothing pushed."""
    from_local = tmp_path / "artifact"
    from_local.mkdir()
    result = _runner_with_stderr().invoke(
        cli,
        [
            "push",
            "--from-local",
            str(from_local),
            "-t",
            "model",
            "--artifact-name",
            "x",
        ],
        catch_exceptions=False,
    )
    assert result.exit_code == 1, result.output
    # An error, so it goes to stderr like the other ❌ messages (#1028).
    assert "--certify-no-restrictions" in result.stderr
    assert "--origin or --origin-list" in result.stderr
    assert "https://github.com/ibm-granite/granite.build/discussions" in result.stderr
    assert "An artifact needs origin information" not in result.stdout
    push_env.push.assert_not_called()


def test_origin_message_has_no_internal_references():
    """The message is shown to every user, so it must not point at internal channels
    or at a model list the docs don't have (#1024)."""
    from gbcli.utils.gbconstants import ORIGIN_CERTIFY_MESSAGE

    text = ORIGIN_CERTIFY_MESSAGE.lower()
    for stale in ("#llm-dot-build-users", "new requirement", "list of both"):
        assert stale not in text
    # It's shared by push and register, so it names both.
    assert "gb artifact push --help" in ORIGIN_CERTIFY_MESSAGE
    assert "gb artifact register --help" in ORIGIN_CERTIFY_MESSAGE


# The help-text tests below cover both push and register (the options are shared);
# register's own origin-message test is in test_artifact_register.py.


def _option_help(command, name):
    """An option's raw help string, unaffected by Click's line wrapping."""
    return {p.name: p.help for p in cli.commands[command].params}[name]


@pytest.mark.parametrize("command", ["push", "register"])
@pytest.mark.parametrize("option", ["origin", "certify_no_restrictions"])
def test_origin_help_has_no_stale_wording(command, option):
    """`--origin`/`--certify-no-restrictions` help drops the "new requirement" and
    "restricted license" wording and the "use keep" typo (#1024)."""
    text = _option_help(command, option)
    for stale in ("new requirement", "use keep", "restricted license"):
        assert stale not in text.lower()


def test_origin_help_matches_across_commands():
    """push and register describe the options the same way; only push (which reads
    --from-local) describes the origin file."""
    # push's adds a sentence about the origin file, which only push reads.
    assert _option_help("push", "certify_no_restrictions").startswith(
        _option_help("register", "certify_no_restrictions")
    )
    push_origin = _option_help("push", "origin")
    register_origin = _option_help("register", "origin")
    assert "origin file" in _option_help("push", "certify_no_restrictions")
    assert "origin file" not in _option_help("register", "certify_no_restrictions")
    assert push_origin.startswith(register_origin)
    assert "artifact.origin" in push_origin
    assert "origin file" not in register_origin


def _origin_file_callback_args(certify_no_restrictions):
    """The callback args validate_origins passes when push finds an origin file."""
    from gbcli.services import service_artifact

    uri = "hf://huggingface.co/models/org/base"
    events = []
    with patch.object(
        service_artifact,
        "artifact_list",
        return_value=[{"uuid": "uuid-base", "uri": uri}],
    ):
        result = service_artifact.validate_origins(
            github_token="tok",
            artifact_name="x",
            local_origins=[{"artifact_id": "uuid-base", "artifact_uri": uri}],
            origin=(),
            origin_list=None,
            certify_no_restrictions=certify_no_restrictions,
            callback=lambda **kw: events.append(kw),
        )
    # The origin file is used either way.
    assert result == [uri]
    (event,) = [e for e in events if e["callback_event"] == "origin-file"]
    return event["callback_args"]


def test_origin_file_notice_has_no_banner():
    """The notice shown when push finds an origin file drops the "New Requirement"
    banner and still names the artifact it will use (#1024)."""
    args = _origin_file_callback_args(certify_no_restrictions=False)
    assert "new requirement" not in args["reason"].lower()
    assert "uuid-base" in args["reason"]
    assert "warning" not in args


def test_origin_file_with_certify_warns():
    """--certify-no-restrictions with an origin file isn't rejected (unlike with
    --origin), so the notice says both are recorded (#1028)."""
    args = _origin_file_callback_args(certify_no_restrictions=True)
    assert "uuid-base" in args["reason"]
    assert "--certify-no-restrictions was also given" in args["warning"]
    assert "artifact.origin" in args["warning"]


# --- deprecated flags --------------------------------------------------------------


def test_store_hf_still_accepted_with_warning(push_env, tmp_path):
    """`--store hf` (required before HF became the only store) keeps working."""
    result = _invoke(
        tmp_path,
        [
            "--store",
            "hf",
            "-t",
            "dataset",
            "--hf-organization",
            "org",
            "--artifact-name",
            "x",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "--store is deprecated" in result.output
    push_env.push.assert_called_once()


def test_store_lh_rejected(push_env, tmp_path):
    result = _invoke(tmp_path, ["--store", "lh", "-t", "model", "--artifact-name", "x"])
    assert result.exit_code != 0
    assert "no longer supported" in result.output
    push_env.push.assert_not_called()


def test_calculate_checksum_is_a_warned_no_op(push_env, tmp_path):
    result = _invoke(
        tmp_path,
        [
            "--calculate-checksum",
            "-t",
            "model",
            "--hf-organization",
            "org",
            "--artifact-name",
            "x",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "--calculate-checksum is deprecated" in result.output
    push_env.push.assert_called_once()


@pytest.mark.parametrize("artifact_type", ["dataset", "bucket"])
def test_label_rejected_where_upload_uses_artifact_name(
    push_env, tmp_path, artifact_type
):
    """The upload targets --artifact-name; a different --label would register another repo."""
    result = _invoke(
        tmp_path,
        ["-t", artifact_type, "--label", "other", "--artifact-name", "x"],
    )
    assert result.exit_code != 0
    assert "--label option is not valid" in result.output
    push_env.push.assert_not_called()


# --- --retry ---------------------------------------------------------------------


def _retry_args(*extra):
    return ["-t", "model", "--hf-organization", "org", "--artifact-name", "x", *extra]


def _statuses(client):
    return [c.kwargs["status"] for c in client.update_artifact.call_args_list]


def test_retry_reuses_failed_registration(push_env, tmp_path):
    push_env.find_retryable_hf_artifact.return_value = {
        "uuid": "old-1",
        "status": "failed",
    }
    result = _invoke(tmp_path, _retry_args("--retry"))
    assert result.exit_code == 0, result.output
    push_env.register_artifact.assert_not_called()
    push_env.validate_origins.assert_not_called()
    push_env.find_retryable_hf_artifact.assert_called_once_with(
        artifact_name="x", type="model", label="x", space=None, hf_organization="org"
    )
    push_env.push.assert_called_once()
    # Re-claimed as pending before the upload, then success.
    assert _statuses(push_env) == ["pending", "success"]
    ids = {c.kwargs["artifact_id"] for c in push_env.update_artifact.call_args_list}
    assert ids == {"old-1"}


def test_retry_of_pending_registration_still_claims(push_env, tmp_path):
    """The no-op claim gets the server's write-access check before the upload."""
    push_env.find_retryable_hf_artifact.return_value = {
        "uuid": "old-1",
        "status": "pending",
    }
    result = _invoke(tmp_path, _retry_args("--retry"))
    assert result.exit_code == 0, result.output
    assert _statuses(push_env) == ["pending", "success"]


def test_retry_refused_claim_uploads_nothing(push_env, tmp_path):
    push_env.find_retryable_hf_artifact.return_value = {
        "uuid": "old-1",
        "status": "failed",
    }
    push_env.update_artifact.side_effect = ValueError(
        "Artifact status cannot change from success to pending"
    )
    result = _invoke(tmp_path, _retry_args("--retry"))
    assert result.exit_code == 1
    push_env.push.assert_not_called()
    # Not marked failed: the row was never claimed.
    assert _statuses(push_env) == ["pending"]


def test_retry_without_reusable_registration_fails(push_env, tmp_path):
    from gbcli.services.service_artifact import ArtifactRetryError

    push_env.find_retryable_hf_artifact.side_effect = ArtifactRetryError(
        "already pushed successfully; --retry does not overwrite it."
    )
    result = _invoke(tmp_path, _retry_args("--retry"))
    assert result.exit_code == 1
    assert "does not overwrite" in result.output
    push_env.push.assert_not_called()
    push_env.update_artifact.assert_not_called()


def test_retry_upload_failure_marks_failed_again(push_env, tmp_path):
    push_env.find_retryable_hf_artifact.return_value = {
        "uuid": "old-1",
        "status": "failed",
    }
    push_env.push.side_effect = RuntimeError("HF down")
    result = _invoke(tmp_path, _retry_args("--retry"))
    assert result.exit_code == 1
    assert _statuses(push_env) == ["pending", "failed"]


def test_uri_conflict_without_retry_hints_at_retry(push_env, tmp_path):
    from gbcli.services.service_artifact import ArtifactRegistrationConflict

    push_env.register_artifact.side_effect = ArtifactRegistrationConflict(
        "409: There is already an artifact with the uri hf://... in space s!"
    )
    result = _invoke(tmp_path, _retry_args())
    assert result.exit_code == 1
    assert "--retry" in result.output
    push_env.push.assert_not_called()


def test_other_error_mentioning_409_does_not_hint_at_retry(push_env, tmp_path):
    push_env.register_artifact.side_effect = ValueError(
        "gbserver returned error for url: https://gb.example/hf/model-409. 400: bad"
    )
    result = _invoke(tmp_path, _retry_args())
    assert result.exit_code == 1
    assert "--retry" not in result.output


def test_refused_failed_update_warns_and_exits_1(push_env, tmp_path):
    """A row already marked success refuses `failed`; the CLI reports it, no traceback."""
    push_env.push.side_effect = RuntimeError("HF down")
    push_env.update_artifact.side_effect = ValueError(
        "Artifact status cannot change from success to failed"
    )
    result = _invoke(tmp_path, _retry_args())
    assert result.exit_code == 1
    assert "could not mark artifact uuid-1 failed" in result.output
    assert "gb artifact describe uuid-1" in result.output
