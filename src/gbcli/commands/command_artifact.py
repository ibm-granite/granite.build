# SPDX-License-Identifier: Apache-2.0

import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import click
from tqdm import tqdm

from gbcli.client.client import GBClient
from gbcli.commands.command_auth import execute_with_spinner, str_exc_chain
from gbcli.commands.common_options import (
    common_options,
    enforce_version_check,
    reject_standalone,
)
from gbcli.services.service_artifact import (
    ArtifactRegistrationConflict,
    ArtifactRetryError,
    ArtifactURIError,
    lookup_hf_resource_group_id,
)
from gbcli.utils.context import cli_config
from gbcli.utils.gbconstants import (
    ARTIFACT_LIST_HEADERS,
    CLIPBOARD_CHAR,
    ORIGIN_CERTIFY_MESSAGE,
    PROJECT_NAME,
    hf_token,
)
from gbcli.utils.gbcredentials import get_user_token
from gbcli.utils.spaceutil import resolve_space
from gbcli.utils.utils import (
    combine_tags,
    get_artifact_uuid,
    humanize_iso_date,
    is_valid_checksum,
    is_valid_name,
    origins_from_local,
    parse_artifact_identifier,
    parse_build_identifier,
    render_plain,
    render_pretty,
    validate_tags,
)
from gbcommon.uri.uri import LH_NO_LONGER_SUPPORTED, URI, UnknownURIScheme
from gbcommon.utils.hf_utils import (
    convert_hf_uri_to_url,
    is_enterprise_hf_org,
)

logger = logging.getLogger(__name__)


def _reject_resource_group_for_non_enterprise(exit_fn, org: str) -> None:
    """Reject ``--resource-group-id`` when ``org`` is not an HF Enterprise org.

    Resource groups exist only in HF Enterprise organizations, so pinning one
    for an individual user namespace or a plain community org cannot mean
    anything. Shared by ``artifact push`` and ``artifact register`` so the
    two user-facing messages cannot drift. Worded for the CLI flag; the
    server-side build.yaml equivalent is
    :func:`gbserver.spaces.hf_push_config._non_enterprise_rg_error`.

    Args:
        exit_fn: The command's exit callable (``sys.exit`` or ``ctx.exit``).
        org: The HuggingFace organization the id was pinned for.
    """
    click.echo(
        f"❌ --resource-group-id was given for HuggingFace organization "
        f"'{org}', but '{org}' is not an HF Enterprise organization. "
        f"Resource groups apply only to Enterprise organizations. Drop "
        f"--resource-group-id, or configure '{org}' as an enterprise "
        f"organization.",
        err=True,
    )
    exit_fn(1)


@dataclass
class ResolvedURI:
    """The identity fields decoded from an artifact ``--uri``.

    ``_resolve_uri`` turns an ``hf://`` URI into this flat set of values so each
    command can unpack the subset it has flags for.
    """

    type: str
    hf_organization: str | None
    label: str | None
    revision: str | None


def _resolve_uri(
    ctx,
    uri: str,
    *,
    type: str | None,
    hf_organization: str | None,
    label: str | None,
    revision: str | None,
    hf_conflict_msg: str,
) -> ResolvedURI:
    """Decode an artifact ``--uri`` into its identity fields.

    ``--uri`` is syntactic sugar: the store is inferred from the scheme
    (``hf://``) and the identity is encoded in the URI, so the individual flags
    that would otherwise supply those are redundant and are rejected outright.
    Shared by ``artifact push`` and ``artifact register`` so the parsing and
    mutual-exclusivity rules cannot drift between them.

    The two commands pass different ``hf_conflict_msg`` strings because they do
    not expose the same flags; those absent options are passed as ``None`` here
    so they can never trigger a conflict.

    Args:
        ctx: The Click context (for ``exit``).
        uri: The ``hf://`` URI.
        type, hf_organization, label, revision: The current values of the
            individual flags; any truthy one conflicts with a URI.
        hf_conflict_msg: Error shown when an hf:// URI is combined with an
            identity flag; names only the calling command's flags.

    Returns:
        A :class:`ResolvedURI` with the decoded values.
    """
    # Parse once: the store is the URI scheme, the identity comes from
    # get_metadata(). get_metadata() is inside the try because HfURI validates
    # lazily there; a bad URI surfaces as ValueError/RuntimeError, not a traceback.
    try:
        uri_obj = URI.get_uri(uri)
        store = uri_obj.uri.scheme
        metadata = uri_obj.get_metadata()
    except (ValueError, RuntimeError, UnknownURIScheme) as e:
        click.echo(f"❌ Error: invalid artifact URI '{uri}': {e}", err=True)
        ctx.exit(1)
    if store != "hf":
        click.echo(
            f"❌ Error: unsupported artifact URI scheme '{store}' in '{uri}'; "
            "expected an hf:// URI.",
            err=True,
        )
        ctx.exit(1)

    # type/owner/repo/revision come from the URI, so the flags that would
    # supply them are rejected.
    if type or hf_organization or label or revision:
        click.echo(hf_conflict_msg, err=True)
        ctx.exit(1)

    type = str(metadata["hf_type"])
    hf_organization = metadata["owner"]
    label = metadata["repo"]
    # Buckets decode to revision ""; None lets the service default to "main".
    revision = metadata["revision"] or None

    return ResolvedURI(
        type=type,
        hf_organization=hf_organization,
        label=label,
        revision=revision,
    )


# Artifact types the HuggingFace store accepts.
_HF_ALLOWED_TYPES = ("model", "dataset", "bucket")


def _validate_hf_type(ctx, type: str | None) -> None:
    """Reject an artifact ``type`` HuggingFace does not accept.

    ``-t`` is already limited by its ``click.Choice``; this catches a type decoded
    from ``--uri`` (``hf:///spaces/...`` decodes to ``space``). Shared by ``push``
    and ``register``.
    """
    if type not in _HF_ALLOWED_TYPES:
        allowed_str = ", ".join(f"'{t}'" for t in _HF_ALLOWED_TYPES)
        click.echo(
            f"❌ Error: HuggingFace artifacts must be one of types {allowed_str}. "
            f"Got type '{type}'.",
            err=True,
        )
        ctx.exit(1)


def _deprecated_store_option(f):
    """``--store``: kept so existing ``--store hf`` invocations keep working."""
    return click.option(
        "--store",
        type=click.Choice(["hf", "lh"], case_sensitive=True),
        default=None,
        hidden=True,
        help="Deprecated: HuggingFace is the only artifact store.",
    )(f)


def _check_deprecated_store(ctx, store: str | None) -> None:
    """Warn on ``--store hf``; reject ``--store lh`` (Lakehouse was removed)."""
    if store == "lh":
        click.echo(f"❌ Error: --store lh: {LH_NO_LONGER_SUPPORTED}.", err=True)
        ctx.exit(1)
    if store == "hf":
        click.echo(
            "⚠️ Warning: --store is deprecated and can be omitted; HuggingFace is "
            "the only artifact store.",
            err=True,
        )


@click.group("artifact")
@click.pass_context
def cli(ctx):
    """Work with artifacts"""
    # The group itself is not standalone-guarded: gbserver-backed metadata commands
    # (list, describe, checksum, archive, unarchive, update) work in standalone mode.
    # Subcommands that depend on HuggingFace (push, register, download) are
    # guarded individually with @reject_standalone below.
    #
    # Unlike the secret/admin/template/step/model groups (guarded once at the group level),
    # artifact is deliberately guarded per-subcommand because only *some* of its commands
    # need cloud services. Accepted tradeoff: a new cloud-dependent artifact subcommand
    # must remember its own @reject_standalone -- there is no group-level safety net.
    ctx.ensure_object(dict)  # Ensures `ctx.obj` is a dictionary


def _warn_ignored_by_retry(**given) -> None:
    """Warn that registration-only options are ignored by ``push --retry``.

    Args:
        **given: Option values keyed by name (``origins`` covers --origin and
            --origin-list); truthy ones are named in the warning.
    """
    flags = {
        "description": "--description",
        "tags": "--tag/--tags",
        "origins": "--origin/--origin-list",
        "certify_no_restrictions": "--certify-no-restrictions",
    }
    ignored = [flags[name] for name, value in given.items() if value]
    if ignored:
        click.echo(
            f"⚠️ Warning: --retry reuses the existing registration; "
            f"{', '.join(ignored)} ignored.",
            err=True,
        )


def _claim_retry_registration(
    artifact_client, update_artifact_status, *, step: str, quiet: bool, **lookup
) -> str:
    """Find the registration ``push --retry`` reuses and claim it as pending.

    Args:
        artifact_client: The ``GBClient.Artifact``.
        update_artifact_status: ``push``'s status updater.
        step: Progress prefix, e.g. ``(3/5)``.
        quiet: Suppress progress output.
        **lookup: ``find_retryable_hf_artifact`` arguments.

    Returns:
        The registration's uuid.

    Raises:
        ArtifactRetryError: No registration may be reused.
        ValueError: The server refused the claim.
    """
    if not quiet:
        click.echo(f"{step} Looking up the registration to retry.")
    existing = artifact_client.find_retryable_hf_artifact(**lookup)
    # Claim before uploading, even when already pending (a no-op): the server
    # refuses non-owners and a row that has since succeeded, so a refused retry
    # uploads nothing. The claim is not exclusive.
    update_artifact_status(existing["uuid"], "pending")
    if not quiet:
        click.echo(
            f"\nReusing registration {existing['uuid']} (was '{existing['status']}')"
        )
    return existing["uuid"]


def _register_pending(artifact_client, *, step: str, quiet: bool, **register) -> str:
    """Register the artifact as pending before its upload.

    Args:
        artifact_client: The ``GBClient.Artifact``.
        step: Progress prefix, e.g. ``(3/5)``.
        quiet: Suppress progress output and the spinner.
        **register: ``register_artifact`` arguments.

    Returns:
        The new registration's uuid.

    Raises:
        ArtifactRegistrationConflict: The URI is already registered in the space.
    """
    if not quiet:
        click.echo(f"{step} Registering the artifact with status 'pending'.")
    response = (
        artifact_client.register_artifact(**register)
        if quiet
        else execute_with_spinner(artifact_client.register_artifact, **register)
    )
    if not quiet:
        click.echo(f"\nArtifact registered successfully with uuid {response['uuid']}")
    return response["uuid"]


@cli.command()
@click.pass_context
@reject_standalone
@click.option(
    "--from-local",
    required=True,
    help="Path to the local directory with the artifact content.",
)
@click.option(
    "--format",
    default="simple",
    type=click.Choice(["simple", "json"], case_sensitive=True),
    help="Response format: simple (default), json",
)
@click.option("--artifact-name", required=True, help="Artifact name to be registered.")
@click.option(
    "--uri",
    help="HuggingFace (hf://) URI of the artifact destination. The store is inferred from the scheme. The URI also encodes the artifact's identity, so --type, --hf-organization and --label/--repo cannot be combined with it -- put them in the URI (hf:///[type/]owner/repo).",
)
@click.option(
    "--label",
    "--repo",
    "label",
    help="Label for the artifact, aka --repo. If not provided, the artifact name will be used as the label. For a HuggingFace artifact it is the 'repo' portion of the owner/repo id.",
)
@click.option(
    "-t",
    "--type",
    type=click.Choice(["model", "dataset", "bucket"], case_sensitive=True),
    help="Artifact type to be saved. Options: model, dataset, bucket",
)
@click.option(
    "--description",
    default="",
    help="Artifact description. Set a description for the artifact. This can be used to provide additional context or details. If the text contains spaces, enclose it in quotes.",
)
@click.option(
    "--tag",
    multiple=True,
    help="Single tag name or comma-separated list of tag names. Tag names can only contain alphanumeric characters, underscores, and hyphens.",
)
@click.option(
    "--tags", help="Comma-separated list of tag names. For example: 'tagA, tagB'."
)
@click.option("--space", help="Space name. Defaults to the current default space.")
@click.option(
    "--origin",
    multiple=True,
    help="""A registered artifact this one was created from, as a UUID or URI. Repeat the option for several. Recorded as the artifact's lineage, so use of models with restricted use can be tracked. Push also looks for an origin file: 'artifact.origin' in a --from-local directory (written by 'gb artifact download'), or '<file>.origin' next to a single file. A file it finds is used unless --origin or --origin-list is given, and push asks before going on unless --yes is given.""",
)
@click.option(
    "--origin-list",
    help="Take a text file (one line per entry) that lists artifact uuid/uri, instead of --origin options.",
)
@click.option(
    "--certify-no-restrictions",
    is_flag=True,
    default=False,
    help="If --origin is not provided, use this option to certify that the artifact to be uploaded was not created using a model with restricted use. Your certification information is recorded. If push finds an origin file, that origin is recorded too, and push says so.",
)
@click.option(
    "--yes",
    is_flag=True,
    default=False,
    help="If --yes is provided, origin file will be used if is present in the local path.",
)
@click.option(
    "--hf-organization",
    default=None,
    help="HuggingFace organization. Overrides the environment default.",
)
@click.option(
    "--resource-group-id",
    default=None,
    help="Resource group ID. If omitted, resolved from the GB space name via the HF Enterprise API.",
)
@click.option(
    "--public",
    is_flag=True,
    default=False,
    help="Make the HuggingFace repository public (default is private).",
)
@click.option(
    "--retry",
    is_flag=True,
    default=False,
    help="Retry a manual push whose upload did not complete: reuse its registration (pending, failed or cancelled; yours or in a space you administer) and mark it success after the upload. Never overwrites a successful artifact or reuses a build's outputs. Description, tags and origins stay as registered.",
)
@_deprecated_store_option
@click.option(
    "--calculate-checksum",
    is_flag=True,
    default=False,
    hidden=True,
    help="Deprecated: has no effect.",
)
@common_options
def push(
    ctx,
    from_local: str,
    format: str,
    artifact_name: str,
    uri: str,
    label: str,
    type: str,
    description: str,
    tag: tuple,
    tags: str,
    space: str,
    origin: tuple,
    origin_list: str,
    certify_no_restrictions: bool,
    yes: bool,
    hf_organization: str,
    resource_group_id: str,
    public: bool,
    retry: bool,
    store: str | None,
    calculate_checksum: bool,
    skip_version_check: bool,
    quiet: bool,
):
    """A directory (for a model, dataset, or bucket) is uploaded to HuggingFace and registered."""
    _check_deprecated_store(ctx, store)
    if calculate_checksum:
        click.echo(
            "⚠️ Warning: --calculate-checksum is deprecated and has no effect.",
            err=True,
        )

    # --uri is syntactic sugar: _resolve_uri decodes the identity.
    if uri:
        resolved = _resolve_uri(
            ctx,
            uri,
            type=type,
            hf_organization=hf_organization,
            label=label,
            revision=None,
            hf_conflict_msg=(
                "❌ Error: --type, --hf-organization and --label/--repo cannot be "
                "used with an hf:// URI; encode them in the URI itself "
                "(hf:///[type/]owner/repo)."
            ),
        )
        type = resolved.type
        hf_organization = resolved.hf_organization
        label = resolved.label

    if not uri and not type:
        click.echo(
            f"❌ Artifact type or artifact uri is required. Please try again.",
            err=True,
        )
        ctx.exit(1)

    # For HuggingFace, default is private unless --public flag is used
    private = not public

    _validate_hf_type(ctx, type)

    enforce_version_check(ctx, skip_version_check)

    if not from_local or not artifact_name:
        click.echo(
            "Error: Both --from-local and --artifact-name parameters are required.",
            err=True,
        )
        ctx.exit(1)  # Exit with a non-zero status

    # `and not uri`: with a URI, type/label are URI-derived (a conflicting flag
    # was already rejected in _resolve_uri); only user-supplied combos are wrong.
    # The upload goes to the --artifact-name repo, so a different --label would
    # register a repo that was never pushed.
    if type in ("dataset", "bucket") and label and not uri:
        click.echo(
            f"❌ The --label option is not valid for {type} artifacts. Please try again without the --label option.",
            err=True,
        )
        ctx.exit(1)

    # Check artifact name formatting
    name_valid, name_invalid_chars = is_valid_name(artifact_name, "artifact_name")
    if not name_valid:
        click.echo(
            f"❌ Artifact name contains invalid characters: {name_invalid_chars} Please try again.",
            err=True,
        )
        ctx.exit(1)

    if format == "json":
        quiet = True

    if label:
        label_valid, label_invalid_chars = is_valid_name(label, "label_name")
        if not label_valid:
            click.echo(
                f"❌ Label contains invalid characters: {label_invalid_chars} Please try again.",
                err=True,
            )
            ctx.exit(1)

    label = artifact_name if label is None else label

    artifact_client = GBClient.Artifact(get_user_token())

    def echo_callback(callback_event: str, callback_args: Dict):
        match callback_event:
            case "error":
                reason = callback_args.get("reason", "")
                click.echo(
                    f"\n❌ Artifact push can't be executed at this moment... Reason: {reason}",
                    err=True,
                )
                sys.exit(1)  # Exit with a non-zero status
            case "warning":
                reason = callback_args.get("reason", "")
                if not quiet:
                    click.echo(f"\n⚠️ Warning: {reason}", err=True)
                sys.exit(1)  # Exit with a non-zero status
            case "origin-file" | "remove-empty-values":
                reason = callback_args.get("reason", "")
                click.echo(f"\n{reason}")
                if callback_args.get("warning"):
                    click.echo(f"⚠️ Warning: {callback_args['warning']}", err=True)
                if yes == False:
                    if (
                        click.confirm(
                            "Do you want to proceed",
                            default=False,
                        )
                        == False
                    ):
                        sys.exit(1)  # Exit with a non-zero status
            case _:
                pass  # Ignore unknown events

    def update_artifact_status(artifact_id, status):
        artifact = (
            artifact_client.update_artifact(
                artifact_id=artifact_id,
                status=status,
                isUpdate=False,
                callback=echo_callback,
            )
            if quiet
            else execute_with_spinner(
                artifact_client.update_artifact,
                artifact_id=artifact_id,
                status=status,
                isUpdate=False,
                callback=echo_callback,
            )
        )
        return artifact

    artifact_id = None

    def handle_push_exception(artifact_id):
        if artifact_id:
            if not quiet:
                click.echo(f"Updating artifact status")
            # Best effort: the server refuses this once the row is success (a
            # concurrent push won, or our success landed but its reply was lost).
            try:
                update_artifact_status(artifact_id, "failed")
            except Exception as e:
                click.echo(
                    f"⚠️ Warning: could not mark artifact {artifact_id} failed: {e}. "
                    f"Check it with `gb artifact describe {artifact_id}`.",
                    err=True,
                )

    if retry and not quiet:
        _warn_ignored_by_retry(
            description=description,
            tags=tag or tags,
            origins=origin or origin_list,
            certify_no_restrictions=certify_no_restrictions,
        )

    try:
        total_steps = 5

        normalized_tags = []
        if not retry and (bool(tag) or bool(tags)):

            normalized_tags = validate_tags(
                artifact_client.github_token,
                space=space,
                tags_as_tuple=tag,
                tags_str=tags,
                callback=echo_callback,
            )

            if normalized_tags == None or len(normalized_tags) == 0:
                click.echo(f"❌ Given tag/tags are not correct", err=True)
                sys.exit(1)  # Exit with a non-zero status

        normalized_origins = []
        local_origins = [] if retry else origins_from_local(from_local)
        if not quiet:
            step = "Keeping the registered origins." if retry else "Validating origins."
            click.echo(f"(1/{total_steps}) {step}")

        if retry:
            pass  # The reused registration keeps its origins.
        elif bool(local_origins) or bool(origin) or bool(origin_list):
            normalized_origins = artifact_client.validate_origins(
                artifact_name=artifact_name,
                local_origins=local_origins,
                origin=origin,
                origin_list=origin_list,
                certify_no_restrictions=certify_no_restrictions,
                callback=echo_callback,
            )

            if normalized_origins == None or len(normalized_origins) == 0:
                click.echo(f"❌ Given origin/origin-list are not correct", err=True)
                sys.exit(1)  # Exit with a non-zero status

        elif not certify_no_restrictions:
            click.echo(ORIGIN_CERTIFY_MESSAGE, err=True)
            sys.exit(1)  # Exit with a non-zero status

        # Initialize tokens
        hf_token = None
        revision = None

        # === HuggingFace setup ===
        if not quiet:
            click.echo(f"(2/{total_steps}) Obtaining HuggingFace token.")
        hf_token = GBClient.Auth().hf_token()
        if not hf_token:
            click.echo(
                "❌ HuggingFace authentication failed. Please check your HuggingFace credentials and try again.",
                err=True,
            )
            return
        if not quiet:
            click.echo(f"HuggingFace token obtained successfully!")

        # Resource groups exist only in HF Enterprise organizations, so a
        # non-Enterprise org (an individual user namespace or a plain
        # community org) skips resolution entirely — and rejects a pinned id,
        # which cannot mean anything there.
        org = hf_organization or (cli_config().huggingface.organization or "")
        hf_is_enterprise = is_enterprise_hf_org(
            org, cli_config().huggingface.enterprise_organizations
        )
        if resource_group_id and not hf_is_enterprise:
            _reject_resource_group_for_non_enterprise(sys.exit, org)

        # Resolve resource group id from the GB space only when the user did
        # NOT pass --resource-group-id. An explicit id is used verbatim and is
        # never reflected back into the cached space table (the user may be
        # targeting a group other than the space's default).
        if hf_is_enterprise and not resource_group_id:

            # Resolve the space from the local cache (populated by
            # `space list --all --refresh`) to read its cached default
            # resource group id. Use a non-fatal callback here: if the space
            # can't be resolved locally (e.g. no profile yet on a fresh CLI),
            # we must NOT exit — we fall through to the server-side lookup
            # below with the raw --space value, which works without a cache.
            def _quiet_resolve_callback(callback_event: str, callback_args: Dict):
                pass

            global_space = resolve_space(
                artifact_client.github_token,
                space,
                callback=_quiet_resolve_callback,
            )
            resolved_space_name = space
            if global_space is not None:
                resolved_space_name = global_space.get("name") or resolved_space_name
                cached_rg_id = global_space.get("hf_default_resource_group_id")
                # resolve_space() fills unresolvable profile spaces with the
                # literal "<unknown>" (a truthy string), which would be sent
                # to create_repo as if it were a real id. Treat it as absent.
                if cached_rg_id and cached_rg_id != "<unknown>":
                    resource_group_id = cached_rg_id
            if not resource_group_id:
                if not resolved_space_name:
                    click.echo(
                        "❌ Could not determine GB space name to resolve the "
                        "HuggingFace resource group id. Pass --space, set a "
                        "default space, or pass --resource-group-id explicitly.",
                        err=True,
                    )
                    sys.exit(1)
                resource_group_id = lookup_hf_resource_group_id(
                    github_token=artifact_client.github_token,
                    space_name=resolved_space_name,
                    organization=org,
                )
            if not resource_group_id:
                click.echo(
                    f"❌ Could not resolve HuggingFace resource group id for "
                    f"space '{resolved_space_name}' in organization '{org}'. "
                    f"Pass --resource-group-id explicitly, or ensure the "
                    f"resource group exists.",
                    err=True,
                )
                sys.exit(1)

        checksum = None
        artifact_id = None

        step = f"({total_steps-2}/{total_steps})"
        if retry:
            artifact_id = _claim_retry_registration(
                artifact_client,
                update_artifact_status,
                step=step,
                quiet=quiet,
                artifact_name=artifact_name,
                type=type,
                label=label,
                space=space,
                hf_organization=hf_organization,
            )
        else:
            artifact_id = _register_pending(
                artifact_client,
                step=step,
                quiet=quiet,
                artifact_name=artifact_name,
                description=description,
                checksum=checksum,
                type=type,
                label=label,
                revision=revision,
                tags=normalized_tags,
                status="pending",
                space=space,
                origin_uris=normalized_origins,
                hf_organization=hf_organization,
                resource_group_id=resource_group_id,
                certified_no_restrictions=certify_no_restrictions,
                callback=echo_callback,
            )

        if not quiet:
            click.echo(
                f"({total_steps-1}/{total_steps}) Pushing file/files to HuggingFace. This may take a while, please wait..."
            )

        response_push = (
            artifact_client.push(
                from_local,
                type,
                label,
                artifact_name,
                hf_token=hf_token,
                hf_organization=hf_organization,
                resource_group_id=resource_group_id,
                private=private,
                callback=echo_callback,
            )
            if quiet
            else execute_with_spinner(
                artifact_client.push,
                from_local,
                type,
                label,
                artifact_name,
                hf_token=hf_token,
                hf_organization=hf_organization,
                resource_group_id=resource_group_id,
                private=private,
                callback=echo_callback,
            )
        )

        if not quiet:
            click.echo(f"({total_steps}/{total_steps}) Updating artifact status")

        status = "success"
        artifact = update_artifact_status(artifact_id, status)

        if not quiet:
            click.echo(
                f"\n✅ Artifact/{type.title()} '{artifact_name}' was successfully pushed with uuid {artifact['uuid']} uri {artifact['uri']}"
            )

            try:
                uri = artifact["uri"]
                hf_url = convert_hf_uri_to_url(uri)
                click.echo(f"🔗 View on HuggingFace: {hf_url}")
            except Exception as e:
                logger.debug(f"Could not generate HuggingFace URL: {e}")

        if format == "json":
            dict_format = json.dumps(
                {
                    "uuid": artifact["uuid"],
                    "uri": artifact["uri"],
                    "checksum": artifact["checksum"],
                    "status": artifact["status"],
                }
            )
            click.echo(dict_format)
            return dict_format

    except ArtifactRetryError as e:
        click.echo(f"\n❌ {e}", err=True)
        ctx.exit(1)

    except ArtifactRegistrationConflict as e:
        click.echo(f"\n❌ {e}", err=True)
        click.echo(
            "If an earlier push of this artifact did not complete, rerun with "
            "--retry to reuse its registration (a successful one is not reused).",
            err=True,
        )
        ctx.exit(1)

    except ValueError as e:
        click.echo(f"\n❌ {e}", err=True)
        handle_push_exception(artifact_id)
        ctx.exit(1)

    except Exception as e:
        click.echo(f"\n{str_exc_chain(e)}", err=True)
        click.echo(f"❌ Artifact/{type.title()} push to HuggingFace failed!", err=True)
        handle_push_exception(artifact_id)
        ctx.exit(1)  # Exit with a non-zero status


@cli.command()
@click.pass_context
@reject_standalone
@click.option(
    "--artifact-name",
    required=True,
    help="Artifact name to be registered.",
)
@click.option(
    "--uri",
    help="HuggingFace (hf://) URI of the artifact. The URI encodes the artifact's identity, so --type, --hf-organization, --label/--repo and --revision cannot be combined with it -- put them in the URI (hf:///owner/repo/<revision>).",
)
@click.option(
    "-t",
    "--type",
    type=click.Choice(["dataset", "model", "bucket"], case_sensitive=True),
    help="Artifact type to be saved. Options: dataset, model, bucket",
)
@click.option(
    "--label",
    "--repo",
    "label",
    help="Artifact label, aka --repo. For a HuggingFace artifact (model, dataset or bucket) it is the 'repo' portion of the owner/repo id. Distinct from --artifact-name, which is the registered artifact name.",
)
@click.option(
    "--revision",
    help="Artifact revision (a HuggingFace model/dataset). Only when registering without --uri; when --uri is given the revision comes from the URI (hf:///owner/repo/<revision>) and --revision cannot be combined with it.",
)
@click.option(
    "--description",
    default="",
    help="Artifact description. Set a description for the artifact. This can be used to provide additional context or details. If the text contains spaces, enclose it in quotes.",
)
@click.option(
    "--checksum",
    default="",
    help="Set a checksum for the artifact.",
)
@click.option("--space", help="Space name. Defaults to the current default space.")
@click.option(
    "--origin",
    multiple=True,
    help="""A registered artifact this one was created from, as a UUID or URI. Repeat the option for several. Recorded as the artifact's lineage, so use of models with restricted use can be tracked.""",
)
@click.option(
    "--origin-list",
    help="Take a text file (one line per entry) that lists artifact uuid/uri, instead of --origin options.",
)
@click.option(
    "--certify-no-restrictions",
    is_flag=True,
    default=False,
    help="If --origin is not provided, use this option to certify that the artifact to be uploaded was not created using a model with restricted use. Your certification information is recorded.",
)
@click.option(
    "--tag",
    multiple=True,
    help="Single tag name or comma-separated list of tag names. Tag names can only contain alphanumeric characters, underscores, and hyphens.",
)
@click.option(
    "--tags", help="Comma-separated list of tag names. For example: 'tagA, tagB'."
)
@click.option(
    "--status",
    type=click.Choice(["pending", "success", "failed"], case_sensitive=False),
    help="Status of the artifact: pending, success, failed",
    default="success",
)
@click.option(
    "--hf-organization",
    help="HuggingFace organization name for artifact registration.",
)
@click.option(
    "--format",
    "format",
    default="simple",
    type=click.Choice(["simple", "json"], case_sensitive=True),
    help="Output format: simple (default), json",
)
@_deprecated_store_option
@common_options
def register(
    ctx,
    artifact_name: str,
    uri: str,
    type: str,
    label: str,
    revision: str,
    description: str,
    checksum: str,
    tag: tuple,
    tags: str,
    status: str,
    space: str,
    origin: tuple,
    origin_list: str,
    certify_no_restrictions: bool,
    hf_organization: str,
    format: str,
    store: str | None,
    skip_version_check: bool,
    quiet: bool,
):
    """
    Register a new artifact.
    """
    _check_deprecated_store(ctx, store)
    if format == "json":
        quiet = True

    enforce_version_check(ctx, skip_version_check)

    # Check artifact name formatting
    name_valid, name_invalid_chars = is_valid_name(artifact_name, "artifact_name")
    if not name_valid:
        click.echo(
            f"❌ Artifact name contains invalid characters: {name_invalid_chars} Please try again.",
            err=True,
        )
        ctx.exit(1)

    # Check checksum pattern
    if checksum:
        expected_checksum_128bit_length = 32
        checksum_valid, checksum_invalid_chars, checksum_length = is_valid_checksum(
            checksum, expected_checksum_128bit_length
        )
        if not checksum_valid:
            if len(checksum_invalid_chars) > 0:
                click.echo(
                    f"❌ Artifact checksum contains invalid characters: {checksum_invalid_chars} Please try again.",
                    err=True,
                )
                ctx.exit(1)
            if checksum_length != expected_checksum_128bit_length:
                click.echo(
                    f"❌ Artifact checksum length is invalid: {checksum_length}. Please try again.",
                    err=True,
                )
                ctx.exit(1)

    # --uri is syntactic sugar: _resolve_uri decodes the identity
    # (shared with `artifact push`).
    if uri:
        resolved = _resolve_uri(
            ctx,
            uri,
            type=type,
            hf_organization=hf_organization,
            label=label,
            revision=revision,
            hf_conflict_msg=(
                "❌ Error: --type, --hf-organization, --label/--repo and --revision "
                "cannot be used with an hf:// URI; encode them in the URI itself "
                "(hf:///[type/]owner/repo[/revision])."
            ),
        )
        type = resolved.type
        hf_organization = resolved.hf_organization
        label = resolved.label
        revision = resolved.revision

    if not uri and not type:
        click.echo(
            f"❌ Artifact type or artifact uri is required. Please try again.",
            err=True,
        )
        ctx.exit(1)

    _validate_hf_type(ctx, type)

    if label:
        label_valid, label_invalid_chars = is_valid_name(label, "label_name")
        if not label_valid:
            click.echo(
                f"❌ Label contains invalid characters: {label_invalid_chars} Please try again.",
                err=True,
            )
            ctx.exit(1)

    artifact_client = GBClient.Artifact(get_user_token())

    def echo_callback(callback_event: str, callback_args: Dict):
        if callback_event == "error":
            reason = callback_args.get("reason", "")
            click.echo(
                f"\n❌ Artifact registration can't be executed at this moment... Reason: {reason}",
                err=True,
            )
            sys.exit(1)  # Exit with a non-zero status
        if callback_event == "warning":
            reason = callback_args.get("reason", "")
            click.echo(f"\n⚠️ Warning: {reason}")
            sys.exit(1)  # Exit with a non-zero status
        if callback_event == "origin-file":
            reason = callback_args.get("reason", "")
            click.echo(f"\n{reason}")
            if (
                click.confirm(
                    "Do you want to proceed",
                    default=False,
                )
                == False
            ):
                sys.exit(1)  # Exit with a non-zero status

        else:
            pass  # Ignore unknown events

    try:
        normalized_tags = []
        if bool(tag) or bool(tags):

            normalized_tags = validate_tags(
                artifact_client.github_token,
                space=space,
                tags_as_tuple=tag,
                tags_str=tags,
                callback=echo_callback,
            )

            if normalized_tags == None or len(normalized_tags) == 0:
                click.echo(f"❌ Given tag/tags are not correct", err=True)
                sys.exit(1)  # Exit with a non-zero status

        normalized_origins = []
        totalSteps = "3"

        if not quiet:
            click.echo(f"(1/{totalSteps}) Validating origins.")

        if bool(origin) or bool(origin_list):
            normalized_origins = artifact_client.validate_origins(
                artifact_name=artifact_name,
                local_origins=None,
                origin=origin,
                origin_list=origin_list,
                certify_no_restrictions=certify_no_restrictions,
                callback=echo_callback,
            )
            if normalized_origins == None or len(normalized_origins) == 0:
                click.echo(f"❌ Given origin/origin-list are not correct", err=True)
                sys.exit(1)  # Exit with a non-zero status

        elif not certify_no_restrictions:
            click.echo(ORIGIN_CERTIFY_MESSAGE, err=True)
            sys.exit(1)  # Exit with a non-zero status

        if not quiet:
            click.echo(f"(2/{totalSteps}) Registering the artifact/{type}")

        if quiet:
            response = artifact_client.register_artifact(
                artifact_name=artifact_name,
                description=description,
                checksum=checksum,
                type=type,
                label=label,
                revision=revision,
                tags=normalized_tags,
                status=status,
                space=space,
                origin_uris=normalized_origins,
                certified_no_restrictions=certify_no_restrictions,
                hf_organization=hf_organization,
                callback=echo_callback,
            )
        else:
            response = execute_with_spinner(
                artifact_client.register_artifact,
                artifact_name=artifact_name,
                description=description,
                checksum=checksum,
                type=type,
                label=label,
                revision=revision,
                tags=normalized_tags,
                status=status,
                space=space,
                origin_uris=normalized_origins,
                certified_no_restrictions=certify_no_restrictions,
                hf_organization=hf_organization,
                callback=echo_callback,
            )
            click.echo(
                f"\n✅ Artifact/{type.title()} '{artifact_name}' was successfully registered with uuid {response['uuid']} uri {response['uri']}"
            )
        if format == "json" and response:
            click.echo(json.dumps({"uuid": response["uuid"], "uri": response["uri"]}))

    except ValueError as e:
        click.echo(f"\n❌ {e}", err=True)
        ctx.exit(1)
    except Exception as e:
        click.echo(f"\n{str_exc_chain(e)}", err=True)
        click.echo(
            f"❌ Artifact/{type.title()} register to HuggingFace failed!", err=True
        )
        ctx.exit(1)  # Exit with a non-zero status


@cli.command()
@click.pass_context
@click.option("--build-id", help="Filter artifacts by build. Provide Build ID or URL.")
@click.option("--space", help="Space name.")
@click.option(
    "--all-spaces", is_flag=True, default=False, help="Artifacts from all spaces."
)
@click.option(
    "--format",
    default="plain",
    type=click.Choice(["plain", "pretty", "json"], case_sensitive=True),
    help=f"Output format: plain (default, borderless), pretty (bordered), json",
)
@click.option(
    "--username",
    "-u",
    is_flag=False,
    flag_value="default",
    help="Filter artifacts by users. Provide a username. If value is omitted, your username will be used.",
    type=str,
    required=False,
)
@click.option(
    "--checksum",
    help="Filter artifacts by checksum.",
)
@click.option(
    "--tag",
    multiple=True,
    help="Single tag name or comma-separated list of tag names. Tag names can only contain alphanumeric characters, underscores, and hyphens.",
)
@click.option(
    "--tags", help="Comma-separated list of tag names. For example: 'tagA, tagB'."
)
@click.option(
    "--all", "-a", flag_value=True, default=False, help=f"List artifacts for all users."
)
@click.option(
    "--show-pending",
    is_flag=True,
    default=False,
    help="Flag to show pending artifacts.",
)
@click.option(
    "--show-archived",
    is_flag=True,
    default=False,
    help="Flag to show archived artifacts.",
)
@click.option(
    "--show-all",
    is_flag=True,
    default=False,
    help="Flag to show all artifacts, including pending and archived.",
)
@click.option(
    "--wide",
    "-w",
    is_flag=True,
    default=False,
    help="Display brief descriptions of artifacts. Run 'artifact describe' for the full details.",
)
@common_options
def list(
    ctx,
    build_id: str,
    space: str,
    all_spaces: bool,
    format: str,
    username: str | None,
    checksum: str | None,
    tag: tuple | None,
    tags: str | None,
    all: bool,
    show_pending: bool,
    show_archived: bool,
    show_all: bool,
    wide: bool,
    skip_version_check: bool,
    quiet: bool,
):
    """List artifacts from a given space"""

    def echo_callback(callback_event: str, callback_args: Dict):
        match callback_event:
            case "error":
                reason = callback_args.get("reason", "")
                click.echo(
                    f"\n❌ Artifacts can't be listed at this moment... Reason: {reason}",
                    err=True,
                )
                sys.exit(1)  # Exit with a non-zero status
            case _:
                pass  # Ignore unknown events

    enforce_version_check(ctx, skip_version_check)

    if format == "json":
        quiet = True

    artifact_client = GBClient.Artifact(get_user_token())

    if not quiet:
        click.echo(f"{CLIPBOARD_CHAR}{PROJECT_NAME} artifact list")

    if show_all:
        show_archived = True
        show_pending = True

    id_format = parse_build_identifier(build_id)
    if build_id is not None and id_format not in ["uuid", "url"]:
        click.echo(
            f"❌ Build identifier formatted incorrectly. Please try again with valid build ID or URL.",
            err=True,
        )
        sys.exit(1)

    if id_format == "uuid" and len(build_id) < 36:
        click.echo(
            f"❌ Build ID formatted incorrectly. Please try again with a valid build ID.",
            err=True,
        )
        sys.exit(1)

    if all_spaces and space:
        click.echo(
            f"❌ Error: --space and --all-spaces cannot be used together",
            err=True,
        )
        sys.exit(1)

    if all and username:
        click.echo(
            f"❌ Error: --all was provided. It can't be used with the --username option."
        )
        ctx.exit(1)

    normalized_tags = []
    if bool(tag) or bool(tags):
        normalized_tags = combine_tags(tags_str=tags, tags_tuple=tag)
        if normalized_tags == None or len(normalized_tags) == 0:
            click.echo(f"❌ Given tag/tags are not correct", err=True)
            sys.exit(1)  # Exit with a non-zero status
    try:
        if quiet:
            artifacts = artifact_client.artifact_list(
                all,
                show_archived,
                show_pending,
                build_id,
                id_format,
                space,
                all_spaces,
                username,
                checksum,
                tags=normalized_tags,
                callback=None,
            )
        else:
            with tqdm(
                total=100,
                miniters=1,
                desc=f"📝 Listing artifacts",
                bar_format="{desc} [{bar}] {percentage:3.0f}%",
                ascii="-#",
                leave=False,
            ) as progress_bar:

                def update_bar(callback_event: str, callback_args: Dict):
                    steps = callback_args.get("steps", 0)
                    match callback_event:
                        case "fetching_build_id":
                            source_uri = callback_args.get("source_uri", "")
                            progress_bar.set_description(
                                f"📝 (1/2) Obtaining build ID for build URL {source_uri}."
                            )
                            progress_bar.update(n=steps)
                        case "fetched_build_id":
                            source_uri = callback_args.get("source_uri", "")
                            progress_bar.update(n=steps)
                            progress_bar.write(
                                f"📝 (1/2) Obtained build ID for build URL {source_uri}."
                            )
                        case "listing_artifacts":
                            space = callback_args.get("space", "")
                            space_name = callback_args.get("space_name", "")
                            fetched_id = callback_args.get("build_id", "")
                            progress_bar.reset(total=100)
                            progress_bar.update(steps)
                            if build_id:
                                output_listing_artifacts = f"📝 {'(2/2) ' if id_format == 'url' else ''}Listing artifacts for build id {fetched_id if fetched_id is not None else build_id}"
                            else:
                                if all_spaces:
                                    output_listing_artifacts = f"📝 {'(2/2) ' if id_format == 'url' else ''}Listing artifacts from all spaces."
                                else:
                                    output_listing_artifacts = f"📝 {'(2/2) ' if id_format == 'url' else ''}Listing artifacts from space \"{space}\" ({space_name})."
                            progress_bar.set_description(output_listing_artifacts)
                        case "listed_artifacts":
                            space = callback_args.get("space", "")
                            space_name = callback_args.get("space_name", "")
                            fetched_id = callback_args.get("build_id", "")
                            progress_bar.update(steps)
                            if build_id:
                                output_listed_artifacts = f"📝 {'(2/2) ' if id_format == 'url' else ''}Listing artifacts for build id {fetched_id if fetched_id is not None else build_id}:"
                            else:
                                if all_spaces:
                                    output_listed_artifacts = f"📝 {'(2/2) ' if id_format == 'url' else ''}Listing artifacts from all spaces."
                                else:
                                    output_listed_artifacts = f"📝 {'(2/2) ' if id_format == 'url' else ''}Listing artifacts from space \"{space}\" ({space_name})."
                            progress_bar.write(output_listed_artifacts)
                        case "error":
                            reason = callback_args.get("reason", "")
                            click.echo(
                                f"\n❌ Artifacts can't be retrieved at this moment... Reason: {reason}",
                                err=True,
                            )
                            sys.exit(1)  # Exit with a non-zero status
                        case _:
                            logger.debug(f"Callback event: {callback_event}")
                            pass

                artifacts = artifact_client.artifact_list(
                    all,
                    show_archived,
                    show_pending,
                    build_id,
                    id_format,
                    space,
                    all_spaces,
                    username,
                    checksum,
                    normalized_tags,
                    callback=update_bar,
                )

        if len(artifacts) > 0:
            artifacts_formatted = []
            # NOTE: this function is named `list`, which shadows the builtin,
            # so use slicing (not list(...)) to copy the headers.
            headers = ARTIFACT_LIST_HEADERS[:]
            attribute_keys = [
                "uuid",
                "name",
                "uri",
                "type",
                "tags",
                "status",
                "created_by_build_id",
                "username",
                "created_at",
            ]

            if all_spaces:
                headers.insert(7, "SPACE_NAME")
                attribute_keys.insert(7, "space_name")

                # need to filter by user spaces (will be in gbserver eventually)
                spaces = [
                    s["name"]
                    for s in GBClient.Space(get_user_token()).list_spaces(
                        all, False, None
                    )
                ]
                artifacts = [a for a in artifacts if a["space_name"] in spaces]

            if show_archived:
                headers.append("ARCHIVED")
                attribute_keys.append("is_archived")
            if wide:
                name_index = headers.index("NAME")
                headers.insert(name_index + 1, "DESCRIPTION")
                attribute_keys.insert(name_index + 1, "description")
                headers.insert(name_index + 2, "CHECKSUM")
                attribute_keys.insert(name_index + 2, "checksum")
            for a in artifacts:
                entry = []
                for k in attribute_keys:
                    match k:
                        case "status":
                            entry.append(a.get("status", "success"))
                        case "created_at":
                            entry.append(humanize_iso_date(a["created_at"]))
                        case "description":
                            entry.append(a.get("description", ""))
                        case "checksum":
                            entry.append(a.get("checksum", ""))
                        case _:
                            entry.append(a[k])

                artifacts_formatted.append(entry)

            if format == "plain":
                artifacts_output = render_plain(artifacts_formatted, headers)
                click.echo(artifacts_output)
            elif format == "pretty":
                render_pretty(
                    artifacts_formatted,
                    headers,
                    title="Artifacts",
                    fold_columns=["DESCRIPTION", "URI"],
                )
            else:
                artifacts_output = json.dumps(artifacts)
                click.echo(artifacts_output)
    except Exception as e:
        click.echo(str_exc_chain(e), err=True)
        ctx.exit(1)  # Exit with a non-zero status


@cli.command()
@click.argument(
    "artifact", required=False
)  # not required until deprecated option is removed
@click.option(
    "--artifact-id",
    help="""
    DEPRECATED - please provide artifact id as the first argument. This option will be removed in future versions. \n\n
    
    Artifact id to be download. Provide artifact UUID or URI
    """,
)
@click.option(
    "-d",
    "--directory",
    default=".",
    help="Output directory name. Default is current directory)",
)
@click.option(
    "--format",
    default="json",
    type=click.Choice(["json", "jsonl", "csv", "parquet"], case_sensitive=True),
    help="""Specifies the output file format. Options include:\n
    - 'jsonl': JSON Lines format, where each line is a separate JSON object.\n
    - 'json' (default): Standard JSON format with a single structured object or array.\n
    - 'csv': Comma-separated values, useful for tabular data.\n
    - 'parquet': Columnar storage format optimized for big data processing.
    """,
)
@click.option(
    "-t",
    "--type",
    type=click.Choice(["model", "dataset", "table", "fileset"], case_sensitive=True),
    help="""
    DEPRECATED - artifact type is retrieved from the artifact object. This option will be removed in future versions. \n\n

    Specifies the type of input to be processed. Options: dataset, model, table (default), fileset
    """,
)
@click.option(
    "--file-label",
    help="""
    DEPRECATED - fileset label is retrieved from the artifact object. This option will be removed in future versions. \n\n

    Fileset label.
    """,
)
@click.option(
    "--version",
    help="""
    DEPRECATED - fileset version is retrieved from the artifact object. This option will be removed in future versions. \n\n

    Fileset version.
    """,
)
@click.option("--space", help="Space name.")
@click.option(
    "-r",
    "--revision",
    default="main",
    help="Git revision/branch name for HuggingFace artifacts (default: main)",
)
@click.pass_context
@reject_standalone
@common_options
def download(
    ctx,
    artifact: str,
    artifact_id: str,
    directory: str,
    format: str,
    type: str,
    file_label: str,
    version: str,
    space: str = None,
    revision: str = "main",
    skip_version_check: bool = False,
    quiet: bool = False,
):
    """
    Access artifact download

    Provide artifact id as an argument as the UUID or URI.\n
    The --artifact-id option is deprecated.\n
    A Hugging Face download also writes an 'artifact.origin' file into the
    download directory; 'gb artifact push' uses it as the pushed artifact's origin.
    """
    enforce_version_check(ctx, skip_version_check)

    if format == "json":
        quiet = True

    if artifact and artifact_id:
        click.echo(
            "Error: Please only provide the artifact identifier as an argument.",
            err=True,
        )
        ctx.exit(1)  # Exit with a non-zero status

    if artifact:
        artifact_id = artifact
    elif artifact_id:
        if not quiet:
            click.echo(
                "Deprecated: the --artifact-id option is deprecated. Please provide artifact ids as an argument.",
                err=True,
            )
    else:
        click.echo(
            "Error: --artifact-id parameter is required.",
            err=True,
        )
        ctx.exit(1)  # Exit with a non-zero status

    # Deprecated options
    if type:
        if not quiet:
            click.echo(
                "Deprecated: the --type option is deprecated. This value will be ignored.",
                err=True,
            )
        type = None

    if file_label:
        if not quiet:
            click.echo(
                "Deprecated: the --file_label option is deprecated. This value will be ignored.",
                err=True,
            )
        file_label = None

    if version:
        if not quiet:
            click.echo(
                "Deprecated: the --version option is deprecated. This value will be ignored.",
                err=True,
            )
        version = None

    artifact_client = GBClient.Artifact(get_user_token())

    def echo_callback(callback_event: str, callback_args: Dict):
        if callback_event == "error":
            reason = callback_args.get("reason", "")
            click.echo(
                f"❌ Artifact download can't be executed at this moment... Reason: {reason}",
                err=True,
            )
            sys.exit(1)  # Exit with a non-zero status
        else:
            pass  # Ignore unknown events

    try:
        directory_path = Path(directory).expanduser()
        if not directory_path.exists():
            directory_path.mkdir(parents=True, exist_ok=True)
        id_format = parse_artifact_identifier(artifact_id)

        if id_format in ["uuid", "uri"]:
            if not quiet:
                click.echo(f"(1/3) Obtaining artifact..")

            artifact = (
                artifact_client.fetch_artifact(artifact_id, callback=echo_callback)
                if id_format == "uuid"
                else artifact_client.fetch_artifact_uri(
                    artifact_id, callback=echo_callback
                )
            )

            if not artifact:
                click.echo(f"\n❌ Error: artifact does not exist.", err=True)
                ctx.exit(1)

            # Parse the artifact URI once through the shared URI layer; the
            # store is the scheme and the identity comes from get_metadata().
            artifact_uri = artifact["uri"]
            uri_obj = URI.get_uri(artifact_uri)
            uri_store = uri_obj.uri.scheme
            uri_metadata = uri_obj.get_metadata()
            if uri_store == "hf":
                # === HF download path ===
                hf_token_value = hf_token()
                if not hf_token_value:
                    click.echo(
                        "❌ HuggingFace token not found. Please set HF_TOKEN environment variable.",
                        err=True,
                    )
                    ctx.exit(1)

                repo_id = f"{uri_metadata['owner']}/{uri_metadata['repo']}"
                artifact_type = str(uri_metadata["hf_type"])

                if not quiet:
                    click.echo(f"Downloading {artifact_type} from HuggingFace...")
                    click.echo(f"  Repository: {repo_id}")
                    click.echo(f"  Revision: {revision}")
                    click.echo(f"  Directory: {directory_path}")

                def hf_echo_callback(callback_event: str, callback_args: Dict):
                    if callback_event == "error":
                        reason = callback_args.get("reason", "")
                        click.echo(
                            f"❌ HuggingFace artifact download failed... Reason: {reason}",
                            err=True,
                        )
                        sys.exit(1)

                result = (
                    artifact_client.download_hf_artifact(
                        hf_token_value,
                        repo_id,
                        artifact_type,
                        str(directory_path),
                        revision,
                        hf_echo_callback,
                    )
                    if quiet
                    else execute_with_spinner(
                        artifact_client.download_hf_artifact,
                        hf_token_value,
                        repo_id,
                        artifact_type,
                        str(directory_path),
                        revision,
                        hf_echo_callback,
                    )
                )

                snapshot_dir = result.get("download_dir")
                file_path = f"{snapshot_dir}/artifact.origin"
                artifact_client.save_origin(file_path, artifact)

                if not quiet:
                    click.echo(f"\n✅ Download completed successfully!")
                    click.echo(f"  Repository: {result.get('repo_id')}")
                    click.echo(f"  Type: {result.get('artifact_type')}")
                    click.echo(f"  Files downloaded: {result.get('file_count')}")
                    click.echo(
                        f"  Total size: {result.get('total_size', 0) / (1024 ** 2):.2f} MB"
                    )
                    click.echo(f"  Location: {result.get('download_dir')}")

                if format == "json":
                    click.echo(json.dumps(result, indent=2, default=str))

                return

            # Anything else is no longer a supported artifact store.
            raise ValueError(
                f"Error: artifacts with '{uri_store}' URIs are no longer supported; "
                "only HuggingFace (hf://) artifacts can be downloaded."
            )

        else:
            click.echo(
                f"❌ Artifact identifier formatted incorrectly. Please try again with artifact UUID or URI.",
                err=True,
            )
            sys.exit(1)

    except click.exceptions.Exit as e:
        raise e
    except Exception as e:
        if "Error downloading file:" in str(e):
            click.echo(f"\n{str(e)}", err=True)

        else:
            click.echo(f"\n{str_exc_chain(e)}", err=True)
        click.echo(f"❌ Artifact download failed!", err=True)
        ctx.exit(1)  # Exit with a non-zero status


@cli.command()
@click.pass_context
@click.argument(
    "artifact-id",
    required=True,
)
@click.option(
    "--format",
    "format",
    default="simple",
    type=click.Choice(["simple", "json"], case_sensitive=True),
    help="Output format: simple (default), json",
)
@common_options
def archive(ctx, artifact_id: str, format: str, skip_version_check: bool, quiet: bool):
    """
    Archive an artifact.

    Provide an artifact UUID or URI.
    """
    if format == "json":
        quiet = True
    enforce_version_check(ctx, skip_version_check)

    artifact_client = GBClient.Artifact(get_user_token())

    def echo_callback(callback_event: str, callback_args: Dict):
        match callback_event:
            case "error":
                reason = callback_args.get("reason", "")
                click.echo(
                    f"\n❌ Artifact can't be archived at this moment... Reason: {reason}",
                    err=True,
                )
                sys.exit(1)  # Exit with a non-zero status
            case _:
                pass  # Ignore unknown events

    try:
        id_format = parse_artifact_identifier(artifact_id)

        if id_format == "uri":
            if not quiet:
                click.echo("(1/2) Getting artifact uuid from the uri.")

            artifact_uuid = artifact_client.fetch_artifact_uri(artifact_id)["uuid"]

            if not quiet:
                click.echo(f"Artifact uuid obtained successfully!")
        elif id_format == "uuid":
            artifact_uuid = artifact_id
        else:
            click.echo(
                f"❌ Artifact identifier formatted incorrectly. Please try again.",
                err=True,
            )
            sys.exit(1)  # Exit with a non-zero status

        if not quiet:
            click.echo(
                f"{'(2/2) ' if id_format == 'uri' else ''}Archiving artifact with uuid {artifact_uuid}"
            )
        resp = (
            artifact_client.archive_artifact(artifact_uuid, True, echo_callback)
            if quiet
            else execute_with_spinner(
                artifact_client.archive_artifact, artifact_uuid, True, echo_callback
            )
        )

        if resp["artifact"]["is_archived"] == True:
            if not quiet:
                click.echo(f"\n✅ Artifact archive successful!")
            if format == "json":
                click.echo(
                    json.dumps({"artifact_id": artifact_uuid, "is_archived": True})
                )
        else:
            click.echo(f"\n❌ Artifact archive failed. Please try again.", err=True)
            sys.exit(1)  # Exit with a non-zero status

    except Exception as e:
        click.echo(f"\n{str_exc_chain(e)}", err=True)
        click.echo(f"❌ Artifact archive failed!", err=True)
        ctx.exit(1)  # Exit with a non-zero status


@cli.command()
@click.pass_context
@click.argument(
    "artifact-id",
    required=True,
)
@click.option(
    "--format",
    "format",
    default="simple",
    type=click.Choice(["simple", "json"], case_sensitive=True),
    help="Output format: simple (default), json",
)
@common_options
def unarchive(
    ctx, artifact_id: str, format: str, skip_version_check: bool, quiet: bool
):
    """
    Unarchive an artifact.

    Provide an artifact UUID or URI.
    """
    if format == "json":
        quiet = True
    enforce_version_check(ctx, skip_version_check)

    artifact_client = GBClient.Artifact(get_user_token())

    def echo_callback(callback_event: str, callback_args: Dict):
        match callback_event:
            case "error":
                reason = callback_args.get("reason", "")
                click.echo(
                    f"\n❌ Artifact can't be unarchived at this moment... Reason: {reason}",
                    err=True,
                )
                sys.exit(1)  # Exit with a non-zero status
            case _:
                pass  # Ignore unknown events

    try:
        id_format = parse_artifact_identifier(artifact_id)

        if id_format == "uri":
            if not quiet:
                click.echo("(1/2) Getting artifact uuid from the uri.")
            artifact_uuid = get_artifact_uuid(artifact_client.github_token, artifact_id)

            if not quiet:
                click.echo(f"Artifact uuid obtained successfully!")
        elif id_format == "uuid":
            artifact_uuid = artifact_id
        else:
            click.echo(
                f"❌ Artifact identifier formatted incorrectly. Please try again.",
                err=True,
            )
            sys.exit(1)  # Exit with a non-zero status

        if not quiet:
            click.echo(
                f"{'(2/2) ' if id_format == 'uri' else ''}Unarchiving artifact with uuid {artifact_uuid}"
            )
        resp = (
            artifact_client.archive_artifact(artifact_uuid, False, echo_callback)
            if quiet
            else execute_with_spinner(
                artifact_client.archive_artifact, artifact_uuid, False, echo_callback
            )
        )

        if resp["artifact"]["is_archived"] == False:
            if not quiet:
                click.echo(f"\n✅ Artifact unarchive successful!")
            if format == "json":
                click.echo(
                    json.dumps({"artifact_id": artifact_uuid, "is_archived": False})
                )
        else:
            click.echo(f"\n❌ Artifact unarchive failed. Please try again.", err=True)
            sys.exit(1)  # Exit with a non-zero status

    except Exception as e:
        click.echo(f"\n{str_exc_chain(e)}", err=True)
        click.echo(f"❌ Artifact unarchive failed!", err=True)
        ctx.exit(1)  # Exit with a non-zero status


@cli.command()
@click.pass_context
@click.argument(
    "artifact-id",
    required=True,
)
@click.option(
    "--format",
    "format",
    default="simple",
    type=click.Choice(["simple", "json"], case_sensitive=True),
    help="Output format: simple (default), json",
)
@common_options
def describe(ctx, artifact_id: str, format: str, skip_version_check: bool, quiet: bool):
    """
    Show a detailed description and tags of the specified artifact.

    Provide an artifact UUID or URI.
    """
    if format == "json":
        quiet = True
    enforce_version_check(ctx, skip_version_check)

    artifact_client = GBClient.Artifact(get_user_token())

    def echo_callback(callback_event: str, callback_args: Dict):
        match callback_event:
            case "error":
                reason = callback_args.get("reason", "")
                click.echo(
                    f"\n❌ Artifact can't be retrieved at this moment... Reason: {reason}",
                    err=True,
                )
                sys.exit(1)  # Exit with a non-zero status
            case _:
                pass  # Ignore unknown events

    try:
        id_format = parse_artifact_identifier(artifact_id)

        if id_format == "uri":
            if not quiet:
                click.echo("(1/2) Getting artifact uuid from the uri.")

            artifact_uuid = artifact_client.fetch_artifact_uri(artifact_id)["uuid"]

            if not quiet:
                click.echo(f"Artifact uuid obtained successfully!")
        elif id_format == "uuid":
            artifact_uuid = artifact_id
        else:
            click.echo(
                f"❌ Artifact identifier formatted incorrectly. Please try again.",
                err=True,
            )
            sys.exit(1)  # Exit with a non-zero status

        if not quiet:
            click.echo(
                f"{'(2/2) ' if id_format == 'uri' else ''}Fetching artifact with uuid {artifact_uuid}"
            )
        artifact = (
            artifact_client.fetch_artifact(artifact_uuid, echo_callback)
            if quiet
            else execute_with_spinner(
                artifact_client.fetch_artifact, artifact_uuid, echo_callback
            )
        )

        if artifact:
            if format == "json":
                click.echo(
                    json.dumps(
                        {
                            "name": artifact["name"],
                            "description": artifact["description"],
                            "checksum": artifact["checksum"],
                            "tags": artifact["tags"],
                            "status": artifact["status"],
                        }
                    )
                )
            else:
                name = artifact["name"]
                description = artifact["description"] or "No description provided"
                checksum = artifact["checksum"] or "No checksum provided"
                tags = artifact["tags"] or ""
                status = artifact["status"] or "No status provided"
                click.echo("\n")
                click.echo("-" * 60)
                click.echo(f"NAME       : {name}")
                click.echo(f"DESCRIPTION: {description}")
                click.echo(f"CHECKSUM: {checksum}")
                click.echo(f"TAGS: {tags}")
                click.echo(f"STATUS: {status}")
                click.echo("-" * 60)

        else:
            click.echo(f"\n❌ Artifact wat not found. Please try again.", err=True)
            sys.exit(1)  # Exit with a non-zero status

    except Exception as e:
        click.echo(f"\n{str_exc_chain(e)}", err=True)
        click.echo(f"❌ Artifact failed!", err=True)
        ctx.exit(1)  # Exit with a non-zero status


@cli.command()
@click.pass_context
@click.argument(
    "artifact-id",
    required=True,
)
@click.option(
    "--format",
    "format",
    default="simple",
    type=click.Choice(["simple", "json"], case_sensitive=True),
    help="Output format: simple (default), json",
)
@common_options
def checksum(ctx, artifact_id: str, format: str, skip_version_check: bool, quiet: bool):
    """
    Show the checksum of the specified artifact.

    Provide an artifact UUID or URI.
    """
    if format == "json":
        quiet = True
    enforce_version_check(ctx, skip_version_check)

    artifact_client = GBClient.Artifact(get_user_token())

    def echo_callback(callback_event: str, callback_args: Dict):
        match callback_event:
            case "error":
                reason = callback_args.get("reason", "")
                click.echo(
                    f"\n❌ Artifact can't be retrieved at this moment... Reason: {reason}",
                    err=True,
                )
                sys.exit(1)  # Exit with a non-zero status
            case _:
                pass  # Ignore unknown events

    try:
        id_format = parse_artifact_identifier(artifact_id)
        if id_format in ["uuid", "uri"]:
            if not quiet:
                click.echo(f"Obtaining artifact..")

            artifact = (
                artifact_client.fetch_artifact(artifact_id, callback=echo_callback)
                if id_format == "uuid"
                else artifact_client.fetch_artifact_uri(
                    artifact_id, callback=echo_callback
                )
            )

            if artifact:
                if format == "json":
                    click.echo(
                        json.dumps(
                            {
                                "artifact_id": artifact_id,
                                "checksum": artifact["checksum"],
                            }
                        )
                    )
                else:
                    checksum = artifact["checksum"] or "No checksum provided"
                    click.echo(f"CHECKSUM: {checksum}")

            else:
                click.echo(f"\n❌ Artifact wat not found. Please try again.", err=True)
                sys.exit(1)  # Exit with a non-zero status

        else:
            click.echo(
                f"❌ Artifact identifier formatted incorrectly. Please try again with artifact UUID or URI.",
                err=True,
            )
            sys.exit(1)  # Exit with a non-zero status

    except ArtifactURIError as e:
        click.echo(f"❌ {str(e)}", err=True)
        ctx.exit(1)  # Exit with a non-zero status
    except Exception as e:
        click.echo(f"\n{str_exc_chain(e)}", err=True)
        click.echo(f"❌ Artifact failed!", err=True)
        ctx.exit(1)  # Exit with a non-zero status


@cli.command()
@click.pass_context
@click.argument(
    "artifact-id",
    required=True,
)
@click.option(
    "--description",
    help="Artifact description. Set a description for the artifact. This can be used to provide additional context or details. If the text contains spaces, enclose it in quotes.",
)
@click.option(
    "--tag",
    multiple=True,
    help="Single tag name or comma-separated list of tag names. Tag names can only contain alphanumeric characters, underscores, and hyphens.",
)
@click.option(
    "--tags", help="Comma-separated list of tag names. For example: 'tagA, tagB'."
)
@click.option(
    "--status",
    type=click.Choice(
        ["pending", "success", "failed", "cancelled"], case_sensitive=False
    ),
    help="Status of the artifact. Allowed changes: pending to success, failed or cancelled; failed or cancelled to pending. success is final.",
)
@click.option(
    "--append",
    is_flag=True,
    default=False,
    help="Adds the tags without replacing existing ones.",
)
@click.option(
    "--format",
    "format",
    default="simple",
    type=click.Choice(["simple", "json"], case_sensitive=True),
    help="Output format: simple (default), json",
)
@common_options
def update(
    ctx,
    artifact_id: str,
    description: str,
    tag: tuple,
    tags: str,
    status: str,
    append: bool,
    format: str,
    skip_version_check: bool,
    quiet: bool,
):
    """
    Update a detailed description of the specified artifact or tags.
    Provide an artifact UUID or URI.
    """
    if format == "json":
        quiet = True
    enforce_version_check(ctx, skip_version_check)

    artifact_client = GBClient.Artifact(get_user_token())

    def echo_callback(callback_event: str, callback_args: Dict):
        match callback_event:
            case "error":
                reason = callback_args.get("reason", "")
                click.echo(
                    f"\n❌ Artifact can't be updated at this moment... Reason: {reason}",
                    err=True,
                )
                sys.exit(1)  # Exit with a non-zero status
            case _:
                pass  # Ignore unknown events

    try:
        id_format = parse_artifact_identifier(artifact_id)

        if id_format == "uri":
            if not quiet:
                click.echo("(1/3) Getting artifact uuid from the uri.")

            artifact_uuid = artifact_client.fetch_artifact_uri(artifact_id)["uuid"]

            if not quiet:
                click.echo(f"Artifact uuid obtained successfully!")
        elif id_format == "uuid":
            artifact_uuid = artifact_id
        else:
            click.echo(
                f"❌ Artifact identifier formatted incorrectly. Please try again.",
                err=True,
            )
            sys.exit(1)  # Exit with a non-zero status

        if not quiet:
            click.echo(
                f"{'(2/3) ' if id_format == 'uri' else '(1/2) '} Fetching artifact with uuid {artifact_uuid}"
            )
        artifact = (
            artifact_client.fetch_artifact(artifact_uuid, echo_callback)
            if quiet
            else execute_with_spinner(
                artifact_client.fetch_artifact, artifact_uuid, echo_callback
            )
        )

        if artifact:
            if not tag and tags is None and description is None and not status:
                click.echo(f"\n No values provided for update.", err=True)
                sys.exit(1)  # Exit with a non-zero status

            normalized_tags = None
            # Check if tags were explicitly provided (including empty string)
            tags_explicitly_provided = bool(tag) or tags is not None

            if tags_explicitly_provided:
                # Special case: User explicitly provided --tags "" (empty string)
                if tags == "" and not tag:
                    # User explicitly cleared tags
                    normalized_tags = []
                else:
                    # Validate provided tags (handles --tag and --tags with values)
                    normalized_tags = validate_tags(
                        artifact_client.github_token,
                        tags_as_tuple=tag,
                        tags_str=tags,
                        callback=echo_callback,
                    )

                    if normalized_tags == None or len(normalized_tags) == 0:
                        # Only error if user provided tags but they're invalid
                        # (not if user provided --tags "" which should result in empty list)
                        if not (tags == "" and not tag):
                            click.echo(f"❌ Given tag/tags are not correct", err=True)
                            sys.exit(1)  # Exit with a non-zero status

            # Validate that --append is not used with empty tags
            if append and tags == "" and not tag:
                click.echo(f'\n❌ --append cannot be used with --tags ""', err=True)
                sys.exit(1)  # Exit with a non-zero status
            if not quiet:
                click.echo(
                    f"{'(3/3) ' if id_format == 'uri' else '(2/2) '} Updating artifact with uuid {artifact_uuid}"
                )
            artifact = (
                artifact_client.update_artifact(
                    artifact_id=artifact_uuid,
                    description=description,
                    tags=normalized_tags,
                    status=status,
                    append=append,
                    isUpdate=True,
                    callback=echo_callback,
                )
                if quiet
                else execute_with_spinner(
                    artifact_client.update_artifact,
                    artifact_id=artifact_uuid,
                    description=description,
                    tags=normalized_tags,
                    status=status,
                    append=append,
                    isUpdate=True,
                    callback=echo_callback,
                )
            )

            if not quiet and artifact:
                click.echo(f"\n✅ Artifact was updated sucessfully!")
                name = artifact["name"]
                description = artifact["description"] or "No description provided"
                checksum = artifact["checksum"] or "No checksum provided"
                tags = artifact["tags"] or ""
                status = artifact["status"] or "No status provided"
                click.echo("-" * 60)
                click.echo(f"NAME       : {name}")
                click.echo(f"DESCRIPTION: {description}")
                click.echo(f"CHECKSUM: {checksum}")
                click.echo(f"TAGS: {tags}")
                click.echo(f"STATUS: {status}")
                click.echo("-" * 60)
            if format == "json" and artifact:
                click.echo(
                    json.dumps(
                        {
                            "name": artifact["name"],
                            "description": artifact["description"],
                            "checksum": artifact["checksum"],
                            "tags": artifact["tags"],
                            "status": artifact["status"],
                        }
                    )
                )

        else:
            click.echo(f"\n❌ Artifact wat not found. Please try again.", err=True)
            sys.exit(1)  # Exit with a non-zero status

    except Exception as e:
        click.echo(f"\n{str_exc_chain(e)}", err=True)
        click.echo(f"❌ Artifact failed!", err=True)
        ctx.exit(1)  # Exit with a non-zero status
