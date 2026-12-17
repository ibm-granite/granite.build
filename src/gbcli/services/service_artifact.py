# SPDX-License-Identifier: Apache-2.0

import logging
from typing import Optional

import yaml

from gbcli.services.service_build import get_build_id_from_url
from gbcli.utils.context import cli_config, server_api
from gbcli.utils.gbconstants import (
    HF_REVISION_DEFAULT,
    USER_NOT_LOGGED_IN_ERROR_MESSAGE,
)
from gbcli.utils.gbserver import (
    archive_artifact,
    gb_server_request,
    gbserver_get,
    get_artifacts,
    make_gbserver_call,
    unarchive_artifact,
    update_artifact_gserver,
)
from gbcli.utils.gbserver_errors import GBServerHTTPError
from gbcli.utils.gh_auth import get_user
from gbcli.utils.hf_registry import HFRegistry
from gbcli.utils.spaceutil import resolve_space, user_is_space_admin
from gbcli.utils.utils import (
    find_duplicates,
    format_artifact_tags,
    parse_artifact_identifier,
    read_lines,
    remove_suffix,
)
from gbcommon.utils.hf_utils import is_enterprise_hf_org

logger = logging.getLogger(__name__)


class ArtifactURIError(Exception):
    """Custom exception for artifact uri fetch errors."""

    pass


class ArtifactRetryError(Exception):
    """A ``push --retry`` has no registration it may reuse."""


class ArtifactRegistrationConflict(ValueError):
    """gbserver refused a registration with 409 (e.g. its URI is already registered)."""


# "pending" included: a push killed mid-upload never marks itself failed.
RETRYABLE_PUSH_STATUSES = ("pending", "failed", "cancelled")

RETRY_LOOKUP_TIMEOUT_S = 30


def upload_to_hf(
    hf_token: str,
    path_name: str,
    artifact_name: str,
    type: str,
    hf_organization: Optional[str] = None,
    resource_group_id: Optional[str] = None,
    private: bool = False,
    callback=None,
):
    org = hf_organization or (cli_config().huggingface.organization or "")
    if not org:
        raise Exception(
            "Error: No HuggingFace organization configured. Use --hf-organization (the server advertises none)."
        )
    # Resource groups exist only in HF Enterprise organizations. For a
    # non-Enterprise org (an individual user namespace or a plain community org)
    # there is no group to attach, and HFRegistry passes resource_group_id=None
    # straight through to create_repo/create_bucket, which is valid.
    if not resource_group_id and is_enterprise_hf_org(
        org, cli_config().huggingface.enterprise_organizations
    ):
        raise Exception(
            "Error: No HuggingFace resource group id provided. Pass resource_group_id explicitly or resolve it via lookup_hf_resource_group_id."
        )
    repo_id = f"{org}/{artifact_name}"
    artifact_type_map = {
        "model": "model",
        "fileset": "bucket",
        "table": "dataset",
        "bucket": "bucket",
    }
    hf_type = artifact_type_map.get(type, "dataset")
    registry = HFRegistry(
        hf_token=hf_token,
        resource_group_id=resource_group_id,
        organization=org,
    )
    return registry.upload_artifact(
        local_path=path_name,
        repo_id=repo_id,
        artifact_type=hf_type,
        private=private,
    )


def get_artifact(github_token: str, artifact_id: str, callback=None):
    try:
        url = f"{server_api('artifacts')}{artifact_id}"
        response = make_gbserver_call(
            lambda: gbserver_get(github_token, url),
            callback,
        )
        return response["artifact"]

    except Exception as e:
        raise Exception(f"Error downloading file: {e}")


def get_artifact_uri(github_token: str, artifact_uri: str, callback=None):
    try:
        url = f"{server_api('artifacts')}?uri={artifact_uri}"
        response = make_gbserver_call(
            lambda: gbserver_get(github_token, url),
            callback,
        )
        return response["artifacts"][0]

    except Exception as e:
        if len(response["artifacts"]) != 1:
            raise ArtifactURIError(
                f"Error downloading file: URI has no matching artifacts."
            )
        raise Exception(f"Error downloading file: {e}")


def lookup_hf_resource_group_id(
    github_token: str,
    space_name: str,
    organization: str,
    callback=None,
) -> Optional[str]:
    """Resolve an HF Enterprise resource group id via gbserver."""
    if not space_name or not organization:
        return None
    url = f"{server_api('artifacts')}hf/resource-group"
    try:
        response = gb_server_request(
            user_token=github_token,
            url=url,
            http_method="get",
            body=None,
            params={"space_name": space_name, "organization": organization},
        )
    except Exception as e:
        logger.warning(
            "Failed to look up HF resource group id for space=%s organization=%s: %s",
            space_name,
            organization,
            e,
        )
        return None
    return response.get("resource_group_id") if response else None


def download_hf_artifact(
    hf_token: str,
    repo_id: str,
    artifact_type: str,
    directory: str,
    revision: str = HF_REVISION_DEFAULT,
    callback=None,
):
    """Download a HuggingFace artifact (model, dataset, or space) to a local directory.

    This function uses the HFRegistry to download artifacts from HuggingFace Hub.
    Supports models, datasets, and spaces.

    Args:
        hf_token: HuggingFace API token for authentication.
        repo_id: Repository ID in format 'organization/repo-name'.
        artifact_type: Type of artifact ('model', 'dataset', or 'space').
        directory: Local directory where files will be downloaded.
        revision: Git revision/branch name (default: "main").
        callback: Optional callback for progress reporting.

    Returns:
        Dictionary with download information:
        - repo_id: Repository ID
        - artifact_type: Type of artifact
        - download_dir: Where files were downloaded
        - revision: Revision used
        - file_count: Number of files downloaded
        - total_size: Total size in bytes

    Raises:
        ValueError: If artifact_type is invalid or repo_id format is wrong.
        RuntimeError: If download fails.
        FileNotFoundError: If directory cannot be created.
    """
    # Validate artifact type
    valid_types = ["model", "dataset", "space", "bucket"]
    if artifact_type not in valid_types:
        raise ValueError(
            f"Invalid artifact_type: '{artifact_type}'. Must be one of {valid_types}"
        )

    try:
        # Initialize registry
        registry = HFRegistry(hf_token=hf_token)

        # Download the artifact
        result = registry.download_artifact(
            repo_id=repo_id,
            artifact_type=artifact_type,
            download_dir=directory,
            revision=revision,
        )

        return result

    except Exception as e:
        raise Exception(f"Error downloading HuggingFace artifact: {e}")


def register_artifact_hf(
    github_token: str,
    artifact_name: str,
    type: str,
    description: str,
    checksum: str,
    tags: list[str],
    status: str,
    revision: str,
    space_name: Optional[str],
    label: Optional[str] = None,
    origin_uris: Optional[list[str]] = None,
    certified_no_restrictions: bool = False,
    hf_organization: Optional[str] = None,
    resource_group_id: Optional[str] = None,
    artifacts_url: Optional[str] = None,
):
    """Register an artifact to HuggingFace store via /hf/{type} endpoint."""
    if not artifacts_url or not github_token:
        raise Exception("Missing server API or authentication token.")

    username = get_user(github_token).login
    push_url = f"{artifacts_url}hf/{type}"

    if space_name is None:
        space_name = "public"

    if hf_organization is None:
        hf_organization = cli_config().huggingface.organization or ""

    # The HF repo id (the "repo" in organization/repo) identifies the model,
    # dataset or bucket on HuggingFace. It is carried by --label/--repo; when
    # omitted it falls back to the registered artifact name, preserving prior
    # behavior. `name` stays the registry artifact name so the two can differ.
    repo_id = label or artifact_name

    payload = {
        "space_name": space_name,
        "username": username,
        "organization": hf_organization,
        "name": artifact_name,
        "revision": revision,
        "certified_no_restrictions": certified_no_restrictions,
        "origin_uris": origin_uris,
        "description": description,
        "checksum": checksum,
        "status": status,
        "tags": tags,
    }

    if type == "model":
        payload["model_id"] = repo_id
    elif type == "bucket":
        payload["bucket_id"] = repo_id
    else:
        payload["dataset_id"] = repo_id
    try:
        response = gb_server_request(
            user_token=github_token,
            url=push_url,
            http_method="post",
            body=payload,
            params=None,
        )
    except Exception as e:
        error_detail = str(e)
        if isinstance(e, GBServerHTTPError) and e.status_code == 409:
            raise ArtifactRegistrationConflict(error_detail) from e
        else:
            if "UniqueViolation" in error_detail:
                raise ValueError(
                    f"Artifact may already exist; registration was not completed."
                )
            raise ValueError(
                f"gbserver returned error for url: {push_url}. {error_detail}"
            )

    if response.get("registered") != None:
        obj = response.get("registered")
        return {"uuid": obj.get("uuid"), "uri": obj.get("uri")}
    else:
        raise Exception(f"There was a problem registering the artifact type: {type}.")


def _registration_space_name(github_token: str, space: Optional[str]) -> str:
    """The space name an HF registration is stored under.

    Args:
        github_token: The caller's token.
        space: The --space, if any; ``None`` means the default space.

    Returns:
        The resolved space name, else ``space`` as given, else ``public``.
    """

    def _log_resolve(callback_event, callback_args):
        if callback_event == "error":
            logger.debug("space resolution: %s", callback_args.get("reason"))

    resolved = resolve_space(github_token, space, callback=_log_resolve)
    return (resolved or {}).get("name") or space or "public"


def _retry_uri(
    artifact_name: str,
    type: str,
    label: Optional[str],
    hf_organization: Optional[str],
) -> str:
    """The hf:// URI a plain push registers, built as the /hf/{type} routes build it.

    Args:
        artifact_name: The --artifact-name; the repo when ``label`` is unset.
        type: model, dataset or bucket.
        label: The --label/--repo, if any.
        hf_organization: The --hf-organization; defaults to the configured one.

    Returns:
        The URI string.

    Raises:
        ArtifactRetryError: No organization is configured, or the parts do not
            form a valid URI.
    """
    from gbcommon.uri.hf import HfType, HfURI

    org = hf_organization or cli_config().huggingface.organization or ""
    if not org:
        raise ArtifactRetryError(
            "No HuggingFace organization configured. Use --hf-organization "
            "(the server advertises none)."
        )
    try:
        return HfURI.get_uristr(
            HfURI.from_parts(
                owner=org,
                repo=label or artifact_name,
                hf_type=HfType(type),
                revision=HF_REVISION_DEFAULT,
            )
        )
    except ValueError as e:
        raise ArtifactRetryError(f"Cannot form the artifact URI: {e}") from e


def _check_retryable(
    github_token: str, artifact: dict, uri: str, space_name: str
) -> None:
    """Check that ``push --retry`` may reuse ``artifact``.

    Args:
        github_token: The caller's token.
        artifact: The registration, as listed by gbserver.
        uri: Its URI, for messages.
        space_name: Its space.

    Raises:
        ArtifactRetryError: It already succeeded or has another non-retryable
            status, a build created it, the caller is neither its owner nor an
            admin of its space, or it is archived.
    """
    label = f"Artifact {artifact['uuid']} ({uri})"
    status = artifact.get("status")
    if status == "success":
        raise ArtifactRetryError(
            f"{label} was already pushed successfully; --retry does not overwrite it."
        )
    if status not in RETRYABLE_PUSH_STATUSES:
        raise ArtifactRetryError(
            f"{label} has status '{status}', which --retry cannot reuse "
            f"(needs one of: {', '.join(RETRYABLE_PUSH_STATUSES)})."
        )
    # --retry is for the caller's own manual pushes; a build owns its outputs
    # (and their lineage), so `gb build restart` re-pushes those.
    build_id = artifact.get("created_by_build_id")
    if build_id:
        raise ArtifactRetryError(
            f"{label} was created by build {build_id}; --retry only reuses "
            "registrations from a manual push. Use `gb build restart` for a "
            "build's outputs."
        )
    username = get_user(github_token).login
    if artifact.get("username") != username and not user_is_space_admin(
        github_token, space_name, callback=lambda *a, **k: None
    ):
        raise ArtifactRetryError(
            f"{label} belongs to another user; only its owner or an admin of "
            f"space {space_name} can retry it."
        )
    # A success would stay hidden from `artifact list`.
    if artifact.get("is_archived"):
        raise ArtifactRetryError(
            f"{label} is archived; run `gb artifact unarchive {artifact['uuid']}` "
            "before retrying."
        )


def find_retryable_hf_artifact(
    github_token: str,
    artifact_name: str,
    type: str,
    label: Optional[str] = None,
    space: Optional[str] = None,
    hf_organization: Optional[str] = None,
) -> dict:
    """The registration an ``artifact push --retry`` reuses.

    Finds the row a plain push would register (same URI, same space) and checks
    it may be retried.

    Args:
        github_token: The caller's token.
        artifact_name: The --artifact-name; the repo when ``label`` is unset.
        type: model, dataset or bucket.
        label: The --label/--repo, if any.
        space: The --space, if any.
        hf_organization: The --hf-organization; defaults to the configured one.

    Returns:
        The artifact registration (as listed by gbserver).

    Raises:
        ArtifactRetryError: See ``_retry_uri`` and ``_check_retryable``, or no
            registration exists for the URI.
    """
    if not github_token:
        raise Exception(USER_NOT_LOGGED_IN_ERROR_MESSAGE)

    uri = _retry_uri(artifact_name, type, label, hf_organization)
    space_name = _registration_space_name(github_token, space)
    response = gb_server_request(
        user_token=github_token,
        url=server_api("artifacts"),
        http_method="get",
        body=None,
        params={"uri": uri, "space_name": space_name},
        timeout=RETRY_LOOKUP_TIMEOUT_S,
    )
    # (uri, space_name) is unique, so at most one row matches.
    artifacts = response.get("artifacts") or []
    if not artifacts:
        raise ArtifactRetryError(
            f"No registration of {uri} in space {space_name} to retry; "
            "push without --retry."
        )
    _check_retryable(github_token, artifacts[0], uri, space_name)
    return artifacts[0]


def register_artifact_gbserver_hf(
    github_token: str,
    artifact_name: str,
    type: str,
    description: str,
    checksum: str,
    tags: list[str],
    status: str,
    label: Optional[str] = None,
    revision: Optional[str] = None,
    space: Optional[str] = None,
    origin_uris: Optional[list[str]] = None,
    certified_no_restrictions: bool = False,
    hf_organization: Optional[str] = None,
    resource_group_id: Optional[str] = None,
):
    """Register an HF artifact in ``space`` (default: the current default space)."""
    if not github_token:
        raise Exception(USER_NOT_LOGGED_IN_ERROR_MESSAGE)

    if revision is None:
        revision = HF_REVISION_DEFAULT

    return register_artifact_hf(
        github_token=github_token,
        artifact_name=artifact_name,
        type=type,
        label=label,
        description=description,
        checksum=checksum,
        tags=tags,
        status=status,
        revision=revision,
        space_name=_registration_space_name(github_token, space),
        hf_organization=hf_organization,
        origin_uris=origin_uris,
        certified_no_restrictions=certified_no_restrictions,
        resource_group_id=resource_group_id,
        artifacts_url=server_api("artifacts"),
    )


def artifact_list(
    github_token: str,
    list_all=False,
    show_archived=False,
    show_pending=False,
    build_id=None,
    id_format=None,
    space=None,
    all_spaces=False,
    username=None,
    checksum=None,
    tags=None,
    callback=None,
):
    if all_spaces:
        space_default = None
        space_default_name = None
        space_org = None
        space_name = None

    else:
        s = resolve_space(github_token, space, callback)
        space_default = s["git_repo_uri"] if s is not None else None
        space_default_name = s["name"] if s is not None else None
        if not space_default:
            if callback is not None:
                callback(
                    callback_event="error",
                    callback_args={
                        "reason": f"Space {space} not found in available spaces."
                    },
                )
            return None

        space_org, space_name = space_default.split("/")[-2:]
        space_name = remove_suffix(space_name, ".git")

    if username == "default":
        username = get_user(github_token).login

    if build_id is not None and id_format not in ["url", "uuid"]:
        if callback is not None:
            callback(
                callback_event="error",
                callback_args={
                    "reason": f"❌ Build ID formatted incorrectly. Please try again with a valid build ID."
                },
            )
        return None

    if id_format == "url":
        build_id_from_url = get_build_id_from_url(github_token, build_id, callback)
        build_id = build_id_from_url[0]["uuid"]

    if callback is not None:
        callback(
            callback_event="listing_artifacts",
            callback_args={
                "steps": 10,
                "space": space_default_name if space_default_name else "public",
                "space_name": f"{space_org}/{space_name}",
                "build_id": build_id if id_format == "url" else None,
            },
        )

    gbserver_username = None if list_all else username
    # A shared server lists the user's own and the official artifacts by default.
    if not cli_config().is_standalone:
        # -u option with not username and not all, show all current user
        # -u option with username and not all, show specified user artifacts
        # no -u option given all current user artifacts + tag=sys-official

        user_artifacts = []
        gbserver_artifacts = []
        gbserver_username = (
            get_user(github_token).login
            if username == None and not list_all
            else username
        )

        user_artifacts = make_gbserver_call(
            lambda: get_artifacts(
                github_token,
                server_api("artifacts"),
                gbserver_username,
                build_id,
                space_name=space_default_name,
                checksum=checksum,
                tag=tags,
            )["artifacts"],
            callback,
        )

        unique_artifacts = user_artifacts
        if not list_all and username == None:

            if tags is None:
                tags = []
            tags.append("sys-official")

            gbserver_artifacts = make_gbserver_call(
                lambda: get_artifacts(
                    github_token,
                    server_api("artifacts"),
                    None,
                    build_id,
                    space_name=space_default_name,
                    checksum=checksum,
                    tag=tags,
                )["artifacts"],
                callback,
            )

        unique_by_id = {
            item["uuid"]: item for item in (user_artifacts + gbserver_artifacts)
        }
        unique_artifacts = list(unique_by_id.values())

        if callback is not None:
            callback(
                callback_event="listed_artifacts",
                callback_args={
                    "steps": 90,
                    "space": space_default_name if space_default_name else "public",
                    "space_name": f"{space_org}/{space_name}",
                    "build_id": build_id if id_format == "url" else None,
                },
            )
        unique_artifacts.sort(key=lambda x: x["created_at"])

        filtered_artifacts = format_artifact_tags(unique_artifacts)
    else:
        # ------FILTER in CLI This will be deleted with the feature flag------
        gbserver_artifacts = make_gbserver_call(
            lambda: get_artifacts(
                github_token,
                server_api("artifacts"),
                None,
                build_id,
                space_name=space_default_name,
            )["artifacts"],
            callback,
        )

        if callback is not None:
            callback(
                callback_event="listed_artifacts",
                callback_args={
                    "steps": 90,
                    "space": space_default_name if space_default_name else "public",
                    "space_name": f"{space_org}/{space_name}",
                    "build_id": build_id if id_format == "url" else None,
                },
            )

        filtered_artifacts = gbserver_artifacts
        if username == None and not list_all:
            # format tags to json
            formatted_artifacts = format_artifact_tags(gbserver_artifacts)

            # only return current user artifacts and official ones
            filtered_artifacts = [
                a
                for a in formatted_artifacts
                if a["username"] == get_user(github_token).login
            ]
        if checksum:
            # filter by the checksum
            filtered_artifacts = [
                a for a in filtered_artifacts if a["checksum"] == checksum
            ]
        if tags:
            # filter the tags archived
            filtered_artifacts = [
                a for a in filtered_artifacts if all(tag in a["tags"] for tag in tags)
            ]

        # -------END FILTER in CLI This will be deleted with the feature flag------

    if not show_archived:
        # remove archived
        filtered_artifacts = [
            a for a in filtered_artifacts if a["is_archived"] is False
        ]

    if not show_pending:
        # remove pending
        filtered_artifacts = [
            a for a in filtered_artifacts if a.get("status", "success") == "success"
        ]

    return filtered_artifacts


def artifact_archive(
    github_token: str, artifact_uuid: str, archive: bool, callback=None
):
    username = get_user(github_token).login
    if not username or not github_token:
        raise Exception(USER_NOT_LOGGED_IN_ERROR_MESSAGE)

    artifacts_url = server_api("artifacts")

    def get_resp():
        if archive:
            return archive_artifact(github_token, artifact_uuid, artifacts_url)
        else:
            return unarchive_artifact(github_token, artifact_uuid, artifacts_url)

    resp = make_gbserver_call(
        lambda: get_resp(),
        callback,
    )
    return resp


def save_origin(file_path, artifact):
    # Write to .yaml
    artifact_id = artifact["uuid"]
    artifact_uri = artifact["uri"]
    data = {"artifact_id": artifact_id, "artifact_uri": artifact_uri}
    with open(file_path, "w") as file:
        yaml.dump(data, file, default_flow_style=False)


def validate_origins(
    github_token: str,
    artifact_name: str,
    local_origins: list,
    origin: list,
    origin_list: str,
    certify_no_restrictions: bool,
    callback=None,
):
    origin_list_values = read_lines(origin_list) if origin_list != None else None
    origin_list_provided = origin_list_values and len(origin_list_values) > 0
    origin_provided = origin and len(origin) > 0
    local_origin_found = local_origins and len(local_origins) > 0
    origin_values = []
    artifacts = []
    uuid_to_uri = {}
    valid_uris = set()
    if origin_list_provided or origin_provided or local_origin_found:
        artifacts = artifact_list(
            github_token, show_pending=True, all_spaces=True, callback=callback
        )
        valid_uris = set(item["uri"] for item in artifacts)
        uuid_to_uri = {item["uuid"]: item["uri"] for item in artifacts}

    if certify_no_restrictions and origin_list_provided:
        raise Exception(
            f"❌Error: --certify-no-restrictions and --origin-list were provided. Only one can be provided. "
        )
    if certify_no_restrictions and origin_provided:
        raise Exception(
            f"❌Error: --certify-no-restrictions and --origin were provided. Only one can be provided. "
        )
    if origin_list_provided and origin_provided:
        raise Exception(
            f"❌Error: --origin and --origin-list were provided. Only one can be provided. "
        )

    if local_origin_found:
        artifact_id = local_origins[0]["artifact_id"]
        if origin_list_provided or origin_provided:
            origin_cmd = "--origin-list" if origin_list_provided else "--origin"
            if callback is not None:
                callback(
                    callback_event="origin-file",
                    callback_args={
                        "steps": 1,
                        "reason": f"A '.origin' file was found but values from '{origin_cmd}' will be used. ",
                    },
                )

            origin_values = (origin or []) + (origin_list_values or [])
        elif uuid_to_uri.get(artifact_id) != local_origins[0]["artifact_uri"]:
            raise Exception(
                f"❌Error: An 'origin' file was found. The provided artifact_id does not match the expected artifact_id retrieved from reverse lookup using the artifact_uri."
            )
        else:
            if callback is not None:
                callback_args = {
                    "steps": 1,
                    "reason": f"""📝 An "origin" file was found. Artifact '{artifact_id}' will be used as origin. """,
                }
                if certify_no_restrictions:
                    # --certify-no-restrictions is rejected with --origin, but not with an
                    # origin file: both are recorded, so tell the user.
                    callback_args["warning"] = (
                        "--certify-no-restrictions was also given: the artifact is recorded "
                        "with this origin and with your certification. To push with only the "
                        "certification, remove the origin file ('artifact.origin' under "
                        "--from-local, or '<file>.origin' next to a single file)."
                    )
                callback(callback_event="origin-file", callback_args=callback_args)

            origin_values = [item["artifact_uri"] for item in local_origins]
    elif origin_list_provided:
        origin_values = origin_list_values
    elif origin_provided:
        origin_values = origin

    if len(origin_values) > 0:
        normalized_origins = []
        for value in origin_values:
            format = parse_artifact_identifier(value)
            uri = uuid_to_uri[value] if format == "uuid" else value
            normalized_origins.append(uri)

        for uri in normalized_origins:
            if uri not in valid_uris:
                raise ValueError(f"Invalid artifact URI: {uri}")

            duplicated = find_duplicates(normalized_origins)
            if len(duplicated) > 0:
                raise ValueError(
                    f"Multiple URIs point to the same item name '{artifact_name}'"
                )

        return normalized_origins


def update_artifact(
    github_token: str,
    artifact_id: str,
    tags: Optional[list[str]] = None,
    description: str = None,
    status: str = None,
    append: bool = False,
    isUpdate: bool = False,
    callback=None,
):
    # Validate that append is not used with empty tags
    if append and tags is not None and len(tags) == 0:
        raise ValueError("--append cannot be used with empty tags")

    username = get_user(github_token).login
    if not username or not github_token:
        raise Exception(USER_NOT_LOGGED_IN_ERROR_MESSAGE)

    # Check admin permission when updating status
    if status and isUpdate:
        # Fetch artifact to get space_name
        artifact = get_artifact(github_token, artifact_id, callback)
        if not artifact:
            if callback:
                callback(
                    callback_event="error",
                    callback_args={"reason": "Artifact not found"},
                )
            return None

        # Check if user is admin in the artifact's space
        if not user_is_space_admin(github_token, artifact.get("space_name"), callback):
            if callback:
                callback(
                    callback_event="error",
                    callback_args={
                        "reason": "Only an admin for this space can update artifact status"
                    },
                )
            return None

    gbserver_artifact = update_artifact_gserver(
        artifact_id=artifact_id,
        server_api=server_api("artifacts"),
        user_token=github_token,
        description=description,
        tags=tags,
        status=status,
        append=append,
    )

    return gbserver_artifact
