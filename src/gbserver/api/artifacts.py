#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

from datetime import datetime, timezone
from functools import lru_cache
from typing import Annotated, Any, List, NoReturn, Optional, Tuple, cast

from fastapi import FastAPI, HTTPException, Query, Request, status
from pydantic import BaseModel, Field

from gbcommon.uri.hf import HfType, HfURI
from gbcommon.uri.uri import LH_NO_LONGER_SUPPORTED, URI, is_removed_lh_uri
from gbserver.api.utils import (
    NO_ACCESSIBLE_SPACE,
    ListAppendOrSet,
    apply_tag_update,
    confirm_can_add_to_space,
    confirm_existing_item_write_access,
    confirm_space_member_access,
    get_row_filter,
    is_super_admin,
    scope_space_name_filter,
    split_tags,
)
from gbserver.lineage.jobstats import get_lineage_store
from gbserver.lineage.lineage_reconciler import as_aware
from gbserver.lineage.uri_normalize import normalize_uri
from gbserver.spaces.hf_push_config import resolve_space_resource_group_id
from gbserver.storage.artifact_registration import (
    ArtifactRegistration,
    ArtifactRegistrationStatus,
)
from gbserver.storage.artifact_registry import (
    ChecksumConflictException,
    IArtifactRegistry,
)
from gbserver.storage.singleton_storage import get_admin_storage
from gbserver.types.artifact import ArtifactType
from gbserver.types.constants import (
    ENV_URI_SCHEME,
    REQUIRE_PROD_SAFE_ARTIFACTS,
    get_hf_token,
)
from gbserver.utils.logger import get_logger

logger = get_logger(__name__)

artifacts_api = FastAPI()


class RegisterArtifactResponse(BaseModel):
    registered: ArtifactRegistration


class BaseArtifactRequest(BaseModel):
    space_name: str
    username: str
    name: str = ""
    tags: List[str] = Field(default_factory=list)
    certified_no_restrictions: bool = False
    origin_uris: Optional[List[str]] = None
    description: str = ""
    checksum: Optional[str] = None
    status: str = str(ArtifactRegistrationStatus.SUCCESS)


def _get_artifact_registrations(
    artifact_uris: List[str], space_name: str
) -> List[ArtifactRegistration]:
    """Get the list of artifact registrations with the given uris.

    Args:
        artifact_uris (list[str]): list of registered artifact uris

    Raises:
        HTTPException: If any of the given uris were not found.

    Returns:
        _type_: list of ArtifactRegistration
    """
    if artifact_uris is None or len(artifact_uris) == 0:
        return []
    artifact_storage: IArtifactRegistry = get_admin_storage().artifact_registry
    artifacts: List[ArtifactRegistration] = []
    for artifact_uri in artifact_uris:
        artifact = artifact_storage.get_by_uri(uri=artifact_uri, space_name=space_name)
        assert isinstance(
            artifact, (type(None), ArtifactRegistration)
        ), f"invalid artifact: {artifact}"
        if artifact is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No artifact registration for the uri: '{artifact_uri}' in the space '{space_name}'",
            )
        artifacts.append(artifact)
    return artifacts


def __get_registerable_uris(uris: Optional[list[str]]) -> Tuple[list[str], list[str]]:
    if uris is None:
        return [], []
    non_reg_uris = []
    reg_uris = []
    for item_uri in uris:
        # Ignore origin uris on an environment's local file system (env://)
        if item_uri.startswith(ENV_URI_SCHEME + "://"):
            non_reg_uris.append(item_uri)
        else:
            reg_uris.append(item_uri)
    return reg_uris, non_reg_uris


def _reject_removed_lh_uri(uri: str) -> None:
    """Reject lh:// URIs: Lakehouse artifact storage has been removed."""
    if is_removed_lh_uri(uri):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail=LH_NO_LONGER_SUPPORTED
        )


def _create_and_register_artifact(
    request: Request,
    artifact_request: BaseArtifactRequest,
    uri: str,
    type: ArtifactType,
) -> RegisterArtifactResponse:
    _reject_removed_lh_uri(uri)
    # Authorize before anything below touches the requested space: the
    # origin-uri lookup would otherwise let a non-member probe that space's
    # registry, and the jobstats write would leave a lineage record in it even
    # though register_artifact's own (repeated) check then refuses the artifact.
    confirm_can_add_to_space(
        request,
        username_on_target=artifact_request.username,
        space_name=artifact_request.space_name,
    )

    art_status = _convert_status_str(artifact_request.status)

    artifact = ArtifactRegistration(
        uri=uri,
        space_name=artifact_request.space_name,
        username=artifact_request.username,
        name=artifact_request.name,
        tags=artifact_request.tags,
        type=type,
        origin_uris=artifact_request.origin_uris,
        certified_no_restrictions=artifact_request.certified_no_restrictions,
        description=artifact_request.description,
        checksum=artifact_request.checksum or "",
        status=art_status,
    )

    # Get the set of origin uris that are registerable in the artifact register.  env:// uris (environment-local paths) are not registerable.
    reg_uris, non_reg_uris = __get_registerable_uris(artifact_request.origin_uris)
    if len(reg_uris) > 0:
        # When the artifact has a set of source data used to create it,
        #   1) the artifact need not be certified with no restrictions since it was created with artifacts
        #       that presumabily have no restrictions since they are already registered.
        #   2) create a JobStats to represent that lineage.
        input_artifacts = _get_artifact_registrations(
            artifact_uris=reg_uris,
            space_name=artifact_request.space_name,
        )
        if len(input_artifacts) > 0:
            jobstats_storage = get_lineage_store()
            jobstats_storage.add_jobstats_for_original_artifact(
                artifact, input_artifacts
            )
    elif len(reg_uris) == 0 and not artifact_request.certified_no_restrictions:
        # If no origins, then we don't know how the artifact was created and the user must certify that it has no restrictions.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="When registering an artifact, you must certify that it has no restrictions",
        )
    elif len(non_reg_uris) > 0 and not artifact_request.certified_no_restrictions:
        # Non-registered origin uris (e.g. env://...), then the user must specify that these have no restrictions.
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="When registering an artifact, you must certify that it has no restrictions",
        )

    resp = register_artifact(request, artifact)

    return resp


def register_artifact(
    request: Request,
    artifact: ArtifactRegistration,
) -> RegisterArtifactResponse:
    new_artifact = artifact
    _reject_removed_lh_uri(new_artifact.uri)

    # Where required, only allow artifacts whose URI type is production-safe.
    # HfURI is always safe (HF host is env-independent); all other URI types
    # are rejected.
    if REQUIRE_PROD_SAFE_ARTIFACTS:
        uri_obj = URI.get_uri(new_artifact.uri)
        if not uri_obj.is_prod_safe():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Non-production artifacts are not allowed!",
            )

    # Protect system tags
    sys_tags, _ = split_tags(new_artifact.tags)
    if len(sys_tags) > 0 and not is_super_admin(request):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED)

    # new_artifact.username is caller-supplied and becomes the artifact's
    # attributed owner (including compliance flags like
    # certified_no_restrictions) — bind it to the caller unless a space/super
    # admin is explicitly registering on another user's behalf, the same gate
    # update_artifact/archive_artifact already apply to the stored owner. The
    # caller must also be a member of the target space.
    confirm_can_add_to_space(
        request,
        username_on_target=new_artifact.username,
        space_name=new_artifact.space_name,
    )

    storage = get_admin_storage().artifact_registry

    try:
        storage.add(new_artifact)
    except ChecksumConflictException as exc:
        conflict_uri = exc.existing_artifact.uri
        decoded = decode_uri(request, uri=conflict_uri).model_dump()
        decoded["uuid"] = exc.existing_artifact.uuid
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=decoded)
    except (
        ValueError
    ) as exc:  # Other duplication not from the DB, UUID or [uri,space_name] for example.
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    except Exception:  # On URI conflicts
        artifact_id = new_artifact.uuid
        item = storage.get_by_uuid(artifact_id)
        if item is not None:  # Duplicate UUIDs, but see above
            # Now that artifact_storage.add() checks for duplicate uuids, I don't think we get here.
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="There is already an artifact with that ID!",
            )
        else:  # For SQL implementation we can get here on URI conflict
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"There is already an artifact with the uri {artifact.uri} in space {artifact.space_name}!",
            )

    resp = RegisterArtifactResponse(registered=new_artifact)

    return resp


class ChangeArchiveResponse(BaseModel):
    artifact: ArtifactRegistration
    was_archived: bool


def set_archive_bit(
    request: Request, artifact_id: str, is_archived: bool
) -> ChangeArchiveResponse:
    storage = get_admin_storage().artifact_registry
    item = storage.get_by_uuid(artifact_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found!"
        )
    assert isinstance(item, ArtifactRegistration)
    confirm_existing_item_write_access(
        request=request,
        username_on_target=item.username,
        space_name=item.space_name,
    )
    was_archived = item.is_archived
    if was_archived != is_archived:
        item.is_archived = is_archived
        updated = storage.update_fields(item.uuid, {"is_archived": is_archived})
        if updated is not None:
            item = updated
    resp = ChangeArchiveResponse(was_archived=was_archived, artifact=item)
    return resp


@artifacts_api.put("/{artifact_id}/archive")
def archive_artifact(request: Request, artifact_id: str) -> ChangeArchiveResponse:
    return set_archive_bit(request, artifact_id, True)


@artifacts_api.put("/{artifact_id}/unarchive")
def unarchive_artifact(request: Request, artifact_id: str) -> ChangeArchiveResponse:
    return set_archive_bit(request, artifact_id, False)


class DecodedHfURIResponse(BaseModel):
    uri: str
    host: str
    owner: str
    repo: str
    revision: str
    hf_type: Optional[str] = None
    organization: Optional[str] = None
    resource_group_id: Optional[str] = None


def __get_hf_decoded_uri_response(hf_uri: HfURI) -> DecodedHfURIResponse:
    metadata = hf_uri.get_metadata()
    if metadata.get("hf_type") is not None:
        metadata["hf_type"] = str(metadata["hf_type"])
    response = DecodedHfURIResponse(**metadata)
    return response


class HFResourceGroupResponse(BaseModel):
    resource_group_name: str
    resource_group_id: str


@artifacts_api.get("/hf/resource-group")
def resolve_hf_resource_group(
    space_name: str,
    organization: str,
) -> HFResourceGroupResponse:
    """Resolve an HF Enterprise resource group name and ID from a space name."""
    rg_name = HfURI.space_name_to_resource_group_name(space_name)
    if not rg_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="space_name must not be empty",
        )
    token = get_hf_token()
    if not token:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="HF token is not configured on the server",
        )
    try:
        # Table-first: use the id cached on the space row when present, else fall
        # back to the HF API lookup and write the resolved id back onto the row.
        resolved_id = resolve_space_resource_group_id(
            space_name=space_name,
            organization=organization,
            token=token,
            resource_group_name=rg_name,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        )
    if not resolved_id:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Resource group '{rg_name}' not found in organization '{organization}'",
        )
    return HFResourceGroupResponse(
        resource_group_name=rg_name,
        resource_group_id=resolved_id,
    )


@artifacts_api.get("/decode")
def decode_uri(
    request: Request, uri: Optional[str] = None, id: Optional[str] = None
) -> DecodedHfURIResponse:
    if uri is None and id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="One of uri or id must be provided!",
        )
    elif uri is not None and id is not None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only one of uri or id can be provided!",
        )
    elif id is not None:
        artifact_storage = get_admin_storage().artifact_registry
        artifact = artifact_storage.get_by_uuid(id)
        assert isinstance(
            artifact, ArtifactRegistration
        ), f"invalid artifact: {artifact}"
        if artifact is None:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Artifact with id {id} not found",
            )
        # Deliberately stricter than read_artifact()/list_artifacts() below,
        # which only require confirm_space_member_access: decoding resolves
        # the URI into metadata NOT already present on the stored artifact
        # object those two expose to any space member -- notably
        # resource_group_id for hf:// URIs (see __get_hf_decoded_uri_response)
        # -- so member-level access here would leak more than the read paths
        # already do, not just duplicate what they show.
        confirm_existing_item_write_access(
            request=request,
            username_on_target=artifact.username,
            space_name=artifact.space_name,
        )
        uri = artifact.uri
    assert uri is not None, "uri is None"
    try:
        uriobj = URI.get_uri(uri)
    except Exception as e:
        logger.info("Cannot decode uri %s: %s", uri, e)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Received unsupported uri {uri}",
        )
    if isinstance(uriobj, HfURI):
        return __get_hf_decoded_uri_response(uriobj)
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=f"Received unsupported uri {uri}",
    )


class ListedArtifact(ArtifactRegistration):
    """An artifact as the listing returns it: the registration plus derived fields.

    ``lineage_uri`` is the artifact's identity in the lineage index (the
    normalized URI, the ``id`` of its node in ``POST /lineage/graph``), so a client
    can match graph nodes to registry entries without restating the normalization
    rules. Derived per response, never stored; ``""`` when the URI is one the
    index cannot key on.
    """

    lineage_uri: str = ""


class GetArtifactResponse(BaseModel):
    artifact: ListedArtifact


class ListArtifactsResponse(BaseModel):
    artifacts: list[ListedArtifact]


def _listed(item: ArtifactRegistration) -> ListedArtifact:
    return ListedArtifact(
        **item.model_dump(), lineage_uri=normalize_uri(item.uri or "")
    )


# Good to be after other GETs, since it might match others otherwise.
@artifacts_api.get("/")
def list_artifacts(
    request: Request,
    uri: str = "",
    username: str = "",
    build_id: str = "",
    space_name: str = "",
    is_archived: Optional[bool] = None,
    checksum: Optional[str] = None,
    tag: Annotated[
        list[str] | None, Query()
    ] = [],  # Specified as multiple tag=v1&tag=v2 in URI
    match_lineage_uri: bool = False,
) -> ListArtifactsResponse:
    scoped_space_name = scope_space_name_filter(request, space_name)
    if scoped_space_name is NO_ACCESSIBLE_SPACE:
        return ListArtifactsResponse(artifacts=[])

    row_filter = get_row_filter(
        uri=uri,
        username=username,
        created_by_build_id=build_id,
        space_name=scoped_space_name,
        is_archived=is_archived,
        checksum=checksum,
        tags=tag,
    )
    storage = get_admin_storage()
    items = cast(
        List[ArtifactRegistration], storage.artifact_registry.get_by_where(row_filter)
    )
    if uri and not items and match_lineage_uri:
        items = _by_lineage_uri(
            storage,
            uri,
            username=username,
            created_by_build_id=build_id,
            space_name=scoped_space_name,
            is_archived=is_archived,
            checksum=checksum,
            tags=tag,
        )
    return ListArtifactsResponse(artifacts=[_listed(item) for item in items])


def _by_lineage_uri(storage, uri: str, **filters) -> List[ArtifactRegistration]:
    """The artifacts whose URI normalizes to the same lineage identity as ``uri``.

    The opt-in (``match_lineage_uri=true``) fallback for a ``uri`` with no exact
    match, so a lineage graph node's ``id`` (``https://huggingface.co/...``,
    ``s3://`` for a ``cos://`` artifact) finds its registry entry. Applies
    the same filters, space scope included, as the exact lookup -- only the URI
    comparison differs. Reads the scoped candidates and compares in Python, since
    the registry stores raw URIs; it runs only when the exact match found nothing.
    Opt-in because it scans the scoped registry and can resolve to a registration
    whose raw URI differs (``cos://`` vs ``s3://``), which a caller asking for an
    exact URI -- gbcli's ``get_artifact_uri`` -- must not get.

    Normalization is memoized (:func:`_normalized`), so repeat clicks over the
    same registry do not re-parse every URI. Several registrations can share one
    identity; they come back in a fixed order -- not archived first, then newest
    -- so a caller taking the first gets the same one every time.
    """
    # The request's own uri is normalized once, uncached: it is caller-supplied
    # and unbounded, so caching it would let any client fill the cache.
    wanted = normalize_uri(uri)
    if not wanted:
        return []
    candidates = cast(
        List[ArtifactRegistration],
        storage.artifact_registry.get_by_where(get_row_filter(uri="", **filters)),
    )
    matches = [item for item in candidates if _normalized(item.uri or "") == wanted]
    # Not archived first, then newest, then by uuid: one key, so the order reads
    # directly and does not rest on two stable sorts.
    matches.sort(
        key=lambda item: (
            not item.is_archived,
            (
                as_aware(item.created_at)
                if item.created_at
                else datetime.min.replace(tzinfo=timezone.utc)
            ),
            item.uuid or "",
        ),
        reverse=True,
    )
    return matches


# Registry URIs longer than this are normalized uncached, so the cache stays
# bounded in bytes, not just in entries (16k x 2 KiB, about 32 MiB at most).
_MAX_CACHED_URI_LENGTH = 2048


def _normalized(uri: str) -> str:
    """:func:`normalize_uri`, memoized for registry URIs: it is pure, and the
    registry repeats. Never for a request's own URI (see ``_by_lineage_uri``)."""
    if len(uri) > _MAX_CACHED_URI_LENGTH:
        return normalize_uri(uri)
    return _normalized_cached(uri)


@lru_cache(maxsize=16384)
def _normalized_cached(uri: str) -> str:
    return normalize_uri(uri)


@artifacts_api.get("/tags")
def list_artifact_tags(
    request: Request,
    uri: str = "",
    username: str = "",
    build_id: str = "",
    space_name: str = "",
) -> List[str]:
    """Return the sort list of unique tag strings for the aartifacts that match the condition."""
    # In this version, it simply pulls all the artifacts and programatically takes a unique
    artifacts_response = list_artifacts(
        request, uri=uri, username=username, build_id=build_id, space_name=space_name
    )
    tags: set[str] = set()
    for artifact in artifacts_response.artifacts:
        if artifact.tags:
            tags.update(artifact.tags)
    unique_tags = list(tags)
    unique_tags.sort()
    return unique_tags


# Needs to be after /tags and /decode GET, since it will match others otherwise.
@artifacts_api.get("/{artifact_id}")
def read_artifact(request: Request, artifact_id: str) -> GetArtifactResponse:
    storage = get_admin_storage().artifact_registry
    item = storage.get_by_uuid(artifact_id)
    if item is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail="Artifact not found!"
        )
    assert isinstance(item, ArtifactRegistration)
    # Member access (not write access): list_artifacts() already returns this
    # exact object -- including its uri -- to any space member, so requiring
    # write access here protected nothing the list endpoint didn't already
    # expose; it was just an inconsistent extra 401. decode_uri(id=) below
    # stays at write access deliberately -- it resolves additional metadata
    # (e.g. resource_group_id) not present on this object.
    confirm_space_member_access(
        request=request,
        username_on_target=item.username,
        space_name=item.space_name,
    )
    resp = GetArtifactResponse(artifact=_listed(item))
    return resp


class ArtifactUpdateRequest(BaseModel):
    description: Optional[str] = None
    tags: Optional[ListAppendOrSet] = None
    status: Optional[str] = None


class ArtifactUpdateResponse(BaseModel):
    artifact: ArtifactRegistration


def _convert_status_str(status_str: str) -> ArtifactRegistrationStatus:
    try:
        art_status = ArtifactRegistrationStatus[status_str.upper()]
        return art_status
    except Exception:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Could not convert artifact status value {status_str}",
        )


# Status changes the API allows. SUCCESS is final: changing it needs backend
# (DB) access. FAILED/CANCELLED -> PENDING is a retry re-claiming the row.
_STATUS_TRANSITIONS: dict[
    ArtifactRegistrationStatus, set[ArtifactRegistrationStatus]
] = {
    ArtifactRegistrationStatus.PENDING: {
        ArtifactRegistrationStatus.SUCCESS,
        ArtifactRegistrationStatus.FAILED,
        ArtifactRegistrationStatus.CANCELLED,
    },
    ArtifactRegistrationStatus.FAILED: {ArtifactRegistrationStatus.PENDING},
    ArtifactRegistrationStatus.CANCELLED: {ArtifactRegistrationStatus.PENDING},
    ArtifactRegistrationStatus.SUCCESS: set(),
}


def _status_change_allowed(
    current: ArtifactRegistrationStatus, new: ArtifactRegistrationStatus
) -> bool:
    """Whether the API may change an artifact's status from ``current`` to ``new``.

    Args:
        current: The stored status.
        new: The requested status.

    Returns:
        True for a transition in ``_STATUS_TRANSITIONS``, or when ``new`` equals
        ``current`` (a no-op).
    """
    return new == current or new in _STATUS_TRANSITIONS.get(current, set())


def _raise_status_conflict(
    current: ArtifactRegistrationStatus, new: ArtifactRegistrationStatus
) -> NoReturn:
    """Refuse a status change ``_status_change_allowed`` rejects.

    Args:
        current: The stored status.
        new: The requested status.

    Raises:
        HTTPException: Always, with status 409.
    """
    raise HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=f"Artifact status cannot change from {current} to {new}",
    )


@artifacts_api.put("/{artifact_id}/update")
def update_artifact(
    request: Request, artifact_id: str, update: ArtifactUpdateRequest
) -> ArtifactUpdateResponse:
    read_resp = read_artifact(request, artifact_id)
    if read_resp is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Can not find artifact with id {artifact_id}!",
        )

    assert isinstance(read_resp, GetArtifactResponse)
    artifact: ArtifactRegistration = read_resp.artifact
    assert isinstance(artifact, ArtifactRegistration)

    # Make sure the user (owner or admin) has access to the artifact
    confirm_existing_item_write_access(
        request=request,
        username_on_target=artifact.username,
        space_name=artifact.space_name,
    )

    updates: dict[str, Any] = {}
    new_status = None
    if update.status:
        new_status = _convert_status_str(update.status)
        updates["status"] = new_status
    if update.description is not None:
        updates["description"] = update.description
    if update.tags:
        is_super = is_super_admin(request)
        apply_tag_update(artifact, update.tags, is_super)
        updates["tags"] = artifact.tags

    if len(updates) > 0:
        # Store the update
        storage = get_admin_storage().artifact_registry
        should_update = None
        if new_status is not None:
            target = new_status
            # Checked under the row lock, so a concurrent change can't slip past.
            should_update = lambda item: _status_change_allowed(item.status, target)
        updated = storage.update_fields(
            artifact.uuid, updates, should_update=should_update
        )
        if updated is not None:
            artifact = updated
        elif new_status is not None:
            current = storage.get_by_uuid(artifact.uuid)
            _raise_status_conflict(
                (
                    current.status
                    if isinstance(current, ArtifactRegistration)
                    else artifact.status
                ),
                new_status,
            )

    resp = ArtifactUpdateResponse(artifact=artifact)
    return resp


# HuggingFace Registration Endpoints


class HFModelRegistrationRequest(BaseArtifactRequest):
    model_id: str = ""
    organization: str = ""
    revision: Optional[str] = None


class HFDatasetRegistrationRequest(BaseArtifactRequest):
    dataset_id: str = ""
    organization: str = ""
    revision: Optional[str] = None


def _hf_uri_from_request(
    owner: str, repo: str, hf_type: HfType, revision: Optional[str]
) -> HfURI:
    """The hf:// URI a typed registration request names.

    Args:
        owner: The request's organization.
        repo: The request's model, dataset or bucket id.
        hf_type: The resource type the route registers.
        revision: The request's revision; ``None`` or ``""`` means ``main``.

    Returns:
        The URI, from :meth:`HfURI.from_parts`.

    Raises:
        HTTPException: 400 with a generic message if the fields cannot form a
            valid hf:// URI (e.g. a quote, a ``#`` or a leading ``-``); the
            reason is logged server-side only.
    """
    try:
        return HfURI.from_parts(
            owner=owner, repo=repo, hf_type=hf_type, revision=revision or "main"
        )
    except ValueError as e:
        logger.info("Rejected HF artifact registration fields: %s", e)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid HuggingFace organization, repository id or revision",
        ) from e


@artifacts_api.post("/hf/model")
def register_hf_model(
    request: Request, artifact_request: HFModelRegistrationRequest
) -> RegisterArtifactResponse:
    """Register a HuggingFace model."""
    hf_uri = _hf_uri_from_request(
        artifact_request.organization,
        artifact_request.model_id,
        HfType.MODEL,
        artifact_request.revision,
    )
    uri_str = hf_uri.get_uristr(hf_uri)

    if artifact_request.name == "":
        artifact_request.name = artifact_request.model_id

    return _create_and_register_artifact(
        request, artifact_request, uri_str, ArtifactType.MODEL
    )


@artifacts_api.post("/hf/dataset")
def register_hf_dataset(
    request: Request,
    artifact_request: HFDatasetRegistrationRequest,
) -> RegisterArtifactResponse:
    """Register a HuggingFace dataset."""
    hf_uri = _hf_uri_from_request(
        artifact_request.organization,
        artifact_request.dataset_id,
        HfType.DATASET,
        artifact_request.revision,
    )
    uri_str = hf_uri.get_uristr(hf_uri)

    if artifact_request.name == "":
        artifact_request.name = artifact_request.dataset_id

    return _create_and_register_artifact(
        request, artifact_request, uri_str, ArtifactType.DATASET
    )


class ArtifactBucketRequest(BaseArtifactRequest):
    bucket_id: str = ""
    organization: str = ""
    revision: Optional[str] = None


@artifacts_api.post("/hf/bucket")
def register_hf_bucket(
    request: Request,
    artifact_request: ArtifactBucketRequest,
) -> RegisterArtifactResponse:
    """Register a HuggingFace bucket."""
    hf_uri = _hf_uri_from_request(
        artifact_request.organization,
        artifact_request.bucket_id,
        HfType.BUCKET,
        artifact_request.revision,
    )
    uri_str = hf_uri.get_uristr(hf_uri)

    if artifact_request.name == "":
        artifact_request.name = artifact_request.bucket_id

    return _create_and_register_artifact(
        request, artifact_request, uri_str, ArtifactType.BUCKET
    )
