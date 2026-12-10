#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0


from contextlib import contextmanager
from typing import Iterator, Optional, Union

from fastapi import HTTPException, Request, status
from pydantic import BaseModel

from gbserver.spaces.space_access_manager import get_space_access_manager
from gbserver.spaces.user_spaces_list import space_access_check, space_admin_check
from gbserver.storage.storage import (
    Like,
    Pagination,
    QueryControl,
    SortOrder,
    TaggedItem,
)
from gbserver.types.constants import PUBLIC_SPACE_NAME, SYSTEM_TAG_PREFIX
from gbserver.utils.remote_files_ops import (
    RemoteFileBadRequest,
    RemoteFileError,
    RemoteFileNotFound,
    RemoteFileOpFailed,
)
from gbserver.utils.ssh_tunnel import SshTunnelError

# Maps each remote-file domain error to the HTTP status the API surfaces for it.
# The remote_files_ops module is framework-free (raises these instead of
# fastapi.HTTPException); this is the single place that layer boundary is
# translated back into HTTP. Subclasses resolve to their nearest listed base.
_REMOTE_FILE_ERROR_STATUS = {
    RemoteFileBadRequest: status.HTTP_400_BAD_REQUEST,
    RemoteFileNotFound: status.HTTP_404_NOT_FOUND,
    RemoteFileOpFailed: status.HTTP_500_INTERNAL_SERVER_ERROR,
}


@contextmanager
def translate_remote_file_errors() -> Iterator[None]:
    """Translate ``RemoteFileError`` domain errors into ``HTTPException``.

    Wrap the file-op delegate calls (``run_search``/``run_list``/``peek_file``/
    ``remote_stat``/``validate_peek_args``/…) in the ``api/`` file handlers
    with this so the shared, framework-free ``remote_files_ops`` module can
    signal failures without importing fastapi. The error's message is passed
    through verbatim as the HTTP detail (the module keeps those generic, so no
    path/identity leaks). An unrecognized ``RemoteFileError`` subclass maps to
    500 rather than escaping untranslated.
    """
    try:
        yield
    except RemoteFileError as e:
        status_code = next(
            (
                code
                for cls, code in _REMOTE_FILE_ERROR_STATUS.items()
                if isinstance(e, cls)
            ),
            status.HTTP_500_INTERNAL_SERVER_ERROR,
        )
        raise HTTPException(status_code, str(e)) from e
    except (SshTunnelError, TimeoutError) as e:
        # SSH command_timeout (slow login-node session setup) or a dropped tunnel:
        # transient, so 503 not an opaque 500. Assumes this CM only ever wraps
        # remote SSH ops; narrow the catch if a non-SSH await is ever wrapped.
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "login node is slow or unreachable; please retry",
        ) from e


def parse_name_filter(value: str) -> Union[str, Like]:
    """Parse a ``*`` wildcard filter value into an exact literal or a ``Like``.

    ``*`` matches any run of characters (AIP-160's string wildcard); ``\\*`` and
    ``\\\\`` are a literal ``*`` and ``\\`` in either case. ``%``, ``_`` and any
    other ``\\`` are literal. Without an unescaped ``*``, returns the value with
    those escapes resolved, for an exact match.

    Example: ``parse_name_filter("*sft*") == Like("%sft%")``,
    ``parse_name_filter("a\\*b") == "a*b"``.
    """
    out, literal = [], []
    wildcard = False
    i = 0
    while i < len(value):
        char = value[i]
        if char == "\\" and value[i + 1 : i + 2] in ("*", "\\"):
            # "*" isn't special in LIKE; "\\" is its escape character.
            out.append("*" if value[i + 1] == "*" else "\\\\")
            literal.append(value[i + 1])
            i += 2
            continue
        if char == "*":
            out.append("%")
            wildcard = True
        elif char in "%_\\":
            out.append("\\" + char)
        else:
            out.append(char)
        literal.append(char)
        i += 1
    return Like("".join(out)) if wildcard else "".join(literal)


def get_row_filter(**kwargs):
    filter = {}
    for key, value in kwargs.items():
        if value is not None:
            if isinstance(value, list) or isinstance(value, str):
                keep_value = len(value) > 0
            else:
                keep_value = True
            if keep_value:
                filter[key] = value
    return filter


def is_space_admin(request: Request, space_name: str) -> bool:
    """Determine if the user making the given request is an admin in the given named space."""
    username = request.state.data["user"].email
    return space_admin_check(username=username, space_name=space_name)


def is_super_admin(request: Request) -> bool:
    """Determine if the user making the given request is an admin of the public space"""
    return is_space_admin(request, PUBLIC_SPACE_NAME)


def _has_existing_item_write_access(
    request: Request, username_on_target: str, space_name: str
) -> tuple[bool, str]:
    """Decide whether the requester may modify an existing item in a space.

    Private: callers use confirm_existing_item_write_access (or catch its
    HTTPException to answer with a different status). It stays a separate
    function because test/conftest.py stubs it as the mock-mode bypass seam.

    Access is granted to the item's owner, a super admin, or an admin of the
    space. The owner shortcut is only sound when username_on_target and
    space_name come from the stored item; for a new item, where the caller
    supplies both, use confirm_can_add_to_space instead.

    Args:
        request (Request): The incoming request carrying the authenticated user.
        username_on_target (str): The stored owner of the existing item.
        space_name (str): The space the existing item belongs to.

    Raises:
        HTTPException: (400) if the user id is not found in the request.

    Returns:
        tuple[bool,str]: whether the requester has write access, and the
        requester's user id.
    """
    user_id = request.state.data["user"].login
    if user_id is None:
        # if the above dereference fails somewhere it will trigger an exception anyway
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Can not determine user id!"
        )
    is_owner = username_on_target == user_id
    if is_owner:
        return True, user_id
    has_access = is_super_admin(request) or is_space_admin(request, space_name)
    return has_access, user_id


def confirm_existing_item_write_access(
    request: Request, username_on_target: str, space_name: str
) -> None:
    """Raise an HTTP exception unless the requester may modify an existing item.

    Grants the item's owner, a super admin, or an admin of the space. Use only
    for items already stored in the space (update, archive, delete, cancel,
    ...); for adding a new item use confirm_can_add_to_space.

    Args:
        request (Request): The incoming request carrying the authenticated user.
        username_on_target (str): The stored owner of the existing item.
        space_name (str): The space the existing item belongs to.

    Raises:
        HTTPException: (400) if the user id is not found in the request.
        HTTPException: (401) if the requester is neither the owner nor an admin.
    """
    has_access, user_id = _has_existing_item_write_access(
        request, username_on_target=username_on_target, space_name=space_name
    )
    if not has_access:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"User {user_id} does not have write access to item in space {space_name}",
        )


def confirm_can_add_to_space(
    request: Request, username_on_target: str, space_name: str
) -> None:
    """Raise an HTTP exception unless the requesting user may add a new item
    (build, artifact, ...) attributed to the given username to an existing space.

    Allowed: super admins (any space, any username), admins of the space (any
    username), and members of the space acting as themselves.

    Stricter than confirm_existing_item_write_access, whose owner shortcut is only sound
    for an item that already exists in the space. For a new item the "owner" is
    the caller-supplied username, so the owner shortcut alone would let any
    user add builds/artifacts to a space they do not belong to and consume that
    space's compute and secrets. This additionally requires the requester to be
    a super admin or a member of the space (space_access_check).

    Args:
        request (Request): The incoming request carrying the authenticated user.
        username_on_target (str): The username the new item will be attributed to.
        space_name (str): Name of the existing space the item will be added to.

    Raises:
        HTTPException: if user id is not found in the request.
        HTTPException: (401) if the requester is impersonating another user without
            being an admin, or is not a member of the space.
    """
    confirm_existing_item_write_access(
        request, username_on_target=username_on_target, space_name=space_name
    )
    username_email = request.state.data["user"].email
    if not (is_super_admin(request) or space_access_check(username_email, space_name)):
        user_id = request.state.data["user"].login
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"User {user_id} is not a member of space {space_name}",
        )


def has_space_member_access(
    request: Request, username_on_target: str, space_name: str
) -> tuple[bool, str]:
    """See if the requesting user has at least read/member access to an asset
    owned/created by the given username in the given space. Broader than
    confirm_existing_item_write_access: grants access to any member of the space, not
    just the owner or a space/super admin.

    Raises:
        HTTPException: if user id is not found in the request.

    Returns:
        tuple[bool,str]: first element indicates if the requester has access and the 2nd is the user_id found in the request.
    """
    user_id = request.state.data["user"].login
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, detail="Can not determine user id!"
        )
    is_owner = username_on_target == user_id
    if is_owner:
        return True, user_id
    username_email = request.state.data["user"].email
    has_access = is_super_admin(request) or space_access_check(
        username_email, space_name
    )
    return has_access, user_id


def confirm_space_member_access(
    request: Request, username_on_target: str, space_name: str
) -> None:
    """See if the requesting user has at least read/member access to an asset
    owned/created by the given username in the given space and raise an HTTP
    exception if not.

    Raises:
        HTTPException: if user id is not found in the request.
        HTTPException: if the requesting user is not a member of the space.
    """
    has_access, user_id = has_space_member_access(
        request, username_on_target=username_on_target, space_name=space_name
    )
    if not has_access:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"User {user_id} does not have access to item in space {space_name}",
        )


class _NoAccessibleSpace:
    """Marker returned by scope_space_name_filter() when the caller has no
    accessible space to query. Callers must check for this with `is` and
    short-circuit to an empty result themselves -- it is never meant to reach
    get_row_filter()/storage.get_by_where(), so it carries no SQL-compatible
    value at all.

    Any NEW list-style endpoint that calls scope_space_name_filter() MUST add
    this exact check before touching storage:

        scoped_space_name = scope_space_name_filter(request, space_name)
        if scoped_space_name is NO_ACCESSIBLE_SPACE:
            return <the route's empty response>

    See list_builds()/count_builds() (api/builds.py), list_artifacts()
    (api/artifacts.py), and list_spaces() (api/spaces.py) for the pattern in
    place today, and test/unit/api/test_utils.py's
    test_all_scoped_routes_short_circuit_on_no_accessible_space for the
    regression test that enumerates them -- add the new route there too.
    """

    def __repr__(self) -> str:
        return "NO_ACCESSIBLE_SPACE"


NO_ACCESSIBLE_SPACE = _NoAccessibleSpace()


def scope_space_name_filter(
    request: Request, requested_space_name: str = ""
) -> Union[str, list[str], _NoAccessibleSpace]:
    """Narrow a list endpoint's space_name filter to the caller's accessible spaces.

    GET /builds/, /artifacts/, /spaces/ and their /count and /tags variants
    build their row_filter straight from query params and call
    storage.get_by_where() with no per-row authorization check — unlike the
    single-object GET routes, which load the row first and then call
    confirm_space_member_access/confirm_existing_item_write_access on it. Passing this
    function's return value as the space_name filter is what scopes those list
    routes to the caller's real space membership.

    Super admins are unrestricted and get back whatever space_name (possibly
    empty, meaning "no filter") they requested. Everyone else is restricted to
    the spaces returned by get_space_access_manager().get_user_spaces_with_access,
    intersected with any caller-supplied space_name. A requested space outside
    that set, or an empty accessible set, returns NO_ACCESSIBLE_SPACE -- callers
    must check for it with `is` and return an empty result without ever calling
    get_row_filter()/storage.get_by_where() or count() (see _NoAccessibleSpace's
    docstring for the required call-site pattern).

    Args:
        request: The current request; used to resolve the caller's identity
            and super-admin status.
        requested_space_name: The caller-supplied space_name filter, if any
            (empty string means "no specific space requested").

    Returns:
        The space_name value to pass into get_row_filter(): a single space
        name (str), a sorted list of accessible space names, or the
        NO_ACCESSIBLE_SPACE marker if the caller has no accessible space (or
        requested one outside their access).

    Raises:
        Exception: propagates uncaught from
            get_space_access_manager().get_user_spaces_with_access() -- e.g. a
            storage/DB error -- rather than being swallowed into an empty
            result. A caller-visible failure (5xx) is the correct outcome for
            a storage error here; treating it as "no access" would mask an
            outage as a silent empty list / zero count.
    """
    # Known inefficiency, deliberately not fixed here: when requested_space_name
    # is given, this still runs is_super_admin() (one round trip) and then, if
    # false, the FULL get_user_spaces_with_access() -- memberships + batched
    # spaces + public-space fallback -- just to intersect it down to one name
    # below, on what's now a hot path for every list/count/tags request with an
    # explicit space_name filter. A targeted single-space check would be
    # cheaper, but the obvious shortcut is unsafe: has_space_access() grants
    # the public space unconditionally with no row required, while
    # get_user_spaces_with_access() row-gates it (see
    # StorageSpaceAccessManager.has_space_access()'s docstring) -- reusing it
    # here would silently reintroduce that asymmetry into the list-scoping
    # path specifically. A safe fix needs get_user_spaces_with_access() itself
    # extended with an optional space_name param, so both implementations can
    # answer the single-space case with one targeted lookup while still
    # sharing the same row-gated public-space logic -- a real interface
    # change, not attempted in this pass.
    if is_super_admin(request):
        return requested_space_name
    username = request.state.data["user"].email
    accessible = {
        info.space.name
        for info in get_space_access_manager().get_user_spaces_with_access(username)
    }
    if requested_space_name:
        accessible &= {requested_space_name}
    if not accessible:
        return NO_ACCESSIBLE_SPACE
    return sorted(accessible)


def split_tags(tags: Optional[list[str]]) -> tuple[list[str], list[str]]:
    """Split the list of tags into lists of system and and non-system tags"""
    sys_tags = []
    nonsys_tags = []
    if tags is not None:
        for tag in tags:
            assert isinstance(tag, str)
            if tag.startswith(SYSTEM_TAG_PREFIX):
                sys_tags.append(tag)
            else:
                nonsys_tags.append(tag)
    return sys_tags, nonsys_tags


def get_tags_to_set(
    is_super: bool, tagged_item: TaggedItem, tags: Optional[list[str]], appending: bool
) -> list[str]:
    """Used by tag-setting APIs to determine what tags should replace the existing tags with protection and handling of system tags

    Args:
        is_super (bool): if true, the the returned tags can modify/add system tags.
        tagged_item (Any): the items with a 'tags' attribute that we will set with the returned value
        tags (Optional[list[str]]): new tag values to either set or append.
        appending (bool): true if the tags will be appended, otherwise they are to be set and overwrite tag values.

    Raises:
        HTTPException: if setting or appending system tags as a non-admin
        HTTPException: if removing system tags as a non-admin via a non-append call.

    Returns:
        list[str]: list of tags to be applied to the tagged item to effect the requested change.
    """
    existing_sys_tags, existing_user_tags = split_tags(tagged_item.tags)
    new_sys_tags, new_user_tags = split_tags(tags)
    if len(new_sys_tags) != 0 and not is_super:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Can not set or append system tags as a non-admin",
        )

    new_tags = []
    if appending:
        # When appending, keep everything and add more
        new_tags.extend(existing_sys_tags)
        new_tags.extend(new_sys_tags)
        new_tags.extend(existing_user_tags)
        new_tags.extend(new_user_tags)
    else:
        # When setting: preserve existing system tags (unless super user), set user tags to new values
        if not is_super:
            # Always preserve system tags for non-super users
            new_tags.extend(existing_sys_tags)
        else:
            # Add any new system tags (only works for super users)
            new_tags.extend(new_sys_tags)
        new_tags.extend(new_user_tags)  # Set user tags to the new values

    return new_tags


class ListAppendOrSet(BaseModel):
    """Holds a request to either set or append tags to a given TaggedItem."""

    append: Optional[list[str]] = None
    set: Optional[list[str]] = None


def apply_tag_update(
    tagged_item: TaggedItem, tag_update: ListAppendOrSet, is_super_user: bool
):
    """Apply tags set or append request to the given tagged item, with protections for system tags.

    Args:
        tagged_item (TaggedItem): item holding tags to modify
        tag_update (ListAppendOrSet): specifies set or appending of tags.
        is_super_user (bool): true if modification of system tags should be allowed.

    Raises:
        HTTPException: When trying to both append and set tags.
        HTTPException: When trying to modify system tags as a non-super user.
    """
    if tag_update.append and tag_update.set:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Can not both append to and set the tags!",
        )
    if tag_update.append:
        tagged_item.tags = get_tags_to_set(
            is_super_user, tagged_item, tag_update.append, True
        )
    elif tag_update.set or tag_update.set == []:
        tagged_item.tags = get_tags_to_set(
            is_super_user, tagged_item, tag_update.set, False
        )


def get_query_control(
    sort_order_specs: Optional[list[str]], page_index: int, page_size: int
) -> Optional[QueryControl]:
    """Parse the given params to create the QueryControl option, or None if no relevant parameters.
    Pagination is generated only when page_index >=0 and page_size > 0.
    Ordering is generated only when the list of sort specs is non-zero length.
    If both fail the above conditions None is returned.

    Args:
        sort_order_specs (list[str]): List of strings in the form <column>[:(asc|desc)]
        page_index (int): specifies the 0-based page index.
        page_size (int): specifies the page size.

    Raises:
        HTTPException: If any of the sorted_by_specs are malformed.

    Returns:
        Optional[QueryControl]: None if no ordering or pagination is specified, otherwise a QueryControl with 1 or both controls contained.
    """
    if sort_order_specs and len(sort_order_specs) > 0:
        sort_orders = []
        for spec in sort_order_specs:
            try:
                so = SortOrder.parse(spec)
                sort_orders.append(so)
            except Exception as e:
                raise HTTPException(
                    status.HTTP_400_BAD_REQUEST, f"Can't parse sort order spec: {e}"
                )
    else:
        sort_orders = None

    pagination = (
        None
        if page_index < 0 or page_size <= 0
        else Pagination(index=page_index, size=page_size)
    )

    query_control = (
        None
        if pagination is None and sort_orders is None
        else QueryControl(sort_orders=sort_orders, pagination=pagination)
    )

    return query_control
