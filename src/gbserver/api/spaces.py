#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

from typing import List, Literal, cast

from fastapi import FastAPI, HTTPException, Request, status
from pydantic import BaseModel

from gbserver.api.utils import (
    NO_ACCESSIBLE_SPACE,
    get_row_filter,
    is_space_admin,
    is_super_admin,
    scope_space_name_filter,
)
from gbserver.spaces.user_spaces_list import user_spaces_list
from gbserver.storage.singleton_storage import get_admin_storage
from gbserver.storage.stored_space import StoredSpace
from gbserver.storage.stored_space_user import StoredSpaceUser

spaces_api = FastAPI()


class ListSpacesResponse(BaseModel):
    spaces: list[StoredSpace]


class AddMemberRequest(BaseModel):
    username: str
    role: Literal["admin", "member"]


class UpdateMemberRequest(BaseModel):
    role: Literal["admin", "member"]


class AddMemberResponse(BaseModel):
    member: StoredSpaceUser


class ListMembersResponse(BaseModel):
    members: list[StoredSpaceUser]


def require_space_admin(request: Request, space_name: str, action: str) -> StoredSpace:
    """Verify that the caller is an admin of the given space (or super-admin).

    Args:
        request: The request.
        space_name: The space.
        action: What admin access is needed for, e.g. "manage space members".

    Returns:
        The space's row.

    Raises:
        HTTPException: 404 if the named space does not exist; 401 if the
            requesting user is neither admin of the space nor super-admin.
    """
    storage = get_admin_storage()
    space = storage.space_storage.get_by_name(space_name)
    if space is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Space '{space_name}' not found",
        )
    if not (is_space_admin(request, space_name) or is_super_admin(request)):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Admin access required to {action}",
        )
    return space


def require_space_visible(request: Request, space_name: str) -> StoredSpace:
    """The space's row, if the caller may see it (as GET /{space_name}).

    Raises:
        HTTPException: 404 if the space does not exist or is not visible to
            the caller (the same answer, so existence is not disclosed).
    """
    not_found = HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Space '{space_name}' not found",
    )
    if scope_space_name_filter(request, space_name) is NO_ACCESSIBLE_SPACE:
        raise not_found
    space = get_admin_storage().space_storage.get_by_name(space_name)
    if space is None:
        raise not_found
    return space


def _require_member_management_access(request: Request, space_name: str) -> None:
    """Verify that the caller can manage members of the given space.

    Raises HTTPException with:
    - 404 if the named space does not exist
    - 401 if the requesting user is neither admin of the space nor super-admin
    """
    require_space_admin(request, space_name, "manage space members")


@spaces_api.get("/")
def list_spaces(
    request: Request,
    name: str = "",
) -> ListSpacesResponse:
    scoped_name = scope_space_name_filter(request, name)
    if scoped_name is NO_ACCESSIBLE_SPACE:
        return ListSpacesResponse(spaces=[])
    storage = get_admin_storage()
    row_filter = get_row_filter(name=scoped_name)
    items = cast(List[StoredSpace], storage.space_storage.get_by_where(row_filter))
    # Snapshot archives can be MBs per space; GET /{space_name} returns them.
    resp = ListSpacesResponse(spaces=[item.without_archives() for item in items])
    return resp


@spaces_api.get("/spaces_for_user")
def spaces_for_user(request: Request):
    """Get a user's spaces with admin details.

    No try/except here on purpose: there's no legitimate "not found" case for
    this route (a user with zero spaces just gets an empty list), and a real
    storage error must surface as a 5xx rather than being caught and turned
    into a wrong status code -- the previous broad except did exactly that,
    converting a transient DB error into a misleading 404.
    """
    username = request.state.data["user"].email
    return {"spaces": user_spaces_list(username)}


@spaces_api.get("/{space_name}")
def get_space(request: Request, space_name: str) -> StoredSpace:
    """Get one space, including its stored snapshot archives (if db-backed).

    Visible to the same callers as GET / lists it to; anyone else gets the
    same 404 as a missing space.
    """
    return require_space_visible(request, space_name)


@spaces_api.get("/{space_name}/members")
def list_members(request: Request, space_name: str) -> ListMembersResponse:
    """List all members of a space. Requires space admin or super-admin."""
    _require_member_management_access(request, space_name)
    members = get_admin_storage().space_user_storage.get_by_space(space_name)
    return ListMembersResponse(members=members)


@spaces_api.post("/{space_name}/members", status_code=status.HTTP_201_CREATED)
def add_member(
    request: Request, space_name: str, body: AddMemberRequest
) -> AddMemberResponse:
    """Add a member to a space. Requires space admin or super-admin."""
    _require_member_management_access(request, space_name)
    storage = get_admin_storage()
    existing = storage.space_user_storage.get_by_space_and_username(
        space_name, body.username
    )
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"User '{body.username}' is already a member of space '{space_name}'",
        )
    new_member = StoredSpaceUser(
        space_name=space_name, username=body.username, role=body.role
    )
    storage.space_user_storage.add(new_member)
    return AddMemberResponse(member=new_member)


@spaces_api.patch("/{space_name}/members/{username}")
def update_member(
    request: Request, space_name: str, username: str, body: UpdateMemberRequest
) -> AddMemberResponse:
    """Update a space member's role. Requires space admin or super-admin."""
    _require_member_management_access(request, space_name)
    storage = get_admin_storage()
    member = storage.space_user_storage.get_by_space_and_username(space_name, username)
    if member is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User '{username}' is not a member of space '{space_name}'",
        )
    member.role = body.role
    storage.space_user_storage.update(member)
    return AddMemberResponse(member=member)


@spaces_api.delete("/{space_name}/members/{username}")
def delete_member(request: Request, space_name: str, username: str):
    """Remove a member from a space. Requires space admin or super-admin."""
    _require_member_management_access(request, space_name)
    storage = get_admin_storage()
    member = storage.space_user_storage.get_by_space_and_username(space_name, username)
    if member is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"User '{username}' is not a member of space '{space_name}'",
        )
    storage.space_user_storage.delete(member.uuid)
    return {"result": "success"}
