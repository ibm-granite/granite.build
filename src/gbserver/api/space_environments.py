# SPDX-License-Identifier: Apache-2.0

"""REST routes for a space's compute environments (``gb environment``).

Mounted on the spaces app (``/api/v1/spaces``):

* ``GET    /{space}/environments[?all=true]``        list
* ``GET    /{space}/environments/{env_path}``        describe
* ``PUT    /{space}/environments/{env_path}``        create / replace
* ``DELETE /{space}/environments/{env_path}``        remove

Reads need the visibility of ``GET /{space}``; writes need space admin (or
super-admin). Only file:// and db:// (``gb_spaces`` snapshot) spaces are
supported; a git-backed space answers 400.
"""

from contextlib import contextmanager
from dataclasses import asdict
from typing import Annotated, Iterator, List, Optional

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel

from gbserver.api.spaces import require_space_admin, require_space_visible
from gbserver.spaces.environment_store import SpaceTreeError
from gbserver.spaces.space_environments import (
    EnvironmentConflict,
    EnvironmentContentError,
    EnvironmentNotFound,
    EnvironmentPathError,
    create_environment,
    describe_environment,
    list_environments,
    normalize_env_path,
    remove_environment,
)

router = APIRouter()

_WRITE_ACTION = "change environments of the space"


class EnvironmentInfoModel(BaseModel):
    """One environment visible in a space."""

    path: str
    name: Optional[str] = None
    type: Optional[str] = None
    subtype: Optional[str] = None
    source: str
    shadowed: bool = False


class ListEnvironmentsResponse(BaseModel):
    environments: List[EnvironmentInfoModel]
    # base_uris entries not scanned (remote schemes such as git).
    unscanned_base_uris: List[str] = []


class DescribeEnvironmentResponse(BaseModel):
    path: str
    source: str
    content: str


class CreateEnvironmentRequest(BaseModel):
    content: str
    force: bool = False
    dry_run: bool = False


class EnvironmentChangeResponse(BaseModel):
    path: str
    uri: str
    replaced: bool = False
    dry_run: bool = False
    warnings: List[str] = []


@contextmanager
def _http_errors() -> Iterator[None]:
    """Map environment errors to HTTP answers (their messages are client-safe)."""
    try:
        yield
    except EnvironmentNotFound as e:
        raise HTTPException(status.HTTP_404_NOT_FOUND, detail=str(e)) from e
    except EnvironmentConflict as e:
        raise HTTPException(status.HTTP_409_CONFLICT, detail=str(e)) from e
    except (EnvironmentPathError, EnvironmentContentError, SpaceTreeError) as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, detail=str(e)) from e


@router.get("/{space_name}/environments")
def list_space_environments(
    request: Request,
    space_name: str,
    include_inherited: Annotated[bool, Query(alias="all")] = False,
) -> ListEnvironmentsResponse:
    """List the space's environments; with ``all``, also inherited ones."""
    row = require_space_visible(request, space_name)
    with _http_errors():
        infos, skipped = list_environments(row, include_inherited=include_inherited)
    return ListEnvironmentsResponse(
        environments=[EnvironmentInfoModel(**asdict(i)) for i in infos],
        unscanned_base_uris=skipped,
    )


@router.get("/{space_name}/environments/{env_path:path}")
def describe_space_environment(
    request: Request, space_name: str, env_path: str
) -> DescribeEnvironmentResponse:
    """The environment.yaml the space resolves ``env_path`` to, and its source."""
    row = require_space_visible(request, space_name)
    with _http_errors():
        path = normalize_env_path(env_path)
        content, source = describe_environment(row, path)
    return DescribeEnvironmentResponse(path=path, source=source, content=content)


@router.put("/{space_name}/environments/{env_path:path}")
def create_space_environment(
    request: Request, space_name: str, env_path: str, body: CreateEnvironmentRequest
) -> EnvironmentChangeResponse:
    """Create (or with ``force`` replace) an environment. Requires space admin."""
    row = require_space_admin(request, space_name, _WRITE_ACTION)
    with _http_errors():
        change = create_environment(
            row, env_path, body.content, body.force, body.dry_run
        )
    return EnvironmentChangeResponse(**asdict(change))


@router.delete("/{space_name}/environments/{env_path:path}")
def remove_space_environment(
    request: Request,
    space_name: str,
    env_path: str,
    recursive: bool = False,
    dry_run: bool = False,
) -> EnvironmentChangeResponse:
    """Remove an environment of the space itself. Requires space admin."""
    row = require_space_admin(request, space_name, _WRITE_ACTION)
    with _http_errors():
        change = remove_environment(row, env_path, recursive, dry_run)
    return EnvironmentChangeResponse(**asdict(change))
