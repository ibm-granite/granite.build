#!/usr/bin/env python3

# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib
import os
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, ClassVar, Dict, List, Optional, Self, Tuple, Type, Union
from urllib.parse import ParseResult, urlparse

from gbcommon.utils.template_refs import missing_variables
from gbserver.types.artifact import ArtifactType
from gbserver.types.spaceconfig import SpaceConfig
from gbserver.utils.logger import get_logger
from gbserver.utils.template import fill_template

logger = get_logger(__name__)


class URI(ABC):

    uri_handler_classes: ClassVar[Dict[str, Type[Self]]] = {}
    _thread_local = threading.local()

    def __init__(
        self: Self,
        uri: Optional[ParseResult] = None,
        context: Optional[str] = None,
        secrets: Optional[dict] = None,
        **kwargs: dict,
    ) -> None:
        """Initialize any uri"""
        self.uri = uri
        self.context = context
        self.secrets = secrets

    @staticmethod
    def get_supported_schemes() -> List[str]:
        """Return supported uri schemes as list"""
        return []

    @staticmethod
    def get_uristr(uri: Union[str, "URI"]) -> str:
        if isinstance(uri, URI):
            if uri.uri is None:
                return ""
            if hasattr(uri, "custom_str"):
                return uri.custom_str()
            return uri.uri.geturl()
        elif isinstance(uri, ParseResult):
            return uri.geturl()
        else:
            return uri

    def get_secrets(self: Self) -> Optional[dict]:
        return self.secrets

    def is_prod_safe(self: Self) -> bool:
        """Whether this URI may be registered in the PROD environment.

        Default-deny: URI types with no production-safety notion are rejected
        in PROD. Subclasses that are always safe (HfURI) override this.
        """
        return False

    def __str__(self: Self) -> str:
        return self.get_uristr(self)

    def get_metadata(self: Self) -> Any:
        return {"uri": self.get_uristr(self)}

    @staticmethod
    def _load_urihandlers() -> None:
        """Discover and register every URI handler, rebuilding the registry.

        Rebuilds ``URI.uri_handler_classes`` from scratch on each call via the
        shared :func:`~gbcommon.plugins.rebuild_registry` contract, so the method
        is idempotent and reload-safe: the in-tree scan repopulates built-ins
        with their current classes and the plugin ``discover`` pass adds external
        handlers on top, with core-wins protecting the freshly-registered
        built-ins.
        """
        from gbcommon.plugins import (
            GROUP_URI_HANDLERS,
            PluginRegistrar,
            keys_from_method,
            rebuild_registry,
        )

        # Files each URI handler under the scheme(s) it advertises. Both the
        # in-tree scan and the plugin pass register through this one registrar.
        registrar = PluginRegistrar(
            URI.uri_handler_classes,
            "URI scheme",
            keys_from_method("get_supported_schemes"),
        )
        package_dir = os.path.dirname(__file__)

        def populate() -> None:
            for filename in os.listdir(package_dir):
                if (
                    filename.endswith(".py")
                    and filename != "__init__.py"
                    and filename != "utils.py"
                    and filename != os.path.basename(__file__)
                ):
                    urihandler_modulename = filename[:-3]
                    urihandler_name = urihandler_modulename.capitalize() + "URI"
                    try:
                        module = importlib.import_module(
                            f".{urihandler_modulename}", package="gbcommon.uri"
                        )
                        if hasattr(module, urihandler_name):
                            handler_class = getattr(module, urihandler_name)
                            if isinstance(handler_class, type) and issubclass(
                                handler_class, URI
                            ):
                                registrar.add(handler_class)
                            else:
                                logger.error(
                                    f"Ignoring {urihandler_name} since it is not a subclass or URI class"
                                )
                        else:
                            logger.error(
                                f"Module {urihandler_modulename} does not contain expected uri_hander class {urihandler_name}."
                            )
                    except ImportError as e:
                        logger.error(f"Error importing module {urihandler_name}: {e}")
                    except Exception as e:
                        logger.error(
                            f"Error loading uri handler from {urihandler_name}: {e}"
                        )

            # Discover URI handlers shipped by separately-installed plugin packages.
            # Runs after the in-tree scan so the core-wins rule protects built-ins.
            registrar.discover(GROUP_URI_HANDLERS, URI)

        rebuild_registry(URI.uri_handler_classes, populate)

    @classmethod
    def get_uri_class(
        cls: Type[Self],
        uri: Union["URI", str],
        default_scheme: str = "git",
    ) -> Tuple[Type[Self], ParseResult]:
        """
        Resolve URIs into appropriate URI class.

        Returns: (URI class, URI parsed into an object)
        """
        if uri is None:
            raise ValueError("uri cannot be None")
        if isinstance(uri, str) and uri == "":
            raise ValueError("uri cannot be empty")
        if isinstance(uri, URI):
            uri = URI.get_uristr(uri)
        check_space_variables(uri, URI.get_space_config())
        uri = fill_template(uri, URI.get_space_config(), True)
        parsed_uri = urlparse(uri, default_scheme)
        if parsed_uri.scheme not in cls.uri_handler_classes:
            # After the registry lookup, so a plugin can still provide the scheme.
            if parsed_uri.scheme == REMOVED_LH_SCHEME:
                raise RemovedURIScheme(f"{LH_NO_LONGER_SUPPORTED} (uri: {uri})")
            logger.error("Unknown URI scheme %s uri: %s", parsed_uri.scheme, uri)
            raise UnknownURIScheme(f"Unknown URI scheme {parsed_uri.scheme} uri: {uri}")
        mycls = cls.uri_handler_classes[parsed_uri.scheme]
        return mycls, parsed_uri

    @classmethod
    def get_uri(
        cls: Type[Self],
        uri: Union["URI", str],
        default_scheme: str = "git",
        context: Optional[str] = None,
        secrets: Optional[dict] = None,
        **kwargs,
    ) -> Self:
        """Resolve URIs into objects"""
        mycls, parsed_uri = cls.get_uri_class(
            uri=uri,
            default_scheme=default_scheme,
        )
        return mycls(uri=parsed_uri, context=context, secrets=secrets, **kwargs)

    @abstractmethod
    def exists(self: Self, force: bool = False) -> bool:
        """Returns if the resource exists or not"""

    @abstractmethod
    def is_accessible(self) -> bool:
        """Returns if an artifact is accessible in the current context or not"""

    def hash(self) -> str:
        assert self.uri is not None, "the URI is empty"
        return hashlib.sha256(self.uri.geturl().encode()).hexdigest()

    @abstractmethod
    def pull(self: Self, dest: Path, force: bool = False) -> bool:
        """Pulls the contents of the uri to a local directory"""

    @abstractmethod
    def delete(self: Self) -> bool:
        """Delete the resource referred to by this URI.

        Returns:
            True if deletion succeeded, False on any error.
        """

    def get_artifact_type(self) -> ArtifactType:
        """Return the artifact type for this URI.

        Subclasses should override this to provide type-specific mappings.

        Returns:
            ArtifactType: UNDEFINED by default; overridden by HfURI.
        """
        return ArtifactType.UNDEFINED

    def append_path(self, path: str):
        base_path = self.uri.path.rstrip("/")  # type: ignore[union-attr]
        new_segment = path.lstrip("/")
        new_path = f"{base_path}/{new_segment}"
        self.uri = self.uri._replace(path=new_path)  # type: ignore[union-attr]

    @classmethod
    def set_space_config(cls, space_config: SpaceConfig = None):  # type: ignore[assignment]
        cls._thread_local.space_config = {
            "space": {"variables": space_config.variables, "name": space_config.name}
        }

    @classmethod
    def get_space_config(cls) -> dict:
        if cls._thread_local is not None and hasattr(cls._thread_local, "space_config"):
            return cls._thread_local.space_config
        return {}


class UnknownURIScheme(Exception):
    """Unknown URI Scheme exception"""


class RemovedURIScheme(UnknownURIScheme):
    """A scheme granite.build no longer supports (``lh://``).

    A subclass so callers that tolerate leftovers (e.g. asset store loaders
    skipping a stale ``lh://`` store) can tell it from a genuinely unknown scheme.
    """


# Lakehouse (dmf-lib) artifact storage was removed; lh:// gets a clear error.
REMOVED_LH_SCHEME = "lh"
LH_NO_LONGER_SUPPORTED = (
    "lh:// URIs are no longer supported; Lakehouse artifact storage has been removed"
)


def is_removed_lh_uri(uri: Optional[str]) -> bool:
    """Whether *uri* uses the removed ``lh://`` scheme (case-insensitive, like urlparse)."""
    return bool(uri) and urlparse(uri.strip()).scheme == REMOVED_LH_SCHEME


class UndefinedSpaceVariable(ValueError):
    """A URI references a space variable that the build's space does not define."""


def missing_space_variables(text: str, space_config: dict) -> List[str]:
    """The space variables ``text`` references that ``space_config`` doesn't define.

    Args:
        text: A URI (or other template text) as written, before rendering.
        space_config: The render context from ``URI.get_space_config()``. When it
            is empty (no space is set), nothing is reported: there is no space to
            check against.

    Returns:
        The missing variable names, sorted and without duplicates.
    """
    if not space_config:
        return []
    defined = (space_config.get("space") or {}).get("variables") or {}
    return missing_variables([text], "space", defined)


def check_space_variables(uri: str, space_config: dict) -> None:
    """Fail clearly when a URI uses a space variable its space doesn't define.

    Without this, the template fill fails with a generic "failed to use the data
    to fill the template" that doesn't say which variable is missing.

    Args:
        uri: The URI as written.
        space_config: The render context from ``URI.get_space_config()``.

    Raises:
        UndefinedSpaceVariable: ``uri`` references a variable the space lacks.
    """
    missing = missing_space_variables(uri, space_config)
    if not missing:
        return
    space = (space_config.get("space") or {}).get("name") or "?"
    raise UndefinedSpaceVariable(
        f"URI {uri!r} uses the space variable(s) {', '.join(missing)}, which space "
        f"{space!r} does not define: add them under `variables:` in the space's "
        "space.yaml, or give the URI directly"
    )
