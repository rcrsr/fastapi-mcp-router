"""Resource registry for MCP resource registration and management.

This module provides resource registration and provider management for the
Model Context Protocol (MCP). It supports both decorator-based function
registration with URI templates and provider-based registration via the
ResourceProvider ABC.

Classes:
    Resource: Data model for a concrete resource
    ResourceTemplate: Data model for a URI-templated resource
    ResourceContents: Data model for resource content (text or binary)
    ResourceProvider: Abstract base class for resource providers
    FileResourceProvider: Local filesystem resource provider
    ResourceRegistry: Registry for MCP resource registration and execution
"""

import asyncio
import base64
import errno
import json
import logging
import math
import os
import re
import stat
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from inspect import Parameter, iscoroutinefunction
from pathlib import Path
from time import monotonic
from typing import cast

from fastapi import BackgroundTasks, Request
from fastapi.dependencies.models import Dependant

from fastapi_mcp_router.exceptions import INTERNAL_ERROR, INVALID_PARAMS, METHOD_NOT_FOUND, MCPError, ToolError
from fastapi_mcp_router.injection import (
    _build_dependant,
    _depends_marker,
    _reject_bare_decorator,
    _resolved_signature,
    _solve_handler_dependencies,
    _tool_error_as_mcp_error,
)
from fastapi_mcp_router.types import F, Icon, require_icon_models

logger = logging.getLogger(__name__)

_FILE_SIZE_LIMIT = 10 * 1024 * 1024  # 10 MB in bytes
_MAX_URI_LENGTH = 2048


def _check_uri_length(uri: str) -> None:
    """Reject a resource URI longer than the cap, without echoing it.

    Args:
        uri: The resource URI from a request.

    Raises:
        MCPError: -32602 if the URI is longer than 2,048 characters.
    """
    if len(uri) > _MAX_URI_LENGTH:
        raise MCPError(code=INVALID_PARAMS, message=f"Resource URI exceeds {_MAX_URI_LENGTH} characters")


_DEFAULT_ALLOWED_EXTENSIONS = {".txt", ".md", ".json", ".yaml"}


@dataclass
class Resource:
    """A concrete MCP resource.

    Attributes:
        uri: Resource URI (unique identifier)
        name: Human-readable resource name
        description: Human-readable resource description
        mime_type: Optional MIME type for the resource content
        icons: Optional list of validated Icon descriptors. Only emitted in
            resources/list for clients negotiating a protocol version that
            supports icons.
    """

    uri: str
    name: str
    description: str
    mime_type: str | None = None
    icons: list[Icon] | None = None


@dataclass
class ResourceTemplate:
    """An MCP resource template using simple {name} placeholders (RFC 6570 level 1).

    Attributes:
        uri_template: URI template with simple {name} placeholders (RFC 6570 level 1)
        name: Human-readable resource name
        description: Human-readable resource description
        mime_type: Optional MIME type for the resource content
        icons: Optional list of validated Icon descriptors. Only emitted in
            resources/templates/list for clients negotiating a protocol
            version that supports icons.
    """

    uri_template: str
    name: str
    description: str
    mime_type: str | None = None
    icons: list[Icon] | None = None


@dataclass
class ResourceContents:
    """MCP resource content payload.

    Exactly one of text or blob must be set; construction raises ValueError
    otherwise. An empty string counts as set.

    Attributes:
        uri: Resource URI this content belongs to
        mime_type: Optional MIME type for the content
        text: Text content (mutually exclusive with blob)
        blob: Base64-encoded binary content (mutually exclusive with text)
    """

    uri: str
    mime_type: str | None = None
    text: str | None = None
    blob: str | None = None

    def __post_init__(self) -> None:
        """Reject contents that set neither or both of text and blob.

        Raises:
            ValueError: If text and blob are both None or both set.
        """
        if (self.text is None) == (self.blob is None):
            raise ValueError(f"ResourceContents for {self.uri!r} needs exactly one of text or blob")


class ResourceProvider(ABC):
    """Abstract base class for MCP resource providers.

    Implement this interface to expose a collection of resources from any
    backing store (filesystem, database, remote API, etc.).

    Example:
        >>> class MyProvider(ResourceProvider):
        ...     async def list_resources(self) -> list[Resource]:
        ...         return [Resource(uri="my://item", name="item", description="An item")]
        ...
        ...     async def read_resource(self, uri: str) -> ResourceContents:
        ...         return ResourceContents(uri=uri, text="content")
        ...
        ...     async def subscribe(self, uri: str) -> bool:
        ...         return False
        ...
        ...     async def unsubscribe(self, uri: str) -> bool:
        ...         return False
        ...
        ...     # watch() is optional; omit it to inherit the default no-op iterator
    """

    @abstractmethod
    async def list_resources(self) -> list[Resource]:
        """Enumerate all resources available from this provider.

        Returns:
            List of Resource objects this provider exposes

        Raises:
            MCPError: Reaches the client unchanged
            ToolError: Becomes -32603 keeping its message and ``data["details"]``
            Exception: Any other exception becomes -32603 with a fixed message and is logged
        """

    @abstractmethod
    async def read_resource(self, uri: str) -> ResourceContents:
        """Read the content of a resource by URI.

        Args:
            uri: Resource URI to read

        Returns:
            ResourceContents with text or blob content

        Raises:
            MCPError: If the resource cannot be read; reaches the client unchanged
            ToolError: Becomes -32603 keeping its message and ``data["details"]``
            Exception: Any other exception becomes -32603 with a fixed message and is logged
        """

    @abstractmethod
    async def subscribe(self, uri: str) -> bool:
        """Subscribe to change notifications for a resource.

        Args:
            uri: Resource URI to subscribe to

        Returns:
            True if subscriptions are supported, False otherwise
        """

    @abstractmethod
    async def unsubscribe(self, uri: str) -> bool:
        """Unsubscribe from change notifications for a resource.

        Args:
            uri: Resource URI to unsubscribe from

        Returns:
            True if unsubscription succeeded, False otherwise
        """

    async def watch(self) -> AsyncIterator[Resource]:
        """Async generator yielding resources as they change.

        Optional override. Returns an empty async iterator by default.
        Subclasses that support live watching should override this method.

        Returns:
            AsyncIterator of changed Resource objects; empty by default
        """
        return
        yield  # pragma: no cover


class _ResourceDefinition:
    """Internal storage for function-based resource handler metadata.

    Attributes:
        uri_template: URI template string with {param} placeholders
        name: Resource name
        description: Resource description
        mime_type: Optional MIME type
        handler: Async callable that returns resource content
        pattern: Compiled regex for matching incoming URIs
        param_names: Ordered list of parameter names from the template
        icons: Optional list of validated Icon descriptors
        dependant: FastAPI dependency graph of the handler's Depends parameters, or None
    """

    def __init__(
        self,
        uri_template: str,
        name: str,
        description: str,
        handler: Callable,
        param_names: list[str],
        pattern: re.Pattern,
        mime_type: str | None = None,
        icons: list[Icon] | None = None,
        dependant: Dependant | None = None,
    ) -> None:
        """Initialize resource definition.

        Args:
            uri_template: URI template with {param} placeholders
            name: Resource name
            description: Resource description
            handler: Async callable implementing resource logic
            mime_type: Optional MIME type
            icons: Optional list of validated Icon descriptors
            param_names: Ordered placeholder names from the compiled template
            pattern: Compiled regex for the template
            dependant: FastAPI dependency graph of the handler's Depends parameters, or None
        """
        self.uri_template = uri_template
        self.name = name
        self.description = description
        self.mime_type = mime_type
        self.icons = icons
        self.handler = handler
        self.dependant = dependant
        self.param_names = param_names
        self.pattern = pattern


def _compile_uri_template(uri_template: str) -> tuple[list[str], re.Pattern]:
    """Compile a URI template into a regex pattern and parameter name list.

    Converts simple {name} placeholders (RFC 6570 level 1) into named regex
    capture groups. All other characters in the template are treated as
    literals and regex-escaped.

    Args:
        uri_template: URI template string, e.g. "docs://{slug}"

    Returns:
        Tuple of (param_names, compiled_pattern) where param_names is an
        ordered list of parameter names extracted from the template.

    Raises:
        ValueError: If a brace remains outside a simple {name} placeholder
            (e.g. operator expansion like {+path}, or an unbalanced brace),
            or if two placeholders share a path segment (no "/" between them),
            a placeholder name is not a valid identifier, or a name repeats.

    Example:
        >>> names, pattern = _compile_uri_template("docs://{slug}")
        >>> m = pattern.fullmatch("docs://readme")
        >>> m.group("slug")
        'readme'
    """
    param_names: list[str] = []
    regex_parts: list[str] = []
    literals: list[str] = []
    last_end = 0

    for match in re.finditer(r"\{(\w+)\}", uri_template):
        # Escape the literal part before this placeholder
        literal = uri_template[last_end : match.start()]
        literals.append(literal)
        regex_parts.append(re.escape(literal))
        param_name = match.group(1)
        if not param_name.isidentifier():
            raise ValueError(f"Unsupported URI template {uri_template!r}: invalid placeholder name {param_name!r}")
        if param_name in param_names:
            raise ValueError(f"Unsupported URI template {uri_template!r}: duplicate placeholder name {param_name!r}")
        param_names.append(param_name)
        regex_parts.append(f"(?P<{param_name}>[^/\\n]+)")
        last_end = match.end()

    # Append any remaining literal suffix
    remaining = uri_template[last_end:]
    literals.append(remaining)
    if remaining:
        regex_parts.append(re.escape(remaining))

    # Any brace left in a literal segment is an unsupported expression or a typo.
    if any("{" in segment or "}" in segment for segment in literals):
        raise ValueError(f"Unsupported URI template {uri_template!r}: only simple {{name}} placeholders are supported")

    # A placeholder matches one segment; two in one segment would match quadratically.
    if any("/" not in between for between in literals[1:-1]):
        raise ValueError(
            f"Unsupported URI template {uri_template!r}: at most one placeholder per path segment is supported"
        )

    pattern = re.compile("".join(regex_parts))
    return param_names, pattern


def _template_shape(uri_template: str) -> str:
    """Return the template with placeholder names erased, so ``docs://{a}`` equals ``docs://{b}``."""
    return re.sub(r"\{\w+\}", "{}", uri_template)


def _check_template_matches_handler(uri_template: str, param_names: list[str], func: Callable) -> None:
    """Reject a handler whose signature disagrees with its URI template placeholders.

    Args:
        uri_template: The compiled URI template, used in error messages.
        param_names: Placeholder names extracted from the template.
        func: Resource handler function.

    Raises:
        ValueError: If a placeholder names a handler parameter that is not
            regular or keyword-only (positional-only, ``*args`` or ``**kwargs``
            itself), if a placeholder names no parameter and the handler has no
            ``**kwargs``, or if a keyword-capable or positional-only parameter
            has no default, is no placeholder and carries no
            ``Depends``/``Security`` marker.
    """
    where = f"Resource template {uri_template!r}"
    params = _resolved_signature(func).parameters
    keyword_capable = (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
    has_var_keyword = any(param.kind is Parameter.VAR_KEYWORD for param in params.values())
    for placeholder in param_names:
        param = params.get(placeholder)
        if param is not None and param.kind not in keyword_capable:
            raise ValueError(
                f"{where}: placeholder {placeholder!r} names a {param.kind.description} parameter, "
                "but placeholders are passed by keyword. "
                f"Make {placeholder!r} a regular or keyword-only parameter"
            )
        if param is None and not has_var_keyword:
            handler_params = [n for n, p in params.items() if p.kind not in (Parameter.VAR_POSITIONAL,)]
            raise ValueError(
                f"{where}: placeholder {placeholder!r} matches no keyword parameter of the handler "
                f"(parameters: {', '.join(repr(n) for n in handler_params) or 'none'}). "
                f"Rename a parameter to {placeholder!r} (not positional-only) or accept **kwargs"
            )
    for pname, param in params.items():
        if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD) or param.default is not Parameter.empty:
            continue
        if pname in param_names or _depends_marker(param) is not None:
            continue
        raise ValueError(
            f"{where}: required parameter {pname!r} is not a placeholder and has no Depends() marker. "
            f"Add {{{pname}}} to the template, give it a default, or obtain it through a dependency "
            "(read the request through a dependency)"
        )


class FileResourceProvider(ResourceProvider):
    """Local filesystem resource provider with sandboxed access.

    Provides read access to files under a root directory. Access is restricted
    to files with allowed extensions and enforces a 10 MB file size limit. Path
    traversal attempts using ".." segments are rejected. The size limit is
    enforced on the bytes actually read.

    Trust boundary: root_path must not be writable by untrusted parties. A
    symlink or file swapped in between the checks and the open is followed, and
    a hard link to a file outside the root is not rejected.

    URIs are always relative to root_path: list_resources returns
    "file:///<path relative to root_path>" and no part of the absolute root
    appears in any Resource field. read_resource strips an optional "file://"
    prefix and all leading "/", so "file:///a.md", "file://a.md" and "a.md" are
    equal. Absolute filesystem paths are not accepted.

    Register one provider per URI prefix (for example "file:///"): dispatch is
    first match wins, so several FileResourceProviders with different roots
    under the same prefix are unsupported.

    By default every list_resources call walks the tree, except that concurrent calls on
    one event loop share one in-flight walk and the Resource objects are shared across
    those calls. Pass ``list_cache_ttl_seconds`` to reuse
    one walk for that many seconds; files added or removed meanwhile show up only after
    the TTL expires, so staleness is bounded by the TTL. With a TTL set, the provider's lock binds
    to the first event loop that contends on it, so do not share one instance across event loops.

    Attributes:
        root_path: Resolved absolute root directory for all file access
        allowed_extensions: Set of permitted file extensions (with leading dot)
        list_cache_ttl_seconds: Seconds a listing is reused, or None when listings are never cached

    Example:
        >>> provider = FileResourceProvider(root_path="/data/docs")
        >>> resources = await provider.list_resources()
        >>> contents = await provider.read_resource("file:///readme.md")
        >>> print(contents.text)
    """

    def __init__(
        self,
        root_path: str | Path,
        allowed_extensions: set[str] | None = None,
        list_cache_ttl_seconds: float | None = None,
    ) -> None:
        """Initialize FileResourceProvider.

        Args:
            root_path: Root directory for sandboxed file access
            allowed_extensions: Permitted file extensions (default: {".txt", ".md", ".json", ".yaml"})
            list_cache_ttl_seconds: Seconds to reuse a directory listing. None (default) walks the tree on
                every call, except that concurrent calls on one event loop share one in-flight walk.
                Listing staleness is bounded by this TTL.

        Raises:
            ValueError: If list_cache_ttl_seconds is not a positive, finite number
        """
        if list_cache_ttl_seconds is not None and not (
            isinstance(list_cache_ttl_seconds, int | float)
            and not isinstance(list_cache_ttl_seconds, bool)
            and math.isfinite(list_cache_ttl_seconds)
            and list_cache_ttl_seconds > 0
        ):
            raise ValueError(
                "list_cache_ttl_seconds must be a positive, finite number of seconds or None, "
                f"got {list_cache_ttl_seconds!r}"
            )
        self.root_path = Path(root_path).resolve()
        self.allowed_extensions: set[str] = (
            allowed_extensions if allowed_extensions is not None else set(_DEFAULT_ALLOWED_EXTENSIONS)
        )
        self.list_cache_ttl_seconds = list_cache_ttl_seconds
        self._list_cache: list[Resource] | None = None
        self._list_cached_at = 0.0
        self._list_lock = asyncio.Lock()
        self._inflight_walks: dict[asyncio.AbstractEventLoop, asyncio.Task[list[Resource]]] = {}

    async def list_resources(self) -> list[Resource]:
        """List every file under root_path that read_resource accepts.

        The whole directory walk runs in one worker thread so it never blocks the event loop.
        With ``list_cache_ttl_seconds`` set, the listing is reused until the TTL expires and concurrent
        callers share one walk. Without a TTL, concurrent callers on the same event loop
        also share one in-flight walk, while a call starting after it finishes walks again. A call
        that joins a running walk can get a listing that predates the call by up to one walk.

        A symlink that leaves the root or points to a disallowed extension is skipped. The entry's own
        suffix is checked too, so a symlink without an allowed suffix (e.g. ``latest`` -> ``v1.md``)
        is not listed.

        Returns:
            List of Resource objects for each accessible file, each with a
            "file:///" URI relative to root_path. With ``list_cache_ttl_seconds`` set, the list is a
            fresh copy but its Resource objects are shared across cached and concurrent calls, so treat them
            as read-only

        Example:
            >>> provider = FileResourceProvider("/docs")
            >>> resources = await provider.list_resources()
        """
        if self.list_cache_ttl_seconds is None:
            return list(await asyncio.shield(self._shared_walk()))
        cached = self._fresh_list_cache()
        if cached is None:
            async with self._list_lock:
                # Another caller may have refreshed the cache while this one waited for the lock
                cached = self._fresh_list_cache()
                if cached is None:
                    # Stamp before the walk so staleness is bounded by the TTL, not TTL plus walk time
                    started = monotonic()
                    cached = await asyncio.to_thread(self._list_resources_sync)
                    self._list_cache = cached
                    self._list_cached_at = started
        return list(cached)

    def _shared_walk(self) -> asyncio.Task[list[Resource]]:
        """Return the in-flight walk task on this loop, starting one when none is running.

        Each event loop has its own slot, so a task from another loop is never joined or replaced.
        The slot is cleared when the walk finishes, so no listing is retained between calls.
        """
        loop = asyncio.get_running_loop()
        task = self._inflight_walks.get(loop)
        if task is not None and not task.done():
            return task
        task = loop.create_task(asyncio.to_thread(self._list_resources_sync))
        task.add_done_callback(self._finish_walk)
        self._inflight_walks[loop] = task
        return task

    def _finish_walk(self, done: asyncio.Task[list[Resource]]) -> None:
        """Clear the loop's walk slot and consume the walk's exception.

        Consuming the exception keeps a failed walk whose callers were all cancelled from being
        logged as unretrieved.
        """
        loop = done.get_loop()
        if self._inflight_walks.get(loop) is done:
            del self._inflight_walks[loop]
        if not done.cancelled():
            done.exception()

    def _fresh_list_cache(self) -> list[Resource] | None:
        """Return the cached listing while it is younger than list_cache_ttl_seconds, else None."""
        if self._list_cache is None or self.list_cache_ttl_seconds is None:
            return None
        if monotonic() - self._list_cached_at < self.list_cache_ttl_seconds:
            return self._list_cache
        return None

    def _list_resources_sync(self) -> list[Resource]:
        """Walk root_path and build the resource list; blocking, so call it in a worker thread."""
        resources: list[Resource] = []
        if not self.root_path.exists():
            return resources

        for file_path in self.root_path.rglob("*"):
            # The entry's own suffix decides: a symlink without an allowed suffix is not listed.
            # A symlink with an allowed suffix is still resolved below so a disallowed target is caught
            if file_path.suffix not in self.allowed_extensions:
                continue
            relative = file_path.relative_to(self.root_path)
            uri = f"file:///{relative.as_posix()}"
            # List only what read_resource accepts: a symlink leaving the root or onto a
            # disallowed extension would otherwise be listed yet read as not found
            try:
                _resolve_file_uri(uri, self.root_path, self.allowed_extensions)
            except (MCPError, OSError):
                continue
            mime_type = _guess_mime_type(file_path.suffix)
            resources.append(
                Resource(
                    uri=uri,
                    name=file_path.name,
                    description=f"File: {relative.as_posix()}",
                    mime_type=mime_type,
                )
            )
        return resources

    async def read_resource(self, uri: str) -> ResourceContents:
        """Read a file by URI with sandbox and size validation.

        Args:
            uri: Root-relative file URI: "file:///<path>", "file://<path>" or "<path>"
                (equivalent for direct calls; over MCP the registered prefix routes the URI)

        Returns:
            ResourceContents with text content for text files, blob for binary

        Raises:
            MCPError: -32602 "Path traversal not allowed: <uri>" if the URI has a
                ".." segment; -32602 "Resource not found: <uri>" if the resolved path
                is outside root (including a symlink escape), is missing or not a
                regular file, has an extension not allowed, or cannot be resolved
                (embedded NUL, over-long name, symlink loop); -32602
                "File exceeds 10 MB limit (<n> bytes): <uri>" if the file exceeds 10 MB
                when checked; -32602 "File exceeds 10 MB limit: <uri>" if it grows past
                10 MB after that check
            OSError: Other filesystem errors (e.g. PermissionError) propagate;
                ResourceRegistry maps them to -32603 "Resource read failed"

        Example:
            >>> contents = await provider.read_resource("file:///docs/readme.md")
            >>> print(contents.text)
        """
        return await asyncio.to_thread(self._read_resource_sync, uri)

    def _read_resource_sync(self, uri: str) -> ResourceContents:
        """Resolve, validate, read and decode or encode a file; blocking, so call it in a worker thread."""
        file_path = _resolve_file_uri(uri, self.root_path, self.allowed_extensions)
        raw_bytes = _read_file_within_limit(file_path, uri)
        mime_type = _guess_mime_type(file_path.suffix)
        # Text files, and JSON despite not starting with "text/", are returned as text
        if mime_type is not None and (mime_type.startswith("text/") or mime_type == "application/json"):
            return ResourceContents(
                uri=uri,
                mime_type=mime_type,
                text=raw_bytes.decode("utf-8", errors="replace"),
            )
        return ResourceContents(
            uri=uri,
            mime_type=mime_type or "application/octet-stream",
            blob=base64.b64encode(raw_bytes).decode("ascii"),
        )

    async def subscribe(self, uri: str) -> bool:
        """Return False; FileResourceProvider does not support subscriptions.

        Args:
            uri: Resource URI (unused)

        Returns:
            Always False
        """
        return False

    async def unsubscribe(self, uri: str) -> bool:
        """Return False; FileResourceProvider does not support subscriptions.

        Args:
            uri: Resource URI (unused)

        Returns:
            Always False
        """
        return False


def _resolve_file_uri(uri: str, root_path: Path, allowed_extensions: set[str]) -> Path:
    """Resolve a root-relative file URI to a validated regular file under root_path.

    Strips an optional "file://" prefix and all leading "/", then resolves the
    remainder under root_path. Absolute filesystem paths are never honoured.
    Every failure except a ".." segment raises the same "Resource not found"
    error, so callers cannot probe which paths exist outside the sandbox.

    Args:
        uri: File URI (with or without "file://" prefix)
        root_path: Sandboxed root directory
        allowed_extensions: Set of permitted file extensions

    Returns:
        Resolved absolute Path of a regular file inside root_path

    Raises:
        MCPError: -32602 if the path contains "..", resolves outside root, has a
            resolved extension that is not allowed, is not a regular file, or
            cannot be resolved (embedded NUL, over-long name, symlink loop).
            Any other OSError (e.g. PermissionError) propagates unchanged.
    """
    raw = uri.removeprefix("file://").lstrip("/")

    # Reject path traversal before any resolution
    path_obj = Path(raw)
    if ".." in path_obj.parts:
        raise MCPError(code=INVALID_PARAMS, message=f"Path traversal not allowed: {uri}")

    not_found = MCPError(code=INVALID_PARAMS, message=f"Resource not found: {uri}", data={"uri": uri})

    try:
        candidate = (root_path / path_obj).resolve()
        # Sandbox check: resolved path must be inside root_path
        if not candidate.is_relative_to(root_path):
            raise not_found
        # Extension is checked on the resolved path so a symlink cannot expose a disallowed file
        if candidate.suffix not in allowed_extensions:
            raise not_found
        if not candidate.is_file():
            raise not_found
    except MCPError:
        raise
    except (ValueError, RuntimeError) as e:
        # Embedded NUL, or a symlink loop on Python 3.11/3.12
        raise not_found from e
    except OSError as e:
        if e.errno in (errno.ENAMETOOLONG, errno.ELOOP):
            raise not_found from e
        raise

    return candidate


def _validate_file_size(file_size: int, uri: str) -> None:
    """Reject a file size above the 10 MB limit.

    Args:
        file_size: Size in bytes of the opened file
        uri: Original URI (for error messages)

    Raises:
        MCPError: -32602 if the size exceeds 10 MB
    """
    if file_size > _FILE_SIZE_LIMIT:
        raise MCPError(
            code=INVALID_PARAMS,
            message=f"File exceeds 10 MB limit ({file_size} bytes): {uri}",
        )


def _read_file_within_limit(candidate: Path, uri: str) -> bytes:
    """Read a resolved file, enforcing the 10 MB limit on the bytes actually read.

    Args:
        candidate: Resolved absolute file path
        uri: Original URI (for error messages)

    Returns:
        The file content, at most 10 MB

    Raises:
        MCPError: -32602 if the opened file is not a regular file, is over 10 MB, or grows past it while being read
        OSError: Any filesystem error (e.g. PermissionError, file deleted before open)
    """
    # O_NONBLOCK keeps the open from blocking on a FIFO swapped in after the is_file check;
    # Windows has no FIFOs and no O_NONBLOCK.
    fd = os.open(candidate, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    with os.fdopen(fd, "rb") as handle:
        file_stat = os.fstat(handle.fileno())
        if not stat.S_ISREG(file_stat.st_mode):
            raise MCPError(code=INVALID_PARAMS, message=f"Resource not found: {uri}", data={"uri": uri})
        _validate_file_size(file_stat.st_size, uri)
        data = handle.read(_FILE_SIZE_LIMIT + 1)
    if len(data) > _FILE_SIZE_LIMIT:
        raise MCPError(code=INVALID_PARAMS, message=f"File exceeds 10 MB limit: {uri}")
    return data


def _guess_mime_type(suffix: str) -> str | None:
    """Return a MIME type string for a file extension, or None if unknown.

    Args:
        suffix: File extension including leading dot (e.g. ".json")

    Returns:
        MIME type string or None
    """
    mime_map: dict[str, str] = {
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".json": "application/json",
        ".yaml": "text/yaml",
        ".yml": "text/yaml",
        ".html": "text/html",
        ".xml": "application/xml",
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
    }
    return mime_map.get(suffix)


class ResourceRegistry:
    """Registry for MCP resource registration and management.

    Supports two registration modes:

    1. **Decorator-based** via ``@registry.resource(uri_template=...)``: the
       decorated async function is called with matched URI parameters as kwargs.
       The URI template may contain ``{param}`` placeholders.

    2. **Provider-based** via ``register_provider(prefix, provider=...)``: an
       instance of ``ResourceProvider`` handles all URIs that start with the
       given prefix.

    Example:
        >>> registry = ResourceRegistry()
        >>>
        >>> @registry.resource(
        ...     uri_template="docs://{slug}",
        ...     name="Document",
        ...     description="Fetch a document by slug",
        ... )
        >>> async def get_doc(slug: str) -> str:
        ...     return f"Content of {slug}"
        >>>
        >>> contents = await registry.read_resource("docs://readme")
        >>> print(contents.text)
        Content of readme
    """

    _handlers: list[_ResourceDefinition]
    _providers: list[tuple[str, ResourceProvider]]

    def __init__(self) -> None:
        """Initialize empty resource registry."""
        self._handlers = []
        self._providers = []

    def resource(
        self,
        uri_template: str,
        *,
        name: str | None = None,
        description: str | None = None,
        mime_type: str | None = None,
        icons: list[Icon] | None = None,
    ) -> Callable[[F], F]:
        """Decorator to register an async function as an MCP resource handler.

        The decorated function is called when a URI matching the template is
        requested. Template parameters (``{param}``) are extracted from the URI
        and passed as keyword arguments to the function.

        Supported return types:
        - ``str``: returned as text content
        - ``dict``: serialized as JSON text
        - ``bytes``: base64-encoded as blob content

        Args:
            uri_template: URI template string with optional {param} placeholders
            name: Resource name (defaults to function name)
            description: Resource description (defaults to function docstring)
            mime_type: Optional MIME type override
            icons: Optional list of Icon models. A dict entry raises ValueError
                at registration.
                Only emitted in resources/list and resources/templates/list
                for clients negotiating a protocol version that supports
                icons.

        Returns:
            Decorator that returns the original function unchanged

        Raises:
            TypeError: If uri_template is callable (bare decorator use) or the
                decorated function is not async
            ValueError: If uri_template is already registered, a placeholder
                names a positional-only, ``*args`` or ``**kwargs`` parameter,
                a placeholder names no parameter and the handler has no
                ``**kwargs``, a required parameter
                is neither a placeholder nor a Depends() parameter, or
                uri_template uses anything other than simple
                {name} placeholders (e.g. {+path} or an unbalanced brace),
                or has two placeholders in one path segment, or if a ``Depends()``
                parameter has no function and no callable type annotation
            ValueError: If icons holds a non-Icon entry (for example a dict)

        Example:
            >>> @registry.resource(uri_template="config://{key}", name="Config")
            >>> async def get_config(key: str) -> str:
            ...     '''Fetch a configuration value.'''
            ...     return f"value_of_{key}"
        """
        _reject_bare_decorator(uri_template, "@resource('scheme://{param}')")

        def decorator(func: F) -> F:
            func_name = getattr(func, "__name__", repr(func))
            if not iscoroutinefunction(func):
                raise TypeError(f"Resource handler {func_name} must be async. Add 'async def' to function definition.")

            param_names, pattern = _compile_uri_template(uri_template)
            _check_template_matches_handler(uri_template, param_names, func)
            if any(_template_shape(h.uri_template) == _template_shape(uri_template) for h in self._handlers):
                raise ValueError(
                    f"Resource template {uri_template!r} is already registered. Use a different uri_template"
                )
            dependant = _build_dependant(func_name, func)

            resource_name = name or func_name
            resource_description = description or (getattr(func, "__doc__", None) or "").strip()
            validated_icons = require_icon_models(f"Resource {uri_template!r}", icons) if icons is not None else None

            self._handlers.append(
                _ResourceDefinition(
                    uri_template=uri_template,
                    name=resource_name,
                    description=resource_description,
                    handler=func,
                    mime_type=mime_type,
                    icons=validated_icons,
                    param_names=param_names,
                    pattern=pattern,
                    dependant=dependant,
                )
            )
            return func

        return decorator

    def register_provider(self, uri_prefix: str, *, provider: ResourceProvider) -> None:
        """Register a ResourceProvider for all URIs starting with uri_prefix.

        Args:
            uri_prefix: URI prefix string; any URI starting with this value is
                dispatched to the provider. The first matching prefix wins, so
                multiple FileResourceProviders with different roots under one
                prefix are unsupported. Register a FileResourceProvider under
                "file:///" or "file://" to receive every URI it lists.
            provider: ResourceProvider instance to handle matching URIs

        Raises:
            ValueError: If list_resources, subscribe or unsubscribe is not async; if a FileResourceProvider
                is registered under a prefix other than
                "file://" or "file:///"; it lists root-relative "file:///" URIs that another
                prefix would never route to it, or if a provider is already registered under
                uri_prefix.

        Example:
            >>> provider = FileResourceProvider("/data/docs")
            >>> registry.register_provider("file:///", provider=provider)
        """
        if not iscoroutinefunction(provider.list_resources):
            raise ValueError(
                f"Resource provider {type(provider).__name__}.list_resources must be async. "
                "Add 'async def' to function definition."
            )
        for hook in ("subscribe", "unsubscribe"):
            if not iscoroutinefunction(getattr(provider, hook)):
                raise ValueError(
                    f"Resource provider {type(provider).__name__}.{hook} must be async. "
                    "Add 'async def' to function definition."
                )
        if isinstance(provider, FileResourceProvider) and uri_prefix not in ("file://", "file:///"):
            raise ValueError(
                f'FileResourceProvider must be registered under "file://" or "file:///", got {uri_prefix!r}'
            )
        if any(prefix == uri_prefix for prefix, _ in self._providers):
            raise ValueError(
                f"A resource provider is already registered under {uri_prefix!r}. Use a different uri_prefix"
            )
        self._providers.append((uri_prefix, provider))

    def _has_resources(self) -> bool:
        """Return True if any function-based or provider-based resources are registered.

        Returns:
            True if at least one handler or provider has been registered

        Example:
            >>> registry = ResourceRegistry()
            >>> registry._has_resources()
            False
            >>> registry.register_provider("file://", provider=FileResourceProvider("/tmp"))
            >>> registry._has_resources()
            True
        """
        return bool(self._handlers) or bool(self._providers)

    async def list_resources(self) -> list[Resource]:
        """Return all resources from function-based handlers and providers.

        Function-based handlers contribute a Resource only when their URI has
        no ``{param}`` placeholders (static URIs). Templated handlers are
        listed by ``list_templates()`` instead, so no returned ``uri`` contains
        a placeholder. Provider-based resources are enumerated by calling each provider's
        ``list_resources()`` method, awaited one provider at a time in registration order.

        Returns:
            Combined list of Resource objects from all sources

        Raises:
            MCPError: -32601 if no resources are registered
            MCPError: Passed through unchanged if a provider raises one
            MCPError: -32603 with the ToolError's message, and its details as
                ``data["details"]``, if a provider raises a ToolError
            MCPError: -32603 if a provider raises anything else ("Provider list_resources failed")

        Example:
            >>> resources = await registry.list_resources()
            >>> for r in resources:
            ...     print(r.uri, r.name)
        """
        if not self._has_resources():
            raise MCPError(code=METHOD_NOT_FOUND, message="No resources registered")

        result: list[Resource] = []

        for defn in self._handlers:
            if defn.param_names:
                continue
            result.append(
                Resource(
                    uri=defn.uri_template,
                    name=defn.name,
                    description=defn.description,
                    mime_type=defn.mime_type,
                    icons=defn.icons,
                )
            )

        for prefix, provider in self._providers:
            try:
                result.extend(await provider.list_resources())
            except MCPError:
                raise
            except ToolError as e:
                raise _tool_error_as_mcp_error(e) from e
            except Exception as e:
                logger.exception("Provider list_resources failed for prefix %s", prefix)
                raise MCPError(code=INTERNAL_ERROR, message="Provider list_resources failed") from e

        return result

    def list_templates(self) -> list[ResourceTemplate]:
        """Return URI templates for function-based resource handlers only.

        Templates are returned only for URI templates that contain at least one
        ``{param}`` placeholder. Static (parameter-free) URIs are listed by
        ``list_resources()`` instead.

        Returns:
            List of ResourceTemplate objects for templated function-based handlers

        Example:
            >>> templates = registry.list_templates()
            >>> for t in templates:
            ...     print(t.uri_template)
        """
        return [
            ResourceTemplate(
                uri_template=defn.uri_template,
                name=defn.name,
                description=defn.description,
                mime_type=defn.mime_type,
                icons=defn.icons,
            )
            for defn in self._handlers
            if defn.param_names
        ]

    async def read_resource(
        self,
        uri: str,
        request: object | None = None,
        background_tasks: object | None = None,
    ) -> ResourceContents:
        """Invoke the handler or provider matching the URI.

        Matching order:
        1. Function-based handlers are checked first using regex matching
           against their URI templates.
        2. Provider-based entries are checked next using URI prefix matching.

        Args:
            uri: Resource URI to read
            request: Optional FastAPI Request object for Depends() injection; passed to
                the dependency solver unchanged, so a non-Request fails with -32603
            background_tasks: Optional BackgroundTasks handed to dependencies that take one

        Returns:
            ResourceContents with text or blob content

        Raises:
            MCPError: -32602 if the URI is longer than 2,048 characters
            MCPError: -32602 if no handler or provider matches the URI
            MCPError: -32602 for dependency validation errors or HTTPException below 500
            MCPError: -32603 if a dependency fails unexpectedly ("Dependency failed")
            MCPError: -32603 with the ToolError's message, and its details as
                ``data["details"]``, if a dependency, the handler, a dependency teardown,
                or a provider raises a ToolError
            MCPError: -32603 if the handler or a dependency teardown raises anything else,
                or a yield dependency suppresses the handler's exception ("Resource handler failed")
            MCPError: -32603 if the handler returns an unsupported type

        Example:
            >>> contents = await registry.read_resource("docs://readme")
            >>> print(contents.text)
        """
        _check_uri_length(uri)

        # Try function-based handlers first
        for defn in self._handlers:
            match = defn.pattern.fullmatch(uri)
            if match is None:
                continue
            kwargs = match.groupdict()
            return await _invoke_handler(defn, uri, kwargs, request=request, background_tasks=background_tasks)

        # Try provider-based entries
        for prefix, provider in self._providers:
            if uri.startswith(prefix):
                try:
                    return await provider.read_resource(uri)
                except MCPError:
                    raise
                except ToolError as e:
                    raise _tool_error_as_mcp_error(e) from e
                except Exception as e:
                    logger.exception("Resource read failed for provider prefix %s", prefix)
                    raise MCPError(code=INTERNAL_ERROR, message="Resource read failed") from e

        raise MCPError(code=INVALID_PARAMS, message=f"Unknown resource URI: {uri}", data={"uri": uri})


async def _invoke_handler(
    defn: _ResourceDefinition,
    uri: str,
    kwargs: dict[str, str],
    request: object | None = None,
    background_tasks: object | None = None,
) -> ResourceContents:
    """Call a function-based resource handler and normalize its return value.

    Solves the handler's FastAPI Depends() graph before invocation inside a
    per-call exit stack, so generator dependencies close after the handler.

    Args:
        defn: Resource definition containing handler and metadata
        uri: Original request URI (used in returned ResourceContents)
        kwargs: Matched URI parameters to pass as keyword arguments
        request: Optional FastAPI Request object for Depends() injection
        background_tasks: Optional BackgroundTasks handed to dependencies that take one

    Returns:
        ResourceContents built from the handler's return value

    Raises:
        MCPError: -32602 for dependency validation errors or HTTPException below 500
        MCPError: -32603 if a dependency fails ("Dependency failed")
        MCPError: -32603 with the ToolError's message, and its details as
            ``data["details"]``, if a dependency, the handler, or a dependency
            teardown raises a ToolError
        MCPError: -32603 if the handler or a dependency teardown raises anything else,
            or a yield dependency suppresses the handler's exception ("Resource handler failed")
        MCPError: -32603 if the handler returns an unsupported type
    """
    call_kwargs: dict[str, object] = dict(kwargs)
    returned = False
    try:
        async with AsyncExitStack() as stack:
            if defn.dependant is not None:
                call_kwargs.update(
                    await _solve_handler_dependencies(
                        defn.dependant,
                        cast(Request | None, request),
                        cast(BackgroundTasks | None, background_tasks),
                        stack,
                    )
                )
            result = await defn.handler(**call_kwargs)
            returned = True
    except MCPError:
        raise
    except ToolError as e:
        raise _tool_error_as_mcp_error(e) from e
    except Exception as e:
        logger.exception("Resource handler failed for template %s", defn.uri_template)
        raise MCPError(code=INTERNAL_ERROR, message="Resource handler failed") from e
    if not returned:
        # A yield dependency suppressed the handler's exception.
        logger.error("Resource handler failed for template %s (suppressed by a dependency)", defn.uri_template)
        raise MCPError(code=INTERNAL_ERROR, message="Resource handler failed")
    return _normalize_handler_result(result, uri, defn.mime_type)


def _normalize_handler_result(result: object, uri: str, mime_type: str | None) -> ResourceContents:
    """Convert a resource handler's return value into ResourceContents.

    Args:
        result: Value returned by the handler (str, dict, or bytes).
        uri: Original request URI.
        mime_type: Declared MIME type, or None to use a per-type default.

    Returns:
        ResourceContents carrying text or a base64 blob.

    Raises:
        MCPError: -32603 if the result type is unsupported.
    """
    if isinstance(result, str):
        return ResourceContents(
            uri=uri,
            mime_type=mime_type or "text/plain",
            text=result,
        )

    if isinstance(result, dict):
        return ResourceContents(
            uri=uri,
            mime_type=mime_type or "application/json",
            text=json.dumps(result),
        )

    if isinstance(result, bytes):
        return ResourceContents(
            uri=uri,
            mime_type=mime_type or "application/octet-stream",
            blob=base64.b64encode(result).decode("ascii"),
        )

    raise MCPError(
        code=INTERNAL_ERROR,
        message=f"Resource handler returned unsupported type: {type(result).__name__}",
    )
