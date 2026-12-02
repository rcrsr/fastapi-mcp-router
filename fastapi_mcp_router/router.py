"""
FastAPI router factory for MCP JSON-RPC protocol.

This module provides the main router factory function that creates a configured
FastAPI APIRouter for handling MCP JSON-RPC requests over HTTP. The router
negotiates the protocol version against a three-entry whitelist —
`2025-11-25`, `2025-06-18`, `2025-03-26` — clamping any requested version
down to the highest whitelisted version that is less than or equal to it
(rejecting with a protocol error if none qualifies), rather than accepting
a single version strictly.

Requests that name protocol version `2026-07-28` or later are served
statelessly instead: the version, client capabilities, and routing headers
(`Mcp-Method`, `Mcp-Name`, `Mcp-Param-*`) arrive with every request, no
`initialize` handshake or `Mcp-Session-Id` exists, and an unsupported version
is rejected with -32022 rather than clamped. `server/discover` reports the
supported versions and capabilities. All other requests run the whitelist
negotiation described above, unchanged.

Key features:
- JSON-RPC 2.0 request/response handling
- MCP protocol version negotiation across 2025-11-25, 2025-06-18, and
  2025-03-26, with clamping to the highest mutually supported version
- Stateless 2026-07-28 serving with per-request validation and server/discover
- subscriptions/listen on 2026-07-28 (requires a session_store): a long-lived
  SSE stream delivering the subscribed list-changed and resource-updated
  notifications, backed by an internal session deleted when the stream ends
- Tool registration via MCPToolRegistry
- Comprehensive error handling for protocol and business logic errors

The router creates a single POST endpoint at route="" (empty string), designed to
be mounted with prefix="/mcp" to create the /mcp endpoint. All MCP communication
flows through this single endpoint using JSON-RPC method routing.
"""

import asyncio
import base64
import binascii
import contextlib
import copy
import hashlib
import hmac
import json
import logging
import re
import secrets
import sys
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, cast
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ValidationError
from starlette.requests import ClientDisconnect
from starlette.responses import Response
from starlette.types import Receive, Scope, Send

from fastapi_mcp_router.exceptions import (
    _HEADER_MISMATCH,
    _MISSING_REQUIRED_CLIENT_CAPABILITY,
    _UNSUPPORTED_PROTOCOL_VERSION,
    MCPError,
    ToolError,
    _InputRequired,
    _InvalidToolArguments,
)
from fastapi_mcp_router.prompts import PromptRegistry
from fastapi_mcp_router.protocol import (
    decode_request_state,
    encode_request_state,
    json_rpc_error,
    json_rpc_response,
    paginate,
)
from fastapi_mcp_router.registry import MCPToolRegistry, _json_text, _structured_result, _unknown_tool_error
from fastapi_mcp_router.resources import Resource, ResourceProvider, ResourceRegistry, ResourceTemplate
from fastapi_mcp_router.session import (
    _QUEUE_MAX,
    _SUBSCRIPTIONS_MAX,
    MCPLoggingHandler,
    MessageSender,
    ProgressTracker,
    SamplingManager,
    SessionStore,
    ToolContext,
    _build_log_notification,
    _build_progress_notification,
    _client_error_to_mcp_error,
    _log_level_enabled,
    _normalise_log_level,
    _sampling_params,
)
from fastapi_mcp_router.tasks import (
    _TERMINAL_STATUSES,
    TASKS_EXTENSION,
    InMemoryTaskStore,
    TaskRecord,
    TaskStatus,
    TaskStore,
    _create_task_result,
    _task_detail,
    _TaskSupervisor,
    _validate_elicitation_response,
    _validate_input,
    task_log_tag,
)
from fastapi_mcp_router.telemetry import get_meter, get_tracer, trace_context_from_meta
from fastapi_mcp_router.types import (
    AudioContent,
    EmbeddedResource,
    EventSubscriber,
    Icon,
    ImageContent,
    McpSessionData,
    ResourceLinkContent,
    ServerInfo,
    TextContent,
    any_json_output_supported,
    icons_supported,
    structured_output_supported,
)

logger = logging.getLogger(__name__)

# Type alias for authentication validator callback
AuthValidator = Callable[[str | None, str | None], Awaitable[Any]]

# Type aliases for session management callbacks
SessionGetter = Callable[[str], Awaitable[McpSessionData | None]]
SessionCreator = Callable[[UUID | None, UUID | None], Awaitable[str]]

# Type alias for tool filtering callback
# (is_oauth) -> excluded_tool_names or None
ToolFilter = Callable[[bool], list[str] | None]

# Type alias for completion handler callback
# (ref: dict, argument: dict) -> {"values": list[str], "total": int|None, "hasMore": bool}
CompletionHandler = Callable[[dict, dict], Awaitable[dict[str, object]]]

_ELICITATION_TIMEOUT = 30.0

# Default lifetime of a requestState token; older tokens are rejected.
_DEFAULT_REQUEST_STATE_TTL_SECONDS = 300
# Longest requestState accepted or issued, checked before any decoding.
_MAX_REQUEST_STATE_CHARS = 64 * 1024
_REQUEST_STATE_VERSION = 2
_MIN_REQUEST_STATE_SECRET_BYTES = 32
_INVALID_REQUEST_STATE = "Invalid or expired requestState"

# Notifications dispatched to a handler; every other notification is ignored.
_HANDLED_NOTIFICATIONS = frozenset({"notifications/initialized", "notifications/cancelled"})

# Upper bound on concurrent enqueue_message() calls during a notification
# fan-out (notify_resource_updated / _broadcast_list_changed). No numeric
# concurrency target is specified anywhere in the project; this value caps
# in-flight Redis/store operations to a conservative fraction of a typical
# connection pool size so a large subscriber/session count cannot open an
# unbounded number of simultaneous requests.
_MAX_CONCURRENT_ENQUEUES = 50

# Whitelist of protocol versions this server negotiates, newest first.
_SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = ("2025-11-25", "2025-06-18", "2025-03-26")

# Protocol versions served statelessly: per-request _meta and headers, no
# initialize handshake, no session. Never clamped.
_STATELESS_PROTOCOL_VERSIONS: tuple[str, ...] = ("2026-07-28",)

# Every version this server speaks, newest first (reported by server/discover).
_ALL_PROTOCOL_VERSIONS: tuple[str, ...] = _STATELESS_PROTOCOL_VERSIONS + _SUPPORTED_PROTOCOL_VERSIONS

_META_PREFIX = "io.modelcontextprotocol/"
_META_PROTOCOL_VERSION = f"{_META_PREFIX}protocolVersion"
_META_CLIENT_CAPABILITIES = f"{_META_PREFIX}clientCapabilities"
_META_LOG_LEVEL = f"{_META_PREFIX}logLevel"
_META_SERVER_INFO = f"{_META_PREFIX}serverInfo"

# subscriptions/listen notification filter keys -> the list_changed method each enables.
_LISTEN_LIST_CHANGED_KEYS: dict[str, str] = {
    "toolsListChanged": "notifications/tools/list_changed",
    "promptsListChanged": "notifications/prompts/list_changed",
    "resourcesListChanged": "notifications/resources/list_changed",
}
_LISTEN_ACK_METHOD = "notifications/subscriptions/acknowledged"
_META_SUBSCRIPTION_ID = f"{_META_PREFIX}subscriptionId"
_LISTEN_POLL_SECONDS = 1.0
# Attribute on the router from create_mcp_router() holding the callable that cancels running tasks.
_CANCEL_TASKS_ATTR = "_mcp_cancel_tasks"
"""Seconds between listen-session queue polls; module-level so tests can shorten it."""
_LISTEN_KEEPALIVE_SECONDS = 30.0
"""Seconds between listen keepalive comments, which also refresh the session TTL."""
_SSE_POLL_SECONDS = 1.0
"""Seconds per legacy SSE stream tick; shutdown is noticed within one tick. Module-level so tests can shorten it."""
_SSE_KEEPALIVE_TICKS = 30
"""Ticks of ``_SSE_POLL_SECONDS`` between legacy SSE keepalive comments."""
_DEFAULT_MAX_LISTEN_STREAMS_PER_CALLER = 10
_DEFAULT_MAX_TASKS_PER_CALLER = 100

# Capability name -> stateless methods it makes routable. The single source for
# both the routable method set and the server/discover capabilities.
_STATELESS_FEATURE_METHODS: dict[str, tuple[str, ...]] = {
    "tools": ("tools/list", "tools/call"),
    "resources": ("resources/list", "resources/templates/list", "resources/read"),
    "prompts": ("prompts/list", "prompts/get"),
    "completions": ("completion/complete",),
    "logging": (),
}

# Stateless methods whose results are cacheable (get ttlMs / cacheScope).
_STATELESS_CACHEABLE_METHODS = frozenset(
    {
        "server/discover",
        "tools/list",
        "prompts/list",
        "resources/list",
        "resources/templates/list",
        "resources/read",
    }
)

# Methods whose params name the target; the value must match the Mcp-Name header.
_MCP_NAME_PARAM: dict[str, str] = {
    "tools/call": "name",
    "prompts/get": "name",
    "resources/read": "uri",
    "tasks/get": "taskId",
    "tasks/update": "taskId",
    "tasks/cancel": "taskId",
}

_TASKS_NOTIFICATION_METHOD = "notifications/tasks"
_TASK_METHODS = ("tasks/get", "tasks/update", "tasks/cancel")

_DATE_SHAPE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_BASE64_HEADER_PREFIX = "=?base64?"
_BASE64_HEADER_SUFFIX = "?="

_DEFAULT_PAGE_SIZE = 100


def _is_stateless_request(header_version: str | None, params: object) -> bool:
    """Decide whether a request is served statelessly (2026-07-28 and later).

    The requested version is the trimmed MCP-Protocol-Version header, else
    the protocolVersion in params._meta. A date-shaped version is stateless
    when it is at or above the first stateless version. A version that is not
    date-shaped is stateless only when params._meta carries a protocolVersion
    key. A request that names no version is legacy.

    Args:
        header_version: Raw MCP-Protocol-Version header value, or None.
        params: Parsed JSON-RPC params (any JSON value).

    Returns:
        True when the request must take the stateless path.
    """
    meta = params.get("_meta") if isinstance(params, dict) else None
    meta_has_version = isinstance(meta, dict) and _META_PROTOCOL_VERSION in meta
    requested: object = header_version.strip() if header_version else ""
    if not requested and isinstance(meta, dict) and meta_has_version:
        requested = meta[_META_PROTOCOL_VERSION]
    if requested is None or requested == "":
        return False
    if isinstance(requested, str) and _DATE_SHAPE.fullmatch(requested):
        return requested >= _STATELESS_PROTOCOL_VERSIONS[0]
    return meta_has_version


def _decode_param_header(value: str) -> str | None:
    """Decode an Mcp-Param-* header value, unwrapping the base64 form.

    Args:
        value: Trimmed header value.

    Returns:
        The decoded text, or None when a base64 wrapper is malformed (bad
        characters, bad padding, or non-UTF-8 content).
    """
    if not (value.startswith(_BASE64_HEADER_PREFIX) and value.endswith(_BASE64_HEADER_SUFFIX)):
        return value
    encoded = value[len(_BASE64_HEADER_PREFIX) : len(value) - len(_BASE64_HEADER_SUFFIX)]
    try:
        return base64.b64decode(encoded, validate=True).decode("utf-8")
    except (binascii.Error, UnicodeDecodeError, ValueError):
        return None


def _param_header_text(value: object) -> str:
    """Render a tool argument the way a client mirrors it into a header.

    Args:
        value: Argument value from the request body.

    Returns:
        The raw string for strings, otherwise the JSON text of the value.
    """
    return value if isinstance(value, str) else json.dumps(value)


def _stateless_rejection(
    headers: Mapping[str, str],
    method: str,
    params: object,
    registry: MCPToolRegistry,
    excluded_tools: Collection[str] | None = None,
    tasks_enabled: bool = False,
) -> tuple[int, str, dict[str, object] | None] | None:
    """Validate a stateless request, in the order the protocol defines.

    Checks, first failure wins: protocol version header present; params._meta
    well formed; header matches _meta version; version supported; Mcp-Method
    matches the body; Mcp-Name matches the body (task methods only when the
    tasks extension is enabled); Mcp-Param-* match the
    arguments; _meta log level valid. Header names are case-insensitive and
    values are trimmed.

    Args:
        headers: Request headers (case-insensitive lookup).
        method: JSON-RPC method from the body.
        params: Parsed JSON-RPC params (any JSON value).
        registry: Tool registry, used to find x-mcp-header mappings.
        excluded_tools: Tool names hidden from this connection. An excluded
            tool is treated like an unregistered one, so its Mcp-Param-*
            headers are not checked.
        tasks_enabled: Whether the tasks extension is enabled. When False,
            task methods skip the Mcp-Name check and fall through to the
            routing rejection.

    Returns:
        None when valid, otherwise (error code, message, error data); the
        caller answers with HTTP 400.
    """
    header_version = (headers.get("MCP-Protocol-Version") or "").strip()
    if not header_version:
        return _HEADER_MISMATCH, "Missing MCP-Protocol-Version header", None

    if not isinstance(params, dict) or not isinstance(params.get("_meta"), dict):
        return -32602, "Invalid params: _meta is required", None
    meta = params["_meta"]
    meta_version = meta.get(_META_PROTOCOL_VERSION)
    if not isinstance(meta_version, str) or not meta_version:
        return -32602, f"Invalid params: _meta {_META_PROTOCOL_VERSION} is required", None
    if not isinstance(meta.get(_META_CLIENT_CAPABILITIES), dict):
        return -32602, f"Invalid params: _meta {_META_CLIENT_CAPABILITIES} is required", None

    if header_version != meta_version:
        return (
            _HEADER_MISMATCH,
            f"MCP-Protocol-Version header {header_version!r} does not match _meta protocolVersion {meta_version!r}",
            None,
        )
    if header_version not in _STATELESS_PROTOCOL_VERSIONS:
        return (
            _UNSUPPORTED_PROTOCOL_VERSION,
            f"Unsupported protocol version: {header_version}",
            {"supported": list(_ALL_PROTOCOL_VERSIONS), "requested": header_version},
        )

    method_header = (headers.get("Mcp-Method") or "").strip()
    if method_header != method:
        return _HEADER_MISMATCH, f"Mcp-Method header {method_header!r} does not match method {method!r}", None

    skip_name_check = method in _TASK_METHODS and not tasks_enabled
    name_key = None if skip_name_check else _MCP_NAME_PARAM.get(method)
    expected_name = params.get(name_key) if name_key is not None else None
    if isinstance(expected_name, str):
        name_header = (headers.get("Mcp-Name") or "").strip()
        if name_header != expected_name:
            return (
                _HEADER_MISMATCH,
                f"Mcp-Name header {name_header!r} does not match {name_key} {expected_name!r}",
                None,
            )

    if method == "tools/call":
        mismatch = _param_header_mismatch(headers, params, registry, excluded_tools)
        if mismatch is not None:
            return _HEADER_MISMATCH, mismatch, None

    if _META_LOG_LEVEL in meta:
        try:
            _normalise_log_level(meta[_META_LOG_LEVEL])
        except MCPError as e:
            return -32602, e.message, None
    return None


def _param_header_mismatch(
    headers: Mapping[str, str],
    params: dict,
    registry: MCPToolRegistry,
    excluded_tools: Collection[str] | None = None,
) -> str | None:
    """Compare Mcp-Param-* headers to the tool arguments they mirror.

    Args:
        headers: Request headers (case-insensitive lookup).
        params: tools/call params.
        registry: Tool registry holding the x-mcp-header mappings.
        excluded_tools: Tool names hidden from this connection; an excluded
            name is treated as an unregistered tool (no mismatch reported).

    Returns:
        A mismatch description, or None when every mapped header agrees with
        the body. A header omitted while the body has a value, or sent while
        the body has none, is a mismatch.
    """
    name = params.get("name")
    tool = registry.get_tool(name) if isinstance(name, str) else None
    if tool is None or not tool.mcp_headers or (excluded_tools and name in excluded_tools):
        return None
    arguments = params.get("arguments")
    arguments = arguments if isinstance(arguments, dict) else {}
    for prop, header_name in tool.mcp_headers.items():
        full_name = f"Mcp-Param-{header_name}"
        raw = headers.get(full_name)
        body_value = arguments.get(prop)
        if body_value is None:
            if raw is not None:
                return f"{full_name} header is present but argument {prop!r} has no value"
            continue
        if raw is None:
            return f"{full_name} header is missing for argument {prop!r}"
        decoded = _decode_param_header(raw.strip())
        if decoded is None:
            return f"{full_name} header has a malformed base64 value"
        if decoded != _param_header_text(body_value):
            return f"{full_name} header does not match argument {prop!r}"
    return None


def _shape_resource(resource: Resource, protocol_version: str | None = None) -> dict[str, object]:
    """Format a resource for the MCP wire protocol.

    Optional fields that are unset are omitted rather than emitted as
    ``null``. Icons are only emitted when the negotiated protocol_version
    supports them ("2025-11-25" or later); the default of None omits icons
    regardless of whether the resource defines them.

    Args:
        resource: Resource to format.
        protocol_version: Negotiated MCP protocol version string. Controls
            whether icons are emitted.

    Returns:
        Dict with uri, name, description, mimeType (omitted when unset), and
        icons (omitted when unset or unsupported by protocol_version).
    """
    shaped: dict[str, object] = {
        "uri": resource.uri,
        "name": resource.name,
        "description": resource.description,
    }
    if resource.mime_type is not None:
        shaped["mimeType"] = resource.mime_type
    if resource.icons is not None and icons_supported(protocol_version):
        shaped["icons"] = [icon.model_dump(exclude_none=True) for icon in resource.icons]
    return shaped


def _shape_resource_template(template: ResourceTemplate, protocol_version: str | None = None) -> dict[str, object]:
    """Format a resource template for the MCP wire protocol.

    Used by the ``resources/templates/list`` method. Optional fields that are unset are omitted rather than emitted
    as ``null``. Icons are only emitted when the negotiated protocol_version
    supports them ("2025-11-25" or later); the default of None omits icons
    regardless of whether the template defines them.

    Args:
        template: Resource template to format.
        protocol_version: Negotiated MCP protocol version string. Controls
            whether icons are emitted.

    Returns:
        Dict with uriTemplate, name, description, mimeType (omitted when
        unset), and icons (omitted when unset or unsupported by
        protocol_version).
    """
    shaped: dict[str, object] = {
        "uriTemplate": template.uri_template,
        "name": template.name,
        "description": template.description,
    }
    if template.mime_type is not None:
        shaped["mimeType"] = template.mime_type
    if template.icons is not None and icons_supported(protocol_version):
        shaped["icons"] = [icon.model_dump(exclude_none=True) for icon in template.icons]
    return shaped


def _paginate_or_raise(
    items: list,
    cursor: str | None,
    page_size: int = _DEFAULT_PAGE_SIZE,
) -> tuple[list, str | None]:
    """Paginate a list, converting cursor decode failures to protocol errors.

    Args:
        items: Full list of entries to paginate.
        cursor: Opaque cursor from a previous page, or None for the first page.
        page_size: Maximum number of items to return in this page.

    Returns:
        Tuple of (page, next_cursor). next_cursor is None on the final page.

    Raises:
        MCPError: If cursor is malformed or cannot be decoded. The message
            names the failure as an invalid cursor without echoing the
            decoded offset.
    """
    try:
        return paginate(items, cursor, page_size=page_size)
    except ValueError as e:
        raise MCPError(code=-32602, message="Invalid params: malformed pagination cursor") from e


def _negotiate_protocol_version(requested: str) -> str:
    """Clamp a requested protocol version to the nearest supported version.

    Applies ISO-date lexicographic comparison across the supported whitelist:
    the negotiated version is the highest supported version that is less than
    or equal to the requested version.

    Args:
        requested: Client-requested protocol version string.

    Returns:
        The negotiated (clamped) protocol version string.

    Raises:
        MCPError: If the requested version does not match the `YYYY-MM-DD`
            shape, or is below all supported versions.

    Requests naming 2026-07-28 or later never reach this function: they are
    classified as stateless first and are validated, not clamped.

    Example:
        >>> _negotiate_protocol_version("2026-01-01")
        '2025-11-25'
        >>> _negotiate_protocol_version("2025-08-01")
        '2025-06-18'
    """
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", requested):
        raise MCPError(
            code=-32602,
            message=f"Unsupported protocol version: {requested}",
            data={
                "supported": list(_SUPPORTED_PROTOCOL_VERSIONS),
                "requested": requested,
            },
        )
    eligible = [version for version in _SUPPORTED_PROTOCOL_VERSIONS if version <= requested]
    if not eligible:
        raise MCPError(
            code=-32602,
            message=f"Unsupported protocol version: {requested}",
            data={
                "supported": list(_SUPPORTED_PROTOCOL_VERSIONS),
                "requested": requested,
            },
        )
    return max(eligible)


_CONTENT_MODEL_BY_TYPE: dict[str, type[BaseModel]] = {
    "text": TextContent,
    "image": ImageContent,
    "audio": AudioContent,
    "resource_link": ResourceLinkContent,
    "resource": EmbeddedResource,
}

_ContentBlock = TextContent | ImageContent | AudioContent | ResourceLinkContent | EmbeddedResource


def _content_block_type(
    block: _ContentBlock | dict[str, object],
) -> str | None:
    """Read the ``type`` discriminator off a content block instance or dict."""
    if isinstance(block, dict):
        block_type = block.get("type")
    else:
        block_type = block.type
    return block_type if isinstance(block_type, str) else None


def _validate_content_data_scheme(data: str, content_type: str, field_name: str = "data") -> None:
    """Reject image/audio ``data`` values that carry a URI scheme.

    The flat wire shape stores raw base64 in ``data`` (never a ``data:`` URI
    or other scheme-prefixed value). Base64's alphabet excludes ``:``, so any
    colon before a comma/slash indicates the caller passed a URL instead of
    base64 payload.

    Args:
        data: The candidate base64 payload.
        content_type: The content block type ("image", "audio", or
            "resource"), used to name the block in the error message.
        field_name: The field holding the payload, named in the error message.

    Raises:
        MCPError: If ``data`` contains a URI scheme prefix.
    """
    scheme_candidate = data.split(",", 1)[0]
    if ":" not in scheme_candidate:
        return
    scheme = scheme_candidate.split(":", 1)[0]
    raise MCPError(
        code=-32602,
        message=(
            f"Invalid {content_type} content: '{field_name}' must be a raw base64-encoded string, "
            f"not a {scheme!r} scheme value"
        ),
    )


def build_content_block(
    block: _ContentBlock | dict[str, object],
    negotiated_version: str,
) -> dict[str, object]:
    """Build a single MCP content block for the wire.

    Accepts either a content model instance or an equivalent dict (keyed by a
    ``type`` discriminator: ``"text"``, ``"image"``, ``"audio"``, or
    ``"resource_link"``, or ``"resource"``) and serializes it to the wire shape, omitting unset
    optional fields rather than emitting them as ``null``. ``ImageContent``,
    ``AudioContent``, ``ResourceLinkContent``, and ``EmbeddedResource`` are emitted unconditionally
    regardless of negotiated protocol version: image content has existed
    since the first spec revision, audio content was added in `2025-03-26`,
    and resource links in tool results were added in `2025-06-18`. None of
    these predate the negotiated version range this router supports, so none
    are gated. ``negotiated_version`` is retained on the signature for
    content types that may require version gating in the future.

    Args:
        block: Content model instance or dict with a ``type`` discriminator.
        negotiated_version: The protocol version negotiated for this
            connection (e.g. "2025-11-25").

    Returns:
        The wire-shape dict for the block.

    Raises:
        MCPError: If the block's ``type`` is unrecognized, or if an
            image/audio block's ``data`` (or embedded resource's ``blob``)
            carries a URI scheme instead of raw base64.

    Example:
        >>> build_content_block(TextContent(text="hi"), "2025-06-18")
        {'type': 'text', 'text': 'hi'}
        >>> build_content_block(
        ...     ImageContent(data="aGVsbG8=", mimeType="image/png"), "2025-06-18"
        ... )
        {'type': 'image', 'data': 'aGVsbG8=', 'mimeType': 'image/png'}
    """
    block_type = _content_block_type(block)
    model_cls = _CONTENT_MODEL_BY_TYPE.get(block_type or "")
    if model_cls is None:
        raise MCPError(code=-32602, message=f"Unknown content block type: {block_type!r}")

    model = block if isinstance(block, model_cls) else model_cls.model_validate(block)

    if isinstance(model, (ImageContent, AudioContent)):
        _validate_content_data_scheme(model.data, model.type)
    elif isinstance(model, EmbeddedResource) and model.resource.blob is not None:
        _validate_content_data_scheme(model.resource.blob, model.type, "blob")

    return model.model_dump(exclude_none=True, by_alias=True)


_CONTENT_BLOCK_MODEL_TYPES: tuple[
    type[TextContent], type[ImageContent], type[AudioContent], type[ResourceLinkContent], type[EmbeddedResource]
] = (TextContent, ImageContent, AudioContent, ResourceLinkContent, EmbeddedResource)


def _is_content_item(item: object) -> bool:
    """Return True for a content model instance or a dict that is a valid content block.

    A dict qualifies only when its ``type`` names a content model, it carries
    no keys beyond that model's fields, and it validates against the model.
    Anything else (plain data that happens to use a colliding ``type``) is not
    a content block and keeps its JSON-text serialization.
    """
    if isinstance(item, _CONTENT_BLOCK_MODEL_TYPES):
        return True
    if not isinstance(item, dict):
        return False
    item_type = item.get("type")
    model_cls = _CONTENT_MODEL_BY_TYPE.get(item_type) if isinstance(item_type, str) else None
    if model_cls is None:
        return False
    allowed = {field.alias or name for name, field in model_cls.model_fields.items()} | set(model_cls.model_fields)
    if not set(item) <= allowed:
        return False
    try:
        model_cls.model_validate(item)
    except ValidationError:
        return False
    return True


def _as_content_blocks(
    result: object,
) -> list[_ContentBlock | dict[str, object]] | None:
    """Recognize a tool result as one or more content blocks.

    A tool may return a single content block (a model instance such as
    ``ImageContent``, or a dict whose ``type`` is one of ``text``, ``image``,
    ``audio``, ``resource_link``, ``resource``) or a non-empty list in which
    every item is such a block. Models and dicts may be mixed. Dicts that do
    not validate as a content block with no extra keys (plain data) are not
    content blocks.

    Args:
        result: The raw value returned by a tool handler.

    Returns:
        A list of content blocks if ``result`` matches one of the recognized
        shapes, otherwise None so the caller falls back to JSON/text wrapping.
    """
    if _is_content_item(result):
        return [cast("_ContentBlock | dict[str, object]", result)]
    if isinstance(result, list) and result and all(_is_content_item(item) for item in result):
        return cast("list[_ContentBlock | dict[str, object]]", result)
    return None


class ElicitationManager:
    """Server-to-client elicitation request manager.

    Enqueues elicitation/create requests via a SessionStore and correlates
    client responses to waiting callers using asyncio.Future objects keyed by
    request ID. Validates accept responses against requestedSchema.

    Attributes:
        _session_store: SessionStore used to enqueue elicitation requests.
        _pending: Map of request_id to asyncio.Future awaiting client response.

    Example::

        manager = ElicitationManager(session_store=store)
        response = await manager.create(
            session_id="sess-1",
            message="Please confirm",
            requested_schema={"type": "object", "properties": {}},
        )
        assert response["action"] in ("accept", "decline", "cancel")
    """

    def __init__(self, session_store: SessionStore) -> None:
        """Initialize with a SessionStore.

        Args:
            session_store: SessionStore instance for enqueueing requests.
        """
        self._session_store = session_store
        self._pending: dict[str, asyncio.Future] = {}
        self._owners: dict[str, str] = {}

    async def create(
        self,
        session_id: str,
        message: str,
        requested_schema: dict,
        *,
        send: MessageSender | None = None,
    ) -> dict[str, object]:
        """Send an elicitation/create request to the client and await the response.

        Generates a UUID4 request_id, enqueues the request via the SessionStore,
        registers a Future, and awaits it with a 30-second timeout. Validates
        accept responses against requestedSchema.

        Args:
            session_id: UUID4 string identifying the target session.
            message: Human-readable message to display to the user.
            requested_schema: JSON Schema dict describing the expected content.
            send: Optional sender that replaces the session queue for the request.

        Returns:
            Dict with action ("accept", "decline", "cancel") and optional content.

        Raises:
            MCPError: -32603 if the client does not respond within 30 seconds.
            MCPError: the client's error code if the client replies with an error.
        """
        request_id = str(uuid4())
        notification: dict[str, object] = {
            "jsonrpc": "2.0",
            "method": "elicitation/create",
            "id": request_id,
            "params": {
                "message": message,
                "requestedSchema": requested_schema,
            },
        }
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        self._owners[request_id] = session_id
        try:
            if send is not None:
                await send(notification)
            else:
                await self._session_store.enqueue_message(session_id, notification)
            client_response = await asyncio.wait_for(future, timeout=_ELICITATION_TIMEOUT)
            return _validate_elicitation_response(client_response, requested_schema)
        except TimeoutError as err:
            raise MCPError(
                code=-32603,
                message=f"Elicitation request timed out after {_ELICITATION_TIMEOUT:.0f}s",
            ) from err
        finally:
            self._pending.pop(request_id, None)
            self._owners.pop(request_id, None)

    def _owned_future(self, request_id: str, session_id: str | None) -> asyncio.Future | None:
        """Return the pending future for request_id unless another session owns it."""
        if session_id is not None and self._owners.get(request_id) != session_id:
            logger.debug("Ignoring elicitation reply for request %.80r from a non-owning session", request_id)
            return None
        return self._pending.get(request_id)

    def handle_response(self, request_id: str, response: object, *, session_id: str | None = None) -> None:
        """Correlate a client elicitation response to the waiting create call.

        Looks up the Future registered for request_id and sets its result.
        Silently ignores unknown IDs. The response is passed through unchanged;
        a non-object value makes the waiting create call raise MCPError -32602.

        Args:
            request_id: Request ID matching the original elicitation/create.
            response: Raw result from the client, normally a dict containing
                action and content.
            session_id: Session that sent the reply. When given, the reply is
                ignored unless it matches the session that issued the request.

        Returns:
            None
        """
        future = self._owned_future(request_id, session_id)
        if future is not None and not future.done():
            future.set_result(response)

    def handle_error(self, request_id: str, error: dict, *, session_id: str | None = None) -> None:
        """Fail the waiting create call with the client's JSON-RPC error.

        Silently ignores unknown IDs.

        Args:
            request_id: Request ID matching the original elicitation/create.
            error: JSON-RPC error object with code and message.
            session_id: Session that sent the reply. When given, the reply is
                ignored unless it matches the session that issued the request.

        Returns:
            None
        """
        future = self._owned_future(request_id, session_id)
        if future is not None and not future.done():
            future.set_exception(_client_error_to_mcp_error(error))


def _is_wire_id(value: object) -> bool:
    """Return True for a JSON-RPC id or progress token: a str or a non-bool int."""
    return isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))


def _cancel_key(session_id: str, request_id: object) -> str:
    """Build the per-session cancellation key, keeping 1 and "1" distinct."""
    return f"{session_id}\x1f{type(request_id).__name__}:{request_id}"


_STREAM_SEND_TIMEOUT = 30.0
"""Seconds a producer waits on a full request stream before falling back to the session queue."""


class _RequestStream:
    """Private per-request message channel backing a tools/call SSE response.

    Messages sent while the stream is open are framed onto the POST's own SSE
    response. A bounded queue makes a producer wait when the client reads
    slowly. ``None`` is the end-of-stream marker.
    """

    def __init__(self) -> None:
        """Create an open stream with a queue bounded at the session queue size."""
        self._queue: asyncio.Queue[tuple[dict, str] | None] = asyncio.Queue(maxsize=_QUEUE_MAX)
        self._closed = asyncio.Event()
        self._in_flight: dict | None = None
        self.flush: asyncio.Task[None] | None = None

    @property
    def is_open(self) -> bool:
        """Whether the stream can still accept messages."""
        return not self._closed.is_set()

    async def send(self, message: dict | None, *, timeout: float | None = None) -> bool:
        """Queue a message for the stream, waiting while the queue is full.

        The message is serialized here so an unserializable payload raises in
        the producing tool rather than inside the response body generator.

        Args:
            message: JSON-RPC message, or None to end the stream.
            timeout: Seconds to wait on a full queue before giving up; None
                waits until the message is queued or the stream closes. The
                final response and end marker must not use a timeout.

        Returns:
            True if queued, False if the stream closed or the queue stayed
            full for ``timeout`` seconds before it could be.
            A producer blocked on a full queue can, in rare cases, still have
            its put complete after ``drain`` freed a slot; that message then
            sits in the closed, never-read queue.

        Raises:
            TypeError: If ``message`` is not JSON serializable.
            ValueError: If ``message`` contains a circular reference or a
                NaN or infinite number.
        """
        if self._closed.is_set():
            return False
        item = None if message is None else (message, f"data: {json.dumps(message, allow_nan=False)}\n\n")
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull:
            pass
        else:
            return True
        put = asyncio.ensure_future(self._queue.put(item))
        closed = asyncio.ensure_future(self._closed.wait())
        try:
            await asyncio.wait({put, closed}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            return put.done() and not put.cancelled()
        finally:
            put.cancel()
            closed.cancel()

    def close(self) -> None:
        """Stop accepting messages and release producers waiting on a full queue."""
        self._closed.set()

    async def frames(self) -> AsyncGenerator[str]:
        r"""Yield SSE data frames until the end-of-stream marker.

        The message behind the last yielded frame stays recorded as in flight
        until the consumer asks for the next one, so a frame whose send failed
        or was cancelled can still be recovered by ``drain``.

        Yields:
            ``data: <json>\n\n`` frames.
        """
        while True:
            self._in_flight = None
            item = await self._queue.get()
            if item is None:
                return
            message, frame = item
            self._in_flight = message
            yield frame

    async def wait_flushed(self) -> None:
        """Wait for the post-close leftover flush so later messages queue behind it."""
        if self.flush is not None:
            await asyncio.shield(self.flush)

    def drain(self) -> list[dict]:
        """Remove and return messages that were queued but never delivered.

        Includes the frame that was being sent when the stream ended, since its
        delivery cannot be confirmed.
        """
        pending: list[dict] = []
        if self._in_flight is not None:
            pending.append(self._in_flight)
            self._in_flight = None
        while not self._queue.empty():
            item = self._queue.get_nowait()
            if item is not None:
                pending.append(item[0])
        return pending


class _CommitStream(_RequestStream):
    """Request stream that records when the first notification is queued.

    A stateless tools/call stays undecided between JSON and SSE until a
    notification exists; the first one commits the response to SSE.
    """

    def __init__(self) -> None:
        """Create an open stream that has not yet committed to SSE."""
        super().__init__()
        self.first_message = asyncio.Event()

    @property
    def committed(self) -> bool:
        """Whether a notification has been queued."""
        return self.first_message.is_set()

    async def send(self, message: dict | None, *, timeout: float | None = None) -> bool:
        """Queue a message, marking the stream committed when it is a notification.

        Args:
            message: JSON-RPC message, or None to end the stream.
            timeout: Seconds to wait on a full queue; see ``_RequestStream.send``.

        Returns:
            True if queued, False if the stream closed or the wait timed out.
        """
        if message is not None and "method" in message:
            self.first_message.set()
        return await super().send(message, timeout=timeout)


@dataclass
class _InputRound:
    """Answers available to, and input requests recorded by, one stateless handler run.

    Attributes:
        answers: Answers by key: those carried in requestState, overridden by inputResponses.
        consumed: Answers the handler actually asked for, each with the hash of the
            request it answered, carried into the next requestState.
        pending: Input requests the handler made that have no answer yet, by key.
        counts: Default-key counters per input-request method.
        expected: Request hash each answer was given for, by key; an answer whose
            current request hashes differently is treated as unanswered.
        asked: Request hash of each key asked so far in this run.
    """

    answers: dict[str, object]
    expected: dict[str, str] = field(default_factory=dict)
    asked: dict[str, str] = field(default_factory=dict)
    consumed: dict[str, object] = field(default_factory=dict)
    pending: dict[str, dict[str, object]] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def default_key(self, method: str) -> str:
        """Return the next default key ``"<method>#<n>"``, counting from 1 per method."""
        self.counts[method] = self.counts.get(method, 0) + 1
        return f"{method}#{self.counts[method]}"


@dataclass
class _TaskRun:
    """Escalation state of one stateless tools/call that may turn into a task.

    Attributes:
        supervisor: Task supervisor that owns the task created on escalation.
        owner: Caller identity the task is bound to.
        escalated: Set once the handler called ``ToolContext.start_task``.
        task_id: Identifier of the created task; None until the handler escalates.
        created: The record as created, kept to answer with when the store cannot be read back.
        start_lock: Serializes concurrent ``start_task`` calls so one task is created.
        runner: The asyncio task running the handler.
    """

    supervisor: _TaskSupervisor
    owner: str | None
    escalated: asyncio.Event = field(default_factory=asyncio.Event)
    task_id: str | None = None
    created: TaskRecord | None = None
    start_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    runner: asyncio.Task[dict[str, object]] | None = None


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _arguments_hash(arguments: object) -> str:
    """Hash canonical JSON (sorted keys, compact) of the arguments; absent means ``{}``."""
    canonical = json.dumps({} if arguments is None else arguments, sort_keys=True, separators=(",", ":"))
    return _sha256_hex(canonical)


def _request_hash(method: str, params: dict[str, object]) -> str:
    """Hash canonical JSON of one input request, so an answer binds to the question it answered."""
    return _sha256_hex(json.dumps({"method": method, "params": params}, sort_keys=True, separators=(",", ":")))


def _principal_hash(caller: str | None, secret: bytes) -> str | None:
    """Return the keyed HMAC-SHA256 of the caller identity, so low-entropy ids cannot be confirmed by guessing."""
    if caller is None:
        return None
    return hmac.new(secret, caller.encode(), hashlib.sha256).hexdigest()


def _answers_from_request_state(
    token: str,
    secret: bytes,
    method: str,
    name: str,
    arguments: object,
    caller: str | None,
    ttl_seconds: int,
) -> tuple[dict[str, dict[str, object]], dict[str, str]]:
    """Verify a requestState token against this request and return its consumed answers.

    Args:
        token: requestState string from the retried request.
        secret: HMAC key the token must be signed with.
        method: JSON-RPC method of this request.
        name: Tool or prompt name of this request.
        arguments: Arguments of this request (None when absent).
        caller: Identity from ``_caller_identity``, or None for anonymous.
        ttl_seconds: Longest age, in seconds, a token may have.

    Returns:
        The answers the earlier run consumed, by key, each an object with the
        ``hash`` of the request it answered and the ``answer``; and the ``hash``
        of each request the earlier run left pending, by key.

    Raises:
        MCPError: -32602 for any oversized token, bad signature, format, version,
            binding mismatch (method, name, arguments, caller), or a token older
            than the TTL. One message covers every cause so a probe learns nothing.
    """
    if len(token) > _MAX_REQUEST_STATE_CHARS:
        raise MCPError(code=-32602, message=_INVALID_REQUEST_STATE)
    try:
        payload = decode_request_state(token, secret)
    except ValueError as e:
        raise MCPError(code=-32602, message=_INVALID_REQUEST_STATE) from e
    issued_at = payload.get("issuedAt")
    answers = payload.get("answers")
    pending = payload.get("pending")
    bound = (
        payload.get("version") == _REQUEST_STATE_VERSION
        and payload.get("method") == method
        and payload.get("name") == name
        and payload.get("argumentsHash") == _arguments_hash(arguments)
        and payload.get("principalHash") == _principal_hash(caller, secret)
        and isinstance(issued_at, int)
        and not isinstance(issued_at, bool)
        and isinstance(answers, dict)
        and all(isinstance(e, dict) and isinstance(e.get("hash"), str) and "answer" in e for e in answers.values())
        and isinstance(pending, dict)
        and all(isinstance(h, str) for h in pending.values())
    )
    if not bound or time.time() - cast(int, issued_at) > ttl_seconds:
        raise MCPError(code=-32602, message=_INVALID_REQUEST_STATE)
    return cast("dict[str, dict[str, object]]", answers), cast("dict[str, str]", pending)


def _caller_identity(request: Request, api_key: str | None, bearer_token: str | None) -> str | None:
    """Derive an opaque identity for the authenticated caller.

    Preference order: ``oauth:{request.state.oauth_client_id}``, then
    ``conn:{request.state.connection_id}`` (falsy values such as an empty
    string count as unset, matching the session creators), then ``sha256:`` plus an unsalted
    SHA-256 digest of the bearer token, then ``sha256:`` plus one of the API
    key. The prefixes keep the namespaces from colliding. Call only after
    ``_check_authentication`` so validators and middleware have set state.

    Args:
        request: FastAPI Request object.
        api_key: Value from the X-API-Key header, or None.
        bearer_token: Bearer token from the Authorization header, or None.

    Returns:
        Identity string, or None for an anonymous caller. Never a raw credential.
    """
    for attr, prefix in (("oauth_client_id", "oauth"), ("connection_id", "conn")):
        value = getattr(request.state, attr, None)
        if value:
            return f"{prefix}:{value}"
    if bearer_token:
        return "sha256:" + hashlib.sha256(f"bearer:{bearer_token}".encode()).hexdigest()
    if api_key:
        return "sha256:" + hashlib.sha256(f"api_key:{api_key}".encode()).hexdigest()
    return None


def _session_owner_mismatch(session: object, caller: str | None) -> bool:
    """Report whether a session is bound to a different caller.

    Args:
        session: Stored session object; an absent or None ``owner`` means unbound.
        caller: Identity from ``_caller_identity``, or None for anonymous.

    Returns:
        True when the session has an owner and the caller is not that owner.
    """
    stored = getattr(session, "owner", None)
    if stored is None:
        return False
    if caller is None:
        return True
    return not hmac.compare_digest(str(stored).encode(), caller.encode())


_anonymous_tasks_warned = False


async def _cancel_pending_next(pending: asyncio.Future[tuple[int, dict]] | None) -> None:
    """Cancel an outstanding subscriber ``__anext__`` and wait for it, so the generator can be closed.

    Args:
        pending: The in-flight ``__anext__`` future, or None.
    """
    if pending is not None:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


def _warn_if_tasks_anonymous(caller: str | None) -> None:
    """Warn once per process when a task is created for an anonymous caller.

    Anonymous callers share one owner, so they can read and cancel each other's tasks.

    Args:
        caller: Identity from ``_caller_identity``.
    """
    global _anonymous_tasks_warned
    if caller is None and not _anonymous_tasks_warned:
        _anonymous_tasks_warned = True
        logger.warning(
            "Task created for an anonymous caller; anonymous callers share one task owner. "
            "Set request.state.connection_id or request.state.oauth_client_id (for example in an "
            "auth_validator) to isolate tasks per caller"
        )


def _warn_if_owner_unset(session: McpSessionData, caller: str | None) -> None:
    """Warn when a freshly created callback session is not bound to the caller.

    The router never builds McpSessionData for callback sessions, so the
    user's ``session_creator`` and ``session_getter`` must persist the owner.

    Args:
        session: Session data returned by ``session_getter`` after creation.
        caller: Identity from ``_caller_identity``.
    """
    if session.owner != caller:
        logger.warning(
            "Callback session %s is not bound to its creator; "
            "session_creator must store McpSessionData.owner and session_getter must return it",
            session.session_id,
        )


async def _delete_session_quietly(store: SessionStore, session_id: str) -> None:
    """Delete a half-created session without masking the error being handled.

    Args:
        store: Session store holding the session.
        session_id: ID of the session to roll back.
    """
    try:
        await store.delete(session_id)
    except Exception:
        logger.exception("Failed to roll back session: %s", session_id)


async def _check_authentication(
    request: Request,
    auth_validator: AuthValidator | None = None,
) -> tuple[str | None, str | None, Any]:
    """
    Check authentication headers and validate credentials.

    Extracts authentication credentials from request headers and optionally
    validates them using the provided auth_validator callback.

    Args:
        request: FastAPI Request object
        auth_validator: Optional callback to validate credentials

    Returns:
        Tuple of (api_key, bearer_token, auth_result) where:
        - api_key: Value from X-API-Key header or None
        - bearer_token: Token from Authorization Bearer header or None
        - auth_result: The raw validator return value when a validator is
          configured (truthy → authenticated; stored at
          request.state.auth_context), or a bool when no validator is
          configured (True if credentials are present, False otherwise)

    Note:
        Non-constant-time string comparison for "bearer " prefix is acceptable.
        This only leaks whether the 7-char prefix exists, not the actual token.
        Real token validation with constant-time comparison occurs in validator.
    """
    headers = request.headers
    api_key = headers.get("x-api-key")
    auth_header = headers.get("authorization", "")

    # Note: Non-constant-time string comparison for "bearer " prefix is acceptable here.
    # This only leaks whether the 7-char prefix exists, not the actual token value.
    # Real token validation with constant-time comparison occurs in auth_validator.
    has_bearer = auth_header.lower().startswith("bearer ")
    bearer_token = auth_header[7:].strip() if has_bearer else None

    # If validator provided, capture the full return value
    if auth_validator is not None:
        auth_result = await auth_validator(api_key, bearer_token)
        if auth_result:
            request.state.auth_context = auth_result
    else:
        # Default behavior: just check presence (no actual validation)
        auth_result = bool(api_key or has_bearer)

    return api_key, bearer_token, auth_result


def _validate_icons(icons: Sequence[object]) -> None:
    """Validate a sequence of icon dicts against the Icon scheme/MIME allowlist.

    Shared by `create_mcp_router` (construction-time `server_info` check)
    and `_merged_server_info` (per-request `server_info` check); each caller
    catches `ValidationError` and re-raises as its own exception type.

    Args:
        icons: Sequence of icon dicts (or Icon-compatible mappings) to
            validate.

    Raises:
        ValidationError: If any icon fails `Icon`'s scheme/MIME validation.
    """
    for icon in icons:
        Icon.model_validate(icon)


def _snapshot_extensions(extensions: dict[str, dict[str, object]] | None) -> dict[str, dict[str, object]]:
    """Validate extensions and return a deep snapshot detached from the caller's dict.

    Args:
        extensions: Optional mapping of extension identifier to its settings object.

    Returns:
        A deep copy of ``extensions``, or an empty dict when ``extensions`` is None.

    Raises:
        ValueError: If ``extensions`` is not a dict, a key is not a non-empty str,
            a value is not a dict, or the mapping is not JSON-serializable.
    """
    if extensions is None:
        return {}
    if not isinstance(extensions, dict):
        raise ValueError("extensions must be a dict or None.")
    for key, value in extensions.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"extensions keys must be non-empty strings, got {key!r}.")
        if not isinstance(value, dict):
            raise ValueError(f"extensions[{key!r}] must be a dict.")
    try:
        return json.loads(json.dumps(extensions, allow_nan=False))
    except (TypeError, ValueError) as e:
        raise ValueError(f"extensions must be JSON-serializable: {e}") from e


def _merged_server_info(server_info: ServerInfo | None) -> dict[str, object]:
    """Merge caller-supplied server info over the default name and version.

    Args:
        server_info: Optional custom server metadata; never mutated.

    Returns:
        New dict with default keys first, then extra keys in caller order.

    Raises:
        MCPError: Code -32602 if any icon in ``server_info`` fails validation.
    """
    icons = (server_info or {}).get("icons")
    if icons:
        try:
            _validate_icons(icons)
        except ValidationError as e:
            raise MCPError(code=-32602, message=f"Invalid server_info icon: {e}") from e

    from fastapi_mcp_router import __version__  # deferred to avoid circular import

    default_info: dict[str, object] = {"name": "fastapi-mcp-router", "version": __version__}
    return {**default_info, **(server_info or {})}


def create_mcp_router(
    registry: MCPToolRegistry,
    *,
    rate_limit_dependency: Callable[..., Awaitable[None]] | None = None,
    auth_validator: AuthValidator | None = None,
    base_url: str | None = None,
    session_getter: SessionGetter | None = None,
    session_creator: SessionCreator | None = None,
    tool_filter: ToolFilter | None = None,
    server_info: ServerInfo | None = None,
    extensions: dict[str, dict[str, object]] | None = None,
    event_subscriber: EventSubscriber | None = None,
    oauth_resource_metadata: dict[str, object] | None = None,
    session_store: SessionStore | None = None,
    resource_registry: ResourceRegistry | None = None,
    prompt_registry: PromptRegistry | None = None,
    sampling_enabled: bool = False,
    completion_handler: Callable[..., Awaitable[object]] | None = None,
    legacy_sse: bool = False,
    enable_telemetry: bool = True,
    extract_trace_context: bool = True,
    extract_baggage: bool = False,
    shutdown_event: asyncio.Event | None = None,
    request_state_secret: str | bytes | None = None,
    request_state_ttl_seconds: int = _DEFAULT_REQUEST_STATE_TTL_SECONDS,
    max_listen_streams_per_caller: int | None = _DEFAULT_MAX_LISTEN_STREAMS_PER_CALLER,
    max_tasks_per_caller: int | None = _DEFAULT_MAX_TASKS_PER_CALLER,
    task_store: TaskStore | None = None,
) -> APIRouter:
    """
    Create FastAPI router for MCP protocol.

    Creates a configured APIRouter with a single POST endpoint for handling
    MCP JSON-RPC requests. The endpoint validates the MCP-Protocol-Version
    header, routes methods to appropriate handlers, and returns JSON-RPC
    formatted responses.

    The router is designed to be mounted with prefix="/mcp" in the main
    FastAPI application, creating the /mcp endpoint for MCP communication.

    Args:
        registry: Tool registry containing registered MCP tools and their
            handlers. Used for tool discovery (tools/list) and execution
            (tools/call) operations.
        rate_limit_dependency: Optional FastAPI dependency for rate limiting.
            If provided, will be applied to both GET and POST endpoints using
            Depends(). Should be an async callable that raises HTTPException
            when rate limit is exceeded. If None, no rate limiting is applied.
        auth_validator: Optional callback to validate authentication credentials.
            Takes (api_key, bearer_token) and returns True if valid. If None,
            only checks credential presence without validation. Should use
            constant-time comparison for tokens to prevent timing attacks.
        base_url: Optional base URL for OAuth discovery metadata. If provided,
            will be used in WWW-Authenticate header for resource_metadata URL.
            If None, falls back to request.base_url. This prevents host header
            injection attacks in production environments.
        session_getter: Optional callback to retrieve session data by session ID.
            Takes session_id (str) and returns session data dict or None if not
            found. Used for SSE streaming to restore session state.
        session_creator: Optional callback to create new session for user.
            Takes user_id (str) and returns new session_id (str). Used when
            initializing SSE streaming connection.
        tool_filter: Optional callback to filter tools based on connection type.
            Takes is_oauth (bool) and returns list of tool names to exclude,
            or None to include all tools. Used to hide tools from specific
            connection types (e.g., hide connection_info from OAuth connections).
            Excluded tools are hidden from tools/list and rejected on tools/call
            with -32602 "Tool not found", exactly like an unregistered tool.
        server_info: Optional server metadata for MCP initialize response.
            If provided, merges with default server info (name, version).
            Supports fields like title, description, icons, and websiteUrl
            for Claude Custom Connectors branding.
        extensions: Optional extension settings keyed by extension identifier,
            advertised as capabilities.extensions in server/discover (and in
            initialize, except the tasks key). Snapshotted at construction; None
            or empty omits the key. Including TASKS_EXTENSION
            enables tasks/get, tasks/update, and tasks/cancel on stateless
            versions; it is never advertised as capabilities.tasks, and legacy
            versions answer those methods with -32601. A registry tool whose
            task_support is not "forbidden" logs one warning per tool when
            TASKS_EXTENSION is absent: at construction for tools already
            registered, and on the first `tools/call` for tools registered later.
        event_subscriber: Optional callable that returns an async generator
            yielding (event_id, json_rpc_notification) tuples for a session.
            Takes (session_id, last_event_id) and returns AsyncGenerator. If
            None, SSE endpoint streams keepalives only (no regression).
        oauth_resource_metadata: Optional RFC 9728 Protected Resource Metadata
            dict. Must contain "resource" and "authorization_servers" keys. If
            None, no PRM endpoint is registered. Raises ValueError if provided
            without required keys.
        session_store: Optional SessionStore. Passing one selects stateful mode and
            provides session lifecycle (create/get/delete) and message queuing for
            streaming tool results. Cannot be combined with session_getter.
            Raises ValueError if both session_store and session_getter are
            provided.
        completion_handler: Optional async callable for completion/complete requests.
            Takes (ref, argument) and returns a dict with a "values" key (list).
            If None, completion/complete returns -32601 Method not found.
        resource_registry: Optional ResourceRegistry serving resources/list,
            resources/read, and resources/templates/list.
        prompt_registry: Optional PromptRegistry serving prompts/list and prompts/get.
        sampling_enabled: If True, enables server-to-client sampling. Requires
            session_store.
        legacy_sse: If True, also registers the legacy SSE GET endpoint.
        enable_telemetry: If True (default), emits OpenTelemetry spans and metrics
            when opentelemetry-api is installed.
        extract_trace_context: If True (default), `traceparent` and `tracestate`
            in a tools/call `params._meta` become the parent of the tool span.
            Client-controlled; set False when clients are untrusted.
        extract_baggage: If True, `baggage` in `params._meta` is extracted too
            (default False, since it propagates to downstream services). Only
            applies when `extract_trace_context` and `enable_telemetry` are true.
        shutdown_event: Optional asyncio.Event that signals SSE generators to
            exit gracefully. When set, both legacy SSE generators
            (store_event_stream and event_stream) break their loops and yield
            a ``: server-shutdown`` comment before returning. Running
            tasks-extension tasks are cancelled within about one poll interval
            (1 second) of the event being set; the event may be set from, and
            tasks may run on, any event loop. If None (default), generators
            run until client disconnect. MCPRouter creates and manages this
            automatically via its shutdown() method.
        request_state_secret: HMAC key signing the requestState returned with
            stateless input_required results. A str is encoded as UTF-8 and the
            key must be at least 32 bytes. If None, a random key is generated
            per router and a warning is logged on the first input_required
            result: set an explicit secret when running multiple workers or
            Lambda, where requests of one call may reach different processes.
        request_state_ttl_seconds: Seconds a requestState token stays valid
            (default 300). Tokens are signed, not encrypted, and not single-use,
            so a token can be replayed until it expires.
        max_listen_streams_per_caller: Maximum concurrently open
            subscriptions/listen streams per caller (default 10); None means
            unlimited. Anonymous callers share one count. Over the limit the
            request fails with -32000 at HTTP 429. The count is per process
            (per worker), not shared across workers.
        max_tasks_per_caller: Maximum non-terminal tasks one caller may hold
            when the tasks extension is enabled (default 100); None means
            unlimited. Anonymous callers share one count. Over the limit
            ``ctx.start_task()`` raises MCPError -32000, which fails the call.
            The cap is enforced by the task store, so it is shared by every
            router that uses the same store.
        task_store: Where task records live when the tasks extension is
            enabled. Defaults to an in-process store, which makes tasks
            per-process. Requires TASKS_EXTENSION in ``extensions``.

    Returns:
        Configured APIRouter with POST endpoint at route "". When included
        in main app with prefix="/mcp", creates /mcp endpoint.

    Raises:
        ValueError: If both session_store and session_getter are provided.
        ValueError: If sampling_enabled=True and session_store is None.
        ValueError: If oauth_resource_metadata is missing "resource" or
            "authorization_servers" keys.
        ValueError: If request_state_secret is shorter than 32 bytes.
        ValueError: If request_state_ttl_seconds is not greater than 0.
        ValueError: If max_listen_streams_per_caller is not a positive int or None.
        ValueError: If max_tasks_per_caller is not a positive int or None.
        ValueError: If task_store is given without the tasks extension.

    Example:
        >>> from fastapi import FastAPI, HTTPException
        >>> from fastapi_mcp_router import MCPToolRegistry, create_mcp_router
        >>>
        >>> app = FastAPI()
        >>> registry = MCPToolRegistry()
        >>>
        >>> @registry.tool()
        >>> async def hello(name: str) -> str:
        ...     '''Say hello to someone.'''
        ...     return f"Hello, {name}!"
        >>>
        >>> # Optional: Add authentication validator
        >>> async def validate_auth(api_key: str | None, token: str | None) -> bool:
        ...     if api_key:
        ...         return api_key == "valid-key"  # Use secrets.compare_digest
        ...     if token:
        ...         return token == "valid-token"  # Use secrets.compare_digest
        ...     return False
        >>>
        >>> # Optional: Add rate limiting dependency
        >>> async def rate_limit():
        ...     # Your rate limiting logic here
        ...     pass
        >>>
        >>> mcp_router = create_mcp_router(
        ...     registry,
        ...     rate_limit_dependency=rate_limit,
        ...     auth_validator=validate_auth,
        ...     base_url="https://api.example.com",
        ... )
        >>> app.include_router(mcp_router, prefix="/mcp")
        >>>
        >>> # Creates POST /mcp endpoint for MCP JSON-RPC requests
    """
    if session_store is not None and session_getter is not None:
        raise ValueError("session_store and session_getter are mutually exclusive. Provide one or the other, not both.")

    if sampling_enabled and session_store is None:
        raise ValueError("sampling_enabled=True requires session_store to be provided.")

    if request_state_secret is None:
        state_secret = secrets.token_bytes(_MIN_REQUEST_STATE_SECRET_BYTES)
    elif isinstance(request_state_secret, str):
        state_secret = request_state_secret.encode()
    else:
        state_secret = request_state_secret
    if len(state_secret) < _MIN_REQUEST_STATE_SECRET_BYTES:
        raise ValueError(f"request_state_secret must be at least {_MIN_REQUEST_STATE_SECRET_BYTES} bytes.")
    _secret_warning_pending = request_state_secret is None
    _task_support_warned: set[str] = set()
    state_ttl = request_state_ttl_seconds
    if request_state_ttl_seconds <= 0:
        raise ValueError("request_state_ttl_seconds must be greater than 0.")
    if max_listen_streams_per_caller is not None and (
        isinstance(max_listen_streams_per_caller, bool)
        or not isinstance(max_listen_streams_per_caller, int)
        or max_listen_streams_per_caller <= 0
    ):
        raise ValueError("max_listen_streams_per_caller must be a positive int or None.")
    if max_tasks_per_caller is not None and (
        isinstance(max_tasks_per_caller, bool) or not isinstance(max_tasks_per_caller, int) or max_tasks_per_caller <= 0
    ):
        raise ValueError("max_tasks_per_caller must be a positive int or None.")
    # Open listen streams per caller key; in-process only, so the cap applies per worker.
    open_listen_streams: dict[str | None, int] = {}

    if oauth_resource_metadata is not None:
        missing = [key for key in ("resource", "authorization_servers") if key not in oauth_resource_metadata]
        if missing:
            raise ValueError(f"oauth_resource_metadata is missing required keys: {missing}")

    server_info_icons = (server_info or {}).get("icons")
    if server_info_icons:
        try:
            _validate_icons(server_info_icons)
        except ValidationError as e:
            raise ValueError(f"Invalid server_info icon: {e}") from e

    extensions_snapshot = _snapshot_extensions(extensions)
    if task_store is not None and TASKS_EXTENSION not in extensions_snapshot:
        raise ValueError(f"task_store requires the {TASKS_EXTENSION} extension.")
    # Per-stream task notification feeds, keyed by task id. In-process only: each stream feeds on this
    # router's own writes.
    task_feeds: dict[str, list[list[dict]]] = {}

    def _task_notification(record: TaskRecord) -> dict | None:
        """Build the notifications/tasks message for a record, or None when it is not strict JSON."""
        params = {key: value for key, value in _task_detail(record).items() if key != "resultType"}
        message = {"jsonrpc": "2.0", "method": _TASKS_NOTIFICATION_METHOD, "params": params}
        try:
            json.dumps(message, allow_nan=False)
        except (TypeError, ValueError):
            logger.error("Task %s notification is not serializable; skipping", task_log_tag(record.task_id))
            return None
        return message

    def _push_to_feed(feed: list[dict], message: dict, task_id: str) -> None:
        # A terminal status must never be lost: a full feed sheds its oldest non-terminal message instead.
        if len(feed) >= _QUEUE_MAX:
            victim = next(
                (i for i, queued in enumerate(feed) if queued["params"]["status"] not in _TERMINAL_STATUSES), None
            )
            if victim is None and message["params"]["status"] not in _TERMINAL_STATUSES:
                logger.warning("Task notification feed full for task %s; dropping notification", task_log_tag(task_id))
                return
            if victim is not None:
                logger.warning("Task notification feed full for task %s; dropping oldest update", task_log_tag(task_id))
                del feed[victim]
        feed.append(message)

    def _on_task_change(record: TaskRecord) -> None:
        # Runs synchronously inside the supervisor after a successful store write; it must never raise.
        try:
            feeds = task_feeds.get(record.task_id)
            if not feeds:
                return
            message = _task_notification(record)
            if message is None:
                return
            for feed in feeds:
                _push_to_feed(feed, message, record.task_id)
        except Exception:
            logger.exception("Failed to queue task notification for task %s", task_log_tag(record.task_id))

    def _task_supervisor_ref() -> _TaskSupervisor:
        return cast(_TaskSupervisor, _task_supervisor)

    _task_supervisor = (
        _TaskSupervisor(
            task_store if task_store is not None else InMemoryTaskStore(),
            max_tasks_per_caller=max_tasks_per_caller,
            shutdown_event=shutdown_event,
            on_change=_on_task_change,
        )
        if TASKS_EXTENSION in extensions_snapshot
        else None
    )

    def _warn_task_support_mismatch(tool_name: str, task_support: str) -> None:
        problem = _task_support_extension_problem(tool_name, task_support, _task_supervisor is not None)
        if problem is not None and tool_name not in _task_support_warned:
            _task_support_warned.add(tool_name)
            logger.warning("%s; this tool runs synchronously", problem)

    # tool_filter depends on the connection, so it cannot be applied here: every tool already registered
    # is checked, excluded or not. Tools registered later are checked on their first tools/call.
    for registered in registry.get_raw_tools():
        _warn_task_support_mismatch(registered.name, registered.task_support)

    _tracer: Any = get_tracer(enable_telemetry)
    _meter: Any = get_meter(enable_telemetry)

    _request_counter: Any = None
    if _meter is not None:
        try:
            _meter_any_init = cast(Any, _meter)
            _request_counter = _meter_any_init.create_counter("mcp.server.request.count")
        except Exception as _meter_exc:
            logger.debug("OTel meter counter creation failed: %s", _meter_exc)

    router = APIRouter()

    # Create ProgressTracker for stateful mode; None in stateless mode
    # Strong references keep streaming tools/call tasks alive until they finish.
    _running_calls: set[asyncio.Task[Any]] = set()

    _progress_tracker = ProgressTracker(session_store=session_store) if session_store is not None else None

    # Create SamplingManager for stateful mode; None in stateless mode
    _sampling_manager = SamplingManager(session_store, sampling_enabled) if session_store is not None else None

    # Create MCPLoggingHandler for stateful mode; None in stateless mode
    _logging_handler = MCPLoggingHandler(session_store) if session_store is not None else None

    # Create ElicitationManager for stateful mode; None in stateless mode
    _elicitation_manager = ElicitationManager(session_store=session_store) if session_store is not None else None

    def _get_base_url(request: Request) -> str:
        """
        Get base URL for OAuth discovery metadata.

        Uses configured base_url if provided, otherwise falls back to
        request.base_url for local development. This prevents host header
        injection attacks in production.

        Args:
            request: FastAPI Request object

        Returns:
            Base URL without trailing slash (e.g., "https://api.example.com")
        """
        if base_url:
            return base_url.rstrip("/")
        # Use Starlette's built-in base_url property as fallback
        return str(request.base_url).rstrip("/")

    def _unauthenticated_response(request: Request) -> JSONResponse:
        """Build the 401 response for missing or invalid credentials.

        Args:
            request: FastAPI Request object (used to derive the base URL).

        Returns:
            401 JSONResponse with a WWW-Authenticate challenge, pointing at the
            protected resource metadata when oauth_resource_metadata is configured.
        """
        headers: dict[str, str] = {"WWW-Authenticate": 'Bearer realm="mcp"'}
        content: dict[str, object] = {
            "error": "Authentication required",
            "error_description": "Bearer token missing or invalid. Re-authenticate.",
        }
        if oauth_resource_metadata is not None:
            resource_metadata_url = f"{_get_base_url(request)}/.well-known/oauth-protected-resource"
            headers["WWW-Authenticate"] = f'Bearer resource_metadata="{resource_metadata_url}"'
            content["resource_metadata"] = resource_metadata_url
        return JSONResponse(status_code=401, headers=headers, content=content)

    def _sanitize_headers(headers: dict[str, str]) -> dict[str, str]:
        """
        Redact sensitive headers for safe logging.

        Args:
            headers: Request headers dictionary

        Returns:
            Dictionary with sensitive values redacted
        """
        sensitive = {"authorization", "x-api-key", "cookie", "x-csrf-token"}
        return {
            k: "[REDACTED]" if k.lower() in sensitive or k.lower().startswith("mcp-param-") else v
            for k, v in headers.items()
        }

    def _method_not_allowed() -> JSONResponse:
        """Build the 405 answer to GET/DELETE on a stateless protocol version.

        Returns:
            JSONResponse with status 405 and ``Allow: POST``.
        """
        return JSONResponse(
            status_code=405,
            headers={"Allow": "POST"},
            content={"error": "method_not_allowed"},
        )

    # Build dependencies list for endpoints
    dependencies = []
    if rate_limit_dependency is not None:
        dependencies.append(Depends(rate_limit_dependency))

    if legacy_sse:

        @router.get("", dependencies=dependencies, response_model=None)
        async def handle_mcp_sse(
            request: Request,
            background_tasks: BackgroundTasks,
        ) -> JSONResponse | StreamingResponse:
            """
            Handle GET requests to MCP endpoint for SSE streaming.

            Per MCP spec: "The client MAY issue an HTTP GET to the MCP endpoint.
            This can be used to open an SSE stream, allowing the server to
            communicate to the client."

            When session_getter/session_creator callbacks or session_store are
            provided, this endpoint returns an SSE stream for Streamable HTTP
            transport. Otherwise, returns server information for stateless mode.

            Args:
                request: FastAPI Request object
                background_tasks: FastAPI BackgroundTasks for async operations

            Returns:
                StreamingResponse with text/event-stream when session callbacks
                or session_store provided, otherwise JSONResponse with server info

            Raises:
                401 Unauthorized when authentication fails or identity not found
                404 Not Found when the session is terminated, expired, or unknown
                500 Internal Server Error when session creation fails
            """
            logger.info("Received GET request to MCP endpoint")

            if _is_stateless_request(request.headers.get("MCP-Protocol-Version"), None):
                return _method_not_allowed()

            # Check authentication using helper function
            _api_key, bearer_token, is_valid = await _check_authentication(request, auth_validator)

            # Require authentication: either X-API-Key or Authorization Bearer token
            if not is_valid:
                logger.warning("Unauthenticated GET request to MCP endpoint")
                return _unauthenticated_response(request)

            # session_store path: require Mcp-Session-Id header, resume existing session
            if session_store is not None:
                logger.info("session_store mode - establishing SSE stream")
                session_id_hdr = request.headers.get("Mcp-Session-Id")
                if not session_id_hdr:
                    logger.warning("Missing Mcp-Session-Id header for session_store GET")
                    return JSONResponse(
                        status_code=400,
                        content={
                            "error": "missing_session_id",
                            "error_description": "Mcp-Session-Id header required. Call POST initialize first.",
                        },
                    )
                store_session = await session_store.get(session_id_hdr)
                if store_session is not None and _session_owner_mismatch(
                    store_session, _caller_identity(request, _api_key, bearer_token)
                ):
                    logger.warning("Session owner mismatch on GET: %s", session_id_hdr)
                    store_session = None
                if store_session is None:
                    logger.warning("Session not found in store: %s", session_id_hdr)
                    return JSONResponse(
                        status_code=404,
                        content={
                            "error": "session_not_found",
                            "error_description": f"Session {session_id_hdr} not found or expired",
                            "action": "reconnect",
                        },
                    )

                last_event_id_hdr = request.headers.get("Last-Event-ID")
                if last_event_id_hdr is not None:
                    try:
                        store_last_event_id: int | None = int(last_event_id_hdr)
                    except ValueError:
                        store_last_event_id = None
                else:
                    store_last_event_id = None

                store_sid = store_session.session_id

                async def store_event_stream() -> AsyncGenerator[str]:
                    r"""
                    Generate SSE events merging event_subscriber and dequeue_messages.

                    Polls session_store.dequeue_messages() every tick (``_SSE_POLL_SECONDS``) and
                    delivers application events from event_subscriber. Sends a
                    keepalive comment every 30s when no events arrive.

                    Yields:
                        SSE-formatted strings: events as ``id: N\nevent: message\n
                        data: ...\n\n``, keepalives as ``: keepalive\n\n``.
                    """
                    logger.info("SSE stream established for session_store session: %s", store_sid)
                    yield ": SSE stream established\n\n"

                    sub_gen = event_subscriber(store_sid, store_last_event_id) if event_subscriber is not None else None
                    event_counter = 0
                    keepalive_ticks = 0  # 1 tick = _SSE_POLL_SECONDS; keepalive every _SSE_KEEPALIVE_TICKS
                    pending_next: asyncio.Future[tuple[int, dict]] | None = None

                    try:
                        while shutdown_event is None or not shutdown_event.is_set():
                            # Wait up to one tick for the next subscriber event. One pending
                            # __anext__ survives idle ticks: cancelling it would close the generator.
                            if sub_gen is not None:
                                if pending_next is None:
                                    pending_next = asyncio.ensure_future(sub_gen.__anext__())
                                await asyncio.wait({pending_next}, timeout=_SSE_POLL_SECONDS)
                                if not pending_next.done():
                                    keepalive_ticks += 1
                                else:
                                    finished, pending_next = pending_next, None
                                    try:
                                        ev_id, payload = finished.result()
                                    except StopAsyncIteration:
                                        sub_gen = None
                                        keepalive_ticks += 1
                                    else:
                                        yield f"id: {ev_id}\nevent: message\ndata: {json.dumps(payload)}\n\n"
                                        keepalive_ticks = 0
                            else:
                                await asyncio.sleep(_SSE_POLL_SECONDS)
                                keepalive_ticks += 1

                            # poll dequeue_messages every 1s
                            try:
                                messages = await session_store.dequeue_messages(store_sid)
                            except MCPError as e:
                                logger.warning(
                                    "dequeue_messages failed for session %s, retrying next tick: %s",
                                    store_sid,
                                    e,
                                )
                                messages = []
                            for msg in messages:
                                event_counter += 1
                                yield f"id: {event_counter}\nevent: message\ndata: {json.dumps(msg)}\n\n"
                            if messages:
                                keepalive_ticks = 0

                            # Send keepalive every 30s
                            if keepalive_ticks >= _SSE_KEEPALIVE_TICKS:
                                yield ": keepalive\n\n"
                                keepalive_ticks = 0

                        # Shutdown requested — notify client and close stream.
                        await _cancel_pending_next(pending_next)
                        pending_next = None
                        yield ": server-shutdown\n\n"

                    except asyncio.CancelledError:
                        logger.info("SSE stream cancelled for session_store session: %s", store_sid)
                        raise
                    except Exception:
                        logger.exception("SSE stream fatal error for session %s", store_sid)
                        await _cancel_pending_next(pending_next)
                        pending_next = None
                        if sub_gen is not None:
                            await sub_gen.aclose()
                            sub_gen = None
                        error_payload = json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": None,
                                "error": {"code": -32603, "message": "Internal stream error"},
                            }
                        )
                        yield f"event: error\ndata: {error_payload}\n\n"
                    finally:
                        # Also runs on GeneratorExit when the stream is closed at a yield.
                        await _cancel_pending_next(pending_next)
                        if sub_gen is not None:
                            await sub_gen.aclose()

                return StreamingResponse(
                    store_event_stream(),
                    media_type="text/event-stream",
                    headers={
                        "Mcp-Session-Id": store_sid,
                        "Cache-Control": "no-cache",
                        "Connection": "keep-alive",
                    },
                )

            # Check if callback-based session mode is active
            if session_getter is None or session_creator is None:
                logger.info("Session callbacks not provided - returning stateless mode info")
                # Return server information for stateless mode
                return JSONResponse(
                    status_code=200,
                    content={
                        "service": "MCP Server",
                        "transport": "HTTP (stateless)",
                        "supportedVersions": list(_SUPPORTED_PROTOCOL_VERSIONS),
                        "info": (
                            "This is an MCP (Model Context Protocol) server endpoint. "
                            "Send POST requests with JSON-RPC 2.0 payloads."
                        ),
                        "sse": "Not supported (stateless server)",
                        "headers": {
                            "MCP-Protocol-Version": (
                                "Optional. Defaults to 2025-03-26 if not provided. Use '2025-06-18' for latest version."
                            )
                        },
                        "methods": [
                            "initialize",
                            "tools/list",
                            "tools/call",
                            "ping",
                            "notifications/initialized",
                        ],
                    },
                )

            # API key connections are stateless - SSE only available for OAuth
            # Per MCP spec: GET must return 405 Method Not Allowed when SSE not supported
            is_oauth_connection = bearer_token is not None
            if not is_oauth_connection:
                logger.info("API key connection - SSE not available, returning 405")
                return JSONResponse(
                    status_code=405,
                    content={
                        "error": "method_not_allowed",
                        "error_description": (
                            "SSE streaming not available for API key connections. Use POST for requests."
                        ),
                    },
                )

            # OAuth connection with session callbacks - handle SSE streaming
            logger.info("OAuth connection - establishing SSE stream")

            # Extract Mcp-Session-Id header (optional)
            session_id_header = request.headers.get("Mcp-Session-Id")
            session_data: McpSessionData | None = None

            # If session ID provided, try to resume session
            if session_id_header:
                logger.info("Attempting to resume session: %s", session_id_header)
                session_data = await session_getter(session_id_header)
                if session_data is not None and _session_owner_mismatch(
                    session_data, _caller_identity(request, _api_key, bearer_token)
                ):
                    logger.warning("Session owner mismatch on GET: %s", session_id_header)
                    session_data = None
                if session_data is None:
                    logger.warning("Session not found or expired: %s", session_id_header)
                    return JSONResponse(
                        status_code=404,
                        content={
                            "error": "session_expired",
                            "error_description": f"Session {session_id_header} expired or not found",
                            "action": "reconnect",
                        },
                    )
                logger.info("Session resumed: %s", session_id_header)
            else:
                # No session ID - create new session
                # Extract identifier from request.state (set by auth_validator)
                # Auth validator sets either oauth_client_id (OAuth) or connection_id (API key)
                oauth_client_id = getattr(request.state, "oauth_client_id", None)
                connection_id = getattr(request.state, "connection_id", None)
                identifier = oauth_client_id or connection_id

                if identifier is None:
                    logger.warning(
                        "Cannot create session: neither oauth_client_id nor connection_id found in request.state"
                    )
                    logger.warning(
                        "Auth validator must set request.state.oauth_client_id (OAuth) "
                        "or request.state.connection_id (API key)"
                    )
                    sse_401_headers: dict[str, str] = {}
                    if oauth_resource_metadata is not None:
                        base_url_str = _get_base_url(request)
                        resource_metadata_url = f"{base_url_str}/.well-known/oauth-protected-resource"
                        sse_401_headers["WWW-Authenticate"] = f'Bearer resource_metadata="{resource_metadata_url}"'
                    return JSONResponse(
                        status_code=401,
                        headers=sse_401_headers,
                        content={
                            "error": "unauthorized",
                            "error_description": "Authentication succeeded but no associated identity found",
                        },
                    )

                # Create new session for this identifier
                auth_type = "oauth_client" if oauth_client_id else "connection"
                logger.info("Creating new session for %s: %s", auth_type, identifier)
                session_id = await session_creator(oauth_client_id, connection_id)

                # Fetch newly created session data
                session_data = await session_getter(session_id)
                if session_data is None:
                    logger.error("Failed to retrieve newly created session: %s", session_id)
                    return JSONResponse(
                        status_code=500,
                        content={
                            "error": "internal_error",
                            "error_description": "Failed to create session",
                        },
                    )
                _warn_if_owner_unset(session_data, _caller_identity(request, _api_key, bearer_token))
                logger.info("New session created: %s", session_id)

            # Extract Last-Event-ID for SSE resumption.
            # Header "0" -> int 0 (not None).
            # Header absent -> None.
            last_event_id_header = request.headers.get("Last-Event-ID")
            if last_event_id_header is not None:
                try:
                    last_event_id: int | None = int(last_event_id_header)
                    logger.info("Resuming from Last-Event-ID: %d", last_event_id)
                except ValueError:
                    logger.warning("Invalid Last-Event-ID header: %s", last_event_id_header)
                    last_event_id = None
            else:
                last_event_id = None

            session_label = session_data.session_id if session_data else "new"

            # Create SSE event stream generator
            async def event_stream() -> AsyncGenerator[str]:
                r"""
                Generate SSE events for the client.

                Delivers application events from event_subscriber alongside
                30-second keepalive comments. The keepalive timer resets each
                time an application event is delivered.

                Yields:
                    SSE-formatted strings: application events as
                    ``id: N\nevent: message\ndata: ...\n\n``, or keepalive
                    comments as ``: keepalive\n\n``.
                """
                logger.info("SSE stream established for session: %s", session_label)
                yield ": SSE stream established\n\n"

                # Acquire the application-event generator if subscriber provided.
                sid = session_data.session_id if session_data else session_label
                gen = event_subscriber(sid, last_event_id) if event_subscriber is not None else None
                pending_next: asyncio.Future[tuple[int, dict]] | None = None

                try:
                    if gen is None:
                        # keepalive-only stream when no subscriber provided.
                        # Poll per tick rather than awaiting the event, so it may be bound to any loop.
                        keepalive_ticks = 0
                        while shutdown_event is None or not shutdown_event.is_set():
                            await asyncio.sleep(_SSE_POLL_SECONDS)
                            keepalive_ticks += 1
                            if keepalive_ticks >= _SSE_KEEPALIVE_TICKS:
                                yield ": keepalive\n\n"
                                keepalive_ticks = 0
                    else:
                        # deliver events; keepalive fires every 30s between events.
                        # Poll every 1s so shutdown_event is checked promptly.
                        # One pending __anext__ survives idle ticks: cancelling it would close the generator.
                        keepalive_ticks = 0
                        while shutdown_event is None or not shutdown_event.is_set():
                            if pending_next is None:
                                pending_next = asyncio.ensure_future(gen.__anext__())
                            await asyncio.wait({pending_next}, timeout=_SSE_POLL_SECONDS)
                            if not pending_next.done():
                                keepalive_ticks += 1
                                # 30s elapsed without an event — send keepalive.
                                if keepalive_ticks >= _SSE_KEEPALIVE_TICKS:
                                    yield ": keepalive\n\n"
                                    keepalive_ticks = 0
                                continue
                            finished, pending_next = pending_next, None
                            try:
                                event_id, payload = finished.result()
                            except StopAsyncIteration:
                                # empty or exhausted generator — close stream cleanly.
                                break
                            yield f"id: {event_id}\nevent: message\ndata: {json.dumps(payload)}\n\n"
                            keepalive_ticks = 0

                    # Shutdown requested — notify client and close stream.
                    if shutdown_event is not None and shutdown_event.is_set():
                        await _cancel_pending_next(pending_next)
                        pending_next = None
                        yield ": server-shutdown\n\n"
                except asyncio.CancelledError:
                    # client disconnected — log session ID, do not crash.
                    logger.info("SSE stream cancelled for session: %s", session_label)
                    raise
                finally:
                    # Also runs on GeneratorExit when the stream is closed at a yield.
                    await _cancel_pending_next(pending_next)
                    if gen is not None:
                        await gen.aclose()

            # Return streaming response with Mcp-Session-Id header
            return StreamingResponse(
                event_stream(),
                media_type="text/event-stream",
                headers={
                    "Mcp-Session-Id": session_data.session_id if session_data else "error",
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                },
            )

    @router.delete("", dependencies=dependencies, status_code=204)
    async def delete_mcp_session(request: Request) -> Response:
        """
        Delete an MCP session by session ID.

        Args:
            request: FastAPI Request object containing Mcp-Session-Id header

        Returns:
            204 No Content on successful deletion.
            404 Not Found when session_store absent or session not found.
            405 Method Not Allowed (Allow: POST) on a stateless protocol version.
            401 Unauthorized when authentication is missing or invalid.
        """
        if _is_stateless_request(request.headers.get("MCP-Protocol-Version"), None):
            return _method_not_allowed()
        _api_key, _bearer_token, is_valid = await _check_authentication(request, auth_validator)
        if not is_valid:
            logger.warning("Unauthenticated DELETE request to MCP endpoint")
            return _unauthenticated_response(request)
        if session_store is None:
            return JSONResponse(status_code=404, content={"error": "session_not_found"})
        session_id_hdr = request.headers.get("Mcp-Session-Id")
        if not session_id_hdr:
            return JSONResponse(status_code=404, content={"error": "session_not_found"})
        found = await session_store.get(session_id_hdr)
        if found is not None and _session_owner_mismatch(found, _caller_identity(request, _api_key, _bearer_token)):
            logger.warning("Session owner mismatch on DELETE: %s", session_id_hdr)
            found = None
        if found is None:
            return JSONResponse(status_code=404, content={"error": "session_not_found"})
        await session_store.delete(session_id_hdr)
        logger.info("Session deleted: %s", session_id_hdr)
        return Response(status_code=204)

    def _accepted_response() -> Response:
        """Build the 202 Accepted response with an empty body.

        MCP Streamable HTTP requires this for POSTed JSON-RPC responses and
        notifications. No body means no JSON content type is set.

        Returns:
            Response with status 202 and no body.
        """
        return Response(status_code=202)

    def _parse_and_validate(
        raw_body: bytes,
    ) -> tuple[dict, str | None, object, dict] | Response:
        """Parse raw bytes into JSON-RPC body and extract fields.

        Returns (body, method, request_id, params) on success.
        Returns a Response directly on validation failure, or the 202 accepted
        response for a client JSON-RPC response (after correlation).
        Caller: if isinstance(result, Response): return result

        Args:
            raw_body: Raw request body bytes to parse.

        Returns:
            Tuple (body, method, request_id, params) on success, or
            Response on parse/validation failure or for a client response.
        """
        if not raw_body or raw_body.strip() == b"":
            logger.info("Empty body received - returning server info")
            return JSONResponse(
                status_code=200,
                content={
                    "jsonrpc": "2.0",
                    "error": {
                        "code": -32700,
                        "message": "Parse error: Empty request body. Send JSON-RPC 2.0 formatted requests.",
                    },
                    "id": None,
                },
            )

        try:
            body = json.loads(raw_body)
        except ValueError as e:
            logger.error("JSON parse error: %s", e, exc_info=True)
            return json_rpc_error(
                request_id=None,
                code=-32700,
                message=f"Parse error: {e}",
            )

        logger.debug("Request body: %s", body)
        method = body.get("method")

        # A client reply (result or error) has "id" but no "method"; the caller
        # correlates it once the session is known.
        if method is None and "id" in body and ("result" in body or "error" in body):
            return (body, None, body["id"], {})

        if body.get("jsonrpc") != "2.0":
            logger.warning("Invalid JSON-RPC version: %s", body.get("jsonrpc"))
            return json_rpc_error(
                request_id=body.get("id"),
                code=-32600,
                message="Invalid JSON-RPC version",
            )

        if not isinstance(method, str):
            logger.warning("Invalid JSON-RPC request: method must be a string")
            return json_rpc_error(
                request_id=body.get("id"),
                code=-32600,
                message="Invalid Request: method must be a string",
            )

        request_id = body.get("id")
        params = body.get("params") or {}
        return (body, method, request_id, params)

    def _correlate_client_reply(body: dict, reply_session_id: str | None) -> Response:
        """Correlate a client JSON-RPC reply to the waiting server-initiated request.

        The reply only resolves a pending request issued to the same session.

        Args:
            body: Parsed JSON-RPC reply carrying "id" and "result" or "error".
            reply_session_id: Mcp-Session-Id the reply arrived on, or None.

        Returns:
            The 202 accepted response.
        """
        response_id = str(body["id"])
        if "result" in body:
            response_result: dict = body["result"] if isinstance(body["result"], dict) else {}
            if _sampling_manager is not None:
                _sampling_manager.handle_response(response_id, response_result, session_id=reply_session_id or "")
            if _elicitation_manager is not None:
                _elicitation_manager.handle_response(response_id, body["result"], session_id=reply_session_id or "")
        else:
            client_error: dict = body["error"] if isinstance(body["error"], dict) else {}
            if _sampling_manager is not None:
                _sampling_manager.handle_error(response_id, client_error, session_id=reply_session_id or "")
            if _elicitation_manager is not None:
                _elicitation_manager.handle_error(response_id, client_error, session_id=reply_session_id or "")
        return _accepted_response()

    async def _validate_session_header(
        request: Request,
        method: str | None,
        lookup: Callable[[str], Awaitable[object | None]],
        context: str,
        missing_description: str,
        caller: str | None = None,
    ) -> tuple[str, str | None] | JSONResponse:
        """Validate Mcp-Session-Id header and resolve session.

        Args:
            request: FastAPI Request object.
            method: JSON-RPC method name, or None.
            lookup: Async callable to look up session data by session ID.
            context: Context label for log messages (e.g. "session_store").
            missing_description: Human-readable description when header is missing.
            caller: Caller identity; a session bound to a different owner is
                treated as not found.

        Returns:
            Tuple of (validated session ID, session's stored protocol_version
            or None if the looked-up session data has no such attribute) on
            success, or JSONResponse on failure.
        """
        sid = request.headers.get("Mcp-Session-Id")
        if not sid:
            logger.warning("Missing Mcp-Session-Id header for %s (method: %s)", context, method)
            return JSONResponse(
                status_code=400,
                content={
                    "error": "missing_session_id",
                    "error_description": missing_description,
                },
            )
        logger.info("Validating session for %s: %s", context, sid)
        data = await lookup(sid)
        if data is not None and _session_owner_mismatch(data, caller):
            logger.warning("Session owner mismatch for %s: %s", context, sid)
            data = None
        if data is None:
            logger.warning("Session not found or expired for %s: %s", context, sid)
            return JSONResponse(
                status_code=404,
                content={
                    "error": "session_expired",
                    "error_description": f"Session {sid} not found or expired",
                    "action": "reconnect",
                },
            )
        logger.info("Session validated for %s: %s", context, sid)
        return sid, getattr(data, "protocol_version", None)

    async def _resolve_session(
        method: str | None,
        request: Request,
        is_oauth_connection: bool,
        body: dict,
        protocol_version: str,
        caller: str | None = None,
    ) -> tuple[str | None, str | None, str] | JSONResponse:
        """Resolve session state across 3 mutually exclusive paths.

        Returns (active_session_id, session_id_to_return, effective_protocol_version)
        on success. Returns JSONResponse on auth/session failure.

        For Path 1 (`session_store`) on any method after `initialize`, the
        effective protocol version is read from the session's stored
        `protocol_version` (set once at `initialize` time via
        `SessionStore.create()`) rather than re-derived from the per-request
        `MCP-Protocol-Version` header. This prevents a session that
        negotiated a newer version at `initialize` from silently downgrading
        on a later request where the header is absent or older.

        Path 2 (callback-based `session_getter`/`session_creator`) does NOT
        get this protection today: `McpSessionData` (the type returned by
        `session_getter`) has no `protocol_version` field, and `SessionCreator`
        has no way to receive the negotiated version to store it, so Path 2
        always falls back to the header-derived `protocol_version` on every
        request, identical to pre-fix behavior. Closing this gap would
        require either a breaking `SessionCreator` signature change (passing
        the negotiated version to consumer code) or router-owned session
        state with its own lifecycle/eviction concerns that the router does
        not otherwise manage for Path 2; both are out of scope here. The
        header-derived `protocol_version` is also used as-is for
        `initialize` (nothing is stored yet) and for stateless connections
        (Path 3), where there is no session to consult.

        Args:
            method: JSON-RPC method name, or None.
            request: FastAPI Request object.
            is_oauth_connection: True when the connection uses Bearer token auth.
            body: Parsed JSON-RPC request body.
            protocol_version: Negotiated (already clamped) MCP protocol
                version string, derived from the request header. Used when
                creating a new session so the stored value matches what was
                actually negotiated, and as the fallback effective version
                when no session (or no stored version) is available.
            caller: Caller identity from ``_caller_identity``. Recorded as the
                session owner on initialize (session_store path) and checked
                on later requests. On the callback-based path the owner lives
                in ``McpSessionData.owner``, which the callbacks must persist.

        Returns:
            Tuple (active_session_id, session_id_to_return,
            effective_protocol_version) on success, or JSONResponse on
            auth/session failure.
        """
        session_id_to_return: str | None = None
        active_session_id: str | None = None

        # Log connection mode on initialize (new connection)
        sessions_enabled = session_getter is not None and session_creator is not None
        if method == "initialize":
            auth_method = "oauth" if is_oauth_connection else "api_key"
            if is_oauth_connection and sessions_enabled:
                connection_mode = "stateful"
            else:
                connection_mode = "stateless" if session_store is None else "stateful-store"
            logger.info(
                "New MCP connection: auth=%s mode=%s sessions_enabled=%s",
                auth_method,
                connection_mode,
                sessions_enabled,
            )

        # Path 1: session_store path — create session on initialize, validate on other methods
        if session_store is not None:
            if method == "initialize":
                _init_params = body.get("params", {})
                client_info = _init_params.get("clientInfo", {})
                capabilities_req = _init_params.get("capabilities", {})
                store_new = await session_store.create(
                    protocol_version=protocol_version,
                    client_info=client_info,
                    capabilities=capabilities_req,
                )
                if caller is None:
                    logger.warning(
                        "session_store: initialize without a caller identity; session %s is unbound",
                        store_new.session_id,
                    )
                else:
                    store_new.owner = caller
                    try:
                        await session_store.update(store_new)
                        persisted = await session_store.get(store_new.session_id)
                    except Exception:
                        await _delete_session_quietly(session_store, store_new.session_id)
                        raise
                    if persisted is None or persisted.owner != caller:
                        await _delete_session_quietly(session_store, store_new.session_id)
                        raise MCPError(
                            code=-32603,
                            message="Session store did not persist the session owner",
                        )
                session_id_to_return = store_new.session_id
                active_session_id = store_new.session_id
                logger.info("session_store: new session created via initialize: %s", session_id_to_return)
                return (active_session_id, session_id_to_return, protocol_version)
            result = await _validate_session_header(
                request,
                method,
                session_store.get,
                "session_store",
                "Mcp-Session-Id header required. Call initialize first.",
                caller,
            )
            if isinstance(result, JSONResponse):
                return result
            active_session_id, session_protocol_version = result
            return (active_session_id, session_id_to_return, session_protocol_version or protocol_version)

        # Path 2: callback-based OAuth path
        if session_getter is not None and session_creator is not None and is_oauth_connection:
            if method == "initialize":
                oauth_client_id = getattr(request.state, "oauth_client_id", None)
                connection_id = getattr(request.state, "connection_id", None)
                identifier = oauth_client_id or connection_id

                if identifier is None:
                    logger.warning(
                        "Cannot create session: neither oauth_client_id nor connection_id found in request.state"
                    )
                    logger.warning(
                        "Auth validator must set request.state.oauth_client_id (OAuth) "
                        "or request.state.connection_id (API key)"
                    )
                    post_init_401_headers: dict[str, str] = {}
                    if oauth_resource_metadata is not None:
                        post_init_base_url = _get_base_url(request)
                        post_init_rm_url = f"{post_init_base_url}/.well-known/oauth-protected-resource"
                        post_init_401_headers["WWW-Authenticate"] = f'Bearer resource_metadata="{post_init_rm_url}"'
                    return JSONResponse(
                        status_code=401,
                        headers=post_init_401_headers,
                        content={
                            "error": "unauthorized",
                            "error_description": "Authentication succeeded but no associated identity found",
                        },
                    )

                auth_type = "oauth_client" if oauth_client_id else "connection"
                logger.info(
                    "Creating new session for %s: %s via initialize",
                    auth_type,
                    identifier,
                )
                session_id_to_return = await session_creator(oauth_client_id, connection_id)

                session_data: McpSessionData | None = await session_getter(session_id_to_return)
                if session_data is None:
                    logger.error(
                        "Failed to retrieve newly created session: %s",
                        session_id_to_return,
                    )
                    return JSONResponse(
                        status_code=500,
                        content={
                            "error": "internal_error",
                            "error_description": "Failed to create session",
                        },
                    )
                _warn_if_owner_unset(session_data, caller)
                logger.info("New session created via initialize: %s", session_id_to_return)
                # McpSessionData has no protocol_version field (unlike SessionStore's
                # Session), so callback-based sessions cannot persist the negotiated
                # version; always use the header-derived value here. See the
                # _resolve_session docstring for why this is a known limitation.
                return (active_session_id, session_id_to_return, protocol_version)

            result = await _validate_session_header(
                request,
                method,
                session_getter,
                "OAuth connection",
                "Mcp-Session-Id header required for OAuth connections. Call initialize first.",
                caller,
            )
            if isinstance(result, JSONResponse):
                return result
            # active_session_id intentionally not set — callback-based sessions do not track it here
            # McpSessionData has no protocol_version field; always use the header-derived
            # value here (see the _resolve_session docstring for why).
            return (active_session_id, session_id_to_return, protocol_version)

        # Path 3: stateless — no session to consult, use the header-derived version
        return (None, None, protocol_version)

    def _build_tool_context(
        sender: MessageSender | None,
        active_session_id: str | None,
        tool_name: str,
        progress_cb: object | None,
    ) -> ToolContext:
        """Bind a ToolContext to one tools/call request.

        Operations the connection cannot support (stateless mode) stay unbound
        and degrade as documented on ToolContext.

        Args:
            sender: Message sender for this request, or None when stateless.
            active_session_id: Current session ID, or None in stateless mode.
            tool_name: Tool name, used as the default log logger name.
            progress_cb: Progress closure for this request, or None.

        Returns:
            ToolContext bound to the request.
        """
        if sender is None or session_store is None or active_session_id is None:
            return ToolContext()
        store_ref = session_store
        sid = active_session_id
        send_ref = sender
        sampling_ref = _sampling_manager
        elicitation_ref = _elicitation_manager
        logging_ref = _logging_handler

        async def _require_capability(capability: str, label: str) -> None:
            session = await store_ref.get(sid)
            client_caps = session.capabilities if session is not None else None
            if not isinstance(client_caps, dict) or capability not in client_caps:
                raise MCPError(code=-32601, message=f"Client does not support {label}")

        async def _log(level: str, data: object, logger_name: str | None) -> None:
            if logging_ref is not None:
                await logging_ref.log_message(sid, level, logger_name or tool_name, data, send=send_ref)

        async def _sample(
            messages: list[dict],
            *,
            max_tokens: int,
            system_prompt: str | None = None,
            temperature: float | None = None,
            stop_sequences: list[str] | None = None,
            model_preferences: dict | None = None,
            key: str | None = None,  # Stateless retry key; the session flow has no use for it.
        ) -> dict:
            await _require_capability("sampling", "sampling")
            if sampling_ref is None:
                raise MCPError(code=-32601, message="Sampling requires stateful mode")
            return await sampling_ref.create_message(
                sid,
                messages,
                model_preferences=model_preferences,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                stop_sequences=stop_sequences,
                send=send_ref,
            )

        async def _elicit(message: str, requested_schema: dict, key: str | None = None) -> dict:
            await _require_capability("elicitation", "elicitation")
            if elicitation_ref is None:
                raise MCPError(code=-32601, message="Elicitation requires stateful mode")
            return cast(dict, await elicitation_ref.create(sid, message, requested_schema, send=send_ref))

        return ToolContext(
            progress=cast("Callable[[int, int, str | None], Awaitable[None]] | None", progress_cb),
            log=_log,
            sample=_sample,
            elicit=_elicit,
        )

    def _build_stateless_tool_context(
        params: dict,
        stream: _RequestStream | None,
        tool_name: str,
        input_round: _InputRound,
        task_run: _TaskRun | None = None,
    ) -> tuple[ToolContext, object | None]:
        """Bind a ToolContext to one stateless tools/call or prompts/get request.

        Progress and log are bound only when the call has an SSE stream (the
        client accepts text/event-stream) and the request carries what they
        need: a progressToken for progress, a logLevel for log. Both emit onto
        this POST's own stream. Sampling, elicitation, and roots listing never
        send a server-to-client request: they raise -32021 when the client did
        not declare the capability. Otherwise they return the answer found in
        ``input_round`` (after validating it) or record the request there and
        raise the internal input-required signal.

        Args:
            params: Validated tools/call params, including _meta.
            stream: This POST's SSE stream, or None for JSON-only clients.
            tool_name: Tool or prompt name, used as the default log logger name.
            input_round: Answers available to this run; receives the recorded requests.
            task_run: Escalation state when the call may become a task, else None.
                ``ToolContext.start_task`` is bound only then. After escalation,
                input requests park the task in input_required instead of
                returning an input-required result, and progress and log do nothing.

        Returns:
            The bound ToolContext and the progress callable also injected into
            ProgressCallback parameters (None when progress is unbound).
        """
        meta = cast(dict[str, object], params["_meta"])
        client_caps = cast(dict[str, object], meta[_META_CLIENT_CAPABILITIES])

        async def _emit(message: dict) -> None:
            if task_run is not None and task_run.task_id is not None:
                return
            if stream is not None and not await stream.send(message, timeout=_STREAM_SEND_TIMEOUT):
                logger.warning("Stream closed or full; dropped %s for tools/call %s", message["method"], tool_name)

        progress_cb: Callable[[int, int, str | None], Awaitable[None]] | None = None
        raw_token = meta.get("progressToken")
        if stream is not None and _is_wire_id(raw_token):
            token = cast("str | int", raw_token)

            async def _progress(current: int, total: int, message: str | None = None) -> None:
                await _emit(_build_progress_notification(token, current, total, message))

            progress_cb = _progress

        log_cb: Callable[[str, object, str | None], Awaitable[None]] | None = None
        if stream is not None and _META_LOG_LEVEL in meta:
            min_level = _normalise_log_level(meta[_META_LOG_LEVEL])

            async def _log(level: str, data: object, logger_name: str | None) -> None:
                if _log_level_enabled(level, min_level):
                    await _emit(_build_log_notification(level, logger_name or tool_name, data))

            log_cb = _log

        async def _answer_or_signal(
            capability: str,
            method: str,
            key: str | None,
            request_params: dict[str, object],
            *,
            mode: Literal["form", "url"] | None = None,
        ) -> dict[str, object]:
            if capability not in client_caps:
                required: dict[str, object] = {capability: {mode: {}} if mode == "url" else {}}
                raise MCPError(
                    code=_MISSING_REQUIRED_CLIENT_CAPABILITY,
                    message=f"Client did not declare the {capability} capability",
                    data={"requiredCapabilities": required},
                )
            declared = client_caps[capability]
            if mode is not None and isinstance(declared, dict):
                has_form, has_url = "form" in declared, "url" in declared
                allowed = has_url if mode == "url" else (has_form or not has_url)
                if not allowed:
                    raise MCPError(
                        code=_MISSING_REQUIRED_CLIENT_CAPABILITY,
                        message=f"Client did not declare the {capability}.{mode} capability",
                        data={"requiredCapabilities": {capability: {mode: {}}}},
                    )
            elif mode == "url":
                raise MCPError(
                    code=_MISSING_REQUIRED_CLIENT_CAPABILITY,
                    message=f"Client did not declare the {capability}.url capability",
                    data={"requiredCapabilities": {capability: {"url": {}}}},
                )
            resolved = key if key is not None else input_round.default_key(method)
            if task_run is not None and task_run.task_id is not None:
                answer = await task_run.supervisor.await_input(
                    task_run.task_id, resolved, {"method": method, "params": request_params}
                )
                return cast(dict[str, object], answer)
            request_hash = _request_hash(method, request_params)
            if input_round.asked.setdefault(resolved, request_hash) != request_hash:
                raise MCPError(
                    code=-32602,
                    message=f"Input request key {resolved!r} was used for two different requests",
                )
            if resolved in input_round.answers and input_round.expected.get(resolved, request_hash) == request_hash:
                answer = input_round.answers[resolved]
                validated = _validate_input({"method": method, "params": request_params}, answer)
                input_round.consumed[resolved] = {"hash": request_hash, "answer": answer}
                return cast(dict[str, object], validated)
            input_round.pending[resolved] = {"method": method, "params": request_params}
            raise _InputRequired

        async def _sample(
            messages: list[dict],
            *,
            max_tokens: int,
            system_prompt: str | None = None,
            temperature: float | None = None,
            stop_sequences: list[str] | None = None,
            model_preferences: dict | None = None,
            key: str | None = None,
        ) -> dict:
            request_params = _sampling_params(
                messages,
                model_preferences=model_preferences,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                stop_sequences=stop_sequences,
            )
            return await _answer_or_signal("sampling", "sampling/createMessage", key, request_params)

        async def _elicit(message: str, requested_schema: dict, *, key: str | None = None) -> dict:
            request_params: dict[str, object] = {"message": message, "requestedSchema": requested_schema}
            return await _answer_or_signal(
                "elicitation",
                "elicitation/create",
                key,
                request_params,
                mode="form",
            )

        async def _elicit_url(message: str, url: str, *, key: str | None = None) -> dict:
            request_params: dict[str, object] = {"mode": "url", "url": url, "message": message}
            return await _answer_or_signal(
                "elicitation",
                "elicitation/create",
                key,
                request_params,
                mode="url",
            )

        async def _list_roots(*, key: str | None = None) -> dict:
            return await _answer_or_signal("roots", "roots/list", key, {})

        start_task: Callable[[], Awaitable[None]] | None = None
        if task_run is not None:
            run = task_run

            async def _start_task() -> None:
                async with run.start_lock:
                    if run.task_id is not None:
                        return
                    if shutdown_event is not None and shutdown_event.is_set():
                        raise MCPError(code=-32603, message="Server is shutting down")
                    created = await run.supervisor.start(run.owner, cast(asyncio.Task[dict[str, object]], run.runner))
                    run.created = created
                    run.task_id = created.task_id
                    run.escalated.set()

            start_task = _start_task

        context = ToolContext(
            progress=progress_cb,
            log=log_cb,
            sample=_sample,
            elicit=_elicit,
            elicit_url=_elicit_url,
            list_roots=_list_roots,
            start_task=start_task,
        )
        return context, progress_cb

    def _stateless_features() -> dict[str, tuple[str, ...]]:
        """Return the features this server offers statelessly, with their methods.

        The single source for both the routable method set and the
        server/discover capabilities, so the two cannot drift.

        Returns:
            Mapping of capability name to the methods it makes routable.
        """
        offered = {
            "tools": True,
            "logging": True,
            "resources": resource_registry is not None and resource_registry.has_resources(),
            "prompts": prompt_registry is not None and prompt_registry.has_prompts(),
            "completions": completion_handler is not None,
        }
        return {cap: methods for cap, methods in _STATELESS_FEATURE_METHODS.items() if offered[cap]}

    def _offered_capabilities() -> dict[str, object]:
        """Return the capability objects for every offered feature.

        The single source for the initialize and server/discover capabilities.
        With a session store, tools, prompts, and resources advertise the
        list-changed notifications (and resource subscriptions) that
        subscriptions/listen and the stateful streams deliver.

        Returns:
            Mapping of capability name to its capability object.
        """
        with_store: dict[str, dict[str, object]] = {
            "tools": {"listChanged": True},
            "prompts": {"listChanged": True},
            "resources": {"subscribe": True, "listChanged": True},
        }
        offered: dict[str, object] = {
            cap: dict(with_store.get(cap, {})) if session_store is not None else {} for cap in _stateless_features()
        }
        if extensions_snapshot:
            offered["extensions"] = copy.deepcopy(extensions_snapshot)
        return offered

    def _stateless_capabilities() -> dict[str, object]:
        """Return the capabilities advertised by server/discover."""
        return _offered_capabilities()

    def _stateless_routable_methods() -> frozenset[str]:
        """Return every method a stateless request may be routed to."""
        methods = {"server/discover"} | {method for methods in _stateless_features().values() for method in methods}
        if session_store is not None:
            methods.add("subscriptions/listen")
        if _task_supervisor is not None:
            methods.update(_TASK_METHODS)
        return frozenset(methods)

    def _stamp_stateless_result(method: str, result: dict) -> dict:
        """Add resultType, and ttlMs/cacheScope for cacheable methods, to a stateless result.

        Every stateless result is built through here. Values the handler
        already set are kept.

        Args:
            method: JSON-RPC method the result answers.
            result: Result dict returned by the handler.

        Returns:
            A copy of the result with the stateless fields filled in.
        """
        stamped = dict(result)
        stamped.setdefault("resultType", "complete")
        if method in _STATELESS_CACHEABLE_METHODS:
            stamped.setdefault("ttlMs", 0)
            stamped.setdefault("cacheScope", "private")
        return stamped

    async def _run_task_handler(
        task_run: _TaskRun, handler_call: Callable[[], Awaitable[dict[str, object]]]
    ) -> dict[str, object]:
        """Run the handler and, once it escalated into a task, write the task's terminal state.

        The terminal write happens inside the runner, before it finishes, so a finished runner
        always means a terminal record (or an earlier terminal write won). Before escalation
        the handler's outcome passes straight through; afterwards no exception is left on the
        runner, because the task record is where the outcome goes.
        """
        supervisor = task_run.supervisor

        async def finish_guarded(
            status: TaskStatus, *, result: dict[str, object] | None = None, error: dict[str, object] | None = None
        ) -> bool:
            """Write the terminal state; a store error is logged, never left on the runner.

            The write runs on the runner itself and is not shielded: a second cancellation
            during it abandons the write, and the shutdown or expiry watcher, which runs its own
            terminal write, then records the cancellation.
            """
            try:
                await supervisor.finish(cast(str, task_run.task_id), status, result=result, error=error)
            except Exception as e:
                logger.error(
                    "Task %s terminal write (%s) failed: %s",
                    task_log_tag(cast(str, task_run.task_id)),
                    status,
                    type(e).__name__,
                    exc_info=e,
                )
                return False
            return True

        internal_error: dict[str, object] = {"code": -32603, "message": "Internal error"}
        try:
            result = await handler_call()
        except asyncio.CancelledError:
            if task_run.task_id is not None:
                await finish_guarded("cancelled")
            raise
        except MCPError as e:
            if task_run.task_id is None:
                raise
            error: dict[str, object] = {"code": e.code, "message": e.message}
            if e.data is not None:
                error["data"] = e.data
            await finish_guarded("failed", error=error)
            return {}
        except Exception as e:
            if task_run.task_id is None:
                raise
            logger.error("Task %s handler failed: %s", task_log_tag(task_run.task_id), type(e).__name__, exc_info=e)
            await finish_guarded("failed", error=internal_error)
            return {}
        if task_run.task_id is None:
            return result
        if not await finish_guarded("completed", result=_stamp_stateless_result("tools/call", result)):
            await finish_guarded("failed", error=internal_error)
        return {}

    async def _run_escalatable(
        task_run: _TaskRun, handler_call: Callable[[], Awaitable[dict[str, object]]]
    ) -> dict[str, object]:
        """Run a handler in its own task until it finishes or escalates into a task.

        Cancelling the caller before escalation cancels the handler. After
        escalation the handler is detached: it is held in ``_running_calls``
        and by the supervisor, and its runner writes the task's terminal state.

        Args:
            task_run: Escalation state shared with the bound ToolContext.
            handler_call: Starts the handler coroutine to run.

        Returns:
            The handler's result, or the CreateTaskResult after escalation.

        Raises:
            Exception: Whatever the handler raised, when it finished before escalating.
        """
        runner = asyncio.ensure_future(_run_task_handler(task_run, handler_call))
        task_run.runner = runner
        _running_calls.add(runner)
        runner.add_done_callback(_running_calls.discard)
        escalated = asyncio.ensure_future(task_run.escalated.wait())
        try:
            await asyncio.wait({runner, escalated}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            # An already-escalated handler is detached and must survive the caller.
            if task_run.task_id is None:
                runner.cancel()
            raise
        finally:
            escalated.cancel()
        if task_run.task_id is None:
            return runner.result()
        record = cast(TaskRecord, task_run.created)
        try:
            record = await task_run.supervisor.get(task_run.task_id, task_run.owner)
        except Exception as e:
            logger.warning(
                "Task %s not readable after creation (%s); answering with the created record",
                task_log_tag(task_run.task_id),
                type(e).__name__,
            )
        # The handler may already have parked on input; the pinned wire shape is "working".
        return {**_create_task_result(record), "status": "working"}

    async def _run_with_input_requests(
        method: str,
        params: dict,
        caller: str | None,
        stream: _RequestStream | None,
        handler: Callable[[ToolContext, object | None], Awaitable[dict[str, object]]],
        task_run: _TaskRun | None = None,
    ) -> dict[str, object]:
        """Run a stateless tools/call or prompts/get handler, turning missing client input into a result.

        Validates the inputResponses and requestState params, verifies the state
        token's signature, binding and age, binds a ToolContext carrying the
        answers, and runs the handler. When the handler asks for input that has no
        answer yet it is stopped, and an ``input_required`` result is returned with
        the requests it made and a freshly signed requestState holding only the
        answers it consumed. An answer applies only to the request (method and
        params) it was given for; a changed question is asked again. An
        ``input_required`` result is also returned when the handler returns
        normally but swallowed the internal signal. The retry re-runs the handler from the start.

        Args:
            method: ``tools/call`` or ``prompts/get``.
            params: Validated request params, including ``_meta``.
            caller: Identity from ``_caller_identity``, or None for anonymous.
            stream: This POST's SSE stream, or None.
            handler: Runs the tool or prompt with the bound context and the
                progress callable, returning the result dict.
            task_run: Escalation state for a tools/call that may become a task, else None.
                With it the handler runs in its own asyncio task; if it calls
                ``ToolContext.start_task`` the CreateTaskResult is returned and the
                handler keeps running detached, with no requestState from then on.

        Returns:
            The handler's result, the CreateTaskResult, or the ``input_required`` result.

        Raises:
            MCPError: -32602 for bad inputResponses, requestState, a consumed
                answer that fails validation, or one key asked with two different
                requests; -32603 when the new requestState would be oversized; -32021 when a needed client
                capability was not declared; whatever the handler raises.
        """
        nonlocal _secret_warning_pending
        input_responses = params.get("inputResponses", {})
        if not isinstance(input_responses, dict):
            raise MCPError(code=-32602, message="Invalid params: inputResponses must be an object")
        state = params.get("requestState")
        if "requestState" in params and not isinstance(state, str):
            raise MCPError(code=-32602, message="Invalid params: requestState must be a string")
        name = str(params.get("name", ""))
        arguments = params.get("arguments")

        answers: dict[str, object] = {}
        expected: dict[str, str] = {}
        issued_pending: dict[str, str] = {}
        if isinstance(state, str):
            carried, issued_pending = _answers_from_request_state(
                state, state_secret, method, name, arguments, caller, state_ttl
            )
            for carried_key, entry in carried.items():
                answers[carried_key] = entry["answer"]
                expected[carried_key] = cast(str, entry["hash"])
        answers.update(input_responses)
        expected.update({k: h for k, h in issued_pending.items() if k in input_responses})

        input_round = _InputRound(answers=answers, expected=expected)
        context, progress = _build_stateless_tool_context(params, stream, name, input_round, task_run)
        try:
            if task_run is None:
                result = await handler(context, progress)
            else:
                result = await _run_escalatable(task_run, lambda: handler(context, progress))
        except _InputRequired:
            pass
        else:
            # A handler that swallowed the signal (e.g. gather(return_exceptions=True))
            # still leaves its requests pending; they must reach the client.
            # A task already created must be reported to the client, or it is orphaned.
            if not input_round.pending or (task_run is not None and task_run.task_id is not None):
                return result
        if _secret_warning_pending:
            _secret_warning_pending = False
            logger.warning(
                "Issuing requestState signed with a random per-process secret; "
                "set request_state_secret so retries succeed across workers and restarts"
            )
        new_state = encode_request_state(
            {
                "version": _REQUEST_STATE_VERSION,
                "method": method,
                "name": name,
                "argumentsHash": _arguments_hash(arguments),
                "principalHash": _principal_hash(caller, state_secret),
                "issuedAt": int(time.time()),
                "answers": input_round.consumed,
                "pending": {k: input_round.asked[k] for k in input_round.pending},
            },
            state_secret,
        )
        if len(new_state) > _MAX_REQUEST_STATE_CHARS:
            raise MCPError(code=-32603, message="requestState would exceed the maximum size")
        return {"resultType": "input_required", "inputRequests": input_round.pending, "requestState": new_state}

    def _client_declares_tasks(params: dict) -> bool:
        """Whether the request's _meta clientCapabilities declare the tasks extension."""
        client_extensions = params["_meta"][_META_CLIENT_CAPABILITIES].get("extensions")
        return isinstance(client_extensions, dict) and TASKS_EXTENSION in client_extensions

    def _require_tasks_declared(params: dict) -> None:
        """Raise -32021 unless the client declared the tasks extension."""
        if not _client_declares_tasks(params):
            raise MCPError(
                code=_MISSING_REQUIRED_CLIENT_CAPABILITY,
                message=f"Client did not declare the {TASKS_EXTENSION} extension",
                data={"requiredCapabilities": {"extensions": {TASKS_EXTENSION: {}}}},
            )

    async def _handle_task_method(supervisor: _TaskSupervisor, method: str, params: dict, caller: str | None) -> dict:
        """Serve tasks/get, tasks/update, or tasks/cancel for a stateless request.

        Checks run in order: the client declared the tasks extension, params are
        well formed, then the supervisor call.

        Args:
            supervisor: Task supervisor of this router.
            method: One of the tasks/* method names.
            params: Parsed params dict, including ``_meta``.
            caller: Identity from ``_caller_identity``; tasks are bound to it.

        Returns:
            The task detail for tasks/get, otherwise an empty result for the caller to stamp.

        Raises:
            MCPError: -32021 when the client did not declare the extension; -32602 for
                bad params or an unknown, expired, or foreign task.
        """
        _require_tasks_declared(params)
        task_id = params.get("taskId")
        if not isinstance(task_id, str) or not task_id:
            raise MCPError(code=-32602, message="Invalid params: taskId must be a non-empty string")
        if method == "tasks/get":
            return _task_detail(await supervisor.get(task_id, caller))
        if method == "tasks/cancel":
            await supervisor.cancel(task_id, caller)
            return {}
        input_responses = params.get("inputResponses")
        if not isinstance(input_responses, dict):
            raise MCPError(code=-32602, message="Invalid params: inputResponses must be an object")
        await supervisor.answer(task_id, caller, input_responses)
        return {}

    async def _dispatch_method(
        method: str | None,
        params: dict,
        request_id: object,
        request: Request,
        background_tasks: BackgroundTasks,
        is_oauth_connection: bool,
        active_session_id: str | None,
        protocol_version: str,
        stream: _RequestStream | None = None,
        excluded_tools: Collection[str] | None = None,
        caller: str | None = None,
    ) -> dict | Response:
        """Route method to handler, return result dict or early-exit JSONResponse.

        Notifications return the shared 202 accepted response directly.
        Unknown method returns JSONResponse via json_rpc_error(-32601).
        All other methods return dict.

        Args:
            method: JSON-RPC method name, or None.
            params: Parsed params dict from JSON-RPC body.
            request_id: JSON-RPC request ID.
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks for async operations.
            is_oauth_connection: True when connection uses Bearer token auth.
            active_session_id: Current session ID, or None in stateless mode.
            protocol_version: Negotiated MCP protocol version string.
            stream: Per-request SSE stream for tools/call, or None. While open,
                messages emitted during the call go onto it; afterwards, and
                when None, they go to the session queue.
            excluded_tools: Tool names already resolved from ``tool_filter`` for
                this request. When None, ``tools/call`` calls ``tool_filter``.
            caller: Identity from ``_caller_identity``; binds stateless requestState.

        Returns:
            Result dict on success, or JSONResponse for notifications/errors.
        """
        if method == "notifications/initialized" and request_id is None:
            logger.info("Handling notifications/initialized")
            handle_initialized()
            return _accepted_response()

        if method == "notifications/cancelled":
            request_id_to_cancel = None
            if params:
                request_id_to_cancel = params.get("requestId")
                if request_id_to_cancel is None:
                    request_id_to_cancel = params.get("id")
            logger.debug(
                "Received notifications/cancelled for requestId: %.80r",
                request_id_to_cancel,
            )
            if (
                _progress_tracker is not None
                and active_session_id is not None
                and _is_wire_id(request_id_to_cancel)
                and not _progress_tracker.cancel_in_flight(_cancel_key(active_session_id, request_id_to_cancel))
            ):
                logger.debug("Ignoring cancellation for a request that is not in flight")
            return _accepted_response()

        if method == "initialize":
            logger.info(
                "Handling initialize request with protocol version: %s",
                protocol_version,
            )
            result = handle_initialize(params, protocol_version, server_info)
            capabilities = dict(cast(dict[str, object], result["capabilities"]))
            offered_capabilities = _offered_capabilities()
            for cap in ("tools", "resources", "prompts", "extensions"):
                if cap in offered_capabilities:
                    capabilities[cap] = offered_capabilities[cap]
            legacy_extensions = {
                key: value
                for key, value in cast(dict[str, object], capabilities.get("extensions", {})).items()
                if key != TASKS_EXTENSION
            }
            if legacy_extensions:
                capabilities["extensions"] = legacy_extensions
            else:
                capabilities.pop("extensions", None)
            if session_store is not None:
                capabilities["logging"] = {}
            return {**result, "capabilities": capabilities}

        if method == "server/discover" and protocol_version in _STATELESS_PROTOCOL_VERSIONS:
            logger.info("Handling server/discover request")
            return handle_server_discover(_stateless_capabilities(), server_info)

        if method == "tools/list":
            logger.info("Handling tools/list request")
            excluded = tool_filter(is_oauth_connection) if tool_filter else None
            list_cursor = params.get("cursor") if params else None
            return handle_tools_list(
                registry,
                excluded_tools=excluded,
                cursor=str(list_cursor) if list_cursor is not None else None,
                protocol_version=protocol_version,
                tasks_enabled=_task_supervisor is not None and protocol_version in _STATELESS_PROTOCOL_VERSIONS,
            )

        if (
            method in _TASK_METHODS
            and _task_supervisor is not None
            and protocol_version in _STATELESS_PROTOCOL_VERSIONS
        ):
            return await _handle_task_method(_task_supervisor, method, params, caller)

        if method == "tools/call":
            logger.info("Handling tools/call request: %s", params.get("name"))
            tool_name = params.get("name") if params else None
            if excluded_tools is not None:
                excluded: Collection[str] | None = excluded_tools
            else:
                excluded = tool_filter(is_oauth_connection) if tool_filter else None

            # create OTel span for tools/call when tracer is available.
            # span creation failure must not break request handling.
            # The inbound _meta trace context is entered first so the span is parented by it.
            _trace_ctx_cm = trace_context_from_meta(
                params.get("_meta") if params else None,
                enable_telemetry and extract_trace_context,
                extract_baggage,
            )
            _trace_ctx_cm.__enter__()
            _tracer_any = _tracer
            _span_cm: Any = None
            _span: Any = None
            if _tracer_any is not None:
                try:
                    _span_cm = _tracer_any.start_as_current_span(f"mcp tools/call {tool_name}")
                    _span = _span_cm.__enter__()
                    _span.set_attribute("rpc.system.name", "jsonrpc")
                    _span.set_attribute("rpc.method", "tools/call")
                    _span.set_attribute("rpc.jsonrpc.version", "2.0")
                    _span.set_attribute("mcp.tool.name", tool_name or "")
                except Exception as _span_exc:
                    logger.warning("OTel span creation failed for tools/call: %s", _span_exc)
                    _span_cm = None
                    _span = None

            # create per-request progress callback in stateful mode
            # pass None in stateless mode (registry injects no-op)
            cancel_key: str | None = None
            try:
                called_tool = registry.get_tool(tool_name) if isinstance(tool_name, str) else None
                if called_tool is not None and tool_name not in (excluded or ()):
                    _warn_task_support_mismatch(called_tool.name, called_tool.task_support)
                if protocol_version in _STATELESS_PROTOCOL_VERSIONS:
                    # No session: the store, sampling manager and cancellation
                    # tracker are never touched. A stream is present only for
                    # clients that accept SSE.
                    async def _call_tool(context: ToolContext, progress: object | None) -> dict[str, object]:
                        return await handle_tools_call(
                            registry,
                            params,
                            request,
                            background_tasks,
                            session_store=None,
                            session_id=None,
                            progress_callback=progress,
                            sampling_manager=None,
                            negotiated_version=protocol_version,
                            tool_context=context,
                            excluded_tools=excluded,
                        )

                    task_run: _TaskRun | None = None
                    if _task_supervisor is not None and called_tool is not None and tool_name not in (excluded or ()):
                        if called_tool.task_support == "required":
                            _require_tasks_declared(params)
                        if called_tool.task_support != "forbidden" and _client_declares_tasks(params):
                            _warn_if_tasks_anonymous(caller)
                            task_run = _TaskRun(supervisor=_task_supervisor, owner=caller)

                    return await _run_with_input_requests("tools/call", params, caller, stream, _call_tool, task_run)

                sender: MessageSender | None = None
                if session_store is not None and active_session_id is not None:
                    store_ref = session_store
                    sid = active_session_id

                    async def _send(message: dict) -> None:
                        if stream is not None:
                            if await stream.send(message, timeout=_STREAM_SEND_TIMEOUT):
                                return
                            await stream.wait_flushed()
                        await store_ref.enqueue_message(sid, message)

                    sender = _send

                progress_cb: object | None = None
                if _progress_tracker is not None and active_session_id is not None and sender is not None:
                    _meta = params.get("_meta")
                    raw_token = _meta.get("progressToken") if isinstance(_meta, dict) else None
                    progress_token = raw_token if _is_wire_id(raw_token) else None
                    # Cancellation is keyed on (session id, typed request id); the wire token
                    # is client-supplied only and keeps its JSON type.
                    cancel_key = _cancel_key(active_session_id, request_id)
                    own_cancel_key = cancel_key
                    _progress_tracker.track_request(cancel_key)
                    tracker_ref = _progress_tracker
                    captured_session_id = active_session_id
                    send_ref = sender

                    async def _progress_callback(
                        current: int,
                        total: int,
                        message: str | None = None,
                    ) -> None:
                        if tracker_ref.is_cancelled(own_cancel_key):
                            raise asyncio.CancelledError(f"Request {request_id} cancelled")
                        if progress_token is not None:
                            await tracker_ref.report_progress(
                                captured_session_id,
                                cast("str | int", progress_token),
                                current,
                                total,
                                message,
                                send=send_ref,
                            )

                    progress_cb = _progress_callback

                tool_context = _build_tool_context(
                    sender,
                    active_session_id,
                    str(tool_name),
                    progress_cb,
                )

                return await handle_tools_call(
                    registry,
                    params,
                    request,
                    background_tasks,
                    session_store=session_store,
                    session_id=active_session_id,
                    progress_callback=progress_cb,
                    sampling_manager=_sampling_manager,
                    negotiated_version=protocol_version,
                    tool_context=tool_context,
                    excluded_tools=excluded,
                )
            except Exception as _tools_call_exc:
                if _span is not None:
                    with contextlib.suppress(Exception):
                        _span.set_attribute("error.type", type(_tools_call_exc).__name__)
                raise
            finally:
                if _progress_tracker is not None and cancel_key is not None:
                    _progress_tracker.clear_cancellation(cancel_key)
                if _span_cm is not None:
                    with contextlib.suppress(Exception):
                        _exc_info = sys.exc_info()
                        _span_cm.__exit__(_exc_info[0], _exc_info[1], _exc_info[2])
                with contextlib.suppress(Exception):
                    _trace_ctx_cm.__exit__(None, None, None)

        if method == "resources/subscribe":
            logger.info("Handling resources/subscribe request")
            if session_store is None:
                raise MCPError(-32601, "resources/subscribe requires stateful mode")
            sub_uri = params.get("uri") if params else None
            if not sub_uri:
                raise MCPError(-32602, "Missing uri parameter")
            sub_session = await session_store.get(active_session_id or "")
            if sub_session is None:
                raise MCPError(-32602, "Session not found")
            if len(sub_session.subscriptions) >= _SUBSCRIPTIONS_MAX:
                raise MCPError(-32602, "Subscription limit exceeded (max 100)")
            sub_session.subscriptions.add(str(sub_uri))
            await session_store.update(sub_session)
            return {}

        if method == "resources/unsubscribe":
            logger.info("Handling resources/unsubscribe request")
            if session_store is None:
                raise MCPError(-32601, "resources/unsubscribe requires stateful mode")
            unsub_uri = params.get("uri") if params else None
            if not unsub_uri:
                raise MCPError(-32602, "Missing uri parameter")
            unsub_session = await session_store.get(active_session_id or "")
            if unsub_session is None:
                raise MCPError(-32602, "Session not found")
            unsub_session.subscriptions.discard(str(unsub_uri))
            await session_store.update(unsub_session)
            return {}

        if method == "ping":
            logger.info("Handling ping request")
            return {}

        if method == "resources/list":
            logger.info("Handling resources/list request")
            if resource_registry is None or not resource_registry.has_resources():
                raise MCPError(-32601, "Method not found: resources/list")
            resources = resource_registry.list_resources()
            resources_cursor = params.get("cursor") if params else None
            resources_page_raw, resources_next_cursor = _paginate_or_raise(
                resources,
                str(resources_cursor) if resources_cursor is not None else None,
            )
            resources_result: dict[str, object] = {
                "resources": [_shape_resource(r, protocol_version) for r in resources_page_raw],
            }
            if resources_next_cursor is not None:
                resources_result["nextCursor"] = resources_next_cursor
            return resources_result

        if method == "resources/templates/list":
            logger.info("Handling resources/templates/list request")
            if resource_registry is None or not resource_registry.has_resources():
                raise MCPError(-32601, "Method not found: resources/templates/list")
            templates_cursor = params.get("cursor") if params else None
            templates_page_raw, templates_next_cursor = _paginate_or_raise(
                resource_registry.list_templates(),
                str(templates_cursor) if templates_cursor is not None else None,
            )
            templates_result: dict[str, object] = {
                "resourceTemplates": [_shape_resource_template(t, protocol_version) for t in templates_page_raw]
            }
            if templates_next_cursor is not None:
                templates_result["nextCursor"] = templates_next_cursor
            return templates_result

        if method == "resources/read":
            logger.info("Handling resources/read request")
            if resource_registry is None or not resource_registry.has_resources():
                raise MCPError(-32601, "Method not found: resources/read")
            uri = params.get("uri", "") if params else ""
            contents = await resource_registry.read_resource(str(uri), request=request)
            return {
                "contents": [
                    {
                        "uri": contents.uri,
                        "mimeType": contents.mime_type,
                        "text": contents.text,
                        "blob": contents.blob,
                    }
                ]
            }

        if method == "prompts/list":
            logger.info("Handling prompts/list request")
            if prompt_registry is None or not prompt_registry.has_prompts():
                raise MCPError(-32601, "Method not found: prompts/list")
            prompts_cursor = params.get("cursor") if params else None
            prompts_page_raw, prompts_next_cursor = _paginate_or_raise(
                prompt_registry.get_raw_prompts(),
                str(prompts_cursor) if prompts_cursor is not None else None,
            )
            prompts_result: dict[str, object] = {
                "prompts": [prompt_registry.shape_prompt(p, protocol_version) for p in prompts_page_raw]
            }
            if prompts_next_cursor is not None:
                prompts_result["nextCursor"] = prompts_next_cursor
            return prompts_result

        if method == "prompts/get":
            logger.info("Handling prompts/get request")
            if prompt_registry is None or not prompt_registry.has_prompts():
                raise MCPError(-32601, "Method not found: prompts/get")
            prompt_name = params.get("name", "") if params else ""
            prompt_arguments = params.get("arguments", {}) if params else {}
            prompt_args = dict(prompt_arguments) if isinstance(prompt_arguments, dict) else {}
            if protocol_version in _STATELESS_PROTOCOL_VERSIONS:
                prompts = prompt_registry

                async def _get_prompt(context: ToolContext, _progress: object | None) -> dict[str, object]:
                    return {"messages": await prompts.get_prompt(str(prompt_name), prompt_args, context=context)}

                return await _run_with_input_requests("prompts/get", params, caller, None, _get_prompt)
            messages = await prompt_registry.get_prompt(str(prompt_name), prompt_args)
            return {"messages": messages}

        if method == "logging/setLevel":
            logger.info("Handling logging/setLevel request")
            if _logging_handler is None:
                raise MCPError(
                    code=-32601,
                    message="logging/setLevel requires stateful mode",
                )
            level = params.get("level") if params else None
            if not level or not isinstance(level, str):
                raise MCPError(
                    code=-32602,
                    message="Missing required parameter: level",
                )
            _logging_handler.set_level(active_session_id or "", level)
            return {}

        if method == "completion/complete":
            logger.info("Handling completion/complete request")
            if completion_handler is None:
                raise MCPError(
                    code=-32601,
                    message="completion/complete not supported",
                )
            ref = params.get("ref", {}) if params else {}
            argument = params.get("argument", {}) if params else {}
            completion_result = await completion_handler(ref, argument)
            completion_dict: dict[str, object] = {}
            if isinstance(completion_result, dict):
                for k, v in completion_result.items():
                    completion_dict[str(k)] = v
            raw_values = completion_dict.get("values")
            if isinstance(raw_values, list):
                completion_dict["values"] = raw_values[:100]
            return {"completion": completion_dict}

        raise MCPError(-32601, f"Method not found: {method}")

    def _wants_sse(request: Request) -> bool:
        """Return True when the response should be SSE-framed.

        True when Accept includes text/event-stream AND a session_store is configured.
        """
        return "text/event-stream" in request.headers.get("Accept", "") and session_store is not None

    def _sse_headers(session_id_to_return: str | None) -> dict[str, str]:
        """Build SSE response headers, including Mcp-Session-Id when present."""
        headers: dict[str, str] = {"Cache-Control": "no-cache"}
        if session_id_to_return:
            headers["Mcp-Session-Id"] = session_id_to_return
            logger.info(
                "Including Mcp-Session-Id header in SSE response: %s",
                session_id_to_return,
            )
        return headers

    def _response_text(response: Response) -> str:
        """Decode a Response body to text for use in an SSE data frame."""
        raw_body = response.body
        return bytes(raw_body).decode() if isinstance(raw_body, memoryview) else raw_body.decode()

    def _stream_tools_call(
        request: Request,
        background_tasks: BackgroundTasks,
        method_params: dict,
        request_id: object,
        is_oauth_connection: bool,
        active_session_id: str | None,
        session_id_to_return: str | None,
        protocol_version: str,
    ) -> StreamingResponse:
        """Run tools/call as a task and stream its messages and final response.

        Messages the tool emits arrive as SSE frames on this POST's own stream,
        followed by exactly one response frame (none when the call is
        cancelled), after which the stream closes. If the client disconnects
        the tool keeps running: later messages go to the session queue and a
        final response that cannot be delivered is logged.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks, run after the stream ends.
            method_params: Parsed params of the tools/call request.
            request_id: JSON-RPC request ID.
            is_oauth_connection: True when connection uses Bearer token auth.
            active_session_id: Current session ID.
            session_id_to_return: Session ID for the response header, or None.
            protocol_version: Negotiated MCP protocol version string.

        Returns:
            StreamingResponse with text/event-stream media type.
        """
        stream = _RequestStream()

        async def _run() -> None:
            final: dict | None = None
            try:
                dispatched = await _dispatch_method(
                    "tools/call",
                    method_params,
                    request_id,
                    request,
                    background_tasks,
                    is_oauth_connection,
                    active_session_id,
                    protocol_version,
                    stream,
                )
                if isinstance(dispatched, Response):
                    final = json.loads(_response_text(dispatched))
                else:
                    final = {"jsonrpc": "2.0", "id": request_id, "result": dispatched}
            except MCPError as e:
                logger.warning("MCP protocol error: %s (code: %s)", e.message, e.code)
                final = json.loads(
                    _response_text(json_rpc_error(request_id=request_id, code=e.code, message=e.message, data=e.data))
                )
            except asyncio.CancelledError:
                logger.info("tools/call %.80r cancelled; closing stream without a response", request_id)
                current = asyncio.current_task()
                if current is not None and current.cancelling() > 0:
                    await stream.send(None)
                    raise
            except Exception as e:
                logger.error("Internal error: %s", e, exc_info=True)
                final = json.loads(
                    _response_text(json_rpc_error(request_id=request_id, code=-32603, message="Internal error"))
                )
            if final is not None and not await stream.send(final):
                _warn_response_dropped()
            await stream.send(None)

        def _warn_response_dropped() -> None:
            logger.warning("Client disconnected; response for request %.80r dropped before delivery", request_id)

        task = asyncio.ensure_future(_run())
        _running_calls.add(task)
        task.add_done_callback(_running_calls.discard)

        async def _flush_leftovers() -> None:
            # Messages with a "method" only exist when a session sender is set,
            # so a session id and store are present whenever one is queued.
            for leftover in stream.drain():
                if "method" not in leftover:
                    _warn_response_dropped()
                    continue
                try:
                    if active_session_id is None or session_store is None:
                        raise RuntimeError("no session to receive undelivered message")
                    await session_store.enqueue_message(active_session_id, leftover)
                except Exception:
                    logger.error(
                        "Failed to move undelivered message to the session queue for request %s",
                        request_id,
                        exc_info=True,
                    )

        class _ClosingStreamingResponse(StreamingResponse):
            """Closes the request stream however the response ends.

            Runs on both ASGI disconnect paths (cancellation and send errors)
            without relying on the body iterator being garbage-collected.
            """

            async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
                try:
                    await super().__call__(scope, receive, send)
                finally:
                    stream.close()
                    flush = stream.flush = asyncio.ensure_future(_flush_leftovers())
                    _running_calls.add(flush)
                    flush.add_done_callback(_running_calls.discard)

        return _ClosingStreamingResponse(
            stream.frames(),
            media_type="text/event-stream",
            headers=_sse_headers(session_id_to_return),
        )

    def _format_response(
        result: dict,
        request_id: object,
        request: Request,
        session_id_to_return: str | None,
    ) -> JSONResponse | StreamingResponse:
        """Wrap result dict in JSON-RPC envelope, select transport format.

        SSE when Accept contains text/event-stream AND session_store is not None.
        Adds Mcp-Session-Id header when session_id_to_return is not None.
        Paginated list methods stream the same single authoritative frame as
        every other method: the already-paginated page plus nextCursor (when
        present), never one frame per item.

        Args:
            result: Result dict to wrap in JSON-RPC response envelope.
            request_id: JSON-RPC request ID for the response envelope.
            request: FastAPI Request object for reading Accept header.
            session_id_to_return: Session ID to include in response header, or None.

        Returns:
            StreamingResponse for SSE clients, JSONResponse otherwise.
        """
        response = json_rpc_response(request_id, result)

        if _wants_sse(request):
            sse_headers = _sse_headers(session_id_to_return)
            result_body = _response_text(response)

            async def _single_event() -> AsyncGenerator[str]:
                yield f"data: {result_body}\n\n"

            return StreamingResponse(
                _single_event(),
                media_type="text/event-stream",
                headers=sse_headers,
            )

        if session_id_to_return:
            response.headers["Mcp-Session-Id"] = session_id_to_return
            logger.info(
                "Including Mcp-Session-Id header in response: %s",
                session_id_to_return,
            )

        return response

    async def _stateless_call_outcome(
        request: Request,
        background_tasks: BackgroundTasks,
        params: dict,
        request_id: object,
        is_oauth_connection: bool,
        protocol_version: str,
        stream: _RequestStream | None,
        excluded_tools: Collection[str] | None,
        caller: str | None,
    ) -> Response:
        """Run a stateless tools/call and return its final JSON-RPC response.

        Missing client capability (-32021) maps to HTTP 400; every other
        JSON-RPC error stays HTTP 200. Cancellation propagates.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks for async operations.
            params: Validated tools/call params.
            request_id: JSON-RPC request ID.
            is_oauth_connection: True when the connection uses Bearer auth.
            protocol_version: Requested stateless protocol version.
            stream: This POST's SSE stream, or None for JSON-only clients.
            excluded_tools: Tool names ``tool_filter`` hid for this request.
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            The stamped result or error as a JSON response.
        """
        try:
            dispatched = await _dispatch_method(
                "tools/call",
                params,
                request_id,
                request,
                background_tasks,
                is_oauth_connection,
                None,
                protocol_version,
                stream,
                excluded_tools,
                caller,
            )
        except MCPError as e:
            logger.warning("MCP protocol error: %s (code: %s)", e.message, e.code)
            status = 400 if e.code == _MISSING_REQUIRED_CLIENT_CAPABILITY else 200
            return json_rpc_error(request_id, e.code, e.message, e.data, status_code=status)
        except Exception as e:
            logger.error("Internal error: %s", e, exc_info=True)
            return json_rpc_error(request_id, -32603, "Internal error")
        if isinstance(dispatched, Response):
            return dispatched
        return json_rpc_response(request_id, _stamp_stateless_result("tools/call", dispatched))

    async def _serve_stateless_tools_call(
        request: Request,
        background_tasks: BackgroundTasks,
        params: dict,
        request_id: object,
        is_oauth_connection: bool,
        protocol_version: str,
        excluded_tools: Collection[str] | None,
        caller: str | None,
    ) -> Response:
        """Serve a stateless tools/call as JSON or SSE.

        JSON-only clients run the call inline. Clients that accept SSE run it
        as a task: the first notification commits the response to SSE (HTTP
        200); a call that finishes before any notification gets a plain JSON
        response with its mapped status. If the client disconnects after the
        response commits to SSE and before the final frame, the task is
        cancelled and nothing is flushed. A disconnect before the first
        notification is not observed; the call runs to completion and its
        result is discarded.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks for async operations.
            params: Validated tools/call params.
            request_id: JSON-RPC request ID.
            is_oauth_connection: True when the connection uses Bearer auth.
            protocol_version: Requested stateless protocol version.
            excluded_tools: Tool names ``tool_filter`` hid for this request.
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            A JSONResponse, or a StreamingResponse once a notification exists.
        """
        if "text/event-stream" not in request.headers.get("Accept", ""):
            return await _stateless_call_outcome(
                request,
                background_tasks,
                params,
                request_id,
                is_oauth_connection,
                protocol_version,
                None,
                excluded_tools,
                caller,
            )

        stream = _CommitStream()

        async def _call() -> Response:
            outcome = await _stateless_call_outcome(
                request,
                background_tasks,
                params,
                request_id,
                is_oauth_connection,
                protocol_version,
                stream,
                excluded_tools,
                caller,
            )
            if stream.committed:
                if not await stream.send(json.loads(_response_text(outcome))):
                    logger.warning(
                        "Client disconnected; response for request %.80r dropped before delivery", request_id
                    )
                await stream.send(None)
            return outcome

        task = asyncio.ensure_future(_call())
        _running_calls.add(task)
        task.add_done_callback(_running_calls.discard)

        committed = asyncio.ensure_future(stream.first_message.wait())
        try:
            await asyncio.wait({task, committed}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            task.cancel()
            raise
        finally:
            committed.cancel()
        if not stream.committed:
            return task.result()

        class _CancellingStreamingResponse(StreamingResponse):
            """Cancels the call when the response ends before the call does."""

            async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
                try:
                    await super().__call__(scope, receive, send)
                finally:
                    stream.close()
                    if not task.done():
                        task.cancel()

        return _CancellingStreamingResponse(stream.frames(), media_type="text/event-stream", headers=_sse_headers(None))

    async def _serve_subscriptions_listen(
        request: Request,
        params: dict,
        request_id: object,
        caller: str | None,
    ) -> Response:
        """Serve a stateless subscriptions/listen request as a long-lived SSE stream.

        Persists an internal listen session, acknowledges the honored
        subscriptions, then relays matching notifications from that session's
        queue until the server shuts down, the client disconnects, or the
        session expires.

        When the tasks extension is enabled, ``notifications.taskIds`` opts in
        to ``notifications/tasks`` for the listed tasks: the ack echoes the
        agreed ids (owned, unexpired; others are silently omitted), a current
        state notification follows per agreed task, then one per status change.
        Task notifications travel an in-process per-stream feed, not the session
        store, so they are per-process; delivery is best-effort. A full feed sheds
        its oldest non-terminal notification to make room, so a terminal status is
        never lost; only when every queued notification is terminal is a new
        non-terminal one dropped.

        Args:
            request: FastAPI Request object.
            params: Parsed params from the body.
            request_id: JSON-RPC request ID, echoed as the subscription ID.
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            A JSON-RPC error response for invalid requests, otherwise the SSE stream.
        """
        if session_store is None:
            raise MCPError(-32601, "Method not found: subscriptions/listen")
        store = session_store

        if not _is_wire_id(request_id):
            return json_rpc_error(None, -32600, "Invalid request: id must be a string or integer", status_code=400)
        notifications = params.get("notifications")
        if not isinstance(notifications, dict):
            return json_rpc_error(request_id, -32602, "Invalid params: notifications must be an object")
        honored: dict[str, object] = {}
        for key in _LISTEN_LIST_CHANGED_KEYS:
            if key in notifications:
                if not isinstance(notifications[key], bool):
                    return json_rpc_error(request_id, -32602, f"Invalid params: {key} must be a boolean")
                if notifications[key]:
                    honored[key] = True
        uris = notifications.get("resourceSubscriptions")
        if "resourceSubscriptions" in notifications:
            if not isinstance(uris, list) or not all(isinstance(uri, str) for uri in uris):
                return json_rpc_error(
                    request_id, -32602, "Invalid params: resourceSubscriptions must be an array of strings"
                )
            if len(uris) > _SUBSCRIPTIONS_MAX:
                return json_rpc_error(request_id, -32602, f"Subscription limit exceeded (max {_SUBSCRIPTIONS_MAX})")
        requested_task_ids: list[str] = []
        if _task_supervisor is not None and "taskIds" in notifications:
            try:
                _require_tasks_declared(params)
            except MCPError as e:
                return json_rpc_error(request_id, e.code, e.message, e.data, status_code=400)
            raw_task_ids = notifications["taskIds"]
            if not isinstance(raw_task_ids, list) or not all(isinstance(task_id, str) for task_id in raw_task_ids):
                return json_rpc_error(request_id, -32602, "Invalid params: taskIds must be an array of strings")
            if len(raw_task_ids) > _SUBSCRIPTIONS_MAX:
                return json_rpc_error(request_id, -32602, f"Subscription limit exceeded (max {_SUBSCRIPTIONS_MAX})")
            requested_task_ids = list(dict.fromkeys(raw_task_ids))
        if "text/event-stream" not in request.headers.get("Accept", ""):
            return json_rpc_error(
                request_id, -32600, "subscriptions/listen requires Accept: text/event-stream", status_code=400
            )

        features = _stateless_features()
        # Only offered features are honored; the ack reports exactly what will be delivered.
        for key, list_method in _LISTEN_LIST_CHANGED_KEYS.items():
            feature = list_method.split("/")[1]
            if feature not in features:
                honored.pop(key, None)
        if "resources" in features and uris:
            honored["resourceSubscriptions"] = list(uris)
        wanted_methods = {_LISTEN_LIST_CHANGED_KEYS[key] for key in honored if key in _LISTEN_LIST_CHANGED_KEYS}
        watched_uris = frozenset(cast(list[str], honored.get("resourceSubscriptions", ())))

        meta = params["_meta"]
        client_info = meta.get(f"{_META_PREFIX}clientInfo")

        async def _discard_listen_session(session_id: str) -> None:
            # The listen session id is deliberately kept out of error logs.
            try:
                await store.delete(session_id)
            except Exception:
                logger.exception("Failed to delete listen session")

        if (
            max_listen_streams_per_caller is not None
            and open_listen_streams.get(caller, 0) >= max_listen_streams_per_caller
        ):
            return json_rpc_error(request_id, -32000, "Too many open subscriptions/listen streams", status_code=429)
        # Reserve the slot before the first await so concurrent opens cannot overshoot the cap.
        open_listen_streams[caller] = open_listen_streams.get(caller, 0) + 1

        def _release_slot() -> None:
            remaining = open_listen_streams[caller] - 1
            if remaining > 0:
                open_listen_streams[caller] = remaining
            else:
                open_listen_streams.pop(caller, None)

        def _unregister_task_feed(task_id: str) -> None:
            feeds = task_feeds.get(task_id)
            if feeds is None:
                return
            # Identity, not equality: idle feeds on the same task compare equal.
            feeds[:] = [feed for feed in feeds if feed is not task_feed]
            if not feeds:
                del task_feeds[task_id]

        def _unregister_feed() -> None:
            for task_id in requested_task_ids:
                _unregister_task_feed(task_id)

        created_id: str | None = None
        task_feed: list[dict] = []
        agreed_task_ids: list[str] = []
        # Register before the first await so no change made while ownership is being read is missed.
        for task_id in requested_task_ids:
            task_feeds.setdefault(task_id, []).append(task_feed)
        try:
            listen_session = await store.create(
                protocol_version=request.headers["MCP-Protocol-Version"].strip(),
                client_info=client_info if isinstance(client_info, dict) else {},
                capabilities=meta[_META_CLIENT_CAPABILITIES],
            )
            created_id = listen_session.session_id
            listen_session.owner = caller
            listen_session.subscriptions = set(watched_uris)
            await store.update(listen_session)
            owned_records: dict[str, TaskRecord] = {}
            for task_id in requested_task_ids:
                try:
                    owned_records[task_id] = await _task_supervisor_ref().get(task_id, caller)
                except MCPError:
                    continue
            # No await from here to the first yield: agreement, purging and snapshots are atomic.
            agreed_task_ids.extend(owned_records)
            for task_id in requested_task_ids:
                if task_id not in owned_records:
                    _unregister_task_feed(task_id)
            task_feed[:] = [m for m in task_feed if m["params"]["taskId"] in owned_records]
            # A change queued during the reads is at least as new as the snapshot, so it replaces it.
            changed = {m["params"]["taskId"] for m in task_feed}
            for task_id, record in owned_records.items():
                if task_id in changed:
                    continue
                snapshot = _task_notification(record)
                if snapshot is not None:
                    _push_to_feed(task_feed, snapshot, task_id)
        except MCPError as e:
            _unregister_feed()
            _release_slot()
            if created_id is not None:
                await _discard_listen_session(created_id)
            logger.warning("MCP protocol error: %s (code: %s)", e.message, e.code)
            return json_rpc_error(request_id, e.code, e.message, e.data)
        except BaseException:
            _unregister_feed()
            _release_slot()
            if created_id is not None:
                await _discard_listen_session(created_id)
            raise
        listen_id = listen_session.session_id
        logger.debug("Opened listen stream")

        def _frame(message: dict) -> str:
            return f"data: {json.dumps(message, allow_nan=False)}\n\n"

        def _with_subscription_id(message: dict) -> dict:
            raw_params = message.get("params")
            raw_meta = raw_params.get("_meta") if isinstance(raw_params, dict) else None
            stamped_params = {
                **(raw_params if isinstance(raw_params, dict) else {}),
                "_meta": {**(raw_meta if isinstance(raw_meta, dict) else {}), _META_SUBSCRIPTION_ID: request_id},
            }
            return {**message, "params": stamped_params}

        def _deliverable(message: dict) -> bool:
            method = message.get("method")
            if method == "notifications/resources/updated":
                message_params = message.get("params")
                return isinstance(message_params, dict) and message_params.get("uri") in watched_uris
            if method == _TASKS_NOTIFICATION_METHOD:
                message_params = message.get("params")
                return isinstance(message_params, dict) and message_params.get("taskId") in agreed_task_set
            return method in wanted_methods

        agreed_task_set = frozenset(agreed_task_ids)
        if agreed_task_ids:
            honored["taskIds"] = list(agreed_task_ids)

        async def _frames() -> AsyncGenerator[str]:
            yield _frame(
                _with_subscription_id(
                    {"jsonrpc": "2.0", "method": _LISTEN_ACK_METHOD, "params": {"notifications": honored}}
                )
            )
            last_keepalive = time.monotonic()
            # Refresh at least twice per store TTL so a short TTL cannot expire a live stream.
            store_ttl = getattr(store, "ttl_seconds", None)
            refresh_seconds = _LISTEN_KEEPALIVE_SECONDS
            if isinstance(store_ttl, int | float) and store_ttl > 0:
                refresh_seconds = min(refresh_seconds, store_ttl / 2)
            try:
                while shutdown_event is None or not shutdown_event.is_set():
                    pending_tasks = task_feed[:]
                    del task_feed[:]
                    for message in pending_tasks:
                        if _deliverable(message):
                            yield _frame(_with_subscription_id(message))
                    for message in await store.dequeue_messages(listen_id):
                        if _deliverable(message):
                            yield _frame(_with_subscription_id(message))
                    if time.monotonic() - last_keepalive >= refresh_seconds:
                        last_keepalive = time.monotonic()
                        if await store.get(listen_id) is None:
                            break
                        yield ": keepalive\n\n"
                    await asyncio.sleep(_LISTEN_POLL_SECONDS)
            except MCPError as e:
                logger.warning("Listen stream ended by store error: %s (code: %s)", e.message, e.code)
                yield _frame({"jsonrpc": "2.0", "id": request_id, "error": {"code": e.code, "message": e.message}})
                return
            yield _frame(
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "result": {"resultType": "complete", "_meta": {_META_SUBSCRIPTION_ID: request_id}},
                }
            )

        async def _cleanup() -> None:
            await _discard_listen_session(listen_id)

        class _ListenStreamingResponse(StreamingResponse):
            """Deletes the listen session however the response ends."""

            async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
                try:
                    await super().__call__(scope, receive, send)
                finally:
                    # If the response is never invoked, the slot and session leak; the store TTL bounds the session.
                    _unregister_feed()
                    _release_slot()
                    cleanup = asyncio.ensure_future(_cleanup())
                    _running_calls.add(cleanup)
                    cleanup.add_done_callback(_running_calls.discard)

        return _ListenStreamingResponse(_frames(), media_type="text/event-stream", headers=_sse_headers(None))

    async def _handle_stateless(
        request: Request,
        background_tasks: BackgroundTasks,
        body: dict,
        method: str | None,
        request_id: object,
        params: dict,
        is_oauth_connection: bool,
        caller: str | None,
    ) -> Response:
        """Serve one stateless (2026-07-28 and later) request.

        Never returns Mcp-Session-Id. Only subscriptions/listen touches the
        session store, creating an internal session for the life of its
        stream. Validation failures are HTTP 400; a method outside the
        routable set is HTTP 404 with -32601.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks for async operations.
            body: Parsed JSON-RPC body.
            method: JSON-RPC method, or None for a client reply.
            request_id: JSON-RPC request ID, echoed in every error.
            params: Parsed params from the body.
            is_oauth_connection: True when the connection uses Bearer auth.
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            The 202 accepted response for replies and notifications, a JSON-RPC
            error response, or the stamped result in the negotiated transport.
        """
        if method is None or "id" not in body:
            return _accepted_response()

        # Resolved once per request; frozenset keeps "no exclusions" distinct from "not resolved".
        excluded: Collection[str] | None = None
        if tool_filter and method == "tools/call":
            excluded = frozenset(tool_filter(is_oauth_connection) or ())
        rejection = _stateless_rejection(
            request.headers, method, params, registry, excluded, tasks_enabled=_task_supervisor is not None
        )
        if rejection is not None:
            code, message, data = rejection
            logger.warning("Rejected stateless request: %s (code: %s)", message, code)
            return json_rpc_error(request_id, code, message, data, status_code=400)

        logger.info("Processing stateless method: %s (id: %.80r)", method, request_id)
        routable = method in _stateless_routable_methods()
        if _request_counter is not None:
            with contextlib.suppress(Exception):  # Meter failure must not break request handling
                # Unroutable names are client-chosen; a fixed label keeps metric cardinality bounded.
                _request_counter.add(1, {"rpc.method": method if routable else "unknown"})

        if not routable:
            return json_rpc_error(request_id, -32601, f"Method not found: {method}", status_code=404)

        stateless_version = request.headers["MCP-Protocol-Version"].strip()
        if method == "subscriptions/listen":
            return await _serve_subscriptions_listen(request, params, request_id, caller)
        if method == "tools/call":
            return await _serve_stateless_tools_call(
                request, background_tasks, params, request_id, is_oauth_connection, stateless_version, excluded, caller
            )

        try:
            dispatch_result = await _dispatch_method(
                method,
                params,
                request_id,
                request,
                background_tasks,
                is_oauth_connection,
                None,
                stateless_version,
                caller=caller,
            )
        except MCPError as e:
            if e.code != _MISSING_REQUIRED_CLIENT_CAPABILITY:
                raise
            logger.warning("MCP protocol error: %s (code: %s)", e.message, e.code)
            return json_rpc_error(request_id, e.code, e.message, e.data, status_code=400)
        if isinstance(dispatch_result, Response):
            return dispatch_result
        return _format_response(_stamp_stateless_result(method, dispatch_result), request_id, request, None)

    def _validate_protocol_version(
        protocol_version: str | None,
    ) -> str:
        """Normalise and negotiate the MCP-Protocol-Version header value.

        Defaults a missing header to "2025-03-26" for backward compatibility,
        then clamps the requested version to the highest supported version at
        or below it via `_negotiate_protocol_version`.

        Args:
            protocol_version: Raw header value, or None when header is absent.

        Returns:
            The negotiated (possibly clamped) protocol version string.

        Raises:
            MCPError: If the requested version is below all supported versions.
        """
        logger.debug("MCP-Protocol-Version header: %s", protocol_version)
        if not protocol_version:
            logger.info("Missing MCP-Protocol-Version header, assuming 2025-03-26 for backwards compatibility")
            protocol_version = "2025-03-26"
        negotiated = _negotiate_protocol_version(protocol_version)
        if negotiated != protocol_version:
            logger.info(
                "Negotiated protocol version %s clamped from requested %s",
                negotiated,
                protocol_version,
            )
        return negotiated

    @router.post("", dependencies=dependencies, response_model=None)
    async def handle_mcp_request(
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> Response:
        """
        Handle MCP JSON-RPC request.

        Processes MCP JSON-RPC requests with protocol version validation,
        method routing, and comprehensive error handling. Supports the
        following MCP methods:

        - initialize: Return server capabilities and protocol version
        - notifications/initialized: Post-initialization notification
        - tools/list: Return available tools from registry
        - tools/call: Execute tool with arguments
        - ping: Health check

        Requests naming protocol version 2026-07-28 or later are served
        statelessly (see Stateless Requests below) and support server/discover,
        tools/list, tools/call, and the resources, prompts, and completion
        methods the server has configured.

        Args:
            request: FastAPI Request object containing headers and body
            background_tasks: FastAPI BackgroundTasks injected into tool handlers
                that declare a BackgroundTasks parameter.

        Returns:
            A Response: a JSONResponse with the JSON-RPC result or error, a
            StreamingResponse (text/event-stream) when the client sends
            ``Accept: text/event-stream``, or an empty 202 Response for a
            client reply, a notification, or a cancelled call. Success
            responses return HTTP 200 with result field. Protocol errors,
            including an unclampable protocol version, return HTTP 200 with
            error field (JSON-RPC convention).

        Status Codes:
            - 200: Successful JSON-RPC response or JSON-RPC error (including
              unsupported protocol version, -32602), as JSON or an SSE stream
            - 202: Accepted, empty body: a client JSON-RPC response or a
              notification (a message with a method and no id), or a
              JSON-mode call cancelled via notifications/cancelled
            - 400: Invalid request (missing session ID when required)
            - 401: Authentication required or identity not found
            - 404: Session terminated, expired, or unknown (stateful mode)
            - 500: Internal server error (session creation failures)

        Stateless Requests (2026-07-28 and later):
            - Classified after the body is parsed: a date-shaped version at or
              above 2026-07-28 in MCP-Protocol-Version (else
              params._meta["io.modelcontextprotocol/protocolVersion"]), or a
              non-date version when that _meta key is present
            - No session is read or created and Mcp-Session-Id is ignored and
              never returned
            - Every failure below is HTTP 400 and echoes the request id, in
              this order: missing MCP-Protocol-Version (-32020); missing or
              malformed params._meta, protocolVersion, or clientCapabilities
              (-32602); header differs from _meta version (-32020);
              unsupported version (-32022, data supported/requested);
              missing or different Mcp-Method (-32020); missing or different
              Mcp-Name for tools/call, prompts/get, resources/read, and (with
              the tasks extension enabled) tasks/get, tasks/update,
              tasks/cancel (-32020);
              Mcp-Param-* disagreeing with x-mcp-header arguments (-32020);
              invalid _meta logLevel (-32602)
            - A method outside the routable set (initialize, ping,
              logging/setLevel, subscriptions, unconfigured features) is
              HTTP 404 with -32601; notifications are 202
            - Results carry resultType, and cacheable ones ttlMs and cacheScope
            - GET and DELETE with such a version header are HTTP 405 with
              ``Allow: POST``

        Authentication:
            - Requires X-API-Key or Authorization: Bearer token
            - Unauthenticated requests return 401 with WWW-Authenticate header
            - Missing identity (oauth_client_id/connection_id) returns 401
            - This enables OAuth flow discovery per MCP spec

        Session Validation (when session callbacks provided):
            - OAuth connections require session management
            - "initialize" method creates new session and returns Mcp-Session-Id header
            - Other methods require Mcp-Session-Id header with valid session
            - Returns 404 Not Found when the session is terminated, expired, or unknown
            - API key connections remain stateless (no session requirement)

        Protocol Version Validation:
            - MCP-Protocol-Version header is negotiated on every request
            - Missing header defaults to "2025-03-26" for backward compatibility
            - The requested version is clamped to the highest version in the
              supported whitelist ("2025-11-25", "2025-06-18", "2025-03-26")
              that is less than or equal to the requested version
            - A requested version below all supported versions cannot be
              clamped and returns JSON-RPC error -32602 naming the version
            - For `session_store`-backed stateful sessions, methods after
              "initialize" use the protocol version stored on the session at
              initialize time rather than re-negotiating from the header on
              every request, preventing a session from silently downgrading
              if a later request omits or lowers the header. Stateless
              connections, and callback-based (`session_getter`/
              `session_creator`) sessions, always use the header-derived
              version (see `_resolve_session` docstring for why the latter
              is not yet covered).

        Error Handling:
            - MCPError: Returns JSON-RPC error response with error code
            - ToolError: Returns tool result with isError: true
            - Exception: Returns JSON-RPC error -32603 (Internal error)
            - Invalid JSON-RPC: Returns error -32600 (Invalid Request)
            - Method not found: Returns error -32601

        Example Requests:
            >>> # Initialize request
            >>> POST /mcp
            >>> Headers: {"MCP-Protocol-Version": "2025-06-18"}
            >>> Body: {
            ...     "jsonrpc": "2.0",
            ...     "id": 1,
            ...     "method": "initialize",
            ...     "params": {"protocolVersion": "2025-06-18"}
            ... }
            >>>
            >>> # Tools list request
            >>> POST /mcp
            >>> Headers: {"MCP-Protocol-Version": "2025-06-18"}
            >>> Body: {
            ...     "jsonrpc": "2.0",
            ...     "id": 2,
            ...     "method": "tools/list"
            ... }
            >>>
            >>> # Tool call request
            >>> POST /mcp
            >>> Headers: {"MCP-Protocol-Version": "2025-06-18"}
            >>> Body: {
            ...     "jsonrpc": "2.0",
            ...     "id": 3,
            ...     "method": "tools/call",
            ...     "params": {"name": "hello", "arguments": {"name": "World"}}
            ... }
        """
        body = None  # Initialize before try block to avoid UnboundLocalError in except handlers

        try:
            logger.info("Received MCP request")
            logger.debug("Request headers: %s", _sanitize_headers(dict(request.headers)))

            # 1. Auth
            _api_key, _bearer_token, is_valid = await _check_authentication(request, auth_validator)
            if not is_valid:
                logger.warning("Unauthenticated POST request to MCP endpoint")
                return _unauthenticated_response(request)

            # 2. Parse
            raw_body = await request.body()
            parsed = _parse_and_validate(raw_body)
            if isinstance(parsed, Response):
                return parsed
            body, method, request_id, params = parsed

            # 3. Stateless protocol versions are served without a session
            if _is_stateless_request(request.headers.get("MCP-Protocol-Version"), params):
                return await _handle_stateless(
                    request,
                    background_tasks,
                    body,
                    method,
                    request_id,
                    params,
                    _bearer_token is not None,
                    _caller_identity(request, _api_key, _bearer_token),
                )

            # 3b. Protocol version
            protocol_version = _validate_protocol_version(request.headers.get("MCP-Protocol-Version"))

            # Client replies are matched against the session that issued the request.
            if method is None:
                reply_sid = request.headers.get("Mcp-Session-Id")
                lookup = session_store.get if session_store is not None else session_getter
                if lookup is not None and reply_sid:
                    reply_session = await lookup(reply_sid)
                    if reply_session is not None and _session_owner_mismatch(
                        reply_session, _caller_identity(request, _api_key, _bearer_token)
                    ):
                        logger.warning("Ignoring client reply from non-owner for session: %s", reply_sid)
                        return _accepted_response()
                return _correlate_client_reply(body, reply_sid)

            # Notifications (method, no id) never get a JSON-RPC reply. Known ones
            # are handled by dispatch once the session resolves; any other is
            # accepted and ignored without touching session state.
            if "id" not in body and method not in _HANDLED_NOTIFICATIONS:
                logger.debug("Ignoring unhandled notification: %s", method)
                return _accepted_response()

            # 4. OTel counter
            logger.info("Processing method: %s (id: %.80r)", method, request_id)
            if _request_counter is not None:
                with contextlib.suppress(Exception):  # Meter failure must not break request handling
                    _request_counter.add(1, {"rpc.method": method})

            # 5. Session
            is_oauth_connection = _bearer_token is not None
            caller = _caller_identity(request, _api_key, _bearer_token)
            session_result = await _resolve_session(
                method, request, is_oauth_connection, body, protocol_version, caller
            )
            if isinstance(session_result, Response):
                return session_result
            active_session_id, session_id_to_return, effective_protocol_version = session_result

            # 6. Dispatch
            if method == "tools/call" and _wants_sse(request):
                return _stream_tools_call(
                    request,
                    background_tasks,
                    params,
                    request_id,
                    is_oauth_connection,
                    active_session_id,
                    session_id_to_return,
                    effective_protocol_version,
                )
            dispatch_result = await _dispatch_method(
                method,
                params,
                request_id,
                request,
                background_tasks,
                is_oauth_connection,
                active_session_id,
                effective_protocol_version,
            )
            if isinstance(dispatch_result, Response):
                return dispatch_result

            # 7. Format
            logger.info("Returning successful response for method: %s", method)
            return _format_response(dispatch_result, request_id, request, session_id_to_return)

        except ValueError as e:
            # ValueError should not occur here since we already parsed the body
            # This catch is for any other unexpected ValueError
            logger.error("Unexpected ValueError: %s", e, exc_info=True)
            return json_rpc_error(
                request_id=body.get("id") if body and isinstance(body, dict) else None,
                code=-32603,
                message="Internal error",
            )
        except asyncio.CancelledError:
            # A cancelled call gets no JSON-RPC reply; a real server-task cancellation propagates.
            current = asyncio.current_task()
            if current is not None and current.cancelling() > 0:
                raise
            logger.info("Request cancelled; returning no response")
            return _accepted_response()
        except ClientDisconnect:
            # Client disconnected before request completed - normal behavior
            logger.info("Client disconnected during request processing")
            return JSONResponse(status_code=499, content={})
        except MCPError as e:
            # Protocol-level errors return JSON-RPC error response
            logger.warning("MCP protocol error: %s (code: %s)", e.message, e.code)
            return json_rpc_error(
                request_id=body.get("id") if body and isinstance(body, dict) else None,
                code=e.code,
                message=e.message,
                data=e.data,
            )
        except Exception as e:
            # Unexpected errors return Internal error
            logger.error("Internal error: %s", e, exc_info=True)
            return json_rpc_error(
                request_id=body.get("id") if body and isinstance(body, dict) else None,
                code=-32603,
                message="Internal error",
            )

    if _task_supervisor is not None:
        setattr(router, _CANCEL_TASKS_ATTR, _task_supervisor.cancel_all)
    return router


def _task_support_extension_problem(tool_name: str, task_support: str, tasks_enabled: bool) -> str | None:
    """Describe a tool whose task_support needs the tasks extension that is not enabled.

    Args:
        tool_name: Registered tool name.
        task_support: The tool's task_support value.
        tasks_enabled: Whether TASKS_EXTENSION is among the router's extensions.

    Returns:
        An error message when task_support is "optional" or "required" and the
        tasks extension is not enabled, else None.
    """
    if tasks_enabled or task_support not in ("optional", "required"):
        return None
    return (
        f"Tool {tool_name}: task_support={task_support!r} requires the {TASKS_EXTENSION} extension; "
        f"add {TASKS_EXTENSION!r} to extensions, or use task_support='forbidden'"
    )


class MCPRouter(APIRouter):
    """Unified MCP router extending FastAPI APIRouter.

    Provides decorator-based tool, resource, and prompt registration alongside
    MCP JSON-RPC endpoint setup. All MCP endpoints (GET, POST, DELETE) are
    added automatically on construction.

    Use ``app.include_router(mcp, prefix="/mcp")`` to mount endpoints.

    Attributes:
        base_url: Base URL passed at construction (may be None).
        oauth_resource_metadata: RFC 9728 PRM fields passed at construction (may be None).
        _tool_registry: Internal MCPToolRegistry for tool registration
        _resource_registry: Internal ResourceRegistry for resource registration
        _prompt_registry: Internal PromptRegistry for prompt registration

    Example:
        >>> from fastapi import FastAPI
        >>> from fastapi_mcp_router import MCPRouter
        >>>
        >>> app = FastAPI()
        >>> mcp = MCPRouter()
        >>>
        >>> @mcp.tool()
        >>> async def hello(name: str) -> str:
        ...     '''Say hello.'''
        ...     return f"Hello, {name}!"
        >>>
        >>> app.include_router(mcp, prefix="/mcp")
    """

    def __init__(
        self,
        *,
        auth_validator: AuthValidator | None = None,
        session_store: SessionStore | None = None,
        session_getter: SessionGetter | None = None,
        session_creator: SessionCreator | None = None,
        event_subscriber: "EventSubscriber | None" = None,
        tool_filter: ToolFilter | None = None,
        server_info: "ServerInfo | None" = None,
        extensions: dict[str, dict[str, object]] | None = None,
        base_url: str | None = None,
        oauth_resource_metadata: dict[str, object] | None = None,
        rate_limit_dependency: Callable[..., Awaitable[None]] | None = None,
        sampling_enabled: bool = False,
        legacy_sse: bool = False,
        enable_telemetry: bool = True,
        extract_trace_context: bool = True,
        extract_baggage: bool = False,
        request_state_secret: str | bytes | None = None,
        request_state_ttl_seconds: int = _DEFAULT_REQUEST_STATE_TTL_SECONDS,
        completion_handler: Callable[..., Awaitable[object]] | None = None,
        max_listen_streams_per_caller: int | None = _DEFAULT_MAX_LISTEN_STREAMS_PER_CALLER,
        max_tasks_per_caller: int | None = _DEFAULT_MAX_TASKS_PER_CALLER,
        task_store: TaskStore | None = None,
    ) -> None:
        """Initialize MCPRouter with MCP configuration.

        Creates internal MCPToolRegistry, ResourceRegistry, and PromptRegistry
        instances. Adds all MCP endpoints to the router by calling the internal
        create_mcp_router() factory and including its routes.

        Args:
            auth_validator: Optional callback to validate authentication credentials.
            session_store: Optional SessionStore. Passing one selects
                stateful mode.
            session_getter: Optional legacy callback to retrieve session data.
            session_creator: Optional legacy callback to create a new session.
            event_subscriber: Optional SSE event source callable.
            tool_filter: Optional per-connection tool filtering callback. Excluded
                tools are hidden from tools/list and not callable (-32602).
            server_info: Optional server metadata for MCP initialize response.
            extensions: Optional extension settings advertised as capabilities.extensions.
            base_url: Optional base URL to prevent host header injection.
            oauth_resource_metadata: Optional RFC 9728 PRM fields.
            rate_limit_dependency: Optional rate limiting dependency.
            sampling_enabled: If True, enables sampling. Requires session_store.
            legacy_sse: If True, enables legacy SSE transport compatibility mode.
            enable_telemetry: If True, enables telemetry collection (default True).
            extract_trace_context: If True (default), `traceparent` and `tracestate`
                in a tools/call `params._meta` become the parent of the tool span.
                These values are client-controlled; set False when clients are
                untrusted.
            extract_baggage: If True, `baggage` in `params._meta` is extracted too
                (default False, since it propagates to downstream services).
                Only applies when `extract_trace_context` and `enable_telemetry`
                are both true.
            request_state_secret: HMAC key (at least 32 bytes) signing stateless
                requestState tokens. Defaults to a random per-router key; set it
                explicitly for multi-worker or Lambda deployments.
            request_state_ttl_seconds: Seconds a requestState token stays valid
                (default 300). Tokens are not single-use.
            completion_handler: Optional async callable serving completion/complete
                requests; passed through to create_mcp_router.
            max_listen_streams_per_caller: Maximum concurrently open
                subscriptions/listen streams per caller (default 10, None for
                unlimited); per process, not shared across workers.
            max_tasks_per_caller: Maximum non-terminal tasks one caller may hold
                (default 100, None for unlimited); enforced by the task store.
                Over the limit ``ctx.start_task()`` raises MCPError -32000.
            task_store: Where task records live when the tasks extension is
                enabled (default: an in-process store). Requires
                TASKS_EXTENSION in ``extensions``.

        Raises:
            ValueError: If sampling_enabled=True and session_store is None.
            ValueError: If request_state_secret is shorter than 32 bytes.
            ValueError: If request_state_ttl_seconds is not greater than 0.
            ValueError: If max_listen_streams_per_caller is not a positive int or None.
            ValueError: If max_tasks_per_caller is not a positive int or None.
            ValueError: If task_store is given without TASKS_EXTENSION in extensions.
        """
        super().__init__()

        self.base_url = base_url
        self.oauth_resource_metadata = oauth_resource_metadata
        self._tool_registry = MCPToolRegistry()
        self._resource_registry = ResourceRegistry()
        self._prompt_registry = PromptRegistry()
        self._shutdown_event: asyncio.Event = asyncio.Event()
        self._session_store = session_store

        inner = create_mcp_router(
            registry=self._tool_registry,
            rate_limit_dependency=rate_limit_dependency,
            auth_validator=auth_validator,
            base_url=base_url,
            session_getter=session_getter,
            session_creator=session_creator,
            tool_filter=tool_filter,
            server_info=server_info,
            extensions=extensions,
            event_subscriber=event_subscriber,
            oauth_resource_metadata=oauth_resource_metadata,
            session_store=session_store,
            resource_registry=self._resource_registry,
            prompt_registry=self._prompt_registry,
            sampling_enabled=sampling_enabled,
            legacy_sse=legacy_sse,
            enable_telemetry=enable_telemetry,
            extract_trace_context=extract_trace_context,
            extract_baggage=extract_baggage,
            shutdown_event=self._shutdown_event,
            request_state_secret=request_state_secret,
            request_state_ttl_seconds=request_state_ttl_seconds,
            completion_handler=completion_handler,
            max_listen_streams_per_caller=max_listen_streams_per_caller,
            max_tasks_per_caller=max_tasks_per_caller,
            task_store=task_store,
        )
        # FastAPI blocks include_router when both prefix and route path are
        # empty strings. Since create_mcp_router() registers routes at ""
        # and MCPRouter has no inherent prefix, we extend routes directly.
        # The user-supplied prefix (e.g. prefix="/mcp") is applied later by
        # app.include_router(mcp, prefix="/mcp") as expected.
        self.routes.extend(inner.routes)
        self._cancel_tasks: Callable[[], Awaitable[None]] | None = getattr(inner, _CANCEL_TASKS_ATTR, None)
        # The inner router sets the cancel hook only when the tasks extension is enabled.
        self._tasks_enabled = self._cancel_tasks is not None

    async def shutdown(self) -> None:
        """Signal active SSE streams to close gracefully.

        Sets the internal shutdown event, causing all SSE generator loops to
        exit. Legacy SSE streams yield a ``: server-shutdown`` comment before
        returning; ``subscriptions/listen`` streams end with a ``complete``
        result frame. Running tasks of the tasks extension are marked cancelled
        in the task store and their runners cancelled before this returns, so
        each handler receives ``CancelledError`` on its next event-loop turn;
        the resulting ``notifications/tasks`` updates are best-effort because
        the streams are ending.

        Typical usage inside a FastAPI lifespan handler::

            @asynccontextmanager
            async def lifespan(app: FastAPI):
                yield
                await mcp.shutdown()
        """
        self._shutdown_event.set()
        if self._cancel_tasks is not None:
            await self._cancel_tasks()

    async def notify_tools_list_changed(self) -> None:
        """Notify all live sessions that the tool list has changed.

        Enqueues a ``notifications/tools/list_changed`` message onto every
        live session's message queue via the configured SessionStore. Each
        call enqueues exactly one notification per session; callers control
        call frequency. Also reaches 2026-07-28 subscriptions/listen streams
        that enabled ``toolsListChanged``. Silently does nothing if no session_store was
        configured.

        Example:
            >>> await mcp.notify_tools_list_changed()
        """
        await self._broadcast_list_changed("notifications/tools/list_changed")

    async def notify_resources_list_changed(self) -> None:
        """Notify all live sessions that the resource list has changed.

        Enqueues a ``notifications/resources/list_changed`` message onto
        every live session's message queue via the configured SessionStore.
        Also reaches 2026-07-28 subscriptions/listen streams that enabled
        ``resourcesListChanged``. Silently does nothing if no session_store
        was configured.

        Example:
            >>> await mcp.notify_resources_list_changed()
        """
        await self._broadcast_list_changed("notifications/resources/list_changed")

    async def notify_prompts_list_changed(self) -> None:
        """Notify all live sessions that the prompt list has changed.

        Enqueues a ``notifications/prompts/list_changed`` message onto every
        live session's message queue via the configured SessionStore.
        Also reaches 2026-07-28 subscriptions/listen streams that enabled
        ``promptsListChanged``. Silently does nothing if no session_store
        was configured.

        Example:
            >>> await mcp.notify_prompts_list_changed()
        """
        await self._broadcast_list_changed("notifications/prompts/list_changed")

    async def notify_resource_updated(self, uri: str) -> None:
        """Notify subscribed sessions that a resource has been updated.

        Enqueues a ``notifications/resources/updated`` message, including the
        updated ``uri`` in ``params``, onto the message queue of every session
        subscribed to that URI, including 2026-07-28 subscriptions/listen
        streams that listed it in ``resourceSubscriptions``. Sessions that
        never subscribed to ``uri`` receive nothing. Silently does nothing if no session_store was
        configured.

        Args:
            uri: URI of the resource that was updated.

        Raises:
            MCPError: -32603 if the subscriber lookup itself fails (e.g. a
                Redis-backed SessionStore is unreachable). Failures to
                enqueue onto an individual session's queue are logged and
                do not prevent delivery to the remaining subscribers.

        Example:
            >>> await mcp.notify_resource_updated("file:///data/report.txt")
        """
        if self._session_store is None:
            return
        notification: dict[str, object] = {
            "jsonrpc": "2.0",
            "method": "notifications/resources/updated",
            "params": {"uri": uri},
        }
        session_store = self._session_store
        subscriber_ids = await session_store.find_subscribers(uri)
        semaphore = asyncio.Semaphore(_MAX_CONCURRENT_ENQUEUES)
        await asyncio.gather(
            *(
                self._enqueue_with_semaphore(
                    session_store,
                    session_id,
                    notification,
                    semaphore,
                    "Failed to enqueue resource update notification for session %s",
                )
                for session_id in subscriber_ids
            )
        )

    async def _broadcast_list_changed(self, method: str) -> None:
        """Enqueue a list_changed notification for every live session.

        Args:
            method: Fully qualified notification method name, e.g.
                ``notifications/tools/list_changed``.

        Raises:
            MCPError: -32603 if the session lookup itself fails (e.g. a
                Redis-backed SessionStore is unreachable). Failures to
                enqueue onto an individual session's queue are logged and
                do not prevent delivery to the remaining sessions.
        """
        if self._session_store is None:
            return
        notification: dict[str, object] = {"jsonrpc": "2.0", "method": method}
        session_store = self._session_store
        session_ids = await session_store.list_sessions()
        semaphore = asyncio.Semaphore(_MAX_CONCURRENT_ENQUEUES)
        await asyncio.gather(
            *(
                self._enqueue_with_semaphore(
                    session_store,
                    session_id,
                    notification,
                    semaphore,
                    "Failed to enqueue %s notification for session %s",
                    method,
                )
                for session_id in session_ids
            )
        )

    async def _enqueue_with_semaphore(
        self,
        session_store: SessionStore,
        session_id: str,
        notification: dict[str, object],
        semaphore: asyncio.Semaphore,
        error_message: str,
        *error_args: object,
    ) -> None:
        """Enqueue one notification onto a session's queue, bounded by a semaphore.

        Runs as a fan-out task under ``asyncio.gather``. A failure on this
        session's enqueue is logged and swallowed so it does not cancel or
        block delivery to the other sessions running concurrently.

        Args:
            session_store: SessionStore to enqueue onto (caller has already
                confirmed it is not None).
            session_id: UUID4 string identifying the target session.
            notification: JSON-RPC notification dict to enqueue.
            semaphore: Shared semaphore bounding concurrent enqueue calls.
            error_message: printf-style log message; must accept the trailing
                session_id argument in addition to any error_args.
            error_args: Extra positional arguments interpolated before
                session_id in error_message.
        """
        async with semaphore:
            try:
                await session_store.enqueue_message(session_id, notification)
            except Exception:
                logger.exception(error_message, *error_args, session_id)

    def tool(
        self,
        name: str | None = None,
        description: str | None = None,
        input_schema: dict[str, object] | None = None,
        annotations: dict[str, object] | None = None,
        output_schema: dict[str, object] | None = None,
        title: str | None = None,
        icons: list[dict[str, object]] | None = None,
        task_support: Literal["forbidden", "optional", "required"] = "forbidden",
    ) -> Callable:
        """Decorator to register an async function as an MCP tool.

        Delegates to the internal MCPToolRegistry.

        Args:
            name: Tool name (defaults to function name)
            description: Tool description (defaults to function docstring)
            input_schema: JSON schema for parameters (auto-generated if not provided)
            annotations: MCP annotations for tool capabilities (e.g., {"readOnlyHint": True}).
                Validated via ToolAnnotations.model_validate() at registration
                time; unknown/vendor keys are preserved verbatim since
                ToolAnnotations allows extra fields.
            output_schema: JSON schema describing structured tool output. When set,
                outputSchema is included in tools/list and call_tool returns
                structuredContent alongside the backward-compatible text content,
                for protocol versions 2025-06-18 and later; earlier versions get
                text content only.
                The schema may describe any JSON value (object, array, string,
                number, boolean, null), and structuredContent is the tool's
                return value unchanged.
            title: Human-readable display label for the tool. Distinct from name;
                never defaults to it. Omitted from tools/list when not provided.
            icons: Optional list of icon descriptor dicts. Each entry is
                validated via Icon.model_validate() at registration time, then
                stored and re-emitted verbatim (preserving vendor-specific
                keys). Only emitted in tools/list for clients negotiating a
                protocol version that supports icons.
            task_support: Whether the tool may run as a task: "forbidden"
                (default), "optional", or "required". Advertised as
                execution.taskSupport in tools/list only on stateless versions
                with the tasks extension enabled. Anything but "forbidden"
                needs a ToolContext parameter. "required" is enforced only by
                the client-declaration check (-32021 when the client has not
                declared the tasks extension) on a stateless request with the
                extension enabled. It does not force the handler to call
                start_task(): a handler that never does returns a plain
                result, and on a legacy protocol version the tool runs
                synchronously. "required" does not escalate a plain call to a
                task; the handler decides.
                Anything but "forbidden" also needs TASKS_EXTENSION in the
                router's extensions; otherwise registration fails.

        Returns:
            Decorator that returns the original function unchanged

        Raises:
            TypeError: If decorated function is not async
            ValueError: If task_support is unknown, or is not "forbidden" and
                the function has no ToolContext parameter or the tasks
                extension is not enabled; nothing is registered
            pydantic.ValidationError: If an icon dict fails Icon validation
                (e.g. src uses a disallowed scheme), or if a known annotation
                field (e.g. readOnlyHint) fails ToolAnnotations validation

        Example:
            >>> @mcp.tool()
            >>> async def search(query: str) -> str:
            ...     '''Search for items.'''
            ...     return f"results for {query}"
        """
        registry_decorator = self._tool_registry.tool(
            name=name,
            description=description,
            input_schema=input_schema,
            annotations=annotations,
            output_schema=output_schema,
            title=title,
            icons=icons,
            task_support=task_support,
        )

        def decorator(func: Callable) -> Callable:
            problem = _task_support_extension_problem(
                name or getattr(func, "__name__", ""), task_support, self._tasks_enabled
            )
            if problem is not None:
                raise ValueError(problem)
            return registry_decorator(func)

        return decorator

    def resource(
        self,
        uri: str,
        name: str | None = None,
        description: str | None = None,
        mime_type: str | None = None,
        icons: list[dict[str, object]] | None = None,
    ) -> Callable:
        """Decorator to register an async function as an MCP resource handler.

        Delegates to the internal ResourceRegistry.

        Args:
            uri: URI template string with optional {param} placeholders
            name: Resource name (defaults to function name)
            description: Resource description (defaults to function docstring)
            mime_type: Optional MIME type override
            icons: Optional list of icon descriptor dicts. Each entry is
                validated via Icon.model_validate() at registration time.
                Only emitted in resources/list and resources/templates/list
                for clients negotiating a protocol version that supports
                icons.

        Returns:
            Decorator that returns the original function unchanged

        Raises:
            TypeError: If the decorated function is not async
            ValueError: If uri uses anything other than simple {name}
                placeholders (e.g. {+path} or an unbalanced brace)

        Example:
            >>> @mcp.resource(uri="docs://{slug}", name="Document")
            >>> async def get_doc(slug: str) -> str:
            ...     '''Fetch a document by slug.'''
            ...     return f"Content of {slug}"
        """
        return self._resource_registry.resource(
            uri_template=uri,
            name=name,
            description=description,
            mime_type=mime_type,
            icons=icons,
        )

    def prompt(
        self,
        name: str | None = None,
        description: str | None = None,
        arguments: list[dict[str, object]] | None = None,
        icons: list[dict[str, object]] | None = None,
    ) -> Callable:
        """Decorator to register a function as an MCP prompt.

        Delegates to the internal PromptRegistry. The ``arguments`` parameter
        is accepted for API symmetry with the spec but argument metadata is
        auto-generated from the function signature by the PromptRegistry.

        Args:
            name: Prompt name (defaults to function name)
            description: Prompt description (defaults to function docstring)
            arguments: Reserved for future use; arguments are auto-generated
                from the function signature
            icons: Optional list of icon descriptor dicts. Each entry is
                validated via Icon.model_validate() at registration time.
                Only emitted in prompts/list for clients negotiating a
                protocol version that supports icons.

        Returns:
            Decorator that returns the original function unchanged

        Example:
            >>> @mcp.prompt()
            >>> async def greet(username: str) -> list[dict]:
            ...     '''Greet a user.'''
            ...     return [{"role": "user", "content": f"Hello {username}"}]
        """
        return self._prompt_registry.prompt(
            name=name,
            description=description,
            icons=icons,
        )

    def add_resource_provider(self, uri_prefix: str, provider: "ResourceProvider") -> None:
        """Register a ResourceProvider for all URIs starting with uri_prefix.

        Delegates to the internal ResourceRegistry.

        Args:
            uri_prefix: URI prefix; all URIs starting with this value are
                dispatched to the given provider
            provider: ResourceProvider instance to handle matching URIs

        Example:
            >>> from fastapi_mcp_router.resources import FileResourceProvider
            >>> mcp.add_resource_provider("file:///data/docs",
            ...     FileResourceProvider("/data/docs"))
        """
        self._resource_registry.register_provider(uri_prefix, provider)


def create_prm_router(
    oauth_resource_metadata: dict[str, object] | None = None,
    *,
    mcp: "MCPRouter | None" = None,
) -> APIRouter:
    """
    Create a root-level FastAPI router for the OAuth PRM endpoint.

    Registers GET /.well-known/oauth-protected-resource per RFC 9728. Mount
    this router on the main FastAPI app with no prefix so the path is absolute.

    Exactly one of ``mcp`` or ``oauth_resource_metadata`` must be provided.
    When ``mcp`` is provided, the metadata is derived from the router's
    ``base_url`` and ``oauth_resource_metadata`` attributes.

    Args:
        mcp: MCPRouter instance. Derives ``resource`` from ``mcp.base_url + "/mcp"``
            and ``authorization_servers`` from ``mcp.oauth_resource_metadata``.
            Mutually exclusive with ``oauth_resource_metadata``.
        oauth_resource_metadata: RFC 9728 Protected Resource Metadata dict.
            Must contain "resource" and "authorization_servers" keys.
            Mutually exclusive with ``mcp``.

    Returns:
        APIRouter with GET /.well-known/oauth-protected-resource registered.

    Raises:
        TypeError: If both ``mcp`` and ``oauth_resource_metadata`` are provided.
        TypeError: If neither ``mcp`` nor ``oauth_resource_metadata`` is provided.
        ValueError: If the resolved metadata is missing "resource" or
            "authorization_servers" keys.

    Example:
        >>> from fastapi import FastAPI
        >>> from fastapi_mcp_router import MCPRouter, create_prm_router
        >>>
        >>> app = FastAPI()
        >>> mcp = MCPRouter(
        ...     base_url="https://api.example.io",
        ...     oauth_resource_metadata={
        ...         "resource": "https://api.example.io/mcp",
        ...         "authorization_servers": ["https://auth.example.io"],
        ...     },
        ... )
        >>> prm_router = create_prm_router(mcp=mcp)
        >>> app.include_router(prm_router)  # No prefix — path is absolute
        >>>
        >>> # Legacy call pattern still works:
        >>> prm_router = create_prm_router(oauth_resource_metadata={
        ...     "resource": "https://api.example.io/mcp",
        ...     "authorization_servers": ["https://auth.example.io"],
        ... })
        >>> app.include_router(prm_router)
    """
    if mcp is not None and oauth_resource_metadata is not None:
        raise TypeError("mcp and oauth_resource_metadata are mutually exclusive")
    if mcp is None and oauth_resource_metadata is None:
        raise TypeError("one of mcp or oauth_resource_metadata is required")

    if mcp is not None:
        resource = f"{mcp.base_url}/mcp" if mcp.base_url is not None else None
        mcp_metadata = mcp.oauth_resource_metadata or {}
        oauth_resource_metadata = dict(mcp_metadata)
        if resource is not None:
            oauth_resource_metadata["resource"] = resource

    assert oauth_resource_metadata is not None  # narrowing for type checker
    missing = [key for key in ("resource", "authorization_servers") if key not in oauth_resource_metadata]
    if missing:
        raise ValueError(f"oauth_resource_metadata is missing required keys: {missing}")

    prm_router = APIRouter()

    @prm_router.get("/.well-known/oauth-protected-resource", include_in_schema=False)
    async def get_prm() -> JSONResponse:
        """
        Return OAuth Protected Resource Metadata per RFC 9728.

        Returns:
            JSONResponse with Content-Type application/json and the
            configured resource metadata fields.
        """
        return JSONResponse(
            status_code=200,
            content=oauth_resource_metadata,
        )

    return prm_router


def handle_initialize(
    params: dict[str, object],
    protocol_version: str,
    server_info: ServerInfo | None = None,
) -> dict[str, object]:
    """
    Handle initialize request.

    Returns server capabilities and protocol version information. This is the
    first request in the MCP protocol handshake, establishing the protocol
    version and server capabilities.

    This implementation returns stateless server configuration without sessionId,
    suitable for AWS Lambda and other stateless environments. If stateful sessions
    are needed, uncomment the sessionId field and implement session management.

    Args:
        params: Initialize request parameters. Expected to contain
            protocolVersion field, though this implementation doesn't
            validate it (validation happens in router via header check).
        protocol_version: Negotiated protocol version, already clamped to the
            supported whitelist by the router before this call.
        server_info: Optional custom server metadata to merge with defaults.
            Supports fields like name, version, title, description, icons,
            and websiteUrl for Claude Custom Connectors branding.

    Returns:
        Dictionary containing:
        - protocolVersion: The negotiated version passed in (already clamped)
        - capabilities: {"tools": {}} (tool support enabled)
        - serverInfo: Merged server info with defaults for name and version

        Optional fields not included in stateless mode:
        - sessionId: Would be included for stateful sessions

    Example:
        >>> result = handle_initialize({"protocolVersion": "2025-06-18"}, "2025-06-18")
        >>> result["protocolVersion"]
        '2025-06-18'
        >>> result["capabilities"]
        {'tools': {}}
        >>> result["serverInfo"]["name"]
        'fastapi-mcp-router'
        >>>
        >>> # With custom server_info
        >>> custom_info = {"name": "my-server", "title": "My Server"}
        >>> result = handle_initialize({}, "2025-06-18", custom_info)
        >>> result["serverInfo"]["name"]
        'my-server'
        >>> result["serverInfo"]["title"]
        'My Server'
    """
    return {
        "protocolVersion": protocol_version,
        "capabilities": {"tools": {}},
        "serverInfo": _merged_server_info(server_info),
        # Optional: include sessionId for stateful sessions
        # "sessionId": str(uuid.uuid4())
    }


def handle_server_discover(
    capabilities: dict[str, object],
    server_info: ServerInfo | None = None,
) -> dict[str, object]:
    """Handle a stateless server/discover request.

    Args:
        capabilities: Capabilities the server advertises.
        server_info: Optional custom server metadata merged over the defaults.

    Returns:
        Dictionary with supportedVersions (newest first), capabilities, and
        the merged server info under ``_meta``.

    Raises:
        MCPError: Code -32602 if an icon in ``server_info`` fails validation.

    Example:
        >>> result = handle_server_discover({"tools": {}})
        >>> result["supportedVersions"][0]
        '2026-07-28'
    """
    return {
        "supportedVersions": list(_ALL_PROTOCOL_VERSIONS),
        "capabilities": capabilities,
        "_meta": {_META_SERVER_INFO: _merged_server_info(server_info)},
    }


def handle_tools_list(
    registry: MCPToolRegistry,
    excluded_tools: Collection[str] | None = None,
    cursor: str | None = None,
    page_size: int = _DEFAULT_PAGE_SIZE,
    protocol_version: str | None = None,
    tasks_enabled: bool = False,
) -> dict[str, object]:
    """
    Handle tools/list request.

    Retrieves all registered tools from the registry and returns them in
    MCP format. Each tool includes name, description, and JSON schema for
    input validation. Optionally filters out tools by name, then paginates
    the remaining tools.

    Args:
        registry: Tool registry containing registered MCP tools
        excluded_tools: Optional collection of tool names to exclude from the response.
            If None or empty, all tools are returned.
        cursor: Opaque pagination cursor from a previous page, or None for
            the first page.
        page_size: Maximum number of tools to return in this page.
        protocol_version: Negotiated MCP protocol version string. Controls
            whether icons are emitted on each tool (requires "2025-11-25" or
            later), omits outputSchema before "2025-06-18", and omits a
            non-object outputSchema before "2026-07-28".
            Defaults to None, which omits icons.
            None also treats structured output as supported, so outputSchema is
            emitted, whereas ``handle_tools_call`` defaults to "2025-03-26" and
            drops structuredContent; pass the negotiated version to both.
        tasks_enabled: Emit execution.taskSupport on tools that are not
            "forbidden". Defaults to False, which leaves the output unchanged.

    Returns:
        Dictionary containing:
        - tools: Page of tool definitions, each with name, description, and
          inputSchema fields
        - nextCursor: Opaque cursor for the next page. Omitted when this is
          the final page.

    Raises:
        MCPError: If cursor is malformed or cannot be decoded.

    Example:
        >>> registry = MCPToolRegistry()
        >>> @registry.tool()
        >>> async def hello(name: str) -> str:
        ...     '''Say hello.'''
        ...     return f"Hello, {name}!"
        >>>
        >>> result = handle_tools_list(registry)
        >>> len(result["tools"])
        1
        >>> result["tools"][0]["name"]
        'hello'
        >>> result["tools"][0]["description"]
        'Say hello.'
        >>>
        >>> # With exclusion
        >>> result = handle_tools_list(registry, excluded_tools=["hello"])
        >>> len(result["tools"])
        0
    """
    raw_tools = registry.get_raw_tools()
    if excluded_tools:
        raw_tools = [t for t in raw_tools if t.name not in excluded_tools]
    page_raw, next_cursor = _paginate_or_raise(raw_tools, cursor, page_size=page_size)
    result: dict[str, object] = {"tools": [registry.shape_tool(t, protocol_version, tasks_enabled) for t in page_raw]}
    if next_cursor is not None:
        result["nextCursor"] = next_cursor
    return result


_ARGUMENT_ERRORS_AS_RESULT_MIN_VERSION = "2025-11-25"


def _invalid_arguments_as_result(protocol_version: str) -> bool:
    """Return whether argument validation failures are reported as tool results.

    From "2025-11-25" on, invalid tool arguments are tool execution errors the
    model can correct; earlier versions use a JSON-RPC -32602 protocol error.
    """
    return protocol_version >= _ARGUMENT_ERRORS_AS_RESULT_MIN_VERSION


def _gate_structured_content(wire: dict[str, object], protocol_version: str) -> dict[str, object]:
    """Drop structuredContent the negotiated version does not allow.

    Before "2025-06-18" structuredContent does not exist, so it is dropped
    whatever its type. Before "2026-07-28" it must be an object, so a non-object
    value is dropped. The text content block already carries the value, so it is
    kept as the only output. When the wire dict has no "content", a text block is
    built from the dropped value (the string itself, else its JSON encoding).
    """
    if "structuredContent" not in wire:
        return wire
    value = wire["structuredContent"]
    if structured_output_supported(protocol_version) and (
        isinstance(value, dict) or any_json_output_supported(protocol_version)
    ):
        return wire
    gated = {key: item for key, item in wire.items() if key != "structuredContent"}
    if "content" not in gated:
        gated["content"] = _structured_result(value)["content"]
    return gated


async def handle_tools_call(
    registry: MCPToolRegistry,
    params: dict[str, object],
    request: Request,
    background_tasks: BackgroundTasks,
    session_store: SessionStore | None = None,
    session_id: str | None = None,
    progress_callback: object | None = None,
    sampling_manager: object | None = None,
    negotiated_version: str = _SUPPORTED_PROTOCOL_VERSIONS[-1],
    tool_context: object | None = None,
    excluded_tools: Collection[str] | None = None,
) -> dict[str, object]:
    """
    Handle tools/call request.

    Executes a registered tool with the provided arguments and returns the
    result in MCP format. Handles both successful execution and tool errors.

    For stateful mode with a generator tool (is_generator=True) and an active
    session_store + session_id: the registry returns the raw AsyncGenerator.
    The router collects all yielded dicts synchronously and returns them as a
    list in the POST response body. If the generator raises mid-iteration
    the response contains isError: true with the error message. When the tool
    has an output_schema, the collected list is returned as structuredContent
    with its JSON text as content; a result that is not JSON-serializable
    (including NaN) yields an isError result.

    For stateless mode or non-generator tools, behaviour is unchanged.

    ``negotiated_version`` defaults to "2025-03-26", which predates structured
    output, so structuredContent is dropped unless the caller passes a version
    of "2025-06-18" or later. ``handle_tools_list`` instead treats an absent
    version as supporting structured output.

    Tool execution errors (ToolError) return a result with isError: true,
    allowing the LLM to see the error and potentially recover. Protocol
    errors (MCPError) are raised and handled by the router.

    Args:
        registry: Tool registry containing registered MCP tools
        params: Tool call parameters containing:
            - name: Tool name to execute (required)
            - arguments: Dictionary of tool arguments (optional, defaults to {})
        request: FastAPI Request object for dependency injection
        background_tasks: FastAPI BackgroundTasks for async task scheduling
        session_store: Optional SessionStore for stateful mode detection.
            When provided with session_id, generator results are collected
            synchronously and returned in the POST response.
        session_id: Active session ID. Required when session_store is provided
            and tool is a generator.
        progress_callback: Optional ProgressCallback injected into tools that
            declare a ``progress: ProgressCallback`` parameter. In stateful mode
            this reports progress notifications via the session SSE stream and
            raises asyncio.CancelledError when the request is cancelled.
            Pass None in stateless mode; the registry injects a no-op.
        sampling_manager: Optional SamplingManager injected into tools that
            declare a ``sampling_manager: SamplingManager`` parameter. Enables
            server-to-client LLM sampling requests.
        negotiated_version: The protocol version negotiated for this
            connection, used to gate image/audio/resource_link content
            blocks when a tool returns content-block model instances.
            Defaults to the oldest supported version (most restrictive
            gating) when not explicitly provided. Versions before
            "2025-06-18" never get structuredContent, only text.
        tool_context: Optional ToolContext injected into tools that declare a
            ``ToolContext`` parameter. A detached context is used when None.
        excluded_tools: Optional collection of tool names hidden from this
            connection. Calling one raises the same error as an unregistered
            tool, and the handler is never invoked.

    Returns:
        Dictionary containing:
        - content: List of content items (currently single text item)
        - isError: Optional boolean, true if tool execution failed, including
          argument validation failures when negotiated_version is
          "2025-11-25" or later (no structuredContent in that case)
        - structuredContent: Present for output_schema tools; a non-object
          value is omitted (text content only) before "2026-07-28", and
          structuredContent is omitted entirely before "2025-06-18"

        Success result structure:
        {
            "content": [
                {"type": "text", "text": <result as string or JSON>}
            ]
        }

        Stateful generator collected structure:
        {
            "content": [<dict>, ...]
        }

        Error result structure:
        {
            "content": [
                {"type": "text", "text": <error message>}
            ],
            "isError": true
        }

    Raises:
        MCPError: If tool name is missing (-32602 Invalid params)
        MCPError: If arguments is not an object (-32602 Invalid params)
        MCPError: If the tool is in excluded_tools (-32602 Tool not found)
        MCPError: If tool arguments fail validation and negotiated_version is
            older than "2025-11-25" (-32602 Invalid params)
        MCPError: Propagated from registry.call_tool for protocol errors

    Example:
        >>> registry = MCPToolRegistry()
        >>> @registry.tool()
        >>> async def add(a: int, b: int) -> int:
        ...     '''Add two numbers.'''
        ...     return a + b
        >>>
        >>> # Successful execution
        >>> result = await handle_tools_call(
        ...     registry,
        ...     {"name": "add", "arguments": {"a": 2, "b": 3}}
        ... )
        >>> result["content"][0]["text"]
        '5'
        >>> "isError" in result
        False
        >>>
        >>> # Tool error (business logic failure)
        >>> @registry.tool()
        >>> async def divide(a: int, b: int) -> float:
        ...     '''Divide two numbers.'''
        ...     if b == 0:
        ...         raise ToolError("Cannot divide by zero")
        ...     return a / b
        >>>
        >>> result = await handle_tools_call(
        ...     registry,
        ...     {"name": "divide", "arguments": {"a": 10, "b": 0}}
        ... )
        >>> result["content"][0]["text"]
        'Cannot divide by zero'
        >>> result["isError"]
        True
    """
    tool_name = params.get("name")
    arguments = params.get("arguments", {})

    if not tool_name or not isinstance(tool_name, str):
        raise MCPError(code=-32602, message="Missing required parameter: name")

    if not isinstance(arguments, dict):
        raise MCPError(code=-32602, message="Invalid arguments: must be an object")

    if excluded_tools and tool_name in excluded_tools:
        raise _unknown_tool_error(tool_name)

    # Type narrowing for ty - after isinstance check, arguments is dict[str, object]
    tool_arguments = cast(dict[str, object], arguments)

    # Stateful generator mode: registry returns raw AsyncGenerator for synchronous collection
    use_stateful_streaming = session_store is not None and session_id is not None

    # Call tool - may raise MCPError or ToolError
    try:
        result = await registry.call_tool(
            tool_name,
            tool_arguments,
            request,
            background_tasks,
            stateful=use_stateful_streaming,
            progress_callback=progress_callback,
            sampling_manager=sampling_manager,
            tool_context=tool_context,
        )

        # Stateful generator — collect all yielded items into a list for the POST response
        if use_stateful_streaming and hasattr(result, "__aiter__"):
            gen_result = cast(AsyncGenerator[dict], result)
            try:
                collected = await registry._collect_generator(gen_result)
            except ToolError as gen_err:
                # Generator raised mid-iteration — return isError response
                return {
                    "content": [{"type": "text", "text": gen_err.message}],
                    "isError": True,
                }
            stateful_tool = registry.get_tool(tool_name)
            if stateful_tool is not None and stateful_tool.output_schema is not None:
                return _gate_structured_content(_structured_result(collected), negotiated_version)
            collected_result = {"content": collected}
            _json_text(collected_result)
            return collected_result

        # Pass through structured content if tool returned MCP wire format directly
        if isinstance(result, dict) and "structuredContent" in result:
            wire = _gate_structured_content({str(k): v for k, v in result.items()}, negotiated_version)
            # The registry already encoded its own structured wire dict; only a
            # tool-supplied dict still needs the strict-JSON check.
            called_tool = registry.get_tool(tool_name)
            if called_tool is None or called_tool.output_schema is None:
                _json_text(wire)
            return wire  # Already in correct MCP wire format with structuredContent + content

        # Tool returned one or more content-block model instances directly
        # (e.g. ImageContent, mixed TextContent + ImageContent) — build each
        # block through the shared builder for a consistent wire shape.
        content_blocks = _as_content_blocks(result)
        if content_blocks is not None:
            blocks_result = {"content": [build_content_block(block, negotiated_version) for block in content_blocks]}
            _json_text(blocks_result)
            return blocks_result

        # Wrap successful result in MCP format
        # Convert dict/list results to JSON string, keep strings as-is
        result_text = _json_text(result)

        return {"content": [{"type": "text", "text": result_text}]}

    except ToolError as e:
        # Business logic errors return isError: true
        # This allows LLM to see the error and potentially recover
        return {
            "content": [{"type": "text", "text": e.message}],
            "isError": True,
        }
    except _InvalidToolArguments as e:
        if not _invalid_arguments_as_result(negotiated_version):
            raise
        return {
            "content": [{"type": "text", "text": e.message}],
            "isError": True,
        }


def handle_initialized() -> dict[str, object]:
    """
    Handle notifications/initialized notification.

    Processes the post-initialization notification sent by the client after
    receiving the initialize response. This is a JSON-RPC notification (no id
    field), so no response is expected per the JSON-RPC specification.

    In a stateless implementation, this function is called but performs no
    action. In a stateful implementation, this could be used to mark the
    session as fully initialized or trigger post-initialization setup.

    Returns:
        Empty dictionary. Notifications do not return responses per JSON-RPC
        2.0 specification. The router handles this by returning HTTP 202
        Accepted with empty body.

    Note:
        The router detects this is a notification by checking for the absence
        of the "id" field in the request body. Per JSON-RPC 2.0:
        - Request with id field = expects response
        - Request without id field = notification, no response expected

    Example:
        >>> # This is called by router when receiving notification
        >>> handle_initialized()
        {}
        >>> # Router returns HTTP 202 Accepted, no JSON-RPC response sent
    """
    # Notification acknowledged, no action needed in stateless mode
    return {}
