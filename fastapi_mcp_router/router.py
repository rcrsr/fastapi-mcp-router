"""
FastAPI router factory for MCP JSON-RPC protocol.

This module provides the main router factory function that creates a configured
FastAPI APIRouter for handling MCP JSON-RPC requests over HTTP. The router
negotiates the protocol version against a three-entry whitelist —
`2025-11-25`, `2025-06-18`, `2025-03-26` — clamping any requested version
down to the highest whitelisted version that is less than or equal to it
(rejecting with a protocol error if none qualifies), rather than accepting
a single version strictly.

Key features:
- JSON-RPC 2.0 request/response handling
- MCP protocol version negotiation across 2025-11-25, 2025-06-18, and
  2025-03-26, with clamping to the highest mutually supported version
- Tool registration via MCPToolRegistry
- Comprehensive error handling for protocol and business logic errors

The router creates a single POST endpoint at route="" (empty string), designed to
be mounted with prefix="/mcp" to create the /mcp endpoint. All MCP communication
flows through this single endpoint using JSON-RPC method routing.
"""

import asyncio
import contextlib
import json
import logging
import re
import sys
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from typing import Any, cast
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ValidationError
from starlette.requests import ClientDisconnect
from starlette.responses import Response
from starlette.types import Receive, Scope, Send

from fastapi_mcp_router.exceptions import MCPError, ToolError
from fastapi_mcp_router.prompts import PromptRegistry
from fastapi_mcp_router.protocol import json_rpc_error, json_rpc_response, paginate
from fastapi_mcp_router.registry import MCPToolRegistry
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
    _client_error_to_mcp_error,
)
from fastapi_mcp_router.telemetry import get_meter, get_tracer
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
    icons_supported,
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

_DEFAULT_PAGE_SIZE = 100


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

    Example:
        >>> _negotiate_protocol_version("2026-07-28")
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


_ELICITATION_ACTIONS = frozenset({"accept", "decline", "cancel"})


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
            action = client_response.get("action", "cancel")
            content = client_response.get("content")
            if not isinstance(action, str) or action not in _ELICITATION_ACTIONS:
                raise MCPError(
                    code=-32602,
                    message="Elicitation action must be one of: accept, decline, cancel",
                )
            # Validate content against requestedSchema only for accept action
            if action == "accept":
                if content is None:
                    if requested_schema.get("required"):
                        raise MCPError(
                            code=-32602,
                            message="Elicitation accept response requires content for the requested schema",
                        )
                else:
                    _validate_elicitation_content(content, requested_schema)
            return {"action": action, "content": content}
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

    def handle_response(self, request_id: str, response: dict, *, session_id: str | None = None) -> None:
        """Correlate a client elicitation response to the waiting create call.

        Looks up the Future registered for request_id and sets its result.
        Silently ignores unknown IDs.

        Args:
            request_id: Request ID matching the original elicitation/create.
            response: Response dict from the client containing action and content.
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
        """Yield SSE data frames until the end-of-stream marker.

        The message behind the last yielded frame stays recorded as in flight
        until the consumer asks for the next one, so a frame whose send failed
        or was cancelled can still be recovered by ``drain``.

        Yields:
            ``data: <json>\\n\\n`` frames.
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


def _validate_elicitation_content(content: object, schema: dict) -> None:
    """Validate elicitation content against a JSON Schema (limited checks).

    Checks the top-level ``type``; required field presence for object schemas;
    and enum/const membership (``enum`` or ``oneOf``/``anyOf`` ``const``) for
    string properties and array items, keeping bool and number distinct
    (``True`` never matches ``1``; ``1.0`` matches ``1``). Full JSON Schema
    validation requires an external library not in scope.

    Args:
        content: The content value returned by the client.
        schema: JSON Schema dict with optional ``type`` and ``properties``.

    Raises:
        MCPError: -32602 if content type or required properties do not match,
            or if a field value is outside its allowed values.
    """

    def is_allowed(value: object, allowed: list) -> bool:
        """Return True if an allowed value equals ``value`` and both or neither are bool."""
        return any(isinstance(a, bool) == isinstance(value, bool) and a == value for a in allowed)

    def allowed_values(field_schema: dict) -> list | None:
        """Return values allowed via ``enum`` or ``oneOf``/``anyOf`` ``const``, or None."""
        enum = field_schema.get("enum")
        if isinstance(enum, list):
            return enum
        for key in ("oneOf", "anyOf"):
            entries = field_schema.get(key)
            if isinstance(entries, list):
                consts = [e["const"] for e in entries if isinstance(e, dict) and "const" in e]
                if consts:
                    return consts
        return None

    schema_type = schema.get("type")
    if schema_type == "object":
        if not isinstance(content, dict):
            raise MCPError(
                code=-32602,
                message=f"Elicitation content must be an object, got {type(content).__name__}",
            )
        required = schema.get("required", [])
        if isinstance(required, list):
            for field_name in required:
                if field_name not in content:
                    raise MCPError(
                        code=-32602,
                        message=f"Elicitation content missing required field: {field_name}",
                    )
        properties = schema.get("properties")
        if isinstance(properties, dict):
            for field_name, value in content.items():
                prop = properties.get(field_name)
                if not isinstance(prop, dict):
                    continue
                if prop.get("type") == "array" and isinstance(prop.get("items"), dict):
                    allowed = allowed_values(prop["items"])
                    multi = True
                elif prop.get("type") == "string":
                    allowed = allowed_values(prop)
                    multi = False
                else:
                    continue
                if allowed is None:
                    continue
                values = value if multi and isinstance(value, list) else [value]
                if (multi and not isinstance(value, list)) or any(not is_allowed(v, allowed) for v in values):
                    raise MCPError(
                        code=-32602,
                        message=(f"Elicitation content field {field_name!r} has a value outside the allowed values"),
                    )
    elif schema_type == "array":
        if not isinstance(content, list):
            raise MCPError(
                code=-32602,
                message=f"Elicitation content must be an array, got {type(content).__name__}",
            )
    elif schema_type == "string":
        if not isinstance(content, str):
            raise MCPError(
                code=-32602,
                message=f"Elicitation content must be a string, got {type(content).__name__}",
            )
    elif schema_type == "number":
        if not isinstance(content, (int, float)):
            raise MCPError(
                code=-32602,
                message=f"Elicitation content must be a number, got {type(content).__name__}",
            )
    elif schema_type == "boolean":
        if not isinstance(content, bool):
            raise MCPError(
                code=-32602,
                message=f"Elicitation content must be a boolean, got {type(content).__name__}",
            )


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
    and `handle_initialize` (per-request `server_info` check); each caller
    catches `ValidationError` and re-raises as its own exception type.

    Args:
        icons: Sequence of icon dicts (or Icon-compatible mappings) to
            validate.

    Raises:
        ValidationError: If any icon fails `Icon`'s scheme/MIME validation.
    """
    for icon in icons:
        Icon.model_validate(icon)


def create_mcp_router(
    registry: MCPToolRegistry,
    rate_limit_dependency: Callable[..., Awaitable[None]] | None = None,
    auth_validator: AuthValidator | None = None,
    base_url: str | None = None,
    session_getter: SessionGetter | None = None,
    session_creator: SessionCreator | None = None,
    tool_filter: ToolFilter | None = None,
    server_info: ServerInfo | None = None,
    event_subscriber: EventSubscriber | None = None,
    oauth_resource_metadata: dict[str, object] | None = None,
    session_store: SessionStore | None = None,
    stateful: bool = False,
    resource_registry: ResourceRegistry | None = None,
    prompt_registry: PromptRegistry | None = None,
    sampling_enabled: bool = False,
    completion_handler: Callable[..., Awaitable[object]] | None = None,
    legacy_sse: bool = False,
    enable_telemetry: bool = True,
    shutdown_event: asyncio.Event | None = None,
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
        server_info: Optional server metadata for MCP initialize response.
            If provided, merges with default server info (name, version).
            Supports fields like title, description, icons, and websiteUrl
            for Claude Custom Connectors branding.
        event_subscriber: Optional callable that returns an async generator
            yielding (event_id, json_rpc_notification) tuples for a session.
            Takes (session_id, last_event_id) and returns AsyncGenerator. If
            None, SSE endpoint streams keepalives only (no regression).
        oauth_resource_metadata: Optional RFC 9728 Protected Resource Metadata
            dict. Must contain "resource" and "authorization_servers" keys. If
            None, no PRM endpoint is registered. Raises ValueError if provided
            without required keys.
        session_store: Optional SessionStore for stateful SSE mode. Provides
            session lifecycle (create/get/delete) and message queuing for
            streaming tool results. Cannot be combined with session_getter.
            Raises ValueError if both session_store and session_getter are
            provided.
        stateful: If True, enables stateful SSE mode. Requires session_store
            to be provided. Raises ValueError if True and session_store is None.
        completion_handler: Optional async callable for completion/complete requests.
            Takes (ref, argument) and returns a dict with a "values" key (list).
            If None, completion/complete returns -32601 Method not found.
        shutdown_event: Optional asyncio.Event that signals SSE generators to
            exit gracefully. When set, both legacy SSE generators
            (store_event_stream and event_stream) break their loops and yield
            a ``: server-shutdown`` comment before returning. If None
            (default), generators run until client disconnect. MCPRouter
            creates and manages this automatically via its shutdown() method.

    Returns:
        Configured APIRouter with POST endpoint at route "". When included
        in main app with prefix="/mcp", creates /mcp endpoint.

    Raises:
        ValueError: If both session_store and session_getter are provided.
        ValueError: If stateful=True and session_store is None.
        ValueError: If sampling_enabled=True and stateful is False.
        ValueError: If oauth_resource_metadata is missing "resource" or
            "authorization_servers" keys.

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

    if stateful and session_store is None:
        raise ValueError("stateful=True requires session_store to be provided.")

    if sampling_enabled and not stateful:
        raise ValueError("sampling_enabled=True requires stateful=True.")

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
    _running_calls: set[asyncio.Task[None]] = set()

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

    def _sanitize_headers(headers: dict[str, str]) -> dict[str, str]:
        """
        Redact sensitive headers for safe logging.

        Args:
            headers: Request headers dictionary

        Returns:
            Dictionary with sensitive values redacted
        """
        sensitive = {"authorization", "x-api-key", "cookie", "x-csrf-token"}
        return {k: "[REDACTED]" if k.lower() in sensitive else v for k, v in headers.items()}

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

            # Check authentication using helper function
            _api_key, bearer_token, is_valid = await _check_authentication(request, auth_validator)

            # Require authentication: either X-API-Key or Authorization Bearer token
            if not is_valid:
                logger.warning("Unauthenticated GET request to MCP endpoint")
                response_headers: dict[str, str] = {"WWW-Authenticate": 'Bearer realm="mcp"'}
                response_content: dict[str, object] = {
                    "error": "Authentication required",
                    "error_description": "Bearer token missing or invalid. Re-authenticate.",
                }
                if oauth_resource_metadata is not None:
                    base_url_str = _get_base_url(request)
                    resource_metadata_url = f"{base_url_str}/.well-known/oauth-protected-resource"
                    response_headers["WWW-Authenticate"] = f'Bearer resource_metadata="{resource_metadata_url}"'
                    response_content["resource_metadata"] = resource_metadata_url
                return JSONResponse(
                    status_code=401,
                    headers=response_headers,
                    content=response_content,
                )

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
                    """
                    Generate SSE events merging event_subscriber and dequeue_messages.

                    Polls session_store.dequeue_messages() every 1s and
                    delivers application events from event_subscriber. Sends a
                    keepalive comment every 30s when no events arrive.

                    Yields:
                        SSE-formatted strings: events as ``id: N\\nevent: message\\n
                        data: ...\\n\\n``, keepalives as ``: keepalive\\n\\n``.
                    """
                    logger.info("SSE stream established for session_store session: %s", store_sid)
                    yield ": SSE stream established\n\n"

                    sub_gen = event_subscriber(store_sid, store_last_event_id) if event_subscriber is not None else None
                    event_counter = 0
                    keepalive_ticks = 0  # 1 tick = 1s; keepalive every 30 ticks

                    try:
                        while shutdown_event is None or not shutdown_event.is_set():
                            # Wait up to 1s for next subscriber event
                            if sub_gen is not None:
                                try:
                                    ev_id, payload = await asyncio.wait_for(sub_gen.__anext__(), timeout=1.0)
                                    yield f"id: {ev_id}\nevent: message\ndata: {json.dumps(payload)}\n\n"
                                    keepalive_ticks = 0
                                except TimeoutError:
                                    keepalive_ticks += 1
                                except StopAsyncIteration:
                                    sub_gen = None
                                    keepalive_ticks += 1
                            else:
                                await asyncio.sleep(1)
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
                            if keepalive_ticks >= 30:
                                yield ": keepalive\n\n"
                                keepalive_ticks = 0

                        # Shutdown requested — notify client and close stream.
                        yield ": server-shutdown\n\n"
                        if sub_gen is not None:
                            await sub_gen.aclose()

                    except asyncio.CancelledError:
                        logger.info("SSE stream cancelled for session_store session: %s", store_sid)
                        if sub_gen is not None:
                            await sub_gen.aclose()
                        raise
                    except Exception:
                        logger.exception("SSE stream fatal error for session %s", store_sid)
                        if sub_gen is not None:
                            await sub_gen.aclose()
                        error_payload = json.dumps(
                            {
                                "jsonrpc": "2.0",
                                "id": None,
                                "error": {"code": -32603, "message": "Internal stream error"},
                            }
                        )
                        yield f"event: error\ndata: {error_payload}\n\n"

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
                """
                Generate SSE events for the client.

                Delivers application events from event_subscriber alongside
                30-second keepalive comments. The keepalive timer resets each
                time an application event is delivered.

                Yields:
                    SSE-formatted strings: application events as
                    ``id: N\\nevent: message\\ndata: ...\\n\\n``, or keepalive
                    comments as ``: keepalive\\n\\n``.
                """
                logger.info("SSE stream established for session: %s", session_label)
                yield ": SSE stream established\n\n"

                # Acquire the application-event generator if subscriber provided.
                sid = session_data.session_id if session_data else session_label
                gen = event_subscriber(sid, last_event_id) if event_subscriber is not None else None

                try:
                    if gen is None:
                        # keepalive-only stream when no subscriber provided.
                        while shutdown_event is None or not shutdown_event.is_set():
                            if shutdown_event is not None:
                                try:
                                    await asyncio.wait_for(shutdown_event.wait(), timeout=30)
                                    # Shutdown event fired.
                                    break
                                except TimeoutError:
                                    pass
                            else:
                                await asyncio.sleep(30)
                            yield ": keepalive\n\n"
                    else:
                        # deliver events; keepalive fires every 30s between events.
                        # Poll every 1s so shutdown_event is checked promptly.
                        keepalive_ticks = 0
                        while shutdown_event is None or not shutdown_event.is_set():
                            try:
                                event_id, payload = await asyncio.wait_for(gen.__anext__(), timeout=1.0)
                                yield f"id: {event_id}\nevent: message\ndata: {json.dumps(payload)}\n\n"
                                keepalive_ticks = 0
                            except TimeoutError:
                                keepalive_ticks += 1
                                # 30s elapsed without an event — send keepalive.
                                if keepalive_ticks >= 30:
                                    yield ": keepalive\n\n"
                                    keepalive_ticks = 0
                            except StopAsyncIteration:
                                # empty or exhausted generator — close stream cleanly.
                                break

                    # Shutdown requested — notify client and close stream.
                    if shutdown_event is not None and shutdown_event.is_set():
                        yield ": server-shutdown\n\n"
                        if gen is not None:
                            await gen.aclose()
                except asyncio.CancelledError:
                    # client disconnected — log session ID, do not crash.
                    logger.info("SSE stream cancelled for session: %s", session_label)
                    if gen is not None:
                        await gen.aclose()
                    raise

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
        """
        if session_store is None:
            return JSONResponse(status_code=404, content={"error": "session_not_found"})
        session_id_hdr = request.headers.get("Mcp-Session-Id")
        if not session_id_hdr:
            return JSONResponse(status_code=404, content={"error": "session_not_found"})
        found = await session_store.get(session_id_hdr)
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
                _elicitation_manager.handle_response(response_id, response_result, session_id=reply_session_id or "")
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
    ) -> tuple[str, str | None] | JSONResponse:
        """Validate Mcp-Session-Id header and resolve session.

        Args:
            request: FastAPI Request object.
            method: JSON-RPC method name, or None.
            lookup: Async callable to look up session data by session ID.
            context: Context label for log messages (e.g. "session_store").
            missing_description: Human-readable description when header is missing.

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

        async def _elicit(message: str, requested_schema: dict) -> dict:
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
            if session_store is not None:
                capabilities["tools"] = {"listChanged": True}
            if resource_registry is not None and resource_registry.has_resources():
                capabilities["resources"] = (
                    {"subscribe": True, "listChanged": True} if session_store is not None else {}
                )
            if prompt_registry is not None and prompt_registry.has_prompts():
                capabilities["prompts"] = {"listChanged": True} if session_store is not None else {}
            if session_store is not None:
                capabilities["logging"] = {}
            return {**result, "capabilities": capabilities}

        if method == "tools/list":
            logger.info("Handling tools/list request")
            excluded = tool_filter(is_oauth_connection) if tool_filter else None
            list_cursor = params.get("cursor") if params else None
            return handle_tools_list(
                registry,
                excluded_tools=excluded,
                cursor=str(list_cursor) if list_cursor is not None else None,
                protocol_version=protocol_version,
            )

        if method == "tools/call":
            logger.info("Handling tools/call request: %s", params.get("name"))
            tool_name = params.get("name") if params else None

            # create OTel span for tools/call when tracer is available.
            # span creation failure must not break request handling.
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
            messages = await prompt_registry.get_prompt(
                str(prompt_name),
                dict(prompt_arguments) if isinstance(prompt_arguments, dict) else {},
            )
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
                    _response_text(json_rpc_error(request_id=request_id, code=-32603, message=f"Internal error: {e}"))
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

        Args:
            request: FastAPI Request object containing headers and body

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
                post_401_headers: dict[str, str] = {"WWW-Authenticate": 'Bearer realm="mcp"'}
                post_401_content: dict[str, object] = {
                    "error": "Authentication required",
                    "error_description": "Bearer token missing or invalid. Re-authenticate.",
                }
                if oauth_resource_metadata is not None:
                    post_base_url = _get_base_url(request)
                    post_rm_url = f"{post_base_url}/.well-known/oauth-protected-resource"
                    post_401_headers["WWW-Authenticate"] = f'Bearer resource_metadata="{post_rm_url}"'
                    post_401_content["resource_metadata"] = post_rm_url
                return JSONResponse(
                    status_code=401,
                    headers=post_401_headers,
                    content=post_401_content,
                )

            # 2. Parse
            raw_body = await request.body()
            parsed = _parse_and_validate(raw_body)
            if isinstance(parsed, Response):
                return parsed
            body, method, request_id, params = parsed

            # 3. Protocol version
            protocol_version = _validate_protocol_version(request.headers.get("MCP-Protocol-Version"))

            # Client replies are matched against the session that issued the request.
            if method is None:
                return _correlate_client_reply(body, request.headers.get("Mcp-Session-Id"))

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
            session_result = await _resolve_session(method, request, is_oauth_connection, body, protocol_version)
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
                message=f"Internal error: {e}",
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
                message=f"Internal error: {e}",
            )

    return router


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
        base_url: str | None = None,
        oauth_resource_metadata: dict[str, object] | None = None,
        rate_limit_dependency: Callable[..., Awaitable[None]] | None = None,
        stateful: bool = False,
        sampling_enabled: bool = False,
        legacy_sse: bool = False,
        enable_telemetry: bool = True,
    ) -> None:
        """Initialize MCPRouter with MCP configuration.

        Creates internal MCPToolRegistry, ResourceRegistry, and PromptRegistry
        instances. Adds all MCP endpoints to the router by calling the internal
        create_mcp_router() factory and including its routes.

        Args:
            auth_validator: Optional callback to validate authentication credentials.
            session_store: Optional SessionStore for stateful SSE mode. Enables
                stateful=True behaviour automatically.
            session_getter: Optional legacy callback to retrieve session data.
            session_creator: Optional legacy callback to create a new session.
            event_subscriber: Optional SSE event source callable.
            tool_filter: Optional per-connection tool filtering callback.
            server_info: Optional server metadata for MCP initialize response.
            base_url: Optional base URL to prevent host header injection.
            oauth_resource_metadata: Optional RFC 9728 PRM fields.
            rate_limit_dependency: Optional rate limiting dependency.
            stateful: If True, enables stateful mode. Requires session_store.
            sampling_enabled: If True, enables sampling. Requires stateful=True.
            legacy_sse: If True, enables legacy SSE transport compatibility mode.
            enable_telemetry: If True, enables telemetry collection (default True).

        Raises:
            ValueError: If stateful=True and session_store is None.
            ValueError: If sampling_enabled=True and stateful is False.
        """
        if stateful and session_store is None:
            raise ValueError("stateful=True requires session_store to be provided.")
        if sampling_enabled and not stateful:
            raise ValueError("sampling_enabled=True requires stateful=True.")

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
            event_subscriber=event_subscriber,
            oauth_resource_metadata=oauth_resource_metadata,
            session_store=session_store,
            stateful=stateful,
            resource_registry=self._resource_registry,
            prompt_registry=self._prompt_registry,
            sampling_enabled=sampling_enabled,
            legacy_sse=legacy_sse,
            enable_telemetry=enable_telemetry,
            shutdown_event=self._shutdown_event,
        )
        # FastAPI blocks include_router when both prefix and route path are
        # empty strings. Since create_mcp_router() registers routes at ""
        # and MCPRouter has no inherent prefix, we extend routes directly.
        # The user-supplied prefix (e.g. prefix="/mcp") is applied later by
        # app.include_router(mcp, prefix="/mcp") as expected.
        self.routes.extend(inner.routes)

    async def shutdown(self) -> None:
        """Signal active SSE streams to close gracefully.

        Sets the internal shutdown event, causing all SSE generator loops to
        exit and yield a ``: server-shutdown`` comment before returning.

        Typical usage inside a FastAPI lifespan handler::

            @asynccontextmanager
            async def lifespan(app: FastAPI):
                yield
                await mcp.shutdown()
        """
        self._shutdown_event.set()

    async def notify_tools_list_changed(self) -> None:
        """Notify all live sessions that the tool list has changed.

        Enqueues a ``notifications/tools/list_changed`` message onto every
        live session's message queue via the configured SessionStore. Each
        call enqueues exactly one notification per session; callers control
        call frequency. Silently does nothing if no session_store was
        configured.

        Example:
            >>> await mcp.notify_tools_list_changed()
        """
        await self._broadcast_list_changed("notifications/tools/list_changed")

    async def notify_resources_list_changed(self) -> None:
        """Notify all live sessions that the resource list has changed.

        Enqueues a ``notifications/resources/list_changed`` message onto
        every live session's message queue via the configured SessionStore.
        Silently does nothing if no session_store was configured.

        Example:
            >>> await mcp.notify_resources_list_changed()
        """
        await self._broadcast_list_changed("notifications/resources/list_changed")

    async def notify_prompts_list_changed(self) -> None:
        """Notify all live sessions that the prompt list has changed.

        Enqueues a ``notifications/prompts/list_changed`` message onto every
        live session's message queue via the configured SessionStore.
        Silently does nothing if no session_store was configured.

        Example:
            >>> await mcp.notify_prompts_list_changed()
        """
        await self._broadcast_list_changed("notifications/prompts/list_changed")

    async def notify_resource_updated(self, uri: str) -> None:
        """Notify subscribed sessions that a resource has been updated.

        Enqueues a ``notifications/resources/updated`` message, including the
        updated ``uri`` in ``params``, onto the message queue of every session
        subscribed to that URI. Sessions that never subscribed to ``uri``
        receive nothing. Silently does nothing if no session_store was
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
    ) -> Callable:
        """Decorator to register an async function as an MCP tool.

        Delegates to the internal MCPToolRegistry.

        Args:
            name: Tool name (defaults to function name)
            description: Tool description (defaults to function docstring)
            input_schema: JSON schema for parameters (auto-generated if not provided)
            annotations: MCP annotations for tool capabilities

        Returns:
            Decorator that returns the original function unchanged

        Raises:
            TypeError: If decorated function is not async

        Example:
            >>> @mcp.tool()
            >>> async def search(query: str) -> str:
            ...     '''Search for items.'''
            ...     return f"results for {query}"
        """
        return self._tool_registry.tool(
            name=name,
            description=description,
            input_schema=input_schema,
            annotations=annotations,
        )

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
    server_info_icons = (server_info or {}).get("icons")
    if server_info_icons:
        try:
            _validate_icons(server_info_icons)
        except ValidationError as e:
            raise MCPError(code=-32602, message=f"Invalid server_info icon: {e}") from e

    from fastapi_mcp_router import __version__  # deferred to avoid circular import

    default_info: dict[str, object] = {"name": "fastapi-mcp-router", "version": __version__}
    return {
        "protocolVersion": protocol_version,
        "capabilities": {"tools": {}},
        "serverInfo": {**default_info, **(server_info or {})},
        # Optional: include sessionId for stateful sessions
        # "sessionId": str(uuid.uuid4())
    }


def handle_tools_list(
    registry: MCPToolRegistry,
    excluded_tools: list[str] | None = None,
    cursor: str | None = None,
    page_size: int = _DEFAULT_PAGE_SIZE,
    protocol_version: str | None = None,
) -> dict[str, object]:
    """
    Handle tools/list request.

    Retrieves all registered tools from the registry and returns them in
    MCP format. Each tool includes name, description, and JSON schema for
    input validation. Optionally filters out tools by name, then paginates
    the remaining tools.

    Args:
        registry: Tool registry containing registered MCP tools
        excluded_tools: Optional list of tool names to exclude from the response.
            If None or empty, all tools are returned.
        cursor: Opaque pagination cursor from a previous page, or None for
            the first page.
        page_size: Maximum number of tools to return in this page.
        protocol_version: Negotiated MCP protocol version string. Controls
            whether icons are emitted on each tool (requires "2025-11-25" or
            later). Defaults to None, which omits icons.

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
    result: dict[str, object] = {"tools": [registry.shape_tool(t, protocol_version) for t in page_raw]}
    if next_cursor is not None:
        result["nextCursor"] = next_cursor
    return result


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
) -> dict[str, object]:
    """
    Handle tools/call request.

    Executes a registered tool with the provided arguments and returns the
    result in MCP format. Handles both successful execution and tool errors.

    For stateful mode with a generator tool (is_generator=True) and an active
    session_store + session_id: the registry returns the raw AsyncGenerator.
    The router collects all yielded dicts synchronously and returns them as a
    list in the POST response body. If the generator raises mid-iteration
    the response contains isError: true with the error message.

    For stateless mode or non-generator tools, behaviour is unchanged.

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
            gating) when not explicitly provided.
        tool_context: Optional ToolContext injected into tools that declare a
            ``ToolContext`` parameter. A detached context is used when None.

    Returns:
        Dictionary containing:
        - content: List of content items (currently single text item)
        - isError: Optional boolean, true if tool execution failed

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
            return {"content": collected}

        # Pass through structured content if tool returned MCP wire format directly
        if isinstance(result, dict) and "structuredContent" in result:
            wire: dict[str, object] = {str(k): v for k, v in result.items()}
            return wire  # Already in correct MCP wire format with structuredContent + content

        # Tool returned one or more content-block model instances directly
        # (e.g. ImageContent, mixed TextContent + ImageContent) — build each
        # block through the shared builder for a consistent wire shape.
        content_blocks = _as_content_blocks(result)
        if content_blocks is not None:
            return {"content": [build_content_block(block, negotiated_version) for block in content_blocks]}

        # Wrap successful result in MCP format
        # Convert dict/list results to JSON string, keep strings as-is
        result_text = json.dumps(result) if not isinstance(result, str) else result

        return {"content": [{"type": "text", "text": result_text}]}

    except ToolError as e:
        # Business logic errors return isError: true
        # This allows LLM to see the error and potentially recover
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
