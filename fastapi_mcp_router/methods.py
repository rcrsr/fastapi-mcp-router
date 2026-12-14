"""
Pure MCP method handlers and the wire shaping they share.

`handle_initialize`, `handle_server_discover`, `handle_tools_list`,
`handle_tools_call`, and `handle_initialized` turn a parsed request into the
result dict the router wraps in a JSON-RPC envelope, together with the
content-block, resource, and pagination shaping they use. Nothing here touches
HTTP, sessions, or streams.
"""

import json
from collections.abc import AsyncGenerator, Collection, Mapping, Sequence
from typing import cast

from fastapi import BackgroundTasks, Request
from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticCustomError

from fastapi_mcp_router._version import __version__
from fastapi_mcp_router.exceptions import INVALID_PARAMS, MCPError, ToolError, _InvalidToolArguments, _jsonable_details
from fastapi_mcp_router.protocol import paginate
from fastapi_mcp_router.registry import (
    ToolRegistry,
    _encode_result,
    _json_text,
    _structured_result,
    _unknown_tool_error,
)
from fastapi_mcp_router.resources import Resource, ResourceTemplate
from fastapi_mcp_router.session_store import SessionStore
from fastapi_mcp_router.stateless import _ALL_PROTOCOL_VERSIONS, _META_SERVER_INFO, _SUPPORTED_PROTOCOL_VERSIONS
from fastapi_mcp_router.types import (
    AudioContent,
    ContentBlock,
    EmbeddedResource,
    Icon,
    ImageContent,
    ResourceLinkContent,
    ServerInfo,
    TextContent,
    ToolResponse,
    any_json_output_supported,
    icons_supported,
    structured_output_supported,
)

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
        shaped["icons"] = [icon.model_dump(mode="json", by_alias=True, exclude_none=True) for icon in resource.icons]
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
        shaped["icons"] = [icon.model_dump(mode="json", by_alias=True, exclude_none=True) for icon in template.icons]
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
        raise MCPError(code=INVALID_PARAMS, message="Invalid params: malformed pagination cursor") from e


_CONTENT_MODEL_BY_TYPE: dict[str, type[BaseModel]] = {
    "text": TextContent,
    "image": ImageContent,
    "audio": AudioContent,
    "resource_link": ResourceLinkContent,
    "resource": EmbeddedResource,
}


def _content_block_type(
    block: ContentBlock | dict[str, object],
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
        code=INVALID_PARAMS,
        message=(
            f"Invalid {content_type} content: '{field_name}' must be a raw base64-encoded string, "
            f"not a {scheme!r} scheme value"
        ),
    )


def build_content_block(
    block: ContentBlock | dict[str, object],
) -> dict[str, object]:
    """Build a single MCP content block for the wire.

    Accepts either a content model instance or an equivalent dict (keyed by a
    ``type`` discriminator: ``"text"``, ``"image"``, ``"audio"``, or
    ``"resource_link"``, or ``"resource"``) and serializes it to the wire shape, omitting unset
    optional fields rather than emitting them as ``null``. ``ImageContent``,
    ``AudioContent``, ``ResourceLinkContent``, and ``EmbeddedResource`` are emitted unconditionally
    regardless of negotiated protocol version; ``handle_tools_call`` turns resource
    links into text blocks for clients below `2025-06-18`, which do not define them.

    Args:
        block: Content model instance or dict with a ``type`` discriminator.

    Returns:
        The wire-shape dict for the block.

    Raises:
        MCPError: If the block's ``type`` is unrecognized, or if an
            image/audio block's ``data`` (or embedded resource's ``blob``)
            carries a URI scheme instead of raw base64.

    Example:
        >>> build_content_block(TextContent(text="hi"))
        {'type': 'text', 'text': 'hi'}
        >>> build_content_block(
        ...     ImageContent(data="aGVsbG8=", mime_type="image/png")
        ... )
        {'type': 'image', 'data': 'aGVsbG8=', 'mimeType': 'image/png'}
    """
    block_type = _content_block_type(block)
    model_cls = _CONTENT_MODEL_BY_TYPE.get(block_type or "")
    if model_cls is None:
        raise MCPError(code=INVALID_PARAMS, message=f"Unknown content block type: {block_type!r}")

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
) -> list[ContentBlock | dict[str, object]] | None:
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
        return [cast("ContentBlock | dict[str, object]", result)]
    if isinstance(result, list) and result and all(_is_content_item(item) for item in result):
        return cast("list[ContentBlock | dict[str, object]]", result)
    return None


def _validate_icons(icons: Sequence[object]) -> None:
    """Validate a sequence of icon dicts against the Icon scheme/MIME allowlist.

    Icons are wire-shaped dicts and must use wire (camelCase) keys such as
    `mimeType`; the snake_case field name `mime_type` is rejected.

    Shared by `MCPRouter` (construction-time `server_info` check)
    and `_merged_server_info` (per-request `server_info` check); each caller
    catches `ValidationError` and re-raises as its own exception type.

    Args:
        icons: Sequence of icon dicts (or Icon-compatible mappings) to
            validate.

    Raises:
        ValidationError: If any icon fails `Icon`'s scheme/MIME validation or
            carries the snake_case `mime_type` key.
    """
    for icon in icons:
        if isinstance(icon, Mapping) and "mime_type" in icon:
            raise ValidationError.from_exception_data(
                "Icon",
                [
                    {
                        "type": PydanticCustomError("mime_type_key", "use the wire key 'mimeType', not 'mime_type'"),
                        "loc": ("mime_type",),
                        "input": icon,
                    }
                ],
            )
        Icon.model_validate(icon)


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
            raise MCPError(code=INVALID_PARAMS, message=f"Invalid server_info icon: {e}") from e

    default_info: dict[str, object] = {"name": "fastapi-mcp-router", "version": __version__}
    return {**default_info, **(server_info or {})}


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
        params: Initialize request parameters. This handler does not read
            them; the router negotiates the version before calling it.
            A non-empty string protocolVersion wins over the
            MCP-Protocol-Version header and is clamped to the highest
            supported legacy version (2025-11-25, 2025-06-18, 2025-03-26;
            unsupported or non-date values answer 2025-03-26). A non-string
            value is rejected with -32602. Otherwise the header decides,
            and a missing header means 2025-03-26.
        protocol_version: The already-negotiated version, echoed back as
            protocolVersion.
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
    registry: ToolRegistry,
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
        >>> registry = ToolRegistry()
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
    raw_tools = registry._get_raw_tools()
    if excluded_tools:
        raw_tools = [t for t in raw_tools if t.name not in excluded_tools]
    page_raw, next_cursor = _paginate_or_raise(raw_tools, cursor, page_size=page_size)
    result: dict[str, object] = {"tools": [registry._shape_tool(t, protocol_version, tasks_enabled) for t in page_raw]}
    if next_cursor is not None:
        result["nextCursor"] = next_cursor
    return result


_ARGUMENT_ERRORS_AS_RESULT_MIN_VERSION = "2025-11-25"
_RESOURCE_LINK_MIN_VERSION = "2025-06-18"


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
    kept as the only output. When the wire dict's "content" is missing or an empty
    list, a text block is built from the dropped value (the string itself, else its
    JSON encoding); any other content, including a non-list value, is returned
    unchanged.
    """
    if "structuredContent" not in wire:
        return wire
    value = wire["structuredContent"]
    if structured_output_supported(protocol_version) and (
        isinstance(value, dict) or any_json_output_supported(protocol_version)
    ):
        return wire
    gated = {key: item for key, item in wire.items() if key != "structuredContent"}
    if "content" not in gated or gated["content"] == []:
        gated["content"] = [{"type": "text", "text": _encode_result(value)[1]}]
    return gated


def _gate_resource_links(wire: dict[str, object], protocol_version: str) -> dict[str, object]:
    """Replace resource_link content blocks with text blocks for versions that lack them.

    Before "2025-06-18" the spec defines no resource_link block, so each one
    becomes a text block whose text is the link's uri; a name, when present,
    precedes the uri as "name: uri". A resource_link block without a string uri,
    other blocks, and other wires are returned unchanged.
    """
    content = wire.get("content")
    if protocol_version >= _RESOURCE_LINK_MIN_VERSION or not isinstance(content, list):
        return wire
    gated: list[object] = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "resource_link" and isinstance(block.get("uri"), str):
            name = block.get("name")
            gated.append({"type": "text", "text": f"{name}: {block['uri']}" if name else block["uri"]})
        else:
            gated.append(block)
    return {**wire, "content": gated}


def _content_blocks_wire(
    blocks: Sequence[ContentBlock | dict[str, object]], is_error: bool = False
) -> dict[str, object]:
    """Build a tools/call result from content-block models, checking it serializes to JSON.

    Args:
        blocks: Content-block model instances to render through the shared builder.
        is_error: Whether to add ``isError: true`` to the result.

    Returns:
        The wire-format result dict; ``isError`` is present only when true.
    """
    wire: dict[str, object] = {"content": [build_content_block(block) for block in blocks]}
    if is_error:
        wire["isError"] = True
    _json_text(wire)
    return wire


async def _tool_result_wire(
    registry: ToolRegistry,
    tool_name: str,
    result: object,
    use_stateful_streaming: bool,
    negotiated_version: str,
) -> dict[str, object]:
    """Convert what a tool handler returned into the tools/call result dict.

    Args:
        registry: Tool registry the tool was called through.
        tool_name: Name of the tool that ran.
        result: Value returned by `ToolRegistry._call_tool`.
        use_stateful_streaming: Whether a generator result is collected for the POST response.
        negotiated_version: Protocol version that gates structuredContent and resource_link content blocks.

    Returns:
        The wire-format result dict. A ``ToolResponse`` becomes its content blocks,
        plus ``isError: true`` only when its ``is_error`` is set.

    Raises:
        MCPError: -32602 when a content block is invalid (e.g. malformed image data).
        ToolError: When a collected generator raises mid-iteration.
        MCPError: -32603 when collected yields do not validate against the tool's output model.
    """
    # Stateful generator: collect all yielded items into a list for the POST response
    if use_stateful_streaming and hasattr(result, "__aiter__"):
        collected = await registry._collect_generator(cast(AsyncGenerator[dict], result), tool_name)
        stateful_tool = registry._get_tool(tool_name)
        if stateful_tool is not None and stateful_tool.output_model is not None:
            return _gate_structured_content(
                _structured_result(collected, stateful_tool.output_model), negotiated_version
            )
        result = collected

    # Pass through structured content if tool returned MCP wire format directly
    if isinstance(result, dict) and "structuredContent" in result:
        supplied = {str(k): v for k, v in result.items()}
        # The registry already converted its own structured wire dict; a
        # tool-supplied dict is converted here, before gating, so a value that
        # would be dropped is still rejected and only JSON-ready data is sent.
        called_tool = registry._get_tool(tool_name)
        if called_tool is None or called_tool.output_model is None:
            supplied = cast(dict[str, object], _encode_result(supplied)[0])
        return _gate_structured_content(supplied, negotiated_version)

    # Tool returned a ToolResponse: its blocks are sent as-is, with isError only when set
    if isinstance(result, ToolResponse):
        return _content_blocks_wire(result.content, result.is_error)

    # Tool returned one or more content-block model instances directly
    # (e.g. ImageContent, mixed TextContent + ImageContent) — build each
    # block through the shared builder for a consistent wire shape.
    content_blocks = _as_content_blocks(result)
    if content_blocks is not None:
        return _content_blocks_wire(content_blocks)

    # Wrap successful result in MCP format; dict/list results become a JSON string, strings stay as-is
    return {"content": [{"type": "text", "text": _encode_result(result)[1]}]}


async def handle_tools_call(
    registry: ToolRegistry,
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
    The router collects all yielded items synchronously (each must be a dict)
    and builds the result as for a returned list: content blocks when every yield is one,
    else a JSON text of the collected list. If the generator raises mid-iteration
    the response contains isError: true with the error message. When the tool
    has an output_schema, the collected list is returned as structuredContent
    with its JSON text as content; a result that is not JSON-serializable
    (including NaN) yields an isError result. A collected list that fails the
    output model raises MCPError -32603 and is never sent.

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
            connection. It decides whether structuredContent is kept (see the
            paragraph above on the default) and whether invalid arguments
            become an isError result (from "2025-11-25") or a -32602 error.
            Content blocks are sent on every version. Defaults to the oldest
            supported version, "2025-03-26", when not explicitly provided.
        tool_context: Optional ToolContext injected into tools that declare a
            ``ToolContext`` parameter. A detached context is used when None.
        excluded_tools: Optional collection of tool names hidden for this
            request. Calling one raises the same error as an unregistered
            tool, and the handler is never invoked.

    Returns:
        Dictionary containing:
        - content: List of content blocks (text, image, audio, resource link, or
          embedded resource); a ToolResponse returns its blocks unchanged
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

        A returned ToolResponse yields {"content": [<its blocks>]}, with
        "isError": true added only when its is_error is true.

        A stateful generator without output_schema returns the same shape as
        a returned value: its content blocks when every yield is one, else one
        text block holding the JSON of the collected list.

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
        MCPError: If the tool has an output_schema and its result, or a
            stateful generator's collected yields, fails that model
            (-32603 Internal error); the result is never sent
        MCPError: If a returned content block, including one in a
            ToolResponse, is invalid (-32602 Invalid params)
        MCPError: Propagated from registry._call_tool for protocol errors

    Example:
        >>> registry = ToolRegistry()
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
        raise MCPError(code=INVALID_PARAMS, message="Missing required parameter: name")

    if not isinstance(arguments, dict):
        raise MCPError(code=INVALID_PARAMS, message="Invalid arguments: must be an object")

    if excluded_tools and tool_name in excluded_tools:
        raise _unknown_tool_error(tool_name)

    # Type narrowing for ty - after isinstance check, arguments is dict[str, object]
    tool_arguments = cast(dict[str, object], arguments)

    # Stateful generator mode: registry returns raw AsyncGenerator for synchronous collection
    use_stateful_streaming = session_store is not None and session_id is not None

    # Call tool - may raise MCPError or ToolError
    try:
        result = await registry._call_tool(
            tool_name,
            tool_arguments,
            request,
            background_tasks,
            stateful=use_stateful_streaming,
            progress_callback=progress_callback,
            sampling_manager=sampling_manager,
            tool_context=tool_context,
        )

        wire = await _tool_result_wire(registry, tool_name, result, use_stateful_streaming, negotiated_version)
        return _gate_resource_links(wire, negotiated_version)

    except ToolError as e:
        # Business logic errors return isError: true so the LLM can see the error and recover;
        # details, when set, follow the message as a second text block holding JSON.
        content: list[dict[str, object]] = [{"type": "text", "text": e.message}]
        payload = _jsonable_details(e)
        if payload is not None:
            content.append({"type": "text", "text": json.dumps(payload["details"])})
        return {"content": content, "isError": True}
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
