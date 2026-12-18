"""
MCP (Model Context Protocol) response format types.

This module defines Pydantic models for structuring MCP tool responses.
MCP responses consist of content items (typically text) wrapped in a response
container that indicates success or error status.

The is_error field distinguishes between successful tool execution (is_error=False)
and tool errors (is_error=True). When is_error=True, the error message is included
in the content field so LLMs can see and handle the error appropriately.

Example:
    Success response::

        response = ToolResponse(
            content=[TextContent(text="Operation completed successfully")],
            is_error=False,
        )

    Error response::

        response = ToolResponse(
            content=[TextContent(text="Invalid parameter: id must be numeric")],
            is_error=True,
        )
"""

import base64
import functools
import inspect
import re
import types
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Annotated, Literal, TypedDict, TypeVar
from urllib.parse import unquote, urlsplit
from uuid import UUID

from fastapi import Request
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class ServerIcon(TypedDict, total=False):
    """
    MCP server icon metadata.

    Represents an icon that can be displayed for the MCP server in client UIs.
    Used in the serverInfo.icons array for Claude Custom Connectors.

    Attributes:
        src: URL to the icon resource (required)
        mimeType: MIME type of the icon, e.g. "image/svg+xml" (required)
        sizes: Optional list of available sizes, e.g. ["32x32", "16x16"]
    """

    src: str
    mimeType: str
    sizes: list[str]


class ServerInfo(TypedDict, total=False):
    """
    MCP server metadata for client discovery.

    Provides server identification and branding information returned in the
    MCP ``initialize`` and ``server/discover`` responses. Used by Claude Custom Connectors to display
    server information in the UI.

    Attributes:
        name: Server identifier, typically kebab-case (required)
        version: Semantic version string (required)
        title: Human-readable display name
        description: Server description for UI display
        icons: Array of ServerIcon objects for branding
        websiteUrl: Server website URL
    """

    name: str
    version: str
    title: str
    description: str
    icons: list[ServerIcon]
    websiteUrl: str


class _ContentBlockBase(BaseModel):
    """
    Shared optional fields for MCP content blocks.

    Attributes:
        annotations: Optional spec-defined annotations (audience, priority, ...)
        meta: Optional protocol metadata, carried on the wire as ``_meta``
    """

    model_config = ConfigDict(populate_by_name=True)

    annotations: dict[str, object] | None = None
    meta: dict[str, object] | None = Field(default=None, alias="_meta")


class TextContent(_ContentBlockBase):
    """
    Text content in MCP response.

    Represents a single text content item that can be included in an MCP
    tool response. The type field is always "text" to indicate text content.

    Attributes:
        type: Content type identifier, always "text"
        text: The actual text content

    Example::

        content = TextContent(text="Hello, world!")
        assert content.type == "text"
        assert content.text == "Hello, world!"
    """

    type: Literal["text"] = "text"
    text: str


_ALLOWED_ICON_SCHEMES = ("https://", "data:")

_ALLOWED_ICON_MIME_TYPES = frozenset(
    {
        "image/png",
        "image/jpeg",
        "image/svg+xml",
        "image/webp",
        "image/gif",
        "image/x-icon",
    }
)

# Explicit allowlist of SVG/HTML event-handler attribute names. Using an
# explicit list (rather than the open-ended "\bon\w+\s*=") avoids false
# positives on legitimate attributes/words that merely start with "on"
# (e.g. "data-once=", "data-online=", "data-only="); "\b" alone does not
# guard against those because the preceding "-" already satisfies "\b".
_EVENT_HANDLER_NAMES = (
    "onload",
    "onerror",
    "onclick",
    "onmouseover",
    "onmouseout",
    "onmousedown",
    "onmouseup",
    "onmousemove",
    "onfocus",
    "onblur",
    "onchange",
    "onsubmit",
    "onkeydown",
    "onkeypress",
    "onkeyup",
    "onactivate",
    "onbegin",
    "onend",
    "onrepeat",
    "onanimationstart",
    "onanimationend",
    "onanimationiteration",
    "ontransitionend",
    "ondrag",
    "ondrop",
    "ontoggle",
    "onwheel",
    "onscroll",
    "onresize",
    "onunload",
    "onabort",
    "oncopy",
    "oncut",
    "onpaste",
    "onpointerdown",
    "onbeforeinput",
)

# Matches "<script", "javascript:" URIs, known event-handler attributes,
# "<foreignObject" (embeds arbitrary HTML inside SVG), CSS "expression(...)"
# and "-moz-binding" (legacy IE/Firefox CSS-driven script execution), and
# XML entity/DOCTYPE declarations (billion-laughs / XXE-style expansion
# vectors). Event handlers must sit at an attribute position - immediately
# preceded by whitespace, a tag opener "<", or a quote character - not by an
# arbitrary non-word character like "-" (which would otherwise make
# "data-onload=" match as if it were the real "onload=" handler).
_EVENT_HANDLER_ALTERNATION = "|".join(_EVENT_HANDLER_NAMES)
_EXECUTABLE_CONTENT_PATTERN = re.compile(
    rf"<script|(?:^|[\s<\"'])(?:{_EVENT_HANDLER_ALTERNATION})\s*=|javascript:"
    r"|<foreignObject|expression\(|-moz-binding|<!ENTITY|<!DOCTYPE",
    re.IGNORECASE,
)

_SVG_UNSAFE_MESSAGE = "Icon src contains '<script>' or other executable content, which is rejected for security"
_SVG_UNDECODABLE_BASE64_MESSAGE = (
    "Icon src base64 payload could not be decoded under any supported base64 variant, which is rejected for security"
)


def _decode_base64_variants(payload: str) -> list[str]:
    """Decode a base64 payload trying every base64 alphabet consumers may use.

    Consumers disagree on which base64 alphabet they accept: Python's strict
    decoder rejects the URL-safe "-"/"_" alphabet, while many lenient
    JavaScript/Node base64 decoders accept it. To close that gap, this
    attempts both the standard and URL-safe alphabets (normalizing missing
    "=" padding first) and returns every variant that decodes successfully.

    Returns:
        A list of successfully decoded UTF-8 strings. Empty if the payload
        fails to decode under every known base64 variant.
    """
    padded = payload + "=" * (-len(payload) % 4)
    decoders = (
        lambda p: base64.b64decode(p, validate=False),
        base64.urlsafe_b64decode,
    )
    decoded: list[str] = []
    for decoder in decoders:
        try:
            raw_bytes = decoder(padded)
        except ValueError:
            continue
        decoded.append(raw_bytes.decode("utf-8", errors="replace"))
    return decoded


_BASE64_MEDIA_SUFFIX = re.compile(r";[ ]*base64\Z", re.IGNORECASE)
_ASCII_WHITESPACE = "\t\n\f\r "
_ASCII_WHITESPACE_RUN = re.compile(r"[\t\n\f\r ]+")


def _svg_scan_candidates(v: str) -> list[str]:
    """Build every representation of ``v`` a conformant consumer might render.

    Follows the WHATWG ``data:`` URL parser: the scheme is matched
    case-insensitively, the URL splits at the first ",", and the payload is
    base64 when the media type (ASCII whitespace trimmed) ends in ``;`` plus
    optional spaces plus ``base64``, in any case. Consumers may see the raw
    string, the percent-decoded payload, or the base64-decoded payload (under
    either the standard or URL-safe alphabet, ASCII whitespace removed). This
    returns every representation so a single detector can be run over all of
    them uniformly.

    Raises:
        ValueError: If ``v`` carries a base64 payload that fails to decode
            under every known base64 variant. A legitimate encoder never
            emits an undecodable payload, so this is itself treated as
            suspicious rather than silently falling back to the raw scan.
    """
    candidates = [v]
    if v[:5].lower() != "data:":
        return candidates
    media_type, comma, payload = v[5:].partition(",")
    if not comma:
        return candidates
    decoded_payload = unquote(payload)
    candidates.append(decoded_payload)
    if _BASE64_MEDIA_SUFFIX.search(media_type.strip(_ASCII_WHITESPACE)):
        decoded_variants = _decode_base64_variants(_ASCII_WHITESPACE_RUN.sub("", decoded_payload))
        if not decoded_variants:
            raise ValueError(_SVG_UNDECODABLE_BASE64_MESSAGE)
        candidates.extend(decoded_variants)
    return candidates


class Icon(BaseModel):
    """
    Icon metadata attached to tools, resources, resource templates, and prompts.

    Distinct from ServerIcon (a TypedDict carrying server-wide branding); this
    is a validated Pydantic model used wherever the protocol requires a list
    of per-item icons.

    Executable-content filtering is a best-effort blocklist, not an
    exhaustive sanitizer: it screens out common script/event-handler
    patterns at registration time but is not a substitute for render-time
    defenses. Consumers rendering icon src values (especially inline SVG or
    "data:" payloads) should still enforce a restrictive CSP
    (``script-src 'none'``) and/or sanitize with a library such as
    DOMPurify before rendering.

    Attributes:
        src: Icon source; must use the "https://" or "data:" scheme
        mime_type: Advisory (wire key ``mimeType``) MIME type of the icon, e.g. "image/svg+xml"
        sizes: Optional list of available sizes, e.g. ["32x32", "16x16"]
        theme: Optional color theme the icon is designed for; "light" or "dark"

    Raises:
        ValueError: If src uses a scheme other than "https://" or "data:"
        ValueError: If src (or its decoded "data:" payload) contains
            "<script>", an event-handler attribute (e.g. "onload="), a
            "javascript:" URI, "<foreignObject>", a CSS "expression(...)"
            or "-moz-binding" declaration, an XML entity/DOCTYPE
            declaration, or other executable content — including such
            content hidden inside a base64-encoded "data:" payload,
            regardless of the declared media type
        ValueError: If mime_type is set to a value outside the strict
            image-type allowlist
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    src: str
    mime_type: Annotated[str | None, Field(alias="mimeType")] = None
    sizes: list[str] | None = None
    theme: str | None = None

    @field_validator("src")
    @classmethod
    def _validate_scheme(cls, v: str) -> str:
        if not v.startswith(_ALLOWED_ICON_SCHEMES):
            scheme = v.split(":", 1)[0] if ":" in v else v
            raise ValueError(f"Icon src scheme {scheme!r} is not allowed; only 'https://' and 'data:' are permitted")
        return v

    @field_validator("src")
    @classmethod
    def _validate_executable_content(cls, v: str) -> str:
        for candidate in _svg_scan_candidates(v):
            if _EXECUTABLE_CONTENT_PATTERN.search(candidate):
                raise ValueError(_SVG_UNSAFE_MESSAGE)
        return v

    @field_validator("mime_type")
    @classmethod
    def _validate_mime_type(cls, v: str | None) -> str | None:
        if v is not None and v not in _ALLOWED_ICON_MIME_TYPES:
            raise ValueError(f"Icon mime_type {v!r} is not an allowed image type")
        return v


def require_icon_models(where: str, icons: object) -> list[Icon]:
    """Return icons when it is a list of Icon models.

    Args:
        where: Description of the registered item, used in error messages.
        icons: Value passed as icons.

    Returns:
        A new list holding the same Icon instances.

    Raises:
        ValueError: If icons is not a list, or any entry is not an Icon
            instance (for example a dict).
    """
    if not isinstance(icons, list):
        raise ValueError(f"{where}: icons must be a list of Icon models, got {icons!r}")
    for icon in icons:
        if not isinstance(icon, Icon):
            raise ValueError(
                f"{where}: icons entries must be Icon models, not {type(icon).__name__}. Use Icon(src=...)"
            )
    return list(icons)


_ICONS_MIN_PROTOCOL_VERSION = "2025-11-25"


def icons_supported(protocol_version: str | None) -> bool:
    """
    Return whether the negotiated protocol version supports icon fields.

    Icons were added to the MCP wire protocol in the "2025-11-25" spec
    revision. Callers that shape tools, prompts, resources, or resource
    templates for the wire use this to decide whether to include an
    ``icons`` field, so the version threshold is defined once instead of
    being duplicated at each shaping call site.

    Args:
        protocol_version: Negotiated MCP protocol version string (e.g.
            "2025-11-25"), or None when no version has been negotiated.

    Returns:
        True if protocol_version is not None and is lexicographically
        greater than or equal to "2025-11-25".

    Example:
        >>> icons_supported("2025-11-25")
        True
        >>> icons_supported("2025-06-18")
        False
        >>> icons_supported(None)
        False
    """
    return protocol_version is not None and protocol_version >= _ICONS_MIN_PROTOCOL_VERSION


_STRUCTURED_OUTPUT_MIN_PROTOCOL_VERSION = "2025-06-18"


def structured_output_supported(protocol_version: str | None) -> bool:
    """
    Return whether the negotiated version supports structured tool output.

    ``outputSchema`` and ``structuredContent`` were added in the "2025-06-18"
    spec revision. Earlier versions get text content only.

    Args:
        protocol_version: Negotiated MCP protocol version string, or None when
            no version has been negotiated (treated as supported). This differs
            from ``handle_tools_call``, which defaults to "2025-03-26" and drops
            structuredContent.

    Returns:
        True if protocol_version is None or is greater than or equal to
        "2025-06-18".

    Example:
        >>> structured_output_supported("2025-06-18")
        True
        >>> structured_output_supported("2025-03-26")
        False
        >>> structured_output_supported(None)
        True
    """
    return protocol_version is None or protocol_version >= _STRUCTURED_OUTPUT_MIN_PROTOCOL_VERSION


_ANY_JSON_OUTPUT_MIN_PROTOCOL_VERSION = "2026-07-28"


def any_json_output_supported(protocol_version: str | None) -> bool:
    """
    Return whether the negotiated version allows non-object structured output.

    Specs before "2026-07-28" type ``structuredContent`` as an object and
    ``outputSchema`` as ``type: "object"``. From "2026-07-28" on, both may be
    any JSON value.

    Args:
        protocol_version: Negotiated MCP protocol version string, or None when
            no version has been negotiated.

    Returns:
        True if protocol_version is not None and is greater than or equal to
        "2026-07-28".

    Example:
        >>> any_json_output_supported("2026-07-28")
        True
        >>> any_json_output_supported("2025-11-25")
        False
        >>> any_json_output_supported(None)
        False
    """
    return protocol_version is not None and protocol_version >= _ANY_JSON_OUTPUT_MIN_PROTOCOL_VERSION


class ImageContent(_ContentBlockBase):
    """
    Image content in MCP response.

    Represents a single image content item using a flat base64-encoded data
    string, matching the conformant MCP wire shape.

    Attributes:
        type: Content type identifier, always "image"
        data: Base64-encoded image data
        mime_type: MIME type of the image, e.g. "image/png"
    """

    type: Literal["image"] = "image"
    data: str
    mime_type: Annotated[str, Field(alias="mimeType")]


class AudioContent(_ContentBlockBase):
    """
    Audio content in MCP response.

    Represents a single audio content item using a flat base64-encoded data
    string, matching the conformant MCP wire shape.

    Attributes:
        type: Content type identifier, always "audio"
        data: Base64-encoded audio data
        mime_type: MIME type of the audio, e.g. "audio/mpeg"
    """

    type: Literal["audio"] = "audio"
    data: str
    mime_type: Annotated[str, Field(alias="mimeType")]


class ResourceLinkContent(_ContentBlockBase):
    """
    Resource link content in MCP response.

    Points to a resource without embedding its full content, matching the
    conformant MCP wire shape for resource_link content blocks.

    Attributes:
        type: Content type identifier, always "resource_link"
        uri: URI identifying the linked resource
        name: Resource identifier/name
        title: Optional human-readable display title
        description: Optional resource description
        mime_type: Optional MIME type of the linked resource
        icons: Optional list of Icon objects for the resource
        size: Optional size of the resource in bytes
    """

    type: Literal["resource_link"] = "resource_link"
    uri: str
    name: str
    title: str | None = None
    description: str | None = None
    mime_type: Annotated[str | None, Field(alias="mimeType")] = None
    icons: list[Icon] | None = None
    size: int | None = None


class EmbeddedResourceContents(BaseModel):
    """
    Contents of an embedded resource: exactly one of ``text`` or ``blob``.

    Attributes:
        uri: URI identifying the resource
        mime_type: Optional MIME type of the resource
        text: Text contents (mutually exclusive with ``blob``)
        blob: Base64-encoded binary contents (mutually exclusive with ``text``)
    """

    model_config = ConfigDict(populate_by_name=True)

    uri: str
    mime_type: Annotated[str | None, Field(alias="mimeType")] = None
    text: str | None = None
    blob: str | None = None
    meta: dict[str, object] | None = Field(default=None, alias="_meta")

    @model_validator(mode="after")
    def _require_exactly_one_of_text_or_blob(self) -> "EmbeddedResourceContents":
        if (self.text is None) == (self.blob is None):
            raise ValueError("embedded resource requires exactly one of 'text' or 'blob'")
        return self


class EmbeddedResource(_ContentBlockBase):
    """
    Embedded resource content in MCP response.

    Carries the resource contents inline, matching the conformant MCP wire
    shape for ``resource`` content blocks.

    Attributes:
        type: Content type identifier, always "resource"
        resource: The embedded resource contents (text or blob)
    """

    type: Literal["resource"] = "resource"
    resource: EmbeddedResourceContents


class ToolAnnotations(BaseModel):
    """
    Behavioral hints describing an MCP tool for client UIs.

    Annotations are untrusted hints supplied by tool authors; clients may use
    them to inform UI presentation but must not treat them as security
    guarantees. Unknown keys are rejected.

    Attributes:
        title: Optional human-readable display title for the tool
        readOnlyHint: Optional hint that the tool does not modify state
        destructiveHint: Optional hint that the tool may perform destructive updates
        idempotentHint: Optional hint that repeated calls have no additional effect
        openWorldHint: Optional hint that the tool interacts with an open-world
            (external) environment
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    title: str | None = None
    readOnlyHint: bool | None = None
    destructiveHint: bool | None = None
    idempotentHint: bool | None = None
    openWorldHint: bool | None = None


ContentBlock = Annotated[
    TextContent | ImageContent | AudioContent | ResourceLinkContent | EmbeddedResource,
    Field(discriminator="type"),
]


class ToolResponse(BaseModel):
    """
    MCP tool response format.

    Container for MCP tool execution results. Includes a list of content items
    (typically TextContent) and an error flag to distinguish between successful
    executions and tool errors.

    When is_error=True, the content field contains error messages that are visible
    to the LLM, allowing it to understand what went wrong and potentially retry
    or adjust its approach.

    A tool that returns a ToolResponse sends it as the result: its blocks, plus
    ``isError: true`` when is_error is set. It does not combine with
    ``output_schema``; report errors from a schema tool with ``ToolError``.

    Attributes:
        content: List of content blocks (text, image, audio, resource link, or embedded resource)
        is_error: Whether this response represents an error (default: False)

    Example:
        Success with single content item::

            response = ToolResponse(
                content=[TextContent(text="User created successfully")],
            )

        Success with multiple content items::

            response = ToolResponse(
                content=[
                    TextContent(text="Found 3 matching records:"),
                    TextContent(text="1. Record A"),
                    TextContent(text="2. Record B"),
                    TextContent(text="3. Record C"),
                ],
            )

        Error response::

            response = ToolResponse(
                content=[
                    TextContent(text="Failed to create user: email already exists")
                ],
                is_error=True,
            )
    """

    model_config = ConfigDict(populate_by_name=True)

    content: list[ContentBlock]
    is_error: Annotated[bool, Field(alias="isError")] = False


EventSubscriber = Callable[
    [str, int | None],
    AsyncGenerator[tuple[int, dict]],
]
"""Type alias for SSE event subscriber callables.

A callable that, given a session ID and an optional last-event-ID,
returns an async generator yielding ``(event_id, json_rpc_notification)``
tuples.

Args:
    session_id: MCP session ID for the connected client.
    last_event_id: Value from ``Last-Event-ID`` header, or ``None``.

Returns:
    AsyncGenerator yielding ``(event_id, json_rpc_notification)`` tuples.
"""

ProgressCallback = Callable[[int, int, str | None], Awaitable[None]]
"""Type alias for tool progress reporting callables.

Injected by the registry when ``progress: ProgressCallback`` appears in a
tool handler signature, following the same pattern as ``Request`` and
``BackgroundTasks`` injection.

Args:
    current: Number of units completed so far.
    total: Total number of units to complete.
    message: Optional human-readable status message, or ``None``.

Returns:
    Awaitable that resolves once the progress notification is sent.
"""

CompletionHandler = Callable[[dict, dict], Awaitable[dict]]
"""Type alias for the ``completion/complete`` handler passed to ``MCPRouter``.

Args:
    ref: The ``ref`` object from the request, naming the prompt or resource template.
    argument: The ``argument`` object from the request, with ``name`` and ``value``.

Returns:
    Awaitable resolving to the completion result dict.
"""

F = TypeVar("F", bound=types.FunctionType)
"""Function type variable that lets registration decorators return their input type unchanged."""


def _format_owner(oauth_client_id: object, connection_id: object) -> str | None:
    """Build the owner string from the identity ids.

    When both ids are set they are combined, so callers sharing an OAuth client
    but holding different connections get different owners. The decimal length
    of the client id text prefixes the pair, which keeps the encoding injective
    even when an id contains ``:``.

    Args:
        oauth_client_id: OAuth client id, or None; a falsy value counts as unset.
        connection_id: Connection id, or None; a falsy value counts as unset.

    Returns:
        ``oauth+conn:{n}:{oauth_client_id}:{connection_id}`` with ``n`` the
        length of the client id text when both are set, else ``oauth:{id}``,
        else ``conn:{id}``, else None.
    """
    if oauth_client_id and connection_id:
        client = str(oauth_client_id)
        return f"oauth+conn:{len(client)}:{client}:{connection_id}"
    if oauth_client_id:
        return f"oauth:{oauth_client_id}"
    if connection_id:
        return f"conn:{connection_id}"
    return None


@dataclass
class MCPSessionData:
    """
    MCP session data for tracking active streaming connections.

    Tracks metadata for an active MCP session, including connection association,
    event sequence position, and session creation timestamp.

    Note:
        oauth_client_id and connection_id are stored separately to allow downstream
        code to discriminate between OAuth and API key authentication. Either or
        both may be set; when both are set (an OAuth client acting through a
        connection), the owner combines them.

    Attributes:
        session_id: Unique identifier for the MCP session
        oauth_client_id: UUID of associated OAuth client (for OAuth Bearer auth), or None
        connection_id: UUID of associated connection (for API key auth), or None
        last_event_id: Last event sequence number delivered to this session
        created_at: Timestamp when the session was created

    The caller that owns the session is derived from the two ids (see ``owner``), so a
    callback store only has to persist them; the router rejects other callers' requests.
    """

    session_id: str
    oauth_client_id: UUID | None
    connection_id: UUID | None
    last_event_id: int
    created_at: datetime

    @property
    def owner(self) -> str | None:
        """Identity of the caller that created the session, or None for an anonymous one."""
        return _format_owner(self.oauth_client_id, self.connection_id)


_MIN_REQUEST_STATE_SECRET_BYTES = 32
_DEFAULT_REQUEST_STATE_TTL_SECONDS = 300


@dataclass(frozen=True, kw_only=True)
class StatelessConfig:
    """Settings for stateless (2026-07-28) request handling.

    Attributes:
        request_state_secret: HMAC key signing the requestState returned with
            stateless input_required results. A str is encoded as UTF-8 and a
            bytearray copied; after construction the attribute always reads as
            immutable bytes (or None). The key must be at least 32 bytes. It is
            excluded from equality, hashing, and repr. If None, a random key is generated
            per router and a warning is logged on the first input_required
            result: set an explicit secret when running multiple workers or
            Lambda, where requests of one call may reach different processes.
        request_state_ttl_seconds: Seconds a requestState token stays valid
            (default 300). Tokens are signed, not encrypted, and not single-use,
            so a token can be replayed until it expires.

    Raises:
        ValueError: If the secret is not str, bytes, bytearray, or None, or is
            shorter than 32 bytes; or the TTL is not an int greater than 0.
    """

    request_state_secret: str | bytes | bytearray | None = field(default=None, repr=False, compare=False)
    request_state_ttl_seconds: int = _DEFAULT_REQUEST_STATE_TTL_SECONDS

    def __post_init__(self) -> None:
        """Validate and normalize fields, raising ValueError on bad configuration."""
        secret = self.request_state_secret
        if secret is not None:
            if not isinstance(secret, str | bytes | bytearray):
                raise ValueError("StatelessConfig.request_state_secret must be str, bytes, bytearray, or None.")
            key = secret.encode() if isinstance(secret, str) else bytes(secret)
            if len(key) < _MIN_REQUEST_STATE_SECRET_BYTES:
                raise ValueError(
                    f"StatelessConfig.request_state_secret must be at least {_MIN_REQUEST_STATE_SECRET_BYTES} bytes."
                )
            object.__setattr__(self, "request_state_secret", key)
        ttl = self.request_state_ttl_seconds
        if isinstance(ttl, bool) or not isinstance(ttl, int):
            raise ValueError("StatelessConfig.request_state_ttl_seconds must be an int.")
        if ttl <= 0:
            raise ValueError("StatelessConfig.request_state_ttl_seconds must be greater than 0.")


@dataclass(frozen=True, kw_only=True)
class TelemetryConfig:
    """OpenTelemetry settings.

    Attributes:
        enabled: If True (default), emits OpenTelemetry spans and metrics
            when opentelemetry-api is installed.
        extract_trace_context: If True, `traceparent` and `tracestate`
            in a tools/call `params._meta` become the parent of the tool span
            (default False, since trace context is client-controlled and untrusted).
            Requires `enabled`.
        extract_baggage: If True, `baggage` in `params._meta` is extracted too
            (default False, since it propagates to downstream services).
            Requires `extract_trace_context` and `enabled`.

    Raises:
        ValueError: If a field is not a bool, or `extract_baggage` is True while `extract_trace_context`
            or `enabled` is False,
            or `extract_trace_context` is True while `enabled` is False.
    """

    enabled: bool = True
    extract_trace_context: bool = False
    extract_baggage: bool = False

    def __post_init__(self) -> None:
        """Validate fields, raising ValueError on bad configuration."""
        for name in ("enabled", "extract_trace_context", "extract_baggage"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"TelemetryConfig.{name} must be a bool.")
        if self.extract_baggage and not (self.enabled and self.extract_trace_context):
            raise ValueError(
                "TelemetryConfig.extract_baggage=True requires extract_trace_context=True and enabled=True."
            )
        if self.extract_trace_context and not self.enabled:
            raise ValueError("TelemetryConfig.extract_trace_context=True requires enabled=True.")


def _is_async_callable(value: object) -> bool:
    """Return whether a callable is awaitable-returning by declaration.

    Nested ``functools.partial`` wrappers are unwrapped first. A callable object passes when its
    ``__call__`` is ``async def``.

    Args:
        value: The callable to inspect.

    Returns:
        True for an ``async def`` function or a callable object with an ``async def __call__``.
    """
    target = value
    while isinstance(target, functools.partial):
        target = target.func
    return inspect.iscoroutinefunction(target) or inspect.iscoroutinefunction(type(target).__call__)


def _callable_label(value: object) -> str:
    """Name a callable for an error message without echoing its value."""
    return getattr(value, "__qualname__", type(value).__name__)


# Type alias for authentication validator callback
AuthValidator = Callable[[Request, str | None, str | None], Awaitable[object]]
# Type aliases for session management callbacks
SessionGetter = Callable[[str], Awaitable[MCPSessionData | None]]
SessionCreator = Callable[[UUID | None, UUID | None], Awaitable[str]]
SessionDeleter = Callable[[str], Awaitable[object]]


@dataclass(frozen=True)
class SessionCallbacks:
    """Callback-managed sessions: lookup, creation, and optional deletion.

    Attributes:
        getter: Returns the session data for a session id, or None when unknown.
        creator: Creates a session for the identity and returns its id. The id must belong to a newly
            created session, because the router passes it to deleter when it refuses the session.
        deleter: Deletes a session by id. When set, the router calls it to roll back a
            refused session and to serve DELETE; when None, DELETE answers 405.
    """

    getter: SessionGetter
    creator: SessionCreator
    deleter: SessionDeleter | None = None

    def __post_init__(self) -> None:
        """Reject callbacks that are not callable.

        Raises:
            ValueError: When getter, creator, or a set deleter is not callable or not ``async def``.
        """
        for name in ("getter", "creator", "deleter"):
            value = getattr(self, name)
            if name == "deleter" and value is None:
                continue
            if not callable(value):
                raise ValueError(f"SessionCallbacks.{name} must be callable.")
            if not _is_async_callable(value):
                raise ValueError(
                    f"SessionCallbacks.{name} must be an `async def` callable, got {_callable_label(value)}."
                )


# Type alias for tool filtering callback
# (request) -> excluded_tool_names or None; sync or async
ToolFilter = Callable[[Request], list[str] | Awaitable[list[str] | None] | None]


ScopeReader = Callable[[object], Iterable[str]]
"""Synchronous reader of granted scopes.

Receives ``request.state.auth_context`` and returns the already-expanded set of
scopes granted to the caller.
"""


def _is_scope_char(char: str) -> bool:
    """Return whether a character is allowed in an RFC 6749 scope token."""
    code = ord(char)
    return code == 0x21 or 0x23 <= code <= 0x5B or 0x5D <= code <= 0x7E


def _scope_tokens(value: object, *, what: str) -> tuple[str, ...]:
    """Validate scope tokens and return them de-duplicated in first-seen order.

    Args:
        value: Sequence of scope tokens.
        what: Name of the validated setting, used in error messages.

    Returns:
        Tuple of unique tokens in first-seen order.

    Raises:
        ValueError: If value is not a sequence (a bare str or bytes, set, or mapping), is empty, holds a non-str
            item, or holds a token that is empty or has a character outside
            the RFC 6749 scope-token set (%x21 / %x23-5B / %x5D-7E).
    """
    if isinstance(value, str | bytes) or not isinstance(value, Sequence):
        raise ValueError(f"{what} must be a sequence of scope strings, not {type(value).__name__}")
    items = list(value)
    if not items:
        raise ValueError(f"{what} must not be empty")
    for item in items:
        if not isinstance(item, str):
            raise ValueError(f"{what} items must be str, got {type(item).__name__}")
        if not item or not all(_is_scope_char(char) for char in item):
            raise ValueError(f"{what} has an invalid scope token: {item!r}")
    return tuple(dict.fromkeys(items))


_PRM_WELL_KNOWN = "/.well-known/oauth-protected-resource"


def _is_valid_base_url(value: str) -> bool:
    """Return whether ``value`` is an absolute http(s) URL with a host and no unsafe characters.

    Args:
        value: Configured base_url.

    Returns:
        False for a non-http(s) or scheme-less value, a missing host, an unparsable port, or any
        whitespace, quote, backslash, or control character; True otherwise.
    """
    if any(char.isspace() or char in "\"'\\" or not char.isprintable() for char in value):
        return False
    try:
        parts = urlsplit(value)
        _ = parts.port
        if parts.query or parts.fragment or "?" in value or "#" in value or "@" in parts.netloc:
            return False
        return parts.scheme in ("http", "https") and bool(parts.hostname)
    except ValueError:
        return False


def _resource_metadata_path(resource: object) -> str:
    """Return the well-known PRM path for ``resource``, with the resource path inserted.

    Args:
        resource: The protected resource URL.

    Returns:
        ``/.well-known/oauth-protected-resource`` followed by the resource URL path, or the
        bare suffix when that path is empty or ``/``.

    Raises:
        ValueError: If ``resource`` is not a str holding an absolute http(s) URL with a host
            and no userinfo, query, fragment, dot-segment, empty path segment, whitespace, quote,
            backslash, ``{``, ``}``, ``%``, non-ASCII character, or unparsable port.
    """
    message = (
        "OAuthConfig.resource must be an absolute http(s) URL with a host, no userinfo, query, "
        "fragment, dot or empty path segments, whitespace, quotes, backslash, braces, percent-encoding "
        f"or non-ASCII characters, got {resource!r}."
    )
    if not isinstance(resource, str):
        raise ValueError(message)
    if any(char.isspace() or char in "\"'\\{}%" or not char.isascii() or not char.isprintable() for char in resource):
        raise ValueError(message)
    try:
        parts = urlsplit(resource)
        _ = parts.port
    except ValueError as e:
        raise ValueError(message) from e
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.query
        or parts.fragment
        or "?" in resource
        or "#" in resource
        or "@" in parts.netloc
    ):
        raise ValueError(message)
    path = parts.path
    segments = path.split("/")[1:]
    if any(segment in (".", "..") for segment in segments) or "" in segments[:-1]:
        raise ValueError(message)
    return _PRM_WELL_KNOWN if path in ("", "/") else _PRM_WELL_KNOWN + path


def _check_validator_shape(validator: object, *, label: str) -> None:
    """Raise ValueError unless ``validator`` can be awaited with ``(request, api_key, bearer_token)``.

    Nested ``functools.partial`` wrappers are unwrapped first. A callable object passes when its
    ``__call__`` is ``async def``. Sync functions, async generators, and sync wrappers that return
    awaitables are rejected. Callables without an inspectable signature skip only the arity check.

    Args:
        validator: The candidate validator.
        label: Name of the validated setting, used in error messages.

    Raises:
        ValueError: When the value is not callable, is not an ``async def``, or cannot be called
            positionally with three arguments.
    """
    if not callable(validator):
        raise ValueError(f"{label} must be an async callable, got {type(validator).__name__}.")
    name = _callable_label(validator)
    if not _is_async_callable(validator):
        raise ValueError(f"{label} must be an `async def` (request, api_key, bearer_token) callable, got {name}.")
    try:
        signature = inspect.signature(validator)
    except (TypeError, ValueError):
        return
    try:
        signature.bind(None, None, None)
    except TypeError as e:
        raise ValueError(
            f"{label} is called with (request, api_key, bearer_token) but {name} "
            f"cannot accept three positional arguments: {e}"
        ) from e


@dataclass(frozen=True, kw_only=True)
class AuthConfig:
    """Authentication settings.

    Attributes:
        validator: ``async def`` callable ``(request, api_key, bearer_token)`` that verifies credentials.
        granted_scopes: Synchronous reader of the scopes granted to the caller, given
            ``request.state.auth_context``; None disables scope enforcement.

    Raises:
        ValueError: If validator is not an ``async def`` callable that accepts three positional
            arguments, or granted_scopes is not a synchronous callable.
    """

    validator: AuthValidator
    granted_scopes: ScopeReader | None = None

    def __post_init__(self) -> None:
        """Validate fields, raising ValueError on bad configuration."""
        _check_validator_shape(self.validator, label="AuthConfig.validator")
        reader = self.granted_scopes
        if reader is not None:
            if not callable(reader):
                raise ValueError("AuthConfig.granted_scopes must be callable.")
            if _is_async_callable(reader):
                raise ValueError("AuthConfig.granted_scopes must be a synchronous callable, not an async def.")


@dataclass(frozen=True, kw_only=True)
class OAuthConfig:
    """OAuth protected-resource metadata (RFC 9728) and the 401 challenge URL.

    Attributes:
        base_url: Public origin of this server. The ``resource_metadata`` URL in the 401 challenge is
            ``base_url`` plus the well-known path with the resource path inserted; the Host header is
            never used.
        resource: Protected resource identifier URL.
        authorization_servers: Authorization server issuer URLs; normalized to a tuple.
        scopes_supported: Scope tokens advertised in the metadata and the challenge; normalized to a
            de-duplicated tuple. Empty means no ``scope`` in the challenge.

    Raises:
        ValueError: If base_url or resource is not a valid absolute http(s) URL, authorization_servers
            is not a non-empty sequence of non-empty strings, or scopes_supported holds an invalid token.
    """

    base_url: str
    resource: str
    authorization_servers: Sequence[str]
    scopes_supported: Sequence[str] = ()

    def __post_init__(self) -> None:
        """Validate and normalize fields, raising ValueError on bad configuration."""
        base_url = self.base_url
        if not isinstance(base_url, str) or not _is_valid_base_url(base_url):
            raise ValueError(
                "OAuthConfig.base_url must be an absolute http(s) URL with a host and no whitespace, quotes, "
                f"backslash, control characters, userinfo, query, fragment or invalid port, got {base_url!r}."
            )
        _resource_metadata_path(self.resource)
        servers = self.authorization_servers
        if (
            isinstance(servers, str | bytes)
            or not isinstance(servers, Sequence)
            or not servers
            or not all(isinstance(server, str) and server for server in servers)
        ):
            raise ValueError(
                f"OAuthConfig.authorization_servers must be a non-empty sequence of non-empty strings, got {servers!r}."
            )
        object.__setattr__(self, "authorization_servers", tuple(servers))
        scopes = self.scopes_supported
        if isinstance(scopes, Sequence) and not isinstance(scopes, str | bytes) and not scopes:
            object.__setattr__(self, "scopes_supported", ())
        else:
            object.__setattr__(self, "scopes_supported", _scope_tokens(scopes, what="OAuthConfig.scopes_supported"))


_MCP_HEADER_KEY = "x-mcp-header"
_MCP_HEADER_TYPES = ("string", "integer", "boolean")
# RFC 9110 token: the characters a header field name may contain.
_HTTP_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")

# Keywords whose value is a schema position; every other key (default, examples,
# const, enum, unknown) holds data and is never walked.
_SCHEMA_MAP_KEYWORDS = ("properties", "patternProperties", "$defs", "definitions", "dependentSchemas")
_SCHEMA_LIST_KEYWORDS = ("allOf", "anyOf", "oneOf", "prefixItems", "items")
_SCHEMA_SINGLE_KEYWORDS = (
    "items",
    "not",
    "if",
    "then",
    "else",
    "additionalProperties",
    "additionalItems",
    "contains",
    "propertyNames",
    "unevaluatedItems",
    "unevaluatedProperties",
)


def _pointer_token(token: str | int) -> str:
    return str(token).replace("~", "~0").replace("/", "~1")


def _subschemas(node: dict[str, object]) -> list[tuple[str, str, dict[str, object]]]:
    """List the schema-position children of ``node`` as (keyword, pointer suffix, schema)."""
    found: list[tuple[str, str, dict[str, object]]] = []
    for keyword in _SCHEMA_MAP_KEYWORDS:
        children = node.get(keyword)
        if isinstance(children, dict):
            found.extend(
                (keyword, f"/{keyword}/{_pointer_token(name)}", child)
                for name, child in children.items()
                if isinstance(child, dict)
            )
    for keyword in _SCHEMA_LIST_KEYWORDS:
        children = node.get(keyword)
        if isinstance(children, list):
            found.extend(
                (keyword, f"/{keyword}/{index}", child)
                for index, child in enumerate(children)
                if isinstance(child, dict)
            )
    for keyword in _SCHEMA_SINGLE_KEYWORDS:
        child = node.get(keyword)
        if isinstance(child, dict):
            found.append((keyword, f"/{keyword}", child))
    return found


def _misplaced_header_pointer(node: dict[str, object], pointer: str = "", allowed: bool = False) -> str | None:
    """Return the JSON pointer of the first x-mcp-header annotation outside root -> properties -> name.

    Args:
        node: Schema being walked.
        pointer: JSON pointer of ``node`` from the root schema.
        allowed: Whether ``node`` is a top-level input property.

    Returns:
        The pointer of the first misplaced annotation, or None when there is none.
    """
    if not allowed and _MCP_HEADER_KEY in node:
        return pointer
    for keyword, suffix, child in _subschemas(node):
        found = _misplaced_header_pointer(child, pointer + suffix, allowed=pointer == "" and keyword == "properties")
        if found is not None:
            return found
    return None


def _collect_mcp_headers(tool_name: str, schema: dict[str, object]) -> dict[str, str]:
    """Collect and validate x-mcp-header annotations from a tool input schema.

    Args:
        tool_name: Tool name, used in error messages.
        schema: JSON schema for the tool input.

    Returns:
        Mapping of property name to header name; empty when none are declared.

    Raises:
        ValueError: If an annotation sits anywhere but a top-level input
            property, a header value is not a non-empty string, is not a
            valid HTTP token (RFC 9110 tchar set), duplicates another
            header ignoring case, or annotates a property whose type is not
            string, integer or boolean (an optional ``T | None`` field emits
            ``anyOf`` without ``type`` and is rejected).
    """
    misplaced = _misplaced_header_pointer(schema)
    if misplaced is not None:
        where = misplaced or "the schema root"
        raise ValueError(
            f"Tool {tool_name!r}: {_MCP_HEADER_KEY} is only allowed on a top-level input property; found at {where}"
        )
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return {}

    headers: dict[str, str] = {}
    seen: dict[str, str] = {}
    for prop_name, prop_schema in properties.items():
        if not isinstance(prop_schema, dict) or _MCP_HEADER_KEY not in prop_schema:
            continue
        where = f"Tool {tool_name!r} property {prop_name!r}"
        header = prop_schema[_MCP_HEADER_KEY]
        if not isinstance(header, str) or not header:
            raise ValueError(f"{where}: {_MCP_HEADER_KEY} must be a non-empty string")
        if not _HTTP_TOKEN.fullmatch(header):
            raise ValueError(
                f"{where}: {_MCP_HEADER_KEY} {header!r} must be a valid HTTP token "
                "(letters, digits and !#$%&'*+-.^_`|~ only)"
            )
        if prop_schema.get("type") not in _MCP_HEADER_TYPES:
            raise ValueError(
                f"{where}: {_MCP_HEADER_KEY} requires a string, integer or boolean property; number is not permitted"
            )
        folded = header.lower()
        if folded in seen:
            raise ValueError(f"{where}: duplicate {_MCP_HEADER_KEY} {header!r} (also used by {seen[folded]!r})")
        seen[folded] = prop_name
        headers[prop_name] = header
    return headers
