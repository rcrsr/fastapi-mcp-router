"""
Stateless 2026-07-28 request handling and protocol version negotiation.

Requests naming protocol version `2026-07-28` or later carry the version, the
client capabilities, and routing headers with every request. This module holds
what decides whether a request is stateless, validates it in the order the
protocol defines, negotiates the legacy protocol version, and signs and reads
the `requestState` tokens used to retry a handler with client answers.
"""

import base64
import binascii
import copy
import hashlib
import hmac
import json
import re
import time
from collections.abc import Collection, Mapping
from typing import TypedDict, cast

from fastapi_mcp_router.exceptions import _HEADER_MISMATCH, _UNSUPPORTED_PROTOCOL_VERSION, MCPError
from fastapi_mcp_router.protocol import decode_request_state
from fastapi_mcp_router.registry import MCPToolRegistry
from fastapi_mcp_router.session import _normalise_log_level

# Longest requestState accepted or issued, checked before any decoding.
_MAX_REQUEST_STATE_CHARS = 64 * 1024


_REQUEST_STATE_VERSION = 2


_INVALID_REQUEST_STATE = "Invalid or expired requestState"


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


# Methods whose params name the target; the value must match the Mcp-Name header.
_MCP_NAME_PARAM: dict[str, str] = {
    "tools/call": "name",
    "prompts/get": "name",
    "resources/read": "uri",
    "tasks/get": "taskId",
    "tasks/update": "taskId",
    "tasks/cancel": "taskId",
}


_TASK_METHODS = ("tasks/get", "tasks/update", "tasks/cancel")


_DATE_SHAPE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")


_BASE64_HEADER_PREFIX = "=?base64?"


_BASE64_HEADER_SUFFIX = "?="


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


def _decode_header_value(value: str) -> str | None:
    """Decode an Mcp-Name or Mcp-Param-* header value, unwrapping the base64 form.

    A value is a wrapper only when it starts with the prefix, ends with the
    suffix, and is long enough to hold both; any other value is returned as is.

    Args:
        value: Trimmed header value.

    Returns:
        The decoded text, or None when a base64 wrapper is malformed (bad
        characters, bad padding, or non-UTF-8 content).
    """
    is_wrapper = (
        value.startswith(_BASE64_HEADER_PREFIX)
        and value.endswith(_BASE64_HEADER_SUFFIX)
        and len(value) >= len(_BASE64_HEADER_PREFIX) + len(_BASE64_HEADER_SUFFIX)
    )
    if not is_wrapper:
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


class ToolCallRequest(TypedDict):
    """Keyword arguments for ``client.post(path, **request)`` built by `tool_call_request`."""

    json: dict[str, object]
    headers: dict[str, str]


def tool_call_request(
    name: str,
    arguments: Mapping[str, object] | None = None,
    *,
    protocol_version: str = "2026-07-28",
    client_capabilities: Mapping[str, object] | None = None,
) -> ToolCallRequest:
    """Build the JSON body and headers of a ``tools/call`` request for tests.

    On 2026-07-28 the protocol version and client capabilities travel in
    ``params._meta`` and the routing headers (MCP-Protocol-Version, Mcp-Method,
    Mcp-Name) are set; the name is base64-wrapped in Mcp-Name when it has a
    character outside printable ASCII (0x20-0x7E), has leading or trailing
    whitespace, or starts with ``=?base64?`` and ends with ``?=``. On a legacy version only the
    MCP-Protocol-Version header is set, giving a stateless legacy request with
    no initialize and no session. Credentials and Mcp-Param-* headers are the
    caller's to add to the returned ``headers``.

    Args:
        name: Tool name.
        arguments: Tool arguments; defaults to an empty object.
        protocol_version: One of the versions this server speaks.
        client_capabilities: Capabilities to declare in ``_meta``; 2026-07-28 only.

    Returns:
        Fresh ``json`` and ``headers`` dicts, to pass as ``client.post(path, **request)``.

    Raises:
        ValueError: If ``protocol_version`` is not supported, or
            ``client_capabilities`` is given with a legacy version.
    """
    if protocol_version not in _ALL_PROTOCOL_VERSIONS:
        supported = ", ".join(_ALL_PROTOCOL_VERSIONS)
        raise ValueError(f"Unsupported protocol_version {protocol_version!r}; supported: {supported}")
    params: dict[str, object] = {"name": name, "arguments": copy.deepcopy(dict(arguments or {}))}
    headers = {"MCP-Protocol-Version": protocol_version}
    if protocol_version in _STATELESS_PROTOCOL_VERSIONS:
        params["_meta"] = {
            _META_PROTOCOL_VERSION: protocol_version,
            _META_CLIENT_CAPABILITIES: copy.deepcopy(dict(client_capabilities or {})),
        }
        needs_wrap = (
            not all(" " <= char <= "~" for char in name)
            or name != name.strip()
            or (name.startswith(_BASE64_HEADER_PREFIX) and name.endswith(_BASE64_HEADER_SUFFIX))
        )
        encoded = base64.b64encode(name.encode("utf-8")).decode("ascii")
        headers["Mcp-Method"] = "tools/call"
        headers["Mcp-Name"] = f"{_BASE64_HEADER_PREFIX}{encoded}{_BASE64_HEADER_SUFFIX}" if needs_wrap else name
    elif client_capabilities is not None:
        raise ValueError(f"client_capabilities needs a stateless protocol_version, not {protocol_version!r}")
    return {"json": {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}, "headers": headers}


# Stateless rejection: (error code, message, error data).
_Rejection = tuple[int, str, dict[str, object] | None]


def _stateless_rejection(
    headers: Mapping[str, str],
    method: str,
    params: object,
    registry: MCPToolRegistry,
    excluded_tools: Collection[str] | None = None,
    tasks_enabled: bool = False,
) -> _Rejection | None:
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
        excluded_tools: Tool names ``tool_filter`` hid for this request. An excluded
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
    return (
        _meta_rejection(params)
        or _version_rejection(header_version, cast(dict, params))
        or _routing_rejection(headers, method, cast(dict, params), tasks_enabled)
        or _argument_rejection(headers, method, cast(dict, params), registry, excluded_tools)
    )


def _meta_rejection(params: object) -> _Rejection | None:
    """Check that params carries a well formed _meta with a protocol version and client capabilities.

    Args:
        params: Parsed JSON-RPC params (any JSON value).

    Returns:
        None when well formed, otherwise (error code, message, error data).
    """
    if not isinstance(params, dict) or not isinstance(params.get("_meta"), dict):
        return -32602, "Invalid params: _meta is required", None
    meta = params["_meta"]
    meta_version = meta.get(_META_PROTOCOL_VERSION)
    if not isinstance(meta_version, str) or not meta_version:
        return -32602, f"Invalid params: _meta {_META_PROTOCOL_VERSION} is required", None
    if not isinstance(meta.get(_META_CLIENT_CAPABILITIES), dict):
        return -32602, f"Invalid params: _meta {_META_CLIENT_CAPABILITIES} is required", None
    return None


def _version_rejection(header_version: str, params: dict) -> _Rejection | None:
    """Check the header version against the _meta version and the supported stateless versions.

    Args:
        header_version: Trimmed MCP-Protocol-Version header value.
        params: Params whose _meta passed `_meta_rejection`.

    Returns:
        None when the versions agree and are supported, otherwise (error code, message, error data).
    """
    meta_version = params["_meta"][_META_PROTOCOL_VERSION]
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
    return None


def _routing_rejection(headers: Mapping[str, str], method: str, params: dict, tasks_enabled: bool) -> _Rejection | None:
    """Check the Mcp-Method and Mcp-Name headers against the body.

    Args:
        headers: Request headers (case-insensitive lookup).
        method: JSON-RPC method from the body.
        params: Parsed params.
        tasks_enabled: Whether task methods take part in the Mcp-Name check.

    Returns:
        None when the headers match, otherwise (error code, message, error data).
    """
    method_header = (headers.get("Mcp-Method") or "").strip()
    if method_header != method:
        return _HEADER_MISMATCH, f"Mcp-Method header {method_header!r} does not match method {method!r}", None

    skip_name_check = method in _TASK_METHODS and not tasks_enabled
    name_key = None if skip_name_check else _MCP_NAME_PARAM.get(method)
    expected_name = params.get(name_key) if name_key is not None else None
    if isinstance(expected_name, str):
        name_header = (headers.get("Mcp-Name") or "").strip()
        decoded = _decode_header_value(name_header)
        if decoded is None:
            return _HEADER_MISMATCH, "Mcp-Name header has a malformed base64 value", None
        if decoded != expected_name:
            return (
                _HEADER_MISMATCH,
                f"Mcp-Name header {name_header!r} does not match {name_key} {expected_name!r}",
                None,
            )
    return None


def _argument_rejection(
    headers: Mapping[str, str],
    method: str,
    params: dict,
    registry: MCPToolRegistry,
    excluded_tools: Collection[str] | None,
) -> _Rejection | None:
    """Check the Mcp-Param-* headers and the _meta log level.

    Args:
        headers: Request headers (case-insensitive lookup).
        method: JSON-RPC method from the body.
        params: Parsed params.
        registry: Tool registry, used to find x-mcp-header mappings.
        excluded_tools: Tool names ``tool_filter`` hid for this request.

    Returns:
        None when valid, otherwise (error code, message, error data).
    """
    if method == "tools/call":
        mismatch = _param_header_mismatch(headers, params, registry, excluded_tools)
        if mismatch is not None:
            return _HEADER_MISMATCH, mismatch, None

    meta = params["_meta"]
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
        excluded_tools: Tool names ``tool_filter`` hid for this request; an excluded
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
        decoded = _decode_header_value(raw.strip())
        if decoded is None:
            return f"{full_name} header has a malformed base64 value"
        if decoded != _param_header_text(body_value):
            return f"{full_name} header does not match argument {prop!r}"
    return None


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
