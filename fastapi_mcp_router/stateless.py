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
import hashlib
import hmac
import json
import re
import time
from collections.abc import Collection, Mapping
from decimal import Decimal
from typing import cast

from fastapi_mcp_router.exceptions import HEADER_MISMATCH, INVALID_PARAMS, UNSUPPORTED_PROTOCOL_VERSION, MCPError
from fastapi_mcp_router.protocol import decode_request_state
from fastapi_mcp_router.registry import ToolRegistry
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


def _unsupported_version_data(requested: str) -> dict[str, object]:
    """Build the error data of an unsupported-version rejection.

    Args:
        requested: The version the client asked for.

    Returns:
        The `supported` list of every version the server speaks and the `requested` value.
    """
    return {"supported": list(_ALL_PROTOCOL_VERSIONS), "requested": requested}


class _UnsupportedVersionHeader(MCPError):
    """A legacy `MCP-Protocol-Version` header names no supported version; the request gets HTTP 400."""

    def __init__(self, requested: str) -> None:
        super().__init__(
            code=INVALID_PARAMS,
            message=f"Unsupported protocol version: {requested}",
            data=_unsupported_version_data(requested),
        )


def _is_unsupported_legacy_header(header_version: str | None) -> bool:
    """Decide whether a legacy request's MCP-Protocol-Version header is unsupported.

    A missing or empty header means the lowest legacy version and is supported. Callers check stateless
    requests first, so a stateless version never reaches this predicate.

    Args:
        header_version: Raw MCP-Protocol-Version header value, or None.

    Returns:
        True when the header is present and names no supported legacy version.
    """
    return bool(header_version) and header_version not in _SUPPORTED_PROTOCOL_VERSIONS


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


_JSON_NUMBER = re.compile(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE]([+-]?[0-9]+))?")
_MAX_HEADER_EXPONENT = 400
_MAX_SAFE_INTEGER = 2**53 - 1


def _numeric_header_matches(decoded: str, body_value: int | float) -> bool | None:
    """Compare a numeric body value to a header by exact decimal value.

    Args:
        decoded: Decoded header text.
        body_value: Argument value, an int or float (not a bool).

    Returns:
        True or False when the header is a JSON number with a bounded exponent,
        None when the caller should fall back to comparing text.
    """
    match = _JSON_NUMBER.fullmatch(decoded)
    if match is None:
        return None
    exponent_digits = (match.group(1) or "0").lstrip("+-")
    # Check the digit count before int(): a huge exponent string would raise ValueError.
    if len(exponent_digits) > len(str(_MAX_HEADER_EXPONENT)) or int(exponent_digits) > _MAX_HEADER_EXPONENT:
        return None
    # repr() keeps 0.1 equal to the header "0.1"; Decimal(0.1) would be the binary expansion.
    return Decimal(decoded) == Decimal(repr(body_value) if isinstance(body_value, float) else body_value)


# Stateless rejection: (error code, message, error data).
_Rejection = tuple[int, str, dict[str, object] | None]


def _stateless_rejection(
    headers: Mapping[str, str],
    method: str,
    params: object,
    registry: ToolRegistry,
    excluded_tools: Collection[str] | None = None,
    tasks_enabled: bool = False,
) -> _Rejection | None:
    """Validate a stateless request, in the order the protocol defines.

    Checks, first failure wins: protocol version header present; version
    supported; params._meta well formed; header matches _meta version; Mcp-Method
    matches the body; Mcp-Name matches the body (task methods only when the
    router was built with ``tasks=``); Mcp-Param-* match the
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
        tasks_enabled: Whether the router was built with ``tasks=``. When False,
            task methods skip the Mcp-Name check and fall through to the
            routing rejection.

    Returns:
        None when valid, otherwise (error code, message, error data); the
        caller answers with HTTP 400.
    """
    header_version = (headers.get("MCP-Protocol-Version") or "").strip()
    if not header_version:
        return HEADER_MISMATCH, "Missing MCP-Protocol-Version header", None
    return (
        _unsupported_version_rejection(header_version)
        or _meta_rejection(params, header_version)
        or _version_mismatch_rejection(header_version, cast(dict, params))
        or _routing_rejection(headers, method, cast(dict, params), tasks_enabled)
        or _argument_rejection(headers, method, cast(dict, params), registry, excluded_tools)
    )


def _unsupported_version_rejection(header_version: str) -> _Rejection | None:
    """Reject a header version that the stateless path does not serve.

    Args:
        header_version: Trimmed MCP-Protocol-Version header value.

    Returns:
        None when supported, otherwise (error code, message, error data) listing every version the server speaks.
    """
    if header_version in _STATELESS_PROTOCOL_VERSIONS:
        return None
    return (
        UNSUPPORTED_PROTOCOL_VERSION,
        f"Unsupported protocol version: {header_version}",
        _unsupported_version_data(header_version),
    )


def _meta_rejection(params: object, header_version: str) -> _Rejection | None:
    """Check that params carries a well formed _meta with a protocol version and client capabilities.

    Args:
        params: Parsed JSON-RPC params (any JSON value).
        header_version: Trimmed MCP-Protocol-Version header value, named in the messages.

    Returns:
        None when well formed, otherwise (error code, message, error data).
    """
    if not isinstance(params, dict) or not isinstance(params.get("_meta"), dict):
        return (
            INVALID_PARAMS,
            f"Invalid params: _meta is required on protocol version {header_version} and must carry "
            f"{_META_PROTOCOL_VERSION} and {_META_CLIENT_CAPABILITIES}",
            None,
        )
    meta = params["_meta"]
    meta_version = meta.get(_META_PROTOCOL_VERSION)
    if not isinstance(meta_version, str) or not meta_version:
        return (
            INVALID_PARAMS,
            f"Invalid params: _meta {_META_PROTOCOL_VERSION} is required on protocol version {header_version}",
            None,
        )
    if not isinstance(meta.get(_META_CLIENT_CAPABILITIES), dict):
        return (
            INVALID_PARAMS,
            f"Invalid params: _meta {_META_CLIENT_CAPABILITIES} is required on protocol version {header_version}",
            None,
        )
    return None


def _version_mismatch_rejection(header_version: str, params: dict) -> _Rejection | None:
    """Check the header version against the _meta version.

    Args:
        header_version: Trimmed MCP-Protocol-Version header value.
        params: Params whose _meta passed `_meta_rejection`.

    Returns:
        None when the versions agree, otherwise (error code, message, error data).
    """
    meta_version = params["_meta"][_META_PROTOCOL_VERSION]
    if header_version != meta_version:
        return (
            HEADER_MISMATCH,
            f"MCP-Protocol-Version header {header_version!r} does not match _meta protocolVersion {meta_version!r}",
            None,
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
        return HEADER_MISMATCH, f"Mcp-Method header {method_header!r} does not match method {method!r}", None

    skip_name_check = method in _TASK_METHODS and not tasks_enabled
    name_key = None if skip_name_check else _MCP_NAME_PARAM.get(method)
    expected_name = params.get(name_key) if name_key is not None else None
    if isinstance(expected_name, str):
        name_header = (headers.get("Mcp-Name") or "").strip()
        decoded = _decode_header_value(name_header)
        if decoded is None:
            return HEADER_MISMATCH, "Mcp-Name header has a malformed base64 value", None
        if decoded != expected_name:
            return (
                HEADER_MISMATCH,
                f"Mcp-Name header {name_header!r} does not match {name_key} {expected_name!r}",
                None,
            )
    return None


def _argument_rejection(
    headers: Mapping[str, str],
    method: str,
    params: dict,
    registry: ToolRegistry,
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
            return HEADER_MISMATCH, mismatch, None

    meta = params["_meta"]
    if _META_LOG_LEVEL in meta:
        try:
            _normalise_log_level(meta[_META_LOG_LEVEL])
        except MCPError as e:
            return INVALID_PARAMS, e.message, None
    return None


def _header_value_problem(decoded: str, body_value: object, prop: str, full_name: str) -> str | None:
    """Describe how a decoded header disagrees with the body value, or None when they agree.

    Numbers (not bools) compare by exact decimal value so 42.0 equals 42 and large
    values keep every digit; an integer or integral float beyond +/-(2^53-1) cannot be
    mirrored faithfully and is always a mismatch. Everything else compares as text.
    """
    is_number = isinstance(body_value, int | float) and not isinstance(body_value, bool)
    # is_integer() is False for inf and nan, which fall through to the exact comparison and mismatch.
    integral = isinstance(body_value, int) or (isinstance(body_value, float) and body_value.is_integer())
    if is_number and integral and abs(body_value) > _MAX_SAFE_INTEGER:
        return f"argument {prop!r} is outside the safe integer range +/-{_MAX_SAFE_INTEGER}"
    numeric = (
        _numeric_header_matches(decoded, body_value) if isinstance(body_value, int | float) and is_number else None
    )
    matches = numeric if numeric is not None else decoded == _param_header_text(body_value)
    return None if matches else f"{full_name} header does not match argument {prop!r}"


def _param_header_mismatch(
    headers: Mapping[str, str],
    params: dict,
    registry: ToolRegistry,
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
    tool = registry._get_tool(name) if isinstance(name, str) else None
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
        problem = _header_value_problem(decoded, body_value, prop, full_name)
        if problem is not None:
            return problem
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
            code=INVALID_PARAMS,
            message=f"Unsupported protocol version: {requested}",
            data={
                "supported": list(_ALL_PROTOCOL_VERSIONS),
                "requested": requested,
            },
        )
    eligible = [version for version in _SUPPORTED_PROTOCOL_VERSIONS if version <= requested]
    if not eligible:
        raise MCPError(
            code=INVALID_PARAMS,
            message=f"Unsupported protocol version: {requested}",
            data={
                "supported": list(_ALL_PROTOCOL_VERSIONS),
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
        raise MCPError(code=INVALID_PARAMS, message=_INVALID_REQUEST_STATE)
    try:
        payload = decode_request_state(token, secret)
    except ValueError as e:
        raise MCPError(code=INVALID_PARAMS, message=_INVALID_REQUEST_STATE) from e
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
        raise MCPError(code=INVALID_PARAMS, message=_INVALID_REQUEST_STATE)
    return cast("dict[str, dict[str, object]]", answers), cast("dict[str, str]", pending)
