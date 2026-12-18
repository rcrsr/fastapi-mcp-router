"""
JSON-RPC 2.0 response formatting utilities for MCP protocol.

This module provides helper functions to create JSON-RPC 2.0 compliant response
messages. JSON-RPC 2.0 is a stateless, light-weight remote procedure call (RPC)
protocol that uses JSON as data format.

Key protocol rules:
- All responses include "jsonrpc": "2.0" field
- Successful responses include "result" field
- Error responses include "error" object with "code" and "message"
- Both success and error responses use HTTP 200 status code
  (errors are at JSON-RPC protocol level, not HTTP transport level)

Also holds the wire-id predicate (`_is_wire_id`, a JSON-RPC id or progress
token), the request-body nesting check (`_nests_too_deep`), the pagination
cursor helpers (`encode_cursor`, `decode_cursor`, `paginate`), and the signed
requestState helpers (`encode_request_state`, `decode_request_state`).
"""

import base64
import hashlib
import hmac
import json

from fastapi.responses import JSONResponse

_CURSOR_BYTE_LENGTH = 8
_REQUEST_STATE_PREFIX = "v1."
# Most container levels a request body may nest, the body itself included. The parser's own limit varies by
# CPython version (about 1000 on 3.11, 65000 on 3.14) and can exceed what json.dumps and repr accept.
_MAX_JSON_DEPTH = 500


def _nests_too_deep(raw_body: bytes, body: object) -> bool:
    """Report whether a parsed request body nests past ``_MAX_JSON_DEPTH`` container levels.

    Walks the body one level at a time, without recursion. A body with too few opening
    brackets to reach the limit skips the walk.

    Args:
        raw_body: The bytes ``body`` was parsed from.
        body: The parsed JSON value.

    Returns:
        True when some value sits inside more than ``_MAX_JSON_DEPTH`` containers.
    """
    if raw_body.count(b"{") + raw_body.count(b"[") <= _MAX_JSON_DEPTH:
        return False
    level: list[object] = [body]
    for _ in range(_MAX_JSON_DEPTH + 1):
        children: list[object] = []
        nested = False
        for value in level:
            if isinstance(value, dict):
                children.extend(value.values())
                nested = True
            elif isinstance(value, list):
                children.extend(value)
                nested = True
        if not nested:
            return False
        level = children
    return True


def encode_cursor(offset: int) -> str:
    """
    Encode an integer offset as an opaque base64 pagination cursor.

    The offset is packed into fixed-width big-endian bytes before base64
    encoding, so decoding the token yields raw binary data rather than the
    ASCII digits of the offset. Clients must treat the returned string as an
    opaque token and never attempt to interpret its contents.

    Exported as part of the public API so consumer test suites can construct
    a cursor for a known offset (e.g. to assert pagination behavior) without
    depending on a prior response. It is not intended for interpreting a
    cursor a real client sent back; ``decode_cursor`` does that job and is
    kept internal (absent from ``__all__``) for that reason.

    Args:
        offset: Zero-based index into the paginated list.

    Returns:
        URL-safe base64-encoded opaque cursor string.

    Raises:
        ValueError: If offset is negative.

    Example:
        >>> encode_cursor(0)
        'AAAAAAAAAAA='
    """
    if offset < 0:
        raise ValueError("offset must be non-negative")
    offset_bytes = offset.to_bytes(_CURSOR_BYTE_LENGTH, byteorder="big", signed=False)
    return base64.urlsafe_b64encode(offset_bytes).decode("ascii")


def decode_cursor(cursor: str) -> int:
    """
    Decode an opaque pagination cursor back to an integer offset.

    Internal use only: the returned offset MUST NOT be surfaced to the
    client. Callers that receive a client-supplied cursor should catch the
    raised error and map it to a protocol-level invalid-params response
    without echoing the decoded value.

    Args:
        cursor: Opaque cursor string previously returned by encode_cursor.

    Returns:
        Zero-based offset encoded in the cursor.

    Raises:
        ValueError: If the cursor is not the exact output of ``encode_cursor``.

    Example:
        >>> decode_cursor(encode_cursor(5))
        5
    """
    try:
        offset_bytes = base64.urlsafe_b64decode(cursor.encode("ascii"))
    except ValueError as e:
        raise ValueError("Malformed pagination cursor") from e

    if len(offset_bytes) != _CURSOR_BYTE_LENGTH:
        raise ValueError("Malformed pagination cursor")

    offset = int.from_bytes(offset_bytes, byteorder="big", signed=False)
    if encode_cursor(offset) != cursor:
        raise ValueError("Malformed pagination cursor")
    return offset


def paginate(
    items: list,
    cursor: str | None,
    page_size: int = 100,
) -> tuple[list, str | None]:
    """
    Return a page of items and the cursor for the next page.

    Cursors are non-stable across list mutations: if the underlying list
    changes between calls, the returned page may repeat or skip items, but
    pagination never raises because of such mutations.

    Args:
        items: Full list to paginate.
        cursor: Opaque cursor from a previous call, or None for the first
            page.
        page_size: Maximum number of items to return in this page. Defaults
            to 100; configurable per call site.

    Returns:
        Tuple of (page_slice, next_cursor). next_cursor is None when this
        page reaches the end of items.

    Raises:
        ValueError: If cursor is not None and is malformed or undecodable, or
            if page_size is not positive.

    Example:
        >>> page, next_cursor = paginate(["a", "b", "c"], None, page_size=2)
        >>> page
        ['a', 'b']
        >>> next_cursor is None
        False
    """
    if page_size <= 0:
        raise ValueError("page_size must be positive")
    offset = decode_cursor(cursor) if cursor is not None else 0
    page = items[offset : offset + page_size]
    next_offset = offset + len(page)
    next_cursor = encode_cursor(next_offset) if next_offset < len(items) else None
    return page, next_cursor


def json_rpc_response(request_id: object, result: dict[str, object]) -> JSONResponse:
    """
    Create JSON-RPC 2.0 success response.

    Formats a successful JSON-RPC response according to the JSON-RPC 2.0
    specification. The response includes the protocol version, request ID,
    and result data.

    Args:
        request_id: Request identifier from original JSON-RPC request. Can be
            string, number, or null. Used to match responses with requests.
        result: Result data to return. Must be a dictionary containing the
            method's return value.

    Returns:
        FastAPI JSONResponse with status 200 and JSON-RPC formatted body.

    Examples:
        >>> response = json_rpc_response("req-123", {"status": "success"})
        >>> # Returns JSONResponse with body:
        >>> # {
        >>> #   "jsonrpc": "2.0",
        >>> #   "id": "req-123",
        >>> #   "result": {"status": "success"}
        >>> # }

        >>> response = json_rpc_response(42, {"tools": [], "count": 0})
        >>> # Returns JSONResponse with body:
        >>> # {
        >>> #   "jsonrpc": "2.0",
        >>> #   "id": 42,
        >>> #   "result": {"tools": [], "count": 0}
        >>> # }
    """
    return JSONResponse(
        content={
            "jsonrpc": "2.0",
            "id": request_id,
            "result": result,
        }
    )


def json_rpc_error(
    request_id: object,
    code: int,
    message: str,
    data: dict[str, object] | None = None,
    status_code: int = 200,
    *,
    include_id: bool = True,
) -> JSONResponse:
    """
    Create JSON-RPC 2.0 error response.

    Formats an error response according to the JSON-RPC 2.0 specification.
    The response uses HTTP 200 status code by default because the error is at
    the JSON-RPC protocol level, not the HTTP transport level. Callers may
    override the status for transport-level rejections.

    Args:
        request_id: Request identifier from original JSON-RPC request. Can be
            string, number, or null.
        code: Error code integer. Standard JSON-RPC error codes:
            -32700: Parse error (invalid JSON)
            -32600: Invalid request (malformed JSON-RPC)
            -32601: Method not found
            -32602: Invalid params
            -32603: Internal error
            -32020 to -32099: Reserved for protocol-defined errors
            -32000 to -32019: Server error (implementation defined)
        message: Human-readable error description string.
        data: Optional additional error information. Only included in response
            if not None. Can contain debug details, stack traces, etc.
        status_code: HTTP status code for the response (default 200).
        include_id: When False the body has no ``id`` member, as for a notification
            or client reply that has no id to echo (default True).

    Returns:
        FastAPI JSONResponse with the given status (default 200) and JSON-RPC formatted error body.

    Examples:
        >>> response = json_rpc_error("req-123", -32601, "Method not found")
        >>> # Returns JSONResponse with status 200 and body:
        >>> # {
        >>> #   "jsonrpc": "2.0",
        >>> #   "id": "req-123",
        >>> #   "error": {
        >>> #     "code": -32601,
        >>> #     "message": "Method not found"
        >>> #   }
        >>> # }

        >>> response = json_rpc_error(
        ...     42,
        ...     -32602,
        ...     "Invalid params",
        ...     {"expected": "string", "received": "number"}
        ... )
        >>> # Returns JSONResponse with status 200 and body:
        >>> # {
        >>> #   "jsonrpc": "2.0",
        >>> #   "id": 42,
        >>> #   "error": {
        >>> #     "code": -32602,
        >>> #     "message": "Invalid params",
        >>> #     "data": {"expected": "string", "received": "number"}
        >>> #   }
        >>> # }
    """
    error: dict[str, int | str | dict[str, object]] = {
        "code": code,
        "message": message,
    }
    if data is not None:
        error["data"] = data

    content: dict[str, object] = {"jsonrpc": "2.0"}
    if include_id:
        content["id"] = request_id
    content["error"] = error
    return JSONResponse(status_code=status_code, content=content)


def _require_wire_json(value: object) -> None:
    """Raise unless ``value`` encodes to strict JSON in UTF-8, as a JSON response renders it.

    Raises:
        TypeError: If it holds a value JSON cannot encode.
        ValueError: If it holds NaN, infinity, a circular reference, or a lone surrogate.
    """
    json.dumps(value, allow_nan=False, ensure_ascii=False).encode()


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(text: str) -> bytes:
    if not text.isascii():
        raise ValueError("Invalid requestState encoding")
    try:
        return base64.b64decode(text.replace("-", "+").replace("_", "/") + "=" * (-len(text) % 4), validate=True)
    except ValueError as e:
        raise ValueError("Invalid requestState encoding") from e


def _sign(signing_input: str, secret: bytes) -> bytes:
    return hmac.new(secret, signing_input.encode("ascii"), hashlib.sha256).digest()


def encode_request_state(payload: dict[str, object], secret: bytes) -> str:
    """Encode and sign a requestState token.

    The token is ``"v1." + b64url(payload) + "." + b64url(HMAC-SHA256)``,
    unpadded. The MAC covers the version prefix and the encoded payload.

    Args:
        payload: JSON-serialisable state object.
        secret: HMAC key.

    Returns:
        The opaque token string.
    """
    body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    signing_input = f"{_REQUEST_STATE_PREFIX}{_b64url_encode(body)}"
    return f"{signing_input}.{_b64url_encode(_sign(signing_input, secret))}"


def decode_request_state(token: str, secret: bytes) -> dict[str, object]:
    """Verify a requestState token and return its payload.

    The MAC is verified before the payload is parsed as JSON. Binding and
    expiry checks are the caller's responsibility.

    Args:
        token: Token produced by ``encode_request_state``.
        secret: HMAC key.

    Returns:
        The decoded payload object.

    Raises:
        ValueError: If the prefix, encoding, or MAC is invalid, or the payload
            is not a JSON object.
    """
    if not token.startswith(_REQUEST_STATE_PREFIX):
        raise ValueError("Invalid requestState prefix")
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Invalid requestState format")
    signing_input = f"{parts[0]}.{parts[1]}"
    mac = _b64url_decode(parts[2])
    if not hmac.compare_digest(mac, _sign(signing_input, secret)):
        raise ValueError("Invalid requestState signature")
    try:
        payload = json.loads(_b64url_decode(parts[1]))
    except json.JSONDecodeError as e:
        raise ValueError("Invalid requestState payload") from e
    if not isinstance(payload, dict):
        raise ValueError("requestState payload must be an object")
    return payload


def _is_wire_id(value: object) -> bool:
    """Return True for a JSON-RPC id or progress token: a str or a non-bool int."""
    return isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))
