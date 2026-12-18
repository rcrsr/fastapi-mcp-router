"""
Unit tests for JSON-RPC 2.0 protocol response formatting.

Tests the json_rpc_response and json_rpc_error helper functions to ensure
compliance with JSON-RPC 2.0 specification.
"""

import base64
import hashlib
import hmac
import json
from collections.abc import Callable

import pytest

from fastapi_mcp_router import protocol
from fastapi_mcp_router.protocol import (
    _require_wire_json,
    decode_cursor,
    decode_request_state,
    encode_cursor,
    encode_request_state,
    json_rpc_error,
    json_rpc_response,
    paginate,
)

# ============================================================================
# Tests for json_rpc_response()
# ============================================================================


@pytest.mark.unit
def test_json_rpc_response_string_id():
    """Test successful response with string request ID."""
    response = json_rpc_response("req-123", {"result": "success"})

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"

    body = json.loads(bytes(response.body))
    assert body["jsonrpc"] == "2.0"
    assert body["id"] == "req-123"
    assert body["result"] == {"result": "success"}


@pytest.mark.unit
def test_json_rpc_response_has_correct_structure():
    """Test response has correct structure with jsonrpc, id, and result fields."""
    response = json_rpc_response("test-id", {"data": "value"})

    body = json.loads(bytes(response.body))
    assert set(body.keys()) == {"jsonrpc", "id", "result"}
    assert "error" not in body


# ============================================================================
# Tests for json_rpc_error()
# ============================================================================


@pytest.mark.unit
def test_json_rpc_error_string_id():
    """Test error response with string request ID."""
    response = json_rpc_error("req-456", -32601, "Method not found")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"

    body = json.loads(bytes(response.body))
    assert body["jsonrpc"] == "2.0"
    assert body["id"] == "req-456"
    assert body["error"]["code"] == -32601
    assert body["error"]["message"] == "Method not found"


@pytest.mark.unit
def test_json_rpc_error_null_id():
    """Test error response with null request ID."""
    response = json_rpc_error(None, -32603, "Internal error")

    body = json.loads(bytes(response.body))
    assert body["id"] is None
    assert body["error"]["code"] == -32603


@pytest.mark.unit
def test_json_rpc_error_has_correct_structure():
    """Test error response has correct structure with jsonrpc, id, and error fields."""
    response = json_rpc_error("id", -32600, "Invalid Request")

    body = json.loads(bytes(response.body))
    assert set(body.keys()) == {"jsonrpc", "id", "error"}
    assert "result" not in body


@pytest.mark.unit
def test_json_rpc_error_with_data_field():
    """Test error response includes data field when provided."""
    error_data: dict[str, object] = {"expected": "string", "received": "number"}
    response = json_rpc_error("req", -32602, "Invalid params", data=error_data)

    body = json.loads(bytes(response.body))
    assert "data" in body["error"]
    assert body["error"]["data"] == error_data
    assert body["error"]["data"]["expected"] == "string"


@pytest.mark.unit
def test_json_rpc_error_without_data_field():
    """Test error response excludes data field when data is None."""
    response = json_rpc_error("req-789", -32601, "Method not found", data=None)

    body = json.loads(bytes(response.body))
    assert "data" not in body["error"]
    assert set(body["error"].keys()) == {"code", "message"}


# ============================================================================
# Tests for JSON-RPC 2.0 Specification Compliance
# ============================================================================


@pytest.mark.unit
@pytest.mark.parametrize(
    "request_id,result_data",
    [
        ("string-id", {"key": "value"}),
        (123, {"number": 456}),
        (0, {"zero": True}),
        (None, {"notification": True}),
        ("", {"empty_string_id": True}),
    ],
)
def test_json_rpc_response_various_id_types(request_id: object, result_data: dict[str, object]):
    """Test json_rpc_response with various request ID types."""
    response = json_rpc_response(request_id, result_data)

    body = json.loads(bytes(response.body))
    assert body["id"] == request_id
    assert body["result"] == result_data


@pytest.mark.unit
@pytest.mark.parametrize(
    "code,message",
    [
        (-32700, "Parse error"),
        (-32600, "Invalid Request"),
        (-32601, "Method not found"),
        (-32602, "Invalid params"),
        (-32603, "Internal error"),
        (-32000, "Server error"),
        (-32099, "Server error end"),
    ],
)
def test_json_rpc_error_standard_codes(code: int, message: str):
    """Test json_rpc_error with standard JSON-RPC error codes."""
    response = json_rpc_error("req", code, message)

    body = json.loads(bytes(response.body))
    assert body["error"]["code"] == code
    assert body["error"]["message"] == message


# ============================================================================
# Tests for encode_cursor() / decode_cursor()
# ============================================================================


@pytest.mark.unit
@pytest.mark.parametrize(
    "offset",
    [0, 1, 42, 100, 999_999, 2**32, 2**63 - 1],
)
def test_decode_cursor_round_trips_encode_cursor(offset: int):
    """Test decode_cursor recovers the exact offset passed to encode_cursor."""
    cursor = encode_cursor(offset)

    assert decode_cursor(cursor) == offset


@pytest.mark.unit
@pytest.mark.parametrize("offset", [0, 5, 42, 12345])
def test_encode_cursor_base64_decode_hides_offset_digits(offset: int):
    """Test base64-decoding a cursor does not expose the offset as plaintext digits."""
    cursor = encode_cursor(offset)

    decoded_bytes = base64.urlsafe_b64decode(cursor.encode("ascii"))

    assert str(offset).encode("ascii") not in decoded_bytes


@pytest.mark.unit
def test_encode_cursor_base64_decode_hides_item_keys():
    """Test base64-decoding a cursor exposes no item-related plaintext."""
    items = ["secret-item-key", "another-key"]
    _, cursor = paginate(items, None, page_size=1)

    assert cursor is not None
    decoded_bytes = base64.urlsafe_b64decode(cursor.encode("ascii"))

    assert b"secret-item-key" not in decoded_bytes
    assert b"another-key" not in decoded_bytes


@pytest.mark.unit
def test_decode_cursor_raises_on_malformed_input():
    """Test decode_cursor raises for a cursor string that is not valid base64."""
    with pytest.raises(ValueError):
        decode_cursor("not-a-valid-cursor!!!")


@pytest.mark.unit
def test_decode_cursor_error_does_not_echo_offset():
    """Test the exception raised for a malformed cursor contains no decoded offset."""
    malformed_cursor = base64.urlsafe_b64encode(b"12345").decode("ascii")

    with pytest.raises(ValueError) as exc_info:
        decode_cursor(malformed_cursor)

    assert "12345" not in str(exc_info.value)


@pytest.mark.unit
def test_encode_cursor_raises_value_error_on_negative_offset():
    """Test encode_cursor raises ValueError, not OverflowError, for a negative offset."""
    with pytest.raises(ValueError):
        encode_cursor(-1)


# ============================================================================
# Tests for paginate()
# ============================================================================


@pytest.mark.unit
def test_paginate_empty_list_returns_empty_page():
    """Test paginate on an empty list returns an empty page and no next cursor."""
    page, next_cursor = paginate([], None)

    assert page == []
    assert next_cursor is None


@pytest.mark.unit
def test_paginate_exact_page_size_has_no_next_cursor():
    """Test a list exactly page_size long yields no trailing empty page."""
    items = list(range(100))

    page, next_cursor = paginate(items, None)

    assert page == items
    assert next_cursor is None


@pytest.mark.unit
def test_paginate_multi_page_list_returns_next_cursor():
    """Test a list larger than one page returns a usable next cursor."""
    items = list(range(150))

    first_page, next_cursor = paginate(items, None)
    assert first_page == items[:100]
    assert next_cursor is not None

    second_page, final_cursor = paginate(items, next_cursor)
    assert second_page == items[100:150]
    assert final_cursor is None


@pytest.mark.unit
def test_paginate_page_size_override():
    """Test a supplied page_size overrides the default of 100."""
    items = list(range(250))

    page, next_cursor = paginate(items, None, page_size=10)

    assert len(page) == 10
    assert next_cursor is not None


@pytest.mark.unit
def test_paginate_mutation_between_calls_skips_without_error():
    """Test items removed between calls cause skipped items but never raise."""
    items = list(range(10))

    first_page, next_cursor = paginate(items, None, page_size=5)
    assert first_page == [0, 1, 2, 3, 4]

    del items[0:5]

    second_page, final_cursor = paginate(items, next_cursor, page_size=5)

    assert second_page == []
    assert final_cursor is None


@pytest.mark.unit
def test_paginate_mutation_between_calls_repeats_without_error():
    """Test items inserted between calls cause repeated items but never raise."""
    items = list(range(10))

    first_page, next_cursor = paginate(items, None, page_size=5)
    assert first_page == [0, 1, 2, 3, 4]

    items.insert(0, -1)

    second_page, final_cursor = paginate(items, next_cursor, page_size=5)

    assert second_page == [4, 5, 6, 7, 8]
    assert final_cursor is not None


@pytest.mark.unit
@pytest.mark.parametrize("page_size", [0, -1, -10])
def test_paginate_raises_value_error_on_non_positive_page_size(page_size: int):
    """Test paginate rejects a zero or negative page_size instead of stalling or slicing backward."""
    with pytest.raises(ValueError):
        paginate(list(range(10)), None, page_size=page_size)


@pytest.mark.unit
def test_json_rpc_error_status_code_override_keeps_body_shape():
    """A custom status_code sets the HTTP status without changing the body."""
    default = json_rpc_error("req-1", -32602, "Bad", {"k": "v"})
    response = json_rpc_error("req-1", -32602, "Bad", {"k": "v"}, status_code=400)

    assert response.status_code == 400
    assert default.status_code == 200
    assert json.loads(bytes(response.body)) == json.loads(bytes(default.body))


# ============================================================================
# Tests for encode_request_state() / decode_request_state()
# ============================================================================

_SECRET = b"s" * 32


def _split(token: str) -> list[str]:
    return token.split(".")


@pytest.mark.unit
def test_request_state_round_trip():
    payload: dict[str, object] = {"v": 1, "answers": {"k": {"action": "accept"}}}

    token = encode_request_state(payload, _SECRET)

    assert token.startswith("v1.")
    assert "=" not in token
    assert decode_request_state(token, _SECRET) == payload


@pytest.mark.unit
def test_request_state_flipped_payload_byte_rejected():
    token = encode_request_state({"a": "b"}, _SECRET)
    prefix, body, mac = _split(token)
    raw = bytearray(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))
    raw[2] ^= 0x01
    forged_body = base64.urlsafe_b64encode(bytes(raw)).rstrip(b"=").decode()

    with pytest.raises(ValueError):
        decode_request_state(f"{prefix}.{forged_body}.{mac}", _SECRET)


@pytest.mark.unit
def test_request_state_wrong_secret_rejected():
    token = encode_request_state({"a": "b"}, _SECRET)

    with pytest.raises(ValueError):
        decode_request_state(token, b"t" * 32)


@pytest.mark.unit
def test_request_state_bad_prefix_rejected():
    token = encode_request_state({"a": "b"}, _SECRET)

    with pytest.raises(ValueError):
        decode_request_state("v2." + token[3:], _SECRET)


@pytest.mark.unit
def test_request_state_trailing_junk_rejected():
    token = encode_request_state({"a": "b"}, _SECRET)

    with pytest.raises(ValueError):
        decode_request_state(token + "-TAMPERED", _SECRET)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("malform", "message"),
    [
        (lambda token: token.rpartition(".")[0], "Invalid requestState format"),
        (lambda token: f"{token}.extra", "Invalid requestState format"),
        (lambda token: f"{token}!!!!", "Invalid requestState encoding"),
        (lambda token: f"{token}é", "Invalid requestState encoding"),
    ],
    ids=["missing-mac", "extra-segment", "non-base64-mac", "non-ascii-mac"],
)
def test_request_state_malformed_token_rejected(malform: Callable[[str], str], message: str):
    """Text added to or cut from a validly signed token is rejected, never ignored."""
    token = encode_request_state({"a": "b"}, _SECRET)

    with pytest.raises(ValueError, match=f"^{message}$"):
        decode_request_state(malform(token), _SECRET)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"not json", "Invalid requestState payload"),
        (b"[1]", "requestState payload must be an object"),
    ],
    ids=["not-json", "not-object"],
)
def test_request_state_signed_non_object_payload_rejected(body: bytes, message: str):
    """A valid MAC does not make a payload that is not a JSON object acceptable."""
    signing_input = b"v1." + base64.urlsafe_b64encode(body).rstrip(b"=")
    mac = base64.urlsafe_b64encode(hmac.new(_SECRET, signing_input, hashlib.sha256).digest()).rstrip(b"=")

    with pytest.raises(ValueError, match=f"^{message}$"):
        decode_request_state(f"{signing_input.decode()}.{mac.decode()}", _SECRET)


@pytest.mark.unit
def test_request_state_mac_checked_before_json_parse(monkeypatch: pytest.MonkeyPatch):
    class Sentinel(Exception):
        pass

    def boom(*_args: object, **_kwargs: object) -> object:
        raise Sentinel

    token = encode_request_state({"a": "b"}, _SECRET)
    monkeypatch.setattr(protocol.json, "loads", boom)

    with pytest.raises(ValueError) as exc_info:
        decode_request_state(token, b"t" * 32)

    assert not isinstance(exc_info.value, Sentinel)


@pytest.mark.unit
def test_decode_cursor_rejects_non_canonical_base64() -> None:
    with pytest.raises(ValueError, match="Malformed pagination cursor"):
        decode_cursor("!!AAAAAAAAAAI=")
    assert decode_cursor(encode_cursor(2)) == 2


@pytest.mark.unit
def test_json_rpc_error_include_id_false_omits_id_key() -> None:
    """include_id=False drops the id member and keeps the status and error."""
    response = json_rpc_error(None, -32603, "Internal error", status_code=500, include_id=False)

    assert json.loads(bytes(response.body)) == {
        "jsonrpc": "2.0",
        "error": {"code": -32603, "message": "Internal error"},
    }
    assert response.status_code == 500


@pytest.mark.unit
def test_json_rpc_error_default_keeps_null_id() -> None:
    """The default keeps an id member, even when it is null."""
    response = json_rpc_error(None, -32600, "bad")

    assert json.loads(bytes(response.body))["id"] is None


def _circular_dict() -> dict:
    value: dict = {}
    value["self"] = value
    return value


@pytest.mark.unit
@pytest.mark.parametrize("value", [object(), float("nan"), "\ud800", _circular_dict()])
def test_require_wire_json_rejects_unencodable_values(value: object) -> None:
    """A value JSON cannot render as strict UTF-8 raises TypeError or ValueError."""
    with pytest.raises((TypeError, ValueError)):
        _require_wire_json(value)


@pytest.mark.unit
def test_require_wire_json_accepts_plain_data() -> None:
    """Plain JSON data passes."""
    _require_wire_json({"a": [1, "é", None]})
