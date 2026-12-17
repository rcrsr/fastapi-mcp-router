"""Tests for ElicitationManager: request enqueue, response correlation, timeout, and mode checks.

Covers:
- elicitation/create sends request to client via SSE
- Elicitation client response includes action + optional content
- Elicitation response validated against requestedSchema
- Client-sent elicitation/create → MCPError -32601
- Elicitation timeout → MCPError -32603
"""

import asyncio
import logging
from typing import cast
from unittest.mock import patch

import httpx2
import pytest

from fastapi_mcp_router import AuthConfig, InMemorySessionStore, MCPError, MCPRouter, SessionConfig, ToolContext
from fastapi_mcp_router.session import ElicitationManager
from fastapi_mcp_router.tasks import _validate_elicitation_content
from tests.conftest import accept_test_key, api_key_router, mount_mcp

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_HEADERS = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}


def _make_stateful_router(store: InMemorySessionStore) -> MCPRouter:
    """Create a stateful MCPRouter with elicitation support."""
    return MCPRouter(sessions=SessionConfig(store=store), auth=AuthConfig(validator=accept_test_key))


async def _initialize_session(client: httpx2.AsyncClient) -> str:
    """Send initialize request and return the Mcp-Session-Id header value.

    Args:
        client: Configured httpx2.AsyncClient for the stateful app.

    Returns:
        Session ID string from the Mcp-Session-Id response header.
    """
    resp = await client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "method": "initialize", "id": 1, "params": {}},
        headers=_HEADERS,
    )
    assert resp.status_code == 200, f"initialize failed: {resp.text}"
    session_id = resp.headers.get("mcp-session-id")
    assert session_id, "initialize response missing Mcp-Session-Id header"
    return session_id


# ---------------------------------------------------------------------------
# Client-sent elicitation/create is not a server method
# ---------------------------------------------------------------------------


async def _post_client_elicitation(client: httpx2.AsyncClient, headers: dict[str, str]) -> dict:
    """POST a client-originated elicitation/create and return the JSON body."""
    resp = await client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "elicitation/create",
            "params": {"message": "Please confirm", "requestedSchema": {"type": "object", "properties": {}}},
        },
        headers=headers,
    )
    assert resp.status_code == 200
    return resp.json()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_client_sent_elicitation_create_stateless_returns_method_not_found() -> None:
    app = mount_mcp(api_key_router())
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        body = await _post_client_elicitation(client, _HEADERS)

    assert body["error"]["code"] == -32601
    assert body["error"]["message"] == "Method not found: elicitation/create"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_client_sent_elicitation_create_stateful_returns_method_not_found() -> None:
    app = mount_mcp(_make_stateful_router(InMemorySessionStore()))
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        body = await _post_client_elicitation(client, {**_HEADERS, "Mcp-Session-Id": session_id})

    assert body["error"]["code"] == -32601
    assert body["error"]["message"] == "Method not found: elicitation/create"


# ---------------------------------------------------------------------------
# elicitation/create enqueues SSE request; client accepts
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_create_request_params_structure() -> None:
    """Enqueued request contains jsonrpc, method, id, and params fields."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = ElicitationManager(session_store=store)

    async def respond() -> None:
        """Resolve the pending future so create() does not block."""
        await asyncio.sleep(0.01)
        msgs = await store.dequeue_messages(session.session_id)
        assert len(msgs) == 1
        req = msgs[0]
        assert req.get("jsonrpc") == "2.0"
        assert req.get("method") == "elicitation/create"
        assert "id" in req
        assert "params" in req
        assert req["params"]["message"] == "Confirm?"
        assert "requestedSchema" in req["params"]
        request_id = req["id"]
        manager.handle_response(request_id, {"action": "decline"})

    task = asyncio.create_task(respond())
    await manager.create(
        session_id=session.session_id,
        message="Confirm?",
        requested_schema={"type": "object"},
    )
    await task


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_response_accept_with_content() -> None:
    """Elicitation client response includes action='accept' and content dict."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = ElicitationManager(session_store=store)
    expected_content = {"name": "Alice", "age": 30}

    async def respond_accept() -> None:
        """Resolve future with accept action and content."""
        await asyncio.sleep(0.01)
        msgs = await store.dequeue_messages(session.session_id)
        request_id = msgs[0]["id"]
        manager.handle_response(
            request_id,
            {"action": "accept", "content": expected_content},
        )

    task = asyncio.create_task(respond_accept())
    result = await manager.create(
        session_id=session.session_id,
        message="Enter your details",
        requested_schema={
            "type": "object",
            "properties": {"name": {"type": "string"}, "age": {"type": "number"}},
        },
    )
    await task

    assert result["action"] == "accept"
    assert result["content"] == expected_content


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_handle_response_unknown_id_is_silent() -> None:
    """handle_response() with unknown request_id does not raise."""
    store = InMemorySessionStore()
    manager = ElicitationManager(session_store=store)
    # Must not raise for an unknown or stale request ID
    manager.handle_response("unknown-id", {"action": "accept", "content": None})


# ---------------------------------------------------------------------------
# Elicitation response validated against requestedSchema
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_schema_validation_rejects_wrong_type() -> None:
    """content that violates requestedSchema (wrong type) raises MCPError -32602."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = ElicitationManager(session_store=store)

    async def respond_with_invalid_content() -> None:
        """Resolve future with accept action but content of the wrong type (string not object)."""
        await asyncio.sleep(0.01)
        msgs = await store.dequeue_messages(session.session_id)
        request_id = msgs[0]["id"]
        # Schema requires object, but we send a string — validation must reject it.
        manager.handle_response(request_id, {"action": "accept", "content": "not-an-object"})

    task = asyncio.create_task(respond_with_invalid_content())
    with pytest.raises(MCPError) as exc_info:
        await manager.create(
            session_id=session.session_id,
            message="Provide object",
            requested_schema={"type": "object", "properties": {}},
        )
    await task

    assert exc_info.value.code == -32602


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_schema_validation_rejects_missing_required_field() -> None:
    """content missing a required field raises MCPError -32602."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = ElicitationManager(session_store=store)

    async def respond_missing_field() -> None:
        """Resolve future with accept action but content missing required field."""
        await asyncio.sleep(0.01)
        msgs = await store.dequeue_messages(session.session_id)
        request_id = msgs[0]["id"]
        # Schema requires 'email' field, but content only has 'name'.
        manager.handle_response(request_id, {"action": "accept", "content": {"name": "Bob"}})

    task = asyncio.create_task(respond_missing_field())
    with pytest.raises(MCPError) as exc_info:
        await manager.create(
            session_id=session.session_id,
            message="Provide details",
            requested_schema={
                "type": "object",
                "properties": {"name": {"type": "string"}, "email": {"type": "string"}},
                "required": ["name", "email"],
            },
        )
    await task

    assert exc_info.value.code == -32602
    assert "email" in exc_info.value.message


# ---------------------------------------------------------------------------
# Enum / const membership validation
# ---------------------------------------------------------------------------

_ENUM_SCHEMAS: dict[str, tuple[dict, object, object]] = {
    "untitledSingle": (
        {"type": "string", "enum": ["red", "green"]},
        "red",
        "blue",
    ),
    "titledSingle": (
        {"type": "string", "oneOf": [{"const": "r", "title": "Red"}, {"const": "g", "title": "Green"}]},
        "r",
        "b",
    ),
    "legacyEnum": (
        {"type": "string", "enum": ["r", "g"], "enumNames": ["Red", "Green"]},
        "r",
        "b",
    ),
    "untitledMulti": (
        {"type": "array", "items": {"type": "string", "enum": ["red", "green"]}},
        ["red", "green"],
        ["red", "blue"],
    ),
    "titledMulti": (
        {"type": "array", "items": {"anyOf": [{"const": "r", "title": "Red"}, {"const": "g", "title": "Green"}]}},
        ["r", "g"],
        ["r", "b"],
    ),
}


async def _elicit_with_response(requested_schema: dict, response: dict) -> dict:
    """Run ElicitationManager.create against a scripted client response."""
    store = InMemorySessionStore()
    session = await store.create(protocol_version="2025-06-18", client_info={}, capabilities={})
    manager = ElicitationManager(session_store=store)

    async def respond() -> None:
        await asyncio.sleep(0.01)
        msgs = await store.dequeue_messages(session.session_id)
        manager.handle_response(msgs[0]["id"], response)

    task = asyncio.create_task(respond())
    try:
        return await manager.create(session_id=session.session_id, message="Pick", requested_schema=requested_schema)
    finally:
        await task


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("variant", list(_ENUM_SCHEMAS))
async def test_elicitation_enum_membership_validated_for_select_variants(variant: str) -> None:
    """Allowed values pass; a value outside the allowed set raises -32602."""
    prop, good, bad = _ENUM_SCHEMAS[variant]
    schema = {"type": "object", "properties": {"choice": prop}}

    result = await _elicit_with_response(schema, {"action": "accept", "content": {"choice": good}})
    assert result["content"] == {"choice": good}

    with pytest.raises(MCPError) as exc_info:
        await _elicit_with_response(schema, {"action": "accept", "content": {"choice": bad}})
    assert exc_info.value.code == -32602
    assert exc_info.value.message == "Elicitation content field 'choice' has a value outside the allowed values"
    assert repr(bad) not in exc_info.value.message


_MULTI_NUMBER = {"type": "array", "items": {"enum": [1]}}
_BOOL_NUMBER_REJECTED = [
    ({"enum": [1, 2]}, True),
    ({"enum": [True]}, 1),
    ({"enum": [0]}, False),
    (_MULTI_NUMBER, [True]),
    ({"oneOf": [{"const": 1}]}, True),
]
_BOOL_NUMBER_ACCEPTED = [
    ({"type": "number", "enum": [1]}, 1.0),
    ({"type": "boolean", "enum": [True, 1]}, True),
    ({"type": "integer", "enum": [True, 1]}, 1),
]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(("prop", "value"), _BOOL_NUMBER_REJECTED)
async def test_elicitation_enum_membership_keeps_bool_and_number_distinct(prop: dict, value: object) -> None:
    """A bool never matches a number allowed value (or vice versa); raises -32602."""
    schema = {"type": "object", "properties": {"choice": prop}}

    with pytest.raises(MCPError) as exc_info:
        await _elicit_with_response(schema, {"action": "accept", "content": {"choice": value}})

    assert exc_info.value.code == -32602
    assert exc_info.value.message == "Elicitation content field 'choice' has a value outside the allowed values"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(("prop", "value"), _BOOL_NUMBER_ACCEPTED)
async def test_elicitation_enum_membership_accepts_numeric_equality_and_matching_bool(
    prop: dict, value: object
) -> None:
    """Numbers compare by value and bools match bools."""
    schema = {"type": "object", "properties": {"choice": prop}}

    result = await _elicit_with_response(schema, {"action": "accept", "content": {"choice": value}})

    assert result["content"] == {"choice": value}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_multi_select_given_string_raises() -> None:
    """A multi-select field given a str instead of a list raises -32602."""
    prop = _ENUM_SCHEMAS["untitledMulti"][0]
    schema = {"type": "object", "properties": {"choice": prop}}

    with pytest.raises(MCPError) as exc_info:
        await _elicit_with_response(schema, {"action": "accept", "content": {"choice": "red"}})

    assert exc_info.value.code == -32602


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_defaults_only_schema_unaffected() -> None:
    """A schema with only defaults and no enum/const adds no membership checks."""
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "default": "Bob"},
            "age": {"type": "integer", "default": 3},
        },
    }

    result = await _elicit_with_response(schema, {"action": "accept", "content": {"name": "x", "age": 9}})

    assert result["content"] == {"name": "x", "age": 9}


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["cancel"])
async def test_elicitation_enum_validation_skipped_for_decline_and_cancel(action: str) -> None:
    """Decline/cancel responses skip enum validation even with out-of-set content."""
    prop = _ENUM_SCHEMAS["untitledSingle"][0]
    schema = {"type": "object", "properties": {"choice": prop}}

    result = await _elicit_with_response(schema, {"action": action, "content": {"choice": "blue"}})

    assert result["action"] == action


# ---------------------------------------------------------------------------
# Elicitation timeout → MCPError -32603
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_timeout_raises_mcp_error() -> None:
    """create() raises MCPError(-32603) when client does not respond within timeout."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = ElicitationManager(session_store=store)

    with patch("fastapi_mcp_router.session._ELICITATION_TIMEOUT", 0.001), pytest.raises(MCPError) as exc_info:
        await manager.create(
            session_id=session.session_id,
            message="Will you respond?",
            requested_schema={"type": "object"},
        )

    assert exc_info.value.code == -32603
    assert "timed out" in exc_info.value.message.lower()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_timeout_cleans_up_pending() -> None:
    """After timeout, the request_id is removed from _pending."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = ElicitationManager(session_store=store)

    with patch("fastapi_mcp_router.session._ELICITATION_TIMEOUT", 0.001), pytest.raises(MCPError):
        await manager.create(
            session_id=session.session_id,
            message="Cleanup test",
            requested_schema={},
        )

    assert len(manager._pending) == 0, "_pending must be empty after timeout"


# ---------------------------------------------------------------------------
# Integration: full HTTP roundtrip for elicitation/create
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tool_ctx_elicit_roundtrip_in_json_mode() -> None:
    """A tool's ctx.elicit enqueues elicitation/create; a reply POST resolves it."""
    store = InMemorySessionStore()
    mcp = _make_stateful_router(store)

    @mcp.tool()
    async def ask(ctx: ToolContext) -> str:
        """Ask the user to confirm."""
        answer = await ctx.elicit(
            "Please confirm",
            {"type": "object", "properties": {"ok": {"type": "boolean"}}},
        )
        return f"{answer['action']}:{answer['content']['ok']}"

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        init = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "initialize",
                "id": 1,
                "params": {"capabilities": {"elicitation": {}}},
            },
            headers=_HEADERS,
        )
        session_id = init.headers["mcp-session-id"]
        headers = {**_HEADERS, "Mcp-Session-Id": session_id}

        async def reply_to_elicitation() -> None:
            """Poll the session queue for elicitation/create, then POST the reply."""
            for _ in range(100):
                await asyncio.sleep(0.02)
                msgs = await store.dequeue_messages(session_id)
                elicit_req = next((m for m in msgs if m.get("method") == "elicitation/create"), None)
                if elicit_req is None:
                    continue
                assert elicit_req["params"]["message"] == "Please confirm"
                await client.post(
                    "/mcp",
                    json={
                        "jsonrpc": "2.0",
                        "id": elicit_req["id"],
                        "result": {"action": "accept", "content": {"ok": True}},
                    },
                    headers=headers,
                )
                return

        reply_task = asyncio.create_task(reply_to_elicitation())
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "ask", "arguments": {}},
            },
            headers=headers,
        )
        await reply_task

    assert resp.status_code == 200
    body = resp.json()
    assert body["result"]["content"][0]["text"] == "accept:True"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected_code", "expected_message"),
    [
        ({}, -32603, "Client returned an error"),
        ({"code": -1}, -1, "Client returned an error"),
        ({"message": "x"}, -32603, "x"),
        ({"code": "bad", "message": 5}, -32603, "Client returned an error"),
        ("oops", -32603, "Client returned an error"),
    ],
)
async def test_elicitation_handle_error_normalises_malformed_error(
    error: object, expected_code: int, expected_message: str
) -> None:
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    manager = ElicitationManager(session_store=store)

    task = asyncio.create_task(
        manager.create(
            session_id=session.session_id,
            message="q",
            requested_schema={"type": "object", "properties": {}},
        )
    )
    await asyncio.sleep(0.01)
    queued = await store.dequeue_messages(session.session_id)
    manager.handle_error(queued[0]["id"], cast(dict, error))

    with pytest.raises(MCPError) as exc_info:
        await task
    assert exc_info.value.code == expected_code
    assert exc_info.value.message == expected_message


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["maybe", "", None, ["accept"]])
async def test_elicitation_rejects_action_outside_allowed_set(action: object) -> None:
    """An action other than accept, decline or cancel raises -32602."""
    with pytest.raises(MCPError) as exc_info:
        await _elicit_with_response({"type": "object", "properties": {}}, {"action": action})

    assert exc_info.value.code == -32602


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["text", None, ["accept"], 42])
async def test_elicitation_rejects_non_object_response(value: object) -> None:
    """A response that is not an object raises -32602."""
    with pytest.raises(MCPError) as exc_info:
        await _elicit_with_response({"type": "object", "properties": {}}, cast("dict", value))

    assert exc_info.value.code == -32602
    assert exc_info.value.message == "Elicitation response must be an object"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["accept", "decline", "cancel"])
async def test_elicitation_allowed_actions_pass_without_required_fields(action: str) -> None:
    """Positive control: each allowed action succeeds when the schema requires nothing."""
    result = await _elicit_with_response({"type": "object", "properties": {}}, {"action": action})

    assert result == {"action": action, "content": None}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_accept_without_content_rejected_when_schema_has_required_fields() -> None:
    """Accept with no content cannot bypass a schema that requires fields."""
    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}

    with pytest.raises(MCPError) as exc_info:
        await _elicit_with_response(schema, {"action": "accept"})

    assert exc_info.value.code == -32602


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_decline_without_content_allowed_when_schema_has_required_fields() -> None:
    """Decline needs no content even when the schema requires fields."""
    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}

    result = await _elicit_with_response(schema, {"action": "decline"})

    assert result == {"action": "decline", "content": None}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_error_message_has_control_characters_removed_and_is_truncated() -> None:
    """Client error text cannot inject log lines or inflate the JSON-RPC error."""
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    manager = ElicitationManager(session_store=store)

    task = asyncio.create_task(manager.create(session.session_id, "Pick", {"type": "object"}))
    await asyncio.sleep(0.01)
    queued = await store.dequeue_messages(session.session_id)
    manager.handle_error(queued[0]["id"], {"code": -1, "message": "bad\nINJECTED\x00" + "x" * 1000})

    with pytest.raises(MCPError) as exc_info:
        await task
    assert "\n" not in exc_info.value.message
    assert "\x00" not in exc_info.value.message
    assert exc_info.value.message.startswith("badINJECTED")
    assert len(exc_info.value.message) <= 200


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_reply_from_other_session_is_ignored() -> None:
    """A reply carrying a different (or missing) session id leaves the request pending; the owner resolves it."""
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    manager = ElicitationManager(session_store=store)

    task = asyncio.create_task(manager.create(session.session_id, "Pick", {"type": "object"}))
    await asyncio.sleep(0.01)
    request_id = (await store.dequeue_messages(session.session_id))[0]["id"]

    manager.handle_response(request_id, {"action": "accept", "content": {}}, session_id="other")
    manager.handle_error(request_id, {"code": -1, "message": "nope"}, session_id="")
    await asyncio.sleep(0.01)
    assert not task.done()

    manager.handle_response(request_id, {"action": "decline"}, session_id=session.session_id)
    assert await task == {"action": "decline", "content": None}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_legacy_session_non_object_elicitation_reply_raises_invalid_params_in_tool() -> None:
    """A non-object elicitation reply raises -32602 in the tool (not a cancel); the reply POST is 202."""
    store = InMemorySessionStore()
    mcp = _make_stateful_router(store)

    @mcp.tool()
    async def ask(ctx: ToolContext) -> str:
        """Ask the user and surface any protocol error."""
        try:
            await ctx.elicit("Please confirm", {"type": "object", "properties": {}})
        except MCPError as e:
            return f"{e.code}:{e.message}"
        return "no error"

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    reply_statuses: list[int] = []
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        init = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "initialize",
                "id": 1,
                "params": {"capabilities": {"elicitation": {}}},
            },
            headers=_HEADERS,
        )
        session_id = init.headers["mcp-session-id"]
        headers = {**_HEADERS, "Mcp-Session-Id": session_id}

        async def reply_with_non_object() -> None:
            """Poll for elicitation/create, then POST a string result."""
            for _ in range(100):
                await asyncio.sleep(0.02)
                msgs = await store.dequeue_messages(session_id)
                elicit_req = next((m for m in msgs if m.get("method") == "elicitation/create"), None)
                if elicit_req is None:
                    continue
                reply = await client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "id": elicit_req["id"], "result": "text"},
                    headers=headers,
                )
                reply_statuses.append(reply.status_code)
                return

        reply_task = asyncio.create_task(reply_with_non_object())
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "ask", "arguments": {}},
            },
            headers=headers,
        )
        await reply_task

    assert reply_statuses == [202]
    assert resp.status_code == 200
    assert resp.json()["result"]["content"][0]["text"] == "-32602:Elicitation response must be an object"


# ---------------------------------------------------------------------------
# Stricter answer validation: types, constraints, formats, stripping
# ---------------------------------------------------------------------------


def _field_schema(prop: dict) -> dict:
    """Build an object schema with one property named ``f``."""
    return {"type": "object", "properties": {"f": prop}}


def _check(prop: dict, value: object) -> object:
    """Validate ``{"f": value}`` against a one-property object schema."""
    return _validate_elicitation_content({"f": value}, _field_schema(prop))


_TYPE_ACCEPTED = [
    ({"type": "string"}, "x"),
    ({"type": "number"}, 1),
    ({"type": "number"}, 1.5),
    ({"type": "integer"}, 3),
    ({"type": "integer"}, 1.0),
    ({"type": "boolean"}, False),
    ({"type": "array"}, [1]),
    ({}, {"any": "thing"}),
    ({"type": "weird"}, 5),
]
_TYPE_REJECTED = [
    ({"type": "string"}, 5),
    ({"type": "number"}, True),
    ({"type": "number"}, "1"),
    ({"type": "number"}, float("nan")),
    ({"type": "number"}, float("inf")),
    ({"type": "integer"}, True),
    ({"type": "integer"}, 1.5),
    ({"type": "integer"}, float("inf")),
    ({"type": "boolean"}, 1),
    ({"type": "array"}, "x"),
]


@pytest.mark.unit
@pytest.mark.parametrize(("prop", "value"), _TYPE_ACCEPTED)
def test_validate_elicitation_content_accepts_matching_types(prop: dict, value: object) -> None:
    """A value of the declared JSON type is kept unchanged."""
    assert _check(prop, value) == {"f": value}


@pytest.mark.unit
@pytest.mark.parametrize(("prop", "value"), _TYPE_REJECTED)
def test_validate_elicitation_content_rejects_wrong_types(prop: dict, value: object) -> None:
    """A value of the wrong JSON type raises -32602."""
    with pytest.raises(MCPError) as exc_info:
        _check(prop, value)

    assert exc_info.value.code == -32602
    assert exc_info.value.message.startswith("Elicitation content field 'f' must be ")


_BOUNDARIES = [
    ({"type": "string", "minLength": 3}, "abc", "ab"),
    ({"type": "string", "maxLength": 3}, "abc", "abcd"),
    ({"type": "string", "minLength": 2}, "éé", "é"),
    ({"type": "string", "maxLength": 2}, "éé", "ééé"),
    ({"type": "number", "minimum": 5}, 5, 4),
    ({"type": "number", "maximum": 5}, 5, 6),
    ({"type": "integer", "minimum": 5}, 6, 4),
    ({"type": "array", "minItems": 2}, [1, 2], [1]),
    ({"type": "array", "maxItems": 2}, [1, 2], [1, 2, 3]),
]


@pytest.mark.unit
@pytest.mark.parametrize(("prop", "good", "bad"), _BOUNDARIES)
def test_validate_elicitation_content_enforces_limits_inclusively(prop: dict, good: object, bad: object) -> None:
    """A value at the limit passes and a value just outside it raises -32602."""
    assert _check(prop, good) == {"f": good}
    with pytest.raises(MCPError) as exc_info:
        _check(prop, bad)

    assert exc_info.value.code == -32602


@pytest.mark.unit
def test_validate_elicitation_content_ignores_limits_of_the_wrong_json_type() -> None:
    """A keyword whose value is not of the right JSON type is not applied."""
    assert _check({"type": "string", "minLength": "9"}, "a") == {"f": "a"}
    assert _check({"type": "number", "minimum": "9"}, 1) == {"f": 1}
    assert _check({"type": "string", "minLength": True}, "") == {"f": ""}
    assert _check({"type": "boolean", "minimum": 9}, True) == {"f": True}


@pytest.mark.unit
def test_validate_elicitation_content_ignores_schema_parts_that_are_not_schemas() -> None:
    """A boolean property schema, a typeless schema, and choices without a ``const`` do not fail the answer."""
    assert _validate_elicitation_content({"f": 1}, {"type": "object", "properties": {"f": True}}) == {"f": 1}
    assert _validate_elicitation_content("x", {}) == "x"
    assert _check({"type": "string", "oneOf": [None, {"title": "no const"}, {"const": "a"}]}, "a") == {"f": "a"}


@pytest.mark.unit
def test_validate_elicitation_content_matches_pattern_unanchored() -> None:
    """The pattern is searched, not anchored."""
    assert _check({"type": "string", "pattern": "[0-9]+"}, "ab12cd") == {"f": "ab12cd"}
    with pytest.raises(MCPError) as exc_info:
        _check({"type": "string", "pattern": "^[0-9]+$"}, "ab12cd")

    assert exc_info.value.code == -32602
    assert exc_info.value.message == "Elicitation content field 'f' does not match the required pattern"


@pytest.mark.unit
def test_validate_elicitation_content_invalid_pattern_is_internal_error(caplog: pytest.LogCaptureFixture) -> None:
    """An invalid regex in the schema is a server fault: -32603, logged once without the client value."""
    sentinel = "client-secret-7f3a"

    with (
        caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.tasks"),
        pytest.raises(MCPError) as exc_info,
    ):
        _check({"type": "string", "pattern": "("}, sentinel)

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Internal error"
    records = [
        record
        for record in caplog.records
        if record.name == "fastapi_mcp_router.tasks" and record.levelno == logging.ERROR
    ]
    assert len(records) == 1
    message = records[0].getMessage()
    assert "Invalid pattern in elicitation schema" in message
    assert "'f'" in message
    assert sentinel not in message
    assert sentinel not in caplog.text


_FORMATS_VALID = [
    ("email", "a.b+c@example.com"),
    ("uri", "https://example.com/p?q=1"),
    ("uri", "mailto:a@b.c"),
    ("date", "2024-02-29"),
    ("date", "0000-02-29"),
    ("date-time", "0000-01-01T00:00:00Z"),
    ("date-time", "2024-01-01T10:00:00Z"),
    ("date-time", "2024-01-01T10:00:00+02:00"),
    ("date-time", "2024-01-01T10:00:00.123-05:30"),
    ("date-time", "2024-01-01t10:00:00z"),
    ("date-time", "2024-01-01T23:59:59+23:59"),
    ("nonsense", "anything at all"),
]
_FORMATS_INVALID = [
    ("email", "no-at-sign"),
    ("email", "a@@b.com"),
    ("email", "a b@example.com"),
    ("uri", "no-scheme"),
    ("uri", "https://exa mple.com"),
    ("uri", "https://example.com/\x00"),
    ("uri", "https://example.com/\x7f"),
    ("uri", "https://[::1"),
    ("date", "2024-02-30"),
    ("date", "2023-02-29"),
    ("date", "2024-13-01"),
    ("date", "20240101"),
    ("date", "\u0662\u0660\u0662\u0664-\u0660\u0661-\u0660\u0661"),
    ("date-time", "2024-01-01T10:00:00"),
    ("date-time", "2024-02-30T10:00:00Z"),
    ("date-time", "2024-01-01T10:00:00+24:00"),
    ("date-time", "2024-01-01T10:00:00+02:60"),
    ("date-time", "2024-01-01T23:59:60Z"),
    ("date-time", "2024-01-01 10:00:00Z"),
    ("date-time", "2024-01-01T10:00:00+0200"),
    ("date-time", "\u0662\u0660\u0662\u0664-\u0660\u0661-\u0660\u0661T10:00:00Z"),
]


@pytest.mark.unit
@pytest.mark.parametrize(("fmt", "value"), _FORMATS_VALID)
def test_validate_elicitation_content_accepts_valid_formats(fmt: str, value: str) -> None:
    """Valid format values pass, and unknown formats are ignored."""
    assert _check({"type": "string", "format": fmt}, value) == {"f": value}


@pytest.mark.unit
@pytest.mark.parametrize(("fmt", "value"), _FORMATS_INVALID)
def test_validate_elicitation_content_rejects_invalid_formats(fmt: str, value: str) -> None:
    """Invalid format values raise -32602 naming the format."""
    with pytest.raises(MCPError) as exc_info:
        _check({"type": "string", "format": fmt}, value)

    assert exc_info.value.code == -32602
    assert exc_info.value.message == f"Elicitation content field 'f' is not a valid {fmt}"


@pytest.mark.unit
def test_validate_elicitation_content_enum_applies_to_any_declaring_property() -> None:
    """Enum membership is checked on number properties too."""
    assert _check({"type": "integer", "enum": [1, 2]}, 2) == {"f": 2}
    with pytest.raises(MCPError) as exc_info:
        _check({"type": "integer", "enum": [1, 2]}, 3)

    assert exc_info.value.message == "Elicitation content field 'f' has a value outside the allowed values"


@pytest.mark.unit
def test_validate_elicitation_content_strips_unknown_keys_without_mutating_input() -> None:
    """Keys outside properties and required are dropped; the input dict is untouched."""
    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name", "flag"]}
    content = {"name": "Ada", "flag": 1, "confirm": True}

    result = _validate_elicitation_content(content, schema)

    assert result == {"name": "Ada", "flag": 1}
    assert result is not content
    assert content == {"name": "Ada", "flag": 1, "confirm": True}


@pytest.mark.unit
def test_validate_elicitation_content_does_not_fill_defaults_or_coerce() -> None:
    """Defaults are not filled in and values are not coerced."""
    schema = {"type": "object", "properties": {"a": {"type": "string", "default": "d"}, "b": {"type": "number"}}}

    assert _validate_elicitation_content({"b": 2}, schema) == {"b": 2}


@pytest.mark.unit
def test_validate_elicitation_content_reports_required_before_properties() -> None:
    """A missing required field is reported before a property violation."""
    schema = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["b"]}
    with pytest.raises(MCPError) as exc_info:
        _validate_elicitation_content({"a": 1}, schema)

    assert exc_info.value.message == "Elicitation content missing required field: b"


@pytest.mark.unit
def test_validate_elicitation_content_top_level_scalars_use_the_type_check() -> None:
    """Top-level number rejects bool; top-level integer is checked."""
    assert _validate_elicitation_content(2.5, {"type": "number"}) == 2.5
    assert _validate_elicitation_content(2.0, {"type": "integer"}) == 2.0
    for schema, value in [({"type": "number"}, True), ({"type": "integer"}, 1.5), ({"type": "integer"}, "1")]:
        with pytest.raises(MCPError) as exc_info:
            _validate_elicitation_content(value, schema)
        assert exc_info.value.code == -32602


_SECRET_CASES = [
    ({"type": "string"}, 987654),
    ({"type": "number"}, "SECRETVALUE"),
    ({"type": "integer"}, 98765.5),
    ({"type": "boolean"}, "SECRETVALUE"),
    ({"type": "array"}, "SECRETVALUE"),
    ({"type": "string", "minLength": 99}, "SECRETVALUE"),
    ({"type": "string", "maxLength": 3}, "SECRETVALUE"),
    ({"type": "string", "pattern": "^[0-9]$"}, "SECRETVALUE"),
    ({"type": "number", "minimum": 5}, -987654),
    ({"type": "number", "maximum": 5}, 987654),
    ({"type": "array", "minItems": 5}, ["SECRETVALUE"]),
    ({"type": "array", "maxItems": 1}, ["SECRETVALUE", "SECRETVALUE"]),
    ({"type": "string", "format": "email"}, "SECRETVALUE"),
    ({"type": "string", "format": "uri"}, "SECRETVALUE"),
    ({"type": "string", "format": "date"}, "SECRETVALUE"),
    ({"type": "string", "format": "date-time"}, "SECRETVALUE"),
    ({"type": "string", "enum": ["a"]}, "SECRETVALUE"),
]


@pytest.mark.unit
@pytest.mark.parametrize(("prop", "value"), _SECRET_CASES)
def test_validate_elicitation_content_errors_never_echo_the_client_value(prop: dict, value: object) -> None:
    """No error message contains the rejected client value."""
    with pytest.raises(MCPError) as exc_info:
        _check(prop, value)

    message = exc_info.value.message
    assert "SECRETVALUE" not in message
    assert "987654" not in message
    assert "98765.5" not in message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_returns_stripped_content_for_legacy_elicitation() -> None:
    """ElicitationManager.create returns content without keys the schema does not declare."""
    schema = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}

    result = await _elicit_with_response(schema, {"action": "accept", "content": {"name": "Ada", "confirm": True}})

    assert result == {"action": "accept", "content": {"name": "Ada"}}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_decline_with_invalid_content_is_unaffected_by_validation() -> None:
    """A decline keeps its content untouched and is not validated."""
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}}

    result = await _elicit_with_response(schema, {"action": "decline", "content": {"n": "x", "extra": 1}})

    assert result == {"action": "decline", "content": {"n": "x", "extra": 1}}


@pytest.mark.unit
def test_validate_elicitation_content_pattern_dollar_rejects_trailing_newline() -> None:
    """A ``$`` anchor matches only at the end, as in ECMA-262, so a trailing newline fails."""
    assert _check({"type": "string", "pattern": "^[a-z]+$"}, "abc") == {"f": "abc"}
    with pytest.raises(MCPError) as exc_info:
        _check({"type": "string", "pattern": "^[a-z]+$"}, "abc\n")

    assert exc_info.value.code == -32602


@pytest.mark.unit
def test_validate_elicitation_content_pattern_digit_class_is_ascii_only() -> None:
    """``\\d`` matches ASCII digits only, so Arabic-Indic digits fail."""
    assert _check({"type": "string", "pattern": r"^\d+$"}, "123") == {"f": "123"}
    with pytest.raises(MCPError) as exc_info:
        _check({"type": "string", "pattern": r"^\d+$"}, "١٢")

    assert exc_info.value.code == -32602


@pytest.mark.unit
def test_validate_elicitation_content_pattern_keeps_dollar_in_class_and_escape() -> None:
    """A ``$`` inside a character class or escaped is a literal, not an anchor."""
    assert _check({"type": "string", "pattern": r"^[$]a\$$"}, "$a$") == {"f": "$a$"}


@pytest.mark.unit
def test_validate_elicitation_content_keeps_undeclared_keys_when_additional_properties_allowed() -> None:
    """additionalProperties true or a schema keeps undeclared keys; false or absent strips them."""
    content = {"name": "Ada", "extra": 1}
    props = {"name": {"type": "string"}}

    assert (
        _validate_elicitation_content(content, {"type": "object", "properties": props, "additionalProperties": True})
        == content
    )
    assert (
        _validate_elicitation_content(content, {"type": "object", "properties": props, "additionalProperties": {}})
        == content
    )
    assert _validate_elicitation_content(
        content, {"type": "object", "properties": props, "additionalProperties": False}
    ) == {"name": "Ada"}


@pytest.mark.unit
def test_validate_elicitation_content_checks_array_item_type() -> None:
    """items.type is enforced on every element."""
    prop = {"type": "array", "items": {"type": "string"}}

    assert _check(prop, ["a", "b"]) == {"f": ["a", "b"]}
    with pytest.raises(MCPError) as exc_info:
        _check(prop, [1, 2])

    assert exc_info.value.code == -32602
    assert exc_info.value.message == "Elicitation content field 'f' has an item that is not a string"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pattern", "good", "bad"),
    [("^[]$]$", "$", "x"), ("^[^]$]$", "b", "$"), ("^[ab$]$", "$", "x"), ("^[^^]$", "b", "b\n"), ("^[a]$", "a", "a\n")],
)
def test_validate_elicitation_content_pattern_tracks_where_a_class_ends(pattern: str, good: str, bad: str) -> None:
    """``$`` is a literal inside a class, also after a leading ``]``, and an end anchor right after it."""
    prop = {"type": "string", "pattern": pattern}

    assert _check(prop, good) == {"f": good}
    with pytest.raises(MCPError) as exc_info:
        _check(prop, bad)

    assert exc_info.value.code == -32602
