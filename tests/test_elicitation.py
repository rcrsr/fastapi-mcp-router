"""Tests for ElicitationManager: request enqueue, response correlation, timeout, and mode checks.

Covers:
- elicitation/create sends request to client via SSE
- Elicitation client response includes action + optional content
- Elicitation response validated against requestedSchema
- Elicitation requires stateful mode
- Elicitation without stateful mode returns MCPError -32601
- Elicitation without stateful mode → MCPError -32601
- Elicitation timeout → MCPError -32603
"""

import asyncio
from typing import cast
from unittest.mock import patch

import httpx2
import pytest
from fastapi import FastAPI

from fastapi_mcp_router import InMemorySessionStore, MCPError, MCPToolRegistry, ToolContext, create_mcp_router
from fastapi_mcp_router.router import ElicitationManager

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_HEADERS = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}


def _make_stateless_app(registry: MCPToolRegistry) -> FastAPI:
    """Create a minimal stateless FastAPI app with API-key auth."""

    async def auth_validator(api_key: str | None, bearer_token: str | None) -> bool:
        """Accept requests with X-API-Key: test-key."""
        return api_key == "test-key"

    app = FastAPI()
    router = create_mcp_router(registry, auth_validator=auth_validator)
    app.include_router(router, prefix="/mcp")
    return app


def _make_stateful_app(
    registry: MCPToolRegistry,
    store: InMemorySessionStore,
) -> FastAPI:
    """Create a stateful FastAPI app with elicitation support."""

    async def auth_validator(api_key: str | None, bearer_token: str | None) -> bool:
        """Accept requests with X-API-Key: test-key."""
        return api_key == "test-key"

    app = FastAPI()
    router = create_mcp_router(
        registry,
        session_store=store,
        stateful=True,
        auth_validator=auth_validator,
    )
    app.include_router(router, prefix="/mcp")
    return app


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
    app = _make_stateless_app(MCPToolRegistry())
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        body = await _post_client_elicitation(client, _HEADERS)

    assert body["error"]["code"] == -32601
    assert body["error"]["message"] == "Method not found: elicitation/create"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_client_sent_elicitation_create_stateful_returns_method_not_found() -> None:
    app = _make_stateful_app(MCPToolRegistry(), InMemorySessionStore())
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
async def test_elicitation_create_enqueues_request() -> None:
    """ElicitationManager.create() enqueues an elicitation/create JSON-RPC request."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = ElicitationManager(session_store=store)

    async def respond_after_dequeue() -> None:
        """Dequeue the elicitation request and resolve the future."""
        await asyncio.sleep(0.01)
        msgs = await store.dequeue_messages(session.session_id)
        assert len(msgs) == 1, f"Expected 1 queued message, got {len(msgs)}"
        assert msgs[0]["method"] == "elicitation/create"
        request_id = msgs[0]["id"]
        manager.handle_response(
            request_id,
            {"action": "accept", "content": {"confirmed": True}},
        )

    task = asyncio.create_task(respond_after_dequeue())
    await manager.create(
        session_id=session.session_id,
        message="Please confirm your choice",
        requested_schema={"type": "object", "properties": {"confirmed": {"type": "boolean"}}},
    )
    await task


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
async def test_elicitation_response_decline_no_content() -> None:
    """Elicitation client response includes action='decline' with no content."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = ElicitationManager(session_store=store)

    async def respond_decline() -> None:
        """Resolve future with decline action."""
        await asyncio.sleep(0.01)
        msgs = await store.dequeue_messages(session.session_id)
        request_id = msgs[0]["id"]
        manager.handle_response(request_id, {"action": "decline"})

    task = asyncio.create_task(respond_decline())
    result = await manager.create(
        session_id=session.session_id,
        message="Do you accept?",
        requested_schema={"type": "object"},
    )
    await task

    assert result["action"] == "decline"
    assert result["content"] is None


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


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_schema_validation_skipped_for_decline() -> None:
    """Schema validation is skipped for action='decline' (no content to validate)."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = ElicitationManager(session_store=store)

    async def respond_decline() -> None:
        """Resolve future with decline action — validation must not run."""
        await asyncio.sleep(0.01)
        msgs = await store.dequeue_messages(session.session_id)
        request_id = msgs[0]["id"]
        manager.handle_response(request_id, {"action": "decline"})

    task = asyncio.create_task(respond_decline())
    # Must not raise even though schema has required fields.
    result = await manager.create(
        session_id=session.session_id,
        message="Provide email",
        requested_schema={
            "type": "object",
            "properties": {"email": {"type": "string"}},
            "required": ["email"],
        },
    )
    await task

    assert result["action"] == "decline"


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


_MULTI_NUMBER = {"type": "array", "items": {"type": "string", "enum": [1]}}
_BOOL_NUMBER_REJECTED = [
    ({"type": "string", "enum": [1, 2]}, True),
    ({"type": "string", "enum": [True]}, 1),
    ({"type": "string", "enum": [0]}, False),
    (_MULTI_NUMBER, [True]),
    ({"type": "string", "oneOf": [{"const": 1}]}, True),
]
_BOOL_NUMBER_ACCEPTED = [
    ({"type": "string", "enum": [1]}, 1.0),
    ({"type": "string", "enum": [True, 1]}, True),
    ({"type": "string", "enum": [True, 1]}, 1),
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
@pytest.mark.parametrize("action", ["decline", "cancel"])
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

    with patch("fastapi_mcp_router.router._ELICITATION_TIMEOUT", 0.001), pytest.raises(MCPError) as exc_info:
        await manager.create(
            session_id=session.session_id,
            message="Will you respond?",
            requested_schema={"type": "object"},
        )

    assert exc_info.value.code == -32603


@pytest.mark.unit
@pytest.mark.asyncio
async def test_elicitation_timeout_error_message_contains_timed_out() -> None:
    """Timeout MCPError message indicates that the request timed out."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = ElicitationManager(session_store=store)

    with patch("fastapi_mcp_router.router._ELICITATION_TIMEOUT", 0.001), pytest.raises(MCPError) as exc_info:
        await manager.create(
            session_id=session.session_id,
            message="Timeout test",
            requested_schema={},
        )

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

    with patch("fastapi_mcp_router.router._ELICITATION_TIMEOUT", 0.001), pytest.raises(MCPError):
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
    registry = MCPToolRegistry()

    @registry.tool()
    async def ask(ctx: ToolContext) -> str:
        """Ask the user to confirm."""
        answer = await ctx.elicit(
            "Please confirm",
            {"type": "object", "properties": {"ok": {"type": "boolean"}}},
        )
        return f"{answer['action']}:{answer['content']['ok']}"

    app = _make_stateful_app(registry, store)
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
    registry = MCPToolRegistry()

    @registry.tool()
    async def ask(ctx: ToolContext) -> str:
        """Ask the user and surface any protocol error."""
        try:
            await ctx.elicit("Please confirm", {"type": "object", "properties": {}})
        except MCPError as e:
            return f"{e.code}:{e.message}"
        return "no error"

    app = _make_stateful_app(registry, store)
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
