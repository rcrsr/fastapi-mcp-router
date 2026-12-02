"""Tests for SamplingManager: request enqueue, response correlation, timeout, and mode checks.

Covers:
- sampling/createMessage sends request to client via SSE
- Client sampling response correlated by request ID
- 60s sampling timeout produces MCPError -32603
- Sampling requires stateful=True + sampling_enabled=True
- Timeout test variant: a short-timeout patch also yields MCPError -32603
- Sampling without stateful mode (no session_store) → MCPError -32601
- Sampling without sampling_enabled=True → MCPError -32601
- Sampling timeout (60s) → MCPError -32603
"""

import asyncio
from typing import cast
from unittest.mock import patch

import httpx2
import pytest
from fastapi import FastAPI

from fastapi_mcp_router import InMemorySessionStore, MCPError, MCPToolRegistry, create_mcp_router
from fastapi_mcp_router.session import SamplingManager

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


def _make_sampling_app(
    registry: MCPToolRegistry,
    store: InMemorySessionStore,
) -> FastAPI:
    """Create a stateful FastAPI app with sampling_enabled=True."""

    async def auth_validator(api_key: str | None, bearer_token: str | None) -> bool:
        """Accept requests with X-API-Key: test-key."""
        return api_key == "test-key"

    app = FastAPI()
    router = create_mcp_router(
        registry,
        session_store=store,
        stateful=True,
        sampling_enabled=True,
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
# sampling/createMessage enqueues request into session queue
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sampling_createMessage_enqueues_request() -> None:
    """create_message() enqueues a sampling/createMessage JSON-RPC request."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = SamplingManager(store, sampling_enabled=True)

    async def respond_after_dequeue() -> None:
        """Dequeue the sampling request and resolve the future."""
        await asyncio.sleep(0.01)
        msgs = await store.dequeue_messages(session.session_id)
        assert len(msgs) == 1, f"Expected 1 queued message, got {len(msgs)}"
        assert msgs[0]["method"] == "sampling/createMessage"
        request_id = msgs[0]["id"]
        manager.handle_response(
            request_id,
            {"model": "test-model", "role": "assistant", "content": {"type": "text", "text": "hi"}},
        )

    task = asyncio.create_task(respond_after_dequeue())
    await manager.create_message(
        session.session_id,
        messages=[{"role": "user", "content": {"type": "text", "text": "hello"}}],
    )
    await task


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sampling_createMessage_params_structure() -> None:
    """Enqueued request contains jsonrpc, method, id, and params fields."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = SamplingManager(store, sampling_enabled=True)

    messages = [{"role": "user", "content": {"type": "text", "text": "test"}}]
    captured: list[dict[str, object]] = []

    async def respond() -> None:
        """Capture the enqueued request and resolve the pending future."""
        await asyncio.sleep(0.01)
        msgs = await store.dequeue_messages(session.session_id)
        captured.extend(msgs)
        request_id = msgs[0]["id"]
        manager.handle_response(
            request_id,
            {"model": "m", "role": "assistant", "content": {"type": "text", "text": "ok"}},
        )

    task = asyncio.create_task(respond())
    await manager.create_message(session.session_id, messages=messages, max_tokens=None)
    await task

    assert len(captured) == 1
    request = captured[0]
    assert request["jsonrpc"] == "2.0"
    assert request["method"] == "sampling/createMessage"
    assert "id" in request
    assert request["params"] == {"messages": messages}


# ---------------------------------------------------------------------------
# Client sampling response correlated by request ID
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sampling_response_correlated_by_id() -> None:
    """handle_response() resolves the create_message future by request ID."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = SamplingManager(store, sampling_enabled=True)
    expected_response = {
        "model": "claude-3-5-sonnet",
        "role": "assistant",
        "content": {"type": "text", "text": "hello"},
    }

    async def respond_after_delay() -> None:
        """Dequeue sampling request, then resolve future with the expected response."""
        await asyncio.sleep(0.01)
        msgs = await store.dequeue_messages(session.session_id)
        request_id = msgs[0]["id"]
        manager.handle_response(request_id, expected_response)

    task = asyncio.create_task(respond_after_delay())
    result = await manager.create_message(
        session.session_id,
        messages=[{"role": "user", "content": {"type": "text", "text": "hi"}}],
    )
    await task

    assert result == expected_response


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sampling_handle_response_unknown_id_is_silent() -> None:
    """handle_response() with unknown request_id does not raise."""
    store = InMemorySessionStore()
    manager = SamplingManager(store, sampling_enabled=True)
    # Must not raise for an unknown or stale request ID
    manager.handle_response("unknown-id", {"model": "m", "role": "assistant", "content": {}})


# ---------------------------------------------------------------------------
# Sampling timeout → MCPError -32603
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sampling_timeout_raises_mcp_error() -> None:
    """create_message() raises MCPError(-32603) when future times out."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = SamplingManager(store, sampling_enabled=True)

    with patch("fastapi_mcp_router.session._SAMPLING_TIMEOUT", 0.001), pytest.raises(MCPError) as exc_info:
        await manager.create_message(
            session.session_id,
            messages=[{"role": "user", "content": {"type": "text", "text": "timeout"}}],
        )

    assert exc_info.value.code == -32603


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sampling_timeout_error_code_is_32603() -> None:
    """Timeout variant — MCPError code is exactly -32603."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = SamplingManager(store, sampling_enabled=True)

    with patch("fastapi_mcp_router.session._SAMPLING_TIMEOUT", 0.001), pytest.raises(MCPError) as exc_info:
        await manager.create_message(
            session.session_id,
            messages=[{"role": "user", "content": {"type": "text", "text": "ac80"}}],
        )

    error = exc_info.value
    assert error.code == -32603
    assert "timed out" in error.message.lower()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sampling_timeout_cleans_up_pending() -> None:
    """After timeout, the request_id is removed from _pending."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = SamplingManager(store, sampling_enabled=True)

    with patch("fastapi_mcp_router.session._SAMPLING_TIMEOUT", 0.001), pytest.raises(MCPError):
        await manager.create_message(
            session.session_id,
            messages=[{"role": "user", "content": {"type": "text", "text": "cleanup"}}],
        )

    assert len(manager._pending) == 0, "_pending must be empty after timeout"


# ---------------------------------------------------------------------------
# sampling_enabled=False → MCPError -32601
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sampling_disabled_raises_mcp_error_32601() -> None:
    """create_message() raises MCPError(-32601) when sampling_enabled=False."""
    store = InMemorySessionStore()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    manager = SamplingManager(store, sampling_enabled=False)

    with pytest.raises(MCPError) as exc_info:
        await manager.create_message(
            session.session_id,
            messages=[{"role": "user", "content": {"type": "text", "text": "disabled"}}],
        )

    assert exc_info.value.code == -32601


# ---------------------------------------------------------------------------
# No session_store → MCPError -32601 at construction
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_sampling_manager_requires_session_store() -> None:
    """SamplingManager(session_store=None) raises MCPError(-32601)."""
    with pytest.raises(MCPError) as exc_info:
        SamplingManager(session_store=None, sampling_enabled=True)

    assert exc_info.value.code == -32601


# ---------------------------------------------------------------------------
# Sampling requires stateful=True + sampling_enabled=True (integration)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sampling_tool_in_stateless_router_raises_mcp_error() -> None:
    """Tool with required sampling_manager param in stateless mode → MCPError -32601."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def tool_needs_sampling(sampling_manager: SamplingManager) -> dict:
        """Tool requiring a SamplingManager injection."""
        return {"ok": True}

    app = _make_stateless_app(registry)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "tool_needs_sampling", "arguments": {}},
            },
            headers=_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "error" in body, f"Expected error, got: {body}"
    assert body["error"]["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sampling_tool_with_sampling_disabled_raises_mcp_error() -> None:
    """Tool calling create_message when sampling_enabled=False → MCPError -32601."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def tool_calls_sampling(sampling_manager: SamplingManager) -> dict:
        """Tool that attempts to call sampling even when disabled."""
        await sampling_manager.create_message(
            "dummy-session",
            messages=[{"role": "user", "content": {"type": "text", "text": "test"}}],
        )
        return {"ok": True}

    store = InMemorySessionStore()

    async def auth_validator(api_key: str | None, bearer_token: str | None) -> bool:
        """Accept requests with X-API-Key: test-key."""
        return api_key == "test-key"

    # sampling_enabled=False: SamplingManager is created but disabled
    app = FastAPI()
    router = create_mcp_router(
        registry,
        session_store=store,
        stateful=True,
        sampling_enabled=False,
        auth_validator=auth_validator,
    )
    app.include_router(router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)

        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "tool_calls_sampling", "arguments": {}},
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "error" in body, f"Expected error, got: {body}"
    assert body["error"]["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sampling_full_roundtrip_via_http() -> None:
    """Full HTTP roundtrip — tool enqueues request; POST result resolves it."""
    store = InMemorySessionStore()
    result_holder: list[dict] = []
    final_response = {
        "model": "claude-3-5-sonnet",
        "role": "assistant",
        "content": {"type": "text", "text": "pong"},
    }

    async def auth_validator(api_key: str | None, bearer_token: str | None) -> bool:
        """Accept requests with X-API-Key: test-key."""
        return api_key == "test-key"

    # session_id is captured in the tool closure after initialize completes.
    # Use a mutable container so the inner function can reference it.
    session_id_holder: list[str] = []

    registry = MCPToolRegistry()

    @registry.tool()
    async def sampling_tool_with_session(sampling_manager: SamplingManager) -> dict:
        """Tool that uses the session_id captured from initialize and issues a sampling request."""
        resp = await sampling_manager.create_message(
            session_id_holder[0],
            messages=[{"role": "user", "content": {"type": "text", "text": "ping"}}],
        )
        result_holder.append(resp)
        return {"sampled": True}

    app = FastAPI()
    router = create_mcp_router(
        registry,
        session_store=store,
        stateful=True,
        sampling_enabled=True,
        auth_validator=auth_validator,
    )
    app.include_router(router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        session_id_holder.append(session_id)

        async def send_sampling_response() -> None:
            """Wait for sampling request to be enqueued, then post the response."""
            await asyncio.sleep(0.02)
            msgs = await store.dequeue_messages(session_id)
            if not msgs:
                return
            sampling_req = next(
                (m for m in msgs if m.get("method") == "sampling/createMessage"),
                None,
            )
            if sampling_req is None:
                return
            await client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "result": final_response,
                    "id": sampling_req["id"],
                },
                headers={**_HEADERS, "Mcp-Session-Id": session_id},
            )

        response_task = asyncio.create_task(send_sampling_response())
        tool_resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "sampling_tool_with_session", "arguments": {}},
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )
        await response_task

    assert tool_resp.status_code == 200
    body = tool_resp.json()
    assert "result" in body, f"Expected result, got: {body}"
    assert len(result_holder) == 1
    assert result_holder[0] == final_response


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sampling_request_omits_none_params_and_keeps_max_tokens() -> None:
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    manager = SamplingManager(session_store=store, sampling_enabled=True)

    task = asyncio.create_task(manager.create_message(session.session_id, [{"role": "user"}], max_tokens=50))
    await asyncio.sleep(0.01)
    queued = await store.dequeue_messages(session.session_id)
    manager.handle_response(queued[0]["id"], {"model": "m"})
    await task

    params = queued[0]["params"]
    assert params == {"messages": [{"role": "user"}], "maxTokens": 50}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sampling_handle_error_raises_client_code() -> None:
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    manager = SamplingManager(session_store=store, sampling_enabled=True)

    task = asyncio.create_task(manager.create_message(session.session_id, [], max_tokens=5))
    await asyncio.sleep(0.01)
    queued = await store.dequeue_messages(session.session_id)
    manager.handle_error(queued[0]["id"], {"code": -1, "message": "user rejected"})

    with pytest.raises(MCPError) as exc_info:
        await task
    assert exc_info.value.code == -1
    assert exc_info.value.message == "user rejected"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sampling_send_replaces_session_queue() -> None:
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    manager = SamplingManager(session_store=store, sampling_enabled=True)
    sent: list[dict] = []

    async def send(msg: dict) -> None:
        sent.append(msg)

    task = asyncio.create_task(manager.create_message(session.session_id, [], max_tokens=5, send=send))
    await asyncio.sleep(0.01)
    manager.handle_response(sent[0]["id"], {"model": "m"})
    await task

    assert await store.dequeue_messages(session.session_id) == []
    assert sent[0]["method"] == "sampling/createMessage"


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
async def test_sampling_handle_error_normalises_malformed_error(
    error: object, expected_code: int, expected_message: str
) -> None:
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    manager = SamplingManager(session_store=store, sampling_enabled=True)

    task = asyncio.create_task(manager.create_message(session.session_id, [], max_tokens=5))
    await asyncio.sleep(0.01)
    queued = await store.dequeue_messages(session.session_id)
    manager.handle_error(queued[0]["id"], cast(dict, error))

    with pytest.raises(MCPError) as exc_info:
        await task
    assert exc_info.value.code == expected_code
    assert exc_info.value.message == expected_message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sampling_reply_from_other_session_is_ignored() -> None:
    """A reply carrying a different (or missing) session id leaves the request pending; the owner resolves it."""
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    manager = SamplingManager(session_store=store, sampling_enabled=True)

    task = asyncio.create_task(manager.create_message(session.session_id, [], max_tokens=5))
    await asyncio.sleep(0.01)
    request_id = (await store.dequeue_messages(session.session_id))[0]["id"]

    manager.handle_response(request_id, {"model": "evil"}, session_id="other")
    manager.handle_error(request_id, {"code": -1, "message": "nope"}, session_id="")
    await asyncio.sleep(0.01)
    assert not task.done()

    manager.handle_response(request_id, {"model": "m"}, session_id=session.session_id)
    assert await task == {"model": "m"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_sampling_error_message_has_control_characters_removed_and_is_truncated() -> None:
    """Client error text cannot inject log lines or inflate the JSON-RPC error."""
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    manager = SamplingManager(session_store=store, sampling_enabled=True)

    task = asyncio.create_task(manager.create_message(session.session_id, [], max_tokens=5))
    await asyncio.sleep(0.01)
    queued = await store.dequeue_messages(session.session_id)
    manager.handle_error(queued[0]["id"], {"code": -1, "message": "bad\r\nINJECTED" + "x" * 1000})

    with pytest.raises(MCPError) as exc_info:
        await task
    assert "\n" not in exc_info.value.message
    assert "\r" not in exc_info.value.message
    assert len(exc_info.value.message) <= 200


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sampling_http_reply_without_matching_session_header_is_ignored_with_202() -> None:
    """A reply POSTed with a missing or foreign Mcp-Session-Id gets 202 but does not resolve the call."""
    store = InMemorySessionStore()
    results: list[dict] = []
    session_id_holder: list[str] = []
    registry = MCPToolRegistry()

    @registry.tool()
    async def sample_tool(sampling_manager: SamplingManager) -> dict:
        """Issue a sampling request to the initialised session."""
        resp = await sampling_manager.create_message(session_id_holder[0], messages=[], max_tokens=5)
        results.append(resp)
        return {"sampled": True}

    app = _make_sampling_app(registry, store)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        session_id = await _initialize_session(client)
        other_session_id = await _initialize_session(client)
        session_id_holder.append(session_id)

        call = asyncio.create_task(
            client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "sample_tool", "arguments": {}},
                },
                headers={**_HEADERS, "Mcp-Session-Id": session_id},
            )
        )
        await asyncio.sleep(0.05)
        request_id = (await store.dequeue_messages(session_id))[0]["id"]
        reply = {"jsonrpc": "2.0", "id": request_id, "result": {"model": "m"}}

        missing = await client.post("/mcp", json=reply, headers=_HEADERS)
        foreign = await client.post("/mcp", json=reply, headers={**_HEADERS, "Mcp-Session-Id": other_session_id})
        await asyncio.sleep(0.02)
        assert missing.status_code == 202
        assert foreign.status_code == 202
        assert not call.done()

        owner = await client.post("/mcp", json=reply, headers={**_HEADERS, "Mcp-Session-Id": session_id})
        assert owner.status_code == 202
        assert (await call).status_code == 200

    assert results == [{"model": "m"}]
