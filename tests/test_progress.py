"""Tests for progress injection, delivery, and error handling.

Covers:
- ProgressCallback injectable into tool handler signatures
- Stateful: progress emitted as notifications/progress via SSE
- Stateless: progress silently dropped (no-op, tool continues normally)
- Tools without progress parameter unaffected
- Progress callback errors logged; tool continues
- notifications/cancelled stores cancellation token
- Tools can check is_cancelled() between iterations via progress callback
"""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import FastAPI

from fastapi_mcp_router import InMemorySessionStore, MCPToolRegistry, ProgressCallback, ToolContext, create_mcp_router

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
    """Create a stateful FastAPI app backed by InMemorySessionStore."""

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


async def _initialize_session(client: httpx.AsyncClient) -> str:
    """Send initialize request and return the Mcp-Session-Id header value.

    Args:
        client: Configured httpx.AsyncClient for the stateful app.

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
# ProgressCallback injected into tool signature
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_progress_callback_injected_as_callable() -> None:
    """registry.call_tool() injects a callable for progress: ProgressCallback param."""
    registry = MCPToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def progress_tool(progress: ProgressCallback) -> dict:
        """Tool that captures the injected progress callable."""
        received.append(progress)
        return {"ok": True}

    await registry.call_tool("progress_tool", {})

    assert len(received) == 1
    cb = received[0]
    assert callable(cb), "progress must be callable"
    # No-op: calling it must not raise
    progress_cb: ProgressCallback = cb  # type: ignore[assignment]
    await progress_cb(1, 10, "step")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_progress_callback_not_in_schema() -> None:
    """progress: ProgressCallback is excluded from the tool's input schema."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def schema_tool(value: str, progress: ProgressCallback) -> dict:
        """Tool with both a user param and a progress param."""
        return {"value": value}

    tools = registry.list_tools()
    assert len(tools) == 1
    schema_props = tools[0]["inputSchema"]["properties"]  # type: ignore[index]
    assert "value" in schema_props, "user param must appear in schema"
    assert "progress" not in schema_props, "ProgressCallback must be excluded from schema"


# ---------------------------------------------------------------------------
# Stateful progress emitted as notifications/progress via SSE
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateful_progress_enqueued_as_notification() -> None:
    """Tool calling progress in stateful mode enqueues notifications/progress."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def reporting_tool(progress: ProgressCallback) -> dict:
        """Tool that emits a progress notification."""
        await progress(1, 10, "step 1")
        return {"done": True}

    store = InMemorySessionStore()
    app = _make_stateful_app(registry, store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)

        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "reporting_tool",
                    "arguments": {},
                    "_meta": {"progressToken": "tok-1"},
                },
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body, f"Expected result, got: {body}"

    messages = await store.dequeue_messages(session_id)
    assert len(messages) == 1
    notification = messages[0]
    assert notification["jsonrpc"] == "2.0"
    assert notification["method"] == "notifications/progress"
    params = notification["params"]
    assert params["progressToken"] == "tok-1"
    assert params["progress"] == 1
    assert params["total"] == 10
    assert params["message"] == "step 1"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateful_progress_without_token_emits_nothing() -> None:
    """Without _meta.progressToken no progress notification is queued and the tool still returns."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def reporting_tool_no_token(progress: ProgressCallback) -> dict:
        """Tool that reports progress without a client-supplied token."""
        await progress(2, 5, None)
        return {"done": True}

    store = InMemorySessionStore()
    app = _make_stateful_app(registry, store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)

        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 42,
                "method": "tools/call",
                "params": {"name": "reporting_tool_no_token", "arguments": {}},
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    assert "result" in resp.json()
    assert await store.dequeue_messages(session_id) == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateful_progress_echoes_integer_token_unchanged() -> None:
    """An integer progressToken is echoed on the wire as the same integer."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def int_token_tool(progress: ProgressCallback) -> dict:
        """Tool that emits one progress notification."""
        await progress(1, 2, None)
        return {"done": True}

    store = InMemorySessionStore()
    app = _make_stateful_app(registry, store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)

        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "int_token_tool",
                    "arguments": {},
                    "_meta": {"progressToken": 42},
                },
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    messages = await store.dequeue_messages(session_id)
    assert len(messages) == 1
    token = messages[0]["params"]["progressToken"]
    assert token == 42
    assert isinstance(token, int)


# ---------------------------------------------------------------------------
# Stateless progress silently dropped
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateless_progress_dropped_tool_continues() -> None:
    """Progress calls in stateless mode are no-ops; tool returns its result."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def stateless_progress_tool(progress: ProgressCallback) -> dict:
        """Tool that calls progress multiple times in stateless mode."""
        await progress(1, 3, "first")
        await progress(2, 3, "second")
        await progress(3, 3, "third")
        return {"result": "complete"}

    app = _make_stateless_app(registry)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "stateless_progress_tool", "arguments": {}},
            },
            headers=_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body, f"Expected result key, got: {body}"
    assert body["result"].get("isError") is not True
    content_text = body["result"]["content"][0]["text"]
    content = json.loads(content_text)
    assert content == {"result": "complete"}


# ---------------------------------------------------------------------------
# Tools without progress parameter unaffected
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tool_without_progress_stateless_unaffected() -> None:
    """Tool with no progress parameter works normally in stateless mode."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def no_progress_tool(value: str) -> dict:
        """Tool with no progress parameter."""
        return {"echo": value}

    app = _make_stateless_app(registry)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "no_progress_tool", "arguments": {"value": "hello"}},
            },
            headers=_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    assert body["result"].get("isError") is not True
    content = json.loads(body["result"]["content"][0]["text"])
    assert content == {"echo": "hello"}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tool_without_progress_stateful_unaffected() -> None:
    """Tool with no progress parameter works normally in stateful mode."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def no_progress_stateful(value: str) -> dict:
        """Tool with no progress parameter in stateful mode."""
        return {"echo": value}

    store = InMemorySessionStore()
    app = _make_stateful_app(registry, store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)

        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "no_progress_stateful", "arguments": {"value": "world"}},
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    assert body["result"].get("isError") is not True
    content = json.loads(body["result"]["content"][0]["text"])
    assert content == {"echo": "world"}


# ---------------------------------------------------------------------------
# Progress callback error logged; tool continues
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_progress_error_does_not_break_tool() -> None:
    """enqueue_message raising RuntimeError is swallowed; tool returns result."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def error_progress_tool(progress: ProgressCallback) -> dict:
        """Tool that calls progress; enqueue raises RuntimeError."""
        await progress(1, 2, "step")
        return {"finished": True}

    store = InMemorySessionStore()
    app = _make_stateful_app(registry, store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)

        with patch.object(store, "enqueue_message", new_callable=AsyncMock) as mock_enqueue:
            mock_enqueue.side_effect = RuntimeError("storage failure")

            resp = await client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "error_progress_tool", "arguments": {}},
                },
                headers={**_HEADERS, "Mcp-Session-Id": session_id},
            )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body, f"Expected result, got: {body}"
    assert body["result"].get("isError") is not True
    content = json.loads(body["result"]["content"][0]["text"])
    assert content == {"finished": True}


# ---------------------------------------------------------------------------
# notifications/cancelled stores cancellation token
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cancelled_notification_stores_token() -> None:
    """notifications/cancelled marks the tools/call id as cancelled in the tracker.

    Cancellation is keyed on the tools/call JSON-RPC id (not the progress token);
    a later call with that id sees asyncio.CancelledError from the progress callback.
    """
    registry = MCPToolRegistry()
    cancelled_error_raised: list[bool] = []

    @registry.tool()
    async def verify_cancel_tool(progress: ProgressCallback) -> dict:
        """Tool that detects CancelledError from the progress callback."""
        try:
            await progress(1, 10, "check")
            cancelled_error_raised.append(False)
        except asyncio.CancelledError:
            cancelled_error_raised.append(True)
        return {"checked": True}

    store = InMemorySessionStore()
    app = _make_stateful_app(registry, store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)

        # Send the cancellation notification for the tools/call id "tool-call-99"
        cancel_resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": "tool-call-99"},
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )
        assert cancel_resp.status_code == 202

        # Verify the cancellation was stored: the progress callback must raise
        # CancelledError because the call id matches the cancelled requestId
        # (the progressToken "req-99" is unrelated to cancellation).
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": "tool-call-99",
                "method": "tools/call",
                "params": {
                    "name": "verify_cancel_tool",
                    "arguments": {},
                    "_meta": {"progressToken": "req-99"},
                },
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body, f"Expected result, got: {body}"
    assert cancelled_error_raised == [True], "Token not stored: progress callback did not raise CancelledError"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancelled_notification_stateless_returns_202() -> None:
    """notifications/cancelled in stateless mode returns 202 without error."""
    registry = MCPToolRegistry()
    app = _make_stateless_app(registry)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        cancel_resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": "req-1"},
            },
            headers=_HEADERS,
        )

    assert cancel_resp.status_code == 202


# ---------------------------------------------------------------------------
# Tools can check is_cancelled() via progress callback
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_progress_callback_raises_cancelled_error_when_token_cancelled() -> None:
    """progress callback raises asyncio.CancelledError when the tools/call id is cancelled."""
    registry = MCPToolRegistry()
    cancelled_error_raised: list[bool] = []

    @registry.tool()
    async def cancellable_tool(progress: ProgressCallback) -> dict:
        """Tool that catches CancelledError from progress callback."""
        try:
            await progress(1, 10, "check")
            cancelled_error_raised.append(False)
        except asyncio.CancelledError:
            cancelled_error_raised.append(True)
        return {"checked": True}

    store = InMemorySessionStore()
    app = _make_stateful_app(registry, store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)

        # Send cancellation for the tools/call id (3) we will use
        await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": 3},
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

        # Call the tool with id 3; the progress token is unrelated to cancellation
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "cancellable_tool",
                    "arguments": {},
                    "_meta": {"progressToken": "tok-cancel"},
                },
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body, f"Expected result, got: {body}"
    # Tool must have received CancelledError from the progress callback
    assert cancelled_error_raised == [True], "Expected CancelledError to be raised in progress callback"
    # A cancelled request must not enqueue any progress notification
    queued = await store.dequeue_messages(session_id)
    assert not [m for m in queued if m.get("method") == "notifications/progress"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_progress_callback_no_cancelled_error_when_not_cancelled() -> None:
    """progress callback does not raise when request is not cancelled."""
    registry = MCPToolRegistry()
    cancelled_error_raised: list[bool] = []

    @registry.tool()
    async def non_cancelled_tool(progress: ProgressCallback) -> dict:
        """Tool that checks if progress raises unexpectedly."""
        try:
            await progress(1, 10, "step")
            cancelled_error_raised.append(False)
        except asyncio.CancelledError:
            cancelled_error_raised.append(True)
        return {"checked": True}

    store = InMemorySessionStore()
    app = _make_stateful_app(registry, store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)

        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 5,
                "method": "tools/call",
                "params": {
                    "name": "non_cancelled_tool",
                    "arguments": {},
                    "_meta": {"progressToken": "tok-active"},
                },
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    assert cancelled_error_raised == [False], "CancelledError must not be raised when not cancelled"
    # Positive control: an uncancelled request does enqueue exactly one progress notification
    queued = await store.dequeue_messages(session_id)
    progress_msgs = [m for m in queued if m.get("method") == "notifications/progress"]
    assert len(progress_msgs) == 1
    assert progress_msgs[0]["params"]["progressToken"] == "tok-active"


# ---------------------------------------------------------------------------
# Cancellation key is (session id, request id)
# ---------------------------------------------------------------------------


def _make_cancel_probe_registry(seen: list[bool]) -> MCPToolRegistry:
    """Build a registry whose tool records whether progress raised CancelledError."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def probe_tool(progress: ProgressCallback) -> dict:
        """Record whether the progress callback signals cancellation."""
        try:
            await progress(1, 2, None)
            seen.append(False)
        except asyncio.CancelledError:
            seen.append(True)
        return {"ok": True}

    return registry


async def _cancel(client: httpx.AsyncClient, session_id: str, request_id: str | int) -> None:
    """Post notifications/cancelled for request_id within a session."""
    resp = await client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": request_id}},
        headers={**_HEADERS, "Mcp-Session-Id": session_id},
    )
    assert resp.status_code == 202


async def _call_probe(
    client: httpx.AsyncClient,
    session_id: str,
    request_id: str | int,
    token: str | None = None,
) -> None:
    """Call probe_tool with an optional progress token."""
    params: dict[str, object] = {"name": "probe_tool", "arguments": {}}
    if token is not None:
        params["_meta"] = {"progressToken": token}
    resp = await client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": params},
        headers={**_HEADERS, "Mcp-Session-Id": session_id},
    )
    assert resp.status_code == 200
    assert "result" in resp.json()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cancelling_token_value_does_not_cancel_request() -> None:
    """Cancelling a requestId equal to the progress token, not the call id, has no effect."""
    seen: list[bool] = []
    store = InMemorySessionStore()
    app = _make_stateful_app(_make_cancel_probe_registry(seen), store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        await _cancel(client, session_id, "tok-x")
        await _call_probe(client, session_id, 5, token="tok-x")

    assert seen == [False]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cancellation_is_scoped_to_session() -> None:
    """Session A cancelling id 7 does not cancel session B's id 7."""
    seen: list[bool] = []
    store = InMemorySessionStore()
    app = _make_stateful_app(_make_cancel_probe_registry(seen), store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_a = await _initialize_session(client)
        session_b = await _initialize_session(client)
        await _cancel(client, session_a, 7)
        await _call_probe(client, session_b, 7)

    assert seen == [False]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_reused_id_not_precancelled_after_uncancelled_call() -> None:
    """A cancellation landing in flight on a tool that never reports progress is cleared at call end."""
    seen: list[bool] = []
    store = InMemorySessionStore()
    registry = _make_cancel_probe_registry(seen)
    release = asyncio.Event()
    started = asyncio.Event()

    @registry.tool()
    async def slow_tool() -> dict:
        """Wait until released without ever calling progress."""
        started.set()
        await release.wait()
        return {"ok": True}

    app = _make_stateful_app(registry, store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        headers = {**_HEADERS, "Mcp-Session-Id": session_id}
        first = asyncio.create_task(
            client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 9,
                    "method": "tools/call",
                    "params": {"name": "slow_tool", "arguments": {}},
                },
                headers=headers,
            )
        )
        await asyncio.wait_for(started.wait(), timeout=5)
        await _cancel(client, session_id, 9)
        release.set()
        assert "result" in (await first).json()

        await _call_probe(client, session_id, 9)

    assert seen == [False]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cancelled_request_without_token_raises_and_emits_nothing() -> None:
    """Progress checks cancellation even without a progressToken, and queues no notification."""
    seen: list[bool] = []
    store = InMemorySessionStore()
    app = _make_stateful_app(_make_cancel_probe_registry(seen), store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        await _cancel(client, session_id, 11)
        await _call_probe(client, session_id, 11)

    assert seen == [True]
    assert await store.dequeue_messages(session_id) == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cancelled_request_id_zero_is_cancelled() -> None:
    """A JSON-RPC id of 0 can be cancelled."""
    seen: list[bool] = []
    store = InMemorySessionStore()
    app = _make_stateful_app(_make_cancel_probe_registry(seen), store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        await _cancel(client, session_id, 0)
        await _call_probe(client, session_id, 0)

    assert seen == [True]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cancellation_through_ctx_report_progress() -> None:
    """ctx.report_progress raises CancelledError for a cancelled tools/call id."""
    registry = MCPToolRegistry()
    seen: list[bool] = []

    @registry.tool()
    async def ctx_tool(ctx: ToolContext) -> dict:
        """Record whether ctx.report_progress signals cancellation."""
        try:
            await ctx.report_progress(1, 2, None)
            seen.append(False)
        except asyncio.CancelledError:
            seen.append(True)
        return {"ok": True}

    store = InMemorySessionStore()
    app = _make_stateful_app(registry, store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        await _cancel(client, session_id, 12)
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 12,
                "method": "tools/call",
                "params": {"name": "ctx_tool", "arguments": {}, "_meta": {"progressToken": "t"}},
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    assert seen == [True]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cancellation_on_sse_tools_call_path() -> None:
    """Cancellation applies when tools/call is answered over text/event-stream."""
    seen: list[bool] = []
    store = InMemorySessionStore()
    app = _make_stateful_app(_make_cancel_probe_registry(seen), store)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        await _cancel(client, session_id, 13)
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 13,
                "method": "tools/call",
                "params": {"name": "probe_tool", "arguments": {}, "_meta": {"progressToken": "t"}},
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id, "Accept": "text/event-stream"},
        )

    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]
    assert seen == [True]
