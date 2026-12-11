"""Tests for MCP logging/setLevel method and MCPLoggingHandler behaviour.

Covers:
- logging/setLevel sets minimum level per session
- Log notifications filtered by level, delivered via SSE
- Default log level is info
- Invalid log level → MCPError -32602
- Logging without stateful mode → MCPError -32601
"""

import logging
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock

import httpx2
import pytest
from fastapi import FastAPI, Request

from fastapi_mcp_router import (
    InMemorySessionStore,
    MCPToolRegistry,
    SessionStore,
    create_mcp_router,
)
from fastapi_mcp_router.session import MCPLoggingHandler
from fastapi_mcp_router.telemetry import log_tag

# ---------------------------------------------------------------------------
# Shared constants and helpers
# ---------------------------------------------------------------------------

_HEADERS = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}


def _make_stateful_app(store: InMemorySessionStore) -> FastAPI:
    """Create a minimal stateful FastAPI app backed by InMemorySessionStore.

    Args:
        store: InMemorySessionStore instance to use for session tracking.

    Returns:
        FastAPI app with stateful MCP router mounted at /mcp.
    """

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept requests with X-API-Key: test-key."""
        return api_key == "test-key"

    registry = MCPToolRegistry()
    router = create_mcp_router(registry, session_store=store, auth_validator=auth_validator)
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    return app


def _make_stateless_app() -> FastAPI:
    """Create a minimal stateless FastAPI app with no session_store.

    Returns:
        FastAPI app with stateless MCP router mounted at /mcp.
    """
    registry = MCPToolRegistry()
    router = create_mcp_router(registry)
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    return app


def _rpc(method: str, params: dict | None = None, rpc_id: int = 1) -> dict:
    """Build a JSON-RPC 2.0 request body.

    Args:
        method: JSON-RPC method name.
        params: Optional params dict.
        rpc_id: JSON-RPC request id, defaults to 1.

    Returns:
        JSON-RPC 2.0 formatted request dict.
    """
    body: dict = {"jsonrpc": "2.0", "id": rpc_id, "method": method}
    if params is not None:
        body["params"] = params
    return body


async def _initialize_session(client: httpx2.AsyncClient) -> str:
    """Send initialize request and return the Mcp-Session-Id header value.

    Args:
        client: Configured httpx2.AsyncClient for the stateful app.

    Returns:
        Session ID string from the Mcp-Session-Id response header.
    """
    resp = await client.post(
        "/mcp",
        json=_rpc("initialize", {"protocolVersion": "2025-06-18", "clientInfo": {}, "capabilities": {}}),
        headers=_HEADERS,
    )
    assert resp.status_code == 200, f"initialize failed: {resp.text}"
    session_id = resp.headers.get("mcp-session-id")
    assert session_id, "initialize response missing Mcp-Session-Id header"
    return session_id


# ---------------------------------------------------------------------------
# logging/setLevel sets minimum level per session
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_logging_setLevel_success() -> None:
    """logging/setLevel returns {} and does not error when level is valid."""
    store = InMemorySessionStore()
    app = _make_stateful_app(store)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)

        resp = await client.post(
            "/mcp",
            json=_rpc("logging/setLevel", {"level": "debug"}),
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "error" not in body, f"Unexpected error: {body}"
    assert "result" in body, f"Expected result, got: {body}"
    assert body["result"] == {}


# ---------------------------------------------------------------------------
# Default log level is info
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_logging_default_level_info() -> None:
    """Default minimum level is info; info-level messages enqueue, debug does not."""
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    session_id = session.session_id

    handler = MCPLoggingHandler(session_store=store)

    # info == default minimum: must enqueue
    await handler.log_message(session_id, "info", "myapp", "info message")
    # debug < info: must not enqueue
    await handler.log_message(session_id, "debug", "myapp", "debug message")

    messages = await store.dequeue_messages(session_id)
    assert len(messages) == 1, f"Expected 1 message, got {len(messages)}: {messages}"
    assert messages[0]["params"]["level"] == "info"


# ---------------------------------------------------------------------------
# Log notifications filtered by level
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_logging_level_filtering() -> None:
    """Messages below the configured minimum level are not enqueued."""
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    session_id = session.session_id

    handler = MCPLoggingHandler(session_store=store)
    handler.set_level(session_id, "warning")

    # below minimum: must not enqueue
    await handler.log_message(session_id, "info", "myapp", "info message")
    # equal to minimum: must enqueue
    await handler.log_message(session_id, "warning", "myapp", "warning message")
    # above minimum: must enqueue
    await handler.log_message(session_id, "error", "myapp", "error message")

    messages = await store.dequeue_messages(session_id)
    assert len(messages) == 2, f"Expected 2 messages, got {len(messages)}: {messages}"
    levels = [m["params"]["level"] for m in messages]
    assert "warning" in levels
    assert "error" in levels
    assert "info" not in levels


# ---------------------------------------------------------------------------
# notifications/message format verification
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_logging_notification_format() -> None:
    """Enqueued log message uses notifications/message JSON-RPC format."""
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    session_id = session.session_id

    handler = MCPLoggingHandler(session_store=store)
    await handler.log_message(session_id, "error", "audit", {"code": 42})

    messages = await store.dequeue_messages(session_id)
    assert len(messages) == 1, f"Expected 1 message, got {len(messages)}"
    msg = messages[0]

    assert msg["jsonrpc"] == "2.0"
    assert msg["method"] == "notifications/message"
    assert "params" in msg
    params = msg["params"]
    assert params["level"] == "error"
    assert params["logger"] == "audit"
    assert params["data"] == {"code": 42}


# ---------------------------------------------------------------------------
# Invalid log level → MCPError -32602
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_logging_invalid_level_returns_32602() -> None:
    """logging/setLevel with an unrecognised level returns MCPError -32602."""
    store = InMemorySessionStore()
    app = _make_stateful_app(store)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)

        resp = await client.post(
            "/mcp",
            json=_rpc("logging/setLevel", {"level": "invalid"}),
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "error" in body, f"Expected error, got: {body}"
    assert body["error"]["code"] == -32602


# ---------------------------------------------------------------------------
# Logging without stateful mode → MCPError -32601
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_logging_requires_stateful() -> None:
    """logging/setLevel on a stateless router returns MCPError -32601."""
    app = _make_stateless_app()

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_rpc("logging/setLevel", {"level": "debug"}),
            headers=_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "error" in body, f"Expected error, got: {body}"
    assert body["error"]["code"] == -32601


@pytest.mark.unit
@pytest.mark.asyncio
async def test_log_message_send_replaces_session_queue() -> None:
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    handler = MCPLoggingHandler(session_store=store)
    sent: list[dict] = []

    async def send(msg: dict) -> None:
        sent.append(msg)

    await handler.log_message(session.session_id, "error", "app", "boom", send=send)

    assert await store.dequeue_messages(session.session_id) == []
    assert sent == [
        {
            "jsonrpc": "2.0",
            "method": "notifications/message",
            "params": {"level": "error", "logger": "app", "data": "boom"},
        }
    ]


# ---------------------------------------------------------------------------
# Per-session log levels are removed on delete and bounded for expiry
# ---------------------------------------------------------------------------


class _RecordingHandler(MCPLoggingHandler):
    """MCPLoggingHandler that records every instance the router builds."""

    instances: ClassVar[list["_RecordingHandler"]] = []

    def __init__(self, session_store: InMemorySessionStore | None) -> None:
        """Record this instance, then initialise normally."""
        super().__init__(session_store)
        _RecordingHandler.instances.append(self)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_session_forgets_log_level(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ending a session with HTTP DELETE removes its stored log level."""
    _RecordingHandler.instances = []
    monkeypatch.setattr("fastapi_mcp_router.router.MCPLoggingHandler", _RecordingHandler)
    app = _make_stateful_app(InMemorySessionStore())
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        headers = {**_HEADERS, "Mcp-Session-Id": session_id}
        await client.post("/mcp", json=_rpc("logging/setLevel", {"level": "debug"}), headers=headers)
        handler = _RecordingHandler.instances[-1]
        assert session_id in handler._levels

        resp = await client.delete("/mcp", headers=headers)

    assert resp.status_code == 204
    assert session_id not in handler._levels


@pytest.mark.unit
@pytest.mark.asyncio
async def test_set_level_evicts_least_recently_used_past_store_cap(caplog: pytest.LogCaptureFixture) -> None:
    """With max_sessions=2, a third level evicts the first; its debug logs drop at the default level."""
    handler = MCPLoggingHandler(InMemorySessionStore(max_sessions=2))
    sent: list[str] = []

    async def record(message: object) -> None:
        """Record that a notification was delivered."""
        sent.append("delivered")

    with caplog.at_level(logging.DEBUG, logger="fastapi_mcp_router.session"):
        for sid in ("a", "b", "c"):
            handler.set_level(sid, "debug")

    assert log_tag("a") in caplog.text
    assert "default: a" not in caplog.text
    delivered = {}
    for sid in ("a", "b", "c"):
        sent.clear()
        await handler.log_message(sid, "debug", "app", "x", send=record)
        delivered[sid] = bool(sent)

    assert delivered == {"a": False, "b": True, "c": True}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_log_message_hit_protects_level_from_eviction() -> None:
    """A log_message for an existing entry marks it used so the other entry is evicted first."""
    store = InMemorySessionStore(max_sessions=2)
    handler = MCPLoggingHandler(store)
    handler.set_level("a", "debug")
    handler.set_level("b", "debug")

    await handler.log_message("a", "debug", "app", "x", send=_discard)
    handler.set_level("c", "debug")

    assert "a" in handler._levels
    assert "b" not in handler._levels
    assert "c" in handler._levels


async def _discard(_message: object) -> None:
    """Accept and ignore a notification."""


@pytest.mark.unit
def test_handler_bounds_levels_at_default_without_store_cap() -> None:
    """A store without max_sessions, or with None, bounds levels at 10,000."""
    store = InMemorySessionStore(max_sessions=None)
    bare_store = MagicMock(spec=SessionStore)
    bare_store.wait_for_messages = AsyncMock(return_value=[])
    assert not hasattr(bare_store, "max_sessions")
    bare = MCPLoggingHandler(bare_store)

    for handler in (MCPLoggingHandler(store), bare):
        for i in range(10_001):
            handler.set_level(f"s{i}", "debug")
        assert len(handler._levels) == 10_000
        assert "s0" not in handler._levels


@pytest.mark.unit
def test_forget_unknown_session_is_noop() -> None:
    """forget on an id with no stored level does nothing and does not raise."""
    handler = MCPLoggingHandler(InMemorySessionStore())

    handler.forget("missing")

    assert handler._levels == {}
