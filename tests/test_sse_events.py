"""SSE event delivery tests for the MCP router.

Tests the event_subscriber integration in the SSE GET /mcp endpoint.

Each test verifies one behaviour. Integration tests use
SseCapture middleware (ASGI wrapping) to intercept streaming responses
without blocking on the infinite keepalive loop.
"""

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from typing import Any
from unittest.mock import patch
from uuid import UUID, uuid4

import httpx2
import pytest
from fastapi import FastAPI, Request

from fastapi_mcp_router import AuthConfig, MCPRouter, SessionCallbacks, SessionConfig
from fastapi_mcp_router.telemetry import log_tag
from fastapi_mcp_router.types import EventSubscriber, MCPSessionData
from tests.conftest import SseCapture, bearer_identity


def _build_stateful_app(
    event_subscriber: EventSubscriber | None = None,
) -> tuple[FastAPI, dict[str, MCPSessionData]]:
    """Construct a stateful FastAPI app with optional event_subscriber.

    Args:
        event_subscriber: Optional subscriber to pass to the session config.

    Returns:
        Tuple of (FastAPI app, session_store dict).
    """
    session_store: dict[str, MCPSessionData] = {}

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept all Bearer token requests."""
        return bearer_token is not None

    async def getter(session_id: str) -> MCPSessionData | None:
        """Return session data or None when absent from store.

        Args:
            session_id: Session identifier to look up.

        Returns:
            MCPSessionData if found, None otherwise.
        """
        return session_store.get(session_id)

    async def creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
        """Generate a UUID v4 session ID and store MCPSessionData.

        Args:
            oauth_client_id: UUID of the OAuth client, or None.
            connection_id: UUID of the connection, or None.

        Returns:
            The new session ID string.
        """
        session_id = str(uuid4())
        session_store[session_id] = MCPSessionData(
            session_id=session_id,
            oauth_client_id=oauth_client_id,
            connection_id=connection_id,
            last_event_id=0,
            created_at=datetime.now(UTC),
        )
        return session_id

    fastapi_app = FastAPI()

    @fastapi_app.middleware("http")
    async def set_bearer_state(request: Request, call_next: Any) -> Any:
        """Set oauth_client_id and connection_id on request.state for Bearer tokens."""
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            request.state.oauth_client_id, request.state.connection_id = bearer_identity(auth_header)
        return await call_next(request)

    mcp_router = MCPRouter(
        auth=AuthConfig(validator=auth_validator),
        sessions=SessionConfig(
            callbacks=SessionCallbacks(getter, creator), event_subscriber=event_subscriber, legacy_sse=True
        ),
    )
    fastapi_app.include_router(mcp_router, prefix="/mcp")

    return fastapi_app, session_store


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_session(client: httpx2.AsyncClient) -> str:
    """Send an initialize POST and return the Mcp-Session-Id header value.

    Args:
        client: Configured AsyncClient for the stateful app.

    Returns:
        Session ID string from the Mcp-Session-Id response header.
    """
    response = await client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
            "id": 1,
        },
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "Authorization": "Bearer test-token",
        },
    )
    assert response.status_code == 200, f"initialize failed: {response.text}"
    return response.headers["Mcp-Session-Id"]


async def _run_sse_capture(
    app: FastAPI,
    headers: dict[str, str],
    *,
    settle_seconds: float = 0.05,
) -> SseCapture:
    """Run a GET /mcp request against app wrapped in SseCapture, cancel after headers arrive.

    Creates a fresh SseCapture wrapping app, runs the GET in a background task,
    awaits the headers_received event, waits settle_seconds for body chunks,
    then cancels the task.

    Args:
        app: FastAPI app to wrap in SseCapture.
        headers: HTTP headers to send with the GET request.
        settle_seconds: Extra seconds to wait after headers arrive.

    Returns:
        SseCapture instance populated with status_code, headers, and chunks.
    """
    capture = SseCapture(app)
    transport = httpx2.ASGITransport(app=capture)

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        task = asyncio.create_task(client.get("/mcp", headers=headers))

        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(capture.headers_received.wait()), timeout=5.0)

        if settle_seconds > 0:
            await asyncio.sleep(settle_seconds)

        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    return capture


# ---------------------------------------------------------------------------
# event_subscriber events delivered in SSE stream
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_delivers_subscriber_events() -> None:
    """SSE stream delivers events emitted by event_subscriber.

    Creates an event_subscriber that yields one event, verifies the SSE
    stream body contains the event data payload.
    """
    received_calls: list[tuple[str, int | None]] = []

    async def event_subscriber(
        session_id: str,
        last_event_id: int | None,
    ) -> AsyncGenerator[tuple[int, dict]]:
        """Yield one event then stop.

        Args:
            session_id: MCP session ID.
            last_event_id: Last-Event-ID value from header, or None.
        """
        received_calls.append((session_id, last_event_id))
        yield (1, {"jsonrpc": "2.0", "method": "notifications/tools/list_changed", "params": {}})

    fastapi_app, _ = _build_stateful_app(event_subscriber=event_subscriber)
    transport = httpx2.ASGITransport(app=fastapi_app)

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _create_session(client)

    capture = await _run_sse_capture(
        fastapi_app,
        headers={
            "Authorization": "Bearer test-token",
            "Mcp-Session-Id": session_id,
        },
        settle_seconds=0.1,
    )

    assert capture.status_code == 200
    full_content = "".join(capture.chunks)
    assert "notifications/tools/list_changed" in full_content, (
        f"Event payload not found in SSE stream: {full_content!r}"
    )


# ---------------------------------------------------------------------------
# event formatted as id: N\nevent: message\ndata: {...}\n\n
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_event_format() -> None:
    """SSE events have the format: id: N\\nevent: message\\ndata: {json}\\n\\n.

    Verifies that the event_id, "event: message" label, and JSON data lines
    appear in the correct SSE format in the stream body.
    """
    payload = {"jsonrpc": "2.0", "method": "notifications/progress", "params": {"value": 42}}

    async def event_subscriber(
        session_id: str,
        last_event_id: int | None,
    ) -> AsyncGenerator[tuple[int, dict]]:
        """Yield one event with id=7.

        Args:
            session_id: MCP session ID.
            last_event_id: Last-Event-ID value from header, or None.
        """
        yield (7, payload)

    fastapi_app, _ = _build_stateful_app(event_subscriber=event_subscriber)
    transport = httpx2.ASGITransport(app=fastapi_app)

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _create_session(client)

    capture = await _run_sse_capture(
        fastapi_app,
        headers={
            "Authorization": "Bearer test-token",
            "Mcp-Session-Id": session_id,
        },
        settle_seconds=0.1,
    )

    assert capture.status_code == 200
    full_content = "".join(capture.chunks)
    expected_fragment = f"id: 7\nevent: message\ndata: {json.dumps(payload)}\n\n"
    assert expected_fragment in full_content, (
        f"Expected SSE event format not found in stream.\n"
        f"Expected fragment: {expected_fragment!r}\n"
        f"Actual content: {full_content!r}"
    )


# ---------------------------------------------------------------------------
# Last-Event-ID header value passed to subscriber on reconnect
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize(("header", "expected"), [("5", 5), ("0", 0), (None, None)])
async def test_sse_last_event_id_passed_to_subscriber(header: str | None, expected: int | None) -> None:
    """Last-Event-ID header value is forwarded to event_subscriber as an int; 0 stays 0, absent is None."""
    captured_last_event_id: list[int | None] = []

    async def event_subscriber(
        session_id: str,
        last_event_id: int | None,
    ) -> AsyncGenerator[tuple[int, dict]]:
        """Record last_event_id and yield nothing.

        Args:
            session_id: MCP session ID.
            last_event_id: Last-Event-ID value from header, or None.
        """
        captured_last_event_id.append(last_event_id)
        return
        yield 0, {}  # unreachable; makes this an async generator

    fastapi_app, _ = _build_stateful_app(event_subscriber=event_subscriber)
    transport = httpx2.ASGITransport(app=fastapi_app)

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _create_session(client)

    headers = {"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id}
    if header is not None:
        headers["Last-Event-ID"] = header
    await _run_sse_capture(fastapi_app, headers=headers, settle_seconds=0.1)

    assert captured_last_event_id == [expected]


# ---------------------------------------------------------------------------
# keepalive fires every 30s between events (mock asyncio.sleep)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_idle_subscriber_still_delivers_later_event(monkeypatch: pytest.MonkeyPatch) -> None:
    """A subscriber idle for many poll ticks keeps its generator and delivers a later event."""

    async def event_subscriber(
        session_id: str,
        last_event_id: int | None,
    ) -> AsyncGenerator[tuple[int, dict]]:
        """Stay idle for many poll ticks, then yield one event.

        Args:
            session_id: MCP session ID.
            last_event_id: Last-Event-ID value from header, or None.
        """
        await asyncio.sleep(0.1)
        yield 1, {"late": True}

    fastapi_app, _ = _build_stateful_app(event_subscriber=event_subscriber)
    transport = httpx2.ASGITransport(app=fastapi_app)

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _create_session(client)

    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.01)
    capture = await _run_sse_capture(
        fastapi_app,
        headers={
            "Authorization": "Bearer test-token",
            "Mcp-Session-Id": session_id,
        },
        settle_seconds=0.5,
    )

    full_content = "".join(capture.chunks)
    assert 'data: {"late": true}' in full_content, f"Expected the late event, got: {full_content!r}"


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_keepalive_at_30s_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keepalive comment appears in the stream after enough idle poll ticks.

    The router polls the subscriber once per tick. This test shortens the tick
    and the keepalive tick count so the keepalive arrives quickly.
    """

    async def event_subscriber(
        session_id: str,
        last_event_id: int | None,
    ) -> AsyncGenerator[tuple[int, dict]]:
        """Yield no events, so every poll tick times out.

        Args:
            session_id: MCP session ID.
            last_event_id: Last-Event-ID value from header, or None.
        """
        # Never yields; every poll tick times out.
        await asyncio.Event().wait()
        yield 0, {}  # unreachable; makes this an async generator

    fastapi_app, _ = _build_stateful_app(event_subscriber=event_subscriber)
    transport = httpx2.ASGITransport(app=fastapi_app)

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _create_session(client)

    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.001)
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_KEEPALIVE_TICKS", 3)
    capture = await _run_sse_capture(
        fastapi_app,
        headers={
            "Authorization": "Bearer test-token",
            "Mcp-Session-Id": session_id,
        },
        settle_seconds=0.3,
    )

    assert capture.status_code == 200
    full_content = "".join(capture.chunks)
    assert "keepalive" in full_content, f"Expected keepalive comment in SSE stream, got: {full_content!r}"


# ---------------------------------------------------------------------------
# client disconnect handled with logging, no server crash
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.unit
async def test_sse_client_disconnect_logged(caplog: Any) -> None:
    """SSE stream logs cancellation and does not crash when client disconnects.

    Cancels the streaming task after headers arrive. Verifies the router
    logs the cancellation event and does not raise an unhandled exception.
    """
    import logging

    fastapi_app, _ = _build_stateful_app(event_subscriber=None)
    transport = httpx2.ASGITransport(app=fastapi_app)

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _create_session(client)

    with caplog.at_level(logging.INFO, logger="fastapi_mcp_router.router"):
        capture = await _run_sse_capture(
            fastapi_app,
            headers={
                "Authorization": "Bearer test-token",
                "Mcp-Session-Id": session_id,
            },
            settle_seconds=0.1,
        )

    # Stream must have started successfully before disconnect
    assert capture.status_code == 200

    # Router must log cancellation without crashing
    messages = [record.getMessage() for record in caplog.records]
    assert f"SSE stream cancelled for session: {log_tag(session_id)}" in messages, (
        f"Expected cancellation log, got: {messages}"
    )
    assert not any(session_id in message for message in messages), f"Raw session id leaked into logs: {messages}"


# ---------------------------------------------------------------------------
# event_subscriber=None → keepalive-only stream
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_keepalive_only_when_no_subscriber() -> None:
    """SSE stream sends only keepalives when event_subscriber is None.

    Patches _SSE_POLL_SECONDS to 1 ms, then verifies the stream
    contains a keepalive and no application event lines.
    """
    fastapi_app, _ = _build_stateful_app(event_subscriber=None)
    transport = httpx2.ASGITransport(app=fastapi_app)

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _create_session(client)

    with patch("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.001):
        capture = await _run_sse_capture(
            fastapi_app,
            headers={
                "Authorization": "Bearer test-token",
                "Mcp-Session-Id": session_id,
            },
            settle_seconds=0.1,
        )

    assert capture.status_code == 200
    full_content = "".join(capture.chunks)
    assert "keepalive" in full_content, f"Expected keepalive-only stream, got: {full_content!r}"
    assert "event: message" not in full_content, (
        f"Expected no application events, but found 'event: message' in: {full_content!r}"
    )


# ---------------------------------------------------------------------------
# empty generator closes stream cleanly
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_empty_generator_closes_cleanly() -> None:
    """SSE stream closes without error when event_subscriber yields nothing.

    An async generator that returns immediately (StopAsyncIteration) must
    cause the stream to close by itself (no client cancel) after the
    establishment comment, with HTTP 200 and no keepalive.
    """

    async def empty_subscriber(
        session_id: str,
        last_event_id: int | None,
    ) -> AsyncGenerator[tuple[int, dict]]:
        """Yield nothing; stop immediately.

        Args:
            session_id: MCP session ID.
            last_event_id: Last-Event-ID value from header, or None.
        """
        return
        yield 0, {}  # unreachable; makes this an async generator

    fastapi_app, _ = _build_stateful_app(event_subscriber=empty_subscriber)
    transport = httpx2.ASGITransport(app=fastapi_app)

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _create_session(client)
        response = await asyncio.wait_for(
            client.get("/mcp", headers={"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id}),
            timeout=5.0,
        )

    assert response.status_code == 200
    assert response.text == ": SSE stream established\n\n"


@pytest.mark.asyncio
@pytest.mark.integration
async def test_callback_stream_subscriber_error_ends_with_error_event(caplog: pytest.LogCaptureFixture) -> None:
    """A subscriber that raises after one event ends the callback stream with an error frame."""
    payload = {"jsonrpc": "2.0", "method": "notifications/first"}
    closed: list[bool] = []

    async def event_subscriber(session_id: str, last_event_id: int | None) -> AsyncGenerator[tuple[int, dict]]:
        try:
            yield (1, payload)
            raise RuntimeError("subscriber down")
        finally:
            closed.append(True)

    fastapi_app, _ = _build_stateful_app(event_subscriber=event_subscriber)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=fastapi_app), base_url="http://test") as client:
        session_id = await _create_session(client)

    with caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.runtime_sse"):
        capture = await _run_sse_capture(
            fastapi_app,
            headers={"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id},
            settle_seconds=0.3,
        )

    body = "".join(capture.chunks)
    error_payload = json.dumps(
        {"jsonrpc": "2.0", "id": None, "error": {"code": -32603, "message": "Internal stream error"}}
    )
    assert capture.status_code == 200
    assert f"id: 1\nevent: message\ndata: {json.dumps(payload)}\n\n" in body, body
    assert body.endswith(f"event: error\ndata: {error_payload}\n\n"), body
    assert "SSE stream fatal error" in caplog.text
    assert closed == [True]
