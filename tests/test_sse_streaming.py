"""Integration tests for SSE streaming endpoint in stateful MCP router.

Tests the GET /mcp endpoint that handles SSE streaming for OAuth (Bearer token)
connections. Covers session creation, session resumption, error cases (expired
session, API key in stateful mode), keepalive comment delivery, and
getter miss after callback session creation.

Each test that uses session_client receives a StatefulSession bundling the
stateful FastAPI app and an AsyncClient for it.

SSE streaming uses an ASGI middleware (SseCapture) that intercepts
http.response.start messages and signals an asyncio.Event. Tests await
that event to confirm status code and headers, then cancel the background
task that drives the infinite streaming generator.
"""

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, MutableMapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from unittest.mock import patch
from uuid import UUID, uuid4

import httpx2
import pytest
import pytest_asyncio
from fastapi import FastAPI, Request
from starlette.requests import ClientDisconnect

from fastapi_mcp_router import (
    AuthConfig,
    InMemorySessionStore,
    MCPRouter,
    SessionCallbacks,
    SessionConfig,
)
from fastapi_mcp_router import streams as streams_module
from fastapi_mcp_router.exceptions import MCPError
from fastapi_mcp_router.runtime_sse import (
    _EventFeed,
    _keep_session_alive,
    _refresh_session,
    _StoreFailures,
    _StoreFeed,
)
from fastapi_mcp_router.session_store import Session
from fastapi_mcp_router.streams import _CleanupStreamingResponse, _RequestStream
from fastapi_mcp_router.telemetry import log_tag
from fastapi_mcp_router.types import EventSubscriber, MCPSessionData
from tests.conftest import SseCapture, bearer_identity
from tests.store_doubles import EarlyWaitSessionStore, PushSessionStore

# ---------------------------------------------------------------------------
# Stateful session_client fixture
# ---------------------------------------------------------------------------


@dataclass
class StatefulSession:
    """Bundle of stateful app and AsyncClient for SSE tests.

    Attributes:
        app: FastAPI app with session callbacks configured.
        client: httpx2.AsyncClient backed by ASGITransport for the app.
    """

    app: FastAPI
    client: httpx2.AsyncClient


@pytest_asyncio.fixture(name="session_client")
async def session_client_fixture() -> AsyncGenerator[StatefulSession]:
    """Create a StatefulSession with Bearer auth and in-memory session store.

    Returns StatefulSession so tests can wrap the app in SseCapture for
    streaming assertions.

    Yields:
        StatefulSession with app and AsyncClient configured.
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
    async def set_bearer_state(request: Request, call_next):
        """Set oauth_client_id and connection_id on request.state for Bearer tokens."""
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            request.state.oauth_client_id, request.state.connection_id = bearer_identity(auth_header)
        response = await call_next(request)
        return response

    mcp_router = MCPRouter(
        auth=AuthConfig(validator=auth_validator),
        sessions=SessionConfig(callbacks=SessionCallbacks(getter, creator), legacy_sse=True),
    )
    fastapi_app.include_router(mcp_router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=fastapi_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as async_client:
        yield StatefulSession(app=fastapi_app, client=async_client)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _create_session(client: httpx2.AsyncClient) -> str:
    """Send an initialize POST request and return the Mcp-Session-Id header value.

    Args:
        client: Configured AsyncClient for the stateful app.

    Returns:
        The session ID string from the Mcp-Session-Id response header.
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
        settle_seconds: Extra seconds to wait after headers arrive (allows chunks to land).

    Returns:
        SseCapture instance populated with status_code, headers, and chunks.
    """
    capture = SseCapture(app)
    transport = httpx2.ASGITransport(app=capture)

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        task = asyncio.create_task(client.get("/mcp", headers=headers))

        # capture.status_code remains None on timeout; test assertion will fail clearly
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(capture.headers_received.wait()), timeout=5.0)

        if settle_seconds > 0:
            await asyncio.sleep(settle_seconds)

        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    return capture


# ---------------------------------------------------------------------------
# Expired session returns HTTP 404
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_expired_session_returns_404(session_client: StatefulSession) -> None:
    """GET with nonexistent Mcp-Session-Id returns HTTP 404 with session_not_found error.

    Args:
        session_client: Stateful fixture bundle with app and AsyncClient.
    """
    response = await session_client.client.get(
        "/mcp",
        headers={
            "Authorization": "Bearer test-token",
            "Mcp-Session-Id": "nonexistent-session-id-xyz",
        },
    )
    assert response.status_code == 404
    data = response.json()
    assert data["error"] == "session_not_found"


# ---------------------------------------------------------------------------
# API key in stateful mode returns HTTP 405
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_api_key_returns_405_in_stateful_mode() -> None:
    """GET with X-API-Key (no Bearer token) in stateful mode returns HTTP 405 with ``Allow: POST``.

    The router returns 405 when session callbacks are configured but the
    connection is not an OAuth (Bearer token) connection.
    """
    session_store: dict[str, MCPSessionData] = {}

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept both API key and Bearer token connections."""
        return api_key == "test-key" or bearer_token is not None

    async def getter(session_id: str) -> MCPSessionData | None:
        """Return session from in-memory store."""
        return session_store.get(session_id)

    async def creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
        """Create and store a new session."""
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
    mcp_router = MCPRouter(
        auth=AuthConfig(validator=auth_validator),
        sessions=SessionConfig(callbacks=SessionCallbacks(getter, creator), legacy_sse=True),
    )
    fastapi_app.include_router(mcp_router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=fastapi_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/mcp",
            headers={"X-API-Key": "test-key"},
        )

    assert response.status_code == 405
    assert response.headers["Allow"] == "POST"
    data = response.json()
    assert data["error"] == "method_not_allowed"


# ---------------------------------------------------------------------------
# invalid Last-Event-ID falls back to session default, no 400
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_invalid_last_event_id_uses_session_default(session_client: StatefulSession) -> None:
    """GET with Last-Event-ID: not-a-number does not return 400; falls back gracefully.

    The router logs a warning and falls back to session.last_event_id instead
    of raising an error when the header value cannot be parsed as an integer.

    Args:
        session_client: Stateful fixture bundle with app and AsyncClient.
    """
    session_id = await _create_session(session_client.client)

    capture = await _run_sse_capture(
        session_client.app,
        headers={
            "Authorization": "Bearer test-token",
            "Mcp-Session-Id": session_id,
            "Last-Event-ID": "not-a-number",
        },
    )

    assert capture.status_code != 400
    assert capture.status_code == 200


# ---------------------------------------------------------------------------
# new session created from Bearer token
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_new_session_created_from_bearer_token(session_client: StatefulSession) -> None:
    """GET with Bearer token and valid connection_id creates a new session.

    The fixture middleware sets oauth_client_id and connection_id on request.state
    for Bearer token requests, enabling the creator callback to associate the session.

    Args:
        session_client: Stateful fixture bundle with app and AsyncClient.
    """
    capture = await _run_sse_capture(
        session_client.app,
        headers={"Authorization": "Bearer test-token"},
    )

    assert capture.status_code == 200
    assert "mcp-session-id" in capture.headers


# ---------------------------------------------------------------------------
# SSE response includes Mcp-Session-Id header
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_response_includes_mcp_session_id_header(session_client: StatefulSession) -> None:
    """SSE streaming response contains Mcp-Session-Id header matching the requested session.

    Args:
        session_client: Stateful fixture bundle with app and AsyncClient.
    """
    session_id = await _create_session(session_client.client)

    capture = await _run_sse_capture(
        session_client.app,
        headers={
            "Authorization": "Bearer test-token",
            "Mcp-Session-Id": session_id,
        },
    )

    assert capture.status_code == 200
    assert "mcp-session-id" in capture.headers
    assert capture.headers["mcp-session-id"] == session_id


# ---------------------------------------------------------------------------
# keepalive comment sent in SSE stream
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_keepalive_comment_sent(session_client: StatefulSession) -> None:
    """SSE stream emits the initial establishment comment before the keepalive loop.

    The event_stream generator in router.py yields ': SSE stream established\\n\\n'
    immediately on connection. This test reads chunks via SseCapture and confirms
    the stream starts with that comment.

    Args:
        session_client: Stateful fixture bundle with app and AsyncClient.
    """
    session_id = await _create_session(session_client.client)

    # settle_seconds=0.1 allows the first body chunk to arrive after response.start
    capture = await _run_sse_capture(
        session_client.app,
        headers={
            "Authorization": "Bearer test-token",
            "Mcp-Session-Id": session_id,
        },
        settle_seconds=0.1,
    )

    assert capture.status_code == 200
    full_content = "".join(capture.chunks)
    assert full_content.startswith(": SSE stream established\n\n"), f"Expected SSE comment, got: {full_content!r}"


# ---------------------------------------------------------------------------
# SSE path: getter returns None after the creator succeeds
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_getter_returns_none_after_create_returns_500() -> None:
    """GET with Bearer token returns HTTP 500 when the getter returns None after the creator.

    The creator stores a session ID, but the getter always returns None.
    The router calls the getter to verify the newly created session
    and hits the error branch when it returns None.
    """

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept all Bearer token requests."""
        return bearer_token is not None

    async def broken_getter(session_id: str) -> MCPSessionData | None:
        """Always return None, simulating a retrieval failure after creation.

        Args:
            session_id: Session identifier (ignored).

        Returns:
            Always None.
        """
        return None

    async def creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
        """Return a session ID without storing anything, so getter always misses.

        Args:
            oauth_client_id: UUID of the OAuth client, or None.
            connection_id: UUID of the connection, or None.

        Returns:
            A UUID string that broken_getter will not find.
        """
        return str(uuid4())

    fastapi_app = FastAPI()

    @fastapi_app.middleware("http")
    async def set_bearer_state(request: Request, call_next):
        """Set oauth_client_id and connection_id on request.state for Bearer tokens."""
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            request.state.oauth_client_id, request.state.connection_id = bearer_identity(auth_header)
        response = await call_next(request)
        return response

    mcp_router = MCPRouter(
        auth=AuthConfig(validator=auth_validator),
        sessions=SessionConfig(callbacks=SessionCallbacks(broken_getter, creator), legacy_sse=True),
    )
    fastapi_app.include_router(mcp_router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=fastapi_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/mcp",
            headers={"Authorization": "Bearer test-token"},
        )

    assert response.status_code == 500
    data = response.json()
    assert data["error"] == "internal_error"


# ---------------------------------------------------------------------------
# Helpers for SessionConfig store-based resilience tests
# ---------------------------------------------------------------------------


def _build_store_app(
    event_subscriber: EventSubscriber | None = None, session_overrides: dict[str, object] | None = None
) -> tuple[FastAPI, InMemorySessionStore]:
    """Build a FastAPI app using InMemorySessionStore for the SessionConfig store code path.

    Args:
        event_subscriber: Optional subscriber passed through to the router.
        session_overrides: Extra SessionConfig fields, e.g. ``{"max_listen_streams_per_caller": 1}``.

    Returns:
        Tuple of (FastAPI app, InMemorySessionStore instance).
    """
    store = InMemorySessionStore()

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return bearer_token is not None

    router = MCPRouter(
        auth=AuthConfig(validator=auth_validator),
        sessions=SessionConfig(
            store=store,
            event_subscriber=event_subscriber,
            legacy_sse=True,
            **(session_overrides or {}),  # ty: ignore[invalid-argument-type]
        ),
    )

    @router.tool()
    async def dummy() -> dict:
        """Dummy tool for test setup."""
        return {}

    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    return app, store


async def _init_store_session(client: httpx2.AsyncClient) -> str:
    """Send initialize POST and return session ID for a SessionConfig store app.

    Args:
        client: AsyncClient for the store-based app.

    Returns:
        Session ID from Mcp-Session-Id header.
    """
    resp = await client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "clientInfo": {}, "capabilities": {}},
        },
        headers={"Authorization": "Bearer test-token"},
    )
    assert resp.status_code == 200, f"initialize failed: {resp.text}"
    return resp.headers["Mcp-Session-Id"]


# ---------------------------------------------------------------------------
# Resilience: transient MCPError from dequeue_messages does not kill SSE stream
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_stream_survives_transient_dequeue_failure() -> None:
    """SSE stream continues after a transient MCPError from dequeue_messages."""
    app, _store = _build_store_app()
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _init_store_session(client)

    original_dequeue = InMemorySessionStore.dequeue_messages
    call_count = 0

    async def failing_then_ok(self: InMemorySessionStore, sid: str) -> list[dict]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise MCPError(code=-32603, message="transient")
        return await original_dequeue(self, sid)

    with patch.object(InMemorySessionStore, "dequeue_messages", failing_then_ok):
        capture = await _run_sse_capture(
            app,
            headers={
                "Authorization": "Bearer test-token",
                "Mcp-Session-Id": session_id,
            },
            settle_seconds=1.5,
        )

    assert capture.status_code == 200
    body = "".join(capture.chunks)
    assert "SSE stream established" in body
    assert "event: error" not in body


@pytest.mark.asyncio
@pytest.mark.integration
async def test_store_stream_idle_subscriber_still_delivers_later_event(monkeypatch: pytest.MonkeyPatch) -> None:
    """A subscriber idle for many poll ticks keeps its generator on the SessionConfig store path."""

    async def event_subscriber(session_id: str, last_event_id: int | None) -> AsyncGenerator[tuple[int, dict]]:
        await asyncio.sleep(0.1)
        yield 1, {"late": True}

    app, _store = _build_store_app(event_subscriber)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _init_store_session(client)

    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.01)
    capture = await _run_sse_capture(
        app,
        headers={"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id},
        settle_seconds=0.5,
    )

    body = "".join(capture.chunks)
    assert 'data: {"late": true}' in body, f"Expected the late event, got: {body!r}"


# ---------------------------------------------------------------------------
# Resilience: non-MCPError from dequeue_messages is logged and retried; five in a row end the stream
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_stream_retries_non_mcp_error_from_store_without_an_error_event(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A non-MCPError raised by the store is logged and retried; the stream sends no error event."""
    app, _store = _build_store_app()
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _init_store_session(client)
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.1)
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_MAX_STORE_FAILURES", 10_000)
    caplog.set_level(logging.WARNING, logger="fastapi_mcp_router.router")

    async def fatal_dequeue(self: InMemorySessionStore, sid: str) -> list[dict]:
        raise RuntimeError("unexpected failure")

    with patch.object(InMemorySessionStore, "dequeue_messages", fatal_dequeue):
        capture = await _run_sse_capture(
            app,
            headers={"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id},
            settle_seconds=1.5,
        )

    assert capture.status_code == 200
    assert "event: error" not in "".join(capture.chunks)
    failures = [r for r in caplog.records if "wait_for_messages failed" in r.getMessage() and r.exc_info]
    assert len(failures) >= 2


# ---------------------------------------------------------------------------
# An open legacy GET stream keeps its session alive
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_store_stream_open_get_keeps_idle_session_alive(monkeypatch: pytest.MonkeyPatch) -> None:
    """An idle-but-connected GET stream refreshes its session, so the create sweep spares it."""
    app, store = _build_store_app()
    store.ttl_seconds = 100
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.01)
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._session_refresh_seconds", lambda _store, _ceiling: 0.05)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _init_store_session(client)

    async def age_session_mid_stream() -> None:
        await asyncio.sleep(0.1)
        store._sessions[session_id].last_activity -= timedelta(seconds=90)

    ager = asyncio.create_task(age_session_mid_stream())
    await _run_sse_capture(
        app,
        headers={"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id},
        settle_seconds=0.5,
    )
    await ager
    store._last_sweep = datetime.now(UTC) - timedelta(seconds=1000)
    await store.create("2025-06-18", {}, {})

    assert session_id in store._sessions
    assert datetime.now(UTC) - store._sessions[session_id].last_activity < timedelta(seconds=30)


@pytest.mark.asyncio
@pytest.mark.integration
async def test_store_stream_ends_when_session_deleted(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The GET stream completes by itself once its session is gone, and logs the session id."""
    app, store = _build_store_app()
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.01)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _init_store_session(client)
        caplog.set_level("INFO", logger="fastapi_mcp_router.router")

        async def delete_soon() -> None:
            await asyncio.sleep(0.1)
            await store.delete(session_id)

        deleter = asyncio.create_task(delete_soon())
        response = await asyncio.wait_for(
            client.get("/mcp", headers={"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id}),
            timeout=5.0,
        )
        await deleter

    assert response.status_code == 200
    assert any(log_tag(session_id) in r.getMessage() and "gone" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("error", [MCPError(code=-32603, message="transient"), ConnectionError("down")])
async def test_store_stream_survives_session_refresh_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: Exception
) -> None:
    """A store error during the session refresh is logged and retried, not sent to the client."""
    app, store = _build_store_app()
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.01)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _init_store_session(client)
        caplog.set_level("INFO", logger="fastapi_mcp_router.router")

        original_get = store.get
        armed = False
        failed = asyncio.Event()
        calls_after_failure = 0

        async def flaky_get(sid: str) -> Session | None:
            nonlocal calls_after_failure
            if failed.is_set():
                calls_after_failure += 1
            elif armed:
                failed.set()
                raise error
            return await original_get(sid)

        monkeypatch.setattr(store, "get", flaky_get)

        async def fail_then_delete() -> None:
            nonlocal armed
            await asyncio.sleep(0.1)
            armed = True
            await asyncio.wait_for(failed.wait(), timeout=3.0)
            await store.delete(session_id)

        driver = asyncio.create_task(fail_then_delete())
        response = await asyncio.wait_for(
            client.get("/mcp", headers={"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id}),
            timeout=5.0,
        )
        await driver

    assert response.status_code == 200
    assert "event: error" not in response.text
    assert "-32603" not in response.text
    assert any(
        log_tag(session_id) in r.getMessage() and "Session refresh failed" in r.getMessage() for r in caplog.records
    )
    assert calls_after_failure >= 1
    assert any(log_tag(session_id) in r.getMessage() and "gone" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# Per-caller cap on open legacy GET store streams
# ---------------------------------------------------------------------------


class _OpenExchange:
    """A raw ASGI exchange that stays open until disconnect is set or the response ends."""

    def __init__(self, app: FastAPI, method: str, headers: dict[str, str], body: dict[str, object] | None) -> None:
        self.status = 0
        self.body = b""
        self.disconnect = asyncio.Event()
        self.started = asyncio.Event()
        payload = json.dumps(body).encode() if body is not None else b""
        header_map = dict(headers)
        if body is not None:
            header_map["content-type"] = "application/json"
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": "/mcp",
            "raw_path": b"/mcp",
            "root_path": "",
            "query_string": b"",
            "headers": [(k.lower().encode(), v.encode()) for k, v in header_map.items()],
            "server": ("test", 80),
            "client": ("127.0.0.1", 1234),
        }
        sent = False

        async def receive() -> dict[str, object]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await self.disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message: MutableMapping[str, object]) -> None:
            if message["type"] == "http.response.start":
                status = message["status"]
                assert isinstance(status, int)
                self.status = status
                self.started.set()
            chunk = message.get("body", b"")
            if message["type"] == "http.response.body" and isinstance(chunk, bytes):
                self.body += chunk

        self.task = asyncio.ensure_future(app(scope, receive, send))

    async def wait_started(self) -> None:
        await asyncio.wait_for(self.started.wait(), timeout=5.0)

    async def wait_done(self) -> None:
        await asyncio.wait_for(self.task, timeout=2.0)

    async def close(self) -> None:
        self.disconnect.set()
        await asyncio.wait_for(self.task, timeout=5.0)


def _open_get(app: FastAPI, session_id: str) -> _OpenExchange:
    return _OpenExchange(app, "GET", {"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id}, None)


async def _new_store_session(app: FastAPI) -> str:
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        return await _init_store_session(client)


@pytest.mark.asyncio
@pytest.mark.integration
async def test_store_stream_over_the_per_caller_cap_returns_429() -> None:
    """A second GET from the same caller at cap 1 is refused with the legacy error body."""
    app, _store = _build_store_app(session_overrides={"max_listen_streams_per_caller": 1})
    session_id = await _new_store_session(app)
    first = _open_get(app, session_id)
    await first.wait_started()

    second = _open_get(app, session_id)
    await second.wait_started()
    await second.wait_done()
    await first.close()

    assert first.status == 200
    assert second.status == 429
    assert json.loads(second.body) == {
        "error": "too_many_streams",
        "error_description": "Too many open streams for this caller",
    }


@pytest.mark.asyncio
@pytest.mark.integration
async def test_store_stream_slot_is_freed_after_disconnect() -> None:
    """Once the first stream ends, the same caller can open another."""
    app, _store = _build_store_app(session_overrides={"max_listen_streams_per_caller": 1})
    session_id = await _new_store_session(app)
    first = _open_get(app, session_id)
    await first.wait_started()
    await first.close()

    second = _open_get(app, session_id)
    await second.wait_started()
    await second.close()

    assert second.status == 200


@pytest.mark.asyncio
@pytest.mark.integration
async def test_store_stream_unknown_session_uses_no_slot() -> None:
    """An unknown session fails peek and reserves no slot, so a later valid GET at cap 1 succeeds."""
    app, _store = _build_store_app(session_overrides={"max_listen_streams_per_caller": 1})
    session_id = await _new_store_session(app)
    missing = _open_get(app, "no-such-session")
    await missing.wait_started()
    await missing.wait_done()

    valid = _open_get(app, session_id)
    await valid.wait_started()
    await valid.close()

    assert missing.status == 404
    assert valid.status == 200


@pytest.mark.asyncio
@pytest.mark.integration
async def test_store_stream_releases_slot_when_get_returns_none() -> None:
    """A session that vanishes between peek and get returns 404 and frees its slot."""
    app, store = _build_store_app(session_overrides={"max_listen_streams_per_caller": 1})
    session_id = await _new_store_session(app)
    with patch.object(store, "get", return_value=None):
        vanished = _open_get(app, session_id)
        await vanished.wait_started()
        await vanished.wait_done()

    valid = _open_get(app, session_id)
    await valid.wait_started()
    await valid.close()

    assert vanished.status == 404
    assert valid.status == 200


@pytest.mark.asyncio
@pytest.mark.integration
async def test_store_stream_releases_slot_when_get_raises() -> None:
    """A store.get failure frees the reserved slot, so a later GET at cap 1 succeeds."""
    app, store = _build_store_app(session_overrides={"max_listen_streams_per_caller": 1})
    session_id = await _new_store_session(app)
    with patch.object(store, "get", side_effect=RuntimeError("store down")):
        failing = _open_get(app, session_id)
        with pytest.raises(RuntimeError, match="store down"):
            await failing.wait_done()

    valid = _open_get(app, session_id)
    await valid.wait_started()
    await valid.close()

    assert valid.status == 200


@pytest.mark.asyncio
@pytest.mark.integration
async def test_store_stream_has_no_limit_when_cap_is_none() -> None:
    """With the cap set to None, concurrent GET streams are not refused."""
    app, _store = _build_store_app(session_overrides={"max_listen_streams_per_caller": None})
    session_id = await _new_store_session(app)
    streams = [_open_get(app, session_id) for _ in range(3)]
    for stream in streams:
        await stream.wait_started()
    for stream in streams:
        await stream.close()

    assert [stream.status for stream in streams] == [200, 200, 200]


@pytest.mark.asyncio
@pytest.mark.integration
async def test_store_stream_counts_against_open_listen_streams() -> None:
    """An open listen stream and a legacy GET from one caller share the cap."""
    app, _store = _build_store_app(session_overrides={"max_listen_streams_per_caller": 1})
    session_id = await _new_store_session(app)
    listen_headers = {
        "Authorization": "Bearer test-token",
        "MCP-Protocol-Version": "2026-07-28",
        "Mcp-Method": "subscriptions/listen",
        "Accept": "text/event-stream",
    }
    listen_body: dict[str, object] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "subscriptions/listen",
        "params": {
            "_meta": {
                "io.modelcontextprotocol/protocolVersion": "2026-07-28",
                "io.modelcontextprotocol/clientCapabilities": {},
            },
            "notifications": {"toolsListChanged": True},
        },
    }
    listen = _OpenExchange(app, "POST", listen_headers, listen_body)
    await listen.wait_started()

    get = _open_get(app, session_id)
    await get.wait_started()
    await get.wait_done()
    await listen.close()

    assert listen.status == 200
    assert get.status == 429


async def _two_frames() -> AsyncGenerator[str]:
    yield "data: 1\n\n"
    yield "data: 2\n\n"


async def _noop_receive() -> dict[str, object]:
    await asyncio.Event().wait()
    return {"type": "http.disconnect"}


@pytest.mark.asyncio
@pytest.mark.unit
async def test_cleanup_response_runs_on_close_once_after_normal_run() -> None:
    """A response that streams to the end runs its cleanup exactly once."""
    closed: list[str] = []
    response = _CleanupStreamingResponse(_two_frames(), lambda: closed.append("closed"), {})

    async def send(message: MutableMapping[str, object]) -> None:
        """Accept every ASGI message."""

    await response({"type": "http", "asgi": {"spec_version": "2.4"}}, _noop_receive, send)

    assert closed == ["closed"]


@pytest.mark.asyncio
@pytest.mark.unit
async def test_cleanup_response_runs_on_close_once_after_send_error() -> None:
    """A send error runs the cleanup once, even when the body generator is closed afterwards."""
    closed: list[str] = []
    response = _CleanupStreamingResponse(_two_frames(), lambda: closed.append("closed"), {})

    async def send(message: MutableMapping[str, object]) -> None:
        """Fail on the first body chunk."""
        if message["type"] == "http.response.body":
            raise OSError("client gone")

    with pytest.raises(ClientDisconnect):
        await response({"type": "http", "asgi": {"spec_version": "2.4"}}, _noop_receive, send)
    assert isinstance(response.body_iterator, AsyncGenerator)
    await response.body_iterator.aclose()

    assert closed == ["closed"]


def _build_callback_app(
    session_overrides: dict[str, object] | None = None,
    *,
    sessions: dict[str, MCPSessionData] | None = None,
    faults: list[Exception] | None = None,
    getter_faults: list[Exception] | None = None,
    getter_calls: list[str] | None = None,
) -> FastAPI:
    """Build a callback-mode app with legacy SSE on, accepting any Bearer token.

    Args:
        session_overrides: Extra SessionConfig fields, e.g. ``{"max_listen_streams_per_caller": 1}``.
        sessions: Backing dict the callbacks use, so a test can inspect it.
        faults: Exceptions the creator raises, one per call, before it creates anything.
        getter_faults: Exceptions the getter raises, one per call, before it looks up anything.
        getter_calls: Receives the session id of every getter call, so a test can assert none happened.

    Returns:
        The app. A request with an ``X-No-Identity`` header gets no identity on request.state.
    """
    sessions = sessions if sessions is not None else {}

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return bearer_token is not None

    async def getter(session_id: str) -> MCPSessionData | None:
        if getter_calls is not None:
            getter_calls.append(session_id)
        if getter_faults:
            raise getter_faults.pop(0)
        return sessions.get(session_id)

    async def creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
        if faults:
            raise faults.pop(0)
        session_id = str(uuid4())
        sessions[session_id] = MCPSessionData(
            session_id=session_id,
            oauth_client_id=oauth_client_id,
            connection_id=connection_id,
            last_event_id=0,
            created_at=datetime.now(UTC),
        )
        return session_id

    app = FastAPI()

    @app.middleware("http")
    async def set_bearer_state(request: Request, call_next):
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer ") and "x-no-identity" not in request.headers:
            request.state.oauth_client_id, request.state.connection_id = bearer_identity(auth_header)
        return await call_next(request)

    app.include_router(
        MCPRouter(
            auth=AuthConfig(validator=auth_validator),
            sessions=SessionConfig(
                callbacks=SessionCallbacks(getter, creator),
                legacy_sse=True,
                **(session_overrides or {}),  # ty: ignore[invalid-argument-type]
            ),
        ),
        prefix="/mcp",
    )
    return app


def _open_callback_get(app: FastAPI) -> _OpenExchange:
    return _OpenExchange(app, "GET", {"Authorization": "Bearer test-token"}, None)


@pytest.mark.asyncio
@pytest.mark.integration
async def test_callback_stream_over_the_per_caller_cap_returns_429() -> None:
    """A second callback-mode GET from the same caller at cap 1 is refused with the legacy error body."""
    app = _build_callback_app({"max_listen_streams_per_caller": 1})
    first = _open_callback_get(app)
    await first.wait_started()

    second = _open_callback_get(app)
    await second.wait_started()
    await second.wait_done()
    await first.close()

    assert first.status == 200
    assert second.status == 429
    assert json.loads(second.body) == {
        "error": "too_many_streams",
        "error_description": "Too many open streams for this caller",
    }


@pytest.mark.asyncio
@pytest.mark.integration
async def test_callback_stream_slot_is_freed_after_disconnect() -> None:
    """Once the first callback-mode stream ends, the same caller can open another."""
    app = _build_callback_app({"max_listen_streams_per_caller": 1})
    first = _open_callback_get(app)
    await first.wait_started()
    await first.close()

    second = _open_callback_get(app)
    await second.wait_started()
    await second.close()

    assert second.status == 200


@pytest.mark.asyncio
@pytest.mark.integration
async def test_callback_stream_unknown_session_releases_slot() -> None:
    """A GET for an unknown session returns 404 and keeps no slot, so a later valid GET at cap 1 succeeds."""
    app = _build_callback_app({"max_listen_streams_per_caller": 1})
    missing = _OpenExchange(app, "GET", {"Authorization": "Bearer test-token", "Mcp-Session-Id": "nope"}, None)
    await missing.wait_started()
    await missing.wait_done()

    valid = _open_callback_get(app)
    await valid.wait_started()
    await valid.close()

    assert missing.status == 404
    assert valid.status == 200


@pytest.mark.asyncio
@pytest.mark.integration
async def test_callback_stream_default_cap_is_ten() -> None:
    """With no explicit config the eleventh concurrent callback-mode stream from one caller gets 429."""
    app = _build_callback_app()
    streams = [_open_callback_get(app) for _ in range(10)]
    for stream in streams:
        await stream.wait_started()
    extra = _open_callback_get(app)
    await extra.wait_started()
    await extra.wait_done()
    for stream in streams:
        await stream.close()

    assert [stream.status for stream in streams] == [200] * 10
    assert extra.status == 429


@pytest.mark.asyncio
@pytest.mark.integration
async def test_callback_stream_releases_slot_when_creator_raises() -> None:
    """A creator that raises on the first GET frees the slot, so a later GET at cap 1 succeeds."""
    app = _build_callback_app({"max_listen_streams_per_caller": 1}, faults=[RuntimeError("boom")])
    failing = _open_callback_get(app)
    with pytest.raises(RuntimeError, match="boom"):
        await asyncio.wait_for(failing.task, timeout=5.0)

    later = _open_callback_get(app)
    await later.wait_started()
    await later.close()

    assert later.status == 200


@pytest.mark.asyncio
@pytest.mark.integration
async def test_callback_stream_releases_slot_when_getter_raises() -> None:
    """A getter that raises while resuming a session frees the slot, so a later GET at cap 1 succeeds."""
    app = _build_callback_app({"max_listen_streams_per_caller": 1}, getter_faults=[RuntimeError("boom")])
    failing = _OpenExchange(app, "GET", {"Authorization": "Bearer test-token", "Mcp-Session-Id": "any"}, None)
    with pytest.raises(RuntimeError, match="boom"):
        await asyncio.wait_for(failing.task, timeout=5.0)

    later = _open_callback_get(app)
    await later.wait_started()
    await later.close()

    assert later.status == 200


@pytest.mark.asyncio
@pytest.mark.integration
async def test_callback_stream_releases_slot_when_no_identity_returns_401() -> None:
    """A GET whose request carries no identity gets 401 and keeps no slot, so a later GET at cap 1 succeeds."""
    app = _build_callback_app({"max_listen_streams_per_caller": 1})
    anonymous = _OpenExchange(app, "GET", {"Authorization": "Bearer test-token", "X-No-Identity": "1"}, None)
    await anonymous.wait_started()
    await anonymous.wait_done()

    later = _open_callback_get(app)
    await later.wait_started()
    await later.close()

    assert anonymous.status == 401
    assert later.status == 200


@pytest.mark.asyncio
@pytest.mark.integration
async def test_callback_stream_over_the_cap_creates_no_session() -> None:
    """A GET refused at the cap neither looks up nor creates a session."""
    sessions: dict[str, MCPSessionData] = {}
    getter_calls: list[str] = []
    app = _build_callback_app({"max_listen_streams_per_caller": 1}, sessions=sessions, getter_calls=getter_calls)
    first = _open_callback_get(app)
    await first.wait_started()
    sessions_after_first = dict(sessions)
    getter_calls_after_first = list(getter_calls)

    refused = _open_callback_get(app)
    await refused.wait_started()
    await refused.wait_done()
    refused_with_session = _OpenExchange(
        app, "GET", {"Authorization": "Bearer test-token", "Mcp-Session-Id": next(iter(sessions_after_first))}, None
    )
    await refused_with_session.wait_started()
    await refused_with_session.wait_done()
    await first.close()

    assert refused.status == 429
    assert refused_with_session.status == 429
    assert len(sessions_after_first) == 1
    assert getter_calls == getter_calls_after_first
    assert sessions == sessions_after_first


# ---------------------------------------------------------------------------
# The legacy store stream waits through the store's wait_for_messages hook
# ---------------------------------------------------------------------------


def _build_router_app(store: InMemorySessionStore) -> tuple[FastAPI, MCPRouter]:
    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return bearer_token is not None

    router = MCPRouter(auth=AuthConfig(validator=auth_validator), sessions=SessionConfig(store=store, legacy_sse=True))
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    return app, router


@pytest.mark.asyncio
@pytest.mark.integration
async def test_store_stream_wakes_on_store_push_without_dequeue_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    store = PushSessionStore()
    app, router = _build_router_app(store)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        session_id = await _init_store_session(client)
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 30.0)
    capture = SseCapture(app)

    async def notify_soon() -> None:
        await asyncio.sleep(0.1)
        await router.notify_tools_list_changed()

    notifier = asyncio.create_task(notify_soon())
    await _run_sse_capture_with(
        capture,
        {"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id},
        settle_seconds=5.0,
        until=lambda: "notifications/tools/list_changed" in "".join(capture.chunks),
    )
    await notifier

    assert "notifications/tools/list_changed" in "".join(capture.chunks)
    assert store.waits >= 1
    assert store.dequeues == 0


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("error", [None, MCPError(-32000, "wait down"), ConnectionError("down")])
async def test_store_stream_waits_about_once_per_tick_when_wait_returns_early(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: Exception | None
) -> None:
    store = EarlyWaitSessionStore(error)
    app, _router = _build_router_app(store)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        session_id = await _init_store_session(client)
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.05)
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_MAX_STORE_FAILURES", 10_000)
    caplog.set_level(logging.WARNING, logger="fastapi_mcp_router.router")

    tick, settle = 0.05, 1.0
    started = time.monotonic()
    await _run_sse_capture(
        app, {"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id}, settle_seconds=settle
    )
    elapsed_ticks = (time.monotonic() - started) / tick

    assert elapsed_ticks // 2 <= store.waits <= elapsed_ticks + 3
    if error is not None:
        failures = [
            r
            for r in caplog.records
            if r.name == "fastapi_mcp_router.router" and "wait_for_messages failed" in r.getMessage()
        ]
        assert failures
        if not isinstance(error, MCPError):
            assert all(r.exc_info for r in failures)
        else:
            assert all(r.exc_info is None for r in failures)


async def _run_sse_capture_with(
    capture: SseCapture, headers: dict[str, str], *, settle_seconds: float, until: Callable[[], bool]
) -> None:
    """Drive a GET /mcp through an existing capture until until() is true or settle_seconds elapse, then cancel it."""
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=capture), base_url="http://test") as client:
        task = asyncio.create_task(client.get("/mcp", headers=headers))
        deadline = time.monotonic() + settle_seconds
        while not until() and time.monotonic() < deadline:
            await asyncio.sleep(0.01)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task


@pytest.mark.asyncio
@pytest.mark.unit
async def test_store_feed_default_wait_keeps_tick_length_across_ticks() -> None:
    """With the default wait, each idle tick lasts a full tick, so keepalive spacing is ticks * tick."""
    store = InMemorySessionStore()
    feed = _StoreFeed(store, "s", _EventFeed(None))
    tick = 0.2
    durations = []

    for _ in range(4):
        started = time.monotonic()
        event, messages = await feed.next_tick(tick)
        durations.append(time.monotonic() - started)
        assert event is None
        assert messages == []
    await feed.close()

    assert all(d >= tick * 0.9 for d in durations), durations
    assert sum(durations) < tick * 4 * 2


class _GatedWaitStore(InMemorySessionStore):
    """Store whose wait blocks on an event, then returns one message it has taken."""

    def __init__(self) -> None:
        super().__init__()
        self.release = asyncio.Event()
        self.armed = False
        self.on_armed_get: Callable[[], Awaitable[None]] | None = None

    async def wait_for_messages(self, session_id: str, timeout_seconds: float) -> list[dict]:
        await self.release.wait()
        return [{"jsonrpc": "2.0", "method": "notifications/taken"}]

    async def get(self, session_id: str) -> Session | None:
        if self.armed and not self.release.is_set():
            self.release.set()
            for _ in range(5):
                await asyncio.sleep(0)
            if self.on_armed_get is not None:
                await self.on_armed_get()
        return await super().get(session_id)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_store_feed_cancel_pending_returns_messages_a_completed_wait_took() -> None:
    store = _GatedWaitStore()
    feed = _StoreFeed(store, "s", _EventFeed(None))
    await feed.next_tick(0.01)
    store.release.set()
    for _ in range(5):
        await asyncio.sleep(0)

    delivered = await feed.cancel_pending()
    again = await feed.cancel_pending()
    await feed.close()

    assert delivered == [{"jsonrpc": "2.0", "method": "notifications/taken"}]
    assert again == []


@pytest.mark.asyncio
@pytest.mark.unit
async def test_store_feed_cancel_pending_cancels_unfinished_wait_and_returns_nothing() -> None:
    store = _GatedWaitStore()
    feed = _StoreFeed(store, "s", _EventFeed(None))
    await feed.next_tick(0.01)
    pending = feed.pending

    delivered = await feed.cancel_pending()
    await feed.close()

    assert delivered == []
    assert pending is not None
    assert pending.cancelled()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_store_stream_delivers_taken_messages_before_server_shutdown(monkeypatch: pytest.MonkeyPatch) -> None:
    store = _GatedWaitStore()

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return bearer_token is not None

    router = MCPRouter(auth=AuthConfig(validator=auth_validator), sessions=SessionConfig(store=store, legacy_sse=True))
    store.on_armed_get = router.shutdown
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        session_id = await _init_store_session(client)
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.01)
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._session_refresh_seconds", lambda _store, _ceiling: 0)

    async def arm_soon() -> None:
        await asyncio.sleep(0.1)
        store.armed = True

    armer = asyncio.create_task(arm_soon())
    capture = await _run_sse_capture(
        app, {"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id}, settle_seconds=0.5
    )
    await armer

    body = "".join(capture.chunks)
    assert "notifications/taken" in body, body
    assert body.index("notifications/taken") < body.index(": server-shutdown"), body
    assert "id: 1\nevent: message" not in body
    assert "id:" not in body
    taken_frame = "event: message\ndata: " + json.dumps({"jsonrpc": "2.0", "method": "notifications/taken"}) + "\n\n"
    assert taken_frame in body


@pytest.mark.asyncio
@pytest.mark.integration
async def test_store_stream_queue_messages_carry_no_event_id() -> None:
    """Subscriber events keep their id; queued messages are sent with no id line."""
    event = {"jsonrpc": "2.0", "method": "notifications/app"}
    queued = {"jsonrpc": "2.0", "method": "notifications/queued"}

    async def subscriber(session_id: str, last_event_id: int | None) -> AsyncGenerator[tuple[int, dict]]:
        yield (7, event)

    app, store = _build_store_app(event_subscriber=subscriber)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        session_id = await _init_store_session(client)
    await store.enqueue_message(session_id, queued)

    capture = await _run_sse_capture(
        app, {"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id}, settle_seconds=0.5
    )

    body = "".join(capture.chunks)
    assert f"id: 7\nevent: message\ndata: {json.dumps(event)}\n\n" in body, body
    queued_frame = f"event: message\ndata: {json.dumps(queued)}\n\n"
    assert queued_frame in body, body
    assert body.count("id:") == 1, body


class _AlwaysFailingWaitStore(InMemorySessionStore):
    """Store whose wait and get always raise."""

    async def wait_for_messages(self, session_id: str, timeout_seconds: float) -> list[dict]:
        raise ConnectionError("down")

    async def get(self, session_id: str) -> Session | None:
        raise ConnectionError("down")


@pytest.mark.asyncio
@pytest.mark.unit
async def test_store_feed_raises_after_consecutive_wait_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """A transient wait failure is retried; the failure that reaches the cap is raised."""
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_MAX_STORE_FAILURES", 3)
    feed = _StoreFeed(_AlwaysFailingWaitStore(), "sid", _EventFeed(None))

    assert await feed.next_tick(0.01) == (None, [])
    assert await feed.next_tick(0.01) == (None, [])
    with pytest.raises(ConnectionError):
        await feed.next_tick(0.01)
    await feed.close()


@pytest.mark.asyncio
@pytest.mark.unit
async def test_store_feed_resets_failure_count_on_success(monkeypatch: pytest.MonkeyPatch) -> None:
    """A successful wait clears the consecutive-failure count."""
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_MAX_STORE_FAILURES", 2)
    store = _AlwaysFailingWaitStore()
    feed = _StoreFeed(store, "sid", _EventFeed(None))
    await feed.next_tick(0.01)
    assert feed.failures.count == 1
    monkeypatch.setattr(_AlwaysFailingWaitStore, "wait_for_messages", InMemorySessionStore.wait_for_messages)
    await feed.next_tick(0.01)

    assert feed.failures.count == 0
    await feed.close()


@pytest.mark.asyncio
@pytest.mark.unit
async def test_refresh_session_raises_after_consecutive_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    """The refresh failure that reaches the cap is raised."""
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_MAX_STORE_FAILURES", 2)
    store = _AlwaysFailingWaitStore()
    failures = _StoreFailures()

    assert await _refresh_session(store, "sid", failures) is True
    with pytest.raises(ConnectionError):
        await _refresh_session(store, "sid", failures)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_keep_session_alive_ends_after_consecutive_refresh_failures(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A permanently broken store ends the keepalive task with the last error, logged, instead of retrying forever."""
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_MAX_STORE_FAILURES", 3)
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._session_refresh_seconds", lambda store, default: 0.001)

    with caplog.at_level(logging.WARNING, logger="fastapi_mcp_router.router"), pytest.raises(ConnectionError):
        await asyncio.wait_for(_keep_session_alive(_AlwaysFailingWaitStore(), "sid"), timeout=2)

    assert any("keepalive" in r.getMessage() and "3 consecutive" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_store_feed_close_does_not_raise_at_failure_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """Teardown of a completed failing wait at the cap logs instead of raising, so feed cleanup still runs."""
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_MAX_STORE_FAILURES", 1)
    feed = _StoreFeed(_AlwaysFailingWaitStore(), "sid", _EventFeed(None))
    feed.pending = asyncio.ensure_future(feed.store.wait_for_messages("sid", 0.01))
    await asyncio.wait({feed.pending})

    assert await feed.cancel_pending() == []
    await feed.close()

    assert feed.pending is None


@pytest.mark.asyncio
@pytest.mark.integration
async def test_sse_stream_ends_with_error_event_after_persistent_store_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A store that keeps failing ends the SSE stream with the error event."""
    app, _store = _build_store_app()
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _init_store_session(client)
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.01)
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_MAX_STORE_FAILURES", 3)

    async def failing_dequeue(self: InMemorySessionStore, sid: str) -> list[dict]:
        raise RuntimeError("store down")

    with patch.object(InMemorySessionStore, "dequeue_messages", failing_dequeue):
        capture = await _run_sse_capture(
            app,
            headers={"Authorization": "Bearer test-token", "Mcp-Session-Id": session_id},
            settle_seconds=1.0,
        )

    assert "event: error" in "".join(capture.chunks)


@pytest.mark.asyncio
@pytest.mark.unit
async def test_request_stream_send_blocked_at_close_is_not_queued_after_drain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A producer blocked on a full stream whose slot frees as the stream closes never lands in the drained queue."""
    monkeypatch.setattr(streams_module, "_QUEUE_MAX", 1)
    stream = _RequestStream()
    first, blocked = {"n": 1}, {"n": 2}
    assert await stream.send(first)
    producer = asyncio.ensure_future(stream.send(blocked))
    await asyncio.sleep(0)
    consumer = asyncio.ensure_future(stream.frames().__anext__())
    stream.close()
    drained: list[dict] = []

    async def drain_after_close() -> None:
        drained.extend(stream.drain())

    flush = asyncio.ensure_future(drain_after_close())

    queued = await producer
    await flush
    await consumer
    late = stream.drain()

    assert late == []
    assert drained.count(blocked) == (1 if queued else 0)
