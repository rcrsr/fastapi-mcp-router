"""Graceful shutdown tests for SSE streams.

Tests verify that calling MCPRouter.shutdown() causes SSE generators to exit
and yield a server-shutdown comment.
"""

import asyncio
import contextlib
import json
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, MutableMapping
from datetime import UTC, datetime
from uuid import UUID, uuid4

import httpx2
import pytest
from fastapi import FastAPI, Request

from fastapi_mcp_router import (
    AuthConfig,
    InMemorySessionStore,
    MCPRouter,
    SessionCallbacks,
    SessionConfig,
    TaskConfig,
    ToolContext,
)
from fastapi_mcp_router import streams as streams_module
from fastapi_mcp_router.types import EventSubscriber, MCPSessionData
from tests.conftest import SseCapture, accept_test_key, asgi_client, bearer_identity, mount_mcp

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _build_app(
    event_subscriber: EventSubscriber | None = None,
) -> tuple[FastAPI, MCPRouter]:
    """Build a FastAPI app mounting a stateful MCPRouter.

    Args:
        event_subscriber: Optional EventSubscriber passed through to the router.

    Returns:
        Tuple of (FastAPI app, MCPRouter); awaiting router.shutdown() triggers graceful shutdown.
    """
    session_store: dict[str, MCPSessionData] = {}

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept all Bearer-token requests.

        Args:
            api_key: API key header value, or None.
            bearer_token: Bearer token value, or None.

        Returns:
            True when a Bearer token is present.
        """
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
    async def set_bearer_state(request: Request, call_next: Callable[..., Awaitable[object]]) -> object:
        """Attach oauth_client_id and connection_id to request.state for Bearer tokens.

        Args:
            request: Incoming HTTP request.
            call_next: Next ASGI handler.

        Returns:
            HTTP response from the next handler.
        """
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

    return fastapi_app, mcp_router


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


# ---------------------------------------------------------------------------
# Test 1: shutdown() stops event_stream (with event_subscriber)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_shutdown_stops_event_stream() -> None:
    """Calling shutdown() terminates the SSE stream and yields server-shutdown.

    Creates a router with a blocking event_subscriber (never yields).
    After the stream starts, awaits shutdown() and verifies the response completes with a server-shutdown comment.
    """

    async def blocking_subscriber(
        session_id: str,
        last_event_id: int | None,
    ) -> AsyncGenerator[tuple[int, dict], None]:
        """Block forever without yielding events.

        Args:
            session_id: MCP session ID.
            last_event_id: Last-Event-ID value from header, or None.
        """
        await asyncio.Event().wait()
        yield 0, {}  # pragma: no cover  — makes this an async generator

    fastapi_app, mcp = _build_app(event_subscriber=blocking_subscriber)
    transport = httpx2.ASGITransport(app=fastapi_app)

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _create_session(client)

    capture = SseCapture(fastapi_app)
    sse_transport = httpx2.ASGITransport(app=capture)

    async with httpx2.AsyncClient(transport=sse_transport, base_url="http://test") as sse_client:
        sse_task = asyncio.create_task(
            sse_client.get(
                "/mcp",
                headers={
                    "Authorization": "Bearer test-token",
                    "Mcp-Session-Id": session_id,
                },
            )
        )

        # Wait for headers before signalling shutdown.
        await asyncio.wait_for(capture.headers_received.wait(), timeout=5.0)

        # Trigger graceful shutdown.
        await mcp.shutdown()

        # Stream must terminate without an external cancel.
        await asyncio.wait_for(sse_task, timeout=5.0)

    assert capture.status_code == 200
    full_content = "".join(capture.chunks)
    assert ": server-shutdown" in full_content, f"Expected server-shutdown comment in SSE stream, got: {full_content!r}"


# ---------------------------------------------------------------------------
# Test 2: shutdown() stops keepalive-only stream (event_subscriber=None)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_shutdown_stops_keepalive_only_stream() -> None:
    """Calling shutdown() terminates a keepalive-only SSE stream.

    Creates a router with no event_subscriber so the generator runs the
    keepalive-only branch. After the stream starts, awaits shutdown()
    and verifies the response completes with a server-shutdown comment.
    """
    fastapi_app, mcp = _build_app(event_subscriber=None)
    transport = httpx2.ASGITransport(app=fastapi_app)

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _create_session(client)

    capture = SseCapture(fastapi_app)
    sse_transport = httpx2.ASGITransport(app=capture)

    async with httpx2.AsyncClient(transport=sse_transport, base_url="http://test") as sse_client:
        sse_task = asyncio.create_task(
            sse_client.get(
                "/mcp",
                headers={
                    "Authorization": "Bearer test-token",
                    "Mcp-Session-Id": session_id,
                },
            )
        )

        # Wait for headers before signalling shutdown.
        await asyncio.wait_for(capture.headers_received.wait(), timeout=5.0)

        # Trigger graceful shutdown; the tick loop notices it within one tick.
        await mcp.shutdown()

        # Stream must terminate without an external cancel.
        await asyncio.wait_for(sse_task, timeout=5.0)

    assert capture.status_code == 200
    full_content = "".join(capture.chunks)
    assert ": server-shutdown" in full_content, (
        f"Expected server-shutdown comment in keepalive-only SSE stream, got: {full_content!r}"
    )


# ---------------------------------------------------------------------------
# Test 3: MCPRouter.shutdown() sets _shutdown_event
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.unit
async def test_mcp_router_shutdown_method() -> None:
    """MCPRouter.shutdown() sets _shutdown_event to signal active streams.

    Verifies that _shutdown_event is not set at construction time and that
    calling shutdown() sets it.
    """
    mcp = MCPRouter()

    assert not mcp._shutdown_event.is_set(), "_shutdown_event must not be set at construction"

    await mcp.shutdown()

    assert mcp._shutdown_event.is_set(), "_shutdown_event must be set after shutdown()"


# ---------------------------------------------------------------------------
# Test: the router's shutdown event may be bound to a different event loop
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_keepalive_only_stream_honours_shutdown_across_event_loops(monkeypatch: pytest.MonkeyPatch) -> None:
    """A keepalive-only SSE stream ends on shutdown() when the event was first used in another loop.

    Loop 1 opens and cancels a stream, which binds the router's event to
    that loop under waiting; loop 2 opens a stream, awaits shutdown(), and the
    stream must still close with a server-shutdown comment.
    """
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.01)
    fastapi_app, mcp = _build_app(event_subscriber=None)
    headers_template = {"Authorization": "Bearer test-token"}

    async def open_stream() -> tuple[SseCapture, asyncio.Task[httpx2.Response], httpx2.AsyncClient]:
        client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=fastapi_app), base_url="http://test")
        session_id = await _create_session(client)
        capture = SseCapture(fastapi_app)
        sse_client = httpx2.AsyncClient(transport=httpx2.ASGITransport(app=capture), base_url="http://test")
        task = asyncio.create_task(sse_client.get("/mcp", headers={**headers_template, "Mcp-Session-Id": session_id}))
        await asyncio.wait_for(capture.headers_received.wait(), timeout=5.0)
        return capture, task, sse_client

    async def first_loop() -> None:
        _, task, sse_client = await open_stream()
        await asyncio.sleep(0.1)  # more than one tick
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
        await sse_client.aclose()

    async def second_loop() -> tuple[SseCapture, httpx2.Response]:
        capture, task, sse_client = await open_stream()
        await asyncio.sleep(0.1)  # let the stream block before the event is set
        await mcp.shutdown()
        response = await asyncio.wait_for(task, timeout=5.0)
        await sse_client.aclose()
        return capture, response

    asyncio.run(first_loop())
    capture, response = asyncio.run(second_loop())

    assert response.status_code == 200
    assert ": server-shutdown" in "".join(capture.chunks)


# ---------------------------------------------------------------------------
# In-flight streamed tools/call handlers
# ---------------------------------------------------------------------------

_KEY = {"X-API-Key": "test-key"}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_shutdown_cancels_and_awaits_streamed_tools_call() -> None:
    """shutdown() cancels a streamed legacy tools/call handler and ends its stream without a result."""
    mcp = MCPRouter(auth=AuthConfig(validator=accept_test_key), sessions=SessionConfig(store=InMemorySessionStore()))
    started, cancelled = asyncio.Event(), asyncio.Event()

    @mcp.tool()
    async def block() -> str:
        """Block until cancelled."""
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "unreachable"

    async with asgi_client(mount_mcp(mcp), headers=_KEY) as client:
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}
        opened = await client.post("/mcp", json=init)
        headers = {
            "Mcp-Session-Id": opened.headers["Mcp-Session-Id"],
            "MCP-Protocol-Version": "2025-06-18",
            "Accept": "text/event-stream",
        }
        body = {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "block", "arguments": {}}}
        post = asyncio.create_task(client.post("/mcp", json=body, headers=headers))
        await asyncio.wait_for(started.wait(), timeout=5.0)

        await mcp.shutdown()
        was_cancelled = cancelled.is_set()
        response = await asyncio.wait_for(post, timeout=5.0)

    assert was_cancelled
    assert '"result"' not in response.text
    assert mcp._runtime._tool_calls == set()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_shutdown_returns_when_tools_call_swallows_cancellation(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """shutdown() returns after the bounded wait when a streamed handler swallows cancellation."""
    monkeypatch.setattr("fastapi_mcp_router.runtime_base._SHUTDOWN_CANCEL_WAIT_SECONDS", 0.05)
    caplog.set_level(logging.WARNING, logger="fastapi_mcp_router.router")
    mcp = MCPRouter(auth=AuthConfig(validator=accept_test_key), sessions=SessionConfig(store=InMemorySessionStore()))
    started, release = asyncio.Event(), asyncio.Event()

    @mcp.tool()
    async def stubborn() -> str:
        """Swallow cancellation and keep running until released."""
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await release.wait()
        return "late"

    async with asgi_client(mount_mcp(mcp), headers=_KEY) as client:
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}
        opened = await client.post("/mcp", json=init)
        headers = {
            "Mcp-Session-Id": opened.headers["Mcp-Session-Id"],
            "MCP-Protocol-Version": "2025-06-18",
            "Accept": "text/event-stream",
        }
        body = {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "stubborn", "arguments": {}}}
        post = asyncio.create_task(client.post("/mcp", json=body, headers=headers))
        try:
            await asyncio.wait_for(started.wait(), timeout=5.0)

            await asyncio.wait_for(mcp.shutdown(), timeout=2.0)

            assert len(mcp._runtime._tool_calls) == 1
            warnings = [
                r
                for r in caplog.records
                if r.name == "fastapi_mcp_router.router"
                and r.levelno == logging.WARNING
                and "still running" in r.getMessage()
                and "seconds after shutdown cancellation" in r.getMessage()
            ]
            assert len(warnings) == 1
        finally:
            release.set()
            await asyncio.wait_for(post, timeout=5.0)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_shutdown_cancels_tasks_when_tool_call_cancel_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    """shutdown() still cancels task runners when cancelling tools/call handlers raises."""
    mcp = MCPRouter(tasks=TaskConfig())
    supervisor = mcp._runtime.task_supervisor
    assert supervisor is not None
    calls: list[str] = []

    async def fail_cancel() -> None:
        raise RuntimeError("cancel failed")

    async def record_cancel_all() -> None:
        calls.append("cancel_all")

    monkeypatch.setattr(mcp._runtime, "cancel_tool_calls", fail_cancel)
    monkeypatch.setattr(supervisor, "cancel_all", record_cancel_all)

    with pytest.raises(RuntimeError, match="cancel failed"):
        await mcp.shutdown()

    assert calls == ["cancel_all"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_shutdown_ends_committed_stateless_tools_call_stream() -> None:
    """shutdown() cancels a stateless tools/call whose stream already committed and the stream ends."""
    mcp = MCPRouter()
    started, cancelled = asyncio.Event(), asyncio.Event()

    @mcp.tool()
    async def block(ctx: ToolContext) -> str:
        """Report progress to commit the stream, then block."""
        await ctx.report_progress(1, 2, "half")
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "unreachable"

    version = "2026-07-28"
    meta = {
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientCapabilities": {},
        "progressToken": "tok",
    }
    body = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {"name": "block", "arguments": {}, "_meta": meta},
    }
    headers = {
        "MCP-Protocol-Version": version,
        "Mcp-Method": "tools/call",
        "Mcp-Name": "block",
        "Accept": "application/json, text/event-stream",
    }
    async with asgi_client(mount_mcp(mcp), headers=_KEY) as client:
        post = asyncio.create_task(client.post("/mcp", json=body, headers=headers))
        await asyncio.wait_for(started.wait(), timeout=5.0)

        await mcp.shutdown()
        response = await asyncio.wait_for(post, timeout=5.0)

    assert cancelled.is_set()
    assert "progressToken" in response.text
    assert '"result"' not in response.text
    assert mcp._runtime._tool_calls == set()


_STATELESS_VERSION = "2026-07-28"


def _stateless_call(name: str) -> tuple[dict, dict]:
    """Build a 2026-07-28 tools/call body and SSE-accepting headers for ``name``."""
    meta = {
        "io.modelcontextprotocol/protocolVersion": _STATELESS_VERSION,
        "io.modelcontextprotocol/clientCapabilities": {},
        "progressToken": "tok",
    }
    body = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {"name": name, "arguments": {}, "_meta": meta},
    }
    headers = {
        "MCP-Protocol-Version": _STATELESS_VERSION,
        "Mcp-Method": "tools/call",
        "Mcp-Name": name,
        "Accept": "application/json, text/event-stream",
    }
    return body, headers


@pytest.mark.integration
@pytest.mark.asyncio
async def test_shutdown_leaves_uncommitted_stateless_tools_call_running() -> None:
    """shutdown() does not cancel a stateless tools/call that has not committed to SSE."""
    mcp = MCPRouter()
    started, release, cancelled = asyncio.Event(), asyncio.Event(), asyncio.Event()

    @mcp.tool()
    async def slow() -> str:
        """Run without sending progress until released."""
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "done"

    body, headers = _stateless_call("slow")
    async with asgi_client(mount_mcp(mcp), headers=_KEY) as client:
        post = asyncio.create_task(client.post("/mcp", json=body, headers=headers))
        await asyncio.wait_for(started.wait(), timeout=5.0)
        tracked_before = set(mcp._runtime._tool_calls)

        await mcp.shutdown()
        release.set()
        response = await asyncio.wait_for(post, timeout=5.0)

    assert tracked_before == set()
    assert not cancelled.is_set()
    assert response.headers["content-type"].startswith("application/json")
    result = response.json()["result"]
    assert {"type": "text", "text": "done"} in result["content"]
    assert not result.get("isError")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_commit_tracks_stateless_tools_call_before_handler_resumes() -> None:
    """The call is tracked for shutdown by the time the tool resumes after its first notification."""
    mcp = MCPRouter()
    tracked: list[int] = []

    @mcp.tool()
    async def notify(ctx: ToolContext) -> str:
        """Report progress, then record how many calls are tracked."""
        await ctx.report_progress(1, 2, "half")
        tracked.append(len(mcp._runtime._tool_calls))
        return "done"

    body, headers = _stateless_call("notify")
    async with asgi_client(mount_mcp(mcp), headers=_KEY) as client:
        await asyncio.wait_for(client.post("/mcp", json=body, headers=headers), timeout=5.0)

    assert tracked == [1]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancel_tool_calls_leaves_cleanup_tasks_running() -> None:
    """cancel_tool_calls cancels held tools/call tasks but not tasks held through _hold_task."""
    runtime = MCPRouter()._runtime
    loop = asyncio.get_running_loop()
    cleanup = loop.create_task(asyncio.Event().wait())
    call = loop.create_task(asyncio.Event().wait())
    try:
        runtime._hold_task(cleanup)
        runtime._hold_tool_call(call)

        await runtime.cancel_tool_calls()

        assert not cleanup.cancelled()
        assert call.done()
        assert call.cancelled()
    finally:
        cleanup.cancel()
        call.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancel_tool_calls_logs_a_handler_that_fails_on_cancellation(caplog: pytest.LogCaptureFixture) -> None:
    """A handler whose cleanup raises during shutdown is logged with its traceback, and shutdown returns."""
    runtime = MCPRouter()._runtime

    async def fail_in_cleanup() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            raise RuntimeError("cleanup failed")

    call = asyncio.get_running_loop().create_task(fail_in_cleanup())
    runtime._hold_tool_call(call)
    await asyncio.sleep(0)

    await runtime.cancel_tool_calls()

    failures = [r for r in caplog.records if "failed during shutdown" in r.getMessage()]
    assert [r.exc_info[1] for r in failures if r.exc_info] == [call.exception()]


class _NoIterSet(set):
    """Set whose iteration raises, while copy() still works (C-level copy)."""

    def __iter__(self):
        raise AssertionError("cancel_tool_calls iterated the live set")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancel_tool_calls_snapshots_set_once() -> None:
    """cancel_tool_calls copies the tool-call set instead of iterating it while other threads mutate it."""
    runtime = MCPRouter()._runtime
    call = asyncio.get_running_loop().create_task(asyncio.Event().wait())
    try:
        runtime._tool_calls = _NoIterSet({call})

        await runtime.cancel_tool_calls()

        assert call.cancelled()
    finally:
        call.cancel()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_server_cancelling_an_uncommitted_stateless_request_cancels_the_tool() -> None:
    """When the server cancels the request before any notification, the tool is cancelled with it."""
    mcp = MCPRouter()
    started, cancelled = asyncio.Event(), asyncio.Event()

    @mcp.tool()
    async def slow() -> str:
        """Block without sending progress."""
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "unreachable"

    body, headers = _stateless_call("slow")
    async with asgi_client(mount_mcp(mcp), headers=_KEY) as client:
        post = asyncio.create_task(client.post("/mcp", json=body, headers=headers))
        await asyncio.wait_for(started.wait(), timeout=5.0)

        post.cancel()
        with pytest.raises(asyncio.CancelledError):
            await post

        await asyncio.wait_for(cancelled.wait(), timeout=5.0)


# ---------------------------------------------------------------------------
# Shutdown with a client that stopped reading a full request stream
# ---------------------------------------------------------------------------


class _StalledExchange:
    """A raw ASGI POST whose first non-empty body write blocks until ``release`` is set."""

    def __init__(self, app: FastAPI, headers: dict[str, str], body: Mapping[str, object]) -> None:
        self.status = 0
        self.body = b""
        self.release = asyncio.Event()
        self.disconnect = asyncio.Event()
        payload = json.dumps(body).encode()
        header_map = {**headers, "content-type": "application/json"}
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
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
        stalled = False

        async def receive() -> dict[str, object]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await self.disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message: MutableMapping[str, object]) -> None:
            nonlocal stalled
            if message["type"] == "http.response.start":
                status = message["status"]
                assert isinstance(status, int)
                self.status = status
            chunk = message.get("body", b"")
            if message["type"] == "http.response.body" and isinstance(chunk, bytes) and chunk:
                if not stalled:
                    stalled = True
                    await self.release.wait()
                self.body += chunk

        self.task = asyncio.ensure_future(app(scope, receive, send))


def _add_flooding_tool(mcp: MCPRouter, *, tool_returns: bool) -> tuple[asyncio.Event, asyncio.Event]:
    """Register a tool that overfills the request stream, then blocks or returns.

    Returns:
        Events set when the tool finished sending and when it saw cancellation.
    """
    started, cancelled = asyncio.Event(), asyncio.Event()

    @mcp.tool()
    async def flood(ctx: ToolContext) -> str:
        """Send more progress notifications than the stream queue holds."""
        for n in range(streams_module._QUEUE_MAX + 1):
            await ctx.report_progress(n + 1, 10, "step")
        started.set()
        if tool_returns:
            return "done"
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "unreachable"

    return started, cancelled


async def _assert_shutdown_with_stalled_client(
    mcp: MCPRouter, exchange: _StalledExchange, started: asyncio.Event, cancelled: asyncio.Event, tool_returns: bool
) -> None:
    await asyncio.wait_for(started.wait(), timeout=5.0)
    await asyncio.sleep(0.05)

    await asyncio.wait_for(mcp.shutdown(), timeout=5.0)

    assert mcp._runtime._tool_calls == set()
    if not tool_returns:
        assert cancelled.is_set()
    exchange.release.set()
    await asyncio.wait_for(exchange.task, timeout=5.0)
    assert exchange.status == 200
    text = exchange.body.decode()
    assert text.count("notifications/progress") == streams_module._QUEUE_MAX + 1
    if not tool_returns:
        assert '"result"' not in text


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("tool_returns", [False, True])
async def test_shutdown_returns_when_legacy_stream_client_stops_reading(
    monkeypatch: pytest.MonkeyPatch, tool_returns: bool
) -> None:
    """shutdown() returns and the stream ends when a legacy client stopped reading a full stream."""
    monkeypatch.setattr(streams_module, "_QUEUE_MAX", 2)
    mcp = MCPRouter(auth=AuthConfig(validator=accept_test_key), sessions=SessionConfig(store=InMemorySessionStore()))
    started, cancelled = _add_flooding_tool(mcp, tool_returns=tool_returns)
    app = mount_mcp(mcp)

    async with asgi_client(app, headers=_KEY) as client:
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}
        opened = await client.post("/mcp", json=init)
    meta = {"progressToken": "tok"}
    body = {
        "jsonrpc": "2.0",
        "id": 9,
        "method": "tools/call",
        "params": {"name": "flood", "arguments": {}, "_meta": meta},
    }
    headers = {
        **_KEY,
        "Mcp-Session-Id": opened.headers["Mcp-Session-Id"],
        "MCP-Protocol-Version": "2025-06-18",
        "Accept": "text/event-stream",
    }
    exchange = _StalledExchange(app, headers, body)

    await _assert_shutdown_with_stalled_client(mcp, exchange, started, cancelled, tool_returns)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("tool_returns", [False, True])
async def test_shutdown_returns_when_stateless_stream_client_stops_reading(
    monkeypatch: pytest.MonkeyPatch, tool_returns: bool
) -> None:
    """shutdown() returns and the stream ends when a stateless client stopped reading a full stream."""
    monkeypatch.setattr(streams_module, "_QUEUE_MAX", 2)
    mcp = MCPRouter()
    started, cancelled = _add_flooding_tool(mcp, tool_returns=tool_returns)
    body, headers = _stateless_call("flood")
    exchange = _StalledExchange(mount_mcp(mcp), {**headers, **_KEY}, body)

    await _assert_shutdown_with_stalled_client(mcp, exchange, started, cancelled, tool_returns)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_result_of_a_tool_that_outlives_its_client_is_dropped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A tool that returns after the client left logs that its response was not delivered."""
    mcp = MCPRouter()
    started = asyncio.Event()

    @mcp.tool()
    async def stubborn(ctx: ToolContext) -> str:
        """Commit the stream, then return normally when cancelled."""
        await ctx.report_progress(1, 2)
        started.set()
        with contextlib.suppress(asyncio.CancelledError):
            await asyncio.Event().wait()
        return "too late"

    body, headers = _stateless_call("stubborn")
    exchange = _StalledExchange(mount_mcp(mcp), {**headers, **_KEY}, body)
    exchange.release.set()
    await asyncio.wait_for(started.wait(), timeout=5.0)
    (call,) = mcp._runtime._tool_calls

    exchange.disconnect.set()
    await asyncio.wait_for(exchange.task, timeout=5.0)
    await asyncio.wait_for(asyncio.wait({call}), timeout=5.0)

    assert "too late" not in exchange.body.decode()
    dropped = [r.getMessage() for r in caplog.records if "dropped before delivery" in r.getMessage()]
    assert dropped == ["Client disconnected; response for request 7 dropped before delivery"]
