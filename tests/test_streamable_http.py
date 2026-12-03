"""Integration tests for Streamable HTTP (POST endpoint SSE responses).

Tests the POST /mcp endpoint's ability to return StreamingResponse when the
client sends Accept: text/event-stream and a session_store is configured.

Covers:
- POST with Accept: text/event-stream + method=initialize returns
  StreamingResponse with Content-Type: text/event-stream and Mcp-Session-Id header.
- POST with Accept: application/json returns JSONResponse (existing behavior).
- Initialize stores clientInfo from params; session_store.get() reflects it.
- Initialize stores capabilities from params; session_store.get() reflects it.
- legacy_sse=True registers GET endpoint; client receives SSE stream via GET.
- legacy_sse=False (default) omits GET endpoint; GET returns 405.
- legacy_sse=True serves both GET SSE and POST Streamable HTTP simultaneously.
- Client with protocolVersion: "2025-03-26" receives "2025-03-26" in response.

SSE response reading strategy:
  httpx2.AsyncClient with ASGITransport accumulates SSE body automatically.
  The body contains one or more 'data: ...' lines terminated by a blank line.
  Tests decode response.text to verify the SSE payload.
"""

import asyncio
import json
from datetime import UTC, datetime, timedelta

import httpx2
import pytest
from fastapi import FastAPI
from starlette.requests import ClientDisconnect

from fastapi_mcp_router import (
    InMemorySessionStore,
    MCPError,
    MCPToolRegistry,
    ProgressCallback,
    ToolContext,
    create_mcp_router,
    runtime_methods,
    runtime_stateless,
    runtime_tasks,
)
from fastapi_mcp_router import streams as streams_module
from tests.conftest import SseCapture

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _build_stateful_app(store: InMemorySessionStore) -> FastAPI:
    """Create a FastAPI app configured with the given session_store.

    Args:
        store: InMemorySessionStore instance to pass to create_mcp_router.

    Returns:
        FastAPI app with POST /mcp endpoint and session_store enabled.
    """
    registry = MCPToolRegistry()

    async def auth_validator(api_key: str | None, bearer_token: str | None) -> bool:
        """Accept any request with X-API-Key or Bearer token."""
        return api_key is not None or bearer_token is not None

    router = create_mcp_router(registry, session_store=store, auth_validator=auth_validator)
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    return app


async def _post_initialize(
    client: httpx2.AsyncClient,
    extra_headers: dict[str, str] | None = None,
    params: dict[str, object] | None = None,
) -> httpx2.Response:
    """POST initialize to /mcp and return the raw response.

    Args:
        client: Configured AsyncClient for the app.
        extra_headers: Additional request headers to merge in.
        params: JSON-RPC params dict (merged into the request body).

    Returns:
        httpx2.Response from the POST.
    """
    headers = {"X-API-Key": "test-key", "MCP-Protocol-Version": "2025-06-18"}
    if extra_headers:
        headers.update(extra_headers)

    body: dict[str, object] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-06-18"},
    }
    if params:
        existing_params = body["params"]
        assert isinstance(existing_params, dict)
        existing_params.update(params)

    return await client.post("/mcp", json=body, headers=headers)


# ---------------------------------------------------------------------------
# POST with Accept: text/event-stream returns StreamingResponse
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_post_sse_accept_returns_streaming_response_with_headers() -> None:
    """POST initialize with Accept: text/event-stream returns StreamingResponse.

    Verifies that the response Content-Type is text/event-stream and that
    the Mcp-Session-Id header is set when session_store is configured.
    """
    store = InMemorySessionStore()
    app = _build_stateful_app(store)

    capture = SseCapture(app)
    transport = httpx2.ASGITransport(app=capture)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await _post_initialize(
            client,
            extra_headers={"Accept": "text/event-stream"},
        )

    assert response.status_code == 200
    content_type = response.headers.get("content-type", "")
    assert "text/event-stream" in content_type, f"Expected text/event-stream, got: {content_type!r}"
    assert "mcp-session-id" in response.headers, "Expected Mcp-Session-Id header in response"
    session_id = response.headers["mcp-session-id"]
    assert session_id, "Mcp-Session-Id must be non-empty"


# ---------------------------------------------------------------------------
# SSE response body contains a valid JSON-RPC data event
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_post_sse_body_contains_jsonrpc_data_event() -> None:
    """SSE response body contains a 'data: ...' line with the JSON-RPC result.

    The router wraps the JSON-RPC initialize result in a single SSE data event
    formatted as 'data: <json>\\n\\n'.
    """
    store = InMemorySessionStore()
    app = _build_stateful_app(store)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await _post_initialize(
            client,
            extra_headers={"Accept": "text/event-stream"},
        )

    assert response.status_code == 200
    body_text = response.text
    assert "data: " in body_text, f"Expected SSE 'data: ' prefix in body, got: {body_text!r}"

    # Extract the JSON payload from the first data line
    for line in body_text.splitlines():
        if line.startswith("data: "):
            payload = json.loads(line[len("data: ") :])
            assert payload.get("jsonrpc") == "2.0"
            assert "result" in payload
            break
    else:
        pytest.fail(f"No 'data: ' line found in SSE body: {body_text!r}")


# ---------------------------------------------------------------------------
# POST with Accept: application/json returns JSONResponse unchanged
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_post_json_accept_returns_json_response() -> None:
    """POST initialize with Accept: application/json returns JSONResponse.

    Verifies the existing behavior is unaffected: a standard JSON-RPC response
    with Content-Type application/json and Mcp-Session-Id header is returned.
    """
    store = InMemorySessionStore()
    app = _build_stateful_app(store)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await _post_initialize(
            client,
            extra_headers={"Accept": "application/json"},
        )

    assert response.status_code == 200
    content_type = response.headers.get("content-type", "")
    assert "application/json" in content_type, f"Expected application/json, got: {content_type!r}"
    assert "text/event-stream" not in content_type

    data = response.json()
    assert data.get("jsonrpc") == "2.0"
    assert "result" in data


# ---------------------------------------------------------------------------
# Initialize stores clientInfo from params
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_initialize_stores_client_info_in_session() -> None:
    """Initialize stores clientInfo from params; session_store.get() has client_info.

    Sends initialize with clientInfo: {name: 'test-client', version: '1.0'} and
    verifies the created session reflects that value.
    """
    store = InMemorySessionStore()
    app = _build_stateful_app(store)

    client_info = {"name": "test-client", "version": "1.0"}

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await _post_initialize(
            client,
            params={"clientInfo": client_info},
        )

    assert response.status_code == 200
    session_id = response.headers.get("mcp-session-id")
    assert session_id, "initialize must return Mcp-Session-Id header"

    session = await store.get(session_id)
    assert session is not None, f"Session {session_id!r} not found in store after initialize"
    assert session.client_info == client_info, f"Expected client_info={client_info!r}, got {session.client_info!r}"


# ---------------------------------------------------------------------------
# Initialize stores capabilities from params
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_initialize_stores_capabilities_in_session() -> None:
    """Initialize stores capabilities from params; session_store.get() has capabilities.

    Sends initialize with capabilities: {roots: {listChanged: True}} and verifies
    the created session reflects that value.
    """
    store = InMemorySessionStore()
    app = _build_stateful_app(store)

    capabilities = {"roots": {"listChanged": True}}

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await _post_initialize(
            client,
            params={"capabilities": capabilities},
        )

    assert response.status_code == 200
    session_id = response.headers.get("mcp-session-id")
    assert session_id, "initialize must return Mcp-Session-Id header"

    session = await store.get(session_id)
    assert session is not None, f"Session {session_id!r} not found in store after initialize"
    assert session.capabilities == capabilities, f"Expected capabilities={capabilities!r}, got {session.capabilities!r}"


# ---------------------------------------------------------------------------
# legacy_sse=True registers GET endpoint; client receives SSE stream
# ---------------------------------------------------------------------------


def _build_legacy_sse_app() -> FastAPI:
    """Create a FastAPI app with legacy_sse=True and session callbacks.

    Args: (none)

    Returns:
        FastAPI app with GET /mcp SSE endpoint and POST /mcp endpoint.
    """
    from datetime import UTC, datetime
    from uuid import uuid4

    from fastapi_mcp_router.types import McpSessionData

    session_store_dict: dict[str, McpSessionData] = {}

    async def auth_validator(api_key: str | None, bearer_token: str | None) -> bool:
        """Accept all Bearer token requests."""
        return bearer_token is not None

    async def session_getter(session_id: str) -> McpSessionData | None:
        """Return session data from in-memory store.

        Args:
            session_id: Session identifier to look up.

        Returns:
            McpSessionData if found, None otherwise.
        """
        return session_store_dict.get(session_id)

    async def session_creator(oauth_client_id: object, connection_id: object) -> str:
        """Generate a session ID and store McpSessionData.

        Args:
            oauth_client_id: UUID of the OAuth client, or None.
            connection_id: UUID of the connection, or None.

        Returns:
            The new session ID string.
        """
        session_id = str(uuid4())
        session_store_dict[session_id] = McpSessionData(
            session_id=session_id,
            oauth_client_id=None,
            connection_id=None,
            last_event_id=0,
            created_at=datetime.now(UTC),
        )
        return session_id

    from fastapi import Request

    fastapi_app = FastAPI()

    @fastapi_app.middleware("http")
    async def set_bearer_state(request: Request, call_next):  # type: ignore[no-untyped-def]
        """Set request.state fields so session_creator can run for Bearer tokens."""
        from uuid import uuid4 as _uuid4

        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            request.state.oauth_client_id = _uuid4()
            request.state.connection_id = _uuid4()
        return await call_next(request)

    mcp_router = create_mcp_router(
        MCPToolRegistry(),
        auth_validator=auth_validator,
        session_getter=session_getter,
        session_creator=session_creator,
        legacy_sse=True,
    )
    fastapi_app.include_router(mcp_router, prefix="/mcp")
    return fastapi_app


@pytest.mark.asyncio
@pytest.mark.integration
async def test_legacy_sse_true_get_returns_200_sse_stream() -> None:
    """legacy_sse=True registers GET endpoint; GET returns 200 with SSE stream.

    Sends a GET /mcp with a Bearer token (which triggers session_creator) and
    verifies the response status is 200 with Content-Type text/event-stream.
    """
    import asyncio
    import contextlib

    fastapi_app = _build_legacy_sse_app()
    capture = SseCapture(fastapi_app)
    transport = httpx2.ASGITransport(app=capture)

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        task = asyncio.create_task(client.get("/mcp", headers={"Authorization": "Bearer test-token"}))

        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(capture.headers_received.wait()), timeout=5.0)

        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    assert capture.status_code == 200, f"Expected 200 from GET /mcp with legacy_sse=True, got {capture.status_code}"
    content_type = capture.headers.get("content-type", "")
    assert "text/event-stream" in content_type, f"Expected text/event-stream, got: {content_type!r}"


# ---------------------------------------------------------------------------
# legacy_sse=False (default) omits GET endpoint; GET returns 405
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_legacy_sse_false_get_returns_405() -> None:
    """legacy_sse=False (default) omits GET endpoint; GET returns 405.

    Creates a router without legacy_sse=True and verifies that GET /mcp returns
    HTTP 405. This covers both the default (False) and an explicit False.
    """
    store = InMemorySessionStore()
    app = _build_stateful_app(store)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/mcp",
            headers={"X-API-Key": "test-key"},
        )

    assert response.status_code == 405, f"Expected 405 when legacy_sse=False, got {response.status_code}"


# ---------------------------------------------------------------------------
# legacy_sse=True serves both GET SSE and POST Streamable HTTP
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_legacy_sse_true_serves_both_get_and_post() -> None:
    """legacy_sse=True serves both GET SSE and POST Streamable HTTP simultaneously.

    Verifies that with legacy_sse=True:
    - GET /mcp with Bearer token returns 200 (SSE endpoint is registered).
    - POST /mcp with Accept: text/event-stream returns 200 (POST endpoint works).
    """
    import asyncio
    import contextlib

    fastapi_app = _build_legacy_sse_app()

    # Verify GET returns 200
    capture = SseCapture(fastapi_app)
    transport_get = httpx2.ASGITransport(app=capture)
    async with httpx2.AsyncClient(transport=transport_get, base_url="http://test") as client:
        task = asyncio.create_task(client.get("/mcp", headers={"Authorization": "Bearer test-token"}))
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(asyncio.shield(capture.headers_received.wait()), timeout=5.0)
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task

    assert capture.status_code == 200, f"GET /mcp expected 200, got {capture.status_code}"

    # Verify POST returns 200 with SSE accept header
    transport_post = httpx2.ASGITransport(app=fastapi_app)
    async with httpx2.AsyncClient(transport=transport_post, base_url="http://test") as client:
        response = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            },
            headers={
                "Authorization": "Bearer test-token",
                "MCP-Protocol-Version": "2025-06-18",
                "Accept": "text/event-stream",
            },
        )

    assert response.status_code == 200, f"POST /mcp expected 200, got {response.status_code}"
    data = response.json()
    assert data.get("jsonrpc") == "2.0", f"Expected JSON-RPC 2.0 response from POST, got: {data!r}"
    assert "result" in data, f"Expected 'result' key in POST response: {data!r}"


# ---------------------------------------------------------------------------
# protocolVersion: "2025-03-26" in request reflected in server response
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_protocol_version_2025_03_26_reflected_in_response() -> None:
    """Client sending protocolVersion: "2025-03-26" receives "2025-03-26" in response.

    Sends initialize with protocolVersion "2025-03-26" in both the params and the
    MCP-Protocol-Version header, then verifies the JSON-RPC result contains the
    same version string.
    """
    registry = MCPToolRegistry()
    mcp_router = create_mcp_router(registry)
    app = FastAPI()
    app.include_router(mcp_router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-03-26"},
            },
            headers={"MCP-Protocol-Version": "2025-03-26", "X-API-Key": "test-key"},
        )

    assert response.status_code == 200, f"Expected 200, got {response.status_code}"
    data = response.json()
    assert data.get("jsonrpc") == "2.0"
    assert "result" in data, f"Expected 'result' key in response: {data!r}"
    result = data["result"]
    assert result.get("protocolVersion") == "2025-03-26", (
        f"Expected protocolVersion '2025-03-26' in result, got: {result.get('protocolVersion')!r}"
    )


# ---------------------------------------------------------------------------
# POST with Accept: text/event-stream but session_store=None
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_post_sse_accept_stateless_returns_json_response() -> None:
    """POST Accept: text/event-stream with session_store=None returns JSONResponse.

    When no session_store is configured, the router cannot create sessions.
    SSE requests fall through to JSONResponse (fallback behavior).
    """
    registry = MCPToolRegistry()
    router = create_mcp_router(registry)
    app = FastAPI()
    app.include_router(router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            },
            headers={
                "Accept": "text/event-stream",
                "MCP-Protocol-Version": "2025-06-18",
                "X-API-Key": "test-key",
            },
        )

    assert response.status_code == 200
    content_type = response.headers.get("content-type", "")
    assert "application/json" in content_type, (
        f"Expected application/json fallback for stateless SSE request, got: {content_type!r}"
    )
    assert "text/event-stream" not in content_type, (
        f"Did not expect text/event-stream when session_store=None, got: {content_type!r}"
    )
    data = response.json()
    assert data.get("jsonrpc") == "2.0"
    assert "result" in data


# ---------------------------------------------------------------------------
# Initialize without clientInfo defaults to client_info={}
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_initialize_without_client_info_stores_empty_dict() -> None:
    """Initialize request without clientInfo creates session with client_info={}.

    When params contains no clientInfo key, the router defaults to {} and stores
    that value in the session. session_store.get() must reflect client_info={}.
    """
    store = InMemorySessionStore()
    app = _build_stateful_app(store)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await _post_initialize(client)

    assert response.status_code == 200
    session_id = response.headers.get("mcp-session-id")
    assert session_id, "initialize must return Mcp-Session-Id header"

    session = await store.get(session_id)
    assert session is not None, f"Session {session_id!r} not found in store"
    assert session.client_info == {}, f"Expected client_info={{}} when clientInfo omitted, got {session.client_info!r}"


# ---------------------------------------------------------------------------
# Initialize without capabilities defaults to capabilities={}
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_initialize_without_capabilities_stores_empty_dict() -> None:
    """Initialize request without capabilities creates session with capabilities={}.

    When params contains no capabilities key, the router defaults to {} and stores
    that value in the session. session_store.get() must reflect capabilities={}.
    """
    store = InMemorySessionStore()
    app = _build_stateful_app(store)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await _post_initialize(client)

    assert response.status_code == 200
    session_id = response.headers.get("mcp-session-id")
    assert session_id, "initialize must return Mcp-Session-Id header"

    session = await store.get(session_id)
    assert session is not None, f"Session {session_id!r} not found in store"
    assert session.capabilities == {}, (
        f"Expected capabilities={{}} when capabilities omitted, got {session.capabilities!r}"
    )


# ---------------------------------------------------------------------------
# Accept: application/json, text/event-stream chooses SSE
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_post_combined_accept_header_chooses_sse() -> None:
    """POST with Accept: application/json, text/event-stream returns SSE response.

    Per MCP spec: when Accept includes text/event-stream, the server SHOULD use SSE.
    The router checks "text/event-stream" in accept, so the combined header triggers SSE.
    """
    store = InMemorySessionStore()
    app = _build_stateful_app(store)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await _post_initialize(
            client,
            extra_headers={"Accept": "application/json, text/event-stream"},
        )

    assert response.status_code == 200
    content_type = response.headers.get("content-type", "")
    assert "text/event-stream" in content_type, (
        f"Expected text/event-stream when Accept includes text/event-stream, got: {content_type!r}"
    )


# ---------------------------------------------------------------------------
# Accept with unknown media type defaults to JSON response
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_post_unknown_accept_header_defaults_to_json() -> None:
    """POST with Accept: text/xml falls back to JSONResponse.

    When the Accept header contains no recognized media types, the router
    treats the request as application/json (fallback behavior).
    """
    store = InMemorySessionStore()
    app = _build_stateful_app(store)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await _post_initialize(
            client,
            extra_headers={"Accept": "text/xml"},
        )

    assert response.status_code == 200
    content_type = response.headers.get("content-type", "")
    assert "application/json" in content_type, (
        f"Expected application/json fallback for Accept: text/xml, got: {content_type!r}"
    )
    assert "text/event-stream" not in content_type
    data = response.json()
    assert data.get("jsonrpc") == "2.0"
    assert "result" in data


# ---------------------------------------------------------------------------
# Concurrent POST SSE responses with distinct session IDs
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_concurrent_post_sse_requests_get_distinct_session_ids() -> None:
    """Two concurrent POST SSE requests return distinct Mcp-Session-Id headers.

    Uses asyncio.gather() to send two initialize requests simultaneously.
    Each request must produce a unique session ID, confirming independent sessions.
    """
    store = InMemorySessionStore()
    app = _build_stateful_app(store)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response_a, response_b = await asyncio.gather(
            _post_initialize(client, extra_headers={"Accept": "text/event-stream"}),
            _post_initialize(client, extra_headers={"Accept": "text/event-stream"}),
        )

    assert response_a.status_code == 200, f"Request A failed with {response_a.status_code}"
    assert response_b.status_code == 200, f"Request B failed with {response_b.status_code}"

    session_id_a = response_a.headers.get("mcp-session-id")
    session_id_b = response_b.headers.get("mcp-session-id")

    assert session_id_a, "Request A must return Mcp-Session-Id header"
    assert session_id_b, "Request B must return Mcp-Session-Id header"
    assert session_id_a != session_id_b, (
        f"Concurrent requests must produce distinct session IDs, both got: {session_id_a!r}"
    )


# ---------------------------------------------------------------------------
# Full MCP 2025-06-18 Streamable HTTP lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_mcp_2025_06_18_full_lifecycle_initialize_sse_then_tools_call() -> None:
    """MCP 2025-06-18 client initializes via SSE POST then calls a tool via POST.

    Step 1: POST initialize with Accept: text/event-stream and
    MCP-Protocol-Version: 2025-06-18. Verify the response is SSE and
    extract the Mcp-Session-Id header.

    Step 2: POST tools/call with the session ID from step 1. Verify the
    JSON-RPC result contains the expected tool output.

    This test verifies the full Streamable HTTP round-trip.
    """
    registry = MCPToolRegistry()

    @registry.tool()
    async def greet(name: str) -> str:
        """Return a greeting for the given name.

        Args:
            name: Name to greet.

        Returns:
            Greeting string.
        """
        return f"Hello, {name}!"

    store = InMemorySessionStore()

    async def auth_validator(api_key: str | None, bearer_token: str | None) -> bool:
        """Accept any request with X-API-Key header."""
        return api_key is not None

    router = create_mcp_router(registry, session_store=store, auth_validator=auth_validator)
    app = FastAPI()
    app.include_router(router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        # Step 1: POST initialize with Accept: text/event-stream
        init_response = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "clientInfo": {"name": "mcp-test-client", "version": "1.0"},
                    "capabilities": {},
                },
            },
            headers={
                "X-API-Key": "test-key",
                "MCP-Protocol-Version": "2025-06-18",
                "Accept": "text/event-stream",
            },
        )

        assert init_response.status_code == 200, (
            f"initialize expected 200, got {init_response.status_code}: {init_response.text}"
        )
        content_type = init_response.headers.get("content-type", "")
        assert "text/event-stream" in content_type, (
            f"Expected SSE response to initialize, got content-type: {content_type!r}"
        )
        session_id = init_response.headers.get("mcp-session-id")
        assert session_id, "Initialize SSE response must include Mcp-Session-Id header"

        # Step 2: POST tools/call with the session ID from initialize
        call_response = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "greet",
                    "arguments": {"name": "World"},
                },
            },
            headers={
                "X-API-Key": "test-key",
                "MCP-Protocol-Version": "2025-06-18",
                "Mcp-Session-Id": session_id,
            },
        )

    assert call_response.status_code == 200, (
        f"tools/call expected 200, got {call_response.status_code}: {call_response.text}"
    )
    body = call_response.json()
    assert body.get("jsonrpc") == "2.0", f"Expected jsonrpc 2.0, got: {body!r}"
    assert body.get("id") == 2, f"Expected id 2, got: {body!r}"
    assert "result" in body, f"Expected 'result' in tools/call response, got: {body!r}"
    result = body["result"]
    content = result.get("content", [])
    assert len(content) == 1, f"Expected 1 content item, got: {content!r}"
    assert content[0]["type"] == "text", f"Expected text content, got: {content[0]!r}"
    assert content[0]["text"] == "Hello, World!", f"Expected 'Hello, World!', got: {content[0]['text']!r}"


# ---------------------------------------------------------------------------
# tools/call streamed on the POST's own SSE response
# ---------------------------------------------------------------------------

_AUTH_HEADERS = {"X-API-Key": "test-key", "MCP-Protocol-Version": "2025-06-18"}
_SSE_HEADERS = {**_AUTH_HEADERS, "Accept": "application/json, text/event-stream"}
_FRAME_TIMEOUT = 5.0


class _OpenCall:
    """A tools/call POST driven at the ASGI level with a recording send."""

    def __init__(self) -> None:
        self.frames: list[dict] = []
        self.finished = asyncio.Event()
        self.disconnect = asyncio.Event()
        self.release = asyncio.Event()
        self.task: asyncio.Task[None] | None = None

    async def wait_for_frames(self, count: int) -> None:
        async def _poll() -> None:
            while len(self.frames) < count:
                await asyncio.sleep(0.005)

        await asyncio.wait_for(_poll(), timeout=_FRAME_TIMEOUT)

    async def wait_finished(self) -> None:
        await asyncio.wait_for(self.finished.wait(), timeout=_FRAME_TIMEOUT)


def _start_call(
    app: FastAPI,
    session_id: str | None,
    body: dict[str, object],
    *,
    spec_version: str | None = None,
    block_body: bool = False,
) -> _OpenCall:
    """POST a request to /mcp with SSE Accept and capture frames as they are sent.

    Args:
        app: Application under test.
        session_id: Session header value, or None.
        body: JSON-RPC request body.
        spec_version: ASGI spec_version to advertise; 2.4 and later make a body
            send raise OSError once the client has disconnected.
        block_body: Hold every body send until ``call.release`` is set.
    """
    call = _OpenCall()
    headers = dict(_SSE_HEADERS)
    if session_id is not None:
        headers["Mcp-Session-Id"] = session_id
    payload = json.dumps(body).encode()
    raw_headers = [(k.lower().encode(), v.encode()) for k, v in headers.items()]
    raw_headers.append((b"content-type", b"application/json"))
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", **({"spec_version": spec_version} if spec_version else {})},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/mcp",
        "raw_path": b"/mcp",
        "root_path": "",
        "query_string": b"",
        "headers": raw_headers,
        "server": ("test", 80),
        "client": ("127.0.0.1", 1234),
    }
    sent_request = False
    buffer = ""

    async def receive() -> dict[str, object]:
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await call.disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, object]) -> None:
        nonlocal buffer
        if message["type"] != "http.response.body":
            return
        if block_body:
            await call.release.wait()
        if spec_version == "2.4" and call.disconnect.is_set():
            raise OSError("client disconnected")
        chunk = message.get("body", b"")
        assert isinstance(chunk, bytes)
        buffer += chunk.decode()
        while "\n\n" in buffer:
            frame, buffer = buffer.split("\n\n", 1)
            if frame.startswith("data: "):
                call.frames.append(json.loads(frame[len("data: ") :]))
        if not message.get("more_body", False):
            call.finished.set()

    async def _run() -> None:
        try:
            await app(scope, receive, send)  # type: ignore[arg-type]
        except (OSError, ClientDisconnect):
            pass  # servers swallow a failed send after the client went away
        finally:
            call.finished.set()

    call.task = asyncio.ensure_future(_run())
    return call


def _call_body(name: str, request_id: int = 7, meta: dict[str, object] | None = None) -> dict[str, object]:
    params: dict[str, object] = {"name": name, "arguments": {}}
    if meta is not None:
        params["_meta"] = meta
    return {"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": params}


def _stream_app(registry: MCPToolRegistry, store: InMemorySessionStore, sampling: bool = True) -> FastAPI:
    async def auth_validator(api_key: str | None, bearer_token: str | None) -> bool:
        return api_key == "test-key"

    router = create_mcp_router(
        registry,
        session_store=store,
        sampling_enabled=sampling,
        auth_validator=auth_validator,
    )
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    return app


async def _initialize(app: FastAPI, capabilities: dict[str, object] | None = None) -> str:
    """Initialize a session over JSON and return its session ID."""
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/mcp",
            headers=_AUTH_HEADERS,
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "capabilities": capabilities or {}},
            },
        )
    return response.headers["mcp-session-id"]


async def _post_json(app: FastAPI, session_id: str, body: dict[str, object]) -> httpx2.Response:
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        return await client.post("/mcp", headers={**_AUTH_HEADERS, "Mcp-Session-Id": session_id}, json=body)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sse_tools_call_streams_progress_and_log_before_result() -> None:
    registry = MCPToolRegistry()

    @registry.tool()
    async def work(ctx: ToolContext) -> str:
        """Report progress and log."""
        await ctx.report_progress(1, 3, "one")
        await ctx.report_progress(2, 3, "two")
        await ctx.log("info", "midway")
        await ctx.report_progress(3, 3, "three")
        return "done"

    store = InMemorySessionStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app)

    call = _start_call(app, sid, _call_body("work", meta={"progressToken": 42}))
    await call.wait_finished()

    methods = [frame.get("method") for frame in call.frames[:-1]]
    assert methods == [
        "notifications/progress",
        "notifications/progress",
        "notifications/message",
        "notifications/progress",
    ]
    assert [frame["params"]["progressToken"] for frame in call.frames[:2]] == [42, 42]
    assert call.frames[2]["params"]["logger"] == "work"
    assert call.frames[-1]["result"]["content"][0]["text"] == "done"
    assert call.frames[-1]["id"] == 7
    assert await store.dequeue_messages(sid) == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sse_tools_call_streams_injected_progress_callback_frames() -> None:
    registry = MCPToolRegistry()

    @registry.tool()
    async def work(progress: ProgressCallback) -> str:
        """Report progress via the injected callback."""
        await progress(1, 2, "a")
        await progress(2, 2, "b")
        return "done"

    store = InMemorySessionStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app)

    call = _start_call(app, sid, _call_body("work", meta={"progressToken": "tok"}))
    await call.wait_finished()

    assert [frame["params"]["progressToken"] for frame in call.frames[:-1]] == ["tok", "tok"]
    assert [frame["params"]["progress"] for frame in call.frames[:-1]] == [1, 2]
    assert call.frames[-1]["result"]["content"][0]["text"] == "done"
    assert await store.dequeue_messages(sid) == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sse_tools_call_sampling_round_trip_while_call_open() -> None:
    registry = MCPToolRegistry()

    @registry.tool()
    async def ask(ctx: ToolContext) -> str:
        """Ask the client LLM."""
        reply = await ctx.sample([{"role": "user", "content": {"type": "text", "text": "hi"}}], max_tokens=10)
        return reply["content"]["text"]

    store = InMemorySessionStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app, {"sampling": {}})

    call = _start_call(app, sid, _call_body("ask"))
    await call.wait_for_frames(1)

    request_frame = call.frames[0]
    assert request_frame["method"] == "sampling/createMessage"
    assert not call.finished.is_set()
    assert "temperature" not in request_frame["params"]

    reply = await _post_json(
        app,
        sid,
        {
            "jsonrpc": "2.0",
            "id": request_frame["id"],
            "result": {"role": "assistant", "content": {"type": "text", "text": "sampled!"}, "model": "m"},
        },
    )
    await call.wait_finished()

    assert reply.status_code == 202
    assert call.frames[-1]["result"]["content"][0]["text"] == "sampled!"
    assert await store.dequeue_messages(sid) == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sse_tools_call_elicitation_round_trip_forwards_schema_unchanged() -> None:
    schema = {
        "type": "object",
        "properties": {
            "color": {
                "type": "string",
                "title": "Color",
                "oneOf": [{"const": "r", "title": "Red"}, {"const": "g", "title": "Green"}],
                "default": "r",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string", "enum": ["a", "b"]},
                "uniqueItems": True,
            },
        },
        "required": ["color"],
    }
    registry = MCPToolRegistry()

    @registry.tool()
    async def pick(ctx: ToolContext) -> str:
        """Elicit a colour."""
        answer = await ctx.elicit("Pick one", schema)
        return f"{answer['action']}:{answer['content']['color']}"

    store = InMemorySessionStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app, {"elicitation": {}})

    call = _start_call(app, sid, _call_body("pick"))
    await call.wait_for_frames(1)

    request_frame = call.frames[0]
    assert request_frame["method"] == "elicitation/create"
    assert json.dumps(request_frame["params"]["requestedSchema"]) == json.dumps(schema)

    await _post_json(
        app,
        sid,
        {"jsonrpc": "2.0", "id": request_frame["id"], "result": {"action": "accept", "content": {"color": "g"}}},
    )
    await call.wait_finished()

    assert call.frames[-1]["result"]["content"][0]["text"] == "accept:g"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_json_mode_progress_still_uses_session_queue() -> None:
    registry = MCPToolRegistry()

    @registry.tool()
    async def work(ctx: ToolContext) -> str:
        """Report progress."""
        await ctx.report_progress(1, 2, "half")
        return "done"

    store = InMemorySessionStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app)

    response = await _post_json(app, sid, _call_body("work", meta={"progressToken": "tok"}))

    assert response.json()["result"]["content"][0]["text"] == "done"
    queued = await store.dequeue_messages(sid)
    assert [m["method"] for m in queued] == ["notifications/progress"]
    assert queued[0]["params"]["progressToken"] == "tok"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_error_from_tool_matches_between_sse_and_json_paths() -> None:
    registry = MCPToolRegistry()

    @registry.tool()
    async def boom() -> str:
        """Raise a protocol error."""
        raise MCPError(code=-32602, message="bad thing", data={"field": "x"})

    store = InMemorySessionStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app)

    call = _start_call(app, sid, _call_body("boom"))
    await call.wait_finished()
    json_response = await _post_json(app, sid, _call_body("boom"))

    assert call.frames[-1]["error"] == json_response.json()["error"]
    assert call.frames[-1]["error"]["code"] == -32602
    assert len(call.frames) == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_client_error_reply_makes_sample_raise_with_client_code() -> None:
    registry = MCPToolRegistry()

    @registry.tool()
    async def ask(ctx: ToolContext) -> str:
        """Ask the client LLM and surface a protocol failure."""
        await ctx.sample([{"role": "user", "content": {"type": "text", "text": "hi"}}], max_tokens=10)
        return "unreachable"

    store = InMemorySessionStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app, {"sampling": {}})

    call = _start_call(app, sid, _call_body("ask"))
    await call.wait_for_frames(1)
    await _post_json(
        app,
        sid,
        {"jsonrpc": "2.0", "id": call.frames[0]["id"], "error": {"code": -1, "message": "User rejected"}},
    )
    await call.wait_finished()

    assert call.frames[-1]["error"]["code"] == -1
    assert call.frames[-1]["error"]["message"] == "User rejected"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sample_without_client_sampling_capability_returns_32601() -> None:
    registry = MCPToolRegistry()

    @registry.tool()
    async def ask(ctx: ToolContext) -> str:
        """Ask the client LLM."""
        await ctx.sample([], max_tokens=10)
        return "unreachable"

    store = InMemorySessionStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app, {})

    call = _start_call(app, sid, _call_body("ask"))
    await call.wait_finished()

    assert call.frames[-1]["error"]["code"] == -32601
    assert call.frames[-1]["error"]["message"] == "Client does not support sampling"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateless_context_log_is_noop_and_elicit_returns_32601() -> None:
    registry = MCPToolRegistry()

    @registry.tool()
    async def logs(ctx: ToolContext) -> str:
        """Log without a session."""
        await ctx.log("info", "ignored")
        return "ok"

    @registry.tool()
    async def asks(ctx: ToolContext) -> str:
        """Elicit without a session."""
        await ctx.elicit("name?", {"type": "object"})
        return "unreachable"

    app = FastAPI()
    app.include_router(create_mcp_router(registry), prefix="/mcp")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        logged = await client.post("/mcp", headers=_SSE_HEADERS, json=_call_body("logs"))
        elicited = await client.post("/mcp", headers=_SSE_HEADERS, json=_call_body("asks"))

    assert logged.json()["result"]["content"][0]["text"] == "ok"
    assert elicited.json()["error"]["code"] == -32601


async def _wait_for_queue(store: InMemorySessionStore, sid: str, count: int) -> list[dict]:
    """Collect messages from the session queue until at least ``count`` arrived."""
    collected: list[dict] = []

    async def _poll() -> None:
        while len(collected) < count:
            collected.extend(await store.dequeue_messages(sid))
            await asyncio.sleep(0.005)

    await asyncio.wait_for(_poll(), timeout=_FRAME_TIMEOUT)
    return collected


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("spec_version", ["2.0", "2.4"])
async def test_disconnect_closes_stream_and_routes_late_log_to_session_queue(
    spec_version: str, caplog: pytest.LogCaptureFixture
) -> None:
    gate = asyncio.Event()
    reached_end = asyncio.Event()
    registry = MCPToolRegistry()

    @registry.tool()
    async def slow(ctx: ToolContext) -> str:
        """Wait for a gate, log, then finish."""
        await gate.wait()
        await ctx.log("info", "late")
        reached_end.set()
        return "done"

    store = InMemorySessionStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app)

    with caplog.at_level("WARNING", logger="fastapi_mcp_router.router"):
        call = _start_call(app, sid, _call_body("slow"), spec_version=spec_version)
        await asyncio.sleep(0.05)
        call.disconnect.set()
        gate.set()
        await asyncio.wait_for(reached_end.wait(), timeout=_FRAME_TIMEOUT)
        await call.wait_finished()
        queued = await _wait_for_queue(store, sid, 1)
        assert call.task is not None
        await asyncio.wait_for(call.task, timeout=_FRAME_TIMEOUT)

    assert [m["method"] for m in queued] == ["notifications/message"]
    assert all(frame.get("id") != 7 for frame in call.frames)
    drops = [r for r in caplog.records if "response" in r.getMessage() and "7" in r.getMessage()]
    assert len(drops) == 1, f"Expected one dropped-response warning, got: {[r.getMessage() for r in caplog.records]!r}"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_disconnect_with_blocked_send_moves_all_queued_logs_to_session_queue(
    caplog: pytest.LogCaptureFixture,
) -> None:
    emitted = asyncio.Event()
    registry = MCPToolRegistry()

    @registry.tool()
    async def chatty(ctx: ToolContext) -> str:
        """Emit three logs."""
        for index in range(3):
            await ctx.log("info", f"msg-{index}")
        emitted.set()
        return "done"

    class _YieldingStore(InMemorySessionStore):
        async def enqueue_message(self, session_id: str, message: dict) -> None:
            await asyncio.sleep(0)
            await super().enqueue_message(session_id, message)

    store = _YieldingStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app)

    with caplog.at_level("WARNING", logger="fastapi_mcp_router.router"):
        call = _start_call(app, sid, _call_body("chatty"), block_body=True)
        await asyncio.wait_for(emitted.wait(), timeout=_FRAME_TIMEOUT)
        call.disconnect.set()
        await call.wait_finished()
        queued = await _wait_for_queue(store, sid, 3)
        await asyncio.sleep(0.05)

    assert sorted(m["params"]["data"] for m in queued) == ["msg-0", "msg-1", "msg-2"]
    assert call.frames == []
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1, warnings
    assert "response" in warnings[0] and "7" in warnings[0]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_failing_enqueue_does_not_drop_remaining_leftovers(caplog: pytest.LogCaptureFixture) -> None:
    emitted = asyncio.Event()
    registry = MCPToolRegistry()

    @registry.tool()
    async def chatty(ctx: ToolContext) -> str:
        """Emit three logs."""
        for index in range(3):
            await ctx.log("info", f"msg-{index}")
        emitted.set()
        return "done"

    class _FlakyStore(InMemorySessionStore):
        armed = False

        async def enqueue_message(self, session_id: str, message: dict) -> None:
            if self.armed and message.get("params", {}).get("data") == "msg-0":
                raise ConnectionError("store outage")
            await super().enqueue_message(session_id, message)

    store = _FlakyStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app)
    store.armed = True

    with caplog.at_level("ERROR", logger="fastapi_mcp_router.router"):
        call = _start_call(app, sid, _call_body("chatty"), block_body=True)
        await asyncio.wait_for(emitted.wait(), timeout=_FRAME_TIMEOUT)
        call.disconnect.set()
        await call.wait_finished()
        queued = await _wait_for_queue(store, sid, 2)

    assert sorted(m["params"]["data"] for m in queued) == ["msg-1", "msg-2"]
    failures = [r for r in caplog.records if r.levelname == "ERROR" and "7" in r.getMessage()]
    assert len(failures) == 1 and failures[0].exc_info is not None


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("with_token", [True, False], ids=["progress_token", "no_progress_token"])
async def test_cancelled_notification_ends_stream_without_response_frame(with_token: bool) -> None:
    started = asyncio.Event()
    registry = MCPToolRegistry()

    @registry.tool()
    async def loop(ctx: ToolContext) -> str:
        """Report progress until cancelled."""
        started.set()
        while True:
            await ctx.report_progress(1, 2)
            await asyncio.sleep(0.01)

    store = InMemorySessionStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app)

    meta: dict[str, object] | None = {"progressToken": "tok"} if with_token else None
    call = _start_call(app, sid, _call_body("loop", meta=meta))
    await asyncio.wait_for(started.wait(), timeout=_FRAME_TIMEOUT)
    if with_token:
        await call.wait_for_frames(1)
    cancel = await _post_json(
        app,
        sid,
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 7}},
    )
    await call.wait_finished()

    assert cancel.status_code == 202
    assert all(frame.get("id") != 7 for frame in call.frames)
    if with_token:
        assert all(frame["method"] == "notifications/progress" for frame in call.frames)
    else:
        assert call.frames == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sse_unserializable_log_payload_is_rejected_and_stream_still_responds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = MCPToolRegistry()

    @registry.tool()
    async def bad_log(ctx: ToolContext) -> str:
        """Log a payload JSON cannot encode."""
        await ctx.log("info", {"when": datetime.now()})
        return "unreachable"

    store = InMemorySessionStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app)

    with caplog.at_level("ERROR"):
        call = _start_call(app, sid, _call_body("bad_log"))
        await call.wait_finished()

    # ctx.log is best-effort: the rejected payload is logged, never framed or requeued.
    assert any("Failed to enqueue log notification" in r.getMessage() for r in caplog.records)
    assert len(call.frames) == 1
    assert call.frames[0]["id"] == 7
    assert call.frames[0]["result"]["content"][0]["text"] == "unreachable"
    assert await store.dequeue_messages(sid) == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_request_stream_send_fast_path_returns_true_when_room() -> None:
    stream = streams_module._RequestStream()

    sent = await asyncio.wait_for(stream.send({"jsonrpc": "2.0", "method": "x"}), timeout=_FRAME_TIMEOUT)

    assert sent is True
    assert stream.drain() == [{"jsonrpc": "2.0", "method": "x"}]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_request_stream_blocked_send_times_out_and_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(streams_module, "_QUEUE_MAX", 1)
    monkeypatch.setattr(streams_module, "_STREAM_SEND_TIMEOUT", 0.01)
    stream = streams_module._RequestStream()
    assert await stream.send({"method": "first"}) is True

    sent = await asyncio.wait_for(
        stream.send({"method": "second"}, timeout=streams_module._STREAM_SEND_TIMEOUT), timeout=_FRAME_TIMEOUT
    )

    assert sent is False
    assert stream.drain() == [{"method": "first"}]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_request_stream_final_and_terminator_wait_past_notification_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(streams_module, "_QUEUE_MAX", 1)
    monkeypatch.setattr(streams_module, "_STREAM_SEND_TIMEOUT", 0.01)
    stream = streams_module._RequestStream()
    assert await stream.send({"method": "first"}) is True
    notification_sent = await asyncio.wait_for(
        stream.send({"method": "second"}, timeout=streams_module._STREAM_SEND_TIMEOUT), timeout=_FRAME_TIMEOUT
    )
    assert notification_sent is False
    final = {"jsonrpc": "2.0", "id": 7, "result": {}}

    async def _finish() -> None:
        assert await stream.send(final) is True
        assert await stream.send(None) is True

    producer = asyncio.ensure_future(_finish())
    await asyncio.sleep(0.1)  # well beyond the notification timeout
    assert not producer.done()
    frames = [frame async for frame in stream.frames()]
    await asyncio.wait_for(producer, timeout=_FRAME_TIMEOUT)

    assert [json.loads(f[len("data: ") :]) for f in frames] == [{"method": "first"}, final]


@pytest.mark.unit
def test_runtime_modules_bind_no_constant_copies() -> None:
    assert "_STREAM_SEND_TIMEOUT" not in vars(runtime_tasks)
    assert "_STREAM_SEND_TIMEOUT" not in vars(runtime_methods)
    assert "_QUEUE_MAX" not in vars(runtime_tasks)
    assert "_SUBSCRIPTIONS_MAX" not in vars(runtime_methods)
    assert "_SUBSCRIPTIONS_MAX" not in vars(runtime_stateless)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_request_stream_send_rejects_nan_payload() -> None:
    stream = streams_module._RequestStream()

    with pytest.raises(ValueError):
        await stream.send({"result": float("nan")})


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sse_success_frame_equals_json_path_response() -> None:
    registry = MCPToolRegistry()

    @registry.tool()
    async def echo() -> dict:
        """Return structured data."""
        return {"a": 1, "b": [1, 2]}

    store = InMemorySessionStore()
    app = _stream_app(registry, store)
    sid = await _initialize(app)

    call = _start_call(app, sid, _call_body("echo"))
    await call.wait_finished()
    json_response = await _post_json(app, sid, _call_body("echo"))

    assert call.frames == [json_response.json()]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sse_tools_call_refreshes_session_while_running(monkeypatch: pytest.MonkeyPatch) -> None:
    """A long streamed tool call keeps its session fresh so a create sweep cannot expire it."""
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._session_refresh_seconds", lambda _store, _ceiling: 0.05)
    registry = MCPToolRegistry()
    store = InMemorySessionStore(ttl_seconds=100)
    release = asyncio.Event()

    @registry.tool()
    async def slow(ctx: ToolContext) -> str:
        """Wait until released."""
        await ctx.report_progress(1, 2, "start")
        await release.wait()
        return "done"

    app = _stream_app(registry, store)
    sid = await _initialize(app)

    call = _start_call(app, sid, _call_body("slow", meta={"progressToken": 1}))
    await asyncio.sleep(0.1)
    store._sessions[sid].last_activity -= timedelta(seconds=90)
    await asyncio.sleep(0.3)
    last_activity = store._sessions[sid].last_activity
    release.set()
    await call.wait_finished()

    assert datetime.now(UTC) - last_activity < timedelta(seconds=30)
