"""Tests for OAuth session management in MCP router.

Tests the session creation, validation, and lifecycle for OAuth (Bearer token)
connections, ensuring the initialize method creates sessions and subsequent
requests validate them properly.
"""

from collections.abc import Callable
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from fastapi_mcp_router import MCPToolRegistry, create_mcp_router
from fastapi_mcp_router.types import McpSessionData

# Test fixtures


@pytest.fixture(name="registry")
def registry_fixture() -> MCPToolRegistry:
    """Create tool registry with test tool."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def ping() -> str:
        """Simple ping tool."""
        return "pong"

    return registry


@pytest.fixture(name="session_store")
def session_store_fixture() -> dict[str, McpSessionData]:
    """Create in-memory session store for testing."""
    return {}


@pytest.fixture(name="connection_id")
def connection_id_fixture() -> UUID:
    """Create test connection ID."""
    return uuid4()


# Helper functions


def make_jsonrpc_request(
    method: str,
    params: dict[str, object] | None = None,
    request_id: int | str | None = 1,
) -> dict[str, object]:
    """Create JSON-RPC 2.0 request body."""
    request: dict[str, object] = {
        "jsonrpc": "2.0",
        "method": method,
    }
    if params is not None:
        request["params"] = params
    if request_id is not None:
        request["id"] = request_id
    return request


# Session management tests


@pytest.mark.integration
def test_oauth_initialize_creates_session_and_returns_header(
    registry: MCPToolRegistry,
    session_store: dict[str, McpSessionData],
    connection_id: UUID,
):
    """Test OAuth initialize request creates session and returns Mcp-Session-Id header."""

    async def session_getter(session_id: str) -> McpSessionData | None:
        """Get session from store."""
        return session_store.get(session_id)

    async def session_creator(oauth_client_id: UUID | None, conn_id: UUID | None) -> str:
        """Create new session."""
        session_id = f"session_{uuid4()}"
        session_store[session_id] = McpSessionData(
            session_id=session_id,
            oauth_client_id=oauth_client_id,
            connection_id=conn_id,
            last_event_id=0,
            created_at=datetime.now(),
        )
        return session_id

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Validate bearer token and set connection_id in request.state."""
        return bearer_token == "valid-token"

    # Need to set connection_id in request.state for session creation
    app = FastAPI()

    # Create middleware to set connection_id after auth
    @app.middleware("http")
    async def set_connection_id(request: Request, call_next):
        """Set connection_id in request.state for OAuth connections."""
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            request.state.connection_id = connection_id
        response = await call_next(request)
        return response

    mcp_router = create_mcp_router(
        registry,
        auth_validator=auth_validator,
        session_getter=session_getter,
        session_creator=session_creator,
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    request = make_jsonrpc_request(
        method="initialize",
        params={"protocolVersion": "2025-06-18"},
    )

    response = client.post(
        "/mcp",
        json=request,
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "Authorization": "Bearer valid-token",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "result" in data
    assert data["result"]["protocolVersion"] == "2025-06-18"

    # Should return Mcp-Session-Id header
    assert "Mcp-Session-Id" in response.headers
    session_id = response.headers["Mcp-Session-Id"]
    assert session_id.startswith("session_")

    # Session should exist in store
    assert session_id in session_store
    assert session_store[session_id].connection_id == connection_id


@pytest.mark.integration
def test_oauth_session_getter_path_does_not_persist_negotiated_protocol_version(
    connection_id: UUID,
):
    """Documents a known limitation: unlike session_store, the callback-based
    session_getter/session_creator path has no way to persist the protocol
    version negotiated at initialize (McpSessionData has no protocol_version
    field, and SessionCreator is not passed one). A later request that omits
    the header re-negotiates from scratch and defaults to 2025-03-26, so
    icons gated on 2025-11-25 are omitted even though the session originally
    negotiated 2025-11-25. See _resolve_session's docstring in router.py."""
    registry = MCPToolRegistry()

    @registry.tool(icons=[{"src": "https://example.com/icon.png"}])
    async def icon_tool() -> str:
        """Tool with icon."""
        return "ok"

    session_store: dict[str, McpSessionData] = {}

    async def session_getter(session_id: str) -> McpSessionData | None:
        return session_store.get(session_id)

    async def session_creator(oauth_client_id: UUID | None, conn_id: UUID | None) -> str:
        session_id = f"session_{uuid4()}"
        session_store[session_id] = McpSessionData(
            session_id=session_id,
            oauth_client_id=oauth_client_id,
            connection_id=conn_id,
            last_event_id=0,
            created_at=datetime.now(),
        )
        return session_id

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return bearer_token == "valid-token"

    app = FastAPI()

    @app.middleware("http")
    async def set_connection_id(request: Request, call_next):
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            request.state.connection_id = connection_id
        return await call_next(request)

    mcp_router = create_mcp_router(
        registry,
        auth_validator=auth_validator,
        session_getter=session_getter,
        session_creator=session_creator,
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    init_response = client.post(
        "/mcp",
        json=make_jsonrpc_request(method="initialize", params={"protocolVersion": "2025-11-25"}),
        headers={"MCP-Protocol-Version": "2025-11-25", "Authorization": "Bearer valid-token"},
    )
    session_id = init_response.headers["Mcp-Session-Id"]

    # Subsequent request omits MCP-Protocol-Version entirely.
    list_response = client.post(
        "/mcp",
        json=make_jsonrpc_request(method="tools/list"),
        headers={"Authorization": "Bearer valid-token", "Mcp-Session-Id": session_id},
    )

    tools = list_response.json()["result"]["tools"]
    assert "icons" not in tools[0]


@pytest.mark.integration
def test_oauth_initialize_without_connection_id_returns_401(
    registry: MCPToolRegistry,
    session_store: dict[str, McpSessionData],
):
    """Test OAuth initialize returns 401 when auth_validator doesn't set connection_id."""

    async def session_getter(session_id: str) -> McpSessionData | None:
        """Get session from store."""
        return session_store.get(session_id)

    async def session_creator(oauth_client_id: UUID | None, conn_id: UUID | None) -> str:
        """Create new session."""
        session_id = f"session_{uuid4()}"
        session_store[session_id] = McpSessionData(
            session_id=session_id,
            oauth_client_id=oauth_client_id,
            connection_id=conn_id,
            last_event_id=0,
            created_at=datetime.now(),
        )
        return session_id

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Validate bearer token but DON'T set connection_id."""
        return bearer_token == "valid-token"

    app = FastAPI()
    mcp_router = create_mcp_router(
        registry,
        auth_validator=auth_validator,
        session_getter=session_getter,
        session_creator=session_creator,
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    request = make_jsonrpc_request(
        method="initialize",
        params={"protocolVersion": "2025-06-18"},
    )

    response = client.post(
        "/mcp",
        json=request,
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "Authorization": "Bearer valid-token",
        },
    )

    assert response.status_code == 401
    data = response.json()
    assert "error" in data
    assert data["error"] == "unauthorized"
    assert "identity" in data["error_description"].lower()
    # WWW-Authenticate is absent when oauth_resource_metadata is not configured (AC-9)
    assert "WWW-Authenticate" not in response.headers


@pytest.mark.integration
@pytest.mark.parametrize(
    ("method", "params"),
    [("tools/call", {"name": "ping", "arguments": {}}), ("ping", None), ("tools/list", None)],
)
def test_oauth_request_without_session_id_returns_400(
    registry: MCPToolRegistry,
    session_store: dict[str, McpSessionData],
    method: str,
    params: dict[str, object] | None,
):
    """Test OAuth non-initialize requests require the Mcp-Session-Id header."""

    async def session_getter(session_id: str) -> McpSessionData | None:
        """Get session from store."""
        return session_store.get(session_id)

    async def session_creator(oauth_client_id: UUID | None, conn_id: UUID | None) -> str:
        """Create new session."""
        session_id = f"session_{uuid4()}"
        session_store[session_id] = McpSessionData(
            session_id=session_id,
            oauth_client_id=oauth_client_id,
            connection_id=conn_id,
            last_event_id=0,
            created_at=datetime.now(),
        )
        return session_id

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Validate bearer token."""
        return bearer_token == "valid-token"

    app = FastAPI()
    mcp_router = create_mcp_router(
        registry,
        auth_validator=auth_validator,
        session_getter=session_getter,
        session_creator=session_creator,
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    response = client.post(
        "/mcp",
        json=make_jsonrpc_request(method=method, params=params),
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "Authorization": "Bearer valid-token",
            # Missing Mcp-Session-Id header
        },
    )

    assert response.status_code == 400
    data = response.json()
    assert data["error"] == "missing_session_id"
    assert "Mcp-Session-Id" in data["error_description"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("method", "params", "check"),
    [
        ("tools/call", {"name": "ping", "arguments": {}}, lambda r: r["content"][0]["text"] == "pong"),
        ("ping", None, lambda r: r == {}),
        ("tools/list", None, lambda r: "ping" in [t["name"] for t in r["tools"]]),
    ],
    ids=["tools-call", "ping", "tools-list"],
)
def test_oauth_request_with_valid_session_succeeds(
    registry: MCPToolRegistry,
    session_store: dict[str, McpSessionData],
    connection_id: UUID,
    method: str,
    params: dict[str, object] | None,
    check: Callable[[dict[str, Any]], bool],
):
    """Test OAuth tools/call, ping, and tools/list succeed with a valid session ID."""
    # Pre-create session
    session_id = f"session_{uuid4()}"
    session_store[session_id] = McpSessionData(
        session_id=session_id,
        oauth_client_id=None,
        connection_id=connection_id,
        last_event_id=0,
        created_at=datetime.now(),
    )

    async def session_getter(sid: str) -> McpSessionData | None:
        """Get session from store."""
        return session_store.get(sid)

    async def session_creator(oauth_client_id: UUID | None, conn_id: UUID | None) -> str:
        """Create new session."""
        new_sid = f"session_{uuid4()}"
        session_store[new_sid] = McpSessionData(
            session_id=new_sid,
            oauth_client_id=oauth_client_id,
            connection_id=conn_id,
            last_event_id=0,
            created_at=datetime.now(),
        )
        return new_sid

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Validate bearer token."""
        return bearer_token == "valid-token"

    app = FastAPI()

    @app.middleware("http")
    async def set_connection_id(request: Request, call_next):
        """Set the connection id the pre-created session is bound to."""
        request.state.connection_id = connection_id
        return await call_next(request)

    mcp_router = create_mcp_router(
        registry,
        auth_validator=auth_validator,
        session_getter=session_getter,
        session_creator=session_creator,
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    response = client.post(
        "/mcp",
        json=make_jsonrpc_request(method=method, params=params),
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "Authorization": "Bearer valid-token",
            "Mcp-Session-Id": session_id,
        },
    )

    assert response.status_code == 200
    assert check(response.json()["result"])


@pytest.mark.integration
def test_oauth_tools_call_with_expired_session_returns_404(
    registry: MCPToolRegistry,
    session_store: dict[str, McpSessionData],
):
    """Test OAuth tools/call with expired/nonexistent session returns 404."""

    async def session_getter(session_id: str) -> McpSessionData | None:
        """Get session from store - simulate expired session."""
        return None  # Session not found/expired

    async def session_creator(oauth_client_id: UUID | None, conn_id: UUID | None) -> str:
        """Create new session."""
        session_id = f"session_{uuid4()}"
        session_store[session_id] = McpSessionData(
            session_id=session_id,
            oauth_client_id=oauth_client_id,
            connection_id=conn_id,
            last_event_id=0,
            created_at=datetime.now(),
        )
        return session_id

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Validate bearer token."""
        return bearer_token == "valid-token"

    app = FastAPI()
    mcp_router = create_mcp_router(
        registry,
        auth_validator=auth_validator,
        session_getter=session_getter,
        session_creator=session_creator,
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    request = make_jsonrpc_request(
        method="tools/call",
        params={"name": "ping", "arguments": {}},
    )

    response = client.post(
        "/mcp",
        json=request,
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "Authorization": "Bearer valid-token",
            "Mcp-Session-Id": "expired_session_123",
        },
    )

    assert response.status_code == 404
    data = response.json()
    assert "error" in data
    assert data["error"] == "session_expired"
    assert "expired_session_123" in data["error_description"]


@pytest.mark.integration
def test_api_key_connections_bypass_session_validation(
    registry: MCPToolRegistry,
    session_store: dict[str, McpSessionData],
):
    """Test API key connections remain stateless and don't require sessions."""

    async def session_getter(session_id: str) -> McpSessionData | None:
        """Get session from store."""
        return session_store.get(session_id)

    async def session_creator(oauth_client_id: UUID | None, conn_id: UUID | None) -> str:
        """Create new session."""
        session_id = f"session_{uuid4()}"
        session_store[session_id] = McpSessionData(
            session_id=session_id,
            oauth_client_id=oauth_client_id,
            connection_id=conn_id,
            last_event_id=0,
            created_at=datetime.now(),
        )
        return session_id

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Validate credentials."""
        if api_key:
            return api_key == "valid-key"
        if bearer_token:
            return bearer_token == "valid-token"
        return False

    app = FastAPI()
    mcp_router = create_mcp_router(
        registry,
        auth_validator=auth_validator,
        session_getter=session_getter,
        session_creator=session_creator,
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    # API key connections should work without session management
    request = make_jsonrpc_request(
        method="tools/call",
        params={"name": "ping", "arguments": {}},
    )

    response = client.post(
        "/mcp",
        json=request,
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "X-API-Key": "valid-key",
            # No Mcp-Session-Id header - API key connections are stateless
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "result" in data
    assert data["result"]["content"][0]["text"] == "pong"


@pytest.mark.integration
def test_oauth_sse_without_connection_id_returns_401(
    registry: MCPToolRegistry,
    session_store: dict[str, McpSessionData],
):
    """Test OAuth SSE (GET) returns 401 when auth_validator doesn't set connection_id."""

    async def session_getter(session_id: str) -> McpSessionData | None:
        """Get session from store."""
        return session_store.get(session_id)

    async def session_creator(oauth_client_id: UUID | None, conn_id: UUID | None) -> str:
        """Create new session."""
        session_id = f"session_{uuid4()}"
        session_store[session_id] = McpSessionData(
            session_id=session_id,
            oauth_client_id=oauth_client_id,
            connection_id=conn_id,
            last_event_id=0,
            created_at=datetime.now(),
        )
        return session_id

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Validate bearer token but DON'T set connection_id."""
        return bearer_token == "valid-token"

    app = FastAPI()
    mcp_router = create_mcp_router(
        registry,
        auth_validator=auth_validator,
        session_getter=session_getter,
        session_creator=session_creator,
        legacy_sse=True,
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    # GET request for SSE without connection_id set
    response = client.get(
        "/mcp",
        headers={
            "Authorization": "Bearer valid-token",
        },
    )

    assert response.status_code == 401
    data = response.json()
    assert "error" in data
    assert data["error"] == "unauthorized"
    assert "identity" in data["error_description"].lower()
    # WWW-Authenticate is absent when oauth_resource_metadata is not configured (AC-9)
    assert "WWW-Authenticate" not in response.headers
