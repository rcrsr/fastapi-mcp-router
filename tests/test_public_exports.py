"""Public export tests for fastapi-mcp-router.

Verifies what the top-level package exports: MCPRouter and the config objects
are present in __all__ and importable, the removed factory and registry names
are absent, and an app built from the exported names serves tool calls,
including a stateful app (Bearer auth plus session callbacks).
"""

import importlib
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from types import ModuleType
from uuid import UUID, uuid4

import httpx2
import pytest
import pytest_asyncio
from fastapi import FastAPI, Request

import fastapi_mcp_router
from fastapi_mcp_router import AuthConfig, MCPRouter, SessionCallbacks, SessionConfig
from fastapi_mcp_router.types import MCPSessionData
from tests.conftest import bearer_identity

# ---------------------------------------------------------------------------
# All expected exports present in __all__
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_all_exports_present_in_dunder_all():
    """Test the expected public names exist in fastapi_mcp_router.__all__."""
    expected = {
        "AuthConfig",
        "EventSubscriber",
        "InMemorySessionStore",
        "MCPError",
        "MCPRouter",
        "MCPRouterError",
        "OAuthConfig",
        "ServerIcon",
        "ServerInfo",
        "SessionConfig",
        "RedisClient",
        "RedisPipeline",
        "SessionStore",
        "TaskLimitError",
        "TextContent",
        "ToolError",
        "ToolFilter",
        "ToolResponse",
        "create_prm_router",
    }

    missing = expected - set(fastapi_mcp_router.__all__)
    assert not missing, f"Missing from __all__: {missing}"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("module", "name"),
    [
        (fastapi_mcp_router, "create_mcp_router"),
        (fastapi_mcp_router, "ToolRegistry"),
        (fastapi_mcp_router, "McpSessionData"),
        (fastapi_mcp_router, "PromptRegistry"),
        (fastapi_mcp_router, "ResourceRegistry"),
        (fastapi_mcp_router.router, "create_mcp_router"),
    ],
    ids=lambda value: value if isinstance(value, str) else value.__name__,
)
def test_removed_names_absent_from_module(module: ModuleType, name: str) -> None:
    """Test each removed name is in neither __all__ nor the attributes of its module."""
    assert name not in getattr(module, "__all__", ())
    assert not hasattr(module, name)


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    [
        "AudioContent",
        "Icon",
        "ImageContent",
        "ResourceLinkContent",
        "ToolAnnotations",
        "encode_cursor",
        "paginate",
    ],
)
def test_spec_compliance_export_present_in_dunder_all(name: str) -> None:
    """Test each spec-compliance symbol is present in __all__.

    Uses a containment assertion rather than an equality or length assertion
    on __all__, so adding other exports does not break it.
    """
    assert name in fastapi_mcp_router.__all__


@pytest.mark.unit
def test_all_exports_importable_from_top_level():
    """Test every name in __all__ is importable from the top-level package.

    Each symbol resolves without AttributeError, proving the export is
    backed by a real object and not a stub entry in __all__.
    """
    for name in fastapi_mcp_router.__all__:
        assert hasattr(fastapi_mcp_router, name), f"{name!r} in __all__ but not importable"


# ---------------------------------------------------------------------------
# MCPRouter end-to-end tool call
# ---------------------------------------------------------------------------


@pytest.fixture(name="echo_tool")
def echo_tool_fixture(mcp: MCPRouter) -> None:
    """Register an 'echo' tool on the conftest router."""

    @mcp.tool()
    async def echo(message: str) -> str:
        """Echo the message back."""
        return message


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_router_tool_call_succeeds(
    echo_tool: None,
    client: httpx2.AsyncClient,
) -> None:
    """Test the full path (register tool, build router, call via HTTP) returns the expected result."""
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "echo",
            "arguments": {"message": "hello world"},
        },
    }

    response = await client.post(
        "/mcp",
        json=payload,
        headers={
            "Content-Type": "application/json",
            "MCP-Protocol-Version": "2025-06-18",
            "X-API-Key": "test-key",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["jsonrpc"] == "2.0"
    assert body["id"] == 1
    result = body["result"]
    content = result["content"]
    assert len(content) == 1
    assert content[0]["type"] == "text"
    assert content[0]["text"] == "hello world"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_router_tools_list_includes_registered_tool(
    echo_tool: None,
    client: httpx2.AsyncClient,
) -> None:
    """Test tools/list returns the registered echo tool."""
    payload = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {},
    }

    response = await client.post(
        "/mcp",
        json=payload,
        headers={
            "Content-Type": "application/json",
            "MCP-Protocol-Version": "2025-06-18",
            "X-API-Key": "test-key",
        },
    )

    assert response.status_code == 200
    body = response.json()
    tools = body["result"]["tools"]
    names = [t["name"] for t in tools]
    assert "echo" in names


# ---------------------------------------------------------------------------
# Stateful app built from config objects
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(name="session_client")
async def session_client_fixture() -> AsyncGenerator[httpx2.AsyncClient]:
    """Create a stateful app using AuthConfig and SessionConfig(callbacks=...).

    Bearer auth plus SessionCallbacks exercise the
    stateful mode. Caller identity is set in FastAPI middleware, the
    secondary path described in docs/sessions.md.

    Yields:
        httpx2.AsyncClient configured with ASGITransport and base_url http://test.
    """
    session_store: dict[str, MCPSessionData] = {}

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept all Bearer token requests."""
        return bearer_token is not None

    async def getter(session_id: str) -> MCPSessionData | None:
        """Return session data or None when absent.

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

    mcp_router = MCPRouter(
        auth=AuthConfig(validator=auth_validator),
        sessions=SessionConfig(callbacks=SessionCallbacks(getter, creator)),
    )

    @mcp_router.tool()
    async def ping_tool() -> str:
        """Return pong."""
        return "pong"

    fastapi_app = FastAPI()

    @fastapi_app.middleware("http")
    async def set_bearer_state(request: Request, call_next):
        """Set oauth_client_id and connection_id on request.state for Bearer tokens."""
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            request.state.oauth_client_id, request.state.connection_id = bearer_identity(auth_header)
        response = await call_next(request)
        return response

    fastapi_app.include_router(mcp_router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=fastapi_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as async_client:
        yield async_client


@pytest.mark.integration
@pytest.mark.asyncio
async def test_session_client_fixture_pattern_tool_call_succeeds(
    session_client: httpx2.AsyncClient,
) -> None:
    """Test a stateful config-object app handles a Bearer tools/call.

    A POST of tools/call with Bearer auth through the session_client fixture
    returns a successful JSON-RPC response.
    The stateful flow requires initialize first to obtain a session ID, then
    subsequent requests include the Mcp-Session-Id header.
    """
    bearer_headers = {
        "Content-Type": "application/json",
        "MCP-Protocol-Version": "2025-06-18",
        "Authorization": "Bearer test-token",
    }

    # Step 1: initialize — creates a session and returns Mcp-Session-Id header.
    init_response = await session_client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "1.0"},
            },
        },
        headers=bearer_headers,
    )
    assert init_response.status_code == 200
    session_id = init_response.headers.get("mcp-session-id")
    assert session_id is not None, "initialize must return Mcp-Session-Id header"

    # Step 2: tools/call with the session ID from initialize.
    call_response = await session_client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "ping_tool",
                "arguments": {},
            },
        },
        headers={**bearer_headers, "Mcp-Session-Id": session_id},
    )

    assert call_response.status_code == 200
    body = call_response.json()
    assert body["jsonrpc"] == "2.0"
    assert body["id"] == 2
    result = body["result"]
    content = result["content"]
    assert len(content) == 1
    assert content[0]["type"] == "text"
    assert content[0]["text"] == "pong"


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    [
        "StatelessConfig",
        "TelemetryConfig",
        "TaskConfig",
        "SessionCallbacks",
        "AuthConfig",
        "OAuthConfig",
        "SessionConfig",
    ],
)
def test_config_export_present_and_importable(name: str) -> None:
    """Test each config class is in __all__ and importable from the top-level package."""
    assert name in fastapi_mcp_router.__all__
    assert hasattr(fastapi_mcp_router, name), f"{name!r} in __all__ but not importable"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "literal"),
    [
        ("PARSE_ERROR", -32700),
        ("INVALID_REQUEST", -32600),
        ("METHOD_NOT_FOUND", -32601),
        ("INVALID_PARAMS", -32602),
        ("INTERNAL_ERROR", -32603),
        ("SERVER_ERROR", -32000),
        ("HEADER_MISMATCH", -32020),
        ("MISSING_REQUIRED_CLIENT_CAPABILITY", -32021),
        ("UNSUPPORTED_PROTOCOL_VERSION", -32022),
    ],
)
def test_error_code_constant_exported_with_wire_value(name: str, literal: int) -> None:
    """Test each error-code constant is exported at top level with its wire value."""
    exceptions_module = importlib.import_module("fastapi_mcp_router.exceptions")

    assert getattr(fastapi_mcp_router, name) == literal
    assert name in fastapi_mcp_router.__all__
    assert getattr(exceptions_module, name) == literal
