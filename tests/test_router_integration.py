"""Integration tests for fastapi-mcp-router router module.

Tests the complete MCP router request/response cycle using FastAPI TestClient.
Covers initialize, notifications/initialized, tools/list, tools/call, ping methods,
header validation, and JSON-RPC error handling.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping, MutableMapping
from datetime import UTC, datetime
from typing import cast
from unittest.mock import AsyncMock, patch
from uuid import UUID

import httpx2
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel

from fastapi_mcp_router import (
    AuthConfig,
    AuthValidator,
    InMemorySessionStore,
    MCPError,
    MCPRouter,
    OAuthConfig,
    SessionCallbacks,
    SessionConfig,
    ToolError,
    __version__,
)
from fastapi_mcp_router.runtime_post import _PostRuntime
from fastapi_mcp_router.session import SamplingManager
from fastapi_mcp_router.stateless import _negotiate_protocol_version
from fastapi_mcp_router.types import MCPSessionData, ServerInfo
from tests.conftest import accept_test_key, api_key_router, bearer_identity

# Test fixtures


def _register_tools(mcp: MCPRouter) -> None:
    """Register the standard test tools on mcp."""

    @mcp.tool()
    async def add(a: int, b: int) -> int:
        """Add two numbers together."""
        return a + b

    @mcp.tool()
    async def echo(message: str) -> str:
        """Echo back a message."""
        return message

    @mcp.tool()
    async def get_dict(key: str, value: str) -> dict[str, str]:
        """Return a dictionary with key and value."""
        return {key: value}

    @mcp.tool()
    async def error_tool(should_error: bool = True) -> str:
        """Tool that raises ToolError when should_error is True."""
        if should_error:
            raise ToolError("This is a tool error")
        return "success"

    @mcp.tool()
    async def mcp_error_tool(should_error: bool = True) -> str:
        """Tool that raises MCPError when should_error is True."""
        if should_error:
            raise MCPError(code=-32000, message="This is an MCP error")
        return "success"


@pytest.fixture(name="mcp")
def mcp_fixture() -> MCPRouter:
    """Create a router with the standard test tools."""
    mcp = MCPRouter()
    _register_tools(mcp)
    return mcp


@pytest.fixture(name="client")
def client_fixture(app: FastAPI) -> TestClient:
    """Create test client for FastAPI app."""
    return TestClient(app)


# Helper functions


def _legacy_get_client() -> TestClient:
    """Build a client for a router that serves the legacy GET stream from an in-memory store."""
    app = FastAPI()
    app.include_router(MCPRouter(sessions=SessionConfig(store=InMemorySessionStore(), legacy_sse=True)), prefix="/mcp")
    return TestClient(app)


def make_jsonrpc_request(
    method: str,
    params: Mapping[str, object] | None = None,
    request_id: int | str | None = 1,
) -> dict[str, object]:
    """Create JSON-RPC 2.0 request body.

    Args:
        method: JSON-RPC method name
        params: Optional parameters dict
        request_id: Optional request ID (None for notifications)

    Returns:
        JSON-RPC request dict
    """
    request: dict[str, object] = {
        "jsonrpc": "2.0",
        "method": method,
    }
    if params is not None:
        request["params"] = params
    if request_id is not None:
        request["id"] = request_id
    return request


def post_mcp(
    client: TestClient,
    body: Mapping[str, object],
    protocol_version: str = "2025-06-18",
    auth_header: str | None = "test-api-key",
) -> httpx2.Response:
    """Post MCP request with protocol header and authentication.

    Args:
        client: TestClient instance
        body: JSON-RPC request body
        protocol_version: MCP protocol version header value
        auth_header: Authentication header value (X-API-Key) or None to omit

    Returns:
        Response object from client
    """
    headers = {"MCP-Protocol-Version": protocol_version}
    if auth_header is not None:
        headers["X-API-Key"] = auth_header
    return client.post("/mcp", json=body, headers=headers)


# Initialize method tests


@pytest.mark.integration
@pytest.mark.parametrize(
    ("requested", "negotiated"),
    [
        ("2025-11-25", "2025-11-25"),
        ("2025-06-18", "2025-06-18"),
        ("2025-03-26", "2025-03-26"),
        ("2026-01-01", "2025-11-25"),
        ("2025-08-01", "2025-06-18"),
    ],
    ids=["newest", "middle", "oldest", "above-max-clamps", "intermediate-clamps"],
)
def test_initialize_negotiates_protocol_version(client: TestClient, requested: str, negotiated: str):
    """Supported versions negotiate to themselves; others clamp to the highest supported at or below."""
    request = make_jsonrpc_request(method="initialize", params={"protocolVersion": requested})

    response = post_mcp(client, request, protocol_version=requested)

    assert response.status_code == 200
    data = response.json()
    assert data["jsonrpc"] == "2.0"
    assert data["id"] == 1
    assert data["result"]["protocolVersion"] == negotiated


@pytest.mark.integration
@pytest.mark.parametrize(
    ("requested", "negotiated"),
    [
        ("2025-11-25", "2025-11-25"),
        ("2025-06-18", "2025-06-18"),
        ("2025-08-01", "2025-06-18"),
        ("2026-07-28", "2025-11-25"),
        ("2024-11-05", "2025-03-26"),
        ("draft", "2025-03-26"),
    ],
    ids=["newest", "middle", "intermediate-clamps", "above-max-clamps", "below-oldest", "not-date-shaped"],
)
def test_initialize_negotiates_from_params_without_header(client: TestClient, requested: str, negotiated: str):
    """Without a version header, initialize negotiates from params.protocolVersion and never errors."""
    request = make_jsonrpc_request(method="initialize", params={"protocolVersion": requested})

    response = client.post("/mcp", json=request, headers={"X-API-Key": "test-api-key"})

    assert response.status_code == 200
    assert response.json()["result"]["protocolVersion"] == negotiated


@pytest.mark.integration
def test_initialize_params_version_overrides_header(client: TestClient):
    """params.protocolVersion wins over the MCP-Protocol-Version header."""
    request = make_jsonrpc_request(method="initialize", params={"protocolVersion": "2025-11-25"})

    response = post_mcp(client, request, protocol_version="2025-03-26")

    assert response.status_code == 200
    assert response.json()["result"]["protocolVersion"] == "2025-11-25"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("headers", "negotiated"),
    [
        ({"X-API-Key": "test-api-key", "MCP-Protocol-Version": "2025-06-18"}, "2025-06-18"),
        ({"X-API-Key": "test-api-key"}, "2025-03-26"),
    ],
    ids=["header-used", "no-header-defaults-oldest"],
)
def test_initialize_without_params_version_uses_header(client: TestClient, headers: dict[str, str], negotiated: str):
    """Without params.protocolVersion, initialize falls back to the header, then to 2025-03-26."""
    request = make_jsonrpc_request(method="initialize", params={})

    response = client.post("/mcp", json=request, headers=headers)

    assert response.status_code == 200
    assert response.json()["result"]["protocolVersion"] == negotiated


@pytest.mark.integration
def test_initialize_with_2024_11_05_header_and_no_body_version_is_rejected(client: TestClient):
    """initialize without a body version falls back to the header, and 2024-11-05 gets HTTP 400."""
    request = make_jsonrpc_request(method="initialize", params={})

    response = post_mcp(client, request, protocol_version="2024-11-05")

    assert response.status_code == 400
    data = response.json()
    assert data["error"]["code"] == -32602
    assert "Unsupported protocol version" in data["error"]["message"]


@pytest.mark.integration
def test_initialize_non_string_params_version_returns_invalid_params(client: TestClient):
    """A non-string params.protocolVersion is rejected with -32602 at HTTP 200."""
    request = make_jsonrpc_request(method="initialize", params={"protocolVersion": 123})

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    assert data["id"] == 1
    assert data["error"]["code"] == -32602


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_params_version_is_stored_on_session():
    """The version negotiated from params without a header is the one stored on the session."""
    store = InMemorySessionStore()
    stateful_client = _make_stateful_client(store)
    request = make_jsonrpc_request(method="initialize", params={"protocolVersion": "2025-11-25"})

    response = stateful_client.post("/mcp", json=request, headers={"X-API-Key": "test-api-key"})

    assert response.status_code == 200
    session = await store.get(response.headers["Mcp-Session-Id"])
    assert session is not None
    assert session.protocol_version == "2025-11-25"


class _Score(BaseModel):
    score: float


@pytest.mark.integration
def test_tools_list_after_params_version_initialize_keeps_output_schema():
    """A header-less tools/list on a session negotiated from params keeps 2025-11-25 output, such as outputSchema."""
    mcp = MCPRouter(sessions=SessionConfig(store=InMemorySessionStore()))

    @mcp.tool(output_schema=_Score)
    async def score() -> dict:
        """Return a score."""
        return {"score": 1.0}

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    stateful_client = TestClient(app)
    init = make_jsonrpc_request(method="initialize", params={"protocolVersion": "2025-11-25"})
    init_response = stateful_client.post("/mcp", json=init, headers={"X-API-Key": "test-api-key"})
    session_id = init_response.headers["Mcp-Session-Id"]

    response = stateful_client.post(
        "/mcp",
        json=make_jsonrpc_request(method="tools/list", params={}, request_id=2),
        headers={"X-API-Key": "test-api-key", "Mcp-Session-Id": session_id},
    )

    assert response.status_code == 200
    tools = response.json()["result"]["tools"]
    assert tools[0]["outputSchema"] == _Score.model_json_schema(mode="serialization")


@pytest.mark.integration
def test_initialize_server_info(client: TestClient):
    """Test response contains serverInfo with name and version."""
    request = make_jsonrpc_request(method="initialize", params={})

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    result = data["result"]
    assert "serverInfo" in result
    assert "name" in result["serverInfo"]
    assert "version" in result["serverInfo"]
    assert result["serverInfo"]["name"] == "fastapi-mcp-router"
    assert result["serverInfo"]["version"] == __version__


@pytest.mark.integration
def test_initialize_custom_server_info():
    """Test custom server_info merges with defaults and returns icons."""
    app = FastAPI()
    custom_info: ServerInfo = {
        "name": "my-server",
        "version": "2.0.0",
        "title": "My Custom Server",
        "description": "A test server",
        "websiteUrl": "https://example.com",
        "icons": [{"src": "https://example.com/icon.svg", "mimeType": "image/svg+xml"}],
    }
    app.include_router(MCPRouter(server_info=custom_info), prefix="/mcp")
    client = TestClient(app)

    request = make_jsonrpc_request(method="initialize", params={})
    response = post_mcp(client, request)

    assert response.status_code == 200
    result = response.json()["result"]
    assert result["serverInfo"]["name"] == "my-server"
    assert result["serverInfo"]["version"] == "2.0.0"
    assert result["serverInfo"]["title"] == "My Custom Server"
    assert result["serverInfo"]["icons"][0]["src"] == "https://example.com/icon.svg"


@pytest.mark.integration
def test_initialize_partial_server_info_merges_defaults():
    """Test partial server_info preserves default name/version when not overridden."""
    app = FastAPI()
    partial_info: ServerInfo = {"title": "Just a Title"}  # Only override title
    app.include_router(MCPRouter(server_info=partial_info), prefix="/mcp")
    client = TestClient(app)

    request = make_jsonrpc_request(method="initialize", params={})
    response = post_mcp(client, request)

    result = response.json()["result"]
    # Defaults preserved
    assert result["serverInfo"]["name"] == "fastapi-mcp-router"
    assert result["serverInfo"]["version"] == __version__
    # Custom field added
    assert result["serverInfo"]["title"] == "Just a Title"


@pytest.mark.integration
def test_initialize_no_session_id_stateless(client: TestClient):
    """Test initialize returns no Mcp-Session-Id header and no sessionId in stateless mode."""
    request = make_jsonrpc_request(method="initialize", params={})

    response = post_mcp(client, request)

    assert response.status_code == 200
    assert "mcp-session-id" not in response.headers
    assert "sessionId" not in response.json()["result"]


# Notifications/initialized tests


@pytest.mark.integration
def test_initialized_notification_no_response_body(client: TestClient):
    """Test initialized notification has empty response body."""
    request = make_jsonrpc_request(
        method="notifications/initialized",
        request_id=None,
    )

    response = post_mcp(client, request)

    assert response.status_code == 202
    assert response.content == b""


# Tools/list method tests


@pytest.mark.integration
def test_tools_list_correct_format(client: TestClient):
    """Test tools have correct format with name, description, inputSchema."""
    request = make_jsonrpc_request(method="tools/list")

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    tools = data["result"]["tools"]

    # Check we have at least one tool
    assert len(tools) > 0

    # Check each tool has required fields
    for tool in tools:
        assert "name" in tool
        assert "description" in tool
        assert "inputSchema" in tool
        assert isinstance(tool["name"], str)
        assert isinstance(tool["description"], str)
        assert isinstance(tool["inputSchema"], dict)


@pytest.mark.integration
def test_tools_list_multiple_registered_tools(client: TestClient):
    """Test multiple registered tools are all listed."""
    request = make_jsonrpc_request(method="tools/list")

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    tools = data["result"]["tools"]

    # We registered add, echo, get_dict, error_tool, mcp_error_tool
    assert len(tools) == 5

    tool_names = [tool["name"] for tool in tools]
    assert "add" in tool_names
    assert "echo" in tool_names
    assert "get_dict" in tool_names
    assert "error_tool" in tool_names
    assert "mcp_error_tool" in tool_names


# Tools/call method tests


@pytest.mark.integration
def test_tools_call_response_contains_content_array(client: TestClient):
    """Test response contains content array with text type."""
    request = make_jsonrpc_request(
        method="tools/call",
        params={"name": "add", "arguments": {"a": 2, "b": 3}},
    )

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    result = data["result"]
    assert "content" in result
    assert isinstance(result["content"], list)
    assert result["content"] == [{"type": "text", "text": "5"}]


@pytest.mark.integration
def test_tools_call_dict_result_as_json_string(client: TestClient):
    """Test tool returns dict result as JSON string."""
    request = make_jsonrpc_request(
        method="tools/call",
        params={"name": "get_dict", "arguments": {"key": "foo", "value": "bar"}},
    )

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    result = data["result"]
    text = result["content"][0]["text"]

    # Dict should be serialized to JSON
    import json

    parsed = json.loads(text)
    assert parsed == {"foo": "bar"}


@pytest.mark.integration
def test_tools_call_str_result_as_is(client: TestClient):
    """Test tool returns str result as-is."""
    request = make_jsonrpc_request(
        method="tools/call",
        params={"name": "echo", "arguments": {"message": "Hello World"}},
    )

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    result = data["result"]
    text = result["content"][0]["text"]

    # String should be returned as-is
    assert text == "Hello World"


@pytest.mark.integration
def test_tools_call_nonexistent_tool_returns_error(client: TestClient):
    """Test calling non-existent tool returns error -32602."""
    request = make_jsonrpc_request(
        method="tools/call",
        params={"name": "nonexistent_tool", "arguments": {}},
    )

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    assert "error" in data
    assert "result" not in data
    assert data["error"]["code"] == -32602
    assert "not found" in data["error"]["message"].lower()


@pytest.mark.integration
def test_tools_call_missing_arguments_returns_error(client: TestClient):
    """Test calling tool with missing arguments returns error -32602."""
    request = make_jsonrpc_request(
        method="tools/call",
        params={"name": "add", "arguments": {"a": 5}},  # Missing 'b'
    )

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == -32602


@pytest.mark.integration
def test_tools_call_tool_error_returns_is_error_true(client: TestClient):
    """Test tool that raises ToolError returns isError: true response."""
    request = make_jsonrpc_request(
        method="tools/call",
        params={"name": "error_tool", "arguments": {"should_error": True}},
    )

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    # ToolError is converted to isError: true response by router
    assert "result" in data
    assert "error" not in data
    assert data["result"]["isError"] is True
    assert len(data["result"]["content"]) == 1
    assert data["result"]["content"][0]["type"] == "text"
    assert "This is a tool error" in data["result"]["content"][0]["text"]


def _register_denied_tool(mcp: MCPRouter, details: dict[str, object] | None) -> None:
    """Register a tool named denied that raises a ToolError carrying details."""

    @mcp.tool()
    async def denied() -> str:
        """Raise a ToolError with the given details."""
        raise ToolError("tenant disabled", details=details)


@pytest.mark.integration
@pytest.mark.parametrize("protocol_version", ["2025-06-18", "2025-11-25"])
def test_tools_call_tool_error_details_returns_json_text_block(
    mcp: MCPRouter, client: TestClient, protocol_version: str
) -> None:
    """A ToolError's details follow its message as a second text block holding JSON."""
    _register_denied_tool(mcp, {"tenant": "acme", "since": datetime(2026, 1, 2, tzinfo=UTC)})
    request = make_jsonrpc_request(method="tools/call", params={"name": "denied", "arguments": {}})

    response = post_mcp(client, request, protocol_version=protocol_version)

    result = response.json()["result"]
    assert result["isError"] is True
    assert result["content"] == [
        {"type": "text", "text": "tenant disabled"},
        {"type": "text", "text": '{"tenant": "acme", "since": "2026-01-02T00:00:00Z"}'},
    ]


@pytest.mark.integration
def test_tools_call_tool_error_without_details_returns_one_text_block(mcp: MCPRouter, client: TestClient) -> None:
    """A ToolError without details keeps the single message block."""
    _register_denied_tool(mcp, None)
    request = make_jsonrpc_request(method="tools/call", params={"name": "denied", "arguments": {}})

    result = post_mcp(client, request).json()["result"]

    assert result["content"] == [{"type": "text", "text": "tenant disabled"}]


@pytest.mark.integration
def test_tools_call_tool_error_unconvertible_details_drops_block_and_logs(
    mcp: MCPRouter, client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    """Details that cannot become JSON are dropped with one ERROR log; the message block stays."""
    _register_denied_tool(mcp, {"handle": object()})
    request = make_jsonrpc_request(method="tools/call", params={"name": "denied", "arguments": {}})

    with caplog.at_level("ERROR"):
        result = post_mcp(client, request).json()["result"]

    assert result["isError"] is True
    assert result["content"] == [{"type": "text", "text": "tenant disabled"}]
    errors = [
        r for r in caplog.records if r.levelname == "ERROR" and "details could not be converted" in r.getMessage()
    ]
    assert len(errors) == 1


@pytest.mark.integration
def test_tools_call_mcp_error_returns_json_rpc_error(client: TestClient):
    """Test tool that raises MCPError returns JSON-RPC error."""
    request = make_jsonrpc_request(
        method="tools/call",
        params={"name": "mcp_error_tool", "arguments": {"should_error": True}},
    )

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    # MCPError returns error (not result)
    assert "error" in data
    assert "result" not in data
    assert data["error"]["code"] == -32000
    assert "This is an MCP error" in data["error"]["message"]


@pytest.mark.integration
def test_tools_call_missing_name_parameter(client: TestClient):
    """Test calling tools/call without name parameter returns error -32602."""
    request = make_jsonrpc_request(
        method="tools/call",
        params={"arguments": {"a": 1, "b": 2}},  # Missing 'name'
    )

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == -32602
    assert "name" in data["error"]["message"].lower()


# Version negotiation unit tests


@pytest.mark.unit
def test_negotiate_protocol_version_below_all_supported_raises_mcp_error():
    """Test negotiating a version below all supported versions raises MCPError."""
    with pytest.raises(MCPError) as exc_info:
        _negotiate_protocol_version("2024-01-01")

    assert exc_info.value.code == -32602
    assert "2024-01-01" in exc_info.value.message
    assert exc_info.value.data == {
        "supported": ["2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26"],
        "requested": "2024-01-01",
    }


@pytest.mark.unit
@pytest.mark.parametrize("requested", ["abc", "zzzz", "v1", "", "2025-11"])
def test_negotiate_protocol_version_malformed_shape_raises_mcp_error(requested: str):
    """Test malformed non-date-shaped version strings raise MCPError instead of clamping."""
    with pytest.raises(MCPError) as exc_info:
        _negotiate_protocol_version(requested)

    assert exc_info.value.code == -32602
    assert exc_info.value.data == {
        "supported": ["2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26"],
        "requested": requested,
    }


@pytest.mark.unit
@pytest.mark.parametrize("version", ["2025-11-25", "2025-06-18", "2025-03-26"])
def test_negotiate_protocol_version_supported_versions_negotiate_to_self(version: str):
    """Test each whitelisted version negotiates to itself."""
    assert _negotiate_protocol_version(version) == version


@pytest.mark.unit
def test_negotiate_protocol_version_above_max_clamps_down():
    """Test a well-formed version above the max supported clamps to the newest."""
    assert _negotiate_protocol_version("2026-07-28") == "2025-11-25"


@pytest.mark.unit
def test_negotiate_protocol_version_between_supported_clamps_to_highest_at_or_below():
    """Test a well-formed intermediate version clamps to the highest supported at or below it."""
    assert _negotiate_protocol_version("2025-08-01") == "2025-06-18"


# Header validation tests


@pytest.mark.integration
def test_missing_protocol_version_header_defaults_to_2025_03_26(client: TestClient):
    """Test missing MCP-Protocol-Version header defaults to 2025-03-26 for backwards compatibility."""
    request = make_jsonrpc_request(method="ping")

    # Post without MCP-Protocol-Version header (but with auth)
    response = client.post("/mcp", json=request, headers={"X-API-Key": "test-key"})

    # Should succeed with default version 2025-03-26
    assert response.status_code == 200
    data = response.json()
    assert "result" in data
    assert data["result"] == {}


@pytest.mark.integration
def test_protocol_version_below_all_supported_returns_400(client: TestClient):
    """A header version below all supported versions gets HTTP 400 with the JSON-RPC error."""
    request = make_jsonrpc_request(method="ping", request_id=1)

    response = post_mcp(client, request, protocol_version="1.0.0")

    assert response.status_code == 400
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == -32602
    assert "1.0.0" in data["error"]["message"]
    assert data["error"]["data"]["requested"] == "1.0.0"
    assert data["error"]["data"]["supported"] == [
        "2026-07-28",
        "2025-11-25",
        "2025-06-18",
        "2025-03-26",
    ]


@pytest.mark.integration
@pytest.mark.parametrize(
    "header_version",
    ["2025-08-01", "2026-01-01", "2024-11-05", "1.0.0", "draft"],
    ids=["between-supported", "above-max-legacy", "below-min", "semver", "not-date-shaped"],
)
def test_unsupported_protocol_version_header_returns_400(client: TestClient, header_version: str):
    """A legacy request whose header names no supported version gets HTTP 400, not a clamp or HTTP 200."""
    request = make_jsonrpc_request(method="tools/list", request_id=7)

    response = post_mcp(client, request, protocol_version=header_version)

    assert response.status_code == 400
    data = response.json()
    assert data["id"] == 7
    assert data["error"]["code"] == -32602
    assert data["error"]["message"] == f"Unsupported protocol version: {header_version}"
    assert data["error"]["data"] == {
        "supported": ["2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26"],
        "requested": header_version,
    }


@pytest.mark.integration
def test_tools_call_with_2024_11_05_header_returns_unsupported_version(client: TestClient):
    """Test tools/call naming the unserved 2024-11-05 version is rejected with HTTP 400 and -32602."""
    request = make_jsonrpc_request(method="tools/call", params={"name": "anything", "arguments": {}})

    response = post_mcp(client, request, protocol_version="2024-11-05")

    assert response.status_code == 400
    data = response.json()
    assert data["error"]["code"] == -32602
    assert "Unsupported protocol version" in data["error"]["message"]


@pytest.mark.integration
def test_stateless_protocol_version_without_meta_is_rejected(client: TestClient):
    """Test a 2026-07-28 header with no _meta is a 400 invalid-params error."""
    request = make_jsonrpc_request(
        method="initialize",
        params={"protocolVersion": "2026-07-28"},
        request_id=1,
    )

    response = post_mcp(client, request, protocol_version="2026-07-28")

    assert response.status_code == 400
    data = response.json()
    assert data["error"]["code"] == -32602
    assert data["id"] == 1


# JSON-RPC validation tests


@pytest.mark.integration
def test_invalid_jsonrpc_version_returns_error(client: TestClient):
    """Test invalid jsonrpc version returns error -32600."""
    request = {
        "jsonrpc": "1.0",  # Invalid version
        "id": 1,
        "method": "ping",
    }

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == -32600


@pytest.mark.integration
@pytest.mark.parametrize(
    "method", ["notifications/roots/list_changed", "notifications/initialized", "notifications/cancelled"]
)
def test_notification_with_unnegotiable_version_header_returns_202_empty(client: TestClient, method: str) -> None:
    request = {"jsonrpc": "2.0", "method": method, "params": {}}

    with patch.object(_PostRuntime, "_handle_session_call", new_callable=AsyncMock) as dispatch:
        response = client.post(
            "/mcp", json=request, headers={"MCP-Protocol-Version": "1.0.0", "X-API-Key": "test-api-key"}
        )

    assert response.status_code == 202
    assert response.content == b""
    dispatch.assert_not_awaited()


@pytest.mark.integration
def test_notification_shaped_initialize_with_numeric_protocol_version_returns_202_empty(client: TestClient) -> None:
    request = {"jsonrpc": "2.0", "method": "initialize", "params": {"protocolVersion": 20250618}}

    response = client.post("/mcp", json=request, headers={"X-API-Key": "test-api-key"})

    assert response.status_code == 202
    assert response.content == b""


@pytest.mark.integration
@pytest.mark.parametrize(
    ("protocol_version", "accept"),
    [
        ("2025-06-18", None),
        ("2025-06-18", "text/event-stream"),
        ("2026-07-28", None),
        ("2026-07-28", "text/event-stream"),
    ],
)
@pytest.mark.parametrize("body", [b'"ping"', b"42", b'[{"jsonrpc": "2.0", "id": 1, "method": "ping"}]', b"null"])
def test_non_object_body_returns_invalid_request(
    client: TestClient, body: bytes, protocol_version: str, accept: str | None
):
    """A JSON body that is not an object gets -32600 Invalid Request with a null id, not -32603."""
    headers = {
        "Content-Type": "application/json",
        "MCP-Protocol-Version": protocol_version,
        "X-API-Key": "test-api-key",
    }
    if accept is not None:
        headers["Accept"] = accept

    response = client.post("/mcp", content=body, headers=headers)

    assert response.status_code == 200
    data = response.json()
    assert data["id"] is None
    assert data["error"]["code"] == -32600
    assert data["error"]["message"] == "Invalid Request: body must be a JSON object"


@pytest.mark.integration
@pytest.mark.parametrize("protocol_version", ["2025-06-18", "2025-11-25"])
@pytest.mark.parametrize("params", [[], [1], "", "x", 0, 1, True, False, None])
def test_non_object_params_returns_invalid_params(
    client: TestClient, caplog: pytest.LogCaptureFixture, params: object, protocol_version: str
):
    """A legacy request whose params is present but not an object gets -32602 with the id echoed."""
    request = {"jsonrpc": "2.0", "id": 7, "method": "tools/list", "params": params}

    with caplog.at_level("DEBUG"):
        response = post_mcp(client, request, protocol_version=protocol_version)

    assert response.status_code == 200
    data = response.json()
    assert data["id"] == 7
    assert data["error"]["code"] == -32602
    assert data["error"]["message"] == "Invalid params: params must be an object"
    assert not [record for record in caplog.records if record.levelname == "ERROR"]


@pytest.mark.integration
@pytest.mark.parametrize("protocol_version", ["2025-06-18", "2025-11-25"])
def test_omitted_params_still_succeeds_on_legacy(client: TestClient, protocol_version: str):
    """A legacy request with no params key is treated as empty params."""
    response = post_mcp(client, make_jsonrpc_request("tools/list"), protocol_version=protocol_version)

    assert response.status_code == 200
    assert "tools" in response.json()["result"]


@pytest.mark.integration
@pytest.mark.parametrize("params", [[], [1]])
def test_non_object_params_stateless_returns_meta_required(client: TestClient, params: object):
    """A 2026-07-28 request with non-object params keeps the stateless _meta error."""
    request = {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": params}

    response = post_mcp(client, request, protocol_version="2026-07-28")

    assert response.status_code == 400
    data = response.json()
    assert data["error"]["code"] == -32602
    assert data["error"]["message"] == (
        "Invalid params: _meta is required on protocol version 2026-07-28 and must carry "
        "io.modelcontextprotocol/protocolVersion and io.modelcontextprotocol/clientCapabilities"
    )


@pytest.mark.integration
def test_notification_with_non_object_params_returns_202(client: TestClient):
    """A legacy notification with non-object params is accepted with 202 and no body."""
    request = {"jsonrpc": "2.0", "method": "notifications/initialized", "params": [1]}

    response = post_mcp(client, request)

    assert response.status_code == 202
    assert response.content == b""


@pytest.mark.integration
@pytest.mark.parametrize("protocol_version", ["2025-06-18", "2025-11-25"])
def test_null_id_with_non_object_params_returns_invalid_params(client: TestClient, protocol_version: str):
    """A request with "id": null is not a notification, so non-object params get a JSON-RPC error."""
    request = {"jsonrpc": "2.0", "id": None, "method": "tools/list", "params": 5}

    response = post_mcp(client, request, protocol_version=protocol_version)

    assert response.status_code == 200
    data = response.json()
    assert "id" in data
    assert data["id"] is None
    assert data["error"]["code"] == -32602
    assert data["error"]["message"] == "Invalid params: params must be an object"


@pytest.mark.integration
def test_method_not_found_returns_error_32601(client: TestClient):
    """Test unknown method returns a JSON-RPC 2.0 error -32601 echoing the request id."""
    request = make_jsonrpc_request(method="unknown/method", request_id=456)

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    assert data["jsonrpc"] == "2.0"
    assert data["id"] == 456
    assert "result" not in data
    assert data["error"]["code"] == -32601
    assert "not found" in data["error"]["message"].lower()


@pytest.mark.integration
def test_roots_list_returns_method_not_found(client: TestClient):
    """Test roots/list is not served by the router and returns -32601."""
    request = make_jsonrpc_request(method="roots/list")

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == -32601
    assert "roots/list" in data["error"]["message"]


# Response format validation tests


@pytest.mark.integration
def test_successful_response_has_correct_jsonrpc_format(client: TestClient):
    """Test successful responses have correct JSON-RPC 2.0 format."""
    request = make_jsonrpc_request(method="ping", request_id=123)

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    assert "jsonrpc" in data
    assert data["jsonrpc"] == "2.0"
    assert "id" in data
    assert data["id"] == 123
    assert "result" in data
    assert "error" not in data


# Edge cases and integration scenarios


@pytest.mark.integration
def test_tool_with_no_parameters(client: TestClient, mcp: MCPRouter):
    """Test calling tool with no parameters."""

    @mcp.tool()
    async def no_params() -> str:
        """Tool with no parameters."""
        return "success"

    request = make_jsonrpc_request(
        method="tools/call",
        params={"name": "no_params", "arguments": {}},
    )

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    assert "result" in data
    assert data["result"]["content"][0]["text"] == "success"


@pytest.mark.integration
def test_request_id_preserved_in_response(client: TestClient):
    """Test request ID is preserved in response."""
    request = make_jsonrpc_request(method="ping", request_id="custom-id-123")

    response = post_mcp(client, request)

    assert response.status_code == 200
    data = response.json()
    assert data["id"] == "custom-id-123"


@pytest.mark.integration
@pytest.mark.parametrize("raw_body", [b"{invalid json}", b""], ids=["malformed", "empty"])
def test_invalid_json_returns_parse_error(client: TestClient, raw_body: bytes):
    """Test a malformed or empty body returns parse error -32700 with a null id."""
    response = client.post(
        "/mcp",
        content=raw_body,
        headers={
            "Content-Type": "application/json",
            "MCP-Protocol-Version": "2025-06-18",
            "X-API-Key": "test-key",
        },
    )

    assert response.status_code == 200  # JSON-RPC errors return 200
    data = response.json()
    assert data["error"]["code"] == -32700  # Parse error
    assert "parse" in data["error"]["message"].lower()
    assert data.get("id") is None  # No request_id available


@pytest.mark.integration
def test_empty_body_parse_error_response_bytes(client: TestClient):
    """Test an empty body returns the parse error with the envelope key order jsonrpc, id, error."""
    response = client.post(
        "/mcp",
        content=b"",
        headers={
            "Content-Type": "application/json",
            "MCP-Protocol-Version": "2025-06-18",
            "X-API-Key": "test-key",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "jsonrpc": "2.0",
        "error": {
            "code": -32700,
            "message": "Parse error: Empty request body. Send JSON-RPC 2.0 formatted requests.",
        },
        "id": None,
    }
    assert response.content == (
        b'{"jsonrpc":"2.0","id":null,"error":{"code":-32700,'
        b'"message":"Parse error: Empty request body. Send JSON-RPC 2.0 formatted requests."}}'
    )


# POST endpoint authentication tests


@pytest.mark.integration
@pytest.mark.parametrize(
    ("method", "params"),
    [
        ("ping", None),
        ("initialize", {"protocolVersion": "2025-06-18"}),
        ("tools/call", {"name": "add", "arguments": {"a": 1, "b": 2}}),
    ],
)
def test_post_endpoint_requires_authentication(client: TestClient, method: str, params: dict[str, object] | None):
    """Test POST /mcp returns 401 for any method when no authentication headers provided."""
    request = make_jsonrpc_request(method=method, params=params)

    # Post without any authentication headers
    response = client.post(
        "/mcp",
        json=request,
        headers={"MCP-Protocol-Version": "2025-06-18"},
    )

    assert response.status_code == 401
    data = response.json()
    assert "error" in data
    assert "Authentication required" in data["error"]
    # WWW-Authenticate: Bearer realm="mcp" is always present on 401
    assert response.headers["WWW-Authenticate"] == 'Bearer realm="mcp"'


@pytest.mark.integration
def test_post_endpoint_with_api_key_succeeds(client: TestClient):
    """Test POST /mcp returns 200 when X-API-Key header provided."""
    request = make_jsonrpc_request(method="ping")

    response = post_mcp(client, request, auth_header="test-api-key")

    assert response.status_code == 200
    data = response.json()
    assert "result" in data
    assert data["result"] == {}


@pytest.mark.integration
def test_post_endpoint_with_bearer_token_succeeds(client: TestClient):
    """Test POST /mcp returns 200 when Authorization Bearer header provided."""
    request = make_jsonrpc_request(method="ping")

    response = client.post(
        "/mcp",
        json=request,
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "Authorization": "Bearer test-token",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "result" in data
    assert data["result"] == {}


@pytest.mark.integration
def test_post_endpoint_with_invalid_auth_header_returns_401(client: TestClient):
    """Test POST /mcp returns 401 when Authorization header lacks Bearer prefix."""
    request = make_jsonrpc_request(method="ping")

    response = client.post(
        "/mcp",
        json=request,
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "Authorization": "Basic credentials",
        },
    )

    assert response.status_code == 401
    data = response.json()
    assert "error" in data
    assert "Authentication required" in data["error"]


# GET endpoint authentication tests


@pytest.mark.integration
def test_get_endpoint_requires_authentication():
    """Test GET /mcp returns 401 when no authentication headers provided."""
    client = _legacy_get_client()
    response = client.get("/mcp")

    assert response.status_code == 401
    data = response.json()
    assert "error" in data
    assert "Authentication required" in data["error"]
    # WWW-Authenticate: Bearer realm="mcp" is always present on 401
    assert response.headers["WWW-Authenticate"] == 'Bearer realm="mcp"'


@pytest.mark.integration
def test_get_endpoint_with_bearer_token_without_session_id_returns_400():
    """Test an authenticated GET /mcp without Mcp-Session-Id is told to initialize first."""
    client = _legacy_get_client()

    response = client.get("/mcp", headers={"Authorization": "Bearer test-token"})

    assert response.status_code == 400
    assert response.json()["error"] == "missing_session_id"


@pytest.mark.integration
def test_get_endpoint_with_invalid_auth_header_returns_401():
    """Test GET /mcp returns 401 when Authorization header lacks Bearer prefix."""
    client = _legacy_get_client()
    response = client.get("/mcp", headers={"Authorization": "Basic credentials"})

    assert response.status_code == 401
    data = response.json()
    assert "error" in data
    assert "Authentication required" in data["error"]


# Error handler tests


@pytest.mark.asyncio
@pytest.mark.integration
async def test_client_disconnect_during_body_read_returns_gracefully(
    auth_client: httpx2.AsyncClient,
) -> None:
    """Test ClientDisconnect during the request body read returns HTTP 499 with empty body."""
    from collections.abc import AsyncIterator

    from starlette.requests import ClientDisconnect

    async def disconnecting_stream(self: object) -> AsyncIterator[bytes]:
        raise ClientDisconnect()
        yield b""

    with patch("starlette.requests.Request.stream", disconnecting_stream):
        response = await auth_client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "ping"},
            headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
        )

    assert response.status_code == 499
    assert response.json() == {}


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tool_raises_unexpected_exception_returns_32603() -> None:
    """Test tool raising RuntimeError returns JSON-RPC error code -32603."""
    fastapi_app = FastAPI()

    mcp = api_key_router()

    @mcp.tool()
    async def boom() -> str:
        """Tool that always raises RuntimeError."""
        raise RuntimeError("unexpected failure")

    fastapi_app.include_router(mcp, prefix="/mcp")

    transport = httpx2.ASGITransport(app=fastapi_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as local_client:
        response = await local_client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "boom", "arguments": {}}},
            headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
        )

    assert response.status_code == 200
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == -32603


@pytest.mark.asyncio
@pytest.mark.integration
async def test_session_creation_failure_returns_500() -> None:
    """A creator returning None causes HTTP 500 with internal_error JSON."""

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return bearer_token is not None

    async def getter(session_id: str | None) -> MCPSessionData | None:
        return None

    async def broken_creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str | None:
        return None

    fastapi_app = FastAPI()

    @fastapi_app.middleware("http")
    async def set_bearer_state(request: Request, call_next):
        auth_header = request.headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            request.state.oauth_client_id, request.state.connection_id = bearer_identity(auth_header)
        response = await call_next(request)
        return response

    mcp = MCPRouter(
        auth=AuthConfig(validator=auth_validator),
        sessions=SessionConfig(
            callbacks=SessionCallbacks(
                getter,
                cast("Callable[[UUID | None, UUID | None], Awaitable[str]]", broken_creator),
            )
        ),
    )
    fastapi_app.include_router(mcp, prefix="/mcp")

    transport = httpx2.ASGITransport(app=fastapi_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as local_client:
        response = await local_client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18"},
            },
            headers={
                "MCP-Protocol-Version": "2025-06-18",
                "Authorization": "Bearer test-token",
            },
        )

    assert response.status_code == 500
    data = response.json()
    assert data["error"] == "internal_error"


@pytest.mark.asyncio
@pytest.mark.integration
async def test_notifications_cancelled_returns_202(
    auth_client: httpx2.AsyncClient,
) -> None:
    """Test notifications/cancelled returns HTTP 202 with empty body."""
    response = await auth_client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "method": "notifications/cancelled",
            "params": {"requestId": 42},
        },
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
    )

    assert response.status_code == 202
    assert response.content == b""


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("arguments", [[1, 2], "invalid"], ids=["array", "string"])
async def test_tools_call_with_non_object_arguments_returns_32602(arguments: object) -> None:
    """Test tools/call with non-object arguments returns JSON-RPC error -32602."""
    fastapi_app = FastAPI()

    mcp = api_key_router()

    @mcp.tool()
    async def noop(x: int) -> int:
        """No-op tool."""
        return x

    fastapi_app.include_router(mcp, prefix="/mcp")

    transport = httpx2.ASGITransport(app=fastapi_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as local_client:
        response = await local_client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "noop", "arguments": arguments},
            },
            headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
        )

    assert response.status_code == 200
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == -32602


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("error", [ValueError("unexpected value error"), RuntimeError("unexpected router error")])
async def test_unexpected_error_in_handler_returns_32603(error: Exception) -> None:
    """An unexpected ValueError or other exception inside the POST handler returns JSON-RPC -32603.

    The POST handler catches ValueError and generic Exception in separate blocks.
    Patches handle_tools_list to raise the error, simulating one that escapes
    the normal MCPError wrapping.
    """
    app = FastAPI()

    app.include_router(api_key_router(), prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        with patch("fastapi_mcp_router.runtime_methods.handle_tools_list", side_effect=error):
            response = await client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )

    assert response.status_code == 200
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == -32603


@pytest.mark.asyncio
@pytest.mark.integration
async def test_value_error_escaping_process_post_step_returns_internal_error() -> None:
    """A ValueError escaping an inner step of _process_post still returns -32603 "Internal error"."""
    app = FastAPI()
    app.include_router(api_key_router(), prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        with patch.object(_PostRuntime, "_read_and_parse", side_effect=ValueError("boom")):
            response = await client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )

    assert response.status_code == 200
    data = response.json()
    assert data["error"]["code"] == -32603
    assert data["error"]["message"] == "Internal error"


# Response and notification POSTs get 202 with no body


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("reply_version", ["2025-06-18", "1.0.0"])
async def test_sampling_reply_post_returns_202_empty_and_resolves_waiting_call(reply_version: str) -> None:
    store = InMemorySessionStore()
    final_response = {"model": "m", "role": "assistant", "content": {"type": "text", "text": "pong"}}
    session_ids: list[str] = []
    sampled: list[dict] = []
    replies: list[httpx2.Response] = []
    headers = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}

    mcp = MCPRouter(
        auth=AuthConfig(validator=accept_test_key),
        sessions=SessionConfig(store=store, sampling_enabled=True),
    )

    @mcp.tool()
    async def ask(sampling_manager: SamplingManager) -> dict:
        """Issue a sampling request and wait for the client's reply."""
        sampled.append(
            await sampling_manager.create_message(
                session_ids[0], messages=[{"role": "user", "content": {"type": "text", "text": "ping"}}]
            )
        )
        return {"sampled": True}

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        init = await client.post(
            "/mcp", json={"jsonrpc": "2.0", "method": "initialize", "id": 1, "params": {}}, headers=headers
        )
        session_id = init.headers["mcp-session-id"]
        session_ids.append(session_id)
        headers = {**headers, "Mcp-Session-Id": session_id}

        async def reply_to_sampling() -> None:
            await asyncio.sleep(0.02)
            msgs = await store.dequeue_messages(session_id)
            request = next(m for m in msgs if m.get("method") == "sampling/createMessage")
            replies.append(
                await client.post(
                    "/mcp",
                    json={"jsonrpc": "2.0", "result": final_response, "id": request["id"]},
                    headers={**headers, "MCP-Protocol-Version": reply_version},
                )
            )

        reply_task = asyncio.create_task(reply_to_sampling())
        call = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "ask", "arguments": {}}},
            headers=headers,
        )
        await reply_task

    assert replies[0].status_code == 202
    assert replies[0].content == b""
    assert "content-type" not in replies[0].headers
    assert call.status_code == 200
    assert sampled == [final_response]


@pytest.mark.integration
def test_unhandled_notification_returns_202_empty_not_method_not_found(client: TestClient) -> None:
    request = make_jsonrpc_request("notifications/roots/list_changed", request_id=None)

    response = post_mcp(client, request)

    assert response.status_code == 202
    assert response.content == b""


@pytest.mark.integration
def test_tools_call_without_id_is_accepted_and_tool_not_executed() -> None:
    calls: list[str] = []
    mcp = MCPRouter()

    @mcp.tool()
    async def side_effect() -> str:
        """Record that it ran."""
        calls.append("ran")
        return "ran"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    test_client = TestClient(app)
    request = make_jsonrpc_request("tools/call", {"name": "side_effect", "arguments": {}}, request_id=None)

    response = post_mcp(test_client, request)

    assert response.status_code == 202
    assert response.content == b""
    assert calls == []


def _make_stateful_client(store: InMemorySessionStore) -> TestClient:
    """Create a stateful test client backed by the given session store."""
    app = FastAPI()
    app.include_router(MCPRouter(sessions=SessionConfig(store=store)), prefix="/mcp")
    return TestClient(app)


@pytest.mark.integration
@pytest.mark.parametrize(
    "body",
    [{"jsonrpc": "2.0"}, {"jsonrpc": "2.0", "id": 1}, {"jsonrpc": "2.0", "method": ["tools/list"], "id": 1}],
    ids=["missing-method-notification", "missing-method", "non-string-method"],
)
def test_non_string_or_missing_method_returns_invalid_request(client: TestClient, body: dict[str, object]):
    """A body without a string method is rejected with -32600 instead of being treated as a notification."""
    response = post_mcp(client, body)

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32600


@pytest.mark.integration
def test_initialize_without_id_creates_no_session():
    """An initialize notification is ignored: no session is stored and no session header is returned."""
    store = InMemorySessionStore()
    stateful_client = _make_stateful_client(store)

    response = post_mcp(stateful_client, {"jsonrpc": "2.0", "method": "initialize", "params": {}})

    assert response.status_code == 202
    assert "Mcp-Session-Id" not in response.headers
    assert store._sessions == {}


@pytest.mark.integration
def test_initialize_with_id_still_creates_session():
    """Positive control: initialize with an id creates a session and returns its header."""
    store = InMemorySessionStore()
    stateful_client = _make_stateful_client(store)

    response = post_mcp(stateful_client, make_jsonrpc_request("initialize", {"protocolVersion": "2025-06-18"}))

    assert response.status_code == 200
    assert response.headers["Mcp-Session-Id"] in store._sessions


@pytest.mark.integration
def test_unknown_notification_in_stateful_mode_returns_202_without_session():
    """An unrecognised notification needs no session and is acknowledged with 202."""
    stateful_client = _make_stateful_client(InMemorySessionStore())

    response = post_mcp(stateful_client, {"jsonrpc": "2.0", "method": "notifications/unknown"})

    assert response.status_code == 202


_GENERIC_401_DESCRIPTION = "Credentials missing or invalid. Re-authenticate."


@pytest.mark.integration
def test_post_without_credentials_and_no_validator_hints_at_auth_validator(client: TestClient):
    """A direct loopback request with no credential header is told how local auth works."""
    response = post_mcp(client, make_jsonrpc_request(method="ping"), auth_header=None)

    assert response.status_code == 401
    description = response.json()["error_description"]
    assert "X-API-Key" in description
    assert "auth validator" in description


@pytest.mark.integration
def test_post_proxied_without_validator_keeps_generic_description(client: TestClient):
    """A proxied request learns nothing about the server's auth configuration."""
    response = client.post(
        "/mcp",
        json=make_jsonrpc_request(method="ping"),
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "dev", "X-Forwarded-For": "203.0.113.7"},
    )

    assert response.status_code == 401
    assert response.json()["error_description"] == _GENERIC_401_DESCRIPTION


@pytest.mark.integration
def test_post_rejected_by_validator_keeps_generic_description():
    """A configured validator that rejects the caller never reveals the hint."""

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return False

    app = FastAPI()
    app.include_router(MCPRouter(auth=AuthConfig(validator=auth_validator)), prefix="/mcp")

    response = TestClient(app).post(
        "/mcp",
        json=make_jsonrpc_request(method="ping"),
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "dev"},
    )

    assert response.status_code == 401
    assert response.json()["error_description"] == _GENERIC_401_DESCRIPTION


@pytest.mark.integration
def test_post_rejected_by_validator_description_is_header_neutral():
    """A validator rejecting an X-API-Key request gets a 401 description that does not name Bearer."""

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return False

    app = FastAPI()
    app.include_router(MCPRouter(auth=AuthConfig(validator=auth_validator)), prefix="/mcp")

    response = TestClient(app).post(
        "/mcp",
        json=make_jsonrpc_request(method="ping"),
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "dev"},
    )

    assert response.status_code == 401
    assert "Bearer" not in response.json()["error_description"]


@pytest.mark.integration
def test_post_malformed_json_logs_warning_without_traceback(client: TestClient, caplog: pytest.LogCaptureFixture):
    """A malformed JSON body logs no ERROR record and no record carrying exc_info."""
    with caplog.at_level("DEBUG"):
        response = client.post(
            "/mcp",
            content=b"{not json",
            headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "dev", "Content-Type": "application/json"},
        )

    assert response.json()["error"]["code"] == -32700
    warnings = [
        r
        for r in caplog.records
        if r.levelname == "WARNING" and r.name == "fastapi_mcp_router.router" and r.module == "runtime_post"
    ]
    assert len(warnings) == 1
    assert "JSON parse error" in warnings[0].getMessage()
    assert warnings[0].exc_info is None
    assert [r for r in caplog.records if r.levelname == "ERROR"] == []
    assert [r for r in caplog.records if r.exc_info] == []


@pytest.mark.integration
def test_get_without_credentials_and_no_validator_hints_at_header():
    """GET on the stream endpoint gives the same local-auth hint."""
    client = _legacy_get_client()
    response = client.get("/mcp")

    assert response.status_code == 401
    assert "X-API-Key" in response.json()["error_description"]


@pytest.mark.integration
def test_delete_without_credentials_and_no_validator_hints_at_header():
    """DELETE on a session-store router gives the local-auth hint to a direct loopback client."""
    client = _make_stateful_client(InMemorySessionStore())

    response = client.delete("/mcp", headers={"Mcp-Session-Id": "abc"})

    assert response.status_code == 401
    assert "X-API-Key" in response.json()["error_description"]


@pytest.mark.integration
def test_delete_proxied_without_validator_keeps_generic_description():
    """A proxied DELETE learns nothing about the server's auth configuration."""
    client = _make_stateful_client(InMemorySessionStore())

    response = client.delete("/mcp", headers={"Mcp-Session-Id": "abc", "X-Forwarded-For": "203.0.113.7"})

    assert response.status_code == 401
    assert response.json()["error_description"] == _GENERIC_401_DESCRIPTION


@pytest.mark.integration
def test_hint_response_keeps_error_resource_metadata_and_challenge():
    """The hint changes only error_description; every other part matches the generic 401."""
    oauth = OAuthConfig(
        base_url="https://api.example.io",
        resource="https://api.example.io/mcp",
        authorization_servers=["https://auth.example.io"],
    )

    async def reject(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return False

    def post_without_credentials(validator: AuthValidator | None = None) -> httpx2.Response:
        app = FastAPI()
        app.include_router(
            MCPRouter(oauth=oauth, auth=AuthConfig(validator=validator) if validator is not None else None),
            prefix="/mcp",
        )
        return TestClient(app).post(
            "/mcp",
            json=make_jsonrpc_request(method="ping"),
            headers={"MCP-Protocol-Version": "2025-06-18"},
        )

    hinted = post_without_credentials()
    generic = post_without_credentials(validator=reject)

    assert "auth validator" in hinted.json()["error_description"]
    assert generic.json()["error_description"] == _GENERIC_401_DESCRIPTION
    assert {k: v for k, v in hinted.json().items() if k != "error_description"} == {
        k: v for k, v in generic.json().items() if k != "error_description"
    }
    assert "resource_metadata" in hinted.json()
    assert hinted.headers["www-authenticate"] == generic.headers["www-authenticate"]


@pytest.mark.integration
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_tools_call_tool_error_non_finite_details_drops_block(mcp: MCPRouter, client: TestClient, bad: float) -> None:
    """NaN and infinity in details are dropped so the result never carries invalid JSON."""
    _register_denied_tool(mcp, {"v": bad})
    request = make_jsonrpc_request(method="tools/call", params={"name": "denied", "arguments": {}})

    result = post_mcp(client, request).json()["result"]

    assert result["content"] == [{"type": "text", "text": "tenant disabled"}]


@pytest.mark.integration
def test_tools_call_tool_error_over_cap_details_returns_only_message_block(
    mcp: MCPRouter, client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    """Details over the 64 KiB cap are dropped, leaving only the message block."""
    _register_denied_tool(mcp, {"blob": "x" * (64 * 1024)})
    request = make_jsonrpc_request(method="tools/call", params={"name": "denied", "arguments": {}})

    with caplog.at_level("ERROR"):
        result = post_mcp(client, request).json()["result"]

    assert result["isError"] is True
    assert result["content"] == [{"type": "text", "text": "tenant disabled"}]
    assert any("exceeds the" in r.getMessage() for r in caplog.records if r.levelname == "ERROR")


_SESSION_INIT_BODY = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {"protocolVersion": "2025-06-18", "clientInfo": {}, "capabilities": {}},
}


def _build_session_not_found_app(
    mode: str,
    deleter: AsyncMock | None = None,
    *,
    sessions: dict[str, MCPSessionData] | None = None,
) -> FastAPI:
    """Build an app with store or callback sessions whose callers tok-a and tok-b own distinct client ids."""
    if sessions is None:
        sessions = {}

    async def getter(session_id: str) -> MCPSessionData | None:
        """Look up a session."""
        return sessions.get(session_id)

    async def creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
        """Create a session bound to the caller's ids."""
        sid = f"s-{len(sessions)}"
        sessions[sid] = MCPSessionData(
            session_id=sid,
            oauth_client_id=oauth_client_id,
            connection_id=connection_id,
            last_event_id=0,
            created_at=datetime.now(),
        )
        return sid

    async def validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept the bearer tokens tok-a and tok-b."""
        return bearer_token in {"tok-a", "tok-b"}

    session_config = (
        SessionConfig(store=InMemorySessionStore(), legacy_sse=True)
        if mode == "store"
        else SessionConfig(callbacks=SessionCallbacks(getter, creator, deleter=deleter), legacy_sse=True)
    )
    app = FastAPI()

    @app.middleware("http")
    async def set_client(request: Request, call_next):
        """Give each token its own OAuth client id."""
        token = request.headers.get("authorization", "")[len("Bearer ") :]
        request.state.oauth_client_id = UUID(int=1 if token == "tok-a" else 2)
        return await call_next(request)

    app.include_router(MCPRouter(auth=AuthConfig(validator=validator), sessions=session_config), prefix="/mcp")
    return app


@pytest.mark.integration
@pytest.mark.asyncio
async def test_legacy_session_not_found_truncates_long_session_id() -> None:
    """A long client-supplied session id is echoed truncated to 80 characters."""
    app = _build_session_not_found_app("store")
    long_id = "x" * 200
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            headers={"Authorization": "Bearer tok-a", "Mcp-Session-Id": long_id, "MCP-Protocol-Version": "2025-06-18"},
        )

    assert resp.status_code == 404
    assert resp.json()["error_description"] == f"Session {'x' * 80} not found or expired"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["unknown_id", "other_caller"])
@pytest.mark.parametrize(
    ("mode", "verb"),
    [
        ("store", "POST"),
        ("callback", "POST"),
        ("store", "GET"),
        ("callback", "GET"),
        ("store", "DELETE"),
        ("callback", "DELETE"),
    ],
)
async def test_legacy_session_not_found_returns_one_body(mode: str, verb: str, who: str) -> None:
    """Every legacy 404 for an unknown or other-caller session carries the same body."""
    app = _build_session_not_found_app(mode, deleter=AsyncMock() if mode == "callback" else None)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        init = await client.post("/mcp", json=_SESSION_INIT_BODY, headers={"Authorization": "Bearer tok-a"})
        owned = init.headers["Mcp-Session-Id"]
        sid = "no-such-id" if who == "unknown_id" else owned
        token = "tok-a" if who == "unknown_id" else "tok-b"
        headers = {"Authorization": f"Bearer {token}", "Mcp-Session-Id": sid, "MCP-Protocol-Version": "2025-06-18"}

        if verb == "POST":
            resp = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, headers=headers)
        elif verb == "GET":
            resp = await client.get("/mcp", headers=headers)
        else:
            resp = await client.delete("/mcp", headers=headers)

    assert resp.status_code == 404
    assert resp.json() == {
        "error": "session_not_found",
        "error_description": f"Session {sid} not found or expired",
        "action": "reconnect",
    }


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "verb", "description"),
    [
        ("store", "POST", "Mcp-Session-Id header required. Call initialize first."),
        ("callback", "POST", "Mcp-Session-Id header required for OAuth connections. Call initialize first."),
        ("store", "GET", "Mcp-Session-Id header required. Call POST initialize first."),
    ],
)
async def test_missing_session_id_returns_verb_description(mode: str, verb: str, description: str) -> None:
    """A request without Mcp-Session-Id returns 400 with the verb-specific description."""
    app = _build_session_not_found_app(mode)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        headers = {"Authorization": "Bearer tok-a", "MCP-Protocol-Version": "2025-06-18"}
        if verb == "POST":
            resp = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, headers=headers)
        else:
            resp = await client.get("/mcp", headers=headers)

    assert resp.status_code == 400
    assert resp.json() == {"error": "missing_session_id", "error_description": description}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["store", "callback"])
async def test_delete_without_session_id_header_returns_400(mode: str) -> None:
    """DELETE without Mcp-Session-Id returns 400 and never calls the deleter."""
    deleter = AsyncMock()
    app = _build_session_not_found_app(mode, deleter=deleter)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.delete("/mcp", headers={"Authorization": "Bearer tok-a"})

    assert resp.status_code == 400
    assert resp.json() == {
        "error": "missing_session_id",
        "error_description": "Mcp-Session-Id header required to delete a session.",
    }
    deleter.assert_not_called()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_without_session_mechanism_returns_405_allow_post() -> None:
    """DELETE on a router with no store and no callbacks returns 405 with Allow: POST."""
    app = FastAPI()
    app.include_router(MCPRouter(), prefix="/mcp")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.delete("/mcp", headers={"Mcp-Session-Id": "any-id", "X-API-Key": "test-key"})

    assert resp.status_code == 405
    assert resp.headers["Allow"] == "POST"


# Past the parser limit on every supported CPython: ~1000 on 3.11, ~10000 on 3.12 and 3.13, ~65000 on 3.14+.
# The closed forms stay under the default 4 MiB max_body_bytes.
_DEEP = 1_000_000
_TOOL_CALL_PREFIX = b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"echo","arguments":{"value":'


def _nested_array_call(depth: int) -> bytes:
    return _TOOL_CALL_PREFIX + b"[" * depth + b"]" * depth + b"}}}"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("body", "protocol_version"),
    [
        (b"[" * _DEEP, "2025-06-18"),
        (b"[" * _DEEP + b"]" * _DEEP, "2025-06-18"),
        (_nested_array_call(_DEEP), "2025-06-18"),
        (_nested_array_call(_DEEP), "2026-07-28"),
    ],
    ids=["unclosed", "closed", "nested-params", "nested-params-stateless"],
)
def test_deeply_nested_body_returns_parse_error_with_warning(
    client: TestClient, caplog: pytest.LogCaptureFixture, body: bytes, protocol_version: str
):
    """A body nested too deep for the JSON parser is a -32700 parse error with one traceback-free WARNING."""
    with caplog.at_level("DEBUG"):
        response = client.post(
            "/mcp",
            content=body,
            headers={
                "MCP-Protocol-Version": protocol_version,
                "X-API-Key": "dev",
                "Content-Type": "application/json",
            },
        )

    assert response.status_code == 200
    data = response.json()
    assert data["error"]["code"] == -32700
    assert data["id"] is None
    assert data["error"]["message"] == "Parse error: JSON nesting too deep"
    assert [r for r in caplog.records if r.levelno >= 40] == []
    warnings = [r for r in caplog.records if r.levelname == "WARNING" and r.module == "runtime_post"]
    assert len(warnings) == 1
    assert warnings[0].exc_info is None


@pytest.mark.integration
@pytest.mark.parametrize("depth", [100, 1000, 5000, 10000])
def test_nested_arguments_never_return_internal_error(mcp: MCPRouter, caplog: pytest.LogCaptureFixture, depth: int):
    """Nested object arguments never produce -32603 or an ERROR record, whether parsed or rejected."""

    @mcp.tool()
    async def ignore(message: str = "") -> str:
        """Ignore the nested object argument."""
        return "ok"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    body = (
        b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"ignore","arguments":'
        + b'{"a":' * depth
        + b"1"
        + b"}" * depth
        + b"}}}"
    )

    with caplog.at_level("DEBUG"):
        response = TestClient(app).post(
            "/mcp",
            content=body,
            headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "dev", "Content-Type": "application/json"},
        )

    assert response.json().get("error", {}).get("code") != -32603
    assert [r for r in caplog.records if r.levelno >= 40] == []


def _nested_object(depth: int) -> bytes:
    return b'{"a":' * depth + b"0" + b"}" * depth


_NESTED_BODIES = {
    "id": (b'{"jsonrpc":"2.0","id":', b',"method":"tools/list"}'),
    "jsonrpc": (b'{"id":1,"method":"tools/list","jsonrpc":', b"}"),
    "reply-id": (b'{"jsonrpc":"2.0","result":{},"id":', b"}"),
    "tool-name": (b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":', b"}}"),
    "cursor": (b'{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"cursor":', b"}}"),
    "capabilities": (
        b'{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18",'
        b'"clientInfo":{"name":"a","version":"1"},"capabilities":',
        b"}}",
    ),
}


@pytest.mark.integration
@pytest.mark.parametrize("depth", [501, 50_000])
@pytest.mark.parametrize("field", list(_NESTED_BODIES))
def test_body_nested_past_limit_returns_parse_error_for_any_field(
    caplog: pytest.LogCaptureFixture, field: str, depth: int
):
    """A body past the nesting limit gets -32700 wherever the nesting sits, even when the parser accepts it.

    At 50,000 levels CPython 3.14+ parses the body but cannot encode or repr it again.
    """
    app = FastAPI()
    app.include_router(MCPRouter(sessions=SessionConfig(store=InMemorySessionStore())), prefix="/mcp")
    prefix, suffix = _NESTED_BODIES[field]

    with caplog.at_level("INFO"):
        response = TestClient(app, raise_server_exceptions=False).post(
            "/mcp",
            content=prefix + _nested_object(depth) + suffix,
            headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "dev", "Content-Type": "application/json"},
        )

    assert response.status_code == 200
    assert response.json() == {
        "jsonrpc": "2.0",
        "id": None,
        "error": {"code": -32700, "message": "Parse error: JSON nesting too deep"},
    }
    assert [r for r in caplog.records if r.levelno >= 40] == []


@pytest.mark.integration
@pytest.mark.parametrize(("depth", "accepted"), [(498, True), (499, False)])
def test_body_nesting_limit_counts_every_level(client: TestClient, depth: int, accepted: bool):
    """The body object is level 1 and params level 2, so 498 more levels reach the 500 limit."""
    body = b'{"jsonrpc":"2.0","id":1,"method":"tools/list","params":{"x":' + _nested_object(depth) + b"}}"

    response = client.post(
        "/mcp",
        content=body,
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "dev", "Content-Type": "application/json"},
    )

    assert ("result" in response.json()) is accepted
    assert (response.json().get("error", {}).get("code") == -32700) is not accepted


@pytest.mark.integration
def test_body_with_many_shallow_containers_is_accepted(client: TestClient):
    """The limit is on depth, not on how many arrays and objects a body holds."""
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"x": [[{}] for _ in range(2000)]}},
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "dev"},
    )

    assert "result" in response.json()


_ALL_VERSIONS = ["2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26"]


def _unsupported_version_body(requested: str) -> dict[str, object]:
    """Build the JSON-RPC body a legacy request with an unsupported MCP-Protocol-Version header gets."""
    return {
        "jsonrpc": "2.0",
        "id": None,
        "error": {
            "code": -32602,
            "message": f"Unsupported protocol version: {requested}",
            "data": {"supported": _ALL_VERSIONS, "requested": requested},
        },
    }


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2024-11-05", "1.0.0", "2025-08-01"])
@pytest.mark.parametrize("mode", ["store", "callback"])
async def test_get_with_unsupported_version_header_returns_400(mode: str, version: str) -> None:
    """A legacy GET with an unsupported MCP-Protocol-Version header gets 400 -32602 and opens no session."""
    sessions: dict[str, MCPSessionData] = {}
    app = _build_session_not_found_app(mode, sessions=sessions)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        headers = {"Authorization": "Bearer tok-a", "MCP-Protocol-Version": version}
        if mode == "store":
            init = await client.post("/mcp", json=_SESSION_INIT_BODY, headers={"Authorization": "Bearer tok-a"})
            headers["Mcp-Session-Id"] = init.headers["Mcp-Session-Id"]

        resp = await asyncio.wait_for(client.get("/mcp", headers=headers), timeout=5.0)

    assert resp.status_code == 400
    assert resp.json() == _unsupported_version_body(version)
    assert "Mcp-Session-Id" not in resp.headers
    if mode == "callback":
        assert sessions == {}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["store", "callback"])
async def test_delete_with_unsupported_version_header_returns_400_and_keeps_session(mode: str) -> None:
    """A legacy DELETE with an unsupported version header gets 400 and leaves the session in place."""
    deleter = AsyncMock() if mode == "callback" else None
    app = _build_session_not_found_app(mode, deleter=deleter)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        init = await client.post("/mcp", json=_SESSION_INIT_BODY, headers={"Authorization": "Bearer tok-a"})
        headers = {"Authorization": "Bearer tok-a", "Mcp-Session-Id": init.headers["Mcp-Session-Id"]}

        rejected = await client.delete("/mcp", headers={**headers, "MCP-Protocol-Version": "1.0.0"})
        if deleter is not None:
            deleter.assert_not_called()
        deleted = await client.delete("/mcp", headers={**headers, "MCP-Protocol-Version": "2025-06-18"})

    assert rejected.status_code == 400
    assert rejected.json() == _unsupported_version_body("1.0.0")
    assert deleted.status_code == 204


async def _open_get_headers(app: FastAPI, headers: dict[str, str]) -> tuple[int, dict[str, str]]:
    """Send one GET over raw ASGI, return the response status and headers once they start, then disconnect."""
    started: asyncio.Future[tuple[int, dict[str, str]]] = asyncio.get_running_loop().create_future()
    disconnect = asyncio.Event()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": "/mcp",
        "raw_path": b"/mcp",
        "root_path": "",
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
        "server": ("test", 80),
        "client": ("127.0.0.1", 1234),
    }
    sent = False

    async def receive() -> dict[str, object]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": b"", "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: MutableMapping[str, object]) -> None:
        if message["type"] == "http.response.start" and not started.done():
            raw = cast(list[tuple[bytes, bytes]], message["headers"])
            started.set_result((cast(int, message["status"]), {k.decode(): v.decode() for k, v in raw}))

    task = asyncio.ensure_future(app(scope, receive, send))
    try:
        return await asyncio.wait_for(started, timeout=5.0)
    finally:
        disconnect.set()
        await asyncio.wait_for(task, timeout=5.0)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2025-06-18", None])
async def test_get_with_supported_or_missing_header_opens_stream(version: str | None) -> None:
    """A store-mode GET with a supported or missing version header still opens the event stream."""
    app = _build_session_not_found_app("store")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        init = await client.post("/mcp", json=_SESSION_INIT_BODY, headers={"Authorization": "Bearer tok-a"})
    headers = {"Authorization": "Bearer tok-a", "Mcp-Session-Id": init.headers["Mcp-Session-Id"]}
    if version is not None:
        headers["MCP-Protocol-Version"] = version

    status, response_headers = await _open_get_headers(app, headers)

    assert status == 200
    assert response_headers["content-type"].startswith("text/event-stream")


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["GET", "DELETE"])
async def test_unsupported_version_header_without_credentials_returns_401(verb: str) -> None:
    """Authentication runs before the version check, so a bad header without credentials gets 401."""
    app = _build_session_not_found_app("store")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.request(verb, "/mcp", headers={"MCP-Protocol-Version": "1.0.0"})

    assert resp.status_code == 401


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["GET", "DELETE"])
async def test_unsupported_version_header_with_disallowed_origin_returns_403(verb: str) -> None:
    """Origin validation runs before the version check, so a bad header with a disallowed Origin gets 403."""
    app = FastAPI()
    router = MCPRouter(
        auth=AuthConfig(validator=accept_test_key),
        sessions=SessionConfig(store=InMemorySessionStore(), legacy_sse=True),
        allowed_origins=["https://ok.example"],
    )
    app.include_router(router, prefix="/mcp")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.request(
            verb,
            "/mcp",
            headers={"X-API-Key": "test-key", "MCP-Protocol-Version": "1.0.0", "Origin": "https://evil.example"},
        )

    assert resp.status_code == 403


@pytest.mark.integration
@pytest.mark.asyncio
async def test_get_api_key_callback_with_unsupported_version_header_returns_400_not_405() -> None:
    """The version check precedes the callback API-key GET 405."""
    app = FastAPI()
    callbacks = SessionCallbacks(AsyncMock(return_value=None), AsyncMock(return_value="s-0"))
    router = MCPRouter(
        auth=AuthConfig(validator=accept_test_key), sessions=SessionConfig(callbacks=callbacks, legacy_sse=True)
    )
    app.include_router(router, prefix="/mcp")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/mcp", headers={"X-API-Key": "test-key", "MCP-Protocol-Version": "1.0.0"})

    assert resp.status_code == 400
    assert resp.json() == _unsupported_version_body("1.0.0")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_without_sessions_and_unsupported_version_header_returns_400_not_405() -> None:
    """The version check precedes the 405 for a router with no session store or callbacks."""
    app = FastAPI()
    app.include_router(api_key_router(), prefix="/mcp")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.delete("/mcp", headers={"X-API-Key": "test-key", "MCP-Protocol-Version": "1.0.0"})

    assert resp.status_code == 400
    assert resp.json() == _unsupported_version_body("1.0.0")
