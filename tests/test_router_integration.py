"""Integration tests for fastapi-mcp-router router module.

Tests the complete MCP router request/response cycle using FastAPI TestClient.
Covers initialize, notifications/initialized, tools/list, tools/call, ping methods,
header validation, and JSON-RPC error handling.
"""

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from typing import cast
from unittest.mock import patch
from uuid import UUID

import httpx2
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from fastapi_mcp_router import (
    AuthValidator,
    InMemorySessionStore,
    MCPError,
    MCPToolRegistry,
    SessionCallbacks,
    ToolError,
    __version__,
    create_mcp_router,
)
from fastapi_mcp_router.session import SamplingManager
from fastapi_mcp_router.stateless import _negotiate_protocol_version
from fastapi_mcp_router.types import McpSessionData, ServerInfo
from tests.conftest import bearer_identity

# Test fixtures


@pytest.fixture(name="registry")
def registry_fixture() -> MCPToolRegistry:
    """Create tool registry with test tools."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def add(a: int, b: int) -> int:
        """Add two numbers together."""
        return a + b

    @registry.tool()
    async def echo(message: str) -> str:
        """Echo back a message."""
        return message

    @registry.tool()
    async def get_dict(key: str, value: str) -> dict[str, str]:
        """Return a dictionary with key and value."""
        return {key: value}

    @registry.tool()
    async def error_tool(should_error: bool = True) -> str:
        """Tool that raises ToolError when should_error is True."""
        if should_error:
            raise ToolError("This is a tool error")
        return "success"

    @registry.tool()
    async def mcp_error_tool(should_error: bool = True) -> str:
        """Tool that raises MCPError when should_error is True."""
        if should_error:
            raise MCPError(code=-32000, message="This is an MCP error")
        return "success"

    return registry


@pytest.fixture(name="app")
def app_fixture(registry: MCPToolRegistry) -> FastAPI:
    """Create test FastAPI app with MCP router."""
    app = FastAPI()
    mcp_router = create_mcp_router(registry, legacy_sse=True)
    app.include_router(mcp_router, prefix="/mcp")
    return app


@pytest.fixture(name="client")
def client_fixture(app: FastAPI) -> TestClient:
    """Create test client for FastAPI app."""
    return TestClient(app)


# Helper functions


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
    """initialize without a body version falls back to the header, and 2024-11-05 is unserved."""
    request = make_jsonrpc_request(method="initialize", params={})

    response = post_mcp(client, request, protocol_version="2024-11-05")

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


@pytest.mark.integration
def test_tools_list_after_params_version_initialize_keeps_output_schema():
    """A header-less tools/list on a session negotiated from params keeps 2025-11-25 output, such as outputSchema."""
    registry = MCPToolRegistry()

    @registry.tool(output_schema={"type": "object", "properties": {"score": {"type": "number"}}})
    async def score() -> dict:
        """Return a score."""
        return {"score": 1.0}

    app = FastAPI()
    app.include_router(create_mcp_router(registry, session_store=InMemorySessionStore()), prefix="/mcp")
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
    assert tools[0]["outputSchema"] == {"type": "object", "properties": {"score": {"type": "number"}}}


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
def test_initialize_custom_server_info(registry: MCPToolRegistry):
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
    mcp_router = create_mcp_router(registry, server_info=custom_info)
    app.include_router(mcp_router, prefix="/mcp")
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
def test_initialize_partial_server_info_merges_defaults(registry: MCPToolRegistry):
    """Test partial server_info preserves default name/version when not overridden."""
    app = FastAPI()
    partial_info: ServerInfo = {"title": "Just a Title"}  # Only override title
    mcp_router = create_mcp_router(registry, server_info=partial_info)
    app.include_router(mcp_router, prefix="/mcp")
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
        "supported": ["2025-11-25", "2025-06-18", "2025-03-26"],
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
        "supported": ["2025-11-25", "2025-06-18", "2025-03-26"],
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
def test_protocol_version_below_all_supported_returns_json_rpc_error(client: TestClient):
    """Test a requested version below all supported versions cannot be clamped."""
    request = make_jsonrpc_request(method="ping", request_id=1)

    response = post_mcp(client, request, protocol_version="1.0.0")

    assert response.status_code == 200
    data = response.json()
    assert "error" in data
    assert data["error"]["code"] == -32602
    assert "1.0.0" in data["error"]["message"]
    assert data["error"]["data"]["requested"] == "1.0.0"
    assert data["error"]["data"]["supported"] == [
        "2025-11-25",
        "2025-06-18",
        "2025-03-26",
    ]


@pytest.mark.integration
def test_tools_call_with_2024_11_05_header_returns_unsupported_version(client: TestClient):
    """Test tools/call naming the unserved 2024-11-05 version is rejected with -32602."""
    request = make_jsonrpc_request(method="tools/call", params={"name": "anything", "arguments": {}})

    response = post_mcp(client, request, protocol_version="2024-11-05")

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
def test_tool_with_no_parameters(client: TestClient, registry: MCPToolRegistry):
    """Test calling tool with no parameters."""

    @registry.tool()
    async def no_params() -> str:
        """Tool with no parameters."""
        return "success"

    # Re-create router with updated registry
    app = FastAPI()
    mcp_router = create_mcp_router(registry)
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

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
def test_get_endpoint_requires_authentication(client: TestClient):
    """Test GET /mcp returns 401 when no authentication headers provided."""
    response = client.get("/mcp")

    assert response.status_code == 401
    data = response.json()
    assert "error" in data
    assert "Authentication required" in data["error"]
    # WWW-Authenticate: Bearer realm="mcp" is always present on 401
    assert response.headers["WWW-Authenticate"] == 'Bearer realm="mcp"'


@pytest.mark.integration
def test_get_endpoint_with_bearer_token_succeeds(client: TestClient):
    """Test GET /mcp returns 200 when Authorization Bearer header provided."""
    response = client.get("/mcp", headers={"Authorization": "Bearer test-token"})

    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "MCP Server"
    assert "supportedVersions" in data


@pytest.mark.integration
def test_get_endpoint_with_invalid_auth_header_returns_401(client: TestClient):
    """Test GET /mcp returns 401 when Authorization header lacks Bearer prefix."""
    response = client.get("/mcp", headers={"Authorization": "Basic credentials"})

    assert response.status_code == 401
    data = response.json()
    assert "error" in data
    assert "Authentication required" in data["error"]


@pytest.mark.integration
def test_get_endpoint_sse_with_auth_returns_server_info(client: TestClient):
    """Test authenticated SSE request returns server info in stateless mode."""
    response = client.get(
        "/mcp",
        headers={"Accept": "text/event-stream", "X-API-Key": "test-key"},
    )

    # In stateless mode (no session callbacks), returns server info as JSON
    assert response.status_code == 200
    data = response.json()
    assert data["service"] == "MCP Server"
    assert data["transport"] == "HTTP (stateless)"
    assert "supportedVersions" in data


# Error handler tests


@pytest.mark.asyncio
@pytest.mark.integration
async def test_client_disconnect_during_body_read_returns_gracefully(
    auth_client: httpx2.AsyncClient,
) -> None:
    """Test ClientDisconnect during the request body read returns HTTP 499 with empty body."""
    from collections.abc import AsyncIterator
    from unittest.mock import patch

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
async def test_tool_raises_unexpected_exception_returns_32603(
    registry: MCPToolRegistry,
) -> None:
    """Test tool raising RuntimeError returns JSON-RPC error code -32603."""

    @registry.tool()
    async def boom() -> str:
        """Tool that always raises RuntimeError."""
        raise RuntimeError("unexpected failure")

    fastapi_app = FastAPI()

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return api_key == "test-key"

    mcp_router = create_mcp_router(registry, auth_validator=auth_validator)
    fastapi_app.include_router(mcp_router, prefix="/mcp")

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
    registry = MCPToolRegistry()

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return bearer_token is not None

    async def getter(session_id: str | None) -> McpSessionData | None:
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

    mcp_router = create_mcp_router(
        registry,
        auth_validator=auth_validator,
        session_callbacks=SessionCallbacks(
            getter,
            cast("Callable[[UUID | None, UUID | None], Awaitable[str]]", broken_creator),
        ),
    )
    fastapi_app.include_router(mcp_router, prefix="/mcp")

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
async def test_tools_call_with_non_object_arguments_returns_32602(registry: MCPToolRegistry, arguments: object) -> None:
    """Test tools/call with non-object arguments returns JSON-RPC error -32602."""

    @registry.tool()
    async def noop(x: int) -> int:
        """No-op tool."""
        return x

    fastapi_app = FastAPI()

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return api_key == "test-key"

    mcp_router = create_mcp_router(registry, auth_validator=auth_validator)
    fastapi_app.include_router(mcp_router, prefix="/mcp")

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
    registry = MCPToolRegistry()
    app = FastAPI()

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return api_key == "test-key"

    mcp_router = create_mcp_router(registry, auth_validator=auth_validator)
    app.include_router(mcp_router, prefix="/mcp")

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


# Response and notification POSTs get 202 with no body


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sampling_reply_post_returns_202_empty_and_resolves_waiting_call() -> None:
    store = InMemorySessionStore()
    final_response = {"model": "m", "role": "assistant", "content": {"type": "text", "text": "pong"}}
    session_ids: list[str] = []
    sampled: list[dict] = []
    replies: list[httpx2.Response] = []
    headers = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return api_key == "test-key"

    registry = MCPToolRegistry()

    @registry.tool()
    async def ask(sampling_manager: SamplingManager) -> dict:
        """Issue a sampling request and wait for the client's reply."""
        sampled.append(
            await sampling_manager.create_message(
                session_ids[0], messages=[{"role": "user", "content": {"type": "text", "text": "ping"}}]
            )
        )
        return {"sampled": True}

    app = FastAPI()
    app.include_router(
        create_mcp_router(registry, session_store=store, sampling_enabled=True, auth_validator=auth_validator),
        prefix="/mcp",
    )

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
                    "/mcp", json={"jsonrpc": "2.0", "result": final_response, "id": request["id"]}, headers=headers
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
    registry = MCPToolRegistry()

    @registry.tool()
    async def side_effect() -> str:
        """Record that it ran."""
        calls.append("ran")
        return "ran"

    app = FastAPI()
    app.include_router(create_mcp_router(registry), prefix="/mcp")
    test_client = TestClient(app)
    request = make_jsonrpc_request("tools/call", {"name": "side_effect", "arguments": {}}, request_id=None)

    response = post_mcp(test_client, request)

    assert response.status_code == 202
    assert response.content == b""
    assert calls == []


def _make_stateful_client(store: InMemorySessionStore) -> TestClient:
    """Create a stateful test client backed by the given session store."""
    app = FastAPI()
    app.include_router(create_mcp_router(MCPToolRegistry(), session_store=store), prefix="/mcp")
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


_GENERIC_401_DESCRIPTION = "Bearer token missing or invalid. Re-authenticate."


@pytest.mark.integration
def test_post_without_credentials_and_no_validator_hints_at_auth_validator(client: TestClient):
    """A direct loopback request with no credential header is told how local auth works."""
    response = post_mcp(client, make_jsonrpc_request(method="ping"), auth_header=None)

    assert response.status_code == 401
    description = response.json()["error_description"]
    assert "X-API-Key" in description
    assert "auth_validator" in description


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
def test_post_rejected_by_validator_keeps_generic_description(registry: MCPToolRegistry):
    """A configured validator that rejects the caller never reveals the hint."""

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return False

    app = FastAPI()
    app.include_router(create_mcp_router(registry, auth_validator=auth_validator), prefix="/mcp")

    response = TestClient(app).post(
        "/mcp",
        json=make_jsonrpc_request(method="ping"),
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "dev"},
    )

    assert response.status_code == 401
    assert response.json()["error_description"] == _GENERIC_401_DESCRIPTION


@pytest.mark.integration
def test_get_without_credentials_and_no_validator_hints_at_header(client: TestClient):
    """GET on the stream endpoint gives the same local-auth hint."""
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
def test_hint_response_keeps_error_resource_metadata_and_challenge(registry: MCPToolRegistry):
    """The hint changes only error_description; every other part matches the generic 401."""
    metadata: dict[str, object] = {
        "resource": "https://api.example.io/mcp",
        "authorization_servers": ["https://auth.example.io"],
    }

    async def reject(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return False

    def post_without_credentials(validator: AuthValidator | None = None) -> httpx2.Response:
        app = FastAPI()
        app.include_router(
            create_mcp_router(
                registry, base_url="https://api.example.io", oauth_resource_metadata=metadata, auth_validator=validator
            ),
            prefix="/mcp",
        )
        return TestClient(app).post(
            "/mcp",
            json=make_jsonrpc_request(method="ping"),
            headers={"MCP-Protocol-Version": "2025-06-18"},
        )

    hinted = post_without_credentials()
    generic = post_without_credentials(validator=reject)

    assert "auth_validator" in hinted.json()["error_description"]
    assert generic.json()["error_description"] == _GENERIC_401_DESCRIPTION
    assert {k: v for k, v in hinted.json().items() if k != "error_description"} == {
        k: v for k, v in generic.json().items() if k != "error_description"
    }
    assert "resource_metadata" in hinted.json()
    assert hinted.headers["www-authenticate"] == generic.headers["www-authenticate"]
