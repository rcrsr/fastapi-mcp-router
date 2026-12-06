"""Tests for FastAPI Request and Depends parameter injection in MCP tools."""

import json
from typing import Annotated

import pytest
from fastapi import Depends, FastAPI, Header, Request
from fastapi.testclient import TestClient

from fastapi_mcp_router import MCPToolRegistry, create_mcp_router


@pytest.fixture
def app() -> FastAPI:
    """Create FastAPI app with MCP router for testing."""
    app_instance = FastAPI()
    return app_instance


@pytest.fixture
def registry() -> MCPToolRegistry:
    """Create fresh tool registry for each test."""
    return MCPToolRegistry()


@pytest.fixture
def client(app: FastAPI, registry: MCPToolRegistry) -> TestClient:
    """Create test client with MCP router."""
    mcp_router = create_mcp_router(registry)
    app.include_router(mcp_router, prefix="/mcp")
    return TestClient(app)


@pytest.mark.integration
def test_tool_with_request_parameter_receives_request(registry: MCPToolRegistry, client: TestClient):
    """Test that tools with Request parameter receive the Request object."""

    @registry.tool(
        input_schema={
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
        }
    )
    async def tool_with_request(request: Request, message: str) -> dict[str, str]:
        """Tool that requires Request parameter."""
        api_key = request.headers.get("x-api-key", "no-key")
        return {"message": message, "api_key": api_key}

    response = client.post(
        "/mcp",
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "X-API-Key": "test-key-123",
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "tool_with_request",
                "arguments": {"message": "hello"},
            },
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "result" in data

    import json

    result = json.loads(data["result"]["content"][0]["text"])
    assert result["message"] == "hello"
    assert result["api_key"] == "test-key-123"


@pytest.mark.integration
def test_tool_with_request_and_optional_params(registry: MCPToolRegistry, client: TestClient):
    """Test that Request injection works with optional parameters."""

    @registry.tool(
        input_schema={
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name"],
        }
    )
    async def tool_with_optional(request: Request, name: str, count: int | None = None) -> dict[str, object]:
        """Tool with Request and optional parameters."""
        user_agent = request.headers.get("user-agent", "unknown")
        return {"name": name, "count": count, "user_agent": user_agent}

    response = client.post(
        "/mcp",
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "User-Agent": "test-client/1.0",
            "X-API-Key": "test-key",
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "tool_with_optional", "arguments": {"name": "Alice"}},
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "result" in data

    import json

    result = json.loads(data["result"]["content"][0]["text"])
    assert result["name"] == "Alice"
    assert result["count"] is None
    assert result["user_agent"] == "test-client/1.0"


@pytest.mark.integration
def test_tool_with_request_in_middle_of_params(registry: MCPToolRegistry, client: TestClient):
    """Test that Request injection works when Request is not the first parameter."""

    @registry.tool(
        input_schema={
            "type": "object",
            "properties": {
                "first": {"type": "string"},
                "second": {"type": "string"},
            },
            "required": ["first", "second"],
        }
    )
    async def tool_request_middle(first: str, request: Request, second: str) -> dict[str, str]:
        """Tool with Request parameter in the middle."""
        path = request.url.path
        return {"first": first, "second": second, "path": path}

    response = client.post(
        "/mcp",
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "tool_request_middle",
                "arguments": {"first": "A", "second": "B"},
            },
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "result" in data

    import json

    result = json.loads(data["result"]["content"][0]["text"])
    assert result["first"] == "A"
    assert result["second"] == "B"
    assert result["path"] == "/mcp"


@pytest.mark.integration
def test_tool_with_depends_resolves_dependency(registry: MCPToolRegistry, client: TestClient):
    """Test that tools with Depends() parameter resolve the dependency at runtime."""

    # Define a sync dependency function
    def get_user_from_header(request: Request) -> str:
        """Extract user from X-User header."""
        return request.headers.get("x-user", "anonymous")

    @registry.tool(
        input_schema={
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
        }
    )
    async def tool_with_depends(
        request: Request, message: str, user: str = Depends(get_user_from_header)
    ) -> dict[str, str]:
        """Tool that uses Depends() for authentication."""
        return {"message": message, "user": user}

    response = client.post(
        "/mcp",
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "X-User": "alice",
            "X-API-Key": "test-key",
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "tool_with_depends",
                "arguments": {"message": "hello"},
            },
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "result" in data

    import json

    result = json.loads(data["result"]["content"][0]["text"])
    assert result["message"] == "hello"
    assert result["user"] == "alice"


@pytest.mark.integration
def test_tool_with_async_depends_resolves_dependency(registry: MCPToolRegistry, client: TestClient):
    """Test that tools with async Depends() parameter resolve the dependency."""

    # Define an async dependency function
    async def get_connection_async(request: Request) -> dict[str, object]:
        """Async dependency that returns connection info."""
        api_key = request.headers.get("x-api-key", "none")
        return {"api_key": api_key, "authenticated": api_key != "none"}

    @registry.tool(
        input_schema={
            "type": "object",
            "properties": {"data": {"type": "string"}},
            "required": ["data"],
        }
    )
    async def tool_with_async_depends(
        request: Request,
        data: str,
        connection: dict[str, object] = Depends(get_connection_async),
    ) -> dict[str, object]:
        """Tool that uses async Depends()."""
        return {"data": data, "connection": connection}

    response = client.post(
        "/mcp",
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "X-API-Key": "secret-key-123",
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "tool_with_async_depends",
                "arguments": {"data": "test-data"},
            },
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "result" in data

    import json

    result = json.loads(data["result"]["content"][0]["text"])
    assert result["data"] == "test-data"
    assert result["connection"]["api_key"] == "secret-key-123"
    assert result["connection"]["authenticated"] is True


@pytest.mark.integration
def test_tool_depends_without_request_in_dependency(registry: MCPToolRegistry, client: TestClient):
    """Test Depends() with a dependency that doesn't need Request."""

    def get_config() -> dict[str, str]:
        """Simple dependency without Request."""
        return {"version": "1.0", "env": "test"}

    @registry.tool(
        input_schema={
            "type": "object",
            "properties": {"action": {"type": "string"}},
            "required": ["action"],
        }
    )
    async def tool_simple_depends(
        request: Request, action: str, config: dict[str, str] = Depends(get_config)
    ) -> dict[str, object]:
        """Tool with simple Depends()."""
        return {"action": action, "config": config}

    response = client.post(
        "/mcp",
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "tool_simple_depends",
                "arguments": {"action": "process"},
            },
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "result" in data

    import json

    result = json.loads(data["result"]["content"][0]["text"])
    assert result["action"] == "process"
    assert result["config"]["version"] == "1.0"
    assert result["config"]["env"] == "test"


def _call(client: TestClient, name: str, arguments: dict[str, object], headers: dict[str, str]) -> dict:
    """Post a tools/call request and return the decoded JSON-RPC response."""
    response = client.post(
        "/mcp",
        headers={"MCP-Protocol-Version": "2025-06-18", **headers},
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}},
    )
    assert response.status_code == 200
    return response.json()


def _list_tools(client: TestClient) -> list[dict]:
    """Post a tools/list request and return the tool definitions."""
    response = client.post(
        "/mcp",
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
    )
    assert response.status_code == 200
    return response.json()["result"]["tools"]


@pytest.mark.integration
def test_tool_with_request_parameter_auto_schema_receives_request(registry: MCPToolRegistry, client: TestClient):
    """A Request parameter is hidden from the generated schema and injected at call time."""

    @registry.tool()
    async def auto_schema_request(request: Request, message: str) -> dict[str, str]:
        """Tool whose schema is generated from its signature."""
        return {"message": message, "api_key": request.headers.get("x-api-key", "no-key")}

    tools = _list_tools(client)
    tool = next(t for t in tools if t["name"] == "auto_schema_request")
    assert set(tool["inputSchema"]["properties"]) == {"message"}

    data = _call(client, "auto_schema_request", {"message": "hello"}, {"X-API-Key": "test-key-123"})
    result = json.loads(data["result"]["content"][0]["text"])
    assert result["api_key"] == "test-key-123"


@pytest.mark.integration
def test_tool_with_annotated_depends_resolves_dependency(registry: MCPToolRegistry, client: TestClient):
    """An Annotated Depends parameter is hidden from the schema and resolved from the request."""

    def get_user(request: Request) -> str:
        """Read the user from the X-User header."""
        return request.headers.get("x-user", "anonymous")

    @registry.tool()
    async def annotated_depends(message: str, user: Annotated[str, Depends(get_user)]) -> dict[str, str]:
        """Tool using Annotated Depends."""
        return {"message": message, "user": user}

    tool = next(t for t in _list_tools(client) if t["name"] == "annotated_depends")
    assert "user" not in tool["inputSchema"]["properties"]

    data = _call(client, "annotated_depends", {"message": "hello"}, {"X-User": "alice", "X-API-Key": "test-key"})
    result = json.loads(data["result"]["content"][0]["text"])
    assert result == {"message": "hello", "user": "alice"}


@pytest.mark.integration
def test_tool_with_annotated_depends_rejects_client_value(registry: MCPToolRegistry, client: TestClient):
    """A client cannot override an Annotated Depends parameter through arguments."""

    def get_user(request: Request) -> str:
        """Read the user from the X-User header."""
        return request.headers.get("x-user", "anonymous")

    @registry.tool()
    async def annotated_depends_guard(message: str, user: Annotated[str, Depends(get_user)]) -> dict[str, str]:
        """Tool using Annotated Depends."""
        return {"message": message, "user": user}

    data = _call(
        client,
        "annotated_depends_guard",
        {"message": "hello", "user": "mallory"},
        {"X-User": "alice", "X-API-Key": "test-key"},
    )
    assert data["error"]["code"] == -32602


@pytest.mark.integration
def test_tool_with_annotated_depends_explicit_schema_overwrites_client_value(
    registry: MCPToolRegistry, client: TestClient
):
    """With an explicit schema, the dependency result replaces a client-supplied value."""

    def get_user(request: Request) -> str:
        """Read the user from the X-User header."""
        return request.headers.get("x-user", "anonymous")

    @registry.tool(
        input_schema={
            "type": "object",
            "properties": {"message": {"type": "string"}},
            "required": ["message"],
        }
    )
    async def annotated_depends_explicit(message: str, user: Annotated[str, Depends(get_user)]) -> dict[str, str]:
        """Tool using Annotated Depends with an explicit input schema."""
        return {"message": message, "user": user}

    data = _call(
        client,
        "annotated_depends_explicit",
        {"message": "hello", "user": "mallory"},
        {"X-User": "alice", "X-API-Key": "test-key"},
    )
    assert "error" not in data
    assert not data["result"].get("isError", False)
    result = json.loads(data["result"]["content"][0]["text"])
    assert result == {"message": "hello", "user": "alice"}


@pytest.mark.integration
def test_tool_with_annotated_depends_kwargs_overwrites_client_value(registry: MCPToolRegistry, client: TestClient):
    """A **kwargs tool gets the dependency result in place of a client-supplied value."""

    def get_user(request: Request) -> str:
        """Read the user from the X-User header."""
        return request.headers.get("x-user", "anonymous")

    @registry.tool()
    async def annotated_depends_kwargs(
        message: str, user: Annotated[str, Depends(get_user)], **extra: object
    ) -> dict[str, object]:
        """Tool using Annotated Depends and **kwargs."""
        return {"message": message, "user": user}

    data = _call(
        client,
        "annotated_depends_kwargs",
        {"message": "hello", "user": "mallory"},
        {"X-User": "alice", "X-API-Key": "test-key"},
    )
    assert "error" not in data
    result = json.loads(data["result"]["content"][0]["text"])
    assert result == {"message": "hello", "user": "alice"}


def _call_2025_11_25(client: TestClient, name: str, headers: dict[str, str]) -> dict:
    """Post a tools/call on protocol 2025-11-25 and return the decoded JSON-RPC response."""
    response = client.post(
        "/mcp",
        headers={"MCP-Protocol-Version": "2025-11-25", **headers},
        json={"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": {}}},
    )
    assert response.status_code == 200
    return response.json()


@pytest.mark.integration
def test_tool_depends_uses_app_dependency_overrides(app: FastAPI, registry: MCPToolRegistry, client: TestClient):
    """app.dependency_overrides replaces a dependency used by a tool."""

    def real_dep() -> str:
        return "real"

    def fake_dep() -> str:
        return "fake"

    @registry.tool()
    async def overridden(got: Annotated[str, Depends(real_dep)]) -> str:
        return got

    app.dependency_overrides[real_dep] = fake_dep

    data = _call_2025_11_25(client, "overridden", {"X-API-Key": "k"})

    assert data["result"]["content"][0]["text"] == "fake"


@pytest.mark.integration
def test_tool_depends_header_reads_request_header(registry: MCPToolRegistry, client: TestClient):
    """Header() inside a dependency reads the header of the HTTP request."""

    def tenant(x_tenant: Annotated[str, Header()]) -> str:
        return x_tenant

    @registry.tool()
    async def whoami(got: Annotated[str, Depends(tenant)]) -> str:
        return got

    data = _call_2025_11_25(client, "whoami", {"X-API-Key": "k", "X-Tenant": "acme"})

    assert data["result"]["content"][0]["text"] == "acme"


@pytest.mark.integration
def test_tool_depends_missing_header_is_invalid_params_json_rpc_error(registry: MCPToolRegistry, client: TestClient):
    """A missing required Header() is a -32602 JSON-RPC error at HTTP 200, not an isError result."""

    def tenant(x_tenant: Annotated[str, Header()]) -> str:
        return x_tenant

    @registry.tool()
    async def whoami(got: Annotated[str, Depends(tenant)]) -> str:
        return got

    data = _call_2025_11_25(client, "whoami", {"X-API-Key": "k"})

    assert "result" not in data
    assert data["error"]["code"] == -32602
    assert data["error"]["message"].startswith("Dependency validation failed: ")
