"""Tests for tool annotations support in fastapi-mcp-router.

Tests the annotations parameter in the tool decorator and its inclusion
in the list_tools() response.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fastapi_mcp_router import MCPToolRegistry, ToolAnnotations, create_mcp_router


@pytest.fixture(name="registry")
def registry_fixture() -> MCPToolRegistry:
    """Create tool registry with annotated and non-annotated tools."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def simple_tool(value: str) -> str:
        """Simple tool without annotations."""
        return value.upper()

    @registry.tool(annotations=ToolAnnotations(readOnlyHint=True))
    async def readonly_tool(id: str) -> dict[str, str]:
        """Tool with readOnlyHint annotation."""
        return {"id": id, "name": "Example"}

    @registry.tool(annotations=ToolAnnotations(readOnlyHint=False, title="Writer"))
    async def write_tool(data: dict[str, str]) -> dict[str, str]:
        """Tool with multiple annotations."""
        return data

    return registry


@pytest.fixture(name="app")
def app_fixture(registry: MCPToolRegistry) -> FastAPI:
    """Create test FastAPI app with MCP router."""
    app = FastAPI()
    mcp_router = create_mcp_router(registry)
    app.include_router(mcp_router, prefix="/mcp")
    return app


@pytest.fixture(name="client")
def client_fixture(app: FastAPI) -> TestClient:
    """Create test client for FastAPI app."""
    return TestClient(app)


@pytest.mark.integration
def test_tools_list_emits_annotations_only_when_set(client: TestClient):
    """Test tools/list carries each tool's annotations verbatim and omits the field when unset."""
    request = {
        "jsonrpc": "2.0",
        "method": "tools/list",
        "id": 1,
    }

    response = client.post(
        "/mcp",
        json=request,
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
    )

    assert response.status_code == 200
    tools = {tool["name"]: tool for tool in response.json()["result"]["tools"]}
    assert "annotations" not in tools["simple_tool"]
    assert tools["readonly_tool"]["annotations"] == {"readOnlyHint": True}
    assert tools["write_tool"]["annotations"] == {"readOnlyHint": False, "title": "Writer"}


@pytest.mark.integration
def test_annotations_do_not_affect_tool_execution(client: TestClient):
    """Test that annotations don't affect tool execution."""
    request = {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "id": 1,
        "params": {
            "name": "readonly_tool",
            "arguments": {"id": "test-123"},
        },
    }

    response = client.post(
        "/mcp",
        json=request,
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
    )

    assert response.status_code == 200
    data = response.json()
    assert "result" in data
    assert "isError" not in data["result"]

    import json

    result_text = data["result"]["content"][0]["text"]
    result_data = json.loads(result_text)
    assert result_data["id"] == "test-123"
    assert result_data["name"] == "Example"


@pytest.mark.integration
def test_emit_typed_annotations_model_in_tools_list():
    """A ToolAnnotations passed to tool(annotations=) appears in tools/list as its by-alias dump without nulls."""
    registry = MCPToolRegistry()

    hints = ToolAnnotations(readOnlyHint=True, title="Typed Tool")

    @registry.tool(annotations=hints)
    async def typed_annotations_tool(value: str) -> str:
        """Tool annotated via the typed ToolAnnotations model."""
        return value

    app = FastAPI()
    app.include_router(create_mcp_router(registry), prefix="/mcp")
    client = TestClient(app)

    request = {"jsonrpc": "2.0", "method": "tools/list", "id": 1}
    response = client.post(
        "/mcp",
        json=request,
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
    )

    assert response.status_code == 200
    tools = response.json()["result"]["tools"]
    tool = next(t for t in tools if t["name"] == "typed_annotations_tool")
    assert tool["annotations"] == {"readOnlyHint": True, "title": "Typed Tool"}


@pytest.mark.unit
def test_reject_invalid_hint_type_at_model_construction():
    """Validation happens when ToolAnnotations is built; the registry accepts only instances."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ToolAnnotations.model_validate({"readOnlyHint": {"nested": "object"}})


@pytest.mark.integration
def test_tools_list_emits_annotations_dump_without_nulls():
    """tools/list emits the annotations model dump with unset hints omitted, not null."""
    registry = MCPToolRegistry()

    @registry.tool(annotations=ToolAnnotations(destructiveHint=False, title="Dump"))
    async def dump_tool(value: str) -> str:
        """Tool with partial annotations."""
        return value

    app = FastAPI()
    app.include_router(create_mcp_router(registry), prefix="/mcp")
    response = TestClient(app).post(
        "/mcp",
        json={"jsonrpc": "2.0", "method": "tools/list", "id": 1},
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
    )

    tool = response.json()["result"]["tools"][0]
    assert tool["annotations"] == {"destructiveHint": False, "title": "Dump"}
