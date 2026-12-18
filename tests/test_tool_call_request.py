"""Tests for the tool_call_request builder."""

import base64
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import fastapi_mcp_router
from fastapi_mcp_router import MCPRouter, tool_call_request
from fastapi_mcp_router.registry import ToolRegistry
from fastapi_mcp_router.stateless import _ALL_PROTOCOL_VERSIONS, _stateless_rejection

_META_VERSION = "io.modelcontextprotocol/protocolVersion"
_META_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"


@pytest.fixture(name="registry")
def registry_fixture() -> ToolRegistry:
    """Create a registry holding a greet tool."""
    registry = ToolRegistry()

    @registry.tool()
    async def greet(name: str) -> str:
        """Greet a user."""
        return f"Hello, {name}!"

    return registry


@pytest.fixture(name="client")
def client_fixture() -> TestClient:
    """Create a TestClient for a router exposing a greet tool."""
    mcp = MCPRouter()

    @mcp.tool()
    async def greet(name: str) -> str:
        """Greet a user."""
        return f"Hello, {name}!"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    return TestClient(app)


@pytest.mark.unit
def test_build_request_for_stateless_version_carries_meta_and_routing_headers() -> None:
    request = tool_call_request("greet", {"name": "Ada"})

    assert request["json"] == {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "greet",
            "arguments": {"name": "Ada"},
            "_meta": {_META_VERSION: "2026-07-28", _META_CAPABILITIES: {}},
        },
    }
    assert request["headers"] == {
        "MCP-Protocol-Version": "2026-07-28",
        "Mcp-Method": "tools/call",
        "Mcp-Name": "greet",
    }


@pytest.mark.unit
def test_build_request_passes_client_capabilities_into_meta() -> None:
    request = tool_call_request("greet", client_capabilities={"elicitation": {"form": {}}})

    params = request["json"]["params"]
    assert isinstance(params, dict)
    assert params["arguments"] == {}
    assert params["_meta"] == {_META_VERSION: "2026-07-28", _META_CAPABILITIES: {"elicitation": {"form": {}}}}


@pytest.mark.unit
def test_build_request_for_legacy_version_has_only_version_header() -> None:
    request = tool_call_request("greet", {"name": "Ada"}, protocol_version="2025-11-25")

    assert request["headers"] == {"MCP-Protocol-Version": "2025-11-25"}
    assert request["json"]["params"] == {"name": "greet", "arguments": {"name": "Ada"}}


@pytest.mark.unit
def test_build_request_returns_fresh_dicts_per_call() -> None:
    first = tool_call_request("greet")
    first["headers"]["X-API-Key"] = "dev"

    assert "X-API-Key" not in tool_call_request("greet")["headers"]


@pytest.mark.unit
def test_build_request_wraps_non_ascii_name_in_base64_header() -> None:
    request = tool_call_request("grüße")

    encoded = base64.b64encode("grüße".encode()).decode()
    assert request["headers"]["Mcp-Name"] == f"=?base64?{encoded}?="


@pytest.mark.unit
def test_build_request_wraps_name_with_edge_whitespace_in_base64_header() -> None:
    request = tool_call_request(" greet")

    assert request["headers"]["Mcp-Name"].startswith("=?base64?")


@pytest.mark.unit
def test_build_request_rejects_unknown_protocol_version() -> None:
    with pytest.raises(ValueError, match="2026-07-28") as info:
        tool_call_request("greet", protocol_version="2024-01-01")

    for version in _ALL_PROTOCOL_VERSIONS:
        assert version in str(info.value)


@pytest.mark.unit
def test_build_request_rejects_client_capabilities_on_legacy_version() -> None:
    with pytest.raises(ValueError, match="client_capabilities"):
        tool_call_request("greet", protocol_version="2025-06-18", client_capabilities={})


@pytest.mark.unit
@pytest.mark.parametrize("name", ["greet", "grüße", " greet", "tab\tname", "=?base64?x?=", "=?base64?="])
def test_validate_built_request_passes_stateless_rejection(registry: ToolRegistry, name: str) -> None:
    request = tool_call_request(name, {"name": "Ada"})

    rejection = _stateless_rejection(request["headers"], "tools/call", request["json"]["params"], registry)

    assert rejection is None


@pytest.mark.integration
@pytest.mark.parametrize("version", _ALL_PROTOCOL_VERSIONS)
def test_call_tool_end_to_end_on_every_version(client: TestClient, version: str) -> None:
    request = tool_call_request("greet", {"name": "Ada"}, protocol_version=version)
    request["headers"]["X-API-Key"] = "dev"

    response = client.post("/mcp", **request)

    assert response.status_code == 200
    assert response.json()["result"]["content"][0]["text"] == "Hello, Ada!"


@pytest.mark.integration
def test_call_tool_with_invalid_arguments_returns_error_result_on_2025_11_25(client: TestClient) -> None:
    request = tool_call_request("greet", {}, protocol_version="2025-11-25")
    request["headers"]["X-API-Key"] = "dev"

    body = client.post("/mcp", **request).json()

    assert body["result"]["isError"] is True


@pytest.mark.integration
def test_call_tool_with_invalid_arguments_returns_jsonrpc_error_on_2025_06_18(client: TestClient) -> None:
    request = tool_call_request("greet", {}, protocol_version="2025-06-18")
    request["headers"]["X-API-Key"] = "dev"

    body = client.post("/mcp", **request).json()

    assert body["error"]["code"] == -32602


@pytest.mark.integration
def test_call_tool_with_base64_encoded_name_header_succeeds() -> None:
    mcp = MCPRouter()

    @mcp.tool()
    async def greet() -> str:
        """Greet."""
        return "hi"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    request = tool_call_request("greet")
    request["headers"]["Mcp-Name"] = f"=?base64?{base64.b64encode(b'greet').decode()}?="
    request["headers"]["X-API-Key"] = "dev"

    response = TestClient(app).post("/mcp", **request)

    assert response.status_code == 200
    assert response.json()["result"]["content"][0]["text"] == "hi"


@pytest.mark.integration
def test_call_tool_with_malformed_base64_name_header_is_rejected(client: TestClient) -> None:
    request = tool_call_request("greet", {"name": "Ada"})
    request["headers"]["Mcp-Name"] = "=?base64?!!!?="
    request["headers"]["X-API-Key"] = "dev"

    response = client.post("/mcp", **request)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == -32020
    assert response.json()["error"]["message"] == "Mcp-Name header has a malformed base64 value"


@pytest.mark.integration
def test_call_tool_with_wellformed_wrapped_name_for_other_tool_reports_mismatch(client: TestClient) -> None:
    request = tool_call_request("greet", {"name": "Ada"})
    request["headers"]["Mcp-Name"] = tool_call_request("other tool ")["headers"]["Mcp-Name"]
    request["headers"]["X-API-Key"] = "dev"

    error = client.post("/mcp", **request).json()["error"]

    assert error["code"] == -32020
    assert "does not match" in error["message"]
    assert "malformed" not in error["message"]


@pytest.mark.unit
def test_stateless_rejection_decodes_sentinel_shaped_name_header_without_raw_fallback(
    registry: ToolRegistry,
) -> None:
    sentinel = "=?base64?Zm9v?="
    request = tool_call_request("greet", {"name": "Ada"})
    params = {
        "name": sentinel,
        "arguments": {"name": "Ada"},
        "_meta": {_META_VERSION: "2026-07-28", _META_CAPABILITIES: {}},
    }
    request["headers"]["Mcp-Name"] = sentinel

    rejection = _stateless_rejection(request["headers"], "tools/call", params, registry)

    assert rejection is not None
    assert rejection[0] == -32020


@pytest.mark.unit
@pytest.mark.parametrize(("method", "name_key"), [("resources/read", "uri"), ("tasks/get", "taskId")])
def test_stateless_rejection_decodes_wrapped_name_for_every_name_key(
    registry: ToolRegistry, method: str, name_key: str
) -> None:
    value = "grüße-1"
    wrapped = f"=?base64?{base64.b64encode(value.encode()).decode()}?="
    headers = {
        "MCP-Protocol-Version": "2026-07-28",
        "Mcp-Method": method,
        "Mcp-Name": wrapped,
    }
    meta = {_META_VERSION: "2026-07-28", _META_CAPABILITIES: {}}

    accepted = _stateless_rejection(headers, method, {name_key: value, "_meta": meta}, registry, tasks_enabled=True)
    rejected = _stateless_rejection(headers, method, {name_key: "other", "_meta": meta}, registry, tasks_enabled=True)

    assert accepted is None
    assert rejected is not None
    assert rejected[0] == -32020


@pytest.mark.unit
def test_build_request_wraps_sentinel_shaped_name_in_base64_header() -> None:
    request = tool_call_request("=?base64?x?=")

    encoded = base64.b64encode(b"=?base64?x?=").decode()
    assert request["headers"]["Mcp-Name"] == f"=?base64?{encoded}?="


@pytest.mark.unit
def test_public_exports_include_tool_call_request() -> None:
    assert "tool_call_request" in fastapi_mcp_router.__all__
    assert hasattr(fastapi_mcp_router, "tool_call_request")
    assert "ToolCallRequest" in fastapi_mcp_router.__all__
    assert hasattr(fastapi_mcp_router, "ToolCallRequest")


@pytest.mark.unit
def test_build_request_deep_copies_nested_arguments_and_capabilities() -> None:
    arguments = {"filter": {"tags": ["a"]}}
    capabilities = {"ext": {"flags": ["x"]}}

    request = tool_call_request("greet", arguments, client_capabilities=capabilities)
    params = cast("dict[str, Any]", request["json"]["params"])
    params["arguments"]["filter"]["tags"].append("b")
    params["_meta"][_META_CAPABILITIES]["ext"]["flags"].append("y")

    assert arguments == {"filter": {"tags": ["a"]}}
    assert capabilities == {"ext": {"flags": ["x"]}}


@pytest.mark.integration
def test_call_tool_raw_structured_content_without_content_carries_json_text_block() -> None:
    mcp = MCPRouter()

    @mcp.tool()
    async def raw() -> dict:
        """Return a wire-shaped result with no content key."""
        return {"structuredContent": {"a": 1}}

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    request = tool_call_request("raw", {}, protocol_version="2025-11-25")
    request["headers"]["X-API-Key"] = "dev"

    response = TestClient(app).post("/mcp", **request)

    result = response.json()["result"]
    assert result["structuredContent"] == {"a": 1}
    assert result["content"] == [{"type": "text", "text": '{"a": 1}'}]
