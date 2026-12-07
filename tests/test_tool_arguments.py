"""Tests for how invalid tool arguments are reported per negotiated protocol version."""

import json
from collections.abc import AsyncGenerator
from typing import Annotated, Any

import httpx2
import pytest
import pytest_asyncio
from fastapi import FastAPI
from pydantic import BaseModel, Field

from fastapi_mcp_router import InMemorySessionStore, MCPError, MCPToolRegistry, create_mcp_router

_META_VERSION = "io.modelcontextprotocol/protocolVersion"
_META_CAPS = "io.modelcontextprotocol/clientCapabilities"
_STATELESS_VERSION = "2026-07-28"
_AUTH = {"X-API-Key": "test-key"}

_MISSING: dict[str, object] = {}
_WRONG_TYPE: dict[str, object] = {"count": "not-an-int", "label": "x"}


class _SchemaArgs(BaseModel):
    a: Annotated[str, Field(pattern=r"^[a-z]+$", max_length=5)]


@pytest_asyncio.fixture(name="args_client")
async def args_client_fixture() -> AsyncGenerator[httpx2.AsyncClient]:
    """Client for an app with typed, schema-declared and failing tools."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def typed(count: int, label: str) -> str:
        """Typed tool."""
        return f"{label}{count}"

    @registry.tool(input_schema=_SchemaArgs)
    async def schema_tool(a: str) -> str:
        """Tool with an explicit input schema."""
        return a

    @registry.tool()
    async def raises_invalid_params() -> str:
        """Raise a protocol error from the body."""
        raise MCPError(code=-32602, message="body says invalid")

    @registry.tool()
    async def raises_type_error() -> str:
        """Raise a TypeError mentioning an argument from the body."""
        raise TypeError("bad argument inside the body")

    app = FastAPI()
    app.include_router(create_mcp_router(registry, session_store=InMemorySessionStore()), prefix="/mcp")
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def _call(
    client: httpx2.AsyncClient,
    version: str,
    name: str,
    arguments: dict[str, object],
    *,
    accept: str = "application/json",
) -> httpx2.Response:
    if version == _STATELESS_VERSION:
        params: dict[str, object] = {
            "_meta": {_META_VERSION: version, _META_CAPS: {}},
            "name": name,
            "arguments": arguments,
        }
        headers = {
            "MCP-Protocol-Version": version,
            "Mcp-Method": "tools/call",
            "Mcp-Name": name,
            **_AUTH,
            "Accept": accept,
        }
    else:
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": version}}
        init_response = await client.post(
            "/mcp", json=init, headers={**_AUTH, "MCP-Protocol-Version": version, "Accept": "application/json"}
        )
        headers = {
            "MCP-Protocol-Version": version,
            "Mcp-Session-Id": init_response.headers["Mcp-Session-Id"],
            **_AUTH,
            "Accept": "application/json",
        }
        params = {"name": name, "arguments": arguments}
    body = {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": params}
    return await client.post("/mcp", json=body, headers=headers)


def _decode(response: httpx2.Response) -> dict[str, Any]:
    if response.headers["content-type"].startswith("text/event-stream"):
        frames = [json.loads(line[len("data: ") :]) for line in response.text.splitlines() if line.startswith("data: ")]
        return frames[-1]
    return response.json()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2025-03-26", "2025-06-18"])
@pytest.mark.parametrize("arguments", [_MISSING, _WRONG_TYPE], ids=["missing", "type-mismatch"])
async def test_invalid_arguments_are_protocol_error_on_older_versions(
    args_client: httpx2.AsyncClient, version: str, arguments: dict[str, object]
) -> None:
    body = _decode(await _call(args_client, version, "typed", arguments))

    assert body["error"]["code"] == -32602
    assert "result" not in body


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [_MISSING, _WRONG_TYPE], ids=["missing", "type-mismatch"])
async def test_invalid_arguments_are_tool_error_on_2025_11_25(
    args_client: httpx2.AsyncClient, arguments: dict[str, object]
) -> None:
    body = _decode(await _call(args_client, "2025-11-25", "typed", arguments))

    assert body["result"]["isError"] is True
    assert body["result"]["content"][0]["text"].startswith("Invalid arguments: ")
    assert "structuredContent" not in body["result"]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("accept", ["application/json", "text/event-stream"], ids=["json", "sse"])
@pytest.mark.parametrize("arguments", [_MISSING, _WRONG_TYPE], ids=["missing", "type-mismatch"])
async def test_invalid_arguments_are_tool_error_on_stateless_version(
    args_client: httpx2.AsyncClient, accept: str, arguments: dict[str, object]
) -> None:
    response = await _call(args_client, _STATELESS_VERSION, "typed", arguments, accept=accept)
    result = _decode(response)["result"]

    assert response.status_code == 200
    assert result["isError"] is True
    assert result["resultType"] == "complete"
    assert result["content"][0]["text"].startswith("Invalid arguments: ")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_body_raised_invalid_params_stays_protocol_error(args_client: httpx2.AsyncClient) -> None:
    body = _decode(await _call(args_client, "2025-11-25", "raises_invalid_params", {}))

    assert body["error"]["code"] == -32602
    assert "result" not in body


@pytest.mark.integration
@pytest.mark.asyncio
async def test_input_schema_tool_missing_argument_is_tool_error(args_client: httpx2.AsyncClient) -> None:
    body = _decode(await _call(args_client, "2025-11-25", "schema_tool", {}))

    assert body["result"]["isError"] is True


@pytest.mark.integration
@pytest.mark.asyncio
async def test_input_schema_model_violation_is_tool_error_on_2025_11_25(args_client: httpx2.AsyncClient) -> None:
    body = _decode(await _call(args_client, "2025-11-25", "schema_tool", {"a": "BAD"}))

    assert body["result"]["isError"] is True
    assert body["result"]["content"][0]["text"].startswith("Invalid arguments: ")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_input_schema_model_violation_is_jsonrpc_error_on_2025_06_18(args_client: httpx2.AsyncClient) -> None:
    body = _decode(await _call(args_client, "2025-06-18", "schema_tool", {"a": "toolongvalue"}))

    assert body["error"]["code"] == -32602
    assert "result" not in body


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2025-11-25", _STATELESS_VERSION])
async def test_body_type_error_is_internal_error_not_invalid_params(
    args_client: httpx2.AsyncClient, version: str
) -> None:
    body = _decode(await _call(args_client, version, "raises_type_error", {}))

    assert body["error"]["code"] == -32603
    assert "result" not in body


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("version", "accept"),
    [
        ("2025-11-25", "application/json"),
        (_STATELESS_VERSION, "application/json"),
        (_STATELESS_VERSION, "text/event-stream"),
    ],
    ids=["2025-11-25-json", "stateless-json", "stateless-sse"],
)
async def test_unknown_tool_is_protocol_error_invalid_params(
    args_client: httpx2.AsyncClient, version: str, accept: str
) -> None:
    body = _decode(await _call(args_client, version, "does_not_exist", {}, accept=accept))

    assert body["error"]["code"] == -32602
    assert "result" not in body
