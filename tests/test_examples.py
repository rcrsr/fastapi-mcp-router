"""Tests that the shipped examples and the quickstart flow run against the current code.

Covers examples/server.py (legacy stateful), examples/stateless_input.py (2026-07-28
multi round-trip input), examples/tasks.py (tasks extension), and the quickstart's
minimal server with its curl requests.
"""

import asyncio
from typing import Any

import httpx2
import pytest
from fastapi import FastAPI

from examples.server import app as server_app
from examples.stateless_input import app as stateless_input_app
from examples.tasks import app as tasks_app
from fastapi_mcp_router import TASKS_EXTENSION, MCPRouter

STATELESS = "2026-07-28"
LEGACY = "2025-06-18"
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPS = "io.modelcontextprotocol/clientCapabilities"
API_KEY = "demo"


def _client(app: FastAPI) -> httpx2.AsyncClient:
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test")


async def _stateless(
    client: httpx2.AsyncClient, method: str, name: str, params: dict[str, Any], caps: dict[str, object]
) -> dict[str, Any]:
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": method,
        "params": {**params, "_meta": {META_VERSION: STATELESS, META_CAPS: caps}},
    }
    headers = {"MCP-Protocol-Version": STATELESS, "Mcp-Method": method, "Mcp-Name": name, "X-API-Key": API_KEY}
    response = await client.post("/mcp", json=body, headers=headers)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert "error" not in payload, payload
    return payload["result"]


async def _legacy(client: httpx2.AsyncClient, method: str, params: dict[str, Any]) -> httpx2.Response:
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    headers = {"MCP-Protocol-Version": LEGACY, "X-API-Key": API_KEY}
    return await client.post("/mcp", json=body, headers=headers)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_call_stateless_input_example_round_trip() -> None:
    caps: dict[str, object] = {"elicitation": {}}
    params: dict[str, Any] = {"name": "greet", "arguments": {}}
    async with _client(stateless_input_app) as client:
        first = await _stateless(client, "tools/call", "greet", params, caps)
        assert first["resultType"] == "input_required"
        assert list(first["inputRequests"]) == ["user_name"]
        retry = {
            **params,
            "inputResponses": {"user_name": {"action": "accept", "content": {"name": "Ada"}}},
            "requestState": first["requestState"],
        }
        second = await _stateless(client, "tools/call", "greet", retry, caps)
    assert second["content"] == [{"type": "text", "text": "Hello, Ada!"}]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_call_tasks_example_completes_task() -> None:
    caps: dict[str, object] = {"extensions": {TASKS_EXTENSION: {}}}
    params: dict[str, Any] = {"name": "build_report", "arguments": {"topic": "Q3", "seconds": 0}}
    async with _client(tasks_app) as client:
        started = await _stateless(client, "tools/call", "build_report", params, caps)
        assert started["resultType"] == "task"
        task_id = started["taskId"]
        status: dict[str, Any] = {}
        for _ in range(50):
            status = await _stateless(client, "tasks/get", task_id, {"taskId": task_id}, caps)
            if status["status"] == "completed":
                break
            await asyncio.sleep(0.02)
    assert status["status"] == "completed"
    assert status["result"]["content"] == [{"type": "text", "text": "Report on Q3"}]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_call_server_example_echo_in_session() -> None:
    init_params = {"protocolVersion": LEGACY, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}
    async with _client(server_app) as client:
        init = await _legacy(client, "initialize", init_params)
        session_id = init.headers["mcp-session-id"]
        body = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "echo", "arguments": {"message": "hi"}},
        }
        headers = {"MCP-Protocol-Version": LEGACY, "Mcp-Session-Id": session_id, "X-API-Key": API_KEY}
        response = await client.post("/mcp", json=body, headers=headers)
    assert response.json()["result"]["content"] == [{"type": "text", "text": "Echo: hi"}]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_call_quickstart_minimal_server_with_api_key() -> None:
    app = FastAPI()
    mcp = MCPRouter()

    @mcp.tool()
    async def greet(name: str) -> str:
        """Greet a user by name."""
        return f"Hello, {name}!"

    app.include_router(mcp, prefix="/mcp")
    init_params = {"protocolVersion": LEGACY, "clientInfo": {"name": "curl-test", "version": "1.0"}, "capabilities": {}}
    async with _client(app) as client:
        init = await _legacy(client, "initialize", init_params)
        call = await _legacy(client, "tools/call", {"name": "greet", "arguments": {"name": "World"}})
    assert init.status_code == 200
    assert call.json()["result"]["content"] == [{"type": "text", "text": "Hello, World!"}]
