"""Tests for async generator tool support (streaming tool results).

Covers AC-13, AC-15, AC-85, AC-91, EC-9, EC-10 (stateless mode).

Generator tools return AsyncGenerator[dict, None]. In stateless mode the
router collects all yielded dicts into a single JSON-RPC response. Stateful
POST collection is covered in test_stateful_post_generator.py.
"""

import json
from collections.abc import AsyncGenerator

import httpx2
import pytest

from fastapi_mcp_router import MCPRouter
from tests.conftest import mount_mcp

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_API_KEY_HEADERS = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}


# ---------------------------------------------------------------------------
# AC-13: Stateless mode collects all dicts into single JSON-RPC response
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateless_generator_tool_collects_all_dicts() -> None:
    """AC-13: Stateless POST tools/call returns all yielded dicts in a single response."""
    mcp = MCPRouter()

    @mcp.tool()
    async def multi_yield() -> AsyncGenerator[dict]:
        """Yield three result dicts."""
        yield {"step": 1, "value": "a"}
        yield {"step": 2, "value": "b"}
        yield {"step": 3, "value": "c"}

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "multi_yield", "arguments": {}},
            },
            headers=_API_KEY_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body, f"Expected result key, got: {body}"
    content = body["result"]["content"]
    # Collected list is serialised as JSON in a single text content item
    collected = json.loads(content[0]["text"])
    assert collected == [
        {"step": 1, "value": "a"},
        {"step": 2, "value": "b"},
        {"step": 3, "value": "c"},
    ]


# ---------------------------------------------------------------------------
# AC-91: Empty generator yields empty content list
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_empty_generator_returns_empty_content() -> None:
    """AC-91: Generator that yields nothing produces content list with empty JSON array."""
    mcp = MCPRouter()

    @mcp.tool()
    async def empty_gen() -> AsyncGenerator[dict]:
        """Yield nothing."""
        return
        yield  # make it an async generator

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "empty_gen", "arguments": {}},
            },
            headers=_API_KEY_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    assert "isError" not in body.get("result", {})
    collected = json.loads(body["result"]["content"][0]["text"])
    assert collected == []


# ---------------------------------------------------------------------------
# AC-15 / AC-85 / EC-10: Generator exception → ToolError (isError: true)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("yield_first", [True, False])
async def test_generator_exception_produces_tool_error(yield_first: bool) -> None:
    """AC-15/AC-85/EC-10: Generator raising mid-stream or before its first yield produces isError: true."""
    mcp = MCPRouter()

    @mcp.tool()
    async def failing_gen() -> AsyncGenerator[dict]:
        """Raise mid-stream, or before yielding anything."""
        if yield_first:
            yield {"ok": True}
        raise ValueError("mid-stream failure")

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "failing_gen", "arguments": {}},
            },
            headers=_API_KEY_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    assert body["result"].get("isError") is True
    error_text = body["result"]["content"][0]["text"]
    assert error_text == "Generator raised an exception"
    assert "mid-stream failure" not in error_text


# ---------------------------------------------------------------------------
# EC-9: Generator yields non-dict → ToolError (isError: true)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_generator_non_dict_yield_produces_tool_error() -> None:
    """EC-9: Generator yielding a non-dict value produces isError: true."""
    mcp = MCPRouter()

    # The router enforces non-dict yields at runtime during collection.
    @mcp.tool()
    async def bad_yield_gen() -> AsyncGenerator[dict]:  # type: ignore[return]
        """Yield a string instead of a dict."""
        yield "not a dict"  # ty: ignore[invalid-yield]

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "bad_yield_gen", "arguments": {}},
            },
            headers=_API_KEY_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    assert body["result"].get("isError") is True
    error_text = body["result"]["content"][0]["text"]
    assert "non-dict" in error_text.lower() or "str" in error_text.lower()
