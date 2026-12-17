"""Integration tests for stateful POST generator collection constraint.

Covers AC-7, AC-8, AC-9, EC-4 from the Phase 2 specification (IR-3).

In stateful POST mode (`sessions=SessionConfig(...)` provided + Mcp-Session-Id header),
generator tools must have all yielded items collected into the POST response
body as a JSON array. Non-generator tools follow the existing code path.
"""

import json
from collections.abc import AsyncGenerator
from typing import Annotated

import httpx2
import pytest
from fastapi import Depends

from fastapi_mcp_router import AuthConfig, InMemorySessionStore, MCPError, MCPRouter, SessionConfig
from tests.conftest import accept_test_key, mount_mcp

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_HEADERS = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}


def _make_router() -> MCPRouter:
    """Create a minimal stateful MCPRouter backed by InMemorySessionStore.

    Returns:
        MCPRouter with an API-key validator and no tools registered.
    """

    return MCPRouter(
        sessions=SessionConfig(store=InMemorySessionStore()),
        auth=AuthConfig(validator=accept_test_key),
    )


async def _initialize_session(client: httpx2.AsyncClient) -> str:
    """Send MCP initialize and return the Mcp-Session-Id header value.

    Args:
        client: AsyncClient configured for the stateful app.

    Returns:
        Session ID string from the Mcp-Session-Id response header.
    """
    resp = await client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "method": "initialize", "id": 1, "params": {}},
        headers=_HEADERS,
    )
    assert resp.status_code == 200, f"initialize failed: {resp.text}"
    session_id = resp.headers.get("mcp-session-id")
    assert session_id, "initialize response missing Mcp-Session-Id header"
    return session_id


async def _call_tool(
    client: httpx2.AsyncClient,
    session_id: str,
    tool_name: str,
    arguments: dict,
) -> dict:
    """Send a tools/call request in stateful mode and return the parsed JSON body.

    Args:
        client: AsyncClient configured for the stateful app.
        session_id: Active session identifier from initialize.
        tool_name: Name of the tool to invoke.
        arguments: Tool argument dict.

    Returns:
        Parsed JSON response body as a dict.
    """
    resp = await client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": arguments},
        },
        headers={**_HEADERS, "Mcp-Session-Id": session_id},
    )
    assert resp.status_code == 200, f"tools/call failed: {resp.text}"
    return resp.json()


# ---------------------------------------------------------------------------
# AC-7: generator tool stateful POST 3 items → 3-item list
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateful_post_generator_three_items_collected() -> None:
    """AC-7: Generator yielding 3 TextContent dicts in stateful POST → 3-item list in response."""
    mcp = _make_router()

    @mcp.tool()
    async def three_items() -> AsyncGenerator[dict]:
        """Yield three content dicts."""
        yield {"type": "text", "text": "first"}
        yield {"type": "text", "text": "second"}
        yield {"type": "text", "text": "third"}

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        body = await _call_tool(client, session_id, "three_items", {})

    assert "result" in body, f"Expected result key, got: {body}"
    content = body["result"]["content"]
    assert len(content) == 3
    assert content[0] == {"type": "text", "text": "first"}
    assert content[1] == {"type": "text", "text": "second"}
    assert content[2] == {"type": "text", "text": "third"}


# ---------------------------------------------------------------------------
# Generator tool stateful POST with 0 items returns one "[]" text block
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateful_post_generator_zero_items_returns_empty_list() -> None:
    """A generator yielding nothing in a stateful POST returns one text block holding the JSON array "[]"."""
    mcp = _make_router()

    @mcp.tool()
    async def empty_gen() -> AsyncGenerator[dict]:
        """Yield nothing."""
        return
        yield  # make this an async generator

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        body = await _call_tool(client, session_id, "empty_gen", {})

    assert "result" in body, f"Expected result key, got: {body}"
    result = body["result"]
    assert "isError" not in result, f"Unexpected isError in result: {result}"
    assert result["content"] == [{"type": "text", "text": "[]"}]


# ---------------------------------------------------------------------------
# AC-9: plain-value tool stateful POST → unchanged behavior
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateful_post_plain_value_tool_unchanged() -> None:
    """AC-9: Non-generator tool in stateful POST returns existing text-content format."""
    mcp = _make_router()

    @mcp.tool()
    async def plain_tool(value: str) -> dict:
        """Return a simple dict."""
        return {"echo": value}

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        body = await _call_tool(client, session_id, "plain_tool", {"value": "hello"})

    assert "result" in body, f"Expected result key, got: {body}"
    result = body["result"]
    assert "isError" not in result, f"Unexpected isError in result: {result}"
    content = result["content"]
    assert len(content) == 1
    assert content[0]["type"] == "text"
    assert json.loads(content[0]["text"]) == {"echo": "hello"}


# ---------------------------------------------------------------------------
# EC-4: generator raises mid-iteration → isError: true in POST response
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateful_post_generator_raises_mid_iteration_returns_is_error() -> None:
    """EC-4: Generator raising mid-iteration in stateful POST → isError: true response."""
    mcp = _make_router()

    @mcp.tool()
    async def crashing_gen() -> AsyncGenerator[dict]:
        """Yield one item then raise."""
        yield {"partial": True}
        raise ValueError("mid-iteration crash")

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        body = await _call_tool(client, session_id, "crashing_gen", {})

    assert "result" in body, f"Expected result key, got: {body}"
    result = body["result"]
    assert result.get("isError") is True, f"Expected isError: true, got: {result}"
    error_text = result["content"][0]["text"]
    assert error_text == "Generator raised an exception"
    assert "mid-iteration crash" not in error_text


# ---------------------------------------------------------------------------
# Session and sessionless modes return the same result for a generator tool
# ---------------------------------------------------------------------------

_YIELD_SHAPES = [
    pytest.param([{"a": 1}, {"b": [2, 3]}], id="plain_dicts"),
    pytest.param([{"type": "text", "text": "first"}, {"type": "text", "text": "second"}], id="typed_text_dicts"),
    pytest.param([], id="empty"),
    pytest.param([{"type": "text", "text": "typed"}, {"plain": True}], id="mixed_typed_and_plain"),
    pytest.param([{"type": "text", "text": "typed", "extra": 1}], id="typed_dict_extra_key"),
]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("items", _YIELD_SHAPES)
async def test_session_generator_result_equals_sessionless_result(items: list[dict]) -> None:
    """A generator tool yields the same JSON-RPC result with and without a session."""
    mcp = _make_router()

    @mcp.tool()
    async def gen() -> AsyncGenerator[dict]:
        """Yield the parametrized items."""
        for item in items:
            yield item

    session_app = mount_mcp(mcp)
    sessionless = MCPRouter()
    sessionless.tool()(gen)
    sessionless_app = mount_mcp(sessionless)

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=session_app), base_url="http://test") as client:
        session_id = await _initialize_session(client)
        session_body = await _call_tool(client, session_id, "gen", {})

    async with httpx2.AsyncClient(
        transport=httpx2.ASGITransport(app=sessionless_app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "gen", "arguments": {}}},
            headers=_HEADERS,
        )
        assert resp.status_code == 200, f"sessionless tools/call failed: {resp.text}"
        sessionless_body = resp.json()

    assert "result" in session_body, f"Expected result key, got: {session_body}"
    assert "result" in sessionless_body, f"Expected result key, got: {sessionless_body}"
    assert session_body["result"] == sessionless_body["result"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateful_post_generator_mcp_error_is_jsonrpc_error() -> None:
    """A generator tool raising MCPError returns that JSON-RPC error, not an isError result."""
    mcp = _make_router()

    @mcp.tool()
    async def mcp_error_gen() -> AsyncGenerator[dict]:
        """Raise a protocol error after one yield."""
        yield {"partial": True}
        raise MCPError(code=-32602, message="bad params from generator")

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        body = await _call_tool(client, session_id, "mcp_error_gen", {})

    assert "result" not in body, f"Expected no result, got: {body}"
    assert body["error"]["code"] == -32602
    assert body["error"]["message"] == "bad params from generator"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateful_post_generator_error_swallowed_by_dependency_is_jsonrpc_error() -> None:
    """A generator error that a yield dependency swallows returns -32603, not partial results."""
    mcp = _make_router()
    swallowed: list[str] = []

    async def swallowing() -> AsyncGenerator[str]:
        try:
            yield "res"
        except RuntimeError as e:
            swallowed.append(str(e))

    @mcp.tool()
    async def swallowed_gen(res: Annotated[str, Depends(swallowing)]) -> AsyncGenerator[dict]:
        """Raise after one yield while a dependency swallows the error."""
        yield {"partial": True}
        raise RuntimeError("boom")

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        session_id = await _initialize_session(client)
        body = await _call_tool(client, session_id, "swallowed_gen", {})

    assert "result" not in body, f"Expected no result, got: {body}"
    assert body["error"]["code"] == -32603
    assert body["error"]["message"] == "Tool execution failed"
    assert swallowed == ["boom"]
