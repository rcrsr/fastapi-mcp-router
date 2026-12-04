"""Unit tests for AsyncGenerator[dict] support in MCPToolRegistry.

Covers AC-11, AC-91, EC-9, EC-10 from the Phase 2 specification.
"""

import logging
import typing
from collections.abc import AsyncGenerator

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fastapi_mcp_router import MCPToolRegistry, ToolError, create_mcp_router

# AC-11: AsyncGenerator[dict] accepted as tool return type


@pytest.mark.unit
def test_register_async_generator_tool_sets_is_generator_true():
    """Registering an AsyncGenerator[dict] tool sets is_generator=True (AC-11)."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def gen_tool() -> AsyncGenerator[dict]:
        """A streaming tool."""
        yield {"step": 1}
        yield {"step": 2}

    tool_def = registry._tools["gen_tool"]
    assert tool_def.is_generator is True


@pytest.mark.unit
def test_register_typing_async_generator_tool_sets_is_generator_true():
    """typing.AsyncGenerator[dict] annotation also sets is_generator=True."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def gen_tool() -> typing.AsyncGenerator[dict, None]:
        """A streaming tool using typing alias."""
        yield {"n": 0}

    tool_def = registry._tools["gen_tool"]
    assert tool_def.is_generator is True


# AC-14: dict-returning tools are completely unaffected


@pytest.mark.unit
def test_register_dict_tool_is_generator_false():
    """dict-returning tool has is_generator=False (AC-14)."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def plain_tool() -> dict:
        return {"ok": True}

    tool_def = registry._tools["plain_tool"]
    assert tool_def.is_generator is False


# AC-91: Empty generator returns empty list


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_empty_generator_returns_empty_list():
    """Empty AsyncGenerator yields empty content list (AC-91)."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def empty_gen() -> AsyncGenerator[dict]:
        """Empty generator."""
        return
        yield  # pragma: no cover

    result = await registry.call_tool("empty_gen", {})
    assert result == []


# Happy-path: generator yields multiple dicts -> collected list


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_generator_tool_collects_all_yields():
    """Generator tool collects all yielded dicts into a list."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def multi_gen(count: int) -> AsyncGenerator[dict]:
        """Yields count dicts."""
        for i in range(count):
            yield {"index": i}

    result = await registry.call_tool("multi_gen", {"count": 3})
    assert result == [{"index": 0}, {"index": 1}, {"index": 2}]


# EC-9: Generator yields non-dict -> ToolError


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_generator_non_dict_yield_raises_tool_error():
    """Generator that yields a non-dict raises ToolError (EC-9)."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def bad_yield() -> AsyncGenerator[dict]:
        """Yields a string instead of dict."""
        yield "not a dict"  # type: ignore[misc]

    with pytest.raises(ToolError) as exc_info:
        await registry.call_tool("bad_yield", {})

    assert "non-dict" in exc_info.value.message
    assert "str" in exc_info.value.message


# EC-10: Generator raises exception -> ToolError


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_generator_exception_raises_tool_error(caplog):
    """Generator that raises mid-iteration produces ToolError (EC-10)."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def exploding_gen() -> AsyncGenerator[dict]:
        """Yields one item then raises."""
        yield {"first": True}
        raise ValueError("mid-stream failure")

    with (
        caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.registry"),
        pytest.raises(ToolError) as exc_info,
    ):
        await registry.call_tool("exploding_gen", {})

    assert exc_info.value.message == "Generator raised an exception"
    assert "mid-stream failure" not in exc_info.value.message
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert str(exc_info.value.__cause__) == "mid-stream failure"
    logged = [r for r in caplog.records if r.name == "fastapi_mcp_router.registry" and r.exc_info]
    assert logged
    assert "exploding_gen" in logged[0].getMessage()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_generator_immediate_exception_raises_tool_error(caplog):
    """Generator that raises before any yield produces ToolError (EC-10)."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def fail_immediately() -> AsyncGenerator[dict]:
        """Raises before yielding anything."""
        raise RuntimeError("startup error")
        yield  # pragma: no cover

    with (
        caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.registry"),
        pytest.raises(ToolError) as exc_info,
    ):
        await registry.call_tool("fail_immediately", {})

    assert exc_info.value.message == "Generator raised an exception"
    assert "startup error" not in exc_info.value.message
    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert str(exc_info.value.__cause__) == "startup error"
    logged = [r for r in caplog.records if r.name == "fastapi_mcp_router.registry" and r.exc_info]
    assert logged


@pytest.mark.integration
def test_tools_call_generator_exception_hides_secret_from_response():
    """A generator exception message never reaches the tools/call response."""
    registry = MCPToolRegistry()
    secret = "s3cr3t-db-password"

    @registry.tool()
    async def leaky_gen() -> AsyncGenerator[dict]:
        """Raises with a secret in the message."""
        yield {"first": True}
        raise RuntimeError(secret)

    app = FastAPI()
    app.include_router(create_mcp_router(registry), prefix="/mcp")
    client = TestClient(app)

    resp = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "method": "tools/call",
            "params": {"name": "leaky_gen", "arguments": {}},
            "id": 1,
        },
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
    )

    result = resp.json()["result"]
    assert result["isError"] is True
    assert result["content"][0]["text"] == "Generator raised an exception"
    assert secret not in resp.text
