"""Tests for ToolContext: unbound behavior, level validation, and bound delegation."""

from typing import Any

import pytest

from fastapi_mcp_router import InMemorySessionStore, MCPError, ToolContext
from fastapi_mcp_router.session import MCPLoggingHandler


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unbound_progress_and_log_are_noops() -> None:
    ctx = ToolContext()

    await ctx.report_progress(1, 2, "half")
    await ctx.log("info", "hello")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unbound_sample_raises_32601() -> None:
    ctx = ToolContext()

    with pytest.raises(MCPError) as exc_info:
        await ctx.sample([], max_tokens=10)

    assert exc_info.value.code == -32601
    assert "Sampling requires stateful mode" in exc_info.value.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_unbound_elicit_raises_32601() -> None:
    ctx = ToolContext()

    with pytest.raises(MCPError) as exc_info:
        await ctx.elicit("name?", {"type": "object"})

    assert exc_info.value.code == -32601
    assert "Elicitation requires stateful mode" in exc_info.value.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_invalid_log_level_raises_32602_unbound() -> None:
    ctx = ToolContext()

    with pytest.raises(MCPError) as exc_info:
        await ctx.log("loud", "x")

    assert exc_info.value.code == -32602


@pytest.mark.unit
@pytest.mark.asyncio
async def test_invalid_log_level_raises_32602_bound() -> None:
    calls: list[tuple] = []

    async def log(level: str, data: object, logger: str | None) -> None:
        calls.append((level, data, logger))

    ctx = ToolContext(log=log)

    with pytest.raises(MCPError) as exc_info:
        await ctx.log("loud", "x")

    assert exc_info.value.code == -32602
    assert calls == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_bound_operations_delegate() -> None:
    seen: dict[str, Any] = {}
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}

    async def progress(current: int, total: int, message: str | None) -> None:
        seen["progress"] = (current, total, message)

    async def log(level: str, data: object, logger: str | None) -> None:
        seen["log"] = (level, data, logger)

    async def sample(messages: list[dict], **kwargs: object) -> dict:
        seen["sample"] = (messages, kwargs)
        return {"model": "m"}

    async def elicit(message: str, requested_schema: dict) -> dict:
        seen["elicit"] = (message, requested_schema)
        return {"action": "accept", "content": {"a": "b"}}

    ctx = ToolContext(progress=progress, log=log, sample=sample, elicit=elicit)

    await ctx.report_progress(1, 2)
    await ctx.log("INFO", "d", "lg")
    result = await ctx.sample([{"role": "user"}], max_tokens=5)
    answer = await ctx.elicit("q", schema)

    assert seen["progress"] == (1, 2, None)
    assert seen["log"] == ("info", "d", "lg")
    assert result == {"model": "m"}
    assert seen["sample"][1]["max_tokens"] == 5
    assert answer["action"] == "accept"
    assert seen["elicit"][1] is schema


@pytest.mark.unit
@pytest.mark.asyncio
async def test_invalid_log_level_error_matches_between_context_and_handler() -> None:
    handler = MCPLoggingHandler(InMemorySessionStore())

    with pytest.raises(MCPError) as ctx_exc:
        await ToolContext().log("LOUD", "data")
    with pytest.raises(MCPError) as handler_exc:
        handler.set_level("sid", "LOUD")

    assert ctx_exc.value.code == -32602
    assert handler_exc.value.code == -32602
    assert ctx_exc.value.message == handler_exc.value.message
