"""Integration tests for the POST request body size limit."""

import json
from collections.abc import AsyncIterator
from typing import cast

import httpx2
import pytest
from fastapi import FastAPI, Request

from fastapi_mcp_router import MCPRouter, create_mcp_router
from fastapi_mcp_router.registry import MCPToolRegistry

_LIMIT = 1024
_MIB = 1024 * 1024
_PING = {"jsonrpc": "2.0", "id": 1, "method": "ping"}


async def _validate_auth(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
    """Accept one fixed API key."""
    return api_key == "valid-key"


def _padded(size: int) -> bytes:
    """Build a JSON-RPC ping body of exactly ``size`` bytes."""
    base = len(json.dumps({**_PING, "pad": ""}, separators=(",", ":")))
    return json.dumps({**_PING, "pad": "x" * (size - base)}, separators=(",", ":")).encode()


def _build_app(
    registry: MCPToolRegistry | None = None,
    *,
    auth: bool = False,
    limit: int | str | None = "default",
) -> FastAPI:
    """Mount a router at /mcp; ``limit`` "default" keeps the library default."""
    tools = registry or MCPToolRegistry()
    validator = _validate_auth if auth else None
    if limit == "default":
        router = create_mcp_router(tools, auth_validator=validator)
    else:
        router = create_mcp_router(tools, auth_validator=validator, max_body_bytes=cast(int | None, limit))
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    return app


async def _post(
    app: FastAPI, content: bytes | AsyncIterator[bytes], headers: dict[str, str] | None = None
) -> httpx2.Response:
    """POST raw content to /mcp."""
    sent = {"Content-Type": "application/json", "X-API-Key": "valid-key", **(headers or {})}
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post("/mcp", content=content, headers=sent)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_over_limit_content_length_returns_413_without_calling_tool() -> None:
    """An oversized Content-Length gets a 413 JSON-RPC error and the tool never runs."""
    registry = MCPToolRegistry()
    calls: list[str] = []

    @registry.tool()
    async def probe() -> str:
        """Record a call."""
        calls.append("called")
        return "ok"

    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "probe", "arguments": {}, "pad": "x" * _LIMIT},
        }
    ).encode()
    response = await _post(_build_app(registry, limit=_LIMIT), body)

    assert response.status_code == 413
    assert response.json()["error"]["code"] == -32600
    assert response.json()["id"] is None
    assert calls == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_body_at_limit_returns_200() -> None:
    """A body exactly at the limit is accepted."""
    response = await _post(_build_app(limit=_LIMIT), _padded(_LIMIT))

    assert response.status_code == 200


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_chunked_over_limit_returns_413_and_stops_reading() -> None:
    """A chunked body without Content-Length stops being read once it passes the limit."""
    sent = 0

    async def chunks() -> AsyncIterator[bytes]:
        nonlocal sent
        for _ in range(100):
            sent += 1
            yield b"x" * 256

    response = await _post(_build_app(limit=_LIMIT), chunks())

    assert response.status_code == 413
    assert sent < 100


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_unauthenticated_oversized_returns_401() -> None:
    """Authentication is checked before the body size."""
    app = _build_app(auth=True, limit=_LIMIT)

    response = await _post(app, b"x" * (_LIMIT + 1), {"X-API-Key": "bad-key"})

    assert response.status_code == 401


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_disallowed_origin_oversized_returns_403() -> None:
    """The Origin check is made before the body size."""
    app = _build_app(limit=_LIMIT)

    response = await _post(app, b"x" * (_LIMIT + 1), {"Origin": "https://evil.example.com"})

    assert response.status_code == 403


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_default_limit_rejects_4_mib_plus_one_byte() -> None:
    """The default limit is 4 MiB."""
    response = await _post(_build_app(), b"x" * (4 * _MIB + 1))

    assert response.status_code == 413


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_limit_none_accepts_5_mib() -> None:
    """None disables the limit."""
    response = await _post(_build_app(limit=None), _padded(5 * _MIB))

    assert response.status_code == 200


@pytest.mark.unit
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "1"])
@pytest.mark.parametrize("use_class", [False, True])
def test_create_router_rejects_invalid_max_body_bytes(value: object, use_class: bool) -> None:
    """A non-positive, bool, or non-int limit raises ValueError on both entry points."""
    with pytest.raises(ValueError, match="max_body_bytes must be a positive int or None"):
        if use_class:
            MCPRouter(max_body_bytes=cast(int, value))
        else:
            create_mcp_router(MCPToolRegistry(), max_body_bytes=cast(int, value))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tool_handler_request_body_equals_posted_bytes() -> None:
    """A handler that takes Request can still read the same body bytes."""
    registry = MCPToolRegistry()
    seen: list[bytes] = []

    @registry.tool(input_schema={"type": "object", "properties": {}})
    async def echo(request: Request) -> str:
        """Capture the body."""
        seen.append(await request.body())
        return "ok"

    body = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "echo", "arguments": {}}}
    ).encode()
    response = await _post(_build_app(registry), body, {"MCP-Protocol-Version": "2025-06-18"})

    assert response.status_code == 200
    assert seen == [body]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_huge_digit_content_length_returns_413() -> None:
    """A Content-Length with thousands of digits is over the limit, not a server error."""
    transport = httpx2.ASGITransport(app=_build_app(limit=_LIMIT), raise_app_exceptions=False)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/mcp",
            content=b"{}",
            headers={"Content-Type": "application/json", "X-API-Key": "valid-key", "Content-Length": "9" * 5000},
        )

    assert response.status_code == 413


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_stateless_over_limit_returns_413_not_validation_400() -> None:
    """An oversized 2026-07-28 request gets 413 with -32600 before header validation."""
    headers = {"MCP-Protocol-Version": "2026-07-28", "Mcp-Method": "ping"}

    response = await _post(_build_app(limit=_LIMIT), b"x" * (_LIMIT + 1), headers)

    assert response.status_code == 413
    assert response.json()["error"]["code"] == -32600


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_non_numeric_content_length_falls_back_to_stream_check() -> None:
    """A non-numeric Content-Length skips the header fast path and the streamed size still rejects."""
    transport = httpx2.ASGITransport(app=_build_app(limit=_LIMIT))
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/mcp",
            content=b"x" * (_LIMIT + 1),
            headers={"Content-Type": "application/json", "X-API-Key": "valid-key", "Content-Length": "abc"},
        )

    assert response.status_code == 413


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_declared_large_content_length_with_tiny_body_returns_413() -> None:
    """The declared Content-Length alone triggers the 413 without reading the body."""
    response = await _post(_build_app(limit=_LIMIT), b"{}", {"Content-Length": str(_LIMIT + 1)})

    assert response.status_code == 413


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_over_limit_through_mcp_router_returns_413() -> None:
    """MCPRouter enforces max_body_bytes like create_mcp_router."""
    app = FastAPI()
    app.include_router(MCPRouter(max_body_bytes=_LIMIT), prefix="/mcp")

    response = await _post(app, b"x" * (_LIMIT + 1))

    assert response.status_code == 413
