"""Tests that tool_filter also guards tools/call, not just tools/list."""

import json
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Annotated, Any

import httpx2
import pytest
import pytest_asyncio
from fastapi import FastAPI, Request
from pydantic import Field

from fastapi_mcp_router import InMemorySessionStore, MCPError, MCPToolRegistry, create_mcp_router
from fastapi_mcp_router.methods import handle_tools_call

BEARER = {"Authorization": "Bearer tok"}
API_KEY = {"X-API-Key": "key"}
STATELESS_VERSION = "2026-07-28"
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPS = "io.modelcontextprotocol/clientCapabilities"


@dataclass
class _Transport:
    name: str
    stateless: bool
    store: bool
    sse: bool
    extra_headers: dict[str, str] = field(default_factory=dict)


TRANSPORTS = [
    _Transport("legacy_json_no_store", stateless=False, store=False, sse=False),
    _Transport("legacy_json_store", stateless=False, store=True, sse=False),
    _Transport("legacy_sse", stateless=False, store=True, sse=True),
    _Transport("stateless_json", stateless=True, store=False, sse=False),
    _Transport("stateless_sse", stateless=True, store=False, sse=True),
]


@dataclass
class _Fixture:
    calls: list[str]
    registry: MCPToolRegistry


@pytest.fixture(name="counter")
def counter_fixture() -> _Fixture:
    calls: list[str] = []
    registry = MCPToolRegistry()

    @registry.tool()
    async def visible() -> str:
        """Always listed."""
        return "visible"

    @registry.tool()
    async def hidden(region: Annotated[str, Field(json_schema_extra={"x-mcp-header": "Region"})] = "") -> str:
        """Hidden from bearer callers."""
        calls.append(region)
        return "hidden-ok"

    return _Fixture(calls=calls, registry=registry)


def _is_bearer(request: Request) -> bool:
    return request.headers.get("authorization", "").lower().startswith("bearer ")


def _bearer_filter(is_async: bool) -> Callable[[Request], list[str] | Awaitable[list[str] | None] | None]:
    """Build a tool filter hiding ``hidden`` from bearer callers, sync or async."""
    if is_async:

        async def async_filter(request: Request) -> list[str] | None:
            return ["hidden"] if _is_bearer(request) else None

        return async_filter

    def sync_filter(request: Request) -> list[str] | None:
        return ["hidden"] if _is_bearer(request) else None

    return sync_filter


def _raising_filter(
    exc: Exception, is_async: bool
) -> Callable[[Request], list[str] | Awaitable[list[str] | None] | None]:
    """Build a tool filter that raises ``exc`` on every request, sync or async."""
    if is_async:

        async def async_filter(request: Request) -> list[str] | None:
            raise exc

        return async_filter

    def sync_filter(request: Request) -> list[str] | None:
        raise exc

    return sync_filter


def _build_app(counter: _Fixture, transport: _Transport, is_async: bool = False) -> FastAPI:
    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return api_key is not None or bearer_token is not None

    tool_filter = _bearer_filter(is_async)

    app = FastAPI()
    router = create_mcp_router(
        counter.registry,
        auth_validator=auth_validator,
        tool_filter=tool_filter,
        session_store=InMemorySessionStore() if transport.store else None,
    )
    app.include_router(router, prefix="/mcp")
    return app


@pytest_asyncio.fixture(name="client_for")
async def client_for_fixture(counter: _Fixture) -> AsyncIterator[Callable[..., httpx2.AsyncClient]]:
    clients: list[httpx2.AsyncClient] = []

    def make(transport: _Transport, is_async: bool = False) -> httpx2.AsyncClient:
        client = httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=_build_app(counter, transport, is_async)), base_url="http://test"
        )
        clients.append(client)
        return client

    yield make
    for client in clients:
        await client.aclose()


def _call_request(
    transport: _Transport,
    auth: dict[str, str],
    name: str | None = None,
    arguments: object = None,
    region: str | None = None,
    *,
    method: str = "tools/call",
) -> tuple[dict[str, str], dict[str, object]]:
    params: dict[str, object] = {}
    if method == "tools/call":
        params["name"] = name
        if arguments is not None:
            params["arguments"] = arguments
    headers = {**auth, "Accept": "text/event-stream, application/json" if transport.sse else "application/json"}
    if transport.stateless:
        params["_meta"] = {META_VERSION: STATELESS_VERSION, META_CAPS: {}}
        headers.update({"MCP-Protocol-Version": STATELESS_VERSION, "Mcp-Method": method})
        if method == "tools/call":
            headers["Mcp-Name"] = str(name)
            if region is not None:
                headers["Mcp-Param-Region"] = region
    body = {"jsonrpc": "2.0", "id": 7, "method": method, "params": params}
    return headers, body


def _decode(response: httpx2.Response) -> dict[str, Any]:
    if response.headers["content-type"].startswith("text/event-stream"):
        frames = [json.loads(line[len("data: ") :]) for line in response.text.splitlines() if line.startswith("data: ")]
        return frames[-1]
    return response.json()


async def _call(
    client: httpx2.AsyncClient,
    transport: _Transport,
    auth: dict[str, str],
    name: str | None = None,
    arguments: object = None,
    region: str | None = None,
    *,
    method: str = "tools/call",
) -> tuple[int, dict[str, Any]]:
    headers, body = _call_request(transport, auth, name, arguments, region, method=method)
    if transport.store:
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}
        init_response = await client.post("/mcp", json=init, headers={**auth, "Accept": "application/json"})
        headers["Mcp-Session-Id"] = init_response.headers["Mcp-Session-Id"]
    response = await client.post("/mcp", json=body, headers=headers)
    return response.status_code, _decode(response)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync_filter", "async_filter"])
@pytest.mark.parametrize("transport", TRANSPORTS, ids=lambda t: t.name)
async def test_bearer_call_to_excluded_tool_matches_unknown_tool(
    transport: _Transport, is_async: bool, counter: _Fixture, client_for: Callable[..., httpx2.AsyncClient]
) -> None:
    client = client_for(transport, is_async)
    region = "eu" if transport.stateless else None

    hidden_status, hidden = await _call(client, transport, BEARER, "hidden", {"region": "eu"}, region)
    missing_status, missing = await _call(client, transport, BEARER, "nonexistent", {"region": "eu"})

    assert hidden_status == missing_status
    assert hidden["error"] == {"code": -32602, "message": "Tool not found: hidden"}
    assert missing["error"] == {"code": -32602, "message": "Tool not found: nonexistent"}
    assert counter.calls == []


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS, ids=lambda t: t.name)
async def test_api_key_call_to_filtered_tool_succeeds(
    transport: _Transport, counter: _Fixture, client_for: Callable[..., httpx2.AsyncClient]
) -> None:
    client = client_for(transport)
    region = "eu" if transport.stateless else None

    status, body = await _call(client, transport, API_KEY, "hidden", {"region": "eu"}, region)

    assert status == 200
    assert "error" not in body
    assert counter.calls == ["eu"]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("transport", TRANSPORTS, ids=lambda t: t.name)
async def test_excluded_tool_with_non_object_arguments_matches_unknown_tool(
    transport: _Transport, counter: _Fixture, client_for: Callable[..., httpx2.AsyncClient]
) -> None:
    client = client_for(transport)

    hidden_status, hidden = await _call(client, transport, BEARER, "hidden", "x")
    missing_status, missing = await _call(client, transport, BEARER, "nonexistent", "x")

    assert hidden_status == missing_status
    assert hidden["error"] == missing["error"]
    assert hidden["error"] == {"code": -32602, "message": "Invalid arguments: must be an object"}
    assert counter.calls == []


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync_filter", "async_filter"])
async def test_bearer_tools_list_still_hides_excluded_tool(
    is_async: bool, counter: _Fixture, client_for: Callable[..., httpx2.AsyncClient]
) -> None:
    transport = TRANSPORTS[0]
    client = client_for(transport, is_async)
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}

    response = await client.post("/mcp", json=body, headers=BEARER)

    names = [t["name"] for t in response.json()["result"]["tools"]]
    assert names == ["visible"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateless_missing_param_header_differs_by_caller(
    counter: _Fixture, client_for: Callable[..., httpx2.AsyncClient]
) -> None:
    transport = TRANSPORTS[3]
    client = client_for(transport)

    bearer_status, bearer = await _call(client, transport, BEARER, "hidden", {"region": "eu"})
    key_status, key = await _call(client, transport, API_KEY, "hidden", {"region": "eu"})

    assert bearer_status == 200
    assert bearer["error"]["code"] == -32602
    assert key_status == 400
    assert key["error"]["code"] == -32020
    assert counter.calls == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_handle_tools_call_rejects_excluded_tool_without_invoking_handler(counter: _Fixture) -> None:
    from fastapi import BackgroundTasks, Request

    from fastapi_mcp_router import MCPError

    request = Request({"type": "http", "headers": []})

    with pytest.raises(MCPError) as exc_info:
        await handle_tools_call(
            counter.registry,
            {"name": "hidden", "arguments": {}},
            request,
            BackgroundTasks(),
            excluded_tools=["hidden"],
        )

    assert exc_info.value.code == -32602
    assert exc_info.value.message == "Tool not found: hidden"
    assert counter.calls == []


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("is_async", [False, True], ids=["sync_filter", "async_filter"])
@pytest.mark.parametrize("transport", TRANSPORTS, ids=lambda t: t.name)
async def test_tools_call_runs_tool_filter_once_per_request(
    transport: _Transport, is_async: bool, counter: _Fixture
) -> None:
    """tool_filter is evaluated a single time per tools/call and receives the request."""
    filter_calls: list[object] = []

    def sync_filter(request: Request) -> list[str] | None:
        filter_calls.append(request)
        return ["hidden"]

    async def async_filter(request: Request) -> list[str] | None:
        filter_calls.append(request)
        return ["hidden"]

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return True

    app = FastAPI()
    app.include_router(
        create_mcp_router(
            counter.registry,
            auth_validator=auth_validator,
            tool_filter=async_filter if is_async else sync_filter,
            session_store=InMemorySessionStore() if transport.store else None,
        ),
        prefix="/mcp",
    )
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        # Store transports run initialize first; only the tools/call is counted below.
        status, body = await _call(client, transport, BEARER, "visible")

    assert status == 200
    assert body["result"]["content"][0]["text"] == "visible"
    assert len(filter_calls) == 1
    assert all(isinstance(r, Request) for r in filter_calls)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tool_filter_reads_auth_context(counter: _Fixture) -> None:
    """An async tool_filter can branch on the auth_context the validator stored on request.state."""

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> dict[str, str] | None:
        roles = {"viewer-key": "viewer", "admin-key": "admin"}
        role = roles.get(api_key or "")
        return {"role": role} if role is not None else None

    async def tool_filter(request: Request) -> list[str] | None:
        return None if request.state.auth_context["role"] == "admin" else ["hidden"]

    app = FastAPI()
    app.include_router(
        create_mcp_router(counter.registry, auth_validator=auth_validator, tool_filter=tool_filter), prefix="/mcp"
    )
    transport = TRANSPORTS[0]
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        viewer_status, viewer = await _call(client, transport, {"X-API-Key": "viewer-key"}, "hidden", {})
        assert counter.calls == []
        admin_status, admin = await _call(client, transport, {"X-API-Key": "admin-key"}, "hidden", {})

    assert viewer_status == 200
    assert viewer["error"] == {"code": -32602, "message": "Tool not found: hidden"}
    assert admin_status == 200
    assert "error" not in admin
    assert counter.calls == [""]


async def _call_with_raising_filter(
    exc: Exception, transport: _Transport, is_async: bool, method: str, counter: _Fixture
) -> tuple[int, dict[str, Any]]:
    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return True

    app = FastAPI()
    app.include_router(
        create_mcp_router(
            counter.registry,
            auth_validator=auth_validator,
            tool_filter=_raising_filter(exc, is_async),
            session_store=InMemorySessionStore() if transport.store else None,
        ),
        prefix="/mcp",
    )
    region = "eu" if transport.stateless else None
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        name = "hidden" if method == "tools/call" else None
        arguments = {"region": "eu"} if method == "tools/call" else None
        return await _call(client, transport, BEARER, name, arguments, region, method=method)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["tools/call", "tools/list"])
@pytest.mark.parametrize("is_async", [False, True], ids=["sync_filter", "async_filter"])
@pytest.mark.parametrize("transport", TRANSPORTS, ids=lambda t: t.name)
async def test_tool_filter_error_returns_internal_error(
    transport: _Transport, is_async: bool, method: str, counter: _Fixture
) -> None:
    """A tool_filter that raises yields a generic -32603 and never runs the tool."""
    status, body = await _call_with_raising_filter(RuntimeError("boom"), transport, is_async, method, counter)

    assert status == 200
    assert body["error"] == {"code": -32603, "message": "Internal error"}
    if method == "tools/call":
        assert counter.calls == []


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["tools/call", "tools/list"])
@pytest.mark.parametrize("is_async", [False, True], ids=["sync_filter", "async_filter"])
@pytest.mark.parametrize("transport", TRANSPORTS, ids=lambda t: t.name)
async def test_tool_filter_mcp_error_keeps_code(
    transport: _Transport, is_async: bool, method: str, counter: _Fixture
) -> None:
    """A tool_filter that raises MCPError keeps its code and message and never runs the tool."""
    exc = MCPError(code=-32000, message="Filter refused")

    status, body = await _call_with_raising_filter(exc, transport, is_async, method, counter)

    assert status == 200
    assert body["error"]["code"] == -32000
    assert body["error"]["message"] == "Filter refused"
    if method == "tools/call":
        assert counter.calls == []
