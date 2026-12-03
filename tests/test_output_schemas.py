"""Tests for tool output schema support (IC-42).

Covers AC-67 through AC-70:
- AC-67: output_schema parameter accepted by @tool() decorator
- AC-68: outputSchema included in tools/list response
- AC-69: structuredContent returned when outputSchema present
- AC-70: text content returned (no structuredContent) when no output_schema
"""

import json
from collections.abc import AsyncGenerator, Awaitable
from datetime import datetime
from typing import Any, cast

import httpx2
import pytest
import pytest_asyncio
from fastapi import BackgroundTasks, FastAPI, Request

from fastapi_mcp_router import InMemorySessionStore, MCPToolRegistry, StatelessConfig, ToolContext, create_mcp_router
from fastapi_mcp_router.methods import handle_tools_call
from fastapi_mcp_router.registry import ToolDefinition  # internal symbol — submodule import per §LIB.2.2
from tests.test_streamable_http import _call_body, _initialize, _start_call, _stream_app

_HEADERS = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(name="output_schema_client")
async def output_schema_client_fixture() -> AsyncGenerator[httpx2.AsyncClient]:
    """Create an AsyncClient for an app with both a schema tool and a plain tool.

    Yields:
        httpx2.AsyncClient configured with ASGITransport and base_url http://test.
    """
    registry = MCPToolRegistry()

    @registry.tool(output_schema={"type": "object", "properties": {"score": {"type": "number"}}})
    async def analyze(text: str) -> dict:
        """Analyze text and return a score."""
        return {"score": 0.95}

    @registry.tool()
    async def plain(message: str) -> str:
        """Echo back a message."""
        return message

    fastapi_app = FastAPI()
    mcp_router = create_mcp_router(registry)
    fastapi_app.include_router(mcp_router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=fastapi_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as async_client:
        yield async_client


# ---------------------------------------------------------------------------
# AC-67: @tool(output_schema={...}) stores schema in ToolDefinition
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_output_schema_stored_in_tool_definition() -> None:
    """AC-67: output_schema parameter stored in ToolDefinition without error.

    Verifies the decorator accepts output_schema and the ToolDefinition
    reflects the value exactly as passed.
    """
    registry = MCPToolRegistry()
    schema: dict[str, object] = {"type": "object", "properties": {"score": {"type": "number"}}}

    @registry.tool(output_schema=schema)
    async def analyze(text: str) -> dict:
        """Analyze text."""
        return {"score": 0.9}

    # Access internal ToolDefinition (internal symbol — submodule import per §LIB.2.2)
    tool_def: ToolDefinition = registry._tools["analyze"]
    assert tool_def.output_schema == schema


@pytest.mark.unit
def test_no_output_schema_stores_none() -> None:
    """AC-67 complement: omitting output_schema leaves ToolDefinition.output_schema as None."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def plain(message: str) -> str:
        """Plain tool."""
        return message

    tool_def: ToolDefinition = registry._tools["plain"]
    assert tool_def.output_schema is None


# ---------------------------------------------------------------------------
# AC-68: outputSchema included in tools/list response
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_list_includes_output_schema(
    output_schema_client: httpx2.AsyncClient,
) -> None:
    """AC-68: tools/list includes outputSchema key for tools that set output_schema."""
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {},
    }

    response = await output_schema_client.post(
        "/mcp",
        json=payload,
        headers=_HEADERS,
    )

    assert response.status_code == 200
    body = response.json()
    tools = body["result"]["tools"]
    analyze_tool = next(t for t in tools if t["name"] == "analyze")
    assert "outputSchema" in analyze_tool
    assert analyze_tool["outputSchema"] == {
        "type": "object",
        "properties": {"score": {"type": "number"}},
    }


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_list_omits_output_schema_when_not_set(
    output_schema_client: httpx2.AsyncClient,
) -> None:
    """AC-68 complement: tools/list omits outputSchema key for tools without output_schema."""
    payload = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/list",
        "params": {},
    }

    response = await output_schema_client.post(
        "/mcp",
        json=payload,
        headers=_HEADERS,
    )

    assert response.status_code == 200
    body = response.json()
    tools = body["result"]["tools"]
    plain_tool = next(t for t in tools if t["name"] == "plain")
    assert "outputSchema" not in plain_tool


# ---------------------------------------------------------------------------
# AC-69: structuredContent returned when outputSchema present
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_call_returns_structured_content_when_output_schema_set(
    output_schema_client: httpx2.AsyncClient,
) -> None:
    """AC-69: tools/call returns structuredContent at top level when output_schema present."""
    payload = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "analyze",
            "arguments": {"text": "hello world"},
        },
    }

    response = await output_schema_client.post(
        "/mcp",
        json=payload,
        headers=_HEADERS,
    )

    assert response.status_code == 200
    body = response.json()
    result = body["result"]
    assert "structuredContent" in result
    assert result["structuredContent"] == {"score": 0.95}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_call_structured_content_includes_backward_compat_text(
    output_schema_client: httpx2.AsyncClient,
) -> None:
    """AC-69: tools/call includes backward-compatible text content alongside structuredContent."""
    payload = {
        "jsonrpc": "2.0",
        "id": 4,
        "method": "tools/call",
        "params": {
            "name": "analyze",
            "arguments": {"text": "hello world"},
        },
    }

    response = await output_schema_client.post(
        "/mcp",
        json=payload,
        headers=_HEADERS,
    )

    assert response.status_code == 200
    body = response.json()
    result = body["result"]
    assert "content" in result
    assert len(result["content"]) == 1
    assert result["content"][0]["type"] == "text"
    assert result["content"][0]["text"] == '{"score": 0.95}'


# ---------------------------------------------------------------------------
# AC-70: text content returned (no structuredContent) when no output_schema
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_call_returns_text_content_when_no_output_schema(
    output_schema_client: httpx2.AsyncClient,
) -> None:
    """AC-70: tools/call returns text content without structuredContent when no output_schema."""
    payload = {
        "jsonrpc": "2.0",
        "id": 5,
        "method": "tools/call",
        "params": {
            "name": "plain",
            "arguments": {"message": "hello"},
        },
    }

    response = await output_schema_client.post(
        "/mcp",
        json=payload,
        headers=_HEADERS,
    )

    assert response.status_code == 200
    body = response.json()
    result = body["result"]
    assert "structuredContent" not in result
    assert "content" in result
    assert len(result["content"]) == 1
    assert result["content"][0]["type"] == "text"
    assert result["content"][0]["text"] == "hello"


# ---------------------------------------------------------------------------
# structuredContent carries any JSON value unchanged
# ---------------------------------------------------------------------------

_STATELESS_VERSION = "2026-07-28"
_META_VERSION = "io.modelcontextprotocol/protocolVersion"
_META_CAPS = "io.modelcontextprotocol/clientCapabilities"
_REQUEST_STATE_SECRET = b"0123456789abcdef0123456789abcdef"
_ANY_VALUE_SCHEMA: dict[str, object] = {}
_ARRAY_SCHEMA: dict[str, object] = {"type": "array", "items": {"type": "integer"}}
_NAME_SCHEMA: dict[str, object] = {"type": "object", "properties": {"name": {"type": "string"}}}
_VALUES: list[object] = [[1, 2], [], "s", 0, False, None, {}]
_VALUE_IDS = ["list", "empty-list", "string", "zero", "false", "null", "empty-dict"]


def _build_value_app() -> FastAPI:
    registry = MCPToolRegistry()

    @registry.tool(output_schema=_ANY_VALUE_SCHEMA)
    async def echo_value(value: object) -> object:
        """Return the value unchanged."""
        return value

    @registry.tool(output_schema=_ARRAY_SCHEMA)
    async def numbers() -> list[int]:
        """Return a list of integers."""
        return [1, 2]

    @registry.tool()
    async def plain_list() -> list[int]:
        """Return a list without an output schema."""
        return [1, 2]

    @registry.tool(output_schema=_ARRAY_SCHEMA)
    async def ask_then_list(ctx: ToolContext) -> list[int]:
        """Elicit a name, then return a list."""
        await ctx.elicit("Your name?", _NAME_SCHEMA, key="name")
        return [1, 2]

    app = FastAPI()
    app.include_router(
        create_mcp_router(registry, stateless=StatelessConfig(request_state_secret=_REQUEST_STATE_SECRET)),
        prefix="/mcp",
    )
    return app


@pytest_asyncio.fixture(name="value_client")
async def value_client_fixture() -> AsyncGenerator[httpx2.AsyncClient]:
    """Client for an app with schema-bearing tools returning arbitrary JSON values."""
    transport = httpx2.ASGITransport(app=_build_value_app())
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


def _stateless_call(
    client: httpx2.AsyncClient,
    name: str,
    arguments: dict[str, object] | None = None,
    *,
    accept: str = "application/json",
    extra_params: dict[str, object] | None = None,
) -> Awaitable[httpx2.Response]:
    params: dict[str, object] = {
        "_meta": {_META_VERSION: _STATELESS_VERSION, _META_CAPS: {"elicitation": {}}},
        "name": name,
        "arguments": arguments or {},
        **(extra_params or {}),
    }
    headers = {
        "MCP-Protocol-Version": _STATELESS_VERSION,
        "Mcp-Method": "tools/call",
        "Mcp-Name": name,
        "X-API-Key": "test-key",
        "Accept": accept,
    }
    body = {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": params}
    return client.post("/mcp", json=body, headers=headers)


def _final_result(response: httpx2.Response) -> dict[str, Any]:
    if response.headers["content-type"].startswith("text/event-stream"):
        frames = [json.loads(line[len("data: ") :]) for line in response.text.splitlines() if line.startswith("data: ")]
        return frames[-1]["result"]
    return response.json()["result"]


def _expected_text(value: object) -> str:
    return value if isinstance(value, str) else json.dumps(value)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("value", _VALUES, ids=_VALUE_IDS)
@pytest.mark.parametrize("mode", ["legacy-json", "stateless-json", "stateless-sse"])
async def test_structured_content_is_the_return_value_unchanged(
    value_client: httpx2.AsyncClient, mode: str, value: object
) -> None:
    """Any JSON value, including falsy ones and None, is returned as structuredContent with its type kept."""
    if mode == "legacy-json":
        payload = {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "echo_value", "arguments": {"value": value}},
        }
        response = await value_client.post("/mcp", json=payload, headers=_HEADERS)
    else:
        accept = "text/event-stream" if mode == "stateless-sse" else "application/json"
        response = await _stateless_call(value_client, "echo_value", {"value": value}, accept=accept)

    assert response.status_code == 200
    result = _final_result(response)
    assert result["content"][0]["text"] == _expected_text(value)
    if mode == "legacy-json" and not isinstance(value, dict):
        assert "structuredContent" not in result
        return
    assert "structuredContent" in result
    assert result["structuredContent"] == value
    assert type(result["structuredContent"]) is type(value)
    if value is None:
        assert result["structuredContent"] is None
    if value is False:
        assert result["structuredContent"] is False
    if mode != "legacy-json":
        assert result["resultType"] == "complete"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_non_object_output_schema_appears_unchanged_in_stateless_tools_list(
    value_client: httpx2.AsyncClient,
) -> None:
    """A non-object output_schema is advertised verbatim on 2026-07-28."""
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {"_meta": {_META_VERSION: _STATELESS_VERSION, _META_CAPS: {}}},
    }
    headers = {"MCP-Protocol-Version": _STATELESS_VERSION, "Mcp-Method": "tools/list", "X-API-Key": "test-key"}

    response = await value_client.post("/mcp", json=body, headers=headers)

    tools = {tool["name"]: tool for tool in response.json()["result"]["tools"]}
    assert tools["numbers"]["outputSchema"] == _ARRAY_SCHEMA


@pytest.mark.integration
@pytest.mark.asyncio
async def test_non_object_output_schema_is_omitted_from_legacy_tools_list(value_client: httpx2.AsyncClient) -> None:
    """Legacy specs require an object outputSchema: an explicit non-object type is omitted, a typeless one is kept."""
    payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}

    response = await value_client.post("/mcp", json=payload, headers=_HEADERS)

    tools = {tool["name"]: tool for tool in response.json()["result"]["tools"]}
    assert "outputSchema" not in tools["numbers"]
    assert tools["echo_value"]["outputSchema"] == {}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_object_output_schema_with_defs_is_emitted_intact() -> None:
    """A user-supplied output_schema with $defs and a $ref into them passes through deep-equal."""
    schema: dict[str, object] = {
        "type": "object",
        "properties": {"item": {"$ref": "#/$defs/Item"}},
        "$defs": {"Item": {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}},
    }
    registry = MCPToolRegistry()

    @registry.tool(output_schema=schema)
    async def get_item() -> dict[str, object]:
        """Return an item."""
        return {"item": {"id": 1}}

    app = FastAPI()
    app.include_router(create_mcp_router(registry), prefix="/mcp")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, headers=_HEADERS)

    assert response.json()["result"]["tools"][0]["outputSchema"] == schema


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tool_without_output_schema_returning_list_has_no_structured_content(
    value_client: httpx2.AsyncClient,
) -> None:
    """Without output_schema a list result is not wrapped in structuredContent."""
    payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "plain_list", "arguments": {}}}

    response = await value_client.post("/mcp", json=payload, headers=_HEADERS)

    assert "structuredContent" not in response.json()["result"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_input_required_round_has_no_structured_content_and_retry_returns_the_list(
    value_client: httpx2.AsyncClient,
) -> None:
    """MRTR: the input_required round omits structuredContent; the retry returns the list as structuredContent."""
    first = _final_result(await _stateless_call(value_client, "ask_then_list"))

    assert first["resultType"] == "input_required"
    assert "structuredContent" not in first

    retry = _final_result(
        await _stateless_call(
            value_client,
            "ask_then_list",
            extra_params={
                "inputResponses": {"name": {"action": "accept", "content": {"name": "Ada"}}},
                "requestState": first["requestState"],
            },
        )
    )

    assert retry["resultType"] == "complete"
    assert retry["structuredContent"] == [1, 2]


# ---------------------------------------------------------------------------
# Non-serializable results and generator tools with an output schema
# ---------------------------------------------------------------------------

_MODES = ["legacy-json", "stateless-json", "stateless-sse"]
_ITEMS: list[dict[str, object]] = [{"n": 1}, {"n": 2}]
_NOT_SERIALIZABLE_PREFIX = "Tool result is not JSON-serializable"


def _build_serialization_registry() -> MCPToolRegistry:
    registry = MCPToolRegistry()

    @registry.tool(output_schema={})
    async def returns_datetime() -> object:
        """Return a value json cannot encode."""
        return datetime(2026, 1, 1)

    @registry.tool(output_schema={})
    async def returns_nan() -> float:
        """Return NaN, which is not valid JSON."""
        return float("nan")

    @registry.tool(output_schema={"type": "array", "items": {"type": "object"}})
    async def gen_items() -> AsyncGenerator[dict]:
        """Yield two dicts."""
        for item in _ITEMS:
            yield item

    @registry.tool(output_schema={"type": "array"})
    async def gen_bad() -> AsyncGenerator[dict]:
        """Yield a dict holding a non-serializable value."""
        yield {"when": datetime(2026, 1, 1)}

    @registry.tool()
    async def plain_datetime() -> dict[str, object]:
        """Return a dict json cannot encode, without an output schema."""
        return {"when": datetime(2026, 1, 1)}

    @registry.tool()
    async def plain_nan() -> dict[str, object]:
        """Return NaN inside a dict, without an output schema."""
        return {"x": float("nan")}

    @registry.tool()
    async def raw_wire() -> dict[str, object]:
        """Return wire format whose structuredContent json cannot encode."""
        return {"structuredContent": {"when": datetime(2026, 1, 1)}, "content": []}

    @registry.tool()
    async def gen_plain_bad() -> AsyncGenerator[dict]:
        """Yield a non-serializable dict without an output schema."""
        yield {"when": datetime(2026, 1, 1)}

    @registry.tool()
    async def gen_plain() -> AsyncGenerator[dict]:
        """Yield two dicts without an output schema."""
        for item in _ITEMS:
            yield item

    return registry


@pytest_asyncio.fixture(name="serialization_client")
async def serialization_client_fixture() -> AsyncGenerator[httpx2.AsyncClient]:
    """Client for a stateless-capable app with serialization-sensitive tools."""
    app = FastAPI()
    app.include_router(
        create_mcp_router(
            _build_serialization_registry(), stateless=StatelessConfig(request_state_secret=_REQUEST_STATE_SECRET)
        ),
        prefix="/mcp",
    )
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        yield client


async def _call_in_mode(client: httpx2.AsyncClient, mode: str, name: str) -> dict[str, Any]:
    if mode == "legacy-json":
        payload = {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": name, "arguments": {}}}
        response = await client.post("/mcp", json=payload, headers=_HEADERS)
    else:
        accept = "text/event-stream" if mode == "stateless-sse" else "application/json"
        response = await _stateless_call(client, name, accept=accept)
    assert response.status_code == 200
    if not response.headers["content-type"].startswith("text/event-stream"):
        assert "error" not in response.json()
    return _final_result(response)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["returns_datetime", "returns_nan", "gen_bad"])
@pytest.mark.parametrize("mode", _MODES)
async def test_non_serializable_output_schema_result_is_tool_error(
    serialization_client: httpx2.AsyncClient, mode: str, tool_name: str
) -> None:
    """A result json cannot encode becomes an isError result, not a JSON-RPC error."""
    result = await _call_in_mode(serialization_client, mode, tool_name)

    assert result["isError"] is True
    assert result["content"][0]["text"].startswith(_NOT_SERIALIZABLE_PREFIX)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["plain_datetime", "plain_nan", "raw_wire"])
@pytest.mark.parametrize("mode", _MODES)
async def test_non_serializable_plain_result_is_tool_error(
    serialization_client: httpx2.AsyncClient, mode: str, tool_name: str
) -> None:
    """A tool without output_schema returning unencodable data becomes an isError result."""
    result = await _call_in_mode(serialization_client, mode, tool_name)

    assert result["isError"] is True
    assert result["content"][0]["text"].startswith(_NOT_SERIALIZABLE_PREFIX)
    assert "structuredContent" not in result


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", _MODES)
async def test_generator_with_output_schema_returns_structured_list(
    serialization_client: httpx2.AsyncClient, mode: str
) -> None:
    """Without a session store, collected yields are structuredContent with their JSON text."""
    result = await _call_in_mode(serialization_client, mode, "gen_items")

    if mode == "legacy-json":
        assert "structuredContent" not in result
    else:
        assert result["structuredContent"] == _ITEMS
    assert result["content"] == [{"type": "text", "text": json.dumps(_ITEMS)}]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_generator_without_output_schema_keeps_plain_content(serialization_client: httpx2.AsyncClient) -> None:
    """A generator without output_schema still returns its yields as content blocks."""
    result = await _call_in_mode(serialization_client, "legacy-json", "gen_plain")

    assert "structuredContent" not in result
    assert result["content"] == [{"type": "text", "text": json.dumps(_ITEMS)}]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["gen_items", "gen_bad"])
async def test_stateful_generator_with_output_schema(tool_name: str) -> None:
    """In a stateful session POST, output_schema generators return structuredContent or isError."""

    async def auth_validator(api_key: str | None, bearer_token: str | None) -> bool:
        return api_key == "test-key"

    app = FastAPI()
    router = create_mcp_router(
        _build_serialization_registry(),
        session_store=InMemorySessionStore(),
        auth_validator=auth_validator,
    )
    app.include_router(router, prefix="/mcp")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        init = await client.post(
            "/mcp", json={"jsonrpc": "2.0", "method": "initialize", "id": 1, "params": {}}, headers=_HEADERS
        )
        session_id = init.headers["mcp-session-id"]
        resp = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": tool_name, "arguments": {}}},
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    result = resp.json()["result"]
    if tool_name == "gen_items":
        assert "structuredContent" not in result
        assert result["content"] == [{"type": "text", "text": json.dumps(_ITEMS)}]
    else:
        assert result["isError"] is True
        assert result["content"][0]["text"].startswith(_NOT_SERIALIZABLE_PREFIX)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateful_plain_generator_non_serializable_is_tool_error() -> None:
    """A stateful session POST collecting an unencodable plain generator returns isError."""
    app = _stream_app(_build_serialization_registry(), InMemorySessionStore())
    session_id = await _initialize(app)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "gen_plain_bad", "arguments": {}},
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    result = resp.json()["result"]
    assert result["isError"] is True
    assert result["content"][0]["text"].startswith(_NOT_SERIALIZABLE_PREFIX)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_session_sse_non_serializable_plain_result_ends_with_tool_error() -> None:
    """A session SSE tools/call for an unencodable plain result ends with an isError frame."""
    app = _stream_app(_build_serialization_registry(), InMemorySessionStore())
    session_id = await _initialize(app)

    call = _start_call(app, session_id, _call_body("plain_datetime"))
    await call.wait_finished()

    result = call.frames[-1]["result"]
    assert result["isError"] is True
    assert result["content"][0]["text"].startswith(_NOT_SERIALIZABLE_PREFIX)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["legacy", "stateless"])
async def test_passthrough_non_object_structured_content_without_content(mode: str) -> None:
    """A tool-returned wire dict with a list structuredContent and no content keeps its value only on 2026-07-28."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def raw_list() -> dict[str, object]:
        """Return wire format with a non-object structuredContent and no content."""
        return {"structuredContent": [1, 2]}

    app = FastAPI()
    app.include_router(create_mcp_router(registry), prefix="/mcp")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        if mode == "legacy":
            payload = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "raw_list", "arguments": {}},
            }
            response = await client.post("/mcp", json=payload, headers=_HEADERS)
        else:
            response = await _stateless_call(client, "raw_list")

    result = _final_result(response)
    if mode == "legacy":
        assert result["content"] == [{"type": "text", "text": "[1, 2]"}]
        assert "structuredContent" not in result
    else:
        assert result["structuredContent"] == [1, 2]


# ---------------------------------------------------------------------------
# Versions before 2025-06-18 get text only
# ---------------------------------------------------------------------------

_OLD_VERSION = "2025-03-26"


def _old_headers(header: str | None) -> dict[str, str]:
    headers = {"X-API-Key": "test-key"}
    if header is not None:
        headers["MCP-Protocol-Version"] = header
    return headers


def _rpc(method: str, params: dict[str, object] | None = None) -> dict[str, object]:
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}


def _build_pre_structured_registry() -> MCPToolRegistry:
    registry = MCPToolRegistry()

    @registry.tool(output_schema={"type": "object", "properties": {"score": {"type": "number"}}})
    async def analyze(text: str = "") -> dict:
        """Analyze text and return a score."""
        return {"score": 0.95}

    @registry.tool(output_schema={"type": "object"})
    async def gen_schema() -> AsyncGenerator[dict, None]:
        """Yield items with an output schema."""
        yield {"n": 1}

    @registry.tool()
    async def raw_wire() -> dict[str, object]:
        """Return wire format with structuredContent and no content."""
        return {"structuredContent": {"k": "v"}}

    return registry


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("header", [_OLD_VERSION, None])
async def test_pre_structured_version_gets_text_only_over_stateless_http(header: str | None) -> None:
    """tools/list omits outputSchema and tools/call omits structuredContent before 2025-06-18."""
    app = FastAPI()
    app.include_router(create_mcp_router(_build_pre_structured_registry()), prefix="/mcp")
    headers = _old_headers(header)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        listed = await client.post("/mcp", json=_rpc("tools/list"), headers=headers)
        analyzed = await client.post(
            "/mcp", json=_rpc("tools/call", {"name": "analyze", "arguments": {"text": "x"}}), headers=headers
        )
        raw = await client.post("/mcp", json=_rpc("tools/call", {"name": "raw_wire", "arguments": {}}), headers=headers)

    tools = listed.json()["result"]["tools"]
    assert tools
    assert all("outputSchema" not in tool for tool in tools)
    analyze_result = analyzed.json()["result"]
    assert analyze_result["content"][0]["text"] == '{"score": 0.95}'
    assert "structuredContent" not in analyze_result
    raw_result = raw.json()["result"]
    assert raw_result["content"] == [{"type": "text", "text": '{"k": "v"}'}]
    assert "structuredContent" not in raw_result


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("header", [_OLD_VERSION, None])
async def test_pre_structured_version_generator_returns_text_only_without_session(header: str | None) -> None:
    """A generator tool with output_schema returns text only without a session before 2025-06-18."""
    app = FastAPI()
    app.include_router(create_mcp_router(_build_pre_structured_registry()), prefix="/mcp")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/mcp",
            json=_rpc("tools/call", {"name": "gen_schema", "arguments": {}}),
            headers=_old_headers(header),
        )

    result = response.json()["result"]
    assert "structuredContent" not in result
    assert result["content"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pre_structured_version_generator_returns_text_only_with_session() -> None:
    """A stateful generator tool with output_schema returns text only on a session initialized at 2025-03-26."""
    app = _stream_app(_build_pre_structured_registry(), InMemorySessionStore())
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        init = await client.post(
            "/mcp",
            headers=_old_headers(_OLD_VERSION),
            json=_rpc("initialize", {"protocolVersion": _OLD_VERSION, "capabilities": {}}),
        )
        session_id = init.headers["mcp-session-id"]
        response = await client.post(
            "/mcp",
            json=_rpc("tools/call", {"name": "gen_schema", "arguments": {}}),
            headers={**_old_headers(_OLD_VERSION), "Mcp-Session-Id": session_id},
        )

    result = response.json()["result"]
    assert "structuredContent" not in result
    assert result["content"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_handle_tools_call_default_version_gives_text_only() -> None:
    """handle_tools_call without negotiated_version returns text and no structuredContent."""
    result = await handle_tools_call(
        _build_pre_structured_registry(),
        {"name": "analyze", "arguments": {}},
        request=cast(Request, None),
        background_tasks=cast(BackgroundTasks, None),
    )

    assert result["content"] == [{"type": "text", "text": '{"score": 0.95}'}]
    assert "structuredContent" not in result


@pytest.mark.unit
@pytest.mark.asyncio
async def test_handle_tools_call_structured_version_keeps_structured_content() -> None:
    """handle_tools_call at 2025-06-18 keeps structuredContent alongside text."""
    result = await handle_tools_call(
        _build_pre_structured_registry(),
        {"name": "analyze", "arguments": {}},
        request=cast(Request, None),
        background_tasks=cast(BackgroundTasks, None),
        negotiated_version="2025-06-18",
    )

    assert result["structuredContent"] == {"score": 0.95}
    assert result["content"] == [{"type": "text", "text": '{"score": 0.95}'}]
