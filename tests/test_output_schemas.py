"""Tests for tool output schema support (IC-42).

Covers AC-68 through AC-70:
- AC-68: outputSchema included in tools/list response
- AC-69: structuredContent returned when outputSchema present
- AC-70: text content returned (no structuredContent) when no output_schema
"""

import json
import logging
from collections.abc import AsyncGenerator, Awaitable
from dataclasses import dataclass
from datetime import datetime
from typing import Any, cast
from uuid import UUID

import httpx2
import pytest
import pytest_asyncio
from fastapi import BackgroundTasks, FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from fastapi_mcp_router import (
    InMemorySessionStore,
    MCPToolRegistry,
    StatelessConfig,
    ToolContext,
    ToolError,
    create_mcp_router,
)
from fastapi_mcp_router.methods import handle_tools_call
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
# AC-68: outputSchema included in tools/list response
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_list_includes_output_schema_only_when_set(
    output_schema_client: httpx2.AsyncClient,
) -> None:
    """AC-68: tools/list includes outputSchema for tools that set output_schema and omits it otherwise."""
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
    tools = {tool["name"]: tool for tool in response.json()["result"]["tools"]}
    assert tools["analyze"]["outputSchema"] == {
        "type": "object",
        "properties": {"score": {"type": "number"}},
    }
    assert "outputSchema" not in tools["plain"]


# ---------------------------------------------------------------------------
# AC-69: structuredContent returned when outputSchema present
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_call_returns_structured_content_and_text_when_output_schema_set(
    output_schema_client: httpx2.AsyncClient,
) -> None:
    """AC-69: tools/call returns structuredContent plus backward-compatible text content."""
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
    result = response.json()["result"]
    assert result["structuredContent"] == {"score": 0.95}
    assert result["content"] == [{"type": "text", "text": '{"score": 0.95}'}]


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


class _Item(BaseModel):
    item_id: int = Field(alias="itemId")
    when: datetime


_ITEM_DUMP = {"itemId": 3, "when": "2026-01-01T00:00:00"}


class _FrozenItem(BaseModel):
    model_config = ConfigDict(frozen=True)

    item_id: int


@dataclass
class _Box:
    item: _Item


class _Opaque:
    """An object Pydantic cannot serialize."""


def _make_item() -> _Item:
    return _Item.model_validate({"itemId": 3, "when": datetime(2026, 1, 1)})


def _build_serialization_registry() -> MCPToolRegistry:
    registry = MCPToolRegistry()

    @registry.tool(output_schema={})
    async def returns_opaque() -> object:
        """Return a value json cannot encode."""
        return _Opaque()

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
        yield {"when": _Opaque()}

    @registry.tool()
    async def plain_opaque() -> dict[str, object]:
        """Return a dict json cannot encode, without an output schema."""
        return {"when": _Opaque()}

    @registry.tool()
    async def plain_nan() -> dict[str, object]:
        """Return NaN inside a dict, without an output schema."""
        return {"x": float("nan")}

    @registry.tool()
    async def raw_wire() -> dict[str, object]:
        """Return wire format whose structuredContent json cannot encode."""
        return {"structuredContent": {"when": _Opaque()}, "content": []}

    @registry.tool()
    async def gen_plain_bad() -> AsyncGenerator[dict]:
        """Yield a non-serializable dict without an output schema."""
        yield {"when": _Opaque()}

    @registry.tool()
    async def gen_plain() -> AsyncGenerator[dict]:
        """Yield two dicts without an output schema."""
        for item in _ITEMS:
            yield item

    @registry.tool(output_schema={"type": "object"})
    async def returns_model() -> _Item:
        """Return a model with an output schema."""
        return _Item.model_validate({"itemId": 3, "when": datetime(2026, 1, 1)})

    @registry.tool()
    async def plain_model() -> _Item:
        """Return a model without an output schema."""
        return _Item.model_validate({"itemId": 3, "when": datetime(2026, 1, 1)})

    @registry.tool()
    async def raw_wire_model() -> dict[str, object]:
        """Return wire format whose structuredContent is a model."""
        return {"structuredContent": _Item.model_validate({"itemId": 3, "when": datetime(2026, 1, 1)}), "content": []}

    @registry.tool()
    async def gen_plain_model() -> AsyncGenerator[dict]:
        """Yield a dict holding a model, without an output schema."""
        yield {"item": _Item.model_validate({"itemId": 3, "when": datetime(2026, 1, 1)})}

    @registry.tool()
    async def raw_wire_dropped_bad() -> dict[str, object]:
        """Return wire format with an unencodable list structuredContent and text content."""
        return {"structuredContent": [_Opaque()], "content": [{"type": "text", "text": "x"}]}

    @registry.tool()
    async def plain_cyclic() -> object:
        """Return a self-referential dict, without an output schema."""
        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        return cyclic

    @registry.tool(output_schema={})
    async def schema_cyclic() -> object:
        """Return a self-referential dict, with an output schema."""
        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        return cyclic

    @registry.tool(output_schema={"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]})
    async def schema_mismatch() -> object:
        """Return a value that violates its own output schema."""
        return {"x": "a"}

    @registry.tool()
    async def plain_tuple_model() -> object:
        """Return a tuple holding a model, without an output schema."""
        return (_make_item(),)

    @registry.tool(output_schema={"type": "array"})
    async def schema_tuple_model() -> object:
        """Return a tuple holding a model, with an output schema."""
        return (_make_item(),)

    @registry.tool()
    async def plain_dict_models() -> object:
        """Return a dict holding models, without an output schema."""
        item = _make_item()
        return {"item": item, "items": [item]}

    @registry.tool(output_schema={"type": "object"})
    async def schema_dict_models() -> object:
        """Return a dict holding models, with an output schema."""
        item = _make_item()
        return {"item": item, "items": [item]}

    @registry.tool(output_schema={"type": "object"})
    async def schema_wire_shaped_model() -> object:
        """Return wire format whose structuredContent is a model, with an output schema."""
        return {"structuredContent": _make_item(), "content": []}

    @registry.tool()
    async def set_model() -> object:
        """Return a set of hashable models."""
        return {_FrozenItem(item_id=1)}

    @registry.tool()
    async def frozenset_model() -> object:
        """Return a frozenset of hashable models."""
        return frozenset({_FrozenItem(item_id=1)})

    @registry.tool()
    async def dataclass_model() -> object:
        """Return a dataclass holding a model, without an output schema."""
        return _Box(item=_make_item())

    @registry.tool(output_schema={})
    async def schema_dataclass_model() -> object:
        """Return a dataclass holding a model, with an output schema."""
        return _Box(item=_make_item())

    @registry.tool()
    async def plain_stdlib_values() -> object:
        """Return datetime, UUID and set values outside any model."""
        return {"when": datetime(2026, 1, 1), "id": UUID(int=1), "tags": {"a"}}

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
@pytest.mark.parametrize("tool_name", ["returns_opaque", "returns_nan", "gen_bad", "schema_cyclic"])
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
@pytest.mark.parametrize(
    "tool_name",
    [
        "plain_opaque",
        "plain_nan",
        "raw_wire",
        "raw_wire_dropped_bad",
        "plain_cyclic",
    ],
)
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
@pytest.mark.parametrize(
    ("tool_name", "expected"),
    [
        ("plain_tuple_model", [_ITEM_DUMP]),
        ("schema_tuple_model", [_ITEM_DUMP]),
        ("plain_dict_models", {"item": _ITEM_DUMP, "items": [_ITEM_DUMP]}),
        ("schema_dict_models", {"item": _ITEM_DUMP, "items": [_ITEM_DUMP]}),
        ("schema_wire_shaped_model", {"structuredContent": _ITEM_DUMP, "content": []}),
        ("set_model", [{"item_id": 1}]),
        ("frozenset_model", [{"item_id": 1}]),
        ("dataclass_model", {"item": _ITEM_DUMP}),
        ("schema_dataclass_model", {"item": _ITEM_DUMP}),
        ("plain_stdlib_values", {"when": "2026-01-01T00:00:00", "id": str(UUID(int=1)), "tags": ["a"]}),
    ],
)
@pytest.mark.parametrize("mode", _MODES)
async def test_nested_model_result_is_converted(
    serialization_client: httpx2.AsyncClient, mode: str, tool_name: str, expected: object
) -> None:
    """Models nested in a tuple or dict result are converted to JSON in text and structuredContent."""
    result = await _call_in_mode(serialization_client, mode, tool_name)

    assert "isError" not in result
    assert len(result["content"]) == 1
    assert json.loads(result["content"][0]["text"]) == expected
    if not tool_name.startswith("schema_") or (mode == "legacy-json" and not isinstance(expected, dict)):
        assert "structuredContent" not in result
    else:
        assert result["structuredContent"] == expected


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
@pytest.mark.parametrize("mode", _MODES)
async def test_generator_yield_model_without_output_schema_is_converted(
    serialization_client: httpx2.AsyncClient, mode: str
) -> None:
    """A generator yielding a model without output_schema returns one JSON text block of dumps."""
    result = await _call_in_mode(serialization_client, mode, "gen_plain_model")

    assert len(result["content"]) == 1
    assert json.loads(result["content"][0]["text"]) == [{"item": _ITEM_DUMP}]
    assert "structuredContent" not in result
    assert "isError" not in result


@pytest.mark.integration
@pytest.mark.asyncio
async def test_session_generator_yield_model_without_output_schema_is_converted() -> None:
    """A stateful session POST collecting a model-yielding plain generator converts the model."""
    app = _stream_app(_build_serialization_registry(), InMemorySessionStore())
    session_id = await _initialize(app)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "gen_plain_model", "arguments": {}},
            },
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    assert resp.status_code == 200
    result = resp.json()["result"]
    assert "isError" not in result
    assert len(result["content"]) == 1
    assert json.loads(result["content"][0]["text"]) == [{"item": _ITEM_DUMP}]
    assert "structuredContent" not in result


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

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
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

    call = _start_call(app, session_id, _call_body("plain_opaque"))
    await call.wait_finished()

    result = call.frames[-1]["result"]
    assert result["isError"] is True
    assert result["content"][0]["text"].startswith(_NOT_SERIALIZABLE_PREFIX)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("negotiated_version", ["2025-03-26", "2025-06-18"])
@pytest.mark.parametrize("content", [None, ""])
async def test_dropped_structured_content_keeps_non_list_content_unchanged(
    content: object, negotiated_version: str
) -> None:
    """A dropped structuredContent leaves a non-list content value exactly as the tool returned it."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def raw_list() -> dict[str, object]:
        """Return wire format with a list structuredContent and a non-list content."""
        return {"structuredContent": [1, 2], "content": content}

    result = await handle_tools_call(
        registry,
        {"name": "raw_list", "arguments": {}},
        request=cast(Request, None),
        background_tasks=cast(BackgroundTasks, None),
        negotiated_version=negotiated_version,
    )

    assert result == {"content": content}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("content_shape", ["missing", "empty"])
@pytest.mark.parametrize("mode", ["legacy", "stateless"])
async def test_passthrough_non_object_structured_content_without_content(mode: str, content_shape: str) -> None:
    """A wire dict with a list structuredContent and no or empty content keeps its value only on 2026-07-28."""
    registry = MCPToolRegistry()
    wire: dict[str, object] = {"structuredContent": [1, 2]}
    if content_shape == "empty":
        wire["content"] = []

    @registry.tool()
    async def raw_list() -> dict[str, object]:
        """Return wire format with a non-object structuredContent and no usable content."""
        return wire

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


@pytest.mark.unit
@pytest.mark.asyncio
async def test_non_serializable_result_message_omits_exception_text_and_logs_detail(
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = _build_serialization_registry()

    with (
        caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.registry"),
        pytest.raises(ToolError) as exc_info,
    ):
        await registry.call_tool("returns_opaque", {})

    assert exc_info.value.message == _NOT_SERIALIZABLE_PREFIX
    assert "PydanticSerializationError" in caplog.text


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", _MODES)
async def test_model_result_with_output_schema_is_serialized(
    serialization_client: httpx2.AsyncClient, mode: str
) -> None:
    """A model result with output_schema is structuredContent (where allowed) and text, both the dump."""
    result = await _call_in_mode(serialization_client, mode, "returns_model")

    assert "isError" not in result
    assert result["structuredContent"] == _ITEM_DUMP
    assert json.loads(result["content"][0]["text"]) == _ITEM_DUMP


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", _MODES)
async def test_result_violating_output_schema_is_returned_unvalidated(
    serialization_client: httpx2.AsyncClient, mode: str
) -> None:
    """A result that violates output_schema is sent as-is: results are not validated (#93)."""
    result = await _call_in_mode(serialization_client, mode, "schema_mismatch")

    assert "isError" not in result
    assert result["structuredContent"] == {"x": "a"}
    assert json.loads(result["content"][0]["text"]) == {"x": "a"}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", _MODES)
async def test_model_result_without_output_schema_is_one_json_text_block(
    serialization_client: httpx2.AsyncClient, mode: str
) -> None:
    """A model result without output_schema is one text block holding the dump."""
    result = await _call_in_mode(serialization_client, mode, "plain_model")

    assert len(result["content"]) == 1
    assert json.loads(result["content"][0]["text"]) == _ITEM_DUMP
    assert "structuredContent" not in result


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", _MODES)
async def test_raw_wire_model_structured_content_is_converted(
    serialization_client: httpx2.AsyncClient, mode: str
) -> None:
    """A tool-supplied wire dict holding a model is sent with the model's JSON dump."""
    result = await _call_in_mode(serialization_client, mode, "raw_wire_model")

    assert "isError" not in result
    assert result["structuredContent"] == _ITEM_DUMP
