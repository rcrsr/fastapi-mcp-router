"""Tests for tool output schema support: tools/list schema, structuredContent, and result validation."""

import json
import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Annotated, Any, Generic, Literal, TypeVar, cast
from uuid import UUID

import httpx2
import pytest
import pytest_asyncio
from fastapi import BackgroundTasks, FastAPI, Request
from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    SecretStr,
    SerializeAsAny,
    computed_field,
    field_serializer,
    field_validator,
    model_serializer,
)

from fastapi_mcp_router import (
    AuthConfig,
    ImageContent,
    InMemorySessionStore,
    MCPRouter,
    SessionConfig,
    StatelessConfig,
    TextContent,
    ToolContext,
    ToolError,
    ToolResponse,
)
from fastapi_mcp_router.exceptions import MCPError
from fastapi_mcp_router.methods import handle_tools_call
from fastapi_mcp_router.registry import ToolRegistry
from tests.conftest import accept_test_key, asgi_client, mount_mcp
from tests.test_streamable_http import _call_body, _initialize, _start_call

_HEADERS = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}


class _Score(BaseModel):
    score: float


class _ScoreTwin(BaseModel):
    score: float


class _AnyValue(RootModel[object]):
    pass


class _IntList(RootModel[list[int]]):
    pass


class _CountList(RootModel[list[dict[str, int]]]):
    pass


class _ObjectList(RootModel[list[dict[str, object]]]):
    pass


class _IntX(BaseModel):
    x: int


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest_asyncio.fixture(name="output_schema_client")
async def output_schema_client_fixture() -> AsyncGenerator[httpx2.AsyncClient]:
    """Create an AsyncClient for an app with both a schema tool and a plain tool.

    Yields:
        httpx2.AsyncClient configured with ASGITransport and base_url http://test.
    """
    mcp = MCPRouter()

    @mcp.tool(output_schema=_Score)
    async def analyze(text: str) -> dict:
        """Analyze text and return a score."""
        return {"score": 0.95}

    @mcp.tool()
    async def plain(message: str) -> str:
        """Echo back a message."""
        return message

    fastapi_app = FastAPI()
    fastapi_app.include_router(mcp, prefix="/mcp")

    transport = httpx2.ASGITransport(app=fastapi_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as async_client:
        yield async_client


# ---------------------------------------------------------------------------
# outputSchema included in tools/list response
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_list_includes_output_schema_only_when_set(
    output_schema_client: httpx2.AsyncClient,
) -> None:
    """tools/list includes outputSchema for tools that set output_schema and omits it otherwise."""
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
    assert tools["analyze"]["outputSchema"] == _Score.model_json_schema(mode="serialization")
    assert "outputSchema" not in tools["plain"]


# ---------------------------------------------------------------------------
# structuredContent returned when outputSchema present
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_call_returns_structured_content_and_text_when_output_schema_set(
    output_schema_client: httpx2.AsyncClient,
) -> None:
    """tools/call returns structuredContent plus backward-compatible text content."""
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
# text content returned (no structuredContent) when no output_schema
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_call_returns_text_content_when_no_output_schema(
    output_schema_client: httpx2.AsyncClient,
) -> None:
    """tools/call returns text content without structuredContent when no output_schema."""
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
_ANY_VALUE_SCHEMA = _AnyValue
_ARRAY_SCHEMA = _IntList
_NAME_SCHEMA: dict[str, object] = {"type": "object", "properties": {"name": {"type": "string"}}}
_VALUES: list[object] = [[1, 2], [], "s", 0, False, None, {}]
_VALUE_IDS = ["list", "empty-list", "string", "zero", "false", "null", "empty-dict"]


def _build_value_app() -> FastAPI:
    mcp = MCPRouter(stateless=StatelessConfig(request_state_secret=_REQUEST_STATE_SECRET))

    @mcp.tool(output_schema=_ANY_VALUE_SCHEMA)
    async def echo_value(value: object) -> object:
        """Return the value unchanged."""
        return value

    @mcp.tool(output_schema=_ARRAY_SCHEMA)
    async def numbers() -> list[int]:
        """Return a list of integers."""
        return [1, 2]

    @mcp.tool()
    async def plain_list() -> list[int]:
        """Return a list without an output schema."""
        return [1, 2]

    @mcp.tool(output_schema=_ARRAY_SCHEMA)
    async def ask_then_list(ctx: ToolContext) -> list[int]:
        """Elicit a name, then return a list."""
        await ctx.elicit("Your name?", _NAME_SCHEMA, key="name")
        return [1, 2]

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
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
    """A non-object output model's serialization schema is advertised on 2026-07-28."""
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {"_meta": {_META_VERSION: _STATELESS_VERSION, _META_CAPS: {}}},
    }
    headers = {"MCP-Protocol-Version": _STATELESS_VERSION, "Mcp-Method": "tools/list", "X-API-Key": "test-key"}

    response = await value_client.post("/mcp", json=body, headers=headers)

    tools = {tool["name"]: tool for tool in response.json()["result"]["tools"]}
    assert tools["numbers"]["outputSchema"] == _ARRAY_SCHEMA.model_json_schema(mode="serialization")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_non_object_output_schema_is_omitted_from_legacy_tools_list(value_client: httpx2.AsyncClient) -> None:
    """Legacy specs require an object outputSchema: an explicit non-object type is omitted, a typeless one is kept."""
    payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}

    response = await value_client.post("/mcp", json=payload, headers=_HEADERS)

    tools = {tool["name"]: tool for tool in response.json()["result"]["tools"]}
    assert "outputSchema" not in tools["numbers"]
    assert tools["echo_value"]["outputSchema"] == _ANY_VALUE_SCHEMA.model_json_schema(mode="serialization")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_object_output_model_with_defs_is_emitted_intact() -> None:
    """A nested output model's schema, with $defs and a $ref into them, is advertised deep-equal."""

    class Inner(BaseModel):
        id: int

    class Outer(BaseModel):
        item: Inner

    schema = Outer.model_json_schema(mode="serialization")
    assert "$defs" in schema
    mcp = MCPRouter()

    @mcp.tool(output_schema=Outer)
    async def get_item() -> dict[str, object]:
        """Return an item."""
        return {"item": {"id": 1}}

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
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
_OUTPUT_MISMATCH_MESSAGE = "Tool result does not match its output schema"


class _Item(BaseModel):
    item_id: int = Field(alias="itemId")
    when: datetime


_RESPONSE_BLOCKS = [TextContent(text="caption"), ImageContent(data="aGVsbG8=", mimeType="image/png")]
_RESPONSE_WIRE = [
    {"type": "text", "text": "caption"},
    {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"},
]

_ITEM_DUMP = {"itemId": 3, "when": "2026-01-01T00:00:00"}


class _DictModels(BaseModel):
    item: _Item
    items: list[_Item]


class _WireShaped(BaseModel):
    structuredContent: _Item
    content: list[object]


class _ItemList(RootModel[list[_Item]]):
    pass


class _User(BaseModel):
    name: str


class _UserLogin(_User):
    password: str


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


def _register_serialization_tools(target: MCPRouter | ToolRegistry) -> None:

    @target.tool(output_schema=_AnyValue)
    async def returns_opaque() -> object:
        """Return a value json cannot encode."""
        return _Opaque()

    @target.tool(output_schema=RootModel[float])
    async def returns_nan() -> float:
        """Return NaN, which is not valid JSON."""
        return float("nan")

    @target.tool(output_schema=_CountList)
    async def gen_items() -> AsyncGenerator[dict]:
        """Yield two dicts."""
        for item in _ITEMS:
            yield item

    @target.tool(output_schema=_ObjectList)
    async def gen_bad() -> AsyncGenerator[dict]:
        """Yield a dict holding a non-serializable value."""
        yield {"when": _Opaque()}

    @target.tool()
    async def plain_opaque() -> dict[str, object]:
        """Return a dict json cannot encode, without an output schema."""
        return {"when": _Opaque()}

    @target.tool()
    async def plain_nan() -> dict[str, object]:
        """Return NaN inside a dict, without an output schema."""
        return {"x": float("nan")}

    @target.tool()
    async def raw_wire() -> dict[str, object]:
        """Return wire format whose structuredContent json cannot encode."""
        return {"structuredContent": {"when": _Opaque()}, "content": []}

    @target.tool()
    async def gen_plain_bad() -> AsyncGenerator[dict]:
        """Yield a non-serializable dict without an output schema."""
        yield {"when": _Opaque()}

    @target.tool()
    async def gen_plain() -> AsyncGenerator[dict]:
        """Yield two dicts without an output schema."""
        for item in _ITEMS:
            yield item

    @target.tool(output_schema=_Item)
    async def returns_model() -> _Item:
        """Return a model with an output schema."""
        return _Item.model_validate({"itemId": 3, "when": datetime(2026, 1, 1)})

    @target.tool()
    async def plain_model() -> _Item:
        """Return a model without an output schema."""
        return _Item.model_validate({"itemId": 3, "when": datetime(2026, 1, 1)})

    @target.tool()
    async def raw_wire_model() -> dict[str, object]:
        """Return wire format whose structuredContent is a model."""
        return {"structuredContent": _Item.model_validate({"itemId": 3, "when": datetime(2026, 1, 1)}), "content": []}

    @target.tool()
    async def gen_plain_model() -> AsyncGenerator[dict]:
        """Yield a dict holding a model, without an output schema."""
        yield {"item": _Item.model_validate({"itemId": 3, "when": datetime(2026, 1, 1)})}

    @target.tool()
    async def raw_wire_dropped_bad() -> dict[str, object]:
        """Return wire format with an unencodable list structuredContent and text content."""
        return {"structuredContent": [_Opaque()], "content": [{"type": "text", "text": "x"}]}

    @target.tool()
    async def plain_cyclic() -> object:
        """Return a self-referential dict, without an output schema."""
        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        return cyclic

    @target.tool(output_schema=_AnyValue)
    async def schema_cyclic() -> object:
        """Return a self-referential dict, with an output schema."""
        cyclic: dict[str, object] = {}
        cyclic["self"] = cyclic
        return cyclic

    @target.tool(output_schema=_IntX)
    async def schema_mismatch() -> object:
        """Return a value that violates its own output schema."""
        return {"x": "a"}

    @target.tool(output_schema=_AnyValue)
    async def schema_returns_tool_response() -> object:
        """Return a ToolResponse although the tool declares an output schema."""
        return ToolResponse(content=list(_RESPONSE_BLOCKS))

    @target.tool(output_schema=_User)
    async def returns_user_subclass() -> object:
        """Return a subclass instance holding an undeclared secret field."""
        return _UserLogin(name="ann", password="hunter2")

    @target.tool()
    async def plain_tuple_model() -> object:
        """Return a tuple holding a model, without an output schema."""
        return (_make_item(),)

    @target.tool(output_schema=_ItemList)
    async def schema_tuple_model() -> object:
        """Return a tuple holding a model, with an output schema."""
        return (_make_item(),)

    @target.tool()
    async def plain_dict_models() -> object:
        """Return a dict holding models, without an output schema."""
        item = _make_item()
        return {"item": item, "items": [item]}

    @target.tool(output_schema=_DictModels)
    async def schema_dict_models() -> object:
        """Return a dict holding models, with an output schema."""
        item = _make_item()
        return {"item": item, "items": [item]}

    @target.tool(output_schema=_WireShaped)
    async def schema_wire_shaped_model() -> object:
        """Return wire format whose structuredContent is a model, with an output schema."""
        return {"structuredContent": _make_item(), "content": []}

    @target.tool()
    async def set_model() -> object:
        """Return a set of hashable models."""
        return {_FrozenItem(item_id=1)}

    @target.tool()
    async def frozenset_model() -> object:
        """Return a frozenset of hashable models."""
        return frozenset({_FrozenItem(item_id=1)})

    @target.tool()
    async def dataclass_model() -> object:
        """Return a dataclass holding a model, without an output schema."""
        return _Box(item=_make_item())

    @target.tool(output_schema=_AnyValue)
    async def schema_dataclass_model() -> object:
        """Return a dataclass holding a model, with an output schema."""
        return _Box(item=_make_item())

    @target.tool()
    async def plain_stdlib_values() -> object:
        """Return datetime, UUID and set values outside any model."""
        return {"when": datetime(2026, 1, 1), "id": UUID(int=1), "tags": {"a"}}

    @target.tool()
    async def returns_tool_response() -> ToolResponse:
        """Return a ToolResponse with a text and an image block."""
        return ToolResponse(content=list(_RESPONSE_BLOCKS))

    @target.tool()
    async def returns_error_tool_response() -> ToolResponse:
        """Return an error ToolResponse with a text and an image block."""
        return ToolResponse(content=list(_RESPONSE_BLOCKS), is_error=True)


def _build_serialization_registry() -> ToolRegistry:
    registry = ToolRegistry()
    _register_serialization_tools(registry)
    return registry


def _session_router(register: Callable[[MCPRouter], None]) -> MCPRouter:
    """Build a stateful router backed by an in-memory store and populate it with register."""
    mcp = MCPRouter(auth=AuthConfig(validator=accept_test_key), sessions=SessionConfig(store=InMemorySessionStore()))
    register(mcp)
    return mcp


@pytest_asyncio.fixture(name="serialization_client")
async def serialization_client_fixture() -> AsyncGenerator[httpx2.AsyncClient]:
    """Client for a stateless-capable app with serialization-sensitive tools."""
    app = FastAPI()
    mcp = MCPRouter(stateless=StatelessConfig(request_state_secret=_REQUEST_STATE_SECRET))
    _register_serialization_tools(mcp)
    app.include_router(mcp, prefix="/mcp")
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
    app = mount_mcp(_session_router(_register_serialization_tools))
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

    mcp = MCPRouter(auth=AuthConfig(validator=accept_test_key), sessions=SessionConfig(store=InMemorySessionStore()))
    _register_serialization_tools(mcp)
    async with asgi_client(mount_mcp(mcp)) as client:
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
    app = mount_mcp(_session_router(_register_serialization_tools))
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
    app = mount_mcp(_session_router(_register_serialization_tools))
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
    registry = ToolRegistry()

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
    mcp = MCPRouter()
    wire: dict[str, object] = {"structuredContent": [1, 2]}
    if content_shape == "empty":
        wire["content"] = []

    @mcp.tool()
    async def raw_list() -> dict[str, object]:
        """Return wire format with a non-object structuredContent and no usable content."""
        return wire

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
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


def _register_pre_structured_tools(target: MCPRouter | ToolRegistry) -> None:

    @target.tool(output_schema=_Score)
    async def analyze(text: str = "") -> dict:
        """Analyze text and return a score."""
        return {"score": 0.95}

    @target.tool(output_schema=_CountList)
    async def gen_schema() -> AsyncGenerator[dict, None]:
        """Yield items with an output schema."""
        yield {"n": 1}

    @target.tool()
    async def raw_wire() -> dict[str, object]:
        """Return wire format with structuredContent and no content."""
        return {"structuredContent": {"k": "v"}}


def _build_pre_structured_registry() -> ToolRegistry:
    registry = ToolRegistry()
    _register_pre_structured_tools(registry)
    return registry


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("header", [_OLD_VERSION, None])
async def test_pre_structured_version_gets_text_only_over_stateless_http(header: str | None) -> None:
    """tools/list omits outputSchema and tools/call omits structuredContent before 2025-06-18."""
    app = FastAPI()
    mcp = MCPRouter()
    _register_pre_structured_tools(mcp)
    app.include_router(mcp, prefix="/mcp")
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
    mcp = MCPRouter()
    _register_pre_structured_tools(mcp)
    app.include_router(mcp, prefix="/mcp")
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
    app = mount_mcp(_session_router(_register_pre_structured_tools))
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
        await registry._call_tool("returns_opaque", {})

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
@pytest.mark.parametrize("tool_name", ["schema_mismatch", "schema_returns_tool_response"])
@pytest.mark.parametrize("mode", _MODES)
async def test_result_violating_output_model_returns_internal_error_and_no_structured_content(
    serialization_client: httpx2.AsyncClient, mode: str, tool_name: str
) -> None:
    """A result that fails its output model is a -32603 JSON-RPC error with a fixed message and no result."""
    if mode == "legacy-json":
        payload = {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": tool_name, "arguments": {}},
        }
        response = await serialization_client.post("/mcp", json=payload, headers=_HEADERS)
    else:
        accept = "text/event-stream" if mode == "stateless-sse" else "application/json"
        response = await _stateless_call(serialization_client, tool_name, accept=accept)

    assert response.status_code == 200
    if response.headers["content-type"].startswith("text/event-stream"):
        frames = [json.loads(line[len("data: ") :]) for line in response.text.splitlines() if line.startswith("data: ")]
        body = frames[-1]
    else:
        body = response.json()
    assert "result" not in body
    assert body["error"]["code"] == -32603
    assert body["error"]["message"] == _OUTPUT_MISMATCH_MESSAGE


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


# ---------------------------------------------------------------------------
# Output models are explicit, validated and advertised in serialization mode
# ---------------------------------------------------------------------------


class _Aliased(BaseModel):
    user_id: int = Field(alias="userId")


class _Priced(BaseModel):
    amount: Decimal

    @computed_field
    @property
    def doubled(self) -> Decimal:
        return self.amount * 2


async def _call_direct(registry: ToolRegistry, name: str, version: str = "2025-06-18") -> dict[str, object]:
    return await handle_tools_call(
        registry,
        {"name": name, "arguments": {}},
        request=cast(Request, None),
        background_tasks=cast(BackgroundTasks, None),
        negotiated_version=version,
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_structured_content_drops_key_the_model_ignores() -> None:
    """A key the output model does not declare is absent from structuredContent and the text block."""
    registry = ToolRegistry()

    @registry.tool(output_schema=_Score)
    async def scored() -> dict[str, object]:
        """Return a score and an undeclared key."""
        return {"score": 1.5, "secret": "x"}

    result = await _call_direct(registry, "scored")

    assert result["structuredContent"] == {"score": 1.5}
    assert result["content"] == [{"type": "text", "text": '{"score": 1.5}'}]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_structured_content_uses_field_alias() -> None:
    """structuredContent and the text block use the field alias, not the attribute name."""
    registry = ToolRegistry()

    @registry.tool(output_schema=_Aliased)
    async def aliased() -> dict[str, object]:
        """Return a dict keyed by alias."""
        return {"userId": 7}

    result = await _call_direct(registry, "aliased")

    assert result["structuredContent"] == {"userId": 7}
    assert result["content"] == [{"type": "text", "text": '{"userId": 7}'}]


@pytest.mark.unit
def test_output_schema_is_serialization_mode_schema() -> None:
    """The advertised outputSchema is the serialization-mode schema, which includes computed fields."""
    registry = ToolRegistry()

    @registry.tool(output_schema=_Priced)
    async def priced() -> dict[str, object]:
        """Return an amount."""
        return {"amount": "1.5"}

    advertised = cast(dict[str, object], registry.list_tools("2025-06-18")[0]["outputSchema"])

    assert advertised == _Priced.model_json_schema(mode="serialization")
    assert advertised != _Priced.model_json_schema(mode="validation")
    assert "doubled" in cast(dict[str, object], advertised["properties"])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_session_generator_violating_output_model_returns_internal_error() -> None:
    """A stateful generator whose collected yields violate the model gets a -32603 error and no result."""
    mcp = MCPRouter(sessions=SessionConfig(store=InMemorySessionStore()))

    @mcp.tool(output_schema=_CountList)
    async def bad_gen() -> AsyncGenerator[dict]:
        """Yield a value the model rejects."""
        yield {"n": "not-an-int"}

    app = mount_mcp(mcp)
    session_id = await _initialize(app)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "bad_gen", "arguments": {}}},
            headers={**_HEADERS, "Mcp-Session-Id": session_id},
        )

    body = resp.json()
    assert resp.status_code == 200
    assert "result" not in body
    assert body["error"]["code"] == -32603
    assert body["error"]["message"] == _OUTPUT_MISMATCH_MESSAGE


@pytest.mark.unit
@pytest.mark.asyncio
async def test_root_model_structured_content_text_only_on_2025_11_25() -> None:
    """A non-object RootModel result is text only on 2025-11-25 and structured on 2026-07-28."""
    registry = ToolRegistry()

    @registry.tool(output_schema=_IntList)
    async def numbers() -> list[int]:
        """Return numbers."""
        return [1, 2]

    legacy = await _call_direct(registry, "numbers", "2025-11-25")
    stateless = await _call_direct(registry, "numbers", "2026-07-28")

    assert "structuredContent" not in legacy
    assert legacy["content"] == [{"type": "text", "text": "[1, 2]"}]
    assert stateless["structuredContent"] == [1, 2]


@pytest.mark.unit
@pytest.mark.parametrize("bad", [{"type": "object"}, _Score(score=1.0)], ids=["dict", "instance"])
def test_reject_non_model_output_schema(bad: object) -> None:
    """A dict, a model instance or any non-model output_schema is rejected at registration."""
    registry = ToolRegistry()

    async def handler() -> dict[str, object]:
        """Return nothing."""
        return {}

    with pytest.raises(ValueError, match="output_schema"):
        registry.tool(output_schema=bad)(handler)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_generator_tool_with_object_output_model_raises_value_error() -> None:
    """A generator tool needs an array-rooted output model."""
    registry = ToolRegistry()

    async def gen() -> AsyncGenerator[dict]:
        """Yield nothing."""
        yield {}

    with pytest.raises(ValueError, match="array"):
        registry.tool(output_schema=_Score)(gen)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_instance_serializer_recursion_error_is_output_mismatch(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A returned instance whose serializer hits the recursion limit gives the fixed MCPError."""

    class _Deep(BaseModel):
        x: int

    class _ExplodingSerializer:
        def to_python(self, *args: object, **kwargs: object) -> object:
            raise RecursionError("secret-depth-detail")

    monkeypatch.setattr(_Deep, "__pydantic_serializer__", _ExplodingSerializer())
    registry = ToolRegistry()

    @registry.tool(output_schema=_Deep)
    async def deep() -> _Deep:
        """Return an instance that cannot be serialized."""
        return _Deep(x=1)

    with caplog.at_level(logging.DEBUG, logger="fastapi_mcp_router"), pytest.raises(MCPError) as exc_info:
        await registry._call_tool("deep", {})

    assert exc_info.value.code == -32603
    assert exc_info.value.message == _OUTPUT_MISMATCH_MESSAGE
    assert "RecursionError" in caplog.text
    assert "secret-depth-detail" not in caplog.text


@pytest.mark.unit
@pytest.mark.asyncio
async def test_violation_message_omits_result_values(caplog: pytest.LogCaptureFixture) -> None:
    """Neither the error message nor the log carries values from the rejected result."""
    registry = ToolRegistry()

    @registry.tool(output_schema=_IntX)
    async def leaky() -> dict[str, object]:
        """Return a value that fails the model."""
        return {"x": "super-secret-value"}

    with caplog.at_level(logging.DEBUG, logger="fastapi_mcp_router"), pytest.raises(MCPError) as exc_info:
        await registry._call_tool("leaky", {})

    assert exc_info.value.code == -32603
    assert exc_info.value.message == _OUTPUT_MISMATCH_MESSAGE
    assert "super-secret-value" not in caplog.text
    assert "super-secret-value" not in str(exc_info.value)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_reject_result_of_other_model_class_with_matching_fields() -> None:
    """A model instance of a different class is rejected even when its fields match; its dump passes."""
    registry = ToolRegistry()

    @registry.tool(output_schema=_Score)
    async def twin() -> _ScoreTwin:
        """Return an instance of a different model class."""
        return _ScoreTwin(score=1.5)

    @registry.tool(output_schema=_Score)
    async def control() -> dict[str, object]:
        """Return the twin's dump."""
        return _ScoreTwin(score=1.5).model_dump()

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("twin", {})
    result = await registry._call_tool("control", {})

    assert exc_info.value.code == -32603
    assert exc_info.value.message == _OUTPUT_MISMATCH_MESSAGE
    assert cast(dict[str, object], result)["structuredContent"] == {"score": 1.5}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", _MODES)
async def test_drop_subclass_only_fields_from_structured_result(
    serialization_client: httpx2.AsyncClient, mode: str
) -> None:
    """A subclass instance is emitted through the declared model, so undeclared fields never leave."""
    result = await _call_in_mode(serialization_client, mode, "returns_user_subclass")

    assert "isError" not in result
    assert result["structuredContent"] == {"name": "ann"}
    assert json.loads(result["content"][0]["text"]) == {"name": "ann"}
    assert "password" not in result["content"][0]["text"]
    assert "hunter2" not in result["content"][0]["text"]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", _MODES)
async def test_tool_response_result_is_sent_as_content_blocks(
    serialization_client: httpx2.AsyncClient, mode: str
) -> None:
    """A ToolResponse from a tool without an output schema becomes its content blocks, with no structuredContent."""
    result = await _call_in_mode(serialization_client, mode, "returns_tool_response")

    assert result["content"] == _RESPONSE_WIRE
    assert "isError" not in result
    assert "structuredContent" not in result


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("mode", _MODES)
async def test_error_tool_response_result_keeps_blocks_and_sets_is_error(
    serialization_client: httpx2.AsyncClient, mode: str
) -> None:
    """A ToolResponse with is_error=True keeps its blocks, including the image, and sets isError."""
    result = await _call_in_mode(serialization_client, mode, "returns_error_tool_response")

    assert result["isError"] is True
    assert result["content"] == _RESPONSE_WIRE


class _NonNegative(BaseModel):
    score: float = Field(ge=0)


class _Pinned(BaseModel):
    model_config = ConfigDict(extra="allow")

    score: float


class _UserOut(BaseModel):
    name: str


class _UserSub(_UserOut):
    password: str


class _ValidationAliased(BaseModel):
    model_config = ConfigDict(populate_by_name=False)

    user_id: int = Field(validation_alias="uid")


class _SerializationAliased(BaseModel):
    user_id: int = Field(serialization_alias="userId")


class _ChoiceAliased(BaseModel):
    user_id: int = Field(validation_alias=AliasChoices("uid", "id"))


class _Inner(BaseModel):
    n: int = Field(ge=0)


class _Outer(BaseModel):
    inner: _Inner


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "returned"),
    [
        (_Score, _Score.model_construct(score="abc-secret")),
        (_Outer, _Outer.model_construct(inner=_Inner.model_construct(n="abc-secret"))),
        (_Outer, _Outer.model_construct(inner="abc-secret")),
    ],
    ids=["top-level", "nested", "nested-not-a-model"],
)
async def test_call_tool_model_construct_wrong_type_is_internal_error_without_value_leak(
    model: type[BaseModel],
    returned: BaseModel,
    caplog: pytest.LogCaptureFixture,
    capfd: pytest.CaptureFixture[str],
    recwarn: pytest.WarningsRecorder,
) -> None:
    registry = ToolRegistry()

    @registry.tool(output_schema=model)
    async def unchecked() -> BaseModel:
        """Return an instance that skipped validation."""
        return returned

    with caplog.at_level(logging.DEBUG, logger="fastapi_mcp_router"), pytest.raises(MCPError) as exc_info:
        await registry._call_tool("unchecked", {})

    assert exc_info.value.code == -32603
    assert exc_info.value.message == _OUTPUT_MISMATCH_MESSAGE
    assert "secret" not in caplog.text
    assert "secret" not in capfd.readouterr().err
    assert not [w for w in recwarn.list if "Pydantic" in str(w.message) or "serializ" in str(w.message).lower()]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("model", [_NonNegative, _Outer], ids=["top-level", "nested"])
async def test_call_tool_model_construct_constraint_violation_is_emitted_unchecked(model: type[BaseModel]) -> None:
    """Documented limit: an instance built with model_construct is checked for types, not constraints, at any depth."""
    registry = ToolRegistry()
    returned = (
        _NonNegative.model_construct(score=-1.0)
        if model is _NonNegative
        else _Outer.model_construct(inner=_Inner.model_construct(n=-1))
    )

    @registry.tool(output_schema=model)
    async def unchecked() -> BaseModel:
        """Return an instance that skipped validation."""
        return returned

    result = await registry._call_tool("unchecked", {})

    expected = {"score": -1.0} if model is _NonNegative else {"inner": {"n": -1}}
    assert cast(dict[str, object], result)["structuredContent"] == expected


class _Scaled(BaseModel):
    cents: int

    @field_validator("cents")
    @classmethod
    def _to_cents(cls, v: int) -> int:
        return v * 100


class _Split(BaseModel):
    tags: list[str]

    @field_validator("tags", mode="before")
    @classmethod
    def _split(cls, v: str) -> list[str]:
        return v.split(",")


class _Pathed(BaseModel):
    x: int = Field(validation_alias=AliasPath("a", "b"))


class _Color(Enum):
    RED = "red"


class _UseEnum(BaseModel):
    model_config = ConfigDict(use_enum_values=True)

    color: _Color


class _SmartUnion(BaseModel):
    value: int | str


class _Cat(BaseModel):
    kind: Literal["cat"] = "cat"
    lives: int


class _Dog(BaseModel):
    kind: Literal["dog"] = "dog"
    bark: str


class _Discriminated(BaseModel):
    pet: Annotated[_Cat | _Dog, Field(discriminator="kind")]


_T = TypeVar("_T")


class _Generic(BaseModel, Generic[_T]):
    item: _T


class _Base(BaseModel):
    name: str


class _Derived(_Base):
    secret_extra: str


class _HoldsBase(BaseModel):
    member: _Base


class _HoldsAny(BaseModel):
    member: SerializeAsAny[_Base]


class _Computed(BaseModel):
    width: int

    @computed_field
    @property
    def double(self) -> int:
        return self.width * 2


class _Secret(BaseModel):
    token: SecretStr


class _FieldSerialized(BaseModel):
    amount: int

    @field_serializer("amount")
    def _ser_amount(self, v: int) -> str:
        return f"${v}"


class _ModelSerialized(BaseModel):
    amount: int

    @model_serializer
    def _ser(self) -> dict[str, object]:
        return {"wrapped": self.amount}


class _Root(RootModel[list[int]]):
    pass


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "returned", "expected"),
    [
        (_Scaled, _Scaled(cents=2), {"cents": 200}),
        (_Split, _Split(tags="a,b"), {"tags": ["a", "b"]}),
        (_Pathed, _Pathed.model_validate({"a": {"b": 1}}), {"x": 1}),
        (_UseEnum, _UseEnum(color=_Color.RED), {"color": "red"}),
        (_SmartUnion, _SmartUnion(value="x"), {"value": "x"}),
        (_Discriminated, _Discriminated(pet=_Dog(bark="woof")), {"pet": {"kind": "dog", "bark": "woof"}}),
        (_Generic[int], _Generic[int](item=3), {"item": 3}),
        (_HoldsBase, _HoldsBase(member=_Derived(name="a", secret_extra="s")), {"member": {"name": "a"}}),
        (_Base, _Derived(name="a", secret_extra="s"), {"name": "a"}),
        (
            _HoldsAny,
            _HoldsAny(member=_Derived(name="a", secret_extra="s")),
            {"member": {"name": "a", "secret_extra": "s"}},
        ),
        (_Computed, _Computed(width=2), {"width": 2, "double": 4}),
        (_Secret, _Secret(token=SecretStr("hunter2")), {"token": "**********"}),
        (_FieldSerialized, _FieldSerialized(amount=5), {"amount": "$5"}),
        (_ModelSerialized, _ModelSerialized(amount=5), {"wrapped": 5}),
        (_Root, _Root([1, 2]), [1, 2]),
    ],
    ids=[
        "after-validator",
        "before-validator",
        "alias-path",
        "use-enum-values",
        "smart-union",
        "discriminated-union",
        "generic",
        "subclass-in-field",
        "subclass-top-level",
        "serialize-as-any",
        "computed-field",
        "secret-str",
        "field-serializer",
        "model-serializer",
        "root-model",
    ],
)
async def test_call_tool_model_instance_result_emits_declared_dump_without_revalidation(
    model: type[BaseModel], returned: BaseModel, expected: object
) -> None:
    registry = ToolRegistry()

    @registry.tool(output_schema=model)
    async def make() -> BaseModel:
        """Return a valid model instance."""
        return returned

    result = await registry._call_tool("make", {})

    assert cast(dict[str, object], result)["structuredContent"] == expected


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_after_validator_instance_is_not_scaled_twice() -> None:
    registry = ToolRegistry()

    @registry.tool(output_schema=_Scaled)
    async def make() -> BaseModel:
        """Return a validated instance."""
        return _Scaled(cents=2)

    result = await registry._call_tool("make", {})

    assert cast(dict[str, object], result)["structuredContent"] == {"cents": 200}


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "returned", "expected"),
    [
        (_UserOut, _UserSub(name="ann", password="hunter2"), {"name": "ann"}),
        (_Aliased, _Aliased(userId=7), {"userId": 7}),
        (_SerializationAliased, _SerializationAliased(user_id=3), {"userId": 3}),
        (_ValidationAliased, _ValidationAliased(uid=4), {"user_id": 4}),
        (_ChoiceAliased, _ChoiceAliased.model_validate({"id": 5}), {"user_id": 5}),
        (_Priced, _Priced(amount=Decimal("2")), {"amount": "2", "doubled": "4"}),
        (_Pinned, _Pinned(score=1.5, extra_key="e"), {"score": 1.5, "extra_key": "e"}),
        (_IntList, _IntList([1, 2]), [1, 2]),
    ],
    ids=["subclass", "alias", "serialization-alias", "validation-alias", "alias-choices", "computed", "extra", "root"],
)
async def test_model_instance_result_emits_declared_fields_only(
    model: type[BaseModel], returned: BaseModel, expected: object
) -> None:
    registry = ToolRegistry()

    @registry.tool(output_schema=model)
    async def make() -> BaseModel:
        """Return a model instance."""
        return returned

    result = await registry._call_tool("make", {})

    assert cast(dict[str, object], result)["structuredContent"] == expected


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("negotiated_version", ["2025-06-18", "2025-11-25", "2026-07-28"])
async def test_handle_tools_call_raw_structured_content_without_content_gets_text_block(
    negotiated_version: str,
) -> None:
    registry = ToolRegistry()

    @registry.tool()
    async def raw() -> dict[str, object]:
        """Return wire format with structuredContent and no content."""
        return {"structuredContent": {"a": 1}}

    result = await handle_tools_call(
        registry,
        {"name": "raw", "arguments": {}},
        request=cast(Request, None),
        background_tasks=cast(BackgroundTasks, None),
        negotiated_version=negotiated_version,
    )

    assert result["structuredContent"] == {"a": 1}
    assert result["content"] == [{"type": "text", "text": '{"a": 1}'}]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("negotiated_version", ["2025-06-18", "2025-11-25", "2026-07-28"])
async def test_handle_tools_call_raw_structured_content_keeps_explicit_empty_content(negotiated_version: str) -> None:
    registry = ToolRegistry()

    @registry.tool()
    async def raw() -> dict[str, object]:
        """Return wire format with structuredContent and empty content."""
        return {"structuredContent": {"a": 1}, "content": []}

    result = await handle_tools_call(
        registry,
        {"name": "raw", "arguments": {}},
        request=cast(Request, None),
        background_tasks=cast(BackgroundTasks, None),
        negotiated_version=negotiated_version,
    )

    assert result["structuredContent"] == {"a": 1}
    assert result["content"] == []
