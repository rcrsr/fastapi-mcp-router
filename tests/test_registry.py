"""Unit tests for fastapi-mcp-router registry module.

Tests ToolRegistry for tool registration,
schema generation, tool listing, and tool execution across various scenarios.
"""

import base64
import functools
import json
import logging
import types
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import AsyncExitStack
from datetime import datetime
from enum import Enum
from inspect import Parameter, Signature, iscoroutinefunction
from typing import Annotated, Literal, cast

import pytest
from fastapi import (
    BackgroundTasks,
    Body,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    Path,
    Request,
    Response,
    Security,
    WebSocket,
)
from pydantic import BaseModel, Field, RootModel, ValidationError, computed_field

from fastapi_mcp_router import (
    Icon,
    MCPError,
    MCPRouter,
    TextContent,
    ToolAnnotations,
    ToolContext,
    ToolError,
    ToolResponse,
)
from fastapi_mcp_router.registry import ToolDefinition, ToolRegistry


class _AnalysisOutput(BaseModel):
    summary: str | None = None


class _Numbers(RootModel[list[int]]):
    pass


class _RefOutput(BaseModel):
    id: int


class _EitherOutput(RootModel[_RefOutput | list[_RefOutput]]):
    pass


# ToolRegistry.tool() decorator tests


@pytest.mark.unit
def test_icon_assignment_after_construction_rejected():
    """A frozen Icon cannot be mutated to an unsafe src after validation."""
    icon = Icon(src="https://example.com/icon.png")

    with pytest.raises(ValidationError, match="frozen"):
        icon.src = "javascript:alert(1)"  # ty: ignore[invalid-assignment]


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad", [BaseModel, RootModel, type("NoFields", (BaseModel,), {})], ids=["base", "root", "empty"]
)
def test_reject_fieldless_output_schema(bad: type[BaseModel]):
    """A model that declares no fields cannot be an output_schema."""
    registry = ToolRegistry()

    async def handler() -> dict[str, object]:
        """Return nothing."""
        return {}

    with pytest.raises(ValueError, match="no fields"):
        registry.tool(output_schema=bad)(handler)


class _ToolResponseSub(ToolResponse):
    """A ToolResponse subclass for annotation checks."""


async def _returns_tool_response() -> ToolResponse:
    """Return a response."""
    return ToolResponse(content=[])


async def _returns_string_tool_response() -> "ToolResponse":
    """Return a response."""
    return ToolResponse(content=[])


async def _returns_optional_tool_response() -> ToolResponse | None:
    """Return a response."""
    return None


async def _returns_subclass_tool_response() -> _ToolResponseSub:
    """Return a response."""
    return _ToolResponseSub(content=[])


@pytest.mark.unit
@pytest.mark.parametrize(
    "handler",
    [
        _returns_tool_response,
        _returns_string_tool_response,
        _returns_optional_tool_response,
        _returns_subclass_tool_response,
    ],
    ids=["plain", "string", "optional", "subclass"],
)
def test_reject_output_schema_with_tool_response_return(handler: Callable[[], object]):
    """A handler returning ToolResponse cannot set output_schema."""
    registry = ToolRegistry()

    with pytest.raises(ValueError, match="ToolResponse"):
        registry.tool(output_schema=_AnalysisOutput)(handler)  # ty: ignore[invalid-argument-type]


def _handler_returning(annotation: str) -> Callable[[], object]:
    """Build a handler whose return annotation is text that cannot be resolved (empty globals)."""
    from tests.postponed_handlers import handler_with_type_checking_tool_response

    code = handler_with_type_checking_tool_response.__code__
    handler = types.FunctionType(code, {}, "unresolvable_handler")
    handler.__annotations__ = {"return": annotation}
    return handler


@pytest.mark.unit
@pytest.mark.parametrize(
    "annotation",
    ["ToolResponse", "ToolResponse | None", "Optional[ToolResponse]", "Annotated[ToolResponse, 'x']"],
    ids=["plain", "union-none", "optional", "annotated"],
)
def test_reject_output_schema_with_unresolvable_tool_response_return(annotation: str):
    """An unresolvable annotation that names ToolResponse is rejected with output_schema."""
    registry = ToolRegistry()

    with pytest.raises(ValueError, match="ToolResponse"):
        registry.tool(output_schema=_AnalysisOutput)(_handler_returning(annotation))  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
@pytest.mark.parametrize(
    "annotation",
    ["list[ToolResponse]", "dict[str, ToolResponse]", "Annotated[str, 'ToolResponse']", "Missing"],
    ids=["list", "dict", "annotated-metadata", "unrelated"],
)
def test_accept_output_schema_with_unresolvable_non_tool_response_return(annotation: str):
    """An unresolvable annotation that only mentions ToolResponse elsewhere is accepted."""
    registry = ToolRegistry()

    registry.tool(output_schema=_AnalysisOutput)(_handler_returning(annotation))  # ty: ignore[invalid-argument-type]

    assert len(registry.list_tools()) == 1


@pytest.mark.unit
def test_accept_output_schema_with_unresolvable_return_handler():
    """A handler whose return annotation names nothing importable registers with output_schema."""
    from tests.postponed_handlers import handler_with_unresolvable_return

    registry = ToolRegistry()

    registry.tool(output_schema=_AnalysisOutput)(handler_with_unresolvable_return)

    assert len(registry.list_tools()) == 1


@pytest.mark.unit
def test_reject_output_schema_with_tool_response_return_via_router():
    """MCPRouter.tool forwards to the same ToolResponse check."""
    router = MCPRouter()

    with pytest.raises(ValueError, match="ToolResponse"):
        router.tool(output_schema=_AnalysisOutput)(_returns_tool_response)


async def _returns_dict() -> dict[str, object]:
    """Return a dict."""
    return {}


async def _returns_unannotated():
    """Return nothing."""
    return {}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("handler", "schema"),
    [
        (_returns_tool_response, None),
        (_returns_dict, _AnalysisOutput),
        (_returns_unannotated, _AnalysisOutput),
    ],
    ids=["no-schema", "dict", "unannotated"],
)
def test_accept_output_schema_without_tool_response_return(
    handler: Callable[[], object], schema: type[BaseModel] | None
):
    """Registration succeeds unless a ToolResponse return meets an output_schema."""
    registry = ToolRegistry()

    registry.tool(output_schema=schema)(handler)  # ty: ignore[invalid-argument-type]

    assert len(registry.list_tools()) == 1


@pytest.mark.unit
def test_accept_computed_field_only_output_schema():
    """A model whose only fields are computed fields is a valid output_schema."""

    class Computed(BaseModel):
        @computed_field
        @property
        def total(self) -> int:
            return 1

    registry = ToolRegistry()

    @registry.tool(output_schema=Computed)
    async def handler() -> dict[str, object]:
        """Return a total."""
        return {"total": 1}

    output_schema = registry.list_tools()[0]["outputSchema"]
    assert isinstance(output_schema, dict)
    assert "total" in output_schema["properties"]


@pytest.mark.unit
def test_register_tool_custom_name():
    """Test tool registration with custom name."""
    registry = ToolRegistry()

    @registry.tool(name="custom_name")
    async def my_tool(param: str) -> dict:
        return {"result": param}

    tools = registry.list_tools()
    assert len(tools) == 1
    assert tools[0]["name"] == "custom_name"


@pytest.mark.unit
def test_register_tool_custom_description():
    """Test tool registration with custom description."""
    registry = ToolRegistry()

    @registry.tool(description="Custom description")
    async def my_tool(param: str) -> dict:
        """Original docstring."""
        return {"result": param}

    tools = registry.list_tools()
    assert len(tools) == 1
    assert tools[0]["description"] == "Custom description"


@pytest.mark.unit
def test_register_tool_returns_original_function():
    """Test decorator returns original function unchanged."""
    registry = ToolRegistry()

    @registry.tool()
    async def my_tool(value: str) -> str:
        return value.upper()

    # Function should still work normally
    import asyncio

    result = asyncio.run(my_tool("hello"))
    assert result == "HELLO"


@pytest.mark.unit
def test_register_tool_raises_on_non_async_function():
    """Test decorator raises TypeError when decorating non-async function."""
    registry = ToolRegistry()

    with pytest.raises(TypeError, match=r"Tool function .* must be async.*Add 'async def'"):

        @registry.tool()
        def sync_tool(param: str) -> str:
            return param


@pytest.mark.unit
def test_register_tool_uses_docstring_as_description():
    """Test that function docstring is used as description when not provided."""
    registry = ToolRegistry()

    @registry.tool()
    async def my_tool(param: str) -> dict:
        """Process a parameter value."""
        return {"result": param}

    tools = registry.list_tools()
    assert len(tools) == 1
    assert tools[0]["description"] == "Process a parameter value."


@pytest.mark.unit
def test_register_tool_empty_docstring():
    """Test that empty docstring results in empty description."""
    registry = ToolRegistry()

    @registry.tool()
    async def my_tool(param: str) -> dict:
        return {"result": param}

    tools = registry.list_tools()
    assert len(tools) == 1
    assert tools[0]["description"] == ""


# ToolRegistry._generate_schema() tests


@pytest.mark.unit
def test_generate_schema_basic_types():
    """Test schema generation for basic types (str, int, bool, float)."""
    registry = ToolRegistry()

    @registry.tool()
    async def basic_types(name: str, age: int, active: bool, score: float) -> dict:
        return {"name": name, "age": age, "active": active, "score": score}

    tools = registry.list_tools()
    schema = cast(dict[str, object], tools[0]["inputSchema"])
    props = cast(dict[str, object], schema["properties"])

    assert schema["type"] == "object"
    assert "name" in props
    assert "age" in props
    assert "active" in props
    assert "score" in props
    assert cast(dict[str, object], props["name"])["type"] == "string"
    assert cast(dict[str, object], props["age"])["type"] == "integer"
    assert cast(dict[str, object], props["active"])["type"] == "boolean"
    assert cast(dict[str, object], props["score"])["type"] == "number"


@pytest.mark.unit
def test_generate_schema_optional_parameters_with_defaults():
    """Test optional parameters with defaults become optional in schema."""
    registry = ToolRegistry()

    @registry.tool()
    async def with_defaults(name: str, greeting: str = "Hello") -> str:
        return f"{greeting}, {name}"

    tools = registry.list_tools()
    schema = cast(dict[str, object], tools[0]["inputSchema"])
    required = cast(list[object], schema["required"])
    props = cast(dict[str, object], schema["properties"])

    assert "name" in required
    assert "greeting" not in required
    assert cast(dict[str, object], props["greeting"])["default"] == "Hello"


@pytest.mark.unit
def test_generate_schema_required_parameters_without_defaults():
    """Test required parameters without defaults are marked as required."""
    registry = ToolRegistry()

    @registry.tool()
    async def all_required(param1: str, param2: int, param3: bool) -> dict:
        return {"param1": param1, "param2": param2, "param3": param3}

    tools = registry.list_tools()
    schema = cast(dict[str, object], tools[0]["inputSchema"])

    assert schema["required"] == ["param1", "param2", "param3"]


@pytest.mark.unit
def test_generate_schema_complex_types():
    """Test schema generation for complex types (list[str], dict[str, int])."""
    registry = ToolRegistry()

    @registry.tool()
    async def complex_types(tags: list[str], scores: dict[str, int]) -> dict:
        return {"tags": tags, "scores": scores}

    tools = registry.list_tools()
    schema = cast(dict[str, object], tools[0]["inputSchema"])
    props = cast(dict[str, object], schema["properties"])
    tags_schema = cast(dict[str, object], props["tags"])
    items_schema = cast(dict[str, object], tags_schema["items"])

    assert "tags" in props
    assert "scores" in props
    assert tags_schema["type"] == "array"
    assert items_schema["type"] == "string"
    assert cast(dict[str, object], props["scores"])["type"] == "object"


@pytest.mark.unit
def test_generate_schema_literal_types():
    """Test Literal types become enum in schema."""
    registry = ToolRegistry()

    @registry.tool()
    async def with_literal(action: Literal["create", "update", "delete"]) -> dict:
        return {"action": action}

    tools = registry.list_tools()
    schema = cast(dict[str, object], tools[0]["inputSchema"])
    props = cast(dict[str, object], schema["properties"])
    action_schema = cast(dict[str, object], props["action"])

    assert "action" in props
    assert "enum" in action_schema
    assert set(cast(list[str], action_schema["enum"])) == {
        "create",
        "update",
        "delete",
    }


@pytest.mark.unit
def test_generate_schema_union_types_with_pipe():
    """Test union types with pipe operator (str | int)."""
    registry = ToolRegistry()

    @registry.tool()
    async def with_union(value: str | int) -> dict:
        return {"value": value}

    tools = registry.list_tools()
    schema = cast(dict[str, object], tools[0]["inputSchema"])
    props = cast(dict[str, object], schema["properties"])
    value_schema = cast(dict[str, object], props["value"])

    assert "value" in props
    # Union types generate anyOf in JSON schema
    assert "anyOf" in value_schema


@pytest.mark.unit
def test_generate_schema_no_parameters():
    """Test functions with no parameters return empty properties."""
    registry = ToolRegistry()

    @registry.tool()
    async def no_params() -> dict:
        return {"status": "ok"}

    tools = registry.list_tools()
    schema = cast(dict[str, object], tools[0]["inputSchema"])

    assert schema["type"] == "object"
    assert schema["properties"] == {}
    assert schema["required"] == []


# ToolRegistry.list_tools() tests


@pytest.mark.unit
def test_list_tools_empty_registry():
    """Test listing tools from empty registry returns empty list."""
    registry = ToolRegistry()

    tools = registry.list_tools()

    assert tools == []
    assert isinstance(tools, list)
    assert len(tools) == 0


@pytest.mark.unit
def test_list_tools_multiple_tools():
    """Test listing multiple registered tools."""
    registry = ToolRegistry()

    @registry.tool()
    async def tool_one(param1: str) -> str:
        """First tool."""
        return param1

    @registry.tool()
    async def tool_two(param2: int) -> int:
        """Second tool."""
        return param2

    @registry.tool()
    async def tool_three(param3: bool) -> bool:
        """Third tool."""
        return param3

    tools = registry.list_tools()

    assert len(tools) == 3
    tool_names = {tool["name"] for tool in tools}
    assert tool_names == {"tool_one", "tool_two", "tool_three"}


# ToolRegistry._call_tool() tests


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_not_found():
    """Test calling tool that doesn't exist raises MCPError -32602."""
    registry = ToolRegistry()

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("nonexistent", {})

    assert exc_info.value.code == -32602
    assert "Tool not found" in exc_info.value.message
    assert "nonexistent" in exc_info.value.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_success():
    """Test calling tool with correct arguments."""
    registry = ToolRegistry()

    @registry.tool()
    async def add(a: int, b: int) -> int:
        return a + b

    result = await registry._call_tool("add", {"a": 5, "b": 3})

    assert result == 8


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_missing_required_argument():
    """Test calling tool with missing required argument raises MCPError -32602."""
    registry = ToolRegistry()

    @registry.tool()
    async def requires_param(required: str) -> str:
        return required

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("requires_param", {})

    assert exc_info.value.code == -32602
    assert "Invalid arguments" in exc_info.value.message


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("mid_stream", [False, True], ids=["before_first_yield", "mid_stream"])
async def test_call_tool_generator_reraises_mcperror_unchanged(mid_stream: bool) -> None:
    """An MCPError raised by a generator tool propagates as the same object."""
    registry = ToolRegistry()
    original = MCPError(code=-32021, message="capability missing", data={"requiredCapabilities": {"x": {}}})

    @registry.tool()
    async def gen_raises_mcp() -> AsyncGenerator[dict]:
        if mid_stream:
            yield {"partial": True}
        raise original
        yield {}  # pragma: no cover

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("gen_raises_mcp", {})

    assert exc_info.value is original
    assert exc_info.value.code == -32021
    assert exc_info.value.data == {"requiredCapabilities": {"x": {}}}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_reraises_mcperror():
    """Test calling tool that raises MCPError re-raises without wrapping."""
    registry = ToolRegistry()

    @registry.tool()
    async def raises_mcp() -> dict:
        raise MCPError(code=-32001, message="Custom MCP error")

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("raises_mcp", {})

    # Should be the original MCPError, not wrapped
    assert exc_info.value.code == -32001
    assert exc_info.value.message == "Custom MCP error"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_reraises_toolerror():
    """Test calling tool that raises ToolError re-raises without wrapping.

    Note: ToolError is handled at the router layer (not registry layer).
    The registry re-raises ToolError without wrapping so the router can
    convert it to isError: true response.
    """
    registry = ToolRegistry()

    @registry.tool()
    async def raises_tool() -> dict:
        raise ToolError(message="File not found", details={"path": "/test/file.txt"})

    with pytest.raises(ToolError) as exc_info:
        await registry._call_tool("raises_tool", {})

    # ToolError is re-raised without wrapping
    assert exc_info.value.message == "File not found"
    assert exc_info.value.details == {"path": "/test/file.txt"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_wraps_other_exceptions():
    """Test calling tool that raises other Exception wraps in MCPError -32603."""
    registry = ToolRegistry()

    @registry.tool()
    async def raises_generic() -> dict:
        raise ValueError("Something went wrong")

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("raises_generic", {})

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Tool execution failed"
    assert "Something went wrong" not in exc_info.value.message


# Additional integration tests


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_with_literal_parameter():
    """Test tool with Literal parameter type."""
    registry = ToolRegistry()

    @registry.tool()
    async def create_task(action: Literal["create", "update", "delete"], priority: int = 1) -> dict[str, object]:
        return {"action": action, "priority": priority}

    result = cast(
        dict[str, object],
        await registry._call_tool("create_task", {"action": "create", "priority": 5}),
    )

    assert result["action"] == "create"
    assert result["priority"] == 5


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_with_list_parameter():
    """Test tool with list parameter."""
    registry = ToolRegistry()

    @registry.tool()
    async def sum_values(values: list[int]) -> int:
        return sum(values)

    result = await registry._call_tool("sum_values", {"values": [1, 2, 3, 4, 5]})

    assert result == 15


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_with_dict_parameter():
    """Test tool with dict parameter."""
    registry = ToolRegistry()

    @registry.tool()
    async def process_config(config: dict[str, object]) -> dict[str, object]:
        return {"processed": True, "config": config}

    result = cast(
        dict[str, object],
        await registry._call_tool("process_config", {"config": {"key": "value", "number": 42}}),
    )
    config = cast(dict[str, object], result["config"])

    assert result["processed"] is True
    assert config["key"] == "value"
    assert config["number"] == 42


@pytest.mark.unit
def test_multiple_registries_independent():
    """Test multiple registries are independent."""
    registry1 = ToolRegistry()
    registry2 = ToolRegistry()

    @registry1.tool()
    async def tool1(param: str) -> str:
        return param

    @registry2.tool()
    async def tool2(param: str) -> str:
        return param

    tools1 = registry1.list_tools()
    tools2 = registry2.list_tools()

    assert len(tools1) == 1
    assert len(tools2) == 1
    assert tools1[0]["name"] == "tool1"
    assert tools2[0]["name"] == "tool2"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_with_none_default():
    """Test tool with None as default value."""
    registry = ToolRegistry()

    @registry.tool()
    async def optional_param(required: str, optional: str | None = None) -> dict:
        return {"required": required, "optional": optional}

    # Call without optional parameter
    result1 = cast(dict[str, object], await registry._call_tool("optional_param", {"required": "test"}))
    assert result1["required"] == "test"
    assert result1["optional"] is None

    # Call with optional parameter
    result2 = cast(
        dict[str, object],
        await registry._call_tool("optional_param", {"required": "test", "optional": "value"}),
    )
    assert result2["required"] == "test"
    assert result2["optional"] == "value"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_preserves_return_types():
    """Test that _call_tool preserves various return types."""
    registry = ToolRegistry()

    @registry.tool()
    async def return_string() -> str:
        return "hello"

    @registry.tool()
    async def return_int() -> int:
        return 42

    @registry.tool()
    async def return_bool() -> bool:
        return True

    @registry.tool()
    async def return_dict() -> dict:
        return {"key": "value"}

    @registry.tool()
    async def return_list() -> list:
        return [1, 2, 3]

    assert await registry._call_tool("return_string", {}) == "hello"
    assert await registry._call_tool("return_int", {}) == 42
    assert await registry._call_tool("return_bool", {}) is True
    assert await registry._call_tool("return_dict", {}) == {"key": "value"}
    assert await registry._call_tool("return_list", {}) == [1, 2, 3]


# varargs schema exclusion


@pytest.mark.unit
def test_register_tool_with_varargs_schema_excludes_varargs():
    """Test *args and **kwargs are excluded from generated schema properties."""
    registry = ToolRegistry()

    @registry.tool()
    async def my_tool(*args, **kwargs):
        pass

    tool = registry._tools["my_tool"]
    properties = cast(dict[str, object], tool.input_schema.get("properties", {}))
    assert "args" not in properties
    assert "kwargs" not in properties


# unannotated param defaults to string


@pytest.mark.unit
def test_register_tool_with_unannotated_param_defaults_to_str():
    """Test that a parameter with no type annotation defaults to string in schema."""
    registry = ToolRegistry()

    @registry.tool()
    async def my_tool(x) -> dict:
        return {"x": x}

    tools = registry.list_tools()
    schema = cast(dict[str, object], tools[0]["inputSchema"])
    props = cast(dict[str, object], schema["properties"])
    assert cast(dict[str, object], props["x"])["type"] == "string"


# tool name rules


@pytest.mark.unit
def test_register_duplicate_tool_name_raises_and_keeps_first():
    """A second registration under an existing name raises and leaves the first intact."""
    registry = ToolRegistry()

    @registry.tool(name="same_name")
    async def first_handler() -> str:
        return "first"

    with pytest.raises(ValueError, match="same_name") as excinfo:

        @registry.tool(name="same_name")
        async def second_handler() -> str:
            return "second"

    assert "first_handler" in str(excinfo.value)
    assert registry._tools["same_name"].handler is first_handler
    assert len(registry.list_tools()) == 1


@pytest.mark.unit
def test_register_explicit_name_colliding_with_default_name_raises():
    """An explicit name that equals another function's default name is a duplicate."""
    registry = ToolRegistry()

    @registry.tool()
    async def lookup() -> str:
        return "first"

    with pytest.raises(ValueError, match="lookup"):

        @registry.tool(name="lookup")
        async def other() -> str:
            return "second"

    assert registry._tools["lookup"].handler is lookup
    assert len(registry.list_tools()) == 1


@pytest.mark.unit
def test_tool_decorator_without_parentheses_raises_type_error():
    """Using @registry.tool without parentheses fails at once and registers nothing."""
    registry = ToolRegistry()

    async def handler() -> str:
        return "x"

    with pytest.raises(TypeError, match=r"@tool\(\)"):
        registry.tool(handler)  # ty: ignore[invalid-argument-type]

    assert registry.list_tools() == []


@pytest.mark.unit
@pytest.mark.parametrize("bad_name", ["", "my tool!", "a" * 129, "grüße", "scopes:x", "a/b", " x", 123])
def test_tool_name_outside_mcp_format_raises(bad_name: object):
    """A name outside 1-128 ASCII chars of [A-Za-z0-9_.-] raises ValueError and registers nothing."""
    registry = ToolRegistry()

    async def handler() -> str:
        return "x"

    with pytest.raises(ValueError, match=r"A-Za-z0-9_\.-"):
        registry.tool(name=bad_name)(handler)  # ty: ignore[invalid-argument-type]

    assert registry.list_tools() == []


@pytest.mark.unit
@pytest.mark.parametrize("good_name", ["a", "a" * 128, "getUser", "DATA_EXPORT_v2", "admin.tools.list", "123", "-"])
def test_tool_name_in_mcp_format_is_accepted(good_name: str):
    """Names within the MCP format are registered as given."""
    registry = ToolRegistry()

    @registry.tool(name=good_name)
    async def handler() -> str:
        return "x"

    assert registry._tools[good_name].handler is handler


@pytest.mark.unit
def test_tool_default_name_from_non_ascii_function_raises():
    """A function whose own name is not valid MCP format asks for an explicit name."""
    registry = ToolRegistry()

    async def grüße() -> str:
        return "x"

    with pytest.raises(ValueError, match="pass name=") as excinfo:
        registry.tool()(grüße)

    assert "grüße" in str(excinfo.value)
    assert registry.list_tools() == []


# Depends(None) does not raise AttributeError


@pytest.mark.unit
def test_tool_decorator_rejects_depends_without_function_or_type():
    """Depends() with no function and no annotation to derive one from fails at decoration."""
    registry = ToolRegistry()

    async def my_tool(x: int, dep=Depends(None)) -> int:
        return x

    with pytest.raises(ValueError, match="my_tool: Parameter 'dep' uses Depends\\(\\) without a function"):
        registry.tool()(my_tool)


# Phase 3 gap-closure tests


# Line 42: _is_type_or_contains_type __name__ string-match branch


@pytest.mark.unit
def test_is_type_or_contains_type_name_match():
    """Test _is_type_or_contains_type returns True when __name__ matches type_name.

    Line 42 fires when the annotation is not the same object as target_type
    but has a __name__ attribute equal to type_name.
    """
    from fastapi_mcp_router.injection import _is_type_or_contains_type

    # Create a fake class with matching __name__ but different identity
    class Request:
        pass

    Request.__module__ = "starlette.requests"

    from fastapi import Request as RealRequest

    assert Request is not RealRequest
    result = _is_type_or_contains_type(Request, RealRequest, "Request")
    assert result is True


# Line 349: _generate_schema continue for "self" parameter on unbound method


@pytest.mark.unit
def test_generate_schema_filters_self_from_unbound_method():
    """Test _generate_schema skips 'self' when called on an unbound method.

    Line 349 fires when sig.parameters contains 'self'; the unbound method
    path exposes self in inspect.signature unlike a wrapper async def.
    """
    registry = ToolRegistry()

    class MyService:
        async def handle(self, value: str) -> str:
            return value

    # Calling _generate_schema on the unbound method includes "self" in sig
    schema = registry._generate_schema(MyService.handle)
    props = cast(dict[str, object], schema.get("properties", {}))
    assert "self" not in props
    assert "value" in props


# Line 355: _generate_schema continue for Depends() default parameter


@pytest.mark.unit
def test_generate_schema_filters_depends_parameter():
    """Test _generate_schema skips parameters with Depends() defaults.

    Line 355 fires when param.default.__class__.__name__ == 'Depends';
    this confirms the continue on line 355 is reached.
    """
    registry = ToolRegistry()

    async def my_func(value: str, user: str = Depends(lambda: "anon")) -> str:
        return value

    schema = registry._generate_schema(my_func)
    props = cast(dict[str, object], schema.get("properties", {}))
    assert "value" in props
    assert "user" not in props


# Lines 578-580: _call_tool raises MCPError when required Request param has no request


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_raises_mcp_error_when_request_required_but_none():
    """Test _call_tool raises MCPError(-32603) when a required Request param has no request.

    Lines 578-580 fire when param annotation matches Request, request is None,
    and param.default is Parameter.empty (no default provided).
    """
    from fastapi import Request

    registry = ToolRegistry()

    @registry.tool()
    async def needs_request(req: Request) -> str:
        return "ok"

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("needs_request", {}, request=None, background_tasks=None)

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Tool needs_request requires Request but none provided"


# ProgressCallback injection behavior


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_injects_progress_callback_when_provided():
    """Test _call_tool injects a supplied progress_callback into the tool handler.

    When progress_callback is provided and the tool has a progress parameter,
    the callable is forwarded so the tool can call it.
    """
    from fastapi_mcp_router import ProgressCallback

    registry = ToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def tool_with_progress(progress: ProgressCallback) -> str:
        """Tool that captures its injected progress callable."""
        received.append(progress)
        return "done"

    async def my_callback(current: int, total: int, message: str | None) -> None:
        pass

    await registry._call_tool("tool_with_progress", {}, progress_callback=my_callback)

    assert len(received) == 1
    assert received[0] is my_callback


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_injects_noop_progress_callback_when_none():
    """Test _call_tool injects a no-op async callable when progress_callback is None.

    The tool must receive an awaitable callable it can call unconditionally,
    even when the caller passes no progress_callback.
    """
    from fastapi_mcp_router import ProgressCallback

    registry = ToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def tool_with_progress(progress: ProgressCallback) -> str:
        """Tool that captures its injected progress callable."""
        received.append(progress)
        await progress(1, 10, None)
        return "done"

    result = await registry._call_tool("tool_with_progress", {}, progress_callback=None)

    assert result == "done"
    assert len(received) == 1
    # No-op must be async callable (awaitable)
    assert iscoroutinefunction(received[0])


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_progress_callback_ignored_without_progress_param():
    """Test passing progress_callback does not affect tools without a progress parameter.

    Tools that have no ProgressCallback parameter must execute normally
    regardless of whether progress_callback is supplied.
    """
    registry = ToolRegistry()

    @registry.tool()
    async def simple_tool(value: str) -> str:
        """Tool without a progress parameter."""
        return value.upper()

    async def my_callback(current: int, total: int, message: str | None) -> None:
        pass

    result = await registry._call_tool(
        "simple_tool",
        {"value": "hello"},
        progress_callback=my_callback,
    )

    assert result == "HELLO"


# title/icons tests


@pytest.mark.unit
def test_list_tools_omits_title_when_not_set():
    """Test tool registered without a title has no title key (never defaulted to name)."""
    registry = ToolRegistry()

    @registry.tool()
    async def untitled_tool(name: str) -> str:
        """No title."""
        return name

    tools = registry.list_tools()

    assert "title" not in tools[0]


@pytest.mark.unit
def test_list_tools_format_includes_optional_fields_when_set():
    """Test emitted dict carries name/description/title/inputSchema/annotations/outputSchema."""
    registry = ToolRegistry()

    @registry.tool(
        title="Analyzer",
        annotations=ToolAnnotations(readOnlyHint=True, title="Analyze"),
        output_schema=_AnalysisOutput,
    )
    async def analyze_tool(text: str) -> dict:
        """Analyze text."""
        return {}

    tools = registry.list_tools()
    tool = tools[0]

    assert tool["name"] == "analyze_tool"
    assert tool["description"] == "Analyze text."
    assert tool["title"] == "Analyzer"
    assert "inputSchema" in tool
    tool_annotations = cast(dict, tool["annotations"])
    assert tool_annotations["readOnlyHint"] is True
    assert tool_annotations["title"] == "Analyze"
    assert "outputSchema" in tool


@pytest.mark.unit
def test_list_tools_emits_all_typed_annotation_hints():
    """Test readOnlyHint/destructiveHint/idempotentHint/openWorldHint all appear in annotations."""
    registry = ToolRegistry()

    @registry.tool(
        annotations=ToolAnnotations(
            readOnlyHint=False,
            destructiveHint=True,
            idempotentHint=True,
            openWorldHint=True,
        )
    )
    async def risky_tool(value: str) -> str:
        """Tool with all typed annotation hints."""
        return value

    tools = registry.list_tools()
    tool_annotations = cast(dict, tools[0]["annotations"])

    assert tool_annotations["readOnlyHint"] is False
    assert tool_annotations["destructiveHint"] is True
    assert tool_annotations["idempotentHint"] is True
    assert tool_annotations["openWorldHint"] is True


@pytest.mark.unit
@pytest.mark.parametrize("protocol_version", [None, "2025-06-18"])
def test_list_tools_omits_icons_below_negotiated_version(protocol_version):
    """Test icons are omitted when negotiated version is below 2025-11-25."""
    registry = ToolRegistry()

    @registry.tool(icons=[Icon(src="https://example.com/icon.png")])
    async def icon_tool() -> str:
        """Tool with icon."""
        return "ok"

    tools = registry.list_tools(protocol_version=protocol_version)

    assert "icons" not in tools[0]


@pytest.mark.unit
def test_tool_annotations_model_forbids_unknown_keys():
    """ToolAnnotations rejects an unknown/vendor key at model validation."""
    with pytest.raises(ValidationError, match="vendor:acme:priority"):
        ToolAnnotations.model_validate({"readOnlyHint": True, "vendor:acme:priority": "high"})


@pytest.mark.unit
def test_tool_rejects_dict_annotations():
    """A dict for annotations raises ValueError naming ToolAnnotations."""
    registry = ToolRegistry()

    with pytest.raises(ValueError, match="ToolAnnotations"):

        @registry.tool(annotations={"readOnlyHint": True})  # ty: ignore[invalid-argument-type]
        async def annotated_tool(value: str) -> str:
            """Tool with dict annotations."""
            return value


@pytest.mark.unit
def test_tool_rejects_dict_icons():
    """A dict icons entry raises ValueError naming Icon."""
    registry = ToolRegistry()

    with pytest.raises(ValueError, match="Icon"):

        @registry.tool(icons=[{"src": "https://example.com/icon.png"}])  # ty: ignore[invalid-argument-type]
        async def icon_tool() -> str:
            """Tool with dict icons."""
            return "ok"


@pytest.mark.unit
@pytest.mark.parametrize(
    "src,expected_scheme",
    [
        pytest.param("file:///etc/passwd", "file", id="file-scheme"),
    ],
)
def test_tool_icon_with_disallowed_scheme_rejected_at_icon_construction(src: str, expected_scheme: str):
    """Icon(src=...) rejects a non-HTTPS/data: src before it reaches the tool decorator.

    The error names the disallowed scheme.
    """
    registry = ToolRegistry()

    with pytest.raises(ValidationError, match=expected_scheme):

        @registry.tool(icons=[Icon(src=src)])
        async def icon_tool() -> str:
            """Tool with a disallowed icon scheme."""
            return "ok"


@pytest.mark.unit
@pytest.mark.parametrize(
    "src",
    [
        pytest.param(
            "data:text/html;base64," + base64.b64encode(b"<script>alert(1)</script>").decode(),
            id="base64-html-script",
        ),
        pytest.param("data:,<script>alert(1)</script>", id="no-media-type-script"),
        pytest.param("data:image/png,<script>alert(1)</script>", id="mismatched-media-type-script"),
    ],
)
def test_tool_icon_with_unsafe_svg_payload_rejected_at_icon_construction(src: str):
    """Icon(src=...) rejects an executable-content src before it reaches the tool decorator.

    The scan runs regardless of the declared (or absent) media type.
    """
    registry = ToolRegistry()

    with pytest.raises(ValidationError, match="executable content"):

        @registry.tool(icons=[Icon(src=src)])
        async def icon_tool() -> str:
            """Tool with an unsafe icon payload."""
            return "ok"


@pytest.mark.unit
def test_icon_model_forbids_unknown_keys():
    """Icon rejects an unknown/vendor key at model validation."""
    with pytest.raises(ValidationError, match="vendor:acme:tier"):
        Icon.model_validate({"src": "https://example.com/icon.png", "vendor:acme:tier": "gold"})


@pytest.mark.unit
def test_tool_icon_valid_https_and_data_uri_survive_registration_and_list_tools():
    """Positive control: valid https:// and data: icons both register and reach list_tools() output."""
    registry = ToolRegistry()

    @registry.tool(
        icons=[
            Icon(src="https://example.com/icon.png"),
            Icon(src="data:image/png;base64,aGVsbG8=", mime_type="image/png"),
        ]
    )
    async def icon_tool() -> str:
        """Tool with both a https and data: icon."""
        return "ok"

    tools = registry.list_tools(protocol_version="2025-11-25")
    icons = cast(list[dict], tools[0]["icons"])

    assert icons[0] == {"src": "https://example.com/icon.png"}
    assert icons[1] == {"src": "data:image/png;base64,aGVsbG8=", "mimeType": "image/png"}


@pytest.mark.unit
def test_tool_context_param_absent_from_input_schema():
    """ToolContext parameters are injected at call time and never exposed to clients."""
    from fastapi_mcp_router import ToolContext

    registry = ToolRegistry()

    @registry.tool()
    async def tool_with_context(value: str, ctx: ToolContext) -> str:
        """Tool with an injected context."""
        return value

    schema = cast(dict[str, object], registry.list_tools()[0]["inputSchema"])
    props = cast(dict[str, object], schema["properties"])

    assert "value" in props
    assert "ctx" not in props
    assert schema["required"] == ["value"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_injects_detached_tool_context_when_none_passed():
    """Without a supplied context, tools receive a detached ToolContext instance."""
    from fastapi_mcp_router import ToolContext

    registry = ToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def tool_with_context(ctx: ToolContext) -> str:
        """Tool capturing its context."""
        received.append(ctx)
        return "done"

    await registry._call_tool("tool_with_context", {})

    assert len(received) == 1
    assert isinstance(received[0], ToolContext)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_injects_passed_tool_context_by_identity():
    """A supplied tool_context is injected unchanged."""
    from fastapi_mcp_router import ToolContext

    registry = ToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def tool_with_context(ctx: ToolContext) -> str:
        """Tool capturing its context."""
        received.append(ctx)
        return "done"

    context = ToolContext()
    await registry._call_tool("tool_with_context", {}, tool_context=context)

    assert received[0] is context


@pytest.mark.unit
def test_optional_tool_context_and_sampling_manager_absent_from_input_schema():
    """`ToolContext | None` and `SamplingManager | None` parameters are excluded from the schema."""
    from fastapi_mcp_router import ToolContext
    from fastapi_mcp_router.session import SamplingManager

    registry = ToolRegistry()

    @registry.tool()
    async def optional_tool(
        value: str,
        ctx: ToolContext | None = None,
        sm: SamplingManager | None = None,
    ) -> str:
        """Tool with optional injected parameters."""
        return value

    schema = cast(dict[str, object], registry.list_tools()[0]["inputSchema"])
    props = cast(dict[str, object], schema["properties"])

    assert list(props) == ["value"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_injects_passed_context_for_optional_tool_context():
    """A supplied tool_context is injected into a `ToolContext | None` parameter."""
    from fastapi_mcp_router import ToolContext

    registry = ToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def optional_tool(ctx: ToolContext | None = None) -> str:
        """Tool capturing its optional context."""
        received.append(ctx)
        return "done"

    context = ToolContext()
    await registry._call_tool("optional_tool", {}, tool_context=context)

    assert received[0] is context


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_injects_default_context_for_optional_tool_context_when_not_passed():
    """Without a supplied context, `ToolContext | None` receives a ToolContext instance."""
    from fastapi_mcp_router import ToolContext

    registry = ToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def optional_tool(ctx: ToolContext | None = None) -> str:
        """Tool capturing its optional context."""
        received.append(ctx)
        return "done"

    await registry._call_tool("optional_tool", {})

    assert isinstance(received[0], ToolContext)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_optional_sampling_manager_without_default_receives_none():
    """`SamplingManager | None` with no default gets None when no manager is configured."""
    from fastapi_mcp_router.session import SamplingManager

    registry = ToolRegistry()
    received: list[object] = ["unset"]

    @registry.tool()
    async def optional_tool(sm: SamplingManager | None) -> str:
        """Tool capturing its optional sampling manager."""
        received[0] = sm
        return "done"

    await registry._call_tool("optional_tool", {})

    assert received[0] is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_required_sampling_manager_without_manager_raises():
    """A non-optional `SamplingManager` parameter still raises when no manager is configured."""
    from fastapi_mcp_router.session import SamplingManager

    registry = ToolRegistry()

    @registry.tool()
    async def required_tool(sm: SamplingManager) -> str:
        """Tool requiring a sampling manager."""
        return "done"

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("required_tool", {})

    assert exc_info.value.code == -32601


@pytest.mark.unit
@pytest.mark.asyncio
async def test_progress_callback_and_sampling_manager_injection_still_work():
    """ProgressCallback and SamplingManager injection is unaffected by ToolContext support."""
    from fastapi_mcp_router import InMemorySessionStore, ProgressCallback
    from fastapi_mcp_router.session import SamplingManager

    registry = ToolRegistry()
    received: dict[str, object] = {}

    @registry.tool()
    async def mixed_tool(progress: ProgressCallback, sampling: SamplingManager) -> str:
        """Tool capturing both injected objects."""
        received["progress"] = progress
        received["sampling"] = sampling
        return "done"

    async def my_callback(current: int, total: int, message: str | None) -> None:
        pass

    manager = SamplingManager(InMemorySessionStore(), sampling_enabled=True)
    await registry._call_tool("mixed_tool", {}, progress_callback=my_callback, sampling_manager=manager)

    assert received["progress"] is my_callback
    assert received["sampling"] is manager


@pytest.mark.unit
def test_mcp_header_map_from_explicit_input_model():
    """x-mcp-header on a field of an input_schema model populates the header map."""

    class Args(BaseModel):
        count: int = Field(json_schema_extra={"x-mcp-header": "Count"})
        other: str = ""

    registry = ToolRegistry()

    @registry.tool(input_schema=Args)
    async def my_tool(count: int, other: str = "") -> dict:
        return {}

    assert registry._get_raw_tools()[0].mcp_headers == {"count": "Count"}


@pytest.mark.unit
def test_mcp_header_map_empty_without_annotations():
    """Tools without x-mcp-header get an empty header map."""
    registry = ToolRegistry()

    @registry.tool()
    async def my_tool(a: str) -> dict:
        return {}

    assert registry._get_raw_tools()[0].mcp_headers == {}


@pytest.mark.unit
@pytest.mark.parametrize(
    "properties",
    [
        {"a": {"type": "string", "x-mcp-header": ""}},
        {"a": {"type": "string", "x-mcp-header": "Bad:Name"}},
        {"a": {"type": "string", "x-mcp-header": "Bad Name"}},
        {"a": {"type": "string", "x-mcp-header": "Région"}},
        {"a": {"type": "string", "x-mcp-header": "Bad/Name"}},
        {"a": {"type": "string", "x-mcp-header": "Bad(Name)"}},
        {"a": {"type": "string", "x-mcp-header": 'Bad"Name'}},
        {"a": {"type": "string", "x-mcp-header": "Bad@Name"}},
        {"a": {"type": "string", "x-mcp-header": "Bad,Name"}},
        {"a": {"type": "string", "x-mcp-header": "Bad;Name"}},
        {"a": {"type": "string", "x-mcp-header": "Region"}, "b": {"type": "string", "x-mcp-header": "region"}},
        {"a": {"type": "object", "x-mcp-header": "Obj"}},
        {"a": {"type": "array", "x-mcp-header": "Arr"}},
    ],
    ids=[
        "empty",
        "colon",
        "space",
        "non-ascii",
        "slash",
        "parens",
        "quote",
        "at",
        "comma",
        "semicolon",
        "duplicate-ignoring-case",
        "object",
        "array",
    ],
)
def test_collect_mcp_headers_rejects_invalid_declaration(properties):
    """Invalid x-mcp-header declarations raise ValueError naming the tool."""
    from fastapi_mcp_router.types import _collect_mcp_headers

    with pytest.raises(ValueError, match="Tool 'my_tool'"):
        _collect_mcp_headers("my_tool", {"type": "object", "properties": properties})


@pytest.mark.unit
def test_tool_decorator_rejects_invalid_x_mcp_header_on_model_field():
    """An invalid x-mcp-header on a model field fails at decoration."""

    class Args(BaseModel):
        a: str = Field(json_schema_extra={"x-mcp-header": "Bad:Name"})

    registry = ToolRegistry()

    with pytest.raises(ValueError, match="valid HTTP token"):

        @registry.tool(input_schema=Args)
        async def my_tool(a: str) -> dict:
            return {}


@pytest.mark.unit
def test_get_tool_returns_registered_definition():
    """_get_tool returns the stored definition itself, with header map populated."""
    registry = ToolRegistry()

    @registry.tool()
    async def x(region: Annotated[str, Field(json_schema_extra={"x-mcp-header": "Region"})], n: int = 1) -> dict:
        return {}

    tool = registry._get_tool("x")

    assert tool is registry._get_raw_tools()[0]
    assert tool is not None
    assert tool.mcp_headers == {"region": "Region"}


@pytest.mark.unit
def test_get_tool_unknown_name_returns_none():
    """_get_tool returns None for an unregistered name."""
    registry = ToolRegistry()

    assert registry._get_tool("missing") is None


# $defs handling in generated input schemas


class _Address(BaseModel):
    street: str


class _Color(Enum):
    RED = "red"
    BLUE = "blue"


class _Node(BaseModel):
    name: str
    children: list["_Node"] = []


def _collect_refs(node: object) -> list[str]:
    """Return every $ref string found anywhere in a JSON-like structure."""
    if isinstance(node, dict):
        refs = [v for k, v in node.items() if k == "$ref" and isinstance(v, str)]
        for value in node.values():
            refs.extend(_collect_refs(value))
        return refs
    if isinstance(node, list):
        return [ref for item in node for ref in _collect_refs(item)]
    return []


def _defined_tool(registry: ToolRegistry, name: str) -> ToolDefinition:
    """Return the registered definition, failing the test when the name is unknown."""
    definition = registry._get_tool(name)
    assert definition is not None
    return definition


def _assert_refs_resolve(schema: dict[str, object]) -> list[str]:
    defs = cast(dict[str, object], schema["$defs"])
    refs = _collect_refs(schema)
    assert refs
    for ref in refs:
        assert ref.startswith("#/$defs/")
        assert ref.removeprefix("#/$defs/") in defs
    return refs


@pytest.mark.unit
def test_nested_model_parameter_emits_resolvable_defs():
    registry = ToolRegistry()

    @registry.tool()
    async def move(address: _Address) -> str:
        return "ok"

    schema = _defined_tool(registry, "move").input_schema
    assert "_Address" in cast(dict[str, object], schema["$defs"])
    _assert_refs_resolve(schema)


@pytest.mark.unit
def test_enum_parameter_emits_resolvable_defs():
    registry = ToolRegistry()

    @registry.tool()
    async def paint(color: _Color) -> str:
        return "ok"

    schema = _defined_tool(registry, "paint").input_schema
    assert "_Color" in cast(dict[str, object], schema["$defs"])
    _assert_refs_resolve(schema)


@pytest.mark.unit
def test_optional_model_parameter_is_anyof_ref_and_null():
    registry = ToolRegistry()

    @registry.tool()
    async def move(address: _Address | None = None) -> str:
        return "ok"

    schema = _defined_tool(registry, "move").input_schema
    prop = cast(dict[str, object], schema["properties"])["address"]
    any_of = cast(dict[str, list[dict[str, object]]], prop)["anyOf"]
    assert {"$ref": "#/$defs/_Address"} in any_of
    assert {"type": "null"} in any_of
    _assert_refs_resolve(schema)


@pytest.mark.unit
def test_recursive_model_parameter_ref_resolves():
    registry = ToolRegistry()

    @registry.tool()
    async def walk(root: _Node) -> str:
        return "ok"

    schema = _defined_tool(registry, "walk").input_schema
    _assert_refs_resolve(schema)


@pytest.mark.unit
def test_tuple_parameter_uses_prefix_items_without_array_items():
    registry = ToolRegistry()

    @registry.tool()
    async def pair(value: tuple[int, str]) -> str:
        return "ok"

    schema = _defined_tool(registry, "pair").input_schema
    prop = cast(dict[str, object], cast(dict[str, object], schema["properties"])["value"])
    assert "prefixItems" in prop
    assert not isinstance(prop.get("items"), list)


@pytest.mark.unit
def test_scalar_tool_schema_has_only_root_keys():
    registry = ToolRegistry()

    @registry.tool()
    async def greet(name: str) -> str:
        return name

    schema = _defined_tool(registry, "greet").input_schema
    assert set(schema) == {"type", "properties", "required", "additionalProperties"}


@pytest.mark.unit
def test_model_with_json_schema_2020_12_keywords_is_listed_with_them():
    from pydantic import ConfigDict, create_model

    address_model = create_model(
        "address",
        __config__=ConfigDict(json_schema_extra={"$anchor": "addressDef"}),
        street=(str | None, None),
        city=(str | None, None),
    )

    class Contact(BaseModel):
        model_config = ConfigDict(
            extra="forbid",
            json_schema_extra={
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "allOf": [{"anyOf": [{"required": ["phone"]}, {"required": ["email"]}]}],
                "if": {"properties": {"contactMethod": {"const": "phone"}}, "required": ["contactMethod"]},
                "then": {"required": ["phone"]},
                "else": {"required": ["email"]},
            },
        )
        name: str | None = None
        address: address_model | None = None  # ty: ignore[invalid-type-form]  # model built dynamically
        contactMethod: Literal["phone", "email"] | None = None
        phone: str | None = None
        email: str | None = None

    registry = ToolRegistry()

    @registry.tool(input_schema=Contact)
    async def contact(**kwargs: object) -> str:
        return "ok"

    schema = cast(dict[str, object], registry.list_tools()[0]["inputSchema"])
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert cast(dict[str, dict[str, object]], schema["$defs"])["address"]["$anchor"] == "addressDef"
    assert schema["additionalProperties"] is False
    assert schema["allOf"] == [{"anyOf": [{"required": ["phone"]}, {"required": ["email"]}]}]
    assert schema["then"] == {"required": ["phone"]}
    assert schema["else"] == {"required": ["email"]}
    assert "if" in schema


# Argument validation against the generated params model


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_passes_model_instance_for_model_param():
    registry = ToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def move(address: _Address) -> str:
        received.append(address)
        return "ok"

    await registry._call_tool("move", {"address": {"street": "Main"}})

    assert isinstance(received[0], _Address)
    assert received[0].street == "Main"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_passes_enum_member_for_enum_param():
    registry = ToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def paint(color: _Color) -> str:
        received.append(color)
        return "ok"

    await registry._call_tool("paint", {"color": "red"})

    assert received == [_Color.RED]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_validates_recursive_model_into_nested_instances():
    registry = ToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def walk(root: _Node) -> str:
        received.append(root)
        return "ok"

    await registry._call_tool("walk", {"root": {"name": "a", "children": [{"name": "b"}]}})

    root = cast(_Node, received[0])
    assert isinstance(root.children[0], _Node)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_coerces_scalar_in_lax_mode():
    registry = ToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def count(a: int) -> int:
        received.append(a)
        return a

    await registry._call_tool("count", {"a": "5"})

    assert received == [5]
    assert type(received[0]) is int


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_invalid_scalar_raises_invalid_arguments_without_running_handler():
    from fastapi_mcp_router.exceptions import _InvalidToolArguments

    registry = ToolRegistry()
    called: list[bool] = []

    @registry.tool()
    async def count(a: int) -> int:
        called.append(True)
        return a

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("count", {"a": "abc"})

    assert exc_info.value.code == -32602
    assert isinstance(exc_info.value, _InvalidToolArguments)
    assert exc_info.value.message.startswith("Invalid arguments: ")
    assert "a: " in exc_info.value.message
    assert "abc" not in exc_info.value.message
    assert called == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_nested_error_location_is_dot_joined():
    registry = ToolRegistry()

    @registry.tool()
    async def move(address: _Address) -> str:
        return "ok"

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("move", {"address": {"street": 5.5}})

    assert exc_info.value.code == -32602
    assert "address.street: " in exc_info.value.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_rejects_unknown_key_without_var_keyword():
    registry = ToolRegistry()

    @registry.tool()
    async def echo(a: int) -> int:
        return a

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("echo", {"a": 1, "bogus": 2})

    assert exc_info.value.code == -32602
    assert "bogus: Extra inputs are not permitted" in exc_info.value.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_passes_unknown_key_raw_with_var_keyword():
    registry = ToolRegistry()
    received: list[dict[str, object]] = []

    @registry.tool()
    async def echo(a: int, **kwargs: object) -> int:
        received.append(kwargs)
        return a

    await registry._call_tool("echo", {"a": "1", "extra": {"k": "v"}})

    assert received == [{"extra": {"k": "v"}}]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_omitted_optional_param_receives_handler_default_object():
    registry = ToolRegistry()
    default = _Address(street="Default")
    received: list[object] = []

    @registry.tool()
    async def move(address: _Address = default) -> str:
        received.append(address)
        return "ok"

    await registry._call_tool("move", {})

    assert received[0] is default


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_does_not_mutate_arguments():
    import copy

    registry = ToolRegistry()

    @registry.tool()
    async def move(address: _Address, n: int = 0) -> str:
        return "ok"

    arguments: dict[str, object] = {"address": {"street": "Main"}, "n": "3"}
    snapshot = copy.deepcopy(arguments)

    await registry._call_tool("move", arguments)

    assert arguments == snapshot


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_input_schema_model_validates_nested_model_value():
    class MoveArgs(BaseModel):
        address: _Address

    registry = ToolRegistry()
    received: list[object] = []

    @registry.tool(input_schema=MoveArgs)
    async def move(address: _Address) -> str:
        received.append(address)
        return "ok"

    await registry._call_tool("move", {"address": {"street": "Main"}})

    assert received == [_Address(street="Main")]
    assert _defined_tool(registry, "move").arguments_model is MoveArgs


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_input_schema_empty_model_with_var_keyword_receives_raw_values():
    class NoFields(BaseModel):
        pass

    registry = ToolRegistry()
    received: list[dict[str, object]] = []

    @registry.tool(input_schema=NoFields)
    async def anything(**kwargs: object) -> str:
        received.append(kwargs)
        return "ok"

    await registry._call_tool("anything", {"a": "1", "b": [1]})

    assert received == [{"a": "1", "b": [1]}]


@pytest.mark.unit
def test_generated_schema_tools_store_arguments_model_including_no_param_tools():
    registry = ToolRegistry()

    @registry.tool()
    async def noargs() -> str:
        return "ok"

    assert _defined_tool(registry, "noargs").arguments_model is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_still_injects_tool_context_and_depends():
    from fastapi_mcp_router.session import ToolContext

    registry = ToolRegistry()
    received: list[object] = []

    def get_dep() -> str:
        return "dep"

    @registry.tool()
    async def mixed(a: int, ctx: ToolContext, dep: str = Depends(get_dep)) -> str:
        received.extend([a, ctx, dep])
        return "ok"

    await registry._call_tool("mixed", {"a": "2"})

    assert received[0] == 2
    assert isinstance(received[1], ToolContext)
    assert received[2] == "dep"

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("mixed", {"a": 1, "ctx": "x"})
    assert exc_info.value.code == -32602
    assert "ctx: Extra inputs are not permitted" in exc_info.value.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_handler_body_validation_error_stays_internal_error():
    registry = ToolRegistry()

    @registry.tool()
    async def boom(a: int) -> int:
        _Address.model_validate({})
        return a

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("boom", {"a": 1})

    assert exc_info.value.code == -32603
    assert isinstance(exc_info.value.__cause__, ValidationError)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_generator_validates_before_iterating():
    from collections.abc import AsyncGenerator

    registry = ToolRegistry()
    started: list[bool] = []

    @registry.tool()
    async def stream(n: int) -> AsyncGenerator[dict, None]:
        started.append(True)
        yield {"n": n}

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("stream", {"n": "abc"}, stateful=True)

    assert exc_info.value.code == -32602
    assert started == []


class _SimpleArgs(BaseModel):
    x: str


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        "helper() missing 1 required positional argument: 'y'",
        "got an unexpected keyword argument 'z'",
        "argument must be str",
    ],
)
async def test_call_tool_body_type_error_is_internal_error(message: str) -> None:
    from fastapi_mcp_router.exceptions import _InvalidToolArguments

    registry = ToolRegistry()

    @registry.tool(input_schema=_SimpleArgs)
    async def bad_tool(x: str) -> str:
        raise TypeError(message)

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("bad_tool", {"x": "a"})

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Tool execution failed"
    assert not isinstance(exc_info.value, _InvalidToolArguments)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [{}, {"x": "a", "extra": 1}], ids=["missing", "unexpected"])
async def test_call_tool_input_schema_argument_mismatch_skips_handler(arguments: dict[str, object]) -> None:
    from fastapi_mcp_router.exceptions import _InvalidToolArguments

    registry = ToolRegistry()
    calls: list[str] = []

    @registry.tool(input_schema=_SimpleArgs)
    async def schema_tool(x: str) -> str:
        calls.append(x)
        return x

    with pytest.raises(_InvalidToolArguments) as exc_info:
        await registry._call_tool("schema_tool", arguments)

    assert exc_info.value.code == -32602
    assert calls == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_input_schema_kwargs_handler_accepts_extra_keys() -> None:
    registry = ToolRegistry()

    @registry.tool(input_schema=_SimpleArgs)
    async def kwargs_tool(x: str, **extra: object) -> dict[str, object]:
        return {"x": x, "extra": extra}

    result = await registry._call_tool("kwargs_tool", {"x": "a", "more": 1})

    assert result == {"x": "a", "extra": {"more": 1}}


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("stateful", [False, True])
async def test_call_tool_input_schema_generator_missing_arg_raises_before_start(stateful: bool) -> None:
    from collections.abc import AsyncGenerator

    from fastapi_mcp_router.exceptions import _InvalidToolArguments

    registry = ToolRegistry()

    @registry.tool(input_schema=_SimpleArgs)
    async def gen_tool(x: str) -> AsyncGenerator[dict[str, object], None]:
        yield {"x": x}

    with pytest.raises(_InvalidToolArguments) as exc_info:
        await registry._call_tool("gen_tool", {}, stateful=stateful)

    assert exc_info.value.code == -32602


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_input_schema_with_context_missing_user_arg() -> None:
    from fastapi_mcp_router import ToolContext
    from fastapi_mcp_router.exceptions import _InvalidToolArguments

    registry = ToolRegistry()

    @registry.tool(input_schema=_SimpleArgs)
    async def ctx_tool(x: str, ctx: ToolContext) -> str:
        return x

    with pytest.raises(_InvalidToolArguments) as exc_info:
        await registry._call_tool("ctx_tool", {})

    assert exc_info.value.code == -32602


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_invalid_arguments_message_caps_entries_at_ten() -> None:
    registry = ToolRegistry()

    @registry.tool()
    async def count(a: int) -> int:
        return a

    arguments: dict[str, object] = {"a": "abc", **{f"extra_{i:02d}": i for i in range(14)}}

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("count", arguments)

    message = exc_info.value.message
    assert message.count("Extra inputs are not permitted") == 9
    assert message.endswith("... and 5 more")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_invalid_arguments_message_truncates_long_entries() -> None:
    registry = ToolRegistry()

    @registry.tool()
    async def count(a: int) -> int:
        return a

    long_key = "k" * 1000

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("count", {"a": 1, long_key: 1})

    message = exc_info.value.message
    assert long_key not in message
    assert len(message) < 300
    assert message.endswith("...")


@pytest.mark.unit
def test_list_tools_omits_non_object_output_schema_before_stateless_version() -> None:
    registry = ToolRegistry()

    @registry.tool(output_schema=_Numbers)
    async def numbers() -> list[int]:
        return [1]

    @registry.tool(output_schema=_RefOutput)
    async def record() -> dict[str, int]:
        return {"id": 1}

    legacy = {t["name"]: t for t in registry.list_tools("2025-11-25")}
    stateless = {t["name"]: t for t in registry.list_tools("2026-07-28")}

    assert "outputSchema" not in legacy["numbers"]
    assert legacy["record"]["outputSchema"] == _RefOutput.model_json_schema(mode="serialization")
    assert stateless["numbers"]["outputSchema"] == _Numbers.model_json_schema(mode="serialization")
    assert stateless["record"]["outputSchema"] == _RefOutput.model_json_schema(mode="serialization")


@pytest.mark.unit
def test_list_tools_keeps_typeless_output_schema_on_legacy_version() -> None:
    registry = ToolRegistry()
    schema = _EitherOutput.model_json_schema(mode="serialization")
    assert "type" not in schema

    @registry.tool(output_schema=_EitherOutput)
    async def either() -> dict[str, int]:
        return {"id": 1}

    legacy = {t["name"]: t for t in registry.list_tools("2025-06-18")}

    assert legacy["either"]["outputSchema"] == schema


@pytest.mark.unit
def test_tool_invalid_task_support_raises_value_error() -> None:
    # Arrange
    registry = ToolRegistry()

    # Act / Assert
    with pytest.raises(ValueError, match="task_support"):

        @registry.tool(task_support=cast(Literal["optional"], "sometimes"))
        async def bad(ctx: ToolContext) -> str:
            return "x"


@pytest.mark.unit
def test_tool_task_support_without_tool_context_raises_value_error() -> None:
    # Arrange
    registry = ToolRegistry()

    # Act / Assert
    with pytest.raises(ValueError, match="ToolContext"):

        @registry.tool(task_support="optional")
        async def no_ctx(value: str) -> str:
            return value


@pytest.mark.unit
def test_shape_tool_emits_task_support_only_when_tasks_enabled_and_not_forbidden() -> None:
    # Arrange
    registry = ToolRegistry()

    @registry.tool(task_support="required")
    async def slow(ctx: ToolContext) -> str:
        return "x"

    @registry.tool()
    async def quick(ctx: ToolContext) -> str:
        return "x"

    slow_def, quick_def = registry._get_raw_tools()

    # Act
    enabled = registry._shape_tool(slow_def, "2026-07-28", tasks_enabled=True)
    disabled = registry._shape_tool(slow_def, "2026-07-28")
    forbidden = registry._shape_tool(quick_def, "2026-07-28", tasks_enabled=True)

    # Assert
    assert enabled["execution"] == {"taskSupport": "required"}
    assert "execution" not in disabled
    assert "execution" not in forbidden


@pytest.mark.unit
def test_list_tools_omits_every_output_schema_before_structured_output_version() -> None:
    registry = ToolRegistry()
    models: dict[str, type[BaseModel]] = {
        "as_object": _RefOutput,
        "as_typeless": _EitherOutput,
        "as_array": _Numbers,
    }
    for name, model in models.items():

        async def handler() -> dict[str, int]:
            return {}

        registry.tool(name=name, output_schema=model)(handler)

    old = registry.list_tools("2025-03-26")

    assert [t["name"] for t in old] == list(models)
    assert all("outputSchema" not in t for t in old)


@pytest.mark.unit
@pytest.mark.parametrize("version", [None, "2025-06-18"])
def test_list_tools_keeps_object_output_schema_when_version_unknown_or_supported(version: str | None) -> None:
    registry = ToolRegistry()

    @registry.tool(output_schema=_RefOutput)
    async def record() -> dict[str, int]:
        return {"id": 1}

    @registry.tool(output_schema=_Numbers)
    async def numbers() -> list[int]:
        return [1]

    tools = {t["name"]: t for t in registry.list_tools(version)}

    assert tools["record"]["outputSchema"] == _RefOutput.model_json_schema(mode="serialization")
    assert "outputSchema" not in tools["numbers"]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("variant", ["coroutine", "generator"])
async def test_call_tool_failure_log_truncates_tool_name(variant: str, caplog: pytest.LogCaptureFixture):
    """A failing tool's long client-visible name is truncated in the error log."""
    registry = ToolRegistry()
    long_name = "t" * 128

    if variant == "coroutine":

        @registry.tool(name=long_name)
        async def failing_tool() -> dict:
            raise ValueError("boom")

    else:

        @registry.tool(name=long_name)
        async def failing_tool() -> AsyncGenerator[dict]:
            raise ValueError("boom")
            yield {}

    with caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.registry"), pytest.raises((MCPError, ToolError)):
        await registry._call_tool(long_name, {})

    messages = [r.getMessage() for r in caplog.records if r.name == "fastapi_mcp_router.registry"]
    assert messages
    assert all(long_name not in m for m in messages)
    assert any("'" + "t" * 79 in m for m in messages)


@pytest.mark.unit
def test_json_text_log_escapes_forged_type_name(caplog: pytest.LogCaptureFixture):
    """A client-influenced type name cannot forge a log line via _json_text."""
    from fastapi_mcp_router.registry import _json_text

    evil = type("Evil\n2026-12-03 INFO forged", (), {})()

    with caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.registry"), pytest.raises(ToolError):
        _json_text(evil)

    assert "\n2026-12-03 INFO forged" not in caplog.text
    assert any("\\n2026-12-03 INFO forged" in r.getMessage() for r in caplog.records)


@pytest.mark.unit
@pytest.mark.parametrize(
    "injected_kind", ["request", "request_optional", "request_annotated", "background", "background_optional"]
)
def test_tool_decorator_excludes_injected_framework_types_from_generated_schema(injected_kind: str):
    """Request and BackgroundTasks params (bare, optional, Annotated) stay out of the generated schema."""
    from fastapi import BackgroundTasks, Request

    registry = ToolRegistry()

    if injected_kind == "request":

        async def handler(query: str, req: Request) -> str:
            return query

    elif injected_kind == "request_optional":

        async def handler(query: str, req: Request | None = None) -> str:
            return query

    elif injected_kind == "request_annotated":

        async def handler(query: str, req: Annotated[Request, "meta"]) -> str:
            return query

    elif injected_kind == "background":

        async def handler(query: str, req: BackgroundTasks) -> str:
            return query

    else:

        async def handler(query: str, req: BackgroundTasks | None = None) -> str:
            return query

    registry.tool()(handler)

    definition = registry._tools["handler"]
    schema = definition.input_schema
    assert set(cast(dict[str, object], schema["properties"])) == {"query"}
    assert "req" not in cast(list[str], schema.get("required", []))
    assert "req" not in definition.arguments_model.model_fields


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_injects_request_with_generated_schema():
    """A Request passed to _call_tool reaches a handler that uses the generated schema."""
    from fastapi import Request

    registry = ToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def handler(query: str, req: Request) -> str:
        received.append(req)
        return query

    stand_in = cast(Request, object())
    result = await registry._call_tool("handler", {"query": "q"}, request=stand_in, background_tasks=None)

    assert received == [stand_in]
    assert "q" in str(result)


def _annotated_depends_handler_dep() -> str:
    return "sync-user"


async def _annotated_depends_async_dep() -> str:
    return "async-user"


@pytest.mark.unit
def test_generate_schema_filters_annotated_depends_parameter():
    """An ``Annotated[T, Depends(...)]`` parameter stays out of the generated schema."""
    registry = ToolRegistry()

    async def my_func(value: str, user: Annotated[str, Depends(lambda: "anon")]) -> str:
        return value

    schema = registry._generate_schema(my_func)
    props = cast(dict[str, object], schema.get("properties", {}))
    assert "value" in props
    assert "user" not in props


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_resolves_annotated_depends():
    """Sync, async and Request-taking dependencies in Annotated metadata are resolved."""
    from fastapi import Request

    registry = ToolRegistry()
    stand_in = _make_request({})

    def needs_request(request: Request) -> object:
        return request

    @registry.tool()
    async def handler(
        value: str,
        sync_user: Annotated[str, Depends(_annotated_depends_handler_dep)],
        async_user: Annotated[str, Depends(_annotated_depends_async_dep)],
        seen: Annotated[object, Depends(needs_request)],
    ) -> str:
        assert seen is stand_in
        return f"{value}:{sync_user}:{async_user}"

    result = await registry._call_tool("handler", {"value": "v"}, request=stand_in, background_tasks=None)

    assert "v:sync-user:async-user" in str(result)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_rejects_client_value_for_annotated_depends():
    """A client-supplied value for an Annotated Depends parameter is invalid arguments."""
    registry = ToolRegistry()

    @registry.tool()
    async def handler(value: str, user: Annotated[str, Depends(_annotated_depends_handler_dep)]) -> str:
        return value

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("handler", {"value": "v", "user": "mallory"}, request=None, background_tasks=None)

    assert exc_info.value.code == -32602
    assert "user: Extra inputs are not permitted" in exc_info.value.message


@pytest.mark.unit
def test_depends_marker_prefers_default_over_annotated():
    """The default Depends wins over a Depends in Annotated metadata."""
    from inspect import Parameter

    from fastapi_mcp_router.injection import _depends_marker

    default_marker = Depends(_annotated_depends_handler_dep)
    annotated_marker = Depends(_annotated_depends_async_dep)
    param = Parameter(
        "user",
        Parameter.POSITIONAL_OR_KEYWORD,
        default=default_marker,
        annotation=Annotated[str, annotated_marker],
    )

    found = _depends_marker(param)
    assert found is not None
    assert found[0] is default_marker


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind",
    ["request", "background_tasks", "progress", "sampling", "tool_context", "depends_default", "depends_annotated"],
)
async def test_injected_parameters_are_excluded_from_schema(kind: str):
    """A parameter is excluded from the client schema exactly when the call path injects it."""
    from inspect import Parameter

    from fastapi import BackgroundTasks, Request

    from fastapi_mcp_router import ProgressCallback
    from fastapi_mcp_router.injection import (
        _UNMATCHED,
        _dependency_for,
        _framework_value,
        _is_client_parameter,
    )
    from fastapi_mcp_router.session import SamplingManager

    default: object = None
    annotation: object
    if kind == "request":
        annotation = Request
    elif kind == "background_tasks":
        annotation = BackgroundTasks
    elif kind == "progress":
        annotation = ProgressCallback
    elif kind == "sampling":
        annotation = SamplingManager
    elif kind == "tool_context":
        annotation = ToolContext
    elif kind == "depends_default":
        annotation = str
        default = Depends(_annotated_depends_handler_dep)
    else:
        annotation = Annotated[str, Depends(_annotated_depends_handler_dep)]
        default = Parameter.empty
    param = Parameter("p", Parameter.POSITIONAL_OR_KEYWORD, default=default, annotation=annotation)

    framework = _framework_value("t", param, None, None, None, None, None)
    injected = framework is not _UNMATCHED or _dependency_for(param) is not None

    assert injected is not _is_client_parameter("p", param)


def _security_dep() -> str:
    return "secured-user"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["annotated", "default"])
async def test_call_tool_resolves_security_marker_and_hides_it_from_schema(form: str):
    """fastapi.Security counts as a Depends marker, in Annotated metadata and as a default."""
    registry = ToolRegistry()

    if form == "annotated":

        @registry.tool()
        async def handler(value: str, user: Annotated[str, Security(_security_dep)]) -> str:
            return f"{value}:{user}"

    else:

        @registry.tool()
        async def handler(value: str, user: str = Security(_security_dep)) -> str:
            return f"{value}:{user}"

    result = await registry._call_tool("handler", {"value": "v"}, request=None, background_tasks=None)

    assert set(cast(dict[str, object], registry._tools["handler"].input_schema["properties"])) == {"value"}
    assert "v:secured-user" in str(result)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_resolves_optional_annotated_depends():
    """``Annotated[T, Depends(fn)] | None`` is hidden from the schema and resolved."""
    registry = ToolRegistry()

    @registry.tool()
    async def handler(value: str, user: Annotated[str, Depends(_annotated_depends_handler_dep)] | None = None) -> str:
        return f"{value}:{user}"

    result = await registry._call_tool("handler", {"value": "v"}, request=None, background_tasks=None)

    assert set(cast(dict[str, object], registry._tools["handler"].input_schema["properties"])) == {"value"}
    assert "v:sync-user" in str(result)


class _ToolService:
    """Class used as an implicit Depends() dependency."""


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["annotated", "default"])
async def test_call_tool_depends_without_function_uses_annotated_type(form: str):
    """Depends() with no function instantiates the annotated class."""
    registry = ToolRegistry()

    if form == "annotated":

        @registry.tool()
        async def handler(value: str, svc: Annotated[_ToolService, Depends()]) -> str:
            return f"{value}:{type(svc).__name__}"

    else:

        @registry.tool()
        async def handler(value: str, svc: _ToolService = Depends()) -> str:
            return f"{value}:{type(svc).__name__}"

    result = await registry._call_tool("handler", {"value": "v"}, request=None, background_tasks=None)

    assert "v:_ToolService" in str(result)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["background_tasks", "request_default"])
async def test_call_tool_rejects_client_value_for_uninjected_framework_parameter(kind: str):
    """A client value for a router-owned parameter is rejected as invalid params."""
    from fastapi import BackgroundTasks, Request

    registry = ToolRegistry()

    if kind == "background_tasks":

        @registry.tool()
        async def handler(value: str, extra: BackgroundTasks | None = None) -> str:
            return f"{value}:{extra}"

    else:

        @registry.tool()
        async def handler(value: str, extra: Request | None = None) -> str:
            return f"{value}:{extra}"

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("handler", {"value": "v", "extra": "planted"}, request=None, background_tasks=None)

    assert exc_info.value.code == -32602


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["background_tasks", "request_default"])
async def test_call_tool_var_keyword_drops_client_value_for_uninjected_framework_parameter(kind: str):
    """Under **kwargs, a client value for a router-owned parameter never reaches the handler."""
    from fastapi import BackgroundTasks, Request

    registry = ToolRegistry()

    if kind == "background_tasks":

        @registry.tool()
        async def handler(value: str, extra: BackgroundTasks | None = None, **kwargs: object) -> str:
            return f"{value}:{extra}:{kwargs}"

    else:

        @registry.tool()
        async def handler(value: str, extra: Request | None = None, **kwargs: object) -> str:
            return f"{value}:{extra}:{kwargs}"

    result = await registry._call_tool(
        "handler", {"value": "v", "extra": "planted"}, request=None, background_tasks=None
    )

    assert result == "v:None:{}"


@pytest.mark.unit
def test_is_type_or_contains_type_ignores_user_class_named_request():
    """A user class named Request stays a client parameter."""
    from fastapi_mcp_router.injection import _is_injected_annotation

    class Request:
        pass

    assert _is_injected_annotation(Request) is False


@pytest.mark.unit
def test_is_type_or_contains_type_ignores_generic_arguments():
    """list[Request] is a client parameter, not an injected Request."""
    from fastapi import Request

    from fastapi_mcp_router.injection import _is_injected_annotation

    assert _is_injected_annotation(list[Request]) is False
    assert _is_injected_annotation(list[Request] | None) is False


@pytest.mark.unit
def test_tool_decorator_excludes_request_subclass_from_generated_schema():
    """A Request subclass is injected and stays out of the generated schema."""
    from fastapi import Request

    class MyRequest(Request):
        pass

    registry = ToolRegistry()

    @registry.tool()
    async def handler(query: str, req: MyRequest) -> str:
        return query

    assert set(cast(dict[str, object], registry._tools["handler"].input_schema["properties"])) == {"query"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_handles_postponed_annotations():
    """Handlers under ``from __future__ import annotations`` still get Request, BackgroundTasks and Depends."""
    from fastapi import BackgroundTasks

    from tests.postponed_handlers import postponed_handler

    registry = ToolRegistry()
    registry.tool()(postponed_handler)

    result = await registry._call_tool(
        "postponed_handler",
        {"query": "q"},
        request=_make_request({}),
        background_tasks=BackgroundTasks(),
    )

    assert set(cast(dict[str, object], registry._tools["postponed_handler"].input_schema["properties"])) == {"query"}
    assert "q:dep-user" in str(result)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_resolves_depends_when_return_annotation_is_unresolvable():
    """An unresolvable return annotation does not leave Annotated Depends unresolved, so a client cannot choose it."""
    from tests.postponed_handlers import handler_with_unresolvable_return

    registry = ToolRegistry()
    registry.tool()(handler_with_unresolvable_return)

    result = await registry._call_tool(
        "handler_with_unresolvable_return", {"message": "a"}, request=None, background_tasks=None
    )
    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool(
            "handler_with_unresolvable_return",
            {"message": "a", "user": "attacker"},
            request=None,
            background_tasks=None,
        )

    assert "a:dep-user" in str(result)
    assert exc_info.value.code == -32602


@pytest.mark.unit
def test_tool_decorator_rejects_unresolvable_parameter_annotation():
    """A parameter annotation that cannot be evaluated fails at decoration, naming handler and parameter."""
    from tests.postponed_handlers import handler_with_unresolvable_parameter

    registry = ToolRegistry()

    with pytest.raises(
        ValueError, match=r"handler_with_unresolvable_parameter: cannot resolve annotation 'Sequence\[str\]'"
    ):
        registry.tool()(handler_with_unresolvable_parameter)


@pytest.mark.unit
def test_is_injected_annotation_ignores_class_from_module_with_framework_prefix():
    """A class named Request from fastapi_users stays a client parameter."""
    from fastapi_mcp_router.injection import _is_injected_annotation

    class Request:
        pass

    Request.__module__ = "fastapi_users.models"

    assert _is_injected_annotation(Request) is False


def _dep_with_query(q: int) -> int:
    return q


def _dep_with_defaulted_query(q: int = 5) -> int:
    return q


def _dep_with_path(p: Annotated[str, Path()]) -> str:
    return p


def _dep_with_body(b: Annotated[dict, Body()]) -> dict:
    return b


def _dep_with_form(f: Annotated[str, Form()]) -> str:
    return f


def _dep_with_file(f: Annotated[bytes, File()]) -> bytes:
    return f


def _dep_with_response(response: Response) -> str:
    return "x"


def _dep_with_websocket(ws: WebSocket) -> str:
    return "x"


def _dep_nested_query(inner: Annotated[int, Depends(_dep_with_query)]) -> int:
    return inner


@pytest.mark.unit
@pytest.mark.parametrize(
    ("dep", "param", "kind"),
    [
        (_dep_with_query, "q", "query"),
        (_dep_with_defaulted_query, "q", "query"),
        (_dep_with_path, "p", "path"),
        (_dep_with_body, "b", "body"),
        (_dep_with_form, "f", "form"),
        (_dep_with_file, "f", "file"),
        (_dep_with_response, "response", "Response"),
        (_dep_with_websocket, "ws", "WebSocket"),
        (_dep_nested_query, "q", "query"),
    ],
)
def test_build_dependant_rejects_request_bound_parameter_kinds(dep, param: str, kind: str):
    """Dependencies that read query, path, body, form, file, Response or WebSocket are rejected at build time."""
    from fastapi_mcp_router.injection import _build_dependant

    async def handler(value: str, got: Annotated[object, Depends(dep)]) -> str:
        return value

    with pytest.raises(ValueError, match=r"^handler: dependency ") as exc_info:
        _build_dependant("handler", handler)

    assert f"parameter {param!r} is a {kind} parameter" in str(exc_info.value)


@pytest.mark.unit
def test_build_dependant_returns_none_without_depends():
    """A handler with no Depends parameter yields no dependant."""
    from fastapi_mcp_router.injection import _build_dependant

    async def handler(value: str, request: Request) -> str:
        return value

    assert _build_dependant("handler", handler) is None


@pytest.mark.unit
def test_build_dependant_wraps_scope_construction_error():
    """FastAPI construction errors surface as ValueError naming the handler."""
    from fastapi.exceptions import DependencyScopeError

    from fastapi_mcp_router.injection import _build_dependant

    async def inner():
        yield 1

    async def outer(x: Annotated[int, Depends(inner, scope="function")]):
        yield x

    async def handler(o: Annotated[int, Depends(outer, scope="request")]) -> int:
        return o

    with pytest.raises(ValueError, match="handler") as exc_info:
        _build_dependant("handler", handler)

    assert isinstance(exc_info.value.__cause__, DependencyScopeError)


async def _solve(handler, request: Request | None = None) -> dict[str, object]:
    from fastapi_mcp_router.injection import _build_dependant, _solve_handler_dependencies

    dependant = _build_dependant("handler", handler)
    assert dependant is not None
    async with AsyncExitStack() as stack:
        return await _solve_handler_dependencies(dependant, request, None, stack)


def _ok_dep() -> str:
    return "ok"


def _make_request(scope_extra: dict[str, object]) -> Request:
    scope: dict[str, object] = {"type": "http", "method": "GET", "path": "/", "headers": [], "query_string": b""}
    scope.update(scope_extra)
    return Request(scope)


_STACK_KEYS = ("fastapi_inner_astack", "fastapi_function_astack")


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("preset", [True, False])
async def test_solve_handler_dependencies_restores_scope_keys_after_success(preset: bool):
    """The stack keys return to their previous values, or absence, after a successful solve."""
    sentinel = object()
    request = _make_request({key: sentinel for key in _STACK_KEYS} if preset else {})

    async def handler(v: Annotated[str, Depends(_ok_dep)]) -> str:
        return v

    values = await _solve(handler, request)

    assert values == {"v": "ok"}
    for key in _STACK_KEYS:
        if preset:
            assert request.scope[key] is sentinel
        else:
            assert key not in request.scope


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("preset", [True, False])
async def test_solve_handler_dependencies_restores_scope_keys_after_failure(preset: bool):
    """The stack keys return to their previous values, or absence, after a failing solve."""
    sentinel = object()
    request = _make_request({key: sentinel for key in _STACK_KEYS} if preset else {})

    def failing() -> str:
        raise RuntimeError("secret detail")

    async def handler(v: Annotated[str, Depends(failing)]) -> str:
        return v

    with pytest.raises(MCPError):
        await _solve(handler, request)

    for key in _STACK_KEYS:
        if preset:
            assert request.scope[key] is sentinel
        else:
            assert key not in request.scope


def _many_headers_signature() -> Signature:
    return Signature([Parameter(f"h{i}", Parameter.KEYWORD_ONLY, default=Header(), annotation=str) for i in range(12)])


@pytest.mark.unit
@pytest.mark.asyncio
async def test_solve_handler_dependencies_maps_validation_errors_to_invalid_params_with_cap():
    """Missing headers yield -32602 listing at most ten entries and a remainder count."""

    def many(**kwargs: str) -> str:
        return "x"

    many.__signature__ = _many_headers_signature()  # ty: ignore[missing-attribute]  # dynamic attribute

    async def handler(v: Annotated[str, Depends(many)]) -> str:
        return v

    with pytest.raises(MCPError) as exc_info:
        await _solve(handler)

    assert exc_info.value.code == -32602
    assert exc_info.value.message.startswith("Dependency validation failed: ")
    assert exc_info.value.message.count("Field required") == 10
    assert exc_info.value.message.endswith("... and 2 more")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_solve_handler_dependencies_maps_client_http_exception_to_invalid_params():
    """HTTPException below 500 becomes -32602 carrying its detail and status."""

    def forbidden() -> str:
        raise HTTPException(status_code=403, detail="nope")

    async def handler(v: Annotated[str, Depends(forbidden)]) -> str:
        return v

    with pytest.raises(MCPError) as exc_info:
        await _solve(handler)

    assert exc_info.value.code == -32602
    assert exc_info.value.message == "nope"
    assert exc_info.value.data == {"status": 403}


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("error", [HTTPException(status_code=503, detail="down"), RuntimeError("secret detail")])
async def test_solve_handler_dependencies_maps_server_failures_to_internal_error(error: Exception):
    """HTTPException from 500 up and any other Exception become a generic -32603."""

    def failing() -> str:
        raise error

    async def handler(v: Annotated[str, Depends(failing)]) -> str:
        return v

    with pytest.raises(MCPError) as exc_info:
        await _solve(handler)

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Dependency failed"
    assert "secret detail" not in exc_info.value.message


# _call_tool dependency solving


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_tears_down_yield_dependency_when_handler_returns_with_unclosed_route_stack():
    """Teardown runs in order and completes before _call_tool returns, though an outer route stack stays open."""
    events: list[str] = []
    registry = ToolRegistry()

    async def resource() -> AsyncGenerator[str]:
        events.append("enter")
        yield "res"
        events.append("exit")

    @registry.tool()
    async def handler(res: Annotated[str, Depends(resource)]) -> str:
        events.append("body")
        return res

    async with AsyncExitStack() as route_stack:
        route_stack.callback(events.append, "route_stack_closed")
        request = _make_request({key: route_stack for key in _STACK_KEYS})
        await registry._call_tool("handler", {}, request=request)

        assert "route_stack_closed" not in events
        assert events == ["enter", "body", "exit"]
        assert all(request.scope[key] is route_stack for key in _STACK_KEYS)

    assert events[-1] == "route_stack_closed"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_rejects_non_request_with_dependencies():
    """A tool with dependencies fails with -32603 when the request is not a Starlette Request."""
    registry = ToolRegistry()

    def dep() -> str:
        return "value"

    @registry.tool()
    async def handler(v: Annotated[str, Depends(dep)]) -> str:
        return v

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("handler", {}, request=cast(Request, object()))

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Dependency failed"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_resolves_nested_depends():
    """A dependency that itself depends on another receives the nested value."""
    registry = ToolRegistry()

    def inner() -> str:
        return "inner"

    def outer(value: Annotated[str, Depends(inner)]) -> str:
        return f"outer-{value}"

    @registry.tool()
    async def handler(got: Annotated[str, Depends(outer)]) -> str:
        return got

    result = await registry._call_tool("handler", {}, request=_make_request({}))

    assert result == "outer-inner"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_caches_dependency_within_one_call_only():
    """With use_cache a shared dependency runs once per call and again on the next call."""
    calls: list[int] = []
    registry = ToolRegistry()

    def counted() -> int:
        calls.append(1)
        return len(calls)

    def wrapper(c: Annotated[int, Depends(counted)]) -> int:
        return c

    @registry.tool()
    async def handler(a: Annotated[int, Depends(counted)], b: Annotated[int, Depends(wrapper)]) -> list[int]:
        return [a, b]

    first = await registry._call_tool("handler", {}, request=_make_request({}))
    second = await registry._call_tool("handler", {}, request=_make_request({}))

    assert first == [1, 1]
    assert second == [2, 2]
    assert len(calls) == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_passes_security_scopes_to_nested_dependency():
    """Security(fn, scopes=...) exposes its scopes to a nested SecurityScopes parameter."""
    from fastapi.security import SecurityScopes

    registry = ToolRegistry()

    def guard(scopes: SecurityScopes) -> list[str]:
        return scopes.scopes

    def outer(user: Annotated[list[str], Security(guard, scopes=["a"])]) -> list[str]:
        return user

    @registry.tool()
    async def handler(got: Annotated[list[str], Depends(outer)]) -> list[str]:
        return got

    result = await registry._call_tool("handler", {}, request=_make_request({}))

    assert result == ["a"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_tears_down_sync_yield_dependency():
    """A sync generator dependency is torn down after the handler returns."""
    events: list[str] = []
    registry = ToolRegistry()

    def resource():
        events.append("enter")
        yield "res"
        events.append("exit")

    @registry.tool()
    async def handler(res: Annotated[str, Depends(resource)]) -> str:
        events.append("body")
        return res

    await registry._call_tool("handler", {}, request=_make_request({}))

    assert events == ["enter", "body", "exit"]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["non_dict", "raises"])
async def test_call_tool_tears_down_dependency_when_collected_generator_fails(failure: str):
    """A non-dict yield or a raising generator still runs teardown, and the dependency sees the error."""
    seen: list[BaseException] = []
    events: list[str] = []
    registry = ToolRegistry()

    async def resource() -> AsyncGenerator[str]:
        events.append("enter")
        try:
            yield "res"
        except BaseException as e:
            seen.append(e)
            raise
        finally:
            events.append("exit")

    @registry.tool()
    async def stream(res: Annotated[str, Depends(resource)]) -> AsyncGenerator[dict]:
        if failure == "non_dict":
            yield "oops"  # ty: ignore[invalid-yield]  # intentionally non-dict
        else:
            yield {"res": res}
            raise RuntimeError("boom")

    with pytest.raises(ToolError):
        await registry._call_tool("stream", {}, request=_make_request({}))

    assert events == ["enter", "exit"]
    assert len(seen) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_keeps_dependency_open_until_stateful_generator_is_closed():
    """A stateful generator owns the stack: teardown waits for the generator to finish."""
    events: list[str] = []
    registry = ToolRegistry()

    async def resource() -> AsyncGenerator[str]:
        events.append("enter")
        yield "res"
        events.append("exit")

    @registry.tool()
    async def stream(res: Annotated[str, Depends(resource)]) -> AsyncGenerator[dict]:
        events.append("body")
        yield {"res": res}

    gen = await registry._call_tool("stream", {}, request=_make_request({}), stateful=True)
    assert events == ["enter"]
    items = [item async for item in cast(AsyncGenerator[dict], gen)]

    assert items == [{"res": "res"}]
    assert events == ["enter", "body", "exit"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_stateful_generator_error_reaches_yield_dependency():
    """A stateful generator that raises passes its exception into the yield dependency."""
    seen: list[BaseException] = []
    registry = ToolRegistry()

    async def resource() -> AsyncGenerator[str]:
        try:
            yield "res"
        except RuntimeError as e:
            seen.append(e)
            raise

    @registry.tool()
    async def stream(res: Annotated[str, Depends(resource)]) -> AsyncGenerator[dict]:
        yield {"res": res}
        raise RuntimeError("boom")

    gen = await registry._call_tool("stream", {}, request=_make_request({}), stateful=True)
    with pytest.raises(RuntimeError):
        _ = [item async for item in cast(AsyncGenerator[dict], gen)]

    assert len(seen) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_without_depends_works_with_stand_in_request():
    """A tool with no Depends never touches the request, so a stand-in object is accepted."""
    from fastapi import Request

    registry = ToolRegistry()

    @registry.tool()
    async def handler(query: str, req: Request) -> str:
        return query

    result = await registry._call_tool("handler", {"query": "q"}, request=cast(Request, object()))

    assert result == "q"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_solves_only_tools_with_depends(monkeypatch: pytest.MonkeyPatch):
    """The FastAPI solver runs once per call for a tool with Depends, with the caller's request, and never otherwise."""
    from fastapi_mcp_router import injection as injection_module

    calls: list[dict[str, object]] = []
    original = injection_module.solve_dependencies

    async def spy(**kwargs):
        calls.append(kwargs)
        return await original(**kwargs)

    monkeypatch.setattr(injection_module, "solve_dependencies", spy)
    registry = ToolRegistry()

    @registry.tool()
    async def plain(value: str) -> str:
        return value

    @registry.tool()
    async def with_dep(got: Annotated[str, Depends(_ok_dep)]) -> str:
        return got

    plain_request = _make_request({})
    await registry._call_tool("plain", {"value": "v"}, request=plain_request)
    assert calls == []

    dep_request = _make_request({})
    await registry._call_tool("with_dep", {}, request=dep_request)

    assert len(calls) == 1
    assert calls[0]["request"] is dep_request

    await registry._call_tool("with_dep", {}, request=dep_request)

    assert len(calls) == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_passes_dependency_value_to_handler_identically():
    """The handler receives the very object the dependency returned, not a copy or a second call."""
    produced: list[object] = []
    received: list[object] = []
    registry = ToolRegistry()

    def dep() -> object:
        value = object()
        produced.append(value)
        return value

    @registry.tool()
    async def handler(got: Annotated[object, Depends(dep)]) -> str:
        received.append(got)
        return "ok"

    await registry._call_tool("handler", {}, request=_make_request({}))

    assert len(produced) == 1
    assert len(received) == 1
    assert received[0] is produced[0]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_handler_error_swallowed_by_yield_dependency_is_execution_failure():
    """A yield dependency that swallows the handler's exception does not turn the call into a success."""
    registry = ToolRegistry()
    swallowed: list[str] = []

    async def swallowing() -> AsyncGenerator[str]:
        try:
            yield "res"
        except RuntimeError as e:
            swallowed.append(str(e))

    @registry.tool()
    async def handler(res: Annotated[str, Depends(swallowing)]) -> str:
        raise RuntimeError("boom")

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("handler", {}, request=_make_request({}))

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Tool execution failed"
    assert swallowed == ["boom"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_stateful_generator_error_swallowed_by_yield_dependency_is_execution_failure():
    """A yield dependency that swallows a stateful generator's exception does not end the stream as a success."""
    registry = ToolRegistry()
    swallowed: list[str] = []

    async def swallowing() -> AsyncGenerator[str]:
        try:
            yield "res"
        except RuntimeError as e:
            swallowed.append(str(e))

    @registry.tool()
    async def stream(res: Annotated[str, Depends(swallowing)]) -> AsyncGenerator[dict]:
        yield {"res": res}
        raise RuntimeError("boom")

    gen = await registry._call_tool("stream", {}, request=_make_request({}), stateful=True)
    with pytest.raises(MCPError) as exc_info:
        _ = [item async for item in cast(AsyncGenerator[dict], gen)]

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Tool execution failed"
    assert swallowed == ["boom"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_stateful_generator_early_close_with_dependency_swallowing_everything_is_quiet():
    """Closing a stateful generator early raises nothing, even when a dependency swallows GeneratorExit."""
    registry = ToolRegistry()
    closed: list[str] = []

    async def swallowing() -> AsyncGenerator[str]:
        try:
            yield "res"
        except BaseException as e:
            closed.append(type(e).__name__)

    @registry.tool()
    async def stream(res: Annotated[str, Depends(swallowing)]) -> AsyncGenerator[dict]:
        yield {"n": 1}
        yield {"n": 2}

    gen = cast(AsyncGenerator[dict], await registry._call_tool("stream", {}, request=_make_request({}), stateful=True))
    first = await anext(gen)
    await gen.aclose()

    assert first == {"n": 1}
    assert closed == ["GeneratorExit"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_collect_generator_non_dict_yield_with_swallowing_dependency_raises_tool_error():
    """A dependency that swallows GeneratorExit does not hide the error for a non-dict yield."""
    registry = ToolRegistry()
    closed: list[str] = []

    async def swallowing() -> AsyncGenerator[str]:
        try:
            yield "res"
        except BaseException as e:
            closed.append(type(e).__name__)

    @registry.tool()
    async def bad(res: Annotated[str, Depends(swallowing)]) -> AsyncGenerator[dict]:
        yield cast(dict, 1)

    gen = await registry._call_tool("bad", {}, request=_make_request({}), stateful=True)
    with pytest.raises(ToolError, match="Generator yielded non-dict value: int"):
        await registry._collect_generator(cast(AsyncGenerator[dict], gen), "bad")

    assert closed == ["GeneratorExit"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_solve_handler_dependencies_caps_long_http_exception_detail():
    """A long string HTTPException detail is cut to 200 characters, like other dependency errors."""

    def forbidden() -> str:
        raise HTTPException(status_code=403, detail="x" * 500)

    async def handler(v: Annotated[str, Depends(forbidden)]) -> str:
        return v

    with pytest.raises(MCPError) as exc_info:
        await _solve(handler)

    assert exc_info.value.code == -32602
    assert exc_info.value.message == "x" * 197 + "..."
    assert exc_info.value.data == {"status": 403}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_depends_value_wins_over_framework_annotation():
    """A Depends marker on a Request-annotated parameter injects the dependency's value, as in FastAPI."""
    registry = ToolRegistry()

    def current_user(request: Request) -> str:
        return "alice"

    @registry.tool()
    async def handler(user: Annotated[Request, Depends(current_user)]) -> object:
        return user

    result = await registry._call_tool("handler", {}, request=_make_request({}))

    assert result == "alice"


class _ResultAddress(BaseModel):
    city: str


class _ResultPerson(BaseModel):
    full_name: str = Field(alias="fullName")
    address: _ResultAddress
    born: datetime


class _ResultOpaque(BaseModel, arbitrary_types_allowed=True):
    thing: object


class _ResultPeople(RootModel[list[_ResultPerson]]):
    pass


class _ResultMeasure(BaseModel):
    value: float


def _build_result_person() -> _ResultPerson:
    return _ResultPerson.model_validate(
        {"fullName": "Ada", "address": {"city": "London"}, "born": datetime(1815, 12, 10)}
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_serializes_model_result_with_aliases_and_nested_values() -> None:
    """A Pydantic model result becomes its JSON-mode dump in structuredContent and text."""
    registry = ToolRegistry()
    person = _build_result_person()

    @registry.tool(output_schema=_ResultPerson)
    async def get_person() -> _ResultPerson:
        return person

    result = cast(dict, await registry._call_tool("get_person", {}))

    expected = person.model_dump(mode="json", by_alias=True)
    assert result["structuredContent"] == expected
    assert json.loads(result["content"][0]["text"]) == expected


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_serializes_list_of_models_as_list_of_dicts() -> None:
    """A list of models becomes a list of dicts in structuredContent."""
    registry = ToolRegistry()

    @registry.tool(output_schema=_ResultPeople)
    async def get_people() -> list[_ResultPerson]:
        return [_build_result_person(), _build_result_person()]

    result = cast(dict, await registry._call_tool("get_people", {}))

    assert result["structuredContent"] == [_build_result_person().model_dump(mode="json", by_alias=True)] * 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_rejects_model_with_unserializable_field(caplog: pytest.LogCaptureFixture) -> None:
    """A returned model instance holding a non-JSON value is a -32603 mismatch whose log carries only the type."""
    registry = ToolRegistry()

    @registry.tool(output_schema=_ResultOpaque)
    async def get_opaque() -> object:
        return _ResultOpaque(thing=object())

    with caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.registry"), pytest.raises(MCPError) as exc:
        await registry._call_tool("get_opaque", {})

    assert exc.value.code == -32603
    assert exc.value.message == "Tool result does not match its output schema"
    assert exc.value.__cause__ is not None
    assert any("PydanticSerializationError" in r.getMessage() for r in caplog.records)


@pytest.mark.unit
def test_structured_result_converts_datetime_outside_model() -> None:
    """A datetime outside a model becomes its ISO string, as in a FastAPI route."""
    from fastapi_mcp_router.registry import _structured_result

    result = _structured_result({"when": datetime(2026, 1, 1)}, RootModel[dict[str, object]])

    assert result["structuredContent"] == {"when": "2026-01-01T00:00:00"}


@pytest.mark.unit
def test_structured_result_rejects_tool_response_with_internal_error(caplog: pytest.LogCaptureFixture) -> None:
    """A ToolResponse under an output_schema is a -32603 with the fixed message and a value-free log."""
    from fastapi_mcp_router.registry import _OUTPUT_MISMATCH_MESSAGE, _structured_result

    permissive = RootModel[object]
    response = ToolResponse(content=[TextContent(text="secret-content-text")])

    with (
        caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.registry"),
        pytest.raises(MCPError) as exc_info,
    ):
        _structured_result(response, permissive)

    assert exc_info.value.code == -32603
    assert exc_info.value.message == _OUTPUT_MISMATCH_MESSAGE
    assert "Tool result is a ToolResponse but the tool declares an output_schema" in caplog.text
    assert "secret-content-text" not in caplog.text


@pytest.mark.unit
def test_structured_result_rejects_unknown_type() -> None:
    """A value Pydantic cannot serialize raises the fixed ToolError."""
    from fastapi_mcp_router.registry import _structured_result

    with pytest.raises(ToolError, match="Tool result is not JSON-serializable"):
        _structured_result({"thing": object()}, RootModel[object])


@pytest.mark.unit
def test_structured_result_rejects_nan_in_model() -> None:
    """A model with a NaN field raises the fixed ToolError instead of emitting a NaN token."""
    from fastapi_mcp_router.registry import _structured_result

    with pytest.raises(ToolError, match="Tool result is not JSON-serializable"):
        _structured_result(_ResultMeasure(value=float("nan")), _ResultMeasure)


@pytest.mark.unit
def test_structured_result_rejects_cyclic_value() -> None:
    """A self-referential result raises the fixed ToolError, not RecursionError."""
    from fastapi_mcp_router.registry import _structured_result

    cyclic: dict[str, object] = {}
    cyclic["self"] = cyclic

    with pytest.raises(ToolError, match="Tool result is not JSON-serializable"):
        _structured_result(cyclic, RootModel[object])


@pytest.mark.unit
def test_encode_result_is_idempotent() -> None:
    """Applying _encode_result to its own converted output returns the same value and text."""
    from fastapi_mcp_router.registry import _encode_result

    once = _encode_result({"people": [_build_result_person()], "n": 1})

    assert _encode_result(once[0]) == once


async def _gen_async_generator_annotation() -> AsyncGenerator[dict[str, object]]:
    yield {"n": 1}


async def _gen_async_iterator_annotation() -> AsyncIterator[dict]:
    yield {"n": 1}


async def _gen_no_annotation():
    yield {"n": 1}


def _gen_wrapped() -> Callable[..., AsyncGenerator[dict[str, object]]]:
    async def inner() -> AsyncGenerator[dict[str, object]]:
        yield {"n": 1}

    @functools.wraps(inner)
    async def wrapper(*args: object, **kwargs: object):
        async for item in inner(*args, **kwargs):
            yield item

    return wrapper


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "make_tool",
    [
        pytest.param(lambda: _gen_async_generator_annotation, id="async_generator_annotation"),
        pytest.param(lambda: _gen_async_iterator_annotation, id="async_iterator_annotation"),
        pytest.param(lambda: _gen_no_annotation, id="no_annotation"),
        pytest.param(_gen_wrapped, id="functools_wraps_wrapper"),
    ],
)
async def test_call_tool_async_generator_any_annotation_collects_yields(make_tool: Callable[[], Callable]):
    """Any async generator function is a generator tool regardless of its return annotation."""
    registry = ToolRegistry()
    registry.tool(name="gen_tool")(cast(types.FunctionType, make_tool()))

    assert registry._tools["gen_tool"].is_generator is True
    assert await registry._call_tool("gen_tool", {}) == [{"n": 1}]


# input_schema takes a Pydantic model class


class _Slug(BaseModel):
    slug: Annotated[str, Field(pattern=r"^[a-z]+$", max_length=5, description="Short slug")]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_model_constraint_violation_is_invalid_params_without_calling_handler() -> None:
    registry = ToolRegistry()
    calls: list[str] = []

    @registry.tool(input_schema=_Slug)
    async def slugger(slug: str) -> str:
        calls.append(slug)
        return slug

    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("slugger", {"slug": "BAD"})

    assert exc_info.value.code == -32602
    assert calls == []


@pytest.mark.unit
def test_tool_decorator_rejects_non_model_input_schema() -> None:
    bad = _Slug(slug="a")
    registry = ToolRegistry()

    async def handler(slug: str) -> str:
        return slug

    with pytest.raises(ValueError, match=r"input_schema.*Pydantic model class"):
        registry.tool(input_schema=bad)(handler)  # ty: ignore[invalid-argument-type]  # wrong type on purpose


@pytest.mark.unit
def test_tool_decorator_dict_input_schema_message_names_migration() -> None:
    registry = ToolRegistry()

    async def handler(slug: str) -> str:
        return slug

    with pytest.raises(
        ValueError,
        match=r"(?s)input_schema.*Pydantic model class.*Annotated\[T, Field\(.*pydantic\.create_model",
    ):
        registry.tool(input_schema={"type": "object"})(handler)  # ty: ignore[invalid-argument-type]  # wrong type on purpose


@pytest.mark.unit
def test_tool_decorator_rejects_plain_class_and_root_model_input_schema() -> None:
    from pydantic import RootModel

    class Plain:
        slug: str

    class Wrapped(RootModel[dict[str, str]]):
        pass

    registry = ToolRegistry()

    async def handler(slug: str) -> str:
        return slug

    with pytest.raises(ValueError, match="input_schema"):
        registry.tool(input_schema=Plain)(handler)  # ty: ignore[invalid-argument-type]  # wrong type on purpose
    with pytest.raises(ValueError, match="RootModel"):
        registry.tool(input_schema=Wrapped)(handler)


@pytest.mark.unit
def test_tool_decorator_rejects_model_with_non_object_root() -> None:
    class Weird(BaseModel):
        slug: str

        @classmethod
        def model_json_schema(cls, *args: object, **kwargs: object) -> dict[str, object]:
            return {"type": "string"}

    registry = ToolRegistry()

    async def handler(slug: str) -> str:
        return slug

    with pytest.raises(ValueError, match=r"type.*object"):
        registry.tool(input_schema=Weird)(handler)


@pytest.mark.unit
def test_tool_decorator_rejects_model_field_missing_from_handler() -> None:
    class Args(BaseModel):
        slug: str
        extra_field: int = 0

    registry = ToolRegistry()

    async def handler(slug: str) -> str:
        return slug

    with pytest.raises(ValueError, match="extra_field"):
        registry.tool(input_schema=Args)(handler)


@pytest.mark.unit
def test_tool_decorator_accepts_model_field_missing_from_handler_with_var_keyword() -> None:
    class Args(BaseModel):
        slug: str
        extra_field: int = 0

    registry = ToolRegistry()

    @registry.tool(input_schema=Args)
    async def handler(slug: str, **kwargs: object) -> str:
        return slug

    assert _defined_tool(registry, "handler").arguments_model is Args


@pytest.mark.unit
@pytest.mark.parametrize("with_kwargs", [False, True], ids=["plain", "kwargs"])
def test_tool_decorator_rejects_model_field_sharing_name_with_injected_parameter(with_kwargs: bool) -> None:
    class Args(BaseModel):
        slug: str
        request: str = ""

    registry = ToolRegistry()

    if with_kwargs:

        async def handler(slug: str, request: Request, **kwargs: object) -> str:
            return slug

    else:

        async def handler(slug: str, request: Request) -> str:
            return slug

    with pytest.raises(ValueError, match="request"):
        registry.tool(input_schema=Args)(handler)


@pytest.mark.unit
def test_tool_decorator_rejects_model_field_sharing_name_with_depends_parameter() -> None:
    class Args(BaseModel):
        slug: str
        user: str = ""

    def get_user() -> str:
        return "u"

    registry = ToolRegistry()

    async def handler(slug: str, user: str = Depends(get_user)) -> str:
        return slug

    with pytest.raises(ValueError, match="user"):
        registry.tool(input_schema=Args)(handler)


@pytest.mark.unit
@pytest.mark.parametrize("declared", ["missing", "optional"])
def test_tool_decorator_rejects_required_handler_parameter_not_required_in_model(declared: str) -> None:
    class Missing(BaseModel):
        slug: str

    class Optional_(BaseModel):
        slug: str
        count: int = 1

    registry = ToolRegistry()

    async def handler(slug: str, count: int) -> str:
        return slug

    model = Missing if declared == "missing" else Optional_
    with pytest.raises(ValueError, match="count"):
        registry.tool(input_schema=model)(handler)


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["alias", "validation_alias", "alias_generator"])
def test_tool_decorator_rejects_model_field_alias_differing_from_name(kind: str) -> None:
    from pydantic import ConfigDict

    if kind == "alias":

        class Args(BaseModel):
            slug: str = Field(alias="Slug")

    elif kind == "validation_alias":

        class Args(BaseModel):
            slug: str = Field(validation_alias="Slug")

    else:

        class Args(BaseModel):
            model_config = ConfigDict(alias_generator=str.upper)
            slug: str

    registry = ToolRegistry()

    async def handler(slug: str) -> str:
        return slug

    with pytest.raises(ValueError, match=r"slug.*alias"):
        registry.tool(input_schema=Args)(handler)


@pytest.mark.unit
def test_get_tool_returns_model_as_arguments_model_and_advertises_its_schema() -> None:
    registry = ToolRegistry()

    @registry.tool(input_schema=_Slug)
    async def slugger(slug: str) -> str:
        return slug

    tool = _defined_tool(registry, "slugger")
    assert tool.arguments_model is _Slug
    assert tool.input_schema == {**_Slug.model_json_schema(), "additionalProperties": False}
    assert cast(dict[str, dict[str, object]], tool.input_schema["properties"])["slug"]["pattern"] == r"^[a-z]+$"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_model_validated_values_reach_handler() -> None:
    class Color(Enum):
        RED = "red"

    class Point(BaseModel):
        x: int

    class Args(BaseModel):
        count: int
        color: Color
        point: Point

    registry = ToolRegistry()
    received: list[tuple[object, object, object]] = []

    @registry.tool(input_schema=Args)
    async def handler(count: int, color: Color, point: Point) -> str:
        received.append((count, color, point))
        return "ok"

    await registry._call_tool("handler", {"count": "5", "color": "red", "point": {"x": "1"}})

    assert received == [(5, Color.RED, Point(x=1))]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_model_omitted_optional_uses_handler_default_or_is_absent_under_kwargs() -> None:
    class Args(BaseModel):
        slug: str
        count: int = 99

    registry = ToolRegistry()

    @registry.tool(input_schema=Args)
    async def with_default(slug: str, count: int = 3) -> int:
        return count

    @registry.tool(input_schema=Args)
    async def with_kwargs(slug: str, **kwargs: object) -> dict[str, object]:
        return dict(kwargs)

    assert await registry._call_tool("with_default", {"slug": "a"}) == 3
    assert await registry._call_tool("with_kwargs", {"slug": "a"}) == {}
    assert await registry._call_tool("with_kwargs", {"slug": "a", "count": "7"}) == {"count": 7}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_model_validator_set_field_is_passed_to_handler() -> None:
    from pydantic import model_validator

    class Args(BaseModel):
        slug: str
        derived: str | None = None

        @model_validator(mode="after")
        def fill(self) -> "Args":
            self.derived = self.slug.upper()
            return self

    registry = ToolRegistry()

    @registry.tool(input_schema=Args)
    async def handler(slug: str, derived: str | None = None) -> str | None:
        return derived

    assert await registry._call_tool("handler", {"slug": "ab"}) == "AB"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("config", "accepts_unknown"),
    [("plain", False), ("kwargs", True), ("kwargs_forbid", False)],
)
async def test_call_tool_model_unknown_key_handling(config: str, accepts_unknown: bool) -> None:
    from pydantic import ConfigDict

    class Open(BaseModel):
        slug: str

    class Forbid(BaseModel):
        model_config = ConfigDict(extra="forbid")
        slug: str

    registry = ToolRegistry()

    if config == "kwargs":

        @registry.tool(input_schema=Open)
        async def handler(slug: str, **kwargs: object) -> dict[str, object]:
            return dict(kwargs)

    elif config == "kwargs_forbid":

        @registry.tool(input_schema=Forbid)
        async def handler(slug: str, **kwargs: object) -> dict[str, object]:
            return dict(kwargs)

    else:

        @registry.tool(input_schema=Open)
        async def handler(slug: str) -> str:
            return slug

    if accepts_unknown:
        assert await registry._call_tool("handler", {"slug": "a", "raw": "1"}) == {"raw": "1"}
        return
    with pytest.raises(MCPError) as exc_info:
        await registry._call_tool("handler", {"slug": "a", "raw": "1"})
    assert exc_info.value.code == -32602
    assert "raw: Extra inputs are not permitted" in exc_info.value.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_model_tool_still_injects_request_and_context_beside_fields() -> None:
    registry = ToolRegistry()
    seen: list[object] = []

    def get_user() -> str:
        return "dep-user"

    @registry.tool(input_schema=_Slug)
    async def handler(
        slug: str,
        request: Request,
        ctx: ToolContext,
        tasks: BackgroundTasks,
        user: str = Depends(get_user),
    ) -> str:
        seen.extend([request, ctx, tasks])
        return f"{slug}:{user}"

    sentinel = Request({"type": "http", "method": "POST", "path": "/", "headers": [], "query_string": b""})
    background = BackgroundTasks()
    result = await registry._call_tool("handler", {"slug": "abc"}, request=sentinel, background_tasks=background)

    assert result == "abc:dep-user"
    assert seen[0] is sentinel
    assert isinstance(seen[1], ToolContext)
    assert seen[2] is background


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_create_model_runtime_tool_end_to_end() -> None:
    from pydantic import create_model

    model = create_model("RuntimeArgs", city=(str, ...), days=(int, 3))
    registry = ToolRegistry()

    @registry.tool(name="forecast", input_schema=model)
    async def forecast(**kwargs: object) -> dict[str, object]:
        return dict(kwargs)

    assert _defined_tool(registry, "forecast").input_schema["required"] == ["city"]
    assert await registry._call_tool("forecast", {"city": "Oslo"}) == {"city": "Oslo"}
    assert await registry._call_tool("forecast", {"city": "Oslo", "days": "5"}) == {"city": "Oslo", "days": 5}


@pytest.mark.unit
def test_tool_rejects_defaulted_handler_parameter_missing_from_model() -> None:
    """A named handler parameter with a default must be a model field, even under **kwargs."""

    class OnlyA(BaseModel):
        a: int

    registry = ToolRegistry()

    async def handler(a: int, b: str = "x", **kwargs: object) -> dict:
        return {}

    with pytest.raises(ValueError, match="'b' is not a model field"):
        registry.tool(input_schema=OnlyA)(handler)


@pytest.mark.unit
def test_tool_raises_value_error_when_model_cannot_produce_json_schema() -> None:
    """A model whose JSON schema generation fails raises ValueError at registration."""

    class Opaque:
        pass

    class Bad(BaseModel):
        model_config = {"arbitrary_types_allowed": True}
        a: Opaque

    registry = ToolRegistry()

    async def handler(a: Opaque) -> dict:
        return {}

    with pytest.raises(ValueError, match="cannot produce a JSON schema"):
        registry.tool(input_schema=Bad)(handler)


# Tool scopes tests


@pytest.mark.unit
def test_tool_stores_scopes_as_tuple_in_declared_order():
    registry = ToolRegistry()

    @registry.tool(scopes=["write", "read"])
    async def scoped() -> str:
        return "ok"

    assert registry._tools["scoped"].scopes == ("write", "read")


@pytest.mark.unit
def test_tool_defaults_scopes_to_empty_tuple():
    registry = ToolRegistry()

    @registry.tool()
    async def open_tool() -> str:
        return "ok"

    assert registry._tools["open_tool"].scopes == ()


@pytest.mark.unit
def test_tool_removes_duplicate_scopes_keeping_first_seen_order():
    registry = ToolRegistry()

    @registry.tool(scopes=["b", "a", "b", "a", "c"])
    async def scoped() -> str:
        return "ok"

    assert registry._tools["scoped"].scopes == ("b", "a", "c")


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad_scopes",
    ["a", b"a", [], ["has space"], ['has"quote'], ["back\\slash"], ["café"], [""], ["ok", 1]],
)
def test_tool_rejects_invalid_scopes_with_value_error(bad_scopes: object):
    registry = ToolRegistry()

    with pytest.raises(ValueError, match="scopes"):

        @registry.tool(scopes=bad_scopes)  # ty: ignore[invalid-argument-type]  # wrong type on purpose
        async def scoped() -> str:
            return "ok"


@pytest.mark.unit
def test_list_tools_output_unchanged_for_scoped_tool():
    plain = ToolRegistry()
    scoped = ToolRegistry()

    @plain.tool(name="t", description="d")
    async def plain_tool(x: int) -> int:
        return x

    @scoped.tool(name="t", description="d", scopes=["read"])
    async def scoped_tool(x: int) -> int:
        return x

    assert scoped.list_tools() == plain.list_tools()


@pytest.mark.unit
def test_registry_exposes_no_plumbing_methods() -> None:
    for name in ("call_tool", "get_tool", "get_raw_tools", "shape_tool"):
        assert not hasattr(ToolRegistry, name)


@pytest.mark.unit
def test_tool_rejects_positional_description() -> None:
    """A positional description after name raises TypeError."""
    registry = ToolRegistry()

    with pytest.raises(TypeError):
        registry.tool("n", "desc")  # ty: ignore[too-many-positional-arguments]


class _IgnoreArgs(BaseModel):
    a: int = 0


class _AllowArgs(BaseModel, extra="allow"):
    a: int = 0


class _ForbidArgs(BaseModel, extra="forbid"):
    a: int = 0


def _register_for_unknown_keys(
    registry: ToolRegistry, model: type[BaseModel] | None, with_kwargs: bool, with_param: bool = True
) -> None:
    """Register tool "t" with the given argument model and handler shape."""
    if with_kwargs and with_param:

        async def handler(a: int = 0, **kwargs: object) -> str:
            return "ok"

    elif with_kwargs:

        async def handler(**kwargs: object) -> str:
            return "ok"

    elif with_param:

        async def handler(a: int = 0) -> str:
            return "ok"

    else:

        async def handler() -> str:
            return "ok"

    registry.tool(name="t", input_schema=model)(handler)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("with_kwargs", [False, True], ids=["no_kwargs", "kwargs"])
@pytest.mark.parametrize(
    ("model", "with_param"),
    [
        (None, True),
        (None, False),
        (_IgnoreArgs, True),
        (_AllowArgs, True),
        (_ForbidArgs, True),
    ],
    ids=["generated", "zero_params", "user_ignore", "user_allow", "user_forbid"],
)
async def test_advertise_additional_properties_false_iff_unknown_argument_rejected(
    model: type[BaseModel] | None, with_param: bool, with_kwargs: bool
):
    registry = ToolRegistry()
    _register_for_unknown_keys(registry, model, with_kwargs, with_param)
    schema = cast(dict[str, object], registry.list_tools()[0]["inputSchema"])

    try:
        await registry._call_tool("t", {"bogus": 1})
        rejected = False
    except MCPError as e:
        assert e.code == -32602
        rejected = True

    assert (schema.get("additionalProperties") is False) == rejected
    if model is _ForbidArgs or not with_kwargs:
        assert rejected is True
    if model is _AllowArgs and with_kwargs:
        assert schema.get("additionalProperties") is True


@pytest.mark.unit
def test_tool_decorator_wraps_unschemable_parameter_type_in_value_error() -> None:
    from pydantic import PydanticUserError

    class Plain:
        pass

    registry = ToolRegistry()

    async def handler(thing: Plain) -> str:
        return "x"

    with pytest.raises(ValueError, match="parameter types cannot produce a JSON schema") as exc_info:
        registry.tool()(handler)
    assert isinstance(exc_info.value.__cause__, PydanticUserError)


@pytest.mark.unit
def test_tool_decorator_rejects_plain_callable_parameter_with_value_error() -> None:
    registry = ToolRegistry()

    async def handler(callback: Callable[[int], int]) -> str:
        return "x"

    with pytest.raises(ValueError, match="parameter types cannot produce a JSON schema"):
        registry.tool()(handler)
