"""Unit tests for fastapi-mcp-router registry module.

Tests MCPToolRegistry for tool registration,
schema generation, tool listing, and tool execution across various scenarios.
"""

import base64
import logging
from collections.abc import AsyncGenerator
from enum import Enum
from typing import Annotated, Literal, cast

import pytest
from fastapi import Depends, Security
from pydantic import BaseModel, Field

from fastapi_mcp_router import MCPError, MCPToolRegistry, ToolContext, ToolError

# MCPToolRegistry.tool() decorator tests


@pytest.mark.unit
def test_register_tool_default_name():
    """Test tool registration uses function name by default."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def my_tool(param: str) -> dict:
        return {"result": param}

    tools = registry.list_tools()
    assert len(tools) == 1
    assert tools[0]["name"] == "my_tool"


@pytest.mark.unit
def test_register_tool_custom_name():
    """Test tool registration with custom name."""
    registry = MCPToolRegistry()

    @registry.tool(name="custom_name")
    async def my_tool(param: str) -> dict:
        return {"result": param}

    tools = registry.list_tools()
    assert len(tools) == 1
    assert tools[0]["name"] == "custom_name"


@pytest.mark.unit
def test_register_tool_custom_description():
    """Test tool registration with custom description."""
    registry = MCPToolRegistry()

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
    registry = MCPToolRegistry()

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
    registry = MCPToolRegistry()

    with pytest.raises(TypeError, match=r"Tool function .* must be async.*Add 'async def'"):

        @registry.tool()
        def sync_tool(param: str) -> str:
            return param


@pytest.mark.unit
def test_register_tool_uses_docstring_as_description():
    """Test that function docstring is used as description when not provided."""
    registry = MCPToolRegistry()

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
    registry = MCPToolRegistry()

    @registry.tool()
    async def my_tool(param: str) -> dict:
        return {"result": param}

    tools = registry.list_tools()
    assert len(tools) == 1
    assert tools[0]["description"] == ""


# MCPToolRegistry._generate_schema() tests


@pytest.mark.unit
def test_generate_schema_basic_types():
    """Test schema generation for basic types (str, int, bool, float)."""
    registry = MCPToolRegistry()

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
    registry = MCPToolRegistry()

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
    registry = MCPToolRegistry()

    @registry.tool()
    async def all_required(param1: str, param2: int, param3: bool) -> dict:
        return {"param1": param1, "param2": param2, "param3": param3}

    tools = registry.list_tools()
    schema = cast(dict[str, object], tools[0]["inputSchema"])

    assert schema["required"] == ["param1", "param2", "param3"]


@pytest.mark.unit
def test_generate_schema_complex_types():
    """Test schema generation for complex types (list[str], dict[str, int])."""
    registry = MCPToolRegistry()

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
    registry = MCPToolRegistry()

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
    registry = MCPToolRegistry()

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
    registry = MCPToolRegistry()

    @registry.tool()
    async def no_params() -> dict:
        return {"status": "ok"}

    tools = registry.list_tools()
    schema = cast(dict[str, object], tools[0]["inputSchema"])

    assert schema["type"] == "object"
    assert schema["properties"] == {}
    assert schema["required"] == []


# MCPToolRegistry.list_tools() tests


@pytest.mark.unit
def test_list_tools_empty_registry():
    """Test listing tools from empty registry returns empty list."""
    registry = MCPToolRegistry()

    tools = registry.list_tools()

    assert tools == []
    assert isinstance(tools, list)
    assert len(tools) == 0


@pytest.mark.unit
def test_list_tools_multiple_tools():
    """Test listing multiple registered tools."""
    registry = MCPToolRegistry()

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


# MCPToolRegistry.call_tool() tests


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_not_found():
    """Test calling tool that doesn't exist raises MCPError -32602."""
    registry = MCPToolRegistry()

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("nonexistent", {})

    assert exc_info.value.code == -32602
    assert "Tool not found" in exc_info.value.message
    assert "nonexistent" in exc_info.value.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_success():
    """Test calling tool with correct arguments."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def add(a: int, b: int) -> int:
        return a + b

    result = await registry.call_tool("add", {"a": 5, "b": 3})

    assert result == 8


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_missing_required_argument():
    """Test calling tool with missing required argument raises MCPError -32602."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def requires_param(required: str) -> str:
        return required

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("requires_param", {})

    assert exc_info.value.code == -32602
    assert "Invalid arguments" in exc_info.value.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_reraises_mcperror():
    """Test calling tool that raises MCPError re-raises without wrapping."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def raises_mcp() -> dict:
        raise MCPError(code=-32001, message="Custom MCP error")

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("raises_mcp", {})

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
    registry = MCPToolRegistry()

    @registry.tool()
    async def raises_tool() -> dict:
        raise ToolError(message="File not found", details={"path": "/test/file.txt"})

    with pytest.raises(ToolError) as exc_info:
        await registry.call_tool("raises_tool", {})

    # ToolError is re-raised without wrapping
    assert exc_info.value.message == "File not found"
    assert exc_info.value.details == {"path": "/test/file.txt"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_wraps_other_exceptions():
    """Test calling tool that raises other Exception wraps in MCPError -32603."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def raises_generic() -> dict:
        raise ValueError("Something went wrong")

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("raises_generic", {})

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Tool execution failed"
    assert "Something went wrong" not in exc_info.value.message


# Additional integration tests


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_with_literal_parameter():
    """Test tool with Literal parameter type."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def create_task(action: Literal["create", "update", "delete"], priority: int = 1) -> dict[str, object]:
        return {"action": action, "priority": priority}

    result = cast(
        dict[str, object],
        await registry.call_tool("create_task", {"action": "create", "priority": 5}),
    )

    assert result["action"] == "create"
    assert result["priority"] == 5


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_with_list_parameter():
    """Test tool with list parameter."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def sum_values(values: list[int]) -> int:
        return sum(values)

    result = await registry.call_tool("sum_values", {"values": [1, 2, 3, 4, 5]})

    assert result == 15


@pytest.mark.unit
@pytest.mark.asyncio
async def test_tool_with_dict_parameter():
    """Test tool with dict parameter."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def process_config(config: dict[str, object]) -> dict[str, object]:
        return {"processed": True, "config": config}

    result = cast(
        dict[str, object],
        await registry.call_tool("process_config", {"config": {"key": "value", "number": 42}}),
    )
    config = cast(dict[str, object], result["config"])

    assert result["processed"] is True
    assert config["key"] == "value"
    assert config["number"] == 42


@pytest.mark.unit
def test_multiple_registries_independent():
    """Test multiple registries are independent."""
    registry1 = MCPToolRegistry()
    registry2 = MCPToolRegistry()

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
    registry = MCPToolRegistry()

    @registry.tool()
    async def optional_param(required: str, optional: str | None = None) -> dict:
        return {"required": required, "optional": optional}

    # Call without optional parameter
    result1 = cast(dict[str, object], await registry.call_tool("optional_param", {"required": "test"}))
    assert result1["required"] == "test"
    assert result1["optional"] is None

    # Call with optional parameter
    result2 = cast(
        dict[str, object],
        await registry.call_tool("optional_param", {"required": "test", "optional": "value"}),
    )
    assert result2["required"] == "test"
    assert result2["optional"] == "value"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_preserves_return_types():
    """Test that call_tool preserves various return types."""
    registry = MCPToolRegistry()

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

    assert await registry.call_tool("return_string", {}) == "hello"
    assert await registry.call_tool("return_int", {}) == 42
    assert await registry.call_tool("return_bool", {}) is True
    assert await registry.call_tool("return_dict", {}) == {"key": "value"}
    assert await registry.call_tool("return_list", {}) == [1, 2, 3]


# varargs schema exclusion


@pytest.mark.unit
def test_register_tool_with_varargs_schema_excludes_varargs():
    """Test *args and **kwargs are excluded from generated schema properties."""
    registry = MCPToolRegistry()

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
    registry = MCPToolRegistry()

    @registry.tool()
    async def my_tool(x) -> dict:
        return {"x": x}

    tools = registry.list_tools()
    schema = cast(dict[str, object], tools[0]["inputSchema"])
    props = cast(dict[str, object], schema["properties"])
    assert cast(dict[str, object], props["x"])["type"] == "string"


# duplicate tool name overwrites first registration


@pytest.mark.unit
def test_register_duplicate_tool_overwrites_first():
    """Test registering two tools with the same name keeps only the second handler."""
    registry = MCPToolRegistry()

    @registry.tool(name="same_name")
    async def first_handler() -> str:
        return "first"

    @registry.tool(name="same_name")
    async def second_handler() -> str:
        return "second"

    assert len(registry._tools) == 1
    assert registry._tools["same_name"].handler is second_handler


# Depends(None) does not raise AttributeError


@pytest.mark.unit
def test_tool_decorator_rejects_depends_without_function_or_type():
    """Depends() with no function and no annotation to derive one from fails at decoration."""
    registry = MCPToolRegistry()

    async def my_tool(x: int, dep=Depends(None)) -> int:
        return x

    with pytest.raises(ValueError, match="my_tool: Parameter 'dep' uses Depends\\(\\) without a function"):
        registry.tool(input_schema={"type": "object", "properties": {}})(my_tool)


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
    registry = MCPToolRegistry()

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
    registry = MCPToolRegistry()

    async def my_func(value: str, user: str = Depends(lambda: "anon")) -> str:
        return value

    schema = registry._generate_schema(my_func)
    props = cast(dict[str, object], schema.get("properties", {}))
    assert "value" in props
    assert "user" not in props


# Lines 578-580: call_tool raises MCPError when required Request param has no request


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_raises_mcp_error_when_request_required_but_none():
    """Test call_tool raises MCPError(-32603) when a required Request param has no request.

    Lines 578-580 fire when param annotation matches Request, request is None,
    and param.default is Parameter.empty (no default provided).
    """
    from fastapi import Request

    registry = MCPToolRegistry()

    @registry.tool(input_schema={"type": "object", "properties": {}, "required": []})
    async def needs_request(req: Request) -> str:
        return "ok"

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("needs_request", {}, request=None, background_tasks=None)

    assert exc_info.value.code == -32603
    assert "requires Request" in exc_info.value.message


# ProgressCallback injection behavior


@pytest.mark.unit
def test_progress_callback_filtered_from_schema():
    """Test that progress: ProgressCallback is not included in generated inputSchema.

    The ProgressCallback parameter is injected at call time; clients never
    supply it. It must be absent from the tool's inputSchema properties.
    """
    from fastapi_mcp_router import ProgressCallback

    registry = MCPToolRegistry()

    @registry.tool()
    async def tool_with_progress(value: str, progress: ProgressCallback) -> str:
        """Tool that accepts a progress callback."""
        return value

    tools = registry.list_tools()
    schema = cast(dict[str, object], tools[0]["inputSchema"])
    props = cast(dict[str, object], schema["properties"])

    assert "value" in props
    assert "progress" not in props


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_injects_progress_callback_when_provided():
    """Test call_tool injects a supplied progress_callback into the tool handler.

    When progress_callback is provided and the tool has a progress parameter,
    the callable is forwarded so the tool can call it.
    """
    from fastapi_mcp_router import ProgressCallback

    registry = MCPToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def tool_with_progress(progress: ProgressCallback) -> str:
        """Tool that captures its injected progress callable."""
        received.append(progress)
        return "done"

    async def my_callback(current: int, total: int, message: str | None) -> None:
        pass

    await registry.call_tool("tool_with_progress", {}, progress_callback=my_callback)

    assert len(received) == 1
    assert received[0] is my_callback


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_injects_noop_progress_callback_when_none():
    """Test call_tool injects a no-op async callable when progress_callback is None.

    The tool must receive an awaitable callable it can call unconditionally,
    even when the caller passes no progress_callback.
    """
    from fastapi_mcp_router import ProgressCallback

    registry = MCPToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def tool_with_progress(progress: ProgressCallback) -> str:
        """Tool that captures its injected progress callable."""
        received.append(progress)
        await progress(1, 10, None)
        return "done"

    result = await registry.call_tool("tool_with_progress", {}, progress_callback=None)

    assert result == "done"
    assert len(received) == 1
    # No-op must be async callable (awaitable)
    import asyncio

    assert asyncio.iscoroutinefunction(received[0])


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_progress_callback_ignored_without_progress_param():
    """Test passing progress_callback does not affect tools without a progress parameter.

    Tools that have no ProgressCallback parameter must execute normally
    regardless of whether progress_callback is supplied.
    """
    registry = MCPToolRegistry()

    @registry.tool()
    async def simple_tool(value: str) -> str:
        """Tool without a progress parameter."""
        return value.upper()

    async def my_callback(current: int, total: int, message: str | None) -> None:
        pass

    result = await registry.call_tool(
        "simple_tool",
        {"value": "hello"},
        progress_callback=my_callback,
    )

    assert result == "HELLO"


# title/icons tests


@pytest.mark.unit
def test_list_tools_omits_title_when_not_set():
    """Test tool registered without a title has no title key (never defaulted to name)."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def untitled_tool(name: str) -> str:
        """No title."""
        return name

    tools = registry.list_tools()

    assert "title" not in tools[0]


@pytest.mark.unit
def test_list_tools_format_includes_optional_fields_when_set():
    """Test emitted dict carries name/description/title/inputSchema/annotations/outputSchema."""
    registry = MCPToolRegistry()

    @registry.tool(
        title="Analyzer",
        annotations={"readOnlyHint": True, "title": "Analyze"},
        output_schema={"type": "object", "properties": {}, "required": []},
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
    registry = MCPToolRegistry()

    @registry.tool(
        annotations={
            "readOnlyHint": False,
            "destructiveHint": True,
            "idempotentHint": True,
            "openWorldHint": True,
        }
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
@pytest.mark.parametrize("protocol_version", [None, "2025-06-18", "2025-03-26"])
def test_list_tools_omits_icons_below_negotiated_version(protocol_version):
    """Test icons are omitted when negotiated version is below 2025-11-25."""
    registry = MCPToolRegistry()

    @registry.tool(icons=[{"src": "https://example.com/icon.png"}])
    async def icon_tool() -> str:
        """Tool with icon."""
        return "ok"

    tools = registry.list_tools(protocol_version=protocol_version)

    assert "icons" not in tools[0]


@pytest.mark.unit
def test_list_tools_annotations_vendor_keys_round_trip_unchanged():
    """Test unknown/vendor annotation keys pass through list_tools() verbatim, no error.

    registry.py validates annotations via ToolAnnotations.model_validate() at
    registration time, but ToolAnnotations allows extra fields (extra="allow"),
    so an unrecognized key must survive unmodified with no exception raised.
    """
    registry = MCPToolRegistry()

    @registry.tool(
        annotations={
            "readOnlyHint": True,
            "vendor:acme:priority": "high",
            "x-custom-flag": True,
        }
    )
    async def annotated_tool(value: str) -> str:
        """Tool with vendor-specific annotation keys."""
        return value

    tools = registry.list_tools()
    tool_annotations = cast(dict, tools[0]["annotations"])

    assert tool_annotations["vendor:acme:priority"] == "high"
    assert tool_annotations["x-custom-flag"] is True
    assert tool_annotations["readOnlyHint"] is True


@pytest.mark.unit
@pytest.mark.parametrize(
    "src,expected_scheme",
    [
        pytest.param("http://example.com/icon.png", "http", id="http-scheme"),
        pytest.param("file:///etc/passwd", "file", id="file-scheme"),
    ],
)
def test_tool_icon_with_disallowed_scheme_rejected_at_registration(src: str, expected_scheme: str):
    """Test @registry.tool(icons=...) rejects a non-HTTPS/data: icon src fail-fast.

    Proves Icon.model_validate() is actually invoked on the tool-icon
    registration path: a disallowed-scheme src must raise before the
    decorator returns, naming the disallowed scheme in the error.
    """
    from pydantic import ValidationError

    registry = MCPToolRegistry()

    with pytest.raises(ValidationError, match=expected_scheme):

        @registry.tool(icons=[{"src": src}])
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
        pytest.param(
            "data:image/svg+xml,<svg><script>alert(1)</script></svg>",
            id="svg-script-tag",
        ),
    ],
)
def test_tool_icon_with_unsafe_svg_payload_rejected_at_registration(src: str):
    """Test @registry.tool(icons=...) rejects an executable-content icon src fail-fast.

    Proves the unconditional executable-content scan runs on the tool-icon
    registration path regardless of the declared (or absent) media type.
    """
    from pydantic import ValidationError

    registry = MCPToolRegistry()

    with pytest.raises(ValidationError, match="executable content"):

        @registry.tool(icons=[{"src": src}])
        async def icon_tool() -> str:
            """Tool with an unsafe icon payload."""
            return "ok"


@pytest.mark.unit
def test_tool_icon_valid_https_and_data_uri_survive_registration_and_list_tools():
    """Positive control: valid https:// and data: icons both register and reach list_tools() output.

    Proves the registration-time validation wired in registry.py rejects
    unsafe payloads without also rejecting well-formed ones, and that vendor
    keys on each icon survive the round trip into list_tools() output.
    """
    registry = MCPToolRegistry()

    @registry.tool(
        icons=[
            {"src": "https://example.com/icon.png", "vendor:acme:tier": "gold"},
            {"src": "data:image/png;base64,aGVsbG8=", "vendor:acme:tier": "silver"},
        ]
    )
    async def icon_tool() -> str:
        """Tool with both a https and data: icon."""
        return "ok"

    tools = registry.list_tools(protocol_version="2025-11-25")
    icons = cast(list[dict], tools[0]["icons"])

    assert icons[0]["src"] == "https://example.com/icon.png"
    assert icons[0]["vendor:acme:tier"] == "gold"
    assert icons[1]["src"] == "data:image/png;base64,aGVsbG8="
    assert icons[1]["vendor:acme:tier"] == "silver"


@pytest.mark.unit
def test_tool_context_param_absent_from_input_schema():
    """ToolContext parameters are injected at call time and never exposed to clients."""
    from fastapi_mcp_router import ToolContext

    registry = MCPToolRegistry()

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

    registry = MCPToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def tool_with_context(ctx: ToolContext) -> str:
        """Tool capturing its context."""
        received.append(ctx)
        return "done"

    await registry.call_tool("tool_with_context", {})

    assert len(received) == 1
    assert isinstance(received[0], ToolContext)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_injects_passed_tool_context_by_identity():
    """A supplied tool_context is injected unchanged."""
    from fastapi_mcp_router import ToolContext

    registry = MCPToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def tool_with_context(ctx: ToolContext) -> str:
        """Tool capturing its context."""
        received.append(ctx)
        return "done"

    context = ToolContext()
    await registry.call_tool("tool_with_context", {}, tool_context=context)

    assert received[0] is context


@pytest.mark.unit
def test_optional_tool_context_and_sampling_manager_absent_from_input_schema():
    """`ToolContext | None` and `SamplingManager | None` parameters are excluded from the schema."""
    from fastapi_mcp_router import ToolContext
    from fastapi_mcp_router.session import SamplingManager

    registry = MCPToolRegistry()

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

    registry = MCPToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def optional_tool(ctx: ToolContext | None = None) -> str:
        """Tool capturing its optional context."""
        received.append(ctx)
        return "done"

    context = ToolContext()
    await registry.call_tool("optional_tool", {}, tool_context=context)

    assert received[0] is context


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_injects_default_context_for_optional_tool_context_when_not_passed():
    """Without a supplied context, `ToolContext | None` receives a ToolContext instance."""
    from fastapi_mcp_router import ToolContext

    registry = MCPToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def optional_tool(ctx: ToolContext | None = None) -> str:
        """Tool capturing its optional context."""
        received.append(ctx)
        return "done"

    await registry.call_tool("optional_tool", {})

    assert isinstance(received[0], ToolContext)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_optional_sampling_manager_without_default_receives_none():
    """`SamplingManager | None` with no default gets None when no manager is configured."""
    from fastapi_mcp_router.session import SamplingManager

    registry = MCPToolRegistry()
    received: list[object] = ["unset"]

    @registry.tool()
    async def optional_tool(sm: SamplingManager | None) -> str:
        """Tool capturing its optional sampling manager."""
        received[0] = sm
        return "done"

    await registry.call_tool("optional_tool", {})

    assert received[0] is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_required_sampling_manager_without_manager_raises():
    """A non-optional `SamplingManager` parameter still raises when no manager is configured."""
    from fastapi_mcp_router.session import SamplingManager

    registry = MCPToolRegistry()

    @registry.tool()
    async def required_tool(sm: SamplingManager) -> str:
        """Tool requiring a sampling manager."""
        return "done"

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("required_tool", {})

    assert exc_info.value.code == -32601


@pytest.mark.unit
@pytest.mark.asyncio
async def test_progress_callback_and_sampling_manager_injection_still_work():
    """ProgressCallback and SamplingManager injection is unaffected by ToolContext support."""
    from fastapi_mcp_router import InMemorySessionStore, ProgressCallback
    from fastapi_mcp_router.session import SamplingManager

    registry = MCPToolRegistry()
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
    await registry.call_tool("mixed_tool", {}, progress_callback=my_callback, sampling_manager=manager)

    assert received["progress"] is my_callback
    assert received["sampling"] is manager


@pytest.mark.unit
def test_mcp_header_map_from_annotated_field():
    """x-mcp-header in Annotated Field json_schema_extra populates the header map."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def my_tool(region: Annotated[str, Field(json_schema_extra={"x-mcp-header": "Region"})], n: int = 1) -> dict:
        return {}

    assert registry.get_raw_tools()[0].mcp_headers == {"region": "Region"}


@pytest.mark.unit
def test_mcp_header_map_from_explicit_input_schema():
    """x-mcp-header in an explicit input_schema populates the header map."""
    registry = MCPToolRegistry()
    schema = {
        "type": "object",
        "properties": {"count": {"type": "integer", "x-mcp-header": "Count"}, "other": {"type": "string"}},
    }

    @registry.tool(input_schema=schema)
    async def my_tool(count: int, other: str = "") -> dict:
        return {}

    assert registry.get_raw_tools()[0].mcp_headers == {"count": "Count"}


@pytest.mark.unit
def test_mcp_header_map_empty_without_annotations():
    """Tools without x-mcp-header get an empty header map."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def my_tool(a: str) -> dict:
        return {}

    assert registry.get_raw_tools()[0].mcp_headers == {}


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
def test_mcp_header_invalid_raises_value_error_at_decoration(properties):
    """Invalid x-mcp-header declarations raise ValueError when decorating."""
    registry = MCPToolRegistry()

    with pytest.raises(ValueError):

        @registry.tool(input_schema={"type": "object", "properties": properties})
        async def my_tool() -> dict:
            return {}


@pytest.mark.unit
def test_get_tool_returns_registered_definition():
    """get_tool returns the stored definition itself, with header map populated."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def x(region: Annotated[str, Field(json_schema_extra={"x-mcp-header": "Region"})], n: int = 1) -> dict:
        return {}

    tool = registry.get_tool("x")

    assert tool is registry.get_raw_tools()[0]
    assert tool is not None
    assert tool.mcp_headers == {"region": "Region"}


@pytest.mark.unit
def test_get_tool_unknown_name_returns_none():
    """get_tool returns None for an unregistered name."""
    registry = MCPToolRegistry()

    assert registry.get_tool("missing") is None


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
    registry = MCPToolRegistry()

    @registry.tool()
    async def move(address: _Address) -> str:
        return "ok"

    schema = registry.get_tool("move").input_schema
    assert "_Address" in cast(dict[str, object], schema["$defs"])
    _assert_refs_resolve(schema)


@pytest.mark.unit
def test_enum_parameter_emits_resolvable_defs():
    registry = MCPToolRegistry()

    @registry.tool()
    async def paint(color: _Color) -> str:
        return "ok"

    schema = registry.get_tool("paint").input_schema
    assert "_Color" in cast(dict[str, object], schema["$defs"])
    _assert_refs_resolve(schema)


@pytest.mark.unit
def test_optional_model_parameter_is_anyof_ref_and_null():
    registry = MCPToolRegistry()

    @registry.tool()
    async def move(address: _Address | None = None) -> str:
        return "ok"

    schema = registry.get_tool("move").input_schema
    prop = cast(dict[str, object], schema["properties"])["address"]
    any_of = cast(dict[str, list[dict[str, object]]], prop)["anyOf"]
    assert {"$ref": "#/$defs/_Address"} in any_of
    assert {"type": "null"} in any_of
    _assert_refs_resolve(schema)


@pytest.mark.unit
def test_recursive_model_parameter_ref_resolves():
    registry = MCPToolRegistry()

    @registry.tool()
    async def walk(root: _Node) -> str:
        return "ok"

    schema = registry.get_tool("walk").input_schema
    _assert_refs_resolve(schema)


@pytest.mark.unit
def test_tuple_parameter_uses_prefix_items_without_array_items():
    registry = MCPToolRegistry()

    @registry.tool()
    async def pair(value: tuple[int, str]) -> str:
        return "ok"

    schema = registry.get_tool("pair").input_schema
    prop = cast(dict[str, object], cast(dict[str, object], schema["properties"])["value"])
    assert "prefixItems" in prop
    assert not isinstance(prop.get("items"), list)


@pytest.mark.unit
def test_scalar_tool_schema_has_only_root_keys():
    registry = MCPToolRegistry()

    @registry.tool()
    async def greet(name: str) -> str:
        return name

    schema = registry.get_tool("greet").input_schema
    assert set(schema) == {"type", "properties", "required"}


@pytest.mark.unit
def test_explicit_json_schema_2020_12_input_schema_is_listed_unchanged():
    explicit: dict[str, object] = {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "type": "object",
        "$defs": {
            "address": {
                "$anchor": "addressDef",
                "type": "object",
                "properties": {"street": {"type": "string"}, "city": {"type": "string"}},
            }
        },
        "properties": {
            "name": {"type": "string"},
            "address": {"$ref": "#/$defs/address"},
            "contactMethod": {"type": "string", "enum": ["phone", "email"]},
            "phone": {"type": "string"},
            "email": {"type": "string"},
        },
        "allOf": [{"anyOf": [{"required": ["phone"]}, {"required": ["email"]}]}],
        "if": {"properties": {"contactMethod": {"const": "phone"}}, "required": ["contactMethod"]},
        "then": {"required": ["phone"]},
        "else": {"required": ["email"]},
        "additionalProperties": False,
    }
    registry = MCPToolRegistry()

    @registry.tool(input_schema=explicit)
    async def contact(name: str) -> str:
        return name

    tools = registry.list_tools()
    assert tools[0]["inputSchema"] == explicit


# Argument validation against the generated params model


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_passes_model_instance_for_model_param():
    registry = MCPToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def move(address: _Address) -> str:
        received.append(address)
        return "ok"

    await registry.call_tool("move", {"address": {"street": "Main"}})

    assert isinstance(received[0], _Address)
    assert cast(_Address, received[0]).street == "Main"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_passes_enum_member_for_enum_param():
    registry = MCPToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def paint(color: _Color) -> str:
        received.append(color)
        return "ok"

    await registry.call_tool("paint", {"color": "red"})

    assert received == [_Color.RED]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_validates_recursive_model_into_nested_instances():
    registry = MCPToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def walk(root: _Node) -> str:
        received.append(root)
        return "ok"

    await registry.call_tool("walk", {"root": {"name": "a", "children": [{"name": "b"}]}})

    root = cast(_Node, received[0])
    assert isinstance(root.children[0], _Node)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_coerces_scalar_in_lax_mode():
    registry = MCPToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def count(a: int) -> int:
        received.append(a)
        return a

    await registry.call_tool("count", {"a": "5"})

    assert received == [5]
    assert type(received[0]) is int


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_invalid_scalar_raises_invalid_arguments_without_running_handler():
    from fastapi_mcp_router.exceptions import _InvalidToolArguments

    registry = MCPToolRegistry()
    called: list[bool] = []

    @registry.tool()
    async def count(a: int) -> int:
        called.append(True)
        return a

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("count", {"a": "abc"})

    assert exc_info.value.code == -32602
    assert isinstance(exc_info.value, _InvalidToolArguments)
    assert exc_info.value.message.startswith("Invalid arguments: ")
    assert "a: " in exc_info.value.message
    assert "abc" not in exc_info.value.message
    assert called == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_nested_error_location_is_dot_joined():
    registry = MCPToolRegistry()

    @registry.tool()
    async def move(address: _Address) -> str:
        return "ok"

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("move", {"address": {"street": 5.5}})

    assert exc_info.value.code == -32602
    assert "address.street: " in exc_info.value.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_rejects_unknown_key_without_var_keyword():
    registry = MCPToolRegistry()

    @registry.tool()
    async def echo(a: int) -> int:
        return a

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("echo", {"a": 1, "bogus": 2})

    assert exc_info.value.code == -32602
    assert "bogus: Extra inputs are not permitted" in exc_info.value.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_passes_unknown_key_raw_with_var_keyword():
    registry = MCPToolRegistry()
    received: list[dict[str, object]] = []

    @registry.tool()
    async def echo(a: int, **kwargs: object) -> int:
        received.append(kwargs)
        return a

    await registry.call_tool("echo", {"a": "1", "extra": {"k": "v"}})

    assert received == [{"extra": {"k": "v"}}]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_omitted_optional_param_receives_handler_default_object():
    registry = MCPToolRegistry()
    default = _Address(street="Default")
    received: list[object] = []

    @registry.tool()
    async def move(address: _Address = default) -> str:
        received.append(address)
        return "ok"

    await registry.call_tool("move", {})

    assert received[0] is default


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_does_not_mutate_arguments():
    import copy

    registry = MCPToolRegistry()

    @registry.tool()
    async def move(address: _Address, n: int = 0) -> str:
        return "ok"

    arguments: dict[str, object] = {"address": {"street": "Main"}, "n": "3"}
    snapshot = copy.deepcopy(arguments)

    await registry.call_tool("move", arguments)

    assert arguments == snapshot


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_input_schema_tool_is_not_validated():
    registry = MCPToolRegistry()
    received: list[object] = []

    @registry.tool(input_schema={"type": "object", "properties": {"address": {"type": "object"}}})
    async def move(address: _Address) -> str:
        received.append(address)
        return "ok"

    await registry.call_tool("move", {"address": {"street": "Main"}})

    assert received == [{"street": "Main"}]
    assert registry.get_tool("move").arguments_model is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_input_schema_tool_with_var_keyword_receives_raw_values():
    registry = MCPToolRegistry()
    received: list[dict[str, object]] = []

    @registry.tool(input_schema={"type": "object", "properties": {}})
    async def anything(**kwargs: object) -> str:
        received.append(kwargs)
        return "ok"

    await registry.call_tool("anything", {"a": "1", "b": [1]})

    assert received == [{"a": "1", "b": [1]}]


@pytest.mark.unit
def test_generated_schema_tools_store_arguments_model_including_no_param_tools():
    registry = MCPToolRegistry()

    @registry.tool()
    async def noargs() -> str:
        return "ok"

    assert registry.get_tool("noargs").arguments_model is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_still_injects_tool_context_and_depends():
    from fastapi_mcp_router.session import ToolContext

    registry = MCPToolRegistry()
    received: list[object] = []

    def get_dep() -> str:
        return "dep"

    @registry.tool()
    async def mixed(a: int, ctx: ToolContext, dep: str = Depends(get_dep)) -> str:
        received.extend([a, ctx, dep])
        return "ok"

    await registry.call_tool("mixed", {"a": "2"})

    assert received[0] == 2
    assert isinstance(received[1], ToolContext)
    assert received[2] == "dep"

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("mixed", {"a": 1, "ctx": "x"})
    assert exc_info.value.code == -32602
    assert "ctx: Extra inputs are not permitted" in exc_info.value.message


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_handler_body_validation_error_stays_internal_error():
    from pydantic import ValidationError

    registry = MCPToolRegistry()

    @registry.tool()
    async def boom(a: int) -> int:
        _Address.model_validate({})
        return a

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("boom", {"a": 1})

    assert exc_info.value.code == -32603
    assert isinstance(exc_info.value.__cause__, ValidationError)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_generator_validates_before_iterating():
    from collections.abc import AsyncGenerator

    registry = MCPToolRegistry()
    started: list[bool] = []

    @registry.tool()
    async def stream(n: int) -> AsyncGenerator[dict, None]:
        started.append(True)
        yield {"n": n}

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("stream", {"n": "abc"}, stateful=True)

    assert exc_info.value.code == -32602
    assert started == []


_SIMPLE_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {"x": {"type": "string"}},
    "required": ["x"],
}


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

    registry = MCPToolRegistry()

    @registry.tool(input_schema=_SIMPLE_SCHEMA)
    async def bad_tool(x: str) -> str:
        raise TypeError(message)

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("bad_tool", {"x": "a"})

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Tool execution failed"
    assert not isinstance(exc_info.value, _InvalidToolArguments)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [{}, {"x": "a", "extra": 1}], ids=["missing", "unexpected"])
async def test_call_tool_input_schema_argument_mismatch_skips_handler(arguments: dict[str, object]) -> None:
    from fastapi_mcp_router.exceptions import _InvalidToolArguments

    registry = MCPToolRegistry()
    calls: list[str] = []

    @registry.tool(input_schema=_SIMPLE_SCHEMA)
    async def schema_tool(x: str) -> str:
        calls.append(x)
        return x

    with pytest.raises(_InvalidToolArguments) as exc_info:
        await registry.call_tool("schema_tool", arguments)

    assert exc_info.value.code == -32602
    assert calls == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_input_schema_kwargs_handler_accepts_extra_keys() -> None:
    registry = MCPToolRegistry()

    @registry.tool(input_schema=_SIMPLE_SCHEMA)
    async def kwargs_tool(x: str, **extra: object) -> dict[str, object]:
        return {"x": x, "extra": extra}

    result = await registry.call_tool("kwargs_tool", {"x": "a", "more": 1})

    assert result == {"x": "a", "extra": {"more": 1}}


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("stateful", [False, True])
async def test_call_tool_input_schema_generator_missing_arg_raises_before_start(stateful: bool) -> None:
    from collections.abc import AsyncGenerator

    from fastapi_mcp_router.exceptions import _InvalidToolArguments

    registry = MCPToolRegistry()

    @registry.tool(input_schema=_SIMPLE_SCHEMA)
    async def gen_tool(x: str) -> AsyncGenerator[dict[str, object], None]:
        yield {"x": x}

    with pytest.raises(_InvalidToolArguments) as exc_info:
        await registry.call_tool("gen_tool", {}, stateful=stateful)

    assert exc_info.value.code == -32602


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_input_schema_with_context_missing_user_arg() -> None:
    from fastapi_mcp_router import ToolContext
    from fastapi_mcp_router.exceptions import _InvalidToolArguments

    registry = MCPToolRegistry()

    @registry.tool(input_schema=_SIMPLE_SCHEMA)
    async def ctx_tool(x: str, ctx: ToolContext) -> str:
        return x

    with pytest.raises(_InvalidToolArguments) as exc_info:
        await registry.call_tool("ctx_tool", {})

    assert exc_info.value.code == -32602


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_invalid_arguments_message_caps_entries_at_ten() -> None:
    registry = MCPToolRegistry()

    @registry.tool()
    async def count(a: int) -> int:
        return a

    arguments: dict[str, object] = {"a": "abc", **{f"extra_{i:02d}": i for i in range(14)}}

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("count", arguments)

    message = exc_info.value.message
    assert message.count("Extra inputs are not permitted") == 9
    assert message.endswith("... and 5 more")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_invalid_arguments_message_truncates_long_entries() -> None:
    registry = MCPToolRegistry()

    @registry.tool()
    async def count(a: int) -> int:
        return a

    long_key = "k" * 1000

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("count", {"a": 1, long_key: 1})

    message = exc_info.value.message
    assert long_key not in message
    assert len(message) < 300
    assert message.endswith("...")


@pytest.mark.unit
def test_list_tools_omits_non_object_output_schema_before_stateless_version() -> None:
    registry = MCPToolRegistry()
    array_schema: dict[str, object] = {"type": "array", "items": {"type": "integer"}}
    object_schema: dict[str, object] = {"type": "object"}

    @registry.tool(output_schema=array_schema)
    async def numbers() -> list[int]:
        return [1]

    @registry.tool(output_schema=object_schema)
    async def record() -> dict[str, int]:
        return {}

    legacy = {t["name"]: t for t in registry.list_tools("2025-11-25")}
    stateless = {t["name"]: t for t in registry.list_tools("2026-07-28")}

    assert "outputSchema" not in legacy["numbers"]
    assert legacy["record"]["outputSchema"] == object_schema
    assert stateless["numbers"]["outputSchema"] == array_schema
    assert stateless["record"]["outputSchema"] == object_schema


@pytest.mark.unit
def test_list_tools_keeps_typeless_output_schema_on_legacy_version() -> None:
    registry = MCPToolRegistry()
    ref_schema: dict[str, object] = {
        "$ref": "#/$defs/Item",
        "$defs": {"Item": {"type": "object", "properties": {"id": {"type": "integer"}}}},
    }
    one_of_schema: dict[str, object] = {"oneOf": [{"type": "object"}, {"type": "object", "title": "b"}]}

    @registry.tool(output_schema=ref_schema)
    async def by_ref() -> dict[str, int]:
        return {"id": 1}

    @registry.tool(output_schema=one_of_schema)
    async def either() -> dict[str, int]:
        return {}

    legacy = {t["name"]: t for t in registry.list_tools("2025-06-18")}

    assert legacy["by_ref"]["outputSchema"] == ref_schema
    assert legacy["either"]["outputSchema"] == one_of_schema


@pytest.mark.unit
def test_tool_invalid_task_support_raises_value_error() -> None:
    # Arrange
    registry = MCPToolRegistry()

    # Act / Assert
    with pytest.raises(ValueError, match="task_support"):

        @registry.tool(task_support=cast(Literal["optional"], "sometimes"))
        async def bad(ctx: ToolContext) -> str:
            return "x"


@pytest.mark.unit
def test_tool_task_support_without_tool_context_raises_value_error() -> None:
    # Arrange
    registry = MCPToolRegistry()

    # Act / Assert
    with pytest.raises(ValueError, match="ToolContext"):

        @registry.tool(task_support="optional")
        async def no_ctx(value: str) -> str:
            return value


@pytest.mark.unit
def test_shape_tool_emits_task_support_only_when_tasks_enabled_and_not_forbidden() -> None:
    # Arrange
    registry = MCPToolRegistry()

    @registry.tool(task_support="required")
    async def slow(ctx: ToolContext) -> str:
        return "x"

    @registry.tool()
    async def quick(ctx: ToolContext) -> str:
        return "x"

    slow_def, quick_def = registry.get_raw_tools()

    # Act
    enabled = registry.shape_tool(slow_def, "2026-07-28", tasks_enabled=True)
    disabled = registry.shape_tool(slow_def, "2026-07-28")
    forbidden = registry.shape_tool(quick_def, "2026-07-28", tasks_enabled=True)

    # Assert
    assert enabled["execution"] == {"taskSupport": "required"}
    assert "execution" not in disabled
    assert "execution" not in forbidden


@pytest.mark.unit
def test_list_tools_omits_every_output_schema_before_structured_output_version() -> None:
    registry = MCPToolRegistry()
    schemas: dict[str, dict[str, object]] = {
        "as_object": {"type": "object", "properties": {"a": {"type": "integer"}}},
        "as_typeless": {},
        "as_ref": {"$ref": "#/$defs/Item", "$defs": {"Item": {"type": "object"}}},
        "as_array": {"type": "array", "items": {"type": "integer"}},
    }
    for name, schema in schemas.items():

        async def handler() -> dict[str, int]:
            return {}

        registry.tool(name=name, output_schema=schema)(handler)

    old = registry.list_tools("2025-03-26")

    assert [t["name"] for t in old] == list(schemas)
    assert all("outputSchema" not in t for t in old)


@pytest.mark.unit
@pytest.mark.parametrize("version", [None, "2025-06-18"])
def test_list_tools_keeps_object_output_schema_when_version_unknown_or_supported(version: str | None) -> None:
    registry = MCPToolRegistry()
    object_schema: dict[str, object] = {"type": "object"}
    array_schema: dict[str, object] = {"type": "array", "items": {"type": "integer"}}

    @registry.tool(output_schema=object_schema)
    async def record() -> dict[str, int]:
        return {}

    @registry.tool(output_schema=array_schema)
    async def numbers() -> list[int]:
        return [1]

    tools = {t["name"]: t for t in registry.list_tools(version)}

    assert tools["record"]["outputSchema"] == object_schema
    assert "outputSchema" not in tools["numbers"]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("variant", ["coroutine", "generator"])
async def test_call_tool_failure_log_truncates_tool_name(variant: str, caplog: pytest.LogCaptureFixture):
    """A failing tool's long client-visible name is truncated in the error log."""
    registry = MCPToolRegistry()
    long_name = "t" * 200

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
        await registry.call_tool(long_name, {})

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

    registry = MCPToolRegistry()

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
    assert set(schema["properties"]) == {"query"}
    assert "req" not in schema.get("required", [])
    assert "req" not in definition.arguments_model.model_fields


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_injects_request_with_generated_schema():
    """A Request passed to call_tool reaches a handler that uses the generated schema."""
    from fastapi import Request

    registry = MCPToolRegistry()
    received: list[object] = []

    @registry.tool()
    async def handler(query: str, req: Request) -> str:
        received.append(req)
        return query

    stand_in = cast(Request, object())
    result = await registry.call_tool("handler", {"query": "q"}, request=stand_in, background_tasks=None)

    assert received == [stand_in]
    assert "q" in str(result)


def _annotated_depends_handler_dep() -> str:
    return "sync-user"


async def _annotated_depends_async_dep() -> str:
    return "async-user"


@pytest.mark.unit
def test_generate_schema_filters_annotated_depends_parameter():
    """An ``Annotated[T, Depends(...)]`` parameter stays out of the generated schema."""
    registry = MCPToolRegistry()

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

    registry = MCPToolRegistry()
    stand_in = cast(Request, object())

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

    result = await registry.call_tool("handler", {"value": "v"}, request=stand_in, background_tasks=None)

    assert "v:sync-user:async-user" in str(result)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_rejects_client_value_for_annotated_depends():
    """A client-supplied value for an Annotated Depends parameter is invalid arguments."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def handler(value: str, user: Annotated[str, Depends(_annotated_depends_handler_dep)]) -> str:
        return value

    with pytest.raises(MCPError) as exc_info:
        await registry.call_tool("handler", {"value": "v", "user": "mallory"}, request=None, background_tasks=None)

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
        _NOT_INJECTED,
        _UNMATCHED,
        _framework_value,
        _is_client_parameter,
        _resolve_depends,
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
    resolved = await _resolve_depends(param, None)
    injected = framework is not _UNMATCHED or resolved is not _NOT_INJECTED

    assert injected is not _is_client_parameter("p", param)


def _security_dep() -> str:
    return "secured-user"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["annotated", "default"])
async def test_call_tool_resolves_security_marker_and_hides_it_from_schema(form: str):
    """fastapi.Security counts as a Depends marker, in Annotated metadata and as a default."""
    registry = MCPToolRegistry()

    if form == "annotated":

        @registry.tool()
        async def handler(value: str, user: Annotated[str, Security(_security_dep)]) -> str:
            return f"{value}:{user}"

    else:

        @registry.tool()
        async def handler(value: str, user: str = Security(_security_dep)) -> str:
            return f"{value}:{user}"

    result = await registry.call_tool("handler", {"value": "v"}, request=None, background_tasks=None)

    assert set(registry._tools["handler"].input_schema["properties"]) == {"value"}
    assert "v:secured-user" in str(result)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_resolves_optional_annotated_depends():
    """``Annotated[T, Depends(fn)] | None`` is hidden from the schema and resolved."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def handler(value: str, user: Annotated[str, Depends(_annotated_depends_handler_dep)] | None = None) -> str:
        return f"{value}:{user}"

    result = await registry.call_tool("handler", {"value": "v"}, request=None, background_tasks=None)

    assert set(registry._tools["handler"].input_schema["properties"]) == {"value"}
    assert "v:sync-user" in str(result)


class _ToolService:
    """Class used as an implicit Depends() dependency."""


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["annotated", "default"])
async def test_call_tool_depends_without_function_uses_annotated_type(form: str):
    """Depends() with no function instantiates the annotated class."""
    registry = MCPToolRegistry()

    if form == "annotated":

        @registry.tool()
        async def handler(value: str, svc: Annotated[_ToolService, Depends()]) -> str:
            return f"{value}:{type(svc).__name__}"

    else:

        @registry.tool()
        async def handler(value: str, svc: _ToolService = Depends()) -> str:
            return f"{value}:{type(svc).__name__}"

    result = await registry.call_tool("handler", {"value": "v"}, request=None, background_tasks=None)

    assert "v:_ToolService" in str(result)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["background_tasks", "request_default"])
async def test_call_tool_drops_client_value_for_uninjected_framework_parameter(kind: str):
    """A client value for a router-owned parameter never reaches the handler when nothing is injected."""
    from fastapi import BackgroundTasks, Request

    registry = MCPToolRegistry()
    schema = {"type": "object", "properties": {"value": {"type": "string"}}}

    if kind == "background_tasks":

        @registry.tool(input_schema=schema)
        async def handler(value: str, extra: BackgroundTasks | None = None) -> str:
            return f"{value}:{extra}"

    else:

        @registry.tool(input_schema=schema)
        async def handler(value: str, extra: Request | None = None) -> str:
            return f"{value}:{extra}"

    result = await registry.call_tool(
        "handler", {"value": "v", "extra": "planted"}, request=None, background_tasks=None
    )

    assert "v:None" in str(result)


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

    registry = MCPToolRegistry()

    @registry.tool()
    async def handler(query: str, req: MyRequest) -> str:
        return query

    assert set(registry._tools["handler"].input_schema["properties"]) == {"query"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_handles_postponed_annotations():
    """Handlers under ``from __future__ import annotations`` still get Request, BackgroundTasks and Depends."""
    from fastapi import BackgroundTasks, Request

    from tests.postponed_handlers import postponed_handler

    registry = MCPToolRegistry()
    registry.tool()(postponed_handler)

    result = await registry.call_tool(
        "postponed_handler",
        {"query": "q"},
        request=cast(Request, object()),
        background_tasks=BackgroundTasks(),
    )

    assert set(registry._tools["postponed_handler"].input_schema["properties"]) == {"query"}
    assert "q:dep-user" in str(result)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_resolves_depends_when_return_annotation_is_unresolvable():
    """An unresolvable return annotation does not leave Annotated Depends unresolved, so a client cannot choose it."""
    from tests.postponed_handlers import handler_with_unresolvable_return

    registry = MCPToolRegistry()
    registry.tool(input_schema={"type": "object", "properties": {"message": {"type": "string"}}})(
        handler_with_unresolvable_return
    )

    result = await registry.call_tool(
        "handler_with_unresolvable_return",
        {"message": "a", "user": "attacker"},
        request=None,
        background_tasks=None,
    )

    assert "a:dep-user" in str(result)
    assert "attacker" not in str(result)


@pytest.mark.unit
def test_tool_decorator_rejects_unresolvable_parameter_annotation():
    """A parameter annotation that cannot be evaluated fails at decoration, naming handler and parameter."""
    from tests.postponed_handlers import handler_with_unresolvable_parameter

    registry = MCPToolRegistry()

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
