"""Unit tests for handle_tools_list function with excluded_tools parameter.

Tests the tool filtering logic in handle_tools_list to verify:
- Default behavior returns all tools when no exclusions specified
- Exclusions correctly filter out specified tools
- Empty exclusion list does not filter any tools
- Non-existent exclusion names are handled gracefully
- Each listed tool carries name, description, and inputSchema
"""

import pytest

from fastapi_mcp_router.methods import handle_tools_list
from fastapi_mcp_router.registry import MCPToolRegistry


@pytest.fixture(name="registry")
def registry_fixture() -> MCPToolRegistry:
    """Create tool registry with test tools for exclusion testing."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def tool_a() -> str:
        """First test tool."""
        return "a"

    @registry.tool()
    async def tool_b() -> str:
        """Second test tool."""
        return "b"

    @registry.tool()
    async def tool_c() -> str:
        """Third test tool."""
        return "c"

    return registry


def _get_tool_names(result: dict[str, object]) -> list[str]:
    """Extract tool names from handle_tools_list result."""
    tools = result["tools"]
    assert isinstance(tools, list)
    return [t["name"] for t in tools]  # type: ignore[index]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("excluded_tools", "expected"),
    [
        (None, ["tool_a", "tool_b", "tool_c"]),
        ([], ["tool_a", "tool_b", "tool_c"]),
        (["tool_b"], ["tool_a", "tool_c"]),
        (["tool_a", "tool_c"], ["tool_b"]),
        (["nonexistent_tool"], ["tool_a", "tool_b", "tool_c"]),
        (["tool_a", "nonexistent_tool", "another_missing"], ["tool_b", "tool_c"]),
    ],
    ids=["none", "empty", "one", "multiple", "nonexistent", "mixed"],
)
def test_handle_tools_list_filters_excluded_tools(
    registry: MCPToolRegistry, excluded_tools: list[str] | None, expected: list[str]
) -> None:
    """Verify handle_tools_list drops excluded tools and ignores names that are not registered."""
    result = handle_tools_list(registry, excluded_tools=excluded_tools)

    assert sorted(_get_tool_names(result)) == expected
    tools = result["tools"]
    assert isinstance(tools, list)
    for tool in tools:
        assert {"name", "description", "inputSchema"} <= tool.keys()
