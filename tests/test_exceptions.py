"""Unit tests for fastapi-mcp-router exceptions module.

Tests MCPError and ToolError exception classes for proper instantiation,
attribute access, inheritance, and behavior across various error scenarios.
"""

import pytest

from fastapi_mcp_router.exceptions import MCPError, ToolError

# MCPError tests


@pytest.mark.unit
def test_mcperror_basic_instantiation():
    """Test MCPError can be instantiated with code and message."""
    error = MCPError(code=-32601, message="Method not found")

    assert error.code == -32601
    assert error.message == "Method not found"
    assert error.data is None
    assert isinstance(error, Exception)


@pytest.mark.unit
def test_mcperror_inherits_from_exception():
    """Test MCPError properly inherits from Exception."""
    error = MCPError(code=-32600, message="Invalid Request")

    assert isinstance(error, Exception)
    assert isinstance(error, MCPError)
    assert str(error) == "Invalid Request"


# ToolError tests


@pytest.mark.unit
def test_toolerror_basic_instantiation():
    """Test ToolError can be instantiated with message."""
    error = ToolError(message="File not found: /path/to/file.txt")

    assert error.message == "File not found: /path/to/file.txt"
    assert error.details is None
    assert isinstance(error, Exception)


@pytest.mark.unit
def test_toolerror_inherits_from_exception():
    """Test ToolError properly inherits from Exception."""
    error = ToolError(message="Tool execution failed")

    assert isinstance(error, Exception)
    assert isinstance(error, ToolError)
    assert str(error) == "Tool execution failed"


# Cross-exception tests


@pytest.mark.unit
def test_mcperror_and_toolerror_are_distinct():
    """Test MCPError and ToolError are distinct exception types."""
    mcp_error = MCPError(code=-32601, message="Method not found")
    tool_error = ToolError(message="Tool execution failed")

    assert type(mcp_error) is not type(tool_error)
    assert not isinstance(mcp_error, ToolError)
    assert not isinstance(tool_error, MCPError)
    assert isinstance(mcp_error, Exception)
    assert isinstance(tool_error, Exception)
