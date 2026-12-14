"""Unit tests for fastapi-mcp-router exceptions module.

Tests MCPError and ToolError defaults, string form, inheritance, and that the
two classes stay distinct.
"""

import ast
from pathlib import Path

import pytest

import fastapi_mcp_router
from fastapi_mcp_router import exceptions as exceptions_module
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


_PACKAGE_DIR = Path(fastapi_mcp_router.__file__).parent


@pytest.mark.unit
def test_source_modules_use_named_error_code_constants():
    """Test no module except exceptions.py spells a JSON-RPC error code as a literal."""
    offenders: list[str] = []
    for path in sorted(_PACKAGE_DIR.glob("*.py")):
        if path.name == "exceptions.py":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.UnaryOp)
                and isinstance(node.op, ast.USub)
                and isinstance(node.operand, ast.Constant)
                and isinstance(node.operand.value, int)
                and 32000 <= node.operand.value <= 32768
            ):
                offenders.append(f"{path.name}:{node.lineno}")

    assert offenders == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    ["_HEADER_MISMATCH", "_MISSING_REQUIRED_CLIENT_CAPABILITY", "_UNSUPPORTED_PROTOCOL_VERSION"],
)
def test_exceptions_module_drops_private_error_code_names(name: str):
    """Test the old underscore error-code names no longer exist."""
    assert not hasattr(exceptions_module, name)
