"""Unit tests for fastapi-mcp-router exceptions module.

Tests MCPError and ToolError defaults, string form, inheritance, and that the
two classes stay distinct.
"""

import ast
import inspect
import json
import logging
from pathlib import Path

import pytest

import fastapi_mcp_router
from fastapi_mcp_router import exceptions as exceptions_module
from fastapi_mcp_router.exceptions import MCPError, MCPRouterError, TaskExistsError, ToolError, _InputRequired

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


def _flag_jsonrpc_error_literal(tree: ast.AST) -> list[int]:
    """Return line numbers of dict literals that spell a JSON-RPC error envelope inline.

    An envelope is a dict literal whose keys include both the string constants
    ``"jsonrpc"`` and ``"error"``.

    Limit: ``dict(...)`` calls and keys assigned to a dict after it is created are not checked.
    """
    lines: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            keys = {key.value for key in node.keys if isinstance(key, ast.Constant)}
            if {"jsonrpc", "error"} <= keys:
                lines.append(node.lineno)
    return lines


@pytest.mark.unit
def test_source_modules_build_jsonrpc_errors_through_helpers():
    """Test no module except protocol.py and streams.py spells a JSON-RPC error envelope inline."""
    offenders = [
        f"{path.name}:{line}"
        for path in sorted(_PACKAGE_DIR.glob("*.py"))
        if path.name not in {"protocol.py", "streams.py"}
        for line in _flag_jsonrpc_error_literal(ast.parse(path.read_text(encoding="utf-8")))
    ]

    assert offenders == []


@pytest.mark.unit
def test_flag_jsonrpc_error_literal_detects_envelope_only():
    """Test the AST check flags an envelope and accepts OAuth-style and result dicts."""
    envelope = ast.parse("x = {'jsonrpc': '2.0', 'id': 1, 'error': {'code': 1}}")
    oauth = ast.parse("x = {'error': 'missing_session_id', 'error_description': 'd'}")
    result = ast.parse("x = {'jsonrpc': '2.0', 'id': 1, 'result': {}}")

    assert _flag_jsonrpc_error_literal(envelope) == [1]
    assert _flag_jsonrpc_error_literal(oauth) == []
    assert _flag_jsonrpc_error_literal(result) == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    ["_HEADER_MISMATCH", "_MISSING_REQUIRED_CLIENT_CAPABILITY", "_UNSUPPORTED_PROTOCOL_VERSION"],
)
def test_exceptions_module_drops_private_error_code_names(name: str):
    """Test the old underscore error-code names no longer exist."""
    assert not hasattr(exceptions_module, name)


@pytest.mark.unit
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_jsonable_details_non_finite_float_is_dropped_and_logged(bad: float, caplog: pytest.LogCaptureFixture) -> None:
    """NaN and infinity are not valid JSON, so the details are dropped with one ERROR log."""
    error = ToolError("denied", details={"v": bad})

    with caplog.at_level("ERROR", logger="fastapi_mcp_router.exceptions"):
        payload = exceptions_module._jsonable_details(error)

    assert payload is None
    assert len([r for r in caplog.records if r.levelname == "ERROR"]) == 1


@pytest.mark.unit
def test_jsonable_details_over_size_cap_is_dropped_and_logs_only_size(caplog: pytest.LogCaptureFixture) -> None:
    """Details whose JSON exceeds the cap are dropped; the log names the size, not the content."""
    secret = "s3cret" * 20000
    error = ToolError("denied", details={"blob": secret})

    with caplog.at_level("ERROR", logger="fastapi_mcp_router.exceptions"):
        payload = exceptions_module._jsonable_details(error)

    assert payload is None
    assert len([r for r in caplog.records if r.levelname == "ERROR"]) == 1
    assert "s3cret" not in caplog.text


def _details_of_json_size(size: int) -> dict[str, object]:
    """Return details whose JSON encoding is exactly ``size`` bytes."""
    overhead = len(json.dumps({"k": ""}))
    return {"k": "x" * (size - overhead)}


@pytest.mark.unit
def test_jsonable_details_at_cap_keeps_details() -> None:
    """Details whose JSON is exactly the byte cap are kept."""
    details = _details_of_json_size(exceptions_module._MAX_DETAILS_BYTES)

    result = exceptions_module._jsonable_details(ToolError("m", details=details))

    assert result == {"details": details}


@pytest.mark.unit
def test_jsonable_details_one_byte_over_cap_drops_and_logs_size(caplog: pytest.LogCaptureFixture) -> None:
    """Details one byte over the cap are dropped, and the ERROR log carries the byte size."""
    size = exceptions_module._MAX_DETAILS_BYTES + 1
    details = _details_of_json_size(size)

    with caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.exceptions"):
        result = exceptions_module._jsonable_details(ToolError("m", details=details))

    assert result is None
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert str(size) in errors[0].getMessage()


# MCPRouterError tests


@pytest.mark.unit
def test_exception_classes_derive_from_mcprouter_error():
    """Test every Exception subclass defined in the exceptions module derives from MCPRouterError."""
    defined = [
        cls
        for _, cls in inspect.getmembers(exceptions_module, inspect.isclass)
        if cls.__module__ == exceptions_module.__name__ and issubclass(cls, Exception)
    ]

    assert MCPError in defined
    assert ToolError in defined
    assert TaskExistsError in defined
    assert [cls for cls in defined if not issubclass(cls, MCPRouterError)] == []


@pytest.mark.unit
def test_taskexistserror_is_not_valueerror():
    """Test TaskExistsError no longer derives from ValueError."""
    assert not issubclass(TaskExistsError, ValueError)


@pytest.mark.unit
def test_mcperror_and_toolerror_stay_distinct():
    """Test neither MCPError nor ToolError derives from the other."""
    assert not issubclass(MCPError, ToolError)
    assert not issubclass(ToolError, MCPError)


@pytest.mark.unit
def test_inputrequired_is_not_exception():
    """Test the internal input-required signal stays outside the Exception hierarchy."""
    assert not issubclass(_InputRequired, Exception)
