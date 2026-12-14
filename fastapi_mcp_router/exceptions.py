"""Exception classes for MCP protocol and tool execution errors.

This module defines the base MCPRouterError and two exception types for different
error scenarios:

1. MCPError - JSON-RPC protocol-level errors (unrecoverable)
   - Use for: Protocol violations, invalid requests, method not found
   - Result: JSON-RPC error response with error code and message
   - LLM cannot recover - request terminates with error

2. ToolError - Business logic errors (recoverable)
   - Use for: Tool execution failures, validation errors, a record or entity
     a tool looked up does not exist
   - Result: MCP tool response with isError: true (tools only)
   - LLM receives error context and can potentially recover
   - From a resource handler or provider, a prompt handler, or their
     dependencies, a ToolError becomes -32603 keeping its message, with
     details as data.details; to reject an unknown resource URI, raise
     MCPError(INVALID_PARAMS, ...)

Guidelines:
- Raise MCPError for protocol violations (-32700 to -32603)
- Raise ToolError for business logic failures that LLM should see
- Use standard JSON-RPC error codes when applicable
"""

import json
import logging
from typing import Final

from pydantic_core import to_jsonable_python

logger = logging.getLogger(__name__)

_MAX_DETAILS_BYTES: Final[int] = 64 * 1024

PARSE_ERROR: Final[int] = -32700
INVALID_REQUEST: Final[int] = -32600
METHOD_NOT_FOUND: Final[int] = -32601
INVALID_PARAMS: Final[int] = -32602
INTERNAL_ERROR: Final[int] = -32603
SERVER_ERROR: Final[int] = -32000
HEADER_MISMATCH: Final[int] = -32020
MISSING_REQUIRED_CLIENT_CAPABILITY: Final[int] = -32021
UNSUPPORTED_PROTOCOL_VERSION: Final[int] = -32022


class MCPRouterError(Exception):
    """Base of every exception class this library defines.

    Catch it to handle any library-defined error. Never raised directly. It is not
    the base of the ``ValueError`` and ``TypeError`` raised for misconfiguration.
    """


class MCPError(MCPRouterError):
    """MCP protocol error for JSON-RPC level failures.

    This exception represents unrecoverable protocol-level errors that violate
    the JSON-RPC specification or MCP protocol requirements. When raised, the
    error terminates request processing and returns a JSON-RPC error response.

    Standard JSON-RPC error codes:
    - -32700: Parse error (invalid JSON)
    - -32600: Invalid Request (malformed request object)
    - -32601: Method not found
    - -32602: Invalid params
    - -32603: Internal error
    - -32020 to -32099: Reserved for protocol-defined errors (header mismatch,
      missing client capability, unsupported protocol version)
    - -32000 to -32019: Server-defined errors

    Attributes:
        code: JSON-RPC error code (integer)
        message: Human-readable error description
        data: Optional additional error context

    Example:
        >>> # Method not found
        >>> raise MCPError(
        ...     code=-32601,
        ...     message="Method not found: unknown/method"
        ... )

        >>> # Invalid parameters with details
        >>> raise MCPError(
        ...     code=-32602,
        ...     message="Missing required parameter: name",
        ...     data={"received": ["arguments"], "required": ["name", "arguments"]}
        ... )

        >>> # Server-specific error
        >>> raise MCPError(
        ...     code=-32000,
        ...     message="Database connection failed",
        ...     data={"host": "db.example.com", "error": "timeout"}
        ... )
    """

    def __init__(
        self,
        code: int,
        message: str,
        data: dict[str, object] | None = None,
    ) -> None:
        """Initialize MCP protocol error.

        Args:
            code: JSON-RPC error code (standard or server-defined)
            message: Human-readable error description
            data: Optional additional error context
        """
        self.code = code
        self.message = message
        self.data = data
        super().__init__(message)


class _InvalidToolArguments(MCPError):
    """Tool arguments failed validation against the handler signature (code -32602).

    Private subclass of MCPError raised by the registry so callers can tell
    argument validation failures apart from other protocol errors. Not exported.
    """

    def __init__(self, message: str) -> None:
        """Initialize with the invalid-params code.

        Args:
            message: Human-readable description of the invalid arguments
        """
        super().__init__(code=INVALID_PARAMS, message=message)


class ToolError(MCPRouterError):
    r"""Tool execution error for business logic failures.

    This exception represents recoverable business logic errors during tool
    execution. When raised in a tool, the tool returns a result with isError: true,
    allowing the LLM to see the error context and potentially recover through
    retry, alternative approaches, or error handling logic. From a resource
    handler or provider, a prompt handler, or their dependencies, a ToolError
    becomes a -32603 error keeping its message, with details as data.details;
    to reject an unknown resource URI, raise MCPError(INVALID_PARAMS, ...).

    Use ToolError instead of MCPError when:
    - A record or entity a tool looked up does not exist
    - Business validation fails (invalid state, constraints violated)
    - External service errors (API failures, timeouts)
    - Permission denied (user lacks access)

    The LLM receives the error message and optional details, enabling it to:
    - Retry with different parameters
    - Request missing information from user
    - Try alternative tools or approaches
    - Provide meaningful error explanation to user

    Attributes:
        message: Human-readable error description for LLM
        details: Optional structured error context

    The message and details are sent to the client, on resource, prompt, and
    completion paths as well as tools, so they must not hold secrets or PII.
    Details that are not finite JSON or exceed 64 KiB are dropped with an ERROR log.

    Example:
        >>> # File a tool looked up does not exist
        >>> raise ToolError(
        ...     message="File not found: /path/to/file.txt",
        ...     details={"path": "/path/to/file.txt", "exists": False}
        ... )

        >>> # Validation failure
        >>> raise ToolError(
        ...     message="Invalid email format: not-an-email",
        ...     details={"field": "email", "value": "not-an-email", "pattern": r"^[\w\.-]+@[\w\.-]+\.\w+$"}
        ... )

        >>> # External service error
        >>> raise ToolError(
        ...     message="GitHub API rate limit exceeded. Retry after 3600 seconds.",
        ...     details={"service": "github", "limit": 5000, "remaining": 0, "reset_at": "2025-11-09T12:00:00Z"}
        ... )

        >>> # Permission denied
        >>> raise ToolError(
        ...     message="Access denied: user lacks write permission for repository",
        ...     details={"user": "user123", "repository": "org/repo", "required_permission": "write"}
        ... )
    """

    def __init__(
        self,
        message: str,
        details: dict[str, object] | None = None,
    ) -> None:
        """Initialize tool execution error.

        Args:
            message: Human-readable error description for LLM
            details: Optional structured error context
        """
        self.message = message
        self.details = details
        super().__init__(message)


def _jsonable_details(e: ToolError) -> dict[str, object] | None:
    """Return ``{"details": <JSON values>}`` for a ToolError's details, or None when unset.

    An empty dict is still returned wrapped. Details that cannot be converted, hold
    NaN or infinity, or exceed 64 KiB of JSON are dropped, with one ERROR log naming
    only the exception type or the size.
    """
    if e.details is None:
        return None
    try:
        converted = to_jsonable_python(e.details)
        encoded = json.dumps(converted, allow_nan=False)
    except Exception as conversion_error:
        logger.error("ToolError details could not be converted: %s", type(conversion_error).__name__)
        return None
    size = len(encoded.encode())
    if size > _MAX_DETAILS_BYTES:
        logger.error("ToolError details dropped: %d bytes exceeds the %d byte cap", size, _MAX_DETAILS_BYTES)
        return None
    return {"details": converted}


class _InputRequired(BaseException):
    """Internal signal that a stateless handler needs client input to continue.

    Derives from BaseException so handler-level ``except Exception`` blocks do
    not swallow it. Carries no data: the router reads the recorded input
    requests from the per-request context where it runs the handler.
    """


class TaskExistsError(MCPRouterError):
    """A ``TaskStore.create`` call found a record with the same task id.

    Raised by task stores so the router can tell a duplicate id, which leaves nothing
    to clean up, from any other failure, which may have left a partial record.
    """


class TaskLimitError(MCPRouterError):
    """A ``TaskStore.create`` call found the owner at the active-task cap.

    Raised by task stores instead of returning a flag, so a store that refuses silently
    is distinguishable from one that stored the record. Nothing is stored.
    """
