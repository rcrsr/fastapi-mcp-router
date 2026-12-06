"""Tool registry for MCP tool registration and management.

This module provides the core registry functionality for registering and managing
MCP tools. It includes automatic JSON schema generation from function signatures
using Pydantic TypeAdapter, supporting all Python type hints.

Classes:
    ToolDefinition: Internal storage for tool metadata
    MCPToolRegistry: Main registry for tool registration and execution
"""

import json
import logging
import re
import types
from collections.abc import AsyncGenerator, Callable
from inspect import Parameter, Signature, iscoroutinefunction, signature
from typing import Annotated, Literal, TypeVar, get_args, get_origin, get_type_hints

from pydantic import BaseModel, TypeAdapter, ValidationError

from fastapi_mcp_router.exceptions import MCPError, ToolError, _InvalidToolArguments
from fastapi_mcp_router.session import SamplingManager, ToolContext
from fastapi_mcp_router.types import (
    Icon,
    ProgressCallback,
    ToolAnnotations,
    any_json_output_supported,
    icons_supported,
    structured_output_supported,
)

F = TypeVar("F", bound=types.FunctionType)

logger = logging.getLogger(__name__)


def _unknown_tool_error(name: str) -> MCPError:
    """Build the protocol error for an unknown or filtered-out tool.

    Args:
        name: The requested tool name.

    Returns:
        MCPError with code -32602 (Invalid params) and "Tool not found: {name}".
    """
    return MCPError(code=-32602, message=f"Tool not found: {name}")


_MAX_ERROR_ENTRIES = 10
_MAX_ERROR_ENTRY_CHARS = 200


def _truncate(text: str, limit: int) -> str:
    """Return text cut to limit characters, ending in "..." when shortened."""
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _json_text(value: object) -> str:
    """Return a string unchanged, else its strict JSON encoding.

    Args:
        value: The value to render as text.

    Returns:
        The value itself when it is a str, otherwise its JSON encoding.

    Raises:
        ToolError: If the value is not JSON-serializable (including NaN/Infinity).
    """
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as e:
        logger.error("Tool result is not JSON-serializable: %.80r", e)
        raise ToolError("Tool result is not JSON-serializable") from e


def _structured_result(value: object) -> dict[str, object]:
    """Wrap an output_schema tool result as structuredContent plus text content.

    Args:
        value: The tool's return value (or collected generator yields).

    Returns:
        Dict with the value unchanged under "structuredContent" and one text
        block under "content" (the string itself, else its JSON encoding).

    Raises:
        ToolError: If the value is not JSON-serializable (including NaN/Infinity).
    """
    return {"structuredContent": value, "content": [{"type": "text", "text": _json_text(value)}]}


def _is_type_or_contains_type(annotation: object, target_type: type, type_name: str) -> bool:
    """Check if annotation is target_type or contains it in a Union.

    Handles direct types, Union types (X | Y), and Optional types (X | None).
    Uses both identity check and string name comparison for robustness.

    Args:
        annotation: Type annotation to check
        target_type: Type class to search for (e.g., Request, BackgroundTasks)
        type_name: Simple type name for string comparison (e.g., "Request")

    Returns:
        True if annotation matches target_type or contains it in a Union
    """
    # Direct type match
    if annotation is target_type:
        return True

    # String name match (handles different import sources)
    if hasattr(annotation, "__name__") and annotation.__name__ == type_name:
        return True

    # Check for Union types (X | Y or Optional[X])
    origin = get_origin(annotation)
    if origin is not None:
        # For Union types, check all args
        args = get_args(annotation)
        for arg in args:
            # Skip NoneType in Union
            if arg is type(None):
                continue
            # Recursively check each union member
            if _is_type_or_contains_type(arg, target_type, type_name):
                return True

    return False


def _is_async_generator_annotation(hint: object) -> bool:
    """Check if a type hint is AsyncGenerator[dict, None].

    Accepts both collections.abc.AsyncGenerator and typing.AsyncGenerator
    as the origin. Only returns True when the first type argument is dict.

    Args:
        hint: Return type annotation to inspect

    Returns:
        True if hint is AsyncGenerator[dict, None]
    """
    if hint is None:
        return False

    origin = get_origin(hint)
    if origin is None:
        return False

    # Accept both collections.abc.AsyncGenerator and typing.AsyncGenerator
    # origins (they differ across Python versions and import paths).
    import typing as _typing

    if origin not in (AsyncGenerator, _typing.AsyncGenerator):
        return False

    args = get_args(hint)
    # AsyncGenerator[YieldType, SendType] — we require YieldType == dict
    if not args:
        return False

    return args[0] is dict


def _is_progress_callback_annotation(annotation: object) -> bool:
    """Check if an annotation is the ProgressCallback type alias.

    Performs identity comparison against the ProgressCallback type alias
    from fastapi_mcp_router.types.

    Args:
        annotation: Type annotation to check

    Returns:
        True if annotation is exactly ProgressCallback
    """
    return annotation is ProgressCallback


def _annotation_allows_none(annotation: object) -> bool:
    """Check if an annotation is a union that includes None (``X | None``).

    Args:
        annotation: Type annotation to check

    Returns:
        True if None is one of the union members
    """
    return get_origin(annotation) is not None and type(None) in get_args(annotation)


def _is_sampling_manager_annotation(annotation: object) -> bool:
    """Check if an annotation is SamplingManager or a union containing it.

    Matches ``SamplingManager`` and ``SamplingManager | None``.

    Args:
        annotation: Type annotation to check

    Returns:
        True if annotation is or contains SamplingManager
    """
    return _is_type_or_contains_type(annotation, SamplingManager, "SamplingManager")


_TASK_SUPPORT_VALUES = ("forbidden", "optional", "required")


def _is_tool_context_annotation(annotation: object) -> bool:
    """Check if an annotation is ToolContext or a union containing it.

    Matches ``ToolContext`` and ``ToolContext | None``.

    Args:
        annotation: The parameter annotation to check.

    Returns:
        True if annotation is or contains ToolContext
    """
    return _is_type_or_contains_type(annotation, ToolContext, "ToolContext")


_UNMATCHED = object()
_NOT_INJECTED = object()


def _is_injected_annotation(annotation: object) -> bool:
    """Check if an annotation marks a parameter injected by the framework.

    Matches Request, BackgroundTasks, SamplingManager and ToolContext, bare or
    inside a union or ``Annotated``, plus ProgressCallback by identity. This is
    the set ``_framework_value`` dispatches on.

    Args:
        annotation: Type annotation to check

    Returns:
        True if the parameter is injected rather than supplied by the client
    """
    from fastapi import BackgroundTasks, Request

    return (
        _is_type_or_contains_type(annotation, Request, "Request")
        or _is_type_or_contains_type(annotation, BackgroundTasks, "BackgroundTasks")
        or _is_progress_callback_annotation(annotation)
        or _is_sampling_manager_annotation(annotation)
        or _is_tool_context_annotation(annotation)
    )


def _depends_marker(param: Parameter) -> object | None:
    """Return the FastAPI ``Depends`` marker declared on a parameter, if any.

    The default wins over ``Annotated`` metadata; among metadata items the last
    ``Depends`` wins. Only a top-level ``Annotated`` is inspected.

    Args:
        param: Inspected parameter.

    Returns:
        The marker whose class is named ``Depends``, or None.
    """
    if type(param.default).__name__ == "Depends":
        return param.default
    if get_origin(param.annotation) is Annotated:
        for item in reversed(get_args(param.annotation)[1:]):
            if type(item).__name__ == "Depends":
                return item
    return None


def _is_client_parameter(param_name: str, param: Parameter) -> bool:
    """Return True when a handler parameter is supplied by the client.

    Args:
        param_name: Parameter name.
        param: Inspected parameter.

    Returns:
        False for self/cls, *args/**kwargs, Depends markers, and parameters
        injected at call time (Request, BackgroundTasks, ProgressCallback,
        SamplingManager, ToolContext).
    """
    if param_name in ("self", "cls"):
        return False
    if param.kind in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD):
        return False
    if _depends_marker(param) is not None:
        return False
    return not _is_injected_annotation(param.annotation)


async def _noop_progress(current: int, total: int, message: str | None) -> None:
    """Accept progress reports and discard them."""


def _request_value(name: str, param: Parameter, request: object | None) -> object:
    """Return the value to inject for a Request-typed parameter.

    Args:
        name: Tool name, used in the error message.
        param: Request-typed parameter.
        request: Optional FastAPI Request.

    Returns:
        The request, or the not-injected marker when the parameter has a default.

    Raises:
        MCPError: If the parameter is required and request is None.
    """
    if request is not None:
        return request
    if param.default is Parameter.empty:
        raise MCPError(
            code=-32603,
            message=f"Tool {name} requires Request but none provided",
        )
    return _NOT_INJECTED


def _sampling_value(param: Parameter, sampling_manager: object | None) -> object:
    """Return the value to inject for a SamplingManager-typed parameter.

    Args:
        param: SamplingManager-typed parameter.
        sampling_manager: Optional SamplingManager.

    Returns:
        The manager, None for a required optional-typed parameter, or the
        not-injected marker when the parameter has a default.

    Raises:
        MCPError: If the parameter is required, not None-allowing, and no manager exists.
    """
    if sampling_manager is not None:
        return sampling_manager
    if param.default is not Parameter.empty:
        return _NOT_INJECTED
    if not _annotation_allows_none(param.annotation):
        raise MCPError(
            code=-32601,
            message="Sampling requires stateful mode with sampling_enabled=True",
        )
    return None


def _framework_value(
    name: str,
    param: Parameter,
    request: object | None,
    background_tasks: object | None,
    progress_callback: object | None,
    sampling_manager: object | None,
    tool_context: object | None,
) -> object:
    """Return the framework object to inject for a parameter, by annotation.

    Args:
        name: Tool name, used in error messages.
        param: Inspected parameter.
        request: Optional FastAPI Request.
        background_tasks: Optional FastAPI BackgroundTasks.
        progress_callback: Optional ProgressCallback; a no-op when None.
        sampling_manager: Optional SamplingManager.
        tool_context: Optional ToolContext; a detached one when None.

    Returns:
        The value to inject, ``_NOT_INJECTED`` when the annotation matched but
        nothing is injected, or ``_UNMATCHED`` when the annotation is not a
        framework type.
    """
    from fastapi import BackgroundTasks, Request

    annotation = param.annotation
    if _is_type_or_contains_type(annotation, Request, "Request"):
        return _request_value(name, param, request)
    if _is_type_or_contains_type(annotation, BackgroundTasks, "BackgroundTasks"):
        return background_tasks if background_tasks is not None else _NOT_INJECTED
    if _is_progress_callback_annotation(annotation):
        return progress_callback if progress_callback is not None else _noop_progress
    if _is_sampling_manager_annotation(annotation):
        return _sampling_value(param, sampling_manager)
    if _is_tool_context_annotation(annotation):
        return tool_context if tool_context is not None else ToolContext()
    return _UNMATCHED


async def _resolve_depends(param: Parameter, request: object | None) -> object:
    """Resolve the parameter's Depends marker, whether default or Annotated metadata.

    Precedence follows ``_depends_marker``: the default wins, then the last
    Depends in the Annotated metadata.

    Args:
        param: Parameter whose default or Annotated metadata may hold a Depends marker.
        request: Optional FastAPI Request, passed to dependencies that take one.

    Returns:
        The dependency's result, or the not-injected marker when the parameter
        has no marker or the marker has no dependency (``Depends()``).
    """
    from fastapi import Request

    marker = _depends_marker(param)
    if marker is None:
        return _NOT_INJECTED
    dependency_fn = getattr(marker, "dependency", None)
    if dependency_fn is None:
        return _NOT_INJECTED

    dep_kwargs: dict[str, object] = {}
    for dep_param_name, dep_param in signature(dependency_fn).parameters.items():
        if request is not None and _is_type_or_contains_type(dep_param.annotation, Request, "Request"):
            dep_kwargs[dep_param_name] = request

    if iscoroutinefunction(dependency_fn):
        return await dependency_fn(**dep_kwargs)
    return dependency_fn(**dep_kwargs)


_MCP_HEADER_KEY = "x-mcp-header"
_MCP_HEADER_TYPES = ("string", "integer", "number", "boolean")
# RFC 9110 token: the characters a header field name may contain.
_HTTP_TOKEN = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")


def _collect_mcp_headers(tool_name: str, schema: dict[str, object]) -> dict[str, str]:
    """Collect and validate x-mcp-header annotations from a tool input schema.

    Args:
        tool_name: Tool name, used in error messages.
        schema: JSON schema for the tool input.

    Returns:
        Mapping of property name to header name; empty when none are declared.

    Raises:
        ValueError: If a header value is not a non-empty string, is not a
            valid HTTP token (RFC 9110 tchar set), duplicates another
            header ignoring case, or annotates a property whose type is not
            string, integer, number or boolean.
    """
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        return {}

    headers: dict[str, str] = {}
    seen: dict[str, str] = {}
    for prop_name, prop_schema in properties.items():
        if not isinstance(prop_schema, dict) or _MCP_HEADER_KEY not in prop_schema:
            continue
        where = f"Tool {tool_name!r} property {prop_name!r}"
        header = prop_schema[_MCP_HEADER_KEY]
        if not isinstance(header, str) or not header:
            raise ValueError(f"{where}: {_MCP_HEADER_KEY} must be a non-empty string")
        if not _HTTP_TOKEN.fullmatch(header):
            raise ValueError(
                f"{where}: {_MCP_HEADER_KEY} {header!r} must be a valid HTTP token "
                "(letters, digits and !#$%&'*+-.^_`|~ only)"
            )
        if prop_schema.get("type") not in _MCP_HEADER_TYPES:
            raise ValueError(f"{where}: {_MCP_HEADER_KEY} requires a string, integer, number or boolean property")
        folded = header.lower()
        if folded in seen:
            raise ValueError(f"{where}: duplicate {_MCP_HEADER_KEY} {header!r} (also used by {seen[folded]!r})")
        seen[folded] = prop_name
        headers[prop_name] = header
    return headers


class ToolDefinition:
    """Internal storage for tool metadata.

    Stores complete tool information including name, description, JSON schema,
    annotations, the async handler function, generator flag, and output schema.

    Attributes:
        name: Tool name identifier
        description: Human-readable tool description
        input_schema: JSON schema for tool parameters
        annotations: Optional MCP annotations for tool capabilities
        handler: Async function implementing tool logic
        is_generator: True when handler is an AsyncGenerator[dict, None]
        output_schema: Optional JSON schema describing structured tool output
        title: Optional human-readable display label, distinct from name
        icons: Optional list of icon descriptors. Each entry is validated
            against Icon at registration time in MCPToolRegistry.tool(),
            then stored here verbatim (not the validated model dump) so
            vendor-specific keys survive unmodified.
        mcp_headers: Mapping of input property name to its x-mcp-header name
        arguments_model: Internal Pydantic model built from the handler
            signature that call_tool validates arguments against. Non-None for
            every generated-schema tool (including tools without parameters),
            None for tools registered with a user-supplied input_schema.
    """

    name: str
    description: str
    input_schema: dict[str, object]
    annotations: dict[str, object] | None
    handler: Callable
    is_generator: bool
    output_schema: dict[str, object] | None
    title: str | None
    icons: list[dict[str, object]] | None
    mcp_headers: dict[str, str]
    arguments_model: type[BaseModel] | None
    task_support: str

    def __init__(
        self,
        name: str,
        description: str,
        input_schema: dict[str, object],
        handler: Callable,
        annotations: dict[str, object] | None = None,
        is_generator: bool = False,
        output_schema: dict[str, object] | None = None,
        title: str | None = None,
        icons: list[dict[str, object]] | None = None,
        mcp_headers: dict[str, str] | None = None,
        arguments_model: type[BaseModel] | None = None,
        task_support: str = "forbidden",
    ) -> None:
        """Initialize tool definition.

        Args:
            name: Tool name identifier
            description: Human-readable tool description
            input_schema: JSON schema for tool parameters
            handler: Async function implementing tool logic
            annotations: Optional MCP annotations for tool capabilities
            is_generator: True when handler yields via AsyncGenerator[dict, None]
            output_schema: Optional JSON schema describing structured tool output
            title: Optional human-readable display label, distinct from name
            icons: Optional list of icon descriptors, verbatim dicts
            mcp_headers: Mapping of input property name to x-mcp-header name
            arguments_model: Internal params model used to validate call arguments
            task_support: Task augmentation support: "forbidden", "optional" or "required"
        """
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.annotations = annotations
        self.handler = handler
        self.is_generator = is_generator
        self.output_schema = output_schema
        self.title = title
        self.icons = icons
        self.mcp_headers = mcp_headers or {}
        self.arguments_model = arguments_model
        self.task_support = task_support


class MCPToolRegistry:
    """Registry for MCP tool registration and management.

    Provides decorator-based tool registration with automatic JSON schema
    generation from function signatures using Pydantic TypeAdapter. Supports
    all Python type hints including Optional, Literal, Union, nested models,
    and complex generic types.

    The registry handles:
    - Tool registration via @tools.tool() decorator
    - Automatic schema generation from type hints
    - FastAPI Depends() parameter filtering
    - Tool discovery via list_tools()
    - Tool execution via call_tool()

    Example:
        >>> tools = MCPToolRegistry()
        >>>
        >>> @tools.tool()
        >>> async def greet(name: str, excited: bool = False) -> dict[str, str]:
        ...     '''Greet a user by name.'''
        ...     greeting = f"Hello, {name}!" if not excited else f"Hello, {name}!!!"
        ...     return {"message": greeting}
        >>>
        >>> # List registered tools
        >>> tool_list = tools.list_tools()
        >>> print(tool_list[0]["name"])
        greet
        >>>
        >>> # Execute tool
        >>> import asyncio
        >>> result = asyncio.run(tools.call_tool("greet", {"name": "Alice", "excited": True}))
        >>> print(result["message"])
        Hello, Alice!!!

    Example with complex types:
        >>> from typing import Literal
        >>>
        >>> @tools.tool()
        >>> async def create_task(
        ...     action: Literal["create", "update", "delete"],
        ...     priority: int = 1,
        ...     tags: list[str] | None = None
        ... ) -> dict[str, object]:
        ...     '''Create or modify a task.'''
        ...     return {"action": action, "priority": priority, "tags": tags or []}
        >>>
        >>> # Auto-generated schema includes enum for Literal type
        >>> schema = tools.list_tools()[0]["inputSchema"]
        >>> print(schema["properties"]["action"]["enum"])
        ['create', 'update', 'delete']

    Example with FastAPI dependencies (requires explicit schema):
        >>> from fastapi import Depends
        >>>
        >>> def get_user() -> str:
        ...     return "authenticated_user"
        >>>
        >>> @tools.tool(
        ...     input_schema={
        ...         "type": "object",
        ...         "properties": {"message": {"type": "string"}},
        ...         "required": ["message"]
        ...     }
        ... )
        >>> async def send_message(
        ...     message: str,
        ...     user: str = Depends(get_user)  # Filtered from schema
        ... ) -> dict[str, str]:
        ...     '''Send a message as authenticated user.'''
        ...     return {"from": user, "message": message}
    """

    _tools: dict[str, ToolDefinition]

    def __init__(self) -> None:
        """Initialize empty tool registry."""
        self._tools = {}

    def tool(
        self,
        name: str | None = None,
        description: str | None = None,
        input_schema: dict[str, object] | None = None,
        annotations: dict[str, object] | None = None,
        output_schema: dict[str, object] | None = None,
        title: str | None = None,
        icons: list[dict[str, object]] | None = None,
        task_support: Literal["forbidden", "optional", "required"] = "forbidden",
    ) -> Callable:
        """Register function as MCP tool.

        Decorator for registering async functions as MCP tools. Automatically
        generates JSON schema from function signature unless explicit schema
        provided. Validates function is async and stores tool metadata.

        Args:
            name: Tool name (defaults to function name)
            description: Tool description (defaults to function docstring)
            input_schema: JSON schema for parameters (auto-generated if not provided)
            annotations: MCP annotations for tool capabilities (e.g., {"readOnlyHint": True}).
                Validated via ToolAnnotations.model_validate() at registration
                time; unknown/vendor keys are preserved verbatim since
                ToolAnnotations allows extra fields.
            output_schema: JSON schema describing structured tool output. When set,
                outputSchema is included in tools/list (protocol versions
                2025-06-18 and later) and call_tool returns
                structuredContent alongside the backward-compatible text content.
                The schema may describe any JSON value (object, array, string,
                number, boolean, null), and structuredContent is the tool's
                return value unchanged.
            title: Human-readable display label for the tool. Distinct from name;
                never defaults to it. Omitted from tools/list when not provided.
            icons: Optional list of icon descriptor dicts. Each entry is
                validated via Icon.model_validate() at registration time, then
                stored and re-emitted verbatim (preserving vendor-specific
                keys). Only emitted in tools/list for clients negotiating a
                protocol version that supports icons.
            task_support: Whether the tool may run as a task: "forbidden" (default),
                "optional" or "required". Anything other than "forbidden" needs a
                ToolContext parameter, since the handler becomes a task by calling
                ToolContext.start_task(). Emitted as execution.taskSupport in
                tools/list only when the router has the tasks extension enabled.
                "required" is enforced only by the client-declaration check
                (-32021 when the client has not declared the tasks extension) on
                a stateless request with the extension enabled. It does not force
                the handler to call start_task(): a handler that never does
                returns a plain result, and on a legacy protocol version the tool
                runs synchronously. A router built from this registry by
                create_mcp_router logs one warning per tool when the tasks
                extension is not enabled: at construction for tools already
                registered, on the first tools/call for tools registered later.

        Returns:
            Decorator function that returns original function unchanged

        Raises:
            TypeError: If decorated function is not async
            ValueError: If task_support is not a known value, or is not
                "forbidden" and the function has no ToolContext parameter
            pydantic.ValidationError: If an icon dict fails Icon validation
                (e.g. src uses a disallowed scheme), or if a known annotation
                field (e.g. readOnlyHint) fails ToolAnnotations validation

        Example:
            >>> @tools.tool()
            >>> async def simple_tool(value: str) -> str:
            ...     '''Process a value.'''
            ...     return value.upper()

        Example with custom name and description:
            >>> @tools.tool(
            ...     name="custom_name",
            ...     description="Custom description"
            ... )
            >>> async def my_tool() -> dict:
            ...     return {"status": "ok"}

        Example with annotations (MCP 2025-06-18):
            >>> @tools.tool(annotations={"readOnlyHint": True})
            >>> async def get_data() -> dict:
            ...     '''Retrieve data without side effects.'''
            ...     return {"data": "value"}

        Example with explicit schema (required for FastAPI dependencies):
            >>> @tools.tool(
            ...     input_schema={
            ...         "type": "object",
            ...         "properties": {"count": {"type": "integer"}},
            ...         "required": ["count"]
            ...     }
            ... )
            >>> async def count_items(
            ...     count: int,
            ...     db: Database = Depends(get_db)
            ... ) -> dict:
            ...     return {"total": count}

        Example with output schema (MCP 2025-06-18 structured content):
            >>> @tools.tool(
            ...     output_schema={
            ...         "type": "object",
            ...         "properties": {"score": {"type": "number"}},
            ...         "required": ["score"]
            ...     }
            ... )
            >>> async def analyze(text: str) -> dict:
            ...     '''Analyze text and return a score.'''
            ...     return {"score": 0.95}
        """

        def decorator(func: F) -> F:
            from inspect import isasyncgenfunction

            # Validate function is async (coroutine or async generator)
            if not iscoroutinefunction(func) and not isasyncgenfunction(func):
                raise TypeError(f"Tool function {func.__name__} must be async. Add 'async def' to function definition.")

            if task_support not in _TASK_SUPPORT_VALUES:
                raise ValueError(
                    f"Tool {func.__name__}: task_support must be one of {_TASK_SUPPORT_VALUES}, got {task_support!r}"
                )
            if task_support != "forbidden" and not any(
                _is_tool_context_annotation(param.annotation) for param in signature(func).parameters.values()
            ):
                raise ValueError(
                    f"Tool {func.__name__}: task_support={task_support!r} requires a ToolContext parameter"
                )

            tool_name = name or func.__name__
            tool_description = description or (func.__doc__ or "").strip()

            # Auto-generate input schema from function signature
            arguments_model: type[BaseModel] | None = None
            if input_schema is None:
                arguments_model = self._build_arguments_model(func)
                schema = self._schema_from_model(arguments_model)
            else:
                schema = input_schema
            mcp_headers = _collect_mcp_headers(tool_name, schema)

            # Detect AsyncGenerator[dict, None] return annotation
            try:
                hints = get_type_hints(func)
                return_hint = hints.get("return")
            except Exception:
                return_hint = None
            is_gen = _is_async_generator_annotation(return_hint)

            if icons is not None:
                for icon in icons:
                    Icon.model_validate(icon)

            if annotations is not None:
                # extra="allow" on ToolAnnotations preserves vendor/unknown keys
                # verbatim while still type-checking the known hint fields.
                ToolAnnotations.model_validate(annotations)

            # Store tool definition
            self._tools[tool_name] = ToolDefinition(
                name=tool_name,
                description=tool_description,
                input_schema=schema,
                handler=func,
                annotations=annotations,
                is_generator=is_gen,
                output_schema=output_schema,
                title=title,
                icons=icons,
                mcp_headers=mcp_headers,
                arguments_model=arguments_model,
                task_support=task_support,
            )

            return func

        return decorator

    def _generate_schema(self, func: types.FunctionType) -> dict[str, object]:
        """Generate JSON schema from function signature using Pydantic TypeAdapter.

        Uses Pydantic TypeAdapter to generate JSON schema from function type hints.
        Supports all Python type hints including:
        - Basic types: str, int, bool, float
        - Generics: list[T], dict[K,V], tuple[T, ...]
        - Optional types: T | None
        - Literal types: Literal["a", "b", "c"]
        - Union types: str | int
        - Nested models: Pydantic BaseModel subclasses

        Special parameter handling:
        - Skips self, cls parameters
        - Skips *args, **kwargs parameters
        - Skips FastAPI Depends() parameters (not part of MCP interface)
        - Parameters without defaults are required
        - Parameters with defaults are optional

        Args:
            func: Function to generate schema for

        Returns:
            JSON schema dict with exactly the root keys type, properties, and
            required, plus "$defs" (copied unchanged from Pydantic) only when
            Pydantic emits a non-empty "$defs". Refs in properties use
            "#/$defs/..." and resolve against it; there is no root title or
            "$schema", and refs are never inlined.

        Example:
            >>> async def simple(name: str, count: int = 1) -> dict:
            ...     return {"name": name, "count": count}
            >>>
            >>> schema = registry._generate_schema(simple)
            >>> print(schema)
            {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "count": {"type": "integer", "default": 1}
                },
                "required": ["name"]
            }

        Example with complex types:
            >>> from typing import Literal
            >>>
            >>> async def complex(
            ...     action: Literal["create", "update"],
            ...     tags: list[str] | None = None
            ... ) -> dict:
            ...     return {}
            >>>
            >>> schema = registry._generate_schema(complex)
            >>> print(schema["properties"]["action"]["enum"])
            ['create', 'update']

        Example with FastAPI dependency (filtered from schema):
            >>> from fastapi import Depends
            >>>
            >>> async def with_dep(
            ...     message: str,
            ...     user: str = Depends(lambda: "user")
            ... ) -> dict:
            ...     return {}
            >>>
            >>> schema = registry._generate_schema(with_dep)
            >>> print("user" in schema["properties"])
            False
        """
        return self._schema_from_model(self._build_arguments_model(func))

    def _build_arguments_model(self, func: types.FunctionType) -> type[BaseModel]:
        """Build the dynamic Pydantic model of a handler's client-supplied parameters.

        Injected parameters (Depends, Request, BackgroundTasks,
        ProgressCallback, SamplingManager, ToolContext) and *args/**kwargs are excluded. The model has no fields
        when the handler takes no client parameters.

        Args:
            func: Tool handler function.

        Returns:
            Pydantic model class with one field per client-supplied parameter.
        """
        sig = signature(func)

        # Build dictionary of parameter types
        param_types: dict[str, object] = {}
        param_defaults: dict[str, object] = {}

        for param_name, param in sig.parameters.items():
            if not _is_client_parameter(param_name, param):
                continue

            # Extract type annotation
            param_type = param.annotation
            if param_type is Parameter.empty:
                param_type = str  # Default to string

            param_types[param_name] = param_type

            # Track if parameter has default
            if param.default is not Parameter.empty:
                param_defaults[param_name] = param.default

        # Create a temporary model class for all parameters
        fields: dict[str, tuple[object, object]] = {}
        for param_name, param_type in param_types.items():
            if param_name in param_defaults:
                # Optional parameter with default
                fields[param_name] = (param_type, param_defaults[param_name])
            else:
                # Required parameter
                fields[param_name] = (param_type, ...)

        # Create dynamic model with all fields
        model: type[BaseModel] = type(
            f"{func.__name__}_params",
            (BaseModel,),
            {
                "__annotations__": {k: v[0] for k, v in fields.items()},
                **{k: v[1] for k, v in fields.items()},
            },
        )
        return model

    def _schema_from_model(self, model: type[BaseModel]) -> dict[str, object]:
        """Convert a params model into the MCP input schema shape.

        Args:
            model: Model returned by _build_arguments_model.

        Returns:
            JSON schema dict with type, properties, required and optional $defs.
        """
        # No parameters case
        if not model.model_fields:
            return {"type": "object", "properties": {}, "required": []}

        # Generate schema using TypeAdapter
        adapter: TypeAdapter = TypeAdapter(model)
        schema = adapter.json_schema()

        # Extract parameter schema (strip model wrapper). Properties may hold
        # "#/$defs/..." refs, so "$defs" is carried over unchanged to keep them resolvable.
        result: dict[str, object] = {
            "type": "object",
            "properties": schema.get("properties", {}),
            "required": schema.get("required", []),
        }
        if schema.get("$defs"):
            result["$defs"] = schema["$defs"]
        return result

    def list_tools(self, protocol_version: str | None = None) -> list[dict[str, object]]:
        """List all registered tools with schemas.

        Returns list of tool definitions in MCP format with name, description,
        inputSchema, and optional title/annotations/outputSchema/icons fields.
        Used by MCP protocol to expose available tools to clients. Order is
        deterministic: tools appear in registration order on every call.

        Args:
            protocol_version: Negotiated MCP protocol version string (e.g.
                "2025-11-25"). Controls whether icons are emitted: icons
                require a version of "2025-11-25" or later. Defaults to None,
                which omits icons regardless of whether a tool defines them.
                outputSchema is omitted for versions before "2025-06-18" (None
                keeps it). An outputSchema whose "type" is not "object" is
                emitted only for "2026-07-28" or later; earlier specs require
                an object schema.

        Returns:
            List of tool definition dicts with name, description, inputSchema,
            title (if provided), annotations (if provided), outputSchema (if
            provided), and icons (if provided and protocol_version supports it)

        Example:
            >>> tools = MCPToolRegistry()
            >>>
            >>> @tools.tool()
            >>> async def greet(name: str) -> str:
            ...     '''Greet a user.'''
            ...     return f"Hello, {name}"
            >>>
            >>> tool_list = tools.list_tools()
            >>> print(tool_list)
            [
                {
                    "name": "greet",
                    "description": "Greet a user.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"}
                        },
                        "required": ["name"]
                    }
                }
            ]

        Example with annotations:
            >>> @tools.tool(annotations={"readOnlyHint": True})
            >>> async def get_data() -> dict:
            ...     '''Retrieve data.'''
            ...     return {"data": "value"}
            >>>
            >>> tool_list = tools.list_tools()
            >>> print(tool_list[0]["annotations"])
            {'readOnlyHint': True}
        """
        return [self.shape_tool(tool, protocol_version) for tool in self._tools.values()]

    def shape_tool(
        self,
        tool: ToolDefinition,
        protocol_version: str | None = None,
        tasks_enabled: bool = False,
    ) -> dict[str, object]:
        """Format a single tool definition for the MCP wire protocol.

        Extracted from list_tools so callers that paginate (e.g.
        handle_tools_list in methods.py) can shape only the page of tools
        being returned instead of the entire registry.

        Args:
            tool: Raw tool definition to format.
            protocol_version: Negotiated MCP protocol version string.
                Controls whether icons are emitted, whether outputSchema is
                emitted at all (omitted before "2025-06-18"; None keeps it),
                and whether a non-object outputSchema is emitted (only from
                "2026-07-28" on).
            tasks_enabled: When True, tools whose task_support is not
                "forbidden" carry execution.taskSupport. The caller passes True
                only for stateless protocol versions with the tasks extension
                enabled; when False the output is unchanged.

        Returns:
            Tool definition dict with name, description, inputSchema, and
            optional title/annotations/outputSchema/icons fields.

        Example:
            >>> registry = MCPToolRegistry()
            >>> tool = registry.get_raw_tools()[0]  # doctest: +SKIP
            >>> registry.shape_tool(tool)["name"]  # doctest: +SKIP
            'greet'
        """
        tool_dict: dict[str, object] = {
            "name": tool.name,
            "description": tool.description,
            "inputSchema": tool.input_schema,
        }
        if tool.title is not None:
            tool_dict["title"] = tool.title
        if tool.annotations is not None:
            tool_dict["annotations"] = tool.annotations
        # A schema without a top-level "type" ($ref, allOf, oneOf) may still describe an object.
        if (
            tool.output_schema is not None
            and structured_output_supported(protocol_version)
            and (tool.output_schema.get("type", "object") == "object" or any_json_output_supported(protocol_version))
        ):
            tool_dict["outputSchema"] = tool.output_schema
        if tool.icons is not None and icons_supported(protocol_version):
            tool_dict["icons"] = tool.icons
        if tasks_enabled and tool.task_support != "forbidden":
            tool_dict["execution"] = {"taskSupport": tool.task_support}
        return tool_dict

    def get_raw_tools(self) -> list[ToolDefinition]:
        """Return raw tool definitions in registration order, unshaped.

        Enables callers to paginate the raw registry before shaping items to
        the wire format, so shaping cost is bounded by page size rather than
        registry size.

        Returns:
            List of ToolDefinition objects in registration order.

        Example:
            >>> tools = MCPToolRegistry()
            >>>
            >>> @tools.tool()
            >>> async def greet(name: str) -> str:
            ...     '''Greet a user.'''
            ...     return f"Hello, {name}"
            >>>
            >>> raw = tools.get_raw_tools()
            >>> raw[0].name
            'greet'
        """
        return list(self._tools.values())

    def get_tool(self, name: str) -> ToolDefinition | None:
        """Return the registered tool definition by name.

        Args:
            name: Tool name to look up.

        Returns:
            The stored ToolDefinition (not a copy), or None if not registered.

        Example:
            >>> tools = MCPToolRegistry()
            >>> tools.get_tool("missing") is None
            True
        """
        return self._tools.get(name)

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, object],
        request: object | None = None,
        background_tasks: object | None = None,
        stateful: bool = False,
        progress_callback: object | None = None,
        sampling_manager: object | None = None,
        tool_context: object | None = None,
    ) -> object:
        """Call registered tool with arguments and optional injection.

        Executes registered tool handler with provided arguments. Automatically
        injects FastAPI Request, BackgroundTasks, ProgressCallback, and
        SamplingManager parameters if the tool handler signature includes them.
        This enables tools to access HTTP headers, authentication context,
        request metadata, schedule background tasks, report progress to the
        client, and issue server-to-client sampling requests.

        Generator tools (is_generator=True) are iterated to collect all yielded
        dicts into a list. Non-dict yields and generator exceptions produce a
        ToolError with isError: true so the LLM can recover. When stateful=True,
        generator tools return the raw AsyncGenerator instead of collecting.

        Request Injection:
            The registry inspects the tool handler signature for parameters typed
            as fastapi.Request. If found, the request parameter is automatically
            injected from the provided request object. This allows tools to:
            - Access HTTP headers (e.g., X-API-Key for authentication)
            - Read request metadata (method, URL, client info)
            - Use FastAPI dependency injection patterns

        BackgroundTasks Injection:
            The registry also inspects for parameters typed as fastapi.BackgroundTasks.
            If found, the background_tasks parameter is automatically injected. This
            allows tools to schedule asynchronous tasks for execution after the
            response is sent.

        ProgressCallback Injection:
            The registry inspects for parameters typed as ProgressCallback. If found
            and progress_callback is provided, it is injected. If progress_callback
            is None, a no-op async callback is injected so the tool can call it
            unconditionally without guarding against None.

        SamplingManager Injection:
            The registry inspects for parameters typed as SamplingManager. If found
            and sampling_manager is provided, it is injected directly. Tools call
            await sampling_manager.create_message(...) to issue server-to-client
            sampling requests. When sampling_manager is None the parameter is
            omitted; the tool must declare it optional or the call raises MCPError.

        Error Handling:
            - Tool not found → MCPError(-32602)
            - Invalid arguments → MCPError(-32602). For generated-schema tools the
              arguments are validated against the handler signature (Pydantic lax
              mode) before injection and before generators start; unknown keys
              are rejected unless the handler declares **kwargs. Tools with a
              user-supplied input_schema are never validated.
            - Final call arguments that do not bind to the handler signature
              (missing or unexpected, checked before the handler or generator
              runs) → MCPError(-32602). A **kwargs handler accepts extra keys.
            - Execution failure → MCPError(-32603). This includes a TypeError
              raised by the tool body; its message stays server-side.
            - ToolError from tool → re-raised without wrapping (router converts to isError: true)
            - MCPError from tool → re-raised without wrapping
            - Generator non-dict yield → ToolError (isError: true)
            - Generator exception → ToolError (isError: true)

        Args:
            name: Tool name to execute
            arguments: Tool arguments dict matching input schema
            request: Optional FastAPI Request object for dependency injection.
                If tool handler has Request parameter and request is None,
                raises MCPError if parameter is required.
            background_tasks: Optional FastAPI BackgroundTasks object for async task
                scheduling. Injected into tools that have a BackgroundTasks parameter.
            stateful: When True and tool is_generator, returns the raw AsyncGenerator
                instead of collecting. Caller is responsible for iteration and error
                handling. Default False (collect into list).
            progress_callback: Optional ProgressCallback for reporting tool progress.
                Injected into tools that have a progress: ProgressCallback parameter.
                When None and tool has_progress, a no-op callback is injected.
            sampling_manager: Optional SamplingManager for server-to-client LLM
                sampling. Injected into tools that have a SamplingManager parameter.
                When None, parameter is not injected.
            tool_context: Optional ToolContext injected into tools that have a
                ToolContext parameter. When None, a detached ToolContext is injected.

        Returns:
            Tool execution result (any JSON value). When the tool has an
            output_schema, a dict with the return value unchanged under
            "structuredContent" (any JSON value, including None) and its text
            form under "content".
            Non-stateful generator tools return the collected list[dict]; with
            an output_schema they return a dict holding the list as
            "structuredContent" plus its JSON text as "content". With
            stateful=True, generator tools return the raw AsyncGenerator
            whether or not an output_schema is set, and the router collects
            it and applies the same wrapping.

        Raises:
            ToolError: If generator yields non-dict or raises an exception
            ToolError: If an output_schema tool's result is not JSON-serializable
            ToolError: If tool raises business logic error (propagated to router)
            MCPError: If tool not found, invalid arguments, or execution fails

        Example:
            >>> tools = MCPToolRegistry()
            >>>
            >>> @tools.tool()
            >>> async def add(a: int, b: int) -> int:
            ...     return a + b
            >>>
            >>> result = await tools.call_tool("add", {"a": 5, "b": 3})
            >>> print(result)
            8

        Example with Request injection:
            >>> from fastapi import Request
            >>>
            >>> @tools.tool(
            ...     input_schema={
            ...         "type": "object",
            ...         "properties": {"message": {"type": "string"}},
            ...         "required": ["message"]
            ...     }
            ... )
            >>> async def authenticated_tool(request: Request, message: str) -> dict:
            ...     api_key = request.headers.get("x-api-key")
            ...     return {"message": message, "api_key": api_key}
            >>>
            >>> # Request object is automatically injected
            >>> result = await tools.call_tool(
            ...     "authenticated_tool",
            ...     {"message": "Hello"},
            ...     request=request_object
            ... )

        Example with error handling:
            >>> try:
            ...     result = await tools.call_tool("nonexistent", {})
            ... except MCPError as e:
            ...     print(f"Error {e.code}: {e.message}")
            Error -32602: Tool not found: nonexistent

        Example with invalid arguments:
            >>> try:
            ...     result = await tools.call_tool("add", {"a": 5})  # Missing 'b'
            ... except MCPError as e:
            ...     print(f"Error {e.code}: {e.message}")
            Error -32602: Invalid arguments: ...
        """
        if name not in self._tools:
            raise _unknown_tool_error(name)

        tool = self._tools[name]

        # Execute tool handler with Request, BackgroundTasks, and Depends injection
        try:
            sig = signature(tool.handler)
            validated = self._validate_arguments(tool, sig, arguments)
            call_kwargs = await self._inject_parameters(
                name, sig, validated, request, background_tasks, progress_callback, sampling_manager, tool_context
            )

            # Bind before invoking so argument mismatches are told apart from
            # TypeErrors raised by the tool body, on every path including generators.
            try:
                sig.bind(**call_kwargs)
            except TypeError as e:
                raise _InvalidToolArguments(f"Invalid arguments: {e}") from e

            if tool.is_generator:
                if stateful:
                    return tool.handler(**call_kwargs)
                collected = await self._collect_generator(tool.handler(**call_kwargs), name)
                if tool.output_schema is not None:
                    return _structured_result(collected)
                return collected

            result = await tool.handler(**call_kwargs)

            # When output_schema is set, return structured content alongside
            # backward-compatible text content (MCP 2025-06-18 structuredContent field).
            if tool.output_schema is not None:
                return _structured_result(result)

            return result
        except ToolError:
            # Re-raise ToolError without wrapping
            # Let router handler convert to isError: true response
            raise
        except MCPError:
            # Re-raise MCPError without wrapping
            raise
        except Exception as e:
            logger.error("Tool %.80r execution failed: %s", name, type(e).__name__, exc_info=True)
            raise MCPError(code=-32603, message="Tool execution failed") from e

    def _validate_arguments(
        self,
        tool: ToolDefinition,
        sig: Signature,
        arguments: dict[str, object],
    ) -> dict[str, object]:
        """Validate raw arguments against the tool's params model.

        Returns a new dict holding validated values for the supplied fields
        only, so omitted optional parameters keep the handler's own defaults.
        The caller's dict is never mutated. Tools without an arguments model
        (user-supplied input_schema) return the arguments unchanged.

        Args:
            tool: Tool definition holding the optional arguments model.
            sig: Signature of the tool handler.
            arguments: Raw arguments dict from the MCP call.

        Returns:
            Dict of arguments ready for parameter injection.

        Raises:
            _InvalidToolArguments: If validation fails or an unknown key is
                supplied to a handler without **kwargs. The message lists at
                most 10 problems, each cut to 200 characters, then "... and N more".
        """
        model = tool.arguments_model
        if model is None:
            return arguments

        known = {key: value for key, value in arguments.items() if key in model.model_fields}
        unknown = sorted(key for key in arguments if key not in model.model_fields)
        has_var_keyword = any(p.kind is Parameter.VAR_KEYWORD for p in sig.parameters.values())

        entries: list[str] = []
        instance: BaseModel | None = None
        try:
            instance = model.model_validate(known)
        except ValidationError as e:
            for err in e.errors(include_url=False, include_context=False, include_input=False):
                loc = ".".join(str(part) for part in err["loc"])
                entries.append(f"{loc}: {err['msg']}" if loc else err["msg"])
        if not has_var_keyword:
            entries.extend(f"{key}: Extra inputs are not permitted" for key in unknown)
        if entries:
            shown = [_truncate(entry, _MAX_ERROR_ENTRY_CHARS) for entry in entries[:_MAX_ERROR_ENTRIES]]
            if len(entries) > _MAX_ERROR_ENTRIES:
                shown.append(f"... and {len(entries) - _MAX_ERROR_ENTRIES} more")
            raise _InvalidToolArguments("Invalid arguments: " + "; ".join(shown))

        validated: dict[str, object] = {}
        if instance is not None:
            validated = {key: getattr(instance, key) for key in known}
        if has_var_keyword:
            validated.update({key: arguments[key] for key in unknown})
        return validated

    async def _inject_parameters(
        self,
        name: str,
        sig: Signature,
        arguments: dict[str, object],
        request: object | None,
        background_tasks: object | None,
        progress_callback: object | None,
        sampling_manager: object | None,
        tool_context: object | None = None,
    ) -> dict[str, object]:
        """Build call_kwargs by injecting framework objects into tool parameters.

        Iterates the tool handler signature and populates call_kwargs with
        injected values for Request, BackgroundTasks, ProgressCallback,
        SamplingManager, and FastAPI Depends parameters. All other parameters
        pass through from the provided arguments dict unchanged.

        Args:
            name: Tool name, used in error messages.
            sig: Inspected signature of the tool handler (from inspect.signature).
            arguments: Raw arguments dict from the MCP call.
            request: Optional FastAPI Request to inject into Request-typed params.
            background_tasks: Optional FastAPI BackgroundTasks to inject.
            progress_callback: Optional ProgressCallback to inject; a no-op is
                injected when None so the tool can call it unconditionally.
            sampling_manager: Optional SamplingManager to inject.
            tool_context: Optional ToolContext to inject; a detached ToolContext
                is injected when None.

        Returns:
            Populated call_kwargs dict ready to unpack into the tool handler.

        Raises:
            MCPError: If a required Request parameter is present but request is None.
            MCPError: If a required SamplingManager parameter is present but
                sampling_manager is None.
        """
        call_kwargs = dict(arguments)

        for param_name, param in sig.parameters.items():
            value = _framework_value(
                name,
                param,
                request,
                background_tasks,
                progress_callback,
                sampling_manager,
                tool_context,
            )
            if value is _UNMATCHED:
                value = await _resolve_depends(param, request)
            if value is not _NOT_INJECTED:
                call_kwargs[param_name] = value

        return call_kwargs

    async def _collect_generator(
        self,
        gen: AsyncGenerator[dict],
        tool_name: str,
    ) -> list[dict]:
        """Iterate an AsyncGenerator tool, collecting yielded dicts into a list.

        Handles (non-dict yield) and (generator exception) by
        raising ToolError so the LLM can recover.

        Args:
            gen: AsyncGenerator produced by the tool handler call
            tool_name: Name of the tool, used in the failure log

        Returns:
            List of dicts yielded by the generator (empty list if no yields)

        Raises:
            ToolError: If the generator yields a non-dict value
            ToolError: If the generator raises an exception during iteration
        """
        results: list[dict] = []
        try:
            async for item in gen:
                if not isinstance(item, dict):
                    raise ToolError(
                        message=f"Generator yielded non-dict value: {type(item).__name__}",
                    )
                results.append(item)
        except ToolError:
            raise
        except Exception as e:
            logger.error("Generator tool %.80r execution failed: %s", tool_name, type(e).__name__, exc_info=True)
            raise ToolError(message="Generator raised an exception") from e
        return results
