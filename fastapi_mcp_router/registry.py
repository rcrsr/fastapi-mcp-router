"""Tool registry for MCP tool registration and management.

This module provides the core registry functionality for registering and managing
MCP tools. It includes automatic JSON schema generation from function signatures
using Pydantic TypeAdapter, supporting all Python type hints.

Classes:
    ToolDefinition: Internal storage for tool metadata
    ToolRegistry: Main registry for tool registration and execution
"""

import json
import logging
import re
import types
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, aclosing
from inspect import Parameter, Signature, isasyncgenfunction, iscoroutinefunction
from typing import Literal, cast

from fastapi import BackgroundTasks, Request
from fastapi.dependencies.models import Dependant
from pydantic import BaseModel, PydanticUserError, RootModel, TypeAdapter, ValidationError
from pydantic_core import to_jsonable_python

from fastapi_mcp_router.exceptions import INTERNAL_ERROR, INVALID_PARAMS, MCPError, ToolError, _InvalidToolArguments
from fastapi_mcp_router.injection import (
    _NOT_INJECTED,
    _UNMATCHED,
    _build_dependant,
    _depends_marker,
    _framework_value,
    _is_client_parameter,
    _is_injected_annotation,
    _is_tool_context_annotation,
    _join_capped,
    _reject_bare_decorator,
    _resolved_signature,
    _returns_tool_response,
    _solve_handler_dependencies,
)
from fastapi_mcp_router.types import (
    F,
    Icon,
    ToolAnnotations,
    ToolResponse,
    _collect_mcp_headers,
    _scope_tokens,
    any_json_output_supported,
    icons_supported,
    require_icon_models,
    structured_output_supported,
)

logger = logging.getLogger(__name__)


def _unknown_tool_error(name: str) -> MCPError:
    """Build the protocol error for an unknown or filtered-out tool.

    Args:
        name: The requested tool name.

    Returns:
        MCPError with code -32602 (Invalid params) and "Tool not found: {name}".
    """
    return MCPError(code=INVALID_PARAMS, message=f"Tool not found: {name}")


async def _generator_owning_stack(gen: AsyncGenerator[dict], stack: AsyncExitStack, name: str) -> AsyncGenerator[dict]:
    """Yield from a stateful generator tool, closing its dependency stack when it ends.

    The stack exits with the generator's own exit exception (the handler's error,
    or GeneratorExit when the consumer closes early), so a yield dependency sees it.

    Args:
        gen: The tool's generator.
        stack: The call's dependency exit stack, closed when the generator ends.
        name: The tool name, used in the failure log.

    Raises:
        MCPError: With -32603 when the generator raised and a dependency suppressed the error.
    """
    raised = False
    async with stack:
        try:
            async with aclosing(gen):
                async for item in gen:
                    yield item
        except Exception:
            raised = True
            raise
    if raised:
        logger.error("Tool %.80r execution failed: exception suppressed by a dependency", name)
        raise MCPError(code=INTERNAL_ERROR, message="Tool execution failed")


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


def _encode_result(value: object, model: type[BaseModel] | None = None) -> tuple[object, str]:
    """Convert a tool result to JSON-ready data, as FastAPI does for a route, and encode it once.

    Args:
        value: The tool's return value.
        model: When set, `value` is dumped through this model's serializer, so a
            subclass instance emits only the fields the model declares.

    Returns:
        The value converted by `pydantic_core.to_jsonable_python` (Pydantic models
        dumped by alias, dataclasses, `datetime`, `UUID`, `Enum`, sets and tuples
        made JSON-ready, at any depth), and its text: the string itself, else its
        strict JSON encoding. Converting the converted value again returns the
        same value.

    Raises:
        ToolError: If the value holds a type Pydantic cannot serialize, is
            self-referential, or holds NaN/Infinity. With `model` set, a serializer
            warning (a value that does not fit the declared field) also raises this,
            whereas `_structured_result` maps the same condition on a model instance
            to `MCPError` -32603; see docs/tools.md#output-schemas.
    """
    try:
        if model is None:
            converted = to_jsonable_python(value)
        else:
            converted = model.__pydantic_serializer__.to_python(value, mode="json", by_alias=True, warnings="error")
    except (TypeError, ValueError, RecursionError) as e:
        # Model serializer errors can quote field values, so log only the type.
        logger.error("Tool result is not JSON-serializable: %s", type(e).__name__)
        raise ToolError("Tool result is not JSON-serializable") from e
    return converted, _json_text(converted)


_OUTPUT_MISMATCH_MESSAGE = "Tool result does not match its output schema"


def _structured_result(value: object, model: type[BaseModel]) -> dict[str, object]:
    """Validate an output_schema tool result and wrap it as structuredContent plus text content.

    Args:
        value: The tool's return value (or collected generator yields).
        model: The tool's output model.

    Returns:
        Dict with the value's by-alias JSON dump through the declared
        model (never the runtime subclass) under
        "structuredContent" and one text block of that same value under
        "content" (the string itself, else its JSON encoding).

        An instance of the output model (a subclass included) is never validated
        again, because re-running its validators would transform the data twice
        (an after-validator that scales a value, a before-validator that expects
        raw input). It is only dumped, with serializer warnings as errors, so a
        value of the wrong type at any depth is caught. An instance built with
        ``model_construct`` or mutated later is therefore checked for types, not
        for constraints such as ``ge`` or ``pattern``, at any depth, and a required
        field ``model_construct`` left unset is omitted from the dump. Any other
        value goes through ``model.model_validate``.

    Raises:
        MCPError: -32603 with a fixed message when the value is a ToolResponse,
            does not validate against the model, is an instance of the model
            whose fields hold values of the wrong type, or is an instance
            Pydantic cannot serialize (unsupported type, self-reference, or
            nesting past the recursion limit). The message and the log carry no
            result values.
        ToolError: If the converted value holds NaN or infinity, or a value that
            is not an instance of the model is not JSON-serializable.
    """
    if isinstance(value, ToolResponse):
        logger.error("Tool result is a ToolResponse but the tool declares an output_schema")
        raise MCPError(code=INTERNAL_ERROR, message=_OUTPUT_MISMATCH_MESSAGE)
    if isinstance(value, model):
        try:
            converted = model.__pydantic_serializer__.to_python(value, mode="json", by_alias=True, warnings="error")
        except (TypeError, ValueError, RecursionError) as e:
            # Serializer errors can quote field values, so log only the type.
            logger.error("Tool result does not match its output schema: %s", type(e).__name__)
            raise MCPError(code=INTERNAL_ERROR, message=_OUTPUT_MISMATCH_MESSAGE) from e
        text = _json_text(converted)
    else:
        converted, text = _encode_result(_validate_output(value, model), model)
    return {"structuredContent": converted, "content": [{"type": "text", "text": text}]}


def _validate_output(value: object, model: type[BaseModel]) -> BaseModel:
    """Validate ``value`` against ``model``, hiding its content on failure.

    Raises:
        MCPError: -32603 with a fixed message when validation fails.
    """
    try:
        return model.model_validate(value)
    except ValidationError as e:
        # Validation errors quote the offending values, so log only the type.
        logger.error("Tool result does not match its output schema: %s", type(e).__name__)
        raise MCPError(code=INTERNAL_ERROR, message=_OUTPUT_MISMATCH_MESSAGE) from e


_TASK_SUPPORT_VALUES = ("forbidden", "optional", "required")


_TOOL_NAME = re.compile(r"[A-Za-z0-9_.-]{1,128}", re.ASCII)


def _effective_tool_name(name: object, func: Callable) -> str:
    """Return the validated tool name: explicit ``name``, else the function's own name.

    Raises:
        ValueError: If the name is not 1-128 ASCII characters from ``[A-Za-z0-9_.-]``.
    """
    from_function = name is None
    candidate = getattr(func, "__name__", "") if from_function else name
    if isinstance(candidate, str) and _TOOL_NAME.fullmatch(candidate):
        return candidate
    hint = " Name came from the function; pass name= to set a valid tool name." if from_function else ""
    raise ValueError(f"Invalid tool name {candidate!r}: must be 1-128 ASCII characters from [A-Za-z0-9_.-].{hint}")


def _accepts_unknown_arguments(sig: Signature, model: type[BaseModel]) -> bool:
    """Report whether unknown argument keys are accepted instead of rejected.

    Args:
        sig: Signature of the tool handler.
        model: The tool's arguments model.

    Returns:
        True when the handler takes **kwargs and the model does not set
        extra="forbid". The advertised schema and argument validation both use this.
    """
    has_var_keyword = any(p.kind is Parameter.VAR_KEYWORD for p in sig.parameters.values())
    return has_var_keyword and model.model_config.get("extra") != "forbid"


def _require_model_class(tool_name: str, input_schema: object) -> type[BaseModel]:
    """Return input_schema when it is a plain BaseModel subclass.

    Args:
        tool_name: Tool name, used in error messages.
        input_schema: Value passed as input_schema.

    Returns:
        The model class.

    Raises:
        ValueError: If the value is a dict, an instance, a RootModel subclass
            or anything but a BaseModel subclass.
    """
    where = f"Tool {tool_name!r}"
    if isinstance(input_schema, dict):
        raise ValueError(
            f"{where}: input_schema takes a Pydantic model class, not a dict. Constrain parameters with "
            "Annotated[T, Field(...)] on the handler, or build a model with pydantic.create_model(...)"
        )
    if not isinstance(input_schema, type) or not issubclass(input_schema, BaseModel):
        raise ValueError(f"{where}: input_schema must be a Pydantic model class, got {input_schema!r}")
    if issubclass(input_schema, RootModel):
        raise ValueError(f"{where}: input_schema must be a Pydantic model class with fields, not a RootModel")
    return input_schema


def _resolve_output_model(
    tool_name: str, output_schema: object, is_generator: bool, func: Callable
) -> tuple[type[BaseModel] | None, dict[str, object] | None]:
    """Return the output model and the outputSchema it advertises.

    Args:
        tool_name: Tool name, used in error messages.
        output_schema: Value passed as output_schema.
        is_generator: Whether the handler is an async generator.
        func: The handler, inspected for a ToolResponse return annotation.

    Returns:
        The model and its serialization-mode JSON schema, or (None, None) when
        output_schema is None.

    Raises:
        ValueError: If the value is a dict, an instance or anything but a
            BaseModel subclass (RootModel subclasses are accepted), the model
            declares no fields or computed fields, it cannot produce a JSON
            schema, a generator's root schema is not an array, or the handler
            returns ToolResponse.
    """
    if output_schema is None:
        return None, None
    where = f"Tool {tool_name!r}"
    if _returns_tool_response(func):
        raise ValueError(
            f"{where}: a handler returning ToolResponse cannot set output_schema; "
            "return the structured value or drop output_schema"
        )
    if isinstance(output_schema, dict):
        raise ValueError(
            f"{where}: output_schema takes a Pydantic model class, not a dict. Describe the result with a "
            "BaseModel, or a RootModel subclass for a result that is not an object"
        )
    if not isinstance(output_schema, type) or not issubclass(output_schema, BaseModel):
        raise ValueError(f"{where}: output_schema must be a Pydantic model class, got {output_schema!r}")
    if output_schema in (BaseModel, RootModel) or (
        not issubclass(output_schema, RootModel)
        and not output_schema.model_fields
        and not output_schema.model_computed_fields
    ):
        raise ValueError(f"{where}: output_schema model {output_schema.__name__!r} declares no fields to describe")
    try:
        schema = output_schema.model_json_schema(mode="serialization")
    except PydanticUserError as e:
        raise ValueError(f"{where}: output_schema model cannot produce a JSON schema: {e}") from e
    if is_generator and schema.get("type") != "array":
        raise ValueError(
            f"{where}: a generator tool's output_schema must produce a schema with type 'array', "
            "such as a RootModel[list[...]]"
        )
    return output_schema, schema


def _check_model_matches_handler(tool_name: str, func: Callable, model: type[BaseModel]) -> None:
    """Reject a model that disagrees with the handler signature.

    Args:
        tool_name: Tool name, used in error messages.
        func: Tool handler function.
        model: Model passed as input_schema.

    Raises:
        ValueError: If a field has an alias, shares a name with an injected or
            Depends parameter, or is no handler client parameter (and the
            handler has no **kwargs); or if a handler client parameter is not a
            model field, or has no default and is not a required field.
    """
    where = f"Tool {tool_name!r}"
    params = _resolved_signature(func).parameters
    client = {name for name, param in params.items() if _is_client_parameter(name, param)}
    has_var_keyword = any(param.kind is Parameter.VAR_KEYWORD for param in params.values())
    injected = {
        name
        for name, param in params.items()
        if name not in client and param.kind not in (Parameter.VAR_POSITIONAL, Parameter.VAR_KEYWORD)
    }
    for name, field in model.model_fields.items():
        if field.alias not in (None, name) or field.validation_alias not in (None, name):
            raise ValueError(f"{where}: model field {name!r} has an alias; the handler receives fields by name")
        if name in injected:
            raise ValueError(f"{where}: model field {name!r} shares its name with an injected or Depends parameter")
        if name not in client and not has_var_keyword:
            raise ValueError(f"{where}: model field {name!r} is not a handler parameter; add it or accept **kwargs")
    for name in client:
        field = model.model_fields.get(name)
        if field is None:
            raise ValueError(f"{where}: handler parameter {name!r} is not a model field; add it to the model")
        if params[name].default is Parameter.empty and not field.is_required():
            raise ValueError(f"{where}: handler parameter {name!r} has no default, so the model must require it")


class ToolDefinition:
    """Internal storage for tool metadata.

    Stores complete tool information including name, description, JSON schema,
    annotations, the async handler function, generator flag, and output schema.

    Attributes:
        name: Tool name identifier
        description: Human-readable tool description
        input_schema: JSON schema for tool parameters
        annotations: Optional ToolAnnotations model
        handler: Async function implementing tool logic
        is_generator: True when the handler is an async generator function
        output_schema: Serialization-mode JSON schema of output_model, computed
            once at registration, or None
        output_model: Pydantic model each structured result is validated against,
            or None
        title: Optional human-readable display label, distinct from name
        icons: Optional list of Icon models, validated at registration time
            in ToolRegistry.tool()
        mcp_headers: Mapping of input property name to its x-mcp-header name
        arguments_model: Pydantic model that _call_tool validates arguments
            against: the model passed as input_schema, or one built from the
            handler signature (empty for tools without parameters).
        dependant: FastAPI dependency graph of the handler's ``Depends``
            parameters, solved on every call. None when the handler has none.
    """

    name: str
    description: str
    input_schema: dict[str, object]
    annotations: ToolAnnotations | None
    handler: Callable
    is_generator: bool
    output_schema: dict[str, object] | None
    output_model: type[BaseModel] | None
    title: str | None
    icons: list[Icon] | None
    mcp_headers: dict[str, str]
    arguments_model: type[BaseModel]
    task_support: str
    dependant: Dependant | None
    scopes: tuple[str, ...]

    def __init__(
        self,
        name: str,
        description: str,
        input_schema: dict[str, object],
        handler: Callable,
        arguments_model: type[BaseModel],
        annotations: ToolAnnotations | None = None,
        is_generator: bool = False,
        output_schema: dict[str, object] | None = None,
        output_model: type[BaseModel] | None = None,
        title: str | None = None,
        icons: list[Icon] | None = None,
        mcp_headers: dict[str, str] | None = None,
        task_support: str = "forbidden",
        dependant: Dependant | None = None,
        scopes: tuple[str, ...] = (),
    ) -> None:
        """Initialize tool definition.

        Args:
            name: Tool name identifier
            description: Human-readable tool description
            input_schema: JSON schema for tool parameters
            handler: Async function implementing tool logic
            arguments_model: Params model used to validate call arguments
            annotations: Optional ToolAnnotations model
            is_generator: True when the handler is an async generator function
            output_schema: Serialization-mode JSON schema of output_model, or None
            output_model: Pydantic model structured results are validated against, or None
            title: Optional human-readable display label, distinct from name
            icons: Optional list of Icon models
            mcp_headers: Mapping of input property name to x-mcp-header name
            task_support: Task augmentation support: "forbidden", "optional" or "required"
            dependant: FastAPI dependency graph of the handler's Depends parameters
            scopes: Scope tokens a caller needs; () means the tool needs none
        """
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.annotations = annotations
        self.handler = handler
        self.is_generator = is_generator
        self.output_schema = output_schema
        self.output_model = output_model
        self.title = title
        self.icons = icons
        self.mcp_headers = mcp_headers or {}
        self.arguments_model = arguments_model
        self.task_support = task_support
        self.dependant = dependant
        self.scopes = scopes


def _reject_duplicate_tool(tools: Mapping[str, ToolDefinition], tool_name: str) -> None:
    """Raise ValueError when ``tool_name`` is already registered, naming the existing handler."""
    existing = tools.get(tool_name)
    if existing is not None:
        holder = getattr(existing.handler, "__name__", existing.handler)
        raise ValueError(f"Tool {tool_name!r} is already registered by handler {holder!r}; choose a different name=")


class ToolRegistry:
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

    Example:
        >>> tools = ToolRegistry()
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

    Example with FastAPI dependencies (filtered from the schema):
        >>> from fastapi import Depends
        >>>
        >>> def get_user() -> str:
        ...     return "authenticated_user"
        >>>
        >>> @tools.tool()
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
        *,
        description: str | None = None,
        input_schema: type[BaseModel] | None = None,
        annotations: ToolAnnotations | None = None,
        output_schema: type[BaseModel] | None = None,
        title: str | None = None,
        icons: list[Icon] | None = None,
        task_support: Literal["forbidden", "optional", "required"] = "forbidden",
        scopes: Sequence[str] | None = None,
    ) -> Callable[[F], F]:
        """Register function as MCP tool.

        Decorator for registering async functions as MCP tools. Automatically
        generates JSON schema from function signature unless a Pydantic model
        class is passed as input_schema. Validates function is async and stores
        tool metadata.

        Args:
            name: Tool name (defaults to function name)
            description: Tool description (defaults to function docstring)
            input_schema: Pydantic model class (BaseModel subclass) describing
                the client-supplied parameters; generated from the handler
                signature when not provided. The advertised inputSchema is
                model.model_json_schema() plus additionalProperties: false when
                unknown arguments are rejected, and call arguments are validated
                against the model, so Field constraints are enforced. Keys the
                model advertises through json_schema_extra alone (allOf, if/then)
                are advertised, not enforced; enforce them with a
                model_validator. The handler receives only the fields the
                client supplied (or a validator set), so its own defaults apply
                to omitted fields; a **kwargs handler gets them absent. Unknown
                keys are rejected unless the handler takes **kwargs and the
                model does not set extra="forbid".
            annotations: MCP annotations as a ToolAnnotations model (e.g.,
                ToolAnnotations(readOnlyHint=True)). A dict raises ValueError at
                registration; ToolAnnotations rejects an unknown key at
                construction.
            output_schema: Pydantic model class (BaseModel or RootModel subclass)
                describing structured tool output; never inferred from the return
                annotation. The advertised outputSchema is
                model.model_json_schema(mode="serialization"), computed once at
                registration, and is included in tools/list (protocol versions
                2025-06-18 and later). Each result is validated against the model:
                structuredContent is the by-alias JSON dump of the validated value
                and the text content holds the JSON of that same value. A RootModel
                describes a result that is not an object. A result that fails
                validation raises MCPError -32603 and nothing is sent. A generator
                tool needs a model whose root schema type is "array". A handler annotated
                to return ToolResponse cannot set output_schema. A dict, an
                instance or any non-model value raises ValueError at registration.
            title: Human-readable display label for the tool. Distinct from name;
                never defaults to it. Omitted from tools/list when not provided.
            icons: Optional list of Icon models. A dict entry raises ValueError
                at registration. Only emitted in tools/list for clients negotiating a
                protocol version that supports icons.
            task_support: Whether the tool may run as a task: "forbidden" (default),
                "optional" or "required". Anything other than "forbidden" needs a
                ToolContext parameter, since the handler becomes a task by calling
                ToolContext.start_task(). Emitted as execution.taskSupport in
                tools/list only when the router was built with ``tasks=``.
                "required" is enforced only by the client-declaration check
                (-32021 when the client has not declared the tasks extension) on
                a stateless request when the router was built with ``tasks=``. It does not force
                the handler to call start_task(): a handler that never does
                returns a plain result, and on a legacy protocol version the tool
                runs synchronously. MCPRouter.tool raises ValueError when the
                tasks extension is not enabled.
            scopes: Scope tokens a caller must hold to call the tool. Duplicates
                are removed, keeping first-seen order. Only a router built with
                auth=AuthConfig(validator=..., granted_scopes=...) enforces scopes. They are not advertised in
                tools/list. None means the tool needs no scope.

        Returns:
            Decorator function that returns original function unchanged

        Raises:
            TypeError: If decorated function is not async, or if the decorator
                is used without parentheses (name is callable)
            ValueError: If the tool name is not 1-128 ASCII characters from
                [A-Za-z0-9_.-] or is already registered; if task_support is
                not a known value, or is not
                "forbidden" and the function has no ToolContext parameter; if
                scopes is a bare str or bytes, is empty, or holds a non-str item
                or an invalid RFC 6749 scope token; if
                input_schema is a dict, an instance, a RootModel subclass or
                not a model class, or its root schema is not an object; or if
                the model and handler disagree: a model field that is no
                handler client parameter (without **kwargs), shares a name with
                an injected or Depends parameter, or has an alias; or a handler
                client parameter without default that is not a required field
            ValueError: If output_schema is a dict, an instance or not a model
                class, cannot produce a JSON schema, or is given for an async
                generator handler whose model root schema type is not array,
                or the handler's return annotation is ToolResponse (or a
                subclass or union containing it)
            ValueError: If icons holds a non-Icon entry, or annotations is
                not a ToolAnnotations instance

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
            >>> @tools.tool(annotations=ToolAnnotations(readOnlyHint=True))
            >>> async def get_data() -> dict:
            ...     '''Retrieve data without side effects.'''
            ...     return {"data": "value"}

        Example with an explicit model (FastAPI dependencies are filtered anyway):
            >>> class CountArgs(BaseModel):
            ...     count: int = Field(ge=1)
            >>>
            >>> @tools.tool(input_schema=CountArgs)
            >>> async def count_items(
            ...     count: int,
            ...     db: Database = Depends(get_db)
            ... ) -> dict:
            ...     return {"total": count}

        Example with output schema (MCP 2025-06-18 structured content):
            >>> class Score(BaseModel):
            ...     score: float
            >>>
            >>> @tools.tool(
            ...     output_schema=Score
            ... )
            >>> async def analyze(text: str) -> dict:
            ...     '''Analyze text and return a score.'''
            ...     return {"score": 0.95}
        """
        _reject_bare_decorator(name, "@tool()")

        def decorator(func: F) -> F:
            # Validate function is async (coroutine or async generator)
            if not iscoroutinefunction(func) and not isasyncgenfunction(func):
                raise TypeError(f"Tool function {func.__name__} must be async. Add 'async def' to function definition.")

            if task_support not in _TASK_SUPPORT_VALUES:
                raise ValueError(
                    f"Tool {func.__name__}: task_support must be one of {_TASK_SUPPORT_VALUES}, got {task_support!r}"
                )
            if task_support != "forbidden" and not any(
                _is_tool_context_annotation(param.annotation) for param in _resolved_signature(func).parameters.values()
            ):
                raise ValueError(
                    f"Tool {func.__name__}: task_support={task_support!r} requires a ToolContext parameter"
                )

            tool_name = _effective_tool_name(name, func)
            _reject_duplicate_tool(self._tools, tool_name)

            tool_scopes = () if scopes is None else _scope_tokens(scopes, what=f"Tool {func.__name__}: scopes")

            dependant = _build_dependant(func.__name__, func)

            tool_description = description or (func.__doc__ or "").strip()

            arguments_model, schema = self._resolve_input_model(func, tool_name, input_schema)
            mcp_headers = _collect_mcp_headers(tool_name, schema)

            is_gen = isasyncgenfunction(func)
            output_model, advertised_output_schema = _resolve_output_model(tool_name, output_schema, is_gen, func)

            tool_icons = require_icon_models(f"Tool {tool_name!r}", icons) if icons is not None else None
            if annotations is not None and not isinstance(annotations, ToolAnnotations):
                raise ValueError(
                    f"Tool {tool_name!r}: annotations must be a ToolAnnotations model, "
                    f"not {type(annotations).__name__}. Use ToolAnnotations(readOnlyHint=True, ...)"
                )

            # Store tool definition
            self._tools[tool_name] = ToolDefinition(
                name=tool_name,
                description=tool_description,
                input_schema=schema,
                handler=func,
                arguments_model=arguments_model,
                annotations=annotations,
                is_generator=is_gen,
                output_schema=advertised_output_schema,
                output_model=output_model,
                title=title,
                icons=tool_icons,
                mcp_headers=mcp_headers,
                task_support=task_support,
                dependant=dependant,
                scopes=tool_scopes,
            )

            return func

        return decorator

    def _resolve_input_model(
        self,
        func: types.FunctionType,
        tool_name: str,
        input_schema: object,
    ) -> tuple[type[BaseModel], dict[str, object]]:
        """Pick the arguments model of a tool and the schema it advertises.

        Args:
            func: Tool handler function.
            tool_name: Tool name, used in error messages.
            input_schema: The model class passed to tool(), or None to build
                the model from the handler signature.

        Returns:
            The arguments model and the inputSchema it produces.

        Raises:
            ValueError: If input_schema is not a plain BaseModel subclass, it
                cannot produce a JSON schema, its root schema is not an object,
                it disagrees with the handler, or the handler's parameter types
                cannot produce a JSON schema.
        """
        if input_schema is None:
            try:
                model = self._build_arguments_model(func)
                schema = self._schema_from_model(model, _accepts_unknown_arguments(_resolved_signature(func), model))
            except PydanticUserError as e:
                raise ValueError(f"Tool {tool_name!r}: parameter types cannot produce a JSON schema: {e}") from e
            return model, schema
        model = _require_model_class(tool_name, input_schema)
        _check_model_matches_handler(tool_name, func, model)
        try:
            schema = model.model_json_schema()
        except PydanticUserError as e:
            raise ValueError(f"Tool {tool_name!r}: input_schema model cannot produce a JSON schema: {e}") from e
        if schema.get("type") != "object":
            raise ValueError(f"Tool {tool_name!r}: input_schema model must produce a schema with type 'object'")
        if not _accepts_unknown_arguments(_resolved_signature(func), model):
            schema["additionalProperties"] = False
        return model, schema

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
            JSON schema dict with the root keys type, properties, and
            required, plus "$defs" (copied unchanged from Pydantic) only when
            Pydantic emits a non-empty "$defs", plus additionalProperties:
            false when the handler has no **kwargs (unknown arguments are
            rejected). Refs in properties use "#/$defs/..." and resolve
            against it; there is no root title or "$schema", and refs are
            never inlined.

        Example:
            >>> async def simple(name: str, count: int = 1) -> dict:
            ...     return {"name": name, "count": count}
            >>>
            >>> schema = registry._generate_schema(simple)
            >>> print(schema["required"])
            ['name']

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
        model = self._build_arguments_model(func)
        return self._schema_from_model(model, _accepts_unknown_arguments(_resolved_signature(func), model))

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
        sig = _resolved_signature(func)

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

    def _schema_from_model(self, model: type[BaseModel], accepts_unknown: bool) -> dict[str, object]:
        """Convert a params model into the MCP input schema shape.

        Args:
            model: Model returned by _build_arguments_model.
            accepts_unknown: Whether unknown argument keys are accepted; when
                False the schema carries additionalProperties: false.

        Returns:
            JSON schema dict with type, properties, required, optional $defs
            and optional additionalProperties.
        """
        # No parameters case
        if not model.model_fields:
            empty: dict[str, object] = {"type": "object", "properties": {}, "required": []}
            if not accepts_unknown:
                empty["additionalProperties"] = False
            return empty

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
        if not accepts_unknown:
            result["additionalProperties"] = False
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
            >>> tools = ToolRegistry()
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
                        "required": ["name"],
                        "additionalProperties": False
                    }
                }
            ]

        Example with annotations:
            >>> @tools.tool(annotations=ToolAnnotations(readOnlyHint=True))
            >>> async def get_data() -> dict:
            ...     '''Retrieve data.'''
            ...     return {"data": "value"}
            >>>
            >>> tool_list = tools.list_tools()
            >>> print(tool_list[0]["annotations"])
            {'readOnlyHint': True}
        """
        return [self._shape_tool(tool, protocol_version) for tool in self._tools.values()]

    def _shape_tool(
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
                only for stateless protocol versions with a router built
                with ``tasks=``; when False the output is unchanged.

        Returns:
            Tool definition dict with name, description, inputSchema, and
            optional title/annotations/outputSchema/icons fields.

        Example:
            >>> registry = ToolRegistry()
            >>> tool = registry._get_raw_tools()[0]  # doctest: +SKIP
            >>> registry._shape_tool(tool)["name"]  # doctest: +SKIP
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
            tool_dict["annotations"] = tool.annotations.model_dump(mode="json", by_alias=True, exclude_none=True)
        # A schema without a top-level "type" ($ref, allOf, oneOf) may still describe an object.
        if (
            tool.output_schema is not None
            and structured_output_supported(protocol_version)
            and (tool.output_schema.get("type", "object") == "object" or any_json_output_supported(protocol_version))
        ):
            tool_dict["outputSchema"] = tool.output_schema
        if tool.icons is not None and icons_supported(protocol_version):
            tool_dict["icons"] = [icon.model_dump(mode="json", by_alias=True, exclude_none=True) for icon in tool.icons]
        if tasks_enabled and tool.task_support != "forbidden":
            tool_dict["execution"] = {"taskSupport": tool.task_support}
        return tool_dict

    def _get_raw_tools(self) -> list[ToolDefinition]:
        """Return raw tool definitions in registration order, unshaped.

        Enables callers to paginate the raw registry before shaping items to
        the wire format, so shaping cost is bounded by page size rather than
        registry size.

        Returns:
            List of ToolDefinition objects in registration order.

        Example:
            >>> tools = ToolRegistry()
            >>>
            >>> @tools.tool()
            >>> async def greet(name: str) -> str:
            ...     '''Greet a user.'''
            ...     return f"Hello, {name}"
            >>>
            >>> raw = tools._get_raw_tools()
            >>> raw[0].name
            'greet'
        """
        return list(self._tools.values())

    def _get_tool(self, name: str) -> ToolDefinition | None:
        """Return the registered tool definition by name.

        Args:
            name: Tool name to look up.

        Returns:
            The stored ToolDefinition (not a copy), or None if not registered.

        Example:
            >>> tools = ToolRegistry()
            >>> tools._get_tool("missing") is None
            True
        """
        return self._tools.get(name)

    async def _call_tool(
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
            - Invalid arguments → MCPError(-32602). Every tool's arguments are
              validated against its arguments model (the input_schema model or
              one built from the handler signature; Pydantic lax mode) before
              injection and before generators start; unknown keys are rejected
              unless the handler declares **kwargs and the model does not set
              extra="forbid".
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
            output_schema, a dict with the validated return value's by-alias JSON
            dump under "structuredContent" (any JSON value, including None) and
            its text form under "content".
            Non-stateful generator tools return the collected list[dict]; with
            an output_schema they return a dict holding the list as
            "structuredContent" plus its JSON text as "content". With
            stateful=True, generator tools return the raw AsyncGenerator
            whether or not an output_schema is set, and the router collects
            it and applies the same wrapping.

        Raises:
            ToolError: If generator yields non-dict or raises an exception
            ToolError: If an output_schema tool's result is not JSON-serializable
            MCPError: -32603 if an output_schema tool's result does not validate
                against its output model
            ToolError: If tool raises business logic error (propagated to router)
            ToolError: Passed through from a dependency, while solving or on teardown
            MCPError: If tool not found, invalid arguments, or execution fails
            MCPError: -32602 for a dependency validation error or an HTTPException
                below 500 raised by a dependency
            MCPError: -32603 "Dependency failed" for any other dependency failure
            MCPError: -32603 "Tool execution failed" when a yield dependency
                suppresses the handler's exception
        """
        if name not in self._tools:
            raise _unknown_tool_error(name)

        tool = self._tools[name]

        # Execute tool handler with Request, BackgroundTasks, and Depends injection
        try:
            sig = _resolved_signature(tool.handler)
            validated = self._validate_arguments(tool, sig, arguments)
            inject = (request, background_tasks, progress_callback, sampling_manager, tool_context)
            if tool.dependant is None:
                return await self._run_tool(tool, sig, validated, {}, stateful, inject)

            # One exit stack per call owns generator dependencies: it closes when the
            # handler ends, or, for a stateful generator, when that generator ends.
            async with AsyncExitStack() as stack:
                solved = await _solve_handler_dependencies(
                    tool.dependant, cast(Request | None, request), cast(BackgroundTasks | None, background_tasks), stack
                )
                result = await self._run_tool(tool, sig, validated, solved, stateful, inject)
                if stateful and tool.is_generator:
                    return _generator_owning_stack(cast(AsyncGenerator[dict], result), stack.pop_all(), name)
                return result
            # Reached only when a yield dependency suppressed the handler's exception.
            logger.error("Tool %.80r execution failed: exception suppressed by a dependency", name)
            raise MCPError(code=INTERNAL_ERROR, message="Tool execution failed")
        except ToolError:
            # Re-raise ToolError without wrapping
            # Let router handler convert to isError: true response
            raise
        except MCPError:
            # Re-raise MCPError without wrapping
            raise
        except Exception as e:
            logger.error("Tool %.80r execution failed: %s", name, type(e).__name__, exc_info=True)
            raise MCPError(code=INTERNAL_ERROR, message="Tool execution failed") from e

    async def _run_tool(
        self,
        tool: ToolDefinition,
        sig: Signature,
        validated: dict[str, object],
        solved: dict[str, object],
        stateful: bool,
        inject: tuple[object | None, object | None, object | None, object | None, object | None],
    ) -> object:
        """Inject parameters, bind them and run the handler.

        Args:
            tool: Tool to run.
            sig: Signature of the tool handler.
            validated: Validated client arguments.
            solved: Solved dependency values keyed by parameter name.
            stateful: Return a generator handler's raw generator instead of collecting it.
            inject: Request, background tasks, progress callback, sampling manager
                and tool context, in that order.

        Returns:
            The tool result, structured when the tool has an output_schema; the
            raw generator for a stateful generator tool.

        Raises:
            _InvalidToolArguments: If the final arguments do not bind to the signature.
        """
        request, background_tasks, progress_callback, sampling_manager, tool_context = inject
        call_kwargs = self._inject_parameters(
            tool.name,
            sig,
            validated,
            solved,
            request,
            background_tasks,
            progress_callback,
            sampling_manager,
            tool_context,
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
            collected = await self._collect_generator(tool.handler(**call_kwargs), tool.name)
            if tool.output_model is not None:
                return _structured_result(collected, tool.output_model)
            return collected

        result = await tool.handler(**call_kwargs)

        # When output_schema is set, return structured content alongside
        # backward-compatible text content (MCP 2025-06-18 structuredContent field).
        if tool.output_model is not None:
            return _structured_result(result, tool.output_model)

        return result

    def _validate_arguments(
        self,
        tool: ToolDefinition,
        sig: Signature,
        arguments: dict[str, object],
    ) -> dict[str, object]:
        """Validate raw arguments against the tool's params model.

        Returns a new dict holding validated values for the supplied fields
        only, so omitted optional parameters keep the handler's own defaults.
        The caller's dict is never mutated. Fields a model validator set count
        as supplied. Unknown keys are rejected unless the handler takes
        **kwargs and the model does not set extra="forbid"; then they reach
        **kwargs raw.

        Args:
            tool: Tool definition holding the arguments model.
            sig: Signature of the tool handler.
            arguments: Raw arguments dict from the MCP call.

        Returns:
            Dict of arguments ready for parameter injection.

        Raises:
            _InvalidToolArguments: If validation fails or an unknown key is
                not accepted. The message lists at
                most 10 problems, each cut to 200 characters, then "... and N more".
        """
        model = tool.arguments_model
        known = {key: value for key, value in arguments.items() if key in model.model_fields}
        unknown = sorted(key for key in arguments if key not in model.model_fields)
        accepts_unknown = _accepts_unknown_arguments(sig, model)

        entries: list[str] = []
        instance: BaseModel | None = None
        try:
            instance = model.model_validate(known)
        except ValidationError as e:
            for err in e.errors(include_url=False, include_context=False, include_input=False):
                loc = ".".join(str(part) for part in err["loc"])
                entries.append(f"{loc}: {err['msg']}" if loc else err["msg"])
        if not accepts_unknown:
            entries.extend(f"{key}: Extra inputs are not permitted" for key in unknown)
        if entries:
            raise _InvalidToolArguments("Invalid arguments: " + _join_capped(entries))

        validated: dict[str, object] = {}
        if instance is not None:
            validated = {key: getattr(instance, key) for key in model.model_fields if key in instance.model_fields_set}
        if accepts_unknown:
            validated.update({key: arguments[key] for key in unknown})
        return validated

    def _inject_parameters(
        self,
        name: str,
        sig: Signature,
        arguments: dict[str, object],
        solved: dict[str, object],
        request: object | None,
        background_tasks: object | None,
        progress_callback: object | None,
        sampling_manager: object | None,
        tool_context: object | None = None,
    ) -> dict[str, object]:
        """Build call_kwargs by injecting framework objects into tool parameters.

        Iterates the tool handler signature and populates call_kwargs with
        injected values for Request, BackgroundTasks, ProgressCallback,
        SamplingManager, and FastAPI Depends parameters. A solved Depends value
        wins over a framework annotation on the same parameter, as in FastAPI.
        All other parameters pass through from the provided arguments dict unchanged.

        Args:
            name: Tool name, used in error messages.
            sig: Inspected signature of the tool handler (from inspect.signature).
            arguments: Raw arguments dict from the MCP call.
            solved: Solved dependency values keyed by parameter name.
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
            # A Depends marker wins over a framework annotation, as in a FastAPI route.
            if param_name in solved:
                call_kwargs[param_name] = solved[param_name]
                continue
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
                value = _NOT_INJECTED
            if value is not _NOT_INJECTED:
                call_kwargs[param_name] = value
            elif _depends_marker(param) is not None or _is_injected_annotation(param.annotation):
                # Router-owned parameter left to its default: drop any client-supplied value.
                call_kwargs.pop(param_name, None)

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
            MCPError: If the generator raises MCPError, re-raised unchanged
            ToolError: If the generator raises any other exception during iteration
        """
        results: list[dict] = []
        try:
            async with aclosing(gen):
                async for item in gen:
                    if not isinstance(item, dict):
                        raise ToolError(
                            message=f"Generator yielded non-dict value: {type(item).__name__}",
                        )
                    results.append(item)
        except ToolError:
            raise
        except MCPError:
            raise
        except Exception as e:
            logger.error("Generator tool %.80r execution failed: %s", tool_name, type(e).__name__, exc_info=True)
            raise ToolError(message="Generator raised an exception") from e
        return results
