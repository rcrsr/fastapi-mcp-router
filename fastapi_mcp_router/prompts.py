"""Prompt registry for MCP prompt registration and management.

This module provides the core registry functionality for registering and managing
MCP prompts. It includes automatic argument generation from function signatures
using inspect, supporting required and optional prompt arguments.

Classes:
    PromptArgument: Data model for a single prompt argument descriptor
    PromptDefinition: Internal storage for prompt metadata
    PromptRegistry: Main registry for prompt registration and execution
"""

import inspect
import logging
from collections.abc import Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass

from fastapi import BackgroundTasks, Request
from fastapi.dependencies.models import Dependant

from fastapi_mcp_router.exceptions import MCPError, ToolError
from fastapi_mcp_router.injection import (
    _NOT_INJECTED,
    _build_dependant,
    _depends_marker,
    _is_tool_context_annotation,
    _is_type_or_contains_type,
    _reject_bare_decorator,
    _request_value,
    _resolved_signature,
    _solve_handler_dependencies,
)
from fastapi_mcp_router.session import ToolContext
from fastapi_mcp_router.types import Icon, icons_supported

logger = logging.getLogger(__name__)


@dataclass
class PromptArgument:
    """Descriptor for a single prompt argument.

    Attributes:
        name: Argument name as it appears in the function signature
        description: Human-readable argument description
        required: True if the argument has no default value
    """

    name: str
    description: str
    required: bool


def _normalize_message(message: dict[str, object]) -> dict[str, object]:
    """Wrap a string ``content`` into a text content block.

    The MCP spec requires ``content`` to be a content object. Handlers may
    return a plain string for convenience; dict content is passed through so
    handlers can emit image, audio, or embedded-resource blocks directly.

    Args:
        message: Message dict with ``role`` and ``content`` keys

    Returns:
        Message dict whose ``content`` is a content-block dict
    """
    content = message.get("content")
    if isinstance(content, str):
        return {**message, "content": {"type": "text", "text": content}}
    return message


class PromptDefinition:
    """Internal storage for prompt metadata.

    Stores complete prompt information including name, description,
    auto-generated arguments list, and the handler function.

    Attributes:
        name: Prompt name identifier
        description: Human-readable prompt description
        arguments: List of PromptArgument descriptors auto-generated from signature
        handler: Sync or async function implementing prompt logic
        icons: Optional list of validated Icon descriptors. Only emitted in
            prompts/list for clients negotiating a protocol version that
            supports icons.
        dependant: FastAPI dependency graph of the handler's ``Depends``
            parameters, or None when it has none.
    """

    name: str
    description: str
    arguments: list[PromptArgument]
    handler: Callable
    icons: list[Icon] | None
    dependant: Dependant | None

    def __init__(
        self,
        name: str,
        description: str,
        arguments: list[PromptArgument],
        handler: Callable,
        icons: list[Icon] | None = None,
        dependant: Dependant | None = None,
    ) -> None:
        """Initialize prompt definition.

        Args:
            name: Prompt name identifier
            description: Human-readable prompt description
            arguments: List of PromptArgument descriptors
            handler: Sync or async function implementing prompt logic
            icons: Optional list of validated Icon descriptors
            dependant: Dependency graph from ``_build_dependant``, or None
        """
        self.name = name
        self.description = description
        self.arguments = arguments
        self.handler = handler
        self.icons = icons
        self.dependant = dependant


class PromptRegistry:
    """Registry for MCP prompt registration and management.

    Provides decorator-based prompt registration with automatic argument
    generation from function signatures using inspect. Supports required and
    optional arguments derived from parameter defaults.

    The registry handles:
    - Prompt registration via @prompts.prompt() decorator
    - Automatic argument generation from function signatures
    - Prompt discovery via list_prompts()
    - Prompt execution via get_prompt()

    Example:
        >>> prompts = PromptRegistry()
        >>>
        >>> @prompts.prompt()
        >>> async def validate_model(project_id: str) -> list[dict]:
        ...     '''Validate a project model.'''
        ...     return [{"role": "user", "content": f"Validate project {project_id}"}]
        >>>
        >>> # List registered prompts
        >>> prompt_list = prompts.list_prompts()
        >>> print(prompt_list[0]["name"])
        validate_model
        >>>
        >>> # Execute prompt
        >>> import asyncio
        >>> result = asyncio.run(prompts.get_prompt("validate_model", {"project_id": "abc"}))
        >>> print(result[0]["role"])
        user
    """

    _prompts: dict[str, PromptDefinition]

    def __init__(self) -> None:
        """Initialize empty prompt registry."""
        self._prompts = {}

    def prompt(
        self,
        name: str | None = None,
        description: str | None = None,
        icons: list[dict[str, object]] | None = None,
    ) -> Callable:
        """Register function as MCP prompt.

        Decorator for registering sync or async functions as MCP prompts.
        Automatically generates arguments from function signature. Uses the
        function name as prompt name if no name is provided, and the function
        docstring as description if no description is provided.

        Parameters without defaults become required arguments. Parameters with
        defaults become optional arguments. The `self` parameter is filtered out.

        Args:
            name: Prompt name (defaults to function name)
            description: Prompt description (defaults to function docstring)
            icons: Optional list of icon descriptor dicts. Each entry is
                validated via Icon.model_validate() at registration time.
                Only emitted in prompts/list for clients negotiating a
                protocol version that supports icons.

        Returns:
            Decorator function that returns the original function unchanged

        Raises:
            TypeError: If name is callable (the decorator was used without parentheses)
            ValueError: If a prompt with the same name is already registered
            pydantic.ValidationError: If an icon dict fails Icon validation
                (e.g. src uses a disallowed scheme)

        Example:
            >>> @prompts.prompt()
            >>> async def greet_user(username: str, lang: str = "en") -> list[dict]:
            ...     '''Greet a user in the given language.'''
            ...     return [{"role": "user", "content": f"Hello {username}"}]

        Example with custom name and description:
            >>> @prompts.prompt(
            ...     name="custom_prompt",
            ...     description="Custom description"
            ... )
            >>> async def my_prompt(topic: str) -> list[dict]:
            ...     return [{"role": "user", "content": topic}]
        """
        _reject_bare_decorator(name, "@prompt()")

        def decorator(func: Callable) -> Callable:
            prompt_name = name or getattr(func, "__name__", "")
            if prompt_name in self._prompts:
                raise ValueError(f"Prompt {prompt_name!r} is already registered. Use a different name")
            prompt_description = description or (getattr(func, "__doc__", "") or "").strip()

            arguments = _extract_arguments(func)

            validated_icons = [Icon.model_validate(icon) for icon in icons] if icons is not None else None

            self._prompts[prompt_name] = PromptDefinition(
                name=prompt_name,
                description=prompt_description,
                arguments=arguments,
                handler=func,
                icons=validated_icons,
                dependant=_build_dependant(prompt_name, func),
            )

            return func

        return decorator

    def list_prompts(self, protocol_version: str | None = None) -> list[dict[str, object]]:
        """List all registered prompts with arguments.

        Returns a list of prompt definitions in MCP format with name,
        description, and arguments fields. Used by the MCP protocol to expose
        available prompts to clients.

        Args:
            protocol_version: Negotiated MCP protocol version string (e.g.
                "2025-11-25"). Controls whether icons are emitted: icons
                require a version of "2025-11-25" or later. Defaults to None,
                which omits icons regardless of whether a prompt defines them.

        Returns:
            List of prompt definition dicts with name, description, arguments,
            and icons (if provided and protocol_version supports it)

        Example:
            >>> prompts = PromptRegistry()
            >>>
            >>> @prompts.prompt()
            >>> async def greet(username: str) -> list[dict]:
            ...     '''Greet a user.'''
            ...     return [{"role": "user", "content": f"Hello {username}"}]
            >>>
            >>> prompt_list = prompts.list_prompts()
            >>> print(prompt_list[0]["name"])
            greet
            >>> print(prompt_list[0]["arguments"][0]["name"])
            username
        """
        return [self.shape_prompt(defn, protocol_version) for defn in self._prompts.values()]

    def shape_prompt(self, defn: PromptDefinition, protocol_version: str | None = None) -> dict[str, object]:
        """Format a single prompt definition for the MCP wire protocol.

        Extracted from list_prompts so callers that paginate (e.g.
        prompts/list in runtime_methods.py) can shape only the page of prompts being
        returned instead of the entire registry.

        Args:
            defn: Raw prompt definition to format.
            protocol_version: Negotiated MCP protocol version string.
                Controls whether icons are emitted.

        Returns:
            Prompt definition dict with name, description, arguments, and
            icons (if provided and protocol_version supports it).

        Example:
            >>> prompts = PromptRegistry()
            >>>
            >>> @prompts.prompt()
            >>> async def greet(username: str) -> list[dict]:
            ...     '''Greet a user.'''
            ...     return [{"role": "user", "content": f"Hello, {username}"}]
            >>>
            >>> defn = prompts.get_raw_prompts()[0]
            >>> prompts.shape_prompt(defn)["name"]
            'greet'
        """
        prompt_dict: dict[str, object] = {
            "name": defn.name,
            "description": defn.description,
            "arguments": [
                {
                    "name": arg.name,
                    "description": arg.description,
                    "required": arg.required,
                }
                for arg in defn.arguments
            ],
        }
        if defn.icons is not None and icons_supported(protocol_version):
            prompt_dict["icons"] = [icon.model_dump(exclude_none=True) for icon in defn.icons]
        return prompt_dict

    def get_raw_prompts(self) -> list[PromptDefinition]:
        """Return raw prompt definitions in registration order, unshaped.

        Enables callers to paginate the raw registry before shaping items to
        the wire format, so shaping cost is bounded by page size rather than
        registry size.

        Returns:
            List of PromptDefinition objects in registration order.

        Example:
            >>> prompts = PromptRegistry()
            >>>
            >>> @prompts.prompt()
            >>> async def greet(username: str) -> list[dict]:
            ...     '''Greet a user.'''
            ...     return [{"role": "user", "content": f"Hello, {username}"}]
            >>>
            >>> raw = prompts.get_raw_prompts()
            >>> raw[0].name
            'greet'
        """
        return list(self._prompts.values())

    async def get_prompt(
        self,
        name: str,
        arguments: dict[str, object] | None = None,
        *,
        context: ToolContext | None = None,
        request: Request | None = None,
        background_tasks: BackgroundTasks | None = None,
    ) -> list[dict[str, object]]:
        """Call registered prompt handler with validated arguments.

        Validates that all required arguments are present, then calls the
        handler (sync or async) with the provided arguments as keyword
        arguments. Returns the list of message dicts from the handler.

        Args:
            name: Prompt name to execute
            arguments: Dict of argument values keyed by argument name
            context: Context injected into handler parameters annotated
                ``ToolContext`` or ``ToolContext | None``. A detached
                ``ToolContext()`` is injected when omitted.
            request: Request injected into ``Request``-typed parameters and
                handed to ``Depends`` dependencies. Dependencies solve against
                an empty request when omitted.
            background_tasks: Tasks object handed to ``Depends`` dependencies
                that take a ``BackgroundTasks`` parameter.

        Returns:
            List of message dicts with role and content keys. A string
            content is wrapped as ``{"type": "text", "text": ...}``; a dict
            content (text, image, audio, or embedded resource block) is
            forwarded unchanged.

        Raises:
            MCPError: code -32602 if prompt not found
            MCPError: code -32602 if a required argument is missing
            MCPError: code -32603 if handler raises an exception
            MCPError: code -32602 if a dependency fails validation or raises
                an HTTPException below 500; -32603 for any other dependency failure
            MCPError: code -32603 if a dependency's teardown fails
            ToolError: Passed through bare when a dependency raises it while
                solving; a ToolError from the handler or a teardown is -32603.

        Example:
            >>> result = await prompts.get_prompt(
            ...     "greet",
            ...     {"username": "Alice"}
            ... )
            >>> print(result[0]["role"])
            user
        """
        if name not in self._prompts:
            raise MCPError(code=-32602, message=f"Prompt not found: {name}")

        defn = self._prompts[name]
        call_args = arguments or {}

        # Validate required arguments are present
        for arg in defn.arguments:
            if arg.required and arg.name not in call_args:
                raise MCPError(
                    code=-32602,
                    message=f"Missing required argument: {arg.name}",
                )

        for param_name in _context_param_names(defn.handler):
            call_args = {**call_args, param_name: context if context is not None else ToolContext()}

        call_args = _with_request(name, defn.handler, call_args, request)

        return await _run_handler(name, defn, call_args, request, background_tasks)

    def has_prompts(self) -> bool:
        """Check if any prompts are registered.

        Returns:
            True if at least one prompt is registered, False otherwise

        Example:
            >>> prompts = PromptRegistry()
            >>> print(prompts.has_prompts())
            False
            >>> @prompts.prompt()
            >>> async def example() -> list[dict]:
            ...     return []
            >>> print(prompts.has_prompts())
            True
        """
        return len(self._prompts) > 0


async def _run_handler(
    name: str,
    defn: PromptDefinition,
    call_args: dict[str, object],
    request: Request | None,
    background_tasks: BackgroundTasks | None,
) -> list[dict[str, object]]:
    """Solve dependencies, call the handler, and tear the dependencies down.

    The handler's own exception propagates through the exit stack unchanged, so a
    yield dependency sees it, as in a FastAPI route.

    Raises:
        ToolError: Passed through bare when a dependency raises it while solving.
        MCPError: Passed through bare; -32603 "Prompt handler failed" when the
            handler or a dependency teardown raises anything else, or when a yield
            dependency suppresses the handler's exception.
    """
    phase = "solve"
    try:
        async with AsyncExitStack() as stack:
            if defn.dependant is not None:
                solved = await _solve_handler_dependencies(defn.dependant, request, background_tasks, stack)
                call_args = {**call_args, **solved}
            phase = "handler"
            if inspect.iscoroutinefunction(defn.handler):
                result = await defn.handler(**call_args)
            else:
                result = defn.handler(**call_args)
            messages = [_normalize_message(message) for message in result]
            phase = "teardown"
            return messages
    except MCPError:
        raise
    except ToolError:
        if phase == "solve":
            raise
        logger.exception("Prompt %s failed: %.80r", phase, name)
        raise MCPError(code=-32603, message="Prompt handler failed") from None
    except Exception as e:
        logger.exception("Prompt %s failed: %.80r", phase, name)
        raise MCPError(code=-32603, message="Prompt handler failed") from e
    # Reached only when a yield dependency suppressed the handler's exception.
    logger.error("Prompt handler failed: %.80r (exception suppressed by a dependency)", name)
    raise MCPError(code=-32603, message="Prompt handler failed")


def _with_request(
    name: str, func: Callable, call_args: dict[str, object], request: Request | None
) -> dict[str, object]:
    """Return call_args with the request added for each ``Request``-typed parameter.

    Raises:
        MCPError: -32603 if a required ``Request`` parameter has no request to receive.
    """
    for param_name, param in _resolved_signature(func).parameters.items():
        if not _is_type_or_contains_type(param.annotation, Request, "Request"):
            continue
        value = _request_value("Prompt", name, param, request)
        if value is _NOT_INJECTED:
            # Router-owned parameter left to its default: drop any client-supplied value.
            call_args = {k: v for k, v in call_args.items() if k != param_name}
        else:
            call_args = {**call_args, param_name: value}
    return call_args


def _context_param_names(func: Callable) -> list[str]:
    """Return names of parameters annotated ``ToolContext`` or ``ToolContext | None``.

    Args:
        func: Prompt handler to inspect

    Returns:
        Parameter names that receive the injected context
    """
    return [
        name
        for name, param in _resolved_signature(func).parameters.items()
        if _is_tool_context_annotation(param.annotation)
    ]


def _extract_arguments(func: Callable) -> list[PromptArgument]:
    """Extract prompt arguments from a function signature.

    Inspects the function signature and creates a PromptArgument descriptor
    for each parameter. Skips the `self` parameter and parameters injected by
    the framework (ToolContext, Request, ``Depends``). Parameters without
    defaults are marked as required; parameters with defaults are optional.

    Args:
        func: Function to extract arguments from

    Returns:
        List of PromptArgument descriptors ordered by signature position
    """
    sig = _resolved_signature(func)
    arguments: list[PromptArgument] = []

    for param_name, param in sig.parameters.items():
        if param_name == "self":
            continue
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if _is_tool_context_annotation(param.annotation):
            continue
        if _depends_marker(param) is not None or _is_type_or_contains_type(param.annotation, Request, "Request"):
            continue

        required = param.default is inspect.Parameter.empty
        arguments.append(
            PromptArgument(
                name=param_name,
                description=param_name,
                required=required,
            )
        )

    return arguments
