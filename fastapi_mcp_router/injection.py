"""Handler injection of framework values and ``Depends`` results, plus registration-time checks shared by registries.

Decides which handler parameters the router owns (Request, BackgroundTasks,
ProgressCallback, SamplingManager, ToolContext, ``Depends`` markers), keeps them
out of generated schemas, and produces the values injected at call time.
"""

import ast
import logging
import types
from collections.abc import Callable, Generator, MutableMapping
from contextlib import AsyncExitStack, contextmanager
from dataclasses import replace
from inspect import Parameter, Signature, isroutine, signature
from typing import Annotated, Union, get_args, get_origin, get_type_hints

from fastapi import BackgroundTasks, Request
from fastapi.dependencies.models import Dependant
from fastapi.dependencies.utils import get_dependant, solve_dependencies
from fastapi.params import Depends, File, Form
from starlette.exceptions import HTTPException

from fastapi_mcp_router.exceptions import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    MCPError,
    ToolError,
    _jsonable_details,
)
from fastapi_mcp_router.session import SamplingManager, ToolContext
from fastapi_mcp_router.types import ProgressCallback, ToolResponse

logger = logging.getLogger(__name__)

_MAX_ERROR_ENTRIES = 10
_MAX_ERROR_ENTRY_CHARS = 200
_STACK_SCOPE_KEYS = ("fastapi_inner_astack", "fastapi_function_astack")
_UNION_ORIGINS = (Union, types.UnionType)
_FRAMEWORK_MODULES = ("fastapi", "starlette", "fastapi_mcp_router")


def _is_type_or_contains_type(annotation: object, target_type: type, type_name: str) -> bool:
    """Check if annotation is target_type, a subclass of it, or a union or Annotated member of it.

    Descends into union members (``X | Y``, ``Optional[X]``) and the first
    argument of ``Annotated``; other generics such as ``list[X]`` never match.
    A class matches by identity, by subclassing ``target_type``, or by name when
    it comes from FastAPI, Starlette or this package (different import sources).

    Args:
        annotation: Type annotation to check
        target_type: Type class to search for (e.g., Request, BackgroundTasks)
        type_name: Simple type name for the name comparison (e.g., "Request")

    Returns:
        True if annotation matches target_type or contains it in a union
    """
    origin = get_origin(annotation)
    if origin is Annotated:
        return _is_type_or_contains_type(get_args(annotation)[0], target_type, type_name)
    if origin in _UNION_ORIGINS:
        return any(_is_type_or_contains_type(arg, target_type, type_name) for arg in get_args(annotation))
    if annotation is target_type:
        return True
    if origin is not None or not isinstance(annotation, type):
        return False
    if issubclass(annotation, target_type):
        return True
    module = annotation.__module__
    return annotation.__name__ == type_name and any(
        module == m or module.startswith(m + ".") for m in _FRAMEWORK_MODULES
    )


def _is_progress_callback_annotation(annotation: object) -> bool:
    """Check if an annotation is the ProgressCallback type alias.

    Performs identity comparison against the ProgressCallback type alias
    from fastapi_mcp_router.types, after unwrapping ``Annotated`` and ``| None``.

    Args:
        annotation: Type annotation to check

    Returns:
        True if annotation is ProgressCallback, ``ProgressCallback | None`` or
        ``Annotated[ProgressCallback, ...]``
    """
    return _base_type(annotation) is ProgressCallback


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
    inside a union or ``Annotated``, plus ProgressCallback by identity (also under ``| None`` or ``Annotated``). This is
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


def _base_type(annotation: object) -> object:
    """Return the type under ``Annotated`` and the first non-None union member."""
    origin = get_origin(annotation)
    if origin is Annotated:
        return _base_type(get_args(annotation)[0])
    if origin in _UNION_ORIGINS:
        for member in get_args(annotation):
            if member is not type(None):
                return _base_type(member)
    return annotation


def _depends_marker(param: Parameter) -> tuple[object, object] | None:
    """Return the FastAPI ``Depends`` marker declared on a parameter, if any.

    The default wins over ``Annotated`` metadata; among metadata items the last
    ``Depends`` wins. ``Annotated`` is found at the top level and among union
    members, so ``Annotated[T, Depends(fn)] | None`` carries a marker too.

    Args:
        param: Inspected parameter.

    Returns:
        The marker (an instance of ``fastapi.params.Depends``, so ``Security``
        counts) and the type it applies to, or None.
    """
    from fastapi.params import Depends

    if isinstance(param.default, Depends):
        return param.default, _base_type(param.annotation)
    members = get_args(param.annotation) if get_origin(param.annotation) in _UNION_ORIGINS else (param.annotation,)
    for member in members:
        if get_origin(member) is Annotated:
            base, *metadata = get_args(member)
            for item in reversed(metadata):
                if isinstance(item, Depends):
                    return item, _base_type(base)
    return None


def _dependency_for(param: Parameter) -> Callable[..., object] | None:
    """Return the callable a parameter's ``Depends`` marker resolves to.

    ``Depends(fn)`` resolves to ``fn``; ``Depends()`` resolves to the annotated
    type, as in FastAPI.

    Args:
        param: Inspected parameter.

    Returns:
        The dependency callable, or None when the parameter has no marker.

    Raises:
        ValueError: If ``Depends()`` has no function and the annotation is not a callable type.
    """
    found = _depends_marker(param)
    if found is None:
        return None
    marker, base = found
    dependency_fn = getattr(marker, "dependency", None)
    if dependency_fn is not None:
        return dependency_fn
    if base is Parameter.empty or not callable(base):
        raise ValueError(
            f"Parameter {param.name!r} uses Depends() without a function and has no callable type annotation"
        )
    return base


def _resolved_signature(func: Callable) -> Signature:
    """Return a function's signature with postponed annotations evaluated.

    Args:
        func: Handler or dependency to inspect.

    Returns:
        The signature with string annotations resolved through ``get_type_hints``
        (``Annotated`` metadata kept), each parameter independently; the return
        annotation is left as written. Non-functions (classes) keep their raw signature.

    Raises:
        ValueError: If a parameter's string annotation cannot be evaluated.
    """
    sig = signature(func)
    if not isroutine(func):
        return sig
    parameters = []
    for p in sig.parameters.values():
        if isinstance(p.annotation, str):
            shim = types.SimpleNamespace(
                __annotations__={p.name: p.annotation}, __globals__=getattr(func, "__globals__", {})
            )
            try:
                p = p.replace(annotation=get_type_hints(shim, include_extras=True)[p.name])
            except (NameError, TypeError, AttributeError, SyntaxError) as e:
                func_name = getattr(func, "__name__", repr(func))
                raise ValueError(
                    f"{func_name}: cannot resolve annotation {p.annotation!r} of parameter {p.name!r}"
                ) from e
        parameters.append(p)
    return sig.replace(parameters=parameters)


def _returns_tool_response(func: Callable) -> bool:
    """Check whether a handler's return annotation is ToolResponse or contains it.

    Matches ``ToolResponse``, a subclass, and a union or ``Annotated`` holding
    either. A string annotation is resolved against the handler's globals; one
    that cannot be resolved (e.g. ``ToolResponse`` imported only under
    ``TYPE_CHECKING``) is read syntactically and matches when ``ToolResponse``
    is the annotation itself, one side of ``|``, a member of ``Optional`` or
    ``Union``, or the first argument of ``Annotated``.

    Args:
        func: Handler to inspect.

    Returns:
        True if the return annotation is or contains ToolResponse, read from
        the resolved type or, when unresolvable, from the annotation text
    """
    annotation = getattr(func, "__annotations__", {}).get("return")
    if isinstance(annotation, str):
        shim = types.SimpleNamespace(
            __annotations__={"return": annotation}, __globals__=getattr(func, "__globals__", {})
        )
        try:
            annotation = get_type_hints(shim, include_extras=True)["return"]
        except (NameError, TypeError, AttributeError, SyntaxError):
            return _names_tool_response(annotation)
    return _is_type_or_contains_type(annotation, ToolResponse, "ToolResponse")


def _names_tool_response(annotation: str) -> bool:
    """Check whether an unresolvable annotation string names ToolResponse.

    Mirrors the resolved check: ``ToolResponse`` itself, either side of ``|``,
    a member of ``Optional``/``Union``, or the first argument of ``Annotated``.
    Other generics such as ``list[ToolResponse]`` do not match.

    Args:
        annotation: Return annotation text.

    Returns:
        True if the text names ToolResponse in one of those positions; False
        if it does not or is not valid syntax
    """
    try:
        tree = ast.parse(annotation, mode="eval").body
    except SyntaxError:
        return False
    return _node_names_tool_response(tree)


def _node_names_tool_response(node: ast.expr) -> bool:
    """Check one annotation node against the positions that count as ToolResponse."""
    if isinstance(node, ast.Name):
        return node.id == "ToolResponse"
    if isinstance(node, ast.Attribute):
        return node.attr == "ToolResponse"
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _node_names_tool_response(node.left) or _node_names_tool_response(node.right)
    if isinstance(node, ast.Subscript):
        origin = node.value.id if isinstance(node.value, ast.Name) else getattr(node.value, "attr", None)
        members = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if origin in ("Optional", "Union"):
            return any(_node_names_tool_response(m) for m in members)
        if origin == "Annotated":
            return _node_names_tool_response(members[0])
    return False


class _DependsShim:
    """Callable whose signature holds only a handler's ``Depends`` parameters.

    ``get_dependant`` reads the signature of its ``call``; this stands in for the
    handler so client-supplied parameters never become request parameters.
    """

    def __init__(self, name: str, sig: Signature) -> None:
        self.__name__ = name
        self.__signature__ = sig

    def __call__(self) -> None:
        raise NotImplementedError("the dependency shim is solved, never called")


def _depends_parameters(func_name: str, func: Callable) -> list[Parameter]:
    """Return one keyword-only parameter per ``Depends``-marked handler parameter.

    Each parameter carries its marker (default wins, then the last ``Annotated``
    marker) with a bare ``Depends()`` resolved to the annotated class.

    Raises:
        ValueError: If a ``Depends()`` marker has no function and no callable annotation.
    """
    params: list[Parameter] = []
    for param in _resolved_signature(func).parameters.values():
        try:
            dependency_fn = _dependency_for(param)
        except ValueError as e:
            raise ValueError(f"{func_name}: {e}") from e
        found = _depends_marker(param)
        if dependency_fn is None or found is None or not isinstance(found[0], Depends):
            continue
        marker = replace(found[0], dependency=dependency_fn)
        params.append(Parameter(param.name, Parameter.KEYWORD_ONLY, annotation=Annotated[object, marker]))
    return params


def _unsupported_parameter(dependant: Dependant) -> tuple[str, str] | None:
    """Return the (name, kind) of the first request-bound parameter of a dependency, if any."""
    for kind, fields in (("query", dependant.query_params), ("path", dependant.path_params)):
        if fields:
            return fields[0].name, kind
    if dependant.body_params:
        body = dependant.body_params[0]
        info = body.field_info
        kind = "file" if isinstance(info, File) else "form" if isinstance(info, Form) else "body"
        return body.name, kind
    if dependant.response_param_name:
        return dependant.response_param_name, "Response"
    if dependant.websocket_param_name:
        return dependant.websocket_param_name, "WebSocket"
    return None


def _reject_unsupported_parameters(func_name: str, dependant: Dependant) -> None:
    """Raise ValueError when any dependency in the tree reads request-bound data.

    Raises:
        ValueError: Naming the dependency, parameter and kind.
    """
    pending = list(dependant.dependencies)
    while pending:
        sub = pending.pop()
        found = _unsupported_parameter(sub)
        if found is not None:
            label = getattr(sub.call, "__name__", repr(sub.call))
            raise ValueError(
                f"{func_name}: dependency {label!r} parameter {found[0]!r} is a {found[1]} parameter; "
                "dependencies may only use Header, Cookie, Security, SecurityScopes, Request, "
                "HTTPConnection, BackgroundTasks or nested Depends"
            )
        pending.extend(sub.dependencies)


def _reject_bare_decorator(value: object, usage: str) -> None:
    """Raise TypeError when a decorator factory received a function instead of its argument.

    Raises:
        TypeError: When ``value`` is callable, naming the function and the correct ``usage``.
    """
    if callable(value):
        func_name = getattr(value, "__name__", repr(value))
        raise TypeError(f"Decorator used without parentheses: received the function {func_name!r}; write {usage}")


def _build_dependant(func_name: str, func: Callable) -> Dependant | None:
    """Build the FastAPI dependency graph for a handler's ``Depends`` parameters.

    Args:
        func_name: Handler name, used in error messages.
        func: Handler to inspect.

    Returns:
        A Dependant whose dependencies are keyed by parameter name, or None when
        the handler has no ``Depends`` or ``Security`` parameter.

    Raises:
        ValueError: If a ``Depends()`` has no usable callable, a dependency reads
            query, path, body, form, file, Response or WebSocket data, or FastAPI
            rejects the graph (for example a scope conflict).
    """
    params = _depends_parameters(func_name, func)
    if not params:
        return None
    try:
        dependant = get_dependant(path="", call=_DependsShim(func_name, Signature(params)))
    except Exception as e:
        raise ValueError(f"{func_name}: invalid dependency graph: {e}") from e
    _reject_unsupported_parameters(func_name, dependant)
    return dependant


@contextmanager
def _installed_stack(scope: MutableMapping[str, object], stack: AsyncExitStack) -> Generator[None]:
    """Install the stack under FastAPI's scope keys, restoring previous values on exit.

    Mutates the shared scope so dependencies and the handler see the same Request
    object, as in a FastAPI route. This assumes one solve per request at a time:
    each HTTP request carries one JSON-RPC message (batches are not supported),
    and task runs solve before detaching.
    """
    absent = object()
    previous = {key: scope.get(key, absent) for key in _STACK_SCOPE_KEYS}
    for key in _STACK_SCOPE_KEYS:
        scope[key] = stack
    try:
        yield
    finally:
        for key, value in previous.items():
            if value is absent:
                scope.pop(key, None)
            else:
                scope[key] = value


def _truncate(text: str, limit: int) -> str:
    """Return text cut to limit characters, ending in "..." when shortened."""
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _join_capped(entries: list[str]) -> str:
    """Join the first entries, each cut in length, with "; " and note how many were dropped."""
    shown = [_truncate(entry, _MAX_ERROR_ENTRY_CHARS) for entry in entries[:_MAX_ERROR_ENTRIES]]
    if len(entries) > _MAX_ERROR_ENTRIES:
        shown.append(f"... and {len(entries) - _MAX_ERROR_ENTRIES} more")
    return "; ".join(shown)


def _validation_error(errors: list[object]) -> MCPError:
    """Return the -32602 error for solver validation errors, capped in count and length."""
    entries: list[str] = []
    for err in errors:
        if isinstance(err, dict):
            loc = ".".join(str(part) for part in err.get("loc", ()))
            msg = str(err.get("msg", "invalid"))
            entries.append(f"{loc}: {msg}" if loc else msg)
        else:
            entries.append(str(err))
    return MCPError(code=INVALID_PARAMS, message="Dependency validation failed: " + _join_capped(entries))


def _http_exception_error(e: HTTPException) -> MCPError:
    """Return the -32602 error for an HTTPException below 500, carrying its status."""
    if isinstance(e.detail, str):
        message = _truncate(e.detail, _MAX_ERROR_ENTRY_CHARS)
    else:
        message = "Dependency validation failed: " + _truncate(str(e.detail), _MAX_ERROR_ENTRY_CHARS)
    return MCPError(code=INVALID_PARAMS, message=message, data={"status": e.status_code})


def _dependency_failure(dependant: Dependant, e: Exception) -> MCPError:
    """Log a dependency failure and return the generic -32603 error."""
    logger.error(
        "Dependency solve for %.80r failed: %s",
        getattr(dependant.call, "__name__", "dependency"),
        type(e).__name__,
        exc_info=True,
    )
    return MCPError(code=INTERNAL_ERROR, message="Dependency failed")


def _tool_error_as_mcp_error(e: ToolError) -> MCPError:
    """Return the -32603 error carrying a ToolError's message and, when set, its details.

    The details go in ``data["details"]`` converted to JSON values; an empty dict is
    still sent. Details that cannot be converted, hold NaN or infinity, or exceed the
    size cap are dropped, with one ERROR log that never includes their content. The
    transport logs the resulting MCPError like any other protocol error.

    Args:
        e: The ToolError to map.

    Returns:
        The MCPError to raise.
    """
    return MCPError(code=INTERNAL_ERROR, message=e.message, data=_jsonable_details(e))


async def _solve_handler_dependencies(
    dependant: Dependant,
    request: Request | None,
    background_tasks: BackgroundTasks | None,
    stack: AsyncExitStack,
) -> dict[str, object]:
    """Solve a handler's dependencies and return the values keyed by parameter name.

    Args:
        dependant: Graph from ``_build_dependant``.
        request: The request; None solves against an empty HTTP scope with no app.
        background_tasks: Tasks object handed to dependencies that take one.
        stack: Owns generator dependencies; the caller closes it.

    Returns:
        The solved values.

    Raises:
        MCPError: -32602 for validation errors and HTTPException below 500;
            -32603 for HTTPException from 500 and any other Exception.
        ToolError: Passed through from a dependency; the caller maps it with
            ``_tool_error_as_mcp_error``.
    """
    active = (
        request
        if request is not None
        else Request({"type": "http", "method": "GET", "path": "/", "headers": [], "query_string": b""})
    )
    try:
        app = active.scope.get("app")
        provider = app if getattr(app, "dependency_overrides", None) is not None else None
        with _installed_stack(active.scope, stack):
            solved = await solve_dependencies(
                request=active,
                dependant=dependant,
                background_tasks=background_tasks,
                dependency_overrides_provider=provider,
                dependency_cache={},
                async_exit_stack=stack,
                embed_body_fields=False,
            )
    except (ToolError, MCPError):
        raise
    except HTTPException as e:
        if e.status_code < 500:
            raise _http_exception_error(e) from e
        raise _dependency_failure(dependant, e) from e
    except Exception as e:
        raise _dependency_failure(dependant, e) from e
    if solved.errors:
        raise _validation_error(list(solved.errors))
    return solved.values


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


def _request_value(kind: str, name: str, param: Parameter, request: object | None) -> object:
    """Return the value to inject for a Request-typed parameter.

    Args:
        kind: Handler kind ("Tool" or "Prompt"), used in the error message.
        name: Handler name, used in the error message.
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
            code=INTERNAL_ERROR,
            message=f"{kind} {name} requires Request but none provided",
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
            code=METHOD_NOT_FOUND,
            message="Sampling requires stateful mode: pass sessions=SessionConfig(store=..., sampling_enabled=True)",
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
        return _request_value("Tool", name, param, request)
    if _is_type_or_contains_type(annotation, BackgroundTasks, "BackgroundTasks"):
        return background_tasks if background_tasks is not None else _NOT_INJECTED
    if _is_progress_callback_annotation(annotation):
        return progress_callback if progress_callback is not None else _noop_progress
    if _is_sampling_manager_annotation(annotation):
        return _sampling_value(param, sampling_manager)
    if _is_tool_context_annotation(annotation):
        return tool_context if tool_context is not None else ToolContext()
    return _UNMATCHED
