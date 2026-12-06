"""Injection of framework values and ``Depends`` results into tool and resource handlers.

Decides which handler parameters the router owns (Request, BackgroundTasks,
ProgressCallback, SamplingManager, ToolContext, ``Depends`` markers), keeps them
out of generated schemas, and produces the values injected at call time.
"""

import types
from collections.abc import Callable
from inspect import Parameter, Signature, iscoroutinefunction, isroutine, signature
from typing import Annotated, Union, get_args, get_origin, get_type_hints

from fastapi_mcp_router.exceptions import MCPError
from fastapi_mcp_router.session import SamplingManager, ToolContext
from fastapi_mcp_router.types import ProgressCallback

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


def _check_dependencies(func_name: str, func: Callable) -> None:
    """Fail at decoration time when a ``Depends()`` parameter has no usable dependency.

    Args:
        func_name: Handler name, used in the error message.
        func: Handler to inspect.

    Raises:
        ValueError: If a ``Depends()`` marker has no function and no callable annotation.
    """
    for param in _resolved_signature(func).parameters.values():
        try:
            _dependency_for(param)
        except ValueError as e:
            raise ValueError(f"{func_name}: {e}") from e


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
        has no marker.

    Raises:
        ValueError: If ``Depends()`` has no function and no callable annotation.
    """
    from fastapi import Request

    dependency_fn = _dependency_for(param)
    if dependency_fn is None:
        return _NOT_INJECTED

    dep_kwargs: dict[str, object] = {}
    for dep_param_name, dep_param in _resolved_signature(dependency_fn).parameters.items():
        if request is not None and _is_type_or_contains_type(dep_param.annotation, Request, "Request"):
            dep_kwargs[dep_param_name] = request

    if iscoroutinefunction(dependency_fn):
        return await dependency_fn(**dep_kwargs)
    return dependency_fn(**dep_kwargs)
