"""Handlers defined under postponed annotation evaluation, for registry tests."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from fastapi import BackgroundTasks, Depends, Request


def current_user() -> str:
    """Return a fixed user."""
    return "dep-user"


async def postponed_handler(
    query: str,
    req: Request,
    tasks: BackgroundTasks,
    user: Annotated[str, Depends(current_user)],
) -> str:
    """Echo the query with the injected user."""
    return f"{query}:{user}"


if TYPE_CHECKING:
    from collections.abc import Sequence

    from fastapi_mcp_router import ToolResponse


def attacker_free_user() -> str:
    """Return the dependency-provided user."""
    return "dep-user"


async def handler_with_unresolvable_return(
    message: str, user: Annotated[str, Depends(attacker_free_user)]
) -> Sequence[str]:
    """Return a string although the return annotation cannot be resolved at runtime."""
    return f"{message}:{user}"


async def handler_with_unresolvable_parameter(message: Sequence[str]) -> str:
    """Take a parameter whose annotation names nothing importable."""
    return "".join(message)


async def handler_with_type_checking_tool_response() -> ToolResponse:
    """Return nothing; ToolResponse is imported only for type checkers."""
    raise NotImplementedError
