"""Tests for SessionCallbacks validation, callback-session DELETE, and creation rollback."""

import dataclasses
from collections.abc import Awaitable, Callable
from datetime import datetime
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import httpx2
import pytest
from fastapi import FastAPI, Request

from fastapi_mcp_router import (
    AuthConfig,
    MCPRouter,
    SessionCallbacks,
    SessionConfig,
)
from fastapi_mcp_router.types import MCPSessionData

_INIT_BODY = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {"protocolVersion": "2025-06-18", "clientInfo": {}, "capabilities": {}},
}
_LIST_BODY = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
_TOK_A = {"Authorization": "Bearer tok-a"}
_TOK_B = {"Authorization": "Bearer tok-b"}
_FAILED_CREATE_BODY = {"error": "internal_error", "error_description": "Failed to create session"}


async def _stub_getter(session_id: str) -> MCPSessionData | None:
    """Find nothing."""
    return None


async def _stub_creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
    """Create nothing."""
    return "s-1"


async def _stub_deleter(session_id: str) -> None:
    """Delete nothing."""


def _build_app(
    sessions: dict[str, MCPSessionData],
    *,
    deleter: Callable[[str], Awaitable[object]] | None = None,
    store_none_ids: bool = False,
    legacy_sse: bool = True,
) -> FastAPI:
    """Build a callback-session app whose creator stores the caller's ids, or None ids when asked."""

    async def getter(session_id: str) -> MCPSessionData | None:
        """Look up a session."""
        return sessions.get(session_id)

    async def creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
        """Create a session bound to the caller's ids, or to no ids."""
        sid = f"s-{uuid4()}"
        sessions[sid] = MCPSessionData(
            session_id=sid,
            oauth_client_id=None if store_none_ids else oauth_client_id,
            connection_id=None if store_none_ids else connection_id,
            last_event_id=0,
            created_at=datetime.now(),
        )
        return sid

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept the bearer tokens tok-a and tok-b, and the API key key-a."""
        return bearer_token in {"tok-a", "tok-b"} or api_key == "key-a"

    app = FastAPI()

    @app.middleware("http")
    async def set_client(request: Request, call_next):
        """Give each token its own OAuth client id."""
        token = request.headers.get("authorization", "")[len("Bearer ") :]
        request.state.oauth_client_id = UUID(int=1 if token == "tok-a" else 2)
        return await call_next(request)

    app.include_router(
        MCPRouter(
            auth=AuthConfig(validator=auth_validator),
            sessions=SessionConfig(callbacks=SessionCallbacks(getter, creator, deleter=deleter), legacy_sse=legacy_sse),
        ),
        prefix="/mcp",
    )
    return app


def _client(app: FastAPI, *, raise_app_exceptions: bool = True) -> httpx2.AsyncClient:
    """Build an in-process client for an ASGI app."""
    transport = httpx2.ASGITransport(app=app, raise_app_exceptions=raise_app_exceptions)
    return httpx2.AsyncClient(transport=transport, base_url="http://test")


async def _init(client: httpx2.AsyncClient) -> str:
    """Initialize a session as tok-a and return its id."""
    resp = await client.post("/mcp", json=_INIT_BODY, headers=_TOK_A)
    assert resp.status_code == 200
    return resp.headers["Mcp-Session-Id"]


async def _list(client: httpx2.AsyncClient, sid: str, headers: dict[str, str]) -> httpx2.Response:
    """POST tools/list on a session."""
    return await client.post(
        "/mcp",
        json=_LIST_BODY,
        headers={**headers, "Mcp-Session-Id": sid, "MCP-Protocol-Version": "2025-06-18"},
    )


# ---------------------------------------------------------------------------
# SessionCallbacks dataclass
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("field", ["getter", "creator", "deleter"])
def test_session_callbacks_rejects_non_callable_field(field: str) -> None:
    """A non-callable getter, creator, or deleter raises ValueError naming the field."""
    kwargs: dict[str, object] = {"getter": _stub_getter, "creator": _stub_creator, "deleter": _stub_deleter}
    kwargs[field] = "not-callable"

    with pytest.raises(ValueError, match=f"SessionCallbacks.{field} must be callable."):
        SessionCallbacks(**kwargs)


@pytest.mark.unit
def test_session_callbacks_defaults_deleter_none_and_is_frozen() -> None:
    """The deleter defaults to None and the dataclass rejects attribute assignment."""
    callbacks = SessionCallbacks(_stub_getter, _stub_creator)

    assert callbacks.deleter is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        callbacks.deleter = _stub_deleter  # ty: ignore[invalid-assignment]


# ---------------------------------------------------------------------------
# Router configuration errors
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("old_kwarg", ["session_getter", "session_creator"])
def test_mcp_router_with_removed_session_kwargs_raises_type_error(old_kwarg: str) -> None:
    """The removed session_getter and session_creator keywords raise TypeError."""
    kwargs: dict[str, object] = {old_kwarg: _stub_getter if old_kwarg == "session_getter" else _stub_creator}

    with pytest.raises(TypeError, match=old_kwarg):
        MCPRouter(**kwargs)  # ty: ignore[invalid-argument-type]


# ---------------------------------------------------------------------------
# DELETE on callback sessions
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_callback_session_without_deleter_returns_405() -> None:
    """Without a deleter, DELETE returns 405 advertising GET and POST and keeps the session."""
    sessions: dict[str, MCPSessionData] = {}
    async with _client(_build_app(sessions)) as client:
        sid = await _init(client)
        resp = await client.delete("/mcp", headers={**_TOK_A, "Mcp-Session-Id": sid})

    assert resp.status_code == 405
    assert resp.headers["Allow"] == "GET, POST"
    assert sid in sessions


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_callback_session_without_deleter_legacy_sse_off_allows_post() -> None:
    """With legacy SSE off, the 405 Allow header lists only POST."""
    sessions: dict[str, MCPSessionData] = {}
    async with _client(_build_app(sessions, legacy_sse=False)) as client:
        sid = await _init(client)
        resp = await client.delete("/mcp", headers={**_TOK_A, "Mcp-Session-Id": sid})

    assert resp.status_code == 405
    assert resp.headers["Allow"] == "POST"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_callback_session_without_deleter_api_key_caller_allows_post() -> None:
    """An API-key caller cannot open the legacy GET stream, so the 405 Allow header lists only POST."""
    sessions: dict[str, MCPSessionData] = {}
    async with _client(_build_app(sessions)) as client:
        sid = await _init(client)
        resp = await client.delete("/mcp", headers={"X-API-Key": "key-a", "Mcp-Session-Id": sid})

    assert resp.status_code == 405
    assert resp.headers["Allow"] == "POST"
    assert sid in sessions


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_callback_session_without_deleter_and_header_returns_405() -> None:
    """Without a deleter, a DELETE that sends no Mcp-Session-Id header gets 405, not 400, and never calls the getter."""
    getter = AsyncMock(return_value=None)

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept the bearer token tok-a."""
        return bearer_token == "tok-a"

    app = FastAPI()
    app.include_router(
        MCPRouter(
            auth=AuthConfig(validator=auth_validator),
            sessions=SessionConfig(callbacks=SessionCallbacks(getter, _stub_creator)),
        ),
        prefix="/mcp",
    )
    headers = dict(_TOK_A)
    assert "Mcp-Session-Id" not in headers

    async with _client(app) as client:
        resp = await client.delete("/mcp", headers=headers)

    assert resp.status_code == 405
    assert resp.headers["Allow"] == "POST"
    getter.assert_not_called()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["post", "get"])
async def test_create_callback_session_refused_calls_deleter(method: str) -> None:
    """A creator that stores no ids makes creation fail, and the created session is deleted once."""
    sessions: dict[str, MCPSessionData] = {}
    deleted: list[str] = []
    created_ids_at_delete: list[bool] = []

    async def deleter(session_id: str) -> None:
        """Record whether the id was a created session, then remove it."""
        deleted.append(session_id)
        created_ids_at_delete.append(session_id in sessions)
        sessions.pop(session_id, None)

    async with _client(_build_app(sessions, deleter=deleter, store_none_ids=True)) as client:
        if method == "post":
            resp = await client.post("/mcp", json=_INIT_BODY, headers=_TOK_A)
        else:
            resp = await client.get("/mcp", headers=_TOK_A)

    assert resp.status_code == 500
    assert resp.json() == _FAILED_CREATE_BODY
    assert len(deleted) == 1
    assert created_ids_at_delete == [True]
    assert sessions == {}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_create_callback_session_refused_swallows_deleter_error(caplog: pytest.LogCaptureFixture) -> None:
    """A failing deleter during rollback is logged and the caller still gets the 500."""
    sessions: dict[str, MCPSessionData] = {}
    deleter = AsyncMock(side_effect=RuntimeError("boom"))

    with caplog.at_level("ERROR", logger="fastapi_mcp_router.router"):
        async with _client(_build_app(sessions, deleter=deleter, store_none_ids=True)) as client:
            resp = await client.post("/mcp", json=_INIT_BODY, headers=_TOK_A)

    assert resp.status_code == 500
    assert resp.json() == _FAILED_CREATE_BODY
    (created_id,) = sessions
    deleter.assert_awaited_once_with(created_id)
    assert any(
        r.levelname == "ERROR"
        and r.name == "fastapi_mcp_router.router"
        and "Failed to roll back session" in r.getMessage()
        for r in caplog.records
    )


def _build_custom_app(
    getter: Callable[[str], Awaitable[MCPSessionData | None]],
    creator: Callable[[UUID | None, UUID | None], Awaitable[str]],
    deleter: Callable[[str], Awaitable[object]],
) -> FastAPI:
    """Build a callback-session app around caller-supplied callbacks."""

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept tok-a."""
        return bearer_token == "tok-a"

    app = FastAPI()

    @app.middleware("http")
    async def set_client(request: Request, call_next):
        """Give every request the same OAuth client id."""
        request.state.oauth_client_id = UUID(int=1)
        return await call_next(request)

    app.include_router(
        MCPRouter(
            auth=AuthConfig(validator=auth_validator),
            sessions=SessionConfig(callbacks=SessionCallbacks(getter, creator, deleter=deleter)),
        ),
        prefix="/mcp",
    )
    return app


@pytest.mark.integration
@pytest.mark.asyncio
async def test_create_callback_session_getter_error_rolls_back_created_session() -> None:
    """A getter that raises after the creator succeeded triggers the deleter, and the error propagates."""
    deleter = AsyncMock()

    async def creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
        """Create a session id."""
        return "s-new"

    async def getter(session_id: str) -> MCPSessionData | None:
        """Fail on read-back."""
        raise RuntimeError("getter down")

    app = _build_custom_app(getter, creator, deleter)
    async with _client(app, raise_app_exceptions=False) as client:
        resp = await client.post("/mcp", json=_INIT_BODY, headers=_TOK_A)

    assert resp.json()["error"]["code"] == -32603
    deleter.assert_awaited_once_with("s-new")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_create_callback_session_refused_skips_deleter_for_non_str_id() -> None:
    """A creator that returns a non-string id is refused without calling the deleter."""
    deleter = AsyncMock()

    async def creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
        """Return no id."""
        return None  # ty: ignore[invalid-explicit-return]

    async def getter(session_id: str) -> MCPSessionData | None:
        """Return a session bound to another caller."""
        return MCPSessionData(
            session_id="other",
            oauth_client_id=UUID(int=2),
            connection_id=None,
            last_event_id=0,
            created_at=datetime.now(),
        )

    app = _build_custom_app(getter, creator, deleter)
    async with _client(app) as client:
        resp = await client.post("/mcp", json=_INIT_BODY, headers=_TOK_A)

    assert resp.status_code == 500
    assert resp.json() == _FAILED_CREATE_BODY
    deleter.assert_not_awaited()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_callback_session_with_deleter_returns_204() -> None:
    """The owner's DELETE calls the deleter with the session id, returns 204, and ends the session."""
    sessions: dict[str, MCPSessionData] = {}
    deleter = AsyncMock(side_effect=lambda sid: sessions.pop(sid, None))

    async with _client(_build_app(sessions, deleter=deleter)) as client:
        sid = await _init(client)
        resp = await client.delete("/mcp", headers={**_TOK_A, "Mcp-Session-Id": sid})
        after = await _list(client, sid, _TOK_A)

    assert resp.status_code == 204
    deleter.assert_awaited_once_with(sid)
    assert after.status_code == 404


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["other_caller", "unknown_id"])
async def test_delete_callback_session_by_other_caller_returns_404(case: str) -> None:
    """DELETE by a non-owner or for an unknown id returns 404 and spares the session."""
    deleter = AsyncMock()

    async with _client(_build_app({}, deleter=deleter)) as client:
        sid = await _init(client)
        requested = sid if case == "other_caller" else "s-unknown"
        headers = {**(_TOK_B if case == "other_caller" else _TOK_A), "Mcp-Session-Id": requested}
        resp = await client.delete("/mcp", headers=headers)
        owner = await _list(client, sid, _TOK_A)

    assert resp.status_code == 404
    assert resp.json()["error"] == "session_not_found"
    deleter.assert_not_called()
    assert owner.status_code == 200


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("with_deleter", [True, False])
async def test_delete_callback_session_without_credentials_returns_401(with_deleter: bool) -> None:
    """DELETE without credentials returns 401 whether or not a deleter is configured."""
    deleter = AsyncMock() if with_deleter else None

    async with _client(_build_app({}, deleter=deleter)) as client:
        sid = await _init(client)
        resp = await client.delete("/mcp", headers={"Mcp-Session-Id": sid})

    assert resp.status_code == 401
    if deleter is not None:
        deleter.assert_not_called()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_callback_session_deleter_error_returns_500() -> None:
    """A deleter exception on DELETE propagates as a 500."""
    deleter = AsyncMock(side_effect=RuntimeError("boom"))

    async with _client(_build_app({}, deleter=deleter), raise_app_exceptions=False) as client:
        sid = await _init(client)
        resp = await client.delete("/mcp", headers={**_TOK_A, "Mcp-Session-Id": sid})

    assert resp.status_code == 500


@pytest.mark.unit
@pytest.mark.parametrize("field", ["getter", "creator", "deleter"])
def test_session_callbacks_rejects_sync_field(field: str) -> None:
    """A sync getter, creator, or deleter raises ValueError naming the field instead of failing at request time."""

    def sync_callback(*args: object) -> None:
        return None

    kwargs: dict[str, object] = {"getter": _stub_getter, "creator": _stub_creator, "deleter": _stub_deleter}
    kwargs[field] = sync_callback

    with pytest.raises(ValueError, match=f"SessionCallbacks.{field} must be an `async def` callable"):
        SessionCallbacks(**kwargs)
