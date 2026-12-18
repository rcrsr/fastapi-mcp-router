"""Tests for InMemorySessionStore, session ownership, DELETE endpoint, and router validation."""

import asyncio
import dataclasses
import json
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import httpx2
import pytest
from fastapi import FastAPI, Request

from fastapi_mcp_router import (
    AuthConfig,
    Icon,
    InMemorySessionStore,
    MCPError,
    MCPRouter,
    SessionCallbacks,
    SessionConfig,
    SubscriptionResult,
)
from fastapi_mcp_router.session_store import (
    Session,
    SessionStore,
    _check_client_params_size,
    _session_refresh_seconds,
)
from fastapi_mcp_router.types import MCPSessionData, _format_owner
from tests.conftest import SseCapture, accept_test_key

# ---------------------------------------------------------------------------
# Negotiated protocol version persistence; DELETE on unknown sessions
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_session_stores_negotiated_not_raw_protocol_version() -> None:
    """Session creation stores the negotiated/clamped protocol version, not the raw header."""
    store = InMemorySessionStore()

    router = MCPRouter(sessions=SessionConfig(store=store))
    app = FastAPI()
    app.include_router(router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        init_resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-08-01",
                    "clientInfo": {},
                    "capabilities": {},
                },
            },
            # Raw header requests an unsupported version between two supported
            # versions; the router negotiates/clamps it down to "2025-06-18".
            headers={"MCP-Protocol-Version": "2025-08-01", "X-API-Key": "test-key"},
        )
        session_id = init_resp.headers.get("Mcp-Session-Id")
        assert session_id is not None

        session = await store.get(session_id)
        assert session is not None
        assert session.protocol_version == "2025-06-18"
        assert session.protocol_version != "2025-08-01"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateful_session_does_not_downgrade_on_missing_header() -> None:
    """A session negotiated at 2025-11-25 keeps emitting icons even when a later
    request omits the MCP-Protocol-Version header (which would otherwise default
    to 2025-03-26 and gate icons off)."""
    store = InMemorySessionStore()
    router = MCPRouter(sessions=SessionConfig(store=store))

    @router.tool(icons=[Icon(src="https://example.com/icon.png")])
    async def icon_tool() -> str:
        """Tool with icon."""
        return "ok"

    app = FastAPI()
    app.include_router(router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        init_resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-11-25", "clientInfo": {}, "capabilities": {}},
            },
            headers={"MCP-Protocol-Version": "2025-11-25", "X-API-Key": "test-key"},
        )
        session_id = init_resp.headers.get("Mcp-Session-Id")
        assert session_id is not None

        # Subsequent request omits MCP-Protocol-Version entirely.
        list_resp = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            headers={"X-API-Key": "test-key", "Mcp-Session-Id": session_id},
        )

    tools = list_resp.json()["result"]["tools"]
    assert tools[0]["icons"] == [{"src": "https://example.com/icon.png"}]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_unknown_session_returns_404() -> None:
    """DELETE /mcp with a non-existent session ID returns 404."""
    store = InMemorySessionStore()

    router = MCPRouter(sessions=SessionConfig(store=store))
    app = FastAPI()
    app.include_router(router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.delete(
            "/mcp", headers={"Mcp-Session-Id": "nonexistent-session-id", "X-API-Key": "test-key"}
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Terminated or unknown session returns 404
# ---------------------------------------------------------------------------


def _build_session_store_app(*, legacy_sse: bool = False) -> FastAPI:
    """Build an app with a SessionConfig store router and API-key auth."""

    router = MCPRouter(
        auth=AuthConfig(validator=accept_test_key),
        sessions=SessionConfig(store=InMemorySessionStore(), legacy_sse=legacy_sse),
    )

    @router.tool()
    async def dummy() -> dict:
        """Dummy tool for test setup."""
        return {}

    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    return app


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_after_delete_session_returns_404() -> None:
    """POST with a session ID terminated via DELETE returns 404."""
    app = _build_session_store_app()
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        init_resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "clientInfo": {}, "capabilities": {}},
            },
            headers={"X-API-Key": "test-key"},
        )
        session_id = init_resp.headers.get("Mcp-Session-Id")
        assert session_id is not None

        del_resp = await client.delete("/mcp", headers={"Mcp-Session-Id": session_id, "X-API-Key": "test-key"})
        assert del_resp.status_code == 204

        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            headers={
                "X-API-Key": "test-key",
                "Mcp-Session-Id": session_id,
                "MCP-Protocol-Version": "2025-06-18",
                "Accept": "application/json, text/event-stream",
            },
        )
        assert response.status_code == 404
        assert response.json()["error"] == "session_not_found"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_get_unknown_session_with_legacy_sse_returns_404() -> None:
    """GET with an unknown Mcp-Session-Id on a SessionConfig store router returns 404."""
    app = _build_session_store_app(legacy_sse=True)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/mcp",
            headers={"X-API-Key": "test-key", "Mcp-Session-Id": "unknown-session-id"},
        )
        assert response.status_code == 404
        assert response.json()["error"] == "session_not_found"


# ---------------------------------------------------------------------------
# Sessions are bound to the caller that initialized them
# ---------------------------------------------------------------------------

_INIT_BODY = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {"protocolVersion": "2025-06-18", "clientInfo": {}, "capabilities": {}},
}
_LIST_BODY = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}


def _build_owner_app(
    store: InMemorySessionStore,
    *,
    use_tenant_header: bool = False,
    allow_anonymous: bool = False,
    legacy_sse: bool = False,
    oauth_client_id: str | None = None,
) -> FastAPI:
    """Build a SessionConfig store app accepting key-a and key-b.

    Args:
        store: Session store backing the router.
        use_tenant_header: Set request.state.connection_id from X-Tenant.
        allow_anonymous: Let requests without credentials authenticate.
        legacy_sse: Register the GET endpoint.
        oauth_client_id: Also set request.state.oauth_client_id when the tenant header is used.

    Returns:
        Configured FastAPI app.
    """

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept key-a and key-b, and optionally anonymous callers."""
        if allow_anonymous and api_key is None and bearer_token is None:
            return True
        return api_key in {"key-a", "key-b"}

    router = MCPRouter(
        auth=AuthConfig(validator=auth_validator),
        sessions=SessionConfig(store=store, legacy_sse=legacy_sse),
    )
    app = FastAPI()

    if use_tenant_header:

        @app.middleware("http")
        async def set_connection_id(request: Request, call_next):
            """Set connection_id from the X-Tenant header, as a UUID."""
            tenant = request.headers.get("x-tenant")
            if tenant is not None:
                request.state.connection_id = UUID(int=int(tenant))
                if oauth_client_id is not None:
                    request.state.oauth_client_id = oauth_client_id
            return await call_next(request)

    app.include_router(router, prefix="/mcp")
    return app


def _client(app: Callable[..., Awaitable[None]]) -> httpx2.AsyncClient:
    """Build an in-process client for an ASGI app."""
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test")


async def _init(client: httpx2.AsyncClient, headers: dict[str, str]) -> str:
    """Initialize a session and return its id."""
    resp = await client.post("/mcp", json=_INIT_BODY, headers=headers)
    assert resp.status_code == 200
    return resp.headers["Mcp-Session-Id"]


async def _list(client: httpx2.AsyncClient, sid: str, headers: dict[str, str]) -> httpx2.Response:
    """POST tools/list on a session."""
    return await client.post(
        "/mcp",
        json=_LIST_BODY,
        headers={**headers, "Mcp-Session-Id": sid, "MCP-Protocol-Version": "2025-06-18"},
    )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_by_other_caller_returns_unknown_body_and_keeps_session() -> None:
    """A mismatched DELETE looks like an unknown id and does not delete."""
    async with _client(_build_owner_app(InMemorySessionStore())) as client:
        sid = await _init(client, {"X-API-Key": "key-a"})

        other = await client.delete("/mcp", headers={"X-API-Key": "key-b", "Mcp-Session-Id": sid})
        unknown = await client.delete("/mcp", headers={"X-API-Key": "key-b", "Mcp-Session-Id": "no-such-id"})
        assert other.status_code == 404
        assert other.json() == {**unknown.json(), "error_description": f"Session {sid} not found or expired"}

        still_alive = await _list(client, sid, {"X-API-Key": "key-a"})
        assert still_alive.status_code == 200


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_rejects_caller_past_per_caller_limit_while_other_caller_succeeds() -> None:
    """A caller past its limit gets -32000 without a session; another caller still initializes."""
    store = InMemorySessionStore(max_sessions=3, max_sessions_per_caller=2)
    async with _client(_build_owner_app(store)) as client:
        headers_a = {"X-API-Key": "key-a"}
        await _init(client, headers_a)
        await _init(client, headers_a)

        rejected = await client.post("/mcp", json=_INIT_BODY, headers=headers_a)

        assert rejected.status_code == 200
        assert rejected.json()["error"]["code"] == -32000
        assert "for this caller" in rejected.json()["error"]["message"]
        assert "Mcp-Session-Id" not in rejected.headers
        assert len(await store.list_sessions()) == 2

        await _init(client, {"X-API-Key": "key-b"})


@pytest.mark.integration
@pytest.mark.asyncio
async def test_sessions_of_tenants_sharing_an_oauth_client_are_isolated() -> None:
    """Two tenants behind one OAuth client and one API key cannot reach each other's session."""
    store = InMemorySessionStore()
    app = _build_owner_app(store, use_tenant_header=True, oauth_client_id="app", legacy_sse=True)
    async with _client(app) as client:
        tenant_1 = {"X-API-Key": "key-a", "X-Tenant": "1"}
        tenant_2 = {"X-API-Key": "key-a", "X-Tenant": "2"}
        sid = await _init(client, tenant_1)

        foreign_post = await _list(client, sid, tenant_2)
        # A GET that wrongly resumes the stream would never return; bound it so the test fails instead of hanging.
        foreign_get = await asyncio.wait_for(client.get("/mcp", headers={**tenant_2, "Mcp-Session-Id": sid}), timeout=5)
        foreign_delete = await client.delete("/mcp", headers={**tenant_2, "Mcp-Session-Id": sid})
        unknown_delete = await client.delete("/mcp", headers={**tenant_2, "Mcp-Session-Id": "no-such-id"})

        assert foreign_post.status_code == 404
        assert foreign_get.status_code == 404
        assert foreign_delete.status_code == 404
        assert foreign_delete.json() == {
            **unknown_delete.json(),
            "error_description": f"Session {sid} not found or expired",
        }

        assert (await _list(client, sid, tenant_1)).status_code == 200
        session = await store.peek(sid)
        assert (await client.delete("/mcp", headers={**tenant_1, "Mcp-Session-Id": sid})).status_code == 204

    assert session is not None
    assert session.owner == _format_owner("app", UUID(int=1))


@pytest.mark.unit
@pytest.mark.asyncio
async def test_deleting_one_session_frees_one_slot_of_the_per_caller_limit() -> None:
    """After a delete the caller's other sessions still count toward its limit."""
    store = InMemorySessionStore(max_sessions_per_caller=2)

    async def open_session() -> str:
        session = await store.create("2025-06-18", {}, {})
        session.owner = "a"
        await store.update(session)
        return session.session_id

    first = await open_session()
    await open_session()
    await store.delete(first)
    await open_session()

    with pytest.raises(MCPError, match="for this caller"):
        await open_session()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_find_subscribers_leaves_out_expired_sessions() -> None:
    """A session past its lifetime gets no resource notifications, even before it is swept."""
    store = InMemorySessionStore(ttl_seconds=60)
    live, expired = [await store.create("2025-06-18", {}, {}) for _ in range(2)]
    for session in (live, expired):
        session.subscriptions = {"docs://a"}
        await store.update(session)
    store._sessions[expired.session_id].last_activity = datetime.now(UTC) - timedelta(seconds=61)

    assert await store.find_subscribers("docs://a") == [live.session_id]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_default_wait_returns_a_message_that_arrives_before_the_deadline() -> None:
    """A store that keeps the base wait_for_messages gets the message at the next poll, not at the deadline."""
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    waiter = asyncio.create_task(SessionStore.wait_for_messages(store, session.session_id, 30.0))
    await asyncio.sleep(0)

    await store.enqueue_message(session.session_id, {"n": 1})

    assert await asyncio.wait_for(waiter, timeout=5) == [{"n": 1}]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_per_caller_limit_counts_tenants_sharing_an_oauth_client_separately() -> None:
    """One tenant reaching its limit does not block another tenant behind the same OAuth client."""
    store = InMemorySessionStore(max_sessions_per_caller=1)
    app = _build_owner_app(store, use_tenant_header=True, oauth_client_id="app")
    async with _client(app) as client:
        tenant_1 = {"X-API-Key": "key-a", "X-Tenant": "1"}
        await _init(client, tenant_1)
        await _init(client, {"X-API-Key": "key-a", "X-Tenant": "2"})

        rejected = await client.post("/mcp", json=_INIT_BODY, headers=tenant_1)

        assert rejected.json()["error"]["code"] == -32000
        assert "for this caller" in rejected.json()["error"]["message"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_anonymous_callers_share_one_count_without_blocking_authenticated() -> None:
    """Anonymous initializes share one bucket; an authenticated caller is unaffected."""
    store = InMemorySessionStore(max_sessions_per_caller=1)
    async with _client(_build_owner_app(store, allow_anonymous=True)) as client:
        await _init(client, {})

        rejected = await client.post("/mcp", json=_INIT_BODY)

        assert rejected.status_code == 200
        assert rejected.json()["error"]["code"] == -32000
        assert "Mcp-Session-Id" not in rejected.headers
        assert len(await store.list_sessions()) == 1

        await _init(client, {"X-API-Key": "key-a"})


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_by_other_caller_returns_session_not_found() -> None:
    """POST on another caller's session gets the standard not-found body."""
    async with _client(_build_owner_app(InMemorySessionStore())) as client:
        sid = await _init(client, {"X-API-Key": "key-a"})
        resp = await _list(client, sid, {"X-API-Key": "key-b"})
        assert resp.status_code == 404
        assert resp.json() == {
            "error": "session_not_found",
            "error_description": f"Session {sid} not found or expired",
            "action": "reconnect",
        }


@pytest.mark.integration
@pytest.mark.asyncio
async def test_get_by_other_caller_returns_session_not_found() -> None:
    """GET resume by another caller returns 404; the owner's GET streams."""
    app = _build_owner_app(InMemorySessionStore(), legacy_sse=True)
    async with _client(app) as client:
        sid = await _init(client, {"X-API-Key": "key-a"})
        other = await client.get("/mcp", headers={"X-API-Key": "key-b", "Mcp-Session-Id": sid})
        assert other.status_code == 404
        assert other.json()["error"] == "session_not_found"

    capture = SseCapture(app)
    async with _client(capture) as owner_client:
        task = asyncio.create_task(owner_client.get("/mcp", headers={"X-API-Key": "key-a", "Mcp-Session-Id": sid}))
        try:
            await asyncio.wait_for(capture.headers_received.wait(), timeout=5)
            assert capture.status_code == 200
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stored_owner_is_hashed_and_hides_credential() -> None:
    """The stored owner is a sha256 digest and never the raw key."""
    store = InMemorySessionStore()
    async with _client(_build_owner_app(store)) as client:
        sid = await _init(client, {"X-API-Key": "key-a"})
    session = await store.get(sid)
    assert session is not None
    assert session.owner is not None
    assert session.owner.startswith("sha256:")
    assert "key-a" not in session.owner


@pytest.mark.integration
@pytest.mark.asyncio
async def test_connection_id_takes_priority_over_api_key() -> None:
    """Same tenant with different keys is allowed; other tenant with the same key is not."""
    async with _client(_build_owner_app(InMemorySessionStore(), use_tenant_header=True)) as client:
        sid = await _init(client, {"X-API-Key": "key-a", "X-Tenant": "1"})

        same_tenant = await _list(client, sid, {"X-API-Key": "key-b", "X-Tenant": "1"})
        assert same_tenant.status_code == 200

        other_tenant = await _list(client, sid, {"X-API-Key": "key-a", "X-Tenant": "2"})
        assert other_tenant.status_code == 404


@pytest.mark.integration
@pytest.mark.asyncio
async def test_unowned_session_can_be_deleted_only_by_anonymous_caller() -> None:
    """A session created directly in the store has no owner: an identified caller gets 404, an anonymous one 204."""
    store = InMemorySessionStore()
    session = await store.create(protocol_version="2025-06-18", client_info={}, capabilities={})
    assert session.owner is None
    headers = {"Mcp-Session-Id": session.session_id}
    async with _client(_build_owner_app(store, allow_anonymous=True)) as client:
        identified = await client.delete("/mcp", headers={**headers, "X-API-Key": "key-b"})
        assert identified.status_code == 404
        assert await store.peek(session.session_id) is not None
        anonymous = await client.delete("/mcp", headers=headers)
        assert anonymous.status_code == 204


@pytest.mark.integration
@pytest.mark.asyncio
async def test_anonymous_caller_session_stays_unbound() -> None:
    """With no credentials, initialize and later requests succeed."""
    store = InMemorySessionStore()
    async with _client(_build_owner_app(store, allow_anonymous=True)) as client:
        sid = await _init(client, {})
        resp = await _list(client, sid, {})
        assert resp.status_code == 200
    session = await store.get(sid)
    assert session is not None
    assert session.owner is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_bound_session_used_by_anonymous_caller_returns_404() -> None:
    """An anonymous caller cannot use a session bound to a credential."""
    async with _client(_build_owner_app(InMemorySessionStore(), allow_anonymous=True)) as client:
        sid = await _init(client, {"X-API-Key": "key-a"})
        resp = await _list(client, sid, {})
        assert resp.status_code == 404


@pytest.mark.integration
@pytest.mark.asyncio
async def test_create_receives_only_the_original_three_arguments() -> None:
    """The router calls create() with exactly protocol_version, client_info, capabilities."""

    class SpyStore(InMemorySessionStore):
        """Records the keyword arguments passed to create()."""

        def __init__(self) -> None:
            super().__init__()
            self.create_kwargs: list[dict] = []

        async def create(self, protocol_version: str, client_info: dict, capabilities: dict) -> Session:
            """Record arguments, then delegate."""
            self.create_kwargs.append(
                {"protocol_version": protocol_version, "client_info": client_info, "capabilities": capabilities}
            )
            return await super().create(protocol_version, client_info, capabilities)

    store = SpyStore()
    async with _client(_build_owner_app(store)) as client:
        await _init(client, {"X-API-Key": "key-a"})
    assert len(store.create_kwargs) == 1
    assert set(store.create_kwargs[0]) == {"protocol_version", "client_info", "capabilities"}


_ALICE = UUID(int=0xA11CE)
_BOB = UUID(int=0xB0B)
_TOKEN_USERS = {"tok-a1": _ALICE, "tok-a2": _ALICE, "tok-a3": _ALICE, "tok-b1": _BOB}


async def _connection_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
    """Map each known token to its user and expose the user as request.state.connection_id."""
    user = _TOKEN_USERS.get(bearer_token or "")
    if user is None:
        return False
    request.state.connection_id = user
    return True


def _bearer(token: str, **extra: str) -> dict[str, str]:
    """Return an Authorization header for a token plus any extra headers."""
    return {"Authorization": f"Bearer {token}", **extra}


def _build_connection_app(store: InMemorySessionStore) -> FastAPI:
    """Build a SessionConfig legacy_sse app whose validator sets connection_id, with no middleware."""
    router = MCPRouter(
        auth=AuthConfig(validator=_connection_validator), sessions=SessionConfig(store=store, legacy_sse=True)
    )
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    return app


@pytest.mark.integration
@pytest.mark.asyncio
async def test_keep_session_when_validator_sets_connection_id_and_token_changes() -> None:
    """A session stays usable across rotated tokens of the same user, on POST, GET, and DELETE."""
    store = InMemorySessionStore()
    async with _client(_build_connection_app(store)) as client:
        sid = await _init(client, _bearer("tok-a1"))
        session = await store.peek(sid)
        assert session is not None
        assert session.owner == f"conn:{_ALICE}"

        listed = await _list(client, sid, _bearer("tok-a2"))
        assert listed.status_code == 200

        stale = datetime.now(UTC) - timedelta(seconds=60)
        session.last_activity = stale
        get_headers = _bearer("tok-a2", **{"Mcp-Session-Id": sid, "MCP-Protocol-Version": "2025-06-18"})
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(client.get("/mcp", headers=get_headers), timeout=0.5)
        assert session.last_activity > stale

        deleted = await client.delete("/mcp", headers=_bearer("tok-a3", **{"Mcp-Session-Id": sid}))
        assert deleted.status_code == 204


@pytest.mark.integration
@pytest.mark.asyncio
async def test_isolate_users_when_validator_sets_connection_id() -> None:
    """Another user gets 404 on POST, GET, and DELETE, and the owner's session survives."""
    store = InMemorySessionStore()
    async with _client(_build_connection_app(store)) as client:
        sid = await _init(client, _bearer("tok-a1"))
        other_headers = _bearer("tok-b1", **{"Mcp-Session-Id": sid, "MCP-Protocol-Version": "2025-06-18"})

        posted = await _list(client, sid, _bearer("tok-b1"))
        fetched = await client.get("/mcp", headers=other_headers)
        deleted = await client.delete("/mcp", headers=other_headers)

        assert posted.status_code == 404
        assert fetched.status_code == 404
        assert deleted.status_code == 404
        assert await store.peek(sid) is not None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_create_callback_session_when_validator_sets_connection_id() -> None:
    """Callback sessions bind to the validator's connection_id and reject other users."""
    sessions: dict[str, MCPSessionData] = {}

    async def getter(session_id: str) -> MCPSessionData | None:
        """Look up a session."""
        return sessions.get(session_id)

    async def creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
        """Create a session bound to the caller's ids."""
        sid = f"s-{uuid4()}"
        sessions[sid] = MCPSessionData(
            session_id=sid,
            oauth_client_id=oauth_client_id,
            connection_id=connection_id,
            last_event_id=0,
            created_at=datetime.now(),
        )
        return sid

    app = FastAPI()
    app.include_router(
        MCPRouter(
            auth=AuthConfig(validator=_connection_validator),
            sessions=SessionConfig(callbacks=SessionCallbacks(getter, creator), legacy_sse=True),
        ),
        prefix="/mcp",
    )
    async with _client(app) as client:
        sid = await _init(client, _bearer("tok-a1"))
        assert sessions[sid].connection_id == _ALICE

        rotated = await _list(client, sid, _bearer("tok-a2"))
        other = await _list(client, sid, _bearer("tok-b1"))

    assert rotated.status_code == 200
    assert other.status_code == 404


# ---------------------------------------------------------------------------
# Caller identity namespaces, owner persistence, callback-path ownership
# ---------------------------------------------------------------------------


def _identity_request(**state: object) -> Request:
    """Build a request whose state carries the given attributes."""
    request = Request({"type": "http", "headers": [], "state": {}})
    for key, value in state.items():
        setattr(request.state, key, value)
    return request


@pytest.mark.unit
def test_caller_identity_namespaces_state_ids_and_digests() -> None:
    """Identity strings carry oauth:, conn:, and sha256: prefixes."""
    from fastapi_mcp_router.auth import _caller_identity

    assert _caller_identity(_identity_request(oauth_client_id="abc"), None, None) == "oauth:abc"
    assert _caller_identity(_identity_request(connection_id="abc"), None, None) == "conn:abc"
    assert (
        _caller_identity(_identity_request(oauth_client_id="app", connection_id="u1"), None, None)
        == "oauth+conn:3:app:u1"
    )
    assert str(_caller_identity(_identity_request(), None, "tok")).startswith("sha256:")
    assert str(_caller_identity(_identity_request(), "key", None)).startswith("sha256:")
    assert _caller_identity(_identity_request(), None, None) is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("oauth_client_id", "connection_id", "expected"),
    [
        ("a:b", "c", "oauth+conn:3:a:b:c"),
        ("a", "b:c", "oauth+conn:1:a:b:c"),
        ("a", "", "oauth:a"),
        ("", "c", "conn:c"),
        ("", "", None),
    ],
)
def test_format_owner_encodes_id_pairs(oauth_client_id: str, connection_id: str, expected: str | None) -> None:
    """Single ids get a prefix, no ids are anonymous, and both ids encode with the client id length."""
    assert _format_owner(oauth_client_id, connection_id) == expected


@pytest.mark.unit
def test_format_owner_combines_ids_injectively() -> None:
    """No two id pairs share an owner, and combined owners never look like single-id owners."""
    parts = ["a", ":", "|", "1", "a:1", "1:a", "a|conn:b", str(UUID(int=1))]
    owners = [_format_owner(left, right) for left in parts for right in parts]

    assert len(set(owners)) == len(owners)
    assert not any(str(owner).startswith(("oauth:", "conn:", "sha256:")) for owner in owners)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_without_caller_identity_logs_warning(caplog: pytest.LogCaptureFixture) -> None:
    """An unbound SessionConfig store session logs a warning that omits credentials."""
    with caplog.at_level("WARNING", logger="fastapi_mcp_router.router"):
        async with _client(_build_owner_app(InMemorySessionStore(), allow_anonymous=True)) as client:
            await _init(client, {})
    messages = [record.getMessage() for record in caplog.records]
    assert any("is unbound" in message for message in messages)
    assert not any("key-a" in message for message in messages)


class _OwnerDroppingStore(InMemorySessionStore):
    """Store whose update() loses the owner."""

    async def get(self, session_id: str) -> Session | None:
        """Return the session with its owner stripped."""
        session = await super().get(session_id)
        if session is None:
            return None
        return dataclasses.replace(session, owner=None)


class _FailingUpdateStore(InMemorySessionStore):
    """Store whose update() raises."""

    async def update(self, session: Session) -> None:
        """Always fail."""
        raise RuntimeError("update failed")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_fails_and_deletes_session_when_owner_does_not_round_trip() -> None:
    """A store that drops the owner makes initialize return -32603 and removes the session."""
    store = _OwnerDroppingStore()
    async with _client(_build_owner_app(store)) as client:
        resp = await client.post("/mcp", json=_INIT_BODY, headers={"X-API-Key": "key-a"})
    assert resp.json()["error"]["code"] == -32603
    assert "Mcp-Session-Id" not in resp.headers
    assert store._sessions == {}  # type: ignore[attr-defined]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_deletes_session_when_update_raises() -> None:
    """A failing update() deletes the new session and surfaces an internal error."""
    store = _FailingUpdateStore()
    async with _client(_build_owner_app(store)) as client:
        resp = await client.post("/mcp", json=_INIT_BODY, headers={"X-API-Key": "key-a"})
    assert resp.json()["error"]["code"] == -32603
    assert store._sessions == {}  # type: ignore[attr-defined]


def _build_callback_app(sessions: dict[str, MCPSessionData], store_none_ids: bool = False) -> FastAPI:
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
        """Accept tok-a and tok-b."""
        return bearer_token in {"tok-a", "tok-b"}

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
            sessions=SessionConfig(callbacks=SessionCallbacks(getter, creator), legacy_sse=True),
        ),
        prefix="/mcp",
    )
    return app


@pytest.mark.integration
@pytest.mark.asyncio
async def test_callback_session_rejects_other_caller_on_post_and_get() -> None:
    """A callback session owned by one caller returns 404 to another on POST and GET."""
    app = _build_callback_app({})
    async with _client(app) as client:
        init = await client.post("/mcp", json=_INIT_BODY, headers={"Authorization": "Bearer tok-a"})
        sid = init.headers["Mcp-Session-Id"]

        owner = await _list(client, sid, {"Authorization": "Bearer tok-a"})
        other = await _list(client, sid, {"Authorization": "Bearer tok-b"})
        other_get = await client.get("/mcp", headers={"Authorization": "Bearer tok-b", "Mcp-Session-Id": sid})

    assert owner.status_code == 200
    assert other.status_code == 404
    assert other.json()["error"] == "session_not_found"
    assert other_get.status_code == 404


@pytest.mark.integration
@pytest.mark.asyncio
async def test_client_reply_from_non_owner_is_ignored_with_202() -> None:
    """A reply from a different caller is not correlated; the owner's reply is."""
    from unittest.mock import patch

    from fastapi_mcp_router.session import SamplingManager

    reply = {"jsonrpc": "2.0", "id": "r1", "result": {}}
    async with _client(_build_owner_app(InMemorySessionStore())) as client:
        sid = await _init(client, {"X-API-Key": "key-a"})
        with patch.object(SamplingManager, "handle_response") as handle:
            other = await client.post("/mcp", json=reply, headers={"X-API-Key": "key-b", "Mcp-Session-Id": sid})
            assert other.status_code == 202
            handle.assert_not_called()
            owner = await client.post("/mcp", json=reply, headers={"X-API-Key": "key-a", "Mcp-Session-Id": sid})
            assert owner.status_code == 202
            handle.assert_called_once()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_callback_initialize_fails_closed_when_creator_stores_no_ids(caplog: pytest.LogCaptureFixture) -> None:
    """A creator that stores None ids makes initialize return 500 with no session id."""
    with caplog.at_level("ERROR", logger="fastapi_mcp_router.router"):
        async with _client(_build_callback_app({}, store_none_ids=True)) as client:
            resp = await client.post("/mcp", json=_INIT_BODY, headers={"Authorization": "Bearer tok-a"})
    assert resp.status_code == 500
    assert resp.json() == {"error": "internal_error", "error_description": "Failed to create session"}
    assert "Mcp-Session-Id" not in resp.headers
    assert any(r.levelname == "ERROR" and "not bound to its creator" in r.getMessage() for r in caplog.records)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_callback_initialize_with_empty_ids_returns_401_without_calling_creator() -> None:
    """Empty-string ids count as unset: initialize gets 401 and the creator never runs."""
    created: list[str] = []

    async def creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
        """Record the call."""
        created.append("called")
        return "s-1"

    async def getter(session_id: str) -> MCPSessionData | None:
        """Never find a session."""
        return None

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept every caller."""
        return True

    app = FastAPI()

    @app.middleware("http")
    async def set_empty_ids(request: Request, call_next):
        """Set empty-string identity ids on request.state."""
        request.state.oauth_client_id = ""
        request.state.connection_id = ""
        return await call_next(request)

    app.include_router(
        MCPRouter(
            auth=AuthConfig(validator=auth_validator),
            sessions=SessionConfig(callbacks=SessionCallbacks(getter, creator), legacy_sse=True),
        ),
        prefix="/mcp",
    )

    async with _client(app) as client:
        resp = await client.post("/mcp", json=_INIT_BODY, headers={"Authorization": "Bearer tok-a"})

    assert resp.status_code == 401
    assert created == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_callback_get_without_session_id_fails_closed_when_creator_stores_no_ids() -> None:
    """A GET that triggers session creation returns 500 when the creator stores None ids."""
    async with _client(_build_callback_app({}, store_none_ids=True)) as client:
        resp = await client.get("/mcp", headers={"Authorization": "Bearer tok-a"})
    assert resp.status_code == 500
    assert resp.json()["error"] == "internal_error"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_unbound_callback_session_is_rejected_for_identified_caller() -> None:
    """A pre-existing session with None ids returns 404 on POST and GET and ignores replies."""
    from unittest.mock import patch

    from fastapi_mcp_router.session import SamplingManager

    sessions = {
        "unbound": MCPSessionData(
            session_id="unbound", oauth_client_id=None, connection_id=None, last_event_id=0, created_at=datetime.now()
        )
    }
    reply = {"jsonrpc": "2.0", "id": "r1", "result": {}}
    headers = {"Authorization": "Bearer tok-a", "Mcp-Session-Id": "unbound"}
    async with _client(_build_callback_app(sessions)) as client:
        post = await _list(client, "unbound", {"Authorization": "Bearer tok-a"})
        get = await client.get("/mcp", headers=headers)
        with patch.object(SamplingManager, "handle_response") as handle:
            answered = await client.post("/mcp", json=reply, headers=headers)
            handle.assert_not_called()
    assert post.status_code == 404
    assert post.json()["error"] == "session_not_found"
    assert get.status_code == 404
    assert answered.status_code == 202


@pytest.mark.integration
@pytest.mark.asyncio
async def test_anonymous_store_session_is_rejected_for_identified_caller_only() -> None:
    """A session created by an anonymous caller returns 404 to an identified caller and 200 to an anonymous one."""
    async with _client(_build_owner_app(InMemorySessionStore(), allow_anonymous=True)) as client:
        sid = await _init(client, {})
        identified = await _list(client, sid, {"X-API-Key": "key-a"})
        anonymous = await _list(client, sid, {})
    assert identified.status_code == 404
    assert anonymous.status_code == 200


@pytest.mark.unit
@pytest.mark.parametrize(
    ("oauth_id", "connection_id"),
    [(UUID(int=1), None), (None, UUID(int=2)), (UUID(int=1), UUID(int=2)), (None, None)],
)
def test_session_data_owner_matches_caller_identity(oauth_id: UUID | None, connection_id: UUID | None) -> None:
    """The derived owner equals the caller identity for the same state ids."""
    from fastapi_mcp_router.auth import _caller_identity

    data = MCPSessionData(
        session_id="s",
        oauth_client_id=oauth_id,
        connection_id=connection_id,
        last_event_id=0,
        created_at=datetime.now(),
    )
    request = _identity_request(oauth_client_id=oauth_id, connection_id=connection_id)
    assert data.owner == _caller_identity(request, None, None)


@pytest.mark.unit
def test_session_data_rejects_owner_argument() -> None:
    """Passing owner= to MCPSessionData raises TypeError."""
    with pytest.raises(TypeError):
        MCPSessionData(
            session_id="s",
            oauth_client_id=None,
            connection_id=None,
            last_event_id=0,
            created_at=datetime.now(),
            owner="x",  # ty: ignore[unknown-argument]  # owner was removed on purpose
        )


@pytest.mark.integration
@pytest.mark.asyncio
async def test_callback_client_reply_from_non_owner_is_ignored_with_202() -> None:
    """A callback-session reply from another caller is not correlated."""
    from unittest.mock import patch

    from fastapi_mcp_router.session import SamplingManager

    reply = {"jsonrpc": "2.0", "id": "r1", "result": {}}
    sessions: dict[str, MCPSessionData] = {}
    async with _client(_build_callback_app(sessions)) as client:
        init = await client.post("/mcp", json=_INIT_BODY, headers={"Authorization": "Bearer tok-a"})
        sid = init.headers["Mcp-Session-Id"]
        with patch.object(SamplingManager, "handle_response") as handle:
            other = await client.post(
                "/mcp", json=reply, headers={"Authorization": "Bearer tok-b", "Mcp-Session-Id": sid}
            )
            assert other.status_code == 202
            handle.assert_not_called()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_failed_rollback_delete_does_not_mask_original_error() -> None:
    """A delete() failure during rollback is logged and the -32603 still surfaces."""

    class BrokenStore(_FailingUpdateStore):
        """Fails both update() and delete()."""

        async def delete(self, session_id: str) -> None:
            """Always fail."""
            raise RuntimeError("delete failed")

    async with _client(_build_owner_app(BrokenStore())) as client:
        resp = await client.post("/mcp", json=_INIT_BODY, headers={"X-API-Key": "key-a"})
    assert resp.json()["error"]["code"] == -32603


# ---------------------------------------------------------------------------
# InMemorySessionStore sweeps expired sessions on create()
# ---------------------------------------------------------------------------


async def _create_backdated(store: InMemorySessionStore, age: timedelta) -> Session:
    """Create a session, then age its last_activity by ``age``."""
    session = await store.create("2025-06-18", {}, {})
    session.last_activity -= age
    return session


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_sweeps_expired_session_when_interval_elapsed() -> None:
    """create() removes sessions past the TTL once the sweep interval has elapsed."""
    store = InMemorySessionStore(ttl_seconds=60)
    stale = await _create_backdated(store, timedelta(seconds=120))
    store._last_sweep -= timedelta(seconds=120)

    await store.create("2025-06-18", {}, {})

    assert stale.session_id not in store._sessions


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_skips_sweep_within_interval() -> None:
    """create() leaves an expired session alone when the last sweep was recent."""
    store = InMemorySessionStore(ttl_seconds=60)
    stale = await _create_backdated(store, timedelta(seconds=120))

    await store.create("2025-06-18", {}, {})

    assert stale.session_id in store._sessions


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_sweep_keeps_session_refreshed_by_get(monkeypatch: pytest.MonkeyPatch) -> None:
    """A session refreshed by get() survives a sweep that would expire it from creation time."""
    clock = [datetime(2026, 1, 1, tzinfo=UTC)]

    class _MovingDatetime(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[no-untyped-def]
            return clock[0]

    monkeypatch.setattr("fastapi_mcp_router.session_store.datetime", _MovingDatetime)
    store = InMemorySessionStore(ttl_seconds=60)
    live = await store.create("2025-06-18", {}, {})
    stale = await store.create("2025-06-18", {}, {})
    clock[0] += timedelta(seconds=50)
    assert await store.get(live.session_id) is not None
    clock[0] += timedelta(seconds=50)

    await store.create("2025-06-18", {}, {})

    assert stale.session_id not in store._sessions
    assert live.session_id in store._sessions


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_sweep_keeps_session_at_exact_ttl(monkeypatch: pytest.MonkeyPatch) -> None:
    """A session idle for exactly ttl_seconds is not expired, matching get()."""
    frozen = datetime(2026, 1, 1, tzinfo=UTC)

    class _FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):  # type: ignore[no-untyped-def]
            return frozen

    monkeypatch.setattr("fastapi_mcp_router.session_store.datetime", _FrozenDatetime)
    store = InMemorySessionStore(ttl_seconds=60)
    boundary = await store.create("2025-06-18", {}, {})
    boundary.last_activity = frozen - timedelta(seconds=60)
    store._last_sweep = frozen - timedelta(seconds=120)

    await store.create("2025-06-18", {}, {})

    assert boundary.session_id in store._sessions


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_returns_and_stores_new_session_after_sweep() -> None:
    """The newly created session is returned and stored even when a sweep runs."""
    store = InMemorySessionStore(ttl_seconds=60)
    store._last_sweep -= timedelta(seconds=120)

    session = await store.create("2025-06-18", {"name": "c"}, {})

    assert store._sessions[session.session_id] is session


# ---------------------------------------------------------------------------
# InMemorySessionStore max_sessions cap
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [0, None, True])
async def test_create_rejects_invalid_ttl_assigned_after_construction(bad: int | None) -> None:
    """Reassigning ttl_seconds to a non-positive-int fails loudly on the next internal read."""
    store = InMemorySessionStore()
    store.ttl_seconds = bad
    with pytest.raises(ValueError, match=r"InMemorySessionStore\.ttl_seconds must be a positive int\."):
        await store.create(protocol_version="2025-06-18", client_info={}, capabilities={})


@pytest.mark.unit
@pytest.mark.parametrize("bad", [0, -1, True, 1.5, None])
def test_init_rejects_invalid_ttl_seconds(bad: object) -> None:
    """A bool, non-int, None, or non-positive ttl_seconds fails loudly at construction."""
    with pytest.raises(ValueError, match=r"InMemorySessionStore\.ttl_seconds must be a positive int\."):
        InMemorySessionStore(ttl_seconds=bad)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]


@pytest.mark.unit
@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_init_rejects_invalid_max_sessions(bad: object) -> None:
    """A bool, non-int, or non-positive max_sessions fails loudly at construction."""
    with pytest.raises(ValueError, match="max_sessions"):
        InMemorySessionStore(max_sessions=bad)  # ty: ignore[invalid-argument-type]  # invalid value on purpose


@pytest.mark.unit
@pytest.mark.parametrize("bad", [0, -1, True, 1.5])
def test_init_rejects_invalid_max_sessions_per_caller(bad: object) -> None:
    """A bool, non-int, or non-positive max_sessions_per_caller fails loudly at construction."""
    with pytest.raises(ValueError, match="max_sessions_per_caller"):
        InMemorySessionStore(max_sessions_per_caller=bad)  # ty: ignore[invalid-argument-type]  # invalid value on purpose


@pytest.mark.unit
@pytest.mark.parametrize(("per_caller", "total"), [(2, 2), (3, 2)])
def test_init_rejects_max_sessions_per_caller_not_below_max_sessions(per_caller: int, total: int) -> None:
    """A per-caller limit at or above the global cap fails loudly at construction."""
    with pytest.raises(ValueError, match="must be less than max_sessions"):
        InMemorySessionStore(max_sessions=total, max_sessions_per_caller=per_caller)


@pytest.mark.unit
def test_init_accepts_max_sessions_per_caller_below_default_max_sessions() -> None:
    """A per-caller limit alone is valid while below the default max_sessions."""
    store = InMemorySessionStore(max_sessions_per_caller=2)

    assert store.max_sessions_per_caller == 2
    assert store.max_sessions == 10000


async def _create_owned(store: InMemorySessionStore, owner: str | None) -> Session:
    """Create a session and bind it to ``owner`` without calling update()."""
    session = await store.create("2025-06-18", {}, {})
    session.owner = owner
    return session


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_rejects_binding_past_per_caller_limit() -> None:
    """Binding a second session to a caller at limit 1 removes it and raises -32000."""
    store = InMemorySessionStore(max_sessions_per_caller=1)
    first = await _create_owned(store, "a")
    await store.update(first)
    second = await _create_owned(store, "a")

    with pytest.raises(MCPError) as excinfo:
        await store.update(second)

    assert excinfo.value.code == -32000
    assert excinfo.value.message == "Too many active sessions for this caller"
    assert second.session_id not in store._sessions
    assert first.session_id in store._sessions


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_allows_other_caller_when_one_caller_is_at_limit() -> None:
    """A different owner is not affected by another caller's limit."""
    store = InMemorySessionStore(max_sessions_per_caller=1)
    await store.update(await _create_owned(store, "a"))
    other = await _create_owned(store, "b")

    await store.update(other)

    assert other.session_id in store._sessions


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_counts_anonymous_sessions_as_one_caller() -> None:
    """Sessions with owner None share one bucket."""
    store = InMemorySessionStore(max_sessions_per_caller=1)
    await store.update(await _create_owned(store, None))
    second = await _create_owned(store, None)

    with pytest.raises(MCPError) as excinfo:
        await store.update(second)

    assert excinfo.value.code == -32000
    assert second.session_id not in store._sessions


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_excludes_expired_sessions_from_per_caller_count() -> None:
    """An expired bound session of the same owner does not count toward the limit."""
    store = InMemorySessionStore(ttl_seconds=60, max_sessions_per_caller=1)
    stale = await _create_owned(store, "a")
    await store.update(stale)
    stale.last_activity -= timedelta(seconds=120)
    fresh = await _create_owned(store, "a")

    await store.update(fresh)

    assert fresh.session_id in store._sessions


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_of_bound_session_succeeds_when_bucket_is_over_limit() -> None:
    """Re-updating a bound session is never refused, even when its owner is over the limit."""
    store = InMemorySessionStore(max_sessions_per_caller=2)
    bound = await _create_owned(store, "a")
    await store.update(bound)
    await store.update(await _create_owned(store, "a"))
    store.max_sessions_per_caller = 1

    await store.update(bound)

    assert store._sessions[bound.session_id] is bound


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_excludes_unbound_sessions_from_per_caller_count() -> None:
    """A created but never-updated session does not count toward the per-caller limit."""
    store = InMemorySessionStore(max_sessions_per_caller=1)
    await _create_owned(store, None)
    anonymous = await _create_owned(store, None)

    await store.update(anonymous)

    assert anonymous.session_id in store._sessions


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_rebinds_session_after_delete() -> None:
    """A deleted then re-updated session is a new binding and is re-checked."""
    store = InMemorySessionStore(max_sessions_per_caller=1)
    first = await _create_owned(store, "a")
    await store.update(first)
    await store.delete(first.session_id)
    second = await _create_owned(store, "a")
    await store.update(second)

    with pytest.raises(MCPError) as excinfo:
        await store.update(first)

    assert excinfo.value.code == -32000
    assert first.session_id not in store._sessions


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_subscribe_succeeds_when_caller_bucket_is_over_limit() -> None:
    """subscribe and unsubscribe on a bound session are not refused by the per-caller limit."""
    store = InMemorySessionStore(max_sessions_per_caller=2)
    async with _client(_build_owner_app(store, allow_anonymous=True)) as client:
        sid = await _init(client, {})
        await _init(client, {})
        store.max_sessions_per_caller = 1
        headers = {"Mcp-Session-Id": sid, "MCP-Protocol-Version": "2025-06-18"}

        sub = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 3, "method": "resources/subscribe", "params": {"uri": "file:///a"}},
            headers=headers,
        )
        assert sub.json().get("result") == {}
        assert store._sessions[sid].subscriptions == {"file:///a"}

        unsub = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 4, "method": "resources/unsubscribe", "params": {"uri": "file:///a"}},
            headers=headers,
        )
        assert unsub.json().get("result") == {}

    assert sid in store._sessions
    assert store._sessions[sid].subscriptions == set()


async def _remove_by_get(store: InMemorySessionStore, session: Session) -> None:
    await store.get(session.session_id)


async def _remove_by_peek(store: InMemorySessionStore, session: Session) -> None:
    await store.peek(session.session_id)


async def _remove_by_create_sweep(store: InMemorySessionStore, session: Session) -> None:
    assert store.ttl_seconds is not None
    store._last_sweep -= timedelta(seconds=store.ttl_seconds + 1)
    await store.create("2025-06-18", {}, {})


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("remove", [_remove_by_get, _remove_by_peek, _remove_by_create_sweep])
async def test_expiry_removal_unbinds_session(
    remove: Callable[[InMemorySessionStore, Session], Awaitable[None]],
) -> None:
    """Removing an expired bound session unbinds it, so a later update() is a new, checked binding."""
    store = InMemorySessionStore(ttl_seconds=60, max_sessions_per_caller=1)
    first = await _create_owned(store, "a")
    await store.update(first)
    first.last_activity -= timedelta(seconds=120)
    await remove(store, first)
    assert first.session_id not in store._sessions
    await store.update(await _create_owned(store, "a"))

    with pytest.raises(MCPError) as excinfo:
        await store.update(first)

    assert excinfo.value.code == -32000


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_refusal_leaves_session_unbound() -> None:
    """A refused binding is not tracked, so it does not count toward the owner's limit."""
    store = InMemorySessionStore(max_sessions_per_caller=1)
    await store.update(await _create_owned(store, "a"))
    refused = await _create_owned(store, "a")
    with pytest.raises(MCPError):
        await store.update(refused)

    assert refused.session_id not in store._bound


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_rejects_when_store_is_full() -> None:
    """A create() past max_sessions raises -32000 and stores nothing."""
    store = InMemorySessionStore(max_sessions=2)
    await store.create("2025-06-18", {}, {})
    await store.create("2025-06-18", {}, {})

    with pytest.raises(MCPError) as excinfo:
        await store.create("2025-06-18", {}, {})

    assert excinfo.value.code == -32000
    assert len(store._sessions) == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_at_cap_forces_sweep_of_expired_sessions() -> None:
    """A full store sweeps expired sessions once the short full-store interval has passed."""
    store = InMemorySessionStore(ttl_seconds=60, max_sessions=1)
    stale = await _create_backdated(store, timedelta(seconds=120))
    store._last_sweep -= timedelta(seconds=2)

    fresh = await store.create("2025-06-18", {}, {})

    assert stale.session_id not in store._sessions
    assert fresh.session_id in store._sessions


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_at_cap_does_not_rescan_within_short_interval() -> None:
    """A full store skips the sweep when one ran moments ago and rejects immediately."""
    store = InMemorySessionStore(ttl_seconds=60, max_sessions=1)
    stale = await _create_backdated(store, timedelta(seconds=120))

    with pytest.raises(MCPError) as excinfo:
        await store.create("2025-06-18", {}, {})

    assert excinfo.value.code == -32000
    assert stale.session_id in store._sessions


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_sweep_resets_interval_so_next_create_skips_sweep() -> None:
    """After a sweep the interval restarts, so a later expired session survives until it passes."""
    store = InMemorySessionStore(ttl_seconds=60)
    store._last_sweep -= timedelta(seconds=120)
    await store.create("2025-06-18", {}, {})
    stale = await _create_backdated(store, timedelta(seconds=120))

    await store.create("2025-06-18", {}, {})

    assert stale.session_id in store._sessions
    assert datetime.now(UTC) - store._last_sweep < timedelta(seconds=60)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_returns_32000_at_http_200_when_store_is_full() -> None:
    """A full store rejects initialize as a JSON-RPC error without a session header."""
    async with _client(_build_owner_app(InMemorySessionStore(max_sessions=1))) as client:
        first = await client.post("/mcp", json=_INIT_BODY, headers={"X-API-Key": "key-a"})
        second = await client.post("/mcp", json=_INIT_BODY, headers={"X-API-Key": "key-a"})

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["error"]["code"] == -32000
    assert "Mcp-Session-Id" not in second.headers


@pytest.mark.unit
def test_init_defaults_max_sessions_to_10000_and_none_opts_out() -> None:
    """The default cap is 10000; an explicit None is unlimited."""
    assert InMemorySessionStore().max_sessions == 10000
    assert InMemorySessionStore(max_sessions=None).max_sessions is None


@pytest.mark.unit
def test_init_rejects_per_caller_limit_equal_to_default_max_sessions() -> None:
    """A per-caller limit alone must still be below the default cap, and the error names it."""
    with pytest.raises(ValueError, match=r"must be less than max_sessions \(default 10000\)\."):
        InMemorySessionStore(max_sessions_per_caller=10000)


class _SpyStore(InMemorySessionStore):
    """A store that counts create() calls."""

    def __init__(self) -> None:
        super().__init__()
        self.create_calls = 0

    async def create(
        self, protocol_version: str, client_info: dict[str, object], capabilities: dict[str, object]
    ) -> Session:
        self.create_calls += 1
        return await super().create(protocol_version, client_info, capabilities)


def _init_with_client_info(client_info: object) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "clientInfo": client_info, "capabilities": {}},
    }


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_accepts_client_info_and_capabilities_at_exactly_16384_bytes() -> None:
    """Compact JSON of clientInfo plus capabilities at the limit creates a session."""
    store = InMemorySessionStore()
    async with _client(_build_owner_app(store)) as client:
        resp = await client.post(
            "/mcp", json=_init_with_client_info({"x": "A" * 16374}), headers={"X-API-Key": "key-a"}
        )

    assert resp.status_code == 200
    assert "Mcp-Session-Id" in resp.headers
    assert len(await store.list_sessions()) == 1


@pytest.mark.unit
def test_check_client_params_size_counts_lone_surrogate_as_three_bytes_at_limit() -> None:
    """A lone surrogate measures 3 bytes, so this input is exactly 16384 bytes and passes."""
    assert _check_client_params_size({"x": "\ud800" + "A" * 16371}, {}) is None


@pytest.mark.unit
def test_check_client_params_size_rejects_lone_surrogate_one_byte_over_limit() -> None:
    """One more byte than the lone-surrogate limit raises -32602."""
    with pytest.raises(MCPError) as exc_info:
        _check_client_params_size({"x": "\ud800" + "A" * 16372}, {})

    assert exc_info.value.code == -32602


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_accepts_client_info_with_lone_surrogate() -> None:
    """A lone surrogate in clientInfo is measured, not a -32603 crash, and creates a session."""
    store = InMemorySessionStore()
    body = json.dumps(_init_with_client_info({"name": "\ud800"})).encode()
    async with _client(_build_owner_app(store)) as client:
        resp = await client.post(
            "/mcp", content=body, headers={"X-API-Key": "key-a", "content-type": "application/json"}
        )

    assert resp.status_code == 200
    assert "Mcp-Session-Id" in resp.headers
    assert "error" not in resp.json()
    assert len(await store.list_sessions()) == 1


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("client_info", [{"x": "A" * 16375}, "A" * 16400])
async def test_initialize_rejects_oversized_client_info_without_creating_session(client_info: object) -> None:
    """One byte over the limit, of any JSON type, is -32602 at HTTP 200 with no session."""
    store = InMemorySessionStore()
    async with _client(_build_owner_app(store)) as client:
        resp = await client.post("/mcp", json=_init_with_client_info(client_info), headers={"X-API-Key": "key-a"})

    assert resp.status_code == 200
    assert "Mcp-Session-Id" not in resp.headers
    assert resp.json()["error"]["code"] == -32602
    assert resp.json()["error"]["message"] == "Invalid params: clientInfo and capabilities exceed 16384 bytes"
    assert await store.list_sessions() == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_oversized_input_never_reaches_custom_store_create() -> None:
    """The size check runs at router level, so a custom store's create() is never called."""
    store = _SpyStore()
    async with _client(_build_owner_app(store)) as client:
        resp = await client.post(
            "/mcp", json=_init_with_client_info({"x": "A" * 16375}), headers={"X-API-Key": "key-a"}
        )

    assert resp.json()["error"]["code"] == -32602
    assert store.create_calls == 0


@pytest.mark.unit
def test_init_defaults_max_sessions_per_caller_to_tenth_of_default_max_sessions() -> None:
    """The default per-caller limit is 1,000, an int, at the default max_sessions."""
    store = InMemorySessionStore()

    assert store.max_sessions_per_caller == 1000
    assert type(store.max_sessions_per_caller) is int


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"max_sessions": 50}, 5),
        ({"max_sessions": 5}, 1),
        ({"max_sessions": None}, None),
        ({"max_sessions_per_caller": None}, None),
        ({"max_sessions": None, "max_sessions_per_caller": 7}, 7),
    ],
)
def test_init_resolves_max_sessions_per_caller_default(kwargs: dict[str, object], expected: int | None) -> None:
    """The per-caller limit derives from max_sessions unless passed explicitly, None included."""
    store = InMemorySessionStore(**kwargs)  # ty: ignore[invalid-argument-type]  # kwargs values are heterogeneous

    assert store.max_sessions_per_caller == expected


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_enforces_derived_per_caller_limit_without_explicit_argument() -> None:
    """With max_sessions=20 the derived limit is 2: a third binding for one owner is refused."""
    store = InMemorySessionStore(max_sessions=20)
    for _ in range(2):
        await store.update(await _create_owned(store, "a"))
    third = await _create_owned(store, "a")

    with pytest.raises(MCPError) as excinfo:
        await store.update(third)

    assert excinfo.value.code == -32000
    assert "for this caller" in excinfo.value.message
    assert third.session_id not in store._sessions
    await store.update(await _create_owned(store, "b"))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_rejects_third_session_under_derived_per_caller_limit() -> None:
    """With max_sessions=20 the third initialize for key-a is refused; key-b still succeeds."""
    store = InMemorySessionStore(max_sessions=20)
    async with _client(_build_owner_app(store)) as client:
        headers_a = {"X-API-Key": "key-a"}
        await _init(client, headers_a)
        await _init(client, headers_a)

        rejected = await client.post("/mcp", json=_INIT_BODY, headers=headers_a)

        assert rejected.status_code == 200
        assert rejected.json()["error"]["code"] == -32000
        assert "for this caller" in rejected.json()["error"]["message"]
        assert "Mcp-Session-Id" not in rejected.headers

        await _init(client, {"X-API-Key": "key-b"})


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_rejects_third_anonymous_session_under_derived_per_caller_limit() -> None:
    """Anonymous callers share one bucket, so the third anonymous initialize is refused."""
    store = InMemorySessionStore(max_sessions=20)
    async with _client(_build_owner_app(store, allow_anonymous=True)) as client:
        await _init(client, {})
        await _init(client, {})

        rejected = await client.post("/mcp", json=_INIT_BODY)

        assert rejected.status_code == 200
        assert rejected.json()["error"]["code"] == -32000
        assert "Mcp-Session-Id" not in rejected.headers


class _MinimalSessionStore(SessionStore):
    async def create(self, protocol_version: str, client_info: dict, capabilities: dict) -> Session:
        raise NotImplementedError

    async def get(self, session_id: str) -> Session | None:
        return None

    async def peek(self, session_id: str) -> Session | None:
        return None

    async def update(self, session: Session) -> None:
        return None

    async def delete(self, session_id: str) -> None:
        return None

    async def enqueue_message(self, session_id: str, message: dict) -> None:
        return None

    async def dequeue_messages(self, session_id: str) -> list[dict]:
        return []

    async def list_sessions(self) -> list[str]:
        return []

    async def find_subscribers(self, uri: str) -> list[str]:
        return []

    async def add_subscription(self, session_id: str, uri: str, max_subscriptions: int = 100) -> SubscriptionResult:
        return SubscriptionResult.SESSION_NOT_FOUND

    async def remove_subscription(self, session_id: str, uri: str) -> bool:
        return False


@pytest.mark.unit
def test_session_store_subclass_inherits_unknown_limits() -> None:
    """A store that declares no limits reports None for ttl_seconds and max_sessions."""
    store = _MinimalSessionStore()

    assert store.ttl_seconds is None
    assert store.max_sessions is None


@pytest.mark.unit
@pytest.mark.parametrize("ttl_seconds", [0, -5, True])
def test_session_refresh_seconds_falls_back_to_ceiling_for_non_positive_ttl(ttl_seconds: int) -> None:
    store = InMemorySessionStore()
    store.ttl_seconds = ttl_seconds

    assert _session_refresh_seconds(store, 15.0) == 15.0


@pytest.mark.unit
def test_session_refresh_seconds_halves_a_short_positive_ttl() -> None:
    assert _session_refresh_seconds(InMemorySessionStore(ttl_seconds=4), 15.0) == 2.0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_refreshes_last_activity_to_now() -> None:
    """update() stamps last_activity with the current time, so the session outlives its old expiry."""
    store = InMemorySessionStore(ttl_seconds=60)
    session = await _create_owned(store, "a")
    session.last_activity = datetime.now(UTC) - timedelta(seconds=50)

    await store.update(session)

    assert datetime.now(UTC) - session.last_activity < timedelta(seconds=5)
    assert await store.peek(session.session_id) is session


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_moves_bound_session_to_new_owner_at_limit() -> None:
    """A bound session whose owner changed is rebound without a limit check and frees the old slot."""
    store = InMemorySessionStore(max_sessions_per_caller=1)
    a = await _create_owned(store, "A")
    b = await _create_owned(store, "B")
    await store.update(a)
    await store.update(b)
    b.owner = "A"

    await store.update(b)

    assert b.session_id in store._sessions
    assert store._bound[b.session_id] == "A"
    assert "B" not in store._bound_by_owner
    third = await _create_owned(store, "B")
    await store.update(third)
    fourth = await _create_owned(store, "A")
    with pytest.raises(MCPError) as excinfo:
        await store.update(fourth)
    assert excinfo.value.code == -32000
