"""Tests for SessionStore.peek and non-owner requests not refreshing a session."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
from fastapi import FastAPI, Request

from fastapi_mcp_router import InMemorySessionStore, MCPToolRegistry, create_mcp_router
from fastapi_mcp_router.exceptions import MCPError
from fastapi_mcp_router.redis_session_store import RedisSessionStore
from fastapi_mcp_router.session_store import Session, SessionStore


@pytest.fixture(name="redis_store")
def redis_store_fixture() -> tuple[RedisSessionStore, MagicMock]:
    """Return a RedisSessionStore backed by a mock Redis client."""
    redis = MagicMock()
    redis.get = AsyncMock(return_value=None)
    redis.set = AsyncMock(return_value=True)
    redis.expire = AsyncMock(return_value=True)
    with patch("fastapi_mcp_router.redis_session_store._aioredis_runtime", new=object()):
        return RedisSessionStore(redis_client=redis), redis


@pytest.mark.unit
@pytest.mark.asyncio
async def test_peek_in_memory_keeps_last_activity() -> None:
    """InMemorySessionStore.peek returns the session without touching last_activity."""
    store = InMemorySessionStore()
    session = await store.create("2025-06-18", {}, {})
    stale = datetime.now(UTC) - timedelta(seconds=60)
    session.last_activity = stale

    found = await store.peek(session.session_id)

    assert found is session
    assert found.last_activity == stale


@pytest.mark.unit
@pytest.mark.asyncio
async def test_peek_in_memory_returns_none_for_expired_and_absent() -> None:
    """InMemorySessionStore.peek returns None for expired and unknown sessions."""
    store = InMemorySessionStore(ttl_seconds=1)
    session = await store.create("2025-06-18", {}, {})
    session.last_activity -= timedelta(seconds=5)

    assert await store.peek(session.session_id) is None
    assert await store.peek("missing") is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_peek_redis_issues_no_write(redis_store: tuple[RedisSessionStore, MagicMock]) -> None:
    """RedisSessionStore.peek reads and deserialises without set or expire."""
    store, redis = redis_store
    session = Session(
        session_id="s1",
        protocol_version="2025-06-18",
        capabilities={},
        client_info={},
        created_at=datetime.now(UTC),
        last_activity=datetime.now(UTC),
    )
    redis.get = AsyncMock(return_value=store._serialize(session).encode())

    found = await store.peek("s1")

    assert found is not None
    assert json.loads(store._serialize(found))["session_id"] == "s1"
    redis.set.assert_not_called()
    redis.expire.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_peek_redis_returns_none_when_absent(redis_store: tuple[RedisSessionStore, MagicMock]) -> None:
    """RedisSessionStore.peek returns None for an unknown session."""
    store, _redis = redis_store

    assert await store.peek("missing") is None


@pytest.mark.unit
def test_session_store_subclass_without_peek_raises_type_error() -> None:
    """A SessionStore subclass that omits peek() cannot be instantiated."""

    class _NoPeekStore(InMemorySessionStore):
        peek = SessionStore.peek

    with pytest.raises(TypeError, match="peek"):
        _NoPeekStore()  # ty: ignore[abstract-class-instantiation]


def _build_app(store: InMemorySessionStore) -> FastAPI:
    """Build an app whose API key identifies the caller."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def dummy() -> dict:
        """Dummy tool."""
        return {}

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept any API key."""
        return api_key is not None

    app = FastAPI()
    app.include_router(
        create_mcp_router(registry, session_store=store, auth_validator=auth_validator, legacy_sse=True), prefix="/mcp"
    )
    return app


async def _initialize(client: httpx2.AsyncClient) -> str:
    """Create a session as caller 'owner' and return its id."""
    response = await client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18", "clientInfo": {}, "capabilities": {}},
        },
        headers={"X-API-Key": "owner"},
    )
    return response.headers["Mcp-Session-Id"]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["GET", "POST"])
async def test_request_non_owner_gets_404_without_refreshing_session(verb: str) -> None:
    """A non-owner GET or POST gets 404 and leaves the owner's last_activity unchanged."""
    store = InMemorySessionStore()
    app = _build_app(store)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        session_id = await _initialize(client)
        session = await store.peek(session_id)
        assert session is not None
        stale = datetime.now(UTC) - timedelta(seconds=60)
        session.last_activity = stale
        headers = {
            "X-API-Key": "intruder",
            "Mcp-Session-Id": session_id,
            "MCP-Protocol-Version": "2025-06-18",
            "Accept": "application/json, text/event-stream",
        }

        if verb == "GET":
            response = await client.get("/mcp", headers=headers)
        else:
            response = await client.post(
                "/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, headers=headers
            )

        assert response.status_code == 404
        assert session.last_activity == stale


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_owner_refreshes_session_activity() -> None:
    """The owner's POST still advances last_activity."""
    store = InMemorySessionStore()
    app = _build_app(store)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        session_id = await _initialize(client)
        session = await store.peek(session_id)
        assert session is not None
        stale = datetime.now(UTC) - timedelta(seconds=60)
        session.last_activity = stale

        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
            headers={"X-API-Key": "owner", "Mcp-Session-Id": session_id, "MCP-Protocol-Version": "2025-06-18"},
        )

        assert response.status_code == 200
        assert session.last_activity > stale


def _stale_headers(session_id: str, api_key: str) -> dict[str, str]:
    """Return request headers for a session and API key."""
    return {
        "X-API-Key": api_key,
        "Mcp-Session-Id": session_id,
        "MCP-Protocol-Version": "2025-06-18",
        "Accept": "application/json, text/event-stream",
    }


@pytest.mark.integration
@pytest.mark.asyncio
async def test_delete_non_owner_gets_404_without_refreshing_session() -> None:
    """A non-owner DELETE gets 404, keeps the session, and leaves last_activity unchanged."""
    store = InMemorySessionStore()
    app = _build_app(store)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        session_id = await _initialize(client)
        session = await store.peek(session_id)
        assert session is not None
        stale = datetime.now(UTC) - timedelta(seconds=60)
        session.last_activity = stale

        response = await client.delete("/mcp", headers=_stale_headers(session_id, "intruder"))

        assert response.status_code == 404
        assert session.last_activity == stale
        assert await store.peek(session_id) is session


@pytest.mark.integration
@pytest.mark.asyncio
async def test_client_reply_non_owner_does_not_refresh_session() -> None:
    """A non-owner client reply is accepted and ignored without advancing last_activity."""
    store = InMemorySessionStore()
    app = _build_app(store)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        session_id = await _initialize(client)
        session = await store.peek(session_id)
        assert session is not None
        stale = datetime.now(UTC) - timedelta(seconds=60)
        session.last_activity = stale

        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": "r1", "result": {}},
            headers=_stale_headers(session_id, "intruder"),
        )

        assert response.status_code == 202
        assert session.last_activity == stale


@pytest.mark.integration
@pytest.mark.asyncio
async def test_get_stream_owner_open_refreshes_session() -> None:
    """An owner GET stream open advances last_activity."""
    store = InMemorySessionStore()
    app = _build_app(store)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        session_id = await _initialize(client)
        session = await store.peek(session_id)
        assert session is not None
        stale = datetime.now(UTC) - timedelta(seconds=60)
        session.last_activity = stale

        with pytest.raises(TimeoutError):
            await asyncio.wait_for(client.get("/mcp", headers=_stale_headers(session_id, "owner")), timeout=0.5)

        assert session.last_activity > stale


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_returns_404_when_session_expires_before_refresh() -> None:
    """A session that vanishes between peek and get yields the session-expired 404."""
    store = InMemorySessionStore()
    app = _build_app(store)
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        session_id = await _initialize(client)
        with patch.object(store, "get", AsyncMock(return_value=None)):
            response = await client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
                headers=_stale_headers(session_id, "owner"),
            )

        assert response.status_code == 404
        assert response.json()["error"] == "session_expired"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_peek_redis_raises_mcp_error_on_redis_failure(redis_store: tuple[RedisSessionStore, MagicMock]) -> None:
    """RedisSessionStore.peek wraps a Redis failure in MCPError -32603."""
    store, redis = redis_store
    redis.get = AsyncMock(side_effect=ConnectionError("down"))

    with pytest.raises(MCPError) as excinfo:
        await store.peek("s1")

    assert excinfo.value.code == -32603
