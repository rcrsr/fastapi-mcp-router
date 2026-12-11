"""Tests for the atomic SessionStore subscription methods.

Covers the default get/update implementation on a minimal custom store, the
in-memory store, and RedisSessionStore under concurrent subscribes.
"""

import asyncio
import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from types import TracebackType
from unittest.mock import patch

import pytest

from fastapi_mcp_router import InMemorySessionStore, SessionStore, SubscriptionResult
from fastapi_mcp_router.exceptions import MCPError
from fastapi_mcp_router.redis_session_store import RedisSessionStore
from fastapi_mcp_router.session_store import Session
from tests.store_doubles import YieldingRedis


class _MinimalStore(SessionStore):
    """Implements only the abstract methods, over a plain dict."""

    def __init__(self) -> None:
        self.sessions: dict[str, Session] = {}

    async def create(self, protocol_version: str, client_info: dict, capabilities: dict) -> Session:
        now = datetime.now(UTC)
        session = Session("s1", now, now, protocol_version, client_info, capabilities)
        self.sessions[session.session_id] = session
        return session

    async def get(self, session_id: str) -> Session | None:
        return self.sessions.get(session_id)

    async def peek(self, session_id: str) -> Session | None:
        return self.sessions.get(session_id)

    async def update(self, session: Session) -> None:
        self.sessions[session.session_id] = session

    async def delete(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    async def enqueue_message(self, session_id: str, message: dict) -> None:
        return None

    async def dequeue_messages(self, session_id: str) -> list[dict]:
        return []

    async def list_sessions(self) -> list[str]:
        return list(self.sessions)

    async def find_subscribers(self, uri: str) -> list[str]:
        return [sid for sid, s in self.sessions.items() if uri in s.subscriptions]


@pytest.fixture(name="redis_client")
def redis_client_fixture() -> YieldingRedis:
    return YieldingRedis(decode_responses=True)


@pytest.fixture(name="redis_store")
def redis_store_fixture(redis_client: YieldingRedis) -> Iterator[RedisSessionStore]:
    with patch("fastapi_mcp_router.redis_session_store._aioredis_runtime", new=object()):
        yield RedisSessionStore(redis_client=redis_client, ttl_seconds=7200)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_subscription_default_implementation_on_custom_store():
    store = _MinimalStore()
    await store.create("2025-11-25", {}, {})

    first = await store.add_subscription("s1", "file:///a", 2)
    again = await store.add_subscription("s1", "file:///a", 2)
    await store.add_subscription("s1", "file:///b", 2)
    capped = await store.add_subscription("s1", "file:///c", 2)
    missing = await store.add_subscription("nope", "file:///a", 2)

    assert first is SubscriptionResult.ADDED
    assert again is SubscriptionResult.ALREADY_SUBSCRIBED
    assert capped is SubscriptionResult.LIMIT_REACHED
    assert missing is SubscriptionResult.SESSION_NOT_FOUND
    assert store.sessions["s1"].subscriptions == {"file:///a", "file:///b"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_remove_subscription_default_implementation_on_custom_store():
    store = _MinimalStore()
    await store.create("2025-11-25", {}, {})
    await store.add_subscription("s1", "file:///a", 5)

    removed = await store.remove_subscription("s1", "file:///a")
    absent_uri = await store.remove_subscription("s1", "file:///a")
    missing = await store.remove_subscription("nope", "file:///a")

    assert removed is True
    assert absent_uri is True
    assert missing is False
    assert store.sessions["s1"].subscriptions == set()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_subscription_in_memory_store_enforces_cap():
    store = InMemorySessionStore()
    session = await store.create("2025-11-25", {}, {})

    results = [await store.add_subscription(session.session_id, f"file:///{n}", 2) for n in range(3)]

    assert results == [SubscriptionResult.ADDED, SubscriptionResult.ADDED, SubscriptionResult.LIMIT_REACHED]


class _DeleteAfterFirstCriticalSection(asyncio.Lock):
    """Lock that removes one session when its first holder leaves, as a concurrent DELETE would."""

    def __init__(self, store: InMemorySessionStore, session_id: str) -> None:
        super().__init__()
        self._store = store
        self._session_id = session_id
        self._fired = False

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        await super().__aexit__(exc_type, exc, tb)
        if not self._fired:
            self._fired = True
            self._store._sessions.pop(self._session_id, None)
            self._store._unbind(self._session_id)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_subscription_in_memory_store_does_not_revive_session_deleted_after_first_lock_hold():
    store = InMemorySessionStore()
    session = await store.create("2025-11-25", {}, {})
    store._lock = _DeleteAfterFirstCriticalSection(store, session.session_id)

    await store.add_subscription(session.session_id, "file:///a", 2)

    assert await store.peek(session.session_id) is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_subscription_in_memory_store_reports_already_subscribed_before_limit():
    store = InMemorySessionStore()
    session = await store.create("2025-11-25", {}, {})
    await store.add_subscription(session.session_id, "file:///a", 1)

    result = await store.add_subscription(session.session_id, "file:///a", 1)

    assert result is SubscriptionResult.ALREADY_SUBSCRIBED


@pytest.mark.unit
@pytest.mark.asyncio
async def test_remove_subscription_in_memory_store_does_not_revive_session_deleted_after_first_lock_hold():
    store = InMemorySessionStore()
    session = await store.create("2025-11-25", {}, {})
    await store.add_subscription(session.session_id, "file:///a", 2)
    store._lock = _DeleteAfterFirstCriticalSection(store, session.session_id)

    await store.remove_subscription(session.session_id, "file:///a")

    assert await store.peek(session.session_id) is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_subscription_in_memory_store_expired_session_is_not_found_and_unbound():
    store = InMemorySessionStore(ttl_seconds=60)
    session = await store.create("2025-11-25", {}, {})
    await store.update(session)
    session.last_activity = datetime.now(UTC) - timedelta(seconds=120)

    result = await store.add_subscription(session.session_id, "file:///a", 2)

    assert result is SubscriptionResult.SESSION_NOT_FOUND
    assert await store.peek(session.session_id) is None
    assert session.session_id not in store._bound


@pytest.mark.unit
@pytest.mark.asyncio
async def test_remove_subscription_in_memory_store_expired_session_is_not_found_and_unbound():
    store = InMemorySessionStore(ttl_seconds=60)
    session = await store.create("2025-11-25", {}, {})
    await store.update(session)
    session.last_activity = datetime.now(UTC) - timedelta(seconds=120)

    removed = await store.remove_subscription(session.session_id, "file:///a")

    assert removed is False
    assert await store.peek(session.session_id) is None
    assert session.session_id not in store._bound


@pytest.mark.unit
@pytest.mark.asyncio
async def test_remove_subscription_in_memory_store_removes_uri_and_tolerates_absent_uri():
    store = InMemorySessionStore()
    session = await store.create("2025-11-25", {}, {})
    await store.add_subscription(session.session_id, "file:///a", 2)

    removed = await store.remove_subscription(session.session_id, "file:///a")
    absent_uri = await store.remove_subscription(session.session_id, "file:///a")

    assert removed is True
    assert absent_uri is True
    assert session.subscriptions == set()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_default_add_subscription_loses_concurrent_update_on_redis(redis_store: RedisSessionStore):
    """Documents why the Redis store overrides the default: get + update overwrites the whole record."""
    session = await redis_store.create("2025-11-25", {}, {})
    uris = [f"file:///{n}" for n in range(5)]

    await asyncio.gather(*(SessionStore.add_subscription(redis_store, session.session_id, u, 100) for u in uris))

    stored = await redis_store.peek(session.session_id)
    assert stored is not None
    assert len(stored.subscriptions) < len(uris)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_subscription_redis_concurrent_subscribes_keep_every_uri(redis_store: RedisSessionStore):
    session = await redis_store.create("2025-11-25", {}, {})
    uris = [f"file:///{n}" for n in range(10)]

    results = await asyncio.gather(*(redis_store.add_subscription(session.session_id, u, 100) for u in uris))

    stored = await redis_store.peek(session.session_id)
    assert stored is not None
    assert stored.subscriptions == set(uris)
    assert all(r is SubscriptionResult.ADDED for r in results)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_subscription_redis_already_subscribed_restores_lost_uri_entry(
    redis_store: RedisSessionStore, redis_client: YieldingRedis
):
    session = await redis_store.create("2025-11-25", {}, {})
    uri = "file:///a"
    await redis_store.add_subscription(session.session_id, uri)
    await redis_client.zrem(redis_store._subscriber_key(uri), session.session_id)

    result = await redis_store.add_subscription(session.session_id, uri)

    assert result is SubscriptionResult.ALREADY_SUBSCRIBED
    assert await redis_store.find_subscribers(uri) == [session.session_id]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_subscription_redis_concurrent_subscribes_never_exceed_cap(redis_store: RedisSessionStore):
    session = await redis_store.create("2025-11-25", {}, {})

    results = await asyncio.gather(
        *(redis_store.add_subscription(session.session_id, f"file:///{n}", 3) for n in range(8))
    )

    stored = await redis_store.peek(session.session_id)
    assert stored is not None
    assert len(stored.subscriptions) == 3
    assert results.count(SubscriptionResult.ADDED) == 3
    assert results.count(SubscriptionResult.LIMIT_REACHED) == 5


@pytest.mark.unit
@pytest.mark.asyncio
async def test_remove_subscription_redis_concurrent_with_subscribe_keeps_other_uris(redis_store: RedisSessionStore):
    session = await redis_store.create("2025-11-25", {}, {})
    await redis_store.add_subscription(session.session_id, "file:///old", 100)

    await asyncio.gather(
        redis_store.remove_subscription(session.session_id, "file:///old"),
        redis_store.add_subscription(session.session_id, "file:///new", 100),
    )

    stored = await redis_store.peek(session.session_id)
    assert stored is not None
    assert stored.subscriptions == {"file:///new"}
    assert await redis_store.remove_subscription("nope", "file:///x") is False
    assert await redis_store.add_subscription("nope", "file:///x", 5) is SubscriptionResult.SESSION_NOT_FOUND


@pytest.mark.unit
@pytest.mark.asyncio
async def test_remove_subscription_redis_concurrent_with_subscribe_loses_new_uri_without_compare_and_set(
    redis_store: RedisSessionStore,
):
    """Harness control: with the compare-and-set replaced by a plain write, a forced lost update shows.

    This validates the interleaving harness, not the production compare-and-set. Events fix the order
    on every Python version: both callers read the old record before either writes, the subscribe
    writes first, and the unsubscribe overwrites it, so the new URI is lost.
    """
    remover_read = asyncio.Event()
    adder_wrote = asyncio.Event()

    async def plain_set(self: RedisSessionStore, session_id: str, raw: str, record: dict) -> bool:
        is_add = "file:///new" in record["subscriptions"]
        if is_add:
            await remover_read.wait()
        else:
            remover_read.set()
            await adder_wrote.wait()
        await self._redis.set(self._session_key(session_id), json.dumps(record))  # ty: ignore[missing-attribute]
        if is_add:
            adder_wrote.set()
        return True

    session = await redis_store.create("2025-11-25", {}, {})
    await redis_store.add_subscription(session.session_id, "file:///old", 100)

    with patch.object(RedisSessionStore, "_swap_record", plain_set):
        await asyncio.wait_for(
            asyncio.gather(
                redis_store.remove_subscription(session.session_id, "file:///old"),
                redis_store.add_subscription(session.session_id, "file:///new", 100),
            ),
            timeout=5,
        )

    stored = await redis_store.peek(session.session_id)
    assert stored is not None
    assert stored.subscriptions == set()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_subscription_redis_refreshes_ttl_and_keeps_record_fields(
    redis_store: RedisSessionStore, redis_client: YieldingRedis
):
    session = await redis_store.create("2025-11-25", {"name": "c"}, {"x": [1, []]})

    await redis_store.add_subscription(session.session_id, "file:///a", 100)

    stored = await redis_store.peek(session.session_id)
    assert stored is not None
    assert stored.client_info == {"name": "c"}
    assert stored.capabilities == {"x": [1, []]}
    assert 0 < await redis_client.ttl(f"mcp:session:{session.session_id}") <= 7200


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_subscription_redis_retry_exhaustion_raises_internal_error(redis_store: RedisSessionStore):
    session = await redis_store.create("2025-11-25", {}, {})

    with (
        patch.object(RedisSessionStore, "_swap_record", return_value=False) as swap,
        pytest.raises(MCPError) as excinfo,
    ):
        await redis_store.add_subscription(session.session_id, "file:///a", 100)

    assert excinfo.value.code == -32603
    assert swap.await_count == 20
