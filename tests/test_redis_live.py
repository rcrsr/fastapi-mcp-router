"""Contract tests for the Redis-backed stores against a real Redis server.

Run with ``REDIS_URL=redis://localhost:6379/15 uv run pytest -m redis_live --no-cov``. The
database is flushed before and after every test, so point REDIS_URL at a dedicated database.
"""

import asyncio
import hashlib
import os
import re
import time
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from urllib.parse import urlparse

import pytest
import pytest_asyncio
import redis.asyncio as aioredis
from redis.asyncio.retry import Retry
from redis.backoff import NoBackoff
from redis.exceptions import ResponseError

from fastapi_mcp_router import (
    SESSION_STORE_CHECKS,
    TASK_STORE_CHECKS,
    MCPError,
    RedisSessionStore,
    RedisTaskStore,
    SessionStore,
    SessionStoreHarness,
    SubscriptionResult,
    TaskExistsError,
    TaskLimitError,
    TaskRecord,
    TaskStore,
    TaskStoreHarness,
)
from fastapi_mcp_router import tasks as tasks_module
from fastapi_mcp_router.session_store import _QUEUE_MAX
from tests.store_doubles import RecordingRedis, elapse_redis_session, expire_redis_session
from tests.test_tasks_cross_worker import CROSS_WORKER_SCENARIOS

pytestmark = pytest.mark.redis_live

TS = datetime(2026, 1, 1, tzinfo=UTC)
FLUSH_DB = 15
ACL_USER = "mcp-noscript"
ACL_PASSWORD = "pw"
LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def make_record(task_id: str, owner: str | None = "alice", lifetime: float = 3600) -> TaskRecord:
    return TaskRecord(
        task_id=task_id,
        owner=owner,
        created_at=TS,
        last_updated_at=TS,
        expires_at=tasks_module._utc_now() + timedelta(seconds=lifetime),
    )


def live_redis_url() -> str:
    """Return REDIS_URL, failing the test unless it names a loopback host and the database that tests may flush."""
    url = os.environ.get("REDIS_URL")
    if not url:
        pytest.fail("REDIS_URL is not set; point it at a dedicated Redis database, e.g. redis://localhost:6379/15")
    parsed = urlparse(url)
    if parsed.hostname not in LOOPBACK_HOSTS:
        pytest.fail(f"REDIS_URL must name a loopback host (got {parsed.hostname!r}): tests flush the database")
    db = parsed.path.lstrip("/")
    if db != str(FLUSH_DB):
        pytest.fail(f"REDIS_URL must select database {FLUSH_DB} (got {db or 'the default'!r}): tests flush it")
    return url


async def assert_every_key_has_ttl(client: aioredis.Redis, *, except_keys: frozenset[str] = frozenset()) -> None:
    keys = [key async for key in client.scan_iter(match="mcp:*") if key not in except_keys]
    assert keys
    for key in keys:
        assert await client.ttl(key) > 0, f"{key!r} has no TTL"


@pytest_asyncio.fixture(name="client")
async def client_fixture() -> AsyncGenerator[aioredis.Redis]:
    client = aioredis.from_url(live_redis_url(), decode_responses=True)
    await client.flushdb()
    yield client
    await client.flushdb()
    await client.aclose()


@pytest.fixture(name="session_store")
def session_store_fixture(client: aioredis.Redis) -> RedisSessionStore:
    return RedisSessionStore(redis_client=client, ttl_seconds=100, max_sessions=10, max_sessions_per_caller=2)


@pytest.fixture(name="task_store")
def task_store_fixture(client: aioredis.Redis) -> RedisTaskStore:
    return RedisTaskStore(redis_client=client)


@pytest_asyncio.fixture(name="noscript_client")
async def noscript_client_fixture(client: aioredis.Redis) -> AsyncGenerator[aioredis.Redis]:
    await client.execute_command("ACL", "SETUSER", ACL_USER, "on", f">{ACL_PASSWORD}", "~*", "+@all", "-@scripting")
    try:
        url = urlparse(live_redis_url())
        restricted = aioredis.Redis(
            host=url.hostname or "localhost",
            port=url.port or 6379,
            db=FLUSH_DB,
            username=ACL_USER,
            password=ACL_PASSWORD,
            decode_responses=True,
            retry=Retry(NoBackoff(), 0),
        )
        try:
            yield restricted
        finally:
            await restricted.aclose()
    finally:
        await client.execute_command("ACL", "DELUSER", ACL_USER)


# RedisSessionStore


@pytest.mark.asyncio
async def test_session_round_trip_create_get_update_delete(session_store: RedisSessionStore) -> None:
    session = await session_store.create("2025-11-25", {"name": "c"}, {"roots": {}})
    fetched = await session_store.get(session.session_id)
    assert fetched is not None
    assert fetched.client_info == {"name": "c"}
    session.owner = "alice"
    session.subscriptions.add("file:///a")
    await session_store.update(session)
    peeked = await session_store.peek(session.session_id)
    assert peeked is not None
    assert peeked.owner == "alice"
    assert peeked.subscriptions == {"file:///a"}
    assert await session_store.list_sessions() == [session.session_id]
    assert await session_store.find_subscribers("file:///a") == [session.session_id]

    await session_store.delete(session.session_id)

    assert await session_store.get(session.session_id) is None
    assert await session_store.list_sessions() == []


@pytest.mark.asyncio
async def test_session_keys_carry_ttl(client: aioredis.Redis, session_store: RedisSessionStore) -> None:
    session = await session_store.create("2025-11-25", {}, {})
    session.owner = "alice"
    await session_store.update(session)
    await session_store.enqueue_message(session.session_id, {"method": "ping"})

    await assert_every_key_has_ttl(client)
    assert 100 < await client.ttl("mcp:session-index") <= 160
    assert 0 < await client.ttl(f"mcp:session:{session.session_id}") <= 100
    assert 0 < await client.ttl(f"mcp:queue:{session.session_id}") <= 100


@pytest.mark.asyncio
async def test_session_get_refreshes_ttl_without_recreating_deleted_key(
    client: aioredis.Redis, session_store: RedisSessionStore
) -> None:
    session = await session_store.create("2025-11-25", {}, {})
    await client.expire(f"mcp:session:{session.session_id}", 5)

    await session_store.get(session.session_id)

    assert await client.ttl(f"mcp:session:{session.session_id}") > 5
    await client.delete(f"mcp:session:{session.session_id}")
    assert await session_store.get(session.session_id) is None
    assert await client.exists(f"mcp:session:{session.session_id}") == 0


@pytest.mark.asyncio
async def test_session_get_refreshes_queue_expiry(client: aioredis.Redis, session_store: RedisSessionStore) -> None:
    session = await session_store.create("2025-11-25", {}, {})
    await session_store.enqueue_message(session.session_id, {"method": "ping"})
    await client.expire(f"mcp:queue:{session.session_id}", 5)

    await session_store.get(session.session_id)

    assert await client.ttl(f"mcp:queue:{session.session_id}") > 5


@pytest.mark.asyncio
async def test_session_get_without_queue_creates_no_queue_key(
    client: aioredis.Redis, session_store: RedisSessionStore
) -> None:
    session = await session_store.create("2025-11-25", {}, {})

    assert await session_store.get(session.session_id) is not None

    assert await client.exists(f"mcp:queue:{session.session_id}") == 0


@pytest.mark.asyncio
async def test_session_enqueue_script_bounds_queue_at_cap(
    client: aioredis.Redis, session_store: RedisSessionStore
) -> None:
    session = await session_store.create("2025-11-25", {}, {})
    for i in range(_QUEUE_MAX + 5):
        await session_store.enqueue_message(session.session_id, {"n": i})

    assert await client.llen(f"mcp:queue:{session.session_id}") == _QUEUE_MAX
    drained = await session_store.dequeue_messages(session.session_id)
    assert [m["n"] for m in drained] == list(range(_QUEUE_MAX))
    assert await session_store.dequeue_messages(session.session_id) == []


@pytest.mark.asyncio
async def test_session_create_refused_at_max_sessions(client: aioredis.Redis) -> None:
    store = RedisSessionStore(redis_client=client, max_sessions=2, max_sessions_per_caller=1)
    await store.create("2025-11-25", {}, {})
    await store.create("2025-11-25", {}, {})

    with pytest.raises(MCPError) as exc_info:
        await store.create("2025-11-25", {}, {})

    assert exc_info.value.code == -32000
    assert await client.zcard("mcp:session-index") == 2


@pytest.mark.asyncio
async def test_session_per_caller_limit_refuses_and_removes_extra_binding(session_store: RedisSessionStore) -> None:
    bound = []
    for _ in range(2):
        session = await session_store.create("2025-11-25", {}, {})
        session.owner = "alice"
        await session_store.update(session)
        bound.append(session)
    extra = await session_store.create("2025-11-25", {}, {})
    extra.owner = "alice"

    with pytest.raises(MCPError) as exc_info:
        await session_store.update(extra)

    assert exc_info.value.code == -32000
    assert await session_store.peek(extra.session_id) is None
    assert await session_store.peek(bound[0].session_id) is not None
    other = await session_store.create("2025-11-25", {}, {})
    other.owner = "bob"
    await session_store.update(other)


@pytest.mark.asyncio
async def test_session_update_moves_bound_session_to_full_owner_without_refusing(
    client: aioredis.Redis, session_store: RedisSessionStore
) -> None:
    mover = await session_store.create("2025-11-25", {}, {})
    mover.owner = "alice"
    await session_store.update(mover)
    for _ in range(2):
        other = await session_store.create("2025-11-25", {}, {})
        other.owner = "bob"
        await session_store.update(other)
    owner_sets = {key: await client.zrange(key, 0, -1) async for key in client.scan_iter(match="mcp:session-owner:*")}
    assert sorted(len(ids) for ids in owner_sets.values()) == [1, 2]

    mover.owner = "bob"
    await session_store.update(mover)

    assert await session_store.peek(mover.session_id) is not None
    after = {key: await client.zrange(key, 0, -1) async for key in client.scan_iter(match="mcp:session-owner:*")}
    assert [len(ids) for ids in after.values()] == [3]
    assert mover.session_id in next(iter(after.values()))


@pytest.mark.asyncio
async def test_session_owner_index_tracks_binding_and_delete(
    client: aioredis.Redis, session_store: RedisSessionStore
) -> None:
    session = await session_store.create("2025-11-25", {}, {})
    session.owner = "alice"
    await session_store.update(session)
    owner_keys = [key async for key in client.scan_iter(match="mcp:session-owner:*")]
    assert len(owner_keys) == 1
    assert "alice" not in owner_keys[0]
    assert await client.zrange(owner_keys[0], 0, -1) == [session.session_id]

    await session_store.delete(session.session_id)

    assert await client.zcard(owner_keys[0]) == 0
    assert await client.zrange("mcp:session-index", 0, -1) == []


@pytest.mark.asyncio
async def test_session_reads_and_writes_issue_no_scan_or_mget(client: aioredis.Redis) -> None:
    recording = RecordingRedis(client)
    store = RedisSessionStore(redis_client=recording, key_prefix=f"live-{uuid.uuid4().hex}:", max_sessions=None)  # ty: ignore[invalid-argument-type]  # recording double wraps a real client

    session = await store.create("2025-11-25", {}, {})
    session.subscriptions.add("file:///a")
    await store.update(session)
    assert await store.add_subscription(session.session_id, "file:///b") is SubscriptionResult.ADDED
    assert await store.list_sessions() == [session.session_id]
    assert await store.find_subscribers("file:///b") == [session.session_id]
    assert await store.get(session.session_id) is not None
    assert await store.peek(session.session_id) is not None
    await store.enqueue_message(session.session_id, {"jsonrpc": "2.0", "method": "ping"})
    assert len(await store.dequeue_messages(session.session_id)) == 1
    assert await store.wait_for_messages(session.session_id, 0) == []
    await store.delete(session.session_id)

    assert recording.commands
    assert not {"scan", "scan_iter", "keys", "mget"} & set(recording.commands)
    assert recording.scripts
    assert not any(
        re.search(r"""call\(\s*['"](scan|keys|mget)['"]""", script, re.IGNORECASE) for script in recording.scripts
    )


@pytest.mark.asyncio
async def test_add_uri_entry_of_vanished_session_leaves_no_entry(client: aioredis.Redis) -> None:
    prefix = f"live-{uuid.uuid4().hex}:"
    store = RedisSessionStore(redis_client=client, ttl_seconds=100, key_prefix=prefix)
    session = await store.create("2025-11-25", {}, {})
    await client.delete(f"{prefix}session:{session.session_id}")
    uri_key = f"{prefix}session-subscribers:{hashlib.sha256(b'file:///a').hexdigest()}"

    await store._add_uri_entry(session.session_id, "file:///a")

    assert await client.zscore(f"{prefix}session-index", session.session_id) is None
    assert await client.zscore(uri_key, session.session_id) is None


@pytest.mark.asyncio
async def test_session_index_keys_carry_expiry_and_leave_with_delete(client: aioredis.Redis) -> None:
    prefix = f"live-{uuid.uuid4().hex}:"
    store = RedisSessionStore(redis_client=client, ttl_seconds=100, key_prefix=prefix)
    session = await store.create("2025-11-25", {}, {})
    session.subscriptions.add("file:///a")
    await store.update(session)
    uri_key = f"{prefix}session-subscribers:{hashlib.sha256(b'file:///a').hexdigest()}"

    for key in (f"{prefix}session-index", uri_key):
        assert 100 < await client.ttl(key) <= 160

    await store.delete(session.session_id)

    assert await client.zscore(f"{prefix}session-index", session.session_id) is None
    assert await client.zscore(uri_key, session.session_id) is None


@pytest.mark.asyncio
async def test_session_get_backfills_index_for_raw_written_record(client: aioredis.Redis) -> None:
    prefix = f"live-{uuid.uuid4().hex}:"
    store = RedisSessionStore(redis_client=client, ttl_seconds=100, key_prefix=prefix)
    session = await store.create("2025-11-25", {}, {})
    session.subscriptions.add("file:///a")
    await client.set(f"{prefix}session:{session.session_id}", store._serialize(session), ex=100)
    await client.delete(f"{prefix}session-index")
    assert await store.list_sessions() == []

    await store.get(session.session_id)

    assert await store.list_sessions() == [session.session_id]
    assert await store.find_subscribers("file:///a") == [session.session_id]


@pytest.mark.asyncio
async def test_session_stores_with_different_prefixes_on_one_database_stay_separate(client: aioredis.Redis) -> None:
    store_a = RedisSessionStore(
        redis_client=client, key_prefix="tenant-a:", max_sessions=2, max_sessions_per_caller=1, ttl_seconds=100
    )
    store_b = RedisSessionStore(
        redis_client=client, key_prefix="tenant-b:", max_sessions=2, max_sessions_per_caller=1, ttl_seconds=100
    )
    first_a = await store_a.create("2025-11-25", {}, {})
    first_a.owner = "alice"
    await store_a.update(first_a)
    await store_a.create("2025-11-25", {}, {})

    # Store A is at both caps; store B, on the same database, still has room and its own counts.
    first_b = await store_b.create("2025-11-25", {}, {})
    first_b.owner = "alice"
    await store_b.update(first_b)
    second_b = await store_b.create("2025-11-25", {}, {})
    second_b.owner = "alice"
    with pytest.raises(MCPError) as per_caller:
        await store_b.update(second_b)

    assert per_caller.value.code == -32000
    assert await store_a.get(first_b.session_id) is None
    assert await store_b.get(first_a.session_id) is None
    assert first_a.session_id in await store_a.list_sessions()
    assert first_b.session_id not in await store_a.list_sessions()
    assert await store_b.list_sessions() == [first_b.session_id]

    with pytest.raises(MCPError) as at_cap:
        await store_a.create("2025-11-25", {}, {})
    assert at_cap.value.code == -32000

    await store_a.delete(first_a.session_id)
    assert await store_b.get(first_b.session_id) is not None
    assert await store_b.list_sessions() == [first_b.session_id]


@pytest.mark.asyncio
async def test_task_stores_with_different_prefixes_on_one_database_stay_separate(client: aioredis.Redis) -> None:
    store_a = RedisTaskStore(redis_client=client, key_prefix="tenant-a:")
    store_b = RedisTaskStore(redis_client=client, key_prefix="tenant-b:")
    await store_a.create(make_record("a1"), max_active=1)

    # Store A's per-owner cap and ids do not bleed into store B.
    with pytest.raises(TaskLimitError):
        await store_a.create(make_record("a2"), max_active=1)
    await store_b.create(make_record("b1"), max_active=1)
    assert await store_b.get("a1") is None
    assert await store_a.get("b1") is None
    with pytest.raises(TaskLimitError):
        await store_b.create(make_record("a1"), max_active=1)
    await store_b.create(make_record("a1", owner="bob"), max_active=1)

    # Retention: store A evicts its oldest finished record without touching store B's.
    for task_id in ("f1", "f2"):
        await store_a.create(make_record(task_id, owner="carol"), max_active=1)
        current = await store_a.get(task_id)
        assert current is not None
        await store_a.update(replace(current, status="completed"))
    for task_id in ("g1", "g2"):
        await store_b.create(make_record(task_id, owner="carol"), max_active=1)
        current = await store_b.get(task_id)
        assert current is not None
        await store_b.update(replace(current, status="completed"))
    await store_a.create(make_record("f3", owner="carol"), max_active=1)

    assert await store_a.get("f1") is None
    assert await store_a.get("f2") is not None
    assert await store_b.get("g1") is not None
    assert await store_b.get("g2") is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("check", SESSION_STORE_CHECKS, ids=lambda c: c.__name__)
async def test_session_store_contract_holds_on_real_redis(
    check: Callable[[SessionStoreHarness], Awaitable[None]], client: aioredis.Redis
) -> None:
    async def make_store() -> SessionStore:
        return RedisSessionStore(redis_client=client, key_prefix=f"live-{uuid.uuid4().hex}:")

    await check(SessionStoreHarness(make_store=make_store, expire=expire_redis_session, elapse=elapse_redis_session))


@pytest.mark.asyncio
@pytest.mark.parametrize("check", TASK_STORE_CHECKS, ids=lambda c: c.__name__)
async def test_task_store_contract_holds_on_real_redis(
    check: Callable[[TaskStoreHarness], Awaitable[None]], client: aioredis.Redis
) -> None:
    async def make_store() -> TaskStore:
        return RedisTaskStore(redis_client=client, key_prefix=f"live-{uuid.uuid4().hex}:")

    await check(TaskStoreHarness(make_store=make_store))


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", CROSS_WORKER_SCENARIOS, ids=lambda s: s.__name__)
async def test_cross_worker_task_scenario_holds_on_real_redis(
    scenario: Callable[[TaskStore], Awaitable[None]], client: aioredis.Redis, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.05)

    await scenario(RedisTaskStore(redis_client=client, key_prefix=f"live-{uuid.uuid4().hex}:"))


# RedisTaskStore


@pytest.mark.asyncio
async def test_task_create_get_round_trip_starts_at_revision_zero(task_store: RedisTaskStore) -> None:
    await task_store.create(replace(make_record("t1"), revision=7), max_active=None)

    stored = await task_store.get("t1")

    assert stored is not None
    assert stored.owner == "alice"
    assert stored.status == "working"
    assert stored.revision == 0
    assert await task_store.get("missing") is None


@pytest.mark.asyncio
async def test_task_create_rejects_live_duplicate_id(task_store: RedisTaskStore) -> None:
    await task_store.create(make_record("t1"), max_active=None)

    with pytest.raises(TaskExistsError):
        await task_store.create(make_record("t1", owner="bob"), max_active=None)


@pytest.mark.asyncio
async def test_task_create_refused_at_per_owner_cap(task_store: RedisTaskStore) -> None:
    await task_store.create(make_record("t1"), max_active=2)
    await task_store.create(make_record("t2"), max_active=2)

    with pytest.raises(TaskLimitError):
        await task_store.create(make_record("t3"), max_active=2)

    assert await task_store.get("t3") is None
    await task_store.create(make_record("t4", owner="bob"), max_active=2)


@pytest.mark.asyncio
async def test_task_update_compares_revision(task_store: RedisTaskStore) -> None:
    await task_store.create(make_record("t1"), max_active=None)
    current = await task_store.get("t1")
    assert current is not None

    updated = await task_store.update(replace(current, input_requests={"k": {"method": "elicitation/create"}}))
    stale = await task_store.update(replace(current, input_responses={"k": 1}))

    assert updated is not None
    assert updated.revision == 1
    assert updated.input_requests == {"k": {"method": "elicitation/create"}}
    assert stale is None
    refreshed = await task_store.get("t1")
    assert refreshed is not None
    assert refreshed.input_responses == {}


@pytest.mark.asyncio
async def test_task_terminal_transition_is_final_and_joins_finished_list(
    client: aioredis.Redis, task_store: RedisTaskStore
) -> None:
    await task_store.create(make_record("t1"), max_active=None)
    current = await task_store.get("t1")
    assert current is not None

    done = await task_store.update(replace(current, status="completed", result={"ok": True}))

    assert done is not None
    assert done.status == "completed"
    assert done.result == {"ok": True}
    finished = [key async for key in client.scan_iter(match="mcp:task-finished:*")]
    assert len(finished) == 1
    assert await client.lrange(finished[0], 0, -1) == ["t1"]
    assert await task_store.update(replace(done, status="failed")) is None


@pytest.mark.asyncio
async def test_task_create_evicts_oldest_finished_above_twice_cap(task_store: RedisTaskStore) -> None:
    for task_id in ("t1", "t2"):
        await task_store.create(make_record(task_id), max_active=1)
        current = await task_store.get(task_id)
        assert current is not None
        await task_store.update(replace(current, status="completed"))

    await task_store.create(make_record("t3"), max_active=1)

    assert await task_store.get("t1") is None
    assert await task_store.get("t2") is not None
    assert await task_store.get("t3") is not None


@pytest.mark.asyncio
async def test_task_expired_record_is_gone_and_id_reusable(task_store: RedisTaskStore) -> None:
    await task_store.create(make_record("t1", lifetime=0.3), max_active=None)
    assert await task_store.get("t1") is not None

    deadline = time.monotonic() + 5
    while await task_store.get("t1") is not None and time.monotonic() < deadline:
        await asyncio.sleep(0.1)

    assert await task_store.get("t1") is None
    assert await task_store.update(make_record("t1")) is None
    await task_store.create(make_record("t1"), max_active=None)


@pytest.mark.asyncio
async def test_task_every_key_carries_a_ttl(client: aioredis.Redis, task_store: RedisTaskStore) -> None:
    await task_store.create(make_record("t1"), max_active=5)
    await task_store.create(make_record("t2"), max_active=5)
    current = await task_store.get("t2")
    assert current is not None
    await task_store.update(replace(current, status="completed"))

    await assert_every_key_has_ttl(client)
    assert 3600 < await client.ttl("mcp:task:t1") <= 3660


@pytest.mark.asyncio
async def test_session_concurrent_subscribes_keep_every_uri(session_store: RedisSessionStore) -> None:
    session = await session_store.create("2025-11-25", {}, {})
    uris = [f"file:///doc-{i}" for i in range(10)]

    results = await asyncio.gather(*(session_store.add_subscription(session.session_id, uri) for uri in uris))

    assert results == [SubscriptionResult.ADDED] * 10
    stored = await session_store.get(session.session_id)
    assert stored is not None
    assert stored.subscriptions == set(uris)


@pytest.mark.asyncio
async def test_session_concurrent_subscribes_enforce_cap(session_store: RedisSessionStore) -> None:
    session = await session_store.create("2025-11-25", {}, {})

    results = await asyncio.gather(
        *(session_store.add_subscription(session.session_id, f"file:///doc-{i}", 5) for i in range(10))
    )

    assert results.count(SubscriptionResult.ADDED) == 5
    assert results.count(SubscriptionResult.LIMIT_REACHED) == 5
    stored = await session_store.get(session.session_id)
    assert stored is not None
    assert len(stored.subscriptions) == 5


@pytest.mark.asyncio
async def test_session_subscribe_refreshes_ttl(client: aioredis.Redis, session_store: RedisSessionStore) -> None:
    session = await session_store.create("2025-11-25", {}, {})
    key = f"mcp:session:{session.session_id}"
    await client.expire(key, 5)

    result = await session_store.add_subscription(session.session_id, "file:///doc")

    assert result is SubscriptionResult.ADDED
    assert await client.ttl(key) > 5


# ACL denying @scripting


@pytest.mark.asyncio
async def test_session_subscribe_denied_scripting_raises_sanitized_error(noscript_client: aioredis.Redis) -> None:
    store = RedisSessionStore(redis_client=noscript_client)
    session = await store.create("2025-11-25", {}, {})

    with pytest.raises(MCPError) as exc_info:
        await store.add_subscription(session.session_id, "file:///doc")

    assert exc_info.value.code == -32603
    host = urlparse(live_redis_url()).hostname or "localhost"
    assert host not in exc_info.value.message
    assert "NOPERM" not in exc_info.value.message
    assert "Redis error updating subscriptions" in exc_info.value.message


@pytest.mark.asyncio
async def test_session_enqueue_denied_scripting_raises_sanitized_error(noscript_client: aioredis.Redis) -> None:
    store = RedisSessionStore(redis_client=noscript_client)
    session = await store.create("2025-11-25", {}, {})

    with pytest.raises(MCPError) as exc_info:
        await store.enqueue_message(session.session_id, {"method": "ping"})

    assert exc_info.value.code == -32603
    host = urlparse(live_redis_url()).hostname or "localhost"
    assert host not in exc_info.value.message
    assert "NOPERM" not in exc_info.value.message
    assert "Redis error enqueuing message" in exc_info.value.message


@pytest.mark.asyncio
async def test_task_create_denied_scripting_propagates_redis_error(noscript_client: aioredis.Redis) -> None:
    store = RedisTaskStore(redis_client=noscript_client)

    with pytest.raises(ResponseError, match="no permissions"):
        await store.create(make_record("t1"), max_active=None)
