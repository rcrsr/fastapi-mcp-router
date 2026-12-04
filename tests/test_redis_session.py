"""Contract tests for fastapi_mcp_router.session_store.RedisSessionStore.

Tests cover:
- AC-72: redis.asyncio is an optional dependency; missing redis raises on instantiation
- AC-71: RedisSessionStore passes all SessionStore contract methods
- AC-84 / EC-27: Redis connection failure raises MCPError -32603
"""

import json
import logging
from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, MagicMock, patch

import httpx2
import pytest
from fastapi import FastAPI

from fastapi_mcp_router import MCPRouter
from fastapi_mcp_router.exceptions import MCPError
from fastapi_mcp_router.session_store import RedisSessionStore, Session

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_redis_mock() -> MagicMock:
    """Build a MagicMock that mimics the redis.asyncio.Redis interface.

    All awaitable methods (set, get, expire, delete, llen, lpush, lrange)
    are AsyncMock instances. The pipeline() method returns a synchronous
    MagicMock with lrange/delete as regular mocks (they add to a pipeline,
    not awaited) and execute as an AsyncMock.
    """
    redis = MagicMock()
    redis.set = AsyncMock(return_value=True)
    redis.get = AsyncMock(return_value=None)
    redis.expire = AsyncMock(return_value=True)
    redis.delete = AsyncMock(return_value=1)
    redis.llen = AsyncMock(return_value=0)
    redis.lpush = AsyncMock(return_value=1)
    redis.lrange = AsyncMock(return_value=[])
    redis.mget = AsyncMock(return_value=[])
    redis.zadd = AsyncMock(return_value=1)
    redis.zcard = AsyncMock(return_value=0)
    redis.zremrangebyscore = AsyncMock(return_value=0)
    redis.zrem = AsyncMock(return_value=1)

    pipe = MagicMock()
    pipe.lrange = MagicMock()
    pipe.delete = MagicMock()
    pipe.set = MagicMock()
    pipe.expire = MagicMock()
    pipe.zadd = MagicMock()
    pipe.execute = AsyncMock(return_value=[[], 0])
    redis.pipeline = MagicMock(return_value=pipe)

    return redis


def _pipe(redis_mock: MagicMock) -> MagicMock:
    """Return the pipeline mock the store writes sessions through."""
    return redis_mock.pipeline.return_value


def _make_store(ttl_seconds: int = 7200, max_sessions: int | None = 10_000) -> tuple[RedisSessionStore, MagicMock]:
    """Return a (store, redis_mock) pair with redis availability patched in."""
    redis_mock = _make_redis_mock()
    with patch("fastapi_mcp_router.session_store._aioredis_runtime", new=object()):
        store = RedisSessionStore(redis_client=redis_mock, ttl_seconds=ttl_seconds, max_sessions=max_sessions)
    return store, redis_mock


def _make_session(session_id: str = "sess-abc-123") -> Session:
    """Return a minimal Session fixture for serialisation tests."""
    from datetime import UTC, datetime

    now = datetime.now(UTC)
    return Session(
        session_id=session_id,
        created_at=now,
        last_activity=now,
        protocol_version="2025-06-18",
        client_info={"name": "test-client"},
        capabilities={},
    )


def _serialize_session(store: RedisSessionStore, session: Session) -> str:
    """Expose private _serialize for test use."""
    return store._serialize(session)


# ---------------------------------------------------------------------------
# AC-72: redis is an optional dependency
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_instantiating_redis_store_without_redis_raises_runtime_error():
    """RedisSessionStore.__init__ raises RuntimeError when redis is not installed (AC-72).

    The spec states ImportError; the implementation raises RuntimeError.
    """
    redis_mock = _make_redis_mock()
    with (
        patch("fastapi_mcp_router.session_store._aioredis_runtime", new=None),
        pytest.raises(RuntimeError, match="redis-py is required"),
    ):
        RedisSessionStore(redis_client=redis_mock)


# ---------------------------------------------------------------------------
# AC-71: contract — create()
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_returns_session_with_uuid4():
    """create() returns a Session with a UUID4 session_id (AC-71)."""
    store, _ = _make_store()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={"name": "client"},
        capabilities={},
    )
    assert isinstance(session, Session)
    assert len(session.session_id) == 36
    assert session.session_id.count("-") == 4


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_stores_session_in_redis():
    """create() queues SET and EXPIRE with the correct key in one pipeline."""
    store, redis_mock = _make_store()
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={},
        capabilities={},
    )
    expected_key = f"mcp:session:{session.session_id}"
    pipe = _pipe(redis_mock)
    pipe.set.assert_called_once()
    assert pipe.set.call_args[0][0] == expected_key
    pipe.expire.assert_called_once_with(expected_key, 7200)
    pipe.execute.assert_awaited_once()
    redis_mock.set.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_serializes_protocol_version():
    """create() persists the protocol_version in the JSON blob (AC-71)."""
    store, redis_mock = _make_store()
    await store.create(
        protocol_version="2025-03-26",
        client_info={},
        capabilities={},
    )
    stored_json = _pipe(redis_mock).set.call_args[0][1]
    data = json.loads(stored_json)
    assert data["protocol_version"] == "2025-03-26"


# ---------------------------------------------------------------------------
# AC-71: contract — get()
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_returns_session_when_key_exists():
    """get() deserialises and returns the Session when Redis has the key (AC-71)."""
    store, redis_mock = _make_store()
    session = _make_session()
    redis_mock.get = AsyncMock(return_value=_serialize_session(store, session).encode())

    result = await store.get(session.session_id)

    assert result is not None
    assert result.session_id == session.session_id
    assert result.protocol_version == "2025-06-18"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_returns_none_when_key_absent():
    """get() returns None when Redis has no value for the key (AC-71)."""
    store, redis_mock = _make_store()
    redis_mock.get = AsyncMock(return_value=None)

    result = await store.get("nonexistent-session-id")

    assert result is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_refreshes_last_activity_in_redis():
    """get() re-persists the session with updated last_activity (AC-71)."""
    store, redis_mock = _make_store()
    session = _make_session()
    redis_mock.get = AsyncMock(return_value=_serialize_session(store, session).encode())

    await store.get(session.session_id)

    pipe = _pipe(redis_mock)
    assert pipe.set.call_count == 1
    assert pipe.expire.call_count == 1
    assert pipe.execute.await_count == 1


# ---------------------------------------------------------------------------
# AC-71: contract — update()
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_calls_set_and_expire():
    """update() persists the session JSON and refreshes the TTL (AC-71)."""
    store, redis_mock = _make_store()
    session = _make_session()

    await store.update(session)

    expected_key = f"mcp:session:{session.session_id}"
    pipe = _pipe(redis_mock)
    pipe.set.assert_called_once()
    assert pipe.set.call_args[0][0] == expected_key
    pipe.expire.assert_called_once_with(expected_key, 7200)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_serializes_changed_field():
    """update() persists mutations to a session field (AC-71)."""
    store, redis_mock = _make_store()
    session = _make_session()
    session.protocol_version = "2025-03-26"

    await store.update(session)

    stored_json = _pipe(redis_mock).set.call_args[0][1]
    data = json.loads(stored_json)
    assert data["protocol_version"] == "2025-03-26"


# ---------------------------------------------------------------------------
# AC-71: contract — delete()
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_calls_redis_delete_with_both_keys():
    """delete() removes both session key and queue key from Redis (AC-71)."""
    store, redis_mock = _make_store()
    session_id = "sess-delete-me"

    await store.delete(session_id)

    redis_mock.delete.assert_called_once_with(
        f"mcp:session:{session_id}",
        f"mcp:queue:{session_id}",
    )


# ---------------------------------------------------------------------------
# AC-71: contract — enqueue_message()
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_enqueue_message_calls_lpush_when_queue_not_full():
    """enqueue_message() calls lpush when queue length is below 1000 (AC-71)."""
    store, redis_mock = _make_store()
    redis_mock.llen = AsyncMock(return_value=0)

    message = {"method": "ping"}
    await store.enqueue_message("sess-1", message)

    redis_mock.lpush.assert_called_once_with("mcp:queue:sess-1", json.dumps(message))
    redis_mock.expire.assert_called_once_with("mcp:queue:sess-1", 7200)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_enqueue_message_drops_when_queue_at_1000():
    """enqueue_message() silently drops the message when queue holds 1000 items (AC-71)."""
    store, redis_mock = _make_store()
    redis_mock.llen = AsyncMock(return_value=1000)

    await store.enqueue_message("sess-1", {"method": "ping"})

    redis_mock.lpush.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_enqueue_message_checks_length_before_push():
    """enqueue_message() reads llen before deciding to lpush (AC-71)."""
    store, redis_mock = _make_store()
    redis_mock.llen = AsyncMock(return_value=999)

    await store.enqueue_message("sess-1", {"method": "ping"})

    redis_mock.llen.assert_called_once_with("mcp:queue:sess-1")
    redis_mock.lpush.assert_called_once()


# ---------------------------------------------------------------------------
# AC-71: contract — dequeue_messages()
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_dequeue_messages_uses_pipeline():
    """dequeue_messages() calls pipeline() for atomic LRANGE+DEL (AC-71)."""
    store, redis_mock = _make_store()
    pipe = redis_mock.pipeline.return_value
    pipe.execute = AsyncMock(return_value=[[], 0])

    await store.dequeue_messages("sess-1")

    redis_mock.pipeline.assert_called_once()
    pipe.lrange.assert_called_once_with("mcp:queue:sess-1", 0, -1)
    pipe.delete.assert_called_once_with("mcp:queue:sess-1")
    pipe.execute.assert_called_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_dequeue_messages_returns_empty_list_for_empty_queue():
    """dequeue_messages() returns [] when the Redis list is empty (AC-71)."""
    store, redis_mock = _make_store()
    pipe = redis_mock.pipeline.return_value
    pipe.execute = AsyncMock(return_value=[[], 0])

    result = await store.dequeue_messages("sess-1")

    assert result == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_dequeue_messages_deserializes_messages():
    """dequeue_messages() JSON-decodes each item from the Redis list (AC-71).

    Redis LPUSH prepends, so LRANGE returns items in LIFO order.
    The implementation calls reverse() before parsing to restore FIFO order.
    """
    store, redis_mock = _make_store()
    msg1 = {"method": "ping"}
    msg2 = {"method": "pong"}
    # LPUSH prepends: msg2 was pushed after msg1, so LRANGE returns [msg2_raw, msg1_raw]
    raw = [json.dumps(msg2).encode(), json.dumps(msg1).encode()]
    pipe = redis_mock.pipeline.return_value
    pipe.execute = AsyncMock(return_value=[raw, 1])

    result = await store.dequeue_messages("sess-1")

    # After reverse(), FIFO order is restored: [msg1, msg2]
    assert result == [msg1, msg2]


# ---------------------------------------------------------------------------
# AC-84 / EC-27: Redis connection failure → MCPError -32603
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_dequeue_messages_retries_on_transient_failure():
    """dequeue_messages() retries once on transient error and returns messages on success."""
    store, redis_mock = _make_store()
    pipe = redis_mock.pipeline.return_value
    pipe.execute = AsyncMock(
        side_effect=[
            ConnectionError("transient"),
            [
                [json.dumps({"method": "ping"}).encode()],
                1,
            ],
        ]
    )

    with patch("fastapi_mcp_router.session_store.asyncio.sleep", new_callable=AsyncMock) as mock_sleep:
        result = await store.dequeue_messages("sess-1")

    assert result == [{"method": "ping"}]
    assert pipe.execute.call_count == 2
    mock_sleep.assert_awaited_once_with(0.5)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_dequeue_messages_redis_failure_raises_mcp_error():
    """dequeue_messages() raises MCPError -32603 after retry exhaustion (AC-84/EC-27)."""
    store, redis_mock = _make_store()
    pipe = redis_mock.pipeline.return_value
    pipe.execute = AsyncMock(side_effect=ConnectionError("Redis unavailable"))

    with (
        patch("fastapi_mcp_router.session_store.asyncio.sleep", new_callable=AsyncMock) as mock_sleep,
        pytest.raises(MCPError) as exc_info,
    ):
        await store.dequeue_messages("sess-1")

    assert exc_info.value.code == -32603
    assert pipe.execute.call_count == 2
    mock_sleep.assert_awaited_once_with(0.5)


# ---------------------------------------------------------------------------
# list_sessions() / find_subscribers() — SCAN-based key enumeration
# ---------------------------------------------------------------------------


def _make_scan_iter(keys: list[str]):
    """Build an async generator matching redis.asyncio scan_iter's signature."""

    async def scan_iter(match: str | None = None):
        for key in keys:
            yield key

    return scan_iter


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_sessions_returns_ids_from_scan():
    """list_sessions() strips the key prefix from each SCAN-matched key."""
    store, redis_mock = _make_store()
    redis_mock.scan_iter = _make_scan_iter(["mcp:session:aaa", "mcp:session:bbb"])

    ids = await store.list_sessions()

    assert set(ids) == {"aaa", "bbb"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_find_subscribers_returns_only_matching_sessions():
    """find_subscribers(uri) batch-reads scanned sessions via MGET and filters by subscriptions."""
    store, redis_mock = _make_store()
    subscribed = _make_session("sess-sub")
    subscribed.subscriptions.add("file:///a.txt")
    other = _make_session("sess-other")
    other.subscriptions.add("file:///b.txt")
    redis_mock.scan_iter = _make_scan_iter(["mcp:session:sess-sub", "mcp:session:sess-other"])
    redis_mock.mget = AsyncMock(
        return_value=[
            _serialize_session(store, subscribed),
            _serialize_session(store, other),
        ]
    )

    ids = await store.find_subscribers("file:///a.txt")

    assert ids == ["sess-sub"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_find_subscribers_returns_empty_list_when_no_matches():
    """find_subscribers(uri) returns [] when no scanned session subscribes to uri."""
    store, redis_mock = _make_store()
    redis_mock.scan_iter = _make_scan_iter([])

    ids = await store.find_subscribers("file:///nonexistent.txt")

    assert ids == []
    redis_mock.mget.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_find_subscribers_batches_reads_with_single_mget_call():
    """find_subscribers(uri) issues exactly one MGET round-trip regardless of matched key count.

    This is the batching regression guard: a per-key GET loop would call
    redis.get() once per scanned key; the batched implementation must call
    redis.mget() exactly once, with zero calls to redis.get().
    """
    store, redis_mock = _make_store()
    subscribed = _make_session("sess-sub")
    subscribed.subscriptions.add("file:///a.txt")
    other = _make_session("sess-other")
    third = _make_session("sess-third")
    redis_mock.scan_iter = _make_scan_iter(["mcp:session:sess-sub", "mcp:session:sess-other", "mcp:session:sess-third"])
    redis_mock.mget = AsyncMock(
        return_value=[
            _serialize_session(store, subscribed),
            _serialize_session(store, other),
            _serialize_session(store, third),
        ]
    )

    ids = await store.find_subscribers("file:///a.txt")

    assert ids == ["sess-sub"]
    redis_mock.mget.assert_called_once_with(
        ["mcp:session:sess-sub", "mcp:session:sess-other", "mcp:session:sess-third"]
    )
    redis_mock.get.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_find_subscribers_skips_key_that_expires_between_scan_and_mget():
    """A key present in SCAN but expired by the time MGET runs yields None and is skipped.

    MGET returns None for any key that no longer exists, matching Redis's
    documented behavior for missing keys in a bulk read.
    """
    store, redis_mock = _make_store()
    subscribed = _make_session("sess-sub")
    subscribed.subscriptions.add("file:///a.txt")
    redis_mock.scan_iter = _make_scan_iter(["mcp:session:sess-sub", "mcp:session:sess-expired"])
    redis_mock.mget = AsyncMock(return_value=[_serialize_session(store, subscribed), None])

    ids = await store.find_subscribers("file:///a.txt")

    assert ids == ["sess-sub"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_find_subscribers_batches_mget_when_key_count_exceeds_chunk_size():
    """find_subscribers(uri) issues one MGET per chunk instead of a single
    MGET spanning the entire keyspace, bounding peak memory during a scan
    over more sessions than fit in one chunk."""
    from fastapi_mcp_router.session_store import _SCAN_MGET_CHUNK_SIZE

    store, redis_mock = _make_store()
    subscribed = _make_session("sess-sub")
    subscribed.subscriptions.add("file:///a.txt")
    other = _make_session("sess-other")

    key_count = _SCAN_MGET_CHUNK_SIZE + 1
    keys = [f"mcp:session:sess-{i}" for i in range(key_count - 1)] + ["mcp:session:sess-sub"]
    redis_mock.scan_iter = _make_scan_iter(keys)

    async def fake_mget(batch_keys: list[str]) -> list[str | None]:
        return [
            _serialize_session(store, subscribed) if k == "mcp:session:sess-sub" else _serialize_session(store, other)
            for k in batch_keys
        ]

    redis_mock.mget = AsyncMock(side_effect=fake_mget)

    ids = await store.find_subscribers("file:///a.txt")

    assert ids == ["sess-sub"]
    assert redis_mock.mget.call_count == 2
    first_call_keys, second_call_keys = (call.args[0] for call in redis_mock.mget.call_args_list)
    assert len(first_call_keys) == _SCAN_MGET_CHUNK_SIZE
    assert len(second_call_keys) == 1


_REDIS_HOST_ERROR = "Error 111 connecting to redis-prod.internal:6379."
_FAILURE_OPERATIONS = [
    "create",
    "get_fetch",
    "get_activity_update",
    "peek",
    "update",
    "delete",
    "enqueue",
    "dequeue_exhausted",
    "dequeue_non_transient",
    "list_sessions",
    "find_subscribers",
]


def _arrange_failure(
    operation: str, store: RedisSessionStore, redis_mock: MagicMock
) -> tuple[Callable[[], Awaitable[object]], Exception]:
    """Make the Redis mock fail for one store operation.

    Returns the call under test and the exception instance the mock raises.
    """
    failure = ConnectionError(_REDIS_HOST_ERROR)
    session = _make_session()
    serialized = store._serialize(session)

    async def failing_scan_iter(match: str | None = None):
        raise failure
        yield  # pragma: no cover - unreachable, satisfies generator syntax

    match operation:
        case "create":
            _pipe(redis_mock).execute = AsyncMock(side_effect=failure)
            return (lambda: store.create("2025-06-18", {}, {})), failure
        case "get_fetch":
            redis_mock.get = AsyncMock(side_effect=failure)
            return (lambda: store.get("sess-1")), failure
        case "get_activity_update":
            redis_mock.get = AsyncMock(return_value=serialized)
            _pipe(redis_mock).execute = AsyncMock(side_effect=failure)
            return (lambda: store.get(session.session_id)), failure
        case "peek":
            redis_mock.get = AsyncMock(side_effect=failure)
            return (lambda: store.peek("sess-1")), failure
        case "update":
            _pipe(redis_mock).execute = AsyncMock(side_effect=failure)
            return (lambda: store.update(session)), failure
        case "delete":
            redis_mock.delete = AsyncMock(side_effect=failure)
            return (lambda: store.delete("sess-1")), failure
        case "enqueue":
            redis_mock.llen = AsyncMock(side_effect=failure)
            return (lambda: store.enqueue_message("sess-1", {"method": "ping"})), failure
        case "dequeue_exhausted":
            redis_mock.pipeline.return_value.execute = AsyncMock(side_effect=failure)
            return (lambda: store.dequeue_messages("sess-1")), failure
        case "dequeue_non_transient":
            failure = ValueError(_REDIS_HOST_ERROR)
            redis_mock.pipeline.return_value.execute = AsyncMock(side_effect=failure)
            return (lambda: store.dequeue_messages("sess-1")), failure
        case "list_sessions":
            redis_mock.scan_iter = failing_scan_iter
            return (lambda: store.list_sessions()), failure
        case "find_subscribers":
            redis_mock.scan_iter = _make_scan_iter(["mcp:session:sess-1"])
            redis_mock.mget = AsyncMock(side_effect=failure)
            return (lambda: store.find_subscribers("file:///a.txt")), failure
    raise AssertionError(operation)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("operation", _FAILURE_OPERATIONS)
async def test_redis_failure_raises_sanitized_mcp_error_and_logs(operation: str, caplog: pytest.LogCaptureFixture):
    """Each store operation maps a Redis failure to a host-free MCPError -32603 and logs the cause."""
    store, redis_mock = _make_store()
    call, failure = _arrange_failure(operation, store, redis_mock)

    with (
        caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.session"),
        patch("fastapi_mcp_router.session_store.asyncio.sleep", new_callable=AsyncMock),
        pytest.raises(MCPError) as exc_info,
    ):
        await call()

    error = exc_info.value
    assert error.code == -32603
    assert error.message.startswith("Redis error ")
    assert "redis-prod.internal" not in error.message
    assert error.__cause__ is failure
    assert any(
        record.name == "fastapi_mcp_router.session" and record.levelno == logging.ERROR and record.exc_info
        for record in caplog.records
    )
    assert all("sess-1" not in record.getMessage() for record in caplog.records if record.levelno == logging.ERROR)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_redis_failure_response_hides_redis_host():
    """A failing Redis store surfaces a JSON-RPC error without the Redis host."""
    redis_mock = _make_redis_mock()
    _pipe(redis_mock).execute = AsyncMock(side_effect=ConnectionError(_REDIS_HOST_ERROR))
    with patch("fastapi_mcp_router.session_store._aioredis_runtime", new=object()):
        store = RedisSessionStore(redis_client=redis_mock)
    app = FastAPI()
    app.include_router(MCPRouter(session_store=store), prefix="/mcp")

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        response = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": "2025-06-18",
                    "capabilities": {},
                    "clientInfo": {"name": "c", "version": "1"},
                },
            },
            headers={"Accept": "application/json, text/event-stream", "X-API-Key": "test-key"},
        )

    error = response.json()["error"]
    assert error["code"] == -32603
    assert "redis-prod.internal" not in error["message"]


# ---------------------------------------------------------------------------
# Session owner persistence
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_deserialize_record_without_owner_gives_none():
    """_deserialize loads records lacking the owner key with owner None."""
    store, _ = _make_store()
    data = json.loads(store._serialize(_make_session()))
    del data["owner"]

    session = store._deserialize(json.dumps(data))

    assert session.owner is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_resaves_session_with_owner_kept():
    """get() re-persists the session without erasing its owner."""
    store, redis_mock = _make_store()
    session = _make_session()
    session.owner = "x"
    redis_mock.get = AsyncMock(return_value=store._serialize(session).encode())

    loaded = await store.get(session.session_id)

    assert loaded is not None
    assert loaded.owner == "x"
    assert json.loads(_pipe(redis_mock).set.call_args[0][1])["owner"] == "x"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_saves_owner():
    """update() persists the session owner."""
    store, redis_mock = _make_store()
    session = _make_session()
    session.owner = "x"

    await store.update(session)

    assert json.loads(_pipe(redis_mock).set.call_args[0][1])["owner"] == "x"


# ---------------------------------------------------------------------------
# max_sessions cap via sorted-set index
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_at_cap_raises_too_many_sessions_without_set():
    store, redis_mock = _make_store(max_sessions=2)
    redis_mock.zcard.return_value = 2

    with pytest.raises(MCPError) as exc_info:
        await store.create("2025-06-18", {}, {})

    assert exc_info.value.code == -32000
    assert exc_info.value.message == "Too many active sessions"
    _pipe(redis_mock).execute.assert_not_awaited()
    _pipe(redis_mock).zadd.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_below_cap_prunes_counts_sets_then_indexes_with_ttl_score():
    store, redis_mock = _make_store(ttl_seconds=100, max_sessions=2)
    order: list[str] = []
    redis_mock.zremrangebyscore.side_effect = lambda *a, **k: order.append("zremrangebyscore")
    for name in ("set", "expire", "zadd"):
        getattr(_pipe(redis_mock), name).side_effect = lambda *a, _n=name, **k: order.append(_n)
    _pipe(redis_mock).execute.side_effect = lambda *a, **k: order.append("execute")

    async def _zcard(*args: object) -> int:
        order.append("zcard")
        return 1

    redis_mock.zcard.side_effect = _zcard

    with patch("fastapi_mcp_router.session_store.time.time", return_value=1000.0):
        session = await store.create("2025-06-18", {}, {})

    assert order == ["zremrangebyscore", "zcard", "set", "expire", "zadd", "execute"]
    index_key = _pipe(redis_mock).zadd.call_args.args[0]
    assert redis_mock.zremrangebyscore.await_args.args == (index_key, "-inf", 1000.0)
    assert _pipe(redis_mock).zadd.call_args.args == (index_key, {session.session_id: 1100.0})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_without_cap_makes_no_index_calls():
    store, redis_mock = _make_store(max_sessions=None)

    await store.create("2025-06-18", {}, {})

    _pipe(redis_mock).zadd.assert_not_called()
    redis_mock.zcard.assert_not_awaited()
    redis_mock.zremrangebyscore.assert_not_awaited()
    redis_mock.zrem.assert_not_awaited()


def _make_old_serialized_session(store: RedisSessionStore) -> tuple[Session, str]:
    """Return a session created long ago and its serialized form."""
    session = _make_session()
    session.created_at = session.created_at.replace(year=2020)
    return session, store._serialize(session)


def _record_call_order(redis_mock: MagicMock, names: tuple[str, ...]) -> list[str]:
    order: list[str] = []
    for name in names:
        getattr(_pipe(redis_mock), name).side_effect = lambda *a, _n=name, **k: order.append(_n)
    return order


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_rescores_index_after_expire_at_patched_time():
    store, redis_mock = _make_store(ttl_seconds=100, max_sessions=2)
    session, serialized = _make_old_serialized_session(store)
    redis_mock.get.return_value = serialized
    order = _record_call_order(redis_mock, ("set", "expire", "zadd"))

    with patch("fastapi_mcp_router.session_store.time.time", return_value=2000.0):
        await store.get(session.session_id)

    index_key = store._index_key()
    _pipe(redis_mock).zadd.assert_called_once_with(index_key, {session.session_id: 2100.0})
    assert order.index("expire") < order.index("zadd")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_rescores_index_after_expire_at_patched_time():
    store, redis_mock = _make_store(ttl_seconds=100, max_sessions=2)
    session, _ = _make_old_serialized_session(store)
    order = _record_call_order(redis_mock, ("set", "expire", "zadd"))

    with patch("fastapi_mcp_router.session_store.time.time", return_value=2000.0):
        await store.update(session)

    _pipe(redis_mock).zadd.assert_called_once_with(store._index_key(), {session.session_id: 2100.0})
    assert order.index("expire") < order.index("zadd")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_and_update_without_cap_make_no_index_calls():
    store, redis_mock = _make_store(max_sessions=None)
    session, serialized = _make_old_serialized_session(store)
    redis_mock.get.return_value = serialized

    await store.get(session.session_id)
    await store.update(session)

    _pipe(redis_mock).zadd.assert_not_called()
    redis_mock.zcard.assert_not_awaited()
    redis_mock.zremrangebyscore.assert_not_awaited()
    redis_mock.zrem.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_absent_session_never_rescores_index():
    store, redis_mock = _make_store(max_sessions=2)
    redis_mock.get.return_value = None

    assert await store.get("missing") is None

    _pipe(redis_mock).zadd.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_removes_session_from_index():
    store, redis_mock = _make_store()

    await store.delete("abc")

    assert redis_mock.zrem.await_args.args[1] == "abc"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_without_cap_makes_no_index_calls():
    store, redis_mock = _make_store(max_sessions=None)

    await store.delete("abc")

    redis_mock.zrem.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_wraps_index_failure_as_sanitized_redis_error():
    store, redis_mock = _make_store()
    redis_mock.zcard.side_effect = ConnectionError("redis://10.0.0.5:6379 down")

    with pytest.raises(MCPError) as exc_info:
        await store.create("2025-06-18", {}, {})

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Redis error creating session"
    _pipe(redis_mock).execute.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.parametrize("bad", [0, -1, True, "5", 1.5])
def test_init_rejects_invalid_max_sessions(bad: object):
    with (
        patch("fastapi_mcp_router.session_store._aioredis_runtime", new=object()),
        pytest.raises(ValueError, match=r"RedisSessionStore\.max_sessions must be a positive int or None\."),
    ):
        RedisSessionStore(redis_client=_make_redis_mock(), max_sessions=bad)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]


@pytest.mark.unit
def test_session_index_key_is_outside_scan_namespace():
    store, _ = _make_store()

    assert not store._index_key().startswith("mcp:session:")
