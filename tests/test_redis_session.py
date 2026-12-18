"""Unit tests for RedisSessionStore; guarantee checks are in tests/test_store_contract.py.

Tests cover:
- AC-72: redis.asyncio is an optional dependency; missing redis raises on instantiation
- AC-71: RedisSessionStore passes all SessionStore contract methods
- AC-84 / EC-27: Redis connection failure raises MCPError -32603
"""

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, call, patch

import fakeredis
import httpx2
import pytest
from fastapi import FastAPI

from fastapi_mcp_router import InMemorySessionStore, MCPRouter, SessionConfig
from fastapi_mcp_router.exceptions import MCPError
from fastapi_mcp_router.redis_keys import RedisPipeline
from fastapi_mcp_router.redis_session_store import RedisSessionStore, _stored_owner, _UnreadableOwner
from fastapi_mcp_router.session_store import _QUEUE_MAX, _UNSET, Session, SubscriptionResult
from tests.store_doubles import RecordingRedis, YieldingRedis, all_keys, expire_redis_session

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_redis_mock() -> MagicMock:
    """Build a MagicMock that mimics the redis.asyncio.Redis interface.

    Three groups of mocks:
    - Awaited client methods the store calls: get, delete, eval, zcount,
      zrangebyscore, zremrangebyscore, zrem.
    - Pipeline methods: pipeline() returns a synchronous MagicMock whose
      methods only queue commands (not awaited); execute is the AsyncMock.
    - Guard-only AsyncMocks: set, expire, llen, lpush. The store must not call
      them; tests assert they stay uncalled as provenance checks that the store
      sends no direct SET/EXPIRE and no old LLEN/LPUSH path.
    """
    redis = MagicMock()
    redis.set = AsyncMock(return_value=True)
    redis.get = AsyncMock(return_value=None)
    redis.expire = AsyncMock(return_value=True)
    redis.delete = AsyncMock(return_value=1)
    redis.llen = AsyncMock(return_value=0)
    redis.lpush = AsyncMock(return_value=1)
    redis.eval = AsyncMock(return_value=1)
    redis.zcount = AsyncMock(return_value=0)
    redis.zrangebyscore = AsyncMock(return_value=[])
    redis.zremrangebyscore = AsyncMock(return_value=0)
    redis.zrem = AsyncMock(return_value=1)

    pipe = MagicMock()
    pipe.lrange = MagicMock()
    pipe.delete = MagicMock()
    pipe.set = MagicMock()
    pipe.eval = MagicMock()
    pipe.expire = MagicMock()
    pipe.zadd = MagicMock()
    pipe.zremrangebyscore = MagicMock()
    pipe.zcard = MagicMock()
    pipe.exists = MagicMock()
    pipe.get = MagicMock()
    pipe.zrem = MagicMock()
    pipe.execute = AsyncMock(return_value=[True, 1, True, 1, True])
    redis.pipeline = MagicMock(return_value=pipe)

    return redis


def _pipe(redis_mock: MagicMock) -> MagicMock:
    """Return the pipeline mock the store writes sessions through."""
    return redis_mock.pipeline.return_value


def _make_store(
    ttl_seconds: int = 7200,
    max_sessions: int | None = 10_000,
    max_sessions_per_caller: object = _UNSET,
) -> tuple[RedisSessionStore, MagicMock]:
    """Return a (store, redis_mock) pair with redis availability patched in."""
    redis_mock = _make_redis_mock()
    kwargs: dict[str, object] = {}
    if max_sessions_per_caller is not _UNSET:
        kwargs["max_sessions_per_caller"] = max_sessions_per_caller
    with patch("fastapi_mcp_router.redis_session_store._aioredis_runtime", new=object()):
        store = RedisSessionStore(redis_client=redis_mock, ttl_seconds=ttl_seconds, max_sessions=max_sessions, **kwargs)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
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
        patch("fastapi_mcp_router.redis_session_store._aioredis_runtime", new=None),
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
async def test_create_uses_ttl_assigned_after_construction():
    """create() reads the public ttl_seconds attribute, so a post-construction assignment applies."""
    store, redis_mock = _make_store()
    store.ttl_seconds = 60
    await store.create(protocol_version="2025-06-18", client_info={}, capabilities={})
    assert _pipe(redis_mock).set.call_args.kwargs == {"ex": 60}


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [0, None, True])
async def test_create_rejects_invalid_ttl_assigned_after_construction(bad: int | None):
    """Reassigning ttl_seconds to a bad value fails on the next read; create() wraps it in MCPError."""
    store, _ = _make_store()
    store.ttl_seconds = bad
    with pytest.raises(MCPError) as exc_info:
        await store.create(protocol_version="2025-06-18", client_info={}, capabilities={})
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert "RedisSessionStore.ttl_seconds must be a positive int." in str(exc_info.value.__cause__)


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
    assert pipe.set.call_args.kwargs == {"ex": 7200}
    assert not call_args_has(pipe.expire.call_args_list, (expected_key, 7200))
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
async def test_get_never_rewrites_session():
    """get() refreshes the TTL with EXPIRE and never rewrites the stored value."""
    store, redis_mock = _make_store(max_sessions_per_caller=None)
    session = _make_session()
    redis_mock.get = AsyncMock(return_value=_serialize_session(store, session).encode())

    result = await store.get(session.session_id)

    pipe = _pipe(redis_mock)
    pipe.set.assert_not_called()
    pipe.expire.assert_any_call(f"mcp:session:{session.session_id}", 7200)
    assert pipe.execute.await_count == 1
    assert result is not None
    assert abs((datetime.now(UTC) - result.last_activity).total_seconds()) < 5


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_refreshes_queue_expiry_in_touch_pipeline():
    """get() queues the message queue's EXPIRE in the same single pipeline as the session EXPIRE."""
    store, redis_mock = _make_store(max_sessions_per_caller=None)
    session = _make_session()
    redis_mock.get = AsyncMock(return_value=_serialize_session(store, session).encode())

    await store.get(session.session_id)

    pipe = _pipe(redis_mock)
    assert pipe.expire.call_args_list[1].args == (f"mcp:queue:{session.session_id}", 7200)
    assert pipe.execute.await_count == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_restores_shortened_queue_expiry_in_redis_semantics():
    """get() lifts a queue that is about to expire back to the full lifetime."""
    redis_client = fakeredis.FakeAsyncRedis(decode_responses=True)
    with patch("fastapi_mcp_router.redis_session_store._aioredis_runtime", new=object()):
        store = RedisSessionStore(redis_client=redis_client, ttl_seconds=7200)
    session = await store.create("2025-11-25", {}, {})
    await store.enqueue_message(session.session_id, {"method": "ping"})
    queue_key = f"mcp:queue:{session.session_id}"
    await redis_client.expire(queue_key, 5)

    assert await store.get(session.session_id) is not None

    assert await redis_client.ttl(queue_key) > 7000


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_without_queue_creates_no_queue_key():
    """get() on a session that never queued a message returns it and leaves no queue key behind."""
    redis_client = fakeredis.FakeAsyncRedis(decode_responses=True)
    with patch("fastapi_mcp_router.redis_session_store._aioredis_runtime", new=object()):
        store = RedisSessionStore(redis_client=redis_client, ttl_seconds=7200)
    session = await store.create("2025-11-25", {}, {})

    loaded = await store.get(session.session_id)

    assert loaded is not None
    assert await redis_client.exists(f"mcp:queue:{session.session_id}") == 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_after_concurrent_delete_returns_none_without_resurrecting():
    """When EXPIRE reports the key gone, get() removes index and owner entries and returns None."""
    store, redis_mock = _make_store()
    session = _owned_session("alice", "sid-gone")
    redis_mock.get = AsyncMock(return_value=store._serialize(session).encode())
    pipe = _pipe(redis_mock)
    pipe.execute.side_effect = [[0, 1, 1, True], [1, 1]]

    result = await store.get("sid-gone")

    assert result is None
    pipe.set.assert_not_called()
    redis_mock.set.assert_not_awaited()
    zrems = {c.args for c in pipe.zrem.call_args_list}
    assert (store._index_key(), "sid-gone") in zrems
    assert (_owner_key("alice"), "sid-gone") in zrems


# ---------------------------------------------------------------------------
# AC-71: contract — update()
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_calls_set_with_ex():
    """update() persists the session JSON with the TTL in one Lua SET that returns the replaced record."""
    store, redis_mock = _make_store(max_sessions_per_caller=None)
    session = _make_session()

    await store.update(session)

    expected_key = f"mcp:session:{session.session_id}"
    pipe = _pipe(redis_mock)
    pipe.set.assert_not_called()
    pipe.eval.assert_called_once()
    assert pipe.eval.call_args[0][1:3] == (1, expected_key)
    assert pipe.eval.call_args[0][4] == 7200
    assert not call_args_has(pipe.expire.call_args_list, (expected_key, 7200))


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_serializes_changed_field():
    """update() persists mutations to a session field (AC-71)."""
    store, redis_mock = _make_store(max_sessions_per_caller=None)
    session = _make_session()
    session.protocol_version = "2025-03-26"

    await store.update(session)

    stored_json = _pipe(redis_mock).eval.call_args[0][3]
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

    _pipe(redis_mock).delete.assert_called_once_with(
        f"mcp:session:{session_id}",
        f"mcp:queue:{session_id}",
    )


# ---------------------------------------------------------------------------
# AC-71: contract — enqueue_message()
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_enqueue_message_runs_one_capped_push_script():
    """enqueue_message() issues one EVAL on the queue key and no separate commands."""
    store, redis_mock = _make_store()

    message = {"method": "ping"}
    await store.enqueue_message("sess-1", message)

    redis_mock.eval.assert_awaited_once()
    args = redis_mock.eval.await_args.args
    assert isinstance(args[0], str)
    assert args[1:] == (1, "mcp:queue:sess-1", json.dumps(message), 1000, 7200)
    redis_mock.llen.assert_not_called()
    redis_mock.lpush.assert_not_called()
    redis_mock.expire.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_enqueue_message_script_caps_queue_in_redis_semantics(caplog: pytest.LogCaptureFixture):
    """Running the capped-push script on a Lua-capable Redis keeps 1,000 messages and reports the drop."""
    redis_client = fakeredis.FakeAsyncRedis(decode_responses=True)
    with patch("fastapi_mcp_router.redis_session_store._aioredis_runtime", new=object()):
        store = RedisSessionStore(redis_client=redis_client, ttl_seconds=7200)

    for index in range(_QUEUE_MAX):
        await store.enqueue_message("sess-1", {"n": index})
    with caplog.at_level(logging.WARNING, logger="fastapi_mcp_router.session"):
        await store.enqueue_message("sess-1", {"n": _QUEUE_MAX})

    assert await redis_client.llen("mcp:queue:sess-1") == _QUEUE_MAX
    assert "Message queue full" in caplog.text
    assert 0 < await redis_client.ttl("mcp:queue:sess-1") <= 7200


@pytest.mark.unit
@pytest.mark.asyncio
async def test_enqueue_message_script_guards_push_and_expire_with_call_argv():
    """The capped-push script text is pinned together with the eval argument order.

    Exact line equality pins: strict ``<`` against the cap, ARGV indexes bound
    to the call's argument order (message, cap, ttl), EXPIRE inside the guard,
    LPUSH only inside the guard, 1 returned when pushed and 0 when dropped, and
    only key KEYS[1] touched.
    """
    store, redis_mock = _make_store()
    message = {"method": "ping"}

    await store.enqueue_message("sess-1", message)

    script, numkeys, *rest = redis_mock.eval.await_args.args
    assert numkeys == 1
    assert rest[:1] == ["mcp:queue:sess-1"]
    argv = rest[1:]
    assert len(set(argv)) == len(argv)
    msg_arg = f"ARGV[{argv.index(json.dumps(message)) + 1}]"
    cap_arg = f"ARGV[{argv.index(_QUEUE_MAX) + 1}]"
    ttl_arg = f"ARGV[{argv.index(7200) + 1}]"
    lines = [" ".join(line.split()) for line in script.splitlines() if line.strip()]
    assert lines == [
        f"if redis.call('LLEN', KEYS[1]) < tonumber({cap_arg}) then",
        f"redis.call('LPUSH', KEYS[1], {msg_arg})",
        f"redis.call('EXPIRE', KEYS[1], tonumber({ttl_arg}))",
        "return 1",
        "end",
        "return 0",
    ]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_enqueue_message_logs_drop_when_script_refuses(caplog: pytest.LogCaptureFixture):
    """enqueue_message() logs the drop and issues nothing further when the script returns 0."""
    store, redis_mock = _make_store()
    redis_mock.eval = AsyncMock(return_value=0)

    with caplog.at_level(logging.WARNING, logger="fastapi_mcp_router.session"):
        await store.enqueue_message("sess-1", {"method": "ping"})

    assert "Message queue full for session" in caplog.text
    redis_mock.eval.assert_awaited_once()
    redis_mock.lpush.assert_not_called()
    redis_mock.expire.assert_not_called()


# ---------------------------------------------------------------------------
# AC-71: contract — dequeue_messages()
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_dequeue_messages_uses_pipeline():
    """dequeue_messages() calls pipeline() for atomic LRANGE+DEL (AC-71)."""
    store, redis_mock = _make_store()
    pipe = redis_mock.pipeline.return_value
    pipe.execute = AsyncMock(return_value=[[], 0, 1])

    await store.dequeue_messages("sess-1")

    redis_mock.pipeline.assert_called_once()
    pipe.lrange.assert_called_once_with("mcp:queue:sess-1", 0, -1)
    pipe.delete.assert_called_once_with("mcp:queue:sess-1")
    pipe.exists.assert_called_once_with("mcp:session:sess-1")
    pipe.execute.assert_called_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_dequeue_messages_returns_empty_list_for_empty_queue():
    """dequeue_messages() returns [] when the Redis list is empty (AC-71)."""
    store, redis_mock = _make_store()
    pipe = redis_mock.pipeline.return_value
    pipe.execute = AsyncMock(return_value=[[], 0, 1])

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
    pipe.execute = AsyncMock(return_value=[raw, 1, 1])

    result = await store.dequeue_messages("sess-1")

    # After reverse(), FIFO order is restored: [msg1, msg2]
    assert result == [msg1, msg2]


# ---------------------------------------------------------------------------
# AC-84 / EC-27: Redis connection failure → MCPError -32603
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_dequeue_messages_does_not_retry_after_transient_failure():
    """dequeue_messages() raises MCPError -32603 on the first failure; a retry could lose drained messages."""
    store, redis_mock = _make_store()
    pipe = redis_mock.pipeline.return_value
    pipe.execute = AsyncMock(
        side_effect=[ConnectionError("transient"), [[json.dumps({"method": "ping"}).encode()], 1, 1]]
    )

    with pytest.raises(MCPError) as exc_info:
        await store.dequeue_messages("sess-1")

    assert exc_info.value.code == -32603
    assert pipe.execute.call_count == 1


# ---------------------------------------------------------------------------
# list_sessions() / find_subscribers() — reverse index, no keyspace scan
# ---------------------------------------------------------------------------

_INDEX_TTL = 100
_INDEX_GRACE = 60


def _indexed_store(**kwargs: object) -> tuple[RedisSessionStore, RecordingRedis]:
    redis = RecordingRedis()
    return RedisSessionStore(redis_client=redis, ttl_seconds=_INDEX_TTL, key_prefix="t:", **kwargs), redis  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]


def _uri_key(uri: str) -> str:
    return f"t:session-subscribers:{hashlib.sha256(uri.encode()).hexdigest()}"


async def _subscribed_session(store: RedisSessionStore, *uris: str) -> Session:
    session = await store.create("2025-06-18", {}, {})
    session.subscriptions.update(uris)
    await store.update(session)
    return session


@pytest.mark.unit
@pytest.mark.asyncio
async def test_session_lifecycle_never_scans_or_batch_reads_keys():
    """No operation enumerates the keyspace, and no Lua script touches an index key."""
    store, redis = _indexed_store()
    session = await _subscribed_session(store, "file:///a")
    await store.get(session.session_id)
    await store.add_subscription(session.session_id, "file:///b")
    await store.remove_subscription(session.session_id, "file:///b")
    await store.enqueue_message(session.session_id, {"method": "ping"})
    await store.list_sessions()
    await store.find_subscribers("file:///a")
    await store.delete(session.session_id)

    assert not {"scan", "scan_iter", "mget", "keys"} & set(redis.commands)
    assert redis.scripts
    index_prefixes = ("t:session-index", "t:session-subscribers:")
    assert redis.script_keys
    for numkeys, keys in redis.script_keys:
        assert numkeys == 1
        assert not str(keys[0]).startswith(index_prefixes)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_find_subscribers_ignores_expired_members_without_writing_prune():
    """A member scored before the grace window is not returned, and the read issues no prune."""
    store, redis = _indexed_store()
    session = await _subscribed_session(store, "file:///a")
    key = _uri_key("file:///a")
    await redis.client.zadd(key, {"ancient": time.time() - _INDEX_GRACE - 10})
    start = len(redis.commands)

    assert await store.find_subscribers("file:///a") == [session.session_id]

    assert "zremrangebyscore" not in redis.commands[start:]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["get", "peek"])
async def test_read_session_with_corrupt_record_raises_internal_error(method: str):
    """A garbage record under the session key surfaces as a sanitized -32603, not a raw decode error."""
    store, redis = _indexed_store()
    await redis.client.set("t:session:bad", "not-json{")

    with pytest.raises(MCPError) as exc_info:
        await getattr(store, method)("bad")

    assert exc_info.value.code == -32603


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_sessions_ignores_unrelated_keys_and_other_prefix():
    """Only indexed sessions of this prefix are listed; a stray session key and a neighbour are not."""
    store, redis = _indexed_store()
    other = RedisSessionStore(redis_client=redis, key_prefix="other:")  # ty: ignore[invalid-argument-type]  # recording double wraps a real client
    mine = await store.create("2025-06-18", {}, {})
    await other.create("2025-06-18", {}, {})
    await redis.client.set("t:session:ghost", store._serialize(_make_session("ghost")))
    await redis.client.set("t:queue:x", "1")

    assert await store.list_sessions() == [mine.session_id]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_find_subscribers_reads_only_candidate_records():
    """Looking up subscribers of one URI reads only that URI's records, however many sessions are live."""
    store, redis = _indexed_store(max_sessions=None, max_sessions_per_caller=None)
    target = "file:///target"
    expected = [(await _subscribed_session(store, target)).session_id for _ in range(2)]
    for i in range(198):
        await _subscribed_session(store, *([f"file:///other-{i % 7}"] if i % 3 else []))
    assert len(await store.list_sessions()) == 200
    start = len(redis.commands)

    found = await store.find_subscribers(target)

    issued = redis.commands[start:]
    assert sorted(found) == sorted(expected)
    assert issued.count("get") <= 2
    assert not {"mget", "scan", "scan_iter", "keys"} & set(issued)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_sessions_command_count_ignores_unrelated_keys():
    """list_sessions issues the same number of commands however many unrelated keys share the Redis."""
    store, redis = _indexed_store(max_sessions=None, max_sessions_per_caller=None)
    session = await store.create("2025-06-18", {}, {})
    start = len(redis.commands)
    before = await store.list_sessions()
    baseline = len(redis.commands) - start
    assert not {"scan", "scan_iter", "keys", "mget"} & set(redis.commands[start:])
    neighbour = RedisSessionStore(
        redis_client=redis.client, key_prefix="other:", max_sessions=None, max_sessions_per_caller=None
    )  # type: ignore[arg-type]
    for i in range(1000):
        await redis.client.set(f"unrelated:{i}", "x")
    for _ in range(100):
        await neighbour.create("2025-06-18", {}, {})
    start = len(redis.commands)

    after = await store.list_sessions()

    assert len(redis.commands) - start == baseline
    assert not {"scan", "scan_iter", "keys", "mget"} & set(redis.commands[start:])
    assert after == before == [session.session_id]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_index_entries_written_with_expiry_when_caps_are_off():
    """The index and URI set exist, with ttl plus grace expiry, even with both caps disabled."""
    store, redis = _indexed_store(max_sessions=None, max_sessions_per_caller=None)

    session = await _subscribed_session(store, "file:///a")

    assert await redis.client.zscore("t:session-index", session.session_id) is not None
    assert await redis.client.zscore(_uri_key("file:///a"), session.session_id) is not None
    for key in ("t:session-index", _uri_key("file:///a")):
        assert _INDEX_TTL < await redis.client.ttl(key) <= _INDEX_TTL + _INDEX_GRACE
    assert await store.list_sessions() == [session.session_id]
    assert await store.find_subscribers("file:///a") == [session.session_id]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_backfills_index_for_session_written_without_it():
    """A record SET by a worker that wrote no index entry (0.9.0 with max_sessions=None).

    It is unlisted until get() heals the index and URI sets.
    """
    store, redis = _indexed_store()
    legacy = _make_session("legacy")
    legacy.subscriptions.add("file:///a")
    await redis.client.set("t:session:legacy", store._serialize(legacy), ex=_INDEX_TTL)
    assert await store.list_sessions() == []
    assert await store.find_subscribers("file:///a") == []

    await store.get("legacy")

    assert await store.list_sessions() == ["legacy"]
    assert await store.find_subscribers("file:///a") == ["legacy"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_sessions_omits_session_whose_key_expired():
    """A session still in the index but gone from Redis is not listed."""
    store, redis = _indexed_store()
    gone = await store.create("2025-06-18", {}, {})
    kept = await store.create("2025-06-18", {}, {})
    await redis.client.delete(store._session_key(gone.session_id))

    assert await store.list_sessions() == [kept.session_id]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_find_subscribers_omits_expired_session_and_removes_stale_candidate():
    """A candidate whose record is gone is not returned and leaves the URI set."""
    store, redis = _indexed_store()
    gone = await _subscribed_session(store, "file:///a")
    kept = await _subscribed_session(store, "file:///a")
    await redis.client.delete(store._session_key(gone.session_id))

    assert await store.find_subscribers("file:///a") == [kept.session_id]
    assert await redis.client.zscore(_uri_key("file:///a"), gone.session_id) is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_find_subscribers_skips_session_whose_record_dropped_the_uri():
    """The record is authoritative: an index entry for a URI the record no longer lists is ignored."""
    store, _ = _indexed_store()
    session = await _subscribed_session(store, "file:///a")
    session.subscriptions.clear()
    await store.update(session)

    assert await store.find_subscribers("file:///a") == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_removes_index_and_subscriber_entries():
    """After delete the session is in neither the session index nor any URI set."""
    store, redis = _indexed_store()
    session = await _subscribed_session(store, "file:///a", "file:///b")

    await store.delete(session.session_id)

    assert await redis.client.zscore("t:session-index", session.session_id) is None
    for uri in ("file:///a", "file:///b"):
        assert await redis.client.zscore(_uri_key(uri), session.session_id) is None
    assert await store.list_sessions() == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_session_is_absent_from_reads_after_ttl_while_index_entry_lingers():
    """After the key expires, reads exclude the session even though its index entry is within grace."""
    store, _ = _indexed_store()
    session = await _subscribed_session(store, "file:///a")

    await expire_redis_session(store, session.session_id)

    assert await store.list_sessions() == []
    assert await store.find_subscribers("file:///a") == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_touch_of_vanished_session_removes_every_entry_it_added():
    """get()'s refresh of a key that vanished leaves no index, URI or owner entry behind."""
    store, redis = _indexed_store(max_sessions_per_caller=5)
    session = await _subscribed_session(store, "file:///a")
    session.owner = "alice"
    await store.update(session)
    await redis.client.delete(store._session_key(session.session_id))

    assert await store._touch_session(session) is False

    for key in ("t:session-index", _uri_key("file:///a"), store._owner_key("alice")):
        assert await redis.client.zscore(key, session.session_id) is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_uri_entry_of_vanished_session_leaves_no_entry():
    """Re-adding a URI entry for a session whose key vanished removes the entries it just wrote."""
    store, redis = _indexed_store()
    session = await store.create("2025-06-18", {}, {})
    await redis.client.delete(store._session_key(session.session_id))

    await store._add_uri_entry(session.session_id, "file:///a")

    for key in ("t:session-index", _uri_key("file:///a")):
        assert await redis.client.zscore(key, session.session_id) is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_settle_of_removed_uri_for_vanished_session_leaves_no_index_entry():
    """A delete landing after the record read must not leave a refreshed index entry holding a slot."""
    store, redis = _indexed_store()
    session = await store.create("2025-06-18", {}, {})
    real_get = redis.client.get

    async def get_then_vanish(name: str) -> str | bytes | None:
        raw = await real_get(name)
        await redis.client.delete(store._session_key(session.session_id))
        return raw

    with patch.object(redis, "get", get_then_vanish):
        await store._settle_uri_entry(session.session_id, None, "file:///a")

    assert await redis.client.zscore("t:session-index", session.session_id) is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_subscription_racing_delete_frees_max_sessions_slot():
    """A delete landing between the swap and the settle leaves no index entry holding a slot."""
    store = RedisSessionStore(
        redis_client=YieldingRedis(decode_responses=True),
        ttl_seconds=_INDEX_TTL,
        key_prefix="t:",
        max_sessions=1,
        max_sessions_per_caller=None,
    )
    session = await store.create("2025-06-18", {}, {})
    real_swap = RedisSessionStore._swap_record

    async def swap_then_delete(self: RedisSessionStore, session_id: str, raw: str, record: dict) -> bool:
        applied = await real_swap(self, session_id, raw, record)
        await self.delete(session_id)
        return applied

    with patch.object(RedisSessionStore, "_swap_record", swap_then_delete):
        result = await store.add_subscription(session.session_id, "file:///a")

    assert result is SubscriptionResult.ADDED
    assert await store._redis.zscore("t:session-index", session.session_id) is None  # ty: ignore[missing-attribute]
    assert await store._redis.zscore(_uri_key("file:///a"), session.session_id) is None  # ty: ignore[missing-attribute]
    assert await store.create("2025-06-18", {}, {}) is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_uri_entry_checks_session_key_after_indexing():
    """The existence check is queued after the index adds, so it observes any delete that preceded them."""
    store, redis = _indexed_store()
    session = await store.create("2025-06-18", {}, {})
    redis.commands.clear()

    await store._add_uri_entry(session.session_id, "file:///a")

    last_zadd = max(i for i, name in enumerate(redis.commands) if name == "zadd")
    assert redis.commands.index("exists") > last_zadd


@pytest.mark.unit
@pytest.mark.asyncio
async def test_add_subscription_indexes_uri_before_compare_and_set():
    """The URI entry is written before the CAS script, so the session is findable once ADDED returns."""
    store, redis = _indexed_store()
    session = await store.create("2025-06-18", {}, {})
    redis.commands.clear()

    result = await store.add_subscription(session.session_id, "file:///a")

    assert result is SubscriptionResult.ADDED
    assert redis.commands.index("zadd") < redis.commands.index("eval")
    assert await store.find_subscribers("file:///a") == [session.session_id]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_remove_subscription_removes_uri_entry_after_compare_and_set():
    """The URI entry is removed after the CAS script, so a failed CAS never unindexes a live subscription."""
    store, redis = _indexed_store()
    session = await _subscribed_session(store, "file:///a")
    redis.commands.clear()

    await store.remove_subscription(session.session_id, "file:///a")

    assert redis.commands.index("eval") < redis.commands.index("zrem")
    assert await redis.client.zscore(_uri_key("file:///a"), session.session_id) is None


class _HoldingRedis:
    """fakeredis client that parks the first call of one command until released."""

    def __init__(self, held_command: str) -> None:
        self.client = fakeredis.FakeAsyncRedis()
        self._held_command = held_command
        self._held = False
        self.reached = asyncio.Event()
        self.release = asyncio.Event()

    def rearm(self) -> None:
        """Hold the next call of the command again, discarding the earlier hold."""
        self._held = False
        self.reached.clear()

    def __getattr__(self, name: str) -> object:
        attr = getattr(self.client, name)
        if name != self._held_command or not callable(attr):
            return attr

        async def hold_first(*args: object, **kwargs: object) -> object:
            if not self._held:
                self._held = True
                self.reached.set()
                await self.release.wait()
            return await attr(*args, **kwargs)

        return hold_first


async def _assert_uri_listed_and_indexed(store: RedisSessionStore, redis: _HoldingRedis, session_id: str, uri: str):
    record = json.loads(await redis.client.get(f"t:session:{session_id}") or b"")
    assert record["subscriptions"] == [uri]
    assert await store.find_subscribers(uri) == [session_id]
    assert await redis.client.zscore(_uri_key(uri), session_id) is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_subscriber_entry_survives_add_between_remove_swap_and_unindex():
    """An add that lands after a remove's compare-and-set but before its un-index keeps the URI indexed."""
    uri = "file:///raced"
    redis = _HoldingRedis("zrem")
    store = RedisSessionStore(redis_client=redis, ttl_seconds=_INDEX_TTL, key_prefix="t:")  # ty: ignore[invalid-argument-type]  # holding double wraps a real client
    session = await store.create("2025-06-18", {}, {})
    await store.add_subscription(session.session_id, uri)
    redis.rearm()

    remove = asyncio.create_task(store.remove_subscription(session.session_id, uri))
    try:
        await asyncio.wait_for(redis.reached.wait(), 5)
        await store.add_subscription(session.session_id, uri)
        redis.release.set()
        await remove
    finally:
        remove.cancel()

    await _assert_uri_listed_and_indexed(store, redis, session.session_id, uri)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_subscriber_entry_survives_remove_between_add_index_and_swap():
    """A remove that lands after an add's indexing but before its compare-and-set keeps the URI indexed."""
    uri = "file:///raced"
    redis = _HoldingRedis("eval")
    store = RedisSessionStore(redis_client=redis, ttl_seconds=_INDEX_TTL, key_prefix="t:")  # ty: ignore[invalid-argument-type]  # holding double wraps a real client
    session = await store.create("2025-06-18", {}, {})
    session_key = f"t:session:{session.session_id}"
    original = json.loads(await redis.client.get(session_key) or b"")
    listed = {**original, "subscriptions": [uri]}

    add = asyncio.create_task(store.add_subscription(session.session_id, uri))
    try:
        await asyncio.wait_for(redis.reached.wait(), 5)
        await redis.client.set(session_key, json.dumps(listed))
        frozen = MagicMock()
        frozen.now.return_value.isoformat.return_value = original["last_activity"]
        with patch("fastapi_mcp_router.redis_session_store.datetime", frozen):
            await store.remove_subscription(session.session_id, uri)
        redis.release.set()
        await add
    finally:
        add.cancel()

    await _assert_uri_listed_and_indexed(store, redis, session.session_id, uri)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_find_subscribers_skips_corrupt_record_and_returns_others(caplog: pytest.LogCaptureFixture):
    """A candidate whose record cannot be parsed is skipped with a warning; other subscribers are returned."""
    store, redis = _indexed_store()
    good = await _subscribed_session(store, "file:///a")
    await redis.client.set("t:session:bad", "{not json")
    await redis.client.zadd(_uri_key("file:///a"), {"bad": time.time() + 100})

    with caplog.at_level(logging.WARNING):
        found = await store.find_subscribers("file:///a")

    assert found == [good.session_id]
    assert "Skipping unreadable session record" in caplog.text


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prunes_expired_members_from_subscribed_uri_set():
    """Refreshing a live subscriber trims members scored before the grace window from its URI set."""
    store, redis = _indexed_store()
    session = await _subscribed_session(store, "file:///a")
    key = _uri_key("file:///a")
    await redis.client.zadd(key, {"ancient": time.time() - _INDEX_GRACE - 10})

    await store.get(session.session_id)

    assert await redis.client.zscore(key, "ancient") is None
    assert await redis.client.zscore(key, session.session_id) is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_remove_subscription_refreshes_session_index_score():
    """Removing a subscription renews the session-index score along with the key TTL."""
    store, redis = _indexed_store()
    session = await _subscribed_session(store, "file:///a", "file:///b")
    await redis.client.zadd("t:session-index", {session.session_id: time.time() + 1})

    await store.remove_subscription(session.session_id, "file:///a")

    score = await redis.client.zscore("t:session-index", session.session_id)
    assert score is not None
    assert score > time.time() + _INDEX_TTL - 10


@pytest.mark.unit
@pytest.mark.asyncio
async def test_candidate_lookups_pipeline_in_bounded_chunks():
    """list_sessions and find_subscribers check candidates in pipelines of at most 500."""
    store, redis = _indexed_store(max_sessions=None, max_sessions_per_caller=None)
    expires = time.time() + 100
    ids = [f"s{i}" for i in range(1200)]
    for name in ("t:session-index", _uri_key("file:///a")):
        await redis.client.zadd(name, {sid: expires for sid in ids})
    sizes: list[int] = []
    real_pipeline = redis.client.pipeline

    def recording_pipeline() -> object:
        pipe = real_pipeline()
        real_execute = pipe.execute

        async def execute() -> list[object]:
            sizes.append(len(pipe.command_stack))
            return await real_execute()

        vars(pipe)["execute"] = execute
        return pipe

    with patch.object(redis.client, "pipeline", recording_pipeline):
        await store.list_sessions()
        await store.find_subscribers("file:///a")

    assert sizes
    assert max(sizes) <= 500
    assert sum(sizes) == 2400


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_counts_only_unexpired_index_members_and_prunes_past_grace():
    """Members expired within grace do not count toward the cap; members older than grace are pruned."""
    store, redis = _indexed_store(max_sessions=2, max_sessions_per_caller=1)
    now = time.time()
    await redis.client.zadd("t:session-index", {"expired-in-grace": now - 30, "ancient": now - 3600})
    await store.create("2025-06-18", {}, {})
    await store.create("2025-06-18", {}, {})

    with pytest.raises(MCPError) as exc_info:
        await store.create("2025-06-18", {}, {})

    assert exc_info.value.code == -32000
    assert await redis.client.zscore("t:session-index", "ancient") is None
    assert await redis.client.zscore("t:session-index", "expired-in-grace") is not None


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
            _pipe(redis_mock).execute = AsyncMock(side_effect=failure)
            return (lambda: store.delete("sess-1")), failure
        case "enqueue":
            redis_mock.eval = AsyncMock(side_effect=failure)
            return (lambda: store.enqueue_message("sess-1", {"method": "ping"})), failure
        case "dequeue_exhausted":
            redis_mock.pipeline.return_value.execute = AsyncMock(side_effect=failure)
            return (lambda: store.dequeue_messages("sess-1")), failure
        case "dequeue_non_transient":
            failure = ValueError(_REDIS_HOST_ERROR)
            redis_mock.pipeline.return_value.execute = AsyncMock(side_effect=failure)
            return (lambda: store.dequeue_messages("sess-1")), failure
        case "list_sessions":
            redis_mock.zrangebyscore = AsyncMock(side_effect=failure)
            return (lambda: store.list_sessions()), failure
        case "find_subscribers":
            redis_mock.zrangebyscore = AsyncMock(side_effect=failure)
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
        patch("fastapi_mcp_router.redis_session_store.asyncio.sleep", new_callable=AsyncMock),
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
    with patch("fastapi_mcp_router.redis_session_store._aioredis_runtime", new=object()):
        store = RedisSessionStore(redis_client=redis_mock)
    app = FastAPI()
    app.include_router(MCPRouter(sessions=SessionConfig(store=store)), prefix="/mcp")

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
async def test_get_keeps_owner_and_writes_nothing():
    """get() returns the owner and writes no session value."""
    store, redis_mock = _make_store()
    session = _make_session()
    session.owner = "x"
    redis_mock.get = AsyncMock(return_value=store._serialize(session).encode())

    loaded = await store.get(session.session_id)

    assert loaded is not None
    assert loaded.owner == "x"
    _pipe(redis_mock).set.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_saves_owner():
    """update() persists the session owner."""
    store, redis_mock = _make_store(max_sessions_per_caller=None)
    session = _make_session()
    session.owner = "x"

    await store.update(session)

    assert json.loads(_pipe(redis_mock).eval.call_args[0][3])["owner"] == "x"


# ---------------------------------------------------------------------------
# max_sessions cap via sorted-set index
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_at_cap_raises_too_many_sessions_without_set():
    store, redis_mock = _make_store(max_sessions=2)
    redis_mock.zcount.return_value = 2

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
    for name in ("set", "zadd"):
        getattr(_pipe(redis_mock), name).side_effect = lambda *a, _n=name, **k: order.append(_n)
    _pipe(redis_mock).execute.side_effect = lambda *a, **k: order.append("execute")

    async def _zcount(*args: object) -> int:
        order.append("zcount")
        return 1

    redis_mock.zcount.side_effect = _zcount

    with patch("fastapi_mcp_router.redis_session_store.time.time", return_value=1000.0):
        session = await store.create("2025-06-18", {}, {})

    assert order == ["zremrangebyscore", "zcount", "set", "zadd", "execute"]
    index_key = _pipe(redis_mock).zadd.call_args.args[0]
    assert redis_mock.zremrangebyscore.await_args.args == (index_key, "-inf", 940.0)
    assert redis_mock.zcount.await_args.args == (index_key, 1000.0, "+inf")
    assert _pipe(redis_mock).zadd.call_args.args == (index_key, {session.session_id: 1100.0})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_without_cap_indexes_and_prunes_but_never_counts():
    store, redis_mock = _make_store(max_sessions=None)

    await store.create("2025-06-18", {}, {})

    _pipe(redis_mock).zadd.assert_called_once()
    redis_mock.zcount.assert_not_awaited()
    redis_mock.zremrangebyscore.assert_awaited_once()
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
    store, redis_mock = _make_store(ttl_seconds=100, max_sessions=2, max_sessions_per_caller=None)
    session, serialized = _make_old_serialized_session(store)
    redis_mock.get.return_value = serialized
    order = _record_call_order(redis_mock, ("set", "expire", "zadd"))
    _pipe(redis_mock).execute.return_value = [True, 1]

    with patch("fastapi_mcp_router.redis_session_store.time.time", return_value=2000.0):
        await store.get(session.session_id)

    index_key = store._index_key()
    _pipe(redis_mock).zadd.assert_called_once_with(index_key, {session.session_id: 2100.0})
    assert order.index("expire") < order.index("zadd")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_rescores_index_after_expire_at_patched_time():
    store, redis_mock = _make_store(ttl_seconds=100, max_sessions=2, max_sessions_per_caller=None)
    session, _ = _make_old_serialized_session(store)
    order = _record_call_order(redis_mock, ("eval", "expire", "zadd"))

    with patch("fastapi_mcp_router.redis_session_store.time.time", return_value=2000.0):
        await store.update(session)

    _pipe(redis_mock).zadd.assert_called_once_with(store._index_key(), {session.session_id: 2100.0})
    assert order.index("eval") < order.index("zadd")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_and_update_without_cap_index_but_never_count_or_prune():
    store, redis_mock = _make_store(max_sessions=None)
    session, serialized = _make_old_serialized_session(store)
    redis_mock.get.return_value = serialized

    await store.get(session.session_id)
    await store.update(session)

    assert _pipe(redis_mock).zadd.call_count == 2
    redis_mock.zcount.assert_not_awaited()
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

    _pipe(redis_mock).zrem.assert_called_once_with("mcp:session-index", "abc")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_without_cap_still_removes_index_entry():
    store, redis_mock = _make_store(max_sessions=None)

    await store.delete("abc")

    _pipe(redis_mock).zrem.assert_called_once_with("mcp:session-index", "abc")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_wraps_index_failure_as_sanitized_redis_error():
    store, redis_mock = _make_store()
    redis_mock.zcount.side_effect = ConnectionError("redis://10.0.0.5:6379 down")

    with pytest.raises(MCPError) as exc_info:
        await store.create("2025-06-18", {}, {})

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Redis error creating session"
    _pipe(redis_mock).execute.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.parametrize("bad", [0, True, 1.5, "60", None])
def test_init_rejects_invalid_ttl_seconds(bad: object):
    with (
        patch("fastapi_mcp_router.redis_session_store._aioredis_runtime", new=object()),
        pytest.raises(ValueError, match=r"RedisSessionStore\.ttl_seconds must be a positive int\."),
    ):
        RedisSessionStore(redis_client=_make_redis_mock(), ttl_seconds=bad)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]


@pytest.mark.unit
@pytest.mark.parametrize("bad", [0, True, "5", 1.5])
def test_init_rejects_invalid_max_sessions(bad: object):
    with (
        patch("fastapi_mcp_router.redis_session_store._aioredis_runtime", new=object()),
        pytest.raises(ValueError, match=r"RedisSessionStore\.max_sessions must be a positive int or None\."),
    ):
        RedisSessionStore(redis_client=_make_redis_mock(), max_sessions=bad)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]


# ---------------------------------------------------------------------------
# Per-caller session limit
# ---------------------------------------------------------------------------


def _owner_key(owner: str) -> str:
    return "mcp:session-owner:" + hashlib.sha256(owner.encode(errors="surrogatepass")).hexdigest()


def _owned_session(owner: str | None, session_id: str = "sess-owned") -> Session:
    session = _make_session(session_id)
    session.owner = owner
    return session


def _owner_calls(mock_calls: list) -> list:
    return [c for c in mock_calls if c.args and str(c.args[0]).startswith("mcp:session-owner:")]


def _bind_results(added: int, count: int) -> list[object]:
    """Pipeline results for update() with the default index: set, index zadd, then owner commands."""
    return [True, 1, 0, added, count, True]


@pytest.mark.unit
def test_init_defaults_redis_max_sessions_per_caller_to_1000():
    """The default per-caller limit is 1,000 at the default max_sessions."""
    store, _ = _make_store()

    assert store.max_sessions_per_caller == 1000


@pytest.mark.unit
def test_init_redis_per_caller_is_none_without_max_sessions():
    """max_sessions=None resolves the per-caller default to None."""
    store, _ = _make_store(max_sessions=None)

    assert store.max_sessions_per_caller is None


@pytest.mark.unit
@pytest.mark.parametrize("value", [0, True, 1.5, "3", 10_000])
def test_init_rejects_bad_redis_max_sessions_per_caller(value: object):
    """Non-positive, non-int, or >= max_sessions values raise ValueError."""
    with pytest.raises(ValueError, match=r"RedisSessionStore\.max_sessions_per_caller"):
        _make_store(max_sessions_per_caller=value)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_makes_no_owner_key_call():
    """create() leaves the session unbound: no call touches an owner key."""
    store, redis_mock = _make_store()

    await store.create("2025-06-18", {}, {})

    calls = _owner_calls(redis_mock.method_calls) + _owner_calls(_pipe(redis_mock).method_calls)
    assert calls == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_first_binding_sends_owner_commands():
    """update() adds ZREMRANGEBYSCORE, ZADD, ZCARD and EXPIRE on the hashed owner key."""
    store, redis_mock = _make_store()
    pipe = _pipe(redis_mock)
    pipe.execute.return_value = _bind_results(1, 1)
    key = _owner_key("alice")

    await store.update(_owned_session("alice"))

    assert pipe.zremrangebyscore.call_args.args[0] == key
    assert pipe.zadd.call_args_list[-1].args[0] == key
    assert pipe.zcard.call_args.args == (key,)
    assert pipe.expire.call_args_list[-1].args == (key, 7200)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_anonymous_owner_uses_anonymous_key():
    """An owner of None maps to mcp:session-owner:anonymous."""
    store, redis_mock = _make_store()
    pipe = _pipe(redis_mock)
    pipe.execute.return_value = _bind_results(1, 1)

    await store.update(_owned_session(None))

    assert pipe.zcard.call_args.args == ("mcp:session-owner:anonymous",)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_refuses_new_binding_over_limit_and_cleans_up():
    """A new binding that exceeds the limit raises -32000 after removing the session everywhere."""
    store, redis_mock = _make_store(max_sessions_per_caller=3)
    pipe = _pipe(redis_mock)
    pipe.execute.side_effect = [_bind_results(1, 4), [1, 1, 1, 1]]
    key = _owner_key("alice")

    with pytest.raises(MCPError) as excinfo:
        await store.update(_owned_session("alice", "sid-1"))

    assert excinfo.value.code == -32000
    assert "for this caller" in excinfo.value.message
    pipe.zrem.assert_any_call(key, "sid-1")
    pipe.zrem.assert_any_call("mcp:session-index", "sid-1")
    pipe.delete.assert_any_call("mcp:session:sid-1", "mcp:queue:sid-1")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_binding_pipelines_are_transactional():
    """The bind pipeline stays a MULTI/EXEC transaction so concurrent bindings cannot overshoot."""
    store, redis_mock = _make_store(max_sessions_per_caller=3)
    pipe = _pipe(redis_mock)
    pipe.execute.side_effect = [_bind_results(1, 4), [1, 1, 1, 1]]

    with pytest.raises(MCPError):
        await store.update(_owned_session("alice", "sid-1"))

    assert redis_mock.pipeline.call_args_list == [call(), call()]
    names = [c[0] for c in pipe.mock_calls]
    bind = names[: names.index("execute")]
    assert bind == ["eval", "zadd", "expire", "zremrangebyscore", "zadd", "zcard", "expire"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_accepts_new_binding_at_limit():
    """A new binding that brings the owner's count to exactly the limit is accepted."""
    store, redis_mock = _make_store(max_sessions_per_caller=3)
    pipe = _pipe(redis_mock)
    pipe.execute.return_value = _bind_results(1, 3)

    await store.update(_owned_session("alice"))

    assert pipe.execute.await_count == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_refuses_over_limit_without_max_sessions():
    """With max_sessions unset, the refusal still removes the owner entry and the index entry."""
    store, redis_mock = _make_store(max_sessions=None, max_sessions_per_caller=3)
    pipe = _pipe(redis_mock)
    pipe.execute.side_effect = [_bind_results(1, 4), [1, 1]]

    with pytest.raises(MCPError) as excinfo:
        await store.update(_owned_session("alice", "sid-5"))

    assert excinfo.value.code == -32000
    pipe.zrem.assert_any_call(_owner_key("alice"), "sid-5")
    pipe.zrem.assert_any_call("mcp:session-index", "sid-5")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_accepts_at_limit_without_max_sessions():
    """Without the index, a binding at exactly the limit is accepted."""
    store, redis_mock = _make_store(max_sessions=None, max_sessions_per_caller=3)
    pipe = _pipe(redis_mock)
    pipe.execute.return_value = [True, 0, 1, 3, True]

    await store.update(_owned_session("alice"))

    assert pipe.execute.await_count == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_after_get_binding_is_not_refused():
    """A get() before the first update() binds the session, so that update() is not refused."""
    store, redis_mock = _make_store(max_sessions_per_caller=3)
    session = _owned_session("alice", "sid-6")
    redis_mock.get.return_value = store._serialize(session)
    pipe = _pipe(redis_mock)

    await store.get("sid-6")
    pipe.execute.return_value = _bind_results(0, 9)
    await store.update(session)

    assert redis_mock.delete.await_count == 0
    pipe.zrem.assert_not_called()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_refusal_cleanup_failure_raises_internal_error():
    """If the refusal cleanup fails, update() raises -32603 instead of -32000."""
    store, redis_mock = _make_store(max_sessions_per_caller=3)
    pipe = _pipe(redis_mock)
    pipe.execute.side_effect = [_bind_results(1, 4), ConnectionError("down")]

    with pytest.raises(MCPError) as excinfo:
        await store.update(_owned_session("alice"))

    assert excinfo.value.code == -32603
    assert excinfo.value.message == "Redis error updating session"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_already_bound_session_is_never_refused():
    """ZADD returning 0 means the session was already bound, so no refusal even over the limit."""
    store, redis_mock = _make_store(max_sessions_per_caller=3)
    _pipe(redis_mock).execute.return_value = _bind_results(0, 9)

    await store.update(_owned_session("alice"))

    assert _pipe(redis_mock).execute.await_count == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_adds_owner_key_with_index_score_and_expire():
    """get() ZADDs the owner key with the same score as the index entry, plus EXPIRE."""
    store, redis_mock = _make_store()
    redis_mock.get.return_value = store._serialize(_owned_session("alice", "sid-2"))
    pipe = _pipe(redis_mock)
    key = _owner_key("alice")

    await store.get("sid-2")

    zadds = {c.args[0]: c.args[1] for c in pipe.zadd.call_args_list}
    assert zadds[key] == zadds["mcp:session-index"]
    assert call_args_has(pipe.expire.call_args_list, (key, 7200))
    pipe.zremrangebyscore.assert_not_called()


def call_args_has(calls: list, args: tuple) -> bool:
    """Return True when any recorded call used exactly these positional args."""
    return any(c.args == args for c in calls)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_gets_owner_then_removes_owner_entry():
    """delete() reads the session to find its owner, then ZREMs the owner key entry."""
    store, redis_mock = _make_store()
    redis_mock.get.return_value = store._serialize(_owned_session("alice", "sid-3"))

    await store.delete("sid-3")

    redis_mock.get.assert_awaited_once_with("mcp:session:sid-3")
    pipe = _pipe(redis_mock)
    pipe.zrem.assert_any_call(_owner_key("alice"), "sid-3")
    pipe.zrem.assert_any_call("mcp:session-index", "sid-3")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_absent_session_sends_no_owner_zrem():
    """delete() of a missing key raises nothing and skips the owner ZREM."""
    store, redis_mock = _make_store()
    redis_mock.get.return_value = None

    await store.delete("gone")

    _pipe(redis_mock).delete.assert_called_once()
    assert _owner_calls(_pipe(redis_mock).zrem.call_args_list) == []


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("raw", ["not json", "[1, 2]", '{"owner": 7}', b"\xff\xfe"])
async def test_delete_unreadable_record_still_deletes_and_skips_owner_zrem(raw: object):
    """A record whose owner cannot be read is still deleted without an error or owner ZREM."""
    store, redis_mock = _make_store()
    redis_mock.get.return_value = raw

    await store.delete("sid-7")

    _pipe(redis_mock).delete.assert_called_once_with("mcp:session:sid-7", "mcp:queue:sid-7")
    assert _owner_calls(_pipe(redis_mock).zrem.call_args_list) == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_reads_owner_from_record_deserialize_rejects():
    """delete() needs only the owner field, so a record missing other fields still cleans the owner set."""
    store, redis_mock = _make_store()
    redis_mock.get.return_value = '{"owner": "alice"}'

    await store.delete("sid-8")

    _pipe(redis_mock).zrem.assert_any_call(_owner_key("alice"), "sid-8")
    _pipe(redis_mock).delete.assert_called_once()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_pipeline_failure_raises_without_separate_deletes():
    """If the delete pipeline fails, delete() raises -32603 and issues no standalone DEL or ZREM."""
    store, redis_mock = _make_store()
    redis_mock.get.return_value = store._serialize(_owned_session("alice", "sid-9"))
    _pipe(redis_mock).execute = AsyncMock(side_effect=ConnectionError("down"))

    with pytest.raises(MCPError) as excinfo:
        await store.delete("sid-9")

    assert excinfo.value.code == -32603
    redis_mock.delete.assert_not_awaited()
    redis_mock.zrem.assert_not_awaited()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_limit_none_sends_no_owner_commands():
    """With the limit disabled, write paths and delete() touch no owner key."""
    store, redis_mock = _make_store(max_sessions_per_caller=None)
    pipe = _pipe(redis_mock)
    redis_mock.get.return_value = store._serialize(_owned_session("alice", "sid-4"))

    await store.update(_owned_session("alice", "sid-4"))
    await store.get("sid-4")
    await store.delete("sid-4")

    assert _owner_calls(pipe.method_calls) == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_ignores_unknown_field_in_stored_record() -> None:
    """A record written by a newer version with an extra field still reads correctly."""
    redis_client = fakeredis.FakeAsyncRedis(decode_responses=True)
    with patch("fastapi_mcp_router.redis_session_store._aioredis_runtime", new=object()):
        store = RedisSessionStore(redis_client=redis_client)
    created = await store.create("2025-11-25", {"name": "c"}, {})
    key = f"mcp:session:{created.session_id}"
    raw = await redis_client.get(key)
    assert raw is not None
    stored = json.loads(raw)
    stored["added_in_a_later_minor"] = {"x": 1}
    await redis_client.set(key, json.dumps(stored))

    loaded = await store.get(created.session_id)

    assert loaded is not None
    assert loaded.session_id == created.session_id
    assert loaded.client_info == {"name": "c"}


async def _run_session_lifecycle(store: RedisSessionStore) -> Session:
    session = await store.create("2025-11-25", {"name": "c"}, {})
    session.owner = "alice"
    await store.update(session)
    await store.add_subscription(session.session_id, "file:///a.txt")
    await store.enqueue_message(session.session_id, {"jsonrpc": "2.0", "method": "ping"})
    assert await store.get(session.session_id) is not None
    return session


@pytest.mark.unit
@pytest.mark.asyncio
async def test_default_key_prefix_yields_exact_legacy_keys_after_lifecycle() -> None:
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    store = RedisSessionStore(redis_client=client)

    session = await _run_session_lifecycle(store)

    digest = hashlib.sha256(b"alice").hexdigest()
    uri_digest = hashlib.sha256(b"file:///a.txt").hexdigest()
    assert await all_keys(client) == {
        f"mcp:session:{session.session_id}",
        f"mcp:queue:{session.session_id}",
        "mcp:session-index",
        f"mcp:session-owner:{digest}",
        f"mcp:session-subscribers:{uri_digest}",
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_custom_key_prefix_leaves_no_default_prefixed_key() -> None:
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    store = RedisSessionStore(redis_client=client, key_prefix="app1:")

    session = await _run_session_lifecycle(store)

    digest = hashlib.sha256(b"alice").hexdigest()
    uri_digest = hashlib.sha256(b"file:///a.txt").hexdigest()
    assert await all_keys(client) == {
        f"app1:session:{session.session_id}",
        f"app1:queue:{session.session_id}",
        "app1:session-index",
        f"app1:session-owner:{digest}",
        f"app1:session-subscribers:{uri_digest}",
    }
    assert store._owner_key(None) == "app1:session-owner:anonymous"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_two_key_prefixes_on_one_redis_are_isolated() -> None:
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    first = RedisSessionStore(redis_client=client, key_prefix="a:", max_sessions=1, max_sessions_per_caller=None)
    second = RedisSessionStore(redis_client=client, key_prefix="b:", max_sessions=1, max_sessions_per_caller=None)

    own = await first.create("2025-11-25", {}, {})
    other = await second.create("2025-11-25", {}, {})

    assert await first.list_sessions() == [own.session_id]
    assert await second.list_sessions() == [other.session_id]
    assert await first.get(other.session_id) is None
    assert await first.add_subscription(other.session_id, "file:///x") is SubscriptionResult.SESSION_NOT_FOUND
    assert await second.find_subscribers("file:///x") == []
    await first.delete(other.session_id)
    assert await second.get(other.session_id) is not None


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["", " ", "a b", "\t", "a*", "a?", "a[", "a]", "a\\b", None, 1])
def test_init_rejects_invalid_key_prefix(bad: object) -> None:
    with pytest.raises(ValueError, match=r"RedisSessionStore\.key_prefix must be"):
        RedisSessionStore(redis_client=fakeredis.FakeAsyncRedis(), key_prefix=bad)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]


@pytest.mark.unit
def test_redis_session_store_rejects_positional_client() -> None:
    with pytest.raises(TypeError):
        RedisSessionStore(fakeredis.FakeAsyncRedis())  # ty: ignore[missing-argument, too-many-positional-arguments]  # positional client is rejected on purpose


@pytest.mark.unit
def test_redis_and_memory_stores_share_default_ttl() -> None:
    """Both stores default ttl_seconds to 3600."""
    with patch("fastapi_mcp_router.redis_session_store._aioredis_runtime", new=object()):
        redis_store = RedisSessionStore(redis_client=_make_redis_mock())  # type: ignore[arg-type]

    assert redis_store.ttl_seconds == InMemorySessionStore().ttl_seconds == 3600


@pytest.mark.unit
def test_stored_owner_returns_distinct_sentinel_for_unreadable_record() -> None:
    """An unreadable record yields the owner sentinel, not the limit-not-passed sentinel."""
    result = _stored_owner(b"x")

    assert result is not _UNSET
    assert result is _UnreadableOwner.UNREADABLE


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_removes_session_with_unreadable_owner() -> None:
    """Deleting a session whose record cannot be parsed still deletes the session key."""
    store, redis_mock = _make_store()
    redis_mock.get = AsyncMock(return_value=b"x")

    await store.delete("sess-1")

    assert call("mcp:session:sess-1", "mcp:queue:sess-1") in _pipe(redis_mock).delete.call_args_list
    _pipe(redis_mock).zrem.assert_any_call(store._index_key(), "sess-1")
    removed_keys = [c.args[0] for c in _pipe(redis_mock).zrem.call_args_list]
    assert removed_keys == [store._index_key()]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_delete_skips_owner_entry_without_per_caller_limit() -> None:
    """With no per-caller limit, delete removes the session and index entry but no owner entry."""
    store, redis_mock = _make_store(max_sessions_per_caller=None)
    redis_mock.get = AsyncMock(return_value=b'{"owner": "alice"}')

    await store.delete("sess-1")

    assert call("mcp:session:sess-1", "mcp:queue:sess-1") in _pipe(redis_mock).delete.call_args_list
    removed_keys = [c.args[0] for c in _pipe(redis_mock).zrem.call_args_list]
    assert removed_keys == [store._index_key()]


def _fake_store(**kwargs: object) -> tuple[RedisSessionStore, fakeredis.FakeAsyncRedis]:
    """Build a store on a fakeredis client."""
    client = fakeredis.FakeAsyncRedis(decode_responses=True)
    with patch("fastapi_mcp_router.redis_session_store._aioredis_runtime", new=object()):
        return RedisSessionStore(redis_client=client, **kwargs), client  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_stores_current_last_activity() -> None:
    """update() persists last_activity as about now, not the stale value on the passed session."""
    store, client = _fake_store()
    session = await store.create("2025-11-25", {}, {})
    session.last_activity = datetime(2020, 1, 1, tzinfo=UTC)

    await store.update(session)

    stored = json.loads(str(await client.get(f"mcp:session:{session.session_id}")))
    age = datetime.now(UTC) - datetime.fromisoformat(stored["last_activity"])
    assert abs(age.total_seconds()) < 5


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_moves_bound_session_to_new_owner_at_limit() -> None:
    """A bound session whose owner changed moves to the new owner's set, is never refused, and frees the old slot."""
    store, client = _fake_store(max_sessions_per_caller=1)
    a = await store.create("2025-11-25", {}, {})
    a.owner = "A"
    await store.update(a)
    b = await store.create("2025-11-25", {}, {})
    b.owner = "B"
    await store.update(b)
    b.owner = "A"

    await store.update(b)

    assert await store.peek(b.session_id) is not None
    assert await client.zscore(store._owner_key("B"), b.session_id) is None
    assert await client.zscore(store._owner_key("A"), b.session_id) is not None
    freed = await store.create("2025-11-25", {}, {})
    freed.owner = "B"
    await store.update(freed)
    refused = await store.create("2025-11-25", {}, {})
    refused.owner = "A"
    with pytest.raises(MCPError) as excinfo:
        await store.update(refused)
    assert excinfo.value.code == -32000


@pytest.mark.unit
def test_redis_pipeline_protocol_declares_eval():
    """RedisPipeline declares eval, which the store's replacing write queues on the pipeline."""
    assert callable(getattr(RedisPipeline, "eval", None))
