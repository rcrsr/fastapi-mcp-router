"""Tests for RedisTaskStore behavior that needs a real Redis-like backend."""

import hashlib
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import fakeredis
import pytest

from fastapi_mcp_router import RedisTaskStore, TaskRecord, TaskStatus
from fastapi_mcp_router import redis_task_store as redis_task_store_module
from tests.store_doubles import RecordingRedis, all_keys

NOW = 1_000_000.0
TS = "2026-01-01T00:00:00.000Z"


@pytest.fixture(name="clock", autouse=True)
def clock_fixture(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    state = {"now": NOW}
    monkeypatch.setattr(redis_task_store_module, "time", SimpleNamespace(time=lambda: state["now"]))

    def set_now(value: float) -> None:
        state["now"] = value

    return set_now


@pytest.fixture(name="server")
def server_fixture() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


def make_record(task_id: str, owner: str | None = "alice", status: TaskStatus = "working") -> TaskRecord:
    return TaskRecord(
        task_id=task_id,
        owner=owner,
        created_at=TS,
        last_updated_at=TS,
        expires_at=NOW + 3600,
        status=status,
    )


async def finish(store: RedisTaskStore, task_id: str) -> None:
    current = await store.get(task_id)
    assert current is not None
    assert await store.update(replace(current, status="completed")) is not None


async def assert_every_task_key_expires(client: fakeredis.FakeAsyncRedis) -> None:
    keys = await client.keys("mcp:task*")
    assert keys
    for key in keys:
        assert await client.ttl(key) != -1


@pytest.mark.unit
def test_construct_without_redis_raises_runtime_error() -> None:
    with (
        patch("fastapi_mcp_router.redis_task_store._aioredis_runtime", new=None),
        pytest.raises(RuntimeError, match=r"RedisTaskStore.*fastapi-mcp-router\[redis\]"),
    ):
        RedisTaskStore(fakeredis.FakeAsyncRedis())


@pytest.mark.unit
@pytest.mark.asyncio
async def test_two_instances_share_cap(server: fakeredis.FakeServer) -> None:
    first = RedisTaskStore(fakeredis.FakeAsyncRedis(server=server))
    second = RedisTaskStore(fakeredis.FakeAsyncRedis(server=server))
    assert await first.create(make_record("t1"), 2)
    assert await second.create(make_record("t2"), 2)
    assert not await first.create(make_record("t3"), 2)
    assert not await second.create(make_record("t4"), 2)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_two_instances_share_retention_eviction(server: fakeredis.FakeServer) -> None:
    first = RedisTaskStore(fakeredis.FakeAsyncRedis(server=server))
    second = RedisTaskStore(fakeredis.FakeAsyncRedis(server=server))
    assert await first.create(make_record("a1"), 2)
    assert await first.create(make_record("a2"), 2)
    await finish(first, "a1")
    assert await second.create(make_record("a3"), 2)
    await finish(second, "a2")
    assert await first.create(make_record("a4"), 2)
    await finish(first, "a3")
    assert await second.create(make_record("a5"), 2)
    assert await first.get("a1") is None
    assert await first.get("a2") is not None
    assert await second.get("a3") is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_every_task_key_has_expiry_through_lifecycle() -> None:
    client = fakeredis.FakeAsyncRedis()
    store = RedisTaskStore(client)
    assert await store.create(make_record("t1"), 1)
    await assert_every_task_key_expires(client)
    base = await store.get("t1")
    assert base is not None
    assert await store.update(replace(base, status="input_required")) is not None
    await assert_every_task_key_expires(client)
    await finish(store, "t1")
    await assert_every_task_key_expires(client)
    assert await store.create(make_record("t2"), 1)
    await finish(store, "t2")
    assert await store.create(make_record("t3"), 1)
    await finish(store, "t3")
    assert await store.create(make_record("t4"), 1)
    assert await store.get("t1") is None
    await assert_every_task_key_expires(client)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_keeps_record_expiry() -> None:
    client = fakeredis.FakeAsyncRedis()
    store = RedisTaskStore(client)
    await store.create(make_record("t"), None)
    before = await client.pttl("mcp:task:t")
    base = await store.get("t")
    assert base is not None
    await store.update(replace(base, status="input_required"))
    after = await client.pttl("mcp:task:t")
    assert 0 < after <= before


@pytest.mark.unit
@pytest.mark.asyncio
async def test_key_names_follow_pinned_layout_without_raw_owner() -> None:
    client = fakeredis.FakeAsyncRedis()
    store = RedisTaskStore(client)
    await store.create(make_record("t1", owner="alice", status="completed"), 5)
    await store.create(make_record("t2", owner=None), 5)
    digest = hashlib.sha256(b"alice").hexdigest()
    keys = await all_keys(client)
    assert keys == {
        "mcp:task:t1",
        "mcp:task:t2",
        f"mcp:task-owner:{digest}",
        f"mcp:task-finished:{digest}",
        "mcp:task-owner:anonymous",
    }
    assert not any("alice" in key for key in keys)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_with_forged_owner_writes_only_stored_owner_keys() -> None:
    client = fakeredis.FakeAsyncRedis()
    store = RedisTaskStore(client)
    await store.create(make_record("t", owner="alice"), 5)
    base = await store.get("t")
    assert base is not None
    await store.update(replace(base, owner="mallory", status="completed"))
    mallory = hashlib.sha256(b"mallory").hexdigest()
    alice = hashlib.sha256(b"alice").hexdigest()
    assert await client.exists(f"mcp:task-finished:{mallory}") == 0
    assert await client.lrange(f"mcp:task-finished:{alice}", 0, -1) == [b"t"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_issues_single_eval() -> None:
    client = RecordingRedis()
    store = RedisTaskStore(client)
    await store.create(make_record("t"), 5)
    base = await store.get("t")
    assert base is not None
    client.commands.clear()
    await store.update(replace(base, status="completed"))
    assert client.commands == ["eval"]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("decode_responses", [True, False])
async def test_round_trip_with_decode_responses(decode_responses: bool) -> None:
    store = RedisTaskStore(fakeredis.FakeAsyncRedis(decode_responses=decode_responses))
    record = replace(make_record("t"), input_requests={"k": {"m": [1, {}]}})
    assert await store.create(record, 2)
    stored = await store.get("t")
    assert stored == record
    updated = await store.update(replace(stored, status="completed", result={"ok": True, "items": []}))
    assert updated is not None
    assert updated.revision == 1
    assert updated.result == {"ok": True, "items": []}
    assert await store.get("t") == updated


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_reuses_task_id_after_previous_record_expired(clock: Callable[[float], None]) -> None:
    store = RedisTaskStore(fakeredis.FakeAsyncRedis())
    assert await store.create(make_record("t"), 2)
    clock(NOW + 3601)

    reborn = replace(make_record("t"), expires_at=NOW + 7200, created_at="2026-02-02T00:00:00.000Z")
    assert await store.create(reborn, 2)

    stored = await store.get("t")
    assert stored is not None
    assert stored.created_at == "2026-02-02T00:00:00.000Z"
    assert stored.revision == 0


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_terminal_record_counts_as_finished_not_active() -> None:
    store = RedisTaskStore(fakeredis.FakeAsyncRedis())
    assert await store.create(make_record("done1", status="completed"), 1)
    assert await store.create(make_record("live"), 1)
    assert not await store.create(make_record("blocked"), 1)
    assert await store.create(make_record("done2", status="completed"), 1) is False
    assert await store.get("done1") is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_terminal_records_evict_oldest_finished_above_retention_bound() -> None:
    store = RedisTaskStore(fakeredis.FakeAsyncRedis())
    for task_id in ("d1", "d2", "d3"):
        assert await store.create(make_record(task_id, status="completed"), 1)

    assert await store.get("d1") is None
    assert await store.get("d2") is not None
    assert await store.get("d3") is not None


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("status", "bogus"),
        ("expires_at", "inf"),
        ("expires_at", "nan"),
        ("expires_at", "not-a-number"),
        ("result", "{not json"),
        ("revision", "x"),
    ],
)
async def test_get_corrupt_hash_raises_value_error_naming_task_id_only(field: str, value: str) -> None:
    client = fakeredis.FakeAsyncRedis()
    store = RedisTaskStore(client)
    assert await store.create(make_record("t", owner="secret-owner"), None)
    await client.hset("mcp:task:t", field, value)

    with pytest.raises(ValueError, match=r"'t' is corrupt") as excinfo:
        await store.get("t")

    assert excinfo.value.__cause__ is not None
    assert value not in str(excinfo.value)
    assert "secret-owner" not in str(excinfo.value)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_hash_missing_field_raises_value_error() -> None:
    client = fakeredis.FakeAsyncRedis()
    store = RedisTaskStore(client)
    assert await store.create(make_record("t"), None)
    await client.hdel("mcp:task:t", "owner")

    with pytest.raises(ValueError, match="corrupt") as excinfo:
        await store.get("t")

    assert isinstance(excinfo.value.__cause__, KeyError)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_ignores_unknown_field_in_stored_record() -> None:
    client = fakeredis.FakeAsyncRedis()
    store = RedisTaskStore(client)
    await store.create(make_record("t1"), 5)
    await client.hset("mcp:task:t1", "added_in_a_later_minor", "x")

    loaded = await store.get("t1")

    assert loaded == make_record("t1")


async def _run_task_lifecycle(store: RedisTaskStore) -> None:
    for task_id in ("t1", "t2", "t3"):
        assert await store.create(make_record(task_id), 1)
        await finish(store, task_id)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_default_key_prefix_yields_exact_legacy_keys_after_lifecycle() -> None:
    client = fakeredis.FakeAsyncRedis()
    store = RedisTaskStore(client)

    await _run_task_lifecycle(store)

    digest = hashlib.sha256(b"alice").hexdigest()
    assert await all_keys(client) == {
        "mcp:task:t2",
        "mcp:task:t3",
        f"mcp:task-owner:{digest}",
        f"mcp:task-finished:{digest}",
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_custom_key_prefix_leaves_no_default_prefixed_key() -> None:
    client = fakeredis.FakeAsyncRedis()
    store = RedisTaskStore(client, key_prefix="app1:")

    await _run_task_lifecycle(store)

    digest = hashlib.sha256(b"alice").hexdigest()
    assert await all_keys(client) == {
        "app1:task:t2",
        "app1:task:t3",
        f"app1:task-owner:{digest}",
        f"app1:task-finished:{digest}",
    }
    assert await store.get("t3") is not None
    assert await store.get("t1") is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_two_key_prefixes_on_one_redis_have_separate_caps_and_eviction(server: fakeredis.FakeServer) -> None:
    client = fakeredis.FakeAsyncRedis(server=server)
    first = RedisTaskStore(client, key_prefix="a:")
    second = RedisTaskStore(client, key_prefix="b:")
    assert await second.create(make_record("b1"), 1)
    await finish(second, "b1")

    assert await first.create(make_record("a1"), 1)
    assert not await first.create(make_record("a2"), 1)
    assert await second.create(make_record("b2"), 1)
    await finish(first, "a1")
    for task_id in ("a3", "a4"):
        assert await first.create(make_record(task_id), 1)
        await finish(first, task_id)

    assert await first.get("a1") is None
    assert await second.get("b1") is not None
    assert await first.get("b1") is None
    assert await second.get("a3") is None


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["", " ", "a b", "\t", "a*", "a?", "a[", "a]", "a\\b", None, 1])
def test_init_rejects_invalid_key_prefix(bad: object) -> None:
    with pytest.raises(ValueError, match=r"RedisTaskStore\.key_prefix must be"):
        RedisTaskStore(fakeredis.FakeAsyncRedis(), key_prefix=bad)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
