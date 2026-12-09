"""Contract tests for TaskRecord and the TaskStore implementations."""

import asyncio
import json
from collections.abc import Callable
from dataclasses import asdict, fields, replace
from types import SimpleNamespace

import fakeredis
import pytest

import fastapi_mcp_router
from fastapi_mcp_router import InMemoryTaskStore, RedisTaskStore, TaskRecord, TaskStore
from fastapi_mcp_router import redis_task_store as redis_task_store_module
from fastapi_mcp_router import tasks as tasks_module
from fastapi_mcp_router.tasks import TaskStatus

NOW = 1_000_000.0
TS = "2026-01-01T00:00:00.000Z"
_TERMINAL = {"completed", "failed", "cancelled"}


class _JsonRoundTripTaskStore(TaskStore):
    """Test-only store that persists each record as a JSON string."""

    def __init__(self) -> None:
        self._data: dict[str, str] = {}

    @staticmethod
    def _load(raw: str) -> TaskRecord:
        return TaskRecord(**json.loads(raw))

    def _live(self) -> list[TaskRecord]:
        return [r for r in map(self._load, self._data.values()) if tasks_module.time.time() < r.expires_at]

    async def create(self, record: TaskRecord, max_active: int | None) -> bool:
        live = {r.task_id for r in self._live()}
        self._data = {k: v for k, v in self._data.items() if k in live}
        if record.task_id in self._data:
            raise ValueError("duplicate")
        active = [r for r in self._live() if r.owner == record.owner and not r.is_terminal]
        if max_active is not None and len(active) >= max_active:
            return False
        self._data[record.task_id] = json.dumps(asdict(replace(record, revision=0)))
        return True

    async def get(self, task_id: str) -> TaskRecord | None:
        raw = self._data.get(task_id)
        if raw is None:
            return None
        record = self._load(raw)
        return record if tasks_module.time.time() < record.expires_at else None

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        stored = await self.get(record.task_id)
        if stored is None or stored.is_terminal or stored.revision != record.revision:
            return None
        new = replace(
            stored,
            status=record.status,
            last_updated_at=record.last_updated_at,
            input_requests=record.input_requests,
            input_responses=record.input_responses,
            result=record.result,
            error=record.error,
            revision=stored.revision + 1,
        )
        self._data[new.task_id] = json.dumps(asdict(new))
        return self._load(self._data[new.task_id])


@pytest.fixture(name="clock", autouse=True)
def clock_fixture(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    state = {"now": NOW}
    fake_time = SimpleNamespace(time=lambda: state["now"])
    monkeypatch.setattr(tasks_module, "time", fake_time)
    monkeypatch.setattr(redis_task_store_module, "time", fake_time)

    def set_now(value: float) -> None:
        state["now"] = value

    return set_now


class _YieldingRedis:
    """Fake Redis client that yields to the event loop before each command.

    fakeredis never suspends, so gathered calls would run back to back; yielding first
    lets a Python-side read-then-write interleave and lose the race.
    """

    def __init__(self) -> None:
        self._client = fakeredis.FakeAsyncRedis()

    async def eval(self, script: str, numkeys: int, *keys_and_args: str | int) -> object:
        await asyncio.sleep(0)
        return await self._client.eval(script, numkeys, *keys_and_args)

    async def hgetall(self, name: str) -> dict[str | bytes, str | bytes]:
        await asyncio.sleep(0)
        return await self._client.hgetall(name)


def _redis_store() -> TaskStore:
    return RedisTaskStore(_YieldingRedis())


@pytest.fixture(
    name="store",
    params=[InMemoryTaskStore, _JsonRoundTripTaskStore, _redis_store],
    ids=["memory", "json", "redis"],
)
def store_fixture(request: pytest.FixtureRequest) -> TaskStore:
    return request.param()


@pytest.fixture(name="retention_store", params=[InMemoryTaskStore, _redis_store], ids=["memory", "redis"])
def retention_store_fixture(request: pytest.FixtureRequest) -> TaskStore:
    return request.param()


def make_record(
    task_id: str,
    owner: str | None = "alice",
    input_requests: dict[str, dict[str, object]] | None = None,
    result: dict[str, object] | None = None,
) -> TaskRecord:
    return TaskRecord(
        task_id=task_id,
        owner=owner,
        created_at=TS,
        last_updated_at=TS,
        expires_at=NOW + 3600,
        input_requests=input_requests or {},
        result=result,
    )


async def finish(store: TaskStore, task_id: str, status: TaskStatus = "completed") -> None:
    current = await store.get(task_id)
    assert current is not None
    assert await store.update(replace(current, status=status)) is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cap_is_per_owner_anonymous_share_and_terminal_frees_slot(store: TaskStore) -> None:
    assert await store.create(make_record("a1"), 2)
    assert await store.create(make_record("a2"), 2)
    assert not await store.create(make_record("a3"), 2)
    assert await store.create(make_record("b1", owner="bob"), 2)
    assert await store.create(make_record("n1", owner=None), 2)
    assert await store.create(make_record("n2", owner=None), 2)
    assert not await store.create(make_record("n3", owner=None), 2)
    await finish(store, "a1")
    await finish(store, "a2", "failed")
    assert await store.create(make_record("a4"), 2)
    assert await store.create(make_record("a5"), 2)
    assert not await store.create(make_record("a6"), 2)
    assert await store.get("a3") is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_duplicate_task_id_raises(store: TaskStore) -> None:
    await store.create(make_record("t"), None)
    with pytest.raises(ValueError):
        await store.create(make_record("t"), None)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_from_same_revision_second_loses(store: TaskStore) -> None:
    await store.create(make_record("t"), None)
    base = await store.get("t")
    assert base is not None
    first = await store.update(replace(base, status="input_required", input_requests={"k": {"m": 1}}))
    second = await store.update(replace(base, status="input_required", input_requests={"k": {"m": 2}}))
    assert first is not None
    assert first.revision == base.revision + 1
    assert second is None
    kept = await store.get("t")
    assert kept is not None
    assert kept.input_requests == {"k": {"m": 1}}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_terminal_record_returns_none(store: TaskStore) -> None:
    await store.create(make_record("t"), None)
    await finish(store, "t", "cancelled")
    terminal = await store.get("t")
    assert terminal is not None
    # Matching revision, so only the terminal check can refuse it.
    assert await store.update(replace(terminal, status="working")) is None
    again = await store.get("t")
    assert again is not None
    assert again.status == "cancelled"
    assert again.revision == terminal.revision


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_with_forged_owner_keeps_stored_owner_accounting(store: TaskStore) -> None:
    assert await store.create(make_record("t", owner="alice"), 1)
    base = await store.get("t")
    assert base is not None
    assert await store.update(replace(base, owner="mallory", status="completed")) is not None
    assert await store.create(make_record("u", owner="alice"), 1)
    assert await store.create(make_record("m1", owner="mallory"), 1)
    assert not await store.create(make_record("m2", owner="mallory"), 1)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_cannot_change_owner_or_expires_at(store: TaskStore) -> None:
    await store.create(make_record("t"), None)
    base = await store.get("t")
    assert base is not None
    updated = await store.update(
        replace(base, owner="mallory", expires_at=base.expires_at + 999, created_at="x", task_id="t", status="failed")
    )
    assert updated is not None
    assert updated.owner == "alice"
    assert updated.expires_at == base.expires_at
    assert updated.created_at == TS
    assert updated.status == "failed"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_expiry_boundary_is_inclusive_and_frees_cap(store: TaskStore, clock: Callable[[float], None]) -> None:
    await store.create(make_record("t"), 1)
    clock(NOW + 3600 - 0.001)
    assert await store.get("t") is not None
    clock(NOW + 3600)
    assert await store.get("t") is None
    base = make_record("t")
    assert await store.update(base) is None
    assert await store.create(make_record("u"), 1)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_returned_record_mutation_does_not_leak(store: TaskStore) -> None:
    await store.create(make_record("t", input_requests={"k": {"a": 1}}), None)
    first = await store.get("t")
    assert first is not None
    first.input_requests["k"]["a"] = 99
    first.input_requests["new"] = {}
    second = await store.get("t")
    assert second is not None
    assert second.input_requests == {"k": {"a": 1}}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_input_record_mutation_after_create_does_not_leak(store: TaskStore) -> None:
    record = make_record("t", input_requests={"k": {"a": 1}})
    await store.create(record, None)
    record.input_requests["k"]["a"] = 5
    stored = await store.get("t")
    assert stored is not None
    assert stored.input_requests == {"k": {"a": 1}}


@pytest.mark.unit
def test_task_record_fields_are_pinned_and_json_serializable() -> None:
    assert {f.name for f in fields(TaskRecord)} == {
        "task_id",
        "owner",
        "created_at",
        "last_updated_at",
        "expires_at",
        "status",
        "input_requests",
        "input_responses",
        "result",
        "error",
        "revision",
    }
    record = make_record("t", input_requests={"k": {"a": 1}}, result={"x": 1})
    assert json.loads(json.dumps(asdict(record)))["task_id"] == "t"
    assert not record.is_terminal
    assert replace(record, status="failed").is_terminal


@pytest.mark.unit
@pytest.mark.asyncio
async def test_retention_follows_finish_order(retention_store: TaskStore) -> None:
    store = retention_store
    for name in ("t1", "t2"):
        assert await store.create(make_record(name), 2)
    await finish(store, "t2")  # finishes first although created second
    await finish(store, "t1")
    assert await store.create(make_record("t3"), 2)
    assert await store.create(make_record("t4"), 2)
    # 4 held == bound; the next create evicts t2 (finished first), not t1.
    await finish(store, "t3")
    assert await store.create(make_record("t5"), 2)
    assert await store.get("t2") is None
    assert await store.get("t1") is not None
    # Non-terminal records are never evicted.
    assert await store.get("t4") is not None
    assert await store.get("t5") is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_retention_is_per_owner_and_spares_non_terminal(retention_store: TaskStore) -> None:
    store = retention_store
    assert await store.create(make_record("b1", owner="bob"), 1)
    await finish(store, "b1")
    assert await store.create(make_record("a1"), 1)
    assert await store.create(make_record("b2", owner="bob"), 1)
    assert await store.get("b1") is not None  # bob holds 2 == bound
    await finish(store, "a1")
    assert await store.create(make_record("a2"), 1)
    assert await store.create(make_record("a3"), 1) is False
    assert await store.get("a2") is not None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_concurrent_at_cap_stores_exactly_one(store: TaskStore) -> None:
    results = await asyncio.gather(store.create(make_record("c1"), 1), store.create(make_record("c2"), 1))
    assert sorted(results) == [False, True]
    stored = [await store.get("c1"), await store.get("c2")]
    assert sum(record is not None for record in stored) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_concurrent_same_revision_one_wins(store: TaskStore) -> None:
    await store.create(make_record("t"), None)
    base = await store.get("t")
    assert base is not None
    results = await asyncio.gather(
        store.update(replace(base, status="input_required", input_requests={"k": {"m": 1}})),
        store.update(replace(base, status="input_required", input_requests={"k": {"m": 2}})),
    )
    assert sum(result is not None for result in results) == 1
    kept = await store.get("t")
    assert kept is not None
    assert kept.revision == base.revision + 1


@pytest.mark.unit
def test_public_exports() -> None:
    for name in ("TaskRecord", "TaskStore", "InMemoryTaskStore", "RedisTaskStore"):
        assert name in fastapi_mcp_router.__all__
        assert hasattr(fastapi_mcp_router, name)


@pytest.mark.unit
def test_public_exports_include_tool_call_request() -> None:
    assert "tool_call_request" in fastapi_mcp_router.__all__
    assert hasattr(fastapi_mcp_router, "tool_call_request")
    assert "ToolCallRequest" not in fastapi_mcp_router.__all__


@pytest.mark.unit
def test_in_memory_store_holds_no_asyncio_primitives() -> None:
    store = InMemoryTaskStore()
    banned = (asyncio.Lock, asyncio.Event, asyncio.Condition, asyncio.Semaphore)
    assert not [k for k, v in vars(store).items() if isinstance(v, banned)]
