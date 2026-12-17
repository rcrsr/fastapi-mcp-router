"""Unit tests for TaskRecord and the bundled task stores; guarantee checks are in tests/test_store_contract.py."""

import asyncio
from collections.abc import Callable
from dataclasses import asdict, fields, replace
from datetime import UTC, datetime

import pytest

import fastapi_mcp_router
from fastapi_mcp_router import InMemoryTaskStore, RedisTaskStore, TaskLimitError, TaskRecord, TaskStore
from fastapi_mcp_router import tasks as tasks_module
from tests.store_doubles import JsonRoundTripTaskStore, YieldingRedis

NOW = 1_000_000.0
TS = datetime(2026, 1, 1, tzinfo=UTC)


def at(epoch: float) -> datetime:
    return datetime.fromtimestamp(epoch, UTC)


_TERMINAL = {"completed", "failed", "cancelled"}


@pytest.fixture(name="clock", autouse=True)
def clock_fixture(monkeypatch: pytest.MonkeyPatch) -> Callable[[float], None]:
    state = {"now": NOW}
    monkeypatch.setattr(tasks_module, "_utc_now", lambda: at(state["now"]))

    def set_now(value: float) -> None:
        state["now"] = value

    return set_now


def _redis_store() -> TaskStore:
    return RedisTaskStore(redis_client=YieldingRedis())


@pytest.fixture(
    name="store",
    params=[InMemoryTaskStore, JsonRoundTripTaskStore, _redis_store],
    ids=["memory", "json", "redis"],
)
def store_fixture(request: pytest.FixtureRequest) -> TaskStore:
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
        expires_at=at(NOW + 3600),
        input_requests=input_requests or {},
        result=result,
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_with_forged_owner_keeps_stored_owner_accounting(store: TaskStore) -> None:
    await store.create(make_record("t", owner="alice"), 1)
    base = await store.get("t")
    assert base is not None
    assert await store.update(replace(base, owner="mallory", status="completed")) is not None
    await store.create(make_record("u", owner="alice"), 1)
    await store.create(make_record("m1", owner="mallory"), 1)
    with pytest.raises(TaskLimitError):
        await store.create(make_record("m2", owner="mallory"), 1)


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
    await store.create(make_record("u"), 1)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_update_of_an_id_never_created_returns_none(store: TaskStore) -> None:
    assert await store.update(make_record("ghost")) is None
    assert await store.get("ghost") is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_expired_active_and_finished_tasks_of_one_owner_both_free_their_slots(
    store: TaskStore, clock: Callable[[float], None]
) -> None:
    await store.create(make_record("a-active"), 2)
    await store.create(make_record("b-finished"), 2)
    assert await store.update(replace(make_record("b-finished"), status="completed")) is not None

    clock(NOW + 3600)
    for task_id in ("c", "d"):
        await store.create(replace(make_record(task_id), expires_at=at(NOW + 7200)), 2)

    assert await store.get("c") is not None
    assert await store.get("d") is not None
    with pytest.raises(TaskLimitError):
        await store.create(replace(make_record("e"), expires_at=at(NOW + 7200)), 2)


@pytest.mark.unit
def test_task_record_fields_are_pinned() -> None:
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
    assert asdict(record)["task_id"] == "t"
    assert not record.is_terminal
    assert replace(record, status="failed").is_terminal


@pytest.mark.unit
def test_public_exports() -> None:
    for name in ("TaskRecord", "TaskStore", "InMemoryTaskStore", "RedisTaskStore"):
        assert name in fastapi_mcp_router.__all__
        assert hasattr(fastapi_mcp_router, name)


@pytest.mark.unit
def test_in_memory_store_holds_no_asyncio_primitives() -> None:
    store = InMemoryTaskStore()
    banned = (asyncio.Lock, asyncio.Event, asyncio.Condition, asyncio.Semaphore)
    assert not [k for k, v in vars(store).items() if isinstance(v, banned)]
