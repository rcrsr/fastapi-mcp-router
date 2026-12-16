"""Shared test doubles and helpers for the store tests; a helper module, not collected by pytest.

Typing of Redis doubles against ``RedisClient``: a real ``redis.asyncio.Redis`` and
``fakeredis.FakeAsyncRedis`` satisfy the protocol with no ty error. Doubles that forward every
command through ``__getattr__`` (``RecordingRedis``, ``_HoldingRedis``, ``_YieldingPipeline``,
``_RecordingPipeline``) and the ``MagicMock`` clients in tests/test_redis_session.py are waived:
they answer any attribute dynamically, so ty cannot match their signatures to the protocol.
"""

import asyncio
import contextlib
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, fields, replace
from datetime import datetime
from typing import Literal, cast

import fakeredis

from fastapi_mcp_router import (
    InMemorySessionStore,
    InMemoryTaskStore,
    RedisSessionStore,
    SessionStore,
    TaskRecord,
    TaskStore,
)
from fastapi_mcp_router import tasks as tasks_module
from fastapi_mcp_router.exceptions import TaskExistsError, TaskLimitError
from fastapi_mcp_router.tasks import _TaskSupervisor


class JsonRoundTripTaskStore(TaskStore):
    """Test-only store that persists each record as a JSON string."""

    def __init__(self) -> None:
        self._data: dict[str, str] = {}
        self._finished: list[str] = []

    @staticmethod
    def _dump(record: TaskRecord) -> str:
        """Serialize a record with its datetimes as ISO-8601 strings."""
        data = {f.name: getattr(record, f.name) for f in fields(TaskRecord)}
        return json.dumps({k: v.isoformat() if isinstance(v, datetime) else v for k, v in data.items()})

    @staticmethod
    def _load(raw: str) -> TaskRecord:
        data = json.loads(raw)
        for name in ("created_at", "last_updated_at", "expires_at"):
            data[name] = datetime.fromisoformat(data[name])
        return TaskRecord(**data)

    def _live(self) -> list[TaskRecord]:
        return [r for r in map(self._load, self._data.values()) if tasks_module._utc_now() < r.expires_at]

    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        live = {r.task_id for r in self._live()}
        self._data = {k: v for k, v in self._data.items() if k in live}
        if record.task_id in self._data:
            raise TaskExistsError("duplicate")
        active = [r for r in self._live() if r.owner == record.owner and not r.is_terminal]
        if max_active is not None and len(active) >= max_active:
            raise TaskLimitError("cap")
        self._data[record.task_id] = self._dump(replace(record, revision=0))
        self._evict(record.owner, max_active)

    def _evict(self, owner: str | None, max_active: int | None) -> None:
        if max_active is None:
            return
        owned = {r.task_id for r in self._live() if r.owner == owner}
        for task_id in [t for t in self._finished if t in owned]:
            if len(owned) <= 2 * max_active:
                break
            del self._data[task_id]
            self._finished.remove(task_id)
            owned.discard(task_id)

    async def get(self, task_id: str) -> TaskRecord | None:
        raw = self._data.get(task_id)
        if raw is None:
            return None
        record = self._load(raw)
        return record if tasks_module._utc_now() < record.expires_at else None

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
        self._data[new.task_id] = self._dump(new)
        if new.is_terminal:
            self._finished.append(new.task_id)
        return self._load(self._data[new.task_id])


class _YieldingPipeline:
    """Pipeline wrapper whose execute yields to the event loop first."""

    def __init__(self, pipeline: object) -> None:
        self._pipeline = pipeline

    def __getattr__(self, name: str) -> object:
        return getattr(self._pipeline, name)

    async def execute(self) -> list[object]:
        await asyncio.sleep(0)
        return await self._pipeline.execute()  # ty: ignore[missing-attribute]


class YieldingRedis(fakeredis.FakeAsyncRedis):
    """FakeAsyncRedis that yields to the event loop around get and before eval, hgetall and pipeline execute.

    fakeredis never suspends, so gathered calls would run back to back; yielding lets a
    read-then-write sequence interleave and lose the race, like on a network. get yields both
    before and after the read, so a reader holds a stale value while another writer commits.
    """

    async def get(self, name, **kwargs):
        await asyncio.sleep(0)
        value = await super().get(name, **kwargs)
        await asyncio.sleep(0)
        return value

    async def eval(self, script, numkeys, *keys_and_args):
        await asyncio.sleep(0)
        return await super().eval(script, numkeys, *keys_and_args)

    async def hgetall(self, name):
        await asyncio.sleep(0)
        return await super().hgetall(name)

    def pipeline(self, *args, **kwargs):
        return _YieldingPipeline(super().pipeline(*args, **kwargs))


@dataclass(frozen=True)
class RedisFault:
    """One injected failure: the round trip that fails, whether the server applied it, and the error raised.

    Attributes:
        at: Zero-based index of the round trip to fail; a pipeline execute is one round trip.
        when: ``"before"`` raises without applying the command; ``"after"`` applies it, then raises.
        error: Exception type to raise.
    """

    at: int
    when: Literal["before", "after"]
    error: type[Exception]


class _FaultyPipeline:
    """Pipeline wrapper whose execute is one fault-injectable round trip."""

    def __init__(self, pipeline: object, client: "FaultyRedis") -> None:
        self._pipeline = pipeline
        self._client = client

    def __getattr__(self, name: str) -> object:
        return getattr(self._pipeline, name)

    async def execute(self, *args: object, **kwargs: object) -> list[object]:
        run = cast("Callable[..., Awaitable[list[object]]]", self._pipeline.execute)  # ty: ignore[missing-attribute]
        return cast("list[object]", await self._client.round_trip(lambda: run(*args, **kwargs)))


class FaultyRedis(fakeredis.FakeAsyncRedis):
    """FakeAsyncRedis that counts round trips and fails the one named by an armed ``RedisFault``.

    Every client command and every pipeline execute is one round trip. A pipeline's queued commands
    are not trips of their own, so ``"after"`` on a transactional pipeline leaves it applied whole.
    ``pipeline_transactions`` records whether each pipeline created was a MULTI/EXEC transaction.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fault: RedisFault | None = None
        self.round_trips = 0
        self.pipeline_transactions: list[bool] = []

    def arm(self, fault: RedisFault | None) -> None:
        """Count round trips from zero and fail the one ``fault`` names; None only counts."""
        self.fault = fault
        self.round_trips = 0

    async def round_trip(self, run: Callable[[], Awaitable[object]]) -> object:
        """Run one round trip, failing before or after it when the armed fault names this index."""
        index = self.round_trips
        self.round_trips += 1
        fault = self.fault if self.fault is not None and self.fault.at == index else None
        if fault is not None and fault.when == "before":
            raise fault.error(f"injected before round trip {index}")
        result = await run()
        if fault is not None:
            raise fault.error(f"injected after round trip {index}")
        return result

    async def execute_command(self, *args, **options):
        command = super().execute_command
        return await self.round_trip(lambda: command(*args, **options))

    def pipeline(self, *args, **kwargs):
        pipe = super().pipeline(*args, **kwargs)
        self.pipeline_transactions.append(bool(pipe.is_transaction))
        return _FaultyPipeline(pipe, self)


class _RecordingPipeline:
    """Pipeline wrapper that records the name of every queued command."""

    def __init__(self, pipeline: object, commands: list[str], scripts: list[str]) -> None:
        self._pipeline = pipeline
        self._commands = commands
        self._scripts = scripts

    def __getattr__(self, name: str) -> object:
        attr = getattr(self._pipeline, name)
        if not callable(attr) or name == "execute":
            return attr

        def recorded(*args: object, **kwargs: object) -> object:
            self._commands.append(_command_name(name, args))
            if name == "eval":
                self._scripts.append(str(args[0]))
            return attr(*args, **kwargs)

        return recorded


def _command_name(method: str, args: tuple[object, ...]) -> str:
    """Return the Redis command a client method issues; execute_command carries it as its first argument."""
    if method == "execute_command" and args:
        return str(args[0]).lower()
    return method


class RecordingRedis:
    """Wraps a Redis client (default: a new FakeAsyncRedis) and records every command name, pipelined ones included."""

    def __init__(self, client: object | None = None) -> None:
        self.client = cast("fakeredis.FakeAsyncRedis", client) if client is not None else fakeredis.FakeAsyncRedis()
        self.commands: list[str] = []
        self.scripts: list[str] = []
        self.script_keys: list[tuple[int, tuple[object, ...]]] = []

    def __getattr__(self, name: str) -> object:
        attr = getattr(self.client, name)
        if not callable(attr):
            return attr
        if name == "pipeline":
            return lambda *args, **kwargs: _RecordingPipeline(attr(*args, **kwargs), self.commands, self.scripts)

        def recorded(*args: object, **kwargs: object) -> object:
            self.commands.append(_command_name(name, args))
            if name == "eval":
                self.scripts.append(str(args[0]))
                numkeys = int(args[1])  # type: ignore[call-overload]  # ty:ignore[invalid-argument-type]
                self.script_keys.append((numkeys, tuple(args[2 : 2 + numkeys])))
            return attr(*args, **kwargs)

        return recorded


class PushSessionStore(InMemorySessionStore):
    """A store whose wait_for_messages wakes on an enqueue instead of polling."""

    def __init__(self) -> None:
        super().__init__()
        self._wakes: dict[str, asyncio.Event] = {}
        self.waits = 0
        self.dequeues = 0

    def wake(self, session_id: str) -> asyncio.Event:
        """Return the wake event of ``session_id``, creating it on first use."""
        return self._wakes.setdefault(session_id, asyncio.Event())

    async def enqueue_message(self, session_id: str, message: dict) -> None:
        await super().enqueue_message(session_id, message)
        self.wake(session_id).set()

    async def dequeue_messages(self, session_id: str) -> list[dict]:
        self.dequeues += 1
        return await super().dequeue_messages(session_id)

    async def wait_for_messages(self, session_id: str, timeout_seconds: float) -> list[dict]:
        self.waits += 1
        queued = await super().dequeue_messages(session_id)
        if queued:
            return queued
        wake = self.wake(session_id)
        wake.clear()
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(wake.wait(), timeout_seconds)
        return await super().dequeue_messages(session_id)


class EarlyWaitSessionStore(InMemorySessionStore):
    """A store whose wait returns [] at once or raises the given error, counting waits."""

    def __init__(self, error: Exception | None = None) -> None:
        super().__init__()
        self.error = error
        self.waits = 0

    async def wait_for_messages(self, session_id: str, timeout_seconds: float) -> list[dict]:
        self.waits += 1
        if self.error is not None:
            raise self.error
        return []


class ScriptedWaitSessionStore(InMemorySessionStore):
    """A store whose wait raises per a script of booleans (True raises), then delegates."""

    def __init__(self, script: list[bool]) -> None:
        super().__init__()
        self.script = script
        self.waits = 0

    async def wait_for_messages(self, session_id: str, timeout_seconds: float) -> list[dict[str, object]]:
        self.waits += 1
        if self.script and self.script.pop(0):
            raise ConnectionError("wait down")
        return await super().wait_for_messages(session_id, timeout_seconds)


ROOTS_REQUEST: dict[str, object] = {"method": "roots/list", "params": {}}
TaskEvent = tuple[str, datetime, dict[str, object], object, object]


def roots_answer(name: str) -> dict[str, object]:
    return {"roots": [{"uri": f"file:///{name}"}]}


def new_supervisor(
    *, max_tasks_per_caller: int | None = None, store: TaskStore | None = None
) -> tuple[_TaskSupervisor, list[TaskEvent]]:
    events: list[TaskEvent] = []

    def record_event(record: TaskRecord) -> None:
        events.append((record.status, record.last_updated_at, dict(record.input_requests), record.result, record.error))

    supervisor = _TaskSupervisor(
        store if store is not None else InMemoryTaskStore(),
        max_tasks_per_caller=max_tasks_per_caller,
        shutdown_event=None,
        on_change=record_event,
    )
    return supervisor, events


async def start_task(
    supervisor: _TaskSupervisor, owner: str = "a"
) -> tuple[TaskRecord, asyncio.Task[dict[str, object]]]:
    async def run() -> dict[str, object]:
        await asyncio.sleep(60)
        return {}

    runner = asyncio.ensure_future(run())
    return await supervisor.start(owner, runner), runner


async def all_keys(client: fakeredis.FakeAsyncRedis) -> set[str]:
    """Return every key in the fake Redis as text."""
    return {key.decode() if isinstance(key, bytes) else key for key in await client.keys("*")}


async def expire_redis_session(store: SessionStore, session_id: str) -> None:
    """Expire a RedisSessionStore session by giving its key a 1 ms life and sleeping past it."""
    assert isinstance(store, RedisSessionStore)
    await store._redis.pexpire(store._session_key(session_id), 1)  # ty: ignore[missing-attribute]
    await asyncio.sleep(0.05)


async def elapse_redis_session(store: SessionStore, session_id: str, seconds: float) -> None:
    """Age a RedisSessionStore session by lowering its key's remaining life by ``seconds``.

    Ends the session as expire_redis_session does when nothing is left.
    """
    assert isinstance(store, RedisSessionStore)
    key = store._session_key(session_id)
    remaining_ms = await store._redis.pttl(key)  # ty: ignore[missing-attribute]
    left_ms = remaining_ms - int(seconds * 1000)
    if left_ms <= 0:
        await expire_redis_session(store, session_id)
        return
    await store._redis.pexpire(key, left_ms)  # ty: ignore[missing-attribute]
