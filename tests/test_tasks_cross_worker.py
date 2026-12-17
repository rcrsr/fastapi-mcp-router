"""Cross-worker task scenarios: two supervisors, standing in for two workers, share one store.

``CROSS_WORKER_SCENARIOS`` is reused by the real-Redis variant in ``tests/test_redis_live.py``.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable

import pytest

from fastapi_mcp_router import InMemoryTaskStore, MCPError, TaskRecord, TaskStore
from fastapi_mcp_router import tasks as tasks_module
from tests.store_doubles import ROOTS_REQUEST, new_supervisor, roots_answer, start_task

_TASKS_LOGGER = "fastapi_mcp_router.tasks"
_WAIT_POLLS = 40
_FAULTY_TICKS = 3


class _YieldingTaskStore(TaskStore):
    """Single-use wrapper that suspends around every call, so concurrent workers interleave."""

    def __init__(self, inner: TaskStore) -> None:
        self._inner = inner

    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        await asyncio.sleep(0)
        await self._inner.create(record, max_active)
        await asyncio.sleep(0)

    async def get(self, task_id: str) -> TaskRecord | None:
        await asyncio.sleep(0)
        result = await self._inner.get(task_id)
        await asyncio.sleep(0)
        return result

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        await asyncio.sleep(0)
        result = await self._inner.update(record)
        await asyncio.sleep(0)
        return result


class _FaultyView(TaskStore):
    """One worker's view of the shared store whose next ``faults`` reads raise or hang."""

    def __init__(self, inner: TaskStore, mode: str) -> None:
        self._inner = inner
        self._mode = mode
        self.faults = 0
        self.in_flight = 0
        self.runner_done_at_first_good_read: bool | None = None
        self.runner: asyncio.Task[dict[str, object]] | None = None

    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        await self._inner.create(record, max_active)

    async def get(self, task_id: str) -> TaskRecord | None:
        if self.faults > 0:
            self.faults -= 1
            if self._mode == "raise":
                raise ConnectionError("store unreachable")
            self.in_flight += 1
            try:
                await asyncio.sleep(3600)
            finally:
                self.in_flight -= 1
        if self.runner is not None and self.runner_done_at_first_good_read is None:
            self.runner_done_at_first_good_read = self.runner.done()
        return await self._inner.get(task_id)

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        return await self._inner.update(record)


class _Captured(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.DEBUG)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def _poll() -> float:
    return tasks_module._TASK_WATCH_POLL_SECONDS


async def _until(condition: Callable[[], Awaitable[bool] | bool], what: str) -> None:
    async def satisfied() -> bool:
        outcome = condition()
        return await outcome if isinstance(outcome, Awaitable) else outcome

    for _ in range(_WAIT_POLLS * 4):
        if await satisfied():
            return
        await asyncio.sleep(_poll() / 4)
    pytest.fail(f"timed out waiting for {what}")


async def _stored(store: TaskStore, task_id: str) -> TaskRecord:
    record = await store.get(task_id)
    assert record is not None
    return record


async def _teardown(*tasks: asyncio.Task[dict[str, object]] | asyncio.Task[None] | None) -> None:
    """Cancel every given runner or watcher and wait until each has finished."""
    live = [task for task in tasks if task is not None]
    for task in live:
        task.cancel()
    await asyncio.gather(*live, return_exceptions=True)


async def scenario_remote_cancel_stops_the_runner_of_the_other_worker(store: TaskStore) -> None:
    worker_a, events_a = new_supervisor(store=store)
    worker_b, _ = new_supervisor(store=store)
    record, runner = await start_task(worker_a, "owner")
    watcher = worker_a._runtimes[record.task_id].watcher
    assert watcher is not None

    with pytest.raises(MCPError) as foreign:
        await worker_b.cancel(record.task_id, "intruder")
    assert foreign.value.code == -32602
    assert "Unknown task" in foreign.value.message
    assert await _stored(store, record.task_id) == record
    assert not runner.done()

    with pytest.raises(MCPError) as foreign_answer:
        await worker_b.answer(record.task_id, "intruder", {"k": roots_answer("intruder")})
    assert foreign_answer.value.code == -32602
    assert "Unknown task" in foreign_answer.value.message
    assert await _stored(store, record.task_id) == record

    await worker_b.cancel(record.task_id, "owner")
    done, _ = await asyncio.wait({runner}, timeout=_WAIT_POLLS * _poll())
    assert done, "the runner of worker A was not cancelled"
    assert runner.cancelled()
    await _until(lambda: watcher.done() and not worker_a._runtimes, "worker A to release the task")
    await asyncio.sleep(3 * _poll())

    assert [event[0] for event in events_a] == ["cancelled"]
    assert (await _stored(store, record.task_id)).status == "cancelled"
    await _teardown(runner, watcher)


async def scenario_remote_answer_wakes_the_wait_of_the_other_worker(store: TaskStore) -> None:
    worker_a, events_a = new_supervisor(store=store)
    worker_b, _ = new_supervisor(store=store)
    record, runner = await start_task(worker_a, "owner")
    watcher = worker_a._runtimes[record.task_id].watcher
    wait = asyncio.ensure_future(worker_a.await_input(record.task_id, "k", ROOTS_REQUEST))
    await _until(lambda: _is_input_required(store, record.task_id), "the input request to be stored")

    await worker_b.answer(record.task_id, "owner", {"k": roots_answer("remote")})

    assert await asyncio.wait_for(wait, timeout=_WAIT_POLLS * _poll()) == roots_answer("remote")
    await asyncio.sleep(3 * _poll())
    stored = await _stored(store, record.task_id)
    assert stored.status == "working"
    assert stored.input_requests == {}
    assert [event[0] for event in events_a] == ["input_required", "working"]
    await _teardown(runner, watcher)


async def _is_input_required(store: TaskStore, task_id: str) -> bool:
    return (await _stored(store, task_id)).status == "input_required"


async def _race_cancel_against_completion(store: TaskStore) -> set[str]:
    """Race a cancel against a finish at every lead and return the terminal statuses seen."""
    statuses: set[str] = set()
    for lead in range(-3, 8):
        worker_a, events_a = new_supervisor(store=store)
        worker_b, _ = new_supervisor(store=store)
        record, runner = await start_task(worker_a, "owner")
        watcher = worker_a._runtimes[record.task_id].watcher

        async def finish_after(yields: int, worker=worker_a, task_id=record.task_id) -> bool:
            for _ in range(yields):
                await asyncio.sleep(0)
            return await worker.finish(task_id, "completed", result={"ok": True})

        async def cancel_after(yields: int, worker=worker_b, task_id=record.task_id) -> None:
            for _ in range(yields):
                await asyncio.sleep(0)
            await worker.cancel(task_id, "owner")

        finished, _ = await asyncio.gather(finish_after(max(lead, 0)), cancel_after(max(-lead, 0)))
        stored = await _stored(store, record.task_id)
        await asyncio.sleep(3 * _poll())

        assert stored.revision == 1, f"lead={lead}"
        assert await _stored(store, record.task_id) == stored
        assert finished is (stored.status == "completed"), f"lead={lead}"
        terminal = [event for event in events_a if event[0] in {"completed", "failed", "cancelled"}]
        assert terminal == [(stored.status, stored.last_updated_at, {}, stored.result, stored.error)], f"lead={lead}"
        statuses.add(stored.status)
        await _teardown(runner, watcher)
    return statuses


async def scenario_cancel_racing_completion_writes_one_terminal_state(store: TaskStore) -> None:
    await _race_cancel_against_completion(store)


async def _watcher_failure_mid_cancel(store: TaskStore, mode: str) -> None:
    view = _FaultyView(store, mode)
    worker_a, _ = new_supervisor(store=view)
    worker_b, _ = new_supervisor(store=store)
    record, runner = await start_task(worker_a, "owner")
    view.runner = runner
    logger = logging.getLogger(_TASKS_LOGGER)
    captured = _Captured()
    previous_level = logger.level
    logger.setLevel(logging.DEBUG)
    logger.addHandler(captured)
    try:
        view.faults = _FAULTY_TICKS
        await worker_b.cancel(record.task_id, "owner")
        done, _ = await asyncio.wait({runner}, timeout=(_FAULTY_TICKS * 4 + _WAIT_POLLS) * _poll())
        assert done, "the runner of worker A was not cancelled"
        await asyncio.sleep(3 * _poll())
    finally:
        logger.removeHandler(captured)
        logger.setLevel(previous_level)

    failures = [r for r in captured.records if "Task watcher tick failed" in r.getMessage()]
    assert [r.levelno for r in failures] == [logging.ERROR] + [logging.DEBUG] * (_FAULTY_TICKS - 1)
    assert failures[0].getMessage().startswith("Task watcher tick failed for task")
    assert all(r.getMessage().startswith("Task watcher tick failed again") for r in failures[1:])
    assert runner.cancelled()
    assert view.runner_done_at_first_good_read is False
    assert view.in_flight == 0


async def scenario_watcher_read_failure_mid_cancel_logs_once_then_recovers(store: TaskStore) -> None:
    await _watcher_failure_mid_cancel(store, "raise")


async def scenario_watcher_read_timeout_mid_cancel_cancels_the_hung_read(store: TaskStore) -> None:
    await _watcher_failure_mid_cancel(store, "hang")


CROSS_WORKER_SCENARIOS: tuple[Callable[[TaskStore], Awaitable[None]], ...] = (
    scenario_remote_cancel_stops_the_runner_of_the_other_worker,
    scenario_remote_answer_wakes_the_wait_of_the_other_worker,
    scenario_cancel_racing_completion_writes_one_terminal_state,
    scenario_watcher_read_failure_mid_cancel_logs_once_then_recovers,
    scenario_watcher_read_timeout_mid_cancel_cancels_the_hung_read,
)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "scenario",
    [s for s in CROSS_WORKER_SCENARIOS if s is not scenario_cancel_racing_completion_writes_one_terminal_state],
    ids=lambda s: s.__name__,
)
async def test_cross_worker_task_scenario_holds_in_memory(
    scenario: Callable[[TaskStore], Awaitable[None]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)

    await scenario(_YieldingTaskStore(InMemoryTaskStore()))


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancel_racing_completion_reaches_both_outcomes_in_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)

    statuses = await _race_cancel_against_completion(_YieldingTaskStore(InMemoryTaskStore()))

    assert statuses == {"completed", "cancelled"}
