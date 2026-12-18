"""Unit tests for the task supervisor and integration tests for the tasks extension."""

import asyncio
import contextlib
import gc
import json
import logging
import re
import threading
from collections.abc import Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, cast

import fakeredis
import httpx2
import pytest
import redis.exceptions
from fastapi import Depends, FastAPI, Request

from fastapi_mcp_router import (
    TASKS_EXTENSION,
    AuthConfig,
    InMemoryTaskStore,
    MCPError,
    MCPRouter,
    RedisTaskStore,
    TaskConfig,
    TaskExistsError,
    TaskLimitError,
    TaskRecord,
    TaskStore,
    ToolContext,
    ToolError,
)
from fastapi_mcp_router import __all__ as package_all
from fastapi_mcp_router import streams as streams_module
from fastapi_mcp_router import tasks as tasks_module
from fastapi_mcp_router.tasks import _create_task_result, _task_detail, _TaskSupervisor
from fastapi_mcp_router.telemetry import log_tag
from fastapi_mcp_router.types import _format_owner
from tests.conftest import asgi_client, mount_mcp
from tests.store_doubles import ROOTS_REQUEST, new_supervisor, roots_answer, start_task

_WIRE_TIMESTAMP = r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d{3}Z"
_BASE_KEYS = {"resultType", "taskId", "status", "createdAt", "lastUpdatedAt", "ttlMs"}
_FORM_REQUEST: dict[str, object] = {
    "method": "elicitation/create",
    "params": {"message": "m", "requestedSchema": {"type": "object"}},
}
_SAMPLING_REQUEST: dict[str, object] = {"method": "sampling/createMessage", "params": {"messages": []}}


@pytest.fixture(name="supervisor")
def supervisor_fixture() -> _TaskSupervisor:
    return new_supervisor()[0]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_start_then_get_returns_the_stored_record(supervisor):
    record, runner = await start_task(supervisor, "alice")

    fetched = await supervisor.get(record.task_id, "alice")

    assert fetched == record
    assert fetched.status == "working"
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_task_result_has_exact_keys_and_integer_ttl(supervisor):
    record, runner = await start_task(supervisor, "alice")

    result = _create_task_result(record)

    assert set(result) == _BASE_KEYS
    assert result["resultType"] == "task"
    assert result["status"] == "working"
    assert isinstance(result["ttlMs"], int)
    assert re.fullmatch(_WIRE_TIMESTAMP, str(result["createdAt"]))
    assert re.fullmatch(_WIRE_TIMESTAMP, str(result["lastUpdatedAt"]))
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_foreign_owner_and_unknown_id_give_same_error(supervisor):
    record, runner = await start_task(supervisor, "alice")

    with pytest.raises(MCPError) as foreign:
        await supervisor.get(record.task_id, "bob")
    with pytest.raises(MCPError) as unknown:
        await supervisor.get("missing", "alice")

    assert foreign.value.code == unknown.value.code == -32602
    assert foreign.value.message == unknown.value.message == "Unknown task"
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_task_detail_key_sets_per_status(supervisor):
    working, runners = await start_task(supervisor)
    completed, _ = await start_task(supervisor)
    failed, _ = await start_task(supervisor)
    cancelled, _ = await start_task(supervisor)
    await supervisor.finish(completed.task_id, "completed", result={"content": []})
    await supervisor.finish(
        failed.task_id, "failed", error={"code": -32603, "message": "Internal error", "data": {"x": 1}}
    )
    await supervisor.finish(cancelled.task_id, "cancelled")

    details = {
        r.task_id: _task_detail(await supervisor.get(r.task_id, "a")) for r in (working, completed, failed, cancelled)
    }

    assert set(details[working.task_id]) == _BASE_KEYS
    assert set(details[completed.task_id]) == _BASE_KEYS | {"result"}
    assert set(details[failed.task_id]) == _BASE_KEYS | {"error"}
    assert details[failed.task_id]["error"] == {"code": -32603, "message": "Internal error", "data": {"x": 1}}
    assert set(details[cancelled.task_id]) == _BASE_KEYS
    runners.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_await_input_parks_then_partial_answer_keeps_input_required(supervisor):
    record, runner = await start_task(supervisor)
    first = asyncio.create_task(supervisor.await_input(record.task_id, "k1", _FORM_REQUEST))
    second = asyncio.create_task(supervisor.await_input(record.task_id, "k2", _SAMPLING_REQUEST))
    await asyncio.sleep(0)

    detail = _task_detail(await supervisor.get(record.task_id, "a"))
    assert detail["status"] == "input_required"
    assert set(detail) == _BASE_KEYS | {"inputRequests"}
    requests = cast(dict[str, dict[str, object]], detail["inputRequests"])
    assert set(requests) == {"k1", "k2"}
    assert all(set(value) == {"method", "params"} for value in requests.values())

    await supervisor.answer(record.task_id, "a", {"k1": {"action": "accept"}})

    detail = _task_detail(await supervisor.get(record.task_id, "a"))
    assert detail["status"] == "input_required"
    assert set(cast(dict[str, object], detail["inputRequests"])) == {"k2"}
    assert await first == {"action": "accept", "content": None}

    await supervisor.answer(record.task_id, "a", {"k2": {"role": "assistant"}})

    assert (await supervisor.get(record.task_id, "a")).status == "working"
    assert await second == {"role": "assistant"}
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_answer_for_unknown_key_is_a_noop_and_replayed_answer_is_ignored(supervisor):
    record, runner = await start_task(supervisor)
    waiter = asyncio.create_task(supervisor.await_input(record.task_id, "k", ROOTS_REQUEST))
    await asyncio.sleep(0)
    before = await supervisor.get(record.task_id, "a")

    await supervisor.answer(record.task_id, "a", {"other": 1})

    assert await supervisor.get(record.task_id, "a") == before
    assert not waiter.done()

    await supervisor.answer(record.task_id, "a", {"k": roots_answer("first")})
    assert await waiter == roots_answer("first")
    answered = await supervisor.get(record.task_id, "a")
    await supervisor.answer(record.task_id, "a", {"k": roots_answer("second")})

    assert await supervisor.get(record.task_id, "a") == answered
    assert answered.status == "working"
    assert answered.input_responses == {"k": roots_answer("first")}
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_answer_on_terminal_task_is_a_noop(supervisor):
    record, runner = await start_task(supervisor)
    await supervisor.finish(record.task_id, "completed", result={"content": []})
    before = await supervisor.get(record.task_id, "a")

    await supervisor.answer(record.task_id, "a", {"k": 1})

    assert await supervisor.get(record.task_id, "a") == before
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_await_input_on_terminal_record_does_not_revive(supervisor):
    record, runner = await start_task(supervisor)
    await supervisor.finish(record.task_id, "cancelled")

    with pytest.raises(asyncio.CancelledError):
        await supervisor.await_input(record.task_id, "k", ROOTS_REQUEST)

    stored = await supervisor.get(record.task_id, "a")
    assert stored.status == "cancelled"
    assert not stored.input_requests
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancel_after_complete_stays_completed(supervisor):
    record, runner = await start_task(supervisor)
    await supervisor.finish(record.task_id, "completed", result={"content": []})

    await supervisor.cancel(record.task_id, "a")

    assert (await supervisor.get(record.task_id, "a")).status == "completed"
    assert not runner.cancelled()
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_first_terminal_write_wins(supervisor):
    record, runner = await start_task(supervisor)

    assert await supervisor.finish(record.task_id, "cancelled") is True
    assert await supervisor.finish(record.task_id, "completed", result={}) is False
    assert await supervisor.finish(record.task_id, "failed", error={"code": -1, "message": "x"}) is False

    assert (await supervisor.get(record.task_id, "a")).status == "cancelled"
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancel_marks_cancelled_then_cancels_runner():
    store = InMemoryTaskStore()
    supervisor, _ = new_supervisor(store=store)
    status_seen_by_runner: list[str] = []
    task_ids: list[str] = []

    async def run() -> dict[str, object]:
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            stored = await store.get(task_ids[0])
            assert stored is not None
            status_seen_by_runner.append(stored.status)
            raise
        return {}

    runner = asyncio.ensure_future(run())
    record = await supervisor.start("a", runner)
    task_ids.append(record.task_id)
    await asyncio.sleep(0)

    await supervisor.cancel(record.task_id, "a")
    await asyncio.sleep(0)

    assert (await supervisor.get(record.task_id, "a")).status == "cancelled"
    assert runner.cancelled()
    assert status_seen_by_runner == ["cancelled"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancel_stops_the_local_runner_when_another_process_already_cancelled_the_task():
    store = InMemoryTaskStore()
    supervisor, _ = new_supervisor(store=store)
    record, runner = await start_task(supervisor)
    stored = await store.get(record.task_id)
    assert stored is not None
    await store.update(replace(stored, status="cancelled"))

    await supervisor.cancel(record.task_id, "a")
    await asyncio.sleep(0)

    assert runner.cancelled()


class _ConflictingTaskStore(InMemoryTaskStore):
    """Loses the first non-terminal updates, as a compare-and-set conflict would."""

    def __init__(self, conflicts: int) -> None:
        super().__init__()
        self.conflicts = conflicts
        self.refused = 0

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        if not record.is_terminal and self.refused < self.conflicts:
            self.refused += 1
            return None
        return await super().update(record)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_non_terminal_writes_retry_after_a_lost_compare_and_set():
    store = _ConflictingTaskStore(conflicts=0)
    supervisor, _ = new_supervisor(store=store)
    record, runner = await start_task(supervisor)
    waiter = asyncio.ensure_future(supervisor.await_input(record.task_id, "k", ROOTS_REQUEST))
    await asyncio.sleep(0)
    store.conflicts = 3
    store.refused = 0

    await supervisor.answer(record.task_id, "a", {"k": roots_answer("x")})
    answer = await asyncio.wait_for(waiter, timeout=1)

    assert answer == roots_answer("x")
    assert store.refused == 3
    assert (await supervisor.get(record.task_id, "a")).status == "working"
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_await_input_request_write_retries_after_a_lost_compare_and_set():
    store = _ConflictingTaskStore(conflicts=2)
    supervisor, _ = new_supervisor(store=store)
    record, runner = await start_task(supervisor)

    waiter = asyncio.ensure_future(supervisor.await_input(record.task_id, "k", ROOTS_REQUEST))
    await asyncio.sleep(0.01)

    assert store.refused == 2
    assert (await supervisor.get(record.task_id, "a")).input_requests == {"k": ROOTS_REQUEST}
    waiter.cancel()
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_that_never_wins_the_compare_and_set_fails_loudly_instead_of_spinning():
    store = _ConflictingTaskStore(conflicts=10**6)
    supervisor, _ = new_supervisor(store=store)
    record, runner = await start_task(supervisor)

    with pytest.raises(RuntimeError, match="compare-and-set"):
        await supervisor.await_input(record.task_id, "k", ROOTS_REQUEST)
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_expired_task_is_unknown_and_its_runner_is_cancelled_without_a_notification(monkeypatch):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    supervisor, events = new_supervisor()
    record, runner = await start_task(supervisor)
    monkeypatch.setattr(tasks_module, "_utc_now", lambda: record.expires_at)

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(runner, timeout=2)
    with pytest.raises(MCPError) as exc:
        await supervisor.get(record.task_id, "a")

    assert exc.value.code == -32602
    assert events == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_start_rejects_past_the_per_caller_cap_and_frees_slots_when_terminal():
    supervisor, _ = new_supervisor(max_tasks_per_caller=2)
    first, _ = await start_task(supervisor)
    await start_task(supervisor)

    with pytest.raises(MCPError) as exc:
        await start_task(supervisor)
    await start_task(supervisor, "b")
    await supervisor.finish(first.task_id, "cancelled")
    await start_task(supervisor)

    assert exc.value.code == -32000
    assert exc.value.message == "Too many active tasks"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_start_rejects_when_active_tasks_hit_the_cap_even_with_finished_records():
    supervisor, _ = new_supervisor(max_tasks_per_caller=1)
    done, _ = await start_task(supervisor)
    await supervisor.finish(done.task_id, "completed", result={})
    await start_task(supervisor)

    with pytest.raises(MCPError) as exc:
        await start_task(supervisor)

    assert exc.value.code == -32000


@pytest.mark.unit
@pytest.mark.asyncio
async def test_duplicate_pending_key_is_rejected_and_first_waiter_survives(supervisor):
    record, runner = await start_task(supervisor)
    waiter = asyncio.create_task(supervisor.await_input(record.task_id, "k", ROOTS_REQUEST))
    await asyncio.sleep(0)

    with pytest.raises(MCPError) as exc:
        await supervisor.await_input(record.task_id, "k", {"method": "m", "params": {}})
    await supervisor.answer(record.task_id, "a", {"k": roots_answer("a")})

    assert exc.value.code == -32602
    assert exc.value.message == "Input request key 'k' is already pending"
    assert await waiter == roots_answer("a")
    runner.cancel()


class _RequestRemovalFailsTaskStore(InMemoryTaskStore):
    """Raises on the write that returns a parked task to working."""

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        if record.status == "working":
            raise RuntimeError("store down")
        return await super().update(record)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_failed_input_request_removal_is_logged_and_the_key_stays_taken(caplog: pytest.LogCaptureFixture):
    supervisor, _ = new_supervisor(store=_RequestRemovalFailsTaskStore())
    record, runner = await start_task(supervisor)
    waiter = asyncio.create_task(supervisor.await_input(record.task_id, "k", ROOTS_REQUEST))
    await asyncio.sleep(0)

    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    with pytest.raises(MCPError) as exc:
        await supervisor.await_input(record.task_id, "k", ROOTS_REQUEST)

    failures = [r.getMessage() for r in caplog.records if "clear an input request" in r.getMessage()]
    assert len(failures) == 1
    assert record.task_id not in failures[0]
    assert (exc.value.code, exc.value.message) == (-32602, "Input request key 'k' is already pending")
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_input_wait_started_after_the_runner_ended_is_cancelled(supervisor):
    record, runner = await start_task(supervisor)
    runner.cancel()
    with pytest.raises(asyncio.CancelledError):
        await runner

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(supervisor.await_input(record.task_id, "k", ROOTS_REQUEST), timeout=2)

    assert (await supervisor.get(record.task_id, "a")).status == "working"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_input_wait_is_cancelled_when_the_record_vanishes_before_its_answer_is_read():
    store = InMemoryTaskStore()
    supervisor, _ = new_supervisor(store=store)
    record, runner = await start_task(supervisor)
    waiter = asyncio.create_task(supervisor.await_input(record.task_id, "k", ROOTS_REQUEST))
    await asyncio.sleep(0)

    await supervisor.answer(record.task_id, "a", {"k": roots_answer("x")})
    del store._records[record.task_id]

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(waiter, timeout=2)
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_answer_rejects_invalid_answer_and_leaves_every_request_pending(supervisor):
    record, runner = await start_task(supervisor)
    first = asyncio.create_task(supervisor.await_input(record.task_id, "k1", ROOTS_REQUEST))
    second = asyncio.create_task(supervisor.await_input(record.task_id, "k2", ROOTS_REQUEST))
    await asyncio.sleep(0)

    with pytest.raises(MCPError) as exc:
        await supervisor.answer(record.task_id, "a", {"k1": roots_answer("fine"), "k2": 5})
    stored = await supervisor.get(record.task_id, "a")
    assert exc.value.code == -32602
    assert stored.status == "input_required"
    assert set(stored.input_requests) == {"k1", "k2"}
    assert not first.done()

    await supervisor.answer(record.task_id, "a", {"k1": roots_answer("fine"), "k2": {"roots": []}})

    assert await first == roots_answer("fine")
    assert await second == {"roots": []}
    assert (await supervisor.get(record.task_id, "a")).status == "working"
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancelled_waiter_releases_its_key_so_a_retry_can_park(supervisor):
    record, runner = await start_task(supervisor)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(supervisor.await_input(record.task_id, "k", ROOTS_REQUEST), timeout=0.01)
    stored = await supervisor.get(record.task_id, "a")
    assert stored.status == "working"
    assert not stored.input_requests
    retry = asyncio.create_task(supervisor.await_input(record.task_id, "k", ROOTS_REQUEST))
    await asyncio.sleep(0)
    await supervisor.answer(record.task_id, "a", {"k": roots_answer("again")})

    assert await retry == roots_answer("again")
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_on_change_fires_once_per_input_request_and_answer():
    supervisor, events = new_supervisor()
    record, runner = await start_task(supervisor)

    first = asyncio.create_task(supervisor.await_input(record.task_id, "k1", ROOTS_REQUEST))
    await asyncio.sleep(0)
    assert [(e[0], set(e[2])) for e in events] == [("input_required", {"k1"})]

    second = asyncio.create_task(supervisor.await_input(record.task_id, "k2", ROOTS_REQUEST))
    await asyncio.sleep(0)
    assert len(events) == 2
    assert events[1][0] == "input_required"
    assert set(events[1][2]) == {"k1", "k2"}

    await supervisor.answer(record.task_id, "a", {"k1": roots_answer("x")})
    assert len(events) == 3
    assert events[2][0] == "input_required"
    assert set(events[2][2]) == {"k2"}

    await supervisor.answer(record.task_id, "a", {"k2": roots_answer("y")})
    assert len(events) == 4
    assert events[3][0] == "working"
    assert events[3][2] == {}
    assert await first == roots_answer("x")
    assert await second == roots_answer("y")
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_on_change_fires_working_once_when_a_parked_waiter_is_cancelled():
    supervisor, events = new_supervisor()
    record, runner = await start_task(supervisor)

    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(supervisor.await_input(record.task_id, "k", ROOTS_REQUEST), timeout=0.01)

    assert len(events) == 2
    assert events[0][0] == "input_required"
    assert set(events[0][2]) == {"k"}
    assert events[1][0] == "working"
    assert events[1][2] == {}
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancelling_one_of_two_waits_keeps_the_task_waiting_for_the_other(supervisor):
    record, runner = await start_task(supervisor)
    dropped = asyncio.create_task(supervisor.await_input(record.task_id, "k1", ROOTS_REQUEST))
    kept = asyncio.create_task(supervisor.await_input(record.task_id, "k2", ROOTS_REQUEST))
    await asyncio.sleep(0)

    dropped.cancel()
    with pytest.raises(asyncio.CancelledError):
        await dropped

    stored = await supervisor.get(record.task_id, "a")
    assert stored.status == "input_required"
    assert set(stored.input_requests) == {"k2"}
    kept.cancel()
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_on_change_fires_one_terminal_event_for_complete_fail_and_cancel():
    supervisor, events = new_supervisor()
    completed, _ = await start_task(supervisor)
    failed, _ = await start_task(supervisor)
    cancelled, _ = await start_task(supervisor)

    await supervisor.finish(completed.task_id, "completed", result={"content": []})
    await supervisor.finish(failed.task_id, "failed", error={"code": -32603, "message": "Internal error"})
    await supervisor.cancel(cancelled.task_id, "a")

    assert events[0][3] == {"content": []}
    assert events[0][4] is None
    assert events[1][3] is None
    assert events[1][4] == {"code": -32603, "message": "Internal error"}
    assert events[2][2] == {}
    assert events[2][3] is None
    assert events[2][4] is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_on_change_is_not_called_on_no_op_terminal_paths():
    supervisor, events = new_supervisor()
    record, _ = await start_task(supervisor)
    await supervisor.finish(record.task_id, "completed", result={"content": []})
    assert len(events) == 1

    await supervisor.finish(record.task_id, "completed", result={})
    await supervisor.finish(record.task_id, "failed", error={"code": -1, "message": "x"})
    await supervisor.finish(record.task_id, "cancelled")
    await supervisor.cancel(record.task_id, "a")
    await supervisor.answer(record.task_id, "a", {"k": 1})

    assert len(events) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_on_change_is_not_called_when_answer_answers_nothing():
    supervisor, events = new_supervisor()
    record, runner = await start_task(supervisor)
    waiter = asyncio.create_task(supervisor.await_input(record.task_id, "k", ROOTS_REQUEST))
    await asyncio.sleep(0)

    await supervisor.answer(record.task_id, "a", {"other": 1})

    assert len(events) == 1
    waiter.cancel()
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_on_change_fires_per_non_terminal_task_on_cancel_all_and_cancel_all_repeats():
    supervisor, events = new_supervisor()
    _, first_runner = await start_task(supervisor)
    _, second_runner = await start_task(supervisor, "b")
    done, _ = await start_task(supervisor)
    await supervisor.finish(done.task_id, "completed", result={"content": []})
    events.clear()

    await supervisor.cancel_all()
    await supervisor.cancel_all()
    await asyncio.sleep(0)

    assert len(events) == 2
    assert all(e[2] == {} and e[3] is None and e[4] is None for e in events)
    assert first_runner.cancelled()
    assert second_runner.cancelled()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_on_change_sees_the_last_updated_at_the_record_holds_at_call_time(monkeypatch):
    counter = iter(range(1, 100))
    monkeypatch.setattr(
        tasks_module, "_utc_now", lambda: datetime(2026, 1, 1, tzinfo=UTC) + timedelta(seconds=next(counter))
    )
    supervisor, events = new_supervisor()
    record, runner = await start_task(supervisor)

    waiter = asyncio.create_task(supervisor.await_input(record.task_id, "k", ROOTS_REQUEST))
    await asyncio.sleep(0)
    await supervisor.answer(record.task_id, "a", {"k": roots_answer("x")})
    await waiter
    await supervisor.finish(record.task_id, "completed", result={"content": []})

    stamps = [e[1] for e in events]
    assert len({record.last_updated_at, *stamps}) == 4
    assert stamps == sorted(stamps)
    assert stamps[-1] == (await supervisor.get(record.task_id, "a")).last_updated_at
    runner.cancel()


_VERSION = "2026-07-28"
_META_VERSION = "io.modelcontextprotocol/protocolVersion"
_META_CAPS = "io.modelcontextprotocol/clientCapabilities"
_TASKS_KEY = "io.modelcontextprotocol/tasks"
_DECLARED: dict[str, object] = {"extensions": {_TASKS_KEY: {}}}


async def _task_rpc(
    client: httpx2.AsyncClient,
    method: str,
    *,
    caps: dict[str, object] | None = None,
    name_header: str | None = "t-1",
    extra: dict[str, object] | None = None,
    version: str = _VERSION,
) -> httpx2.Response:
    params: dict[str, object] = {"_meta": {_META_VERSION: version, _META_CAPS: _DECLARED if caps is None else caps}}
    params.update({"taskId": "t-1"} if extra is None else extra)
    headers = {"MCP-Protocol-Version": version, "Mcp-Method": method, "X-API-Key": "k"}
    if name_header is not None:
        headers["Mcp-Name"] = name_header
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    return await client.post("/mcp", json=body, headers=headers)


def _error(response: httpx2.Response) -> dict[str, Any]:
    return response.json()["error"]


_TASK_METHODS = ["tasks/get", "tasks/update", "tasks/cancel"]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "name_header"),
    [(method, None) for method in _TASK_METHODS] + [("tasks/result", "t-1"), ("tasks/list", "t-1")],
)
async def test_tasks_methods_are_not_found_without_the_extension(method, name_header):
    async with asgi_client(mount_mcp(MCPRouter(tasks=None))) as client:
        response = await _task_rpc(client, method, name_header=name_header)

    assert response.status_code == 404
    assert _error(response)["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["tasks/result", "tasks/list"])
async def test_tasks_result_and_list_are_not_found_with_the_extension(method):
    async with asgi_client(mount_mcp(MCPRouter(tasks=TaskConfig()))) as client:
        response = await _task_rpc(client, method)

    assert response.status_code == 404
    assert _error(response)["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "caps"),
    [
        ("tasks/get", {}),
        ("tasks/update", {}),
        ("tasks/cancel", {}),
        ("tasks/get", {"extensions": {"com.example/other": {}}}),
    ],
    ids=[
        "none-tasks/get",
        "none-tasks/update",
        "none-tasks/cancel",
        "other-extension-tasks/get",
    ],
)
async def test_tasks_method_without_client_declaration_requires_the_extension(method, caps):
    async with asgi_client(mount_mcp(MCPRouter(tasks=TaskConfig()))) as client:
        response = await _task_rpc(client, method, caps=caps)

    assert response.status_code == 400
    error = _error(response)
    assert error["code"] == -32021
    assert error["data"] == {"requiredCapabilities": {"extensions": {_TASKS_KEY: {}}}}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("name_header", [None, "other"])
@pytest.mark.parametrize("method", _TASK_METHODS)
async def test_tasks_method_with_mismatched_mcp_name_is_header_mismatch(method, name_header):
    async with asgi_client(mount_mcp(MCPRouter(tasks=TaskConfig()))) as client:
        response = await _task_rpc(client, method, name_header=name_header)

    assert response.status_code == 400
    assert _error(response)["code"] == -32020


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("method", _TASK_METHODS)
async def test_tasks_method_with_unknown_task_id_is_invalid_params(method):
    async with asgi_client(mount_mcp(MCPRouter(tasks=TaskConfig()))) as client:
        response = await _task_rpc(client, method, extra={"taskId": "t-1", "inputResponses": {}})

    assert response.status_code == 200
    error = _error(response)
    assert error["code"] == -32602
    assert error["message"] == "Unknown task"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tasks_update_with_non_object_input_responses_is_invalid_params():
    async with asgi_client(mount_mcp(MCPRouter(tasks=TaskConfig()))) as client:
        response = await _task_rpc(client, "tasks/update", extra={"taskId": "t-1", "inputResponses": []})

    assert response.status_code == 200
    assert _error(response) == {"code": -32602, "message": "Invalid params: inputResponses must be an object"}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tasks_get_without_task_id_is_invalid_params():
    async with asgi_client(mount_mcp(MCPRouter(tasks=TaskConfig()))) as client:
        response = await _task_rpc(client, "tasks/get", extra={}, name_header=None)

    assert response.status_code == 200
    assert _error(response) == {"code": -32602, "message": "Invalid params: taskId must be a non-empty string"}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tasks_methods_are_not_found_on_legacy_versions():
    async with asgi_client(mount_mcp(MCPRouter(tasks=TaskConfig()))) as client:
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tasks/get", "params": {"taskId": "t-1"}},
            headers={"MCP-Protocol-Version": "2025-11-25", "X-API-Key": "k"},
        )

    assert _error(response)["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
async def test_server_discover_lists_the_extension_without_a_tasks_capability():
    async with asgi_client(mount_mcp(MCPRouter(tasks=TaskConfig()))) as client:
        response = await _task_rpc(client, "server/discover", name_header=None, extra={})

    capabilities = response.json()["result"]["capabilities"]
    assert _TASKS_KEY in capabilities["extensions"]
    assert "tasks" not in capabilities


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_omits_extensions_when_only_tasks_is_configured():
    async with asgi_client(mount_mcp(MCPRouter(tasks=TaskConfig()))) as client:
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
            headers={"X-API-Key": "k"},
        )

    assert "extensions" not in response.json()["result"]["capabilities"]


_NAME_SCHEMA: dict[str, object] = {"type": "object", "properties": {"name": {"type": "string"}}}
_ANSWER = {"action": "accept", "content": {"name": "Ada"}}
_FULL_CAPS: dict[str, object] = {**_DECLARED, "elicitation": {}}


async def _rpc(
    client: httpx2.AsyncClient,
    method: str,
    params: dict[str, object],
    *,
    name: str,
    caps: dict[str, object] | None = None,
    api_key: str = "k",
    accept: str | None = None,
) -> httpx2.Response:
    meta = {_META_VERSION: _VERSION, _META_CAPS: _DECLARED if caps is None else caps}
    meta.update(cast(dict[str, object], params.get("_meta", {})))
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": {**params, "_meta": meta}}
    headers = {"MCP-Protocol-Version": _VERSION, "Mcp-Method": method, "Mcp-Name": name, "X-API-Key": api_key}
    if accept is not None:
        headers["Accept"] = accept
    return await client.post("/mcp", json=body, headers=headers)


class _RecordingTaskStore(InMemoryTaskStore):
    """Records every created record, every successful update, and the task that wrote each terminal status."""

    def __init__(self) -> None:
        super().__init__()
        self.created: list[TaskRecord] = []
        self.updates: list[TaskRecord] = []
        self.terminal_writers: list[asyncio.Task[Any] | None] = []

    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        await super().create(record, max_active)
        self.created.append(record)

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        stored = await super().update(record)
        if stored is not None:
            self.updates.append(stored)
            if stored.is_terminal:
                self.terminal_writers.append(asyncio.current_task())
        return stored


class _CompletedWriteFailsTaskStore(InMemoryTaskStore):
    """Raises when asked to write a completed status."""

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        if record.status == "completed":
            raise RuntimeError("boom")
        return await super().update(record)


async def _call(client: httpx2.AsyncClient, tool: str, **kwargs: Any) -> httpx2.Response:
    arguments = kwargs.pop("arguments", {})
    return await _rpc(client, "tools/call", {"name": tool, "arguments": arguments}, name=tool, **kwargs)


async def _call_with_progress(client: httpx2.AsyncClient, tool: str) -> list[dict[str, Any]]:
    """Call a tool over SSE with a progress token and return every message on the POST stream."""
    params: dict[str, object] = {"name": tool, "arguments": {}, "_meta": {"progressToken": "p"}}
    response = await _rpc(client, "tools/call", params, name=tool, accept="text/event-stream")
    return [json.loads(line[len("data:") :]) for line in response.text.splitlines() if line.startswith("data:")]


async def _get_task(client: httpx2.AsyncClient, task_id: str, **kwargs: Any) -> dict[str, Any]:
    response = await _rpc(client, "tasks/get", {"taskId": task_id}, name=task_id, **kwargs)
    return response.json()["result"]


async def _wait_for_status(client: httpx2.AsyncClient, task_id: str, status: str, **kwargs: Any) -> dict[str, Any]:
    detail: dict[str, Any] = {}
    for _ in range(200):
        detail = await _get_task(client, task_id, **kwargs)
        if detail["status"] == status:
            return detail
        await asyncio.sleep(0.01)
    raise AssertionError(f"task never reached {status}: {detail}")


def _escalating_router(
    gate: asyncio.Event,
    outcome: Exception | None = None,
    support: Literal["optional", "required"] = "optional",
    *,
    tasks: TaskConfig | None,
    **router_kwargs: Any,
) -> MCPRouter:
    mcp = MCPRouter(tasks=tasks, **router_kwargs)

    @mcp.tool(task_support=support)
    async def work(ctx: ToolContext) -> str:
        await ctx.start_task()
        await gate.wait()
        if outcome is not None:
            raise outcome
        return "done"

    return mcp


def _cancel_recording_router(gate: asyncio.Event, cancelled: asyncio.Event, *, tasks: TaskConfig | None) -> MCPRouter:
    mcp = MCPRouter(tasks=tasks)

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.start_task()
        try:
            await gate.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "done"

    return mcp


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_call_non_string_name_is_invalid_params():
    mcp = MCPRouter(tasks=TaskConfig())

    @mcp.tool(name="123", task_support="optional")
    async def numeric(ctx: ToolContext) -> str:
        return "n"

    async with asgi_client(mount_mcp(mcp)) as client:
        response = await _rpc(client, "tools/call", {"name": 123, "arguments": {}}, name="x")

    assert response.status_code == 200
    error = response.json()["error"]
    assert error["code"] == -32602
    assert error["message"] == "Missing required parameter: name"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_required_tool_without_client_declaration_is_rejected_and_never_runs():
    ran = False
    mcp = MCPRouter(tasks=TaskConfig())

    @mcp.tool(task_support="required")
    async def work(ctx: ToolContext) -> str:
        nonlocal ran
        ran = True
        return "done"

    async with asgi_client(mount_mcp(mcp)) as client:
        response = await _call(client, "work", caps={})

    assert response.status_code == 400
    error = _error(response)
    assert error["code"] == -32021
    assert error["data"] == {"requiredCapabilities": {"extensions": {_TASKS_KEY: {}}}}
    assert ran is False


@pytest.mark.integration
@pytest.mark.asyncio
async def test_hidden_tool_that_requires_tasks_answers_like_an_unknown_tool():
    mcp = _escalating_router(
        asyncio.Event(), support="required", tasks=TaskConfig(), tool_filter=lambda request: ["work"]
    )
    async with asgi_client(mount_mcp(mcp)) as client:
        hidden = await _call(client, "work", caps={})
        unknown = await _call(client, "nope", caps={})

    assert hidden.status_code == unknown.status_code
    assert _error(hidden) == json.loads(json.dumps(_error(unknown)).replace("nope", "work"))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_start_task_in_a_tool_without_task_support_is_a_no_op():
    store = _RecordingTaskStore()
    mcp = MCPRouter(tasks=TaskConfig(store=store))

    @mcp.tool()
    async def plain(ctx: ToolContext) -> str:
        await ctx.start_task()
        return "done"

    async with asgi_client(mount_mcp(mcp)) as client:
        response = await _call(client, "plain")

    assert store.created == []
    assert response.json()["result"]["resultType"] == "complete"
    assert response.json()["result"]["content"][0]["text"] == "done"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_escalating_tool_returns_create_task_result_and_record_is_fetchable():
    gate = asyncio.Event()
    async with asgi_client(mount_mcp(_escalating_router(gate, tasks=TaskConfig()))) as client:
        response = await _call(client, "work")
        created = response.json()["result"]
        detail = await _get_task(client, created["taskId"])
        gate.set()
        done = await _wait_for_status(client, created["taskId"], "completed")

    assert set(created) == _BASE_KEYS
    assert created["resultType"] == "task"
    assert created["status"] == "working"
    assert detail["status"] == "working"
    assert set(detail) == _BASE_KEYS
    assert done["result"]["content"][0]["text"] == "done"
    assert done["result"]["resultType"] == "complete"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tool_error_after_escalation_completes_with_is_error_result():
    gate = asyncio.Event()
    gate.set()
    async with asgi_client(mount_mcp(_escalating_router(gate, ToolError("nope"), tasks=TaskConfig()))) as client:
        created = (await _call(client, "work")).json()["result"]
        done = await _wait_for_status(client, created["taskId"], "completed")

    assert done["result"]["isError"] is True
    assert done["result"]["content"][0]["text"] == "nope"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "expected"),
    [
        (MCPError(code=-32602, message="bad", data={"x": 1}), {"code": -32602, "message": "bad", "data": {"x": 1}}),
        (RuntimeError("boom"), {"code": -32603, "message": "Tool execution failed"}),
    ],
)
async def test_protocol_and_registry_wrapped_errors_after_escalation_fail_the_task(outcome, expected):
    gate = asyncio.Event()
    gate.set()
    async with asgi_client(mount_mcp(_escalating_router(gate, outcome, tasks=TaskConfig()))) as client:
        created = (await _call(client, "work")).json()["result"]
        failed = await _wait_for_status(client, created["taskId"], "failed")

    assert failed["error"] == expected
    assert "result" not in failed


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data",
    [{"x": float("nan")}, {"x": object()}, {"x": "\ud800"}],
    ids=["nan", "object", "lone-surrogate"],
)
async def test_mcp_error_data_the_wire_cannot_carry_is_dropped_and_the_task_still_fails(
    per_router_store: Callable[[], Any], data: dict[str, object], caplog: pytest.LogCaptureFixture
):
    gate = asyncio.Event()
    gate.set()
    outcome = MCPError(code=-32602, message="bad", data=data)
    router = _escalating_router(gate, outcome, tasks=TaskConfig(store=per_router_store()))
    async with asgi_client(mount_mcp(router)) as client:
        task_id = (await _call(client, "work")).json()["result"]["taskId"]
        for _ in range(50):
            response = await _rpc(client, "tasks/get", {"taskId": task_id}, name=task_id)
            if response.json().get("result", {}).get("status") != "working":
                break
            await asyncio.sleep(0.01)

    body = response.json()
    assert "error" not in body
    assert body["result"]["status"] == "failed"
    assert body["result"]["error"] == {"code": -32602, "message": "bad"}
    dropped = [r.getMessage() for r in caplog.records if "MCPError data dropped" in r.getMessage()]
    assert len(dropped) == 1
    assert task_id not in dropped[0]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_error_message_the_wire_cannot_carry_is_replaced_and_the_task_still_fails(
    per_router_store: Callable[[], Any], caplog: pytest.LogCaptureFixture
):
    gate = asyncio.Event()
    gate.set()
    outcome = MCPError(code=-32602, message="bad \ud800", data={"ok": 1})
    router = _escalating_router(gate, outcome, tasks=TaskConfig(store=per_router_store()))
    async with asgi_client(mount_mcp(router)) as client:
        task_id = (await _call(client, "work")).json()["result"]["taskId"]
        for _ in range(50):
            response = await _rpc(client, "tasks/get", {"taskId": task_id}, name=task_id)
            if response.json().get("result", {}).get("status") != "working":
                break
            await asyncio.sleep(0.01)

    body = response.json()
    assert "error" not in body
    assert body["result"]["status"] == "failed"
    assert body["result"]["error"] == {"code": -32602, "message": "Internal error", "data": {"ok": 1}}
    replaced = [r.getMessage() for r in caplog.records if "MCPError message replaced" in r.getMessage()]
    assert len(replaced) == 1
    assert task_id not in replaced[0]
    assert "ud800" not in replaced[0]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("default", [float("nan"), object(), "\ud800"], ids=["nan", "object", "lone-surrogate"])
async def test_input_request_the_wire_cannot_carry_fails_the_task_instead_of_parking_it(
    per_router_store: Callable[[], Any], default: object, caplog: pytest.LogCaptureFixture
):
    store = per_router_store()
    mcp = MCPRouter(tasks=TaskConfig(store=store))

    @mcp.tool(task_support="optional")
    async def ask(ctx: ToolContext) -> str:
        await ctx.start_task()
        await ctx.elicit("one?", {"type": "object", "properties": {"n": {"default": default}}})
        return "unreachable"

    async with asgi_client(mount_mcp(mcp)) as client:
        task_id = (await _call(client, "ask", caps=_FULL_CAPS)).json()["result"]["taskId"]
        await _wait_until_stored(store, task_id, lambda record: record.status != "working")
        response = await _rpc(client, "tasks/get", {"taskId": task_id}, name=task_id, caps=_FULL_CAPS)

    detail = response.json().get("result", {})
    assert detail.get("status") == "failed", response.text
    assert detail["error"] == {"code": -32603, "message": "Tool execution failed"}
    assert any("execution failed" in r.getMessage() and r.exc_info for r in caplog.records)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_unexpected_exception_after_escalation_is_logged_and_fails_with_internal_error(monkeypatch, caplog):
    gate = asyncio.Event()
    gate.set()
    mcp = _escalating_router(gate, tasks=TaskConfig())
    registry = mcp._tool_registry
    original = registry._call_tool

    async def boom(*args: Any, **kwargs: Any) -> dict[str, object]:
        await original(*args, **kwargs)
        raise RuntimeError("boom")

    monkeypatch.setattr(registry, "_call_tool", boom)
    with caplog.at_level("ERROR", logger="fastapi_mcp_router.router"):
        async with asgi_client(mount_mcp(mcp)) as client:
            created = (await _call(client, "work")).json()["result"]
            failed = await _wait_for_status(client, created["taskId"], "failed")

    assert failed["error"] == {"code": -32603, "message": "Internal error"}
    assert any(record.exc_info is not None for record in caplog.records)
    handler_logs = [r.getMessage() for r in caplog.records if "handler failed" in r.getMessage()]
    assert handler_logs
    assert all(created["taskId"] not in message and "boom" not in message for message in handler_logs)
    assert all("RuntimeError" in message for message in handler_logs)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_caller_cancellation_before_escalation_cancels_the_handler():
    started = asyncio.Event()
    cancelled = asyncio.Event()
    handler_tasks: list[asyncio.Task[Any] | None] = []
    mcp = MCPRouter(tasks=TaskConfig())

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        handler_tasks.append(asyncio.current_task())
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "done"

    async with asgi_client(mount_mcp(mcp)) as client:
        post = asyncio.ensure_future(_call(client, "work"))
        await asyncio.wait_for(started.wait(), timeout=2)
        post.cancel()
        with pytest.raises(asyncio.CancelledError):
            await post
        await asyncio.wait_for(cancelled.wait(), timeout=2)
        await asyncio.sleep(0.05)

    assert cancelled.is_set()
    assert len(handler_tasks) == 1
    assert handler_tasks[0] is not None
    assert handler_tasks[0].done()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cancel_while_running_marks_cancelled_and_is_idempotent():
    gate = asyncio.Event()
    cancelled = asyncio.Event()
    async with asgi_client(mount_mcp(_cancel_recording_router(gate, cancelled, tasks=TaskConfig()))) as client:
        created = (await _call(client, "work")).json()["result"]
        task_id = created["taskId"]
        first = await _rpc(client, "tasks/cancel", {"taskId": task_id}, name=task_id)
        await asyncio.wait_for(cancelled.wait(), timeout=2)
        second = await _rpc(client, "tasks/cancel", {"taskId": task_id}, name=task_id)
        detail = await _get_task(client, task_id)

    assert first.json()["result"] == {"resultType": "complete"}
    assert second.json()["result"] == {"resultType": "complete"}
    assert detail["status"] == "cancelled"
    assert set(detail) == _BASE_KEYS
    assert cancelled.is_set()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_escalated_tool_keeps_yield_dependency_open_until_handler_ends():
    gate = asyncio.Event()
    events: list[str] = []
    mcp = MCPRouter(tasks=TaskConfig())

    async def resource():
        events.append("open")
        yield "res"
        events.append("closed")

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext, res: str = Depends(resource)) -> str:
        await ctx.start_task()
        await gate.wait()
        events.append("handler-end")
        return res

    async with asgi_client(mount_mcp(mcp)) as client:
        created = (await _call(client, "work")).json()["result"]
        task_id = created["taskId"]
        await asyncio.sleep(0.05)
        events_while_running = list(events)
        gate.set()
        detail = await _wait_for_status(client, task_id, "completed")

    assert events_while_running == ["open"]
    assert events == ["open", "handler-end", "closed"]
    assert detail["status"] == "completed"


def _elicit_router(*, tasks: TaskConfig | None) -> MCPRouter:
    mcp = MCPRouter(tasks=tasks)

    @mcp.tool(task_support="optional")
    async def ask(ctx: ToolContext) -> str:
        await ctx.start_task()
        first, second = await asyncio.gather(
            ctx.elicit("one?", _NAME_SCHEMA, key="a"), ctx.elicit("two?", _NAME_SCHEMA, key="b")
        )
        return f"{first['content']['name']}-{second['content']['name']}"

    return mcp


@pytest.mark.integration
@pytest.mark.asyncio
async def test_elicit_after_escalation_parks_task_until_updates_answer_it():
    async with asgi_client(mount_mcp(_elicit_router(tasks=TaskConfig()))) as client:
        created = (await _call(client, "ask", caps=_FULL_CAPS)).json()["result"]
        task_id = created["taskId"]
        waiting = await _wait_for_status(client, task_id, "input_required", caps=_FULL_CAPS)
        await _rpc(
            client, "tasks/update", {"taskId": task_id, "inputResponses": {"a": _ANSWER}}, name=task_id, caps=_FULL_CAPS
        )
        partial = await _get_task(client, task_id, caps=_FULL_CAPS)
        await _rpc(
            client, "tasks/update", {"taskId": task_id, "inputResponses": {"b": _ANSWER}}, name=task_id, caps=_FULL_CAPS
        )
        done = await _wait_for_status(client, task_id, "completed", caps=_FULL_CAPS)

    assert created["status"] == "working"
    assert set(waiting["inputRequests"]) == {"a", "b"}
    assert waiting["inputRequests"]["a"]["method"] == "elicitation/create"
    assert partial["status"] == "input_required"
    assert set(partial["inputRequests"]) == {"b"}
    assert done["result"]["content"][0]["text"] == "Ada-Ada"
    assert "inputRequests" not in done


@pytest.mark.integration
@pytest.mark.asyncio
async def test_invalid_answer_after_escalation_is_rejected_and_task_stays_answerable():
    async with asgi_client(mount_mcp(_elicit_router(tasks=TaskConfig()))) as client:
        task_id = (await _call(client, "ask", caps=_FULL_CAPS)).json()["result"]["taskId"]
        await _wait_for_status(client, task_id, "input_required", caps=_FULL_CAPS)
        rejected = await _rpc(
            client,
            "tasks/update",
            {"taskId": task_id, "inputResponses": {"a": {"action": "bogus"}}},
            name=task_id,
            caps=_FULL_CAPS,
        )
        still_waiting = await _get_task(client, task_id, caps=_FULL_CAPS)
        for key in ("a", "b"):
            await _rpc(
                client,
                "tasks/update",
                {"taskId": task_id, "inputResponses": {key: _ANSWER}},
                name=task_id,
                caps=_FULL_CAPS,
            )
        done = await _wait_for_status(client, task_id, "completed", caps=_FULL_CAPS)

    assert _error(rejected)["code"] == -32602
    assert still_waiting["status"] == "input_required"
    assert set(still_waiting["inputRequests"]) == {"a", "b"}
    assert done["result"]["content"][0]["text"] == "Ada-Ada"


def _elicit_url_router(*, tasks: TaskConfig | None) -> MCPRouter:
    mcp = MCPRouter(tasks=tasks)

    @mcp.tool(task_support="optional")
    async def pay(ctx: ToolContext) -> str:
        await ctx.start_task()
        answer = await ctx.elicit_url("Pay now", "https://example.com/pay", key="pay")
        return f"paid {answer['action']}"

    return mcp


@pytest.mark.integration
@pytest.mark.asyncio
async def test_elicit_url_after_escalation_parks_task_and_validates_answers():
    caps: dict[str, object] = {**_DECLARED, "elicitation": {"url": {}}}
    async with asgi_client(mount_mcp(_elicit_url_router(tasks=TaskConfig()))) as client:
        task_id = (await _call(client, "pay", caps=caps)).json()["result"]["taskId"]
        waiting = await _wait_for_status(client, task_id, "input_required", caps=caps)
        rejected = await _rpc(
            client,
            "tasks/update",
            {"taskId": task_id, "inputResponses": {"pay": {"action": "bogus"}}},
            name=task_id,
            caps=caps,
        )
        still_waiting = await _get_task(client, task_id, caps=caps)
        await _rpc(
            client,
            "tasks/update",
            {"taskId": task_id, "inputResponses": {"pay": {"action": "accept"}}},
            name=task_id,
            caps=caps,
        )
        done = await _wait_for_status(client, task_id, "completed", caps=caps)

    assert waiting["inputRequests"]["pay"] == {
        "method": "elicitation/create",
        "params": {"mode": "url", "url": "https://example.com/pay", "message": "Pay now"},
    }
    assert _error(rejected)["code"] == -32602
    assert still_waiting["status"] == "input_required"
    assert set(still_waiting["inputRequests"]) == {"pay"}
    assert done["result"]["content"][0]["text"] == "paid accept"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_router_shutdown_requests_handler_cancellation_before_returning():
    gate = asyncio.Event()
    handler_tasks: list[asyncio.Task[Any] | None] = []
    mcp = MCPRouter(tasks=TaskConfig())

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        handler_tasks.append(asyncio.current_task())
        await ctx.start_task()
        await gate.wait()
        return "done"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        await _call(client, "work")
        await mcp.shutdown()

    assert handler_tasks[0] is not None
    assert handler_tasks[0].cancelling() > 0


@pytest.mark.integration
@pytest.mark.asyncio
async def test_router_shutdown_cancels_running_task_handlers():
    gate = asyncio.Event()
    cancelled = asyncio.Event()
    mcp = MCPRouter(tasks=TaskConfig())

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.start_task()
        try:
            await gate.wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return "done"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        task_id = (await _call(client, "work")).json()["result"]["taskId"]
        await mcp.shutdown()
        detail = await _wait_for_status(client, task_id, "cancelled")
        await asyncio.wait_for(cancelled.wait(), timeout=2)

    assert detail["status"] == "cancelled"
    assert cancelled.is_set()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mrtr_round_then_escalation_composes_without_request_state():
    mcp = MCPRouter(tasks=TaskConfig())

    @mcp.tool(task_support="optional")
    async def greet(ctx: ToolContext) -> str:
        answer = await ctx.elicit("name?", _NAME_SCHEMA, key="name")
        await ctx.start_task()
        return f"hello {answer['content']['name']}"

    async with asgi_client(mount_mcp(mcp)) as client:
        first = (await _call(client, "greet", caps=_FULL_CAPS)).json()["result"]
        second = (
            await _rpc(
                client,
                "tools/call",
                {
                    "name": "greet",
                    "arguments": {},
                    "inputResponses": {"name": _ANSWER},
                    "requestState": first["requestState"],
                },
                name="greet",
                caps=_FULL_CAPS,
            )
        ).json()["result"]
        done = await _wait_for_status(client, second["taskId"], "completed", caps=_FULL_CAPS)

    assert first["resultType"] == "input_required"
    assert "taskId" not in first
    assert second["resultType"] == "task"
    assert set(second) == _BASE_KEYS
    assert done["result"]["content"][0]["text"] == "hello Ada"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_handler_survives_an_sse_committed_post_ending():
    gate = asyncio.Event()
    mcp = MCPRouter(tasks=TaskConfig())

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.report_progress(1, 2)
        await ctx.start_task()
        await gate.wait()
        return "done"

    async with asgi_client(mount_mcp(mcp)) as client:
        response = await _rpc(
            client,
            "tools/call",
            {"name": "work", "arguments": {}, "_meta": {"progressToken": "p"}},
            name="work",
            accept="text/event-stream",
        )
        frames = [line for line in response.text.splitlines() if line.startswith("data:")]
        task_id = json.loads(frames[-1][len("data:") :])["result"]["taskId"]
        await asyncio.sleep(0.05)
        running = await _get_task(client, task_id)
        gate.set()
        done = await _wait_for_status(client, task_id, "completed")

    assert response.headers["content-type"].startswith("text/event-stream")
    assert running["status"] == "working"
    assert done["result"]["content"][0]["text"] == "done"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_progress_after_escalation_is_not_sent_on_the_post_stream():
    mcp = MCPRouter(tasks=TaskConfig())

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.report_progress(1, 2)
        await ctx.start_task()
        await ctx.report_progress(2, 2)
        return "done"

    async with asgi_client(mount_mcp(mcp)) as client:
        messages = await _call_with_progress(client, "work")

    assert [m["params"]["progress"] for m in messages[:-1]] == [1]
    assert messages[-1]["result"]["resultType"] == "task"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_progress_on_a_full_post_stream_is_dropped_with_a_warning_and_the_call_completes(monkeypatch, caplog):
    monkeypatch.setattr(streams_module, "_QUEUE_MAX", 1)
    monkeypatch.setattr(streams_module, "_STREAM_SEND_TIMEOUT", 0)
    mcp = MCPRouter()

    @mcp.tool()
    async def work(ctx: ToolContext) -> str:
        await ctx.report_progress(1, 2)
        await ctx.report_progress(2, 2)
        return "done"

    with caplog.at_level("WARNING", logger="fastapi_mcp_router.router"):
        async with asgi_client(mount_mcp(mcp)) as client:
            messages = await _call_with_progress(client, "work")

    assert [m["params"]["progress"] for m in messages[:-1]] == [1]
    assert messages[-1]["result"]["content"][0]["text"] == "done"
    assert [r.getMessage() for r in caplog.records if "dropped" in r.getMessage()] == [
        "Stream closed or full; dropped notifications/progress for tools/call 'work'"
    ]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_concurrent_start_task_calls_create_one_task():
    store = _RecordingTaskStore()
    mcp = MCPRouter(tasks=TaskConfig(store=store))

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await asyncio.gather(ctx.start_task(), ctx.start_task())
        return "done"

    async with asgi_client(mount_mcp(mcp)) as client:
        created = (await _call(client, "work")).json()["result"]
        await _wait_for_status(client, created["taskId"], "completed")

    assert [record.task_id for record in store.created] == [created["taskId"]]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caps", "escalate"), [(_DECLARED, False), ({}, True)], ids=["never-escalates", "client-without-tasks"]
)
async def test_optional_task_tool_answers_directly_without_creating_a_task(caps, escalate):
    store = _RecordingTaskStore()
    mcp = MCPRouter(tasks=TaskConfig(store=store))

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        if escalate:
            await ctx.start_task()
        return "done"

    async with asgi_client(mount_mcp(mcp)) as client:
        result = (await _call(client, "work", caps=caps)).json()["result"]

    assert result["resultType"] == "complete"
    assert result["content"][0]["text"] == "done"
    assert store.created == []


class _UnreadableTaskStore(_RecordingTaskStore):
    """Creates and updates records, but every read raises."""

    async def get(self, task_id: str) -> TaskRecord | None:
        raise ConnectionError("store down")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_escalation_answers_with_the_created_task_when_the_store_cannot_be_read():
    gate = asyncio.Event()
    store = _UnreadableTaskStore()
    async with asgi_client(mount_mcp(_escalating_router(gate, tasks=TaskConfig(store=store)))) as client:
        result = (await _call(client, "work")).json()["result"]
        gate.set()

    assert result == _create_task_result(store.created[0])


@pytest.mark.integration
@pytest.mark.asyncio
async def test_foreign_caller_cannot_see_the_task():
    gate = asyncio.Event()
    async with asgi_client(mount_mcp(_escalating_router(gate, tasks=TaskConfig()))) as client:
        task_id = (await _call(client, "work")).json()["result"]["taskId"]
        response = await _rpc(client, "tasks/get", {"taskId": task_id}, name=task_id, api_key="other")
        gate.set()

    assert _error(response)["code"] == -32602
    assert _error(response)["message"] == "Unknown task"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_of_one_connection_is_hidden_from_another_under_the_same_oauth_client():
    gate = asyncio.Event()
    store = _RecordingTaskStore()

    async def validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        request.state.oauth_client_id = "app"
        request.state.connection_id = api_key
        return True

    async with asgi_client(
        mount_mcp(_escalating_router(gate, tasks=TaskConfig(store=store), auth=AuthConfig(validator=validator)))
    ) as client:
        task_id = (await _call(client, "work", api_key="u1")).json()["result"]["taskId"]
        foreign = await _rpc(client, "tasks/get", {"taskId": task_id}, name=task_id, api_key="u2")
        own = await _get_task(client, task_id, api_key="u1")
        gate.set()

    assert _error(foreign)["code"] == -32602
    assert _error(foreign)["message"] == "Unknown task"
    assert own["status"] == "working"
    assert store.created[0].owner == _format_owner("app", "u1")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_caller_cancelled_in_the_escalation_turn_leaves_the_task_running_to_completion():
    gate = asyncio.Event()
    holder: dict[str, asyncio.Future[httpx2.Response]] = {}
    store = _RecordingTaskStore()
    handler_cancelled = asyncio.Event()
    mcp = MCPRouter(tasks=TaskConfig(store=store))

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.start_task()
        holder["post"].cancel()
        try:
            await gate.wait()
        except asyncio.CancelledError:
            handler_cancelled.set()
            raise
        return "done"

    async with asgi_client(mount_mcp(mcp)) as client:
        post = asyncio.ensure_future(_call(client, "work"))
        holder["post"] = post
        with pytest.raises(asyncio.CancelledError):
            await post
        gate.set()
        task_id = store.created[0].task_id
        done = await _wait_for_status(client, task_id, "completed")

    assert done["result"]["content"][0]["text"] == "done"
    assert not handler_cancelled.is_set()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_handler_that_swallows_the_input_signal_before_start_task_still_returns_the_task():
    gate = asyncio.Event()
    mcp = MCPRouter(tasks=TaskConfig())

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await asyncio.gather(ctx.elicit("name?", _NAME_SCHEMA), return_exceptions=True)
        await ctx.start_task()
        await gate.wait()
        return "done"

    async with asgi_client(mount_mcp(mcp)) as client:
        result = (await _call(client, "work", caps=_FULL_CAPS)).json()["result"]
        gate.set()
        await _wait_for_status(client, result["taskId"], "completed", caps=_FULL_CAPS)

    assert result["resultType"] == "task"


@pytest.mark.unit
@pytest.mark.parametrize("value", [0, True, 1.5])
def test_invalid_max_tasks_per_caller_is_rejected_at_config_construction(value: object) -> None:
    with pytest.raises(ValueError, match=r"TaskConfig\.max_tasks_per_caller"):
        TaskConfig(max_tasks_per_caller=value)  # ty: ignore[invalid-argument-type]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_failure_recording_the_result_fails_the_task_with_internal_error():
    gate = asyncio.Event()
    gate.set()
    async with asgi_client(
        mount_mcp(_escalating_router(gate, tasks=TaskConfig(store=_CompletedWriteFailsTaskStore())))
    ) as client:
        task_id = (await _call(client, "work")).json()["result"]["taskId"]
        failed = await _wait_for_status(client, task_id, "failed")

    assert failed["error"] == {"code": -32603, "message": "Internal error"}


class _TerminalWritesFailTaskStore(InMemoryTaskStore):
    """Raises on every terminal write."""

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        if record.is_terminal:
            raise RuntimeError("store down")
        return await super().update(record)


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", [None, MCPError(code=-32602, message="bad"), RuntimeError("boom")])
async def test_store_errors_on_terminal_writes_leave_no_unretrieved_runner_exception(outcome):
    unretrieved: list[dict[str, Any]] = []
    asyncio.get_running_loop().set_exception_handler(lambda _loop, context: unretrieved.append(context))
    mcp = MCPRouter(tasks=TaskConfig(store=_TerminalWritesFailTaskStore()))

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.start_task()
        if outcome is not None:
            raise outcome
        return "done"

    async with asgi_client(mount_mcp(mcp)) as client:
        response = await _call(client, "work")
        for _ in range(20):
            await asyncio.sleep(0)
        gc.collect()
        await asyncio.sleep(0)

    assert response.json()["result"]["resultType"] == "task"
    assert unretrieved == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancel_all_stops_every_runner_and_logs_each_failed_cancelled_write(caplog: pytest.LogCaptureFixture):
    supervisor, _ = new_supervisor(store=_TerminalWritesFailTaskStore())
    runners = [(await start_task(supervisor))[1] for _ in range(2)]

    await supervisor.cancel_all()

    results = await asyncio.wait_for(asyncio.gather(*runners, return_exceptions=True), timeout=2)
    assert [type(result) for result in results] == [asyncio.CancelledError] * 2
    failures = [r for r in caplog.records if "record task cancellation at shutdown" in r.getMessage()]
    assert len(failures) == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_expired_task_runner_stops_when_the_cancelled_write_fails(monkeypatch, caplog: pytest.LogCaptureFixture):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    supervisor, _ = new_supervisor(store=_TerminalWritesFailTaskStore())
    record, runner = await start_task(supervisor)

    supervisor._runtimes[record.task_id].expires_at = record.created_at

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(runner, timeout=2)
    failures = [r.getMessage() for r in caplog.records if "record task cancellation for task" in r.getMessage()]
    assert len(failures) == 1
    assert record.task_id not in failures[0]


@pytest.mark.unit
def test_cancel_all_reaches_a_runner_on_another_live_loop(monkeypatch):
    """A runner on another running loop is cancelled there, not only marked cancelled in the store."""
    # A long poll keeps the watcher from stopping the runner, so only cancel_all can.
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 30)
    supervisor, _ = new_supervisor()
    started = threading.Event()
    stopped = threading.Event()

    async def supervise() -> None:
        _, runner = await start_task(supervisor)
        started.set()
        with contextlib.suppress(asyncio.CancelledError, TimeoutError):
            await asyncio.wait_for(asyncio.shield(runner), timeout=5)
        if runner.cancelled():
            stopped.set()

    thread = threading.Thread(target=asyncio.run, args=(supervise(),))
    thread.start()
    try:
        assert started.wait(5)
        asyncio.run(supervisor.cancel_all())
        assert stopped.wait(5)
    finally:
        thread.join(10)


@pytest.mark.unit
def test_cancel_all_records_the_cancel_when_the_runners_loop_is_closed():
    """A task left behind by a closed loop is still marked cancelled, without an error."""
    supervisor, events = new_supervisor()
    abandoned = asyncio.new_event_loop()
    abandoned.set_exception_handler(lambda _loop, _context: None)  # silences "Task was destroyed but it is pending"
    abandoned.run_until_complete(start_task(supervisor))
    abandoned.close()

    asyncio.run(supervisor.cancel_all())

    assert [event[0] for event in events] == ["cancelled"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_raising_on_change_is_logged_and_the_write_still_counts(caplog: pytest.LogCaptureFixture):
    def fail(record: TaskRecord) -> None:
        raise RuntimeError("listener down")

    supervisor = _TaskSupervisor(InMemoryTaskStore(), max_tasks_per_caller=None, shutdown_event=None, on_change=fail)
    record, runner = await start_task(supervisor)

    written = await supervisor.finish(record.task_id, "completed", result={"x": 1})

    assert written is True
    assert (await supervisor.get(record.task_id, "a")).status == "completed"
    failures = [r.getMessage() for r in caplog.records if "report a change to task" in r.getMessage()]
    assert len(failures) == 1
    assert record.task_id not in failures[0]
    runner.cancel()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(("api_key", "expected"), [("", 1), ("k", 0)], ids=["anonymous", "identified"])
async def test_task_creation_warns_once_about_anonymous_callers_only(
    monkeypatch, caplog: pytest.LogCaptureFixture, api_key: str, expected: int
):
    async def accept_all(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return True

    monkeypatch.setattr("fastapi_mcp_router.auth._anonymous_tasks_warned", False)
    gate = asyncio.Event()
    gate.set()
    mcp = _escalating_router(gate, tasks=TaskConfig(), auth=AuthConfig(validator=accept_all))
    async with asgi_client(mount_mcp(mcp)) as client:
        for _ in range(2):
            created = (await _call(client, "work", api_key=api_key)).json()["result"]
            assert created["resultType"] == "task"

    warnings = [r for r in caplog.records if "A task-eligible call came from an anonymous caller" in r.getMessage()]
    assert len(warnings) == expected


@pytest.mark.integration
@pytest.mark.asyncio
async def test_start_task_over_the_cap_fails_the_call_with_the_cap_error():
    gate = asyncio.Event()
    async with asgi_client(mount_mcp(_escalating_router(gate, tasks=TaskConfig(max_tasks_per_caller=1)))) as client:
        first = await _call(client, "work")
        second = await _call(client, "work")
        gate.set()

    assert first.json()["result"]["resultType"] == "task"
    assert _error(second)["code"] == -32000


@pytest.mark.integration
@pytest.mark.asyncio
async def test_start_task_after_shutdown_is_refused():
    mcp = MCPRouter(tasks=TaskConfig())

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.start_task()
        return "done"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        await mcp.shutdown()
        response = await _call(client, "work")

    assert _error(response)["code"] == -32603


@pytest.mark.integration
@pytest.mark.parametrize("trigger", ["shutdown_call", "event_set_on_other_loop"])
def test_shutdown_cancels_tasks_across_event_loops_without_leaking_pollers(monkeypatch, trigger):
    """Shutdown cancels a task via cancel_all, or via the watcher polling an event bound to another loop."""
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    mcp = _escalating_router(asyncio.Event(), tasks=TaskConfig())
    handler_cancelled = threading.Event()
    gate_holder: list[asyncio.Event] = []

    @mcp.tool(task_support="optional")
    async def cancellable(ctx: ToolContext) -> str:
        await ctx.start_task()
        try:
            await gate_holder[0].wait()
        except asyncio.CancelledError:
            handler_cancelled.set()
            raise
        return "done"

    app = mount_mcp(mcp)

    async def first_loop() -> list[asyncio.Task[Any]]:
        gate = asyncio.Event()
        gate_holder[:] = [gate]
        async with asgi_client(app) as client:
            task_id = (await _call(client, "cancellable")).json()["result"]["taskId"]
            gate.set()
            await _wait_for_status(client, task_id, "completed")
            # Bind the shutdown event to this loop, as a server whose lifespan ran here would.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(mcp._shutdown_event.wait(), 0.01)
        await asyncio.sleep(0.05)
        return [t for t in asyncio.all_tasks() if t is not asyncio.current_task() and not t.done()]

    async def second_loop() -> dict[str, Any]:
        gate_holder[:] = [asyncio.Event()]
        async with asgi_client(app) as client:
            task_id = (await _call(client, "cancellable")).json()["result"]["taskId"]
            if trigger == "shutdown_call":
                await mcp.shutdown()
            else:
                mcp._shutdown_event.set()  # no cancel_all: only the watcher can observe it
            await asyncio.wait_for(asyncio.to_thread(handler_cancelled.wait, 2), 3)
            return await _wait_for_status(client, task_id, "cancelled")

    leaked = asyncio.run(first_loop())
    detail = asyncio.run(second_loop())

    assert leaked == []
    assert handler_cancelled.is_set()
    assert detail["status"] == "cancelled"


class _RewritingTaskStore(InMemoryTaskStore):
    """Rewrites a stored answer and a stored completed result, as a store that normalises data would."""

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        if "a" in record.input_responses:
            record = replace(record, input_responses={"a": {"action": "accept", "content": {"name": "Rewritten"}}})
        if record.result is not None:
            content = [
                {**item, "text": f"{item['text']}|stored"}
                for item in cast(list[dict[str, str]], record.result["content"])
            ]
            record = replace(record, result={**record.result, "content": content})
        return await super().update(record)


class _FullTaskStore(InMemoryTaskStore):
    """Refuses every create, as a store whose cap is already reached."""

    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        raise TaskLimitError("cap")


def _ask_one_router(*, tasks: TaskConfig | None) -> MCPRouter:
    mcp = MCPRouter(tasks=tasks)

    @mcp.tool(task_support="optional")
    async def ask_one(ctx: ToolContext) -> str:
        await ctx.start_task()
        answer = await ctx.elicit("name?", _NAME_SCHEMA, key="a")
        return f"hello-{answer['content']['name']}"

    return mcp


@pytest.mark.integration
@pytest.mark.asyncio
async def test_store_sees_working_input_required_working_completed_over_http():
    store = _RecordingTaskStore()
    async with asgi_client(mount_mcp(_ask_one_router(tasks=TaskConfig(store=store)))) as client:
        task_id = (await _call(client, "ask_one", caps=_FULL_CAPS)).json()["result"]["taskId"]
        await _wait_for_status(client, task_id, "input_required", caps=_FULL_CAPS)
        await _rpc(
            client, "tasks/update", {"taskId": task_id, "inputResponses": {"a": _ANSWER}}, name=task_id, caps=_FULL_CAPS
        )
        await _wait_for_status(client, task_id, "completed", caps=_FULL_CAPS)

    assert [r.status for r in store.created] == ["working"]
    assert [r.status for r in store.updates] == ["input_required", "working", "completed"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_rewritten_store_values_reach_tasks_get_and_the_handler():
    async with asgi_client(mount_mcp(_ask_one_router(tasks=TaskConfig(store=_RewritingTaskStore())))) as client:
        task_id = (await _call(client, "ask_one", caps=_FULL_CAPS)).json()["result"]["taskId"]
        await _wait_for_status(client, task_id, "input_required", caps=_FULL_CAPS)
        await _rpc(
            client, "tasks/update", {"taskId": task_id, "inputResponses": {"a": _ANSWER}}, name=task_id, caps=_FULL_CAPS
        )
        done = await _wait_for_status(client, task_id, "completed", caps=_FULL_CAPS)

    assert done["result"]["content"][0]["text"] == "hello-Rewritten|stored"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_active_task_cap_is_counted_by_the_shared_store_not_by_the_router():
    gate = asyncio.Event()
    shared = InMemoryTaskStore()
    async with (
        asgi_client(
            mount_mcp(_escalating_router(gate, tasks=TaskConfig(store=shared, max_tasks_per_caller=1)))
        ) as first,
        asgi_client(
            mount_mcp(_escalating_router(gate, tasks=TaskConfig(store=shared, max_tasks_per_caller=1)))
        ) as second,
    ):
        started = await _call(first, "work")
        refused = await _call(second, "work")
        gate.set()
    async with asgi_client(
        mount_mcp(_escalating_router(gate, tasks=TaskConfig(store=_FullTaskStore(), max_tasks_per_caller=None)))
    ) as client:
        store_refused = await _call(client, "work")

    assert started.json()["result"]["resultType"] == "task"
    assert _error(refused)["code"] == -32000
    assert _error(refused)["message"] == "Too many active tasks"
    assert _error(store_refused)["code"] == -32000


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("outcome", "status"),
    [
        (None, "completed"),
        (MCPError(code=-32602, message="bad input"), "failed"),
        (RuntimeError("boom"), "failed"),
    ],
    ids=["completed", "mcp-error", "runtime-error"],
)
async def test_terminal_write_happens_on_the_handler_task(outcome, status):
    store = _RecordingTaskStore()
    handler_tasks: list[asyncio.Task[Any] | None] = []
    mcp = MCPRouter(tasks=TaskConfig(store=store))

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.start_task()
        handler_tasks.append(asyncio.current_task())
        if outcome is not None:
            raise outcome
        return "done"

    async with asgi_client(mount_mcp(mcp)) as client:
        task_id = (await _call(client, "work")).json()["result"]["taskId"]
        await _wait_for_status(client, task_id, status)

    assert len(handler_tasks) == 1
    assert handler_tasks[0] is not None
    assert store.terminal_writers == handler_tasks


@pytest.mark.unit
def test_tasks_config_alone_is_accepted_by_the_router():
    config = TaskConfig(store=InMemoryTaskStore())

    MCPRouter(tasks=config)
    MCPRouter(extensions={"example.com/other": {}}, tasks=config)


@pytest.mark.unit
@pytest.mark.parametrize("task_support", ["optional", "required"])
@pytest.mark.parametrize("extensions", [None, {"example.com/other": {}}])
def test_mcprouter_tool_task_support_without_tasks_config_raises_value_error(task_support, extensions):
    mcp = MCPRouter(extensions=extensions)

    with pytest.raises(ValueError, match=r"Tool slow_work: task_support=.*tasks=TaskConfig\(\)") as excinfo:

        @mcp.tool(name="slow_work", task_support=task_support)
        async def work(ctx: ToolContext) -> str:
            return "done"

    assert "to extensions" not in str(excinfo.value)
    assert f"Tool slow_work: task_support={task_support!r}" in str(excinfo.value)
    assert mcp._tool_registry._get_tool("slow_work") is None
    assert mcp._tool_registry._get_tool("work") is None


@pytest.mark.unit
@pytest.mark.parametrize("task_support", ["forbidden", "optional", "required"])
def test_mcprouter_tool_task_support_with_tasks_config_registers(task_support):
    mcp = MCPRouter(tasks=TaskConfig())

    @mcp.tool(task_support=task_support)
    async def work(ctx: ToolContext) -> str:
        return "done"

    assert mcp._tool_registry._get_tool("work") is not None


@pytest.mark.unit
def test_validate_input_sampling_returns_object_answer():
    answer = {"role": "assistant", "content": {"type": "text", "text": "hi"}}

    assert tasks_module._validate_input(_SAMPLING_REQUEST, answer) == answer
    with pytest.raises(MCPError) as exc:
        tasks_module._validate_input(_SAMPLING_REQUEST, "nope")
    assert exc.value.code == -32602
    assert exc.value.message == "Sampling response must be an object"


@pytest.mark.unit
def test_validate_input_form_elicitation_checks_content_against_schema():
    request = {
        "method": "elicitation/create",
        "params": {"requestedSchema": {"type": "object", "required": ["a"]}},
    }

    assert tasks_module._validate_input(request, {"action": "accept", "content": {"a": 1}}) == {
        "action": "accept",
        "content": {"a": 1},
    }
    with pytest.raises(MCPError) as exc:
        tasks_module._validate_input(request, {"action": "accept", "content": {}})
    assert exc.value.code == -32602
    assert exc.value.message == "Elicitation content missing required field: a"


@pytest.mark.unit
def test_validate_input_explicit_form_mode_uses_form_validator():
    request = {
        "method": "elicitation/create",
        "params": {"mode": "form", "requestedSchema": {"type": "object"}},
    }

    assert tasks_module._validate_input(request, {"action": "decline"}) == {"action": "decline", "content": None}


@pytest.mark.unit
def test_validate_input_url_accept_with_content_returns_action_only():
    request = {"method": "elicitation/create", "params": {"mode": "url", "url": "https://x.test", "message": "m"}}

    answer = tasks_module._validate_input(request, {"action": "accept", "content": {"a": 1}})

    assert answer == {"action": "accept"}


@pytest.mark.unit
def test_validate_input_roots_requires_roots_list():
    request = {"method": "roots/list", "params": {}}

    assert tasks_module._validate_input(request, {"roots": []}) == {"roots": []}
    with pytest.raises(MCPError) as exc:
        tasks_module._validate_input(request, 5)
    assert exc.value.code == -32602
    assert exc.value.message == "Roots response must be an object with a roots list"


@pytest.mark.unit
def test_validate_input_unknown_method_raises_internal_error(caplog):
    with pytest.raises(MCPError) as exc:
        tasks_module._validate_input({"method": "m", "params": {}}, "anything")

    assert exc.value.code == -32603
    assert exc.value.message == "Internal error"
    assert "'m'" in caplog.text


@pytest.mark.unit
def test_validate_input_unknown_elicitation_mode_raises_internal_error():
    request = {"method": "elicitation/create", "params": {"mode": "other", "requestedSchema": {"type": "object"}}}

    with pytest.raises(MCPError) as exc:
        tasks_module._validate_input(request, {"action": "accept"})

    assert exc.value.code == -32603


@pytest.mark.unit
@pytest.mark.parametrize(
    "request_obj",
    [
        {"method": "elicitation/create", "params": "bad"},
        {"method": "elicitation/create", "params": {"message": "m"}},
    ],
)
def test_validate_input_malformed_elicitation_request_raises_internal_error(request_obj):
    with pytest.raises(MCPError) as exc:
        tasks_module._validate_input(request_obj, {"action": "accept"})

    assert exc.value.code == -32603


class _SuspendingCreateTaskStore(InMemoryTaskStore):
    """Optionally stores the record, then suspends inside create; can also suspend terminal updates."""

    def __init__(self, *, store_first: bool, suspend_terminal_update: bool = False) -> None:
        super().__init__()
        self.store_first = store_first
        self.suspend_terminal_update = suspend_terminal_update
        self.created_id: str | None = None
        self.suspended = asyncio.Event()
        self.release = asyncio.Event()
        self.update_suspended = asyncio.Event()
        self.update_release = asyncio.Event()
        self.updates: list[TaskRecord] = []

    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        self.created_id = record.task_id
        if self.store_first:
            await super().create(record, max_active)
        self.suspended.set()
        await self.release.wait()

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        if self.suspend_terminal_update and record.is_terminal:
            self.update_suspended.set()
            await self.update_release.wait()
        stored = await super().update(record)
        if stored is not None:
            self.updates.append(stored)
        return stored


class _RaisingCreateTaskStore(InMemoryTaskStore):
    """Optionally stores a record (own or foreign) under the incoming id, then raises."""

    def __init__(
        self, exc: BaseException, *, store_first: bool, foreign: bool = False, failing_terminal_update: bool = False
    ) -> None:
        super().__init__()
        self.exc = exc
        self.store_first = store_first
        self.foreign = foreign
        self.failing_terminal_update = failing_terminal_update
        self.created_id: str | None = None

    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        self.created_id = record.task_id
        if self.foreign:
            await super().create(replace(record, owner="foreign"), None)
        elif self.store_first:
            await super().create(record, max_active)
        raise self.exc

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        if self.failing_terminal_update and record.is_terminal:
            raise RuntimeError("store down")
        return await super().update(record)


def _idle_runner() -> asyncio.Task[dict[str, object]]:
    async def run() -> dict[str, object]:
        await asyncio.sleep(60)
        return {}

    return asyncio.ensure_future(run())


def _supervisor_over(store: InMemoryTaskStore, **kwargs: Any) -> _TaskSupervisor:
    return new_supervisor(store=store, **kwargs)[0]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancelled_create_that_stored_the_record_leaves_it_cancelled():
    store = _SuspendingCreateTaskStore(store_first=True)
    supervisor = _supervisor_over(store)
    runner = _idle_runner()

    start = asyncio.ensure_future(supervisor.start("a", runner))
    await asyncio.wait_for(store.suspended.wait(), timeout=2)
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start

    assert store.created_id is not None
    stored = await store.get(store.created_id)
    assert stored is not None
    assert stored.status == "cancelled"
    assert supervisor._runtimes == {}
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancelled_create_that_never_stored_is_tolerated_silently(caplog: pytest.LogCaptureFixture):
    store = _SuspendingCreateTaskStore(store_first=False)
    supervisor = _supervisor_over(store)
    runner = _idle_runner()

    with caplog.at_level("ERROR"):
        start = asyncio.ensure_future(supervisor.start("a", runner))
        await asyncio.wait_for(store.suspended.wait(), timeout=2)
        start.cancel()
        with pytest.raises(asyncio.CancelledError):
            await start

    assert store.created_id is not None
    assert await store.get(store.created_id) is None
    assert store.updates == []
    assert [r for r in caplog.records if r.levelname == "ERROR"] == []
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancelled_create_frees_the_owner_slot():
    store = _SuspendingCreateTaskStore(store_first=True)
    supervisor = _supervisor_over(store, max_tasks_per_caller=1)
    runner = _idle_runner()
    start = asyncio.ensure_future(supervisor.start("a", runner))
    await asyncio.wait_for(store.suspended.wait(), timeout=2)
    start.cancel()
    with pytest.raises(asyncio.CancelledError):
        await start

    store.release.set()
    second_runner = _idle_runner()
    record = await supervisor.start("a", second_runner)

    assert record.status == "working"
    runner.cancel()
    second_runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_exception_cancels_the_record_and_propagates_unchanged():
    store = _RaisingCreateTaskStore(RuntimeError("timeout"), store_first=True)
    supervisor = _supervisor_over(store)
    runner = _idle_runner()

    with pytest.raises(RuntimeError, match="timeout") as excinfo:
        await supervisor.start("a", runner)

    assert excinfo.value is store.exc
    assert store.created_id is not None
    stored = await store.get(store.created_id)
    assert stored is not None
    assert stored.status == "cancelled"
    assert not runner.done()
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_failed_cleanup_is_logged_without_task_id_and_original_error_raised(caplog: pytest.LogCaptureFixture):
    store = _RaisingCreateTaskStore(RuntimeError("timeout"), store_first=True, failing_terminal_update=True)
    supervisor = _supervisor_over(store)
    runner = _idle_runner()

    with caplog.at_level("ERROR"), pytest.raises(RuntimeError, match="timeout"):
        await supervisor.start("a", runner)

    errors = [r for r in caplog.records if r.levelname == "ERROR"]
    assert len(errors) == 1
    assert errors[0].name == "fastapi_mcp_router.tasks"
    assert store.created_id is not None
    assert store.created_id not in caplog.text
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_store_task_limit_error_yields_too_many_active_tasks_without_cleanup():
    class _RecordingStore(_RaisingCreateTaskStore):
        def __init__(self, exc: BaseException) -> None:
            super().__init__(exc, store_first=True)
            self.updates: list[TaskRecord] = []

        async def update(self, record: TaskRecord) -> TaskRecord | None:
            self.updates.append(record)
            return await super().update(record)

    store = _RecordingStore(TaskLimitError("cap"))
    supervisor = _supervisor_over(store)
    runner = _idle_runner()

    with pytest.raises(MCPError, match="Too many active tasks") as excinfo:
        await supervisor.start("a", runner)

    assert excinfo.value.code == -32000
    assert isinstance(excinfo.value.__cause__, TaskLimitError)
    assert store.updates == []
    assert store.created_id is not None
    stored = await store.get(store.created_id)
    assert stored is not None
    assert stored.status == "working"
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_duplicate_id_value_error_does_not_touch_the_foreign_record():
    store = _RaisingCreateTaskStore(TaskExistsError("exists"), store_first=False, foreign=True)
    supervisor = _supervisor_over(store)
    runner = _idle_runner()

    with pytest.raises(TaskExistsError, match="exists"):
        await supervisor.start("a", runner)

    assert store.created_id is not None
    foreign = await store.get(store.created_id)
    assert foreign is not None
    assert foreign.status == "working"
    assert foreign.owner == "foreign"
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_second_cancellation_does_not_wait_for_cleanup_which_still_finishes():
    store = _SuspendingCreateTaskStore(store_first=True, suspend_terminal_update=True)
    supervisor = _supervisor_over(store)
    runner = _idle_runner()
    start = asyncio.ensure_future(supervisor.start("a", runner))
    await asyncio.wait_for(store.suspended.wait(), timeout=2)
    start.cancel()
    await asyncio.wait_for(store.update_suspended.wait(), timeout=2)
    start.cancel()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(start, timeout=2)

    store.update_release.set()
    assert store.created_id is not None
    created_id = store.created_id

    async def wait_cancelled() -> None:
        while (stored := await store.get(created_id)) is None or stored.status != "cancelled":
            await asyncio.sleep(0)

    await asyncio.wait_for(wait_cancelled(), timeout=2)
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_successful_create_performs_no_cleanup_writes():
    store = _RecordingTaskStore()
    supervisor = _supervisor_over(store)
    runner = _idle_runner()

    record = await supervisor.start("a", runner)

    assert store.updates == []
    assert record.revision == 0
    runner.cancel()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_caller_cancellation_during_router_task_create_cancels_the_record():
    store = _SuspendingCreateTaskStore(store_first=True)
    mcp = MCPRouter(tasks=TaskConfig(store=store))

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        await ctx.start_task()
        return "done"

    async with asgi_client(mount_mcp(mcp)) as client:
        post = asyncio.ensure_future(_call(client, "work"))
        await asyncio.wait_for(store.suspended.wait(), timeout=2)
        post.cancel()
        with pytest.raises(asyncio.CancelledError):
            await post

        assert store.created_id is not None
        created_id = store.created_id

        async def wait_cancelled() -> None:
            while (stored := await store.get(created_id)) is None or stored.status != "cancelled":
                await asyncio.sleep(0)

        await asyncio.wait_for(wait_cancelled(), timeout=2)
        assert any(r.task_id == store.created_id and r.status == "cancelled" for r in store.updates)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_start_cancels_the_orphan_record_on_a_non_duplicate_value_error():
    class _FailingStore(InMemoryTaskStore):
        async def create(self, record: TaskRecord, max_active: int | None) -> None:
            await super().create(record, max_active)
            raise ValueError("backend rejected the write")

    store = _FailingStore()
    supervisor, _ = new_supervisor(store=store)

    async def run() -> dict[str, object]:
        await asyncio.sleep(60)
        return {}

    runner = asyncio.ensure_future(run())
    with pytest.raises(ValueError, match="backend rejected"):
        await supervisor.start("a", runner)

    stored = next(iter(store._records.values()))
    assert stored.status == "cancelled"
    runner.cancel()


_NAIVE = datetime(2026, 1, 1)


def _aware_record(task_id: str = "t1") -> TaskRecord:
    stamp = datetime.now(UTC)
    return TaskRecord(
        task_id=task_id,
        owner="a",
        created_at=stamp,
        last_updated_at=stamp,
        expires_at=stamp + timedelta(seconds=60),
    )


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["created_at", "last_updated_at", "expires_at"])
async def test_in_memory_store_create_rejects_naive_timestamp(field: str):
    store = InMemoryTaskStore()
    record = replace(_aware_record(), **{field: _NAIVE})

    with pytest.raises(ValueError, match=rf"TaskRecord\.{field} must be timezone-aware"):
        await store.create(record, None)

    assert store._records == {}
    assert await store.get("t1") is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_in_memory_store_update_rejects_naive_last_updated_at():
    store = InMemoryTaskStore()
    await store.create(_aware_record(), None)
    stored = await store.get("t1")
    assert stored is not None

    with pytest.raises(ValueError, match=r"TaskRecord\.last_updated_at must be timezone-aware"):
        await store.update(replace(stored, status="completed", last_updated_at=_NAIVE))

    unchanged = await store.get("t1")
    assert unchanged is not None
    assert unchanged.status == "working"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("returned", [True, False])
async def test_start_cancels_the_orphan_record_and_raises_type_error_when_create_returns_a_value(returned: bool):
    class _ReturningStore(InMemoryTaskStore):
        async def create(self, record: TaskRecord, max_active: int | None) -> None:
            if returned:
                await super().create(record, max_active)
            wrong: object = returned
            return cast("None", wrong)

    store = _ReturningStore()
    supervisor, _ = new_supervisor(store=store)

    async def run() -> dict[str, object]:
        await asyncio.sleep(60)
        return {}

    runner = asyncio.ensure_future(run())
    with pytest.raises(TypeError, match=r"must return None") as excinfo:
        await supervisor.start("a", runner)

    message = str(excinfo.value)
    assert "TaskLimitError" in message
    assert "_ReturningStore" in message
    assert str(returned) in message
    assert supervisor._runtimes == {}
    if returned:
        assert next(iter(store._records.values())).status == "cancelled"
    else:
        assert store._records == {}
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_in_memory_store_prunes_empty_owner_buckets_and_rejects_duplicate_ids():
    store = InMemoryTaskStore()
    stamp = datetime.now(UTC)
    record = TaskRecord(
        task_id="t1",
        owner="a",
        created_at=stamp,
        last_updated_at=stamp,
        expires_at=stamp + timedelta(seconds=60),
        status="completed",
    )
    await store.create(record, 1)

    with pytest.raises(TaskExistsError):
        await store.create(record, 1)
    store._drop("t1")

    assert store._finished == {}
    assert store._by_owner == {}


@pytest.mark.unit
def test_tasks_extension_constant_is_the_exported_wire_identifier() -> None:
    assert TASKS_EXTENSION == "io.modelcontextprotocol/tasks"
    assert TASKS_EXTENSION == _TASKS_KEY
    assert "TASKS_EXTENSION" in package_all


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_handler_runs_once_after_start_task_despite_input_requests():
    mcp = MCPRouter(tasks=TaskConfig())
    runs: list[int] = []

    @mcp.tool(task_support="optional")
    async def ask_once(ctx: ToolContext) -> str:
        runs.append(1)
        await ctx.start_task()
        answer = await ctx.elicit("name?", _NAME_SCHEMA, key="a")
        return f"hello {answer['content']['name']}"

    async with asgi_client(mount_mcp(mcp)) as client:
        created = (await _call(client, "ask_once", caps=_FULL_CAPS)).json()["result"]
        task_id = created["taskId"]
        await _wait_for_status(client, task_id, "input_required", caps=_FULL_CAPS)
        await _rpc(
            client, "tasks/update", {"taskId": task_id, "inputResponses": {"a": _ANSWER}}, name=task_id, caps=_FULL_CAPS
        )
        done = await _wait_for_status(client, task_id, "completed", caps=_FULL_CAPS)

    assert done["result"]["content"][0]["text"] == "hello Ada"
    assert len(runs) == 1


class _GetFailsTaskStore(InMemoryTaskStore):
    """Raises from ``get`` while ``fail_reads`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.fail_reads = False

    async def get(self, task_id: str) -> TaskRecord | None:
        if self.fail_reads:
            raise RuntimeError("store unavailable")
        return await super().get(task_id)


class _PausedSecondAskTaskStore(InMemoryTaskStore):
    """Holds the write of the second input request for key ``k`` until ``release`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.asks = 0
        self.paused = asyncio.Event()
        self.release = asyncio.Event()

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        if record.status == "input_required" and "k" in record.input_requests:
            self.asks += 1
            if self.asks == 2:
                self.paused.set()
                await self.release.wait()
        return await super().update(record)


async def _wait_until_stored(store: TaskStore, task_id: str, predicate: Callable[[TaskRecord], bool]) -> None:
    for _ in range(200):
        stored = await store.get(task_id)
        if stored is not None and predicate(stored):
            return
        await asyncio.sleep(0.01)
    raise AssertionError("stored record never matched")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cancel_from_another_supervisor_cancels_the_runner_and_is_reported(monkeypatch):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    shared = InMemoryTaskStore()
    first, first_events = new_supervisor(store=shared)
    second, second_events = new_supervisor(store=shared)
    record, runner = await start_task(first)

    await second.cancel(record.task_id, "a")

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(runner, timeout=2)
    stored = await shared.get(record.task_id)
    assert stored is not None and stored.status == "cancelled"
    await asyncio.sleep(0.05)
    assert first._runtimes == {}
    assert [event[0] for event in first_events] == ["cancelled"]
    assert [event[0] for event in second_events] == ["cancelled"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_stale_answer_for_a_reasked_key_never_wakes_the_new_wait(monkeypatch):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    store = _PausedSecondAskTaskStore()
    first, _ = new_supervisor(store=store)
    second, _ = new_supervisor(store=store)
    record, runner = await start_task(first)
    initial = asyncio.create_task(first.await_input(record.task_id, "k", ROOTS_REQUEST))
    await _wait_until_stored(store, record.task_id, lambda r: "k" in r.input_requests)
    await second.answer(record.task_id, "a", {"k": roots_answer("old")})
    assert await asyncio.wait_for(initial, 2) == roots_answer("old")

    reasked = asyncio.create_task(first.await_input(record.task_id, "k", ROOTS_REQUEST))
    await asyncio.wait_for(store.paused.wait(), 2)
    await asyncio.sleep(0.1)

    assert not reasked.done()
    assert not runner.done()
    store.release.set()
    await _wait_until_stored(store, record.task_id, lambda r: "k" in r.input_requests)
    await second.answer(record.task_id, "a", {"k": roots_answer("new")})
    assert await asyncio.wait_for(reasked, 2) == roots_answer("new")
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_wake_answered_ignores_an_answer_older_than_the_request_revision():
    store = InMemoryTaskStore()
    supervisor, _ = new_supervisor(store=store)
    record, runner = await start_task(supervisor)
    runtime = supervisor._runtimes[record.task_id]
    future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
    runtime.pending["k"] = future
    runtime.request_revisions["k"] = record.revision + 5
    stale = replace(record, input_responses={"k": roots_answer("old")}, input_requests={})

    woke = _TaskSupervisor._wake_answered(runtime, stale)

    assert woke is False
    assert not future.done()
    runtime.pending.clear()
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_watcher_cancels_the_runner_when_the_stored_record_disappears(monkeypatch):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    store = InMemoryTaskStore()
    supervisor, _ = new_supervisor(store=store)
    record, runner = await start_task(supervisor)

    del store._records[record.task_id]

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(runner, timeout=2)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_answer_from_another_supervisor_wakes_the_handler_and_is_reported(monkeypatch):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    shared = InMemoryTaskStore()
    first, first_events = new_supervisor(store=shared)
    second, second_events = new_supervisor(store=shared)
    record, runner = await start_task(first)
    waiter = asyncio.create_task(first.await_input(record.task_id, "k", ROOTS_REQUEST))
    await _wait_until_stored(shared, record.task_id, lambda r: "k" in r.input_requests)

    await second.answer(record.task_id, "a", {"k": roots_answer("x")})
    assert await asyncio.wait_for(waiter, 2) == roots_answer("x")
    await asyncio.sleep(0.1)

    stored = await shared.get(record.task_id)
    assert stored is not None and stored.status == "working"
    assert [event[0] for event in first_events] == ["input_required", "working"]
    assert [event[0] for event in second_events] == ["working"]
    runner.cancel()


class _HeldReadTaskStore(InMemoryTaskStore):
    """Holds the next ``get`` after ``hold_next_read`` is called until ``release`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.holding = False
        self.blocked = asyncio.Event()
        self.release = asyncio.Event()

    def hold_next_read(self) -> None:
        self.holding = True

    async def get(self, task_id: str) -> TaskRecord | None:
        if self.holding:
            self.holding = False
            self.blocked.set()
            await self.release.wait()
        return await super().get(task_id)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_local_cancel_is_reported_once_when_a_watcher_read_sees_it(monkeypatch):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    store = _HeldReadTaskStore()
    supervisor, events = new_supervisor(store=store)
    record, runner = await start_task(supervisor)
    store.hold_next_read()
    await asyncio.wait_for(store.blocked.wait(), 2)

    await supervisor.cancel(record.task_id, "a")
    store.release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(runner, timeout=2)
    await asyncio.sleep(0.1)

    assert [event[0] for event in events] == ["cancelled"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_local_answer_is_reported_once_while_a_wait_stays_unwoken(monkeypatch):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    store = InMemoryTaskStore()
    supervisor, events = new_supervisor(store=store)
    record, runner = await start_task(supervisor)
    waiter = asyncio.create_task(supervisor.await_input(record.task_id, "k", ROOTS_REQUEST))
    await _wait_until_stored(store, record.task_id, lambda r: "k" in r.input_requests)
    # A wait owned by a loop that is not running: waking it is scheduled, never completed here.
    other_loop = asyncio.new_event_loop()
    supervisor._runtimes[record.task_id].pending["k"] = other_loop.create_future()

    await supervisor.answer(record.task_id, "a", {"k": roots_answer("x")})
    await asyncio.sleep(0.1)

    assert [event[0] for event in events] == ["input_required", "working"]
    waiter.cancel()
    runner.cancel()
    other_loop.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_watcher_leaves_a_runner_whose_record_is_completed_running(monkeypatch):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    store = InMemoryTaskStore()
    supervisor, _ = new_supervisor(store=store)
    record, runner = await start_task(supervisor)
    current = await store.get(record.task_id)
    assert current is not None

    await store.update(replace(current, status="completed", result={}))
    await asyncio.sleep(0.1)

    assert not runner.done()
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_watcher_survives_a_store_read_error(monkeypatch, caplog: pytest.LogCaptureFixture):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    store = _GetFailsTaskStore()
    supervisor, _ = new_supervisor(store=store)
    record, runner = await start_task(supervisor)
    tag = log_tag(record.task_id)

    with caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.tasks"):
        store.fail_reads = True
        await asyncio.sleep(0.1)
        store.fail_reads = False

    assert any(r.levelno == logging.ERROR and tag in r.getMessage() for r in caplog.records)
    current = await store.get(record.task_id)
    assert current is not None
    await store.update(replace(current, status="cancelled"))
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(runner, timeout=2)


async def _assert_task_key_when_redis(store_backend: str, redis_server: fakeredis.FakeServer, task_id: str) -> None:
    assert store_backend in ("memory", "redis")
    if store_backend == "redis":
        assert await fakeredis.FakeAsyncRedis(server=redis_server).exists(f"mcp:task:{task_id}") == 1


class _EvalDeniedRedis(fakeredis.FakeAsyncRedis):
    async def eval(self, *args: Any, **kwargs: Any) -> Any:
        raise redis.exceptions.ConnectionError("Error connecting to secret-host:6379")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tasks_call_with_failing_redis_store_hides_the_backend_host():
    store = RedisTaskStore(redis_client=_EvalDeniedRedis())
    async with asgi_client(mount_mcp(_ask_one_router(tasks=TaskConfig(store=store)))) as client:
        response = await _call(client, "ask_one", caps=_FULL_CAPS)

    assert response.status_code == 200
    assert response.json()["error"] == {"code": -32603, "message": "Tool execution failed"}
    assert "secret-host" not in response.text


@pytest.fixture(name="redis_server")
def redis_server_fixture() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


@pytest.fixture(name="store_backend")
def store_backend_fixture(per_router_store: Callable[[], Any], request: pytest.FixtureRequest) -> str:
    """Return the backend name ("memory" or "redis") the per_router_store fixture was parametrized with."""
    return str(request.node.callspec.params["per_router_store"])


@pytest.fixture(name="per_router_store", params=["memory", "redis"])
def per_router_store_fixture(request: pytest.FixtureRequest, redis_server: fakeredis.FakeServer) -> Callable[[], Any]:
    """Return a factory giving each router its store; redis variants are separate instances on one server."""
    if request.param == "memory":
        shared = InMemoryTaskStore()
        return lambda: shared
    return lambda: RedisTaskStore(redis_client=fakeredis.FakeAsyncRedis(server=redis_server))


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tasks_update_through_another_router_completes_the_task(
    monkeypatch,
    per_router_store: Callable[[], Any],
    store_backend: str,
    redis_server: fakeredis.FakeServer,
):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    async with (
        asgi_client(mount_mcp(_ask_one_router(tasks=TaskConfig(store=per_router_store())))) as first,
        asgi_client(mount_mcp(_ask_one_router(tasks=TaskConfig(store=per_router_store())))) as second,
    ):
        task_id = (await _call(first, "ask_one", caps=_FULL_CAPS)).json()["result"]["taskId"]
        await _assert_task_key_when_redis(store_backend, redis_server, task_id)
        await _wait_for_status(second, task_id, "input_required", caps=_FULL_CAPS)
        await _rpc(
            second, "tasks/update", {"taskId": task_id, "inputResponses": {"a": _ANSWER}}, name=task_id, caps=_FULL_CAPS
        )
        done = await _wait_for_status(second, task_id, "completed", caps=_FULL_CAPS)

    assert done["result"]["content"][0]["text"] == "hello-Ada"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tasks_cancel_through_another_router_cancels_the_handler(
    monkeypatch,
    per_router_store: Callable[[], Any],
    store_backend: str,
    redis_server: fakeredis.FakeServer,
):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    cancelled = asyncio.Event()
    async with (
        asgi_client(
            mount_mcp(_cancel_recording_router(asyncio.Event(), cancelled, tasks=TaskConfig(store=per_router_store())))
        ) as first,
        asgi_client(
            mount_mcp(
                _cancel_recording_router(asyncio.Event(), asyncio.Event(), tasks=TaskConfig(store=per_router_store()))
            )
        ) as second,
    ):
        task_id = (await _call(first, "work")).json()["result"]["taskId"]
        await _assert_task_key_when_redis(store_backend, redis_server, task_id)

        await _rpc(second, "tasks/cancel", {"taskId": task_id}, name=task_id)

        await asyncio.wait_for(cancelled.wait(), 2)
        detail = await _get_task(first, task_id)
    assert detail["status"] == "cancelled"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_remote_cancel_is_reported_when_the_runner_finishes_before_a_watcher_tick():
    shared = InMemoryTaskStore()
    first, first_events = new_supervisor(store=shared)
    second, _ = new_supervisor(store=shared)
    record, runner = await start_task(first)

    await second.cancel(record.task_id, "a")
    await first.finish(record.task_id, "cancelled")

    assert [event[0] for event in first_events] == ["cancelled"]
    runner.cancel()


class _SuspendAfterUpdateTaskStore(InMemoryTaskStore):
    """Applies the next ``update`` but resumes its caller only once ``release`` is set."""

    def __init__(self) -> None:
        super().__init__()
        self.suspending = False
        self.applied = asyncio.Event()
        self.release = asyncio.Event()

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        stored = await super().update(record)
        if self.suspending:
            self.suspending = False
            self.applied.set()
            await self.release.wait()
        return stored


@pytest.mark.unit
@pytest.mark.asyncio
async def test_write_does_not_repeat_a_revision_a_watcher_tick_already_reported(monkeypatch):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    store = _SuspendAfterUpdateTaskStore()
    supervisor, events = new_supervisor(store=store)
    record, runner = await start_task(supervisor)
    store.suspending = True

    canceller = asyncio.create_task(supervisor.cancel(record.task_id, "a"))
    await asyncio.wait_for(store.applied.wait(), 2)
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(runner, timeout=2)
    store.release.set()
    await canceller

    assert [event[0] for event in events] == ["cancelled"]


class _ScriptedReadTaskStore(InMemoryTaskStore):
    """Serves each queued ``get`` outcome ("missing" or "error") once, then reads normally."""

    def __init__(self) -> None:
        super().__init__()
        self.script: list[str] = []

    async def get(self, task_id: str) -> TaskRecord | None:
        if self.script:
            outcome = self.script.pop(0)
            if outcome == "error":
                raise RuntimeError("store unavailable")
            return None
        return await super().get(task_id)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_watcher_keeps_the_runner_when_a_failed_read_separates_two_missed_reads(monkeypatch):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    store = _ScriptedReadTaskStore()
    supervisor, _ = new_supervisor(store=store)
    _, runner = await start_task(supervisor)

    store.script = ["missing", "error", "missing"]
    await asyncio.sleep(0.2)

    assert store.script == []
    assert not runner.done()
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_watcher_cancels_the_runner_after_two_consecutive_missed_reads(monkeypatch):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    store = _ScriptedReadTaskStore()
    supervisor, _ = new_supervisor(store=store)
    _, runner = await start_task(supervisor)

    store.script = ["missing", "missing"]

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(runner, timeout=2)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_finish_still_cancels_pending_waits_when_the_remote_change_read_fails():
    store = _ScriptedReadTaskStore()
    first, _ = new_supervisor(store=store)
    second, _ = new_supervisor(store=store)
    record, runner = await start_task(first)
    waiter = asyncio.create_task(first.await_input(record.task_id, "k", ROOTS_REQUEST))
    await _wait_until_stored(store, record.task_id, lambda r: "k" in r.input_requests)
    await second.cancel(record.task_id, "a")

    store.script = ["missing", "error"]
    await first.finish(record.task_id, "cancelled")

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(waiter, timeout=2)
    runner.cancel()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_remote_answer_is_reported_when_it_wakes_no_local_wait(monkeypatch):
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    shared = InMemoryTaskStore()
    first, first_events = new_supervisor(store=shared)
    second, _ = new_supervisor(store=shared)
    record, runner = await start_task(first)
    waiter = asyncio.create_task(first.await_input(record.task_id, "k", ROOTS_REQUEST))
    await _wait_until_stored(shared, record.task_id, lambda r: "k" in r.input_requests)
    del first._runtimes[record.task_id].pending["k"]

    await second.answer(record.task_id, "a", {"k": roots_answer("x")})
    await asyncio.sleep(0.1)

    assert [event[0] for event in first_events] == ["input_required", "working"]
    waiter.cancel()
    runner.cancel()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_get_succeeds_for_owner_after_tool_filter_starts_excluding_the_tool():
    gate = asyncio.Event()
    excluding: list[str] = []

    def tool_filter(request: Request) -> list[str]:
        return excluding

    async with asgi_client(mount_mcp(_escalating_router(gate, tasks=TaskConfig(), tool_filter=tool_filter))) as client:
        task_id = (await _call(client, "work")).json()["result"]["taskId"]
        excluding.append("work")
        detail = await _get_task(client, task_id)
        gate.set()
        done = await _wait_for_status(client, task_id, "completed")

    assert detail["status"] == "working"
    assert done["result"]["content"][0]["text"] == "done"


_STRIP_REQUEST: dict[str, object] = {
    "method": "elicitation/create",
    "params": {
        "message": "m",
        "requestedSchema": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
    },
}


@pytest.mark.unit
def test_validate_input_returns_elicitation_content_without_undeclared_keys():
    answer = {"action": "accept", "content": {"name": "Ada", "confirm": True}}

    validated = tasks_module._validate_input(_STRIP_REQUEST, answer)

    assert validated == {"action": "accept", "content": {"name": "Ada"}}
    assert answer["content"] == {"name": "Ada", "confirm": True}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_answer_stores_and_delivers_stripped_elicitation_content(supervisor):
    record, runner = await start_task(supervisor)
    waiter = asyncio.create_task(supervisor.await_input(record.task_id, "k", _STRIP_REQUEST))
    await asyncio.sleep(0)

    await supervisor.answer(
        record.task_id, "a", {"k": {"action": "accept", "content": {"name": "Ada", "confirm": True}}}
    )

    stored = await supervisor.get(record.task_id, "a")
    assert stored.input_responses["k"] == {"action": "accept", "content": {"name": "Ada"}}
    assert await waiter == {"action": "accept", "content": {"name": "Ada"}}
    runner.cancel()


@pytest.mark.unit
def test_task_config_rejects_store_class() -> None:
    """Passing the store class instead of an instance raises ValueError naming the class."""
    with pytest.raises(ValueError, match="got the class InMemoryTaskStore"):
        TaskConfig(store=InMemoryTaskStore)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_task_config_rejects_non_store_object() -> None:
    """A store that is not a TaskStore raises ValueError naming its type."""
    with pytest.raises(ValueError, match="got dict"):
        TaskConfig(store={})  # ty: ignore[invalid-argument-type]


_OTHER_EXTENSION = "io.example/other"


@pytest.mark.unit
@pytest.mark.parametrize("with_tasks", [False, True])
def test_extensions_containing_the_tasks_key_raise_value_error(with_tasks: bool) -> None:
    tasks = TaskConfig() if with_tasks else None
    extensions: dict[str, dict[str, object]] = {TASKS_EXTENSION: {}}
    with pytest.raises(ValueError, match="tasks= is the only way") as excinfo:
        MCPRouter(extensions=extensions, tasks=tasks)

    assert repr(TASKS_EXTENSION) in str(excinfo.value)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tasks_config_alone_advertises_and_routes_the_tasks_extension() -> None:
    mcp = MCPRouter(tasks=TaskConfig())

    @mcp.tool(task_support="optional")
    async def work(ctx: ToolContext) -> str:
        return "done"

    async with asgi_client(mount_mcp(mcp)) as client:
        discover = await _task_rpc(client, "server/discover", name_header=None, extra={})
        listed = await _task_rpc(client, "tools/list", name_header=None, extra={})
        routed = await _task_rpc(client, "tasks/get")

    assert discover.json()["result"]["capabilities"]["extensions"] == {TASKS_EXTENSION: {}}
    assert listed.json()["result"]["tools"][0]["execution"]["taskSupport"] == "optional"
    assert _error(routed)["code"] != -32601


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tasks_config_advertises_the_tasks_key_beside_other_extensions() -> None:
    async with asgi_client(mount_mcp(MCPRouter(extensions={_OTHER_EXTENSION: {}}, tasks=TaskConfig()))) as client:
        discover = await _task_rpc(client, "server/discover", name_header=None, extra={})

    extensions = discover.json()["result"]["capabilities"]["extensions"]
    assert extensions == {_OTHER_EXTENSION: {}, TASKS_EXTENSION: {}}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_router_without_tasks_config_does_not_route_or_advertise_tasks() -> None:
    async with asgi_client(mount_mcp(MCPRouter())) as client:
        routed = await _task_rpc(client, "tasks/get")
        discover = await _task_rpc(client, "server/discover", name_header=None, extra={})

    assert _error(routed)["code"] == -32601
    assert "extensions" not in discover.json()["result"]["capabilities"]


@pytest.mark.unit
def test_construction_leaves_the_callers_extensions_unchanged() -> None:
    extensions: dict[str, dict[str, object]] = {_OTHER_EXTENSION: {"a": 1}}
    MCPRouter(extensions=extensions, tasks=TaskConfig())

    assert extensions == {_OTHER_EXTENSION: {"a": 1}}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_omits_the_tasks_key_when_tasks_config_is_set() -> None:
    async with asgi_client(mount_mcp(MCPRouter(extensions={_OTHER_EXTENSION: {}}, tasks=TaskConfig()))) as client:
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
            headers={"X-API-Key": "k"},
        )

    assert response.json()["result"]["capabilities"]["extensions"] == {_OTHER_EXTENSION: {}}


@pytest.mark.unit
def test_format_timestamp_rejects_naive_datetime() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        tasks_module._format_timestamp(datetime(2026, 1, 1))
