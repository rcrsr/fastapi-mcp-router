"""In-process task manager for the MCP tasks extension.

Tracks long-running tool calls that a handler escalated into tasks. Records
live in memory, are bound to the caller that created them, and expire after
``_TASK_TTL_MS``; every operation first sweeps expired records. There are no
awaits between a status check and the matching write, so the first terminal
write (complete, fail, cancel) wins.

With a per-caller cap, one owner retains at most ``_RETENTION_FACTOR`` times that
cap in records; finished records beyond it are evicted oldest first.
"""

import asyncio
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Literal

from fastapi_mcp_router.exceptions import MCPError

TaskStatus = Literal["working", "input_required", "completed", "failed", "cancelled"]

_TASK_TTL_MS = 3_600_000
_RETENTION_FACTOR = 2
_TERMINAL_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})
_UNKNOWN_TASK_MESSAGE = "Unknown task"


def _now_iso() -> str:
    """Return the current UTC time as ISO-8601 with millisecond precision and a Z suffix."""
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


@dataclass
class _TaskRecord:
    """Mutable state of one task, owned by the manager."""

    task_id: str
    owner: str | None
    created_at: str
    last_updated_at: str
    created_monotonic: float
    status: TaskStatus = "working"
    input_requests: dict[str, dict[str, object]] = field(default_factory=dict)
    pending: dict[str, asyncio.Future[object]] = field(default_factory=dict)
    validators: dict[str, Callable[[object], object]] = field(default_factory=dict)
    result: dict[str, object] | None = None
    error: dict[str, object] | None = None
    runner: asyncio.Task[dict[str, object]] | None = None
    finished_seq: int = 0

    @property
    def is_terminal(self) -> bool:
        """Whether the task reached completed, failed, or cancelled."""
        return self.status in _TERMINAL_STATUSES


class _TaskManager:
    """Stores task records and applies the tasks/* operations to them."""

    def __init__(
        self,
        max_tasks_per_caller: int | None = None,
        *,
        on_change: Callable[[_TaskRecord], None] | None = None,
    ) -> None:
        """Initialize an empty manager.

        Args:
            max_tasks_per_caller: Most non-terminal tasks one owner may hold; None is unlimited.
                One owner also retains at most twice this many records in total, so finished
                records are evicted oldest first when a create would exceed that bound.
            on_change: Called synchronously after each status change once its wire-visible
                fields are written; not called on create or no-op paths. It must not raise.
        """
        self._on_change = on_change
        self._tasks: dict[str, _TaskRecord] = {}
        self._by_owner: dict[str | None, dict[str, _TaskRecord]] = {}
        self._active: dict[str | None, int] = {}
        self._finish_count = 0
        self._max_tasks_per_caller = max_tasks_per_caller

    def create(self, owner: str | None) -> _TaskRecord:
        """Create and store a working task before returning it.

        Expired records are swept first so they do not count against the cap. When the
        owner already retains the maximum number of records, its oldest finished records
        are evicted to make room.

        Args:
            owner: Caller identity the task is bound to

        Returns:
            The stored record, fetchable via ``get`` immediately

        Raises:
            MCPError: -32000 when the owner already holds the maximum number of non-terminal tasks
        """
        self._sweep()
        owned = self._by_owner.get(owner, {})
        if self._max_tasks_per_caller is not None:
            if self._active.get(owner, 0) >= self._max_tasks_per_caller:
                raise MCPError(code=-32000, message="Too many active tasks")
            retained_max = self._max_tasks_per_caller * _RETENTION_FACTOR
            if len(owned) >= retained_max:
                finished = sorted((r for r in owned.values() if r.is_terminal), key=lambda r: r.finished_seq)
                for old in finished[: len(owned) - retained_max + 1]:
                    self._drop(old)
        now = _now_iso()
        record = _TaskRecord(
            task_id=str(uuid.uuid4()),
            owner=owner,
            created_at=now,
            last_updated_at=now,
            created_monotonic=time.monotonic(),
        )
        self._tasks[record.task_id] = record
        self._by_owner.setdefault(owner, {})[record.task_id] = record
        self._active[owner] = self._active.get(owner, 0) + 1
        return record

    def get(self, task_id: str, owner: str | None) -> _TaskRecord:
        """Look up a task for its owner after sweeping expired records.

        Args:
            task_id: Task identifier
            owner: Caller identity making the request

        Returns:
            The task record

        Raises:
            MCPError: -32602 when the task is unknown, expired, or owned by another caller
        """
        self._sweep()
        record = self._tasks.get(task_id)
        if record is None or record.owner != owner:
            raise MCPError(code=-32602, message=_UNKNOWN_TASK_MESSAGE)
        return record

    def update(self, task_id: str, owner: str | None, input_responses: dict[str, object]) -> None:
        """Deliver answers to parked input requests.

        Unknown or already-answered keys are ignored, and terminal tasks are left untouched.
        Every answer is validated first; one invalid answer rejects the whole call and
        leaves all requests pending. When no request remains pending the task returns to working.

        Args:
            task_id: Task identifier
            owner: Caller identity making the request
            input_responses: Answers keyed by input request key

        Raises:
            MCPError: -32602 when the task is unknown, expired, or foreign, or an answer is invalid
        """
        record = self.get(task_id, owner)
        if record.is_terminal:
            return
        validated: dict[str, object] = {}
        for key, answer in input_responses.items():
            future = record.pending.get(key)
            if future is None or future.done():
                continue
            validated[key] = record.validators[key](answer)
        answered = False
        for key, value in validated.items():
            future = record.pending.pop(key)
            record.validators.pop(key, None)
            record.input_requests.pop(key, None)
            future.set_result(value)
            answered = True
        if not answered:
            return
        if record.status == "input_required" and not record.pending:
            record.status = "working"
        record.last_updated_at = _now_iso()
        self._notify_change(record)

    def cancel(self, task_id: str, owner: str | None) -> None:
        """Cancel a task; a no-op when it is already terminal.

        Args:
            task_id: Task identifier
            owner: Caller identity making the request

        Raises:
            MCPError: -32602 when the task is unknown, expired, or foreign
        """
        record = self.get(task_id, owner)
        self._cancel_record(record)

    async def await_input(
        self,
        record: _TaskRecord,
        key: str,
        request: dict[str, object],
        validate: Callable[[object], object] | None = None,
    ) -> object:
        """Park the task in input_required until ``update`` answers ``key``.

        Args:
            record: Task whose handler needs input
            key: Input request key
            request: Request object ({method, params}) shown under inputRequests
            validate: Validates and normalises the answer in ``update``; it must raise
                MCPError -32602 for a bad answer. Defaults to accepting any answer.

        Returns:
            The client's validated answer for ``key``

        Raises:
            MCPError: -32602 when ``key`` already has a pending request
            asyncio.CancelledError: When the task is cancelled or expires while waiting
        """
        if record.is_terminal:
            raise asyncio.CancelledError
        existing = record.pending.get(key)
        if existing is not None and not existing.done():
            raise MCPError(code=-32602, message=f"Input request key {key!r} is already pending")
        future: asyncio.Future[object] = asyncio.get_running_loop().create_future()
        record.pending[key] = future
        record.validators[key] = validate if validate is not None else (lambda answer: answer)
        record.input_requests[key] = request
        record.status = "input_required"
        record.last_updated_at = _now_iso()
        self._notify_change(record)
        try:
            return await future
        finally:
            if record.pending.get(key) is future:
                del record.pending[key]
                record.validators.pop(key, None)
                record.input_requests.pop(key, None)
                if record.status == "input_required" and not record.pending:
                    record.status = "working"
                    record.last_updated_at = _now_iso()
                    self._notify_change(record)

    def complete(self, record: _TaskRecord, result: dict[str, object]) -> bool:
        """Mark the task completed with the stamped tools/call result.

        Args:
            record: Task to finish
            result: The tools/call result

        Returns:
            True if this was the first terminal write
        """
        if record.is_terminal:
            return False
        record.result = result
        self._finish(record, "completed")
        return True

    def fail(self, record: _TaskRecord, code: int, message: str, data: dict[str, object] | None = None) -> bool:
        """Mark the task failed with a JSON-RPC style error.

        Args:
            record: Task to fail
            code: Error code
            message: Error message
            data: Optional error data

        Returns:
            True if this was the first terminal write
        """
        if record.is_terminal:
            return False
        error: dict[str, object] = {"code": code, "message": message}
        if data is not None:
            error["data"] = data
        record.error = error
        self._finish(record, "failed")
        return True

    def mark_cancelled(self, record: _TaskRecord) -> bool:
        """Mark the task cancelled without touching its runner.

        Args:
            record: Task to cancel

        Returns:
            True if this was the first terminal write
        """
        if record.is_terminal:
            return False
        self._finish(record, "cancelled")
        return True

    def create_result(self, record: _TaskRecord) -> dict[str, object]:
        """Build the CreateTaskResult wire object.

        Args:
            record: The new task

        Returns:
            Result with resultType "task"
        """
        return {
            "resultType": "task",
            "taskId": record.task_id,
            "status": record.status,
            "createdAt": record.created_at,
            "lastUpdatedAt": record.last_updated_at,
            "ttlMs": _TASK_TTL_MS,
        }

    def detailed(self, record: _TaskRecord) -> dict[str, object]:
        """Build the tasks/get result wire object.

        Args:
            record: Task to describe

        Returns:
            Result with resultType "complete" plus the status-specific field
        """
        detail: dict[str, object] = {
            "resultType": "complete",
            "taskId": record.task_id,
            "status": record.status,
            "createdAt": record.created_at,
            "lastUpdatedAt": record.last_updated_at,
            "ttlMs": _TASK_TTL_MS,
        }
        if record.status == "input_required":
            detail["inputRequests"] = dict(record.input_requests)
        elif record.status == "completed":
            detail["result"] = record.result
        elif record.status == "failed":
            detail["error"] = record.error
        return detail

    def _finish(self, record: _TaskRecord, status: TaskStatus) -> None:
        """Apply a terminal status and release any parked input requests."""
        self._active[record.owner] -= 1
        self._finish_count += 1
        record.finished_seq = self._finish_count
        record.status = status
        record.last_updated_at = _now_iso()
        record.input_requests.clear()
        for future in record.pending.values():
            future.cancel()
        record.pending.clear()
        record.validators.clear()
        self._notify_change(record)

    def _notify_change(self, record: _TaskRecord) -> None:
        """Report a completed state change to the ``on_change`` hook, if one is set."""
        if self._on_change is not None:
            self._on_change(record)

    def cancel_all(self) -> None:
        """Cancel every non-terminal task and its runner, for router shutdown."""
        for record in list(self._tasks.values()):
            self._cancel_record(record)

    def _sweep(self) -> None:
        """Expire every record past its lifetime, cancelling live runners."""
        now = time.monotonic()
        expired: list[_TaskRecord] = []
        for record in self._tasks.values():
            if (now - record.created_monotonic) * 1000 < _TASK_TTL_MS:
                break
            expired.append(record)
        for record in expired:
            self._expire(record)

    def _cancel_record(self, record: _TaskRecord) -> None:
        """Mark a non-terminal record cancelled and cancel its runner."""
        if not self.mark_cancelled(record):
            return
        if record.runner is not None:
            record.runner.cancel()

    def _expire(self, record: _TaskRecord) -> None:
        """Cancel the runner of an expired task and drop its record."""
        self._cancel_record(record)
        self._drop(record)

    def _drop(self, record: _TaskRecord) -> None:
        """Remove a terminal record from the store and its owner's index."""
        self._tasks.pop(record.task_id, None)
        owned = self._by_owner.get(record.owner)
        if owned is None:
            return
        owned.pop(record.task_id, None)
        if not owned:
            del self._by_owner[record.owner]
            self._active.pop(record.owner, None)
