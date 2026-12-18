"""Task records, stores, and the supervisor for the MCP tasks extension.

A ``TaskStore`` holds every task record and is the single source of task state.
``_TaskSupervisor`` applies the tasks/* operations to a store with compare-and-set
writes, and keeps only process-local handles: the runner of each escalated task,
the futures its handler waits on for input, and a watcher. About once per second the
watcher cancels the task on shutdown or expiry, stops the runner when the stored record
is gone or cancelled by another worker, and wakes input waits whose answers another
worker stored. The first terminal write wins; later writes find the record terminal
and stop.
"""

import asyncio
import calendar
import copy
import heapq
import logging
import math
import re
import uuid
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Final, Literal
from urllib.parse import urlsplit

from fastapi_mcp_router.exceptions import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    SERVER_ERROR,
    MCPError,
    TaskExistsError,
    TaskLimitError,
)
from fastapi_mcp_router.telemetry import log_tag

logger = logging.getLogger(__name__)

# Extension key that `tasks=` advertises in server/discover; it must not be passed in `extensions`.
TASKS_EXTENSION: Final = "io.modelcontextprotocol/tasks"

TaskStatus = Literal["working", "input_required", "completed", "failed", "cancelled"]

_DEFAULT_MAX_TASKS_PER_CALLER = 100
_TASK_TTL_MS = 3_600_000
_TASK_WATCH_POLL_SECONDS = 1.0
"""Seconds between watcher ticks per running task; module-level so tests can shorten it."""
_TASK_WATCH_READ_TIMEOUT_POLLS = 3
"""A watcher read slower than this many poll intervals counts as a failed tick."""
_TASK_WATCH_MISSING_READS = 2
"""Consecutive missing reads before the watcher treats a record as gone."""
_TERMINAL_STATUSES: frozenset[str] = frozenset({"completed", "failed", "cancelled"})
_UNKNOWN_TASK_MESSAGE = "Unknown task"


def _utc_now() -> datetime:
    """Return the current UTC time truncated to milliseconds; the single clock for tasks and their stores."""
    now = datetime.now(UTC)
    return now.replace(microsecond=now.microsecond // 1000 * 1000)


def _format_timestamp(value: datetime) -> str:
    """Return ``value`` as ISO-8601 in UTC with millisecond precision and a Z suffix.

    Raises:
        ValueError: If ``value`` is a naive datetime.
    """
    if value.tzinfo is None:
        raise ValueError("TaskRecord timestamps must be timezone-aware")
    return value.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _require_aware_timestamps(record: "TaskRecord", *fields: str) -> None:
    """Raise ``ValueError`` naming the first of ``fields`` that is a naive datetime on ``record``."""
    for name in fields:
        if getattr(record, name).tzinfo is None:
            raise ValueError(f"TaskRecord.{name} must be timezone-aware")


_RECORD_TIMESTAMPS = ("created_at", "last_updated_at", "expires_at")


def _parse_timestamp(value: str) -> datetime:
    """Parse an ISO-8601 timestamp with a Z or numeric offset into a timezone-aware UTC datetime."""
    parsed = datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(f"timestamp {value!r} has no UTC offset")
    return parsed.astimezone(UTC)


@dataclass(frozen=True)
class TaskRecord:
    """Frozen snapshot of one task, as persisted by a ``TaskStore``.

    The timestamps are ``datetime`` values, so a store serializes them itself.

    Attributes:
        task_id: Unique task identifier.
        owner: Caller that created the task; None for anonymous callers.
        created_at: Creation time, timezone-aware UTC, millisecond precision.
        last_updated_at: Time of the last update to the record, same type and precision.
        expires_at: Timezone-aware UTC instant after which the task no longer exists.
        status: Current task status.
        input_requests: Outstanding input requests keyed by request key.
        input_responses: Validated answers to input requests, keyed the same way. Kept after
            the handler reads an answer, so a record write never races the handler; cleared
            when the same key is asked again or the task ends.
        result: Final result once completed.
        error: Error object once failed.
        revision: Compare-and-set counter, incremented by every successful update.
    """

    task_id: str
    owner: str | None
    created_at: datetime
    last_updated_at: datetime
    expires_at: datetime
    status: TaskStatus = "working"
    input_requests: dict[str, dict[str, object]] = field(default_factory=dict)
    input_responses: dict[str, object] = field(default_factory=dict)
    result: dict[str, object] | None = None
    error: dict[str, object] | None = None
    revision: int = 0

    @property
    def is_terminal(self) -> bool:
        """Whether the task reached completed, failed, or cancelled."""
        return self.status in _TERMINAL_STATUSES


class TaskStore(ABC):
    """Abstract base class for MCP task record persistence.

    Implementations must be safe for concurrent async access. All methods
    are async to allow I/O-bound backends (Redis, database) without interface
    changes. Backend exceptions propagate to the caller.

    Guarantees:
        Every guarantee below is executable: ``fastapi_mcp_router.TASK_STORE_CHECKS`` holds one
        check per bullet, named in it. Run them against a custom store (see ``TaskStoreHarness``).

        - ``check_create_round_trips_every_field``: create stores the record at revision 0, and
          get returns an equal record, every field round-tripping with its timestamps at millisecond
          precision. A get right after create sees
          the write (read-your-writes).
        - ``check_live_duplicate_id_raises``: creating a live duplicate id raises
          ``TaskExistsError`` and leaves the stored record unchanged.
        - ``check_cap_counts_only_non_terminal_per_owner``: with ``max_active`` set, create
          raises ``TaskLimitError`` and stores nothing when the owner holds that many non-terminal
          records; terminal records do not count, anonymous callers share one count, and owners are
          independent.
        - ``check_concurrent_creates_stop_at_cap``: concurrent creates at the cap store exactly up
          to the cap.
        - ``check_retention_evicts_terminal_in_finish_order``: an owner keeps at most
          ``2 * max_active`` records, evicting its terminal records in finish order (the order in which the
          store applied the terminal updates) and never a non-terminal one.
        - ``check_expired_record_is_absent``: a record whose ``expires_at`` has passed is absent:
          get and update return None, it does not count toward the cap, and its id is reusable.
        - ``check_update_is_compare_and_set``: update with a stale revision returns None; success
          returns revision + 1 with only the six mutable fields changed, and owner, created_at,
          and expires_at never change. A get after a successful update returns it
          (read-your-writes).
        - ``check_terminal_record_never_changes``: a terminal record never changes.
        - ``check_concurrent_updates_one_wins``: of concurrent updates at the same revision,
          exactly one wins.
        - ``check_records_never_alias_stored_state``: returned records and created inputs never
          alias stored state.
        - ``check_cancelled_create_is_all_or_nothing``: a cancelled create is either fully visible
          or never stored, and never holds a cap slot invisibly.

    Example::

        class MyTaskStore(TaskStore):
            async def get(self, task_id):
                ...
    """

    @abstractmethod
    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        """Store a new record, enforcing the per-owner active-task cap.

        Expired records are absent and do not count. Return None: any other return value is a
        contract violation and the router raises ``TypeError`` after cancelling the record.
        When ``max_active`` is set and the owner already holds that many non-terminal records,
        nothing is stored and ``TaskLimitError`` is raised. Anonymous callers share one count.
        Otherwise the record is stored at revision 0 and the retention bound applies:
        at most ``2 * max_active`` records per owner are kept, evicting that owner's terminal
        records in finish order, never a non-terminal one. With ``max_active=None`` nothing bounds
        retention except the TTL.

        If cancelled, the record must be either visible to a subsequent `get` or never stored.

        Args:
            record: Record to store.
            max_active: Most non-terminal records one owner may hold; None is unlimited.

        Raises:
            ValueError: If a timestamp of ``record`` is naive (the bundled stores store nothing).
            TaskLimitError: If the owner already holds ``max_active`` non-terminal records;
                nothing is stored and the router does not clean up.
            TaskExistsError: If a record with the same task_id already exists. Any exception
                other than ``TaskExistsError`` and ``TaskLimitError`` is treated as a possibly
                partial write and the record is cancelled.
        """

    @abstractmethod
    async def get(self, task_id: str) -> TaskRecord | None:
        """Return a copy of the record, or None when absent or expired. No owner check.

        The worker running a task calls this about once per second for that task. A read
        after a successful ``create`` or ``update`` must see that write (read-your-writes);
        a store that can return None for a record it has stored risks cancelling a live task.
        """

    @abstractmethod
    async def update(self, record: TaskRecord) -> TaskRecord | None:
        """Compare-and-set on ``record.revision``.

        Replaces only status, last_updated_at, input_requests, input_responses, result, and
        error; task_id, owner, created_at, and expires_at never change.

        Args:
            record: Desired state, carrying the revision it was read at.

        Returns:
            The stored record at revision + 1, or None when the record is absent, expired,
            terminal, or its revision differs.
        """


@dataclass(frozen=True, kw_only=True)
class TaskConfig:
    """Settings for the tasks extension.

    Attributes:
        store: Where task records live. Defaults to an in-process store, which
            makes tasks per-process.
        max_tasks_per_caller: Maximum non-terminal tasks one caller may hold
            (default 100); None means unlimited. Anonymous callers share one
            count. Over the limit ``ctx.start_task()`` raises MCPError -32000,
            which fails the call. The cap is enforced by the task store, so it
            is shared by every router that uses the same store.

    Raises:
        ValueError: If max_tasks_per_caller is not a positive int or None, or store is not a TaskStore instance.
    """

    store: TaskStore | None = None
    max_tasks_per_caller: int | None = _DEFAULT_MAX_TASKS_PER_CALLER

    def __post_init__(self) -> None:
        """Validate fields, raising ValueError on bad configuration."""
        cap = self.max_tasks_per_caller
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap <= 0):
            raise ValueError("TaskConfig.max_tasks_per_caller must be a positive int or None.")
        store = self.store
        if store is not None and not isinstance(store, TaskStore):
            if isinstance(store, type):
                raise ValueError(
                    f"TaskConfig.store must be a TaskStore instance, got the class {store.__name__}. "
                    f"Pass an instance, e.g. store={store.__name__}()."
                )
            raise ValueError(f"TaskConfig.store must be a TaskStore instance, got {type(store).__name__}.")


class InMemoryTaskStore(TaskStore):
    """In-process task store. Holds no asyncio primitives and its methods never suspend.

    Without a ``max_active`` cap nothing bounds retention except the TTL.
    """

    def __init__(self) -> None:
        """Initialize an empty store."""
        self._records: dict[str, TaskRecord] = {}
        self._by_owner: dict[str | None, set[str]] = {}
        self._finished: dict[str | None, list[str]] = {}
        self._expiries: list[tuple[datetime, str]] = []

    def _drop(self, task_id: str) -> None:
        record = self._records.pop(task_id)
        owned = self._by_owner.get(record.owner)
        if owned is not None:
            owned.discard(task_id)
            if not owned:
                del self._by_owner[record.owner]
        finished = self._finished.get(record.owner)
        if finished is not None and task_id in finished:
            finished.remove(task_id)
            if not finished:
                del self._finished[record.owner]

    def _mark_finished(self, record: TaskRecord) -> None:
        self._finished.setdefault(record.owner, []).append(record.task_id)

    def _purge_expired(self, now: datetime) -> None:
        while self._expiries and now >= self._expiries[0][0]:
            _, task_id = heapq.heappop(self._expiries)
            record = self._records.get(task_id)
            if record is not None and now >= record.expires_at:
                self._drop(task_id)

    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        """Store a copy of the record at revision 0; see ``TaskStore.create``."""
        _require_aware_timestamps(record, *_RECORD_TIMESTAMPS)
        self._purge_expired(_utc_now())
        if record.task_id in self._records:
            raise TaskExistsError("A task with this id already exists.")
        owned = [self._records[task_id] for task_id in self._by_owner.get(record.owner, ())]
        if max_active is not None and sum(1 for r in owned if not r.is_terminal) >= max_active:
            raise TaskLimitError("The owner already holds the maximum number of active tasks.")
        stored = replace(copy.deepcopy(record), revision=0)
        self._records[stored.task_id] = stored
        self._by_owner.setdefault(stored.owner, set()).add(stored.task_id)
        heapq.heappush(self._expiries, (stored.expires_at, stored.task_id))
        if stored.is_terminal:
            self._mark_finished(stored)
        if max_active is not None:
            held = len(owned) + 1
            while held > 2 * max_active and self._finished.get(stored.owner):
                self._drop(self._finished[stored.owner][0])
                held -= 1

    async def get(self, task_id: str) -> TaskRecord | None:
        """Return a copy of the record; see ``TaskStore.get``."""
        record = self._records.get(task_id)
        if record is None or _utc_now() >= record.expires_at:
            return None
        return copy.deepcopy(record)

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        """Compare-and-set on revision; see ``TaskStore.update``."""
        _require_aware_timestamps(record, "last_updated_at")
        stored = self._records.get(record.task_id)
        if stored is None or _utc_now() >= stored.expires_at:
            return None
        if stored.is_terminal or stored.revision != record.revision:
            return None
        updated = replace(
            stored,
            status=record.status,
            last_updated_at=record.last_updated_at,
            input_requests=copy.deepcopy(record.input_requests),
            input_responses=copy.deepcopy(record.input_responses),
            result=copy.deepcopy(record.result),
            error=copy.deepcopy(record.error),
            revision=stored.revision + 1,
        )
        self._records[updated.task_id] = updated
        if updated.is_terminal:
            self._mark_finished(updated)
        return copy.deepcopy(updated)


_ELICITATION_ACTIONS = frozenset({"accept", "decline", "cancel"})


def _validate_elicitation_response(client_response: object, requested_schema: dict) -> dict[str, object]:
    """Validate a client elicitation answer and normalise it to action and content.

    Args:
        client_response: The client's answer: a dict with ``action`` and optional ``content``.
        requested_schema: JSON Schema the accepted content must satisfy.

    Returns:
        Dict with ``action`` and ``content``; accepted content is the normalised content
        from ``_validate_elicitation_content`` (keys the schema does not declare are dropped).

    Raises:
        MCPError: -32602 if the answer is not an object, the action is unknown, or an
            accepted answer lacks required content or has content that does not match the schema;
            -32603 if the schema holds an invalid ``pattern``.
    """
    if not isinstance(client_response, dict):
        raise MCPError(code=INVALID_PARAMS, message="Elicitation response must be an object")
    action = client_response.get("action", "cancel")
    content = client_response.get("content")
    if not isinstance(action, str) or action not in _ELICITATION_ACTIONS:
        raise MCPError(
            code=INVALID_PARAMS,
            message="Elicitation action must be one of: accept, decline, cancel",
        )
    # Validate content against requestedSchema only for accept action
    if action == "accept":
        if content is None:
            if requested_schema.get("required"):
                raise MCPError(
                    code=INVALID_PARAMS,
                    message="Elicitation accept response requires content for the requested schema",
                )
        else:
            content = _validate_elicitation_content(content, requested_schema)
    return {"action": action, "content": content}


def _validate_url_elicitation_response(answer: object) -> dict[str, object]:
    """Validate a client URL-mode elicitation answer and reduce it to the action.

    Args:
        answer: The client's answer: a dict with ``action``. Any ``content`` is ignored.

    Returns:
        Dict with ``action`` only.

    Raises:
        MCPError: -32602 if the answer is not an object or the action is unknown.
    """
    if not isinstance(answer, dict):
        raise MCPError(code=INVALID_PARAMS, message="Elicitation response must be an object")
    action = answer.get("action", "cancel")
    if not isinstance(action, str) or action not in _ELICITATION_ACTIONS:
        raise MCPError(
            code=INVALID_PARAMS,
            message="Elicitation action must be one of: accept, decline, cancel",
        )
    return {"action": action}


def _is_allowed_value(value: object, allowed: list) -> bool:
    """Return True if an allowed value equals ``value`` and both or neither are bool."""
    return any(isinstance(a, bool) == isinstance(value, bool) and a == value for a in allowed)


def _allowed_values(field_schema: dict) -> list | None:
    """Return values allowed via ``enum`` or ``oneOf``/``anyOf`` ``const``, or None."""
    enum = field_schema.get("enum")
    if isinstance(enum, list):
        return enum
    for key in ("oneOf", "anyOf"):
        entries = field_schema.get(key)
        if isinstance(entries, list):
            consts = [e["const"] for e in entries if isinstance(e, dict) and "const" in e]
            if consts:
                return consts
    return None


def _check_required_fields(content: dict, schema: dict) -> None:
    """Raise if an object schema's required fields are missing from content.

    Args:
        content: Object content returned by the client.
        schema: JSON Schema dict with optional ``required`` list.

    Raises:
        MCPError: -32602 naming the first missing required field.
    """
    required = schema.get("required", [])
    if not isinstance(required, list):
        return
    for field_name in required:
        if field_name not in content:
            raise MCPError(
                code=INVALID_PARAMS,
                message=f"Elicitation content missing required field: {field_name}",
            )


def _is_number(value: object) -> bool:
    """Return True for a finite int or float that is not a bool."""
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value))


def _is_integer(value: object) -> bool:
    """Return True for an int that is not a bool, or a finite float with an integral value."""
    if isinstance(value, bool):
        return False
    return isinstance(value, int) or (isinstance(value, float) and math.isfinite(value) and value.is_integer())


# Elicitation value types: the predicate and the article-qualified name.
_ELICITATION_TYPES: dict[str, tuple[Callable[[object], bool], str]] = {
    "array": (lambda v: isinstance(v, list), "an array"),
    "string": (lambda v: isinstance(v, str), "a string"),
    "number": (_is_number, "a number"),
    "integer": (_is_integer, "an integer"),
    "boolean": (lambda v: isinstance(v, bool), "a boolean"),
}

_EMAIL_PATTERN: Final = re.compile(
    r"[a-zA-Z0-9.!#$%&'*+/=?^_`{|}~-]+@"
    r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
    r"(?:\.[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)*"
)
_URI_SCHEME_PATTERN: Final = re.compile(r"[A-Za-z][A-Za-z0-9+.\-]*:")
_DATE_PATTERN: Final = re.compile(r"(\d{4})-(\d{2})-(\d{2})", re.ASCII)
_DATE_TIME_PATTERN: Final = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})[Tt](\d{2}):(\d{2}):(\d{2})(?:\.\d+)?(?:[Zz]|[+-](\d{2}):(\d{2}))", re.ASCII
)


def _is_email(value: str) -> bool:
    """Return True if ``value`` matches the WHATWG HTML valid e-mail address grammar."""
    return _EMAIL_PATTERN.fullmatch(value) is not None


def _is_uri(value: str) -> bool:
    """Return True if ``value`` starts with an RFC 3986 scheme, has no whitespace or control characters, and parses."""
    if _URI_SCHEME_PATTERN.match(value) is None or any(ord(c) <= 0x20 or ord(c) == 0x7F for c in value):
        return False
    try:
        urlsplit(value)
    except ValueError:
        return False
    return True


def _is_calendar_date(year: str, month: str, day: str) -> bool:
    """Return True if the ASCII digit strings name a real calendar date."""
    y, m, d = int(year), int(month), int(day)
    if not 1 <= m <= 12:
        return False
    # Year 0000 is valid RFC 3339 but below datetime.MINYEAR; it is a leap year like 2000.
    return 1 <= d <= calendar.monthrange(y or 2000, m)[1]


def _is_date(value: str) -> bool:
    """Return True if ``value`` is an RFC 3339 full-date naming a real calendar date."""
    match = _DATE_PATTERN.fullmatch(value)
    return match is not None and _is_calendar_date(*match.groups())


def _is_date_time(value: str) -> bool:
    """Return True if ``value`` is an RFC 3339 date-time with a required offset; leap seconds are rejected."""
    match = _DATE_TIME_PATTERN.fullmatch(value)
    if match is None:
        return False
    year, month, day, hour, minute, second, off_hour, off_minute = match.groups()
    limits = [(hour, 23), (minute, 59), (second, 59), (off_hour or "0", 23), (off_minute or "0", 59)]
    return _is_calendar_date(year, month, day) and all(int(text) <= limit for text, limit in limits)


_ELICITATION_FORMATS: dict[str, Callable[[str], bool]] = {
    "email": _is_email,
    "uri": _is_uri,
    "date": _is_date,
    "date-time": _is_date_time,
}


def _field_error(field_name: str, problem: str) -> MCPError:
    """Build the -32602 error for a content field; it never includes the client value."""
    return MCPError(code=INVALID_PARAMS, message=f"Elicitation content field {field_name!r} {problem}")


def _limit(prop: dict, keyword: str) -> float | None:
    """Return a schema limit keyword's value, or None when it is absent or not a JSON number."""
    limit = prop.get(keyword)
    return None if isinstance(limit, bool) or not isinstance(limit, int | float) else limit


def _ecma_dollar_anchors(pattern: str) -> str:
    """Rewrite each unescaped ``$`` outside a character class to the end-of-string anchor.

    ECMA-262 ``$`` matches only at the end of the input, while Python's also matches before a
    trailing newline.
    """
    out: list[str] = []
    in_class = False
    class_start = False  # just after "[" or "[^", where Python reads "]" as a literal
    chars = iter(pattern)
    for char in chars:
        if char == "\\":
            out.append(char)
            out.append(next(chars, ""))
            class_start = False
            continue
        if in_class:
            if char == "^" and class_start and out[-1] == "[":
                out.append(char)
                continue
            in_class = char != "]" or class_start
            class_start = False
        elif char == "[":
            in_class = class_start = True
        elif char == "$":
            out.append("\\Z")
            continue
        out.append(char)
    return "".join(out)


def _check_pattern(field_name: str, value: str, pattern: object) -> None:
    """Raise if ``value`` has no match for the regular expression ``pattern``.

    The pattern runs as an ASCII-mode Python regex whose ``$`` matches only at the very end, which
    approximates the ECMA-262 dialect of JSON Schema. Syntax Python lacks, such as Unicode property
    escapes, is an invalid pattern.

    Raises:
        MCPError: -32602 when nothing matches; -32603 when the schema pattern is not a valid regex.
    """
    if not isinstance(pattern, str):
        return
    try:
        matched = re.compile(_ecma_dollar_anchors(pattern), re.ASCII).search(value) is not None
    except re.error as e:
        logger.error("Invalid pattern in elicitation schema for field %.80r: %.80r", field_name, e)
        raise MCPError(code=INTERNAL_ERROR, message="Internal error") from e
    if not matched:
        raise _field_error(field_name, "does not match the required pattern")


def _check_string(field_name: str, value: str, prop: dict) -> None:
    """Raise if a string violates ``minLength``, ``maxLength``, ``pattern``, or a known ``format``."""
    min_length, max_length = _limit(prop, "minLength"), _limit(prop, "maxLength")
    if min_length is not None and len(value) < min_length:
        raise _field_error(field_name, f"is shorter than {min_length} characters")
    if max_length is not None and len(value) > max_length:
        raise _field_error(field_name, f"is longer than {max_length} characters")
    _check_pattern(field_name, value, prop.get("pattern"))
    fmt = prop.get("format")
    check = _ELICITATION_FORMATS.get(fmt) if isinstance(fmt, str) else None
    if check is not None and not check(value):
        raise _field_error(field_name, f"is not a valid {fmt}")


def _check_number(field_name: str, value: float, prop: dict) -> None:
    """Raise if a number is outside the inclusive ``minimum`` and ``maximum``."""
    minimum, maximum = _limit(prop, "minimum"), _limit(prop, "maximum")
    if minimum is not None and value < minimum:
        raise _field_error(field_name, f"is below the minimum of {minimum}")
    if maximum is not None and value > maximum:
        raise _field_error(field_name, f"is above the maximum of {maximum}")


def _check_array(field_name: str, value: list, prop: dict) -> None:
    """Raise if an array breaks ``minItems``, ``maxItems`` or the JSON type of ``items``."""
    min_items, max_items = _limit(prop, "minItems"), _limit(prop, "maxItems")
    if min_items is not None and len(value) < min_items:
        raise _field_error(field_name, f"has fewer than {min_items} items")
    if max_items is not None and len(value) > max_items:
        raise _field_error(field_name, f"has more than {max_items} items")
    items = prop.get("items")
    item_type = items.get("type") if isinstance(items, dict) else None
    typed = _ELICITATION_TYPES.get(item_type) if isinstance(item_type, str) else None
    if typed is not None and not all(typed[0](item) for item in value):
        raise _field_error(field_name, f"has an item that is not {typed[1]}")


def _check_constraints(field_name: str, value: object, prop: dict) -> None:
    """Apply each constraint keyword whose value has the right JSON type."""
    if isinstance(value, str):
        _check_string(field_name, value, prop)
    elif isinstance(value, int | float) and not isinstance(value, bool):
        _check_number(field_name, value, prop)
    elif isinstance(value, list):
        _check_array(field_name, value, prop)


def _property_allowed_values(prop: dict) -> tuple[list | None, bool]:
    """Return the allowed values of a property and whether it is multi-valued.

    Args:
        prop: Property schema.

    Returns:
        Tuple of the allowed values (None when the property declares no ``enum`` or
        ``oneOf``/``anyOf`` ``const``) and whether they constrain the items of an array.
    """
    if prop.get("type") == "array" and isinstance(prop.get("items"), dict):
        return _allowed_values(prop["items"]), True
    return _allowed_values(prop), False


def _check_allowed_values(field_name: str, value: object, prop: dict) -> None:
    """Raise if a value (or any array item) is outside the property's enum/const values."""
    allowed, multi = _property_allowed_values(prop)
    if allowed is None:
        return
    values = value if multi and isinstance(value, list) else [value]
    if any(not _is_allowed_value(v, allowed) for v in values):
        raise _field_error(field_name, "has a value outside the allowed values")


def _check_property(field_name: str, value: object, prop: dict) -> None:
    """Validate one content value against its property schema.

    Raises:
        MCPError: -32602 naming the field when the type, allowed values, or a constraint fails;
            -32603 when the schema holds an invalid ``pattern``.
    """
    prop_type = prop.get("type")
    typed = _ELICITATION_TYPES.get(prop_type) if isinstance(prop_type, str) else None
    if typed is not None and not typed[0](value):
        raise _field_error(field_name, f"must be {typed[1]}")
    _check_allowed_values(field_name, value, prop)
    _check_constraints(field_name, value, prop)


def _validate_object_content(content: object, schema: dict) -> dict:
    """Validate object-typed elicitation content and return it without undeclared keys.

    Args:
        content: The content value returned by the client.
        schema: JSON Schema dict of type ``object``.

    Returns:
        A new dict holding the keys declared in ``properties`` or listed in ``required``, plus
        every other key when ``additionalProperties`` is true or a schema.

    Raises:
        MCPError: -32602 if content is not an object, lacks a required field, or a field fails
            its property schema; -32603 if a property holds an invalid ``pattern``.
    """
    if not isinstance(content, dict):
        raise MCPError(
            code=INVALID_PARAMS,
            message=f"Elicitation content must be an object, got {type(content).__name__}",
        )
    _check_required_fields(content, schema)
    properties = schema.get("properties")
    properties = properties if isinstance(properties, dict) else {}
    for field_name, prop in properties.items():
        if field_name in content and isinstance(prop, dict):
            _check_property(field_name, content[field_name], prop)
    required = schema.get("required")
    additional = schema.get("additionalProperties")
    if additional is True or isinstance(additional, dict):
        return dict(content)
    declared = set(properties) | (set(required) if isinstance(required, list) else set())
    return {key: value for key, value in content.items() if key in declared}


def _validate_elicitation_content(content: object, schema: dict) -> object:
    """Validate elicitation content against the supported JSON Schema checks and normalise it.

    Object schemas check required fields, then each declared property in order: ``type``
    (a bool is never a number or integer, and numbers must be finite), enum/const membership
    (``enum`` or ``oneOf``/``anyOf`` ``const``, keeping bool and number distinct), then
    ``minLength``/``maxLength`` (code points), ``pattern`` (unanchored ASCII-mode search where ``$``
    matches only at the end), ``minimum``/``maximum`` (inclusive), ``minItems``/``maxItems``, the JSON
    type of ``items``, and the ``format`` values ``email``, ``uri``, ``date`` and ``date-time`` (other
    formats are ignored). A keyword applies only when its own value has the right JSON type. Keys the
    schema does not declare in ``properties`` or ``required`` are stripped unless ``additionalProperties``
    is true or a schema; values are never coerced, defaults are not filled, and the caller's dict is not
    mutated. Other schema keywords are not checked.

    Args:
        content: The content value returned by the client.
        schema: JSON Schema dict with optional ``type`` and ``properties``.

    Returns:
        A new dict for object schemas; ``content`` unchanged otherwise.

    Raises:
        MCPError: -32602 if content type, required properties, or a field value do not match;
            -32603 if a schema ``pattern`` is not a valid regular expression.
    """
    schema_type = schema.get("type")
    if schema_type == "object":
        return _validate_object_content(content, schema)
    typed = _ELICITATION_TYPES.get(schema_type) if isinstance(schema_type, str) else None
    if typed is not None and not typed[0](content):
        raise MCPError(
            code=INVALID_PARAMS,
            message=f"Elicitation content must be {typed[1]}, got {type(content).__name__}",
        )
    return content


def _validate_sampling_response(answer: object) -> dict[str, object]:
    """Return a sampling answer unchanged once it is known to be a JSON object."""
    if not isinstance(answer, dict):
        raise MCPError(code=INVALID_PARAMS, message="Sampling response must be an object")
    return answer


def _validate_roots_response(answer: object) -> dict[str, object]:
    """Return a roots answer unchanged once it is known to carry a roots list."""
    if not isinstance(answer, dict) or not isinstance(answer.get("roots"), list):
        raise MCPError(code=INVALID_PARAMS, message="Roots response must be an object with a roots list")
    return answer


def _validate_input(request: Mapping[str, object], answer: object) -> object:
    """Validate and normalise a client answer for an input request.

    Dispatches on the request ``method`` and, for elicitation, on the params ``mode``.

    Args:
        request: Input request object with ``method`` and ``params``.
        answer: The client's answer.

    Returns:
        The validated, normalised answer.

    Raises:
        MCPError: -32602 when the answer is invalid; -32603 when the request itself
            is malformed, has an unknown method, or an unknown elicitation mode.
    """
    method = request.get("method")
    params = request.get("params")
    if method == "sampling/createMessage":
        return _validate_sampling_response(answer)
    if method == "roots/list":
        return _validate_roots_response(answer)
    if method == "elicitation/create" and isinstance(params, dict):
        mode = params.get("mode", "form")
        if mode == "url":
            return _validate_url_elicitation_response(answer)
        requested_schema = params.get("requestedSchema")
        if mode == "form" and isinstance(requested_schema, dict):
            return _validate_elicitation_response(answer, requested_schema)
    logger.error("Cannot validate answer for malformed or unsupported input request: method=%.80r", method)
    raise MCPError(code=INTERNAL_ERROR, message="Internal error")


def _create_task_result(record: TaskRecord) -> dict[str, object]:
    """Build the CreateTaskResult wire object.

    Args:
        record: The new task.

    Returns:
        Result with resultType "task".
    """
    return {
        "resultType": "task",
        "taskId": record.task_id,
        "status": record.status,
        "createdAt": _format_timestamp(record.created_at),
        "lastUpdatedAt": _format_timestamp(record.last_updated_at),
        "ttlMs": _TASK_TTL_MS,
    }


def _task_detail(record: TaskRecord) -> dict[str, object]:
    """Build the tasks/get result wire object.

    Args:
        record: Task to describe.

    Returns:
        Result with resultType "complete" plus the status-specific field.
    """
    detail: dict[str, object] = {
        "resultType": "complete",
        "taskId": record.task_id,
        "status": record.status,
        "createdAt": _format_timestamp(record.created_at),
        "lastUpdatedAt": _format_timestamp(record.last_updated_at),
        "ttlMs": _TASK_TTL_MS,
    }
    if record.status == "input_required":
        detail["inputRequests"] = dict(record.input_requests)
    elif record.status == "completed":
        detail["result"] = record.result
    elif record.status == "failed":
        detail["error"] = record.error
    return detail


_MAX_WRITE_ATTEMPTS = 100


def _resolve(future: asyncio.Future[None]) -> None:
    """Resolve an input wait unless it already finished."""
    if not future.done():
        future.set_result(None)


def _call_on_owner_loop(loop: asyncio.AbstractEventLoop, callback: Callable[[], object]) -> None:
    """Run ``callback`` on the loop that owns the object it touches.

    Runs inline when ``loop`` is the running loop, otherwise schedules it thread-safely.
    A closed owner loop has nothing left to touch, so the call is dropped.
    """
    try:
        running: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
    except RuntimeError:
        running = None
    if loop is running:
        callback()
    elif not loop.is_closed():
        loop.call_soon_threadsafe(callback)


@dataclass
class _Runtime:
    """Process-local handles of one escalated task; every piece of task state lives in the store.

    ``request_revisions`` holds, per pending key, the revision its request write returned;
    a wait is woken only by answers stored at or after that revision.
    ``notified_revision`` is the highest record revision already reported through ``on_change``,
    by a local write or by the watcher.
    """

    runner: asyncio.Task[dict[str, object]]
    expires_at: datetime
    pending: dict[str, asyncio.Future[None]] = field(default_factory=dict)
    request_revisions: dict[str, int] = field(default_factory=dict)
    watcher: asyncio.Task[None] | None = None
    notified_revision: int = 0


class _TaskSupervisor:
    """Applies the tasks/* operations to a ``TaskStore`` and supervises escalated runners.

    Every write is a compare-and-set that re-reads and recomputes on conflict and stops
    once the record is terminal or absent. ``on_change`` fires once per record revision: for each
    successful local write, and from the watcher for a remote cancel or answer.
    """

    def __init__(
        self,
        store: TaskStore,
        *,
        max_tasks_per_caller: int | None,
        shutdown_event: asyncio.Event | None,
        on_change: Callable[[TaskRecord], None],
    ) -> None:
        """Initialize a supervisor over ``store``.

        Args:
            store: Where every task record lives.
            max_tasks_per_caller: Most non-terminal tasks one owner may hold; None is unlimited.
            shutdown_event: When set, running tasks are cancelled. Only ``is_set()`` is called,
                so the event may belong to any event loop.
            on_change: Called synchronously with the stored record after each successful write
                by this supervisor, and for a remote cancel or answer its watcher observes; never
                on create or for a no-op. Each record revision is reported at most once per task,
                so a watcher does not repeat a change a local write already reported. It must
                not raise.
        """
        self._store = store
        self._max_tasks_per_caller = max_tasks_per_caller
        self._shutdown_event = shutdown_event
        self._on_change = on_change
        self._runtimes: dict[str, _Runtime] = {}
        self._create_cleanups: set[asyncio.Task[None]] = set()

    async def start(self, owner: str | None, runner: asyncio.Task[dict[str, object]]) -> TaskRecord:
        """Create a working task for ``owner`` and supervise its runner.

        Args:
            owner: Caller identity the task is bound to.
            runner: The asyncio task running the handler.

        Returns:
            The stored record at revision 0.

        Raises:
            MCPError: -32000 when the owner already holds the maximum number of non-terminal tasks.
            TypeError: If the store's ``create`` returns anything other than None, after the same
                best-effort cancellation; no runtime or watcher is registered.
            Exception: Store ``create`` exceptions propagate unchanged, after a best-effort
                cancellation of the record they may have left behind (not for ``TaskExistsError``,
                which means the id belongs to another record, nor ``TaskLimitError``, which stored nothing).
        """
        now = _utc_now()
        record = TaskRecord(
            task_id=str(uuid.uuid4()),
            owner=owner,
            created_at=now,
            last_updated_at=now,
            expires_at=now + timedelta(milliseconds=_TASK_TTL_MS),
        )
        try:
            created = await self._store.create(record, self._max_tasks_per_caller)
        except TaskExistsError:
            raise
        except TaskLimitError as e:
            raise MCPError(code=SERVER_ERROR, message="Too many active tasks") from e
        except (asyncio.CancelledError, Exception):
            await self._cancel_orphan_shielded(record.task_id)
            raise
        if created is not None:
            await self._cancel_orphan_shielded(record.task_id)
            raise TypeError(
                f"{type(self._store).__name__}.create must return None, got {created!r}; "
                "return None after storing the record and raise TaskLimitError at max_active"
            )
        runtime = _Runtime(runner=runner, expires_at=record.expires_at)
        runtime.watcher = asyncio.ensure_future(self._watch(record.task_id, runtime))
        self._runtimes[record.task_id] = runtime
        runner.add_done_callback(lambda _: self._release(record.task_id))
        return record

    async def _cancel_orphan_shielded(self, task_id: str) -> None:
        """Run ``_cancel_orphan`` so that cancelling the caller does not interrupt it."""
        cleanup = asyncio.ensure_future(self._cancel_orphan(task_id))
        self._create_cleanups.add(cleanup)
        cleanup.add_done_callback(self._create_cleanups.discard)
        await asyncio.shield(cleanup)

    async def _cancel_orphan(self, task_id: str) -> None:
        """Best-effort ``cancelled`` write for a record whose creation was interrupted."""
        try:
            await self.finish(task_id, "cancelled")
        except Exception:
            logger.exception("Failed to cancel a task record left by an interrupted create")

    async def get(self, task_id: str, owner: str | None) -> TaskRecord:
        """Look up a task for its owner.

        Args:
            task_id: Task identifier.
            owner: Caller identity making the request.

        Returns:
            The stored record.

        Raises:
            MCPError: -32602 when the task is unknown, expired, or owned by another caller.
        """
        record = await self._store.get(task_id)
        if record is None or record.owner != owner:
            raise MCPError(code=INVALID_PARAMS, message=_UNKNOWN_TASK_MESSAGE)
        return record

    async def await_input(self, task_id: str, key: str, request: dict[str, object]) -> object:
        """Park the task in input_required until ``answer`` supplies ``key``.

        Args:
            task_id: Task whose handler needs input.
            key: Input request key.
            request: Request object ({method, params}) shown under inputRequests.

        Returns:
            The answer stored under ``key``.

        Raises:
            MCPError: -32602 when ``key`` already has a pending request.
            asyncio.CancelledError: When the task is absent or terminal, or ends while waiting.
        """
        runtime = self._runtimes.get(task_id)
        if runtime is None:
            raise asyncio.CancelledError
        existing = runtime.pending.get(key)
        if existing is not None and not existing.done():
            raise MCPError(code=INVALID_PARAMS, message=f"Input request key {key!r} is already pending")
        runtime.request_revisions.pop(key, None)
        future: asyncio.Future[None] = asyncio.get_running_loop().create_future()
        runtime.pending[key] = future

        def add_request(current: TaskRecord) -> TaskRecord | None:
            if key in current.input_requests:
                raise MCPError(code=INVALID_PARAMS, message=f"Input request key {key!r} is already pending")
            return replace(
                current,
                status="input_required",
                last_updated_at=_utc_now(),
                input_requests={**current.input_requests, key: request},
                input_responses={k: v for k, v in current.input_responses.items() if k != key},
            )

        requested = False
        try:
            written = await self._write(task_id, add_request)
            if written is None:
                raise asyncio.CancelledError
            requested = True
            runtime.request_revisions[key] = written.revision
            await future
            record = await self._store.get(task_id)
            if record is None or key not in record.input_responses:
                raise asyncio.CancelledError
            return record.input_responses[key]
        finally:
            if runtime.pending.get(key) is future:
                del runtime.pending[key]
                runtime.request_revisions.pop(key, None)
            if requested:
                try:
                    await self._drop_request(task_id, key)
                except Exception:
                    logger.exception("Failed to clear an input request for task %s", log_tag(task_id))

    async def answer(self, task_id: str, owner: str | None, input_responses: dict[str, object]) -> None:
        """Deliver answers to pending input requests (tasks/update).

        Terminal tasks, and answers for keys that are no longer pending, are ignored. Every
        answer is validated before anything is written, so one invalid answer rejects the call.
        The task returns to working once no request remains pending. Waits of this process are
        woken right after the write; a wait in another worker is woken by that worker's watcher.

        Args:
            task_id: Task identifier.
            owner: Caller identity making the request.
            input_responses: Answers keyed by input request key.

        Raises:
            MCPError: -32602 when the task is unknown, expired, or foreign, or an answer is invalid.
        """
        record = await self.get(task_id, owner)
        if record.is_terminal:
            return

        def record_answers(current: TaskRecord) -> TaskRecord | None:
            keys = [key for key in input_responses if key in current.input_requests]
            if not keys:
                return None
            validated = {key: _validate_input(current.input_requests[key], input_responses[key]) for key in keys}
            remaining = {k: v for k, v in current.input_requests.items() if k not in validated}
            return replace(
                current,
                status="working" if not remaining and current.status == "input_required" else current.status,
                last_updated_at=_utc_now(),
                input_requests=remaining,
                input_responses={**current.input_responses, **validated},
            )

        stored = await self._write(task_id, record_answers)
        runtime = self._runtimes.get(task_id)
        if stored is None or runtime is None:
            return
        self._wake_answered(runtime, stored)

    async def cancel(self, task_id: str, owner: str | None) -> None:
        """Cancel a task (tasks/cancel); a no-op when it is already terminal.

        Args:
            task_id: Task identifier.
            owner: Caller identity making the request.

        Raises:
            MCPError: -32602 when the task is unknown, expired, or foreign.
        """
        await self.get(task_id, owner)
        try:
            await self.finish(task_id, "cancelled")
        finally:
            # The local runner stops even when the write failed or another worker's terminal write won.
            runtime = self._runtimes.get(task_id)
            if runtime is not None:
                _call_on_owner_loop(runtime.runner.get_loop(), runtime.runner.cancel)

    async def finish(
        self,
        task_id: str,
        status: TaskStatus,
        *,
        result: dict[str, object] | None = None,
        error: dict[str, object] | None = None,
    ) -> bool:
        """Write a terminal status, clear input state, and cancel pending input waits.

        Args:
            task_id: Task to finish.
            status: Terminal status: completed, failed, or cancelled.
            result: The tools/call result for a completed task.
            error: The error object for a failed task.

        Returns:
            True only when this call made the first terminal write.
        """

        def terminal(current: TaskRecord) -> TaskRecord | None:
            return replace(
                current,
                status=status,
                last_updated_at=_utc_now(),
                input_requests={},
                input_responses={},
                result=result,
                error=error,
            )

        stored = await self._write(task_id, terminal)
        runtime = self._runtimes.get(task_id)
        if runtime is not None:
            if stored is None:
                # Another worker already made it terminal; report it before the runner's release
                # stops the watcher, which may not have ticked since.
                try:
                    current = await self._store.get(task_id)
                    if current is not None:
                        self._report_change(task_id, runtime, current)
                except Exception:
                    logger.exception("Failed to report a remote change to task %s", log_tag(task_id))
            self._cancel_pending(runtime)
        return stored is not None

    async def cancel_all(self) -> None:
        """Cancel every supervised task and its runner, for router shutdown. Safe to call repeatedly.

        Runners are cancelled before the ``cancelled`` writes, which then run concurrently.
        """
        entries = list(self._runtimes.items())
        for _, runtime in entries:
            _call_on_owner_loop(runtime.runner.get_loop(), runtime.runner.cancel)
        results = await asyncio.gather(
            *(self.finish(task_id, "cancelled") for task_id, _ in entries), return_exceptions=True
        )
        for result in results:
            if isinstance(result, Exception):
                logger.error("Failed to record task cancellation at shutdown", exc_info=result)

    async def _write(self, task_id: str, compute: Callable[[TaskRecord], TaskRecord | None]) -> TaskRecord | None:
        """Apply ``compute`` to the stored record with compare-and-set, retrying on conflict.

        Returns:
            The stored record after a successful write, or None when the record is absent,
            terminal, or ``compute`` returned None.
        """
        # Captured before any await: the runner may finish, and release its runtime, mid-write.
        runtime = self._runtimes.get(task_id)
        for _ in range(_MAX_WRITE_ATTEMPTS):
            current = await self._store.get(task_id)
            if current is None or current.is_terminal:
                return None
            desired = compute(current)
            if desired is None:
                return None
            stored = await self._store.update(desired)
            if stored is not None:
                self._report_change(task_id, runtime, stored)
                return stored
            await asyncio.sleep(0)
        raise RuntimeError(f"Task write lost the compare-and-set {_MAX_WRITE_ATTEMPTS} times in a row")

    async def _drop_request(self, task_id: str, key: str) -> None:
        """Remove ``key`` from the stored requests if it is still there, returning to working when none remain."""

        def remove(current: TaskRecord) -> TaskRecord | None:
            if key not in current.input_requests:
                return None
            remaining = {k: v for k, v in current.input_requests.items() if k != key}
            return replace(
                current,
                status="working" if not remaining and current.status == "input_required" else current.status,
                last_updated_at=_utc_now(),
                input_requests=remaining,
            )

        await self._write(task_id, remove)

    async def _watch(self, task_id: str, runtime: _Runtime) -> None:
        """Supervise one running task, ticking every ``_TASK_WATCH_POLL_SECONDS``.

        The first tick comes one interval after the start. Each tick cancels the task on shutdown
        or expiry. Otherwise it reads the stored record, giving up on a read slower than
        ``_TASK_WATCH_READ_TIMEOUT_POLLS`` intervals as a failed tick: a record missing on
        ``_TASK_WATCH_MISSING_READS`` consecutive reads or a cancelled one stops the local runner
        without any write, a completed or failed one is left to the runner, and answers stored by
        another worker wake local waits. A revision this worker did not write, such as a remote
        cancel or answer, is reported through ``on_change`` once; a revision already reported by
        a local write or an earlier tick is not reported again. Polls instead of awaiting the
        event, so the event may belong to any event loop. The watcher never writes outside the
        shutdown and expiry branch. An unexpected error in a tick is logged and the next tick
        retries; only the first of consecutive failures is logged at error level.
        """
        failing = False
        missing = 0
        while not runtime.runner.done():
            await asyncio.sleep(_TASK_WATCH_POLL_SECONDS)
            try:
                shutting_down = self._shutdown_event is not None and self._shutdown_event.is_set()
                if shutting_down or _utc_now() >= runtime.expires_at:
                    try:
                        await self.finish(task_id, "cancelled")
                    except Exception:
                        logger.exception("Failed to record task cancellation for task %s", log_tag(task_id))
                    finally:
                        _call_on_owner_loop(runtime.runner.get_loop(), runtime.runner.cancel)
                    return
                record = await asyncio.wait_for(
                    self._store.get(task_id), timeout=_TASK_WATCH_READ_TIMEOUT_POLLS * _TASK_WATCH_POLL_SECONDS
                )
                if record is None:
                    missing += 1
                    if missing >= _TASK_WATCH_MISSING_READS:
                        _call_on_owner_loop(runtime.runner.get_loop(), runtime.runner.cancel)
                        return
                    continue
                missing = 0
                if record.status == "cancelled":
                    self._report_change(task_id, runtime, record)
                    _call_on_owner_loop(runtime.runner.get_loop(), runtime.runner.cancel)
                    return
                if not record.is_terminal:
                    self._wake_answered(runtime, record)
                    self._report_change(task_id, runtime, record)
                failing = False
            except Exception:
                missing = 0
                if failing:
                    logger.debug("Task watcher tick failed again for task %s", log_tag(task_id), exc_info=True)
                else:
                    failing = True
                    logger.exception("Task watcher tick failed for task %s", log_tag(task_id))

    def _report_change(self, task_id: str, runtime: _Runtime | None, record: TaskRecord) -> None:
        """Report ``record`` through ``on_change`` once per revision.

        With a runtime, a revision at or below ``notified_revision`` is skipped and a reported one
        is marked before the call, so a failing ``on_change`` is logged, never raised, and not
        retried on every tick. Without a runtime there is no watcher to dedupe against, so it
        always reports.
        """
        if runtime is not None:
            if record.revision <= runtime.notified_revision:
                return
            runtime.notified_revision = record.revision
        try:
            self._on_change(record)
        except Exception:
            logger.exception("Failed to report a change to task %s", log_tag(task_id))

    @staticmethod
    def _wake_answered(runtime: _Runtime, record: TaskRecord) -> bool:
        """Wake each input wait whose answer is stored, on the loop that owns the wait.

        A wait is woken only once its request write has landed, its key has a stored answer
        and no open request, and the request was written at or before ``record.revision``.
        A wait that is already resolved is skipped.

        Returns:
            True when at least one wait was woken by this call.
        """
        woke = False
        for key, future in list(runtime.pending.items()):
            request_revision = runtime.request_revisions.get(key)
            if future.done() or request_revision is None or request_revision > record.revision:
                continue
            if key in record.input_responses and key not in record.input_requests:
                _call_on_owner_loop(future.get_loop(), partial(_resolve, future))
                woke = True
        return woke

    def _release(self, task_id: str) -> None:
        """Drop the local handles of a finished runner; never touches the store."""
        runtime = self._runtimes.pop(task_id, None)
        if runtime is None:
            return
        if runtime.watcher is not None:
            runtime.watcher.cancel()
        self._cancel_pending(runtime)

    @staticmethod
    def _cancel_pending(runtime: _Runtime) -> None:
        """Cancel every input wait of a task that can no longer receive answers."""
        for future in runtime.pending.values():
            _call_on_owner_loop(future.get_loop(), future.cancel)
        runtime.pending.clear()


def _task_support_extension_problem(tool_name: str, task_support: str, tasks_enabled: bool) -> str | None:
    """Describe a tool whose task_support needs the tasks extension that is not enabled.

    Args:
        tool_name: Registered tool name.
        task_support: The tool's task_support value.
        tasks_enabled: Whether ``tasks=`` was given.

    Returns:
        An error message when task_support is "optional" or "required" and the
        tasks extension is not enabled, else None.
    """
    if tasks_enabled or task_support not in ("optional", "required"):
        return None
    return (
        f"Tool {tool_name}: task_support={task_support!r} requires the {TASKS_EXTENSION} extension; "
        "pass tasks=TaskConfig(), or use task_support='forbidden'"
    )
