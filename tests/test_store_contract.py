"""Runs the store contract suites over the bundled stores and over deliberately broken stores."""

import asyncio
import copy
import re
import unittest
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest

from fastapi_mcp_router import (
    SESSION_STORE_CHECKS,
    TASK_STORE_CHECKS,
    InMemorySessionStore,
    InMemoryTaskStore,
    RedisSessionStore,
    RedisTaskStore,
    Session,
    SessionStore,
    SessionStoreHarness,
    SubscriptionResult,
    TaskRecord,
    TaskStore,
    TaskStoreHarness,
)
from fastapi_mcp_router import tasks as tasks_module
from fastapi_mcp_router.exceptions import TaskExistsError, TaskLimitError
from fastapi_mcp_router.testing import (
    check_cap_counts_only_non_terminal_per_owner,
    check_create_round_trips_every_field,
    check_declared_limits_are_none_or_positive,
    check_get_extends_lifetime,
    check_peek_does_not_extend_lifetime,
)
from tests.store_doubles import (
    EarlyWaitSessionStore,
    JsonRoundTripTaskStore,
    YieldingRedis,
    elapse_redis_session,
    expire_redis_session,
)


def _redis_store() -> TaskStore:
    return RedisTaskStore(redis_client=YieldingRedis(), key_prefix=f"contract-{uuid.uuid4().hex}:")


class _NoRetentionTaskStore(JsonRoundTripTaskStore):
    def _evict(self, owner: str | None, max_active: int | None) -> None:
        return None


class _LossyCreateTaskStore(InMemoryTaskStore):
    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        await super().create(replace(record, result=None), max_active)


class _SubsecondDroppingTaskStore(InMemoryTaskStore):
    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        await super().create(
            replace(
                record,
                created_at=record.created_at.replace(microsecond=0),
                last_updated_at=record.last_updated_at.replace(microsecond=0),
            ),
            max_active,
        )


class _MillisecondTruncatingTaskStore(InMemoryTaskStore):
    @staticmethod
    def _truncate(value: datetime) -> datetime:
        return value.replace(microsecond=value.microsecond // 1000 * 1000)

    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        await super().create(
            replace(
                record,
                created_at=self._truncate(record.created_at),
                last_updated_at=self._truncate(record.last_updated_at),
                expires_at=self._truncate(record.expires_at),
            ),
            max_active,
        )

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        return await super().update(replace(record, last_updated_at=self._truncate(record.last_updated_at)))


class _DuplicateAcceptingTaskStore(InMemoryTaskStore):
    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        try:
            await super().create(record, max_active)
        except TaskExistsError:
            return


class _TerminalCountsTowardCapTaskStore(InMemoryTaskStore):
    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        held = len(self._by_owner.get(record.owner, ()))
        if max_active is not None and held >= max_active:
            raise TaskLimitError("cap")
        await super().create(record, max_active)


class _RacyCapTaskStore(InMemoryTaskStore):
    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        self._purge_expired(tasks_module._utc_now())
        owned = [self._records[t] for t in self._by_owner.get(record.owner, ())]
        active = sum(1 for r in owned if not r.is_terminal)
        await asyncio.sleep(0)
        if max_active is None:
            await super().create(record, None)
            return
        # The cap is decided on the count read before the suspension; growth during it is allowed for.
        grown = sum(1 for r in self._records.values() if r.owner == record.owner and not r.is_terminal) - active
        if active >= max_active:
            raise TaskLimitError("cap")
        await super().create(record, max_active + grown)


class _AliasingTaskStore(InMemoryTaskStore):
    async def get(self, task_id: str) -> TaskRecord | None:
        if await super().get(task_id) is None:
            return None
        return self._records[task_id]


class _ImmortalTaskStore(InMemoryTaskStore):
    async def get(self, task_id: str) -> TaskRecord | None:
        return copy.deepcopy(self._records.get(task_id))


class _NoRevisionCheckTaskStore(InMemoryTaskStore):
    async def update(self, record: TaskRecord) -> TaskRecord | None:
        stored = self._records.get(record.task_id)
        if stored is None:
            return None
        return await super().update(replace(record, revision=stored.revision))


class _MutableTerminalTaskStore(InMemoryTaskStore):
    async def update(self, record: TaskRecord) -> TaskRecord | None:
        stored = self._records.get(record.task_id)
        if stored is not None and stored.is_terminal:
            self._records[stored.task_id] = replace(stored, status=record.status, revision=stored.revision + 1)
            return self._records[stored.task_id]
        return await super().update(record)


class _RacyUpdateTaskStore(InMemoryTaskStore):
    async def update(self, record: TaskRecord) -> TaskRecord | None:
        stored = self._records.get(record.task_id)
        if stored is None or stored.is_terminal or stored.revision != record.revision:
            return None
        await asyncio.sleep(0)
        return await super().update(replace(record, revision=self._records[record.task_id].revision))


class _LeakyReservationTaskStore(InMemoryTaskStore):
    def __init__(self) -> None:
        super().__init__()
        self._pending: list[str | None] = []

    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        held = self._pending.count(record.owner)
        self._pending.append(record.owner)
        await asyncio.sleep(0)  # a cancel here never releases the reservation
        await super().create(record, None if max_active is None else max_active - held)
        self._pending.remove(record.owner)


# Each mutant fails the check it is keyed by; some also break other guarantees. Nothing asserts that a
# mutant fails only its own check, so the failure test accepts any assertion message.
_MUTANTS: dict[str, Callable[[], TaskStore]] = {
    "check_create_round_trips_every_field": _LossyCreateTaskStore,
    "check_live_duplicate_id_raises": _DuplicateAcceptingTaskStore,
    "check_cap_counts_only_non_terminal_per_owner": _TerminalCountsTowardCapTaskStore,
    "check_concurrent_creates_stop_at_cap": _RacyCapTaskStore,
    "check_retention_evicts_terminal_in_finish_order": _NoRetentionTaskStore,
    "check_expired_record_is_absent": _ImmortalTaskStore,
    "check_update_is_compare_and_set": _NoRevisionCheckTaskStore,
    "check_terminal_record_never_changes": _MutableTerminalTaskStore,
    "check_concurrent_updates_one_wins": _RacyUpdateTaskStore,
    "check_records_never_alias_stored_state": _AliasingTaskStore,
    "check_cancelled_create_is_all_or_nothing": _LeakyReservationTaskStore,
}


@pytest.fixture(
    name="harness",
    params=[InMemoryTaskStore, JsonRoundTripTaskStore, _redis_store],
    ids=["memory", "json", "redis"],
)
def harness_fixture(request: pytest.FixtureRequest) -> TaskStoreHarness:
    factory: Callable[[], TaskStore] = request.param

    async def make_store() -> TaskStore:
        return factory()

    return TaskStoreHarness(make_store=make_store)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("check", TASK_STORE_CHECKS, ids=lambda c: c.__name__)
async def test_run_task_store_check_passes_on_conforming_store(
    check: Callable[[TaskStoreHarness], Awaitable[None]], harness: TaskStoreHarness
) -> None:
    await check(harness)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("check", TASK_STORE_CHECKS, ids=lambda c: c.__name__)
async def test_run_task_store_check_fails_on_store_breaking_its_guarantee(
    check: Callable[[TaskStoreHarness], Awaitable[None]],
) -> None:
    mutant = _MUTANTS[check.__name__]  # ty: ignore[missing-attribute]

    async def make_store() -> TaskStore:
        return mutant()

    with pytest.raises(AssertionError, match=r"\w"):
        await check(TaskStoreHarness(make_store=make_store))


class _SilentRefusalTaskStore(InMemoryTaskStore):
    """Refuses at the cap by storing nothing and raising nothing."""

    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        try:
            await super().create(record, max_active)
        except TaskLimitError:
            return


@pytest.mark.unit
@pytest.mark.asyncio
async def test_run_cap_check_fails_on_store_refusing_silently() -> None:
    async def make_store() -> TaskStore:
        return _SilentRefusalTaskStore()

    with pytest.raises(AssertionError, match="TaskLimitError"):
        await check_cap_counts_only_non_terminal_per_owner(TaskStoreHarness(make_store=make_store))


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mutated",
    [
        "check_expired_record_is_absent",
        "check_records_never_alias_stored_state",
        "check_concurrent_creates_stop_at_cap",
    ],
)
async def test_run_task_store_checks_pass_on_mutant_except_its_own(mutated: str) -> None:
    mutant = _MUTANTS[mutated]

    async def make_store() -> TaskStore:
        return mutant()

    harness = TaskStoreHarness(make_store=make_store)
    for check in TASK_STORE_CHECKS:
        if check.__name__ != mutated:  # ty: ignore[missing-attribute]
            await check(harness)


class _AnonymousCapIgnoredTaskStore(InMemoryTaskStore):
    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        await super().create(record, None if record.owner is None else max_active)


class _AnonymousCreateCancelledTaskStore(_AnonymousCapIgnoredTaskStore):
    def __init__(self) -> None:
        super().__init__()
        self._anonymous_creates = 0

    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        if record.owner is None:
            self._anonymous_creates += 1
            if self._anonymous_creates == 3:
                raise asyncio.CancelledError
        await super().create(record, max_active)


class _AnonymousGetFailsTaskStore(_AnonymousCapIgnoredTaskStore):
    async def get(self, task_id: str) -> TaskRecord | None:
        if task_id.startswith("anon-"):
            raise RuntimeError("backend unavailable")
        return await super().get(task_id)


def _anonymous_record() -> TaskRecord:
    now = datetime.now(UTC)
    stamp = now
    return TaskRecord(
        task_id=f"anon-{uuid.uuid4().hex}",
        owner=None,
        created_at=stamp,
        last_updated_at=stamp,
        expires_at=now + timedelta(hours=1),
        status="working",
    )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cap_check_leaves_no_live_anonymous_task() -> None:
    shared = InMemoryTaskStore()

    async def make_store() -> TaskStore:
        return shared

    await check_cap_counts_only_non_terminal_per_owner(TaskStoreHarness(make_store=make_store))

    await shared.create(_anonymous_record(), 1)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cap_check_leaves_no_live_anonymous_task_when_it_fails() -> None:
    shared = _AnonymousCapIgnoredTaskStore()

    async def make_store() -> TaskStore:
        return shared

    with pytest.raises(AssertionError, match="anonymous callers share one count"):
        await check_cap_counts_only_non_terminal_per_owner(TaskStoreHarness(make_store=make_store))

    await InMemoryTaskStore.create(shared, _anonymous_record(), 1)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cap_check_finishes_anonymous_tasks_when_cancelled() -> None:
    shared = _AnonymousCreateCancelledTaskStore()

    async def make_store() -> TaskStore:
        return shared

    with pytest.raises(asyncio.CancelledError):
        await check_cap_counts_only_non_terminal_per_owner(TaskStoreHarness(make_store=make_store))

    await InMemoryTaskStore.create(shared, _anonymous_record(), 1)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cap_check_keeps_its_assertion_when_cleanup_get_raises() -> None:
    shared = _AnonymousGetFailsTaskStore()

    async def make_store() -> TaskStore:
        return shared

    with pytest.raises(AssertionError, match="anonymous callers share one count"):
        await check_cap_counts_only_non_terminal_per_owner(TaskStoreHarness(make_store=make_store))


@pytest.mark.unit
@pytest.mark.asyncio
async def test_run_task_store_round_trip_check_fails_on_store_dropping_subsecond_precision() -> None:
    async def make_store() -> TaskStore:
        return _SubsecondDroppingTaskStore()

    with pytest.raises(AssertionError, match=r"every field equal to"):
        await check_create_round_trips_every_field(TaskStoreHarness(make_store=make_store))


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("check", TASK_STORE_CHECKS, ids=lambda check: check.__name__)
async def test_task_store_check_passes_on_a_millisecond_truncating_store(
    check: Callable[[TaskStoreHarness], Awaitable[None]],
) -> None:
    async def make_store() -> TaskStore:
        return _MillisecondTruncatingTaskStore()

    await check(TaskStoreHarness(make_store=make_store))


@pytest.mark.unit
def test_task_store_guarantees_list_matches_contract_checks() -> None:
    section = (TaskStore.__doc__ or "").split("Guarantees:", 1)[1]
    listed = re.findall(r"^\s*- ``(\w+)``", section, re.MULTILINE)
    assert len(listed) == len(set(listed))
    assert set(listed) == {check.__name__ for check in TASK_STORE_CHECKS}  # ty: ignore[missing-attribute]
    assert set(_MUTANTS) == set(listed)


@pytest.mark.unit
def test_task_store_harness_is_frozen_and_keyword_only() -> None:
    async def make_store() -> TaskStore:
        return InMemoryTaskStore()

    harness = TaskStoreHarness(make_store=make_store)
    with pytest.raises(AttributeError):
        harness.make_store = make_store  # ty: ignore[invalid-assignment]
    with pytest.raises(TypeError):
        TaskStoreHarness(make_store)  # ty: ignore[missing-argument, too-many-positional-arguments]


async def _expire_in_memory(store: SessionStore, session_id: str) -> None:
    assert isinstance(store, InMemorySessionStore)
    store._sessions[session_id].last_activity = datetime.now(UTC) - timedelta(seconds=store._ttl() + 1)


async def _elapse_in_memory(store: SessionStore, session_id: str, seconds: float) -> None:
    assert isinstance(store, InMemorySessionStore)
    store._sessions[session_id].last_activity -= timedelta(seconds=seconds)


def _redis_session_store() -> SessionStore:
    return RedisSessionStore(redis_client=YieldingRedis(), key_prefix=f"contract-{uuid.uuid4().hex}:")


class _LossyCreateSessionStore(InMemorySessionStore):
    async def create(self, protocol_version: str, client_info: dict, capabilities: dict) -> Session:
        return await super().create(protocol_version, client_info, {})


class _OwnerDroppingSessionStore(InMemorySessionStore):
    async def update(self, session: Session) -> None:
        await super().update(replace(session, owner=None))


class _AbsentRemoveSucceedsSessionStore(InMemorySessionStore):
    async def remove_subscription(self, session_id: str, uri: str) -> bool:
        await super().remove_subscription(session_id, uri)
        return True


class _KeepsDeletedSessionStore(InMemorySessionStore):
    async def delete(self, session_id: str) -> None:
        return None


class _ImmortalQueueSessionStore(InMemorySessionStore):
    async def dequeue_messages(self, session_id: str) -> list[dict]:
        session = self._sessions.get(session_id)
        if session is None:
            return []
        messages, session.message_queue = list(session.message_queue), []
        return messages


class _RacyDequeueSessionStore(InMemorySessionStore):
    async def dequeue_messages(self, session_id: str) -> list[dict]:
        session = self._sessions.get(session_id)
        if session is None:
            return []
        messages = list(session.message_queue)
        await asyncio.sleep(0)
        session.message_queue = []
        return messages


class _UncappedQueueSessionStore(InMemorySessionStore):
    async def enqueue_message(self, session_id: str, message: dict) -> None:
        session = self._sessions.get(session_id)
        if session is not None:
            session.message_queue.append(message)


class _ShortListSessionStore(InMemorySessionStore):
    async def list_sessions(self) -> list[str]:
        return (await super().list_sessions())[:-1]


class _PrefixSubscribersSessionStore(InMemorySessionStore):
    async def find_subscribers(self, uri: str) -> list[str]:
        return [
            session_id
            for session_id, session in self._sessions.items()
            if any(subscribed.startswith(uri) for subscribed in session.subscriptions)
        ]


class _ZeroTtlSessionStore(InMemorySessionStore):
    def __init__(self) -> None:
        super().__init__()
        self.ttl_seconds = 0


class _BoolCapSessionStore(InMemorySessionStore):
    def __init__(self) -> None:
        super().__init__()
        self.max_sessions = True


class _CopyingSessionStore(InMemorySessionStore):
    """Whole-record replacement: get returns a copy and update suspends before replacing the record."""

    async def get(self, session_id: str) -> Session | None:
        return copy.deepcopy(await super().get(session_id))

    async def update(self, session: Session) -> None:
        await asyncio.sleep(0)
        await super().update(copy.deepcopy(session))


class _LostAddSessionStore(_CopyingSessionStore):
    """Adds a subscription with a non-atomic get-then-update."""

    async def add_subscription(self, session_id: str, uri: str, max_subscriptions: int = 100) -> SubscriptionResult:
        session = await self.get(session_id)
        if session is None:
            return SubscriptionResult.SESSION_NOT_FOUND
        if uri in session.subscriptions:
            return SubscriptionResult.ALREADY_SUBSCRIBED
        if len(session.subscriptions) >= max_subscriptions:
            return SubscriptionResult.LIMIT_REACHED
        session.subscriptions.add(uri)
        await self.update(session)
        return SubscriptionResult.ADDED


class _LostRemoveSessionStore(_CopyingSessionStore):
    """Removes a subscription with a non-atomic get-then-update."""

    async def remove_subscription(self, session_id: str, uri: str) -> bool:
        session = await self.get(session_id)
        if session is None:
            return False
        session.subscriptions.discard(uri)
        await self.update(session)
        return True


class _PeekRefreshesSessionStore(InMemorySessionStore):
    async def peek(self, session_id: str) -> Session | None:
        return await self.get(session_id)


class _GetKeepsLifetimeSessionStore(InMemorySessionStore):
    async def get(self, session_id: str) -> Session | None:
        return await self.peek(session_id)


# Each mutant fails the check it is keyed by; some also break other guarantees. Nothing asserts that a
# mutant fails only its own check, so the failure test accepts any assertion message.
_SESSION_MUTANTS: dict[str, Callable[[], SessionStore]] = {
    "check_create_returns_fresh_readable_session": _LossyCreateSessionStore,
    "check_update_persists_every_field": _OwnerDroppingSessionStore,
    "check_absent_session_reads_and_writes": _AbsentRemoveSucceedsSessionStore,
    "check_delete_removes_session_everywhere": _KeepsDeletedSessionStore,
    "check_expired_session_is_absent": _ImmortalQueueSessionStore,
    "check_queue_is_fifo_and_drained_once": _RacyDequeueSessionStore,
    "check_queue_drops_past_cap": _UncappedQueueSessionStore,
    "check_list_sessions_has_live_sessions": _ShortListSessionStore,
    "check_find_subscribers_matches_exact_uri": _PrefixSubscribersSessionStore,
    "check_add_subscription_outcomes_and_concurrency": _LostAddSessionStore,
    "check_concurrent_subscription_changes_are_kept": _LostRemoveSessionStore,
    "check_wait_for_messages_returns_queued_and_times_out": EarlyWaitSessionStore,
    "check_declared_limits_are_none_or_positive": _ZeroTtlSessionStore,
    "check_peek_does_not_extend_lifetime": _PeekRefreshesSessionStore,
    "check_get_extends_lifetime": _GetKeepsLifetimeSessionStore,
}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_declared_limits_check_fails_on_bool_max_sessions() -> None:
    async def make_store() -> SessionStore:
        return _BoolCapSessionStore()

    with pytest.raises(AssertionError, match="max_sessions"):
        await check_declared_limits_are_none_or_positive(
            SessionStoreHarness(make_store=make_store, expire=_expire_in_memory)
        )


@pytest.fixture(name="session_harness", params=["memory", "redis"])
def session_harness_fixture(request: pytest.FixtureRequest) -> SessionStoreHarness:
    factory: Callable[[], SessionStore] = InMemorySessionStore if request.param == "memory" else _redis_session_store

    async def make_store() -> SessionStore:
        return factory()

    memory = request.param == "memory"
    return SessionStoreHarness(
        make_store=make_store,
        expire=_expire_in_memory if memory else expire_redis_session,
        elapse=_elapse_in_memory if memory else elapse_redis_session,
    )


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("check", SESSION_STORE_CHECKS, ids=lambda c: c.__name__)
async def test_run_session_store_check_passes_on_conforming_store(
    check: Callable[[SessionStoreHarness], Awaitable[None]], session_harness: SessionStoreHarness
) -> None:
    await check(session_harness)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("check", SESSION_STORE_CHECKS, ids=lambda c: c.__name__)
async def test_run_session_store_check_fails_on_store_breaking_its_guarantee(
    check: Callable[[SessionStoreHarness], Awaitable[None]],
) -> None:
    mutant = _SESSION_MUTANTS[check.__name__]  # ty: ignore[missing-attribute]

    async def make_store() -> SessionStore:
        return mutant()

    with pytest.raises(AssertionError, match=r"\w"):
        await check(SessionStoreHarness(make_store=make_store, expire=_expire_in_memory, elapse=_elapse_in_memory))


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("check", [check_peek_does_not_extend_lifetime, check_get_extends_lifetime])
async def test_lifetime_checks_skip_without_elapse(
    check: Callable[[SessionStoreHarness], Awaitable[None]],
) -> None:
    async def make_store() -> SessionStore:
        return InMemorySessionStore()

    with pytest.raises(unittest.SkipTest, match="elapse"):
        await check(SessionStoreHarness(make_store=make_store, expire=_expire_in_memory))


@pytest.mark.unit
def test_session_store_guarantees_list_matches_contract_checks() -> None:
    section = (SessionStore.__doc__ or "").split("Guarantees:", 1)[1]
    listed = re.findall(r"^\s*- ``(\w+)``", section, re.MULTILINE)
    assert len(listed) == len(set(listed))
    assert set(listed) == {check.__name__ for check in SESSION_STORE_CHECKS}  # ty: ignore[missing-attribute]
    assert set(_SESSION_MUTANTS) == set(listed)


@pytest.mark.unit
def test_session_store_docstrings_state_no_mechanism() -> None:
    texts = [SessionStore.__doc__ or ""] + [m.__doc__ or "" for _, m in vars(SessionStore).items() if callable(m)]
    for text in texts:
        assert not re.search(r"\bTTL\b|\bLua\b|\bEVAL\b|\bGET \+|\bkey\b", text), text


@pytest.mark.unit
def test_session_store_harness_is_frozen_and_keyword_only() -> None:
    async def make_store() -> SessionStore:
        return InMemorySessionStore()

    harness = SessionStoreHarness(make_store=make_store, expire=_expire_in_memory)
    with pytest.raises(AttributeError):
        harness.make_store = make_store  # ty: ignore[invalid-assignment]
    with pytest.raises(TypeError):
        SessionStoreHarness(make_store, _expire_in_memory)  # ty: ignore[missing-argument, too-many-positional-arguments]
