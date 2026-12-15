"""Test utilities: the ``tool_call_request`` builder and executable store contracts.

Executable contracts for ``TaskStore`` and ``SessionStore`` implementations.

Provisional: ``TaskStoreHarness``, ``TASK_STORE_CHECKS``, ``SessionStoreHarness`` and
``SESSION_STORE_CHECKS`` may change in a minor release.

The module imports no test framework and no backend, so any runner can drive it. Run every
check against a store; with pytest::

    @pytest.mark.asyncio
    @pytest.mark.parametrize("check", TASK_STORE_CHECKS, ids=lambda c: c.__name__)
    async def test_store_meets_contract(check):
        await check(TaskStoreHarness(make_store=make_my_store))

The session checks work the same way with ``SessionStoreHarness`` and ``SESSION_STORE_CHECKS``;
the harness also supplies ``expire``, which ends one session's lifetime as the backend's expiry would,
and optionally ``elapse``, which lets part of a session's lifetime pass; without ``elapse`` the two
lifetime checks raise ``unittest.SkipTest`` (pytest reports it as a skip).

Each check builds a store through the harness, creates only records of its own (fresh ids and
owners), so it needs no empty database, and raises ``AssertionError`` naming the guarantee and the
observed value. Task checks finish their anonymous records; other records, anonymously bound
sessions included, stay until they expire and count toward a shared backend's limits until then.
Run the suite under its own namespace (for the Redis stores, a dedicated ``key_prefix``). Expiry
checks use real time with generous slack; no check asserts that a short-lived record is still live.
The session lifetime checks never wait: they age a session through the harness's ``elapse``.
"""

import asyncio
import base64
import copy
import logging
import time
import unittest
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from typing import TypedDict

from fastapi_mcp_router.exceptions import SERVER_ERROR, TaskExistsError, TaskLimitError
from fastapi_mcp_router.session_store import _QUEUE_MAX, Session, SessionStore, SubscriptionResult
from fastapi_mcp_router.stateless import (
    _ALL_PROTOCOL_VERSIONS,
    _BASE64_HEADER_PREFIX,
    _BASE64_HEADER_SUFFIX,
    _META_CLIENT_CAPABILITIES,
    _META_PROTOCOL_VERSION,
    _STATELESS_PROTOCOL_VERSIONS,
)
from fastapi_mcp_router.tasks import TaskRecord, TaskStatus, TaskStore, _utc_now
from fastapi_mcp_router.telemetry import log_tag

logger = logging.getLogger(__name__)

_TS = datetime(2026, 1, 1, 0, 0, 0, 123000, tzinfo=UTC)
_LATER_TS = datetime(2026, 1, 1, 0, 0, 5, 456000, tzinfo=UTC)
_LIVE_SECONDS = 3600.0
_SHORT_LIFE_SECONDS = 0.2
_EXPIRY_SLACK_SECONDS = 0.4
_SETTLE_SECONDS = 0.05


@dataclass(frozen=True, kw_only=True)
class TaskStoreHarness:
    """How a contract check obtains the store under test.

    Provisional.

    Attributes:
        make_store: Coroutine function returning a ready ``TaskStore``. Called once per check;
            stores may share one backend, so checks never rely on the backend being empty.
    """

    make_store: Callable[[], Awaitable[TaskStore]]


def _fail(guarantee: str, observed: object) -> None:
    raise AssertionError(f"{guarantee}; observed {observed!r}")


def _require(condition: bool, guarantee: str, observed: object) -> None:
    if not condition:
        _fail(guarantee, observed)


def _fresh(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex}"


def _record(
    task_id: str,
    owner: str | None,
    *,
    status: TaskStatus = "working",
    expires_in: float = _LIVE_SECONDS,
) -> TaskRecord:
    expires_at = _utc_now() + timedelta(seconds=expires_in)
    return TaskRecord(
        task_id=task_id,
        owner=owner,
        created_at=_TS,
        last_updated_at=_TS,
        expires_at=expires_at,
        status=status,
    )


async def _finish(store: TaskStore, task_id: str, status: TaskStatus = "completed") -> None:
    current = await store.get(task_id)
    _require(current is not None, "a created record is readable until it expires", current)
    if current is not None:
        updated = await store.update(replace(current, status=status))
        _require(updated is not None, "a non-terminal record accepts an update at its revision", updated)


async def check_create_round_trips_every_field(harness: TaskStoreHarness) -> None:
    """Create stores at revision 0 and get returns an equal record.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If create refuses, or get returns a record that differs in any field.
    """
    store = await harness.make_store()
    record = replace(
        _record(_fresh("task"), _fresh("owner"), status="input_required"),
        input_requests={"k": {"method": "elicitation/create", "params": {"n": [1, 2]}}},
        input_responses={"k": {"action": "accept", "content": {"x": "y"}}},
        result={"content": [{"type": "text", "text": "ok"}]},
        error={"code": SERVER_ERROR, "message": "m", "data": {"d": [1]}},
        revision=7,
    )
    stored = await store.create(record, None)
    _require(stored is None, "create returns None when it stores a new record", stored)
    got = await store.get(record.task_id)
    expected = replace(record, revision=0)
    _require(
        got == expected,
        f"a get right after create sees the write (read-your-writes): revision 0, every field equal to {expected}",
        got,
    )


async def check_live_duplicate_id_raises(harness: TaskStoreHarness) -> None:
    """A live duplicate id raises TaskExistsError and leaves the stored record unchanged.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If the duplicate create does not raise TaskExistsError or alters the record.
    """
    store = await harness.make_store()
    original = _record(_fresh("task"), _fresh("owner"))
    first = await store.create(original, None)
    _require(first is None, "create of a new record stores it and returns None", first)
    try:
        outcome = await store.create(replace(original, status="failed"), None)
    except TaskExistsError:
        pass
    else:
        _fail("creating a live duplicate id raises TaskExistsError", outcome)
    kept = await store.get(original.task_id)
    _require(kept == original, "a rejected duplicate leaves the stored record unchanged", kept)


async def check_cap_counts_only_non_terminal_per_owner(harness: TaskStoreHarness) -> None:
    """The per-owner cap stores nothing at the limit, ignores terminal records, and separates owners.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If the cap is exceeded, a rejected record is stored, terminal records
            hold a slot, or owners share a count.
    """
    store = await harness.make_store()
    alice, bob = _fresh("alice"), _fresh("bob")
    ids = [_fresh("a") for _ in range(6)]
    for task_id in ids[:2]:
        _require(await store.create(_record(task_id, alice), 2) is None, "create under the cap stores", task_id)
    await _require_cap_refusal(store, _record(ids[2], alice), 2, "create at max_active non-terminal records")
    for task_id in (_fresh("b"), _fresh("b")):
        _require(await store.create(_record(task_id, bob), 2) is None, "owners are counted independently", bob)
    await _finish(store, ids[0])
    await _finish(store, ids[1], "failed")
    for task_id in ids[3:5]:
        try:
            await store.create(_record(task_id, alice), 2)
        except TaskLimitError as e:
            _fail("terminal records do not count toward the cap", e)
    await _require_cap_refusal(store, _record(ids[5], alice), 2, "create once non-terminal records fill the cap again")
    await _check_anonymous_callers_share_one_count(store)


async def _require_cap_refusal(store: TaskStore, record: TaskRecord, cap: int, when: str) -> None:
    try:
        outcome = await store.create(record, cap)
    except TaskLimitError:
        pass
    else:
        _fail(f"{when} raises TaskLimitError and stores nothing", outcome)
    stored = await store.get(record.task_id)
    _require(stored is None, "a create refused at the cap stores nothing", stored)


async def _check_anonymous_callers_share_one_count(store: TaskStore) -> None:
    ids = [_fresh("anon") for _ in range(3)]
    body_completed = False
    try:
        for task_id in ids[:2]:
            created = await store.create(_record(task_id, None), None)
            _require(created is None, "create of an anonymous record stores it", task_id)
        await _require_cap_refusal(
            store, _record(ids[2], None), 1, "anonymous callers share one count, so a second live record at a cap of 1"
        )
        body_completed = True
    finally:
        # Runs on any BaseException, cancellation included. The check's own failure wins: a
        # cleanup failure after a failing body is only logged (by _finish_stored, by exception type).
        cleanup_error = await _finish_stored(store, ids)
        if body_completed and cleanup_error is not None:
            raise cleanup_error


async def _finish_stored(store: TaskStore, task_ids: list[str]) -> Exception | None:
    first_error: Exception | None = None
    for task_id in task_ids:
        try:
            if await store.get(task_id) is None:
                continue
            await _finish(store, task_id)
        except Exception as e:
            logger.warning("could not finish anonymous record %s: %s", log_tag(task_id), type(e).__name__)
            first_error = first_error or e
    return first_error


async def check_concurrent_creates_stop_at_cap(harness: TaskStoreHarness) -> None:
    """Concurrent creates at the cap store exactly up to the cap.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If the number of accepted or stored records differs from the cap, or a
            refused create raises anything but TaskLimitError.
    """
    store = await harness.make_store()
    owner, cap = _fresh("owner"), 3
    ids = [_fresh("c") for _ in range(cap * 2)]
    results = await asyncio.gather(
        *(store.create(_record(task_id, owner), cap) for task_id in ids), return_exceptions=True
    )
    accepted = sum(1 for result in results if result is None)
    refused = sum(1 for result in results if isinstance(result, TaskLimitError))
    _require(
        accepted == cap and refused == len(ids) - cap,
        f"concurrent creates accept exactly {cap} and raise TaskLimitError for the rest",
        results,
    )
    stored = [task_id for task_id in ids if await store.get(task_id) is not None]
    _require(len(stored) == cap, f"exactly {cap} concurrently created records are stored", stored)


async def check_retention_evicts_terminal_in_finish_order(harness: TaskStoreHarness) -> None:
    """Retention keeps at most 2 * max_active records per owner, evicting terminal ones in finish order.

    Finish order is the order in which the store applied the terminal updates.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If the wrong record is evicted, a non-terminal record is evicted, or
            another owner's records are touched.
    """
    store = await harness.make_store()
    owner, other = _fresh("owner"), _fresh("other")
    t1, t2, t3, t4, t5, o1 = (_fresh("t") for _ in range(6))
    _require(await store.create(_record(o1, other), 1) is None, "create under the cap stores", o1)
    await _finish(store, o1)
    for task_id in (t1, t2):
        _require(await store.create(_record(task_id, owner), 2) is None, "create under the cap stores", task_id)
    await _finish(store, t2)  # finishes first although created second
    await _finish(store, t1)
    for task_id in (t3, t4):
        _require(await store.create(_record(task_id, owner), 2) is None, "create under the cap stores", task_id)
    await _finish(store, t3)
    _require(await store.create(_record(t5, owner), 2) is None, "terminal records do not count toward the cap", t5)
    held = {task_id: await store.get(task_id) is not None for task_id in (t1, t2, t3, t4, t5, o1)}
    _require(not held[t2], "the owner's earliest-finished terminal record is evicted past 2 * max_active", held)
    _require(
        held[t1] and held[t3] and held[t4] and held[t5],
        "later-finished and non-terminal records are retained",
        held,
    )
    _require(held[o1], "retention is per owner", held)


async def check_expired_record_is_absent(harness: TaskStoreHarness) -> None:
    """A record whose expires_at has passed is absent, uncounted, and its id reusable.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If an expired record is readable, updatable, counted, or blocks its id.
    """
    store = await harness.make_store()
    owner, task_id = _fresh("owner"), _fresh("task")
    short = _record(task_id, owner, expires_in=_SHORT_LIFE_SECONDS)
    created = await store.create(short, 1)
    _require(created is None, "create of a new record stores it and returns None", created)
    await asyncio.sleep(_SHORT_LIFE_SECONDS + _EXPIRY_SLACK_SECONDS)
    got = await store.get(task_id)
    _require(got is None, "get returns None once expires_at has passed", got)
    updated = await store.update(short)
    _require(updated is None, "update returns None once expires_at has passed", updated)
    other = await store.create(_record(_fresh("task"), owner), 1)
    _require(other is None, "an expired record does not count toward the cap", other)
    reused = await store.create(_record(task_id, owner), None)
    _require(reused is None, "an expired record's id is reusable", reused)


async def check_update_is_compare_and_set(harness: TaskStoreHarness) -> None:
    """Update is compare-and-set and changes only the six mutable fields.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If a stale revision succeeds, the revision is not incremented, or an
            immutable field changes.
    """
    store = await harness.make_store()
    task_id, owner = _fresh("task"), _fresh("owner")
    _require(await store.create(_record(task_id, owner), None) is None, "create of a new record stores it", task_id)
    base = await store.get(task_id)
    _require(base is not None, "a created record is readable", base)
    if base is None:
        return
    stale = await store.update(replace(base, revision=base.revision + 5, status="failed"))
    _require(stale is None, "update with a stale or wrong revision returns None", stale)
    desired = replace(
        base,
        status="input_required",
        last_updated_at=_LATER_TS,
        input_requests={"k": {"m": 1}},
        input_responses={"k": {"action": "accept"}},
        result={"r": 1},
        error={"e": 1},
    )
    # task_id is the lookup key, so it is the one field the forged record keeps.
    forged = replace(
        desired,
        owner="mallory",
        expires_at=base.expires_at + timedelta(seconds=999),
        created_at=datetime(2000, 1, 1, tzinfo=UTC),
    )
    updated = await store.update(forged)
    expected = replace(desired, revision=base.revision + 1)
    _require(
        updated == expected, f"update returns revision + 1 with only the mutable fields changed: {expected}", updated
    )
    again = await store.update(base)
    _require(again is None, "a second update at the old revision returns None", again)
    kept = await store.get(task_id)
    _require(kept == expected, "a get after a successful update returns it (read-your-writes)", kept)


async def check_terminal_record_never_changes(harness: TaskStoreHarness) -> None:
    """A terminal record never changes, even for an update at its current revision.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If an update of a terminal record succeeds or alters it.
    """
    store = await harness.make_store()
    task_id = _fresh("task")
    _require(
        await store.create(_record(task_id, _fresh("owner")), None) is None, "create of a new record stores it", task_id
    )
    await _finish(store, task_id, "cancelled")
    terminal = await store.get(task_id)
    _require(terminal is not None, "a terminal record is readable", terminal)
    if terminal is None:
        return
    outcome = await store.update(replace(terminal, status="working", result={"late": True}))
    _require(outcome is None, "update of a terminal record returns None", outcome)
    kept = await store.get(task_id)
    _require(kept == terminal, "a terminal record is unchanged after a refused update", kept)


async def check_concurrent_updates_one_wins(harness: TaskStoreHarness) -> None:
    """Concurrent updates at the same revision: exactly one wins.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If the number of winners is not one or the revision advanced by more than one.
    """
    store = await harness.make_store()
    task_id = _fresh("task")
    _require(
        await store.create(_record(task_id, _fresh("owner")), None) is None, "create of a new record stores it", task_id
    )
    base = await store.get(task_id)
    _require(base is not None, "a created record is readable", base)
    if base is None:
        return
    attempts = [store.update(replace(base, status="input_required", input_requests={"k": {"m": n}})) for n in range(4)]
    results = await asyncio.gather(*attempts)
    winners = [result for result in results if result is not None]
    _require(len(winners) == 1, "exactly one of several same-revision updates wins", results)
    kept = await store.get(task_id)
    _require(
        kept is not None and kept.revision == base.revision + 1 and kept == winners[0],
        "the stored record is the winner's, at revision + 1",
        kept,
    )


async def check_records_never_alias_stored_state(harness: TaskStoreHarness) -> None:
    """Returned records and created inputs never alias stored state.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If mutating an input or a returned record changes what the store holds.
    """
    store = await harness.make_store()
    task_id = _fresh("task")
    record = replace(_record(task_id, _fresh("owner")), input_requests={"k": {"a": 1}})
    _require(await store.create(record, None) is None, "create of a new record stores it", task_id)
    record.input_requests["k"]["a"] = 5
    first = await store.get(task_id)
    _require(
        first is not None and first.input_requests == {"k": {"a": 1}},
        "mutating a created input afterwards does not change the stored record",
        first,
    )
    if first is None:
        return
    first.input_requests["k"]["a"] = 99
    first.input_requests["new"] = {}
    second = await store.get(task_id)
    _require(
        second is not None and second.input_requests == {"k": {"a": 1}},
        "mutating a returned record does not change the stored record",
        second,
    )
    if second is None:
        return
    updated = await store.update(replace(second, status="input_required", result={"r": [1]}))
    if updated is not None and updated.result is not None:
        updated.result["r"] = [2]
    third = await store.get(task_id)
    _require(
        third is not None and third.result == {"r": [1]},
        "mutating a record returned by update does not change the stored record",
        third,
    )


async def check_cancelled_create_is_all_or_nothing(harness: TaskStoreHarness) -> None:
    """A cancelled create is fully visible or never stored, and never holds a cap slot invisibly.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If a cancelled create leaves a partial record, or a slot is held with no
            visible record.
    """
    store = await harness.make_store()
    for yields in range(8):
        owner, task_id = _fresh("owner"), _fresh("task")
        record = _record(task_id, owner)
        attempt = asyncio.ensure_future(store.create(record, 1))
        for _ in range(yields):
            await asyncio.sleep(0)
        attempt.cancel()
        await asyncio.gather(attempt, return_exceptions=True)
        await asyncio.sleep(_SETTLE_SECONDS)
        seen = await store.get(task_id)
        _require(
            seen is None or seen == record,
            "a cancelled create stores the whole record or nothing",
            (yields, seen),
        )
        try:
            await store.create(_record(_fresh("task"), owner), 1)
            slot_held = False
        except TaskLimitError:
            slot_held = True
        _require(
            slot_held is (seen is not None),
            "a cancelled create holds a cap slot exactly when its record is visible",
            (yields, seen is not None, slot_held),
        )


TASK_STORE_CHECKS: tuple[Callable[[TaskStoreHarness], Awaitable[None]], ...] = (
    check_create_round_trips_every_field,
    check_live_duplicate_id_raises,
    check_cap_counts_only_non_terminal_per_owner,
    check_concurrent_creates_stop_at_cap,
    check_retention_evicts_terminal_in_finish_order,
    check_expired_record_is_absent,
    check_update_is_compare_and_set,
    check_terminal_record_never_changes,
    check_concurrent_updates_one_wins,
    check_records_never_alias_stored_state,
    check_cancelled_create_is_all_or_nothing,
)


_PROTOCOL_VERSION = "2025-06-18"
_EXTRA_MESSAGES = 5
_CONCURRENCY = 6


@dataclass(frozen=True, kw_only=True)
class SessionStoreHarness:
    """How a contract check obtains the store under test and ages a session.

    Provisional.

    Attributes:
        make_store: Coroutine function returning a ready ``SessionStore``. Called once per check;
            stores may share one backend, so checks never rely on the backend being empty.
        expire: Coroutine function ending one session's lifetime the way the backend's own expiry
            would, so the session is absent afterwards. Called with the store and the session id.
        elapse: Optional coroutine function letting ``seconds`` of one session's inactivity pass the
            way the backend's clock would. Called with the store, the session id and the seconds.
            Without it the lifetime checks raise ``unittest.SkipTest``.
    """

    make_store: Callable[[], Awaitable[SessionStore]]
    expire: Callable[[SessionStore, str], Awaitable[None]]
    elapse: Callable[[SessionStore, str, float], Awaitable[None]] | None = None


async def _lifetime_fixture(
    harness: SessionStoreHarness,
) -> tuple[SessionStore, Session, Callable[[], Awaitable[None]]]:
    """Return a store, a new session and a coroutine function that elapses 60% of the store's ttl.

    Raises:
        unittest.SkipTest: If the harness has no ``elapse`` hook or the store's ttl_seconds is None.
    """
    elapse = harness.elapse
    if elapse is None:
        raise unittest.SkipTest("lifetime check needs SessionStoreHarness.elapse")
    store = await harness.make_store()
    ttl = store.ttl_seconds
    if ttl is None:
        raise unittest.SkipTest("lifetime check needs a store that declares ttl_seconds")
    session = await _new_session(store)

    async def elapse_most_of_ttl() -> None:
        await elapse(store, session.session_id, ttl * 0.6)

    return store, session, elapse_most_of_ttl


def _is_uuid4(value: str) -> bool:
    try:
        return str(uuid.UUID(value)) == value and uuid.UUID(value).version == 4
    except ValueError:
        return False


def _visible_fields(session: Session) -> tuple[str, dict, dict, list[str], str | None]:
    return (
        session.protocol_version,
        session.client_info,
        session.capabilities,
        sorted(session.subscriptions),
        session.owner,
    )


async def _new_session(
    store: SessionStore, *, owner: str | None = None, subscriptions: tuple[str, ...] = ()
) -> Session:
    session = await store.create(_PROTOCOL_VERSION, {"name": _fresh("client")}, {"roots": {}})
    if owner is None and not subscriptions:
        return session
    bound = replace(session, owner=owner, subscriptions=set(subscriptions))
    await store.update(bound)
    return bound


async def _require_absent_from_reads(store: SessionStore, session_id: str, uri: str, event: str) -> None:
    queued = await store.dequeue_messages(session_id)
    _require(queued == [], f"dequeue_messages returns [] {event}", queued)
    peeked = await store.peek(session_id)
    _require(peeked is None, f"peek returns None {event}", peeked)
    listed = await store.list_sessions()
    _require(session_id not in listed, f"list_sessions omits a session {event}", session_id)
    subscribers = await store.find_subscribers(uri)
    _require(session_id not in subscribers, f"find_subscribers omits a session {event}", subscribers)
    got = await store.get(session_id)
    _require(got is None, f"get returns None {event}", got)


async def check_create_returns_fresh_readable_session(harness: SessionStoreHarness) -> None:
    """Create returns a fresh UUID4 id, readable through get and peek with the same fields.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If an id is not a distinct UUID4, or get or peek differ from what was created.
    """
    store = await harness.make_store()
    info, capabilities = {"name": _fresh("client")}, {"sampling": {}, "roots": {"listChanged": True}}
    first = await store.create(_PROTOCOL_VERSION, info, capabilities)
    second = await store.create(_PROTOCOL_VERSION, info, capabilities)
    for created in (first, second):
        _require(_is_uuid4(created.session_id), "create returns a UUID4 session id", created.session_id)
    _require(first.session_id != second.session_id, "each create returns a fresh id", first.session_id)
    expected = (_PROTOCOL_VERSION, info, capabilities, [], None)
    for reader in (store.get, store.peek):
        got = await reader(first.session_id)
        _require(
            got is not None and _visible_fields(got) == expected,
            f"a created session reads back with fields {expected}",
            got,
        )


async def check_update_persists_every_field(harness: SessionStoreHarness) -> None:
    """Update persists protocol_version, client_info, capabilities, subscriptions and owner.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If get or peek does not return the updated fields, owner included.
    """
    store = await harness.make_store()
    created = await store.create(_PROTOCOL_VERSION, {"name": _fresh("client")}, {})
    owner, uris = _fresh("owner"), [_fresh("res://a"), _fresh("res://b")]
    updated = replace(
        created,
        protocol_version="2025-11-25",
        client_info={"name": _fresh("renamed"), "version": "2"},
        capabilities={"elicitation": {"form": {}}},
        subscriptions=set(uris),
        owner=owner,
    )
    await store.update(updated)
    expected = _visible_fields(updated)
    for reader in (store.get, store.peek):
        got = await reader(created.session_id)
        _require(
            got is not None and _visible_fields(got) == expected,
            f"an updated session reads back with fields {expected}, the owner included",
            got,
        )


async def check_absent_session_reads_and_writes(harness: SessionStoreHarness) -> None:
    """An absent id reads as None or empty, deletes quietly, and refuses subscription changes.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If any operation on an id that was never created behaves differently.
    """
    store = await harness.make_store()
    absent, uri = str(uuid.uuid4()), _fresh("res://absent")
    try:
        await store.enqueue_message(absent, {"n": 0})
    except Exception as e:
        raise AssertionError(f"enqueue_message to an absent id does not raise; observed {e!r}") from e
    got, peeked = await store.get(absent), await store.peek(absent)
    _require(got is None and peeked is None, "get and peek return None for an absent id", (got, peeked))
    queued = await store.dequeue_messages(absent)
    _require(queued == [], "dequeue_messages returns [] for an absent id", queued)
    try:
        await store.delete(absent)
    except Exception as e:
        raise AssertionError(f"delete of an absent id does not raise; observed {e!r}") from e
    added = await store.add_subscription(absent, uri)
    _require(added is SubscriptionResult.SESSION_NOT_FOUND, "add_subscription on an absent id", added)
    removed = await store.remove_subscription(absent, uri)
    _require(removed is False, "remove_subscription on an absent id returns False", removed)


async def check_delete_removes_session_everywhere(harness: SessionStoreHarness) -> None:
    """After delete the session is absent from every read path and its queued messages are gone.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If any read path still shows the session or its queue.
    """
    store = await harness.make_store()
    uri = _fresh("res://deleted")
    session = await _new_session(store, subscriptions=(uri,))
    for n in range(2):
        await store.enqueue_message(session.session_id, {"n": n})
    await store.delete(session.session_id)
    await _require_absent_from_reads(store, session.session_id, uri, "after delete")


async def check_expired_session_is_absent(harness: SessionStoreHarness) -> None:
    """After expiry the session is absent from every read path.

    Args:
        harness: Supplies the store under test, and ends the session's lifetime.

    Raises:
        AssertionError: If any read path still shows a session whose lifetime the harness ended.
    """
    store = await harness.make_store()
    uri = _fresh("res://expired")
    session = await _new_session(store, subscriptions=(uri,))
    for n in range(2):
        await store.enqueue_message(session.session_id, {"n": n})
    await harness.expire(store, session.session_id)
    await _require_absent_from_reads(store, session.session_id, uri, "after expiry")


async def check_queue_is_fifo_and_drained_once(harness: SessionStoreHarness) -> None:
    """Each queue is FIFO, dequeue returns everything and empties it, and concurrent dequeues split it.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If order, draining, queue separation, or exactly-once delivery is violated.
    """
    store = await harness.make_store()
    first, second = await _new_session(store), await _new_session(store)
    for n in range(5):
        await store.enqueue_message(first.session_id, {"n": n})
        await store.enqueue_message(second.session_id, {"n": 100 + n})
    drained = await store.dequeue_messages(first.session_id)
    _require(drained == [{"n": n} for n in range(5)], "dequeue returns the queue in FIFO order", drained)
    again = await store.dequeue_messages(first.session_id)
    _require(again == [], "dequeue empties the queue", again)
    other = await store.dequeue_messages(second.session_id)
    _require(other == [{"n": 100 + n} for n in range(5)], "each session has its own queue", other)
    await _check_concurrent_dequeues_deliver_once(store)


async def _check_concurrent_dequeues_deliver_once(store: SessionStore) -> None:
    session = await _new_session(store)
    total = 20
    for n in range(total):
        await store.enqueue_message(session.session_id, {"n": n})
    batches = await asyncio.gather(*(store.dequeue_messages(session.session_id) for _ in range(4)))
    delivered = sorted(message["n"] for batch in batches for message in batch)
    _require(delivered == list(range(total)), "concurrent dequeues return each message exactly once", batches)
    for batch in batches:
        numbers = [message["n"] for message in batch]
        _require(numbers == sorted(numbers), "each concurrent dequeue keeps FIFO order", batch)


_WAIT_TIMEOUT_SECONDS = 0.2
_WAIT_QUEUED_TIMEOUT_SECONDS = 2.0
_WAIT_LATE_SECONDS = 1.0
_WAIT_ZERO_TIMEOUT_LIMIT_SECONDS = 0.5
_WAIT_CLOCK_SLACK_SECONDS = 0.02


async def check_wait_for_messages_returns_queued_and_times_out(harness: SessionStoreHarness) -> None:
    """wait_for_messages returns queued messages promptly, times out on an empty queue, and loses nothing.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If queued messages are delayed, an empty wait returns before or long after
            the timeout, a message enqueued during a wait is lost, or a timeout of zero blocks.
    """
    store = await harness.make_store()
    session = await _new_session(store)
    sid = session.session_id
    for n in range(2):
        await store.enqueue_message(sid, {"n": n})
    started = time.monotonic()
    queued = await store.wait_for_messages(sid, _WAIT_QUEUED_TIMEOUT_SECONDS)
    elapsed = time.monotonic() - started
    _require(queued == [{"n": 0}, {"n": 1}], "wait_for_messages returns already-queued messages", queued)
    _require(elapsed < _WAIT_QUEUED_TIMEOUT_SECONDS / 2, "wait_for_messages returns queued messages promptly", elapsed)

    started = time.monotonic()
    empty = await store.wait_for_messages(sid, _WAIT_TIMEOUT_SECONDS)
    elapsed = time.monotonic() - started
    _require(empty == [], "wait_for_messages returns [] when nothing is queued", empty)
    _require(
        _WAIT_TIMEOUT_SECONDS - _WAIT_CLOCK_SLACK_SECONDS <= elapsed < _WAIT_TIMEOUT_SECONDS + _WAIT_LATE_SECONDS,
        "wait_for_messages with nothing queued returns after the timeout and not long after",
        elapsed,
    )
    await _check_wait_keeps_message_enqueued_during_wait(store, sid)
    await _check_wait_without_timeout_does_not_block(store, sid)


async def _check_wait_keeps_message_enqueued_during_wait(store: SessionStore, sid: str) -> None:
    waiter = asyncio.ensure_future(store.wait_for_messages(sid, _WAIT_TIMEOUT_SECONDS))
    await asyncio.sleep(_SETTLE_SECONDS)
    await store.enqueue_message(sid, {"n": "during"})
    returned = await waiter
    later = await store.dequeue_messages(sid)
    _require(
        returned + later == [{"n": "during"}],
        "a message enqueued during a wait is returned by that wait or the next dequeue, exactly once",
        (returned, later),
    )


async def _check_wait_without_timeout_does_not_block(store: SessionStore, sid: str) -> None:
    started = time.monotonic()
    nothing = await store.wait_for_messages(sid, 0)
    elapsed = time.monotonic() - started
    _require(
        nothing == [] and elapsed < _WAIT_ZERO_TIMEOUT_LIMIT_SECONDS,
        "a timeout of zero checks once without blocking",
        elapsed,
    )
    await store.enqueue_message(sid, {"n": "now"})
    got = await store.wait_for_messages(sid, -1)
    _require(got == [{"n": "now"}], "a timeout below zero still returns queued messages", got)


async def check_queue_drops_past_cap(harness: SessionStoreHarness) -> None:
    """Messages past the 1,000-message cap are dropped, the first 1,000 kept, with no error.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If enqueue errors past the cap, or the kept messages are not the first 1,000.
    """
    store = await harness.make_store()
    session = await _new_session(store)
    for n in range(_QUEUE_MAX + _EXTRA_MESSAGES):
        await store.enqueue_message(session.session_id, {"n": n})
    kept = await store.dequeue_messages(session.session_id)
    _require(
        kept == [{"n": n} for n in range(_QUEUE_MAX)],
        f"a queue keeps its first {_QUEUE_MAX} messages and drops the rest",
        (len(kept), kept[-1:]),
    )


async def check_list_sessions_has_live_sessions(harness: SessionStoreHarness) -> None:
    """list_sessions contains every live session the check created.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If a live session is missing from the listing.
    """
    store = await harness.make_store()
    created = [(await _new_session(store)).session_id for _ in range(3)]
    listed = await store.list_sessions()
    missing = [session_id for session_id in created if session_id not in listed]
    _require(not missing, "list_sessions contains every live session", missing)


async def check_find_subscribers_matches_exact_uri(harness: SessionStoreHarness) -> None:
    """find_subscribers returns exactly the live sessions subscribed to the uri, not prefix matches.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If a prefix, longer, unsubscribed, or deleted session is returned, or a
            subscriber is missing or repeated.
    """
    store = await harness.make_store()
    uri = f"res://{uuid.uuid4().hex}/item"
    direct = await _new_session(store, subscriptions=(uri,))
    await _new_session(store, subscriptions=(uri + "/child", uri + "-2", uri[:-1]))
    await _new_session(store)
    removed = await _new_session(store)
    await store.add_subscription(removed.session_id, uri)
    await store.delete(removed.session_id)
    via_add = await _new_session(store)
    await store.add_subscription(via_add.session_id, uri)
    found = await store.find_subscribers(uri)
    expected = sorted([direct.session_id, via_add.session_id])
    _require(sorted(found) == expected, f"find_subscribers returns exactly {expected}", found)


async def check_add_subscription_outcomes_and_concurrency(harness: SessionStoreHarness) -> None:
    """add_subscription reports ADDED, ALREADY_SUBSCRIBED and LIMIT_REACHED, never loses or exceeds under concurrency.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If an outcome is wrong, the cap is judged against anything but stored
            state, or concurrent adds lose a uri or exceed max_subscriptions.
    """
    store = await harness.make_store()
    first, second = _fresh("res://one"), _fresh("res://two")
    session = await _new_session(store)
    outcomes = [
        await store.add_subscription(session.session_id, first),
        await store.add_subscription(session.session_id, first),
        await store.add_subscription(session.session_id, second, max_subscriptions=1),
    ]
    expected = [SubscriptionResult.ADDED, SubscriptionResult.ALREADY_SUBSCRIBED, SubscriptionResult.LIMIT_REACHED]
    _require(outcomes == expected, f"add_subscription outcomes are {expected}", outcomes)
    await _check_cap_uses_stored_state(store)
    await _check_concurrent_adds_lose_nothing(store)
    await _check_concurrent_adds_respect_cap(store)


async def _check_cap_uses_stored_state(store: SessionStore) -> None:
    uris = tuple(_fresh("res://stored") for _ in range(3))
    session = await _new_session(store, subscriptions=uris)
    over = await store.add_subscription(session.session_id, _fresh("res://new"), max_subscriptions=3)
    _require(over is SubscriptionResult.LIMIT_REACHED, "the cap counts subscriptions already stored", over)
    known = await store.add_subscription(session.session_id, uris[0], max_subscriptions=3)
    _require(known is SubscriptionResult.ALREADY_SUBSCRIBED, "a stored uri is ALREADY_SUBSCRIBED at the cap", known)
    got = await store.peek(session.session_id)
    _require(got is not None and got.subscriptions == set(uris), "refused adds change nothing", got)


async def _check_concurrent_adds_lose_nothing(store: SessionStore) -> None:
    session = await _new_session(store)
    uris = [_fresh("res://c") for _ in range(_CONCURRENCY)]
    results = await asyncio.gather(*(store.add_subscription(session.session_id, uri) for uri in uris))
    _require(
        all(r is SubscriptionResult.ADDED for r in results),
        "concurrent adds of distinct uris all report ADDED",
        results,
    )
    got = await store.peek(session.session_id)
    _require(got is not None and got.subscriptions == set(uris), "concurrent adds lose no subscription", got)


async def _check_concurrent_adds_respect_cap(store: SessionStore) -> None:
    session = await _new_session(store)
    cap = 4
    uris = [_fresh("res://cap") for _ in range(_CONCURRENCY)]
    results = await asyncio.gather(
        *(store.add_subscription(session.session_id, u, max_subscriptions=cap) for u in uris)
    )
    added = {uri for uri, result in zip(uris, results, strict=True) if result is SubscriptionResult.ADDED}
    got = await store.peek(session.session_id)
    _require(len(added) == cap, f"concurrent adds at a cap of {cap} report ADDED exactly {cap} times", results)
    _require(got is not None and got.subscriptions == added, "stored subscriptions equal the ADDED uris", got)


async def check_concurrent_subscription_changes_are_kept(harness: SessionStoreHarness) -> None:
    """Concurrent add_subscription and remove_subscription on one session keep each other's changes.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If a concurrent add or remove is undone by another.
    """
    store = await harness.make_store()
    old = tuple(_fresh("res://old") for _ in range(5))
    new = [_fresh("res://new") for _ in range(5)]
    session = await _new_session(store, subscriptions=old)
    await asyncio.gather(
        *(store.remove_subscription(session.session_id, uri) for uri in old),
        *(store.add_subscription(session.session_id, uri) for uri in new),
    )
    got = await store.peek(session.session_id)
    _require(
        got is not None and got.subscriptions == set(new),
        f"concurrent removes and adds leave exactly the added uris {sorted(new)}",
        got,
    )


async def check_peek_does_not_extend_lifetime(harness: SessionStoreHarness) -> None:
    """Peek does not extend a session's lifetime.

    Args:
        harness: Supplies the store under test and ``elapse``.

    Raises:
        AssertionError: If peek loses a live session or the session outlives two idle periods of
            60% of ttl_seconds that were read only by peek.
        unittest.SkipTest: If the harness has no ``elapse`` or ttl_seconds is None.
    """
    store, session, elapse_most_of_ttl = await _lifetime_fixture(harness)
    await elapse_most_of_ttl()
    first = await store.peek(session.session_id)
    _require(first is not None, "peek returns a session idle for 60% of its lifetime", first)
    await elapse_most_of_ttl()
    for name, reader in (("peek", store.peek), ("get", store.get)):
        seen = await reader(session.session_id)
        _require(seen is None, f"{name} finds no session that only peek read before it expired", seen)


async def check_get_extends_lifetime(harness: SessionStoreHarness) -> None:
    """Get extends a session's lifetime.

    Args:
        harness: Supplies the store under test and ``elapse``.

    Raises:
        AssertionError: If get loses a live session or the session expires after a get followed by
            60% of ttl_seconds.
        unittest.SkipTest: If the harness has no ``elapse`` or ttl_seconds is None.
    """
    store, session, elapse_most_of_ttl = await _lifetime_fixture(harness)
    await elapse_most_of_ttl()
    first = await store.get(session.session_id)
    _require(first is not None, "get returns a session idle for 60% of its lifetime", first)
    await elapse_most_of_ttl()
    seen = await store.peek(session.session_id)
    _require(seen is not None, "a session read by get is still live 60% of its lifetime later", seen)


async def check_declared_limits_are_none_or_positive(harness: SessionStoreHarness) -> None:
    """The ttl_seconds and max_sessions attributes are each None or a positive int, never a bool.

    Args:
        harness: Supplies the store under test.

    Raises:
        AssertionError: If either attribute is anything but None or a positive int.
    """
    store = await harness.make_store()
    for name, value in (("ttl_seconds", store.ttl_seconds), ("max_sessions", store.max_sessions)):
        _require(
            value is None or (isinstance(value, int) and not isinstance(value, bool) and value > 0),
            f"{name} is None or a positive int and not a bool",
            value,
        )


SESSION_STORE_CHECKS: tuple[Callable[[SessionStoreHarness], Awaitable[None]], ...] = (
    check_create_returns_fresh_readable_session,
    check_update_persists_every_field,
    check_absent_session_reads_and_writes,
    check_delete_removes_session_everywhere,
    check_expired_session_is_absent,
    check_queue_is_fifo_and_drained_once,
    check_queue_drops_past_cap,
    check_list_sessions_has_live_sessions,
    check_find_subscribers_matches_exact_uri,
    check_add_subscription_outcomes_and_concurrency,
    check_concurrent_subscription_changes_are_kept,
    check_wait_for_messages_returns_queued_and_times_out,
    check_peek_does_not_extend_lifetime,
    check_get_extends_lifetime,
    check_declared_limits_are_none_or_positive,
)


class ToolCallRequest(TypedDict):
    """Keyword arguments for ``client.post(path, **request)`` built by `tool_call_request`."""

    json: dict[str, object]
    headers: dict[str, str]


def tool_call_request(
    name: str,
    arguments: Mapping[str, object] | None = None,
    *,
    protocol_version: str = "2026-07-28",
    client_capabilities: Mapping[str, object] | None = None,
) -> ToolCallRequest:
    """Build the JSON body and headers of a ``tools/call`` request for tests.

    On 2026-07-28 the protocol version and client capabilities travel in
    ``params._meta`` and the routing headers (MCP-Protocol-Version, Mcp-Method,
    Mcp-Name) are set; the name is base64-wrapped in Mcp-Name when it has a
    character outside printable ASCII (0x20-0x7E), has leading or trailing
    whitespace, or starts with ``=?base64?`` and ends with ``?=``. On a legacy version only the
    MCP-Protocol-Version header is set, giving a stateless legacy request with
    no initialize and no session. Credentials and Mcp-Param-* headers are the
    caller's to add to the returned ``headers``.

    Args:
        name: Tool name.
        arguments: Tool arguments; defaults to an empty object.
        protocol_version: One of the versions this server speaks.
        client_capabilities: Capabilities to declare in ``_meta``; 2026-07-28 only.

    Returns:
        Fresh ``json`` and ``headers`` dicts, to pass as ``client.post(path, **request)``.

    Raises:
        ValueError: If ``protocol_version`` is not supported, or
            ``client_capabilities`` is given with a legacy version.
    """
    if protocol_version not in _ALL_PROTOCOL_VERSIONS:
        supported = ", ".join(_ALL_PROTOCOL_VERSIONS)
        raise ValueError(f"Unsupported protocol_version {protocol_version!r}; supported: {supported}")
    params: dict[str, object] = {"name": name, "arguments": copy.deepcopy(dict(arguments or {}))}
    headers = {"MCP-Protocol-Version": protocol_version}
    if protocol_version in _STATELESS_PROTOCOL_VERSIONS:
        params["_meta"] = {
            _META_PROTOCOL_VERSION: protocol_version,
            _META_CLIENT_CAPABILITIES: copy.deepcopy(dict(client_capabilities or {})),
        }
        needs_wrap = (
            not all(" " <= char <= "~" for char in name)
            or name != name.strip()
            or (name.startswith(_BASE64_HEADER_PREFIX) and name.endswith(_BASE64_HEADER_SUFFIX))
        )
        encoded = base64.b64encode(name.encode("utf-8")).decode("ascii")
        headers["Mcp-Method"] = "tools/call"
        headers["Mcp-Name"] = f"{_BASE64_HEADER_PREFIX}{encoded}{_BASE64_HEADER_SUFFIX}" if needs_wrap else name
    elif client_capabilities is not None:
        raise ValueError(f"client_capabilities needs a stateless protocol_version, not {protocol_version!r}")
    return {"json": {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": params}, "headers": headers}
