"""Fault-injection sweep over every public Redis store operation.

Each operation runs once cleanly to record its round-trip count and its before and expected states, then
again with a failure injected at every round trip, before and after the server applies it, for each error
type. A failed operation must leave the state it started in or the state it was meant to produce, never a mix,
and no run may leave an orphaned key.
"""

import asyncio
import itertools
import threading
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import UUID

import fakeredis
import pytest
import pytest_asyncio
import redis.asyncio as aioredis
import redis.exceptions
from fakeredis import TcpFakeServer
from redis.asyncio.connection import ConnectionPool
from redis.asyncio.retry import Retry
from redis.backoff import ExponentialBackoff, NoBackoff

from fastapi_mcp_router import (
    MCPError,
    RedisSessionStore,
    RedisTaskStore,
    Session,
    SubscriptionResult,
    TaskRecord,
)
from fastapi_mcp_router import redis_session_store as session_store_module
from fastapi_mcp_router import tasks as tasks_module
from fastapi_mcp_router.tasks import _TaskSupervisor
from tests.store_doubles import FaultyRedis, RedisFault

_ERRORS: tuple[type[Exception], ...] = (
    redis.exceptions.ConnectionError,
    redis.exceptions.TimeoutError,
    ConnectionError,
    TimeoutError,
)
_BEFORE_FIRST = "Connection drop before the first command"
_BETWEEN = "Connection drop between read and write"
_AFTER = "timeout after server applied a write"
_PHASES = (_BEFORE_FIRST, _BETWEEN, _AFTER)
_PREFIX = "mcp:"
_NOW = datetime(2026, 1, 1, tzinfo=UTC)
_URIS = ("file:///a", "file:///b")


@dataclass
class Scenario:
    """A rebuilt store state with the operation under test and a view of its public reads."""

    operation: Callable[[], Awaitable[object]]
    view: Callable[[], Awaitable[object]]


Build = Callable[[FaultyRedis], Awaitable[Scenario]]
SurfacedAs = Callable[[Exception, type[Exception]], bool]


def _fresh_redis() -> FaultyRedis:
    return FaultyRedis(server=fakeredis.FakeServer(), decode_responses=True)


def _faults(phase: str, trips: int) -> list[RedisFault]:
    """Return the faults of ``phase`` for an operation of ``trips`` round trips, over every error type."""
    if phase == _BEFORE_FIRST:
        indexes, when = range(min(trips, 1)), "before"
    elif phase == _BETWEEN:
        indexes, when = range(1, trips), "before"
    else:
        indexes, when = range(trips), "after"
    return [RedisFault(at=k, when=when, error=error) for k in indexes for error in _ERRORS]


async def _assert_every_key_has_ttl(client: FaultyRedis) -> None:
    for key in await client.keys(f"{_PREFIX}*"):
        assert await client.ttl(key) != -1, f"{key} has no TTL"


async def _assert_no_dangling_session_members(client: FaultyRedis) -> None:
    """Fail when the session index or an owner set names a session whose key is gone."""
    session_keys = set(await client.keys(f"{_PREFIX}session:*"))
    sets = [f"{_PREFIX}session-index", *await client.keys(f"{_PREFIX}session-owner:*")]
    for key in sets:
        for member in await client.zrange(key, 0, -1):
            assert f"{_PREFIX}session:{member}" in session_keys, f"{key} names missing session {member}"


async def _sweep(build: Build, phase: str, surfaced_as: SurfacedAs, *, session_store: bool) -> int:
    """Run the operation clean, then with every fault of ``phase``, and assert the all-or-nothing contract.

    A drained queue counts as applied, so a destructive read that loses its batch to an after-apply fault passes
    here; the dedicated regression tests below pin that case.

    Returns:
        The number of faulted runs, so a caller can see the sweep was not empty.
    """
    redis_client = _fresh_redis()
    scenario = await build(redis_client)
    before = await scenario.view()
    redis_client.arm(None)
    expected_value = await scenario.operation()
    trips = redis_client.round_trips
    expected = await scenario.view()
    assert all(redis_client.pipeline_transactions), "every pipeline must be a MULTI/EXEC transaction"

    failures: list[str] = []
    faults = _faults(phase, trips)
    for fault in faults:
        redis_client = _fresh_redis()
        scenario = await build(redis_client)
        redis_client.arm(fault)
        label = f"{fault.when} trip {fault.at} {fault.error.__module__}.{fault.error.__name__}"
        try:
            value = await scenario.operation()
        except Exception as e:
            redis_client.arm(None)
            after = await scenario.view()
            if not surfaced_as(e, fault.error):
                failures.append(f"{label}: surfaced as {type(e).__name__}({e}) cause={type(e.__cause__).__name__}")
            if after not in (before, expected):
                failures.append(f"{label}: mixed state {after!r} (before {before!r}, expected {expected!r})")
        else:
            redis_client.arm(None)
            after = await scenario.view()
            if after != expected or value != expected_value:
                failures.append(f"{label}: returned {value!r} with state {after!r}; expected {expected_value!r}")
        await _assert_every_key_has_ttl(redis_client)
        if session_store:
            await _assert_no_dangling_session_members(redis_client)
    assert not failures, "\n".join(failures)
    return len(faults)


# --- session store -------------------------------------------------------------------------------------------


class _SequentialIds:
    """Deterministic uuid4 stand-in: UUID(int=1), UUID(int=2), ... until reset."""

    def __init__(self) -> None:
        self._counter = itertools.count(1)

    def reset(self) -> None:
        self._counter = itertools.count(1)

    def uuid4(self) -> UUID:
        return UUID(int=next(self._counter))


class _FrozenDatetime(datetime):
    @classmethod
    def now(cls, tz=None):
        return _NOW


_IDS = _SequentialIds()


@pytest.fixture(name="deterministic_session_store", autouse=True)
def deterministic_session_store_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(session_store_module, "uuid", SimpleNamespace(uuid4=_IDS.uuid4))
    monkeypatch.setattr(session_store_module, "datetime", _FrozenDatetime)
    monkeypatch.setattr(tasks_module, "_utc_now", lambda: _NOW)


def _sid(number: int) -> str:
    return str(UUID(int=number))


def _session(owner: str | None, subscriptions: set[str]) -> Session:
    return Session(
        session_id=_sid(1),
        created_at=_NOW,
        last_activity=_NOW,
        protocol_version="2025-11-25",
        client_info={"name": "c"},
        capabilities={},
        subscriptions=subscriptions,
        owner=owner,
    )


async def _seed(store: RedisSessionStore, *, owner: str | None = "alice", subscriptions: tuple[str, ...] = ()) -> None:
    await store.update(_session(owner, set(subscriptions)))


async def _seed_queue(store: RedisSessionStore, count: int) -> None:
    await _seed(store)
    for number in range(count):
        await store.enqueue_message(_sid(1), {"n": number})


async def _session_view(store: RedisSessionStore, client: FaultyRedis) -> object:
    """Read the state through public reads: peek (last_activity dropped), list, subscribers, queue contents."""
    sessions = {}
    queues = {}
    for number in (1, 2):
        found = await store.peek(_sid(number))
        sessions[number] = None if found is None else {**asdict(found), "last_activity": None}
        queues[number] = await client.lrange(f"{_PREFIX}queue:{_sid(number)}", 0, -1)
    return {
        "sessions": sessions,
        "listed": sorted(await store.list_sessions()),
        "subscribers": {uri: sorted(await store.find_subscribers(uri)) for uri in _URIS},
        "queues": queues,
    }


def _session_scenario(
    seed: Callable[[RedisSessionStore], Awaitable[None]],
    operation: Callable[[RedisSessionStore], Awaitable[object]],
) -> Build:
    async def build(client: FaultyRedis) -> Scenario:
        _IDS.reset()
        store = RedisSessionStore(redis_client=client)
        await seed(store)
        return Scenario(operation=lambda: operation(store), view=lambda: _session_view(store, client))

    return build


async def _seed_nothing(store: RedisSessionStore) -> None:
    return None


async def _seed_subscribed(store: RedisSessionStore) -> None:
    await _seed(store, subscriptions=(_URIS[0],))


async def _seed_unowned(store: RedisSessionStore) -> None:
    await _seed(store, owner=None)


async def _seed_two_messages(store: RedisSessionStore) -> None:
    await _seed_queue(store, 2)


async def _op_create(store: RedisSessionStore) -> object:
    return await store.create("2025-11-25", {"name": "c"}, {})


async def _op_get(store: RedisSessionStore) -> object:
    return await store.get(_sid(1))


async def _op_peek(store: RedisSessionStore) -> object:
    return await store.peek(_sid(1))


async def _op_update_binds_owner(store: RedisSessionStore) -> object:
    return await store.update(_session("alice", {_URIS[0]}))


async def _op_add_subscription(store: RedisSessionStore) -> object:
    result = await store.add_subscription(_sid(1), _URIS[1])
    assert result is SubscriptionResult.ADDED
    return result


async def _op_add_subscription_again(store: RedisSessionStore) -> object:
    result = await store.add_subscription(_sid(1), _URIS[0])
    assert result is SubscriptionResult.ALREADY_SUBSCRIBED
    return result


async def _op_remove_subscription(store: RedisSessionStore) -> object:
    return await store.remove_subscription(_sid(1), _URIS[0])


async def _op_delete(store: RedisSessionStore) -> object:
    return await store.delete(_sid(1))


async def _op_enqueue(store: RedisSessionStore) -> object:
    return await store.enqueue_message(_sid(1), {"n": 9})


async def _op_dequeue(store: RedisSessionStore) -> object:
    return await store.dequeue_messages(_sid(1))


async def _op_wait_without_blocking(store: RedisSessionStore) -> object:
    return await store.wait_for_messages(_sid(1), 0)


async def _op_list(store: RedisSessionStore) -> object:
    return await store.list_sessions()


async def _op_find_subscribers(store: RedisSessionStore) -> object:
    return await store.find_subscribers(_URIS[0])


_SESSION_OPERATIONS = {
    "create": (_seed_nothing, _op_create),
    "get": (_seed_subscribed, _op_get),
    "peek": (_seed_subscribed, _op_peek),
    "update_binds_owner": (_seed_unowned, _op_update_binds_owner),
    "add_subscription": (_seed_subscribed, _op_add_subscription),
    "add_subscription_already_subscribed": (_seed_subscribed, _op_add_subscription_again),
    "remove_subscription": (_seed_subscribed, _op_remove_subscription),
    "delete": (_seed_two_messages, _op_delete),
    "enqueue_message": (_seed_two_messages, _op_enqueue),
    "dequeue_messages": (_seed_two_messages, _op_dequeue),
    "wait_for_messages": (_seed_two_messages, _op_wait_without_blocking),
    "list_sessions": (_seed_subscribed, _op_list),
    "find_subscribers": (_seed_subscribed, _op_find_subscribers),
}


def _surfaced_as_mcp_error(raised: Exception, error: type[Exception]) -> bool:
    return isinstance(raised, MCPError) and raised.code == -32603 and type(raised.__cause__) is error


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("phase", _PHASES)
@pytest.mark.parametrize("name", list(_SESSION_OPERATIONS))
async def test_session_store_operation_is_all_or_nothing_under_faults(name: str, phase: str):
    seed, operation = _SESSION_OPERATIONS[name]

    runs = await _sweep(_session_scenario(seed, operation), phase, _surfaced_as_mcp_error, session_store=True)

    assert runs > 0 or phase == _BETWEEN


# --- task store ----------------------------------------------------------------------------------------------


def _task(task_id: str, status: str = "working", revision: int = 0) -> TaskRecord:
    return TaskRecord(
        task_id=task_id,
        owner="alice",
        created_at=_NOW,
        last_updated_at=_NOW,
        expires_at=datetime(2026, 1, 1, 1, tzinfo=UTC),
        status=status,  # ty: ignore[invalid-argument-type]
        revision=revision,
    )


async def _task_view(store: RedisTaskStore) -> object:
    return {task_id: await store.get(task_id) for task_id in ("t1", "t2", "t3")}


def _task_scenario(
    seed: Callable[[RedisTaskStore], Awaitable[None]],
    operation: Callable[[RedisTaskStore], Awaitable[object]],
) -> Build:
    async def build(client: FaultyRedis) -> Scenario:
        store = RedisTaskStore(redis_client=client)
        await seed(store)
        return Scenario(operation=lambda: operation(store), view=lambda: _task_view(store))

    return build


async def _seed_no_tasks(store: RedisTaskStore) -> None:
    return None


async def _seed_working_task(store: RedisTaskStore) -> None:
    await store.create(_task("t1"), 2)


async def _seed_finished_tasks_at_retention_bound(store: RedisTaskStore) -> None:
    for task_id in ("t1", "t2"):
        await store.create(_task(task_id), 1)
        current = await store.get(task_id)
        assert current is not None
        await store.update(replace(current, status="completed"))


async def _op_create_task(store: RedisTaskStore) -> object:
    return await store.create(_task("t1"), 2)


async def _op_create_task_evicting_oldest_finished(store: RedisTaskStore) -> object:
    return await store.create(_task("t3"), 1)


async def _op_get_task(store: RedisTaskStore) -> object:
    return await store.get("t1")


async def _op_update_task_to_terminal(store: RedisTaskStore) -> object:
    updated = await store.update(replace(_task("t1"), status="completed", result={"ok": True}))
    assert updated is not None
    return updated


_TASK_OPERATIONS = {
    "create": (_seed_no_tasks, _op_create_task),
    "create_evicting_oldest_finished": (
        _seed_finished_tasks_at_retention_bound,
        _op_create_task_evicting_oldest_finished,
    ),
    "get": (_seed_working_task, _op_get_task),
    "update_to_terminal": (_seed_working_task, _op_update_task_to_terminal),
}


def _propagated_unchanged(raised: Exception, error: type[Exception]) -> bool:
    return type(raised) is error


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("phase", _PHASES)
@pytest.mark.parametrize("name", list(_TASK_OPERATIONS))
async def test_task_store_operation_is_all_or_nothing_under_faults(name: str, phase: str):
    seed, operation = _TASK_OPERATIONS[name]

    runs = await _sweep(_task_scenario(seed, operation), phase, _propagated_unchanged, session_store=False)

    assert runs > 0 or phase == _BETWEEN


# --- supervisor ----------------------------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("error", _ERRORS)
async def test_supervisor_start_cancels_record_when_create_fails_after_applying(
    error: type[Exception], monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(tasks_module, "uuid", SimpleNamespace(uuid4=lambda: UUID(int=7)))
    client = _fresh_redis()
    store = RedisTaskStore(redis_client=client)
    supervisor = _TaskSupervisor(store, max_tasks_per_caller=None, shutdown_event=None, on_change=lambda _: None)

    async def run() -> dict[str, object]:
        return {}

    runner = asyncio.ensure_future(run())
    client.arm(RedisFault(at=0, when="after", error=error))

    with pytest.raises(error):
        await supervisor.start("alice", runner)

    client.arm(None)
    left = await store.get(str(UUID(int=7)))
    assert left is not None
    assert left.status == "cancelled"
    await runner


# --- regression ----------------------------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ConnectionError, TimeoutError])
async def test_dequeue_messages_raises_when_connection_fails_after_the_drain_applied(error: type[Exception]):
    client = _fresh_redis()
    store = RedisSessionStore(redis_client=client)
    await _seed_queue(store, 2)
    client.arm(RedisFault(at=0, when="after", error=error))

    with pytest.raises(MCPError) as raised:
        await store.dequeue_messages(_sid(1))

    assert raised.value.code == -32603


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("error", [ConnectionError, TimeoutError])
async def test_wait_for_messages_raises_when_connection_fails_after_the_drain_applied(error: type[Exception]):
    client = _fresh_redis()
    store = RedisSessionStore(redis_client=client)
    await _seed_queue(store, 2)
    client.arm(RedisFault(at=0, when="after", error=error))

    with pytest.raises(MCPError) as raised:
        await store.wait_for_messages(_sid(1), 0)

    assert raised.value.code == -32603


@pytest.mark.unit
@pytest.mark.asyncio
async def test_faulty_redis_records_non_transactional_pipeline():
    client = _fresh_redis()

    client.pipeline()
    client.pipeline(transaction=False)

    assert client.pipeline_transactions == [True, False]
    assert not all(client.pipeline_transactions)


# --- retrying clients ----------------------------------------------------------------------------------------


async def _close_client(client: object) -> None:
    """Release a real client's pool; ``Redis.aclose`` is missing on redis-py 5.0.0 and ``close`` warns on newer ones."""
    if isinstance(client, aioredis.Redis) and not isinstance(client, fakeredis.FakeAsyncRedis):
        await client.connection_pool.disconnect()


# redis-py retries by default only on newer releases; skip the default-client case where it does not.
_DEFAULT_CLIENT_RETRIES = bool(aioredis.Redis(host="localhost").connection_pool.connection_kwargs.get("retry"))


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("store_class", [RedisSessionStore, RedisTaskStore])
@pytest.mark.parametrize(
    "make",
    [
        pytest.param(
            lambda: aioredis.Redis(host="localhost"),
            marks=pytest.mark.skipif(not _DEFAULT_CLIENT_RETRIES, reason="this redis-py does not retry by default"),
            id="default-client",
        ),
        pytest.param(lambda: aioredis.Redis(host="localhost", retry=Retry(ExponentialBackoff(), 3)), id="retry-3"),
        pytest.param(
            lambda: aioredis.Redis(host="localhost", retry=None, retry_on_error=[ConnectionError]),  # ty:ignore[invalid-argument-type]
            id="retry-on-error",
        ),
        pytest.param(
            lambda: aioredis.Redis(connection_pool=ConnectionPool(host="localhost", retry=Retry(NoBackoff(), -1))),
            id="retry-forever",
        ),
    ],
)
async def test_construct_redis_store_rejects_retrying_client(
    store_class: type[RedisSessionStore | RedisTaskStore], make: Callable[[], aioredis.Redis]
):
    client = make()

    try:
        with pytest.raises(ValueError, match="retries failed commands"):
            store_class(redis_client=client)
    finally:
        await _close_client(client)


@pytest.mark.unit
@pytest.mark.parametrize("store_class", [RedisSessionStore, RedisTaskStore])
@pytest.mark.parametrize(
    "retry", [object(), SimpleNamespace(get_retries=lambda: "3")], ids=["no-count", "non-int-count"]
)
def test_construct_redis_store_rejects_retry_with_undeterminable_count(
    store_class: type[RedisSessionStore | RedisTaskStore], retry: object
):
    client = SimpleNamespace(connection_pool=SimpleNamespace(connection_kwargs={"retry": retry}))

    with pytest.raises(ValueError, match="cannot determine retry count"):
        store_class(redis_client=client)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]


class _NoPool:
    """A client double with no connection_pool attribute."""


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("store_class", [RedisSessionStore, RedisTaskStore])
@pytest.mark.parametrize(
    "make",
    [
        lambda: aioredis.Redis.from_url("redis://localhost"),
        lambda: aioredis.Redis(host="localhost", retry=None),  # ty:ignore[invalid-argument-type]
        lambda: aioredis.Redis(host="localhost", retry=Retry(NoBackoff(), 0)),
        fakeredis.FakeAsyncRedis,
        FaultyRedis,
        MagicMock,
        _NoPool,
    ],
)
async def test_construct_redis_store_accepts_client_without_retries(
    store_class: type[RedisSessionStore | RedisTaskStore], make: Callable[[], object]
):
    client = make()

    try:
        store_class(redis_client=client)  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
    finally:
        await _close_client(client)


class CuttingProxy:
    """A TCP proxy to a fakeredis server that can drop the reply to one chosen command after it applied."""

    def __init__(self, upstream_port: int) -> None:
        self.upstream_port = upstream_port
        self.port = 0
        self.token: bytes | None = None
        self.cuts = 0
        self.seen: dict[bytes, int] = {}
        self._server: asyncio.Server | None = None

    @property
    def url(self) -> str:
        return f"redis://127.0.0.1:{self.port}"

    def arm(self, token: bytes) -> None:
        self.token = token
        self.cuts = 0
        self.seen = {}

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        assert self._server is not None
        self._server.close()
        await self._server.wait_closed()

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        up_reader, up_writer = await asyncio.open_connection("127.0.0.1", self.upstream_port)
        cut = asyncio.Event()

        async def upstream() -> None:
            while data := await reader.read(65536):
                if self.token is not None and self.token in data:
                    self.seen[self.token] = self.seen.get(self.token, 0) + data.count(self.token)
                    self.token = None
                    self.cuts += 1
                    cut.set()
                up_writer.write(data)
                await up_writer.drain()
            up_writer.close()

        async def downstream() -> None:
            while data := await up_reader.read(65536):
                if cut.is_set():
                    await asyncio.sleep(0.1)
                    writer.transport.abort()
                    return
                writer.write(data)
                await writer.drain()

        await asyncio.gather(upstream(), downstream(), return_exceptions=True)
        writer.close()


@pytest_asyncio.fixture(name="cutting_proxy")
async def cutting_proxy_fixture() -> AsyncGenerator[CuttingProxy]:
    server = TcpFakeServer(("127.0.0.1", 0))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    proxy = CuttingProxy(server.server_address[1])
    await proxy.start()
    try:
        yield proxy
    finally:
        await proxy.stop()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest_asyncio.fixture(name="proxied_client")
async def proxied_client_fixture(cutting_proxy: CuttingProxy) -> AsyncGenerator[aioredis.Redis]:
    client = aioredis.Redis.from_url(cutting_proxy.url)
    try:
        yield client
    finally:
        await _close_client(client)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_dequeue_with_lost_reply_raises_and_sends_pipeline_once(
    proxied_client: aioredis.Redis, cutting_proxy: CuttingProxy
):
    store = RedisSessionStore(redis_client=proxied_client)
    session = await store.create("2025-06-18", {}, {})
    for number in range(3):
        await store.enqueue_message(session.session_id, {"n": number})
    cutting_proxy.arm(b"LRANGE")

    with pytest.raises(MCPError) as raised:
        await store.dequeue_messages(session.session_id)

    assert raised.value.code == -32603
    assert cutting_proxy.seen == {b"LRANGE": 1}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_enqueue_with_lost_reply_raises_and_queues_one_copy(
    proxied_client: aioredis.Redis, cutting_proxy: CuttingProxy
):
    store = RedisSessionStore(redis_client=proxied_client)
    session = await store.create("2025-06-18", {}, {})
    cutting_proxy.arm(b"EVAL")

    with pytest.raises(MCPError):
        await store.enqueue_message(session.session_id, {"n": 9})

    assert cutting_proxy.cuts == 1
    assert await store.dequeue_messages(session.session_id) == [{"n": 9}]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_start_with_lost_create_reply_cancels_orphan(
    proxied_client: aioredis.Redis, cutting_proxy: CuttingProxy, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(tasks_module, "uuid", SimpleNamespace(uuid4=lambda: UUID(int=7)))
    store = RedisTaskStore(redis_client=proxied_client)
    supervisor = _TaskSupervisor(store, max_tasks_per_caller=None, shutdown_event=None, on_change=lambda _: None)

    async def run() -> dict[str, object]:
        return {}

    runner = asyncio.ensure_future(run())
    cutting_proxy.arm(b"EVAL")

    with pytest.raises(redis.exceptions.ConnectionError):
        await supervisor.start("alice", runner)

    assert cutting_proxy.cuts == 1
    left = await store.get(str(UUID(int=7)))
    assert left is not None
    assert left.status == "cancelled"
    await runner
