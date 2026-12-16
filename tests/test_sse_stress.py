"""Randomized concurrency stress for the SSE streams.

Every test runs for seeds 0-49. The seed picks the yield counts at the producer and
consumer, the moment and kind of close (client disconnect, ``mcp.shutdown()``, none),
and the bound of the request stream queue. Every await is bounded, so a hang fails.

Run with ``uv run pytest -m stress --no-cov``; the default run deselects these tests.
"""

import asyncio
import contextlib
import json
import logging
import random
from collections import Counter
from collections.abc import AsyncGenerator, Awaitable, Callable, MutableMapping
from typing import TypeVar

import pytest
from fastapi import FastAPI

from fastapi_mcp_router import (
    AuthConfig,
    InMemorySessionStore,
    MCPRouter,
    SessionConfig,
    ToolContext,
)
from fastapi_mcp_router import streams as streams_module
from tests.conftest import accept_test_key, asgi_client, mount_mcp

pytestmark = pytest.mark.stress

_T = TypeVar("_T")
_KEY = {"X-API-Key": "test-key"}
_LEGACY_VERSION = "2025-06-18"
_STATELESS_VERSION = "2026-07-28"
_BOUND = 5.0
_SHUTDOWN_COMMENT = ": server-shutdown"
_SEEDS = range(50)


async def _bounded(awaitable: Awaitable[_T]) -> _T:
    """Await with the no-hang bound; a timeout is the failure."""
    return await asyncio.wait_for(awaitable, timeout=_BOUND)


async def _yield_n(count: int) -> None:
    """Give the event loop ``count`` turns."""
    for _ in range(count):
        await asyncio.sleep(0)


@pytest.fixture(name="rng")
def rng_fixture(seed: int, monkeypatch: pytest.MonkeyPatch) -> random.Random:
    """Seed the random source and tune the stream constants the seed chooses."""
    rng = random.Random(seed)
    monkeypatch.setattr(streams_module, "_QUEUE_MAX", rng.choice([2, 4, 1000]))
    monkeypatch.setattr(streams_module, "_STREAM_SEND_TIMEOUT", 0.05)
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.01)
    monkeypatch.setattr("fastapi_mcp_router.runtime_stateless._LISTEN_POLL_SECONDS", 0.01)
    return rng


class _Exchange:
    """Single-use raw ASGI request that records body chunks and hangs up when told to.

    The client hangs up once ``hang_up_after`` chunks were recorded, or when ``hang_up`` is set.
    Each body write yields ``consumer_yields`` event-loop turns before the chunk is recorded.
    """

    def __init__(
        self,
        app: FastAPI,
        method: str,
        headers: dict[str, str],
        body: dict[str, object] | None,
        *,
        hang_up_after: int | None = None,
        consumer_yields: int = 0,
    ) -> None:
        self.status = 0
        self.chunks: list[str] = []
        self.hang_up = asyncio.Event()
        payload = json.dumps(body).encode() if body is not None else b""
        header_map = dict(headers)
        if body is not None:
            header_map["content-type"] = "application/json"
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": "/mcp",
            "raw_path": b"/mcp",
            "root_path": "",
            "query_string": b"",
            "headers": [(k.lower().encode(), v.encode()) for k, v in header_map.items()],
            "server": ("test", 80),
            "client": ("127.0.0.1", 1234),
        }
        sent = False

        async def receive() -> dict[str, object]:
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await self.hang_up.wait()
            return {"type": "http.disconnect"}

        async def send(message: MutableMapping[str, object]) -> None:
            if message["type"] == "http.response.start":
                status = message["status"]
                assert isinstance(status, int)
                self.status = status
            chunk = message.get("body", b"")
            if message["type"] == "http.response.body" and isinstance(chunk, bytes) and chunk:
                await _yield_n(consumer_yields)
                self.chunks.append(chunk.decode())
                if hang_up_after is not None and len(self.chunks) >= hang_up_after:
                    self.hang_up.set()

        self.task = asyncio.ensure_future(app(scope, receive, send))

    @property
    def hung_up(self) -> bool:
        """Whether the client hung up."""
        return self.hang_up.is_set()

    @property
    def frames(self) -> list[str]:
        """The recorded SSE frames, without their blank-line terminator."""
        return [frame for frame in "".join(self.chunks).split("\n\n") if frame]

    @property
    def messages(self) -> list[dict]:
        """The JSON bodies of the recorded ``data:`` lines, in delivery order."""
        found: list[dict] = []
        for frame in self.frames:
            found.extend(json.loads(line[6:]) for line in frame.splitlines() if line.startswith("data: "))
        return found

    @property
    def event_ids(self) -> list[int]:
        """The ``id:`` values of the recorded frames."""
        return [int(line[4:]) for frame in self.frames for line in frame.splitlines() if line.startswith("id: ")]

    async def wait_for(self, condition: Callable[[], bool]) -> None:
        """Poll until ``condition`` holds, bounded."""

        async def _until() -> None:
            while not condition():
                await asyncio.sleep(0.002)

        await _bounded(_until())


async def _settle(mcp: MCPRouter) -> None:
    """Wait for the runtime to release its call and task references, then assert it did."""
    runtime = mcp._runtime

    async def _drained() -> None:
        while runtime._tool_calls or runtime._running_calls:
            await asyncio.sleep(0.002)

    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(_drained(), timeout=_BOUND)
    assert runtime._tool_calls == set()
    assert runtime._running_calls == set()


def _progress_values(messages: list[dict]) -> Counter[int]:
    """Count the progress notifications in ``messages`` by progress value."""
    return Counter(m["params"]["progress"] for m in messages if m.get("method") == "notifications/progress")


def _dropped_warnings(caplog: pytest.LogCaptureFixture) -> int:
    return sum("dropped before delivery" in record.getMessage() for record in caplog.records)


# ---------------------------------------------------------------------------
# Scenario 1: legacy stateful tools/call stream
# ---------------------------------------------------------------------------


async def _open_session(app: FastAPI) -> str:
    """Initialize a legacy session and return its id."""
    async with asgi_client(app, headers=_KEY) as client:
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": _LEGACY_VERSION}}
        opened = await _bounded(client.post("/mcp", json=init))
    return opened.headers["Mcp-Session-Id"]


def _legacy_headers(session_id: str) -> dict[str, str]:
    return {
        **_KEY,
        "Mcp-Session-Id": session_id,
        "MCP-Protocol-Version": _LEGACY_VERSION,
        "Accept": "text/event-stream",
    }


def _call_body(name: str, request_id: int) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": {}, "_meta": {"progressToken": "tok"}},
    }


class _Burst:
    """A tool that emits ``count`` progress notifications and records how it ended."""

    def __init__(self, mcp: MCPRouter, rng: random.Random, count: int) -> None:
        self.emitted: list[int] = []
        self.started = asyncio.Event()
        self.first_emitted = asyncio.Event()
        self.cancelled = False
        self.finished = False
        yields = [rng.randint(0, 4) for _ in range(count)]

        @mcp.tool()
        async def burst(ctx: ToolContext) -> str:
            """Emit progress notifications with seeded yields between them."""
            self.started.set()
            try:
                for n in range(count):
                    await _yield_n(yields[n])
                    await ctx.report_progress(n + 1, count, "step")
                    self.emitted.append(n + 1)
                    self.first_emitted.set()
            except asyncio.CancelledError:
                self.cancelled = True
                raise
            self.finished = True
            return "done"


async def _shutdown_after(mcp: MCPRouter, tool: _Burst, ready: asyncio.Event, yields: int) -> bool:
    """Shut down after ``ready`` plus ``yields`` turns; return whether the tool was still running."""
    await ready.wait()
    await _yield_n(yields)
    in_flight = bool(mcp._runtime._tool_calls) and not tool.finished
    await mcp.shutdown()
    return in_flight


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", _SEEDS)
async def test_legacy_stream_conserves_notifications_under_close(
    rng: random.Random, caplog: pytest.LogCaptureFixture
) -> None:
    """Every notification of a legacy tools/call stream is delivered or left on the session queue."""
    caplog.set_level(logging.WARNING, logger="fastapi_mcp_router.router")
    store = InMemorySessionStore()
    mcp = MCPRouter(auth=AuthConfig(validator=accept_test_key), sessions=SessionConfig(store=store))
    count = rng.randint(1, 10)
    close = rng.choice(["none", "disconnect", "shutdown"])
    tool = _Burst(mcp, rng, count)
    app = mount_mcp(mcp)
    session_id = await _open_session(app)
    exchange = _Exchange(
        app,
        "POST",
        _legacy_headers(session_id),
        _call_body("burst", 9),
        hang_up_after=rng.randint(1, count + 1) if close == "disconnect" else None,
        consumer_yields=rng.randint(0, 4),
    )
    closer = None
    if close == "shutdown":
        closer = asyncio.ensure_future(_shutdown_after(mcp, tool, tool.started, rng.randint(0, 3 * count)))

    await _bounded(exchange.task)
    interrupted = closer is not None and await _bounded(closer)
    await _settle(mcp)

    messages = exchange.messages
    queued = await _bounded(store.dequeue_messages(session_id))
    assert _progress_values(messages) + _progress_values(queued) == Counter(tool.emitted)
    results = [m for m in messages if "result" in m]
    if interrupted:
        assert results == []
    elif close == "shutdown":
        assert results in ([], messages[-1:])
    elif not exchange.hung_up:
        assert tool.finished
        assert results == messages[-1:]
    else:
        assert results == messages[-1:] or (results == [] and _dropped_warnings(caplog) == 1)


# ---------------------------------------------------------------------------
# Scenario 2: stateless 2026-07-28 committed stream
# ---------------------------------------------------------------------------


def _stateless_call(name: str) -> tuple[dict[str, object], dict[str, str]]:
    meta = {
        "io.modelcontextprotocol/protocolVersion": _STATELESS_VERSION,
        "io.modelcontextprotocol/clientCapabilities": {},
        "progressToken": "tok",
    }
    body = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {"name": name, "arguments": {}, "_meta": meta},
    }
    headers = {
        **_KEY,
        "MCP-Protocol-Version": _STATELESS_VERSION,
        "Mcp-Method": "tools/call",
        "Mcp-Name": name,
        "Accept": "application/json, text/event-stream",
    }
    return body, headers


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", _SEEDS)
async def test_stateless_committed_stream_ends_or_cancels_under_close(rng: random.Random) -> None:
    """A committed 2026-07-28 stream ends with the final response, or cancels its tool when closed."""
    mcp = MCPRouter()
    count = rng.randint(1, 10)
    close = rng.choice(["none", "disconnect", "shutdown"])
    tool = _Burst(mcp, rng, count)
    body, headers = _stateless_call("burst")
    exchange = _Exchange(
        mount_mcp(mcp),
        "POST",
        headers,
        body,
        hang_up_after=rng.randint(1, count + 1) if close == "disconnect" else None,
        consumer_yields=rng.randint(0, 4),
    )
    closer = None
    if close == "shutdown":
        closer = asyncio.ensure_future(_shutdown_after(mcp, tool, tool.first_emitted, rng.randint(0, 3 * count)))

    await _bounded(exchange.task)
    interrupted = closer is not None and await _bounded(closer)
    await _settle(mcp)

    messages = exchange.messages
    if interrupted:
        assert [m for m in messages if "result" in m] == []
    elif close == "shutdown":
        assert [m for m in messages if "result" in m] in ([], messages[-1:])
    elif not exchange.hung_up:
        assert tool.finished
        assert messages[-1].get("id") == 7
        assert "result" in messages[-1]
    if exchange.hung_up or close == "shutdown":
        assert tool.cancelled or tool.finished


# ---------------------------------------------------------------------------
# Scenario 3: legacy GET store stream
# ---------------------------------------------------------------------------


def _store_app(
    store: InMemorySessionStore, subscriber: Callable[[str, int | None], AsyncGenerator[tuple[int, dict]]] | None
) -> tuple[MCPRouter, FastAPI]:
    mcp = MCPRouter(
        auth=AuthConfig(validator=accept_test_key),
        sessions=SessionConfig(store=store, event_subscriber=subscriber, legacy_sse=True),
    )
    return mcp, mount_mcp(mcp)


def _make_subscriber(
    events: list[tuple[int, dict]], yields: int
) -> Callable[[str, int | None], AsyncGenerator[tuple[int, dict]]]:
    async def subscriber(session_id: str, last_event_id: int | None) -> AsyncGenerator[tuple[int, dict]]:
        for event_id, payload in events:
            if last_event_id is not None and event_id <= last_event_id:
                continue
            await _yield_n(yields)
            yield event_id, payload

    return subscriber


def _notification(producer: int, index: int) -> dict:
    return {"jsonrpc": "2.0", "method": "notifications/message", "params": {"p": producer, "m": index}}


def _keys(messages: list[dict]) -> Counter[tuple[int, int]]:
    return Counter((m["params"]["p"], m["params"]["m"]) for m in messages if "p" in m.get("params", {}))


async def _produce(
    store: InMemorySessionStore, session_id: str, rng: random.Random, producers: int, per_producer: int
) -> list[dict]:
    """Enqueue messages from concurrent producers; return those whose enqueue completed."""
    enqueued: list[dict] = []
    gaps = [[rng.randint(0, 3) for _ in range(per_producer)] for _ in range(producers)]

    async def producer(p: int) -> None:
        for m in range(per_producer):
            await _yield_n(gaps[p][m])
            message = _notification(p, m)
            await store.enqueue_message(session_id, message)
            enqueued.append(message)

    await _bounded(asyncio.gather(*(producer(p) for p in range(producers))))
    return enqueued


def _get_headers(session_id: str, last_event_id: int | None = None) -> dict[str, str]:
    headers = {**_legacy_headers(session_id)}
    if last_event_id is not None:
        headers["Last-Event-ID"] = str(last_event_id)
    return headers


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", _SEEDS)
async def test_store_stream_shutdown_delivers_or_keeps_every_message(rng: random.Random) -> None:
    """After shutdown every enqueued message is delivered or still queued, and the stream ends with the comment."""
    events = [(n, {"event": n}) for n in range(1, rng.randint(1, 6) + 1)]
    store = InMemorySessionStore()
    mcp, app = _store_app(store, _make_subscriber(events, rng.randint(0, 3)))
    session_id = await _open_session(app)
    exchange = _Exchange(app, "GET", _get_headers(session_id), None, consumer_yields=rng.randint(0, 3))

    producing = asyncio.ensure_future(_produce(store, session_id, rng, rng.randint(1, 3), rng.randint(1, 8)))
    await _yield_n(rng.randint(0, 60))
    await _bounded(mcp.shutdown())
    enqueued = await _bounded(producing)
    await _bounded(exchange.task)
    await _settle(mcp)

    remaining = await _bounded(store.dequeue_messages(session_id))
    assert _keys(exchange.messages) + _keys(remaining) == _keys(enqueued)
    assert exchange.frames[-1] == _SHUTDOWN_COMMENT
    delivered_events = exchange.event_ids
    assert delivered_events == sorted(set(delivered_events))


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", _SEEDS)
async def test_store_stream_reconnect_delivers_messages_and_events_once(rng: random.Random) -> None:
    """A second GET delivers what was enqueued after the first closed and each newer event exactly once."""
    events = [(n, {"event": n}) for n in range(1, rng.randint(1, 6) + 1)]
    store = InMemorySessionStore()
    mcp, app = _store_app(store, _make_subscriber(events, rng.randint(0, 3)))
    session_id = await _open_session(app)
    first = _Exchange(app, "GET", _get_headers(session_id), None, consumer_yields=rng.randint(0, 3))
    producing = asyncio.ensure_future(_produce(store, session_id, rng, rng.randint(1, 3), rng.randint(1, 8)))
    await _yield_n(rng.randint(0, 60))
    first.hang_up.set()
    await _bounded(producing)
    await _bounded(first.task)
    await _settle(mcp)

    seen = first.event_ids
    last_event_id = max(seen) if seen else rng.choice([None, 0])
    later = await _produce(store, session_id, rng, rng.randint(1, 3), rng.randint(1, 8))
    second = _Exchange(app, "GET", _get_headers(session_id, last_event_id), None, consumer_yields=rng.randint(0, 3))
    newer = [event_id for event_id, _ in events if last_event_id is None or event_id > last_event_id]
    await second.wait_for(lambda: len(second.event_ids) >= len(newer) and _keys(second.messages) >= _keys(later))
    await _bounded(mcp.shutdown())
    await _bounded(second.task)
    await _settle(mcp)

    assert second.event_ids == newer
    assert all(count == 1 for count in (_keys(second.messages) & _keys(later)).values())
    assert not _keys(later) - _keys(second.messages)
    assert second.frames[-1] == _SHUTDOWN_COMMENT


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", _SEEDS)
async def test_store_stream_disconnect_ends_without_leaking(rng: random.Random) -> None:
    """A client that hangs up at any moment ends the GET stream and releases its slot."""
    events = [(n, {"event": n}) for n in range(1, rng.randint(1, 6) + 1)]
    store = InMemorySessionStore()
    mcp, app = _store_app(store, _make_subscriber(events, rng.randint(0, 3)))
    session_id = await _open_session(app)
    exchange = _Exchange(app, "GET", _get_headers(session_id), None, consumer_yields=rng.randint(0, 3))
    producing = asyncio.ensure_future(_produce(store, session_id, rng, rng.randint(1, 3), rng.randint(1, 8)))
    await _yield_n(rng.randint(0, 60))
    exchange.hang_up.set()

    await _bounded(producing)
    await _bounded(exchange.task)
    await _settle(mcp)

    assert mcp._runtime.open_listen_streams == {}


# ---------------------------------------------------------------------------
# Scenario 4: store errors during close
# ---------------------------------------------------------------------------


class _RaisesWhenCancelledStore(InMemorySessionStore):
    """A store whose wait_for_messages raises a store error when it is cancelled."""

    async def wait_for_messages(self, session_id: str, timeout_seconds: float) -> list[dict]:
        try:
            return await super().wait_for_messages(session_id, timeout_seconds)
        except asyncio.CancelledError as e:
            raise RuntimeError("store failed while cancelled") from e


class _FailingEnqueueStore(InMemorySessionStore):
    """A store whose enqueue_message always raises."""

    async def enqueue_message(self, session_id: str, message: dict) -> None:
        raise RuntimeError("enqueue failed")


class _FailingDeleteStore(InMemorySessionStore):
    """A store whose delete always raises."""

    async def delete(self, session_id: str) -> None:
        raise RuntimeError("delete failed")


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", _SEEDS)
async def test_store_stream_shutdown_survives_wait_error_while_cancelling(rng: random.Random) -> None:
    """A store wait that raises while shutdown cancels it does not stop the stream ending with the comment."""
    store = _RaisesWhenCancelledStore()
    mcp, app = _store_app(store, None)
    session_id = await _open_session(app)
    exchange = _Exchange(app, "GET", _get_headers(session_id), None, consumer_yields=rng.randint(0, 3))
    await _yield_n(rng.randint(0, 80))

    await _bounded(mcp.shutdown())
    await _bounded(exchange.task)
    await _settle(mcp)

    assert exchange.frames[-1] == _SHUTDOWN_COMMENT
    assert mcp._runtime.open_listen_streams == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", _SEEDS)
async def test_legacy_stream_flush_logs_failed_enqueue_and_ends(
    rng: random.Random, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store that rejects the leftover flush is logged per message and does not hang the stream."""
    monkeypatch.setattr(streams_module, "_QUEUE_MAX", 1000)
    caplog.set_level(logging.WARNING, logger="fastapi_mcp_router.router")
    store = _FailingEnqueueStore()
    mcp = MCPRouter(auth=AuthConfig(validator=accept_test_key), sessions=SessionConfig(store=store))
    count = rng.randint(3, 10)
    _Burst(mcp, random.Random(0), count)
    app = mount_mcp(mcp)
    session_id = await _open_session(app)
    exchange = _Exchange(
        app, "POST", _legacy_headers(session_id), _call_body("burst", 9), hang_up_after=1, consumer_yields=30
    )

    await _bounded(exchange.task)
    await _settle(mcp)

    failures = [r for r in caplog.records if "Failed to move undelivered message" in r.getMessage()]
    assert len(failures) >= 1
    assert mcp._runtime._tool_calls == set()


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", _SEEDS)
async def test_listen_stream_releases_slot_when_session_delete_fails(
    rng: random.Random, caplog: pytest.LogCaptureFixture
) -> None:
    """A listen stream whose session delete fails on close still gives back its stream slot."""
    caplog.set_level(logging.WARNING, logger="fastapi_mcp_router.router")
    mcp = MCPRouter(sessions=SessionConfig(store=_FailingDeleteStore()))
    meta = {
        "io.modelcontextprotocol/protocolVersion": _STATELESS_VERSION,
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    body: dict[str, object] = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "subscriptions/listen",
        "params": {"_meta": meta, "notifications": {"toolsListChanged": True}},
    }
    headers = {
        **_KEY,
        "MCP-Protocol-Version": _STATELESS_VERSION,
        "Mcp-Method": "subscriptions/listen",
        "Accept": "text/event-stream",
    }
    exchange = _Exchange(mount_mcp(mcp), "POST", headers, body, consumer_yields=rng.randint(0, 3))
    await exchange.wait_for(lambda: bool(exchange.chunks))
    await _yield_n(rng.randint(0, 20))

    if rng.choice(["disconnect", "shutdown"]) == "disconnect":
        exchange.hang_up.set()
    else:
        await _bounded(mcp.shutdown())
    await _bounded(exchange.task)
    await _settle(mcp)

    assert mcp._runtime.open_listen_streams == {}
    assert any("Failed to delete listen session" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# Scenario 6: blocked producers woken by close
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", _SEEDS)
async def test_request_stream_queues_nothing_after_drain_when_blocked_producers_wake_at_close(
    rng: random.Random, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A producer blocked on a full queue never lands a message behind ``drain`` once ``close`` ran."""
    monkeypatch.setattr(streams_module, "_QUEUE_MAX", rng.randint(1, 3))
    stream = streams_module._RequestStream()
    delivered: list[int] = []
    accepted: list[int] = []

    async def consume() -> None:
        async for frame in stream.frames():
            delivered.append(json.loads(frame.removeprefix("data: "))["n"])
            await _yield_n(rng.randint(1, 6))

    async def produce(producer: int) -> None:
        for index in range(rng.randint(2, 6)):
            number = producer * 100 + index
            await _yield_n(rng.randint(0, 3))
            if await stream.send({"n": number}):
                accepted.append(number)

    consumer = asyncio.ensure_future(consume())
    producers = [asyncio.ensure_future(produce(producer)) for producer in range(rng.randint(3, 6))]
    await _yield_n(rng.randint(0, 40))

    stream.close()
    drained = [message["n"] for message in stream.drain()]
    await _bounded(asyncio.gather(*producers))
    await _yield_n(5)
    consumer.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await consumer

    assert stream.drain() == []
    assert set(accepted) <= set(delivered) | set(drained)
