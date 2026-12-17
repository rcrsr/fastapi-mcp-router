"""Tests for the 2026-07-28 subscriptions/listen stream.

Covers capability advertisement, the acknowledgement frame, notification
delivery and filtering, shutdown and disconnect cleanup, session ownership,
request validation, and regressions on the legacy and stateless paths.
"""

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import AsyncGenerator, Callable, MutableMapping
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import httpx2
import pytest
from fastapi import FastAPI

from fastapi_mcp_router import (
    InMemorySessionStore,
    InMemoryTaskStore,
    MCPError,
    MCPRouter,
    SessionConfig,
    TaskConfig,
    TaskRecord,
    ToolContext,
)
from fastapi_mcp_router import tasks as tasks_module
from fastapi_mcp_router.session_store import Session
from fastapi_mcp_router.tasks import _TASK_TTL_MS, TaskStatus
from tests.conftest import asgi_client
from tests.store_doubles import EarlyWaitSessionStore, PushSessionStore, ScriptedWaitSessionStore

AUTH = {"X-API-Key": "test-key"}
VERSION = "2026-07-28"
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPS = "io.modelcontextprotocol/clientCapabilities"
META_SUBSCRIPTION_ID = "io.modelcontextprotocol/subscriptionId"
SSE_ACCEPT = "text/event-stream"
ACK_METHOD = "notifications/subscriptions/acknowledged"
TASKS_KEY = "io.modelcontextprotocol/tasks"
TASKS_METHOD = "notifications/tasks"
DECLARED_CAPS: dict[str, object] = {"extensions": {TASKS_KEY: {}}, "elicitation": {}}
NAME_SCHEMA: dict[str, object] = {"type": "object", "properties": {"name": {"type": "string"}}}
ANSWER = {"action": "accept", "content": {"name": "Ada"}}
CALLER = "sha256:" + hashlib.sha256(b"api_key:test-key").hexdigest()
WAIT_SECONDS = 5.0


@pytest.fixture(name="fast_poll", autouse=True)
def fast_poll_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fastapi_mcp_router.runtime_stateless._LISTEN_POLL_SECONDS", 0.01)


class _Stream:
    """A raw ASGI subscriptions/listen exchange collecting status, headers, and data frames."""

    def __init__(self) -> None:
        self.status = 0
        self.headers: dict[str, str] = {}
        self.frames: list[dict[str, object]] = []
        self.raw: list[str] = []
        self.disconnect = asyncio.Event()
        self.task: asyncio.Task[None] | None = None

    async def wait_frames(self, count: int) -> None:
        async def _until() -> None:
            while len(self.frames) < count:
                await asyncio.sleep(0.005)

        await asyncio.wait_for(_until(), timeout=WAIT_SECONDS)

    def is_done(self) -> bool:
        return self.task is not None and self.task.done()

    async def wait_done(self) -> None:
        assert self.task is not None
        await asyncio.wait_for(self.task, timeout=WAIT_SECONDS)


def _as_dict(value: object) -> dict[str, object]:
    """Narrow a decoded JSON object for nested assertions."""
    return cast(dict[str, object], value)


def _params(frame: dict[str, object]) -> dict[str, object]:
    """Return a frame's params object for nested assertions."""
    return _as_dict(frame["params"])


def _result(frame: dict[str, object]) -> dict[str, object]:
    """Return a frame's result object for nested assertions."""
    return _as_dict(frame["result"])


def _meta(caps: dict[str, object] | None = None) -> dict[str, object]:
    return {META_VERSION: VERSION, META_CAPS: {} if caps is None else caps}


def _headers(method: str, **extra: str) -> dict[str, str]:
    return {"MCP-Protocol-Version": VERSION, "Mcp-Method": method, **extra}


def _listen_body(
    notifications: object, request_id: object = 1, caps: dict[str, object] | None = None
) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "subscriptions/listen",
        "params": {"_meta": _meta(caps), "notifications": notifications},
    }


class _FailingListenStore(InMemorySessionStore):
    """An in-memory store whose create or update call can be made to raise."""

    def __init__(
        self,
        *,
        create_error: Exception | None = None,
        update_error: Exception | None = None,
        dequeue_error: Exception | None = None,
    ) -> None:
        super().__init__()
        self.dequeue_error = dequeue_error
        self.create_error = create_error
        self.update_error = update_error
        self.created_ids: list[str] = []

    async def create(
        self, protocol_version: str, client_info: dict[str, object], capabilities: dict[str, object]
    ) -> Session:
        if self.create_error is not None:
            raise self.create_error
        session = await super().create(protocol_version, client_info, capabilities)
        self.created_ids.append(session.session_id)
        return session

    async def dequeue_messages(self, session_id: str) -> list[dict[str, object]]:
        if self.dequeue_error is not None:
            raise self.dequeue_error
        return await super().dequeue_messages(session_id)

    async def update(self, session: Session) -> None:
        if self.update_error is not None:
            raise self.update_error
        await super().update(session)


def _build(
    *,
    store: bool = True,
    prompts: bool = False,
    completion: bool = False,
    custom_store: InMemorySessionStore | None = None,
    resources: bool = True,
    max_streams: int | None = 10,
    tasks: bool = False,
    gates: dict[str, asyncio.Event] | None = None,
    task_store: InMemoryTaskStore | None = None,
) -> tuple[MCPRouter, FastAPI, InMemorySessionStore | None]:
    session_store = custom_store if custom_store is not None else InMemorySessionStore() if store else None

    async def complete(ref: dict[str, object], argument: dict[str, object]) -> dict[str, object]:
        return {"values": ["a"]}

    mcp = MCPRouter(
        sessions=SessionConfig(store=session_store, max_listen_streams_per_caller=max_streams)
        if session_store is not None
        else None,
        completion_handler=complete if completion else None,
        tasks=TaskConfig(store=task_store) if tasks or task_store is not None else None,
    )

    @mcp.tool()
    async def echo(message: str) -> str:
        """Echo a message."""
        return message

    if tasks:
        task_gates = gates if gates is not None else {}

        @mcp.tool(task_support="optional")
        async def work(ctx: ToolContext, name: str) -> str:
            """Become a task, emit progress and a log, then wait for its gate."""
            await ctx.start_task()
            await ctx.report_progress(1, 2)
            await ctx.log("info", "working")
            await task_gates[name].wait()
            return f"done-{name}"

        @mcp.tool(task_support="optional")
        async def ask(ctx: ToolContext) -> str:
            """Become a task, then ask the client for a name."""
            await ctx.start_task()
            answer = await ctx.elicit("name?", NAME_SCHEMA, key="name")
            return f"hello-{answer['content']['name']}"

    if resources:

        @mcp.resource("docs://readme", name="readme")
        async def readme() -> str:
            return "hello"

    if prompts:

        @mcp.prompt()
        async def greet(who: str) -> list[dict[str, object]]:
            """Greet someone."""
            return [{"role": "user", "content": {"type": "text", "text": f"hi {who}"}}]

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    return mcp, app, session_store


async def _post_listen(
    app: FastAPI,
    notifications: object,
    headers: dict[str, str] | None = None,
    caps: dict[str, object] | None = None,
) -> httpx2.Response:
    async with asgi_client(app, headers=AUTH) as client:
        return await client.post(
            "/mcp",
            json=_listen_body(notifications, caps=caps),
            headers=headers if headers is not None else _headers("subscriptions/listen", Accept=SSE_ACCEPT),
        )


def _start_stream(app: FastAPI, body: dict[str, object]) -> _Stream:
    stream = _Stream()
    payload = json.dumps(body).encode()
    header_map = {**AUTH, **_headers("subscriptions/listen", Accept=SSE_ACCEPT), "content-type": "application/json"}
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/mcp",
        "raw_path": b"/mcp",
        "root_path": "",
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in header_map.items()],
        "server": ("test", 80),
        "client": ("127.0.0.1", 1234),
    }
    sent_request = False

    async def receive() -> dict[str, object]:
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await stream.disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: MutableMapping[str, object]) -> None:
        if message["type"] == "http.response.start":
            status = message["status"]
            raw_headers = message["headers"]
            assert isinstance(status, int)
            assert isinstance(raw_headers, list)
            stream.status = status
            stream.headers = {k.decode().lower(): v.decode() for k, v in raw_headers}
        chunk = message.get("body", b"")
        if message["type"] == "http.response.body" and isinstance(chunk, bytes):
            stream.raw.append(chunk.decode())
            stream.frames.extend(
                json.loads(part[len("data: ") :]) for part in chunk.decode().split("\n\n") if part.startswith("data: ")
            )

    stream.task = asyncio.ensure_future(app(scope, receive, send))
    return stream


@asynccontextmanager
async def _listening(
    mcp: MCPRouter, app: FastAPI, notifications: object, request_id: object = 1, caps: dict[str, object] | None = None
) -> AsyncGenerator[_Stream]:
    """Open a listen stream, wait for its ack, and end it via shutdown on exit."""
    stream = _start_stream(app, _listen_body(notifications, request_id, caps))
    try:
        await stream.wait_frames(1)
        yield stream
    finally:
        await mcp.shutdown()
        await stream.wait_done()


async def _settle() -> None:
    await asyncio.sleep(0.1)


async def _eventually(predicate: Callable[[], object]) -> None:
    async def _until() -> None:
        while not await _resolve(predicate):
            await asyncio.sleep(0.005)

    await asyncio.wait_for(_until(), timeout=WAIT_SECONDS)


async def _resolve(predicate: Callable[[], object]) -> object:
    result = predicate()
    if asyncio.iscoroutine(result):
        return await result
    return result


# --- discover and capability flags -------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_discover_advertises_list_changed_flags_with_a_store() -> None:
    _, app, _ = _build(prompts=True)

    async with asgi_client(app, headers=AUTH) as client:
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": _meta()}},
            headers=_headers("server/discover"),
        )

    capabilities = response.json()["result"]["capabilities"]
    assert capabilities["tools"] == {"listChanged": True}
    assert capabilities["prompts"] == {"listChanged": True}
    assert capabilities["resources"] == {"subscribe": True, "listChanged": True}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_without_a_store_discover_flags_are_unchanged_and_listen_is_404() -> None:
    _, app, _ = _build(store=False)

    async with asgi_client(app, headers=AUTH) as client:
        discover = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": _meta()}},
            headers=_headers("server/discover"),
        )
    listen = await _post_listen(app, {"toolsListChanged": True})

    capabilities = discover.json()["result"]["capabilities"]
    assert capabilities["tools"] == {}
    assert capabilities["resources"] == {}
    assert listen.status_code == 404
    assert listen.json()["error"]["code"] == -32601


# --- acknowledgement ----------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("request_id", [1, "b"])
async def test_first_frame_is_the_tagged_ack_for_int_and_string_ids(request_id: object) -> None:
    mcp, app, _ = _build()

    async with _listening(mcp, app, {"toolsListChanged": True}, request_id) as stream:
        ack = stream.frames[0]

    assert stream.status == 200
    assert ack["method"] == ACK_METHOD
    assert _params(ack)["notifications"] == {"toolsListChanged": True}
    assert _as_dict(_params(ack)["_meta"])[META_SUBSCRIPTION_ID] == request_id


@pytest.mark.integration
@pytest.mark.asyncio
async def test_ack_reports_only_the_honored_subset() -> None:
    mcp, app, _ = _build(prompts=False)
    requested = {"toolsListChanged": True, "promptsListChanged": True, "bogusKey": True}

    async with _listening(mcp, app, requested) as stream:
        ack = stream.frames[0]

    assert _params(ack)["notifications"] == {"toolsListChanged": True}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_empty_notifications_gives_an_empty_ack_and_the_stream_stays_open() -> None:
    mcp, app, store = _build()
    assert store is not None

    async with _listening(mcp, app, {}) as stream:
        await _settle()

        assert _params(stream.frames[0])["notifications"] == {}
        assert len(stream.frames) == 1
        assert not stream.is_done()
        assert len(await store.list_sessions()) == 1


# --- delivery and filtering ---------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_list_changed_right_after_the_ack_reaches_the_stream_tagged() -> None:
    mcp, app, _ = _build()

    async with _listening(mcp, app, {"toolsListChanged": True}) as stream:
        await mcp.notify_tools_list_changed()
        await stream.wait_frames(2)
        frame = stream.frames[1]

    assert frame["method"] == "notifications/tools/list_changed"
    assert _as_dict(_params(frame)["_meta"])[META_SUBSCRIPTION_ID] == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_streams_receive_only_the_notifications_they_filtered_for() -> None:
    mcp, app, _ = _build(prompts=True)

    async with (
        _listening(mcp, app, {"toolsListChanged": True}, 1) as tools_stream,
        _listening(
            mcp, app, {"resourcesListChanged": True, "resourceSubscriptions": ["docs://readme"]}, 2
        ) as res_stream,
    ):
        await mcp.notify_tools_list_changed()
        await mcp.notify_prompts_list_changed()
        await mcp.notify_resource_updated("docs://other")
        await mcp.notify_resource_updated("docs://readme")
        await mcp.notify_resources_list_changed()
        await tools_stream.wait_frames(2)
        await res_stream.wait_frames(3)
        await _settle()
        tools_methods = [f["method"] for f in tools_stream.frames[1:]]
        res_frames = res_stream.frames[1:]

    assert tools_methods == ["notifications/tools/list_changed"]
    assert {f["method"] for f in res_frames} == {
        "notifications/resources/updated",
        "notifications/resources/list_changed",
    }
    updated = [f for f in res_frames if f["method"] == "notifications/resources/updated"]
    assert [_params(f)["uri"] for f in updated] == ["docs://readme"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_progress_and_message_notifications_are_never_delivered() -> None:
    mcp, app, store = _build()
    assert store is not None

    async with _listening(mcp, app, {"toolsListChanged": True}) as stream:
        (listen_id,) = await store.list_sessions()
        await store.enqueue_message(listen_id, {"jsonrpc": "2.0", "method": "notifications/progress", "params": {}})
        await store.enqueue_message(listen_id, {"jsonrpc": "2.0", "method": "notifications/message", "params": {}})
        await mcp.notify_tools_list_changed()
        await stream.wait_frames(2)
        await _settle()
        methods = [f["method"] for f in stream.frames[1:]]

    assert methods == ["notifications/tools/list_changed"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_concurrent_streams_tag_only_their_own_id_and_legacy_copy_is_untagged() -> None:
    mcp, app, store = _build()
    assert store is not None
    legacy = await store.create(protocol_version="2025-11-25", client_info={}, capabilities={})

    async with (
        _listening(mcp, app, {"toolsListChanged": True}, 1) as first,
        _listening(mcp, app, {"toolsListChanged": True}, "b") as second,
    ):
        await mcp.notify_tools_list_changed()
        await first.wait_frames(2)
        await second.wait_frames(2)
        legacy_messages = await store.dequeue_messages(legacy.session_id)

    assert _as_dict(_params(first.frames[1])["_meta"])[META_SUBSCRIPTION_ID] == 1
    assert _as_dict(_params(second.frames[1])["_meta"])[META_SUBSCRIPTION_ID] == "b"
    assert len(legacy_messages) == 1
    assert legacy_messages[0]["method"] == "notifications/tools/list_changed"
    assert META_SUBSCRIPTION_ID not in json.dumps(legacy_messages[0])


# --- lifecycle ----------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_shutdown_emits_the_result_frame_ends_the_stream_and_removes_the_session() -> None:
    mcp, app, store = _build()
    assert store is not None
    stream = _start_stream(app, _listen_body({"toolsListChanged": True}, "b"))
    await stream.wait_frames(1)

    await mcp.shutdown()
    await stream.wait_done()
    await _eventually(lambda: _no_sessions(store))

    last = stream.frames[-1]
    assert last["id"] == "b"
    assert _result(last)["resultType"] == "complete"
    assert _as_dict(_result(last)["_meta"])[META_SUBSCRIPTION_ID] == "b"
    assert await store.list_sessions() == []


async def _no_sessions(store: InMemorySessionStore) -> bool:
    return not await store.list_sessions()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_client_disconnect_deletes_the_listen_session() -> None:
    mcp, app, store = _build()
    assert store is not None

    async with _listening(mcp, app, {"toolsListChanged": True}) as stream:
        assert len(await store.list_sessions()) == 1
        stream.disconnect.set()
        await stream.wait_done()
        await _eventually(lambda: _no_sessions(store))

    assert await store.list_sessions() == []


class _DeleteFailsStore(InMemorySessionStore):
    """A store whose delete always raises."""

    async def delete(self, session_id: str) -> None:
        raise ConnectionError("delete down")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_failed_listen_session_delete_is_logged_without_the_session_id(caplog: pytest.LogCaptureFixture) -> None:
    mcp, app, store = _build(custom_store=_DeleteFailsStore())
    assert store is not None

    async with _listening(mcp, app, {"toolsListChanged": True}) as stream:
        (listen_id,) = await store.list_sessions()
        stream.disconnect.set()
        await stream.wait_done()
        await _eventually(lambda: "Failed to delete listen session" in caplog.text)

    failures = [r for r in caplog.records if "Failed to delete listen session" in r.getMessage()]
    assert len(failures) == 1
    assert listen_id not in caplog.text


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stream_has_no_session_header_and_session_is_owned_by_the_caller() -> None:
    mcp, app, store = _build()
    assert store is not None

    async with _listening(mcp, app, {"toolsListChanged": True}) as stream:
        (listen_id,) = await store.list_sessions()
        session = await store.get(listen_id)

    assert "mcp-session-id" not in stream.headers
    assert session is not None
    assert session.owner == CALLER


# --- validation ---------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "notifications",
    [
        "not-an-object",
        {"toolsListChanged": "yes"},
        {"resourceSubscriptions": "docs://readme"},
        {"resourceSubscriptions": [1, 2]},
    ],
)
async def test_invalid_notifications_are_rejected_without_creating_a_session(notifications: object) -> None:
    _, app, store = _build()
    assert store is not None

    response = await _post_listen(app, notifications)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == -32602
    assert await store.list_sessions() == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_missing_sse_accept_is_rejected_without_creating_a_session() -> None:
    _, app, store = _build()
    assert store is not None

    response = await _post_listen(app, {"toolsListChanged": True}, _headers("subscriptions/listen"))

    assert response.status_code == 400
    assert response.json()["error"]["code"] == -32600
    assert await store.list_sessions() == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_exactly_100_resource_subscriptions_are_accepted() -> None:
    mcp, app, _ = _build()
    uris = [f"docs://item-{i}" for i in range(100)]

    async with _listening(mcp, app, {"resourceSubscriptions": uris}) as stream:
        ack = stream.frames[0]

    assert _as_dict(_params(ack)["notifications"])["resourceSubscriptions"] == uris


@pytest.mark.integration
@pytest.mark.asyncio
async def test_101_resource_subscriptions_are_rejected() -> None:
    _, app, store = _build()
    assert store is not None
    uris = [f"docs://item-{i}" for i in range(101)]

    response = await _post_listen(app, {"resourceSubscriptions": uris})

    assert response.status_code == 400
    assert response.json()["error"]["code"] == -32602
    assert await store.list_sessions() == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_oversized_listen_client_info_is_rejected_and_takes_no_slot() -> None:
    mcp, app, store = _build(max_streams=1)
    assert store is not None
    oversized = {**_meta(), "io.modelcontextprotocol/clientInfo": {"x": "A" * 16_385}}
    body = _listen_body({"toolsListChanged": True})
    cast(dict[str, object], body["params"])["_meta"] = oversized

    async with asgi_client(app, headers=AUTH) as client:
        rejected = await client.post("/mcp", json=body, headers=_headers("subscriptions/listen", Accept=SSE_ACCEPT))
    assert rejected.status_code == 400
    assert rejected.json()["error"]["code"] == -32602
    assert await store.list_sessions() == []

    async with _listening(mcp, app, {"toolsListChanged": True}) as stream:
        assert stream.frames[0]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_oversized_listen_client_info_at_the_stream_cap_returns_400_not_429() -> None:
    mcp, app, store = _build(max_streams=1)
    assert store is not None
    oversized = {**_meta(), "io.modelcontextprotocol/clientInfo": {"x": "A" * 16_385}}
    body = _listen_body({"toolsListChanged": True})
    cast(dict[str, object], body["params"])["_meta"] = oversized

    async with _listening(mcp, app, {"toolsListChanged": True}):
        async with asgi_client(app, headers=AUTH) as client:
            rejected = await client.post("/mcp", json=body, headers=_headers("subscriptions/listen", Accept=SSE_ACCEPT))

        assert rejected.status_code == 400
        assert rejected.json()["error"]["code"] == -32602
        assert len(await store.list_sessions()) == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_accepts_client_info_with_lone_surrogate() -> None:
    mcp, app, store = _build()
    assert store is not None
    body = _listen_body({"toolsListChanged": True})
    cast(dict[str, object], body["params"])["_meta"] = {
        **_meta(),
        "io.modelcontextprotocol/clientInfo": {"name": "\ud800"},
    }

    stream = _start_stream(app, body)
    try:
        await asyncio.wait_for(stream.wait_frames(1), timeout=5)
        assert stream.frames[0]["method"] == "notifications/subscriptions/acknowledged"
        assert "error" not in stream.frames[0]
        assert len(await store.list_sessions()) == 1
    finally:
        await mcp.shutdown()
        await asyncio.wait_for(stream.wait_done(), timeout=5)


# --- store failures ------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_store_create_mcp_error_returns_its_code_at_http_200_without_a_stream() -> None:
    # Wrong implementation: opening the SSE stream before create, or mapping store errors to -32603.
    store = _FailingListenStore(create_error=MCPError(-32000, "store unavailable"))
    _, app, _ = _build(custom_store=store)

    response = await _post_listen(app, {"toolsListChanged": True})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert "data: " not in response.text
    error = response.json()["error"]
    assert error["code"] == -32000
    assert error["message"] == "store unavailable"
    assert response.json()["id"] == 1
    assert await store.list_sessions() == []


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "code"),
    [
        (MCPError(-32000, "update rejected"), -32000),
        (RuntimeError("update failed"), -32603),
    ],
)
async def test_store_update_failure_rolls_back_the_created_session(error: Exception, code: int) -> None:
    # Wrong implementation: leaving the created session in the store when the follow-up update fails.
    store = _FailingListenStore(update_error=error)
    _, app, _ = _build(custom_store=store)

    response = await _post_listen(app, {"toolsListChanged": True})

    assert response.status_code == 200
    assert response.json()["error"]["code"] == code
    assert len(store.created_ids) == 1
    assert await store.get(store.created_ids[0]) is None
    assert await store.list_sessions() == []


# --- limits, validation, keepalive, and store errors ---------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_stream_over_the_per_caller_limit_returns_429() -> None:
    mcp, app, _ = _build(max_streams=1)
    async with _listening(mcp, app, {"toolsListChanged": True}):
        response = await _post_listen(app, {"toolsListChanged": True})

    assert response.status_code == 429
    assert response.json()["error"]["code"] == -32000


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_rejects_caller_past_per_caller_session_limit() -> None:
    store = InMemorySessionStore(max_sessions_per_caller=1)
    mcp, app, _ = _build(custom_store=store, max_streams=None)
    async with _listening(mcp, app, {"toolsListChanged": True}):
        response = await _post_listen(app, {"toolsListChanged": True})

        assert response.status_code == 200
        assert response.json()["error"]["code"] == -32000
        assert "for this caller" in response.json()["error"]["message"]
        assert len(await store.list_sessions()) == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_on_a_full_store_returns_32000_and_releases_the_slot() -> None:
    store = InMemorySessionStore(max_sessions=1)
    occupant = await store.create("2026-07-28", {}, {})
    mcp, app, _ = _build(custom_store=store, max_streams=1)

    response = await _post_listen(app, {"toolsListChanged": True})
    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32000
    await store.delete(occupant.session_id)

    second = _start_stream(app, _listen_body({"toolsListChanged": True}))
    await second.wait_frames(1)

    assert second.status == 200
    await mcp.shutdown()
    await second.wait_done()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_slot_is_freed_after_the_stream_ends() -> None:
    mcp, app, _ = _build(max_streams=1)
    first = _start_stream(app, _listen_body({"toolsListChanged": True}))
    await first.wait_frames(1)
    first.disconnect.set()
    await first.wait_done()

    second = _start_stream(app, _listen_body({"toolsListChanged": True}))
    await second.wait_frames(1)

    assert second.status == 200
    await mcp.shutdown()
    await second.wait_done()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("failing", ["create", "update"])
async def test_listen_slot_is_released_when_store_open_fails(failing: str) -> None:
    store = _FailingListenStore(**{f"{failing}_error": MCPError(-32000, "store down")})
    mcp, app, _ = _build(custom_store=store, max_streams=1)
    failed = await _post_listen(app, {"toolsListChanged": True})
    assert failed.json()["error"]["code"] == -32000
    setattr(store, f"{failing}_error", None)

    second = _start_stream(app, _listen_body({"toolsListChanged": True}))
    await second.wait_frames(1)

    assert second.status == 200
    await mcp.shutdown()
    await second.wait_done()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_slot_is_released_when_a_store_error_ends_the_stream() -> None:
    store = _FailingListenStore()
    mcp, app, _ = _build(custom_store=store, max_streams=1)
    store.dequeue_error = MCPError(-32000, "queue down")
    first = _start_stream(app, _listen_body({"toolsListChanged": True}))
    await first.wait_done()
    store.dequeue_error = None

    second = _start_stream(app, _listen_body({"toolsListChanged": True}))
    await second.wait_frames(1)

    assert second.status == 200
    await mcp.shutdown()
    await second.wait_done()


@pytest.mark.unit
def test_zero_listen_stream_limit_raises_value_error() -> None:
    with pytest.raises(ValueError, match="max_listen_streams_per_caller"):
        SessionConfig(store=InMemorySessionStore(), max_listen_streams_per_caller=0)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_list_changed_is_dropped_when_no_resources_are_registered() -> None:
    mcp, app, _ = _build(resources=False)
    async with _listening(mcp, app, {"resourcesListChanged": True, "toolsListChanged": True}) as stream:
        assert _params(stream.frames[0])["notifications"] == {"toolsListChanged": True}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_non_finite_request_id_is_rejected_with_400_before_a_session_is_created() -> None:
    _, app, store = _build()
    assert store is not None
    body = json.dumps(_listen_body({"toolsListChanged": True})).replace('"id": 1', '"id": NaN')

    async with asgi_client(app, headers=AUTH) as client:
        response = await client.post(
            "/mcp",
            content=body,
            headers={**_headers("subscriptions/listen", Accept=SSE_ACCEPT), "content-type": "application/json"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == -32600
    assert await store.list_sessions() == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_keepalive_comment_is_emitted_and_refreshes_last_activity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fastapi_mcp_router.runtime_stateless._LISTEN_KEEPALIVE_SECONDS", 0.05)
    mcp, app, store = _build()
    assert store is not None
    async with _listening(mcp, app, {"toolsListChanged": True}) as stream:
        session_id = (await store.list_sessions())[0]
        session = await store.get(session_id)
        assert session is not None
        before = session.last_activity

        await _eventually(lambda: any(": keepalive" in chunk for chunk in stream.raw))
        after = await store.get(session_id)

    assert after is not None
    assert after.last_activity > before


@pytest.mark.integration
@pytest.mark.asyncio
async def test_deleting_the_session_ends_the_stream_with_a_complete_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fastapi_mcp_router.runtime_stateless._LISTEN_KEEPALIVE_SECONDS", 0.05)
    _, app, store = _build()
    assert store is not None
    stream = _start_stream(app, _listen_body({"toolsListChanged": True}, "x"))
    await stream.wait_frames(1)

    await store.delete((await store.list_sessions())[0])
    await stream.wait_done()

    last = stream.frames[-1]
    assert last["id"] == "x"
    assert _result(last)["resultType"] == "complete"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (MCPError(-32000, "queue down"), {"code": -32000, "message": "queue down"}),
        (
            MCPError(-32000, "queue down", data={"shard": 3}),
            {"code": -32000, "message": "queue down", "data": {"shard": 3}},
        ),
        (ConnectionError("redis://secret-host:6379 refused"), {"code": -32603, "message": "Internal error"}),
    ],
)
async def test_store_error_mid_stream_ends_with_a_json_rpc_error_frame(error: Exception, expected: dict) -> None:
    store = _FailingListenStore()
    _, app, _ = _build(custom_store=store)
    store.dequeue_error = error
    stream = _start_stream(app, _listen_body({"toolsListChanged": True}, "e"))

    await stream.wait_done()

    last = stream.frames[-1]
    assert last["id"] == "e"
    assert last["error"] == expected
    assert not any("secret-host" in json.dumps(frame) for frame in stream.frames)


# --- completion and regressions -----------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_router_completion_handler_serves_completion_complete() -> None:
    _, app, _ = _build(prompts=True, completion=True)
    params = {
        "_meta": _meta(),
        "ref": {"type": "ref/prompt", "name": "greet"},
        "argument": {"name": "who", "value": ""},
    }

    async with asgi_client(app, headers=AUTH) as client:
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "completion/complete", "params": params},
            headers=_headers("completion/complete"),
        )

    assert response.status_code == 200
    assert response.json()["result"]["completion"]["values"] == ["a"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_legacy_2025_subscriptions_listen_is_method_not_found_at_http_200() -> None:
    _, app, _ = _build(store=False)

    async with asgi_client(app, headers=AUTH) as client:
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "subscriptions/listen", "params": {"notifications": {}}},
            headers={"MCP-Protocol-Version": "2025-11-25"},
        )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
async def test_legacy_2025_subscriptions_listen_with_an_initialized_session_is_method_not_found_at_http_200() -> None:
    # Wrong implementation: routing legacy-version listen to the stateless handler when a session exists.
    _, app, store = _build()
    assert store is not None

    async with asgi_client(app, headers=AUTH) as client:
        init = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-11-25", "clientInfo": {}, "capabilities": {}},
            },
        )
        sid = init.headers["Mcp-Session-Id"]
        response = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "subscriptions/listen",
                "params": {"notifications": {"toolsListChanged": True}},
            },
            headers={"MCP-Protocol-Version": "2025-11-25", "Mcp-Session-Id": sid},
        )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32601
    assert await store.list_sessions() == [sid]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateless_resources_subscribe_is_still_404() -> None:
    _, app, _ = _build()

    async with asgi_client(app, headers=AUTH) as client:
        response = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "resources/subscribe",
                "params": {"_meta": _meta(), "uri": "docs://readme"},
            },
            headers=_headers("resources/subscribe"),
        )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateless_get_is_still_405() -> None:
    _, app, _ = _build()

    async with asgi_client(app, headers=AUTH) as client:
        response = await client.get("/mcp", headers={"MCP-Protocol-Version": VERSION})

    assert response.status_code == 405


# --- task notifications -------------------------------------------------------


async def _task_rpc(
    client: httpx2.AsyncClient,
    method: str,
    params: dict[str, object],
    name: str,
    api_key: str = "test-key",
) -> httpx2.Response:
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": {**params, "_meta": _meta(DECLARED_CAPS)}}
    headers = {"MCP-Protocol-Version": VERSION, "Mcp-Method": method, "Mcp-Name": name, "X-API-Key": api_key}
    return await client.post("/mcp", json=body, headers=headers)


async def _create_task(
    client: httpx2.AsyncClient, tool: str, arguments: dict[str, object] | None = None, api_key: str = "test-key"
) -> str:
    response = await _task_rpc(client, "tools/call", {"name": tool, "arguments": arguments or {}}, tool, api_key)
    return response.json()["result"]["taskId"]


async def _get_task(client: httpx2.AsyncClient, task_id: str) -> dict[str, object]:
    return (await _task_rpc(client, "tasks/get", {"taskId": task_id}, task_id)).json()["result"]


async def _wait_for_status(client: httpx2.AsyncClient, task_id: str, status: str) -> None:
    async def _until() -> None:
        while (await _get_task(client, task_id))["status"] != status:
            await asyncio.sleep(0.005)

    await asyncio.wait_for(_until(), timeout=WAIT_SECONDS)


def _task_frames(stream: _Stream) -> list[dict[str, object]]:
    return [frame for frame in stream.frames if frame.get("method") == TASKS_METHOD]


def _statuses(stream: _Stream) -> list[object]:
    return [_params(frame)["status"] for frame in _task_frames(stream)]


def _ack_task_ids(stream: _Stream) -> object:
    return _as_dict(_params(stream.frames[0])["notifications"]).get("taskIds")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_listener_gets_ack_snapshot_and_live_completion() -> None:
    gates = {"a": asyncio.Event()}
    mcp, app, _ = _build(tasks=True, gates=gates)

    async with asgi_client(app, headers=AUTH) as client:
        task_id = await _create_task(client, "work", {"name": "a"})
        async with _listening(mcp, app, {"taskIds": [task_id]}, caps=DECLARED_CAPS) as stream:
            await stream.wait_frames(2)
            gates["a"].set()
            await stream.wait_frames(3)
            detail = await _get_task(client, task_id)

    assert _ack_task_ids(stream) == [task_id]
    assert _statuses(stream) == ["working", "completed"]
    expected = {key: value for key, value in detail.items() if key != "resultType"}
    assert _params(stream.frames[2]) == {**expected, "_meta": {META_SUBSCRIPTION_ID: 1}}
    for frame in stream.frames[:3]:
        assert _as_dict(_params(frame)["_meta"])[META_SUBSCRIPTION_ID] == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_listener_sees_the_input_round_trip_in_order() -> None:
    mcp, app, _ = _build(tasks=True)

    async with asgi_client(app, headers=AUTH) as client:
        task_id = await _create_task(client, "ask")
        await _wait_for_status(client, task_id, "input_required")
        async with _listening(mcp, app, {"taskIds": [task_id]}, caps=DECLARED_CAPS) as stream:
            await stream.wait_frames(2)
            await _task_rpc(client, "tasks/update", {"taskId": task_id, "inputResponses": {"name": ANSWER}}, task_id)
            await _eventually(lambda: "completed" in _statuses(stream))

    stamps = [str(_params(frame)["lastUpdatedAt"]) for frame in _task_frames(stream)]
    assert _statuses(stream) == ["input_required", "working", "completed"]
    assert "name" in _as_dict(_params(_task_frames(stream)[0])["inputRequests"])
    assert stamps == sorted(stamps)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_stream_carries_only_ack_and_task_notifications() -> None:
    gates = {"a": asyncio.Event()}
    mcp, app, _ = _build(tasks=True, gates=gates)

    async with asgi_client(app, headers=AUTH) as client:
        task_id = await _create_task(client, "work", {"name": "a"})
        async with _listening(mcp, app, {"taskIds": [task_id]}, caps=DECLARED_CAPS) as stream:
            await stream.wait_frames(2)
            gates["a"].set()
            await _eventually(lambda: "completed" in _statuses(stream))
            await _settle()

    notifications = [frame for frame in stream.frames if "result" not in frame]
    assert {frame["method"] for frame in notifications} == {ACK_METHOD, TASKS_METHOD}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_notification_reaches_only_the_streams_that_agreed_to_the_task() -> None:
    gates = {"a": asyncio.Event(), "b": asyncio.Event()}
    mcp, app, _ = _build(tasks=True, gates=gates)

    async with asgi_client(app, headers=AUTH) as client:
        task_id = await _create_task(client, "work", {"name": "a"})
        other_id = await _create_task(client, "work", {"name": "b"})
        async with (
            _listening(mcp, app, {"taskIds": [task_id]}, 1, DECLARED_CAPS) as stream_a,
            _listening(mcp, app, {"toolsListChanged": True}, 2) as stream_b,
            _listening(mcp, app, {"taskIds": [other_id]}, 3, DECLARED_CAPS) as stream_c,
        ):
            await stream_a.wait_frames(2)
            await stream_c.wait_frames(2)
            gates["a"].set()
            await _eventually(lambda: "completed" in _statuses(stream_a))
            await _settle()

    assert _statuses(stream_a) == ["working", "completed"]
    assert _task_frames(stream_b) == []
    assert _statuses(stream_c) == ["working"]
    assert {_params(frame)["taskId"] for frame in _task_frames(stream_c)} == {other_id}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_ack_lists_only_owned_task_ids_once() -> None:
    gates = {"a": asyncio.Event()}
    mcp, app, _ = _build(tasks=True, gates=gates)

    async with asgi_client(app, headers=AUTH) as client:
        task_id = await _create_task(client, "work", {"name": "a"})
        foreign_id = await _create_task(client, "work", {"name": "a"}, api_key="other-key")
        requested = ["unknown", foreign_id, task_id, task_id]
        async with _listening(mcp, app, {"taskIds": requested}, caps=DECLARED_CAPS) as stream:
            await stream.wait_frames(2)
            await _settle()

    assert _ack_task_ids(stream) == [task_id]
    assert [_params(frame)["taskId"] for frame in _task_frames(stream)] == [task_id]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_no_agreed_task_ids_means_no_key_in_ack_and_no_task_frame() -> None:
    mcp, app, _ = _build(tasks=True)

    async with _listening(mcp, app, {"taskIds": ["unknown"]}, caps=DECLARED_CAPS) as stream:
        await _settle()

    assert _ack_task_ids(stream) is None
    assert _task_frames(stream) == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_expired_task_id_is_omitted_from_the_ack(monkeypatch: pytest.MonkeyPatch) -> None:
    gates = {"a": asyncio.Event()}
    mcp, app, _ = _build(tasks=True, gates=gates)

    offset = {"s": 0.0}
    monkeypatch.setattr(tasks_module, "_utc_now", lambda: datetime.now(UTC) + timedelta(seconds=offset["s"]))

    async with asgi_client(app, headers=AUTH) as client:
        expired_id = await _create_task(client, "work", {"name": "a"})
        offset["s"] = 60.0
        task_id = await _create_task(client, "work", {"name": "a"})
        assert (await _get_task(client, expired_id))["status"] == "working"
        assert (await _get_task(client, task_id))["status"] == "working"
        offset["s"] = _TASK_TTL_MS / 1000
        requested = {"taskIds": [expired_id, task_id, task_id]}
        async with _listening(mcp, app, requested, caps=DECLARED_CAPS) as stream:
            await stream.wait_frames(2)
            await _settle()

    assert _ack_task_ids(stream) == [task_id]
    assert [_params(frame)["taskId"] for frame in _task_frames(stream)] == [task_id]
    assert _statuses(stream) == ["working"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_already_completed_task_yields_exactly_one_completed_snapshot() -> None:
    gates = {"a": asyncio.Event()}
    gates["a"].set()
    mcp, app, _ = _build(tasks=True, gates=gates)

    async with asgi_client(app, headers=AUTH) as client:
        task_id = await _create_task(client, "work", {"name": "a"})
        await _wait_for_status(client, task_id, "completed")
        async with _listening(mcp, app, {"taskIds": [task_id]}, caps=DECLARED_CAPS) as stream:
            await stream.wait_frames(2)
            await _settle()

    assert _ack_task_ids(stream) == [task_id]
    assert _statuses(stream) == ["completed"]


class _FlakyTerminalTaskStore(InMemoryTaskStore):
    """Loses the first terminal update, as a compare-and-set conflict would."""

    def __init__(self) -> None:
        super().__init__()
        self.refused = 0

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        if record.is_terminal and not self.refused:
            self.refused += 1
            return None
        return await super().update(record)


class _SuspendingGetTaskStore(InMemoryTaskStore):
    """Once armed, the next get reads the record, then suspends until released.

    Tests that arm it raise the watcher poll interval first, so no watcher read can take the suspension.
    """

    def __init__(self) -> None:
        super().__init__()
        self.armed = False
        self.suspended = asyncio.Event()
        self.release = asyncio.Event()

    async def get(self, task_id: str) -> TaskRecord | None:
        record = await super().get(task_id)
        if self.armed:
            self.armed = False
            self.suspended.set()
            await self.release.wait()
        return record


def _terminal_statuses(stream: _Stream) -> list[object]:
    return [status for status in _statuses(stream) if status in {"completed", "failed", "cancelled"}]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_failed_first_terminal_write_is_retried_and_notifies_exactly_once() -> None:
    gates = {"a": asyncio.Event()}
    store = _FlakyTerminalTaskStore()
    mcp, app, _ = _build(tasks=True, gates=gates, task_store=store)

    async with asgi_client(app, headers=AUTH) as client:
        task_id = await _create_task(client, "work", {"name": "a"})
        async with _listening(mcp, app, {"taskIds": [task_id]}, caps=DECLARED_CAPS) as stream:
            await stream.wait_frames(2)
            gates["a"].set()
            await _wait_for_status(client, task_id, "completed")
            await _settle()

    assert store.refused == 1
    assert _statuses(stream) == ["working", "completed"]


class _SuspendFirstTerminalTaskStore(InMemoryTaskStore):
    """Suspends the first terminal update before it applies, so a cancel can land inside it."""

    def __init__(self) -> None:
        super().__init__()
        self.suspended = asyncio.Event()
        self.release = asyncio.Event()
        self._seen = False

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        if record.is_terminal and not self._seen:
            self._seen = True
            self.suspended.set()
            await self.release.wait()
        return await super().update(record)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_cancel_landing_inside_the_handlers_completed_write_notifies_one_cancelled_status() -> None:
    gates = {"a": asyncio.Event()}
    store = _SuspendFirstTerminalTaskStore()
    mcp, app, _ = _build(tasks=True, gates=gates, task_store=store)

    async with asgi_client(app, headers=AUTH) as client:
        task_id = await _create_task(client, "work", {"name": "a"})
        async with _listening(mcp, app, {"taskIds": [task_id]}, caps=DECLARED_CAPS) as stream:
            await stream.wait_frames(2)
            gates["a"].set()
            await asyncio.wait_for(store.suspended.wait(), timeout=WAIT_SECONDS)
            await _task_rpc(client, "tasks/cancel", {"taskId": task_id}, task_id)
            store.release.set()
            await _settle()
            final = (await _get_task(client, task_id))["status"]

    assert final == "cancelled"
    assert _terminal_statuses(stream) == ["cancelled"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_change_made_while_ownership_is_being_read_is_not_missed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 3600)
    gates = {"a": asyncio.Event()}
    store = _SuspendingGetTaskStore()
    mcp, app, _ = _build(tasks=True, gates=gates, task_store=store)

    async with asgi_client(app, headers=AUTH) as client:
        task_id = await _create_task(client, "work", {"name": "a"})
        store.armed = True
        stream = _start_stream(app, _listen_body({"taskIds": [task_id]}, 1, DECLARED_CAPS))
        await asyncio.wait_for(store.suspended.wait(), timeout=WAIT_SECONDS)
        gates["a"].set()
        await _wait_for_status(client, task_id, "completed")
        store.release.set()
        await stream.wait_frames(2)
        await _settle()
        await mcp.shutdown()
        await stream.wait_done()

    assert _ack_task_ids(stream) == [task_id]
    assert _statuses(stream) == ["completed"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_expired_task_cancels_its_runner_without_a_notification(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tasks_module, "_TASK_WATCH_POLL_SECONDS", 0.01)
    gate = asyncio.Event()
    handler_cancelled = asyncio.Event()
    mcp, app, _ = _build(tasks=True)

    @mcp.tool(task_support="optional")
    async def linger(ctx: ToolContext) -> str:
        """Become a task and wait until cancelled."""
        await ctx.start_task()
        try:
            await gate.wait()
        except asyncio.CancelledError:
            handler_cancelled.set()
            raise
        return "done"

    offset = {"s": 0.0}
    monkeypatch.setattr(tasks_module, "_utc_now", lambda: datetime.now(UTC) + timedelta(seconds=offset["s"]))

    async with asgi_client(app, headers=AUTH) as client:
        task_id = await _create_task(client, "linger")
        async with _listening(mcp, app, {"taskIds": [task_id]}, caps=DECLARED_CAPS) as stream:
            await stream.wait_frames(2)
            offset["s"] = _TASK_TTL_MS / 1000
            await asyncio.wait_for(handler_cancelled.wait(), timeout=WAIT_SECONDS)
            response = await _task_rpc(client, "tasks/get", {"taskId": task_id}, task_id)
            await _settle()

    assert response.json()["error"]["code"] == -32602
    assert _statuses(stream) == ["working"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_full_task_feed_drops_old_non_terminal_updates_so_the_terminal_one_survives(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("fastapi_mcp_router.streams._QUEUE_MAX", 1)
    monkeypatch.setattr("fastapi_mcp_router.runtime_stateless._LISTEN_POLL_SECONDS", 0.3)
    mcp, app, _ = _build(tasks=True)

    async with asgi_client(app, headers=AUTH) as client:
        task_id = await _create_task(client, "ask")
        await _wait_for_status(client, task_id, "input_required")
        async with _listening(mcp, app, {"taskIds": [task_id]}, caps=DECLARED_CAPS) as stream:
            await stream.wait_frames(2)
            await _task_rpc(client, "tasks/update", {"taskId": task_id, "inputResponses": {"name": ANSWER}}, task_id)
            await _eventually(lambda: "completed" in _statuses(stream))

    assert _statuses(stream)[-1] == "completed"


def _task_record(task_id: str, status: TaskStatus, **fields: Any) -> TaskRecord:
    now = datetime.now(UTC)
    expires_at = now + timedelta(seconds=60)
    return TaskRecord(
        task_id=task_id, owner="a", status=status, created_at=now, last_updated_at=now, expires_at=expires_at, **fields
    )


@pytest.mark.unit
def test_feed_full_of_terminal_updates_drops_a_new_non_terminal_one(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """One stream's feed spans tasks: another task's progress never displaces a terminal status."""
    monkeypatch.setattr("fastapi_mcp_router.streams._QUEUE_MAX", 1)
    mcp, _, _ = _build(tasks=True)
    feed: list[dict] = []
    mcp._runtime.task_feeds = {"finished-task": [feed], "running-task": [feed]}

    with caplog.at_level(logging.WARNING, logger="fastapi_mcp_router.router"):
        mcp._runtime._on_task_change(_task_record("finished-task", "completed", result={"content": []}))
        mcp._runtime._on_task_change(_task_record("running-task", "input_required"))

    assert [message["params"]["taskId"] for message in feed] == ["finished-task"]
    assert len(caplog.records) == 1
    assert "running-task" not in caplog.text


@pytest.mark.unit
def test_full_feed_sheds_its_oldest_update_and_never_a_terminal_status(monkeypatch: pytest.MonkeyPatch) -> None:
    """A full feed drops its oldest non-terminal update, and grows rather than lose a terminal one."""
    monkeypatch.setattr("fastapi_mcp_router.streams._QUEUE_MAX", 2)
    mcp, _, _ = _build(tasks=True)
    feed: list[dict] = []
    mcp._runtime.task_feeds = {task_id: [feed] for task_id in ("a", "b", "c", "d")}

    mcp._runtime._on_task_change(_task_record("a", "completed", result={"content": []}))
    mcp._runtime._on_task_change(_task_record("b", "input_required"))
    mcp._runtime._on_task_change(_task_record("c", "cancelled"))
    after_shedding = [message["params"]["taskId"] for message in feed]
    mcp._runtime._on_task_change(_task_record("d", "cancelled"))

    assert after_shedding == ["a", "c"]
    assert [message["params"]["taskId"] for message in feed] == ["a", "c", "d"]


class _NaNErrorTaskStore(InMemoryTaskStore):
    """Returns failed records whose error JSON cannot carry, as a faulty custom store could."""

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        if record.status == "failed":
            record = replace(record, error={"code": -32602, "message": "bad", "data": {"x": float("nan")}})
        return await super().update(record)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_status_that_is_not_strict_json_is_skipped_and_the_stream_continues(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A stored status JSON cannot carry loses that notification only, not the stream or other tasks."""
    gates = {"a": asyncio.Event()}
    mcp, app, _ = _build(tasks=True, gates=gates, task_store=_NaNErrorTaskStore())
    fail = asyncio.Event()

    @mcp.tool(task_support="optional")
    async def broken(ctx: ToolContext) -> str:
        """Become a task, then fail."""
        await ctx.start_task()
        await fail.wait()
        raise MCPError(code=-32602, message="bad")

    async with asgi_client(app, headers=AUTH) as client:
        broken_id = await _create_task(client, "broken")
        work_id = await _create_task(client, "work", {"name": "a"})
        async with _listening(mcp, app, {"taskIds": [broken_id, work_id]}, caps=DECLARED_CAPS) as stream:
            await stream.wait_frames(3)
            fail.set()
            await _eventually(lambda: "not serializable" in caplog.text)
            gates["a"].set()
            await _eventually(lambda: "completed" in _statuses(stream))

    updates = [(_params(f)["taskId"], _params(f)["status"]) for f in _task_frames(stream)]
    assert updates == [(broken_id, "working"), (work_id, "working"), (work_id, "completed")]
    assert all(broken_id not in r.getMessage() for r in caplog.records if r.name == "fastapi_mcp_router.router")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_undeclared_extension_is_a_400_missing_capability_error() -> None:
    _, app, store = _build(tasks=True)
    assert store is not None

    response = await _post_listen(app, {"taskIds": ["x"]})

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == -32021
    assert error["data"]["requiredCapabilities"] == {"extensions": {TASKS_KEY: {}}}
    assert await store.list_sessions() == []


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("task_ids", ["abc", {"a": 1}, [1], ["a", 2], None])
async def test_malformed_task_ids_are_invalid_params(task_ids: object) -> None:
    _, app, store = _build(tasks=True)
    assert store is not None

    response = await _post_listen(app, {"taskIds": task_ids}, caps=DECLARED_CAPS)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == -32602
    assert await store.list_sessions() == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_101_task_ids_are_rejected() -> None:
    _, app, store = _build(tasks=True)
    assert store is not None

    response = await _post_listen(app, {"taskIds": [f"t-{i}" for i in range(101)]}, caps=DECLARED_CAPS)

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == -32602
    assert error["message"] == "Subscription limit exceeded (max 100)"
    assert await store.list_sessions() == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_exactly_100_task_ids_are_accepted() -> None:
    mcp, app, _ = _build(tasks=True)

    async with _listening(mcp, app, {"taskIds": [f"t-{i}" for i in range(100)]}, caps=DECLARED_CAPS) as stream:
        ack = stream.frames[0]

    assert ack["method"] == ACK_METHOD
    assert _ack_task_ids(stream) is None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_empty_task_ids_with_the_declaration_are_accepted() -> None:
    mcp, app, _ = _build(tasks=True)

    async with _listening(mcp, app, {"taskIds": []}, caps=DECLARED_CAPS) as stream:
        await _settle()

    assert stream.status == 200
    assert _ack_task_ids(stream) is None
    assert [frame["method"] for frame in stream.frames if "result" not in frame] == [ACK_METHOD]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_ids_are_ignored_when_tasks_are_disabled() -> None:
    mcp, app, _ = _build()

    async with _listening(mcp, app, {"taskIds": ["x"], "toolsListChanged": True}) as stream:
        await _settle()

    assert stream.status == 200
    assert _ack_task_ids(stream) is None
    assert [frame["method"] for frame in stream.frames if "result" not in frame] == [ACK_METHOD]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_disconnected_stream_unsubscribes_without_disturbing_another(caplog: pytest.LogCaptureFixture) -> None:
    gates = {"a": asyncio.Event()}
    mcp, app, _ = _build(tasks=True, gates=gates)

    async with asgi_client(app, headers=AUTH) as client:
        task_id = await _create_task(client, "work", {"name": "a"})
        async with (
            _listening(mcp, app, {"taskIds": [task_id]}, 1, DECLARED_CAPS) as stream_a,
            _listening(mcp, app, {"taskIds": [task_id]}, 2, DECLARED_CAPS) as stream_b,
        ):
            await stream_b.wait_frames(2)
            stream_a.disconnect.set()
            await stream_a.wait_done()
            with caplog.at_level("WARNING", logger="fastapi_mcp_router"):
                gates["a"].set()
                await _eventually(lambda: "completed" in _statuses(stream_b))
                await _settle()
            warnings = [record for record in caplog.records if record.levelname in {"WARNING", "ERROR"}]

    assert _statuses(stream_b).count("completed") == 1
    assert warnings == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_feeds_are_released_for_unknown_ids_at_once_and_for_the_rest_on_disconnect() -> None:
    gates = {"a": asyncio.Event()}
    mcp, app, _ = _build(tasks=True, gates=gates)

    async with asgi_client(app, headers=AUTH) as client:
        task_id = await _create_task(client, "work", {"name": "a"})
        async with _listening(mcp, app, {"taskIds": [task_id, "unknown"]}, caps=DECLARED_CAPS) as stream:
            assert set(mcp._runtime.task_feeds) == {task_id}
            stream.disconnect.set()
            await stream.wait_done()
            assert mcp._runtime.task_feeds == {}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_task_feeds_are_released_when_the_stream_fails_to_open() -> None:
    store = _FailingListenStore(create_error=MCPError(-32000, "store unavailable"))
    mcp, app, _ = _build(tasks=True, custom_store=store)

    response = await _post_listen(app, {"taskIds": ["t-1"]}, caps=DECLARED_CAPS)

    assert response.json()["error"]["code"] == -32000
    assert mcp._runtime.task_feeds == {}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resource_subscriptions_are_not_honored_by_a_router_without_resources() -> None:
    mcp, app, _ = _build(resources=False)

    async with _listening(mcp, app, {"resourceSubscriptions": ["docs://readme"]}) as stream:
        pass

    assert _params(stream.frames[0])["notifications"] == {}


# --- shared session store across routers (multi-worker) ----------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_notify_on_one_router_reaches_listen_stream_on_another_sharing_the_store() -> None:
    shared = InMemorySessionStore()
    listening_mcp, listening_app, _ = _build(custom_store=shared)
    notifying_mcp, _, _ = _build(custom_store=shared)

    async with _listening(listening_mcp, listening_app, {"toolsListChanged": True}) as stream:
        await notifying_mcp.notify_tools_list_changed()
        await stream.wait_frames(2)

    assert stream.frames[1]["method"] == "notifications/tools/list_changed"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_oversized_resource_uri_is_rejected_without_echo() -> None:
    _, app, store = _build()
    assert store is not None

    response = await _post_listen(app, {"resourceSubscriptions": ["file:///" + "Z" * 3000]})

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == -32602
    assert "ZZZZZZZZ" not in response.text
    assert await store.list_sessions() == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_stream_wakes_on_store_push_without_dequeue_polling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fastapi_mcp_router.runtime_stateless._LISTEN_POLL_SECONDS", 30.0)
    store = PushSessionStore()
    mcp, app, _ = _build(custom_store=store)

    async with _listening(mcp, app, {"toolsListChanged": True}) as stream:
        await asyncio.sleep(0.05)
        await mcp.notify_tools_list_changed()
        await asyncio.wait_for(stream.wait_frames(2), timeout=5.0)
        monkeypatch.setattr("fastapi_mcp_router.runtime_stateless._LISTEN_POLL_SECONDS", 0.01)
        for session_id in await store.list_sessions():
            store.wake(session_id).set()

    assert stream.frames[1]["method"] == "notifications/tools/list_changed"
    assert store.waits >= 1
    assert store.dequeues == 0


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_stream_waits_about_once_per_tick_when_wait_returns_early(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("fastapi_mcp_router.runtime_stateless._LISTEN_POLL_SECONDS", 0.05)
    store = EarlyWaitSessionStore(None)
    mcp, app, _ = _build(custom_store=store)

    async with _listening(mcp, app, {"toolsListChanged": True}):
        started = time.monotonic()
        waits_before = store.waits
        await asyncio.sleep(0.5)
        elapsed_ticks = (time.monotonic() - started) / 0.05
        waits = store.waits - waits_before

    assert elapsed_ticks // 2 <= waits <= elapsed_ticks + 3


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (MCPError(-32000, "wait down"), {"code": -32000, "message": "wait down"}),
        (ConnectionError("redis://secret-host refused"), {"code": -32603, "message": "Internal error"}),
    ],
)
async def test_listen_stream_ends_with_error_frame_when_wait_raises(
    monkeypatch: pytest.MonkeyPatch, error: Exception, expected: dict[str, object]
) -> None:
    cap = 4
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_MAX_STORE_FAILURES", cap)
    monkeypatch.setattr("fastapi_mcp_router.runtime_stateless._LISTEN_POLL_SECONDS", 0.05)
    store = EarlyWaitSessionStore(error)
    _mcp, app, _ = _build(custom_store=store)
    started = time.monotonic()
    stream = _start_stream(app, _listen_body({"toolsListChanged": True}))

    await stream.wait_done()

    elapsed = time.monotonic() - started
    assert store.waits == cap
    assert elapsed >= (cap - 2) * 0.05
    assert stream.frames[-1]["error"] == expected
    assert "secret-host" not in json.dumps(stream.frames)


class _ScriptedGetStore(InMemorySessionStore):
    """A store whose get raises while armed: a number of times, or always when `forever`; `ok_gets` counts successes."""

    def __init__(self) -> None:
        super().__init__()
        self.get_failures = 0
        self.forever = False
        self.ok_gets = 0

    async def get(self, session_id: str) -> Session | None:
        if self.forever or self.get_failures > 0:
            self.get_failures -= 1
            raise ConnectionError("get down")
        self.ok_gets += 1
        return await super().get(session_id)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_stream_survives_one_wait_failure_and_delivers_later(caplog: pytest.LogCaptureFixture) -> None:
    store = ScriptedWaitSessionStore([True])
    mcp, app, _ = _build(custom_store=store)

    with caplog.at_level("WARNING", logger="fastapi_mcp_router.router"):
        async with _listening(mcp, app, {"toolsListChanged": True}) as stream:
            await _eventually(lambda: store.waits >= 2)
            await mcp.notify_tools_list_changed()
            await stream.wait_frames(2)

    assert "error" not in stream.frames[1]
    assert stream.frames[1]["method"] == "notifications/tools/list_changed"
    assert len([r for r in caplog.records if "wait_for_messages failed" in r.getMessage()]) == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_stream_resets_wait_failure_count_after_success(monkeypatch: pytest.MonkeyPatch) -> None:
    cap = 4
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_MAX_STORE_FAILURES", cap)
    store = ScriptedWaitSessionStore([True] * (cap - 1) + [False] + [True] * (cap - 1))
    mcp, app, _ = _build(custom_store=store)

    async with _listening(mcp, app, {"toolsListChanged": True}) as stream:
        await _eventually(lambda: store.waits >= 2 * cap)
        await mcp.notify_tools_list_changed()
        await stream.wait_frames(2)

    assert stream.frames[1]["method"] == "notifications/tools/list_changed"
    assert all("error" not in frame for frame in stream.frames)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_stream_wait_failure_cap_reuses_store_failure_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_MAX_STORE_FAILURES", 2)
    store = EarlyWaitSessionStore(ConnectionError("wait down"))
    _mcp, app, _ = _build(custom_store=store)
    stream = _start_stream(app, _listen_body({"toolsListChanged": True}))

    await stream.wait_done()

    assert store.waits == 2
    assert stream.frames[-1]["error"] == {"code": -32603, "message": "Internal error"}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_keepalive_survives_one_refresh_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fastapi_mcp_router.runtime_stateless._LISTEN_KEEPALIVE_SECONDS", 0.05)
    store = _ScriptedGetStore()
    mcp, app, _ = _build(custom_store=store)

    async with _listening(mcp, app, {"toolsListChanged": True}) as stream:
        store.get_failures = 1
        await _eventually(lambda: store.get_failures == 0)
        ok = store.ok_gets
        await _eventually(lambda: store.ok_gets > ok)

    assert all("error" not in frame for frame in stream.frames)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_listen_keepalive_ends_stream_with_error_frame_when_refresh_always_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_MAX_STORE_FAILURES", 2)
    monkeypatch.setattr("fastapi_mcp_router.runtime_stateless._LISTEN_KEEPALIVE_SECONDS", 0.05)
    store = _ScriptedGetStore()
    _mcp, app, _ = _build(custom_store=store)
    stream = _start_stream(app, _listen_body({"toolsListChanged": True}))
    await stream.wait_frames(1)
    store.forever = True

    await stream.wait_done()

    assert stream.frames[-1]["error"] == {"code": -32603, "message": "Internal error"}
