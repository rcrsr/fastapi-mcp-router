"""Tests for the 2026-07-28 subscriptions/listen stream.

Covers capability advertisement, the acknowledgement frame, notification
delivery and filtering, shutdown and disconnect cleanup, session ownership,
request validation, and regressions on the legacy and stateless paths.
"""

import asyncio
import hashlib
import json
from collections.abc import AsyncGenerator, Callable, MutableMapping
from contextlib import asynccontextmanager
from typing import cast

import httpx
import pytest
from fastapi import FastAPI

from fastapi_mcp_router import InMemorySessionStore, MCPError, MCPRouter
from fastapi_mcp_router.session import Session

AUTH = {"X-API-Key": "test-key"}
VERSION = "2026-07-28"
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPS = "io.modelcontextprotocol/clientCapabilities"
META_SUBSCRIPTION_ID = "io.modelcontextprotocol/subscriptionId"
SSE_ACCEPT = "text/event-stream"
ACK_METHOD = "notifications/subscriptions/acknowledged"
CALLER = "sha256:" + hashlib.sha256(b"api_key:test-key").hexdigest()
WAIT_SECONDS = 5.0


@pytest.fixture(name="fast_poll", autouse=True)
def fast_poll_fixture(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("fastapi_mcp_router.router._LISTEN_POLL_SECONDS", 0.01)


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


def _meta() -> dict[str, object]:
    return {META_VERSION: VERSION, META_CAPS: {}}


def _headers(method: str, **extra: str) -> dict[str, str]:
    return {"MCP-Protocol-Version": VERSION, "Mcp-Method": method, **extra}


def _listen_body(notifications: object, request_id: object = 1) -> dict[str, object]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "subscriptions/listen",
        "params": {"_meta": _meta(), "notifications": notifications},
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
) -> tuple[MCPRouter, FastAPI, InMemorySessionStore | None]:
    session_store = custom_store if custom_store is not None else InMemorySessionStore() if store else None

    async def complete(ref: dict[str, object], argument: dict[str, object]) -> dict[str, object]:
        return {"values": ["a"]}

    mcp = MCPRouter(
        session_store=session_store,
        completion_handler=complete if completion else None,
        max_listen_streams_per_caller=max_streams,
    )

    @mcp.tool()
    async def echo(message: str) -> str:
        """Echo a message."""
        return message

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


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test", headers=AUTH)


async def _post_listen(app: FastAPI, notifications: object, headers: dict[str, str] | None = None) -> httpx.Response:
    async with _client(app) as client:
        return await client.post(
            "/mcp",
            json=_listen_body(notifications),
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
    mcp: MCPRouter, app: FastAPI, notifications: object, request_id: object = 1
) -> AsyncGenerator[_Stream]:
    """Open a listen stream, wait for its ack, and end it via shutdown on exit."""
    stream = _start_stream(app, _listen_body(notifications, request_id))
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

    async with _client(app) as client:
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

    async with _client(app) as client:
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

    assert response.status_code == 200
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

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32602
    assert await store.list_sessions() == []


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
        MCPRouter(max_listen_streams_per_caller=0)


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

    async with _client(app) as client:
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
    monkeypatch.setattr("fastapi_mcp_router.router._LISTEN_KEEPALIVE_SECONDS", 0.05)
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
    monkeypatch.setattr("fastapi_mcp_router.router._LISTEN_KEEPALIVE_SECONDS", 0.05)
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
async def test_store_error_mid_stream_ends_with_a_json_rpc_error_frame() -> None:
    store = _FailingListenStore()
    _, app, _ = _build(custom_store=store)
    store.dequeue_error = MCPError(-32000, "queue down")
    stream = _start_stream(app, _listen_body({"toolsListChanged": True}, "e"))

    await stream.wait_done()

    last = stream.frames[-1]
    assert last["id"] == "e"
    assert last["error"] == {"code": -32000, "message": "queue down"}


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

    async with _client(app) as client:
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

    async with _client(app) as client:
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

    async with _client(app) as client:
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

    async with _client(app) as client:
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

    async with _client(app) as client:
        response = await client.get("/mcp", headers={"MCP-Protocol-Version": VERSION})

    assert response.status_code == 405
