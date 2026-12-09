"""Tests for the granted_scopes configuration and tool scope declarations."""

import contextlib
import json
import logging
from collections.abc import Callable, Generator, Iterable
from typing import cast

import httpx2
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from fastapi_mcp_router import (
    InMemorySessionStore,
    MCPRouter,
    MCPToolRegistry,
    ScopeReader,
    create_mcp_router,
)
from fastapi_mcp_router.router import _McpRuntime


async def _allow_all(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
    """Accept every request."""
    return True


def _read_scopes(request: object) -> list[str]:
    """Return a fixed scope list."""
    return ["x"]


@pytest.mark.unit
def test_create_router_rejects_granted_scopes_without_auth_validator() -> None:
    """granted_scopes without auth_validator raises ValueError."""
    with pytest.raises(ValueError, match="auth_validator"):
        create_mcp_router(MCPToolRegistry(), granted_scopes=_read_scopes)


@pytest.mark.unit
def test_create_router_rejects_non_callable_granted_scopes() -> None:
    """A non-callable granted_scopes raises ValueError."""
    with pytest.raises(ValueError, match="callable"):
        create_mcp_router(MCPToolRegistry(), auth_validator=_allow_all, granted_scopes=["x"])  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_create_router_rejects_scoped_tool_without_granted_scopes() -> None:
    """A registry tool declaring scopes with no granted_scopes raises ValueError."""
    registry = MCPToolRegistry()

    @registry.tool(scopes=["x"])
    async def scoped() -> str:
        """Scoped tool."""
        return "ok"

    with pytest.raises(ValueError, match="granted_scopes"):
        create_mcp_router(registry, auth_validator=_allow_all)


@pytest.mark.unit
def test_create_router_accepts_scoped_tool_with_granted_scopes() -> None:
    """A scoped tool builds when granted_scopes is given."""
    registry = MCPToolRegistry()

    @registry.tool(scopes=["x"])
    async def scoped() -> str:
        """Scoped tool."""
        return "ok"

    create_mcp_router(registry, auth_validator=_allow_all, granted_scopes=_read_scopes)


@pytest.mark.unit
def test_mcp_router_rejects_granted_scopes_without_auth_validator() -> None:
    """MCPRouter rejects granted_scopes without auth_validator."""
    with pytest.raises(ValueError, match="auth_validator"):
        MCPRouter(granted_scopes=_read_scopes)


@pytest.mark.unit
def test_mcp_router_tool_rejects_scopes_without_granted_scopes() -> None:
    """MCPRouter.tool(scopes=...) raises ValueError when granted_scopes is not set."""
    mcp = MCPRouter(auth_validator=_allow_all)

    with pytest.raises(ValueError, match="granted_scopes"):

        @mcp.tool(scopes=["x"])
        async def scoped() -> str:
            """Scoped tool."""
            return "ok"


@pytest.mark.unit
def test_mcp_router_tool_accepts_scopes_with_granted_scopes() -> None:
    """MCPRouter.tool(scopes=...) registers when granted_scopes is set."""
    mcp = MCPRouter(auth_validator=_allow_all, granted_scopes=_read_scopes)

    @mcp.tool(scopes=["x"])
    async def scoped() -> str:
        """Scoped tool."""
        return "ok"

    assert scoped is not None


@pytest.mark.unit
def test_create_router_builds_quickstart_without_scope_argument() -> None:
    """A router built without granted_scopes still builds."""
    registry = MCPToolRegistry()

    @registry.tool()
    async def plain() -> str:
        """Plain tool."""
        return "ok"

    assert create_mcp_router(registry) is not None
    assert MCPRouter() is not None


_STATELESS = "2026-07-28"
_META_VERSION = "io.modelcontextprotocol/protocolVersion"
_META_CAPS = "io.modelcontextprotocol/clientCapabilities"
_BEARER = {"Authorization": "Bearer tok"}
_PRM: dict[str, object] = {
    "resource": "https://api.example.com/mcp",
    "authorization_servers": ["https://auth.example.com"],
}

_JSON = "application/json"
_SSE = "text/event-stream, application/json"
_MODES = [
    pytest.param("2025-06-18", False, _JSON, id="legacy_json_no_store"),
    pytest.param("2025-06-18", True, _JSON, id="legacy_json_store"),
    pytest.param("2025-06-18", False, _SSE, id="legacy_sse_no_store"),
    pytest.param("2025-06-18", True, _SSE, id="legacy_sse_store"),
    pytest.param(_STATELESS, False, _JSON, id="stateless_json"),
    pytest.param(_STATELESS, False, _SSE, id="stateless_sse"),
]


class _Harness:
    """A real router with a scoped tool, an unscoped tool, and call recorders."""

    def __init__(
        self,
        *,
        store: bool = False,
        metadata: bool = False,
        reader: ScopeReader | None = None,
        tool_filter: Callable[[Request], list[str] | None] | None = None,
    ) -> None:
        self.calls: list[str] = []
        self.reads: list[object] = []
        self.filter_calls = 0
        self.registry = MCPToolRegistry()

        @self.registry.tool(scopes=["read", "write"])
        async def scoped() -> str:
            """Scoped tool."""
            self.calls.append("scoped")
            return "scoped-ok"

        @self.registry.tool()
        async def plain() -> str:
            """Unscoped tool."""
            self.calls.append("plain")
            return "plain-ok"

        def read(context: object) -> Iterable[str]:
            self.reads.append(context)
            return cast(dict[str, list[str]], context)["scopes"]

        async def validator(request: Request, api_key: str | None, bearer_token: str | None) -> dict[str, list[str]]:
            return {"scopes": request.headers.get("x-granted", "").split()}

        def counting_filter(request: Request) -> list[str] | None:
            self.filter_calls += 1
            return tool_filter(request) if tool_filter is not None else None

        app = FastAPI()
        router = create_mcp_router(
            self.registry,
            auth_validator=validator,
            granted_scopes=reader if reader is not None else read,
            session_store=InMemorySessionStore() if store else None,
            oauth_resource_metadata=_PRM if metadata else None,
            base_url="https://api.example.com" if metadata else None,
            tool_filter=counting_filter,
        )
        app.include_router(router, prefix="/mcp")
        self.client = TestClient(app)

    def call(
        self, name: str, granted: str, version: str = "2025-06-18", accept: str = _JSON, session: bool = False
    ) -> httpx2.Response:
        """Post a tools/call for ``name`` as a caller holding ``granted`` scopes."""
        headers = {**_BEARER, "Accept": accept, "X-Granted": granted}
        params: dict[str, object] = {"name": name, "arguments": {}}
        if version == _STATELESS:
            params["_meta"] = {_META_VERSION: _STATELESS, _META_CAPS: {}}
            headers.update({"MCP-Protocol-Version": _STATELESS, "Mcp-Method": "tools/call", "Mcp-Name": name})
        else:
            headers["MCP-Protocol-Version"] = version
            if session:
                init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": version}}
                opened = self.client.post("/mcp", json=init, headers={**_BEARER, "X-Granted": granted})
                headers["Mcp-Session-Id"] = opened.headers["Mcp-Session-Id"]
        body = {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": params}
        return self.client.post("/mcp", json=body, headers=headers)


def _body(response: httpx2.Response) -> dict:
    if response.headers["content-type"].startswith("text/event-stream"):
        frames = [line[len("data: ") :] for line in response.text.splitlines() if line.startswith("data: ")]
        return json.loads(frames[-1])
    return response.json()


@pytest.mark.integration
@pytest.mark.parametrize(("version", "store", "accept"), _MODES)
def test_call_tool_rejects_partial_grant_with_403(version: str, store: bool, accept: str) -> None:
    """A caller holding one of two required scopes gets 403 naming both, and the handler never runs."""
    harness = _Harness(store=store)

    response = harness.call("scoped", "read", version, accept, session=store)

    assert response.status_code == 403
    assert not response.headers["content-type"].startswith("text/event-stream")
    challenge = response.headers["www-authenticate"]
    assert 'error="insufficient_scope"' in challenge
    assert 'scope="read write"' in challenge
    body = response.json()
    assert body["id"] == 7
    assert body["error"]["code"] == -32000
    assert body["error"]["message"] == "Insufficient scope"
    assert body["error"]["data"]["requiredScopes"] == ["read", "write"]
    assert harness.calls == []


@pytest.mark.integration
@pytest.mark.parametrize(("version", "store", "accept"), _MODES)
def test_call_tool_allows_full_grant(version: str, store: bool, accept: str) -> None:
    """A caller holding every required scope runs the tool."""
    harness = _Harness(store=store)

    response = harness.call("scoped", "read write", version, accept, session=store)

    assert response.status_code == 200
    assert _body(response)["result"]["content"][0]["text"] == "scoped-ok"
    assert harness.calls == ["scoped"]


@pytest.mark.integration
@pytest.mark.parametrize("metadata", [False, True])
def test_call_tool_challenge_carries_resource_metadata_only_when_configured(metadata: bool) -> None:
    """resource_metadata appears in the challenge only when metadata is configured."""
    harness = _Harness(metadata=metadata)

    challenge = harness.call("scoped", "").headers["www-authenticate"]

    assert ("resource_metadata=" in challenge) is metadata
    if metadata:
        assert challenge.index("scope=") < challenge.index("resource_metadata=") < challenge.index("error_description=")


@pytest.mark.integration
def test_call_tool_accepts_hierarchy_expanding_reader() -> None:
    """A reader that expands a broad scope into narrower ones satisfies the tool."""

    def expand(context: object) -> list[str]:
        return ["read", "write"] if isinstance(context, dict) and "admin" in context["scopes"] else []

    harness = _Harness(reader=expand)

    response = harness.call("scoped", "admin")

    assert response.status_code == 200
    assert harness.calls == ["scoped"]


@pytest.mark.integration
@pytest.mark.parametrize(("version", "store", "accept"), _MODES)
def test_call_tool_hidden_by_filter_and_unscoped_returns_tool_not_found(version: str, store: bool, accept: str) -> None:
    """A tool the filter hides answers -32602 Tool not found, not 403."""
    harness = _Harness(store=store, tool_filter=lambda request: ["scoped"])

    response = harness.call("scoped", "", version, accept, session=store)

    assert response.status_code != 403
    assert _body(response)["error"]["code"] == -32602
    assert "not found" in _body(response)["error"]["message"].lower()
    assert harness.calls == []


@pytest.mark.integration
@pytest.mark.parametrize(("version", "store", "accept"), _MODES)
def test_call_tool_runs_filter_once_for_scoped_call(version: str, store: bool, accept: str) -> None:
    """tool_filter runs exactly once for a scoped tools/call, rejected or allowed."""
    harness = _Harness(store=store)

    harness.call("scoped", "", version, accept, session=store)
    rejected_count = harness.filter_calls
    harness.filter_calls = 0
    harness.call("scoped", "read write", version, accept, session=store)

    assert rejected_count == 1
    assert harness.filter_calls == 1


@pytest.mark.integration
@pytest.mark.parametrize(("version", "store", "accept"), _MODES)
def test_call_tool_unscoped_never_calls_reader(version: str, store: bool, accept: str) -> None:
    """An unscoped tool runs without consulting the scope reader."""
    harness = _Harness(store=store)

    response = harness.call("plain", "", version, accept, session=store)

    assert response.status_code == 200
    assert harness.reads == []
    assert harness.calls == ["plain"]


@pytest.mark.integration
def test_list_tools_still_lists_scoped_tools() -> None:
    """tools/list shows scoped tools to a caller lacking their scopes."""
    harness = _Harness()
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}

    response = harness.client.post("/mcp", json=body, headers={**_BEARER, "MCP-Protocol-Version": "2025-06-18"})

    names = [tool["name"] for tool in response.json()["result"]["tools"]]
    assert names == ["scoped", "plain"]


@pytest.mark.integration
def test_call_tool_stateless_validation_error_stays_400() -> None:
    """A stateless request failing validation gets 400 even for a scoped tool the caller lacks."""
    harness = _Harness()
    headers = {**_BEARER, "Accept": _JSON, "MCP-Protocol-Version": _STATELESS, "Mcp-Method": "tools/call"}
    headers["Mcp-Name"] = "other"
    params = {"name": "scoped", "arguments": {}, "_meta": {_META_VERSION: _STATELESS, _META_CAPS: {}}}
    body = {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": params}

    response = harness.client.post("/mcp", json=body, headers=headers)

    assert response.status_code == 400
    assert harness.calls == []


@pytest.mark.integration
@pytest.mark.parametrize("reader_result", ["read write", [1]])
@pytest.mark.parametrize(("version", "store", "accept"), _MODES)
def test_call_tool_reader_returning_bad_result_is_internal_error(
    version: str, store: bool, accept: str, reader_result: object
) -> None:
    """A reader returning a bare str or a non-str item surfaces as JSON-RPC -32603 and the handler never runs."""
    harness = _Harness(store=store, reader=lambda context: cast(Iterable[str], reader_result))

    response = harness.call("scoped", "read write", version, accept, session=store)

    assert response.status_code == 200
    assert _body(response)["error"]["code"] == -32603
    assert harness.calls == []


@pytest.mark.integration
def test_call_tool_late_registered_scoped_tool_without_reader_logs_once(caplog: pytest.LogCaptureFixture) -> None:
    """A scoped tool added after construction with no reader answers -32603 and logs one error per tool."""
    registry = MCPToolRegistry()
    ran: list[str] = []
    app = FastAPI()
    app.include_router(create_mcp_router(registry, auth_validator=_allow_all), prefix="/mcp")
    client = TestClient(app)

    @registry.tool(scopes=["x"])
    async def late() -> str:
        """Late scoped tool."""
        ran.append("late")
        return "ok"

    body = {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "late", "arguments": {}}}
    headers = {**_BEARER, "MCP-Protocol-Version": "2025-06-18"}
    with caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.router"):
        first = client.post("/mcp", json=body, headers=headers)
        second = client.post("/mcp", json=body, headers=headers)

    assert first.status_code == 200
    assert first.json()["error"]["code"] == -32603
    assert second.json()["error"]["code"] == -32603
    assert ran == []
    assert len([r for r in caplog.records if r.levelno == logging.ERROR and "late" in r.getMessage()]) == 1


@pytest.mark.integration
def test_call_tool_late_scoped_tool_warning_is_per_tool_name(caplog: pytest.LogCaptureFixture) -> None:
    """Each late scoped tool logs its own warning, including one named like a task-support key."""
    registry = MCPToolRegistry()
    app = FastAPI()
    app.include_router(create_mcp_router(registry, auth_validator=_allow_all), prefix="/mcp")
    client = TestClient(app)

    @registry.tool(scopes=["a"])
    async def x() -> str:
        """Late scoped tool."""
        return "ok"

    @registry.tool(name="scopes:x", scopes=["a"])
    async def other() -> str:
        """Late scoped tool named like a warning key."""
        return "ok"

    headers = {**_BEARER, "MCP-Protocol-Version": "2025-06-18"}
    with caplog.at_level(logging.ERROR, logger="fastapi_mcp_router"):
        for name in ("scopes:x", "x", "x"):
            body = {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": name, "arguments": {}}}
            client.post("/mcp", json=body, headers=headers)

    messages = [
        r.getMessage() for r in caplog.records if r.levelno == logging.ERROR and "declares scopes" in r.getMessage()
    ]
    assert messages == [
        "Tool scopes:x declares scopes but granted_scopes is not set; pass granted_scopes",
        "Tool x declares scopes but granted_scopes is not set; pass granted_scopes",
    ]


@pytest.mark.unit
def test_create_router_rejects_async_granted_scopes() -> None:
    """An async def granted_scopes reader raises ValueError at construction."""

    async def read_scopes(auth_context: object) -> list[str]:
        """Return a fixed scope list."""
        return ["x"]

    class AsyncCallable:
        """Reader object with an async __call__."""

        async def __call__(self, auth_context: object) -> list[str]:
            """Return a fixed scope list."""
            return ["x"]

    with pytest.raises(ValueError, match="synchronous"):
        create_mcp_router(MCPToolRegistry(), auth_validator=_allow_all, granted_scopes=read_scopes)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="synchronous"):
        create_mcp_router(MCPToolRegistry(), auth_validator=_allow_all, granted_scopes=AsyncCallable())  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
@pytest.mark.parametrize("bad", [{"a", "b"}, {"a": 1}, frozenset({"a"})])
def test_registry_tool_rejects_unordered_scopes(bad: object) -> None:
    """A set or mapping of scopes raises ValueError because first-seen order is undefined."""
    registry = MCPToolRegistry()

    async def handler() -> str:
        """Scoped handler."""
        return "ok"

    with pytest.raises(ValueError, match="must be a sequence of scope strings"):
        registry.tool(scopes=bad)(handler)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_router_tool_reports_bare_string_scopes_as_not_a_sequence() -> None:
    """A bare string scopes value without granted_scopes reports the type problem, not split characters."""
    mcp = MCPRouter(auth_validator=_allow_all)

    async def handler() -> str:
        """Scoped handler."""
        return "ok"

    with pytest.raises(ValueError, match="must be a sequence of scope strings"):
        mcp.tool(scopes="read")(handler)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_call_tool_scope_rejection_releases_cancel_tracking(caplog: pytest.LogCaptureFixture) -> None:
    """A rejected scoped call leaves no tracked id, so a later call reusing the id is not pre-cancelled."""
    registry = MCPToolRegistry()
    finished: list[str] = []

    @registry.tool(scopes=["s"])
    async def slow() -> str:
        """Scoped tool."""
        finished.append("slow")
        return "slow"

    async def validator(request: Request, api_key: str | None, bearer_token: str | None) -> dict[str, list[str]]:
        return {"scopes": request.headers.get("x-granted", "").split()}

    app = FastAPI()
    app.include_router(
        create_mcp_router(
            registry,
            auth_validator=validator,
            granted_scopes=lambda ctx: cast(dict[str, list[str]], ctx)["scopes"],
            session_store=InMemorySessionStore(),
        ),
        prefix="/mcp",
    )

    def call_body() -> dict[str, object]:
        return {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "slow", "arguments": {}}}

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}
        opened = await client.post("/mcp", json=init, headers={**_BEARER, "X-Granted": ""})
        base = {**_BEARER, "Mcp-Session-Id": opened.headers["Mcp-Session-Id"], "MCP-Protocol-Version": "2025-06-18"}
        rejected = await client.post("/mcp", json=call_body(), headers={**base, "X-Granted": ""})
        with caplog.at_level(logging.DEBUG, logger="fastapi_mcp_router.router"):
            cancel = await client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 9}},
                headers={**base, "X-Granted": ""},
            )
        allowed = await client.post("/mcp", json=call_body(), headers={**base, "X-Granted": "s"})

    assert rejected.status_code == 403
    assert cancel.status_code == 202
    assert "Ignoring cancellation for a request that is not in flight" in caplog.text
    assert allowed.status_code == 200
    assert "result" in allowed.json()
    assert finished == ["slow"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_call_tool_telemetry_entry_failure_releases_cancel_tracking(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A failure entering the tools/call telemetry leaves no tracked id behind."""
    registry = MCPToolRegistry()

    @registry.tool(scopes=["s"])
    async def slow() -> str:
        """Scoped tool."""
        return "slow"

    async def validator(request: Request, api_key: str | None, bearer_token: str | None) -> dict[str, list[str]]:
        return {"scopes": request.headers.get("x-granted", "").split()}

    original = _McpRuntime._tools_call_telemetry
    calls: list[int] = []

    @contextlib.contextmanager
    def flaky(self: _McpRuntime, params: dict, tool_name: object) -> Generator[None]:
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("telemetry entry failed")
        with original(self, params, tool_name):
            yield

    monkeypatch.setattr("fastapi_mcp_router.router._McpRuntime._tools_call_telemetry", flaky)
    app = FastAPI()
    app.include_router(
        create_mcp_router(
            registry,
            auth_validator=validator,
            granted_scopes=lambda ctx: cast(dict[str, list[str]], ctx)["scopes"],
            session_store=InMemorySessionStore(),
        ),
        prefix="/mcp",
    )

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}
        opened = await client.post("/mcp", json=init, headers={**_BEARER, "X-Granted": "s"})
        base = {
            **_BEARER,
            "Mcp-Session-Id": opened.headers["Mcp-Session-Id"],
            "MCP-Protocol-Version": "2025-06-18",
            "X-Granted": "s",
        }
        call = {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "slow", "arguments": {}}}
        failed = await client.post("/mcp", json=call, headers=base)
        with caplog.at_level(logging.DEBUG, logger="fastapi_mcp_router.router"):
            cancel = await client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 9}},
                headers=base,
            )

    assert failed.status_code == 200
    assert failed.json()["error"]["code"] == -32603
    assert cancel.status_code == 202
    assert "Ignoring cancellation for a request that is not in flight" in caplog.text


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stream_tools_call_cancelled_before_first_step_releases_cancel_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A streamed scoped call whose task is cancelled before it runs leaves no tracked cancel key."""
    registry = MCPToolRegistry()

    @registry.tool(scopes=["s"])
    async def slow() -> str:
        """Scoped tool."""
        return "slow"

    async def validator(request: Request, api_key: str | None, bearer_token: str | None) -> dict[str, list[str]]:
        return {"scopes": ["s"]}

    streams: list[object] = []
    trackers: list[object] = []
    original_run = _McpRuntime._run_streamed_tools_call
    original_track = _McpRuntime._track_cancellation

    def spy_run(self: _McpRuntime, call: object, stream: object) -> object:
        streams.append(stream)
        return original_run(self, call, stream)  # ty: ignore[invalid-argument-type]

    def spy_track(self: _McpRuntime, session_id: str | None, request_id: object) -> str | None:
        trackers.append(self._progress_tracker)
        return original_track(self, session_id, request_id)

    def cancel_immediately(self: _McpRuntime, task: object) -> None:
        task.cancel()  # ty: ignore[missing-attribute]
        streams[0]._queue.put_nowait(None)  # ty: ignore[missing-attribute]

    monkeypatch.setattr(_McpRuntime, "_run_streamed_tools_call", spy_run)
    monkeypatch.setattr(_McpRuntime, "_track_cancellation", spy_track)
    monkeypatch.setattr(_McpRuntime, "_hold_task", cancel_immediately)
    app = FastAPI()
    app.include_router(
        create_mcp_router(
            registry,
            auth_validator=validator,
            granted_scopes=lambda ctx: cast(dict[str, list[str]], ctx)["scopes"],
            session_store=InMemorySessionStore(),
        ),
        prefix="/mcp",
    )

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}
        opened = await client.post("/mcp", json=init, headers=_BEARER)
        headers = {
            **_BEARER,
            "Mcp-Session-Id": opened.headers["Mcp-Session-Id"],
            "MCP-Protocol-Version": "2025-06-18",
            "Accept": "text/event-stream",
        }
        body = {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "slow", "arguments": {}}}
        await client.post("/mcp", json=body, headers=headers)

    tracker = trackers[0]
    assert tracker is not None
    assert tracker._in_flight == set()  # ty: ignore[missing-attribute]
