# Testing Your Tools

Call a tool through the router in a test with `tool_call_request()`, which builds the JSON body and headers of a `tools/call` request for any protocol version this library speaks. It does no I/O and imports no HTTP client; it returns the keyword arguments for `client.post()`. Its signature and errors are in the [API Reference](reference.md#tool_call_request). The test utilities (`tool_call_request` and the store contract checks) are implemented in `fastapi_mcp_router.testing`; import them from `fastapi_mcp_router`.

`TestClient` needs an HTTP client package: see [FastAPI's testing docs](https://fastapi.tiangolo.com/tutorial/testing/) for the install requirement.

## Call a tool

On `2026-07-28` the builder puts the protocol version and client capabilities in `params._meta` and sets the routing headers. Every block on this page is run by the documentation tests.

```python
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fastapi_mcp_router import MCPRouter, tool_call_request

mcp = MCPRouter()


@mcp.tool()
async def greet(name: str) -> str:
    """Greet a user by name."""
    return f"Hello, {name}!"


app = FastAPI()
app.include_router(mcp, prefix="/mcp")


def test_greet_on_2026_07_28() -> None:
    request = tool_call_request("greet", {"name": "Ada"})
    request["headers"]["X-API-Key"] = "dev"
    result = TestClient(app).post("/mcp", **request).json()["result"]
    assert result["content"][0]["text"] == "Hello, Ada!"
```

On a legacy version the request carries only the `MCP-Protocol-Version` header, so no `initialize` and no session are involved:

```python
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fastapi_mcp_router import MCPRouter, tool_call_request

mcp = MCPRouter()


@mcp.tool()
async def greet(name: str) -> str:
    """Greet a user by name."""
    return f"Hello, {name}!"


app = FastAPI()
app.include_router(mcp, prefix="/mcp")


def test_greet_on_2025_11_25() -> None:
    request = tool_call_request("greet", {"name": "Ada"}, protocol_version="2025-11-25")
    request["headers"]["X-API-Key"] = "dev"
    result = TestClient(app).post("/mcp", **request).json()["result"]
    assert result["content"][0]["text"] == "Hello, Ada!"
```

The returned `json` and `headers` are fresh dicts on every call, so adding a header to one request does not leak into the next. An unsupported `protocol_version` raises `ValueError` listing the supported ones.

An async client works the same way: `await client.post("/mcp", **request)`.

## Authentication

`TestClient` connects from a loopback peer. Without an `AuthConfig`, the router accepts a loopback request that carries a non-empty credential header such as `X-API-Key`, as the blocks above do (see [Authentication](auth.md)). With `AuthConfig(validator=...)`, send credentials the validator accepts. Do not weaken or bypass authentication for tests.

## Origin

`TestClient` sends no `Origin` header, so Origin validation passes. A request that sets an `Origin` gets HTTP 403 unless the origin is loopback (`localhost`, `127.0.0.1`, `[::1]`) or in `allowed_origins`. `TestClient`'s own `http://testserver` is not loopback (see [Origin validation](auth.md#origin-validation)).

## Invalid arguments

On `2025-11-25` and `2026-07-28`, arguments that fail validation return a result with `isError: true` and no error code, so the model can correct the call. On `2025-06-18` and earlier they return a JSON-RPC `-32602` error. Assert on the shape of the version you test.

```python
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fastapi_mcp_router import MCPRouter, tool_call_request

mcp = MCPRouter()


@mcp.tool()
async def greet(name: str) -> str:
    """Greet a user by name."""
    return f"Hello, {name}!"


app = FastAPI()
app.include_router(mcp, prefix="/mcp")


def test_invalid_arguments_shape_by_version() -> None:
    client = TestClient(app)
    newer = tool_call_request("greet", {}, protocol_version="2025-11-25")
    newer["headers"]["X-API-Key"] = "dev"
    older = tool_call_request("greet", {}, protocol_version="2025-06-18")
    older["headers"]["X-API-Key"] = "dev"
    assert client.post("/mcp", **newer).json()["result"]["isError"] is True
    assert client.post("/mcp", **older).json()["error"]["code"] == -32602
```

## Routers with a session store

A router built with `sessions=SessionConfig(store=...)` expects a session on legacy versions, so send `initialize` first and pass the returned `Mcp-Session-Id` header (see [Session lifecycle](sessions.md#session-lifecycle)). `2026-07-28` requests need no session.

## Input requests and tasks

Pass `client_capabilities` to declare what the client supports. A tool that calls `ctx.elicit()`, `ctx.sample()`, or `ctx.list_roots()` fails with `-32021` when the capability is undeclared. `client_capabilities` is for `2026-07-28` only; with a legacy version it raises `ValueError`.

```python
from fastapi import FastAPI
from fastapi.testclient import TestClient

from fastapi_mcp_router import MCPRouter, ToolContext, tool_call_request

mcp = MCPRouter()


@mcp.tool()
async def ask(ctx: ToolContext) -> str:
    """Ask the user for their name."""
    answer = await ctx.elicit("Your name?", {"type": "object", "properties": {"name": {"type": "string"}}})
    return str(answer)


app = FastAPI()
app.include_router(mcp, prefix="/mcp")


def test_ask_returns_input_required_result() -> None:
    request = tool_call_request("ask", client_capabilities={"elicitation": {"form": {}}})
    request["headers"]["X-API-Key"] = "dev"
    result = TestClient(app).post("/mcp", **request).json()["result"]
    assert result["resultType"] == "input_required"
```

The result carries `inputRequests` and a signed `requestState`; repeat the call with `inputResponses` and the echoed `requestState` beside `name` and `arguments`. For a tool that becomes a task, declare `TASKS_EXTENSION` under `extensions` in `client_capabilities`, and read the task from the result: a `resultType: "task"` result carries the `taskId` that links it to later `tasks/get`, `tasks/update`, and `tasks/cancel` calls (see [Tasks](tasks.md)). Make all of a task's calls inside one `with TestClient(app) as client:` block. A bare `TestClient(app)` runs each request on its own event loop, so the task is cancelled as soon as the first call returns. The retry protocol is in [ToolContext](tool-context.md).

## Mapped header arguments

For a tool with an `x-mcp-header` argument, add the `Mcp-Param-<Name>` header to the returned `headers` yourself; the builder does not know the tool. A missing or different header is rejected with HTTP 400 (see [Tools](tools.md#x-mcp-header-tools)).

## Testing a custom store

A custom `SessionStore` or `TaskStore` is checked against the guarantees its base class states, not against a particular backend. The contract suite has one check per guarantee: `SESSION_STORE_CHECKS` and `TASK_STORE_CHECKS`. A check takes a harness, builds a store through it, creates only records of its own, so it needs no empty database, and raises `AssertionError` naming the guarantee and the observed value. The suite imports no test framework, so any runner can drive it, and the checks are listed in the [API Reference](reference.md#session_store_checks).

`SessionStoreHarness` takes `make_store`, a coroutine function that returns a ready store, and `expire`, a coroutine function that ends one session's lifetime the way your backend's own expiry would. It also takes an optional `elapse(store, session_id, seconds)`, a coroutine function that lets `seconds` of that session's inactivity pass the way your backend's clock would; without it, the two lifetime checks (`check_peek_does_not_extend_lifetime`, `check_get_extends_lifetime`) raise `unittest.SkipTest`, which pytest reports as a skip, and so do they for a store whose `ttl_seconds` is `None`. `TaskStoreHarness` takes only `make_store`. The block below runs every session check against `InMemorySessionStore`, which expires a session `ttl_seconds` after its last use. Its `expire` and `elapse` sleep in real time:

```python
import asyncio

from fastapi_mcp_router import (
    SESSION_STORE_CHECKS,
    InMemorySessionStore,
    SessionStore,
    SessionStoreHarness,
)


async def make_store() -> SessionStore:
    return InMemorySessionStore(ttl_seconds=1)


async def expire(store: SessionStore, session_id: str) -> None:
    await asyncio.sleep(1.1)


async def elapse(store: SessionStore, session_id: str, seconds: float) -> None:
    await asyncio.sleep(seconds)


def test_session_store_contract() -> None:
    harness = SessionStoreHarness(make_store=make_store, expire=expire, elapse=elapse)
    for check in SESSION_STORE_CHECKS:
        asyncio.run(check(harness))
```

Only the expiry and lifetime checks call `expire` and `elapse`, and here they wait in real time, so keep checks that need them few. In your own suite, run each check as its own test, so a failure names the guarantee. With pytest, decorate one async test with `@pytest.mark.asyncio` and `@pytest.mark.parametrize("check", SESSION_STORE_CHECKS, ids=lambda c: c.__name__)`, and have it await `check(SessionStoreHarness(...))`. The check name becomes the test id.

The task checks work the same way with `TASK_STORE_CHECKS` and `TaskStoreHarness(make_store=make_my_store)`. Each check uses fresh ids, so it does not need an empty database. Task checks finish their anonymous records; other records, anonymously bound sessions included, stay until they expire and count toward a shared backend's limits until then. Run the suite under its own namespace (for the Redis stores, a dedicated `key_prefix`). The task suite is Provisional; the session suite is stable. See [Stability](stability.md#provisional-features).
