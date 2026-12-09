# Testing Your Tools

Call a tool through the router in a test with `tool_call_request()`, which builds the JSON body and headers of a `tools/call` request for any protocol version this library speaks. It does no I/O and imports no HTTP client; it returns the keyword arguments for `client.post()`. Its signature and errors are in the [API Reference](reference.md#tool_call_request).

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

`TestClient` connects from a loopback peer. Without an `auth_validator`, the router accepts a loopback request that carries a non-empty credential header such as `X-API-Key`, as the blocks above do (see [Authentication](auth.md)). With an `auth_validator`, send credentials it accepts. Do not weaken or bypass authentication for tests.

## Origin

`TestClient` sends no `Origin` header, so Origin validation passes. A request that sets another `Origin` gets HTTP 403 unless the origin is in `allowed_origins` (see [Origin validation](auth.md#origin-validation)).

## Invalid arguments

Arguments that fail validation return `-32602`. On `2025-11-25` and `2026-07-28` that is a result with `isError: true`, so the model can correct the call. On `2025-06-18` and earlier it is a JSON-RPC error. Assert on the shape of the version you test.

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

A router built with a `session_store` expects a session on legacy versions, so send `initialize` first and pass the returned `Mcp-Session-Id` header (see [Session lifecycle](sessions.md#session-lifecycle)). `2026-07-28` requests need no session.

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

The result carries `inputRequests` and a signed `requestState`; repeat the call with `inputResponses` and the echoed `requestState` beside `name` and `arguments`. For a tool that becomes a task, declare `TASKS_EXTENSION` under `extensions` in `client_capabilities`, and read the task from the result: a `resultType: "task"` result carries the `taskId` that links it to later `tasks/get`, `tasks/update`, and `tasks/cancel` calls (see [Tasks](tasks.md)). The retry protocol is in [ToolContext](tool-context.md).

## Mapped header arguments

For a tool with an `x-mcp-header` argument, add the `Mcp-Param-<Name>` header to the returned `headers` yourself; the builder does not know the tool. A missing or different header is rejected with HTTP 400 (see [Tools](tools.md#x-mcp-header-tools)).
