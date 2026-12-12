# Router Setup and Request Modes

Read this page to create the router and to learn the three request modes that every other page refers to. All MCP traffic flows through one prefix (for example `/mcp`) as JSON-RPC 2.0 over HTTP POST. With `legacy_sse=True` and a session store or callbacks, a GET endpoint registers alongside POST for older MCP clients. New to MCP? Start with [Concepts](concepts.md).

## Two Ways to Create a Router

### MCPRouter (Recommended)

`MCPRouter` extends FastAPI's `APIRouter`. It creates internal registries for tools, resources, and prompts and exposes `@mcp.tool()`, `@mcp.resource()`, and `@mcp.prompt()` decorators directly:

```python
from fastapi import FastAPI
from fastapi_mcp_router import MCPRouter

app = FastAPI()
mcp = MCPRouter()


@mcp.tool()
async def search(query: str) -> list[dict]:
    """Search items."""
    return [{"id": 1, "match": query}]


app.include_router(mcp, prefix="/mcp")
```

### create_mcp_router() Factory

The factory function accepts external registry instances. Use this when you need to share registries across modules or compose from multiple sources:

```python
from fastapi_mcp_router import MCPToolRegistry, ResourceRegistry, PromptRegistry, create_mcp_router

tools = MCPToolRegistry()
resources = ResourceRegistry()
prompts = PromptRegistry()


@tools.tool()
async def ping() -> str:
    """Health check."""
    return "pong"


router = create_mcp_router(
    tools,
    resource_registry=resources,
    prompt_registry=prompts,
)
app.include_router(router, prefix="/mcp")
```

## Request Modes

Every request runs in one of three modes. The mode decides what sessions, streams, and `ToolContext` do. Other pages link here instead of repeating these rules.

**Legacy** means the session-based protocol versions `2025-03-26`, `2025-06-18`, and `2025-11-25`, which start with `initialize`. It does not mean deprecated: the router supports them fully. **Stateless** `2026-07-28` requests have no `initialize` and no session. See [Concepts](concepts.md#protocol-versions-legacy-and-stateless).

| Mode | Applies when | Sessions | Response | Lambda |
|------|--------------|----------|----------|--------|
| Legacy stateless | A `2025-*` request and no `session_store` | No | JSON | Yes |
| Legacy stateful | A `2025-*` request and a `session_store` | `Mcp-Session-Id` | JSON or SSE by `Accept` | No |
| Stateless `2026-07-28` | The request names `2026-07-28` or later | No | JSON, or SSE on the POST's own stream | Yes |

A fourth state, **inside a task**, applies after a handler calls `ctx.start_task()`; see [Tasks](tasks.md).

What a tool can send to the client in each mode is listed under [ToolContext by mode](tool-context.md#toolcontext-by-mode).

## Version Negotiation

- **Legacy versions** (`2025-11-25`, `2025-06-18`, `2025-03-26`) use `initialize`.
- A legacy request clamps down to the highest legacy version that is `<=` the requested one.
- **Stateless versions** never clamp. An unsupported stateless version returns `-32022`.
- See [Protocol Version Negotiation](protocol.md#protocol-version-negotiation) for the full rules.

## Server Info

Customize the server metadata returned by `initialize` and `server/discover`:

```python
from fastapi_mcp_router import MCPRouter, ServerInfo, ServerIcon

mcp = MCPRouter(
    server_info=ServerInfo(
        name="my-server",
        version="1.0.0",
        title="My MCP Server",
        description="Production MCP service",
        icons=[ServerIcon(src="https://example.com/icon.svg", mimeType="image/svg+xml")],
        websiteUrl="https://example.com",
    ),
)
```

## Transport Summary

- **Transport**: Streamable HTTP (POST with JSON or SSE response). Legacy SSE GET via `legacy_sse=True`, which needs a `session_store` or `session_callbacks` (construction raises `ValueError` otherwise).
- **Header**: Send `MCP-Protocol-Version` on every POST. On `initialize`, a string `params.protocolVersion` is negotiated first and the header is only the fallback; every other method uses the header alone, and a request with neither is treated as legacy `2025-03-26`; see [Legacy Negotiation](protocol.md#legacy-negotiation-2025-03-26-to-2025-11-25)
- **Listening**: On 2026-07-28 with a `session_store`, `subscriptions/listen` streams notifications over SSE (see [Listening for notifications](sessions.md#listening-for-notifications-2026-07-28))
- **Methods**: The full list is under [Methods](protocol.md#methods)

### HTTP Status Codes

Most JSON-RPC errors return HTTP 200 with an `error` body. These are the exceptions:

| Status | When | Body |
|--------|------|------|
| 403 | Disallowed `Origin` header, on every version; see [Origin Validation](auth.md#origin-validation) | JSON-RPC `-32000` |
| 403 | A scoped tool called without its scope, on every version; see [Tool Scopes](auth.md#tool-scopes) | JSON-RPC `-32000` plus `WWW-Authenticate: Bearer error="insufficient_scope"` |
| 401 | No `auth_validator` and the request is not a direct loopback peer with a credential header, or the validator rejects it | Auth challenge |
| 413 | POST body over `max_body_bytes` | JSON-RPC `-32600`, `id` null |
| 400 | `2026-07-28` only: request validation fails, a client capability is missing (`-32021`), or a `subscriptions/listen` check fails | JSON-RPC error |
| 404 | `2026-07-28` only: the method cannot be routed | JSON-RPC error |
| 429 | Too many open listen or legacy GET streams for one caller | `too_many_streams` |
| 202 | Notifications and client responses | Empty |

**Check order:** Origin 403, then 401, then 413. The Origin check runs first inside the handler, before the handler's 405 and authentication. A `rate_limit_dependency` and Starlette's 405 for an unregistered method run earlier. All codes are in [Error Codes](protocol.md#error-codes).
