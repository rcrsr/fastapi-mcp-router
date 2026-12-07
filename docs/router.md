# Router Setup and Request Modes

This page covers how to create the router and how it classifies each request. All MCP traffic flows through one prefix (for example `/mcp`) as JSON-RPC 2.0 over HTTP POST. With `legacy_sse=True`, a GET endpoint registers alongside POST for older MCP clients.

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

- **Transport**: Streamable HTTP (POST with JSON or SSE response). Legacy SSE GET via `legacy_sse=True`.
- **Header**: Send `MCP-Protocol-Version` on every POST. On `initialize`, a string `params.protocolVersion` is negotiated first and the header is only the fallback; every other method uses the header alone, and a request with neither is treated as legacy `2025-03-26`; see [Legacy Negotiation](protocol.md#legacy-negotiation-2025-03-26-to-2025-11-25)
- **Responses**: A request with a disallowed `Origin` header gets HTTP 403 (`-32000`) on every version; the check runs first inside the handler, before the handler's 405 and authentication, while a `rate_limit_dependency` and Starlette's 405 for an unregistered method run earlier; see [Origin Validation](auth.md#origin-validation). Without an `auth_validator`, a request that is not a direct loopback peer with a credential header gets 401, and a POST body over `max_body_bytes` gets HTTP 413 (`-32600`, `id` null); the order is Origin 403, then 401, then 413. Otherwise legacy versions answer all JSON-RPC responses with HTTP 200. On 2026-07-28, validation errors are HTTP 400, an unroutable method is 404, and other JSON-RPC errors stay 200; see [Error Codes](protocol.md#error-codes)
- **Listening**: On 2026-07-28 with a `session_store`, `subscriptions/listen` streams notifications over SSE (see [Listening for notifications](sessions.md#listening-for-notifications-2026-07-28))
- **Notifications and client responses**: Return HTTP 202 Accepted with an empty body
- **Methods**: The full list is under [Methods](protocol.md#methods)
