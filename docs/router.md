# Router Setup and Request Modes

Read this page to create the router and to learn the three request modes that every other page refers to. All MCP traffic flows through one prefix (for example `/mcp`) as JSON-RPC 2.0 over HTTP POST. With `SessionConfig(legacy_sse=True, ...)`, a GET endpoint registers alongside POST for older MCP clients. New to MCP? Start with [Concepts](concepts.md).

## Creating a Router

### MCPRouter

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

## Request Modes

Every request runs in one of three modes. The mode decides what sessions, streams, and `ToolContext` do. Other pages link here instead of repeating these rules.

**Legacy** means the session-based protocol versions `2025-03-26`, `2025-06-18`, and `2025-11-25`, which start with `initialize`. It does not mean deprecated: the router supports them fully. **Stateless** `2026-07-28` requests have no `initialize` and no session. See [Concepts](concepts.md#protocol-versions-legacy-and-stateless).

| Mode | Applies when | Sessions | Response | Lambda |
|------|--------------|----------|----------|--------|
| Legacy stateless | A `2025-*` request and no `sessions=`, or a caller without a Bearer token on a `SessionConfig(callbacks=...)` router | No | JSON | Yes |
| Legacy stateful | A `2025-*` request and `sessions=SessionConfig(store=...)`, or a Bearer caller with `SessionConfig(callbacks=...)` | `Mcp-Session-Id` | JSON or SSE by `Accept` with a store; JSON with callbacks | No |
| Stateless `2026-07-28` | The request names `2026-07-28` or later | No | JSON, or SSE on the POST's own stream | Yes |

A fourth state, **inside a task**, applies after a handler calls `ctx.start_task()`; see [Tasks](tasks.md).

What a tool, or a router `notify_*` helper, can send to the client in each mode is listed under [ToolContext by mode](tool-context.md#toolcontext-by-mode).

## Version Negotiation

- **Legacy versions** (`2025-11-25`, `2025-06-18`, `2025-03-26`) use `initialize`.
- On `initialize`, a body `protocolVersion` clamps down to the highest legacy version that is `<=` the requested one.
- On a legacy POST, GET or DELETE, the `MCP-Protocol-Version` header must name a legacy version exactly. Any other header gets HTTP 400 with `-32602`.
- Two exceptions: an `initialize` with a non-empty body `protocolVersion` ignores the header, and a POST notification or client reply that is accepted gets 202.
- **Stateless versions** never clamp. An unsupported stateless version returns HTTP 400 with `-32022`.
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

- **Transport**: Streamable HTTP (POST with JSON or SSE response). Legacy SSE GET via `SessionConfig(legacy_sse=True)`, which `SessionConfig` accepts only with a `store` or `callbacks`.
- **Header**: Send `MCP-Protocol-Version` on every POST. On `initialize`, a string `params.protocolVersion` is negotiated first and the header is only the fallback. On a `SessionConfig(store=...)` session, later requests use the version negotiated at `initialize`, and the header is only checked to name a supported version. Otherwise every other method uses the header, and a request with neither is treated as legacy `2025-03-26`; see [Legacy Negotiation](protocol.md#legacy-negotiation-2025-03-26-to-2025-11-25)
- **Listening**: On 2026-07-28 with a session store, `subscriptions/listen` streams notifications over SSE (see [Listening for notifications](sessions.md#listening-for-notifications-2026-07-28))
- **Methods**: The full list is under [Methods](protocol.md#methods)

### HTTP Status Codes

Most JSON-RPC errors return HTTP 200 with an `error` body. These are the exceptions:

| Status | When | Body |
|--------|------|------|
| 403 | Disallowed `Origin` header, on every version; see [Origin Validation](auth.md#origin-validation) | JSON-RPC `-32000` |
| 403 | A scoped tool called without its scope, on every version; see [Tool Scopes](auth.md#tool-scopes) | JSON-RPC `-32000` plus `WWW-Authenticate: Bearer error="insufficient_scope"` |
| 401 | No `auth=` and the request is not a direct loopback peer with a credential header (an empty or whitespace-only Bearer token is not a credential), or the validator rejects it; with callback sessions, a Bearer `initialize` or a Bearer GET without `Mcp-Session-Id` whose validator set neither `request.state.oauth_client_id` nor `request.state.connection_id` | Auth challenge; for the callback identity case `{"error": "unauthorized", ...}` with `WWW-Authenticate: Bearer realm="mcp"` when `oauth=` is not set (see [Callback Sessions](sessions.md#callback-sessions)) |
| 413 | POST body over `max_body_bytes` | JSON-RPC `-32600`, `id` null |
| 400 | `2026-07-28`: request validation fails, a client capability is missing (`-32021`), a `subscriptions/listen` check fails, or an integer or integral float argument mirrored in an `Mcp-Param-*` header lies beyond +/-(2^53-1) (`-32020`) | JSON-RPC error |
| 400 | Legacy request (POST, GET, DELETE) whose `MCP-Protocol-Version` header names no supported legacy version (a POST notification or client reply gets 202 instead, and an `initialize` with a non-empty body `protocolVersion` is negotiated from the body). On GET and DELETE it is checked after authentication, before any session lookup | JSON-RPC `-32602` "Unsupported protocol version: ..." with `data.supported` and `data.requested` |
| 400 | Legacy request with no `Mcp-Session-Id` header when it needs a session. With a session store, these need one: any JSON-RPC request except `initialize`, the `notifications/initialized` and `notifications/cancelled` notifications, a GET, and a DELETE. With `SessionConfig(callbacks=...)`, these need one: the same POST messages from a Bearer caller, and a DELETE when a `deleter` is set. `initialize`, client replies, and every other notification need no session. With callback sessions, a Bearer GET without the header creates a session and opens its stream; the response carries `Mcp-Session-Id`. | `{"error": "missing_session_id", ...}` |
| 404 | `2026-07-28`: the method cannot be routed | JSON-RPC `-32601` |
| 404 | Legacy request naming a session that is unknown, expired, or owned by another caller (POST, GET, DELETE) | `{"error": "session_not_found", "error_description": "Session <id> not found or expired", "action": "reconnect"}` |
| 405 | A DELETE with a `2026-07-28` or later header, or a GET with one when `SessionConfig(legacy_sse=True)` registers the GET route, before authentication (`Allow: POST`); a DELETE on a router with no session store and no callbacks (`Allow: POST`); a DELETE with callback sessions and no `deleter` (`Allow: GET, POST` with `legacy_sse=True` and a Bearer token, else `Allow: POST`); a legacy GET with callback sessions from a caller without a Bearer token, such as an API-key caller (`Allow: POST`) | `{"error": "method_not_allowed", ...}` |
| 405 | A method with no registered route: any GET without `SessionConfig(legacy_sse=True)`, whatever its headers, or any other verb such as PUT. Starlette answers before the handler runs, so there is no Origin check and no authentication. `Allow` names a registered method, not all of them | `{"detail": "Method Not Allowed"}` |
| 204 | Legacy DELETE removed the session | Empty |
| 500 | A session store or session callback raises on GET or DELETE (a raised `HTTPException` is rendered by FastAPI with its own status instead). On POST a request gets JSON-RPC `-32603` at HTTP 200; a notification or client reply gets 500 (see below). On GET it applies only before the stream opens; a later failure becomes an SSE `event: error` frame | Plain-text server error, not JSON-RPC |
| 500 | A POST notification or client reply whose handling raised an unexpected exception or `MCPError` `-32603` | JSON-RPC error with no `id`, message "Internal error" |
| 400 | A POST notification or client reply whose handling raised any other `MCPError` | JSON-RPC error with no `id` and the error's message |
| 500 | Callback sessions: the id the creator returned cannot be read back by the getter, or is not bound to the caller | `{"error": "internal_error", ...}` |
| Validator's status, or 500 | `AuthConfig.validator` raises an `HTTPException` other than 401 (its status and headers are kept) or any other exception (500), on every verb; rendered by FastAPI, not JSON-RPC; see [When Authentication Fails](auth.md#when-authentication-fails) | FastAPI error response |
| Dependency's status, 422, or 500 | `rate_limit_dependency` raises an `HTTPException` (its status and headers are kept), its parameters fail FastAPI validation (422), or it raises any other exception (500), on every registered verb, before the Origin check | FastAPI error response |
| 429 | Too many open listen or legacy GET streams for one caller | `subscriptions/listen`: JSON-RPC `-32000` with the request `id`; legacy GET: `{"error": "too_many_streams", ...}` |
| 202 | A notification or client reply that is accepted. With sessions, `notifications/initialized` and `notifications/cancelled` need a valid `Mcp-Session-Id` and otherwise get the 400 or 404 above. Also a JSON-mode legacy `tools/call` that the client cancelled with `notifications/cancelled` | Empty |
| 499 | The client disconnected while the request body was being read | An empty `{}` that the client never reads |

**Check order:** The first failure wins. A `rate_limit_dependency` and Starlette's 405 for an unregistered method run before the handler.

- **Every POST:** Origin 403, then 401, then 413, then the JSON and JSON-RPC envelope checks (`-32700` and `-32600`, both at HTTP 200).
- **Legacy POST, next:** Non-object `params` get `-32602` at HTTP 200. Then an unsupported `MCP-Protocol-Version` header gets 400. Then the session check returns 400 for a missing `Mcp-Session-Id`, or 404 for an unknown, expired, or other-caller session. Last, a `tools/call` without the tool's scope gets 403.
- **Failed notification or client reply:** If handling a POST notification or client reply fails (for example the session store raises), the response is HTTP 500 for an unexpected exception or `-32603`, and HTTP 400 for any other `MCPError`. The body is `{"jsonrpc":"2.0","error":{"code":...,"message":...}}` with no `id`. The 500 message is always "Internal error", and `data` is left out. A request keeps `-32603` at HTTP 200 with its `id`.
- **Legacy POST exceptions:** A client reply skips those legacy checks and gets 202. A notification that fails the `params` or version check gets 202 and is dropped. With callback sessions, a Bearer `initialize` creates its session at the session check, so its identity 401 and its 500 come there.
- **`2026-07-28` POST:** The order after the envelope checks is in [Stateless Request Validation and Errors](protocol.md#stateless-request-validation-and-errors).
- **GET and DELETE:** Origin 403, then the `2026-07-28` 405, then 401, then the unsupported-version 400, then the configuration 405s, then the session checks.
- **Session checks on GET:** With a session store: 400, then 404, then 429. With callback sessions, 429 comes first. After it comes the 404, or the identity 401 and the 500 when the GET creates a session.
- **Session checks on DELETE:** 400, then 404.

All codes are in [Error Codes](protocol.md#error-codes).
