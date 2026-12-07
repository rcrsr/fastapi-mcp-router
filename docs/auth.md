# Authentication and Access Control

This page covers credential validation, per-request tool filtering, OAuth discovery metadata, and rate limiting.

## Auth Validator

Pass an `auth_validator` callback to validate credentials on every request:

```python
import secrets
from typing import Any

from fastapi import Request

VALID_KEY = "sk-production-key"


async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> Any:
    if api_key:
        if not secrets.compare_digest(api_key, VALID_KEY):
            return False
        return True
    if bearer_token:
        claims = await validate_oauth_token(bearer_token)  # returns dict or None
        return claims  # dict stored at request.state.auth_context
    return False


mcp = MCPRouter(auth_validator=auth_validator)
```

The callback receives:

- `request`: the FastAPI `Request`. Set `request.state.connection_id` or `request.state.oauth_client_id` here for a stable per-user identity (see [Session ownership](sessions.md#session-ownership)). Do not read the request body in the validator: it runs before the `max_body_bytes` check.
- `api_key`: value from the `X-API-Key` header, or `None`
- `bearer_token`: token from the `Authorization: Bearer <token>` header, or `None`

**Return value semantics:**

- Return a falsy value (`None`, `False`, `0`, `""`, `[]`) — the request is rejected with HTTP 401.
- Return any truthy value — the request proceeds and the value is stored at `request.state.auth_context`.
- Return `True` — backward-compatible path; `request.state.auth_context` is `True`.
- Return a dict (e.g. decoded JWT claims) — `request.state.auth_context` holds the dict, accessible in tool handlers:

```python
@mcp.tool()
async def my_tool(request: Request) -> str:
    ctx = request.state.auth_context  # dict with claims, or True
    user_id = ctx.get("sub") if isinstance(ctx, dict) else None
    return f"Hello {user_id}"
```

When no `auth_validator` is configured, the router accepts a request only when three conditions hold; any other request gets HTTP 401. `request.state.auth_context` is not set.

- **Loopback peer:** The ASGI peer address is a loopback IP (`127.0.0.0/8`, `::1`, or an IPv4-mapped loopback address) or the host `localhost` or `testclient`. A scope with no client address, such as a Unix socket, is not loopback.
- **Credential header present:** The request carries a non-empty `X-API-Key` or `Authorization: Bearer` header. The value is not validated.
- **No forwarded headers:** The request has none of `Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host`, `X-Forwarded-Proto`, `X-Real-IP`, `X-Client-IP`, `Via`, `CF-Connecting-IP`, or `True-Client-IP`. A proxy that sets one makes the request count as remote.

The router logs a warning once per process when it is built without an `auth_validator`, and a second warning once per process on the first rejected remote or proxied request.

**Same-host proxy caveat:** A reverse proxy on the same host connects from loopback. The router can reject it only when the proxy adds one of the forwarded headers listed above, so a proxy that strips them or never sets them makes every remote request look local. Do not rely on the loopback rule behind a proxy; pass an `auth_validator`.

**Gateway-authenticated deployments:** When a gateway or sidecar already authenticates callers, pass a validator that accepts every request the gateway lets through:

```python
async def accept_all(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
    return True  # the gateway authenticated the caller


mcp = MCPRouter(auth_validator=accept_all)
```

Only do this when nothing but the gateway can reach the endpoint. Caller identity still comes from the credential digest, `oauth_client_id`, or `connection_id`, so set `connection_id` in the validator (see [Session ownership](sessions.md#session-ownership)) when callers need separate sessions; a per-user `connection_id` separates callers even with `oauth_client_id` set.

Authentication applies to POST, GET, and DELETE on the MCP endpoint.

When authentication fails, the endpoint returns HTTP 401 with a `WWW-Authenticate` header. If a PRM (Protected Resource Metadata) URL is configured, the header references that URL; otherwise the header is `WWW-Authenticate: Bearer realm="mcp"`.

## Origin Validation

The endpoint rejects browser requests from unexpected origins, as the MCP transport spec requires (guards against DNS rebinding). Pass `allowed_origins` to `create_mcp_router()` or `MCPRouter`:

```python
mcp = MCPRouter(allowed_origins=["https://app.example.com"])
```

Rules:

- A request with no `Origin` header is allowed.
- `localhost`, `127.0.0.1`, and `[::1]` are always allowed, on any scheme and port (exact hostname match).
- Any other `Origin` must match an `allowed_origins` entry as a whole `scheme://host[:port]`. Scheme and host compare in lowercase, and a default port (80 for `http`, 443 for `https`) is dropped.
- `Origin: null` and malformed values (a path, query, backslash, userinfo, or an empty or unparsable port) are rejected.
- `"*"` (or `["*"]`) disables the check; use it only when another layer validates `Origin`.
- `None` (the default) and `[]` allow loopback only.

A rejected request gets HTTP 403 with a JSON-RPC error body, `id` null and code `-32000`, whose message names `allowed_origins`. The check runs first inside the handler: before the handler's 405 (GET and DELETE on `2026-07-28`) and before authentication, including for `2026-07-28` stateless requests. A `rate_limit_dependency` runs before it. A method with no registered route (GET with `legacy_sse=False`, or any other verb) gets Starlette's 405 with no Origin check.

Migration: pass `allowed_origins=[...]` for browser clients on other origins, or `"*"` when another layer validates `Origin`.

## Tool Filtering

Use `ToolFilter` to hide tools based on the request:

```python
from fastapi import Request

from fastapi_mcp_router import ToolFilter


async def my_filter(request: Request) -> list[str] | None:
    auth = getattr(request.state, "auth_context", None)  # set by your auth_validator
    if auth is None or auth.get("role") != "admin":
        return ["admin_tool", "debug_tool"]  # Exclude these tools
    return None  # Include all


mcp = MCPRouter(tool_filter=my_filter)
```

The callback receives the `Request` and returns a list of tool names to exclude, or `None` to include all. It reads headers and `request.state.auth_context` (unset when there is no `auth_validator`). The filter may be sync or async; a sync filter runs on the event loop, so do I/O in an async filter. It runs after authentication. Key decisions on a field your `auth_validator` set, such as `request.state.auth_context["role"]`, never on a client-controlled header. The filter must not mutate the request, and exception messages are logged, so they must not contain request values.

The filter is called as `tool_filter(request)`: a filter still declared as `(is_oauth: bool)` is rejected with `ValueError` when the router is built. It runs only at `tools/list` and `tools/call`. `tasks/get` and `tasks/cancel` never consult it: a task stays bound to the caller that created it, so that caller can still read or cancel it after the filter starts hiding the tool.

The filter is enforced on `tools/call` as well as `tools/list`. Calling an excluded tool is rejected exactly like an unknown tool (HTTP 200, JSON-RPC `-32602`) in every mode, and on 2026-07-28 it skips `Mcp-Param-*` header validation. The callback runs once per `tools/list` and `tools/call` request in every mode, never for other methods. An exception fails the request with `-32603` (an `MCPError` keeps its code).

## OAuth Protected Resource Metadata

Expose an RFC 9728 PRM endpoint for OAuth 2.1 discovery:

```python
from fastapi_mcp_router import create_prm_router

prm = create_prm_router(
    {
        "resource": "https://api.example.com/mcp",
        "authorization_servers": ["https://auth.example.com"],
        "scopes_supported": ["mcp:read", "mcp:evaluate"],
    }
)
app.include_router(prm)  # Mounts at /.well-known/oauth-protected-resource
```

Pass the same document and the public origin to the router so 401 responses point at the PRM URL:

```python
mcp_router = create_mcp_router(registry, base_url="https://api.example.com", oauth_resource_metadata=prm_doc)
```

The `base_url` parameter controls the PRM URL in `WWW-Authenticate` headers and is required with `oauth_resource_metadata`: construction raises `ValueError` without it. The `Host` header is never used.

## Rate Limiting

Pass a FastAPI dependency for rate limiting:

```python
from fastapi import HTTPException


async def rate_limit():
    if over_limit():
        raise HTTPException(status_code=429, detail="Rate limit exceeded")


mcp = MCPRouter(rate_limit_dependency=rate_limit)
```

The dependency runs before every request to the router: POST, DELETE, and GET with `legacy_sse=True`.
