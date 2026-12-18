# Authentication and Access Control

Read this page before you deploy. Without an `AuthConfig`, the router accepts only local clients that send a credential header, and every remote request gets HTTP 401. This page covers credential validation, hiding tools per caller, tool scopes, OAuth discovery metadata, and rate limiting.

## Auth Validator

An `AuthConfig.validator` is an async function that decides whether a request may proceed. Pass it as `auth=AuthConfig(validator=...)`. It must be an `async def` (or a callable object whose `__call__` is `async def`) that accepts `(request, api_key, bearer_token)` as three positional arguments; a sync function, a sync wrapper, or a function with another arity raises `ValueError` when the `AuthConfig` is built. It runs on every POST and DELETE to the MCP endpoint, and on GET with `SessionConfig(legacy_sse=True)`, unless the Origin check (403) or the `2026-07-28` check on GET and DELETE (405) rejects the request first. Return a truthy value to accept the caller, or a falsy value to reject it with HTTP 401:

```python
import secrets
from typing import Any

from fastapi import Request

from fastapi_mcp_router import AuthConfig, MCPRouter

VALID_KEY = "sk-production-key"


async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> Any:
    if api_key:
        # Compare bytes: compare_digest raises TypeError on non-ASCII str.
        if not secrets.compare_digest(api_key.encode(), VALID_KEY.encode()):
            return False
        return True
    if bearer_token:
        claims = await validate_oauth_token(bearer_token)  # returns dict or None
        return claims  # dict stored at request.state.auth_context
    return False


mcp = MCPRouter(auth=AuthConfig(validator=auth_validator))
```

The callback receives three positional arguments:

- `request`: the FastAPI `Request`. Set `request.state.connection_id` or `request.state.oauth_client_id` here for a stable per-user identity (see [Session ownership](sessions.md#session-ownership)). Do not read the request body in the validator: it runs before the `max_body_bytes` check.
- `api_key`: value from the `X-API-Key` header, or `None`
- `bearer_token`: token from the `Authorization: Bearer <token>` header, or `None`. An empty or whitespace-only Bearer value is passed as `None`, not `""`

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

### Without a Validator (Local Development)

When no `auth=` is configured, the router accepts a request only when three conditions hold; any other request gets HTTP 401. `request.state.auth_context` is not set.

- **Loopback peer:** The ASGI peer address is a loopback IP (`127.0.0.0/8`, `::1`, or an IPv4-mapped loopback address) or the host `localhost` or `testclient`. A scope with no client address, such as a Unix socket, is not loopback.
- **Credential header present:** The request carries a non-empty `X-API-Key` or `Authorization: Bearer` header. The value is not validated, but a Bearer token that is empty or only whitespace does not count. On a callback-mode GET with `legacy_sse=True`, a caller with an `X-API-Key` and an empty Bearer value gets 405, like any caller without a Bearer token.
- **No forwarded headers:** The request has none of `Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host`, `X-Forwarded-Proto`, `X-Real-IP`, `X-Client-IP`, `Via`, `CF-Connecting-IP`, or `True-Client-IP`. A proxy that sets one makes the request count as remote.

The router logs a warning once per process when it is built without `auth=`, and a second warning once per process on the first rejected remote or proxied request, with or without a credential. A direct loopback client rejected for a missing header gets a 401 whose `error_description` names the headers to send and `auth=`. Remote and proxied clients get the generic description, so they learn nothing about the server's configuration.

**Same-host proxy caveat:** A reverse proxy on the same host connects from loopback. The router can reject it only when the proxy adds one of the forwarded headers listed above, so a proxy that strips them or never sets them makes every remote request look local. Do not rely on the loopback rule behind a proxy; pass `auth=AuthConfig(validator=...)`.

### Behind an Authenticating Gateway

When a gateway or sidecar already authenticates callers, pass a validator that accepts every request the gateway lets through:

```python
async def accept_all(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
    return True  # the gateway authenticated the caller


mcp = MCPRouter(auth=AuthConfig(validator=accept_all))
```

Only do this when nothing but the gateway can reach the endpoint. Caller identity still comes from the credential digest, `oauth_client_id`, or `connection_id`, so set `connection_id` in the validator (see [Session ownership](sessions.md#session-ownership)) when callers need separate sessions; a per-user `connection_id` separates callers even with `oauth_client_id` set.

### When Authentication Fails

The endpoint returns HTTP 401 with a `WWW-Authenticate` header. MCP clients read that header to start an OAuth flow.

- **Default header:** `WWW-Authenticate: Bearer realm="mcp"`. With callback sessions, a Bearer `initialize` or GET with no derivable identity also gets it when `oauth=` is not set. With `oauth=` it gets the protected-resource-metadata challenge described below.
- **With Protected Resource Metadata (PRM):** The header references the PRM URL; see [OAuth Protected Resource Metadata](#oauth-protected-resource-metadata).
- **`scope`:** When `oauth=OAuthConfig(...)` has a non-empty `scopes_supported`, the header also carries `scope="<scopes_supported joined by spaces>"`. It comes from `scopes_supported` only, never from tool scopes (see [Tool Scopes](#tool-scopes)). Each entry must be a valid RFC 6749 scope token (no whitespace, quotes, or backslashes), or `OAuthConfig` raises `ValueError`.

A validator may also raise instead of returning:

- `HTTPException` with status 401: treated like a falsy return, with the standard challenge above. Its own detail and headers are dropped.
- Any other `HTTPException`: passes through, and FastAPI renders it with its own status and headers. Raise one to fail with a specific status.
- Any other exception: HTTP 500.

On POST none of these becomes a JSON-RPC error.

## Origin Validation

The endpoint rejects browser requests from unexpected origins, as the MCP transport spec requires (guards against DNS rebinding). Pass `allowed_origins` to `MCPRouter`:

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

A rejected request gets HTTP 403 with a JSON-RPC error body, `id` null and code `-32000`, whose message names `allowed_origins`. The check runs first inside the handler: before the handler's 405 (DELETE on `2026-07-28`, and GET on `2026-07-28` with `SessionConfig(legacy_sse=True)`) and before authentication, including for `2026-07-28` stateless requests. A `rate_limit_dependency` runs before it. A method with no registered route (GET with `SessionConfig(legacy_sse=False)`, or any other verb) gets Starlette's 405 with no Origin check.

Migration: pass `allowed_origins=[...]` for browser clients on other origins, or `"*"` when another layer validates `Origin`.

## Tool Filtering

Use `ToolFilter` to hide tools based on the request:

```python
from fastapi import Request

from fastapi_mcp_router import ToolFilter


async def my_filter(request: Request) -> list[str] | None:
    auth = getattr(request.state, "auth_context", None)  # set by your validator
    if auth is None or auth.get("role") != "admin":
        return ["admin_tool", "debug_tool"]  # Exclude these tools
    return None  # Include all


mcp = MCPRouter(tool_filter=my_filter)
```

The callback receives the `Request` and returns a list of tool names to exclude, or `None` to include all. A hidden tool disappears from `tools/list`, and calling it fails exactly like calling an unknown tool.

- **Decide on verified data:** Key decisions on a field your validator set, such as `request.state.auth_context["role"]`, never on a client-controlled header. `request.state.auth_context` is unset when there is no `auth=`.
- **When it runs:** After authentication, once per `tools/list` and `tools/call` request in every mode, never for other methods.
- **Hidden tool calls:** Rejected like an unknown tool (HTTP 200, JSON-RPC `-32602`) in every mode. On `2026-07-28` this skips `Mcp-Param-*` header validation.
- **Tasks:** `tasks/get` and `tasks/cancel` never consult the filter. A task stays bound to the caller that created it, so that caller can still read or cancel it after the filter starts hiding the tool.
- **Sync or async:** Either works. A sync filter runs on the event loop, so do I/O in an async filter.
- **Errors:** An exception fails the request with `-32603` (an `MCPError` keeps its code). Exception messages are logged, so they must not contain request values. The filter must not mutate the request.
- **Signature:** The filter is called as `tool_filter(request)`. A filter still declared as `(is_oauth: bool)` is rejected with `ValueError` when the router is built.

## Tool Scopes

Use tool scopes when a caller may see a tool but needs a specific OAuth scope to call it. Declare the scopes a tool needs with `scopes=`, and tell the router how to read the scopes a caller holds with `AuthConfig.granted_scopes`:

```python
from fastapi_mcp_router import AuthConfig, MCPRouter


def read_scopes(auth_context: object) -> list[str]:
    return auth_context["scopes"]  # whatever your validator stored


mcp = MCPRouter(auth=AuthConfig(validator=my_validator, granted_scopes=read_scopes))


@mcp.tool(scopes=["files:write"])
async def delete_file(path: str) -> str:
    """Delete a file."""
    ...
```

- **`scopes=`:** A sequence of scope tokens on `MCPRouter.tool`. The caller must hold every one. Duplicates are removed, keeping first-seen order. A bare string, a set or mapping (order would be undefined), an empty sequence, a non-string item, or a token outside RFC 6749 (`%x21 / %x23-5B / %x5D-7E`) raises `ValueError` at registration.
- **`AuthConfig.granted_scopes`:** A synchronous callable `(auth_context) -> Iterable[str]`, typed as [`ScopeReader`](reference.md#scopereader). It receives the value the validator stored at `request.state.auth_context` and returns the scopes granted to the caller. With no scoped tool, the router enforces nothing.
- **Configuration errors:** `AuthConfig` raises `ValueError` when `granted_scopes` is an `async def` or is not callable. A tool that declares scopes while the router has no `AuthConfig.granted_scopes` raises `ValueError` at registration.
- **Bad reader output:** A reader that returns a string, bytes, or a non-string item fails the request as an unexpected error.
- **Hierarchies:** The library checks exact membership: a tool's scopes must all be in the set the reader returns. It does not interpret hierarchies, wildcards, or prefixes. Expand them in the reader:

```python
HIERARCHY = {"files:admin": {"files:write", "files:read"}, "files:write": {"files:read"}}


def read_scopes(auth_context: dict) -> set[str]:
    granted = set(auth_context["scopes"])
    for scope in list(granted):
        granted |= HIERARCHY.get(scope, set())
    return granted  # a token with files:admin now satisfies scopes=["files:read"]
```

- **`tools/list`:** Scoped tools are listed for every caller that `tool_filter` does not hide them from, and tool scopes are not advertised. Use `tool_filter` to hide a tool from callers.
- **Rejection:** A caller missing a scope gets HTTP 403 with JSON-RPC error `-32000` (`"Insufficient scope"`, `data.requiredScopes` listing every scope the tool declares) and the header `WWW-Authenticate: Bearer error="insufficient_scope", scope="<the tool's scopes joined by spaces>", resource_metadata="<PRM URL>", error_description="..."`. `resource_metadata` appears only when `oauth=` is set. The 403 applies on every protocol version.
- **Check order:** `tool_filter` runs first, so a hidden tool is rejected as unknown (`-32602`) and never as a scope failure. The scope check comes next. On `2026-07-28` requests, stateless request validation (HTTP 400, including `Mcp-Param` header mismatches) and method routability (HTTP 404 `-32601`) also run before the scope check, so a malformed or unroutable request never gets a 403. A caller lacking the scope can therefore see the validation errors for a scoped tool's mapped argument and header names. The scope check runs before any SSE frame is sent and before the handler runs. The reader runs only for a registered, unfiltered tool that declares scopes.
- **Tasks:** A task-augmented call is checked on `tools/call` only. `tasks/get`, `tasks/update`, and `tasks/cancel` do not check scopes; the task stays bound to the caller that created it.
- **Enforcement:** Scopes are enforced only by a router built with `AuthConfig.granted_scopes`.

## OAuth Protected Resource Metadata

Expose an RFC 9728 PRM endpoint for OAuth 2.1 discovery:

```python
from fastapi_mcp_router import MCPRouter, OAuthConfig, create_prm_router

oauth = OAuthConfig(
    base_url="https://api.example.com",
    resource="https://api.example.com/mcp",
    authorization_servers=["https://auth.example.com"],
    scopes_supported=["mcp:read", "mcp:evaluate"],
)
mcp = MCPRouter(oauth=oauth)
app.include_router(mcp, prefix="/mcp")
app.include_router(create_prm_router(oauth))  # Serves /.well-known/oauth-protected-resource/mcp
```

`create_prm_router` registers one route: `/.well-known/oauth-protected-resource` followed by the path of `resource`. A resource without a path, such as `https://api.example.com`, is served at the bare `/.well-known/oauth-protected-resource`. A resource with a path gets no root route. Pass the same `OAuthConfig` to both so 401 responses point at the PRM URL.

The 401 `WWW-Authenticate` header names `{base_url}/.well-known/oauth-protected-resource{resource path}`, the URL `create_prm_router` serves at the app root. `base_url` must share the origin of `resource` and carry no path, or a reverse proxy must map the challenge URL to that route; otherwise clients get a 404. For the config above it is `https://api.example.com/.well-known/oauth-protected-resource/mcp`.

- `resource` must be the public URL clients call, including the mount prefix (`https://api.example.com/mcp` for a router mounted at `/mcp`). The library takes it from `OAuthConfig.resource` and never derives it from the mount path.
- `base_url` is the public URL that serves the metadata document. `OAuthConfig` requires it. The `Host` header is never used.
- `OAuthConfig` raises `ValueError` for a `resource` that is not an absolute http(s) URL with a host. Userinfo, query, fragment, dot segments (`.` or `..`), empty path segments (`//`), whitespace, quotes, backslash, braces, `%`, non-ASCII or non-printable characters, and an unparsable port are rejected too.

## Using fastapi-oauth-server

[`fastapi-oauth-server`](https://github.com/rcrsr/fastapi-oauth-server) issues and verifies the tokens, and this library challenges and hands the token to the `AuthConfig.validator`. Neither package imports the other. The adapter has three arguments and returns the verified claims, or `None` when the request has no bearer token:

```python
import os

from fastapi import FastAPI, Request
from fastapi_oauth_server import OAuthServer

from fastapi_mcp_router import AuthConfig, MCPRouter, OAuthConfig

ISSUER = "https://api.example.com"
RESOURCE = "https://api.example.com/mcp"

app = FastAPI()

oauth = OAuthServer(
    issuer=ISSUER,
    resources=[RESOURCE],
    # HS256 secret of at least 32 bytes.
    signing_key=os.environ["OAUTH_SIGNING_KEY"],
    protected_resource_metadata=True,
    # In production also pass client_store, grant_store and ephemeral_store, because the
    # in-memory stores warn. Configure clients and scopes as in the linked guide.
)


async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> dict | None:
    if bearer_token is None:
        return None
    return await oauth.verify_access_token(bearer_token, resource=RESOURCE)


mcp_router = MCPRouter(
    auth=AuthConfig(validator=auth_validator),
    oauth=OAuthConfig(
        base_url="https://api.example.com",
        resource=RESOURCE,
        authorization_servers=[ISSUER],
    ),
)

app.include_router(oauth.router)  # serves /.well-known/oauth-protected-resource/mcp
app.include_router(mcp_router, prefix="/mcp")
```

See the [router wiring guide](https://github.com/rcrsr/fastapi-oauth-server/blob/main/docs/guide.md#router-wiring) for the full setup.

- **One resource constant:** Share one `RESOURCE` between `OAuthServer(resources=[...])` and `OAuthConfig.resource`, and one `ISSUER` between `OAuthServer(issuer=...)` and `authorization_servers`. It may have a path such as `/mcp`.
- **Serve the document once:** `OAuthServer(protected_resource_metadata=True)` serves the metadata document. Do not also mount `create_prm_router`: both register the same path and Starlette silently uses the first.
- **Check the audience:** A resource server MUST check that the token audience is its own resource (MCP spec). `OAuthServer.verify_access_token(..., resource=RESOURCE)` and `JwksVerifier(resource=RESOURCE)` do. A hand-written validator must check `aud` too.
- **Omit `offline_access`:** Leave `offline_access` out of `scopes_supported`; the MCP `2026-07-28` spec says servers SHOULD NOT advertise it.
- **Let a verifier outage propagate:** When `JwksVerifier` cannot reach its keys it raises `OAuthError` (503). Do not catch it and return `None`: a 401 sends the client back through authorization. A validator exception is rendered by FastAPI, not turned into a JSON-RPC error, on POST, DELETE, and legacy GET alike. An `HTTPException` with status 401 becomes the standard challenge; any other `HTTPException` passes through with its status and headers; anything else is a 500. All fail closed. To fail with a specific status, raise `HTTPException`; a return value can only mean accepted or 401. Map `OAuthError` in the adapter so the 503 and its headers reach the client:

```python
from fastapi import HTTPException
from fastapi_oauth_server import JwksVerifier, OAuthError

verifier = JwksVerifier(issuer=ISSUER, resource=RESOURCE)  # needs fastapi-oauth-server[rs256]


async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> dict | None:
    if bearer_token is None:
        return None
    try:
        return await verifier.verify(bearer_token)
    except OAuthError as e:
        raise HTTPException(e.status_code, headers=e.headers) from e
```

- **Keep sessions across token refresh:** Set `request.state.connection_id` from the claims, for example `f"{claims['sub_type']}:{claims['sub']}"`. Otherwise the caller identity is the SHA-256 digest of the token (see [Session Ownership](sessions.md#session-ownership)), and a refreshed token loses its sessions and tasks.

## Rate Limiting

Pass a FastAPI dependency for rate limiting:

```python
from fastapi import HTTPException


async def rate_limit():
    if over_limit():
        raise HTTPException(status_code=429, detail="Rate limit exceeded")


mcp = MCPRouter(rate_limit_dependency=rate_limit)
```

The dependency runs before every request to the router: POST, DELETE, and GET with `SessionConfig(legacy_sse=True)`.
