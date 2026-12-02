# API Reference

Complete reference for all 30 public exports from `fastapi_mcp_router`.

## MCPRouter

```python
from fastapi_mcp_router import MCPRouter
```

`APIRouter` subclass with built-in tool, resource, and prompt registries. Creates all MCP endpoints on construction.

### Constructor

```python
MCPRouter(
    *,
    auth_validator: AuthValidator | None = None,
    session_store: SessionStore | None = None,
    session_getter: SessionGetter | None = None,
    session_creator: SessionCreator | None = None,
    event_subscriber: EventSubscriber | None = None,
    tool_filter: ToolFilter | None = None,
    server_info: ServerInfo | None = None,
    base_url: str | None = None,
    oauth_resource_metadata: dict[str, object] | None = None,
    rate_limit_dependency: Callable[..., Awaitable[None]] | None = None,
    sampling_enabled: bool = False,
    completion_handler: Callable[..., Awaitable[object]] | None = None,
    legacy_sse: bool = False,
    enable_telemetry: bool = True,
    request_state_secret: str | bytes | None = None,
    request_state_ttl_seconds: int = 300,
    max_listen_streams_per_caller: int | None = 10,
    max_tasks_per_caller: int | None = 100,
    task_store: TaskStore | None = None,
    extensions: dict[str, dict[str, object]] | None = None,
)
```

All parameters are keyword-only.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `auth_validator` | `AuthValidator \| None` | `None` | Callback `(api_key, bearer_token) -> Any`. Falsy return (e.g. `None`, `False`) → 401 with `WWW-Authenticate: Bearer` header. Truthy return → stored at `request.state.auth_context`. |
| `session_store` | `SessionStore \| None` | `None` | Session persistence backend |
| `session_getter` | `SessionGetter \| None` | `None` | Legacy session retrieval callback |
| `session_creator` | `SessionCreator \| None` | `None` | Legacy session creation callback |
| `event_subscriber` | `EventSubscriber \| None` | `None` | SSE event source callback |
| `tool_filter` | `ToolFilter \| None` | `None` | Per-connection tool filtering |
| `server_info` | `ServerInfo \| None` | `None` | Server metadata for initialize |
| `base_url` | `str \| None` | `None` | Base URL for PRM discovery |
| `oauth_resource_metadata` | `dict \| None` | `None` | RFC 9728 PRM metadata |
| `rate_limit_dependency` | `Callable \| None` | `None` | FastAPI rate limit dependency |
| `sampling_enabled` | `bool` | `False` | Enable server-to-client sampling |
| `completion_handler` | `Callable[..., Awaitable[object]] \| None` | `None` | Async `(ref, argument)` callback serving `completion/complete`; its presence advertises the `completions` capability on `server/discover` |
| `legacy_sse` | `bool` | `False` | Register GET endpoint for legacy SSE transport |
| `enable_telemetry` | `bool` | `True` | Emit OTel spans and counters when `opentelemetry-api` is installed |
| `extract_trace_context` | `bool` | `True` | Use `traceparent` and `tracestate` from `tools/call` `params._meta` as the parent of the tool span. These values are client-controlled; set `False` for untrusted clients |
| `extract_baggage` | `bool` | `False` | Also extract `baggage` from `params._meta` (it propagates to downstream services, so it is opt-in); only applies when `extract_trace_context` and `enable_telemetry` are true |
| `request_state_secret` | `str \| bytes \| None` | `None` | HMAC key (at least 32 bytes; `str` is UTF-8 encoded) signing `requestState` for `2026-07-28` input-required results. `None` generates a random key per router and logs a warning on the first input-required result; set it for multi-worker and Lambda deployments |
| `request_state_ttl_seconds` | `int` | `300` | Seconds a `requestState` stays valid. Tokens are signed, not encrypted (elicited content is readable by anyone who sees the token) and not single-use, so handlers must treat replayed answers as possibly stale |
| `max_listen_streams_per_caller` | `int \| None` | `10` | Maximum open `subscriptions/listen` streams per caller (anonymous callers share one count); `None` is unlimited. Over the limit the request fails with `-32000` at HTTP 429. Counted per process (per worker), not across workers |
| `max_tasks_per_caller` | `int \| None` | `100` | Maximum non-terminal tasks one caller may hold when the tasks extension is enabled (anonymous callers share one count); `None` is unlimited. Over the limit `ctx.start_task()` raises `MCPError` `-32000`. Each caller also retains at most twice this many records (finished ones are evicted oldest first, and only active tasks cause rejection). Counted per task store (per process with the default) |
| `task_store` | `TaskStore \| None` | `None` | Where task records live when the tasks extension is enabled. `None` uses a new `InMemoryTaskStore`, so tasks are per process. Requires the `TASKS_EXTENSION` key in `extensions`. Only task state is shared through a custom store; see [Tasks extension](#tasks-extension-iomodelcontextprotocoltasks) |
| `extensions` | `dict[str, dict[str, object]] \| None` | `None` | Extension settings keyed by extension identifier, advertised as `capabilities.extensions` in `server/discover` and in `initialize` (except the tasks key, which `initialize` omits). Deep-copied at construction. `None` or `{}` omits `capabilities.extensions` entirely |

**Raises:**
- `ValueError` if `sampling_enabled=True` and `session_store` is `None`
- `ValueError` if `request_state_secret` is shorter than 32 bytes
- `ValueError` if `request_state_ttl_seconds` is not greater than 0
- `ValueError` if `max_listen_streams_per_caller` is not a positive int or `None`
- `ValueError` if `max_tasks_per_caller` is not a positive int or `None`
- `ValueError` if `task_store` is given without the `TASKS_EXTENSION` key in `extensions`
- `ValueError` if `extensions` is not a dict or `None`, a key is not a non-empty string, a value is not a dict, or the mapping is not JSON-serializable

### Methods

#### tool()

```python
MCPRouter.tool(
    name: str | None = None,
    description: str | None = None,
    input_schema: dict | None = None,
    annotations: dict | None = None,
    output_schema: dict | None = None,
    title: str | None = None,
    icons: list[dict] | None = None,
    task_support: Literal["forbidden", "optional", "required"] = "forbidden",
) -> Callable
```

Decorator. Registers an async function as an MCP tool. Delegates to internal `MCPToolRegistry`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `name` | Function name | Tool identifier |
| `description` | Docstring | Tool description |
| `input_schema` | Auto-generated | JSON Schema for parameters |
| `annotations` | `None` | MCP tool annotations (e.g., `{"readOnlyHint": True}`) |
| `output_schema` | `None` | JSON Schema for the structured result; enables `structuredContent`. Neither `outputSchema` nor `structuredContent` is emitted on `2025-03-26` (including requests with no session and no version header); the tool still returns text |
| `title` | `None` | Human-readable tool title |
| `icons` | `None` | List of icon dicts (`src`, `mimeType`, `sizes`, and optional `theme` of `"light"` or `"dark"`); see [Icon](#icon) |
| `task_support` | `"forbidden"` | Whether the tool may run as a task: `"forbidden"`, `"optional"`, or `"required"`; `"required"` only checks the client declaration and does not force `start_task()`. See [Tasks extension](#tasks-extension-iomodelcontextprotocoltasks) |

**Raises:** `TypeError` if the function is not async. `ValueError` if `task_support` is not one of the three values, or is not `"forbidden"` and the function has no `ToolContext` parameter. `ValueError` if `task_support` is not `"forbidden"` and `TASKS_EXTENSION` is not in the router's `extensions`.

#### resource()

```python
MCPRouter.resource(
    uri: str,
    name: str | None = None,
    description: str | None = None,
    mime_type: str | None = None,
    icons: list[dict] | None = None,
) -> Callable
```

Decorator. Registers an async function as an MCP resource handler. URI supports simple `{name}` placeholders only; other RFC 6570 expressions (e.g. `{+path}`, `{?q}`, `{a,b}`) raise `ValueError` at registration.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `uri` | (required) | URI or URI template string |
| `name` | Function name | Resource display name |
| `description` | Docstring | Resource description |
| `mime_type` | `None` | MIME type for the content |
| `icons` | `None` | List of icon descriptor dicts, forwarded to `ResourceRegistry.resource()` (see [ResourceRegistry](#resourceregistry) below) |

**Raises:** `TypeError` if the function is not async; `ValueError` if the URI contains anything other than simple `{name}` placeholders.

#### prompt()

```python
MCPRouter.prompt(
    name: str | None = None,
    description: str | None = None,
    arguments: list[dict] | None = None,
    icons: list[dict] | None = None,
) -> Callable
```

Decorator. Registers a sync or async function as an MCP prompt. Arguments are auto-generated from the function signature.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `name` | Function name | Prompt identifier |
| `description` | Docstring | Prompt description |
| `arguments` | `None` | Reserved for future use |
| `icons` | `None` | List of icon descriptor dicts, forwarded to `PromptRegistry.prompt()` (see [PromptRegistry](#promptregistry) below) |

#### add_resource_provider()

```python
MCPRouter.add_resource_provider(uri_prefix: str, provider: ResourceProvider) -> None
```

Registers a `ResourceProvider` for all URIs starting with `uri_prefix`.

#### shutdown()

```python
async MCPRouter.shutdown() -> None
```

Sets the router's internal shutdown event, signaling active SSE generator loops to exit gracefully (each yields a `: server-shutdown` comment before closing). Call from a FastAPI lifespan handler:

```python
from contextlib import asynccontextmanager
from fastapi import FastAPI


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await mcp.shutdown()


app = FastAPI(lifespan=lifespan)
```

#### Notification triggers

All four methods are no-ops when no `session_store` was configured (stateless mode never enqueues notifications). They enqueue a JSON-RPC notification onto every live session's message queue (or, for `notify_resource_updated`, onto the queues of sessions subscribed to that specific URI); delivery happens the next time each session drains its queue (e.g. on the SSE stream or a subsequent `dequeue_messages` call). Each `2026-07-28` `subscriptions/listen` stream owns such a session, so the notifications also reach those streams, filtered by the keys the stream subscribed to (`toolsListChanged`, `promptsListChanged`, `resourcesListChanged`, or the URIs in `resourceSubscriptions`). See [subscriptions/listen](#subscriptionslisten).

```python
async MCPRouter.notify_tools_list_changed() -> None
async MCPRouter.notify_resources_list_changed() -> None
async MCPRouter.notify_prompts_list_changed() -> None
async MCPRouter.notify_resource_updated(uri: str) -> None
```

| Method | Notification method emitted | Trigger example |
|--------|------------------------------|------------------|
| `notify_tools_list_changed()` | `notifications/tools/list_changed` | After registering/removing a tool at runtime |
| `notify_resources_list_changed()` | `notifications/resources/list_changed` | After adding/removing a resource |
| `notify_prompts_list_changed()` | `notifications/prompts/list_changed` | After adding/removing a prompt |
| `notify_resource_updated(uri)` | `notifications/resources/updated` (params `{"uri": uri}`) | After the content behind a subscribed resource URI changes |

**Example:**

```python
mcp = MCPRouter(session_store=InMemorySessionStore())


@mcp.tool()
async def refresh_catalog() -> dict:
    """Reload the tool catalog and tell connected clients."""
    # ... mutate registered tools/resources here ...
    await mcp.notify_tools_list_changed()
    return {"status": "refreshed"}


@mcp.resource("file:///data/report.txt")
async def report() -> str:
    return "latest report contents"


async def on_report_change() -> None:
    await mcp.notify_resource_updated("file:///data/report.txt")
```

**Raises:** `MCPError(-32603)` only if the underlying `SessionStore` lookup itself fails (e.g. an unreachable Redis backend). Failure to enqueue onto an individual session's queue is logged and does not stop delivery to the remaining sessions.

---

## create_mcp_router()

```python
from fastapi_mcp_router import create_mcp_router
```

Factory function returning a configured `APIRouter` with MCP endpoints.

```python
create_mcp_router(
    registry: MCPToolRegistry,
    *,
    rate_limit_dependency: Callable | None = None,
    auth_validator: AuthValidator | None = None,
    base_url: str | None = None,
    session_getter: SessionGetter | None = None,
    session_creator: SessionCreator | None = None,
    tool_filter: ToolFilter | None = None,
    server_info: ServerInfo | None = None,
    event_subscriber: EventSubscriber | None = None,
    oauth_resource_metadata: dict | None = None,
    session_store: SessionStore | None = None,
    resource_registry: ResourceRegistry | None = None,
    prompt_registry: PromptRegistry | None = None,
    sampling_enabled: bool = False,
    completion_handler: Callable | None = None,
    legacy_sse: bool = False,
    enable_telemetry: bool = True,
    shutdown_event: asyncio.Event | None = None,
    request_state_secret: str | bytes | None = None,
    request_state_ttl_seconds: int = 300,
    max_listen_streams_per_caller: int | None = 10,
    max_tasks_per_caller: int | None = 100,
    task_store: TaskStore | None = None,
    extensions: dict[str, dict[str, object]] | None = None,
) -> APIRouter
```

Parameters after `registry` are keyword-only.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `registry` | `MCPToolRegistry` | (required) | Tool registry |
| `rate_limit_dependency` | `Callable \| None` | `None` | FastAPI rate limit dependency |
| `auth_validator` | `AuthValidator \| None` | `None` | Callback `(api_key, bearer_token) -> Any`. Falsy return (e.g. `None`, `False`) → 401 with `WWW-Authenticate: Bearer` header. Truthy return → stored at `request.state.auth_context`. |
| `base_url` | `str \| None` | `None` | Base URL for PRM headers |
| `session_getter` | `SessionGetter \| None` | `None` | Legacy session retrieval |
| `session_creator` | `SessionCreator \| None` | `None` | Legacy session creation |
| `tool_filter` | `ToolFilter \| None` | `None` | `(is_oauth) -> list[str] \| None` |
| `server_info` | `ServerInfo \| None` | `None` | Server metadata |
| `event_subscriber` | `EventSubscriber \| None` | `None` | SSE event source |
| `oauth_resource_metadata` | `dict \| None` | `None` | RFC 9728 PRM fields |
| `session_store` | `SessionStore \| None` | `None` | Session persistence |
| `resource_registry` | `ResourceRegistry \| None` | `None` | Resource registry |
| `prompt_registry` | `PromptRegistry \| None` | `None` | Prompt registry |
| `sampling_enabled` | `bool` | `False` | Enable sampling |
| `completion_handler` | `Callable \| None` | `None` | `(ref, argument) -> dict` |
| `legacy_sse` | `bool` | `False` | Register GET endpoint for legacy SSE transport |
| `enable_telemetry` | `bool` | `True` | Emit OTel spans and counters when `opentelemetry-api` is installed |
| `extract_trace_context` | `bool` | `True` | Use `traceparent` and `tracestate` from `tools/call` `params._meta` as the parent of the tool span. These values are client-controlled; set `False` for untrusted clients |
| `extract_baggage` | `bool` | `False` | Also extract `baggage` from `params._meta` (it propagates to downstream services, so it is opt-in); only applies when `extract_trace_context` and `enable_telemetry` are true |
| `shutdown_event` | `asyncio.Event \| None` | `None` | Signaled to gracefully close active SSE streams (set via `MCPRouter.shutdown()`). Setting it also cancels running task handlers, on any event loop, within the poll interval |
| `request_state_secret` | `str \| bytes \| None` | `None` | HMAC key (at least 32 bytes) signing `requestState`; see `MCPRouter` |
| `request_state_ttl_seconds` | `int` | `300` | Seconds a `requestState` stays valid; see `MCPRouter` |
| `max_listen_streams_per_caller` | `int \| None` | `10` | Open `subscriptions/listen` streams allowed per caller, per process; see `MCPRouter` |
| `max_tasks_per_caller` | `int \| None` | `100` | Non-terminal tasks allowed per caller, per task store (per process with the default); see `MCPRouter` |
| `task_store` | `TaskStore \| None` | `None` | Where task records live; see `MCPRouter`. Requires the tasks extension in `extensions` |
| `extensions` | `dict[str, dict[str, object]] \| None` | `None` | Extension capabilities; see `MCPRouter`. Raises `ValueError` for the same invalid inputs |

**Returns:** `APIRouter` — mount with `app.include_router(router, prefix="/mcp")`.

**Raises:**
- `ValueError` if both `session_store` and `session_getter` are provided
- `ValueError` if `sampling_enabled=True` and `session_store` is `None`
- `ValueError` if `oauth_resource_metadata` is missing `resource` or `authorization_servers`
- `ValueError` if `task_store` is given without the `TASKS_EXTENSION` key in `extensions`

### Pagination

`tools/list`, `resources/list`, `resources/templates/list`, and `prompts/list` all accept an optional `cursor` param and return an opaque `nextCursor` when more items remain. Cursors are base64-encoded offsets (`fastapi_mcp_router.protocol.encode_cursor`/`paginate`) and are not stable across list mutations. Page size defaults to 100 items.

`resources/list` returns only `resources`; templates are served by `resources/templates/list`.

**Request (first page):**

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/list",
  "params": {}
}
```

**Response (more items remain):**

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "result": {
    "tools": [ /* up to 100 tool definitions */ ],
    "nextCursor": "AAAAAAAAAGQ="
  }
}
```

**Request (next page, using the returned cursor):**

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tools/list",
  "params": {"cursor": "AAAAAAAAAGQ="}
}
```

When this is the final page, `nextCursor` is omitted from the result. A malformed or undecodable `cursor` raises `MCPError(-32602, "Invalid params: malformed pagination cursor")`.

### Protocol version negotiation

Each POST is classified per request as **stateless** (2026-07-28 and later) or **legacy** (everything else). There is no flag; the classification is always on.

The requested version is the trimmed `MCP-Protocol-Version` header, else `params._meta["io.modelcontextprotocol/protocolVersion"]`. A request is stateless when:

- the version is date-shaped (`YYYY-MM-DD`) and `>= 2026-07-28`, or
- the version is not date-shaped and `params._meta` carries the `io.modelcontextprotocol/protocolVersion` key.

Anything else is legacy and runs the 2025 negotiation described below, unchanged. A request that names no version at all is legacy and defaults to `2025-03-26`.

#### Legacy negotiation (2025-03-26 to 2025-11-25)

Negotiation is driven by the `MCP-Protocol-Version` HTTP header (`_validate_protocol_version`). The router does not reject unknown or future-looking values outright. It **clamps** the requested version to the highest version in its legacy whitelist that is `<=` the requested version, using ISO-date lexicographic comparison (`_negotiate_protocol_version`, whitelist in `_SUPPORTED_PROTOCOL_VERSIONS`).

The `protocolVersion` field inside the `initialize` request params is accepted but never read. The response's `protocolVersion` is always the header-negotiated value, which may differ from whatever the client placed in `params.protocolVersion`.

Legacy whitelist (highest to lowest): `2025-11-25`, `2025-06-18`, `2025-03-26`.

| `MCP-Protocol-Version` header | Negotiated version | Why |
|---|---|---|
| *(absent/missing)* | `2025-03-26` | Missing header defaults to `2025-03-26` before negotiation |
| `2025-11-25` | `2025-11-25` | Exact match |
| `2025-06-18` | `2025-06-18` | Exact match |
| `2025-08-01` (unknown, between supported versions) | `2025-06-18` | Highest supported version `<=` requested |
| `2025-03-26` | `2025-03-26` | Exact match, lowest supported version |
| `2024-01-01` (below all supported versions) | *(rejected)* | Raises `MCPError(-32602, "Unsupported protocol version: ...")` with `data.supported` listing the whitelist |

The negotiated version is never the raw client string unless it exactly matches a supported version. Content blocks gated to `2025-11-25` (`image`, `audio`, `resource_link`) are included only when the negotiated version is `2025-11-25` or later.

#### Stateless negotiation (2026-07-28)

Stateless versions are never clamped. The only stateless version is `2026-07-28`; any other stateless-classified version (for example `2026-09-01`, or `draft` with the `_meta` key) is rejected with HTTP 400, code `-32022`, and `data` of `{"supported": [...], "requested": "<version>"}`. `supported` lists every version the server speaks, newest first: `2026-07-28`, `2025-11-25`, `2025-06-18`, `2025-03-26`.

There is no `initialize` handshake and no `Mcp-Session-Id`: the session store is not touched, except by `subscriptions/listen` (below), and no session header is returned. The version, client capabilities, and routing headers travel with every request. `initialize`, `ping`, `logging/setLevel`, `resources/subscribe`, and `resources/unsubscribe` are not routable on a stateless version; `subscriptions/listen` replaces the subscribe methods. GET and DELETE on the MCP endpoint (with a stateless `MCP-Protocol-Version` header) return HTTP 405 with `Allow: POST`, without authenticating. A legacy DELETE does authenticate: missing or invalid credentials return 401, and a session owned by a different caller returns 404. On POST, authentication runs first, exactly as for legacy requests.

#### subscriptions/listen

Available on `2026-07-28` only when a `session_store` is configured (otherwise `-32601`). The POST must send `Accept: text/event-stream` (otherwise HTTP 400, `-32600`) and `params.notifications`, an object with these optional keys:

| Key | Type | Effect |
|-----|------|--------|
| `toolsListChanged` | `bool` | Deliver `notifications/tools/list_changed` |
| `promptsListChanged` | `bool` | Deliver `notifications/prompts/list_changed` (honored only when prompts are offered) |
| `resourcesListChanged` | `bool` | Deliver `notifications/resources/list_changed` |
| `resourceSubscriptions` | `list[str]` | Deliver `notifications/resources/updated` for these URIs (at most 100; honored only when resources are offered) |
| `taskIds` | `list[str]` | Tasks extension only: deliver `notifications/tasks` for these task ids (at most 100). Only the caller's unexpired tasks in the task store are agreed; unknown, foreign, and expired ids are silently omitted |

Invalid `notifications` params or more than 100 URIs return `-32602` at HTTP 200 (unlike other stateless validation errors, which return 400). With the tasks extension enabled, a `taskIds` key (even `[]`) from a client that did not declare the extension returns `-32021` at HTTP 400; a value that is not an array of strings, or more than 100 ids, returns `-32602` at HTTP 200. Without the tasks extension, `taskIds` is ignored like any unknown key. After the acknowledgement, the stream sends one `notifications/tasks` snapshot per agreed task, then one per later status change. The acknowledgement echoes `taskIds` only when at least one id was agreed. A non-string, non-integer request `id` returns `-32600` at HTTP 400. A caller over `max_listen_streams_per_caller` open streams gets `-32000` at HTTP 429. The first frame is `notifications/subscriptions/acknowledged` whose `params.notifications` lists exactly what the server honors. Every frame carries `_meta["io.modelcontextprotocol/subscriptionId"]` equal to the request id. The stream sends `: keepalive` comments every 30 seconds (or every half store TTL when that is shorter), which also refresh the session TTL. A store error mid-stream ends it with a JSON-RPC error frame. It ends with a `complete` result when the router's shutdown event is set or the session expires. When the client disconnects, the stream just ends (no frame is sent) and the session is deleted.

Each stream creates a `2026-07-28` session in the store, owned by the caller, and deletes it when the stream ends. It appears in `SessionStore.list_sessions()` and is told apart from stateful sessions by `protocol_version`. The router polls the session queue once per second, so delivery can lag a `notify_*` call by about one second.

#### Stateless request validation and errors

Validation runs before dispatch, in this order; the first failure wins. Requests with no `id` (notifications) and client replies return 202 and skip validation.

| # | Check | HTTP | Code |
|---|---|---|---|
| 1 | `MCP-Protocol-Version` header missing | 400 | `-32020` (HeaderMismatch) |
| 2 | `params._meta` missing or not an object | 400 | `-32602` |
| 3 | `_meta["io.modelcontextprotocol/protocolVersion"]` missing or not a non-empty string | 400 | `-32602` |
| 4 | `_meta["io.modelcontextprotocol/clientCapabilities"]` missing or not an object | 400 | `-32602` |
| 5 | Header version differs from `_meta` version | 400 | `-32020` |
| 6 | Version not supported | 400 | `-32022`, `data.supported` and `data.requested` |
| 7 | `Mcp-Method` header missing or different from the body `method` | 400 | `-32020` |
| 8 | `Mcp-Name` header missing or different from `params.name` (`tools/call`, `prompts/get`) or `params.uri` (`resources/read`) or `params.taskId` (`tasks/get`, `tasks/update`, `tasks/cancel`; tasks extension enabled only) | 400 | `-32020` |
| 9 | `Mcp-Param-*` header disagrees with its `x-mcp-header` argument (`tools/call` only; skipped for tools excluded by `tool_filter`, which fall through to step 13) | 400 | `-32020` |
| 10 | `_meta["io.modelcontextprotocol/logLevel"]` present but not a valid level | 400 | `-32602` |
| 11 | Method not routable (unknown, `initialize`, `ping`, `logging/setLevel`, or a feature that is not configured) | 404 | `-32601` |
| 12 | Tool needs a client capability that `clientCapabilities` did not declare (raised by `ctx.sample()` / `ctx.elicit()` / `ctx.elicit_url()`, or a `tasks/*` call or `required`-task tool call without the tasks extension declared) | 400 if no SSE frame has been sent yet, otherwise carried in the SSE stream | `-32021`, `data.requiredCapabilities` (`{"elicitation": {"form": {}}}` for `ctx.elicit()` when the client declared only `url`; `{"elicitation": {"url": {}}}` for `ctx.elicit_url()` without `url`) |
| 13 | Any other JSON-RPC error (unknown tool name `-32602`, invalid params, `ToolError`, internal error) | 200 | as raised |

Every error response is a JSON-RPC envelope echoing the request `id`.

#### Stateless results

- Every result carries `resultType: "complete"` unless the handler already set a `resultType`.
- `server/discover`, `tools/list`, `prompts/list`, `resources/list`, `resources/templates/list`, and `resources/read` results also carry `ttlMs: 0` and `cacheScope: "private"` unless already set. These values are fixed; there is no configuration option.
- `tools/list` returns tools in registration order.
- A missing resource returns `-32602` with `data: {"uri": "<uri>"}` (all protocol versions).

#### server/discover

`server/discover` is a stateless-only method. Its result:

```json
{
  "supportedVersions": ["2026-07-28", "2025-11-25", "2025-06-18", "2025-03-26"],
  "capabilities": {"tools": {}, "logging": {}},
  "_meta": {"io.modelcontextprotocol/serverInfo": {"name": "my-server", "version": "1.0.0"}},
  "resultType": "complete",
  "ttlMs": 0,
  "cacheScope": "private"
}
```

`capabilities` lists `tools` and `logging` always, plus `resources`, `prompts`, and `completions` when those features are configured. When a `session_store` is set, `tools` and `prompts` also carry `listChanged: true`, and `resources` carries `subscribe: true` and `listChanged: true` (on `2026-07-28`, `subscribe` means resource subscriptions through `subscriptions/listen` `resourceSubscriptions`; `resources/subscribe` itself is not routable); the example above shows the shape without a store. The same table decides which methods are routable. The server info is the default name/version merged with the router's `server_info`.

#### x-mcp-header rules

A tool input property annotated with `x-mcp-header` is mirrored by the client into an `Mcp-Param-<Name>` request header. Declare it with `Annotated[str, Field(json_schema_extra={"x-mcp-header": "Region"})]` or in an explicit `input_schema`. The router stores the property-to-header map on the tool definition.

Registration fails with `ValueError` when:

- the value is not a non-empty string, or is not a valid HTTP token (only letters, digits and ``!#$%&'*+-.^_`|~``);
- two properties on the same tool use the same name (compared ignoring case);
- the property type is not `string`, `integer`, `number`, or `boolean`.

On `tools/call`, for every mapped property:

- the header value is compared with the body value: strings raw, other types as their JSON text (`true`, `42`, `1.5`);
- a value wrapped as `=?base64?<data>?=` is decoded strictly; bad characters, bad padding, or non-UTF-8 content are rejected;
- a header omitted while the body has a value, or sent while the body has none, is rejected;
- header names are case-insensitive, values are case-sensitive, and surrounding whitespace is trimmed.

Any rejection is HTTP 400 with `-32020`.

---

#### Tasks extension (io.modelcontextprotocol/tasks)

`TASKS_EXTENSION` is the exported constant for the extension identifier `"io.modelcontextprotocol/tasks"`.

Enabled only when `TASKS_EXTENSION` (`"io.modelcontextprotocol/tasks"`) is a key of `extensions`, and only on stateless versions. It is never advertised as `capabilities.tasks`, and legacy `initialize` omits the key. A client declares it with `_meta` `clientCapabilities.extensions` containing the key.

- **`task_support`:** see `MCPRouter.tool()`. `"required"` is enforced only by the client-declaration check (`-32021`); it does not force the handler to call `start_task()`, and a handler that never calls it returns a plain result. On a legacy version the tool runs synchronously. `MCPRouter.tool` raises `ValueError` for a non-`"forbidden"` `task_support` without `TASKS_EXTENSION` in `extensions`; `create_mcp_router` logs one warning per tool per router, at construction for tools already registered and on the first `tools/call` for tools registered later. `tools/list` emits `execution: {"taskSupport": value}` only on stateless versions, with tasks enabled, for values other than `"forbidden"`; with tasks disabled the output is unchanged. `MCPToolRegistry.shape_tool(tool, protocol_version, tasks_enabled=False)` and `handle_tools_list(..., tasks_enabled=False)` take the flag.
- **`ToolContext.start_task()`:** `await ctx.start_task()` turns the call into a task and returns nothing. It is a no-op when unbound (tasks disabled, client did not declare, `"forbidden"` tool) or already called. The `tools/call` response is then `{resultType: "task", taskId, status: "working", createdAt, lastUpdatedAt, ttlMs}`. Code before the call re-runs on multi round-trip retries.
- **`tasks/get`:** result `{resultType: "complete", taskId, status, createdAt, lastUpdatedAt, ttlMs}` plus `inputRequests` (`input_required`), `result` (`completed`), or `error` (`failed`: `code`, `message`, optional `data`). Timestamps are UTC ISO-8601 with milliseconds and a `Z` suffix.
- **`tasks/update`:** `params.inputResponses` (object). Result `{resultType: "complete"}`. Unknown or answered keys are ignored; no-op on a finished task. An answer that fails validation for its request is rejected with `-32602` and the task stays `input_required`.
- **`tasks/cancel`:** Result `{resultType: "complete"}`; no-op on a finished task.
- **Lifetime and scope:** `ttlMs` is `3600000` (not configurable). Task records live in a `TaskStore` (default `InMemoryTaskStore`, process memory, lost on restart) and are bound to the creating caller. A store treats a task as absent once `now >= expires_at`; an expired running task has its handler cancelled and no `cancelled` notification is sent. Each caller retains at most twice `max_tasks_per_caller` records in total, evicting its oldest finished records first when a new task would exceed that. Only task state is in the store: the running handler, pending input, cancellation delivery, and `notifications/tasks` stay in the process that runs the handler, so `tasks/update` and `tasks/cancel` must reach that process (sticky routing), even with a shared custom store. A `subscriptions/listen` stream that agreed `taskIds` receives `notifications/tasks` frames whose `params` equal the `tasks/get` result without `resultType`, one per status change (including `input_required` and terminal states). Pushes need a `session_store`, are delivered only by the process that holds the task, and are best effort at shutdown. Frame order, not `lastUpdatedAt`, is authoritative.

| Condition | HTTP | Code |
|---|---|---|
| `tasks/get`, `tasks/update`, `tasks/cancel` when the extension is not enabled (on legacy versions the methods are not routable at all) | 404 on stateless versions | `-32601` |
| `tasks/result`, `tasks/list` | 404 | `-32601` |
| `Mcp-Name` missing or different from `taskId` (checked before routing and the declaration check) | 400 | `-32020` |
| Client did not declare the extension (any `tasks/*`, or `tools/call` of a `"required"` tool) | 400 | `-32021`, `data.requiredCapabilities` is `{"extensions": {"io.modelcontextprotocol/tasks": {}}}` |
| `taskId` missing, not a string, or empty; `inputResponses` not an object | 200 | `-32602` |
| Unknown, expired, or another caller's task | 200 | `-32602` "Unknown task" |

A task failure appears inside `tasks/get` as `error`: `MCPError` from the handler keeps its code, message, and data; an unexpected exception becomes `-32603` "Internal error". `ToolError`, invalid arguments, and non-strict-JSON results complete the task with `result.isError` true.

## create_prm_router()

```python
from fastapi_mcp_router import create_prm_router
```

Creates a root-level router for the OAuth Protected Resource Metadata endpoint (RFC 9728).

```python
def create_prm_router(
    mcp: MCPRouter | None = None,
    oauth_resource_metadata: dict[str, object] | None = None,
) -> APIRouter
```

Registers `GET /.well-known/oauth-protected-resource`. Mount with no prefix.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `mcp` | `MCPRouter \| None` | `None` | Derives PRM from an `MCPRouter` instance. Sets `resource` to `mcp.base_url + "/mcp"` and `authorization_servers` from `mcp.oauth_resource_metadata`. |
| `oauth_resource_metadata` | `dict[str, object] \| None` | `None` | Explicit RFC 9728 PRM fields. Must include `resource` and `authorization_servers`. |

Exactly one of `mcp` or `oauth_resource_metadata` must be provided.

**Example — derive from MCPRouter:**

```python
mcp = MCPRouter(
    base_url="https://api.example.com",
    oauth_resource_metadata={
        "resource": "https://api.example.com/mcp",
        "authorization_servers": ["https://auth.example.com"],
    },
)
app.include_router(mcp)
app.include_router(create_prm_router(mcp=mcp))
```

**Example — explicit metadata (backward-compatible):**

```python
app.include_router(
    create_prm_router(
        oauth_resource_metadata={
            "resource": "https://api.example.com/mcp",
            "authorization_servers": ["https://auth.example.com"],
        }
    )
)
```

**Raises:**
- `TypeError("mcp and oauth_resource_metadata are mutually exclusive")` if both are provided
- `TypeError("one of mcp or oauth_resource_metadata is required")` if neither is provided
- `ValueError` if `resource` or `authorization_servers` keys are missing from the resolved metadata

---

## MCPToolRegistry

```python
from fastapi_mcp_router import MCPToolRegistry
```

Standalone tool registry with decorator-based registration and auto-schema generation.

### Constructor

```python
MCPToolRegistry()
```

Creates an empty registry. No arguments.

### Methods

#### tool()

```python
MCPToolRegistry.tool(
    name: str | None = None,
    description: str | None = None,
    input_schema: dict | None = None,
    annotations: dict | None = None,
    output_schema: dict | None = None,
    title: str | None = None,
    icons: list[dict] | None = None,
    task_support: Literal["forbidden", "optional", "required"] = "forbidden",
) -> Callable
```

Decorator. Registers an async function as an MCP tool.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `name` | Function name | Tool identifier |
| `description` | Docstring | Tool description |
| `input_schema` | Auto-generated | JSON Schema for parameters |
| `annotations` | `None` | MCP annotations (dict, or a `ToolAnnotations` model dump) |
| `output_schema` | `None` | JSON Schema for structured results, passed through unchanged (never generated from return annotations). `structuredContent` may be any JSON value only on `2026-07-28` and later; `2025-03-26` omits `outputSchema` and `structuredContent` entirely (including requests with no session and no version header; the tool still returns text), and other earlier versions require an object, so an `outputSchema` whose top-level `type` is not `object` is omitted from `tools/list` (a schema without `type` is kept) and a non-object structured result is returned as text content only |
| `title` | `None` | Human-readable display label for the tool. Distinct from `name`; never defaults to it. Omitted from `tools/list` when not provided |
| `icons` | `None` | List of icon descriptor dicts (see `Icon`). Each entry is validated via `Icon.model_validate()` at registration time, then stored and re-emitted verbatim. Only emitted in `tools/list` for clients negotiating a protocol version of `2025-11-25` or later |
| `task_support` | `"forbidden"` | Whether the tool may run as a task: `"forbidden"`, `"optional"`, or `"required"`; `"required"` only checks the client declaration and does not force `start_task()`. See [Tasks extension](#tasks-extension-iomodelcontextprotocoltasks) |

**Raises:** `TypeError` if the function is not async. `ValueError` if `task_support` is not one of the three values, or is not `"forbidden"` and the function has no `ToolContext` parameter.

**Warning:** when `task_support` is not `"forbidden"` and the tasks extension is not enabled, `create_mcp_router` logs one warning per tool per router: at construction for tools already registered, on the first `tools/call` for tools registered later.

**Example — title and icons:**

```python
@registry.tool(
    title="Weather Lookup",
    icons=[{"src": "https://example.com/icon.png", "mimeType": "image/png", "sizes": ["48x48"]}],
)
async def get_weather(location: str) -> dict:
    """Get current weather for a location."""
    return {"location": location, "condition": "sunny"}
```

**Filtered parameters** (excluded from auto-generated schema):
- `self`, `cls`, `*args`, `**kwargs`
- `FastAPI.Depends()` defaults
- `Request`, `BackgroundTasks` (FastAPI types)
- `ProgressCallback`, `SamplingManager`, `ToolContext` (MCP types)

Tools with a generated schema have their arguments validated and coerced against the function signature (Pydantic lax mode, so `True` is accepted for an `int` and `"yes"` for a `bool`); handlers receive the validated types (`BaseModel` instances, `Enum` members, tuples). Error messages list at most 10 problems, each cut to 200 characters. Tools with an explicit `input_schema` do not validate.

#### list_tools()

```python
MCPToolRegistry.list_tools() -> list[dict]
```

Returns tool definitions in MCP format. Each dict contains:

```python
{
    "name": str,
    "description": str,
    "inputSchema": dict,  # Always present
    "annotations": dict | None,  # Present when set
    "outputSchema": dict | None,  # Present when set; never emitted on 2025-03-26
}
```

#### shape_tool()

```python
MCPToolRegistry.shape_tool(tool: ToolDefinition, protocol_version: str | None = None) -> dict
```

Formats a single raw tool definition for the MCP wire protocol. Extracted from `list_tools()` so callers that paginate (e.g. `tools/list` in `router.py`) can shape only the page of tools being returned instead of the entire registry.

#### get_raw_tools()

```python
MCPToolRegistry.get_raw_tools() -> list[ToolDefinition]
```

Returns raw, unshaped tool definitions in registration order. Enables callers to paginate the raw registry before shaping items to the wire format.

#### get_tool()

```python
MCPToolRegistry.get_tool(name: str) -> ToolDefinition | None
```

Returns the registered definition by name, or None.

#### call_tool()

```python
async MCPToolRegistry.call_tool(
    name: str,
    arguments: dict,
    request: object | None = None,
    background_tasks: object | None = None,
    stateful: bool = False,
    progress_callback: object | None = None,
    sampling_manager: object | None = None,
    tool_context: object | None = None,
) -> object
```

Executes a registered tool with dependency injection.

| Parameter | Description |
|-----------|-------------|
| `name` | Tool name to execute |
| `arguments` | Arguments matching the input schema |
| `request` | FastAPI Request for injection |
| `background_tasks` | FastAPI BackgroundTasks for injection |
| `stateful` | Return raw AsyncGenerator for streaming tools |
| `progress_callback` | ProgressCallback for progress injection |
| `sampling_manager` | SamplingManager for sampling injection |
| `tool_context` | ToolContext for per-request context injection |

**Returns:** Tool result (any JSON-serializable value). Non-stateful generator tools return the collected `list[dict]`; with `output_schema` set they return a dict holding the list as `structuredContent` plus its JSON text as `content`. With `stateful=True`, generator tools return the raw `AsyncGenerator` whether or not `output_schema` is set, and the router collects it and applies the same wrapping.

**Raises:**
- `MCPError(-32602)` — tool not found
- `MCPError(-32602)` — invalid arguments (the router maps this to an `isError` result on protocol versions 2025-11-25 and later)
- `ToolError` — structured result is not JSON-serializable
- `MCPError(-32603)` — execution failure
- `ToolError` — re-raised from tool (business logic)

---

## ResourceRegistry

```python
from fastapi_mcp_router import ResourceRegistry
```

Registry for MCP resources with decorator and provider registration.

### Constructor

```python
ResourceRegistry()
```

### Methods

#### resource()

```python
ResourceRegistry.resource(
    uri_template: str,
    name: str | None = None,
    description: str | None = None,
    mime_type: str | None = None,
    icons: list[dict] | None = None,
) -> Callable
```

Decorator. Registers an async function as a resource handler. The `uri_template` supports simple `{name}` placeholders only; other RFC 6570 expressions (e.g. `{+path}`, `{?q}`, `{a,b}`) raise `ValueError` at registration.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `uri_template` | (required) | URI template string with optional `{param}` placeholders |
| `name` | Function name | Resource name |
| `description` | Docstring | Resource description |
| `mime_type` | `None` | Optional MIME type override |
| `icons` | `None` | List of icon descriptor dicts. Each entry is validated via `Icon.model_validate()` at registration time. Only emitted in `resources/list` and `resources/templates/list` for clients negotiating a protocol version of `2025-11-25` or later |

**Raises:** `TypeError` if the function is not async; `ValueError` if the URI template contains anything other than simple `{name}` placeholders.

#### register_provider()

```python
ResourceRegistry.register_provider(uri_prefix: str, provider: ResourceProvider) -> None
```

Registers a `ResourceProvider` for all URIs matching `uri_prefix`.

#### list_resources()

```python
ResourceRegistry.list_resources() -> list[Resource]
```

Returns provider resources and function-based resources with static URIs. Handlers whose URI contains `{param}` placeholders are not included; they are returned by `list_templates()` as `ResourceTemplate` objects.

#### read_resource()

```python
async ResourceRegistry.read_resource(uri: str) -> ResourceContents
```

Dispatches to the matching handler or provider. Returns `ResourceContents`.

#### subscribe() / unsubscribe()

```python
ResourceRegistry.subscribe(uri: str) -> bool
ResourceRegistry.unsubscribe(uri: str) -> bool
```

Subscribe/unsubscribe from resource changes. Returns `True` if supported.

#### watch()

```python
async ResourceRegistry.watch() -> AsyncIterator
```

Aggregates change notifications from all providers.

---

## PromptRegistry

```python
from fastapi_mcp_router import PromptRegistry
```

Registry for MCP prompts with auto-generated argument metadata.

### Constructor

```python
PromptRegistry()
```

### Methods

#### prompt()

```python
PromptRegistry.prompt(
    name: str | None = None,
    description: str | None = None,
    icons: list[dict] | None = None,
) -> Callable
```

Decorator. Registers a sync or async function as a prompt. Arguments are auto-generated from the function signature.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `name` | Function name | Prompt identifier |
| `description` | Docstring | Prompt description |
| `icons` | `None` | List of icon descriptor dicts. Each entry is validated via `Icon.model_validate()` at registration time. Only emitted in `prompts/list` for clients negotiating a protocol version of `2025-11-25` or later |

#### list_prompts()

```python
PromptRegistry.list_prompts(protocol_version: str | None = None) -> list[dict]
```

Returns prompt definitions with name, description, arguments, and icons (when provided and `protocol_version` supports them).

#### shape_prompt()

```python
PromptRegistry.shape_prompt(defn: PromptDefinition, protocol_version: str | None = None) -> dict
```

Formats a single raw prompt definition for the MCP wire protocol. Extracted from `list_prompts()` so callers that paginate (e.g. `prompts/list` in `router.py`) can shape only the page of prompts being returned instead of the entire registry.

#### get_raw_prompts()

```python
PromptRegistry.get_raw_prompts() -> list[PromptDefinition]
```

Returns raw, unshaped prompt definitions in registration order. Enables callers to paginate the raw registry before shaping items to the wire format.

#### get_prompt()

```python
async PromptRegistry.get_prompt(
    name: str,
    arguments: dict | None = None,
    *,
    context: ToolContext | None = None,
) -> list[dict]
```

Validates required arguments, calls handler, returns message list. A handler parameter annotated `ToolContext` (or `ToolContext | None`) receives `context`, or a detached `ToolContext()` when none is given; it is excluded from the prompt's arguments. On stateless `2026-07-28` `prompts/get`, the router binds a context whose `elicit()`, `elicit_url()`, `sample()`, and `list_roots()` return an input-required result.

**Raises:**
- `MCPError(-32602)` — prompt not found or missing required argument
- `MCPError(-32603)` — handler failure

#### has_prompts()

```python
PromptRegistry.has_prompts() -> bool
```

Returns `True` if any prompts are registered.

---

## SessionStore

```python
from fastapi_mcp_router import SessionStore
```

Abstract base class for session persistence. All methods are async.

### Abstract Methods

```python
async SessionStore.create(protocol_version: str, client_info: dict, capabilities: dict) -> Session
async SessionStore.get(session_id: str) -> Session | None
async SessionStore.update(session: Session) -> None
async SessionStore.delete(session_id: str) -> None
async SessionStore.enqueue_message(session_id: str, message: dict) -> None
async SessionStore.dequeue_messages(session_id: str) -> list[dict]
async SessionStore.list_sessions() -> list[str]
async SessionStore.find_subscribers(uri: str) -> list[str]
```

| Method | Description |
|--------|-------------|
| `create` | Creates session with UUID4 id and UTC timestamps |
| `get` | Returns session or `None` if expired/absent; updates `last_activity` |
| `update` | Persists changes to an existing session |
| `delete` | Removes a session |
| `enqueue_message` | Appends to queue (max 1000; silently drops if full) |
| `dequeue_messages` | Returns all messages and clears queue atomically |
| `list_sessions` | Returns the ids of all live (non-expired) sessions. Backs `MCPRouter.notify_tools_list_changed()` / `notify_resources_list_changed()` / `notify_prompts_list_changed()`, which enqueue a notification onto every id this returns. Includes `subscriptions/listen` sessions (distinguish by `protocol_version`) |
| `find_subscribers` | Returns the ids of live sessions whose subscriptions set contains `uri`. Backs `MCPRouter.notify_resource_updated(uri)` |

---

## InMemorySessionStore

```python
from fastapi_mcp_router import InMemorySessionStore
```

TTL-based in-memory `SessionStore` implementation.

### Constructor

```python
InMemorySessionStore(ttl_seconds: int = 3600)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ttl_seconds` | `3600` | Seconds of inactivity before session expires |

Uses `asyncio.Lock` for concurrent safety. All state is lost on process restart.

### list_sessions() / find_subscribers()

```python
async InMemorySessionStore.list_sessions() -> list[str]
async InMemorySessionStore.find_subscribers(uri: str) -> list[str]
```

`list_sessions()` returns the ids of sessions currently present and unexpired, judged against the current time without mutating or removing expired entries (expired sessions are cleaned up on their next `get()` call). Sessions created by `subscriptions/listen` streams appear in this list too; distinguish them by `protocol_version` (`2026-07-28`). `find_subscribers(uri)` returns the same live-session filter intersected with `uri in session.subscriptions`.

**Example:**

```python
store = InMemorySessionStore()
session = await store.create("2025-11-25", {}, {})
live_ids = await store.list_sessions()
assert session.session_id in live_ids

await store.update(session)  # session.subscriptions mutated elsewhere via resources/subscribe
subscribers = await store.find_subscribers("file:///data/report.txt")
```

---

## TaskRecord

```python
from fastapi_mcp_router import TaskRecord
```

Frozen dataclass: the JSON-serializable snapshot of one task, as persisted by a `TaskStore`.

| Field | Type | Description |
|-------|------|-------------|
| `task_id` | `str` | Unique task identifier |
| `owner` | `str \| None` | Caller that created the task; `None` for anonymous callers |
| `created_at` | `str` | Creation time, ISO-8601 with milliseconds and a `Z` suffix |
| `last_updated_at` | `str` | Time of the last status change, same format |
| `expires_at` | `float` | Unix epoch seconds after which the task no longer exists |
| `status` | `"working" \| "input_required" \| "completed" \| "failed" \| "cancelled"` | Current status (default `"working"`) |
| `input_requests` | `dict[str, dict[str, object]]` | Outstanding input requests keyed by request key |
| `input_responses` | `dict[str, object]` | Validated answers keyed the same way; kept after the handler reads one, cleared when the key is asked again or the task ends |
| `result` | `dict[str, object] \| None` | Final result once completed |
| `error` | `dict[str, object] \| None` | Error object once failed |
| `revision` | `int` | Compare-and-set counter (default `0`), incremented by every successful update |

`is_terminal` is `True` for `completed`, `failed`, and `cancelled`.

---

## TaskStore

```python
from fastapi_mcp_router import TaskStore
```

Abstract base class for task record persistence. All methods are async, and implementations must be safe for concurrent async access. Backend exceptions propagate to the caller. A store holds task state only; it does not run handlers or deliver notifications.

### Abstract Methods

```python
async TaskStore.create(record: TaskRecord, max_active: int | None) -> bool
async TaskStore.get(task_id: str) -> TaskRecord | None
async TaskStore.update(record: TaskRecord) -> TaskRecord | None
```

| Method | Description |
|--------|-------------|
| `create` | Atomically drops expired records, then stores a new record at revision 0. When `max_active` is set and the record's owner already holds that many non-terminal records (anonymous callers share one count), nothing is stored and it returns `False`. Otherwise it returns `True` and enforces the retention bound: at most `2 * max_active` records per owner, evicting that owner's terminal records in finish order, never a non-terminal one. With `max_active=None` nothing bounds retention except the TTL. Raises `TaskExistsError` (a `ValueError` subclass) if the `task_id` already exists; the router re-raises it untouched, while any other exception is treated as a possibly partial write and the record is cancelled. If cancelled, the record must be either visible to a subsequent `get` or never stored |
| `get` | Returns a copy of the record, or `None` when absent or expired (`now >= expires_at`). No owner check |
| `update` | Compare-and-set on `record.revision`. Replaces only `status`, `last_updated_at`, `input_requests`, `input_responses`, `result`, and `error`. Returns the stored record at `revision + 1`, or `None` when the record is absent, expired, terminal, or the revision differs. A terminal record is never changed |

There are no delete or list methods: records leave a store by expiry or retention eviction.

**Example:**

```python
class RedisTaskStore(TaskStore):
    async def create(self, record, max_active): ...
    async def get(self, task_id): ...
    async def update(self, record): ...


router = MCPRouter(
    extensions={TASKS_EXTENSION: {}},
    task_store=RedisTaskStore(),
)
```

A shared store shares task state only. The running handler, pending input, cancellation delivery, and `notifications/tasks` stay in the process that runs the handler.

---

## InMemoryTaskStore

```python
from fastapi_mcp_router import InMemoryTaskStore
```

In-process `TaskStore`, used when `task_store` is not given. Takes no constructor arguments.

It holds no asyncio primitives and its methods never suspend, so each call is atomic within one event loop. It stores and returns copies of records, judges expiry with `time.time()`, and keeps all state in process memory, so everything is lost on restart. The retention bound is enforced in `create`, which tracks each owner's finish order privately. Without `max_tasks_per_caller` nothing bounds retention except the TTL.

---

## MCPError

```python
from fastapi_mcp_router import MCPError
```

Protocol-level JSON-RPC error. Terminates request processing.

### Constructor

```python
MCPError(
    code: int,
    message: str,
    data: dict | None = None,
)
```

| Attribute | Type | Description |
|-----------|------|-------------|
| `code` | `int` | JSON-RPC error code |
| `message` | `str` | Human-readable description |
| `data` | `dict \| None` | Additional error context |

**Standard codes:**

| Code | Meaning |
|------|---------|
| `-32700` | Parse error |
| `-32600` | Invalid request |
| `-32601` | Method not found |
| `-32602` | Invalid params |
| `-32603` | Internal error |
| `-32000` to `-32099` | Server-defined |

---

## ToolError

```python
from fastapi_mcp_router import ToolError
```

Recoverable business logic error. Returns `isError: true` response so the LLM can see and recover.

### Constructor

```python
ToolError(
    message: str,
    details: dict | None = None,
)
```

| Attribute | Type | Description |
|-----------|------|-------------|
| `message` | `str` | Error description for LLM |
| `details` | `dict \| None` | Structured error context |

---

## TextContent

```python
from fastapi_mcp_router import TextContent
```

Pydantic model for text content in MCP responses.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `str` | `"text"` | Content type identifier |
| `text` | `str` | (required) | Text content |

---

## ImageContent

```python
from fastapi_mcp_router import ImageContent
```

Pydantic model for image content in MCP tool responses. Flat base64-encoded wire shape (never a `data:` URI).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `str` | `"image"` | Content type identifier |
| `data` | `str` | (required) | Base64-encoded image bytes |
| `mimeType` | `str` | (required) | MIME type, e.g. `"image/png"` |

Only emitted on the wire when the connection's negotiated protocol version is `2025-11-25` or later; on older negotiated versions the block is silently omitted (see [Protocol version negotiation](#protocol-version-negotiation)).

**Example — returning an image from a tool:**

```python
from fastapi_mcp_router import ImageContent


@registry.tool()
async def render_chart(data: list[float]) -> ImageContent:
    png_bytes = render_png(data)
    import base64

    return ImageContent(data=base64.b64encode(png_bytes).decode(), mimeType="image/png")
```

---

## AudioContent

```python
from fastapi_mcp_router import AudioContent
```

Pydantic model for audio content in MCP tool responses. Same flat base64-encoded wire shape as `ImageContent`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `str` | `"audio"` | Content type identifier |
| `data` | `str` | (required) | Base64-encoded audio bytes |
| `mimeType` | `str` | (required) | MIME type, e.g. `"audio/mpeg"` |

Gated the same way as `ImageContent`: omitted on the wire for connections negotiated below `2025-11-25`.

---

## ResourceLinkContent

```python
from fastapi_mcp_router import ResourceLinkContent
```

Pydantic model that points a tool result at a resource without embedding its full content.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `str` | `"resource_link"` | Content type identifier |
| `uri` | `str` | (required) | URI identifying the linked resource |
| `name` | `str` | (required) | Resource identifier/name |
| `title` | `str \| None` | `None` | Human-readable display title |
| `description` | `str \| None` | `None` | Resource description |
| `mimeType` | `str \| None` | `None` | MIME type of the linked resource |
| `icons` | `list[Icon] \| None` | `None` | Icons for the resource |
| `size` | `int \| None` | `None` | Resource size in bytes |

Gated the same way as `ImageContent`: omitted on the wire for connections negotiated below `2025-11-25`.

A tool may return a single content-block instance (`TextContent`, `ImageContent`, `AudioContent`, `ResourceLinkContent`, or `EmbeddedResource`) or a list mixing them to emit multiple blocks in one response — the router recognizes these types directly and skips JSON/text wrapping.

---

## EmbeddedResource

```python
from fastapi_mcp_router import EmbeddedResource
```

Content block carrying a resource inline.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `str` | `"resource"` | Always `"resource"` |
| `resource` | `EmbeddedResourceContents` | (required) | `uri`, optional `mimeType`, and exactly one of `text` or `blob` (base64) |

Validation fails if both or neither of `text` and `blob` are set.

---

## ToolContext

```python
from fastapi_mcp_router import ToolContext
```

Per-request handle injected into tools that declare a `ToolContext` parameter. Excluded from the generated JSON Schema. The router binds each operation to the current request.

For how each operation behaves per request mode, see the [mode table in the guide](guide.md#toolcontext).

| Method | Description |
|--------|-------------|
| `await report_progress(current, total, message=None)` | Emit a progress notification; no-op when unbound |
| `await log(level, data, logger=None)` | Send a log message; raises `MCPError` (-32602) for an invalid level |
| `await sample(messages, *, max_tokens, system_prompt=None, temperature=None, stop_sequences=None, model_preferences=None, key=None)` | Request an LLM completion; returns the raw `CreateMessageResult` dict. `None` options are omitted |
| `await elicit(message, requested_schema, *, key=None)` | Request user input; returns a dict with `action` and `content` |
| `await elicit_url(message, url, *, key=None)` | Ask the client to send the user to an http(s) URL; returns `{"action": ...}` with no `content`. `accept` means consent to open the URL, not completion. Only bound on stateless `2026-07-28` requests |
| `await list_roots(*, key=None)` | Request the client's roots; returns a dict with a `roots` list. Only bound on stateless `2026-07-28` requests |

`sample()` and `elicit()` raise `MCPError` (-32601) when unavailable, raise `MCPError` (-32021) on `2026-07-28` requests when the client did not declare the capability, and raise `MCPError` with the client's code when the client replies with a JSON-RPC error. `list_roots()` and `elicit_url()` raise `MCPError` (-32601) when unbound, and `MCPError` (-32021) on `2026-07-28` requests when the client did not declare the capability. `elicit_url()` raises `ValueError` when `url` is not an absolute `http` or `https` URL with a host and without userinfo, whitespace, or control characters.

`key` must be a non-empty `str` (otherwise `ValueError`). On a stateless `2026-07-28` request it names the request in `inputRequests`/`inputResponses`; the default is `"<method>#<n>"`, counted from 1 per method per run. When the answer is not yet available the router returns an `input_required` result with a signed `requestState` and the handler re-runs on retry. Legacy session calls accept and ignore `key`.

---

## ToolResponse

```python
from fastapi_mcp_router import ToolResponse
```

Pydantic model for MCP tool responses.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `content` | `list[TextContent]` | (required) | Content items |
| `isError` | `bool` | `False` | Error flag |

---

## ServerInfo

```python
from fastapi_mcp_router import ServerInfo
```

`TypedDict` (total=False) for server metadata in the `initialize` response.

| Field | Type | Description |
|-------|------|-------------|
| `name` | `str` | Server identifier (kebab-case) |
| `version` | `str` | Semantic version |
| `title` | `str` | Display name |
| `description` | `str` | Server description |
| `icons` | `list[ServerIcon]` | Branding icons |
| `websiteUrl` | `str` | Server website |

---

## ServerIcon

```python
from fastapi_mcp_router import ServerIcon
```

`TypedDict` (total=False) for server icon metadata.

| Field | Type | Description |
|-------|------|-------------|
| `src` | `str` | Icon URL |
| `mimeType` | `str` | MIME type (e.g., `image/svg+xml`) |
| `sizes` | `list[str]` | Available sizes (e.g., `["32x32"]`) |

---

## Icon

```python
from fastapi_mcp_router import Icon
```

Pydantic model for per-item icons attached to tools, resources, resource templates, and prompts. Distinct from `ServerIcon` (a `TypedDict` for server-wide branding, above) — `Icon` is used wherever the protocol requires a list of icons on an individual item (e.g. `Tool.icons`, `ResourceLinkContent.icons`). Tool icons passed to `MCPToolRegistry.tool(icons=...)` are validated via `Icon.model_validate()` at registration time (see `MCPToolRegistry.tool()` above).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `src` | `str` | (required) | Icon source; must use the `https://` or `data:` scheme |
| `mimeType` | `str \| None` | `None` | Advisory MIME type, e.g. `"image/svg+xml"`, restricted to a strict image-type allowlist |
| `sizes` | `list[str] \| None` | `None` | Available sizes, e.g. `["32x32", "16x16"]` |
| `theme` | `str \| None` | `None` | Color theme the icon is designed for, e.g. `"light"` or `"dark"` |

**Raises (on construction):**
- `ValueError` if `src` uses a scheme other than `https://` or `data:`
- `ValueError` if the icon is SVG and contains `<script>`, an event-handler attribute (e.g. `onload=`), a `javascript:` URI, or other executable content — including such content hidden inside a base64-encoded `data:` payload
- `ValueError` if `mimeType` is set to a value outside the allowed image-type list

Executable-content filtering is a best-effort blocklist, not an exhaustive sanitizer: it screens out common script/event-handler patterns at registration time but is not a substitute for render-time defenses. Consumers rendering icon `src` values (especially inline SVG or `data:` payloads) should still enforce a restrictive CSP (`script-src 'none'`) and/or sanitize with a library such as DOMPurify before rendering.

**Example:**

```python
from fastapi_mcp_router import Icon

icon = Icon(src="https://example.com/icon.png", mimeType="image/png", sizes=["48x48"])
```

Icons on tools are only emitted in `tools/list` when the connection's negotiated protocol version supports them (`2025-11-25` or later); see `MCPToolRegistry.tool()` above.

---

## ToolAnnotations

```python
from fastapi_mcp_router import ToolAnnotations
```

Pydantic model for behavioral hints describing an MCP tool for client UIs. Annotations are untrusted hints supplied by tool authors — clients may use them to inform UI presentation but must not treat them as security guarantees. Unknown/vendor keys are preserved and pass through without validation (`model_config = ConfigDict(extra="allow")`).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `title` | `str \| None` | `None` | Human-readable display title for the tool |
| `readOnlyHint` | `bool \| None` | `None` | Hint that the tool does not modify state |
| `destructiveHint` | `bool \| None` | `None` | Hint that the tool may perform destructive updates |
| `idempotentHint` | `bool \| None` | `None` | Hint that repeated calls have no additional effect |
| `openWorldHint` | `bool \| None` | `None` | Hint that the tool interacts with an open-world (external) environment |

**Example:**

```python
from fastapi_mcp_router import ToolAnnotations

annotations = ToolAnnotations(readOnlyHint=True, title="Search Catalog")


@registry.tool(annotations=annotations.model_dump(exclude_none=True))
async def search_catalog(query: str) -> dict:
    """Search the product catalog without side effects."""
    return {"results": []}
```

The `annotations` parameter on `tool()` accepts either a plain dict or a `ToolAnnotations` model dump — the registry stores whatever dict-shaped value is passed through unchanged.

---

## EventSubscriber

```python
from fastapi_mcp_router import EventSubscriber
```

Type alias for SSE event source callbacks:

```python
EventSubscriber = Callable[
    [str, int | None],  # (session_id, last_event_id)
    AsyncGenerator[tuple[int, dict]],  # yields (event_id, json_rpc_notification)
]
```

---

## ProgressCallback

```python
from fastapi_mcp_router import ProgressCallback
```

Type alias for progress reporting:

```python
ProgressCallback = Callable[[int, int, str | None], Awaitable[None]]
#                           current, total, message
```

Injected into tools when `progress: ProgressCallback` appears in the signature. In stateless mode, a no-op is injected.

---

## ToolFilter

```python
from fastapi_mcp_router import ToolFilter
```

Type alias for per-connection tool filtering:

```python
ToolFilter = Callable[[bool], list[str] | None]
#                     is_oauth -> excluded_tool_names or None
```

The filter applies to `tools/list` and `tools/call`. An excluded tool is rejected on `tools/call` like an unknown tool (200, `-32602`). The callback may run more than once per request and must be pure.

---

## Internal Types (not in \_\_all\_\_)

These types are used by the library but not exported. Import from submodules when needed.

### Session

```python
from fastapi_mcp_router.session import Session
```

Dataclass tracking a single MCP session.

| Field | Type | Description |
|-------|------|-------------|
| `session_id` | `str` | UUID4 identifier |
| `created_at` | `datetime` | UTC creation time |
| `last_activity` | `datetime` | Last access time |
| `protocol_version` | `str` | Negotiated protocol version |
| `client_info` | `dict` | Client `clientInfo` |
| `capabilities` | `dict` | Client capabilities |
| `message_queue` | `list[dict]` | Queued messages (max 1000) |
| `subscriptions` | `set[str]` | Resource URIs (max 100) |
| `owner` | `str \| None` | Opaque identity of the caller that initialized the session; `None` means unbound. Custom stores must persist it in `update()` |

### RedisSessionStore

```python
from fastapi_mcp_router.session import RedisSessionStore
```

Redis-backed session store for multi-instance deployments.

```python
RedisSessionStore(redis_client, ttl_seconds: int = 7200)
```

Requires `redis.asyncio` (install `redis` package). Keys: `mcp:session:{id}`, `mcp:queue:{id}`.

### list_sessions() / find_subscribers()

```python
async RedisSessionStore.list_sessions() -> list[str]
async RedisSessionStore.find_subscribers(uri: str) -> list[str]
```

`list_sessions()` enumerates the `mcp:session:*` namespace via non-blocking `SCAN` (not `KEYS`) and returns every matched id; Redis TTL-based expiration means only unexpired keys exist, so no live/expired filtering is needed. `find_subscribers(uri)` scans the same namespace, fetches and deserializes each session, and returns the ids whose `subscriptions` set contains `uri` — an O(n) operation over the live session count. Both raise `MCPError(-32603)` on Redis errors. Sessions created by `subscriptions/listen` streams appear in this list too; distinguish them by `protocol_version` (`2026-07-28`).

### SamplingManager

```python
from fastapi_mcp_router.session import SamplingManager
```

Manages server-to-client LLM sampling requests in stateful mode. Injected into tools with a `SamplingManager` parameter.

### MCPLoggingHandler

```python
from fastapi_mcp_router.session import MCPLoggingHandler
```

Sends log messages to connected clients via SSE.

### ResourceProvider

```python
from fastapi_mcp_router.resources import ResourceProvider
```

ABC for resource providers. Implement `list_resources`, `read_resource`, `subscribe`, `unsubscribe`, `watch`.

### FileResourceProvider

```python
from fastapi_mcp_router.resources import FileResourceProvider
```

Sandboxed local filesystem provider.

```python
FileResourceProvider(
    root_path: str | Path,
    allowed_extensions: set[str] = {".txt", ".md", ".json", ".yaml"},
)
```

Rejects path traversal, enforces 10 MB limit, filters by extension.

### Resource / ResourceTemplate / ResourceContents

```python
from fastapi_mcp_router.resources import Resource, ResourceTemplate, ResourceContents
```

Dataclasses for resource metadata and content. `ResourceContents` uses mutually exclusive `text` and `blob` fields.

### McpSessionData

```python
from fastapi_mcp_router.types import McpSessionData
```

Dataclass for session metadata (session_id, oauth_client_id, connection_id, last_event_id, created_at).
