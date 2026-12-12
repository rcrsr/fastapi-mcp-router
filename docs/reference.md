# API Reference

Reference for every public export of `fastapi_mcp_router`. These names are the public API; see [Stability](stability.md). For wire behavior (methods, validation, status codes), see the [Protocol Reference](protocol.md).

| Group | Symbols |
|-------|---------|
| Routers | [`MCPRouter`](#mcprouter), [`create_mcp_router()`](#create_mcp_router), [`create_prm_router()`](#create_prm_router) |
| Configuration | [`StatelessConfig`](#statelessconfig), [`TaskConfig`](#taskconfig), [`TelemetryConfig`](#telemetryconfig), [`ServerInfo`](#serverinfo), [`ServerIcon`](#servericon), [`TASKS_EXTENSION`](#tasks_extension) |
| Registries | [`MCPToolRegistry`](#mcptoolregistry), [`ResourceRegistry`](#resourceregistry), [`PromptRegistry`](#promptregistry) |
| Tool handler types | [`ToolContext`](#toolcontext), [`ProgressCallback`](#progresscallback), [`ToolAnnotations`](#toolannotations), [`Icon`](#icon), [`ToolResponse`](#toolresponse), [`ResourceTemplate`](#resourcetemplate) |
| Content blocks | [`TextContent`](#textcontent), [`ImageContent`](#imagecontent), [`AudioContent`](#audiocontent), [`ResourceLinkContent`](#resourcelinkcontent), [`EmbeddedResource`](#embeddedresource) |
| Errors | [`MCPError`](#mcperror), [`ToolError`](#toolerror), [`TaskExistsError`](#taskexistserror) |
| Session and task stores | [`SessionStore`](#sessionstore), [`InMemorySessionStore`](#inmemorysessionstore), [`RedisSessionStore`](#redissessionstore), [`Session`](#session), [`McpSessionData`](#mcpsessiondata), [`SubscriptionResult`](#subscriptionresult), [`TaskStore`](#taskstore), [`InMemoryTaskStore`](#inmemorytaskstore), [`RedisTaskStore`](#redistaskstore), [`TaskRecord`](#taskrecord), [`TaskStatus`](#taskstatus) |
| Store contract checks | [`SessionStoreHarness`](#sessionstoreharness), [`SESSION_STORE_CHECKS`](#session_store_checks), [`TaskStoreHarness`](#taskstoreharness), [`TASK_STORE_CHECKS`](#task_store_checks) |
| Callback types | [`AuthValidator`](#authvalidator), [`ToolFilter`](#toolfilter), [`ScopeReader`](#scopereader), [`EventSubscriber`](#eventsubscriber) |
| Session callbacks | [`SessionCallbacks`](#sessioncallbacks) |
| Pagination helpers | [`encode_cursor()`](#encode_cursor), [`paginate()`](#paginate) |
| Test helpers | [`tool_call_request()`](#tool_call_request) |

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
    session_callbacks: SessionCallbacks | None = None,
    event_subscriber: EventSubscriber | None = None,
    tool_filter: ToolFilter | None = None,
    server_info: ServerInfo | None = None,
    base_url: str | None = None,
    oauth_resource_metadata: dict[str, object] | None = None,
    rate_limit_dependency: Callable[..., Awaitable[None]] | None = None,
    sampling_enabled: bool = False,
    completion_handler: Callable[..., Awaitable[object]] | None = None,
    legacy_sse: bool = False,
    stateless: StatelessConfig | None = None,
    tasks: TaskConfig | None = None,
    telemetry: TelemetryConfig | None = None,
    extensions: dict[str, dict[str, object]] | None = None,
    allowed_origins: Sequence[str] | None = None,
    granted_scopes: ScopeReader | None = None,
)
```

All parameters are keyword-only.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `auth_validator` | `AuthValidator \| None` | `None` | Async callback `(request, api_key, bearer_token) -> Any`. Must be an `async def` (or a callable object whose `__call__` is `async def`) that accepts three positional arguments, or construction raises `ValueError`. Falsy return (e.g. `None`, `False`) → 401 with `WWW-Authenticate: Bearer` header. Truthy return → stored at `request.state.auth_context`. `None` accepts only direct loopback requests (no `Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host`, `X-Forwarded-Proto`, `X-Real-IP`, `X-Client-IP`, `Via`, `CF-Connecting-IP`, or `True-Client-IP` header) that carry `X-API-Key` or a Bearer token, and returns 401 otherwise; see [Authentication](auth.md#auth-validator). |
| `session_store` | `SessionStore \| None` | `None` | Session persistence backend. Must be a `SessionStore` instance, not the class (`InMemorySessionStore()`, not `InMemorySessionStore`); anything else raises `ValueError` |
| `session_callbacks` | `SessionCallbacks \| None` | `None` | Callback-based session persistence; see [SessionCallbacks](#sessioncallbacks). Mutually exclusive with `session_store` |
| `event_subscriber` | `EventSubscriber \| None` | `None` | SSE event source callback; its events are delivered only on the legacy GET stream, so it requires `legacy_sse=True` |
| `tool_filter` | `ToolFilter \| None` | `None` | Per-request tool filtering |
| `granted_scopes` | `ScopeReader \| None` | `None` | Reader `(auth_context) -> Iterable[str]` of the scopes granted to a caller; takes the value `auth_validator` stored at `request.state.auth_context` and returns the already-expanded scope set. Required for any tool that declares `scopes=`; `None` enforces no tool scopes. Requires `auth_validator`: without it, or when not callable, construction raises `ValueError`. A scoped tool registered directly on `MCPToolRegistry` after `create_mcp_router` cannot be rejected at construction; its `tools/call` answers HTTP 200 JSON-RPC `-32603`, and the router logs one error per tool. See [Tool Scopes](auth.md#tool-scopes) |
| `server_info` | `ServerInfo \| None` | `None` | Server metadata for initialize |
| `base_url` | `str \| None` | `None` | Public URL that serves the PRM document; required (non-empty) with `oauth_resource_metadata`. The 401 challenge names `{base_url}/.well-known/oauth-protected-resource{resource path}`; `create_prm_router` serves it at the app root, so `base_url` must have no path and the same origin as `resource`, or a proxy must map it |
| `oauth_resource_metadata` | `dict \| None` | `None` | RFC 9728 PRM metadata |
| `rate_limit_dependency` | `Callable \| None` | `None` | FastAPI rate limit dependency |
| `sampling_enabled` | `bool` | `False` | Enable server-to-client sampling |
| `completion_handler` | `Callable[..., Awaitable[object]] \| None` | `None` | Async `(ref, argument)` callback serving `completion/complete`; its presence advertises the `completions` capability on `server/discover` |
| `legacy_sse` | `bool` | `False` | Register GET endpoint for legacy SSE transport. Requires `session_store` or `session_callbacks`; without `legacy_sse` there is no GET route |
| `stateless` | `StatelessConfig \| None` | `None` | Stateless request handling settings; see [StatelessConfig](#statelessconfig). `None` uses the defaults |
| `tasks` | `TaskConfig \| None` | `None` | Tasks extension settings; see [TaskConfig](#taskconfig). Requires the `TASKS_EXTENSION` key in `extensions` |
| `telemetry` | `TelemetryConfig \| None` | `None` | OpenTelemetry settings; see [TelemetryConfig](#telemetryconfig). `None` uses the defaults |
| `extensions` | `dict[str, dict[str, object]] \| None` | `None` | Extension settings keyed by extension identifier, advertised as `capabilities.extensions` in `server/discover` and in `initialize` (except the tasks key, which `initialize` omits). Deep-copied at construction. `None` or `{}` omits `capabilities.extensions` entirely |
| `allowed_origins` | `Sequence[str] \| None` | `None` | Origins allowed besides loopback (`localhost`, `127.0.0.1`, `[::1]`), as exact `scheme://host[:port]` strings. A request whose `Origin` header is neither loopback nor listed gets 403 before authentication; requests without `Origin` pass. `None` or `[]` allows loopback only; `"*"` or `["*"]` disables the check. See [Origin Validation](auth.md#origin-validation) |
| `max_body_bytes` | `int \| None` | `4194304` | Largest POST body in bytes (4 MiB). A larger body gets HTTP 413 with `-32600` and `id` null, after the Origin and authentication checks. `None` disables the limit |

**Raises:**
- `ValueError` if `allowed_origins` is a bare string other than `"*"`, not a sequence, or holds an empty or non-string entry, `"null"`, an entry that is not exactly `scheme://host[:port]`, a `"*"` inside a host, or `"*"` combined with other entries
- `ValueError` if `max_body_bytes` is a `bool`, not an `int`, or not positive
- `ValueError` if both `session_store` and `session_callbacks` are provided ("session_store and session_callbacks are mutually exclusive")
- `ValueError` if `sampling_enabled=True` and `session_store` is `None`
- `ValueError` if `oauth_resource_metadata` is missing `resource` or `authorization_servers`
- `ValueError` if `oauth_resource_metadata` is set and `base_url` is not an absolute http(s) URL with a host and no userinfo, query, fragment, whitespace, quotes or control characters
- `ValueError` if `oauth_resource_metadata["resource"]` is not an absolute http(s) URL with a host, or has userinfo, query, fragment, unsafe or non-ASCII characters, or a bad port
- `ValueError` if `oauth_resource_metadata["scopes_supported"]` is not a sequence of valid RFC 6749 scope tokens
- `ValueError` if `granted_scopes` is given without `auth_validator`, or is not callable
- `ValueError` if a tool registered on the router's registry declares `scopes` while `granted_scopes` is `None`
- `ValueError` if `tasks` is given without the `TASKS_EXTENSION` key in `extensions`
- `ValueError` if `stateless.max_listen_streams_per_caller` is explicitly set (any value) and both `session_store` and `session_callbacks` are `None`
- `ValueError` if `extensions` is not a dict or `None`, a key is not a non-empty string, a value is not a dict, or the mapping is not JSON-serializable
- `ValueError` if `auth_validator` is not callable, is not an `async def`, or cannot accept three positional arguments
- `ValueError` if `session_store` is not a `SessionStore` instance (for example the class itself)
- `ValueError` if `legacy_sse=True` and both `session_store` and `session_callbacks` are `None`
- `ValueError` if `event_subscriber` is given and `legacy_sse` is `False`

### Methods

#### tool()

```python
MCPRouter.tool(
    name: str | None = None,
    description: str | None = None,
    input_schema: type[BaseModel] | None = None,
    annotations: dict | None = None,
    output_schema: dict | None = None,
    title: str | None = None,
    icons: list[dict] | None = None,
    task_support: Literal["forbidden", "optional", "required"] = "forbidden",
    scopes: Sequence[str] | None = None,
) -> Callable
```

Decorator. Registers an async function as an MCP tool. Delegates to internal `MCPToolRegistry`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `name` | Function name | Tool identifier |
| `description` | Docstring | Tool description |
| `input_schema` | Auto-generated | `BaseModel` subclass describing the parameters; advertised as `model_json_schema()` and used to validate arguments. A `dict` raises `ValueError` (see [Explicit Schemas](tools.md#explicit-schemas)) |
| `annotations` | `None` | MCP tool annotations (e.g., `{"readOnlyHint": True}`) |
| `output_schema` | `None` | JSON Schema for the structured result; enables `structuredContent`. Neither `outputSchema` nor `structuredContent` is emitted on `2025-03-26` (including requests with no session and no version header); the tool still returns text |
| `title` | `None` | Human-readable tool title |
| `icons` | `None` | List of icon dicts (`src`, `mimeType`, `sizes`, and optional `theme` of `"light"` or `"dark"`); see [Icon](#icon) |
| `task_support` | `"forbidden"` | Whether the tool may run as a task: `"forbidden"`, `"optional"`, or `"required"`; `"required"` only checks the client declaration and does not force `start_task()`. Provisional. See [Tasks extension](protocol.md#tasks-extension-iomodelcontextprotocoltasks) |
| `scopes` | `None` | Sequence of scope tokens a caller must all hold to call the tool; duplicates are removed, first-seen order kept. Requires a router built with `granted_scopes`: registering a tool with scopes on a router without it raises `ValueError`. A direct `call_tool` never checks them, and they are not advertised in `tools/list`. A caller missing one gets HTTP 403 `insufficient_scope`; see [Tool Scopes](auth.md#tool-scopes) |

**Raises:** `TypeError` if the function is not async, or the decorator is used without parentheses (`@mcp.tool` instead of `@mcp.tool()`). `ValueError` if the tool name is not 1-128 ASCII characters from `A-Z a-z 0-9 _ - .` (an explicit `name=""` included) or is already registered (the same function registered twice included). `ValueError` if `task_support` is not one of the three values, or is not `"forbidden"` and the function has no `ToolContext` parameter, or `scopes` is a bare string, is empty, or holds a non-string or invalid RFC 6749 scope token. `ValueError` if `scopes` is given and the router has no `granted_scopes`. `ValueError` if `task_support` is not `"forbidden"` and `TASKS_EXTENSION` is not in the router's `extensions`.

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

Decorator. Registers an async function as an MCP resource handler. URI supports simple `{name}` placeholders only; other RFC 6570 expressions (e.g. `{+path}`, `{?q}`, `{a,b}`) raise `ValueError` at registration. So does a path segment with more than one placeholder (e.g. `{a}-{b}`): at most one placeholder per path segment.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `uri` | (required) | URI or URI template string |
| `name` | Function name | Resource display name |
| `description` | Docstring | Resource description |
| `mime_type` | `None` | MIME type for the content |
| `icons` | `None` | List of icon descriptor dicts, forwarded to `ResourceRegistry.resource()` (see [ResourceRegistry](#resourceregistry) below) |

**Raises:** `TypeError` if the function is not async, or the decorator is used without parentheses. `ValueError` if the URI contains anything other than simple `{name}` placeholders, has more than one placeholder in a path segment, or is already registered; if a placeholder names a parameter that is not regular or keyword-only (positional-only, `*args`, or `**kwargs` itself), even when the handler has `**kwargs`; if a placeholder names no parameter and the handler has no `**kwargs`; or if a required parameter is neither a placeholder nor a `Depends()` parameter.

#### prompt()

```python
MCPRouter.prompt(
    name: str | None = None,
    description: str | None = None,
    icons: list[dict] | None = None,
) -> Callable
```

Decorator. Registers a sync or async function as an MCP prompt. Arguments are auto-generated from the function signature.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `name` | Function name | Prompt identifier |
| `description` | Docstring | Prompt description |
| `icons` | `None` | List of icon descriptor dicts, forwarded to `PromptRegistry.prompt()` (see [PromptRegistry](#promptregistry) below) |

**Raises:** `TypeError` if the decorator is used without parentheses. `ValueError` if a prompt with the same name is already registered.

#### add_resource_provider()

```python
MCPRouter.add_resource_provider(uri_prefix: str, provider: ResourceProvider) -> None
```

Registers a `ResourceProvider` for all URIs starting with `uri_prefix`.

**Raises:** `TypeError` if the provider's `list_resources` is not async.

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

#### Notification Triggers

All four methods are no-ops when no `session_store` was configured (stateless mode never enqueues notifications). They enqueue a JSON-RPC notification onto every live session's message queue (or, for `notify_resource_updated`, onto the queues of sessions subscribed to that specific URI); delivery happens the next time each session drains its queue (e.g. on the SSE stream or a subsequent `dequeue_messages` call). Each `2026-07-28` `subscriptions/listen` stream owns such a session, so the notifications also reach those streams, filtered by the keys the stream subscribed to (`toolsListChanged`, `promptsListChanged`, `resourcesListChanged`, or the URIs in `resourceSubscriptions`). See [subscriptions/listen](protocol.md#subscriptionslisten).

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
    session_callbacks: SessionCallbacks | None = None,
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
    shutdown_event: asyncio.Event | None = None,
    stateless: StatelessConfig | None = None,
    tasks: TaskConfig | None = None,
    telemetry: TelemetryConfig | None = None,
    extensions: dict[str, dict[str, object]] | None = None,
    allowed_origins: Sequence[str] | None = None,
    granted_scopes: ScopeReader | None = None,
) -> APIRouter
```

Parameters after `registry` are keyword-only.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `registry` | `MCPToolRegistry` | (required) | Tool registry |
| `resource_registry` | `ResourceRegistry \| None` | `None` | Resource registry |
| `prompt_registry` | `PromptRegistry \| None` | `None` | Prompt registry |
| `shutdown_event` | `asyncio.Event \| None` | `None` | Signaled to gracefully close active SSE streams (set via `MCPRouter.shutdown()`). Setting it also cancels running task handlers, on any event loop, within the poll interval |
| `allowed_origins` | `Sequence[str] \| None` | `None` | Origins allowed besides loopback (`localhost`, `127.0.0.1`, `[::1]`), as exact `scheme://host[:port]` strings. A request whose `Origin` header is neither loopback nor listed gets 403 before authentication; requests without `Origin` pass. `None` or `[]` allows loopback only; `"*"` or `["*"]` disables the check. See [Origin Validation](auth.md#origin-validation) |
| `max_body_bytes` | `int \| None` | `4194304` | Largest POST body in bytes (4 MiB). A larger body gets HTTP 413 with `-32600` and `id` null, after the Origin and authentication checks. `None` disables the limit |

All other keyword arguments: see [MCPRouter](#mcprouter).

**Returns:** `APIRouter` — mount with `app.include_router(router, prefix="/mcp")`.

**Raises:** the `ValueError`s listed under [MCPRouter](#mcprouter). Also `ValueError` if a tool already registered on the supplied registry has a `task_support` other than `"forbidden"` and `TASKS_EXTENSION` is not in `extensions`; tools registered later log one warning on their first `tools/call`.

## create_prm_router()

```python
from fastapi_mcp_router import create_prm_router
```

Creates a root-level router for the OAuth Protected Resource Metadata endpoint (RFC 9728).

```python
def create_prm_router(
    oauth_resource_metadata: dict[str, object] | None = None,
    *,
    mcp: MCPRouter | None = None,
) -> APIRouter
```

Registers one route, `GET /.well-known/oauth-protected-resource` followed by the path of `resource`. A resource without a path is served at the bare well-known URL; a resource with a path gets no root route. Mount with no prefix.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `oauth_resource_metadata` | `dict[str, object] \| None` | `None` | Explicit RFC 9728 PRM fields. Must include `resource` and `authorization_servers`. |
| `mcp` | `MCPRouter \| None` | `None` | Keyword-only. Serves a copy of `mcp.oauth_resource_metadata` as configured, including its `resource`. The mount path is not used. |

Exactly one of `mcp` or `oauth_resource_metadata` must be provided.

**Example: from an MCPRouter:**

```python
mcp = MCPRouter(
    base_url="https://api.example.com",
    oauth_resource_metadata={
        "resource": "https://api.example.com/mcp",
        "authorization_servers": ["https://auth.example.com"],
    },
)
app.include_router(mcp, prefix="/mcp")
app.include_router(create_prm_router(mcp=mcp))  # serves /.well-known/oauth-protected-resource/mcp
```

**Example: explicit metadata:**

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
- `ValueError` if `resource` is not an absolute http(s) URL with a host, or has userinfo, query, fragment, unsafe or non-ASCII characters, or a bad port

## StatelessConfig

```python
from fastapi_mcp_router import StatelessConfig
```

Frozen keyword-only dataclass grouping settings for stateless (`2026-07-28`) request handling. Pass it as `stateless=` to `MCPRouter` or `create_mcp_router()`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `request_state_secret` | `str \| bytes \| None` | `None` | HMAC key (at least 32 bytes; `str` is UTF-8 encoded; reads back as immutable `bytes`) signing `requestState` for `2026-07-28` input-required results. `None` generates a random key per router and logs a warning on the first input-required result; set it for multi-worker and Lambda deployments |
| `request_state_ttl_seconds` | `int` | `300` | Seconds a `requestState` stays valid. Tokens are signed, not encrypted (elicited content is readable by anyone who sees the token) and not single-use, so handlers must treat replayed answers as possibly stale |
| `max_listen_streams_per_caller` | `int \| None` | `10` | Maximum open `subscriptions/listen` streams and legacy `GET /mcp` streams (store-backed and callback-mode) per caller, counted together (anonymous callers share one count); `None` is unlimited. Over the limit a listen request fails with `-32000` at HTTP 429, and a legacy GET returns HTTP 429 with `{"error": "too_many_streams"}`. Counted per process (per worker), not across workers. Requires `session_store` or `session_callbacks` |

**Raises** at construction:
- `ValueError` if `request_state_secret` is shorter than 32 bytes
- `ValueError` if `request_state_secret` is not `str`, `bytes`, `bytearray`, or `None`
- `ValueError` if `request_state_ttl_seconds` is not an `int` (a `bool` is rejected) greater than 0
- `ValueError` if `max_listen_streams_per_caller` is not a positive int or `None`

## TaskConfig

**Provisional.** This follows non-final spec text and may change in a minor release. See [Stability](stability.md#provisional-features).

```python
from fastapi_mcp_router import TaskConfig
```

Frozen keyword-only dataclass grouping settings for the tasks extension. Pass it as `tasks=` to `MCPRouter` or `create_mcp_router()`, together with the `TASKS_EXTENSION` key in `extensions`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `store` | `TaskStore \| None` | `None` | Where task records live when the tasks extension is enabled. `None` uses a new `InMemoryTaskStore`, so tasks are per process. Requires the `TASKS_EXTENSION` key in `extensions`. Only task state is shared through a custom store; see [Tasks extension](protocol.md#tasks-extension-iomodelcontextprotocoltasks) |
| `max_per_caller` | `int \| None` | `100` | Maximum non-terminal tasks one caller may hold when the tasks extension is enabled (anonymous callers share one count); `None` is unlimited. Over the limit `ctx.start_task()` raises `MCPError` `-32000`. Each caller also retains at most twice this many records (finished ones are evicted oldest first, and only active tasks cause rejection). Counted per task store (per process with the default) |

**Raises** at construction:
- `ValueError` if `max_per_caller` is not a positive int or `None`

## TelemetryConfig

```python
from fastapi_mcp_router import TelemetryConfig
```

Frozen keyword-only dataclass grouping OpenTelemetry settings. Pass it as `telemetry=` to `MCPRouter` or `create_mcp_router()`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | `bool` | `True` | Emit OTel spans and counters when `opentelemetry-api` is installed |
| `extract_trace_context` | `bool` | `False` | Use `traceparent` and `tracestate` from `tools/call` `params._meta` as the parent of the tool span. These values are client-controlled, so extraction is opt-in; set `True` for trusted clients |
| `extract_baggage` | `bool` | `False` | Also extract `baggage` from `params._meta` (it propagates to downstream services, so it is opt-in); requires `extract_trace_context` and `enabled` |

**Raises** at construction:
- `ValueError` if `enabled`, `extract_trace_context`, or `extract_baggage` is not a `bool`
- `ValueError` if `extract_baggage` is true while `extract_trace_context` or `enabled` is false

## SessionCallbacks

```python
from fastapi_mcp_router import SessionCallbacks
```

Frozen positional dataclass grouping the callbacks for callback-based session persistence. Pass it as `session_callbacks=` to `MCPRouter` or `create_mcp_router()`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `getter` | `SessionGetter` | required | Async callback returning the `McpSessionData` for a session ID, or `None` |
| `creator` | `SessionCreator` | required | Async callback that persists a new session, including `oauth_client_id` and `connection_id` |
| `deleter` | `SessionDeleter \| None` | `None` | Async callback `(session_id) -> object` that deletes a session. Without it, clients cannot end sessions |

**DELETE behavior** (after the Origin check, the stateless 405, and authentication):
- With a `deleter`: the owner's DELETE calls `deleter(session_id)` and returns 204.
- A missing `Mcp-Session-Id` header, an unknown session, or a session owned by another caller returns 404.
- Without a `deleter`: 405 with `Allow: GET, POST` when `legacy_sse=True`, else `Allow: POST`.
- Exceptions from `getter` or `deleter` on DELETE propagate as HTTP 500.

**Refusal cleanup:** when creation is refused because the session `getter` returns is not bound to the creating caller (HTTP 500, "Failed to create session"), the router calls `deleter` with the created ID and logs a deleter failure. `creator` must therefore return the ID of a newly created session: the router cannot tell whether the ID is new, so an existing session's ID returned by `creator` is deleted on refusal. A `getter` that raises after `creator` succeeded also triggers the deleter before the error propagates. A non-string ID from `creator` is never passed to the deleter. Without a `deleter` the refused session stays in your storage. A `getter` that returns `None` does not trigger the deleter.

**Raises** at construction:
- `ValueError` ("SessionCallbacks.<field> must be callable.") if `getter`, `creator`, or a set `deleter` is not callable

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

## TASKS_EXTENSION

**Provisional.** This follows non-final spec text and may change in a minor release. See [Stability](stability.md#provisional-features).

```python
from fastapi_mcp_router import TASKS_EXTENSION
```

The tasks extension identifier, `"io.modelcontextprotocol/tasks"`. Use it as the `extensions` key that enables tasks:

```python
mcp = MCPRouter(extensions={TASKS_EXTENSION: {}})
```

See [Tasks](tasks.md).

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
    input_schema: type[BaseModel] | None = None,
    annotations: dict | None = None,
    output_schema: dict | None = None,
    title: str | None = None,
    icons: list[dict] | None = None,
    task_support: Literal["forbidden", "optional", "required"] = "forbidden",
    scopes: Sequence[str] | None = None,
) -> Callable
```

Decorator. Registers an async function as an MCP tool.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `name` | Function name | Tool identifier |
| `description` | Docstring | Tool description |
| `input_schema` | Auto-generated | `BaseModel` subclass describing the parameters; advertised as `model_json_schema()` and used to validate arguments. A `dict` raises `ValueError` (see [Explicit Schemas](tools.md#explicit-schemas)) |
| `annotations` | `None` | MCP annotations (dict, or a `ToolAnnotations` model dump) |
| `output_schema` | `None` | JSON Schema for structured results, passed through unchanged (never generated from return annotations). `structuredContent` may be any JSON value only on `2026-07-28` and later; `2025-03-26` omits `outputSchema` and `structuredContent` entirely (including requests with no session and no version header; the tool still returns text), and other earlier versions require an object, so an `outputSchema` whose top-level `type` is not `object` is omitted from `tools/list` (a schema without `type` is kept) and a non-object structured result is returned as text content only |
| `title` | `None` | Human-readable display label for the tool. Distinct from `name`; never defaults to it. Omitted from `tools/list` when not provided |
| `icons` | `None` | List of icon descriptor dicts (see `Icon`). Each entry is validated via `Icon.model_validate()` at registration time, then stored and re-emitted verbatim. Only emitted in `tools/list` for clients negotiating a protocol version of `2025-11-25` or later |
| `task_support` | `"forbidden"` | Whether the tool may run as a task: `"forbidden"`, `"optional"`, or `"required"`; `"required"` only checks the client declaration and does not force `start_task()`. Provisional. See [Tasks extension](protocol.md#tasks-extension-iomodelcontextprotocoltasks) |
| `scopes` | `None` | Sequence of scope tokens a caller must all hold to call the tool; duplicates are removed, first-seen order kept. Enforced only by a router built with `granted_scopes` (a direct `call_tool` never checks them), and not advertised in `tools/list`. A caller missing one gets HTTP 403 `insufficient_scope`; see [Tool Scopes](auth.md#tool-scopes) |

**Raises:** `TypeError` if the function is not async, or the decorator is used without parentheses (`@mcp.tool` instead of `@mcp.tool()`). `ValueError` if the tool name is not 1-128 ASCII characters from `A-Z a-z 0-9 _ - .` (an explicit `name=""` included) or is already registered (the same function registered twice included). `ValueError` if `task_support` is not one of the three values, or is not `"forbidden"` and the function has no `ToolContext` parameter, or `scopes` is a bare string, is empty, or holds a non-string or invalid RFC 6749 scope token.

**Warning:** when `task_support` is not `"forbidden"` and the tasks extension is not enabled, `create_mcp_router` raises `ValueError` at construction for tools already registered; for tools registered later it logs one warning per tool per router on the first `tools/call`.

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
- `FastAPI.Depends()` defaults and `Annotated[T, Depends(...)]` parameters
- `Request`, `BackgroundTasks` (FastAPI types)
- `ProgressCallback`, `ToolContext` (MCP types)

Every tool has its arguments validated and coerced against the generated model or the `input_schema` model (Pydantic lax mode, so `True` is accepted for an `int` and `"yes"` for a `bool`); handlers receive the validated types (`BaseModel` instances, `Enum` members, tuples) for the fields the client supplied. Error messages list at most 10 problems, each cut to 200 characters.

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
MCPToolRegistry.shape_tool(
    tool: ToolDefinition,
    protocol_version: str | None = None,
    tasks_enabled: bool = False,
) -> dict
```

Formats a single raw tool definition for the MCP wire protocol. Extracted from `list_tools()` so callers that paginate (e.g. `tools/list` in `methods.py`) can shape only the page of tools being returned instead of the entire registry.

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

Executes a registered tool with dependency injection. `Depends()` parameters go through FastAPI's solver; see [Dependencies](tools.md#dependencies).

| Parameter | Description |
|-----------|-------------|
| `name` | Tool name to execute |
| `arguments` | Arguments matching the input schema |
| `request` | Starlette `Request` for injection and for solving dependencies, or `None` (dependencies solve against an empty request) |
| `background_tasks` | FastAPI BackgroundTasks for injection |
| `stateful` | Return raw AsyncGenerator for streaming tools. With dependencies, the caller must exhaust or close it in the calling task; its `yield` dependencies tear down then |
| `progress_callback` | ProgressCallback for progress injection |
| `sampling_manager` | Sampling manager the router injects; tools call `ToolContext.sample()` instead |
| `tool_context` | ToolContext for per-request context injection |

**Returns:** Tool result (any JSON-serializable value, or a Pydantic `BaseModel`). With `output_schema` set, `structuredContent` holds the value converted by `pydantic_core.to_jsonable_python` (models dumped by alias; dataclasses, `datetime`, `UUID`, sets and tuples made JSON-ready), not the instance. Non-stateful generator tools return the collected `list[dict]`; with `output_schema` set they return a dict holding the list as `structuredContent` plus its JSON text as `content`. With `stateful=True`, generator tools return the raw `AsyncGenerator` whether or not `output_schema` is set, and the router collects it and applies the same wrapping.

**Raises:**
- `MCPError(-32602)` — tool not found
- `MCPError(-32602)` — invalid arguments (the router maps this to an `isError` result on protocol versions 2025-11-25 and later)
- `MCPError(-32602)` — dependency validation error or `HTTPException` below 500; always a JSON-RPC error
- `MCPError(-32603)` — "Dependency failed" for any other dependency failure
- `ToolError` — structured result is not JSON-serializable
- `MCPError(-32603)` — execution failure
- `ToolError` — re-raised from tool (business logic)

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

Decorator. Registers an async function as a resource handler. The `uri_template` supports simple `{name}` placeholders only; other RFC 6570 expressions (e.g. `{+path}`, `{?q}`, `{a,b}`) raise `ValueError` at registration. So does a path segment with more than one placeholder (e.g. `{a}-{b}`): at most one placeholder per path segment.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `uri_template` | (required) | URI template string with optional `{param}` placeholders |
| `name` | Function name | Resource name |
| `description` | Docstring | Resource description |
| `mime_type` | `None` | Optional MIME type override |
| `icons` | `None` | List of icon descriptor dicts. Each entry is validated via `Icon.model_validate()` at registration time. Only emitted in `resources/list` and `resources/templates/list` for clients negotiating a protocol version of `2025-11-25` or later |

**Raises:** `TypeError` if the function is not async, or the decorator is used without a template string. `ValueError` if the URI template contains anything other than simple `{name}` placeholders, has more than one placeholder in a path segment, or is already registered; if a placeholder names a parameter that is not regular or keyword-only (positional-only, `*args`, or `**kwargs` itself), even when the handler has `**kwargs`; if a placeholder names no parameter and the handler has no `**kwargs`; or if a required parameter is neither a placeholder nor a `Depends()` parameter.

#### register_provider()

```python
ResourceRegistry.register_provider(uri_prefix: str, provider: ResourceProvider) -> None
```

Registers a `ResourceProvider` for all URIs matching `uri_prefix`.

**Raises:** `TypeError` if the provider's `list_resources` is not async. `ValueError` if a `FileResourceProvider` is registered under a prefix other than `file://` or `file:///`.

#### list_resources()

```python
async ResourceRegistry.list_resources() -> list[Resource]
```

Returns provider resources and function-based resources with static URIs. Handlers whose URI contains `{param}` placeholders are not included; they are returned by `list_templates()` as [`ResourceTemplate`](#resourcetemplate) objects.

#### read_resource()

```python
async ResourceRegistry.read_resource(
    uri: str,
    request: object | None = None,
    background_tasks: object | None = None,
) -> ResourceContents
```

Dispatches to the matching handler or provider. Returns `ResourceContents`. `request` is passed to the dependency solver for the handler's `Depends()` parameters (a Starlette `Request` or `None`; any other object fails with `-32603` "Dependency failed" when the handler has dependencies; see [Dependencies](tools.md#dependencies)), and `background_tasks` goes to dependencies that take `BackgroundTasks`. Neither is injected into a handler parameter directly.

**Raises:**
- `MCPError(-32602)` — the URI is longer than 2,048 characters, or no handler or provider matches; `resources/subscribe`, `resources/unsubscribe`, and `subscriptions/listen` `resourceSubscriptions` apply the same cap
- `MCPError(-32602)` — dependency validation error or `HTTPException` below 500
- `MCPError(-32603)` — "Dependency failed" for any other dependency failure
- `MCPError(-32603)` — "Resource handler failed" when the handler or a `yield` teardown raises, `ToolError` included; the details go to the server log
- `ToolError` or `MCPError` raised by a dependency while it is solved is passed through; the router returns the `ToolError` as `-32603` "Internal error"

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

**Raises:** `TypeError` if the decorator is used without parentheses. `ValueError` if a prompt with the same name is already registered.

#### list_prompts()

```python
PromptRegistry.list_prompts(protocol_version: str | None = None) -> list[dict]
```

Returns prompt definitions with name, description, arguments, and icons (when provided and `protocol_version` supports them).

#### shape_prompt()

```python
PromptRegistry.shape_prompt(defn: PromptDefinition, protocol_version: str | None = None) -> dict
```

Formats a single raw prompt definition for the MCP wire protocol. Extracted from `list_prompts()` so callers that paginate (e.g. `prompts/list` in `runtime_methods.py`) can shape only the page of prompts being returned instead of the entire registry.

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
    request: Request | None = None,
    background_tasks: BackgroundTasks | None = None,
) -> list[dict]
```

Validates required arguments, calls handler, returns message list. A handler parameter annotated `ToolContext` (or `ToolContext | None`) receives `context`, or a detached `ToolContext()` when none is given; it is excluded from the prompt's arguments. `request` is injected into `Request` parameters and passed to `Depends()` dependencies, and `background_tasks` goes to dependencies that take `BackgroundTasks`. FastAPI's solver runs `Depends()` dependencies on every call (see [Dependencies](tools.md#dependencies)). `Depends` and `Request` parameters are not prompt arguments. On stateless `2026-07-28` `prompts/get`, the router binds a context whose `elicit()`, `elicit_url()`, `sample()`, and `list_roots()` return an input-required result.

**Raises:**
- `MCPError(-32602)` — prompt not found or missing required argument
- `MCPError(-32602)` — dependency validation error or `HTTPException` below 500
- `MCPError(-32603)` — a dependency failed ("Dependency failed"), or a required `Request` parameter got no request
- `MCPError(-32603)` — handler or a `yield` teardown raised an exception, `ToolError` included; the message is the fixed `Prompt handler failed` and the details go to the server log
- `ToolError` or `MCPError` raised by a dependency while it is solved is passed through; the router returns the `ToolError` as `-32603` "Internal error"

#### has_prompts()

```python
PromptRegistry.has_prompts() -> bool
```

Returns `True` if any prompts are registered.

## ToolContext

```python
from fastapi_mcp_router import ToolContext
```

Per-request handle injected into tools that declare a `ToolContext` parameter. Excluded from the generated JSON Schema. The router binds each operation to the current request.

For how each operation behaves per request mode, see [ToolContext by mode](tool-context.md#toolcontext-by-mode).

| Method | Description |
|--------|-------------|
| `await report_progress(current, total, message=None)` | Emit a progress notification; no-op when unbound |
| `await log(level, data, logger=None)` | Send a log message; raises `MCPError` (-32602) for an invalid level |
| `await sample(messages, *, max_tokens, system_prompt=None, temperature=None, stop_sequences=None, model_preferences=None, key=None)` | Request an LLM completion; returns the raw `CreateMessageResult` dict. `None` options are omitted |
| `await elicit(message, requested_schema, *, key=None)` | Request user input; returns a dict with `action` and `content` |
| `await elicit_url(message, url, *, key=None)` | Ask the client to send the user to an http(s) URL; returns `{"action": ...}` with no `content`. `accept` means consent to open the URL, not completion. Only bound on stateless `2026-07-28` requests |
| `await start_task()` | Provisional. Turn the call into a task; returns `None`. No-op when tasks are not bound or it was already called. See [Tasks](tasks.md) |
| `await list_roots(*, key=None)` | Request the client's roots; returns a dict with a `roots` list. Only bound on stateless `2026-07-28` requests |

`sample()` and `elicit()` raise `MCPError` (-32601) when unavailable, raise `MCPError` (-32021) on `2026-07-28` requests when the client did not declare the capability, and raise `MCPError` with the client's code when the client replies with a JSON-RPC error. `list_roots()` and `elicit_url()` raise `MCPError` (-32601) when unbound, and `MCPError` (-32021) on `2026-07-28` requests when the client did not declare the capability. `elicit_url()` raises `ValueError` when `url` is not an absolute `http` or `https` URL with a host and without userinfo, whitespace, or control characters.

`key` must be a non-empty `str` (otherwise `ValueError`). On a stateless `2026-07-28` request it names the request in `inputRequests`/`inputResponses`; the default is `"<method>#<n>"`, counted from 1 per method per run. When the answer is not yet available the router returns an `input_required` result with a signed `requestState` and the handler re-runs on retry. Legacy session calls accept and ignore `key`.

## ProgressCallback

```python
from fastapi_mcp_router import ProgressCallback
```

Type alias for progress reporting:

```python
ProgressCallback = Callable[[int, int, str | None], Awaitable[None]]
#                           current, total, message
```

Injected into tools when `progress: ProgressCallback` appears in the signature. Legacy stateless mode injects a no-op; see [ToolContext by mode](tool-context.md#toolcontext-by-mode).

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

## ToolResponse

```python
from fastapi_mcp_router import ToolResponse
```

Pydantic model for MCP tool responses.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `content` | `list[TextContent]` | (required) | Content items |
| `isError` | `bool` | `False` | Error flag |

## TextContent

```python
from fastapi_mcp_router import TextContent
```

Pydantic model for text content in MCP responses.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `str` | `"text"` | Content type identifier |
| `text` | `str` | (required) | Text content |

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

Only emitted on the wire when the connection's negotiated protocol version is `2025-11-25` or later; on older negotiated versions the block is silently omitted (see [Protocol version negotiation](protocol.md#protocol-version-negotiation)).

**Example — returning an image from a tool:**

```python
from fastapi_mcp_router import ImageContent


@registry.tool()
async def render_chart(data: list[float]) -> ImageContent:
    png_bytes = render_png(data)
    import base64

    return ImageContent(data=base64.b64encode(png_bytes).decode(), mimeType="image/png")
```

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

## TaskExistsError

**Provisional.** This follows non-final spec text and may change in a minor release. See [Stability](stability.md#provisional-features).

```python
from fastapi_mcp_router import TaskExistsError
```

`ValueError` subclass. Raise it from `TaskStore.create` when the `task_id` already exists. The router re-raises it untouched; it treats any other exception from `create` as a possibly partial write and cancels the record.

## ResourceProvider

```python
from fastapi_mcp_router import ResourceProvider
```

ABC for resource providers. Implement async `list_resources` and `read_resource`, plus `subscribe` and `unsubscribe`; `watch` is optional. Register one with [`add_resource_provider()`](#add_resource_provider).

## FileResourceProvider

```python
from fastapi_mcp_router import FileResourceProvider
```

Sandboxed local filesystem provider.

```python
FileResourceProvider(
    root_path: str | Path,
    allowed_extensions: set[str] = {".txt", ".md", ".json", ".yaml"},
    list_cache_ttl: float | None = None,
)
```

| Argument | Default | Description |
|----------|---------|-------------|
| `root_path` | required | Root directory for sandboxed file access |
| `allowed_extensions` | `{".txt", ".md", ".json", ".yaml"}` | Permitted file extensions |
| `list_cache_ttl` | `None` | Seconds to reuse a listing; `None` walks the tree on every `list_resources` call (see below for concurrent calls) |

**Raises:** `ValueError` if `list_cache_ttl` is not a positive, finite number or `None` (`bool` is rejected).

With `list_cache_ttl` set, files added or removed meanwhile show up only after the TTL expires, so staleness is bounded by the TTL. Concurrent `list_resources` calls share one directory walk, with or without a TTL; without one, sharing is per event loop, a call that joins a running walk can get a listing that predates it by up to one walk, and a call that starts after the walk finishes walks again. A failed walk is not cached.

Rejects path traversal, enforces 10 MB limit, filters by extension. URIs have the shape `file:///<relative path>`. Every rejection is `-32602`: a `..` segment raises `Path traversal not allowed: <uri>`; a file over 10 MB raises `File exceeds 10 MB limit (<n> bytes): <uri>`, or `File exceeds 10 MB limit: <uri>` if it grows past 10 MB after that check; a path outside the root (including a symlink escape), a missing file, a directory or other non-regular file, or a disallowed extension raises `Resource not found: <uri>`.

## Resource

```python
from fastapi_mcp_router import Resource
```

Dataclass for resource metadata: `uri`, `name`, `description`, optional `mime_type` and `icons`. A provider's `list_resources` returns a list of them.

## ResourceContents

```python
from fastapi_mcp_router import ResourceContents
```

Dataclass for resource content: `uri`, optional `mime_type`, and mutually exclusive `text` and `blob` (base64) fields. A provider's `read_resource` returns one.

## SessionStore

```python
from fastapi_mcp_router import SessionStore
```

Abstract base class for session persistence. All methods are async.

### Abstract Methods

```python
async SessionStore.create(protocol_version: str, client_info: dict, capabilities: dict) -> Session
async SessionStore.get(session_id: str) -> Session | None
async SessionStore.peek(session_id: str) -> Session | None
async SessionStore.update(session: Session) -> None
async SessionStore.delete(session_id: str) -> None
async SessionStore.enqueue_message(session_id: str, message: dict) -> None
async SessionStore.dequeue_messages(session_id: str) -> list[dict]
async SessionStore.list_sessions() -> list[str]
async SessionStore.find_subscribers(uri: str) -> list[str]
```

| Method | Description |
|--------|-------------|
| `create` | Creates session with UUID4 id and UTC timestamps. Raises `MCPError` when the session cannot be created: `-32000` ("Too many active sessions") from either built-in store at its `max_sessions` cap, `-32603` from a `RedisSessionStore` failure, including a Redis client or ACL user that rejects the sorted-set commands the cap uses |
| `get` | Returns session or `None` if expired/absent; returns it with `last_activity` set to now. `RedisSessionStore` refreshes only the TTL (and index and owner entries) and does not rewrite the stored value |
| `peek` | Returns session or `None` like `get` without updating `last_activity` or the TTL. Abstract: implement it as a read-only lookup. The router uses it before the owner check so a non-owner cannot keep another caller's session alive |
| `update` | Persists changes to an existing session. A built-in store with a per-caller limit raises `MCPError` `-32000` here when the owner is at the limit; this can occur only when `update()` stores an unbound session: its first `update()` after `create()`, or one that was deleted or expired after the request read it (for example, with a store using the default `add_subscription()`, `resources/subscribe` racing a `DELETE`; `InMemorySessionStore` and `RedisSessionStore` do not call `update()` there) |
| `delete` | Removes a session |
| `enqueue_message` | Appends to queue (max 1000; silently drops if full; a message for an absent session is never returned by a later read) |
| `dequeue_messages` | Returns all messages and clears queue atomically; returns `[]` when the session is absent or expired |
| `list_sessions` | Returns the ids of all live (non-expired) sessions. Backs `MCPRouter.notify_tools_list_changed()` / `notify_resources_list_changed()` / `notify_prompts_list_changed()`, which enqueue a notification onto every id this returns. Includes `subscriptions/listen` sessions (distinguish by `protocol_version`) |
| `find_subscribers` | Returns the ids of live sessions whose subscriptions set contains `uri`. Backs `MCPRouter.notify_resource_updated(uri)` |

### Optional Methods

```python
async SessionStore.wait_for_messages(session_id: str, timeout: float) -> list[dict]
async SessionStore.add_subscription(session_id: str, uri: str, max_subscriptions: int = 100) -> SubscriptionResult
async SessionStore.remove_subscription(session_id: str, uri: str) -> bool
```

`wait_for_messages` returns the queued messages, waiting up to `timeout` seconds for one to arrive. The router calls it on every stream tick in place of `dequeue_messages`. The default dequeues at once, then polls `dequeue_messages` once a second until the deadline; both bundled stores use it, so delivery can lag a `notify_*` call by about a second. A store with a push channel may override it to wake sooner. It must not return `[]` before the timeout, a message enqueued during the wait is returned by that call or the next wait or dequeue and is never lost unless the call is cancelled after it has taken messages off the queue, and a `timeout` of zero or less checks once without blocking. The router cancels a pending wait only when the stream ends. If the store raises, an SSE stream logs a warning, with the traceback for any exception other than `MCPError`, and retries on the next tick, and five consecutive failures end the stream with an `event: error` frame; a `subscriptions/listen` stream ends with an error frame carrying an `MCPError`'s code and message, or `-32603` "Internal error" for any other exception.

`resources/subscribe` and `resources/unsubscribe` call these instead of editing a `Session` and calling `update()`. They are not abstract: the defaults call `get()`, change `subscriptions`, and call `update()`, which loses a concurrent change on a store whose `update()` replaces the whole record. A store whose `get()` or `update()` can suspend between the read and the write must override both with an atomic step; the defaults keep the guarantee only when `get()` and `update()` never suspend between the read and the write.

| Method | Description |
|--------|-------------|
| `add_subscription` | Adds `uri` unless the session already holds `max_subscriptions`. Returns `SubscriptionResult`; the router answers `LIMIT_REACHED` with `-32602` "Subscription limit exceeded (max 100)" |
| `remove_subscription` | Removes `uri`. Returns `False` when the session is absent or expired, `True` otherwise, including when `uri` was not subscribed |

`RedisSessionStore` overrides both with a compare-and-set Lua script on the session key, retrying when another writer changed the record first, and refreshes the key TTL. `InMemorySessionStore` overrides both too: it edits under its lock and never revives a deleted or expired session (it returns `SESSION_NOT_FOUND` / `False`). Only a custom store using the default `SessionStore` methods can re-store such a session through `update()`. The Redis override makes at most 20 attempts, sleeping a short randomized backoff (growing per attempt, capped at 10 ms) between them, then raises `MCPError(-32603)`. `add_subscription()` also refreshes the session-index entry and its own URI entry, including when it returns `ALREADY_SUBSCRIBED`; if the session key is gone by then, it removes both entries again; neither method refreshes the owner entry, so a direct caller should call `get()` first, as the router does. `resources/unsubscribe` is idempotent for a uri that is not subscribed (it returns `{}`), but like `resources/subscribe` it returns `-32602` "Session not found" when the session vanishes mid-call.

### SubscriptionResult

```python
from fastapi_mcp_router import SubscriptionResult
```

Enum returned by `SessionStore.add_subscription`: `ADDED`, `ALREADY_SUBSCRIBED`, `LIMIT_REACHED`, `SESSION_NOT_FOUND`.

## InMemorySessionStore

```python
from fastapi_mcp_router import InMemorySessionStore
```

TTL-based in-memory `SessionStore` implementation.

### Constructor

```python
InMemorySessionStore(
    ttl_seconds: int = 3600,
    max_sessions: int | None = 10_000,
    max_sessions_per_caller: int | None = <derived>,
)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ttl_seconds` | `3600` | Seconds of inactivity before session expires. Raises `ValueError` unless a positive `int` (a `bool` is rejected) |
| `max_sessions` | `10000` | Maximum live sessions; `None` is unlimited. Raises `ValueError` unless a positive `int` or `None` (a `bool` is rejected) |
| `max_sessions_per_caller` | `max(1, max_sessions // 10)` (1,000 by default; `None` when `max_sessions` is `None`) | Maximum live sessions per caller; pass `None` to opt out. Raises `ValueError` unless a positive `int` or `None` (a `bool` is rejected), or if it is not strictly less than `max_sessions` (default 10,000) unless `max_sessions` is `None` |

Uses `asyncio.Lock` for concurrent safety. Single-process only: state is not shared between workers and is lost on restart; use `RedisSessionStore` for production. `get()` removes an expired session when it is read, and `create()` also sweeps every expired session, at most once per `ttl_seconds`, so sessions that are never read again do not accumulate. Unless `max_sessions` is `None`, a full store sweeps expired sessions at most once per `min(1 s, ttl_seconds)`; if it is still full, `create()` raises `MCPError(-32000, "Too many active sessions")` and stores nothing. Every live entry counts, including `subscriptions/listen` sessions.

`max_sessions_per_caller` limits one caller's live sessions. The two limits differ: `max_sessions` counts every live entry from all callers and is checked in `create()`; `max_sessions_per_caller` counts one caller's live sessions and is checked when the router binds the owner during `initialize` and `subscriptions/listen`. Both apply, and the first one reached rejects. Each caller identity has its own count (see [Session Ownership](sessions.md#session-ownership)). Without an `auth_validator`, each distinct `X-API-Key` or Bearer token is a separate caller. Only requests with no derivable identity (no `oauth_client_id`, `connection_id`, Bearer token, or API key, which happens when an `auth_validator` accepts a request without credentials) share one anonymous count. `subscriptions/listen` sessions count toward both. `InMemorySessionStore` counts per process; `RedisSessionStore` accepts the same parameter and counts across workers (see [RedisSessionStore](#redissessionstore)). A rejection is `-32000` ("Too many active sessions for this caller") at HTTP 200, not the HTTP 429 of the listen-stream cap. An explicit `max_sessions_per_caller` must be a positive `int` or `None` (a `bool` is rejected) and, unless `max_sessions` is `None`, strictly less than it; otherwise the constructor raises `ValueError`. The store checks the limit once per session, on the first `update()` that stores it with its owner, which the router makes right after `create()` during `initialize` and `subscriptions/listen`. Created-but-unbound sessions do not count. Later `update()` calls on a bound session never check the limit or remove the session. Deleting or expiring a session unbinds it, so an `update()` that stores it again is a new binding, checked like a first `update()`. `resources/subscribe` and `resources/unsubscribe` do not call `update()` on `InMemorySessionStore` or `RedisSessionStore`: racing a `DELETE` or expiry, they return `-32602` "Session not found". Only a custom store using the default `SessionStore.add_subscription()` / `remove_subscription()` re-binds the session there, and at the limit the session stays removed and the request gets `-32000`. At the limit, the first `update()` removes the session and raises `MCPError(-32000, "Too many active sessions for this caller")`; `create()` does not enforce it. The per-caller limit is a fairness control, not an abuse boundary: without an `auth_validator` each non-empty `X-API-Key` or Bearer value from a loopback client is a new caller identity, and callers with no identity share one anonymous bucket.

### list_sessions() / find_subscribers()

```python
async InMemorySessionStore.list_sessions() -> list[str]
async InMemorySessionStore.find_subscribers(uri: str) -> list[str]
```

`list_sessions()` returns the ids of sessions currently present and unexpired, judged against the current time without mutating or removing expired entries (expired entries are removed by `get()` and by `create()`'s sweep). Sessions created by `subscriptions/listen` streams appear in this list too; distinguish them by `protocol_version` (`2026-07-28`). `find_subscribers(uri)` returns the same live-session filter intersected with `uri in session.subscriptions`.

**Example:**

```python
store = InMemorySessionStore()
session = await store.create("2025-11-25", {}, {})
live_ids = await store.list_sessions()
assert session.session_id in live_ids

await store.update(session)  # with InMemorySessionStore, session.subscriptions is mutated via resources/subscribe
subscribers = await store.find_subscribers("file:///data/report.txt")
```

## TaskStore

**Provisional.** This follows non-final spec text and may change in a minor release. See [Stability](stability.md#provisional-features).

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
| `create` | Stores a new record at revision 0; expired records are absent and do not count. When `max_active` is set and the record's owner already holds that many non-terminal records (anonymous callers share one count), nothing is stored and it returns `False`. Otherwise it returns `True` and enforces the retention bound: at most `2 * max_active` records per owner, evicting that owner's terminal records in finish order (the order in which the store applied the terminal updates), never a non-terminal one. With `max_active=None` nothing bounds retention except the TTL. Creating a live duplicate id raises `TaskExistsError` (a `ValueError` subclass) and leaves the stored record unchanged; the router re-raises it untouched, while any other exception is treated as a possibly partial write and the record is cancelled. If cancelled, the record must be either visible to a subsequent `get` or never stored |
| `get` | Returns a copy of the record, or `None` when absent or expired (`now >= expires_at`). No owner check. The worker running a task polls it about once per second for that task, so keep it cheap. A read after a successful `create` or `update` must see that write: two consecutive `None` reads make the worker cancel its running handler |
| `update` | Compare-and-set on `record.revision`. Replaces only `status`, `last_updated_at`, `input_requests`, `input_responses`, `result`, and `error`. Returns the stored record at `revision + 1`, or `None` when the record is absent, expired, terminal, or the revision differs. A terminal record is never changed |

There are no delete or list methods: records leave a store by expiry or retention eviction.

**Example:**

```python
class MyTaskStore(TaskStore):
    async def create(self, record, max_active): ...
    async def get(self, task_id): ...
    async def update(self, record): ...


router = MCPRouter(
    extensions={TASKS_EXTENSION: {}},
    tasks=TaskConfig(store=MyTaskStore()),
)
```

A shared store shares task state, so any worker can serve `tasks/get`, `tasks/update`, and `tasks/cancel`. The worker running the handler picks up a change within about 1 s by polling `get`, and pushes `notifications/tasks` for it to its own streams; a serving worker pushes its own writes to its own streams.

## TaskStoreHarness

**Provisional.** `TaskStoreHarness` and `TASK_STORE_CHECKS` may change in a minor release. See [Stability](stability.md#provisional-features).

```python
from fastapi_mcp_router import TaskStoreHarness
```

Frozen, keyword-only dataclass handed to each contract check. Its one field, `make_store: Callable[[], Awaitable[TaskStore]]`, builds the store under test.

## TASK_STORE_CHECKS

**Provisional.** See [TaskStoreHarness](#taskstoreharness).

```python
from fastapi_mcp_router import TASK_STORE_CHECKS
```

Tuple of async callables, one per guarantee listed in the `TaskStore` docstring. Each takes a `TaskStoreHarness` and raises `AssertionError` naming the guarantee and the observed value. Checks create only their own records, so they need no empty database. Task checks finish their anonymous records; other records stay until they expire. Records that stay count toward a shared backend's limits until they expire, so run the suite under its own namespace (for the Redis stores, a dedicated `key_prefix`). Run them against a custom store:

```python
@pytest.mark.asyncio
@pytest.mark.parametrize("check", TASK_STORE_CHECKS, ids=lambda c: c.__name__)
async def test_store_meets_contract(check):
    await check(TaskStoreHarness(make_store=make_my_store))
```

## SessionStoreHarness

**Provisional.** `SessionStoreHarness` and `SESSION_STORE_CHECKS` may change in a minor release. See [Stability](stability.md#provisional-features).

```python
from fastapi_mcp_router import SessionStoreHarness
```

Frozen, keyword-only dataclass handed to each contract check. `make_store: Callable[[], Awaitable[SessionStore]]` builds the store under test. `expire: Callable[[SessionStore, str], Awaitable[None]]` ends one session's lifetime the way the backend's own expiry would.

## SESSION_STORE_CHECKS

**Provisional.** See [SessionStoreHarness](#sessionstoreharness).

```python
from fastapi_mcp_router import SESSION_STORE_CHECKS
```

Tuple of async callables, one per guarantee listed in the `SessionStore` docstring. Each takes a `SessionStoreHarness` and raises `AssertionError` naming the guarantee and the observed value. Checks create only their own sessions, so they need no empty database. Sessions stay until they expire. Records that stay (anonymously bound sessions included) count toward a shared backend's limits until they expire, so run the suite under its own namespace (for the Redis stores, a dedicated `key_prefix`). Run them against a custom store:

```python
@pytest.mark.asyncio
@pytest.mark.parametrize("check", SESSION_STORE_CHECKS, ids=lambda c: c.__name__)
async def test_store_meets_contract(check):
    await check(SessionStoreHarness(make_store=make_my_store, expire=expire_session))
```

## InMemoryTaskStore

**Provisional.** This follows non-final spec text and may change in a minor release. See [Stability](stability.md#provisional-features).

```python
from fastapi_mcp_router import InMemoryTaskStore
```

In-process `TaskStore`, used when `TaskConfig.store` is not given. Takes no constructor arguments.

It holds no asyncio primitives and its methods never suspend, so each call is atomic within one event loop. It stores and returns copies of records, judges expiry with `time.time()`, and keeps all state in process memory, so everything is lost on restart. The retention bound is enforced in `create`, which tracks each owner's finish order privately. Without `TaskConfig.max_per_caller` nothing bounds retention except the TTL.

## RedisTaskStore

**Provisional.** This follows non-final spec text and may change in a minor release. See [Stability](stability.md#provisional-features).

```python
from fastapi_mcp_router import RedisTaskStore
```

`TaskStore` backed by Redis, shared by every worker that uses the same Redis. It is a reference implementation of the `TaskStore` guarantees. Constructor: `RedisTaskStore(redis_client: object, *, key_prefix: str = "mcp:")`. Raises `RuntimeError` when redis-py is not installed (`pip install 'fastapi-mcp-router[redis]'`).

| Parameter | Default | Description |
|-----------|---------|-------------|
| `redis_client` | required | A `redis.asyncio.Redis` (either `decode_responses` setting) |
| `key_prefix` | `"mcp:"` | Start of every key name. Stores with different prefixes on one Redis share no keys, caps, or retention, provided no prefix is a prefix of another (`mcp:` and `mcp:session:` alias). Raises `ValueError` unless a non-empty `str` without whitespace, a backslash, or any of `*?[]` |


`create` and `update` are one `EVAL` each, so the cap, the retention bound, and the revision check hold across workers; `get` is one `HGETALL`. Expiry uses the worker clock (`now >= expires_at`), and every key also gets a Redis expiry a fixed margin after the record expires. `update` ignores `record.owner`, as `TaskStore.update` requires; the owner keys come from the stored record. Requires standalone Redis 4.0 or later; Redis Cluster is not supported. Redis exceptions propagate unchanged. Keys and ACL commands are under [Redis ACL](operations.md#redis-acl).

## TaskRecord

**Provisional.** This follows non-final spec text and may change in a minor release. See [Stability](stability.md#provisional-features).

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

## TaskStatus

**Provisional.** This follows non-final spec text and may change in a minor release. See [Stability](stability.md#provisional-features).

```python
from fastapi_mcp_router import TaskStatus
```

Type alias for `TaskRecord.status`:

```python
TaskStatus = Literal["working", "input_required", "completed", "failed", "cancelled"]
```

## AuthValidator

```python
from fastapi_mcp_router import AuthValidator
```

Type alias for the `auth_validator` callback:

```python
AuthValidator = Callable[[Request, str | None, str | None], Awaitable[object]]
#                         request,  api_key,    bearer_token
```

A falsy return rejects the request with HTTP 401. A truthy return is stored at `request.state.auth_context`. See [Auth Validator](auth.md#auth-validator).

## ToolFilter

```python
from fastapi_mcp_router import ToolFilter
```

Type alias for per-request tool filtering:

```python
ToolFilter = Callable[[Request], list[str] | Awaitable[list[str] | None] | None]
#                     request -> excluded_tool_names or None (sync or async)
```

The filter applies to `tools/list` and `tools/call`. An excluded tool is rejected on `tools/call` like an unknown tool (200, `-32602`). The callback runs once per `tools/list` and `tools/call` request.

## ScopeReader

```python
from fastapi_mcp_router import ScopeReader
```

Type alias for the `granted_scopes` callback:

```python
ScopeReader = Callable[[object], Iterable[str]]
#                      request.state.auth_context -> granted scopes
```

Synchronous. Receives the value `auth_validator` stored at `request.state.auth_context` and returns the already-expanded set of scopes granted to the caller; the library checks exact membership and does not expand hierarchies. A string, bytes, or non-string item in the result fails the request as an unexpected error. A scoped tool registered on the registry after construction without `granted_scopes` answers `-32603`, and one error is logged per tool. See [Tool Scopes](auth.md#tool-scopes).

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

## encode_cursor()

```python
from fastapi_mcp_router import encode_cursor

encode_cursor(offset: int) -> str
```

Encodes a zero-based offset as an opaque pagination cursor. Use it in tests to build a cursor for a known offset. Raises `ValueError` for a negative offset.

## paginate()

```python
from fastapi_mcp_router import paginate

paginate(items: list, cursor: str | None, page_size: int = 100) -> tuple[list, str | None]
```

Returns one page of `items` and the cursor for the next page, or `None` on the last page. Raises `ValueError` for a malformed cursor or a `page_size` below 1. Cursors are not stable across list mutations. See [Pagination](protocol.md#pagination).

## tool_call_request()

```python
from fastapi_mcp_router import tool_call_request

tool_call_request(
    name: str,
    arguments: Mapping[str, object] | None = None,
    *,
    protocol_version: str = "2026-07-28",
    client_capabilities: Mapping[str, object] | None = None,
) -> ToolCallRequest
```

Builds a `tools/call` request for tests: a dict with `json` (the JSON-RPC 2.0 body, id `1`, `arguments` defaulting to `{}`) and `headers`, to pass as `client.post(path, **request)`. On `2026-07-28`, `params._meta` carries the protocol version and `client_capabilities` (default `{}`), and the headers are `MCP-Protocol-Version`, `Mcp-Method`, and `Mcp-Name`; a name is sent base64-wrapped when it has any character outside 0x20-0x7E, leading or trailing whitespace, or starts with `=?base64?` and ends with `?=`. On a legacy version only `MCP-Protocol-Version` is set and there is no `_meta`. Each call returns fresh dicts, with no I/O. Credentials are not added. `ToolCallRequest` is a `TypedDict` that is not exported.

Raises `ValueError` for a `protocol_version` this library does not speak (the message lists the supported ones), and for `client_capabilities` with a legacy version. See [Testing Your Tools](testing.md).

## Session

```python
from fastapi_mcp_router import Session
```

Dataclass tracking a single MCP session.

| Field | Type | Description |
|-------|------|-------------|
| `session_id` | `str` | UUID4 identifier |
| `created_at` | `datetime` | UTC creation time |
| `last_activity` | `datetime` | Last access time. `get()` sets it to now on the returned object; `RedisSessionStore` persists it only on `create()` and `update()` |
| `protocol_version` | `str` | Negotiated protocol version |
| `client_info` | `dict` | Client `clientInfo` |
| `capabilities` | `dict` | Client capabilities |
| `message_queue` | `list[dict]` | Queued messages (max 1000) |
| `subscriptions` | `set[str]` | Resource URIs (max 100) |
| `owner` | `str \| None` | Opaque identity of the caller that initialized the session; `None` means anonymous, and only an anonymous caller can use that session. Custom stores must persist it in `update()` |

## RedisSessionStore

```python
from fastapi_mcp_router import RedisSessionStore
```

Redis-backed session store for multi-instance deployments.

```python
RedisSessionStore(
    redis_client,
    ttl_seconds: int = 7200,
    max_sessions: int | None = 10_000,
    max_sessions_per_caller: int | None = <derived>,
    *,
    key_prefix: str = "mcp:",
)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ttl_seconds` | `7200` | Seconds of inactivity before the session key expires. Raises `ValueError` unless a positive `int` (a `bool` is rejected) |
| `max_sessions` | `10000` | Maximum live sessions; `None` is unlimited. Raises `ValueError` unless a positive `int` or `None` (a `bool` is rejected) |
| `max_sessions_per_caller` | `max(1, max_sessions // 10)` (`None` when `max_sessions` is `None`) | Maximum live sessions per caller across workers; pass `None` to opt out. Same `ValueError` rules as [`InMemorySessionStore`](#inmemorysessionstore); binding semantics are in [Session Stores](sessions.md#session-stores) |
| `key_prefix` | `"mcp:"` | Start of every key name. Stores with different prefixes on one Redis share no keys, caps, or sessions, provided no prefix is a prefix of another (`mcp:` and `mcp:session:` alias). Changing it on a live deployment abandons the existing sessions until they expire. Raises `ValueError` unless a non-empty `str` without whitespace, a backslash, or any of `*?[]` |

Requires `redis.asyncio` (install `redis` package). It is a reference implementation of the `SessionStore` guarantees. **Known limits:** the rolling-upgrade window described under `list_sessions()` and `find_subscribers()` below is a temporary exception to `check_list_sessions_has_live_sessions` and `check_find_subscribers_matches_exact_uri`. Keys, shown with the default `key_prefix`: `mcp:session:{id}`, `mcp:queue:{id}`, the sorted set `mcp:session-index` that scores each session id by its key's expiry time, one sorted set per subscribed URI at `mcp:session-subscribers:{sha256(uri)}`, and, when a per-caller limit applies, one sorted set per owner at `mcp:session-owner:{sha256(owner)}` (`mcp:session-owner:anonymous` for an anonymous caller). The index and subscriber sets are written whether or not `max_sessions` is set. `create()` and `update()` write with `SET key value EX ttl`. `get()` sends no `SET`: one pipeline refreshes the TTL with `EXPIRE`, which does not create a missing key, so it does not overwrite a concurrent `update()` or recreate a deleted session; when `EXPIRE` finds the key gone, it removes the index and owner entries it just added and returns `None`. `enqueue_message` runs one `EVAL` script on `mcp:queue:{id}`: below 1,000 messages it runs `LPUSH` and `EXPIRE` and returns 1; otherwise it pushes nothing, returns 0, and the store logs the drop. `dequeue_messages` returns `[]` and deletes the queue once the session key is gone. A command the Redis ACL denies raises `MCPError(-32603)`; see [Redis ACL](operations.md#redis-acl). `create()` prunes index entries past a 60 second grace window and, with `max_sessions` set, counts the unexpired entries and raises `MCPError(-32000, "Too many active sessions")` at the cap. The cap is soft: the count and the insert are not atomic, so concurrent creates can overshoot slightly. The store always sends `ZADD`, `ZRANGEBYSCORE`, `ZREM`, and `ZREMRANGEBYSCORE`, plus `ZCOUNT` only with `max_sessions` set and `ZCARD` only with a per-caller limit; allow all six in the ACL whatever the limits. Keys and commands are listed in [Redis ACL](operations.md#redis-acl). With a per-caller limit, `get()` adds the session to its owner set, `update()` raises `MCPError(-32000)` at the limit (binding semantics: see [Session Ownership](sessions.md#session-ownership)), and `delete()` always reads the session first to find its subscribed URIs and, with a per-caller limit, its owner; then deletes the session and queue keys and removes the owner, URI-set and session-index entries in one pipeline (one `MULTI`/`EXEC` transaction on standalone Redis), so a failure leaves the session and its entries together. A record whose owner cannot be read is still deleted. The per-caller limit is strict on standalone Redis (a binding never succeeds past it, though a concurrent binding can be refused even when it would have fit) and soft on Redis Cluster, where concurrent bindings can overshoot slightly.

### RedisSessionStore.list_sessions() / find_subscribers()

```python
async RedisSessionStore.list_sessions() -> list[str]
async RedisSessionStore.find_subscribers(uri: str) -> list[str]
```

`list_sessions()` reads the candidate ids from `{prefix}session-index` with `ZRANGEBYSCORE` and returns only those whose session key still exists, so it never scans the keyspace. `find_subscribers(uri)` reads the candidates from the URI's subscriber set and returns only the ids whose session key still exists and whose record lists `uri`. The sets are supersets checked against the records, so an expired or deleted session is never returned. Workers on 0.9.0 and earlier never write the subscriber sets, and write the session index only when `max_sessions` is set (the default; 0.5.0 and earlier never). During a rolling upgrade, `find_subscribers()` can omit a session whose subscriptions only old workers changed, and `list_sessions()` can omit a session that only old workers running with `max_sessions=None` created or refreshed. Both last until an upgraded worker's `get()` or `update()` of that session, at most one session TTL after the last old worker stops. Both raise `MCPError(-32603)` on Redis errors. Sessions created by `subscriptions/listen` streams appear in this list too; distinguish them by `protocol_version` (`2026-07-28`).

## ResourceTemplate

```python
from fastapi_mcp_router import ResourceTemplate
```

Dataclass returned by `ResourceRegistry.list_templates()` for a `resource()` handler whose URI has `{name}` placeholders.

| Field | Type | Description |
|-------|------|-------------|
| `uri_template` | `str` | URI template with simple `{name}` placeholders (RFC 6570 level 1) |
| `name` | `str` | Human-readable name |
| `description` | `str` | Human-readable description |
| `mime_type` | `str \| None` | MIME type of the content |
| `icons` | `list[Icon] \| None` | Icons, emitted only for protocol versions that support them |

## McpSessionData

```python
from fastapi_mcp_router import McpSessionData
```

Dataclass for session metadata (session_id, oauth_client_id, connection_id, last_event_id, created_at). `owner` is a read-only property derived from the ids (`oauth+conn:{n}:{oauth_client_id}:{connection_id}` when both are set, else `oauth:{id}`, else `conn:{id}`, else `None`); the `owner=` constructor argument is removed.
