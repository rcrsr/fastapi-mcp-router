# API Reference

Reference for every public export of `fastapi_mcp_router`. These names are the public API; see [Stability](stability.md). For wire behavior (methods, validation, status codes), see the [Protocol Reference](protocol.md).

| Group | Symbols |
|-------|---------|
| Routers | [`MCPRouter`](#mcprouter), [`create_prm_router()`](#create_prm_router) |
| Configuration | [`AuthConfig`](#authconfig), [`OAuthConfig`](#oauthconfig), [`SessionConfig`](#sessionconfig), [`StatelessConfig`](#statelessconfig), [`TaskConfig`](#taskconfig), [`TelemetryConfig`](#telemetryconfig), [`ServerInfo`](#serverinfo), [`ServerIcon`](#servericon), [`TASKS_EXTENSION`](#tasks_extension) |
| Tool handler types | [`ToolContext`](#toolcontext), [`ProgressCallback`](#progresscallback), [`CompletionHandler`](#completionhandler), [`ToolAnnotations`](#toolannotations), [`Icon`](#icon), [`ToolResponse`](#toolresponse), [`ResourceTemplate`](#resourcetemplate) |
| Content blocks | [`ContentBlock`](#contentblock), [`TextContent`](#textcontent), [`ImageContent`](#imagecontent), [`AudioContent`](#audiocontent), [`ResourceLinkContent`](#resourcelinkcontent), [`EmbeddedResource`](#embeddedresource), [`EmbeddedResourceContents`](#embeddedresourcecontents) |
| Resources | [`ResourceProvider`](#resourceprovider), [`FileResourceProvider`](#fileresourceprovider), [`Resource`](#resource-1), [`ResourceContents`](#resourcecontents) |
| Errors | [`MCPRouterError`](#mcproutererror), [`MCPError`](#mcperror), [`ToolError`](#toolerror), [`TaskExistsError`](#taskexistserror), [`TaskLimitError`](#tasklimiterror), [`PARSE_ERROR`](#parse_error), [`INVALID_REQUEST`](#invalid_request), [`METHOD_NOT_FOUND`](#method_not_found), [`INVALID_PARAMS`](#invalid_params), [`INTERNAL_ERROR`](#internal_error), [`SERVER_ERROR`](#server_error), [`HEADER_MISMATCH`](#header_mismatch), [`MISSING_REQUIRED_CLIENT_CAPABILITY`](#missing_required_client_capability), [`UNSUPPORTED_PROTOCOL_VERSION`](#unsupported_protocol_version) |
| Session and task stores | [`SessionStore`](#sessionstore), [`InMemorySessionStore`](#inmemorysessionstore), [`RedisSessionStore`](#redissessionstore), [`RedisClient`](#redisclient), [`RedisPipeline`](#redispipeline), [`Session`](#session), [`MCPSessionData`](#mcpsessiondata), [`SubscriptionResult`](#subscriptionresult), [`TaskStore`](#taskstore), [`InMemoryTaskStore`](#inmemorytaskstore), [`RedisTaskStore`](#redistaskstore), [`TaskRecord`](#taskrecord), [`TaskStatus`](#taskstatus) |
| Store contract checks (implemented in `fastapi_mcp_router.testing`) | [`SessionStoreHarness`](#sessionstoreharness), [`SESSION_STORE_CHECKS`](#session_store_checks), [`TaskStoreHarness`](#taskstoreharness), [`TASK_STORE_CHECKS`](#task_store_checks) |
| Callback types | [`AuthValidator`](#authvalidator), [`ToolFilter`](#toolfilter), [`ScopeReader`](#scopereader), [`EventSubscriber`](#eventsubscriber) |
| Session callbacks | [`SessionCallbacks`](#sessioncallbacks), [`SessionGetter`](#sessiongetter), [`SessionCreator`](#sessioncreator), [`SessionDeleter`](#sessiondeleter) |
| Pagination helpers | [`encode_cursor()`](#encode_cursor), [`paginate()`](#paginate) |
| Test helpers (implemented in `fastapi_mcp_router.testing`) | [`tool_call_request()`](#tool_call_request), [`ToolCallRequest`](#toolcallrequest) |

## MCPRouter

```python
from fastapi_mcp_router import MCPRouter
```

`APIRouter` subclass with built-in tool, resource, and prompt registries. Creates all MCP endpoints on construction.

### Constructor

```python
MCPRouter(
    *,
    auth: AuthConfig | None = None,
    oauth: OAuthConfig | None = None,
    sessions: SessionConfig | None = None,
    tool_filter: ToolFilter | None = None,
    server_info: ServerInfo | None = None,
    extensions: dict[str, dict[str, object]] | None = None,
    rate_limit_dependency: Callable[..., Awaitable[None]] | None = None,
    completion_handler: CompletionHandler | None = None,
    stateless: StatelessConfig | None = None,
    tasks: TaskConfig | None = None,
    telemetry: TelemetryConfig | None = None,
    allowed_origins: Sequence[str] | None = None,
    max_body_bytes: int | None = 4_194_304,
)
```

All 13 parameters are keyword-only. `MCPRouter` is the only way to build the router; there is no factory. The router owns its tool, resource, and prompt registries: register with `@mcp.tool()`, `@mcp.resource()`, `@mcp.prompt()`, and `mcp.register_provider()`.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `auth` | `AuthConfig \| None` | `None` | Authentication settings; see [AuthConfig](#authconfig). `None` accepts only direct loopback requests (no `Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host`, `X-Forwarded-Proto`, `X-Real-IP`, `X-Client-IP`, `Via`, `CF-Connecting-IP`, or `True-Client-IP` header) that carry `X-API-Key` or a Bearer token, and returns 401 otherwise; see [Authentication](auth.md#auth-validator) |
| `oauth` | `OAuthConfig \| None` | `None` | OAuth protected-resource metadata and the base URL of the 401 `resource_metadata` challenge; see [OAuthConfig](#oauthconfig) |
| `sessions` | `SessionConfig \| None` | `None` | Session persistence and the legacy stream and sampling options; see [SessionConfig](#sessionconfig). `None` makes legacy requests stateless |
| `tool_filter` | `ToolFilter \| None` | `None` | Per-request tool filtering |
| `server_info` | `ServerInfo \| None` | `None` | Server metadata for `initialize` and `server/discover` |
| `extensions` | `dict[str, dict[str, object]] \| None` | `None` | Extension settings keyed by extension identifier, advertised as `capabilities.extensions` in `server/discover` and in `initialize`. `initialize` never lists the tasks extension. Must not contain `TASKS_EXTENSION`; use `tasks=`. Deep-copied at construction. `None` or `{}` omits `capabilities.extensions`, except that `tasks=` still adds it in `server/discover` |
| `rate_limit_dependency` | `Callable \| None` | `None` | FastAPI rate limit dependency |
| `completion_handler` | [`CompletionHandler`](#completionhandler) \| None | `None` | Async `(ref, argument)` callback serving `completion/complete`; its presence advertises the `completions` capability on `server/discover` and in the legacy `initialize` response |
| `stateless` | `StatelessConfig \| None` | `None` | Stateless request handling settings; see [StatelessConfig](#statelessconfig). `None` uses the defaults |
| `tasks` | `TaskConfig \| None` | `None` | Tasks extension settings; see [TaskConfig](#taskconfig). Passing it is the only way to enable tasks, and it advertises `TASKS_EXTENSION` (value `{}`) in `server/discover` |
| `telemetry` | `TelemetryConfig \| None` | `None` | OpenTelemetry settings; see [TelemetryConfig](#telemetryconfig). `None` uses the defaults |
| `allowed_origins` | `Sequence[str] \| None` | `None` | Origins allowed besides loopback (`localhost`, `127.0.0.1`, `[::1]`), as exact `scheme://host[:port]` strings. A request whose `Origin` header is neither loopback nor listed gets 403 before authentication; requests without `Origin` pass. `None` or `[]` allows loopback only; `"*"` or `["*"]` disables the check. See [Origin Validation](auth.md#origin-validation) |
| `max_body_bytes` | `int \| None` | `4194304` | Largest POST body in bytes (4 MiB). A larger body gets HTTP 413 with `-32600` and `id` null, after the Origin and authentication checks. `None` disables the limit |

**Raises:**
- `ValueError` "{name} must be an instance of {Type} or None, got {T}." if `auth`, `oauth`, `sessions`, `stateless`, `tasks`, or `telemetry` is not an instance of its config class or `None`; the config classes raise their own `ValueError`s when built
- `ValueError` if `allowed_origins` is a bare string other than `"*"`, not a sequence, or holds an empty or non-string entry, `"null"`, an entry that is not exactly `scheme://host[:port]`, a `"*"` inside a host, or `"*"` combined with other entries
- `ValueError` if `max_body_bytes` is a `bool`, not an `int`, or not positive
- `ValueError` if `tool_filter`'s first parameter is annotated `bool` or named `is_oauth` (the filter now receives the `Request`)
- `ValueError` if `completion_handler` is not an `async def` callable
- `ValueError` if `extensions` is not a dict or `None`, a key is not a non-empty string, a value is not a dict, or the mapping is not JSON-serializable
- `ValueError` if `extensions` contains `TASKS_EXTENSION` ("tasks= is the only way to enable tasks"), with or without `tasks=`
- `ValueError` if `tool_filter` is not callable or `None`, `server_info` is not a dict or `None`, or `server_info["icons"]` is not a list
- `ValueError` if `server_info` holds an invalid icon


### Methods

#### tool()

```python
MCPRouter.tool(
    name: str | None = None,
    *,
    description: str | None = None,
    input_schema: type[BaseModel] | None = None,
    annotations: ToolAnnotations | None = None,
    output_schema: type[BaseModel] | None = None,
    title: str | None = None,
    icons: list[Icon] | None = None,
    task_support: Literal["forbidden", "optional", "required"] = "forbidden",
    scopes: Sequence[str] | None = None,
) -> Callable[[F], F]
```

The decorator returns the function unchanged, so it keeps its type. In `Callable[[F], F]` (here and in the other two decorator signatures below), `F` is the decorated function's own type, so the decorator hands back exactly what it received; `F` is not exported.

Decorator. Registers an async function as an MCP tool.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `name` | Function name | Tool identifier |
| `description` | Docstring | Tool description |
| `input_schema` | Auto-generated | `BaseModel` subclass describing the parameters; advertised as `model_json_schema()`, plus `additionalProperties: false` when unknown arguments are rejected, and used to validate arguments. A `dict` raises `ValueError` (see [Explicit Schemas](tools.md#explicit-schemas)) |
| `annotations` | `None` | A `ToolAnnotations` model (e.g., `ToolAnnotations(readOnlyHint=True)`); a `dict` raises `ValueError` at registration. See [ToolAnnotations](#toolannotations). |
| `output_schema` | `None` | Pydantic model class (`RootModel` subclasses allowed) for the structured result; enables `structuredContent`. `outputSchema` is `model_json_schema(mode="serialization")`; each result is validated and a failure is `-32603`, except a returned model instance, which is type-checked only (see [Output Schemas](tools.md#output-schemas)). A dict or non-model raises `ValueError`. Neither `outputSchema` nor `structuredContent` is emitted on `2025-03-26` (including requests with no session and no version header); the tool still returns text. On `2025-06-18` and `2025-11-25` a non-object `outputSchema` or result is omitted as well; non-object structured output needs `2026-07-28` |
| `title` | `None` | Human-readable tool title. See [Titles and Icons](tools.md#titles-and-icons) |
| `icons` | `None` | List of `Icon` models; a `dict` entry raises `ValueError` at registration. See [Icon](#icon) and [Titles and Icons](tools.md#titles-and-icons). |
| `task_support` | `"forbidden"` | Whether the tool may run as a task: `"forbidden"`, `"optional"`, or `"required"`; `"required"` only checks the client declaration and does not force `start_task()`. Provisional. See [Tasks](tasks.md#enabling-tasks) |
| `scopes` | `None` | Sequence of scope tokens a caller must all hold to call the tool; duplicates are removed, first-seen order kept. Requires a router built with `auth=AuthConfig(validator=..., granted_scopes=...)`: registering a tool with scopes on a router without it raises `ValueError`. Scopes are enforced only by such a router, and are not advertised in `tools/list`. A caller missing one gets HTTP 403 `insufficient_scope`; see [Tool Scopes](auth.md#tool-scopes) |

**Raises:** `TypeError` if the function is not async, or the decorator is used without parentheses (`@mcp.tool` instead of `@mcp.tool()`). `ValueError` if the tool name is not 1-128 ASCII characters from `A-Z a-z 0-9 _ - .` (an explicit `name=""` included) or is already registered (the same function registered twice included). `ValueError` if `input_schema` is a dict, an instance, a `RootModel` subclass or not a model class, its root schema is not an object, or the model and handler disagree. `ValueError` if `output_schema` is a dict, an instance or not a Pydantic model class, cannot produce a JSON schema, or the tool is an async generator and the model's root schema type is not array. `ValueError` if `annotations` is not a `ToolAnnotations` instance, or `icons` is not a list of `Icon` instances. `ValueError` if `task_support` is not one of the three values, or is not `"forbidden"` and the function has no `ToolContext` parameter, or `scopes` is a bare string, is empty, or holds a non-string or invalid RFC 6749 scope token. `ValueError` if `scopes` is given and the router has no `AuthConfig.granted_scopes`. `ValueError` if `task_support` is not `"forbidden"` and the router has no `tasks=TaskConfig()`. `ValueError` if the `output_schema` model declares no fields, or the handler is annotated to return `ToolResponse` and `output_schema` is set. `ValueError` if the handler's parameter types cannot produce a JSON schema (a plain class, for example). `ValueError` if an `x-mcp-header` annotation is invalid (see [x-mcp-header Rules](protocol.md#x-mcp-header-rules)). `ValueError` if a dependency reads query, path, body, form, file, `Response`, or `WebSocket` data, a bare `Depends()` has no callable type annotation, or a string annotation cannot be resolved.

Filtered parameters (excluded from the auto-generated schema): `self`, `cls`, `*args`, `**kwargs`; `FastAPI.Depends()` defaults and `Annotated[T, Depends(...)]` parameters; `Request` and `BackgroundTasks`; `ProgressCallback` and `ToolContext`.

**Example (title and icons):**

```python
@mcp.tool(
    title="Weather Lookup",
    icons=[Icon(src="https://example.com/icon.png", mime_type="image/png", sizes=["48x48"])],
)
async def get_weather(location: str) -> dict:
    """Get current weather for a location."""
    return {"location": location, "condition": "sunny"}
```

#### resource()

```python
MCPRouter.resource(
    uri_template: str,
    *,
    name: str | None = None,
    description: str | None = None,
    mime_type: str | None = None,
    icons: list[Icon] | None = None,
) -> Callable[[F], F]
```

The decorator returns the function unchanged, so it keeps its type.

Decorator. Registers an async function as an MCP resource handler. URI supports simple `{name}` placeholders only; other RFC 6570 expressions (e.g. `{+path}`, `{?q}`, `{a,b}`) raise `ValueError` at registration. So does a path segment with more than one placeholder (e.g. `{a}-{b}`): at most one placeholder per path segment.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `uri_template` | (required) | URI or URI template string |
| `name` | Function name | Resource display name |
| `description` | Docstring | Resource description |
| `mime_type` | `None` | MIME type for the content |
| `icons` | `None` | List of `Icon` models. A `dict` entry raises `ValueError` at registration. Only emitted in `resources/list` and `resources/templates/list` for clients negotiating `2025-11-25` or later |

**Raises:**
- `TypeError` if the function is not async, or the decorator is used without parentheses
- `ValueError` if the URI contains anything other than simple `{name}` placeholders, or has more than one placeholder in a path segment
- `ValueError` if a placeholder name repeats or is not a valid identifier
- `ValueError` if the template is already registered. Placeholder names are ignored, so `docs://{a}` and `docs://{b}` collide
- `ValueError` if a placeholder names a parameter that is not regular or keyword-only (positional-only, `*args`, or `**kwargs` itself), even when the handler has `**kwargs`
- `ValueError` if a placeholder names no parameter and the handler has no `**kwargs`
- `ValueError` if a required parameter is neither a placeholder nor a `Depends()` parameter
- `ValueError` if `icons` is not a list of `Icon` instances (a `dict` entry included)
- `ValueError` if a dependency reads query, path, body, form, file, `Response`, or `WebSocket` data
- `ValueError` if a bare `Depends()` has no callable type annotation, or a string annotation cannot be resolved

#### prompt()

```python
MCPRouter.prompt(
    name: str | None = None,
    *,
    description: str | None = None,
    icons: list[Icon] | None = None,
) -> Callable[[F], F]
```

The decorator returns the function unchanged, so it keeps its type.

Decorator. Registers a sync or async function as an MCP prompt. Arguments are auto-generated from the function signature.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `name` | Function name | Prompt identifier |
| `description` | Docstring | Prompt description |
| `icons` | `None` | List of `Icon` models. A `dict` entry raises `ValueError` at registration. Only emitted in `prompts/list` for clients negotiating `2025-11-25` or later |

**Raises:** `TypeError` if the decorator is used without parentheses. `ValueError` if a prompt with the same name is already registered. `ValueError` if a parameter is annotated `BackgroundTasks`, `ProgressCallback` or `SamplingManager`, which prompts do not inject. `ValueError` if `icons` is not a list of `Icon` instances (a `dict` entry included). `ValueError` if a dependency reads query, path, body, form, file, `Response`, or `WebSocket` data, a bare `Depends()` has no callable type annotation, or a string annotation cannot be resolved.

#### register_provider()

```python
MCPRouter.register_provider(uri_prefix: str, *, provider: ResourceProvider) -> None
```

Registers a `ResourceProvider` for all URIs starting with `uri_prefix`.

**Raises:** `ValueError` if `list_resources` is not `async def`, if a `FileResourceProvider` is registered under a prefix other than `file://` or `file:///`, or if a provider is already registered under `uri_prefix`.

#### shutdown()

```python
async MCPRouter.shutdown() -> None
```

Sets the router's internal shutdown event, which signals active SSE streams to exit gracefully. A legacy GET stream sends a `: server-shutdown` comment before closing, and a `subscriptions/listen` stream ends with a `complete` result. Running tasks of the tasks extension are marked cancelled and their handlers cancelled. In-flight SSE `tools/call` handlers are cancelled and awaited for up to 5 s (a handler still running after that is left running and logged), and their streams end with no response frame. `shutdown()` does not wait for a client that has stopped reading; its stream ends once the client reads the frames already queued. JSON-mode calls, including a `2026-07-28` call that has sent no notification yet, are left to the ASGI server's drain; a streamed call that starts or commits after `shutdown()` begins is not cancelled. Call from a FastAPI lifespan handler:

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

For when clients receive these, see [List-Change Notifications](tools.md#list-change-notifications). All four methods are no-ops when no session store was configured (`sessions=SessionConfig(store=...)`) (stateless mode never enqueues notifications). They enqueue a JSON-RPC notification onto every live session's message queue (or, for `notify_resource_updated`, onto the queues of sessions subscribed to that specific URI); delivery happens the next time each session drains its queue (e.g. on the SSE stream or a subsequent `dequeue_messages` call). Each `2026-07-28` `subscriptions/listen` stream owns such a session, so the notifications also reach those streams, filtered by the keys the stream subscribed to (`toolsListChanged`, `promptsListChanged`, `resourcesListChanged`, or the URIs in `resourceSubscriptions`). See [subscriptions/listen](protocol.md#subscriptionslisten).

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
mcp = MCPRouter(sessions=SessionConfig(store=InMemorySessionStore()))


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

**Raises:** whatever the store's session lookup raises: `MCPError(-32603)` from `RedisSessionStore` when Redis fails, and a custom store's own exception unchanged. Failure to enqueue onto an individual session's queue is logged and does not stop delivery to the remaining sessions.

## create_prm_router()

```python
from fastapi_mcp_router import create_prm_router
```

Creates a root-level router for the OAuth Protected Resource Metadata endpoint (RFC 9728).

```python
def create_prm_router(oauth: OAuthConfig) -> APIRouter
```

Registers one route, `GET /.well-known/oauth-protected-resource` followed by the path of `oauth.resource`. A resource without a path is served at the bare well-known URL; a resource with a path gets no root route. Mount with no prefix. The body is `{"resource": ..., "authorization_servers": [...], "scopes_supported": [...]}`, with `scopes_supported` omitted when empty.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `oauth` | `OAuthConfig` | (required) | The same [OAuthConfig](#oauthconfig) passed to `MCPRouter(oauth=...)` |

**Example:**

```python
oauth = OAuthConfig(
    base_url="https://api.example.com",
    resource="https://api.example.com/mcp",
    authorization_servers=["https://auth.example.com"],
)
mcp = MCPRouter(oauth=oauth)
app.include_router(mcp, prefix="/mcp")
app.include_router(create_prm_router(oauth))  # serves /.well-known/oauth-protected-resource/mcp
```

**Raises:** `ValueError("create_prm_router requires an OAuthConfig, got {type}.")` if `oauth` is not an `OAuthConfig`. A dict, `None`, or an `MCPRouter` is rejected.


## StatelessConfig

```python
from fastapi_mcp_router import StatelessConfig
```

Frozen keyword-only dataclass grouping settings for stateless (`2026-07-28`) request handling. Pass it as `stateless=` to `MCPRouter`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `request_state_secret` | `str \| bytes \| bytearray \| None` | `None` | HMAC key (at least 32 bytes; `str` is UTF-8 encoded; reads back as immutable `bytes`) signing `requestState` for `2026-07-28` input-required results. `None` generates a random key per router and logs a warning on the first input-required result; set it for multi-worker and Lambda deployments |
| `request_state_ttl_seconds` | `int` | `300` | Seconds a `requestState` stays valid. Tokens are signed, not encrypted (elicited content is readable by anyone who sees the token) and not single-use, so handlers must treat replayed answers as possibly stale |

**Raises** at construction:
- `ValueError` if `request_state_secret` is shorter than 32 bytes
- `ValueError` if `request_state_secret` is not `str`, `bytes`, `bytearray`, or `None`
- `ValueError` if `request_state_ttl_seconds` is not an `int` (a `bool` is rejected) greater than 0

## TaskConfig

**Provisional.** This follows non-final spec text and may change in a minor release. See [Stability](stability.md#provisional-features).

```python
from fastapi_mcp_router import TaskConfig
```

Frozen keyword-only dataclass grouping settings for the tasks extension. Pass it as `tasks=` to `MCPRouter`; `tasks=` alone enables the tasks extension, and `extensions` must not contain `TASKS_EXTENSION`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `store` | `TaskStore \| None` | `None` | Where task records live when the tasks extension is enabled. `None` uses a new `InMemoryTaskStore`, so tasks are per process. Only task state is shared through a custom store; see [Tasks](tasks.md#task-stores) |
| `max_tasks_per_caller` | `int \| None` | `100` | Maximum non-terminal tasks one caller may hold when the tasks extension is enabled (anonymous callers share one count); `None` is unlimited. Over the limit `ctx.start_task()` raises `MCPError` `-32000`. Each caller also retains at most twice this many records (finished ones are evicted oldest first, and only active tasks cause rejection). Counted per task store (per process with the default) |

**Raises** at construction:
- `ValueError` if `max_tasks_per_caller` is not a positive int or `None`
- `ValueError` ("TaskConfig.store must be a TaskStore instance, got the class {N}. Pass an instance, e.g. store={N}().") if `store` is a class; "... got {type}." for any other non-`TaskStore` value

## TelemetryConfig

```python
from fastapi_mcp_router import TelemetryConfig
```

Frozen keyword-only dataclass grouping OpenTelemetry settings. Pass it as `telemetry=` to `MCPRouter`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `enabled` | `bool` | `True` | Emit OTel spans and counters when `opentelemetry-api` is installed |
| `extract_trace_context` | `bool` | `False` | Use `traceparent` and `tracestate` from `tools/call` `params._meta` as the parent of the tool span. These values are client-controlled, so extraction is opt-in; set `True` for trusted clients; requires `enabled` |
| `extract_baggage` | `bool` | `False` | Also extract `baggage` from `params._meta` (it propagates to downstream services, so it is opt-in); requires `extract_trace_context` and `enabled` |

**Raises** at construction:
- `ValueError` if `enabled`, `extract_trace_context`, or `extract_baggage` is not a `bool`
- `ValueError` if `extract_baggage` is true while `extract_trace_context` or `enabled` is false
- `ValueError` ("TelemetryConfig.extract_trace_context=True requires enabled=True.") if `extract_trace_context` is true while `enabled` is false

## AuthConfig

```python
from fastapi_mcp_router import AuthConfig
```

Frozen keyword-only dataclass grouping authentication settings. Pass it as `auth=` to `MCPRouter`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `validator` | `AuthValidator` | required | `async def (request, api_key, bearer_token)` callable that verifies credentials. A falsy return gives 401 with `WWW-Authenticate: Bearer`; a truthy return is stored at `request.state.auth_context`. See [Auth Validator](auth.md#auth-validator) |
| `granted_scopes` | `ScopeReader \| None` | `None` | Synchronous reader `(auth_context) -> Iterable[str]` of the scopes granted to a caller, given the value the validator stored at `request.state.auth_context`. Required for any tool that declares `scopes=`; `None` enforces no tool scopes. See [Tool Scopes](auth.md#tool-scopes) |

**Raises** at construction:
- `ValueError` ("AuthConfig.validator must be an async callable, got {type}.") if `validator` is not callable
- `ValueError` ("AuthConfig.validator must be an `async def` (request, api_key, bearer_token) callable, got {label}.") if `validator` is a synchronous callable
- `ValueError` ("AuthConfig.validator is called with (request, api_key, bearer_token) but {label} cannot accept three positional arguments: ...") if `validator` cannot take three positional arguments
- `ValueError` ("AuthConfig.granted_scopes must be callable.") if `granted_scopes` is not callable
- `ValueError` ("AuthConfig.granted_scopes must be a synchronous callable, not an async def.") if `granted_scopes` is an `async def`

## OAuthConfig

```python
from fastapi_mcp_router import OAuthConfig
```

Frozen keyword-only dataclass holding the OAuth protected-resource metadata (RFC 9728) and the base URL of the 401 `resource_metadata` challenge. Pass it as `oauth=` to `MCPRouter` and to [`create_prm_router()`](#create_prm_router). The challenge names `base_url.rstrip("/")` plus `/.well-known/oauth-protected-resource` and the path of `resource`; the Host header is never used.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `base_url` | `str` | required | Public origin that serves the metadata document. `create_prm_router` serves it at the app root, so `base_url` must have no path and the same origin as `resource`, or a proxy must map it |
| `resource` | `str` | required | Protected resource URL clients call, including the mount prefix (`https://api.example.com/mcp` for a router mounted at `/mcp`); its path is inserted into the well-known metadata path |
| `authorization_servers` | `Sequence[str]` | required | Non-empty sequence of non-empty issuer URLs; stored as a tuple |
| `scopes_supported` | `Sequence[str]` | `()` | RFC 6749 scope tokens advertised in the metadata and as `scope=` in the challenge; stored as a de-duplicated tuple. Empty omits `scope` from the challenge and `scopes_supported` from the metadata |

**Raises** at construction:
- `ValueError` ("OAuthConfig.base_url must be an absolute http(s) URL with a host and no whitespace, quotes, backslash, control characters, userinfo, query, fragment or invalid port, got {v!r}.") if `base_url` is invalid
- `ValueError` ("OAuthConfig.resource must be an absolute http(s) URL with a host, no userinfo, query, fragment, dot or empty path segments, whitespace, quotes, backslash, braces, percent-encoding or non-ASCII characters, got {v!r}.") if `resource` is invalid
- `ValueError` ("OAuthConfig.authorization_servers must be a non-empty sequence of non-empty strings, got {v!r}.") if `authorization_servers` is a bare string, not a sequence, empty, or holds an empty or non-string entry
- `ValueError` if `scopes_supported` is not a sequence of valid RFC 6749 scope tokens (the message names `OAuthConfig.scopes_supported`)

## SessionConfig

```python
from fastapi_mcp_router import SessionConfig
```

Frozen keyword-only dataclass grouping session settings. Pass it as `sessions=` to `MCPRouter`. Exactly one of `store` and `callbacks` is required; without `sessions=`, legacy requests are stateless.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `store` | `SessionStore \| None` | `None` | Session persistence backend instance (`InMemorySessionStore()`, not the class) |
| `callbacks` | `SessionCallbacks \| None` | `None` | Callback-based session persistence; see [SessionCallbacks](#sessioncallbacks). Mutually exclusive with `store` |
| `legacy_sse` | `bool` | `False` | Register the legacy `GET` SSE stream; without it there is no GET route |
| `event_subscriber` | `EventSubscriber \| None` | `None` | Source of events delivered on the legacy GET stream; requires `legacy_sse=True` |
| `sampling_enabled` | `bool` | `False` | Enable server-to-client sampling on legacy sessions; requires `store` |
| `max_listen_streams_per_caller` | `int \| None` | `10` | Maximum open `subscriptions/listen` streams and legacy `GET /mcp` streams (store-backed and callback-mode) per caller, counted together (anonymous callers share one count); `None` is unlimited. Over the limit a listen request fails with `-32000` at HTTP 429, and a legacy GET returns HTTP 429 with `{"error": "too_many_streams"}`. Counted per process (per worker), not across workers |

Limits and defaults for streams are in [Listening for Notifications](sessions.md#listening-for-notifications-2026-07-28).

**Raises** at construction:
- `ValueError` ("SessionConfig requires store or callbacks; pass exactly one.") if both are `None`
- `ValueError` ("SessionConfig.store and SessionConfig.callbacks are mutually exclusive; pass one.") if both are set
- `ValueError` ("SessionConfig.store must be a SessionStore instance, got the class {N}. Pass an instance, e.g. store={N}().") if `store` is a class; "... got {type}." for any other non-`SessionStore` value
- `ValueError` ("SessionConfig.callbacks must be a SessionCallbacks instance, got {type}.") if `callbacks` is not a `SessionCallbacks`
- `ValueError` ("SessionConfig.legacy_sse must be a bool.") or ("SessionConfig.sampling_enabled must be a bool.") if either is not a `bool`
- `ValueError` ("SessionConfig.event_subscriber requires legacy_sse=True; its events are delivered only on the legacy GET stream.") if `event_subscriber` is set with `legacy_sse=False`
- `ValueError` ("SessionConfig.sampling_enabled=True requires store; callback-managed sessions cannot carry sampling requests.") if `sampling_enabled=True` with `callbacks`
- `ValueError` ("SessionConfig.max_listen_streams_per_caller must be a positive int or None.") if the cap is a `bool`, not an `int`, or not positive
- `ValueError` ("SessionConfig.max_listen_streams_per_caller requires store or legacy_sse=True; callback-managed sessions without legacy_sse open no streams to cap.") if the cap differs from the default 10 (including `None`) with `callbacks` and `legacy_sse=False` (passing 10 explicitly is accepted)

## SessionCallbacks

```python
from fastapi_mcp_router import SessionCallbacks
```

Frozen positional dataclass grouping the callbacks for callback-based session persistence. Pass it as `SessionConfig(callbacks=...)`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `getter` | `SessionGetter` | required | Async callback returning the `MCPSessionData` for a session ID, or `None` |
| `creator` | `SessionCreator` | required | Async callback that persists a new session, including `oauth_client_id` and `connection_id` |
| `deleter` | `SessionDeleter \| None` | `None` | Async callback `(session_id) -> object` that deletes a session. Without it, clients cannot end sessions |

**GET behavior** (with `legacy_sse=True`; see the check order in [HTTP Status Codes](router.md#http-status-codes); an unsupported `MCP-Protocol-Version` header gets 400 first): a caller without a Bearer token gets 405 with `Allow: POST`; see [Callback Sessions](sessions.md#callback-sessions).

**DELETE behavior** (see the check order in [HTTP Status Codes](router.md#http-status-codes); an unsupported `MCP-Protocol-Version` header gets 400 first):
- Without a `deleter`: 405 with `Allow: GET, POST` when `legacy_sse=True` and the caller sent a Bearer token, else `Allow: POST`. This check comes before the `Mcp-Session-Id` header is read, so a DELETE without the header also gets 405.
- With a `deleter`, a missing `Mcp-Session-Id` header returns 400 `{"error": "missing_session_id", "error_description": "Mcp-Session-Id header required to delete a session."}`; `deleter` is not called.
- An unknown session, or a session owned by another caller, returns 404 `{"error": "session_not_found", ...}` (see [HTTP Status Codes](router.md#http-status-codes)); `deleter` is not called.
- Otherwise the owner's DELETE calls `deleter(session_id)` and returns 204.
- Exceptions from `getter` or `deleter` on DELETE propagate as HTTP 500.

**Refusal cleanup:** when creation is refused because the session `getter` returns is not bound to the creating caller (HTTP 500, "Failed to create session"), the router calls `deleter` with the created ID and logs a deleter failure. `creator` must therefore return the ID of a newly created session: the router cannot tell whether the ID is new, so an existing session's ID returned by `creator` is deleted on refusal. A `getter` that raises after `creator` succeeded also triggers the deleter before the error propagates. A non-string ID from `creator` is never passed to the deleter. Without a `deleter` the refused session stays in your storage. A `getter` that returns `None` does not trigger the deleter.

**Raises** at construction:
- `ValueError` ("SessionCallbacks.<field> must be callable.") if `getter`, `creator`, or a set `deleter` is not callable
- `ValueError` ("SessionCallbacks.<field> must be an `async def` callable, got {label}.") if `getter`, `creator`, or a set `deleter` is a synchronous callable

## ServerInfo

```python
from fastapi_mcp_router import ServerInfo
```

`TypedDict` (total=False) for server metadata in the `initialize` and `server/discover` responses.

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

The tasks extension identifier, `"io.modelcontextprotocol/tasks"`. Pass `tasks=TaskConfig()` to enable tasks; the router then advertises this identifier with value `{}` in `server/discover` `capabilities.extensions` (`initialize` never lists it). `extensions` must not contain it (`ValueError`):

```python
mcp = MCPRouter(tasks=TaskConfig())
```

See [Tasks](tasks.md).

## ToolContext

```python
from fastapi_mcp_router import ToolContext
```

Per-request handle injected into tools and prompts that declare a `ToolContext` parameter. In a prompt it is unbound on legacy requests, even with a session. Excluded from the generated JSON Schema. The router binds each operation to the current request.

For how each operation behaves per request mode, see [ToolContext by mode](tool-context.md#toolcontext-by-mode).

### Constructor

```python
ToolContext(
    *, progress=None, log=None, sample=None, elicit=None,
    list_roots=None, elicit_url=None, start_task=None,
)
```

The router builds a `ToolContext` on real calls. Build your own to unit-test a tool with stubs. Every argument is a keyword-only callable that defaults to `None` (unbound).

| Argument | Receives | When unbound |
|----------|----------|--------------|
| `progress` | `current, total, message` from `report_progress()` | `report_progress()` does nothing |
| `log` | `level, data, logger` from `log()` | `log()` validates the level, then does nothing |
| `sample` | the `sample()` arguments | `sample()` raises `MCPError` (-32601) |
| `elicit` | the `elicit()` arguments | `elicit()` raises `MCPError` (-32601) |
| `elicit_url` | the `elicit_url()` arguments | `elicit_url()` raises `MCPError` (-32601) |
| `list_roots` | the `list_roots()` arguments | `list_roots()` raises `MCPError` (-32601) |
| `start_task` | no arguments | `start_task()` does nothing |

`key=` is passed to `sample`, `elicit`, `elicit_url`, and `list_roots` only when the caller gave one.

### Methods

| Method | Description |
|--------|-------------|
| `await report_progress(current, total, message=None)` | Emit a progress notification; no-op when unbound |
| `await log(level, data, logger=None)` | Send a log message; raises `MCPError` (-32602) for an invalid level. Data that JSON cannot encode (an unsupported type, `NaN`, a circular value, or a value nested past the JSON encoder's recursion limit, which depends on the Python version) is dropped with a server warning that names only the exception type; the call does not fail |
| `await sample(messages, *, max_tokens, system_prompt=None, temperature=None, stop_sequences=None, model_preferences=None, key=None)` | Request an LLM completion; returns the raw `CreateMessageResult` dict. `None` options are omitted |
| `await elicit(message, requested_schema, *, key=None)` | Request user input; returns a dict with `action` and `content` |
| `await elicit_url(message, url, *, key=None)` | Ask the client to send the user to an http(s) URL; returns `{"action": ...}` with no `content`. `accept` means consent to open the URL, not completion. Only bound on stateless `2026-07-28` requests |
| `await start_task()` | Provisional. Turn the call into a task; returns `None`. No-op when tasks are not bound or it was already called. See [Tasks](tasks.md) |
| `await list_roots(*, key=None)` | Request the client's roots; returns a dict with a `roots` list. Only bound on stateless `2026-07-28` requests |

`sample()` and `elicit()` raise `MCPError` (-32601) when unavailable, and raise `MCPError` (-32021) on `2026-07-28` requests when the client did not declare the capability. On legacy stateful sessions, they raise `MCPError` with the client's code when the client replies with a JSON-RPC error. They also raise `MCPError` (-32603) there when the client does not answer within 60 s (`sample()`) or 30 s (`elicit()`). `list_roots()` and `elicit_url()` raise `MCPError` (-32601) when unbound, and `MCPError` (-32021) on `2026-07-28` requests when the client did not declare the capability. `elicit_url()` raises `ValueError` when `url` is not an absolute `http` or `https` URL with a host and without userinfo, whitespace, or control characters. It raises `MCPError` (-32602) when the client's answer is invalid on a stateless run; after `start_task()` an invalid `tasks/update` answer is rejected with -32602 and the call keeps waiting.

`key` must be a non-empty `str` (otherwise `ValueError`). On a stateless `2026-07-28` request it names the request in `inputRequests`/`inputResponses`; the default is `"<method>#<n>"`, counted from 1 per method per run. When the answer is not yet available the router returns an `input_required` result with a signed `requestState` and the handler re-runs on retry; after `start_task()` the call waits for the answer instead. Legacy session calls accept and ignore `key`. On a stateless `2026-07-28` request, using one `key` for two different requests in the same run raises `MCPError` (-32602). After `start_task()`, only a `key` whose earlier request is still pending raises it.

## ProgressCallback

```python
from fastapi_mcp_router import ProgressCallback
```

Type alias for progress reporting:

```python
ProgressCallback = Callable[[int, int, str | None], Awaitable[None]]
#                           current, total, message
```

Injected into tools when `progress: ProgressCallback` appears in the signature, also as `ProgressCallback | None` or `Annotated[ProgressCallback, ...]`. Legacy stateless mode injects a no-op; see [ToolContext by mode](tool-context.md#toolcontext-by-mode).

## CompletionHandler

```python
from fastapi_mcp_router import CompletionHandler
```

Type alias for the `completion_handler` argument of `MCPRouter`:

```python
CompletionHandler = Callable[[dict, dict], Awaitable[dict]]
#                            ref,  argument
```

Receives the `ref` and `argument` objects of a `completion/complete` request and resolves to the completion result dict.

## ToolAnnotations

```python
from fastapi_mcp_router import ToolAnnotations
```

Pydantic model for behavioral hints describing an MCP tool for client UIs. Annotations are untrusted hints supplied by tool authors — clients may use them to inform UI presentation but must not treat them as security guarantees. An unknown or vendor key is rejected (`model_config = ConfigDict(extra="forbid")`).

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


@mcp.tool(annotations=annotations)
async def search_catalog(query: str) -> dict:
    """Search the product catalog without side effects."""
    return {"results": []}
```

The `annotations` parameter on `tool()` takes a `ToolAnnotations` instance only; a dict raises `ValueError`. `tools/list` emits `model_dump(mode="json", by_alias=True, exclude_none=True)`. `ToolAnnotations` is frozen (immutable after construction); build a new instance instead of assigning an attribute.

## Icon

```python
from fastapi_mcp_router import Icon
```

Pydantic model for per-item icons attached to tools, resources, resource templates, and prompts. Distinct from `ServerIcon` (a `TypedDict` for server-wide branding, above) — `Icon` is used wherever the protocol requires a list of icons on an individual item (e.g. `Tool.icons`, `ResourceLinkContent.icons`). `Icon` rejects unknown keys (`extra="forbid"`) and is frozen (immutable after construction). The `icons` parameter of `tool()`, `prompt()`, and `resource()` takes `Icon` instances only; a dict raises `ValueError` at registration. Icons in `server_info` are validated against `Icon`, so an unknown key there is rejected too.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `src` | `str` | (required) | Icon source; must use the `https://` or `data:` scheme |
| `mime_type` | `str \| None` | `None` | Advisory MIME type, e.g. `"image/svg+xml"`, restricted to a strict image-type allowlist |
| `sizes` | `list[str] \| None` | `None` | Available sizes, e.g. `["32x32", "16x16"]` |
| `theme` | `str \| None` | `None` | Color theme the icon is designed for, e.g. `"light"` or `"dark"` |

**Raises (on construction):**
- `ValueError` if `src` uses a scheme other than `https://` or `data:`
- `ValueError` if `src`, whatever its declared media type, contains `<script>`, an event-handler attribute (e.g. `onload=`), a `javascript:` URI, or other executable content. This includes such content hidden inside a percent-encoded or base64-encoded `data:` payload. The scan follows the WHATWG data URL rules: the `;base64` flag is matched without regard to case and whitespace around it, and the payload is split at the first comma
- `ValueError` if a base64 `data:` payload cannot be decoded
- `ValueError` if `mime_type` is set to a value outside the allowed image-type list

For how icons appear on tools, see [Titles and Icons](tools.md#titles-and-icons). Executable-content filtering is a best-effort blocklist, not an exhaustive sanitizer: it screens out common script/event-handler patterns at registration time but is not a substitute for render-time defenses. Consumers rendering icon `src` values (especially inline SVG or `data:` payloads) should still enforce a restrictive CSP (`script-src 'none'`) and/or sanitize with a library such as DOMPurify before rendering.

**Example:**

```python
from fastapi_mcp_router import Icon

icon = Icon(src="https://example.com/icon.png", mime_type="image/png", sizes=["48x48"])
```

Icons on tools are only emitted in `tools/list` when the connection's negotiated protocol version supports them (`2025-11-25` or later); see `MCPRouter.tool()` above.

## ToolResponse

```python
from fastapi_mcp_router import ToolResponse
```

Pydantic model for MCP tool responses. For returning one from a handler, see [Returning a ToolResponse](tools.md#returning-a-toolresponse).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `content` | `list[ContentBlock]` | (required) | Content blocks: any of the five block types |
| `is_error` | `bool` | `False` | Error flag |

A tool that returns a `ToolResponse` sends it as the result. The blocks are built as for returned content blocks, and `isError: true` is added only when `is_error` is set. A `resource_link` block reaches a `2025-03-26` client as a text block. No `structuredContent` is sent. A `ToolResponse` does not combine with `output_schema`: a handler annotated `-> ToolResponse` with `output_schema` raises `ValueError` at registration, and a `ToolResponse` returned by a schema tool is a JSON-RPC `-32603` error at call time.

## ContentBlock

```python
from fastapi_mcp_router import ContentBlock
```

Type alias `TextContent | ImageContent | AudioContent | ResourceLinkContent | EmbeddedResource`: the five MCP content block types a `ToolResponse` carries. A union discriminated on `type`: a missing or unknown `type` raises `ValidationError`.

Every block type also accepts two optional fields: `annotations` (`dict[str, object] | None`) and `meta` (`dict[str, object] | None`, sent as `_meta`).

## TextContent

```python
from fastapi_mcp_router import TextContent
```

Pydantic model for text content in MCP responses.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `Literal["text"]` | `"text"` | Content type identifier |
| `text` | `str` | (required) | Text content |

## ImageContent

```python
from fastapi_mcp_router import ImageContent
```

Pydantic model for image content in MCP tool responses. Flat base64-encoded wire shape (never a `data:` URI).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `Literal["image"]` | `"image"` | Content type identifier |
| `data` | `str` | (required) | Base64-encoded image bytes. A `data` value with a URI scheme is accepted at construction, but the call then fails with `-32602` |
| `mime_type` | `str` | (required) | MIME type, e.g. `"image/png"` |

Sent on the wire on every negotiated protocol version (see [Protocol version negotiation](protocol.md#protocol-version-negotiation)).

**Example — returning an image from a tool:**

```python
from fastapi_mcp_router import ImageContent


@mcp.tool()
async def render_chart(data: list[float]) -> ImageContent:
    png_bytes = render_png(data)
    import base64

    return ImageContent(data=base64.b64encode(png_bytes).decode(), mime_type="image/png")
```

## AudioContent

```python
from fastapi_mcp_router import AudioContent
```

Pydantic model for audio content in MCP tool responses. Same flat base64-encoded wire shape as `ImageContent`.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `Literal["audio"]` | `"audio"` | Content type identifier |
| `data` | `str` | (required) | Base64-encoded audio bytes. A `data` value with a URI scheme is accepted at construction, but the call then fails with `-32602` |
| `mime_type` | `str` | (required) | MIME type, e.g. `"audio/mpeg"` |

Sent on every negotiated protocol version, like `ImageContent`.

## ResourceLinkContent

```python
from fastapi_mcp_router import ResourceLinkContent
```

Pydantic model that points a tool result at a resource without embedding its full content. A `2025-03-26` client, which predates resource links, receives it as a text block (`name: uri`).

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `Literal["resource_link"]` | `"resource_link"` | Content type identifier |
| `uri` | `str` | (required) | URI identifying the linked resource |
| `name` | `str` | (required) | Resource identifier/name |
| `title` | `str \| None` | `None` | Human-readable display title |
| `description` | `str \| None` | `None` | Resource description |
| `mime_type` | `str \| None` | `None` | MIME type of the linked resource |
| `icons` | `list[Icon] \| None` | `None` | Icons for the resource |
| `size` | `int \| None` | `None` | Resource size in bytes |

Sent unchanged on `2025-06-18` and later; see above for `2025-03-26`.

A tool may return a single content-block instance (`TextContent`, `ImageContent`, `AudioContent`, `ResourceLinkContent`, or `EmbeddedResource`) or a list mixing them to emit multiple blocks in one response — the router recognizes these types directly and skips JSON/text wrapping.

## EmbeddedResource

```python
from fastapi_mcp_router import EmbeddedResource
```

Content block carrying a resource inline.

| Field | Type | Default | Description |
|-------|------|---------|-------------|
| `type` | `Literal["resource"]` | `"resource"` | Always `"resource"` |
| `resource` | `EmbeddedResourceContents` | (required) | `uri`, optional `mime_type`, optional `meta` (sent as `_meta`), and exactly one of `text` or `blob` (base64) |

Validation fails if both or neither of `text` and `blob` are set.

## MCPRouterError

```python
from fastapi_mcp_router import MCPRouterError
```

Base of every exception class the library defines: [`MCPError`](#mcperror), [`ToolError`](#toolerror), [`TaskExistsError`](#taskexistserror), and [`TaskLimitError`](#tasklimiterror). Catch it to handle any library-defined error. The library never raises it directly. It is not the base of the `ValueError` and `TypeError` raised for misconfiguration.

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
| `-32700` | Parse error ([`PARSE_ERROR`](#parse_error)) |
| `-32600` | Invalid request ([`INVALID_REQUEST`](#invalid_request)) |
| `-32601` | Method not found ([`METHOD_NOT_FOUND`](#method_not_found)) |
| `-32602` | Invalid params ([`INVALID_PARAMS`](#invalid_params)) |
| `-32603` | Internal error ([`INTERNAL_ERROR`](#internal_error)) |
| `-32000` to `-32019` | Server-defined ([`SERVER_ERROR`](#server_error)) |
| `-32020` to `-32099` | Protocol-defined ([`HEADER_MISMATCH`](#header_mismatch), [`MISSING_REQUIRED_CLIENT_CAPABILITY`](#missing_required_client_capability), [`UNSUPPORTED_PROTOCOL_VERSION`](#unsupported_protocol_version)) |

## ToolError

```python
from fastapi_mcp_router import ToolError
```

Recoverable business logic error. From a tool handler it returns an `isError: true` result so the LLM can see and recover.

Outside tools, no `isError` result exists. A `ToolError` from a resource handler, a resource provider's `list_resources` or `read_resource`, or a prompt handler becomes a JSON-RPC `-32603` ([`INTERNAL_ERROR`](#internal_error)) error that keeps the message, with `data.details` set to `details` (converted to JSON values, an empty dict included) when `details` is not `None`. `details` that cannot be converted, hold NaN or infinity, or exceed 64 KiB of JSON are dropped and the error carries no `data`. A `ToolError` from a `completion_handler` takes the same shape, as does one from a dependency or a `yield` teardown on the resource and prompt paths. On `tools/call`, a `ToolError` is an `isError` result: its message is the first text block and, when `details` is not `None`, a second text block holds the JSON of `details`, converted the same way. `details` that cannot be converted are dropped, leaving only the message block.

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

[`MCPRouterError`](#mcproutererror) subclass, not a `ValueError`. Raise it from `TaskStore.create` when the `task_id` already exists. The router re-raises it untouched; it treats any other exception from `create` (not `TaskLimitError`) as a possibly partial write and cancels the record.

## TaskLimitError

**Provisional.** This follows non-final spec text and may change in a minor release. See [Stability](stability.md#provisional-features).

```python
from fastapi_mcp_router import TaskLimitError
```

[`MCPRouterError`](#mcproutererror) subclass. Raise it from `TaskStore.create` when the owner already holds `max_active` non-terminal records; store nothing. The router turns it into `MCPError` `-32000` "Too many active tasks" (HTTP 200) without cancelling anything. `InMemoryTaskStore` and `RedisTaskStore` raise it; `create` never returns a flag.

## PARSE_ERROR

```python
from fastapi_mcp_router import PARSE_ERROR
```

`Final[int]` constant, `-32700`. Parse error (invalid JSON, or nesting deeper than 500 levels).

## INVALID_REQUEST

```python
from fastapi_mcp_router import INVALID_REQUEST
```

`Final[int]` constant, `-32600`. Invalid request (malformed request object, or a body over `max_body_bytes`).

## METHOD_NOT_FOUND

```python
from fastapi_mcp_router import METHOD_NOT_FOUND
```

`Final[int]` constant, `-32601`. Method not found.

## INVALID_PARAMS

```python
from fastapi_mcp_router import INVALID_PARAMS
```

`Final[int]` constant, `-32602`. Invalid params (bad arguments, unknown resource, prompt, or task).

## INTERNAL_ERROR

```python
from fastapi_mcp_router import INTERNAL_ERROR
```

`Final[int]` constant, `-32603`. Internal error.

## SERVER_ERROR

```python
from fastapi_mcp_router import SERVER_ERROR
```

`Final[int]` constant, `-32000`. Server-defined error, e.g. a rejected session or a resource limit.

## HEADER_MISMATCH

```python
from fastapi_mcp_router import HEADER_MISMATCH
```

`Final[int]` constant, `-32020`. `2026-07-28` request header does not match the request body.

## MISSING_REQUIRED_CLIENT_CAPABILITY

```python
from fastapi_mcp_router import MISSING_REQUIRED_CLIENT_CAPABILITY
```

`Final[int]` constant, `-32021`. `2026-07-28` request lacks a capability the method requires.

## UNSUPPORTED_PROTOCOL_VERSION

```python
from fastapi_mcp_router import UNSUPPORTED_PROTOCOL_VERSION
```

`Final[int]` constant, `-32022`. `2026-07-28` request names an unsupported protocol version.

## ResourceProvider

```python
from fastapi_mcp_router import ResourceProvider
```

ABC for resource providers. Implement async `list_resources` and `read_resource` (both `async def`; `register_provider` raises `ValueError` when `list_resources` is sync). Resource subscriptions are tracked by the session store, not the provider. Register one with [`MCPRouter.register_provider()`](#register_provider).

### list_resources() / read_resource()

```python
async ResourceProvider.list_resources() -> list[Resource]
async ResourceProvider.read_resource(uri: str) -> ResourceContents
```

Error mapping for both methods:

- `MCPError` passes through unchanged.
- [`ToolError`](#toolerror) becomes `-32603` with its message and `data.details`.
- Any other exception is logged and becomes `-32603` ("Provider list_resources failed" or "Resource read failed").

## FileResourceProvider

```python
from fastapi_mcp_router import FileResourceProvider
```

Sandboxed local filesystem provider.

```python
FileResourceProvider(
    root_path: str | Path,
    allowed_extensions: set[str] | None = None,
    list_cache_ttl_seconds: float | None = None,
)
```

| Argument | Default | Description |
|----------|---------|-------------|
| `root_path` | required | Root directory for sandboxed file access |
| `allowed_extensions` | `None` | Permitted file extensions; `None` means `{".txt", ".md", ".json", ".yaml"}` |
| `list_cache_ttl_seconds` | `None` | Seconds to reuse a listing; `None` walks the tree on every `list_resources` call (see below for concurrent calls) |

**Raises:** `ValueError` if `list_cache_ttl_seconds` is not a positive, finite number or `None` (`bool` is rejected).

With `list_cache_ttl_seconds` set, files added or removed meanwhile show up only after the TTL expires, so staleness is bounded by the TTL. Concurrent `list_resources` calls share one directory walk, with or without a TTL; without one, sharing is per event loop, a call that joins a running walk can get a listing that predates it by up to one walk, and a call that starts after the walk finishes walks again. A failed walk is not cached.

Rejects path traversal, enforces 10 MiB limit, filters by extension. URIs have the shape `file:///<relative path>`. Every rejection is `-32602`: a `..` segment raises `Path traversal not allowed: <uri>`; a file over 10 MiB raises `File exceeds 10 MiB limit (<n> bytes): <uri>`, or `File exceeds 10 MiB limit: <uri>` if it grows past 10 MiB after that check; a path outside the root (including a symlink escape), a missing file, a directory or other non-regular file, or a disallowed extension raises `Resource not found: <uri>`.

## Resource

```python
from fastapi_mcp_router import Resource
```

Dataclass for resource metadata: `uri`, `name`, `description`, optional `mime_type` and `icons`. A provider's `list_resources` returns a list of them.

## ResourceContents

```python
from fastapi_mcp_router import ResourceContents
```

Dataclass for resource content: `uri`, optional `mime_type`, and exactly one of `text` or `blob` (base64). Construction raises `ValueError` when both or neither are set; an empty string counts as set. A provider's `read_resource` returns one.

## EmbeddedResourceContents

```python
from fastapi_mcp_router import EmbeddedResourceContents
```

Pydantic model for the `resource` field of an [`EmbeddedResource`](#embeddedresource): `uri`, optional `mime_type`, optional `meta` (sent as `_meta`), and exactly one of `text` or `blob` (base64).

## SessionGetter

```python
from fastapi_mcp_router import SessionGetter
```

Type alias `Callable[[str], Awaitable[MCPSessionData | None]]` for the `getter` of [`SessionCallbacks`](#sessioncallbacks).

## SessionCreator

```python
from fastapi_mcp_router import SessionCreator
```

Type alias `Callable[[UUID | None, UUID | None], Awaitable[str]]` for the `creator` of [`SessionCallbacks`](#sessioncallbacks).

## SessionDeleter

```python
from fastapi_mcp_router import SessionDeleter
```

Type alias `Callable[[str], Awaitable[object]]` for the `deleter` of [`SessionCallbacks`](#sessioncallbacks).

## SessionStore

```python
from fastapi_mcp_router import SessionStore
```

Abstract base class for session persistence. All methods are async.

### Attributes

| Attribute | Default | Description |
|-----------|---------|-------------|
| `ttl_seconds` | `None` | Seconds of inactivity before a session expires. `None` means unknown. The router reads it to pick how often a stream refreshes its session |
| `max_sessions` | `None` | Maximum number of live sessions. `None` means unknown or unlimited. The router reads it to bound its per-session log-level table (default 10,000 when `None`) |

A custom store sets either as a class or instance attribute; neither is abstract. The contract check `check_declared_limits_are_none_or_positive` requires each to be `None` or a positive `int`, never a `bool`.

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
| `get` | Returns session or `None` if expired/absent; returns it with `last_activity` set to now and extends the session's lifetime (`check_get_extends_lifetime`). `RedisSessionStore` refreshes only the TTL (and index and owner entries) and does not rewrite the stored value |
| `peek` | Returns session or `None` like `get` without updating `last_activity` or extending the session's lifetime (`check_peek_does_not_extend_lifetime`). Abstract: implement it as a read-only lookup. The router uses it before the owner check so a non-owner cannot keep another caller's session alive |
| `update` | Persists changes to an existing session. Both built-in stores set its `last_activity` to the current time; a custom store need not, because that is not an interface guarantee. When the owner of a bound session changed, a built-in store moves it to the new owner without a limit check. A built-in store with a per-caller limit raises `MCPError` `-32000` here when the owner is at the limit; this can occur only when `update()` stores an unbound session: its first `update()` after `create()`, or one that was deleted or expired after the request read it (for example, a custom store whose `add_subscription()` calls `update()`, with `resources/subscribe` racing a `DELETE`; `InMemorySessionStore` and `RedisSessionStore` do not call `update()` there) |
| `delete` | Removes a session |
| `enqueue_message` | Appends to queue (max 1000; silently drops if full; a message for an absent session is never returned by a later read) |
| `dequeue_messages` | Returns all messages and clears queue atomically; returns `[]` when the session is absent or expired |
| `list_sessions` | Returns the ids of all live (non-expired) sessions. Backs `MCPRouter.notify_tools_list_changed()` / `notify_resources_list_changed()` / `notify_prompts_list_changed()`, which enqueue a notification onto every id this returns. Includes `subscriptions/listen` sessions (distinguish by `protocol_version`) |
| `find_subscribers` | Returns the ids of live sessions whose subscriptions set contains `uri`. Backs `MCPRouter.notify_resource_updated(uri)` |

### Optional Methods

```python
async SessionStore.wait_for_messages(session_id: str, timeout_seconds: float) -> list[dict]
```

`wait_for_messages` is optional and returns the queued messages, waiting up to `timeout_seconds` seconds for one to arrive. The default polls `dequeue_messages` once a second; a store with a push channel may override it. The contract, error handling, and stream behavior are in [Custom SessionStore](sessions.md#custom-sessionstore).

### Subscription Methods

```python
async SessionStore.add_subscription(session_id: str, uri: str, max_subscriptions: int = 100) -> SubscriptionResult
async SessionStore.remove_subscription(session_id: str, uri: str) -> bool
```

`resources/subscribe` and `resources/unsubscribe` call these instead of editing a `Session` and calling `update()`. Both are abstract: a store must implement each as one atomic step, because a get-then-update loses a concurrent change on a store whose `update()` replaces the whole record. A subclass that omits either raises `TypeError` when instantiated.

| Method | Description |
|--------|-------------|
| `add_subscription` | Adds `uri` unless the session already holds `max_subscriptions`. Returns `SubscriptionResult`; the router answers `LIMIT_REACHED` with `-32602` "Subscription limit exceeded (max 100)" |
| `remove_subscription` | Removes `uri`. Returns `False` when the session is absent or expired, `True` otherwise, including when `uri` was not subscribed |

`RedisSessionStore` overrides both with a compare-and-set Lua script on the session key, retrying when another writer changed the record first. It refreshes the key TTL only when it changes the record, not for `ALREADY_SUBSCRIBED`, `LIMIT_REACHED`, or removing a URI that was not subscribed. `InMemorySessionStore` overrides both too: it edits under its lock and never revives a deleted or expired session (it returns `SESSION_NOT_FOUND` / `False`). A custom store that implements them with `get()` and `update()` can re-store such a session through `update()`. The Redis override makes at most 20 attempts, sleeping a short randomized backoff (growing per attempt, capped at 10 ms) between them, then raises `MCPError(-32603)`. `add_subscription()` also refreshes the session-index entry and its own URI entry, including when it returns `ALREADY_SUBSCRIBED`; if the session key is gone by then, it removes both entries again; neither method refreshes the owner entry, so a direct caller should call `get()` first, as the router does. `resources/unsubscribe` is idempotent for a uri that is not subscribed (it returns `{}`), but like `resources/subscribe` it returns `-32602` "Session not found" when the session vanishes mid-call.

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
    *,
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

Uses `asyncio.Lock` for concurrent safety. Single-process only: state is not shared between workers and is lost on restart; use `RedisSessionStore` for production. When the store is full, `create()` raises `MCPError(-32000, "Too many active sessions")` and stores nothing. Expiry and sweeping: see [Expiry and Limits](sessions.md#expiry-and-limits).

`max_sessions_per_caller` limits one caller's live sessions; counting, binding, and rejection semantics are in [Expiry and Limits](sessions.md#expiry-and-limits) and [Session Ownership](sessions.md#session-ownership). `RedisSessionStore` accepts the same parameter (see [RedisSessionStore](#redissessionstore)). The first `update()` that binds a session past the limit removes the session and raises `MCPError(-32000, "Too many active sessions for this caller")`; `create()` does not enforce it. The constructor raises `ValueError` for an invalid value.

### list_sessions() / find_subscribers()

```python
async InMemorySessionStore.list_sessions() -> list[str]
async InMemorySessionStore.find_subscribers(uri: str) -> list[str]
```

`list_sessions()` returns the ids of sessions that are present and unexpired at the time of the call. It does not change or remove expired entries. `create()`'s sweep removes them, and so does any method that looks the session up by id, such as `get()` or `peek()`. `update()` does not check expiry. Sessions created by `subscriptions/listen` streams appear in this list too; distinguish them by `protocol_version` (`2026-07-28`). `find_subscribers(uri)` returns the same live-session filter intersected with `uri in session.subscriptions`.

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
async TaskStore.create(record: TaskRecord, max_active: int | None) -> None
async TaskStore.get(task_id: str) -> TaskRecord | None
async TaskStore.update(record: TaskRecord) -> TaskRecord | None
```

| Method | Description |
|--------|-------------|
| `create` | Stores a new record at revision 0; expired records are absent and do not count. When `max_active` is set and the record's owner already holds that many non-terminal records (anonymous callers share one count), nothing is stored and it raises `TaskLimitError`; the router turns that into `-32000` "Too many active tasks" and does not clean up. Otherwise it returns `None` and enforces the retention bound: at most `2 * max_active` records per owner, evicting that owner's terminal records in finish order (the order in which the store applied the terminal updates), never a non-terminal one. With `max_active=None` nothing bounds retention except the TTL. Creating a live duplicate id raises `TaskExistsError` and leaves the stored record unchanged; the router re-raises it untouched, while any other exception (not `TaskLimitError`) is treated as a possibly partial write and the record is cancelled. The router raises `TypeError` if `create` returns a value, after cancelling any record it stored. If cancelled, the record must be either visible to a subsequent `get` or never stored |
| `get` | Returns a copy of the record, or `None` when absent or expired (`now >= expires_at`). No owner check. The worker running a task polls it about once per second for that task, so keep it cheap. A read after a successful `create` or `update` must see that write: two consecutive `None` reads make the worker cancel its running handler |
| `update` | Compare-and-set on `record.revision`. Replaces only `status`, `last_updated_at`, `input_requests`, `input_responses`, `result`, and `error`. Returns the stored record at `revision + 1`, or `None` when the record is absent, expired, terminal, or the revision differs. A terminal record is never changed |

There are no delete or list methods: records leave a store by expiry or retention eviction.

**Example:**

```python
class MyTaskStore(TaskStore):
    async def create(self, record, max_active): ...
    async def get(self, task_id): ...
    async def update(self, record): ...


router = MCPRouter(tasks=TaskConfig(store=MyTaskStore()))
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

```python
from fastapi_mcp_router import SessionStoreHarness
```

Frozen, keyword-only dataclass handed to each contract check. `make_store: Callable[[], Awaitable[SessionStore]]` builds the store under test. `expire: Callable[[SessionStore, str], Awaitable[None]]` ends one session's lifetime the way the backend's own expiry would. `elapse: Callable[[SessionStore, str, float], Awaitable[None]] | None = None` lets `seconds` of one session's inactivity pass the way the backend's clock would. Without it, `check_peek_does_not_extend_lifetime` and `check_get_extends_lifetime` raise `unittest.SkipTest`, as they do for a store whose `ttl_seconds` is `None`.

## SESSION_STORE_CHECKS

```python
from fastapi_mcp_router import SESSION_STORE_CHECKS
```

Tuple of async callables, one per guarantee listed in the `SessionStore` docstring. Each takes a `SessionStoreHarness` and raises `AssertionError` naming the guarantee and the observed value. Checks create only their own sessions, so they need no empty database. Sessions stay until they expire. Records that stay (anonymously bound sessions included) count toward a shared backend's limits until they expire, so run the suite under its own namespace (for the Redis stores, a dedicated `key_prefix`). Run them against a custom store:

```python
@pytest.mark.asyncio
@pytest.mark.parametrize("check", SESSION_STORE_CHECKS, ids=lambda c: c.__name__)
async def test_store_meets_contract(check):
    await check(SessionStoreHarness(make_store=make_my_store, expire=expire_session, elapse=elapse_session))
```

## InMemoryTaskStore

**Provisional.** This follows non-final spec text and may change in a minor release. See [Stability](stability.md#provisional-features).

```python
from fastapi_mcp_router import InMemoryTaskStore
```

In-process `TaskStore`, used when `TaskConfig.store` is not given. Takes no constructor arguments.

It holds no asyncio primitives and its methods never suspend, so each call is atomic within one event loop. It stores and returns copies of records, judges expiry with the current UTC time, and keeps all state in process memory, so everything is lost on restart. The retention bound is enforced in `create`, which tracks each owner's finish order privately. With `TaskConfig(max_tasks_per_caller=None)` nothing bounds retention except the TTL (the default cap is 100).

## RedisTaskStore

**Provisional.** This follows non-final spec text and may change in a minor release. See [Stability](stability.md#provisional-features).

```python
from fastapi_mcp_router import RedisTaskStore
```

`TaskStore` backed by Redis, shared by every worker that uses the same Redis. It is a reference implementation of the `TaskStore` guarantees. Constructor: `RedisTaskStore(*, redis_client: RedisClient, key_prefix: str = "mcp:")`. Raises `RuntimeError` when redis-py is not installed (`pip install 'fastapi-mcp-router[redis]'`). Raises `ValueError` when `redis_client` retries failed commands; see [Retrying clients](operations.md#retrying-clients).

| Parameter | Default | Description |
|-----------|---------|-------------|
| `redis_client` | required | A [`RedisClient`](#redisclient), normally a `redis.asyncio.Redis` (either `decode_responses` setting). Keyword-only |
| `key_prefix` | `"mcp:"` | Start of every key name. Stores with different prefixes on one Redis share no keys, caps, or retention, provided no prefix is a prefix of another (`mcp:` and `mcp:session:` alias). Raises `ValueError` unless a non-empty `str` without whitespace, a backslash, or any of `*?[]` |


`create` and `update` are one `EVAL` each, so the cap, the retention bound, and the revision check hold across workers; `get` is one `HGETALL`. Expiry uses the worker clock (`now >= expires_at`), and every key also gets a Redis expiry a fixed margin after the record expires. `update` ignores `record.owner`, as `TaskStore.update` requires; the owner keys come from the stored record. Requires standalone Redis 4.0 or later; Redis Cluster is not supported. Redis exceptions propagate unchanged. `result` and `error` must be JSON-strict: `NaN` or infinity raises `ValueError` from `update`, unlike `InMemoryTaskStore`. Keys and ACL commands are under [Redis ACL](operations.md#redis-acl).

## TaskRecord

**Provisional.** This follows non-final spec text and may change in a minor release. See [Stability](stability.md#provisional-features).

```python
from fastapi_mcp_router import TaskRecord
```

Frozen dataclass: the snapshot of one task, as persisted by a `TaskStore`.

| Field | Type | Description |
|-------|------|-------------|
| `task_id` | `str` | Unique task identifier |
| `owner` | `str \| None` | Caller that created the task; `None` for anonymous callers |
| `created_at` | `datetime` | Creation time, timezone-aware UTC with millisecond precision |
| `last_updated_at` | `datetime` | Time of the last update, same type and precision. An update that leaves `status` unchanged, such as a partial answer, also sets it |
| `expires_at` | `datetime` | Timezone-aware UTC instant after which the task no longer exists |
| `status` | `"working" \| "input_required" \| "completed" \| "failed" \| "cancelled"` | Current status (default `"working"`) |
| `input_requests` | `dict[str, dict[str, object]]` | Outstanding input requests keyed by request key |
| `input_responses` | `dict[str, object]` | Validated answers keyed the same way; kept after the handler reads one, cleared when the key is asked again or the task ends |
| `result` | `dict[str, object] \| None` | Final result once completed |
| `error` | `dict[str, object] \| None` | Error object once failed |
| `revision` | `int` | Compare-and-set counter (default `0`), incremented by every successful update |

`is_terminal` is `True` for `completed`, `failed`, and `cancelled`.

The wire format is unchanged: `createdAt` and `lastUpdatedAt` render as ISO-8601 with milliseconds and a `Z` suffix (`2026-01-01T00:00:00.000Z`). A `TaskStore` must round-trip all three timestamps at millisecond precision. Timestamps must be timezone-aware; a naive datetime is rejected with `ValueError` when rendered, and both bundled stores raise `ValueError` from `create` for a naive timestamp and from `update` for a naive `last_updated_at`. `RedisTaskStore` treats a stored `expires_at` too far in the future to represent as a `datetime` as a corrupt record (`ValueError`) rather than clamping it.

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

Type alias for the `AuthConfig.validator` callback:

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

Type alias for the `AuthConfig.granted_scopes` callback:

```python
ScopeReader = Callable[[object], Iterable[str]]
#                      request.state.auth_context -> granted scopes
```

Synchronous. Receives the value the validator stored at `request.state.auth_context` and returns the already-expanded set of scopes granted to the caller; the library checks exact membership and does not expand hierarchies. A string, bytes, or non-string item in the result fails the request as an unexpected error. See [Tool Scopes](auth.md#tool-scopes).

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

## ToolCallRequest

```python
from fastapi_mcp_router import ToolCallRequest
```

`TypedDict` returned by [`tool_call_request()`](#tool_call_request): `json` (the JSON-RPC 2.0 body) and `headers`.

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

Builds a `tools/call` request for tests: a dict with `json` (the JSON-RPC 2.0 body, id `1`, `arguments` defaulting to `{}`) and `headers`, to pass as `client.post(path, **request)`. On `2026-07-28`, `params._meta` carries the protocol version and `client_capabilities` (default `{}`), and the headers are `MCP-Protocol-Version`, `Mcp-Method`, and `Mcp-Name`; a name is sent base64-wrapped when it has any character outside 0x20-0x7E, leading or trailing whitespace, or starts with `=?base64?` and ends with `?=`. On a legacy version only `MCP-Protocol-Version` is set and there is no `_meta`. Each call returns fresh dicts, with no I/O. Credentials are not added.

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
| `last_activity` | `datetime` | Last access time. `get()` returns it set to the current time. When the stored value is written is up to the store; for Redis, see [How RedisSessionStore Keeps Sessions](sessions.md#how-redissessionstore-keeps-sessions) |
| `protocol_version` | `str` | Negotiated protocol version |
| `client_info` | `dict` | Client `clientInfo` |
| `capabilities` | `dict` | Client capabilities |
| `message_queue` | `list[dict]` | Queued messages (max 1000) |
| `subscriptions` | `set[str]` | Resource URIs (max 100) |
| `owner` | `str \| None` | Opaque identity of the caller that initialized the session; `None` means anonymous, and only an anonymous caller can use that session. Custom stores must persist it in `update()` |

## RedisClient

```python
from fastapi_mcp_router import RedisClient
```

`Protocol` of the async Redis client `RedisSessionStore` and `RedisTaskStore` accept: `get`, `delete`, `eval`, `pipeline` (with the pipeline methods the session store batches), `hgetall`, `zadd`, `zcount`, `zrangebyscore`, `zremrangebyscore`, and `zrem`. A `redis.asyncio.Redis` instance satisfies it. A test double must implement every `RedisClient` method, and its `pipeline()` must return an object implementing every [`RedisPipeline`](#redispipeline) method. Pass it as the keyword-only `redis_client` of both stores.

## RedisPipeline

```python
from fastapi_mcp_router import RedisPipeline
```

`Protocol` of the pipeline methods the session store batches: `lrange`, `get`, `exists`, `delete`, `set`, `expire`, `zadd`, `zremrangebyscore`, `zcard`, `zrem`, `eval`, and the async `execute`. The object `RedisClient.pipeline()` returns must implement every one; a `redis.asyncio.Redis` pipeline does.

## RedisSessionStore

```python
from fastapi_mcp_router import RedisSessionStore
```

Redis-backed session store for multi-instance deployments.

```python
RedisSessionStore(
    *,
    redis_client: RedisClient,
    ttl_seconds: int = 3600,
    max_sessions: int | None = 10_000,
    max_sessions_per_caller: int | None = <derived>,
    key_prefix: str = "mcp:",
)
```

| Parameter | Default | Description |
|-----------|---------|-------------|
| `redis_client` | required | A [`RedisClient`](#redisclient), normally a `redis.asyncio.Redis` (either `decode_responses` setting). Keyword-only |
| `ttl_seconds` | `3600` | Seconds of inactivity before the session key expires. Raises `ValueError` unless a positive `int` (a `bool` is rejected) |
| `max_sessions` | `10000` | Maximum live sessions; `None` is unlimited. Raises `ValueError` unless a positive `int` or `None` (a `bool` is rejected) |
| `max_sessions_per_caller` | `max(1, max_sessions // 10)` (`None` when `max_sessions` is `None`) | Maximum live sessions per caller across workers; pass `None` to opt out. Same `ValueError` rules as [`InMemorySessionStore`](#inmemorysessionstore); binding semantics are in [Session Stores](sessions.md#session-stores) |
| `key_prefix` | `"mcp:"` | Start of every key name. Stores with different prefixes on one Redis share no keys, caps, or sessions, provided no prefix is a prefix of another (`mcp:` and `mcp:session:` alias). Changing it on a live deployment abandons the existing sessions until they expire. Raises `ValueError` unless a non-empty `str` without whitespace, a backslash, or any of `*?[]` |

Raises `RuntimeError` when redis-py is not installed (`pip install 'fastapi-mcp-router[redis]'`). Raises `ValueError` when `redis_client` retries failed commands; see [Retrying clients](operations.md#retrying-clients). It is a reference implementation of the `SessionStore` guarantees, supported on standalone Redis; it is not tested on Redis Cluster, so use it there at your own risk, or implement your own `SessionStore` (see [Custom SessionStore](sessions.md#custom-sessionstore)) and verify it with [the store contract suite](testing.md#testing-a-custom-store). `create()` raises `MCPError(-32000, "Too many active sessions")` at `max_sessions`, and `update()` raises `MCPError(-32000)` at the per-caller limit. A command the Redis ACL denies raises `MCPError(-32603)`. Key layout, TTLs, indexes, deletes, and known limits: [RedisSessionStore](sessions.md#redissessionstore) and [How RedisSessionStore Keeps Sessions](sessions.md#how-redissessionstore-keeps-sessions); ACL: [Redis ACL](operations.md#redis-acl).

### RedisSessionStore.list_sessions() / find_subscribers()

```python
async RedisSessionStore.list_sessions() -> list[str]
async RedisSessionStore.find_subscribers(uri: str) -> list[str]
```

`list_sessions()` reads the candidate ids from `{prefix}session-index` with `ZRANGEBYSCORE` and returns only those whose session key still exists, so it never scans the keyspace. `find_subscribers(uri)` reads the candidates from the URI's subscriber set and returns only the ids whose session key still exists and whose record lists `uri`. The sets are supersets checked against the records, so an expired or deleted session is never returned. Either method can omit a session during a rolling upgrade from 0.9.0 or earlier; see [How RedisSessionStore Keeps Sessions](sessions.md#how-redissessionstore-keeps-sessions). Both raise `MCPError(-32603)` on Redis errors. Sessions created by `subscriptions/listen` streams appear in this list too; distinguish them by `protocol_version` (`2026-07-28`).

## ResourceTemplate

```python
from fastapi_mcp_router import ResourceTemplate
```

Dataclass describing a `resource()` handler whose URI has `{name}` placeholders, as listed by `resources/templates/list`.

| Field | Type | Description |
|-------|------|-------------|
| `uri_template` | `str` | URI template with simple `{name}` placeholders (RFC 6570 level 1) |
| `name` | `str` | Human-readable name |
| `description` | `str` | Human-readable description |
| `mime_type` | `str \| None` | MIME type of the content |
| `icons` | `list[Icon] \| None` | Icons, emitted only for protocol versions that support them |

## MCPSessionData

```python
from fastapi_mcp_router import MCPSessionData
```

Dataclass for session metadata (session_id, oauth_client_id, connection_id, last_event_id, created_at). `owner` is a read-only property derived from the ids (`oauth+conn:{n}:{oauth_client_id}:{connection_id}` when both are set, else `oauth:{id}`, else `conn:{id}`, else `None`); the `owner=` constructor argument is removed.
