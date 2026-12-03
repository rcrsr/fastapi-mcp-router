# Guide

This guide explains the concepts, patterns, and features of fastapi-mcp-router. It assumes you have completed the [Quick Start](quickstart.md).

## Architecture

The package contains 22 modules with a strict dependency flow. `tach.toml` lists every allowed import. Each line below reads "module --> modules it may import".

```
router.py          --> runtime_post.py, prompts.py, registry.py, resources.py, session.py,
                       session_store.py, tasks.py, telemetry.py, types.py
runtime_post.py    --> runtime_stateless.py, runtime_sse.py, runtime_base.py, auth.py, streams.py,
                       stateless.py, session_store.py, protocol.py, exceptions.py, types.py
runtime_stateless.py --> runtime_methods.py, runtime_tasks.py, stateless.py, streams.py, tasks.py,
                       session_store.py, protocol.py, exceptions.py
runtime_sse.py     --> runtime_base.py, auth.py, stateless.py, session_store.py, types.py, exceptions.py
runtime_methods.py --> runtime_tasks.py, runtime_base.py, methods.py, prompts.py, registry.py,
                       resources.py, session.py, session_store.py, stateless.py, streams.py,
                       tasks.py, telemetry.py, protocol.py, exceptions.py
runtime_tasks.py   --> runtime_base.py, auth.py, registry.py, session.py, stateless.py, streams.py,
                       tasks.py, protocol.py, exceptions.py
runtime_base.py    --> methods.py, prompts.py, registry.py, resources.py, session.py,
                       session_store.py, stateless.py, streams.py, tasks.py, telemetry.py,
                       protocol.py, types.py
methods.py         --> stateless.py, registry.py, resources.py, session_store.py, protocol.py,
                       exceptions.py, types.py, _version.py
stateless.py       --> registry.py, session.py, protocol.py, exceptions.py
prompts.py         --> registry.py, session.py, types.py, exceptions.py
registry.py        --> session.py, types.py, exceptions.py
session.py         --> session_store.py, tasks.py, exceptions.py
streams.py         --> session_store.py, protocol.py
session_store.py   --> exceptions.py
resources.py       --> types.py, exceptions.py
tasks.py           --> exceptions.py
auth.py            --> types.py
```

`exceptions.py`, `protocol.py`, `types.py`, `telemetry.py`, and `_version.py` are leaves with zero internal imports.

All MCP communication flows through a single prefix (for example `/mcp`) using JSON-RPC 2.0 method routing over HTTP. With `legacy_sse=True`, a GET endpoint registers alongside POST for older MCP clients.

## Request Modes

Every request runs in one of three modes. The mode decides what sessions, streams, and `ToolContext` do. Feature sections below link here instead of repeating these rules.

| Mode | Applies when | Sessions | Response | Lambda |
|------|--------------|----------|----------|--------|
| Legacy stateless | A `2025-*` request and no `session_store` | No | JSON | Yes |
| Legacy stateful | A `2025-*` request and a `session_store` | `Mcp-Session-Id` | JSON or SSE by `Accept` | No |
| Stateless `2026-07-28` | The request names `2026-07-28` or later | No | JSON, or SSE on the POST's own stream | Yes |

A fourth state, **inside a task**, applies after a handler calls `ctx.start_task()`; see [Tasks](#tasks-2026-07-28).

### Version negotiation

- **Legacy versions** (`2025-11-25`, `2025-06-18`, `2025-03-26`) use `initialize`.
- A legacy request clamps down to the highest legacy version that is `<=` the requested one.
- **Stateless versions** never clamp. An unsupported stateless version returns `-32022`.
- See the [reference](reference.md#protocol-version-negotiation) for the full rules.

### ToolContext by mode

| Mode | progress / log | sample / elicit | elicit_url / list_roots | start_task | Handler runs |
|------|----------------|-----------------|-------------------------|------------|--------------|
| Legacy stateful | Sent through the session or the POST stream | Sends a request to the client and waits. Needs the client capability, and `sampling_enabled` for `sample`, else `-32601`. Times out after 60 s (sample) or 30 s (elicit) | `-32601` | No-op | Once |
| Legacy stateless | No-op | `-32601` | `-32601` | No-op | Once |
| `2026-07-28` | Sent on the POST's SSE stream only with a `progressToken` / `logLevel` | `input_required` plus `requestState`; `-32021` when the capability is undeclared | Same as sample / elicit | Bound only when tasks are enabled, the tool is not `forbidden`, and the client declared the extension | k+1 runs for k sequential rounds; asks batched with `asyncio.gather` count as one round |
| Inside a task | No-op | Parks the task in `input_required` until `tasks/update` | Same | No-op on a second call | Once from escalation on; code before the call re-runs each round |

In legacy stateful mode, a POST with `Accept: text/event-stream` carries its own messages; see [Per-request streams](#per-request-streams-and-delivery-notes).

### Rules on 2026-07-28 requests

There is no session, so `ToolContext` is bound from the request itself. The class is the same.

- **Progress:** `ctx.report_progress()` and an injected `ProgressCallback` need `Accept: text/event-stream` and a `progressToken` in `_meta`. Each call emits `notifications/progress` on the POST's SSE stream. Otherwise it is a no-op.
- **Log:** `ctx.log()` needs `Accept: text/event-stream` and a valid level in `_meta["io.modelcontextprotocol/logLevel"]`. Messages at or above that level go on the same stream.
- **SSE commit:** The first progress or log message commits the response to SSE (HTTP 200). A call that finishes before any message gets a plain JSON response.
- **Client input:** `ctx.sample()`, `ctx.elicit()`, `ctx.elicit_url()`, and `ctx.list_roots()` never send a server-to-client request. See [Asking the client for input](#asking-the-client-for-input-2026-07-28).
- **Undeclared capability:** Those calls raise `MCPError` `-32021` with `data.requiredCapabilities` (for example `{"sampling": {}}`). It is HTTP 400 when no SSE frame was sent yet.
- **Cancellation:** After the first progress or log frame, a client disconnect cancels the tool and nothing is flushed. A disconnect before the first frame is not observed: the tool finishes and its result is discarded.
- **Re-runs:** Code before an ask re-runs on every round, including `Depends()` resolution. The handler cannot tell which run it is on: there is no `ctx.is_retry` or `ctx.round`.
- **Avoiding repeated side effects:** Put side effects after the last ask, or call `ctx.start_task()` before them. `start_task()` works only when tasks are enabled, the tool is not `task_support="forbidden"`, and the client declared the extension.

## Two Ways to Create a Router

### MCPRouter (recommended)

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

### create_mcp_router() factory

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

## Tools

### Registration

Decorate any async function with `@mcp.tool()` or `@registry.tool()`. The decorator:

1. Extracts the function name as the tool name (override with `name=`)
2. Uses the docstring as the description (override with `description=`)
3. Auto-generates a JSON Schema from the function signature using Pydantic `TypeAdapter`

```python
@mcp.tool()
async def create_task(
    title: str,
    priority: int = 1,
    tags: list[str] | None = None,
) -> dict:
    """Create a task with optional priority and tags."""
    return {"title": title, "priority": priority, "tags": tags or []}
```

The generated input schema:

```json
{
  "type": "object",
  "properties": {
    "title": {"type": "string"},
    "priority": {"type": "integer", "default": 1},
    "tags": {
      "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}],
      "default": null
    }
  },
  "required": ["title"]
}
```

### Supported Type Hints

Schema generation supports all standard Python types:

- `str`, `int`, `bool`, `float`
- `list[T]`, `dict[K, V]`, `tuple[T, ...]`
- `Optional[T]` / `T | None`
- `Literal["a", "b"]` (produces `enum`)
- `Union[str, int]`
- Pydantic `BaseModel` subclasses (nested objects)

### Tool Annotations

MCP 2025-06-18 tool annotations provide hints to LLM clients:

```python
@mcp.tool(annotations={"readOnlyHint": True})
async def get_status() -> dict:
    """Read-only status check."""
    return {"healthy": True}
```

### Output Schemas

Structured content enables typed tool results:

```python
@mcp.tool(
    output_schema={
        "type": "object",
        "properties": {"score": {"type": "number"}},
        "required": ["score"],
    }
)
async def analyze(text: str) -> dict:
    """Analyze text and return a score."""
    return {"score": 0.95}
```

When `output_schema` is set, `tools/call` returns both `structuredContent` and backward-compatible text `content`. Without it, results are text content only.

- **`2026-07-28`:** `structuredContent` may be any JSON value (object, array, or scalar).
- **`2025-11-25` and `2025-06-18`:** structured content must be an object. An `outputSchema` whose top-level `type` is not `object` is omitted from `tools/list`, and a non-object result is text only. A schema without `type` (`$ref`, `oneOf`) is kept.
- **`2025-03-26`:** `outputSchema` and `structuredContent` are omitted, including on requests with no session and no version header.
- **Generation:** The schema is never generated from the return annotation. A supplied `output_schema`, including `$defs` and `$ref`, is emitted unchanged.
- **Strict JSON:** A result that is not strict JSON (NaN included) becomes an `isError: true` result.

### Dependency Injection

The registry auto-injects several FastAPI and MCP types when they appear in a tool signature:

| Type | Source | Behavior |
|------|--------|----------|
| `Request` | FastAPI | Injected from the HTTP request object |
| `BackgroundTasks` | FastAPI | Injected for post-response task scheduling |
| `ProgressCallback` | MCP types | Injected for progress reporting (no-op in stateless) |
| `SamplingManager` | MCP session | Injected for server-to-client LLM sampling |
| `ToolContext` | MCP request | Injected handle for progress, logging, sampling, and elicitation |
| `Depends(fn)` | FastAPI | Resolved at call time, including nested `Request` deps |

These parameters are excluded from the generated JSON Schema. The LLM client never sees them.

```python
from fastapi import Request, BackgroundTasks
from fastapi_mcp_router import ProgressCallback


@mcp.tool()
async def process(
    data: str,
    request: Request,
    tasks: BackgroundTasks,
    progress: ProgressCallback,
) -> dict:
    """Process data with full injection."""
    api_key = request.headers.get("x-api-key")
    await progress(0, 1, "Processing")
    tasks.add_task(log_usage, api_key)
    return {"result": data.upper()}
```

### Content Blocks

Tools may return `TextContent`, `ImageContent`, `AudioContent`, `ResourceLinkContent`, or `EmbeddedResource` (inline `text` or `blob` resource contents), or a list mixing them. A dict whose `type` is `text`, `image`, `audio`, `resource_link`, or `resource` (or a list of only such dicts and content models) is also treated as content blocks; any other dict or list is serialized as JSON text.

```python
from fastapi_mcp_router import EmbeddedResource


@mcp.tool()
async def read_note() -> EmbeddedResource:
    return EmbeddedResource(resource={"uri": "note://1", "mimeType": "text/plain", "text": "hello"})
```

### Streaming Tools

Return `AsyncGenerator[dict, None]` for incremental results:

```python
from collections.abc import AsyncGenerator


@mcp.tool()
async def process_batch(items: list[str]) -> AsyncGenerator[dict, None]:
    """Process items one at a time."""
    for item in items:
        yield {"item": item, "status": "done"}
```

In every mode the router collects all yields into a single JSON-RPC response; yields are not streamed as individual SSE events. With `output_schema` set, `structuredContent` is the array of yielded items.

Non-dict yields and generator exceptions produce a `ToolError` with `isError: true`.

### Explicit Schemas

When a tool uses FastAPI `Depends()`, auto-generation cannot introspect the dependency. Provide `input_schema` explicitly:

```python
from fastapi import Depends


@mcp.tool(
    input_schema={
        "type": "object",
        "properties": {"message": {"type": "string"}},
        "required": ["message"],
    }
)
async def send(message: str, db=Depends(get_db)) -> dict:
    """Send a message."""
    await db.insert(message)
    return {"sent": True}
```

### x-mcp-header Tools

On `2026-07-28`, a client mirrors selected tool arguments into `Mcp-Param-<Name>` request headers so gateways can route on them without parsing the body. Mark a property with `x-mcp-header`:

```python
from typing import Annotated

from pydantic import Field


@mcp.tool()
async def query(
    sql: str,
    region: Annotated[str, Field(json_schema_extra={"x-mcp-header": "Region"})],
) -> dict:
    """Run a query in a region."""
    return {"region": region}
```

Or set it in an explicit `input_schema`: `{"type": "object", "properties": {"region": {"type": "string", "x-mcp-header": "Region"}}, "required": ["region"]}`.

- **Registration:** The header name must be a valid HTTP token (letters, digits and ``!#$%&'*+-.^_`|~``), unique per tool ignoring case. The property must be a `string`, `integer`, `number`, or `boolean`. An invalid annotation raises `ValueError`.
- **Wire format:** For `{"region": "eu"}` the client sends `Mcp-Param-Region: eu`. Non-string values compare as JSON text.
- **Mismatch:** The router returns HTTP 400 with `-32020` when the header differs from the body, is missing or extra, or carries a malformed `=?base64?...?=` value.
- **Secrets:** Proxies see mirrored values, so do not mirror secrets. The router redacts `Mcp-Param-*` from its own debug logs.

See the [reference](reference.md#x-mcp-header-rules) for the full rules.

## Resources

### Decorator-Based Resources

Register resources with URI templates using simple `{name}` placeholders:

```python
@mcp.resource("config://{env}/settings")
async def env_settings(env: str) -> dict:
    """Return environment configuration."""
    return {"env": env, "debug": False}
```

Parameters in `{braces}` map to function arguments. Operator expressions such as `{+path}`, `{?q}`, or `{a,b}` are rejected with `ValueError` at registration. Static URIs are listed in `resources/list`; parameterized ones appear only as templates in `resources/templates/list`. Resources without parameters are static:

```python
@mcp.resource("time://now", name="Current Time")
async def current_time() -> str:
    """Return UTC timestamp."""
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()
```

### Provider-Based Resources

For dynamic resource collections (filesystems, databases), implement `ResourceProvider` or use the built-in `FileResourceProvider`:

```python
from fastapi_mcp_router.resources import FileResourceProvider

mcp.add_resource_provider(
    "file://docs/",
    FileResourceProvider(
        root_path="/var/data/docs",
        allowed_extensions={".txt", ".md", ".json"},
    ),
)
```

`FileResourceProvider` enforces:

- Path traversal protection (rejects `..`)
- 10 MB file size limit
- Extension allowlist (default: `.txt`, `.md`, `.json`, `.yaml`)

### Custom Providers

Implement the `ResourceProvider` ABC:

```python
from fastapi_mcp_router.resources import ResourceProvider, Resource, ResourceContents


class DatabaseProvider(ResourceProvider):
    def list_resources(self) -> list[Resource]:
        return [Resource(uri="db://users", name="Users", description="User table")]

    async def read_resource(self, uri: str) -> ResourceContents:
        data = await fetch_from_db(uri)
        return ResourceContents(uri=uri, text=json.dumps(data))

    def subscribe(self, uri: str) -> bool:
        return False  # Subscriptions not supported

    def unsubscribe(self, uri: str) -> bool:
        return False

    async def watch(self):
        raise NotImplementedError
```

### Resource Subscriptions

In stateful mode, clients subscribe to resource changes. The server notifies subscribers when resources update. Subscriptions are per-session with a maximum of 100 per session.

## Prompts

Register prompt templates with auto-generated argument metadata:

```python
@mcp.prompt()
async def summarize(text: str, max_length: int = 500) -> list[dict]:
    """Summarize text to a target length."""
    return [{"role": "user", "content": f"Summarize in {max_length} chars:\n{text}"}]
```

The registry inspects the function signature:

- Parameters without defaults become **required** arguments
- Parameters with defaults become **optional** arguments
- The `self` parameter is filtered out

Both sync and async handlers are supported. The handler must return `list[dict]` where each dict has `role` ("user" or "assistant") and `content` keys. A `str` content is wrapped as a `{"type": "text", "text": ...}` block on the wire. A `dict` content (text, image, audio, or embedded resource block) is forwarded unchanged, so a prompt can return an image or an embedded resource directly.

## Sessions and Stateful Mode

### Enabling Stateful Mode

Pass a `SessionStore`:

```python
from fastapi_mcp_router import MCPRouter, InMemorySessionStore

mcp = MCPRouter(
    session_store=InMemorySessionStore(ttl_seconds=3600),
)
```

Stateful mode adds HTTP endpoints at the mounted prefix:

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/mcp` | Streamable HTTP: JSON or SSE response based on `Accept` header |
| DELETE | `/mcp` | Session termination (204 on success; requires authentication) |
| GET | `/mcp` | Legacy SSE stream (only when `legacy_sse=True`) |

The `Mcp-Session-Id` header tracks sessions across requests. Clients requesting `Accept: text/event-stream` on POST receive a `StreamingResponse` with the JSON-RPC result as an SSE data event. Without that header (or with `Accept: application/json`), POST returns a standard `JSONResponse`.

### Session Stores

**InMemorySessionStore** stores sessions in a dict with asyncio.Lock protection. Suitable for single-instance deployments. Sessions expire after `ttl_seconds` of inactivity. All state is lost on restart.

**RedisSessionStore** uses Redis for multi-instance deployments:

```python
from fastapi_mcp_router.session import RedisSessionStore
import redis.asyncio as redis

client = redis.Redis(host="localhost")
store = RedisSessionStore(redis_client=client, ttl_seconds=7200)
```

Keys follow the pattern `mcp:session:{id}` (JSON) and `mcp:queue:{id}` (list). Requires the `redis` package.

**Custom SessionStore** — implement the `SessionStore` ABC with its 8 abstract async methods: `create`, `get`, `update`, `delete`, `enqueue_message`, `dequeue_messages`, `list_sessions`, `find_subscribers`. `update()` must persist `Session.owner`; a store that drops it leaves sessions unbound and removes the ownership check.

**Task records** are not session data. The tasks extension keeps them in a separate `TaskStore`; see [Task stores](#task-stores).

### Session Lifecycle

1. Client sends `initialize` via POST (with or without `Accept: text/event-stream`)
2. Server creates a session, returns `Mcp-Session-Id` header
3. Client sends requests via POST with `Mcp-Session-Id`
4. For SSE streaming: client POSTs with `Accept: text/event-stream` to receive SSE responses
5. With `legacy_sse=True`: client may also open GET SSE stream for server-push events
6. Client sends an authenticated DELETE to terminate, or session expires after TTL
7. A request with a terminated, expired, or unknown session ID returns HTTP 404; the client re-initializes to get a new session

### Session Ownership

A session is bound at `initialize` to the identity of the caller that created it (`Session.owner`). POST, GET, and DELETE that carry the session ID must come from the same caller. A different caller receives HTTP 404, the same as an unknown session, so session IDs cannot be probed. DELETE without valid credentials returns 401 before any session lookup.

The identity is the first available of:

1. `oauth:{request.state.oauth_client_id}`
2. `conn:{request.state.connection_id}`
3. `sha256:` plus the SHA-256 digest of the Bearer token
4. `sha256:` plus the SHA-256 digest of the `X-API-Key` value

- **No raw credentials:** The router stores only the digest. It is unsalted SHA-256, so API keys must be high-entropy.
- **Per-user identity:** `oauth_client_id` identifies the client application, not the end user. A multi-user client must set a per-user `connection_id` in `auth_validator`, or its users share one identity.
- **Empty values:** Empty-string `oauth_client_id` and `connection_id` count as unset, here and for the identifier passed to `session_creator`.
- **Unbound sessions:** A session is unbound (any caller may use it) when the validator accepts a request with no Bearer token or `X-API-Key` and sets neither identifier. The router logs a warning when it creates one.

Set `request.state.connection_id` in your `auth_validator` to a stable per-user value (for example the token's `sub` claim). Without it, a client that refreshes its Bearer token mid-session gets a new digest, receives 404, and must re-initialize.

A `session_store` must return `Session.owner` from `get()` after `update()`. If the owner does not round-trip, the router deletes the new session and `initialize` fails with `-32603`. JSON-RPC replies from a different caller than the session owner (`session_store` or callback sessions) are ignored (the response is still 202).

With `session_getter`/`session_creator` callbacks, the router never builds `McpSessionData`; your `session_creator` does. Persist `McpSessionData.owner` and return it from `session_getter`, set to `oauth:{oauth_client_id}` when `oauth_client_id` is set, otherwise `conn:{connection_id}`. GET and POST with a session ID from a different caller then get 404. The router logs a warning when a new callback session comes back without the matching owner.

### Message Queue

Each session has a bounded message queue (1000 messages max). Enqueue silently drops messages when the queue is full. Dequeue returns all messages and clears the queue atomically.

## Progress Notifications

Add `ProgressCallback` to a tool signature for long-running operations:

```python
from fastapi_mcp_router import ProgressCallback


@mcp.tool()
async def train_model(dataset: str, progress: ProgressCallback) -> dict:
    """Train with progress reporting."""
    for i in range(100):
        await progress(i, 100, f"Processing batch {i}")
    return {"status": "complete"}
```

`ProgressCallback` takes three arguments:

| Argument | Type | Description |
|----------|------|-------------|
| `current` | `int` | Units completed |
| `total` | `int` | Total units |
| `message` | `str \| None` | Optional status text |

Each call emits `notifications/progress` only when the client supplied a `progressToken` in the request `_meta`; otherwise it is a no-op. Legacy stateless mode always injects a no-op callback. See [ToolContext by mode](#toolcontext-by-mode).

## ToolContext

Declare a `ToolContext` parameter to get one handle for everything a tool sends to the client. The parameter is hidden from the input schema.

```python
from fastapi_mcp_router import ToolContext


@mcp.tool()
async def summarize(url: str, ctx: ToolContext) -> str:
    await ctx.log("info", f"fetching {url}")
    await ctx.report_progress(1, 2, "fetched")
    return "summary"
```

| Method | Purpose | Section |
|--------|---------|---------|
| `report_progress()` | Progress notifications | [Progress](#progress-notifications) |
| `log()` | Log messages | [Logging](#logging) |
| `sample()` | Ask the client's LLM | [Sampling](#sampling) |
| `elicit()`, `elicit_url()` | Ask the user | [Elicitation](#elicitation) |
| `list_roots()` | Ask for the client's roots (`2026-07-28` only) | [Asking the client for input](#asking-the-client-for-input-2026-07-28) |
| `start_task()` | Turn the call into a task | [Tasks](#tasks-2026-07-28) |

What each method does depends on the request mode; see [ToolContext by mode](#toolcontext-by-mode).

### Asking the client for input (2026-07-28)

On a `2026-07-28` request, `ctx.sample()`, `ctx.elicit()`, `ctx.elicit_url()`, and `ctx.list_roots()` (also available to prompts, see `PromptRegistry.get_prompt`) work through a retry loop. When the client has not answered yet, the router returns `{"resultType": "input_required", "inputRequests": {...}, "requestState": "..."}`. The client collects the answers and repeats the same `tools/call` (or `prompts/get`) with `inputResponses` and the echoed `requestState` beside `name` and `arguments`.

```python
@registry.tool()
async def greet(ctx: ToolContext) -> str:
    answer = await ctx.elicit(
        "What is your name?",
        {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        key="user_name",
    )
    if answer["action"] != "accept":
        return "No name given."
    return f"Hello, {answer['content']['name']}!"
```

- **`key=`:** Each call takes an optional keyword-only `key` that names the request in `inputRequests` and `inputResponses`. Without it the key is `"<method>#<n>"`, counted from 1 per method on each run (for example `elicitation/create#1`). Use explicit keys when call order can change.
- **Batching:** Calls made together with `asyncio.gather` are all recorded in one run, so they come back as one result with several `inputRequests`.
- **Re-run semantics:** The handler re-runs from the start on every retry, including `Depends()` and `BackgroundTasks`. `k` sequential asks run it `k+1` times. See [Rules on 2026-07-28 requests](#rules-on-2026-07-28-requests).
- **Deterministic asks:** Ask before any side effect or background task, and keep questions deterministic for the given arguments and answers.
- **Answer lookup:** Earlier answers come back immediately from the signed `requestState` or the current `inputResponses`. The current `inputResponses` wins on a key clash.
- **Answer binding:** Each answer applies only to the request (method and params) it was given for. If the handler asks a different question under the same key on a retry, the stale answer is ignored and the request is issued again. Asking one key twice with different params in one run raises `-32602`.
- **Size limit:** A `requestState` longer than 64 KiB is rejected with `-32602`; a new one that would exceed it fails with `-32603`.
- **Validation:** Every answer is validated each time it is consumed (elicitation answers against the requested schema). Invalid `inputResponses` or `requestState` return `-32602`; a `requestState` that fails its signature, was issued for a different method, tool, arguments, or caller, or is older than `StatelessConfig.request_state_ttl_seconds` (default 300) returns `-32602` "Invalid or expired requestState".
- **Capabilities:** Requests are only emitted for capabilities declared in `_meta` `clientCapabilities`; otherwise the call raises `MCPError` `-32021`.
- **URL elicitation:** `await ctx.elicit_url(message, url, *, key=None)` asks the client to send the user to a URL for an out-of-band interaction, and returns `{"action": "accept" | "decline" | "cancel"}` with no `content`. `accept` means the user consented to open the URL, not that the interaction completed. There is no `elicitationId` and no completion notification, so the handler cannot observe the outcome; check it by other means. The request params are `{"mode": "url", "url": ..., "message": ...}`.
- **Elicitation modes:** `clientCapabilities.elicitation` selects modes: `{}` or `{"form": {}}` is form only, `{"url": {}}` is URL only, and `{"form": {}, "url": {}}` is both. `ctx.elicit()` needs form and `ctx.elicit_url()` needs `url`, else `-32021`.
- **Reported capability:** `ctx.elicit()` reports `{"elicitation": {}}` when no `elicitation` capability was declared, and `{"elicitation": {"form": {}}}` when only `url` was. `ctx.elicit_url()` always reports `{"elicitation": {"url": {}}}`.
- **URL rules:** `url` must be an absolute `http` or `https` URL with a host, no userinfo, no whitespace, and no control characters; anything else raises `ValueError`. Use HTTPS in production. Do not put credentials or personal information in the URL, and do not send pre-authenticated URLs.
- **Secret:** `requestState` is signed with HMAC-SHA256. Pass `stateless=StatelessConfig(request_state_secret=...)`, a `str` or `bytes` of at least 32 bytes. There is no key rotation.
- **Multi-worker and Lambda:** Without a secret, each router generates a random one and logs a warning. A retry then fails on another worker, a new Lambda container, or after a restart. Set the same secret everywhere.
- **Signed, not encrypted:** `requestState` carries the consumed answers in readable form, so elicited content is visible to anything that sees the token. Tokens are not single-use: a token can be replayed until it expires, so handlers must treat replayed answers as possibly stale. Set `StatelessConfig.request_state_ttl_seconds` to shorten or lengthen the lifetime.
- **Legacy:** `ctx.list_roots()` and `ctx.elicit_url()` raise `-32601` outside a `2026-07-28` request. Sampling and elicitation on earlier versions behave as before.

### Listening for notifications (2026-07-28)

With a `session_store`, a `2026-07-28` client opens `subscriptions/listen` to receive notifications on a long-lived SSE stream (POST with `Accept: text/event-stream`). `params.notifications` selects what to receive:

```json
{"jsonrpc": "2.0", "id": 7, "method": "subscriptions/listen",
 "params": {"notifications": {"toolsListChanged": true, "resourceSubscriptions": ["file:///data/report.txt"]}}}
```

- **Filter keys:** `toolsListChanged`, `promptsListChanged`, `resourcesListChanged` (booleans) and `resourceSubscriptions` (up to 100 URIs).
- **Ack:** The first frame is `notifications/subscriptions/acknowledged`, listing what the server honors. A feature the server does not offer is dropped from the ack.
- **Tagging:** Every frame carries `_meta["io.modelcontextprotocol/subscriptionId"]` equal to the request id.
- **Triggering:** `notify_tools_list_changed()`, `notify_resources_list_changed()`, `notify_prompts_list_changed()`, and `notify_resource_updated(uri)` reach matching streams.
- **Shutdown:** When the router's shutdown event is set the stream ends with a `complete` result. A disconnect or an expired session also ends it, and the internal session is deleted. Under uvicorn, lifespan shutdown runs after connections drain, so set `--timeout-graceful-shutdown` (or signal shutdown before the drain) for listen streams to close promptly.
- **Stream cap:** Each caller may hold `StatelessConfig.max_listen_streams_per_caller` streams (default 10, per worker); beyond that the request returns HTTP 429. Requires `session_store`; an explicitly set value without one raises `ValueError`.
- **Polling latency:** The stream polls its session queue once per second, so notifications can arrive about a second after the `notify_*` call.
- **Sessions:** Each stream appears in `list_sessions()` with `protocol_version` `2026-07-28`.

## Tasks (2026-07-28)

The tasks extension (`io.modelcontextprotocol/tasks`) lets a tool turn a long-running call into a task that the client polls or subscribes to instead of holding the POST open.

### Enabling tasks

Add `TASKS_EXTENSION` to `extensions` and mark the tool with `task_support`:

```python
from fastapi_mcp_router import TASKS_EXTENSION, MCPRouter, ToolContext

router = MCPRouter(
    extensions={TASKS_EXTENSION: {}},
)


@router.tool(task_support="optional")
async def build_report(ctx: ToolContext, topic: str) -> str:
    await ctx.start_task()
    ...  # long-running work now continues after the POST ends
    return f"Report on {topic}"
```

- **`task_support`:** `"forbidden"` (default), `"optional"`, or `"required"`. Any other value, or a non-`"forbidden"` value on a tool without a `ToolContext` parameter, raises `ValueError` at registration. `tools/list` shows `execution: {"taskSupport": ...}` only on `2026-07-28` requests, with tasks enabled, for tools that are not `"forbidden"`.
- **`"required"` is a client-declaration check only:** It does not force the handler to call `start_task()`. A `"required"` handler that never calls it returns a plain result, and on a legacy protocol version the tool runs synchronously.
- **Misconfiguration fails early:** `MCPRouter.tool` raises `ValueError` when `task_support` is not `"forbidden"` and `TASKS_EXTENSION` is not in `extensions`.
- **Factory warning:** `create_mcp_router` cannot reject a registry it did not build, so when the extension is not enabled it logs one warning per tool per router for every tool with a `task_support` other than `"forbidden"`. Tools already registered warn at construction (including tools `tool_filter` hides, since the filter depends on the connection); tools registered later warn on their first `tools/call`.
- **`"required"` does not auto-escalate:** Code before `start_task()` can use multi round-trip retries (`sample()`, `elicit()`), so the router cannot know up front that a call should become a task; the handler decides by calling `start_task()`.
- **Client declaration:** The client declares support with `_meta` `clientCapabilities.extensions` containing `TASKS_EXTENSION` (`io.modelcontextprotocol/tasks`). Calling a `"required"` tool without it returns `-32021` (HTTP 400) with `data.requiredCapabilities`; `tasks/*` calls without it do the same.
- **Not advertised as `capabilities.tasks`:** The extension appears only under `capabilities.extensions`; the legacy `initialize` result omits it. `tasks/get`, `tasks/update`, and `tasks/cancel` exist only on stateless versions and only when the key is in `extensions`; otherwise they return `-32601` (HTTP 404).

### start_task semantics

A handler becomes a task only by calling `await ctx.start_task()`. A handler that never calls it returns a normal result. The call does nothing when tasks are not enabled, the client did not declare the extension, the tool is `"forbidden"`, or it was already called.

- **Before `start_task()`:** `ctx.elicit()`, `ctx.elicit_url()`, `ctx.sample()`, and `ctx.list_roots()` use the multi round-trip flow (`input_required` plus `requestState`).
- **Re-run caveat:** Code before `start_task()` re-runs from the start on every multi round-trip retry, so call it early, ahead of side effects. Once it is called, the handler runs once and no `requestState` is issued.
- **After `start_task()`:** The POST returns a `resultType: "task"` result with `taskId`, `status: "working"`, `createdAt`, `lastUpdatedAt`, and `ttlMs`. The handler keeps running in the background, detached from the POST; a client disconnect does not stop it. `ctx.report_progress()` and `ctx.log()` become no-ops, and `BackgroundTasks` are not guaranteed to run. `ctx.elicit()`, `ctx.elicit_url()`, `ctx.sample()`, and `ctx.list_roots()` park the task in `input_required` until `tasks/update` answers them.
- **Before escalation:** A client disconnect cancels the handler as for any call.

### Polling and ending a task

- **`tasks/get`** returns `taskId`, `status` (`working`, `input_required`, `completed`, `failed`, `cancelled`), `createdAt`, `lastUpdatedAt`, `ttlMs`, plus `inputRequests` (`input_required`), `result` (`completed`, the normal `tools/call` result), or `error` (`failed`, with `code`, `message`, and optional `data`). It has no side effects.
- **`tasks/update`** takes `inputResponses` keyed like `inputRequests`. Unknown or already-answered keys are ignored; a partial answer keeps the task in `input_required` until every key is answered. An answer that fails validation for its request (for example an elicitation action that is not `accept`, `decline`, or `cancel`) is rejected with `-32602`, and every request stays pending so the client can answer again.
- **`tasks/cancel`** cancels the handler. On a finished task both calls succeed and change nothing. Both return `{"resultType": "complete"}`.
- **Outcomes:** `MCPError` from the handler fails the task with that error. `ToolError`, invalid arguments, or a result that is not strict JSON complete the task with `result.isError` true. Any other exception is logged and fails the task with `-32603` "Internal error". The log line names the exception type and a short hash of the task id, and the exception is logged with its traceback. The first terminal write wins: whichever of completion, failure, or cancellation is recorded first is the final state.
- **Headers:** `tasks/get`, `tasks/update`, and `tasks/cancel` need `Mcp-Name` equal to `taskId`, otherwise `-32020` (HTTP 400).

### Limits

- **Lifetime:** A task lives one hour (`ttlMs` is `3600000`; there is no setting). A finished task keeps its result for that hour unless the retention bound evicts it.
- **Expiry:** An expired task is cancelled if still running and dropped; its id becomes unknown. No `cancelled` notification is sent.
- **Deployment:** The default store is per process. Multi-worker and Lambda deployments need sticky routing or a shared store; see [Task stores](#task-stores).
- **Task cap:** Each caller may hold `TaskConfig.max_per_caller` non-terminal tasks (default 100; `None` is unlimited). Past the cap `ctx.start_task()` raises `MCPError` `-32000` "Too many active tasks".
- **Retention bound:** One caller keeps at most twice `max_per_caller` records. A new task past that evicts the caller's oldest finished records first.
- **Caller binding:** An unknown, expired, or other caller's `taskId` returns `-32602` "Unknown task". See the ownership rules under [Task stores](#task-stores).
- **Shutdown:** `MCPRouter.shutdown()` cancels running task handlers. Setting a `shutdown_event` you passed to the router does the same, on any event loop.
- **Unsupported methods:** `tasks/result` and `tasks/list` return `-32601`.
- **Notifications:** Clients poll `tasks/get`, or pass `notifications.taskIds` to `subscriptions/listen` for `notifications/tasks` pushes. Pushes need a `session_store` and are best effort at shutdown. Frame order, not `lastUpdatedAt`, is authoritative. Multi-worker delivery is under [Task stores](#task-stores).

### Task stores

Task records live in a `TaskStore`. Each router creates an `InMemoryTaskStore` by default. Pass `tasks=TaskConfig(store=...)` to keep records elsewhere; it requires the tasks extension in `extensions`, otherwise `ValueError`.

A store implements `create`, `get`, and `update` (compare-and-set on `TaskRecord.revision`); see the [reference](reference.md#taskstore). `create` raises `TaskExistsError` for a duplicate `task_id`. `TaskStatus` is exported for typing records.

**Default in-memory store:**

- Tasks live in process memory. A restart loses every task.
- With several workers or Lambda containers, route every `tasks/*` call to the process that created the task (sticky routing). Otherwise it returns `-32602` "Unknown task".
- `TaskConfig.max_per_caller` is counted per process.

**Shared custom store:**

- Any worker can serve `tasks/get`, `tasks/update`, and `tasks/cancel`.
- The worker running the handler polls the store and picks up remote cancels and answers within about 1 s. The handler and its pending input stay on that worker.
- `notifications/tasks` frames reach only streams on the worker that wrote or observed the change. The handler's worker also pushes the remote cancels and answers it picks up.
- `TaskConfig.max_per_caller` is enforced across workers.

**Ownership:** A task is bound to its caller, using the [Session Ownership](#session-ownership) identity rules. Custom stores persist the owner, which may be a token digest, so treat it as sensitive. Anonymous callers share one owner and can read and cancel each other's tasks; the router logs a warning once when it creates such a task. Set `connection_id` or `oauth_client_id` in `auth_validator` to isolate them.

For session persistence, see [Session Stores](#session-stores).

## SSE Event Delivery

Supply an `EventSubscriber` callback for application-driven server-to-client events (requires `legacy_sse=True`):

```python
from fastapi_mcp_router import EventSubscriber, MCPRouter, InMemorySessionStore


async def my_events(session_id: str, last_event_id: int | None):
    """Yield (event_id, json_rpc_notification) tuples."""
    event_id = (last_event_id or 0) + 1
    yield (
        event_id,
        {
            "jsonrpc": "2.0",
            "method": "notifications/message",
            "params": {"level": "info", "data": "heartbeat"},
        },
    )


mcp = MCPRouter(
    session_store=InMemorySessionStore(),
    event_subscriber=my_events,
)
```

### Per-Request Streams and Delivery Notes

This section covers legacy stateful mode. When a `tools/call` POST sends `Accept: text/event-stream` and a session store is configured, progress, log, sampling, and elicitation messages for that request are delivered on the POST's own SSE stream, followed by the final response. A client disconnect does not cancel the tool; later messages go to the session queue and the dropped final response is logged.

- JSON-mode POSTs (no `text/event-stream` in `Accept`) still use the session queue, so the client needs a GET stream to receive those messages.
- Request correlation for sampling and elicitation replies is in-process only: the client's reply must reach the same worker that issued the request.
- `2026-07-28` requests follow different rules; see [Rules on 2026-07-28 requests](#rules-on-2026-07-28-requests).

The SSE stream merges application events with protocol messages (progress, sampling, logs). The `Last-Event-ID` header enables stream resumption after disconnection.

## Authentication

### Auth Validator

Pass an `auth_validator` callback to validate credentials on every request:

```python
import secrets
from typing import Any

VALID_KEY = "sk-production-key"


async def auth_validator(api_key: str | None, bearer_token: str | None) -> Any:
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

- `api_key`: value from the `X-API-Key` header, or `None`
- `bearer_token`: token from the `Authorization: Bearer <token>` header, or `None`

**Return value semantics:**

- Return a falsy value (`None`, `False`, `0`, `""`, `[]`) — the request is rejected with HTTP 401.
- Return any truthy value — the request proceeds and the value is stored at `request.state.auth_context`.
- Return `True` — backward-compatible path; `request.state.auth_context` is `True`.
- Return a dict (e.g. decoded JWT claims) — `request.state.auth_context` holds the dict, accessible in tool handlers:

```python
@registry.tool()
async def my_tool(request: Request) -> str:
    ctx = request.state.auth_context  # dict with claims, or True
    user_id = ctx.get("sub") if isinstance(ctx, dict) else None
    return f"Hello {user_id}"
```

When no `auth_validator` is configured, the router only checks that an `X-API-Key` or `Authorization: Bearer` header is present; a request with neither gets HTTP 401. `request.state.auth_context` is not set.

Authentication applies to POST, GET, and DELETE on the MCP endpoint.

When authentication fails, the endpoint returns HTTP 401 with a `WWW-Authenticate` header. If a PRM (Protected Resource Metadata) URL is configured, the header references that URL; otherwise the header is `WWW-Authenticate: Bearer realm="mcp"`.

### Tool Filtering

Use `ToolFilter` to hide tools based on connection type:

```python
from fastapi_mcp_router import ToolFilter


def my_filter(is_oauth: bool) -> list[str] | None:
    if is_oauth:
        return ["admin_tool", "debug_tool"]  # Exclude from OAuth
    return None  # Include all for API key


mcp = MCPRouter(tool_filter=my_filter)
```

The callback receives `is_oauth` (True when the client authenticated with a Bearer token) and returns a list of tool names to exclude, or `None` to include all.

The filter is enforced on `tools/call` as well as `tools/list`. Calling an excluded tool is rejected exactly like an unknown tool (HTTP 200, JSON-RPC `-32602`) in every mode, and on 2026-07-28 it skips `Mcp-Param-*` header validation. The callback runs once per `tools/call` request on 2026-07-28 and again on `tools/list`; keep it cheap and pure, with no side effects.

### OAuth Protected Resource Metadata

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

The `base_url` parameter on `MCPRouter` controls the PRM URL in `WWW-Authenticate` headers. Set it explicitly in production to prevent host header injection.

### Rate Limiting

Pass a FastAPI dependency for rate limiting:

```python
from fastapi import HTTPException


async def rate_limit():
    if over_limit():
        raise HTTPException(status_code=429, detail="Rate limit exceeded")


mcp = MCPRouter(rate_limit_dependency=rate_limit)
```

The dependency runs before every GET and POST request.

## Error Handling

The library defines two exception types for different error scenarios.

### MCPError — Protocol Errors

`MCPError` represents unrecoverable JSON-RPC protocol failures. The error terminates request processing and returns a JSON-RPC error response.

```python
from fastapi_mcp_router import MCPError

raise MCPError(code=-32602, message="Missing required parameter: name")
```

Standard JSON-RPC error codes:

| Code | Meaning |
|------|---------|
| -32700 | Parse error (invalid JSON) |
| -32600 | Invalid request (malformed JSON-RPC) |
| -32601 | Method not found |
| -32602 | Invalid params |
| -32603 | Internal error |
| -32000 to -32099 | Server-defined errors |

### ToolError — Business Logic Errors

`ToolError` represents recoverable business logic failures. The tool returns a result with `isError: true`, letting the LLM see the error and potentially recover.

```python
from fastapi_mcp_router import ToolError

raise ToolError(
    message="File not found: /path/to/file.txt",
    details={"path": "/path/to/file.txt"},
)
```

Use `ToolError` for: resource not found, validation failures, external API errors, permission denied.

### Error Flow

```
Tool raises ToolError  -->  isError: true response  -->  LLM sees error, can retry
Tool raises MCPError   -->  JSON-RPC error response  -->  Request terminates
Tool raises Exception  -->  Wrapped as MCPError -32603  -->  Request terminates
```

Invalid arguments:

- **Validation:** Tools with a generated schema validate arguments in Pydantic lax mode (`True` passes for an `int`, `"yes"` for a `bool`). The handler receives validated types (`BaseModel` instances, `Enum` members, tuples).
- **Explicit schemas:** Tools with `input_schema` skip schema validation. Missing or unexpected arguments still count as invalid.
- **Result:** On `2025-11-25` and later, invalid arguments return an `isError: true` result. Earlier versions return JSON-RPC `-32602`.
- **Error text:** At most 10 problems, each cut to 200 characters.

## Sampling

Server-to-client LLM sampling lets a tool ask the connected client to perform an LLM request. Inject a `ToolContext` and call `ctx.sample()`:

```python
from fastapi_mcp_router import ToolContext


@mcp.tool()
async def ask_llm(question: str, ctx: ToolContext) -> dict:
    """Ask the client's LLM a question."""
    result = await ctx.sample(
        messages=[{"role": "user", "content": {"type": "text", "text": question}}],
        max_tokens=256,
    )
    return {"answer": result["content"], "model": result["model"]}
```

`ctx.sample()` returns the raw `CreateMessageResult` dict. Optional parameters (`system_prompt`, `temperature`, `stop_sequences`, `model_preferences`) that are `None` are omitted from the request. A JSON-RPC error reply from the client is raised as `MCPError` in the tool.

On legacy versions, sampling requires a `session_store` and `sampling_enabled=True`. On `2026-07-28` it uses [multi round-trip input](#asking-the-client-for-input-2026-07-28) and needs neither. See [ToolContext by mode](#toolcontext-by-mode).

```python
mcp = MCPRouter(
    session_store=InMemorySessionStore(),
    sampling_enabled=True,
)
```

## Completions

Argument completion suggestions help clients auto-complete prompt or resource arguments. Provide a `completion_handler` callback:

```python
async def complete(ref: dict, argument: dict) -> dict:
    if argument["name"] == "language":
        prefix = argument["value"]
        matches = [l for l in ["python", "rust", "go"] if l.startswith(prefix)]
        return {"values": matches, "hasMore": False}
    return {"values": []}


router = create_mcp_router(tools, completion_handler=complete)
```

## Elicitation

Structured user input requests. The server sends a schema to the client, the user fills it in, and the response comes back. Legacy versions need a `session_store`; `2026-07-28` uses [multi round-trip input](#asking-the-client-for-input-2026-07-28). See [ToolContext by mode](#toolcontext-by-mode).

```python
from fastapi_mcp_router import ToolContext


@mcp.tool()
async def book_table(ctx: ToolContext) -> str:
    """Ask the user for booking details."""
    result = await ctx.elicit(
        "Party size?",
        {"type": "object", "properties": {"size": {"type": "integer"}}, "required": ["size"]},
    )
    if result["action"] != "accept":
        return "Booking cancelled"
    return f"Booked for {result['content']['size']}"
```

The client responds with `{"action": "accept", "content": {...}}`, `{"action": "decline"}`, or `{"action": "cancel"}`.

The response content is validated against the requested schema. Legacy elicitation times out after 30 s.

URL-mode elicitation (`ctx.elicit_url()`) exists only on `2026-07-28` requests; see [Asking the client for input](#asking-the-client-for-input-2026-07-28).

## Logging

Tools can send log messages through `ToolContext`; the level is validated and an invalid level raises `MCPError` (-32602):

```python
@mcp.tool()
async def work(ctx: ToolContext) -> str:
    await ctx.log("info", "starting", logger="work")
    return "ok"
```

On legacy stateful sessions, `MCPLoggingHandler` sends `notifications/message` events, and clients set the minimum level with `logging/setLevel`. On `2026-07-28` the level comes from `_meta`. See [ToolContext by mode](#toolcontext-by-mode).

Log levels follow the MCP specification (ascending priority): `debug`, `info`, `notice`, `warning`, `error`, `critical`, `alert`, `emergency`.

## Server Info

Customize server metadata returned in the `initialize` response:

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

## MCP Protocol Methods

The router dispatches the inbound methods below. On legacy stateful sessions it also sends two outbound requests: `sampling/createMessage` and `elicitation/create`.

| Method | Type | Description |
|--------|------|-------------|
| `initialize` | Request | Protocol handshake, returns capabilities |
| `tools/list` | Request | Returns registered tools with JSON schemas |
| `tools/call` | Request | Executes a tool with arguments |
| `resources/list` | Request | Returns resources and URI templates |
| `resources/templates/list` | Request | Returns registered resource URI templates |
| `resources/read` | Request | Reads resource content by URI |
| `resources/subscribe` | Request | Subscribes to resource changes (stateful) |
| `resources/unsubscribe` | Request | Unsubscribes from resource changes |
| `prompts/list` | Request | Returns registered prompts |
| `prompts/get` | Request | Executes prompt with validated arguments |
| `sampling/createMessage` | Outbound request | Server-to-client LLM sampling (stateful) |
| `elicitation/create` | Outbound request | Server-to-client structured user input (stateful) |
| `logging/setLevel` | Request | Sets minimum log level for the session |
| `completion/complete` | Request | Returns argument completion suggestions |
| `ping` | Request | Health check (returns `{}`) |
| `notifications/initialized` | Notification | Post-init acknowledgment (returns 202) |
| `notifications/cancelled` | Notification | Request cancellation |
| `server/discover` | Request | Capabilities and versions (`2026-07-28` only) |
| `subscriptions/listen` | Request | Notification stream (`2026-07-28`, needs `session_store`) |
| `tasks/get`, `tasks/update`, `tasks/cancel` | Request | Task polling and control (`2026-07-28`, tasks enabled) |

## OpenTelemetry

Install the optional dependency to enable tracing and metrics:

```bash
pip install fastapi-mcp-router[otel]
```

The library emits one span per `tools/call` invocation and increments a `mcp.server.request.count` counter per JSON-RPC request. Span attributes follow OTel RPC semantic conventions:

| Attribute | Value |
|-----------|-------|
| `rpc.system.name` | `jsonrpc` |
| `rpc.method` | `tools/call` |
| `rpc.jsonrpc.version` | `2.0` |
| `mcp.tool.name` | Tool name from request params |
| `error.type` | Exception class name (on error only) |

A `tools/call` request that carries `traceparent` or `tracestate` string values in `params._meta` has that trace context extracted and used as the parent of the tool span, so client traces continue through the server. Missing or non-string values are ignored. Extraction is a no-op when `TelemetryConfig(enabled=False)` or `opentelemetry-api` is not installed.

These values come from the client and are trusted by default: a client can choose the trace id and sampling flag of your spans. Pass `telemetry=TelemetryConfig(extract_trace_context=False)` to ignore them for untrusted clients. `baggage` is not extracted unless you also set `extract_baggage=True` in `TelemetryConfig`, because it propagates to downstream services. `TelemetryConfig` raises `ValueError` if `extract_baggage=True` is combined with `extract_trace_context=False` or `enabled=False`.

When `opentelemetry-instrumentation-fastapi` creates an HTTP span, MCP spans nest under it automatically via OTel context propagation.

Disable telemetry explicitly:

```python
mcp = MCPRouter(telemetry=TelemetryConfig(enabled=False))
```

Without `opentelemetry-api` installed, all tracing is a silent no-op. The library imports and runs without error.

## Protocol Details

- **Protocol versions**: `2026-07-28`, `2025-11-25`, `2025-06-18`, and `2025-03-26`; see [Version negotiation](#version-negotiation)
- **Transport**: Streamable HTTP (POST with JSON or SSE response). Legacy SSE GET via `legacy_sse=True`.
- **Header**: `MCP-Protocol-Version` required on every POST request
- **Responses**: Legacy versions answer all JSON-RPC responses with HTTP 200. On 2026-07-28, validation errors are HTTP 400, an unroutable method is 404, and other JSON-RPC errors stay 200 (see the reference)
- **Listening**: On 2026-07-28 with a `session_store`, `subscriptions/listen` streams notifications over SSE (see [Listening for notifications](#listening-for-notifications-2026-07-28))
- **Notifications and client responses**: Return HTTP 202 Accepted with an empty body
- **Observability**: Optional OTel spans and counters via `fastapi-mcp-router[otel]`
