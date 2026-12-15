# Protocol Reference

Read this page when you build or debug a client, or need an exact error code; app code rarely needs it. It documents wire behavior: methods, version negotiation, request validation, HTTP status codes, and error codes. For the Python API, see the [API Reference](reference.md).

## Methods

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
| `subscriptions/listen` | Request | Notification stream (`2026-07-28`, needs a session store); `_meta` `clientInfo` plus `clientCapabilities` over 16,384 bytes get `-32602` at HTTP 400 |
| `tasks/get`, `tasks/update`, `tasks/cancel` | Request | Task polling and control (`2026-07-28`, tasks enabled) |

## Protocol Version Negotiation

Each POST is classified per request as **stateless** (2026-07-28 and later) or **legacy** (everything else). There is no flag; the classification is always on.

The requested version is the trimmed `MCP-Protocol-Version` header, else `params._meta["io.modelcontextprotocol/protocolVersion"]`. A request is stateless when:

- the version is date-shaped (`YYYY-MM-DD`) and `>= 2026-07-28`, or
- the version is not date-shaped and `params._meta` carries the `io.modelcontextprotocol/protocolVersion` key.

Anything else is legacy and runs the 2025 negotiation described below, unchanged. A request that names no version at all is legacy and defaults to `2025-03-26`, except that `initialize` can name its version in the body (see below).

### Legacy Negotiation (2025-03-26 to 2025-11-25)

Negotiation is driven by the `MCP-Protocol-Version` HTTP header on every legacy POST request, and by `params.protocolVersion` first on `initialize` (`_validate_protocol_version`). The two sources follow different spec rules. The `initialize` body version is a lifecycle negotiation: the server answers with a version it supports, so the router **clamps** it to the highest version in its legacy whitelist that is `<=` the requested version, using ISO-date lexicographic comparison (`_negotiate_protocol_version`, whitelist in `_SUPPORTED_PROTOCOL_VERSIONS`). The header is not negotiated: the transport spec requires HTTP 400 for an invalid or unsupported `MCP-Protocol-Version`, so a header that does not name a whitelisted version exactly is rejected with HTTP 400 and `-32602`, never clamped.

On `initialize`, a non-empty string `params.protocolVersion` wins over the header. A date-shaped value `>= 2025-03-26` is clamped to the highest whitelist version `<=` it (`_negotiate_initialize_version`). Any other string (below `2025-03-26`, or not date-shaped such as `draft`) negotiates `2025-03-26` and never errors. A non-string value (number, null, object, list, bool) returns `-32602` "Invalid params: protocolVersion must be a string" at HTTP 200. An empty string or a missing key falls back to the header, then to `2025-03-26`. All other methods read the header only. The negotiated version is stored on a `SessionConfig(store=...)` session, so later requests without the header keep it; the `SessionCallbacks` path still derives later requests from the header.

Legacy whitelist (highest to lowest): `2025-11-25`, `2025-06-18`, `2025-03-26`.

The router does not serve `2024-11-05` or its HTTP+SSE transport (a GET stream that announces a separate POST endpoint). A header naming `2024-11-05` or older is rejected with HTTP 400 on every POST request (a notification or client reply with such a header gets 202 instead, and the notification is not dispatched), except an `initialize` with a non-empty body `params.protocolVersion`, which is negotiated from the body; a body `2024-11-05` negotiates up to `2025-03-26`. `SessionConfig(legacy_sse=True)` adds the Streamable HTTP GET stream, not that transport: the stream sends no `endpoint` event.

The header check applies to every legacy POST, and to `initialize` without a body version. A notification or client reply never gets the 400; it gets 202, and the notification is not dispatched.

| `MCP-Protocol-Version` header | Negotiated version | Why |
|---|---|---|
| *(absent/missing)* | `2025-03-26` | Missing header defaults to `2025-03-26` before negotiation |
| `2025-11-25` | `2025-11-25` | Exact match |
| `2025-06-18` | `2025-06-18` | Exact match |
| `2025-08-01` (unknown, between supported versions) | *(rejected)* | HTTP 400, `-32602`: not a supported version, and a header is never clamped |
| `2026-01-01` (unknown, above the legacy whitelist, below `2026-07-28`) | *(rejected)* | HTTP 400, `-32602` |
| `2025-03-26` | `2025-03-26` | Exact match, lowest supported version |
| `2024-01-01` (below all supported versions), `1.0.0`, `draft` | *(rejected)* | HTTP 400 with JSON-RPC `-32602` "Unsupported protocol version: ...", `data.supported` listing every version the server speaks and `data.requested` |

For `initialize`, the body version is applied first:

| `params.protocolVersion` | Header | Negotiated version |
|---|---|---|
| `2025-11-25` | *(absent)* | `2025-11-25` |
| `2025-11-25` | `2025-03-26` | `2025-11-25` (body wins) |
| `2025-08-01` | *(any)* | `2025-06-18` |
| `2026-07-28` | *(none; no `_meta` key)* | `2025-11-25` |
| `2024-11-05` | *(any)* | `2025-03-26` |
| `draft` | *(any)* | `2025-03-26` |
| *(absent or empty)* | `2025-06-18` | `2025-06-18` |
| `123` | *(any)* | *(rejected)*: `-32602` |

The negotiated version is never the raw client string unless it exactly matches a supported version. Content blocks (`image`, `audio`, `resource`) are sent as the tool returns them on every negotiated version; a `resource_link` block, which `2025-03-26` does not define, is sent to a `2025-03-26` client as a text block holding the link's `name: uri` (or the uri alone when `name` is empty). Icons on tool, prompt, resource, and resource-template list entries are omitted below `2025-11-25`.

### Stateless Negotiation (2026-07-28)

Stateless versions are never clamped. The only stateless version is `2026-07-28`; any other stateless-classified version (for example `2026-09-01`, or `draft` with the `_meta` key) is rejected with HTTP 400, code `-32022`, and `data` of `{"supported": [...], "requested": "<version>"}`. `supported` lists every version the server speaks, newest first: `2026-07-28`, `2025-11-25`, `2025-06-18`, `2025-03-26`.

There is no `initialize` handshake and no `Mcp-Session-Id`. The version, client capabilities, and routing headers travel with every request.

- **Session store:** Not touched, except by [`subscriptions/listen`](#subscriptionslisten). No session header is returned.
- **Not routable:** `initialize`, `ping`, `logging/setLevel`, `resources/subscribe`, and `resources/unsubscribe`. `subscriptions/listen` replaces the subscribe methods.
- **Origin check:** The [Origin check](auth.md#origin-validation) runs first inside the handler, before everything below, and returns 403 for a disallowed Origin. A `rate_limit_dependency` and Starlette's 405 for an unregistered method run earlier.
- **GET and DELETE:** With a stateless `MCP-Protocol-Version` header they return HTTP 405 with `Allow: POST`, without authenticating.
- **Legacy DELETE:** It does authenticate. Missing or invalid credentials return 401. See [HTTP Status Codes](router.md#http-status-codes) for the other DELETE statuses.
- **POST:** Authentication runs after the Origin check, exactly as for legacy requests.

## Pagination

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

## Stateless Request Validation and Errors

The [Origin check](auth.md#origin-validation) runs first inside the handler (a `rate_limit_dependency` runs before it) and returns HTTP 403 (`-32000`, `id` null) for a disallowed Origin. Validation then runs before dispatch, in this order; the first failure wins. Requests with no `id` (notifications) and client replies return 202 and skip validation.

| # | Check | HTTP | Code |
|---|---|---|---|
| 1 | `MCP-Protocol-Version` header missing | 400 | `-32020` (HeaderMismatch) |
| 2 | Version not supported | 400 | `-32022`, `data.supported` (every version the server speaks) and `data.requested` |
| 3 | `params._meta` missing or not an object | 400 | `-32602` |
| 4 | `_meta["io.modelcontextprotocol/protocolVersion"]` missing or not a non-empty string | 400 | `-32602` |
| 5 | `_meta["io.modelcontextprotocol/clientCapabilities"]` missing or not an object | 400 | `-32602` |
| 6 | Header version differs from `_meta` version | 400 | `-32020` |
| 7 | `Mcp-Method` header missing or different from the body `method` | 400 | `-32020` |
| 8 | `Mcp-Name` header missing or different from the target: `params.name` (`tools/call`, `prompts/get`), `params.uri` (`resources/read`), or `params.taskId` (`tasks/get`, `tasks/update`, `tasks/cancel`; tasks extension enabled only). A value wrapped as `=?base64?<data>?=` is decoded first, and a malformed wrapper is rejected; see [x-mcp-header Rules](#x-mcp-header-rules) | 400 | `-32020` |
| 9 | `Mcp-Param-*` header disagrees with its `x-mcp-header` argument (`tools/call` only; skipped for tools excluded by `tool_filter`, which fall through to step 13) | 400 | `-32020` |
| 10 | `_meta["io.modelcontextprotocol/logLevel"]` present but not a valid level | 400 | `-32602` |
| 11 | Method not routable (unknown, `initialize`, `ping`, `logging/setLevel`, or a feature that is not configured) | 404 | `-32601` |
| 11a | Caller lacks a scope the called tool declares (`tools/call` only, after `tool_filter`; see [Tool Scopes](auth.md#tool-scopes)) | 403 | `-32000`, `data.requiredScopes`, with `WWW-Authenticate: Bearer error="insufficient_scope"` |
| 12 | Tool needs a client capability that `clientCapabilities` did not declare (raised by `ctx.sample()` / `ctx.elicit()` / `ctx.elicit_url()`, or a `tasks/*` call or `required`-task tool call without the tasks extension declared) | 400 if no SSE frame has been sent yet, otherwise carried in the SSE stream | `-32021`, `data.requiredCapabilities` (`{"elicitation": {"form": {}}}` for `ctx.elicit()` when the client declared only `url`; `{"elicitation": {"url": {}}}` for `ctx.elicit_url()` without `url`) |
| 13 | Any other JSON-RPC error (unknown tool name `-32602`, invalid params except `subscriptions/listen` params (HTTP 400), a `ToolError` from a resource handler, resource provider, prompt, or completion handler (`-32603` with the message kept and `data.details` when `details` is set), internal error) | 200 | as raised |

Every error response in this table is a JSON-RPC envelope echoing the request `id`.

## Stateless Results

- Every result carries `resultType: "complete"` unless the handler already set a `resultType`.
- `server/discover`, `tools/list`, `prompts/list`, `resources/list`, `resources/templates/list`, and `resources/read` results also carry `ttlMs: 0` and `cacheScope: "private"` unless already set. These values are fixed; there is no configuration option.
- `tools/list` returns tools in registration order.
- A missing resource returns `-32602` with `data: {"uri": "<uri>"}` (all protocol versions).

## server/discover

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

`capabilities` lists `tools` and `logging` always, plus `resources`, `prompts`, and `completions` when those features are configured. When `sessions=SessionConfig(store=...)` is set, `tools` and `prompts` also carry `listChanged: true`, and `resources` carries `subscribe: true` and `listChanged: true` (on `2026-07-28`, `subscribe` means resource subscriptions through `subscriptions/listen` `resourceSubscriptions`; `resources/subscribe` itself is not routable); the example above shows the shape without a store. The same table decides which methods are routable. The server info is the default name/version merged with the router's `server_info`.

## subscriptions/listen

Available on `2026-07-28` only when a session store is configured (otherwise `-32601`). The POST must send `Accept: text/event-stream` (otherwise HTTP 400, `-32600`) and `params.notifications`, an object with these optional keys:

| Key | Type | Effect |
|-----|------|--------|
| `toolsListChanged` | `bool` | Deliver `notifications/tools/list_changed` |
| `promptsListChanged` | `bool` | Deliver `notifications/prompts/list_changed` (honored only when prompts are offered) |
| `resourcesListChanged` | `bool` | Deliver `notifications/resources/list_changed` |
| `resourceSubscriptions` | `list[str]` | Deliver `notifications/resources/updated` for these URIs (at most 100; honored only when resources are offered) |
| `taskIds` | `list[str]` | Tasks extension only: deliver `notifications/tasks` for these task ids (at most 100). Only the caller's unexpired tasks in the task store are agreed; unknown, foreign, and expired ids are silently omitted |

**Errors:**

| Condition | HTTP | Code |
|---|---|---|
| Invalid `notifications` params: `notifications` not an object, a list-changed flag not a boolean, `resourceSubscriptions` not an array of strings, more than 100 URIs, or a URI over 2,048 characters | 400 | `-32602` |
| Tasks extension enabled, and a `taskIds` key (even `[]`) from a client that did not declare the extension | 400 | `-32021` |
| `taskIds` is not an array of strings, or has more than 100 ids | 400 | `-32602` |
| Request `id` is neither a string nor an integer | 400 | `-32600` |
| Caller is over `SessionConfig.max_listen_streams_per_caller` open streams (listen, legacy GET store streams and callback-mode legacy GET streams share the count) | 429 | `-32000` |
| `_meta` `clientInfo` plus `clientCapabilities` exceed 16,384 bytes of compact JSON (checked before a stream slot is taken, so it returns 400 even for a caller at the stream cap) | 400 | `-32602` |
| The session store cannot create the listen session (for example `max_sessions` or `max_sessions_per_caller` of `InMemorySessionStore` or `RedisSessionStore`, reached; unlike the stream cap above, which returns 429) | 200 | `-32000` |

Without the tasks extension, `taskIds` is ignored like any unknown key.

**Stream behavior:**

- **Acknowledgement:** The first frame is `notifications/subscriptions/acknowledged`. Its `params.notifications` lists exactly what the server honors, and echoes `taskIds` only when at least one id was agreed.
- **Task frames:** After the acknowledgement, the stream sends one `notifications/tasks` snapshot per agreed task, then one per later status change.
- **Tagging:** Every frame carries `_meta["io.modelcontextprotocol/subscriptionId"]` equal to the request id.
- **Keepalive:** The stream sends `: keepalive` comments every 30 seconds, or every half store TTL when that is shorter. They also refresh the session TTL.
- **Store error:** A store error mid-stream ends it with a JSON-RPC error frame: the `MCPError`'s code and message, or `-32603` "Internal error" for any other exception (the exception text is logged, never sent).
- **Normal end:** The stream ends with a `complete` result when the router's shutdown event is set or the session expires.
- **Disconnect:** When the client disconnects, the stream just ends (no frame is sent) and the session is deleted.

Each stream creates a `2026-07-28` session in the store, owned by the caller, and deletes it when the stream ends. It appears in `SessionStore.list_sessions()` and is told apart from stateful sessions by `protocol_version`. The router waits on the session queue with `SessionStore.wait_for_messages()`; the bundled stores poll once a second, so delivery can lag a `notify_*` call by about one second.

## x-mcp-header Rules

A tool input property annotated with `x-mcp-header` is mirrored by the client into an `Mcp-Param-<Name>` request header. Declare it with `Annotated[str, Field(json_schema_extra={"x-mcp-header": "Region"})]` or on a field of an `input_schema` model. The router stores the property-to-header map on the tool definition.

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

`Mcp-Name` uses the same encoding, per the [Streamable HTTP Value Encoding](https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http#value-encoding) rules.

## Tasks Extension (io.modelcontextprotocol/tasks)

Enabled only by passing `tasks=TaskConfig()`, and only on stateless versions. `server/discover` lists `TASKS_EXTENSION` (`"io.modelcontextprotocol/tasks"`) under `capabilities.extensions` with value `{}`. It is never advertised as `capabilities.tasks`, and `initialize` never lists it. Listing the key in `extensions` raises `ValueError`. A client declares it with `_meta` `clientCapabilities.extensions` containing the key.

- **`task_support`:** see `MCPRouter.tool()`. `"required"` is enforced only by the client-declaration check (`-32021`). It does not force the handler to call `start_task()`; a handler that never calls it returns a plain result. On a legacy version the tool runs synchronously.
- **Misconfiguration:** `MCPRouter.tool` raises `ValueError` for a non-`"forbidden"` `task_support` without `tasks=TaskConfig()`.
- **`tools/list`:** emits `execution: {"taskSupport": value}` only on stateless versions, with tasks enabled, for values other than `"forbidden"`. With tasks disabled the output is unchanged.
- **`ToolContext.start_task()`:** `await ctx.start_task()` turns the call into a task and returns nothing. It is a no-op when unbound (tasks disabled, client did not declare, `"forbidden"` tool) or already called. The `tools/call` response is then `{resultType: "task", taskId, status: "working", createdAt, lastUpdatedAt, ttlMs}`. Code before the call re-runs on multi round-trip retries.
- **`tasks/get`** ([example](tasks.md#polling-example)): result `{resultType: "complete", taskId, status, createdAt, lastUpdatedAt, ttlMs}` plus `inputRequests` (`input_required`), `result` (`completed`), or `error` (`failed`: `code`, `message`, optional `data`). Timestamps are UTC ISO-8601 with milliseconds and a `Z` suffix.
- **`tasks/update`:** `params.inputResponses` (object). Result `{resultType: "complete"}`. Unknown or answered keys are ignored; no-op on a finished task. An answer that fails validation for its request is rejected with `-32602` and the task stays `input_required`.
- **`tasks/cancel`:** Result `{resultType: "complete"}`; no-op on a finished task.
- **Lifetime:** `ttlMs` is `3600000` (not configurable). A store treats a task as absent once `now >= expires_at`. An expired running task has its handler cancelled, and no `cancelled` notification is sent.
- **Storage:** Task records live in a `TaskStore` (default `InMemoryTaskStore`: process memory, lost on restart) and are bound to the creating caller.
- **Retention:** Each caller retains at most twice `TaskConfig.max_tasks_per_caller` records in total. A new task past that evicts the caller's oldest finished records first.
- **Shared store:** Only task state is in the store. With a shared custom store any worker can serve `tasks/get`, `tasks/update`, and `tasks/cancel`. The worker running the handler picks up a cancellation or stored answer within about 1 s. The running handler and pending input stay in that worker.
- **`notifications/tasks`:** A `subscriptions/listen` stream that agreed `taskIds` receives frames whose `params` equal the `tasks/get` result without `resultType`. It gets one per status change, including `input_required` and terminal states. Pushes need `SessionConfig(store=...)` and are best effort at shutdown.
- **Push delivery:** The worker running the handler pushes the changes it writes, plus the remote cancels and answers its watcher picks up (within about 1 s). A worker that serves `tasks/update` or `tasks/cancel` also pushes its own writes to its own streams. Frame order, not `lastUpdatedAt`, is authoritative.

| Condition | HTTP | Code |
|---|---|---|
| `tasks/get`, `tasks/update`, `tasks/cancel` when the extension is not enabled (on legacy versions the methods are not routable at all) | 404 on stateless versions | `-32601` |
| `tasks/result`, `tasks/list` | 404 | `-32601` |
| `Mcp-Name` missing or different from `taskId` after decoding a `=?base64?…?=` value (checked before routing and the declaration check) | 400 | `-32020` |
| Client did not declare the extension (any `tasks/*`, or `tools/call` of a `"required"` tool) | 400 | `-32021`, `data.requiredCapabilities` is `{"extensions": {"io.modelcontextprotocol/tasks": {}}}` |
| `taskId` missing, not a string, or empty; `inputResponses` not an object | 200 | `-32602` |
| Unknown, expired, or another caller's task | 200 | `-32602` "Unknown task" |

A task failure appears inside `tasks/get` as `error`: `MCPError` from the handler keeps its code, message, and data; any other exception from the handler becomes `-32603` "Tool execution failed". `ToolError`, invalid arguments, non-strict-JSON results, and a returned `ToolResponse` with `is_error=True` complete the task with `result.isError` true.

## Error Codes

Standard JSON-RPC codes plus the codes this library defines:

| Code | Meaning | Where it is raised |
|------|---------|--------------------|
| `-32700` | Parse error (invalid JSON) | Any request |
| `-32600` | Invalid request | Any request; a POST body over `max_body_bytes` (HTTP 413, `id` null) |
| `-32601` | Method not found | Unknown or unroutable method; a `ToolContext` operation that is unavailable in the request mode |
| `-32602` | Invalid params | `clientInfo` plus `capabilities` over 16,384 bytes on `initialize`, `subscriptions/listen` params (HTTP 400), unknown tool, invalid arguments on versions before `2025-11-25`, bad cursor, bad `requestState`, unknown task, non-object `params` (including `null`) on a legacy request; a legacy notification (no `id` member) with such params gets 202 and no body |
| `-32603` | Internal error | Unexpected handler or store failure; a `ToolError` from a resource handler, resource provider, prompt, or completion handler, which keeps its message and carries `data.details` when `details` is set (raise `MCPError(INVALID_PARAMS, ...)` for an unknown resource instead) |
| `-32000` | Limit reached, or Origin not allowed | Too many active tasks (`ctx.start_task()`), too many listen streams (HTTP 429; a legacy `GET /mcp` over the same limit returns 429 with `too_many_streams`, not a JSON-RPC error), or too many sessions (`max_sessions` or `max_sessions_per_caller` of `InMemorySessionStore` or `RedisSessionStore`; HTTP 200, on `initialize` and on `subscriptions/listen`); a disallowed `Origin` header on any request, with `id` null (HTTP 403, see [Origin Validation](auth.md#origin-validation)); a caller missing a scope the called tool declares (HTTP 403, `data.requiredScopes`, `WWW-Authenticate` with `error="insufficient_scope"`, see [Tool Scopes](auth.md#tool-scopes)) |
| `-32020` | Header mismatch | A `2026-07-28` routing header is missing or disagrees with the body (HTTP 400) |
| `-32021` | Missing client capability | The client did not declare a capability the call needs; see `data.requiredCapabilities` (HTTP 400 before any SSE frame) |
| `-32022` | Unsupported protocol version | A stateless version the server does not speak; see `data.supported` and `data.requested` (HTTP 400) |

Legacy versions answer every JSON-RPC error with HTTP 200, with these exceptions on every version:

- **403:** a disallowed Origin (see [Origin Validation](auth.md#origin-validation)), or a `tools/call` of a scoped tool by a caller without its scopes, `insufficient_scope` (see [Tool Scopes](auth.md#tool-scopes)).
- **401:** an authentication failure. Without `auth=`, that includes every request that is not a direct loopback request (see [Authentication](auth.md#auth-validator)).
- **413:** a body over `max_body_bytes`.

The handler checks Origin (403), then authentication (401), then the body size (413). An `AuthConfig.validator` exception is not a JSON-RPC error: FastAPI renders it (see [Using fastapi-oauth-server](auth.md#using-fastapi-oauth-server)). The order of `2026-07-28` checks is under [Stateless request validation and errors](#stateless-request-validation-and-errors). All HTTP statuses are summarized in [HTTP Status Codes](router.md#http-status-codes).
