# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- **`TASKS_EXTENSION`:** The identifier of the tasks extension (`"io.modelcontextprotocol/tasks"`) is exported from the top-level package; use it as the `extensions` key instead of the raw string. ([#55](https://github.com/rcrsr/fastapi-mcp-router/pull/55))
- **Python 3.15:** Python 3.15 is supported and tested in CI. ([#46](https://github.com/rcrsr/fastapi-mcp-router/pull/46))
- **URL-mode elicitation:** `ToolContext.elicit_url(message, url, *, key=None)` asks the client to send the user to a URL on `2026-07-28` requests, through the same multi round-trip flow as `elicit()`. It returns `{"action": ...}` without `content`; `accept` means consent, not completion. It raises `-32601` outside a `2026-07-28` request. ([#43](https://github.com/rcrsr/fastapi-mcp-router/pull/43))
- **Tasks extension (`io.modelcontextprotocol/tasks`):** Tools opt in with `task_support`, and `ctx.start_task()` returns a task that clients manage with `tasks/get`, `tasks/update`, and `tasks/cancel`. Clients can push-subscribe to task status through `subscriptions/listen` `taskIds`. Nine of the ten `tasks-*` conformance scenarios pass; `tasks-status-notifications` is skipped by the harness. Each caller holds at most `TaskConfig.max_per_caller` (default 100) active tasks, expired tasks are treated as absent by the task store and cancelled by a per-task watcher, and `MCPRouter.shutdown()` cancels running task handlers. Each caller also retains at most twice `TaskConfig.max_per_caller` task records (oldest finished records are evicted first), a full `taskIds` notification feed sheds old non-terminal updates so terminal ones survive, and task logs carry a hashed tag instead of the task id. ([#42](https://github.com/rcrsr/fastapi-mcp-router/pull/42))
- **`MCPRouter.tool` `output_schema`, `title`, and `icons`:** The router-level decorator accepts the same `output_schema`, `title`, and `icons` options as `MCPToolRegistry.tool`. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **`extensions` capability:** `create_mcp_router()` and `MCPRouter` accept `extensions`, a mapping of extension identifier to a settings dict, advertised as `capabilities.extensions` in `initialize` and `server/discover`. Invalid values raise `ValueError`. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **Inbound trace context on `tools/call`:** When `opentelemetry-api` is installed and telemetry is enabled, `traceparent` and `tracestate` in `params._meta` become the parent context of the `tools/call` span. These values are client-controlled and trusted by default; `TelemetryConfig(extract_trace_context=False)` ignores them, and `baggage` is extracted only with `TelemetryConfig(extract_baggage=True)`. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **`subscriptions/listen`:** On `2026-07-28` requests with a `session_store`, `subscriptions/listen` opens a long-lived SSE stream. The request's `notifications` filter takes `toolsListChanged`, `promptsListChanged`, `resourcesListChanged` (booleans), and `resourceSubscriptions` (an array of URIs, at most 100). With the tasks extension enabled it also accepts `taskIds` (at most 100) and pushes `notifications/tasks` for those tasks. The stream first sends `notifications/subscriptions/acknowledged` listing what the server honors, then relays matching notifications, each tagged with `_meta["io.modelcontextprotocol/subscriptionId"]` set to the request id. It ends with a `complete` result when the server shuts down. ([#40](https://github.com/rcrsr/fastapi-mcp-router/pull/40))
- **`StatelessConfig.max_listen_streams_per_caller`:** `StatelessConfig.max_listen_streams_per_caller` (default 10, `None` for unlimited), passed as `stateless=` to `create_mcp_router()` and `MCPRouter`, caps concurrently open `subscriptions/listen` streams per caller; over the limit the request returns `-32000` at HTTP 429. The count is per process. ([#40](https://github.com/rcrsr/fastapi-mcp-router/pull/40))
- **`MCPRouter` `completion_handler`:** `MCPRouter` accepts `completion_handler`, forwarded to `create_mcp_router()`, to serve `completion/complete`. ([#40](https://github.com/rcrsr/fastapi-mcp-router/pull/40))
- **Multi round-trip requests (MRTR, SEP-2322):** On `2026-07-28` requests, `ToolContext.sample()`, `elicit()`, and the new `list_roots()` return an `input_required` result with `inputRequests` and a signed `requestState` when the client has not answered; the client retries with `inputResponses` and the handler re-runs. Calls batch under `asyncio.gather`, take an optional `key=`, and are available to `tools/call` and `prompts/get` (prompts can declare a `ctx: ToolContext` parameter). `StatelessConfig.request_state_secret` (at least 32 bytes; random per router when omitted, so set it for multi-worker and Lambda deployments) signs `requestState`, and `StatelessConfig.request_state_ttl_seconds` sets the token lifetime (default 300); pass the config as `stateless=` to `create_mcp_router()` or `MCPRouter`. Answers are bound to the request they answered, and `requestState` is capped at 64 KiB. ([#38](https://github.com/rcrsr/fastapi-mcp-router/pull/38))
- **Stateless 2026-07-28 core:** Requests naming `2026-07-28` or later are served without `initialize` or `Mcp-Session-Id`. Per-request `_meta` (protocol version, client capabilities, `logLevel`) and the `Mcp-Method`, `Mcp-Name`, and `Mcp-Param-*` headers are validated before dispatch (HTTP 400 with `-32020`, `-32602`, or `-32022`; HTTP 404 for unroutable methods). Adds mandatory `server/discover`, `resultType` on every result (plus `ttlMs` and `cacheScope` on list, read, and discover results), GET/DELETE answered with 405, and `x-mcp-header` custom headers validated at tool registration. `ToolContext` binds progress and log to the POST's own SSE stream, raises `-32021` for undeclared capabilities, and cancels the tool when the client disconnects after the first progress or log frame. ([#34](https://github.com/rcrsr/fastapi-mcp-router/pull/34))
- **`EmbeddedResource` content block:** Tools can return `EmbeddedResource` (a `resource` content block carrying inline `text` or `blob` contents), exported from the top-level package. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **`ToolContext`:** A single injectable per-request handle exposing `report_progress()`, `log()`, `sample()`, and `elicit()`. Declare a `ctx: ToolContext` parameter on a tool; it is excluded from the generated schema. `ProgressCallback` and `SamplingManager` injection keep working. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Per-request SSE stream delivery:** For `tools/call` POSTs with `Accept: text/event-stream` and a configured session store, progress, log, sampling, and elicitation messages are sent on the POST's own SSE stream before the final response. JSON-mode POSTs still use the session message queue. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **`TaskStore`, `InMemoryTaskStore`, `TaskRecord`, and `TaskConfig.store`:** Task records now live in a pluggable `TaskStore` (abstract `create`, `get`, `update`, with compare-and-set on `TaskRecord.revision`). `TaskConfig.store` (default `InMemoryTaskStore`), passed as `tasks=` to `create_mcp_router()` and `MCPRouter`, selects the store; `tasks=` requires the tasks extension in `extensions`, otherwise `ValueError`. Only task state is shared: the running handler and `notifications/tasks` stay per process. ([#45](https://github.com/rcrsr/fastapi-mcp-router/pull/45))

### Changed

- **BREAKING: `MCPRouter.tool` rejects `task_support` without the tasks extension:** `MCPRouter.tool` raises `ValueError` when `task_support` is not `"forbidden"` and `TASKS_EXTENSION` is not in `extensions`. Migration (pre-1.0): add `TASKS_EXTENSION` to `extensions`, or use `task_support="forbidden"`. `create_mcp_router` instead logs one warning per tool per router, at construction for tools already registered and on the first `tools/call` for tools registered later. ([#55](https://github.com/rcrsr/fastapi-mcp-router/pull/55))
- **OpenTelemetry floor:** The `otel` extra requires `opentelemetry-api>=1.16`; releases 1.0 to 1.15 import `pkg_resources`. ([#46](https://github.com/rcrsr/fastapi-mcp-router/pull/46))
- **Dev tests use httpx2:** The test suite runs on `httpx2` instead of httpx. ([#46](https://github.com/rcrsr/fastapi-mcp-router/pull/46))
- **Cross-worker `tasks/update`/`tasks/cancel`:** Any worker sharing the `TaskStore` serves them without sticky routing. Each running task's worker now reads the task record from the `TaskStore` about once per second, so size custom or Redis stores for that load. ([#57](https://github.com/rcrsr/fastapi-mcp-router/pull/57))
- **Subscriber idle ticks no longer close SSE streams:** A legacy SSE `event_subscriber` that stays idle for a few ticks now keeps its generator and delivers later events; previously the first idle timeout cancelled it and the stream closed. Both streams poll at the same tick. ([#45](https://github.com/rcrsr/fastapi-mcp-router/pull/45))
- **Task store hardening:** **Breaking for custom stores:** `TaskStore.create` must raise the new exported `TaskExistsError` for a duplicate id; a plain `ValueError` is now treated as a possibly partial write and cancels the record (previously any `ValueError` was re-raised untouched); `TaskStatus` is exported. `InMemoryTaskStore` scans only the owner's records, drops empty per-owner buckets, and purges expired records through an expiry heap. Shutdown cancels all runners before recording terminal writes, watcher and input-cleanup errors are logged instead of replacing cancellation, runners and input waits are cancelled on their own event loop, and error messages no longer embed task ids. A one-time warning is logged when a task is created for an anonymous caller. ([#45](https://github.com/rcrsr/fastapi-mcp-router/pull/45))
- **`outputSchema` and `structuredContent` omitted on `2025-03-26`:** Neither is emitted on `2025-03-26`, including requests with no session and no version header; a tool with `output_schema` still returns its result as text content. ([#44](https://github.com/rcrsr/fastapi-mcp-router/issues/44))
- **Stateless form elicitation checks the declared mode:** `ctx.elicit()` on a `2026-07-28` request now raises `-32021` with `{"elicitation": {"form": {}}}` when the client declared only `url`. ([#43](https://github.com/rcrsr/fastapi-mcp-router/pull/43))
- **Unknown tool returns `-32602`:** `tools/call` for an unknown tool now returns `-32602` (was `-32601`). Tools excluded by `tool_filter` match. The HTTP status is unchanged. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **NaN and non-JSON results are `isError`:** NaN and other non-JSON results from any tool produce an `isError` result. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **Argument validation for generated-schema tools:** Tools without an explicit `input_schema` have arguments validated and coerced against the function signature. On `2025-11-25` and later, invalid arguments return an `isError` result instead of a `-32602` protocol error. Validation uses Pydantic lax mode (`True` is accepted for an `int`, `"yes"` for a `bool`), and error text lists at most 10 problems, each cut to 200 characters. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **Handlers receive validated types:** For generated-schema tools, handlers now receive validated values (`BaseModel` instances, `Enum` members, tuples) instead of the raw dicts, strings, and lists from the request. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **`structuredContent` may be any JSON value on 2026-07-28 and later:** A tool's `output_schema` and structured result are no longer limited to objects on `2026-07-28`+. Earlier specs require objects, so on older versions an `outputSchema` whose top-level `type` is not `object` is omitted from `tools/list` (a schema without `type` is kept) and a non-object result returns text content only. Output schemas are not generated from return annotations; a supplied `output_schema` (including `$defs` and `$ref`) passes through unchanged. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **Capabilities advertise notifications with a session store:** With a `session_store`, `server/discover` advertises `listChanged` on tools, prompts, and resources, and `subscribe` on resources. `initialize` is unchanged. ([#40](https://github.com/rcrsr/fastapi-mcp-router/pull/40))
- **`notify_*` reach listen streams:** `notify_tools_list_changed()`, `notify_resources_list_changed()`, `notify_prompts_list_changed()`, and `notify_resource_updated(uri)` also reach `subscriptions/listen` streams whose filter selected them. ([#40](https://github.com/rcrsr/fastapi-mcp-router/pull/40))
- **Listen streams register a session:** Each listen stream creates an internal `2026-07-28` session in the session store, owned by the caller and deleted when the stream ends. It appears in `list_sessions()`; tell it apart by `protocol_version`. ([#40](https://github.com/rcrsr/fastapi-mcp-router/pull/40))
- **Stateless sampling and elicitation now answer through MRTR:** On `2026-07-28` requests with the capability declared, `ctx.sample()` and `ctx.elicit()` return an input-required result instead of raising `-32601`. Unbound `ctx.list_roots()` raises `-32601`. ([#38](https://github.com/rcrsr/fastapi-mcp-router/pull/38))
- **Non-object elicitation replies rejected:** On the session path, a client reply to `elicitation/create` whose `result` is not a JSON object now makes the waiting `ctx.elicit()` raise `MCPError` `-32602` "Elicitation response must be an object", instead of being read as `{}` and resolved as `cancel`. The reply POST still returns 202. Sampling replies are unchanged. ([#38](https://github.com/rcrsr/fastapi-mcp-router/pull/38))
- **Versions at or above 2026-07-28 are no longer clamped:** A `MCP-Protocol-Version` header of `2026-07-28` or later is served on the stateless path, and an unsupported one is rejected with `-32022` instead of being clamped down to `2025-11-25`. 2025 versions behave as before. ([#34](https://github.com/rcrsr/fastapi-mcp-router/pull/34))
- **Resource not-found errors carry `data.uri`:** The `-32602` error for an unknown or unreadable resource now includes `data: {"uri": ...}`. ([#34](https://github.com/rcrsr/fastapi-mcp-router/pull/34))
- **Progress requires a `progressToken`:** Progress notifications are sent only when the client supplies a `progressToken`, accepted only as a string or integer. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Cancellation keyed on request id:** `notifications/cancelled` is matched on the request id within the session. A cancel for a request that is not in flight is ignored (no pre-cancel), and ids must be a string or integer. A JSON-mode call cancelled this way returns 202. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Content-shaped dict results become content blocks:** A tool result that is a dict whose `type` is `text`, `image`, `audio`, `resource_link`, or `resource` (or a list containing only such dicts and content models) is now emitted as content blocks. Only dicts that validate as a content block with no extra keys (the spec-defined `annotations` and `_meta` keys are allowed and round-trip) are converted; any other dict or list, including plain data that reuses one of those `type` values, is still serialized as JSON text. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Content models gain `annotations` and `_meta`:** `TextContent`, `ImageContent`, `AudioContent`, `ResourceLinkContent`, and `EmbeddedResource` have optional `annotations` and `meta` (wire key `_meta`) fields. Wire output is unchanged when they are unset, but a direct `model_dump()` now includes them as `None` unless you pass `exclude_none=True, by_alias=True`. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Stricter request validation:** A request with an id but a missing or non-string method returns -32600 (was -32601). Unknown notifications return 202 before session validation. Client replies are matched only to the session that issued the request, and replies now pass the protocol-version check. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Elicitation and client error handling:** An elicitation `action` must be `accept`, `decline`, or `cancel`, and `accept` with required fields needs `content`. Client error messages are sanitized and truncated. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Streaming delivery fallback and message validation:** Streaming notifications fall back to the session queue after a 30 s send timeout. Unserializable or NaN tool messages are rejected at send. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **`SamplingManager` omits null params:** Optional sampling parameters that are `None` are no longer sent in `sampling/createMessage` requests. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **BREAKING: 404 for terminated or unknown sessions:** Requests carrying an `Mcp-Session-Id` for a session that was terminated, expired, or never existed now return HTTP 404 instead of 410. This is a client-visible status change; clients should treat 404 as the signal to send a fresh `initialize`. ([#32](https://github.com/rcrsr/fastapi-mcp-router/pull/32))
- **BREAKING: Static resources and templates listed separately:** `ResourceRegistry.list_resources()` now returns only function-based resources with static URIs (plus provider resources), and `list_templates()` returns only handlers whose URI contains `{param}` placeholders. Previously templated handlers appeared in both lists, with the raw template as a `uri` in `list_resources()`. This changes the public return values of both methods. ([#32](https://github.com/rcrsr/fastapi-mcp-router/pull/32))
- **BREAKING: Invalid resource URI templates rejected at registration:** Decorator URIs (`@registry.resource` / `@mcp.resource`) containing anything other than simple `{name}` placeholders (e.g. `{+path}`, `{?q}`, `{a,b}`) now raise `ValueError` at registration, instead of being listed as a concrete resource with an invalid URI that could never be read. ([#32](https://github.com/rcrsr/fastapi-mcp-router/pull/32))
- **BREAKING: `resources/list` no longer returns `resourceTemplates`:** The result now carries only `resources` and `nextCursor`, matching the MCP `ListResourcesResult` schema. Clients fetch templates via `resources/templates/list`. ([#32](https://github.com/rcrsr/fastapi-mcp-router/pull/32))
- **BREAKING: telemetry switch replaced by `TelemetryConfig`:** The telemetry on/off keyword argument of `create_mcp_router()` and `MCPRouter` is removed, with no deprecation shim; see the table below. The stateless (MRTR and listen), telemetry trace-context, and tasks settings added in this release are configured through `StatelessConfig`, `TelemetryConfig`, and `TaskConfig`, exported from the top-level package and passed as `stateless=`, `telemetry=`, and `tasks=`; per-field validation raises `ValueError` when the config object is constructed, and cross-setting checks raise when the router is built. `TelemetryConfig(extract_baggage=True)` with `extract_trace_context=False` or `enabled=False` raises `ValueError`. Passing `tasks=` without the `TASKS_EXTENSION` key in `extensions` raises `ValueError`. An explicitly set `StatelessConfig.max_listen_streams_per_caller` (any value) without `session_store` raises `ValueError` from `create_mcp_router()` and `MCPRouter`, because `subscriptions/listen` needs a session store. ([#56](https://github.com/rcrsr/fastapi-mcp-router/pull/56))

  | Old | New |
  |-----|-----|
  | `enable_telemetry=` | `telemetry=TelemetryConfig(enabled=...)` |

- **BREAKING: `sampling_enabled=True` requires `session_store`:** It previously required `stateful=True`; without a `session_store` it raises `ValueError`. ([#54](https://github.com/rcrsr/fastapi-mcp-router/pull/54))
- **BREAKING: `create_mcp_router()` options after `registry` are keyword-only:** Positional arguments after `registry` now raise `TypeError`. ([#54](https://github.com/rcrsr/fastapi-mcp-router/pull/54))
- **Dependency sweep:** Bumped dev pins (httpx 0.29.0, pytest 9.2.0, pytest-asyncio 1.5.0, ruff 0.17.6, ty 0.0.115, uvicorn 0.55.0, lefthook 2.2.4, build 1.6.1) and SHA-pinned GitHub Actions (setup-uv v10.4.0, setup-python v7.1.0, setup-node v7.1.0, upload-artifact v7.0.2, pypi-publish v1.14.3). Runtime floors unchanged; verified against fastapi 0.165.0 and pydantic 2.14.4. ([#23](https://github.com/rcrsr/fastapi-mcp-router/pull/23))
- **BREAKING: `TaskConfig.max_per_caller` is counted per task store:** The cap is enforced by the `TaskStore`, so it is per process with the default in-process store and shared by every router using the same custom store. Retention is unchanged: at most twice the cap per caller, finished records evicted oldest first. ([#45](https://github.com/rcrsr/fastapi-mcp-router/pull/45))
- **BREAKING: expired tasks no longer send `cancelled`:** A task that reaches the end of its lifetime while running is dropped from the store and its handler cancelled, but no `notifications/tasks` `cancelled` update is sent for it. ([#45](https://github.com/rcrsr/fastapi-mcp-router/pull/45))
- **Docstring and print() lint:** Ruff now enforces Google-style docstrings and bans `print()` calls in the package. ([#53](https://github.com/rcrsr/fastapi-mcp-router/pull/53))
- **Conformance tripwire:** The conformance run fails when `tasks-status-notifications` stops being skipped. ([#58](https://github.com/rcrsr/fastapi-mcp-router/pull/58))
- **Mechanical code-quality checks:** CI enforces import boundaries, function complexity, module length, and a `typing.Any` ban in package code. ([#59](https://github.com/rcrsr/fastapi-mcp-router/pull/59))
- **`AuthValidator` result type:** Validator results are typed `object` instead of `Any`; indexing them needs a cast. ([#59](https://github.com/rcrsr/fastapi-mcp-router/pull/59))
- **`mcp.tool.name` span attribute:** A `tools/call` whose `name` is not a string or number now records an empty `mcp.tool.name` span attribute. ([#59](https://github.com/rcrsr/fastapi-mcp-router/pull/59))

### Fixed

- **Caller-owned `shutdown_event` cancels tasks:** Setting a `shutdown_event` you passed in now cancels running task handlers on any event loop. ([#44](https://github.com/rcrsr/fastapi-mcp-router/issues/44))
- **Tasks deployment caveat in the README:** The README now states that the default in-process task store needs sticky routing for `tasks/*` and loses tasks on restart, and points to `TaskConfig(store=...)` for a shared store. ([#44](https://github.com/rcrsr/fastapi-mcp-router/issues/44))
- **Interrupted task creation:** When task creation is interrupted (the caller cancelled, or the store raised during `create`), the supervisor now marks the record `cancelled` instead of leaving a `working` record that holds a `TaskConfig.max_per_caller` slot until expiry. The `TaskStore.create` contract now requires that a cancelled `create` leave the record either visible to a subsequent `get` or never stored. ([#44](https://github.com/rcrsr/fastapi-mcp-router/issues/44))
- **Generator tools with `output_schema`:** Generator tools now honor `output_schema`, returning the collected items as `structuredContent`. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **Non-serializable tool results:** Any tool result that is not JSON-serializable, including from stateful generators and SSE streams, now produces an `isError` result instead of an internal error. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **`TypeError` inside a tool body:** A `TypeError` raised inside a tool body is an internal error (`-32603`), not invalid arguments. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **`$defs` kept in input schemas:** Generated tool input schemas keep their `$defs` so `$ref` references resolve. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **Session ownership and authenticated DELETE:** DELETE on the MCP endpoint without valid credentials now returns 401. POST, GET, or DELETE with a session ID started by a different caller now returns 404 (same as an unknown session). A client that refreshes its bearer token mid-session without a validator-set `connection_id` gets 404 and must re-initialize. Custom session stores must persist `Session.owner` in `update()`; `initialize` fails with `-32603` if the owner does not round-trip. Callback sessions (`session_getter`/`session_creator`) are bound through the new `McpSessionData.owner`, which callbacks must persist. Client replies from a non-owner are ignored for both `session_store` and callback sessions. Caller identities are now namespaced (`oauth:`, `conn:`). Sessions stored before upgrade have no owner and stay unbound until they expire. ([#37](https://github.com/rcrsr/fastapi-mcp-router/pull/37))
- **`tool_filter` enforced on `tools/call`:** A tool excluded by `tool_filter` can no longer be called. It is rejected like an unknown tool, and an excluded tool with `x-mcp-header` mappings now returns HTTP 200 with `-32602` instead of HTTP 400 with `-32020`. ([#37](https://github.com/rcrsr/fastapi-mcp-router/pull/37))
- **Optional injection annotations:** `ToolContext | None` and `SamplingManager | None` annotations are recognized for injection and excluded from the schema. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **202 for responses and notifications:** POSTed client responses and notifications return HTTP 202 with an empty body. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Elicitation enum validation:** Elicitation results are validated against enum constraints, with booleans and numbers kept distinct (`true` never matches `1`). ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Deterministic stream closure on disconnect:** Per-request SSE streams close deterministically when the client disconnects. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Client-error defaults:** Client error replies to server-initiated requests use correct defaults. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Client error replies matched to requests:** A JSON-RPC error reply from the client to a server-initiated sampling or elicitation request is matched to the waiting request and raised as `MCPError` inside the tool, instead of being ignored until timeout. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **`progressToken` keeps its type:** An explicit `progressToken` is echoed in progress notifications with its original JSON type (string or integer). ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Keepalive-only SSE streams no longer bind the shutdown event to the first loop:** A stream that only sent keepalives could bind a caller-supplied `shutdown_event` to the event loop of its first request. Such streams no longer do. ([#45](https://github.com/rcrsr/fastapi-mcp-router/pull/45))

### Removed

- **BREAKING: `stateful` removed from `create_mcp_router()` and `MCPRouter`:** Passing `session_store` selects stateful mode. Migration: delete `stateful=True` from the call. ([#54](https://github.com/rcrsr/fastapi-mcp-router/pull/54))
- **BREAKING: Client-to-server `elicitation/create` branch and `SamplingRequest`, `SamplingResponse`, `ElicitationRequest`, `ElicitationResponse`:** The inbound `elicitation/create` dispatch and these four types in `fastapi_mcp_router.types` are removed. Submodule imports of them break. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **BREAKING (submodule imports only):** `LogLevel`, `CompletionRef`, `CompletionArgument`, `CompletionResult` removed from `fastapi_mcp_router.types`. They were never exported or used; `completion/complete` handlers return plain dicts. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Conformance baseline entries:** Scenarios closed by the changes above are removed from `conformance/baseline.yml`. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))

## [0.4.0] - 2026-09-08

### Added

- **MCP conformance suite:** `conformance/` runs the official `@modelcontextprotocol/conformance` server scenarios (spec `2025-11-25` and `2025-06-18`) against a fixture app built from the public API, with a commented `baseline.yml` of known gaps. Wired into CI as the `conformance` job and into the `pre-push` hook. ([#14](https://github.com/rcrsr/fastapi-mcp-router/pull/14))
- **lefthook git hooks:** `lefthook.yml` gates commits on ruff lint and format for staged files plus a conventional commit-message prefix, and gates pushes on ty, pytest, and the conformance suite. Install with `uv run lefthook install`. ([#14](https://github.com/rcrsr/fastapi-mcp-router/pull/14))

- **MCP 2025-11-25 support:** Protocol revision `2025-11-25` is supported additively alongside `2025-06-18` and `2025-03-26`; clients negotiating an older revision see the same response shapes as 0.3.1, with the exception of pagination (see **Changed** below), which applies uniformly across all three negotiated revisions. ([#12](https://github.com/rcrsr/fastapi-mcp-router/pull/12))
- **Version-negotiation clamping:** An unrecognized `protocolVersion` is now clamped down to the newest supported revision instead of rejected. An unclampable version returns JSON-RPC `-32602` with `data.supported` and `data.requested` at HTTP 200, replacing the former HTTP 400 plain-error body. ([#12](https://github.com/rcrsr/fastapi-mcp-router/pull/12))
- **Cursor-based pagination:** `tools/list`, `resources/list`, `prompts/list`, and `resources/templates/list` accept an opaque `cursor` and return `nextCursor`, defaulting to 100 items per page. `encode_cursor` and `paginate` are exported for custom list handlers. ([#12](https://github.com/rcrsr/fastapi-mcp-router/pull/12))
- **`resources/templates/list` method:** URI templates are now served from their own paginated method, in addition to the existing inline `resourceTemplates` bundle on `resources/list`. ([#12](https://github.com/rcrsr/fastapi-mcp-router/pull/12))
- **Expanded `initialize` capabilities:** The capability block now advertises `tools.listChanged`, `resources.listChanged`, `resources.subscribe`, `prompts.listChanged`, and `logging` when a session store is configured and the corresponding registry is non-empty. Stateless servers keep the bare `0.3.1` capability shape. ([#12](https://github.com/rcrsr/fastapi-mcp-router/pull/12))
- **List-changed notifications:** `notify_tools_list_changed()`, `notify_resources_list_changed()`, `notify_prompts_list_changed()`, and `notify_resource_updated()` on `MCPRouter` fan out over SSE to subscribed sessions. `SessionStore` gains `list_sessions()` and `find_subscribers()` to support this. ([#12](https://github.com/rcrsr/fastapi-mcp-router/pull/12))
- **Typed content blocks:** `ImageContent`, `AudioContent`, and `ResourceLinkContent` join `TextContent` as exported tool-response types, emitted to clients on any supported protocol version — none of these are `2025-11-25`-only additions (image content dates to the first spec revision, audio to `2025-03-26`, and resource links to `2025-06-18`). ([#12](https://github.com/rcrsr/fastapi-mcp-router/pull/12))
- **Tool `title` and `ToolAnnotations`:** `@registry.tool()` accepts a human-readable `title` and typed annotations (`readOnlyHint`, `destructiveHint`, `idempotentHint`, `openWorldHint`). ([#12](https://github.com/rcrsr/fastapi-mcp-router/pull/12))
- **`Icon` on all four carriers:** The `@tool`, `@resource`, and `@prompt` decorators accept `icons=[{"src": ..., "mimeType": ...}]`, and resource templates carry them too. Icons are validated at registration time against an HTTPS/`data:` scheme allowlist and an image MIME allowlist, and SVG sources are scanned for executable content across raw, percent-encoded, and base64 representations. This is a best-effort blocklist, not a sanitizer — apply CSP `script-src 'none'` or DOMPurify when rendering icons in a browser. ([#12](https://github.com/rcrsr/fastapi-mcp-router/pull/12))
- **Release SOP:** Release procedures for version management, changelog, branching, and PyPI publishing. ([#13](https://github.com/rcrsr/fastapi-mcp-router/pull/13))

### Fixed

- **Prompt text content on the wire:** `prompts/get` now wraps a handler's `str` content as a `{"type": "text", "text": ...}` block as the spec requires, instead of forwarding a bare string that spec-strict clients rejected. Dict content blocks are forwarded unchanged. Surfaced by the `prompts-get-simple` conformance scenario. ([#14](https://github.com/rcrsr/fastapi-mcp-router/pull/14))

### Changed

- **BREAKING:** Pagination on `tools/list`, `resources/list`, `prompts/list`, and `resources/templates/list` caps each page at 100 items regardless of the negotiated protocol version. Existing 0.3.1 clients that negotiate `2025-03-26` or `2025-06-18` and don't send `cursor` now silently receive only the first 100 items instead of the full list, because those revisions predate `nextCursor`; such clients must be updated to follow `nextCursor` to retrieve items beyond the first page. ([#12](https://github.com/rcrsr/fastapi-mcp-router/pull/12))
- **BREAKING:** `ServerInfo.icons` entries passed to `create_mcp_router()` are now validated against the same `Icon` scheme/MIME allowlist as tool/resource/prompt icons (`https://` or `data:` sources; a 6-entry image MIME allowlist). Previously `ServerIcon` was an unvalidated `TypedDict` with no scheme or MIME restriction. A previously-accepted `http://` source or non-allowlisted MIME type now raises `-32602` on `initialize`. ([#12](https://github.com/rcrsr/fastapi-mcp-router/pull/12))
- **BREAKING:** `SessionStore` ABC adds two new required abstract methods, `list_sessions()` and `find_subscribers()`; downstream custom `SessionStore` implementations must implement both to remain instantiable. ([#12](https://github.com/rcrsr/fastapi-mcp-router/pull/12))
- **BREAKING:** Server-hosted `roots/list` handling is removed. The `roots_manager` parameter and its `RootsManager()` default are gone from `create_mcp_router()`, and `RootsManager` (`session.py`) and `Root` (`types.py`) no longer exist. A `roots/list` request now falls through to the generic unknown-method path and returns a JSON-RPC `-32601` error. Neither symbol was previously exported in `__all__`, so this affects only callers that passed `roots_manager=` directly.

  This removes functionality that was never spec-conformant: the MCP specification defines `roots/list` as a request the *server* sends to the *client* to discover the client's workspace roots — a client capability, not an inbound method a server handles. This library's server-hosted implementation inverted that direction. Roots itself is deprecated as of the `2026-07-28` MCP specification revision, with implementations encouraged to migrate toward passing directories or files via tool parameters, resource URIs, or server configuration instead. No server-side replacement is offered here — that is intentional, since a conformant client-hosted roots capability is outside this server library's scope.

  This ships as a `0.4.0` minor release rather than a major version because the project is still in SemVer's `0.x` initial-development phase, where the public API is explicitly unstable and a disclosed breaking change may ship in a minor release. ([#12](https://github.com/rcrsr/fastapi-mcp-router/pull/12))
- **Dependency and CI maintenance:** Lowered fastapi and pydantic minimums, added lowest-direct CI job, SHA-pinned GitHub Actions, and added a PR area labeler with a label taxonomy. ([#15](https://github.com/rcrsr/fastapi-mcp-router/pull/15))

## [0.3.1] - 2026-04-07

### Fixed

- SSE stream no longer terminates on transient Redis failures; `dequeue_messages()` errors are caught and retried on the next polling tick
- SSE stream yields `event: error` with JSON-RPC error payload before closing on unrecoverable failures, replacing silent connection drops
- `RedisSessionStore.dequeue_messages()` retries once with 0.5s backoff before raising `MCPError(-32603)`, reducing empty-poll windows on Upstash idle disconnects

## [0.3.0] - 2026-03-26

### Added

- `MCPRouter.shutdown()` method signals active SSE streams to close gracefully
- `shutdown_event` parameter on `create_mcp_router()` for direct factory usage
- SSE generators yield `: server-shutdown` comment before closing on shutdown
- Graceful shutdown test suite (4 tests covering both SSE code paths)

## [0.2.1] - 2026-03-03

### Changed

- Reduce cyclomatic complexity in router and registry modules, consolidate duplicated logic, and remove dead code paths across source and test suite

## [0.2.0] - 2026-03-02

### Changed

- `AuthValidator` now accepts `Any` return type; falsy values (None, False, 0, empty string/list) trigger HTTP 401 with `WWW-Authenticate: Bearer realm="mcp"`; truthy values stored at `request.state.auth_context` for handler access
- Resource handlers now support FastAPI `Depends()` parameters with dependency resolution and schema filtering; mirrors tool registry pattern for auth and DB injection in resource providers
- Stateful POST path collects async generator tool results into JSON array instead of background drainage; enables streaming tools over stateful connections
- `asyncio.iscoroutinefunction` replaced with `inspect.iscoroutinefunction` in registry.py and resources.py to eliminate Python 3.14 deprecation warnings
- `create_prm_router()` accepts keyword-only `mcp` parameter (MCPRouter instance) that derives resource URL and authorization_servers automatically; existing `oauth_resource_metadata` dict path preserved for backward compatibility
- `AuthValidator` type alias added to public `__init__.py` exports
- Test coverage expanded to 576 tests (32 new) with 90.66% coverage and 0 deprecation warnings

## [0.1.0] - 2026-03-01

Initial release.

### Added

- `MCPRouter` — `APIRouter` subclass with `@mcp.tool()`, `@mcp.resource()`, `@mcp.prompt()` decorators
- `create_mcp_router()` factory for external registry composition
- Full MCP 2025-06-18 protocol coverage (17 methods)
- Streamable HTTP transport (JSON and SSE responses via `Accept` header)
- Legacy SSE compatibility via `legacy_sse=True`
- `MCPToolRegistry` with auto-generated JSON schemas from function signatures
- FastAPI `Depends()`, `Request`, and `BackgroundTasks` injection in tool handlers
- `ToolFilter` callback for per-connection tool filtering
- `ResourceRegistry` with decorator and provider patterns
- `FileResourceProvider` with path traversal protection and 10 MB size limit
- `PromptRegistry` with auto-generated argument metadata
- Streaming tools via `AsyncGenerator` return type
- `ProgressCallback` injection for long-running tools
- `SessionStore` ABC with `InMemorySessionStore` and `RedisSessionStore`
- `SamplingManager` and `RootsManager` for server-to-client requests
- Resource subscriptions with per-session URI change tracking
- `auth_validator` callback for API key and Bearer token authentication
- `create_prm_router()` for OAuth 2.1 Protected Resource Metadata (RFC 9728)
- `MCPError` (protocol-level) and `ToolError` (LLM-visible) error separation
- Optional OpenTelemetry spans and counters via `fastapi-mcp-router[otel]`
- Stateless mode for AWS Lambda deployment via Mangum
- Documentation: quick start, narrative guide, API reference
