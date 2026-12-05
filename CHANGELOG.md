# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **BREAKING: session IDs in logs are tags:** Log messages no longer carry a session ID; they carry an 8-character tag, the first 8 hex characters of `sha256(session_id)`. Migration: to find the lines of one session, compute `hashlib.sha256(session_id.encode()).hexdigest()[:8]` and search for it. A low-entropy ID from `session_creator` can still be guessed from its tag. The DEBUG request-header log shows the `Mcp-Session-Id` header as its tag too. See [Logging](docs/operations.md#logging). ([#NN](https://github.com/rcrsr/fastapi-mcp-router/pull/NN))

### Fixed

- **Non-object request body:** A POST body that is valid JSON but not an object (a string, number, array or `null`) now gets `-32600` "Invalid Request: body must be a JSON object" with a null `id` at HTTP 200, instead of `-32603` "Internal error". JSON-RPC batches (arrays) stay unsupported. ([#NN](https://github.com/rcrsr/fastapi-mcp-router/pull/NN))

### Security

- **Log forging:** Client-controlled values (the JSON-RPC `method`, the tool name, `MCPError` messages, the `jsonrpc` version, protocol-version and `Last-Event-ID` headers, and other client values) are now logged as quoted reprs cut to 80 characters (the DEBUG request-body log formats the whole body as a repr, uncut, so a top-level JSON string body cannot forge a line either), so a newline in them can no longer write a forged log line. Exceptions logged without a traceback are formatted the same way; exceptions logged with a traceback (message and traceback) are not escaped; see [Logging](docs/operations.md#logging). ([#NN](https://github.com/rcrsr/fastapi-mcp-router/pull/NN))

## [0.6.0] - 2026-12-04

### Added

- **Session cap:** `InMemorySessionStore(max_sessions=...)` limits live sessions. A full store sweeps expired sessions (at most once per `min(1 s, ttl_seconds)`), then rejects `create()` with `-32000` ("Too many active sessions"). The default is 10,000 (`None` is unlimited). `max_sessions_per_caller=...` sets the per-caller limit (it defaults on; see the `max_sessions_per_caller` bullet under Changed), checked in `update()` when the router binds the owner during `initialize` and `subscriptions/listen`; it rejects with `-32000` ("Too many active sessions for this caller"), must be less than `max_sessions` (default 10,000) unless that is `None`, and is per process (`RedisSessionStore` counts across workers; see its bullet). The router now also calls `update()` after `create()` for anonymous `initialize`, which custom stores can observe. ([#66](https://github.com/rcrsr/fastapi-mcp-router/issues/66), [#69](https://github.com/rcrsr/fastapi-mcp-router/issues/69), [#68](https://github.com/rcrsr/fastapi-mcp-router/pull/68), [#70](https://github.com/rcrsr/fastapi-mcp-router/pull/70))
- **No-validator warning:** The router logs a warning once per process when it is built without an `auth_validator`, because it then accepts only direct loopback clients that send a non-empty `X-API-Key` or Bearer header, and a rejected remote or proxied request logs a second warning once. ([#68](https://github.com/rcrsr/fastapi-mcp-router/pull/68))
- **`max_body_bytes`:** `create_mcp_router()` and `MCPRouter` accept `max_body_bytes`, the largest POST body in bytes (default 4 MiB, `None` disables the limit). A larger body gets HTTP 413 with `-32600`; a bool, a non-int, or a non-positive value raises `ValueError`. ([#73](https://github.com/rcrsr/fastapi-mcp-router/pull/73))
- **`RedisSessionStore(max_sessions=...)`:** Caps live sessions in Redis (default 10,000, `None` is unlimited) through a sorted set at `mcp:session-index`, scored by each key's expiry time. `get()` and `update()` refresh the score whenever they refresh the key TTL; with `max_sessions` set, the score is written in the same pipeline as the `SET` and `EXPIRE`, so there is no extra round trip; `None` skips the index. `create()` rejects a new session with `-32000` ("Too many active sessions") at the cap. The cap is soft: concurrent creates can overshoot slightly. The cap needs the sorted-set commands `ZADD`, `ZCARD`, `ZREMRANGEBYSCORE`, and `ZREM` (see the `max_sessions` bullet under Changed). ([#73](https://github.com/rcrsr/fastapi-mcp-router/pull/73))
- **`RedisSessionStore(max_sessions_per_caller=...)`:** Limits live sessions per owner in Redis through a sorted set per owner at `mcp:session-owner:{sha256(owner)}` (`mcp:session-owner:anonymous` for an anonymous caller), scored by each key's expiry time. The first `update()` of a session binds it; a binding past the limit is removed and rejected with `-32000` ("Too many active sessions for this caller"), and later updates of a bound session are never refused. `get()` adds a session to its owner set, so sessions created before the limit existed are counted on first read, and `delete()` reads the session to find its owner and removes the owner entry before deleting the key (two extra round trips; a record whose owner cannot be read is still deleted). The limit is strict on standalone Redis (one `MULTI`/`EXEC` transaction) and soft on Redis Cluster. It needs `ZADD`, `ZCARD`, `ZREMRANGEBYSCORE`, and `ZREM` (see the `max_sessions_per_caller` bullet under Changed). ([#74](https://github.com/rcrsr/fastapi-mcp-router/pull/74))
- **`SessionStore.peek()`:** An abstract method that returns a session without refreshing its activity or TTL; `InMemorySessionStore` and `RedisSessionStore` implement it. ([#68](https://github.com/rcrsr/fastapi-mcp-router/pull/68))

### Changed

- **BREAKING: Origin validation:** A request whose `Origin` header (rejections are logged at INFO) is neither loopback (`localhost`, `127.0.0.1`, `[::1]`) nor listed in the new `allowed_origins` option gets HTTP 403 (`-32000`, `id` null) before the handler's 405 and authentication checks (route dependencies and Starlette's 405 for unregistered methods run earlier). Requests without `Origin` pass. Migration: pass `allowed_origins=[...]` for browser clients on other origins, or `"*"` when another layer validates `Origin`. ([#68](https://github.com/rcrsr/fastapi-mcp-router/pull/68))
- **BREAKING: custom `SessionStore` subclasses must implement `peek()`:** `SessionStore.peek(session_id)` is a new abstract method, so a subclass without it raises `TypeError` on instantiation. Migration: add `async def peek(self, session_id) -> Session | None` that does a read-only lookup (same expiry semantics as `get()`) without refreshing `last_activity` or the TTL. ([#68](https://github.com/rcrsr/fastapi-mcp-router/pull/68))
- **BREAKING: resource template placeholders match one path segment:** A `{name}` placeholder in a resource URI template no longer matches `/`. Two placeholders in one segment (for example `{a}{b}`) raise `ValueError` at registration, and `resources/read`, `resources/subscribe`, `resources/unsubscribe`, and `subscriptions/listen` `resourceSubscriptions` reject URIs longer than 2,048 characters with `-32602` (the URI is not echoed). A URI that used to match through slashes may now fall through to a provider prefix or return `-32602`. Migration: use one placeholder per segment, or a `ResourceProvider` for multi-segment values, and validate placeholder values in the handler. ([#72](https://github.com/rcrsr/fastapi-mcp-router/pull/72))
- **BREAKING: internal exception text no longer returned:** Unhandled exceptions in resource, prompt, generator-tool, and `RedisSessionStore` code now return fixed messages instead of the exception text; the text and traceback are logged server-side. Resource handlers return `-32603` with `Resource handler failed`, provider reads with `Resource read failed`, and provider listing with `Provider list_resources failed`. Prompt handlers return `-32603` with `Prompt handler failed`. A generator tool that raises returns an `isError` result with `Generator raised an exception`. `RedisSessionStore` returns `-32603` with `Redis error <operation>` (for example `Redis error creating session`). A tool result that is not JSON-serializable now returns the fixed message `Tool result is not JSON-serializable`; the detail is logged. Argument-validation messages (`Invalid arguments: ...`) are intentionally still returned so the client can correct its arguments. To show the client a message, raise `ToolError` (tools) or `MCPError` (resources and prompts). ([#72](https://github.com/rcrsr/fastapi-mcp-router/pull/72))
- **BREAKING: without an `auth_validator`, only loopback clients are accepted:** A router built without `auth_validator` now returns 401 unless the ASGI peer is a loopback address (`127.0.0.0/8`, `::1`, IPv4-mapped loopback, `localhost`, or `testclient`) and the request has none of `Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host`, `X-Forwarded-Proto`, `X-Real-IP`, `X-Client-IP`, `Via`, `CF-Connecting-IP`, or `True-Client-IP`. The credential header must still be non-empty. Migration: pass an `auth_validator` to serve remote clients; behind a gateway that already authenticates, pass a validator that returns `True`. ([#73](https://github.com/rcrsr/fastapi-mcp-router/pull/73))
- **BREAKING: `McpSessionData.owner` is derived:** `owner` is now a read-only property built from `oauth_client_id` and `connection_id` (`oauth:{id}`, else `conn:{id}`, else `None`), and the `owner=` constructor argument is removed. Migration: delete `owner=...` from `session_creator` and `session_getter` code, and persist and return `oauth_client_id` and `connection_id`. ([#73](https://github.com/rcrsr/fastapi-mcp-router/pull/73))
- **BREAKING: callback session creation fails closed:** When the session that `session_getter` returns after `session_creator` is not bound to the creating caller, the router refuses it and returns HTTP 500 (`internal_error`, "Failed to create session") instead of logging a warning. Migration: persist `oauth_client_id` and `connection_id` in `session_creator` and return them from `session_getter`. ([#73](https://github.com/rcrsr/fastapi-mcp-router/pull/73))
- **BREAKING: unbound sessions serve only anonymous callers:** A session with no owner is no longer usable by every caller; only an anonymous caller (no OAuth client id, connection id, Bearer token, or API key) can use it, and an authenticated caller gets 404. Migration: bind sessions to an identity, or call them without credentials from an `auth_validator` that accepts anonymous requests. ([#73](https://github.com/rcrsr/fastapi-mcp-router/pull/73))
- **BREAKING: POST body limit:** A POST body over 4 MiB now gets HTTP 413 with `-32600` (`id` null), after the Origin and authentication checks. Migration: pass `max_body_bytes=<larger>` or `max_body_bytes=None` to restore the previous behavior; raise the limit of any reverse proxy too. ([#73](https://github.com/rcrsr/fastapi-mcp-router/pull/73))
- **BREAKING: `clientInfo` and `capabilities` size cap:** `initialize` rejects `clientInfo` plus `capabilities`, and `subscriptions/listen` on `2026-07-28` rejects `_meta` `clientInfo` plus `clientCapabilities`, over 16,384 bytes of compact JSON with `-32602` at HTTP 200. The cap is fixed. Migration: send smaller client metadata. ([#73](https://github.com/rcrsr/fastapi-mcp-router/pull/73))
- **BREAKING: `max_sessions` defaults to 10,000:** `InMemorySessionStore` and `RedisSessionStore` now reject `create()` with `-32000` after 10,000 live sessions instead of growing without limit. Migration: pass `max_sessions=<larger>` or `max_sessions=None` for the previous behavior. `RedisSessionStore` enforces the cap with the sorted-set commands `ZADD`, `ZCARD`, `ZREMRANGEBYSCORE`, and `ZREM`; a Redis client or ACL user without them gets `-32603` ("Redis error creating session") on every `initialize`, and `-32603` on requests to existing sessions, until you allow those commands or pass `max_sessions=None`. `InMemorySessionStore` with `max_sessions_per_caller=N` and N >= `max_sessions` (10,000 by default) now raises `ValueError` at construction; pass a larger `max_sessions`, or `max_sessions=None`. ([#73](https://github.com/rcrsr/fastapi-mcp-router/pull/73))
- **BREAKING: `max_sessions_per_caller` defaults to `max(1, max_sessions // 10)`:** `InMemorySessionStore` and `RedisSessionStore` now reject a caller's session binding with `-32000` ("Too many active sessions for this caller") after 1,000 live sessions per owner with the default `max_sessions` (`None` when `max_sessions` is `None`). Anonymous callers share one bucket, and all users of one OAuth client share one limit, because the owner is `oauth:{id}`. `RedisSessionStore` keeps the per-owner sets in `mcp:session-owner:*` keys; a Redis ACL that restricts key patterns must allow `mcp:session-owner:*`, and the sorted-set commands must be allowed, or every request returns `-32603` until you allow them or pass `max_sessions=None` (the per-caller default then becomes `None`; an explicit `max_sessions_per_caller` must also be `None`). Migration: pass `max_sessions_per_caller=<larger>` or `max_sessions_per_caller=None` for the previous behavior. ([#74](https://github.com/rcrsr/fastapi-mcp-router/pull/74))
- **Test suite audit:** Removes 261 redundant test functions (1939 to 1727 collected tests) and fixes 9 that could not fail; coverage stays at 96.04%. ([#71](https://github.com/rcrsr/fastapi-mcp-router/pull/71))

### Security

- **ReDoS in resource URI templates:** A `{name}` placeholder now matches one path segment and URIs are capped at 2,048 characters, closing quadratic regex backtracking on crafted URIs. ([#72](https://github.com/rcrsr/fastapi-mcp-router/pull/72))
- **Internal exception text disclosure:** Resource, prompt, generator-tool, non-serializable-result, and `RedisSessionStore` errors no longer return exception text, which could carry hosts, credentials, or paths; it is logged server-side. Argument-validation messages are intentionally still returned. ([#72](https://github.com/rcrsr/fastapi-mcp-router/pull/72))
- **No request body size limit:** POST bodies are capped at 4 MiB by default, checked on `Content-Length` and while streaming, so a large body can no longer exhaust memory. Set `max_body_bytes` to change the cap. ([#73](https://github.com/rcrsr/fastapi-mcp-router/pull/73))
- **Session stores unbounded by default:** Both stores cap live sessions at 10,000, and `clientInfo` plus `capabilities` are capped at 16,384 bytes, so unauthenticated `initialize` floods can no longer grow memory or Redis without limit. ([#73](https://github.com/rcrsr/fastapi-mcp-router/pull/73))
- **Presence-only authentication without `auth_validator`:** Any non-empty `X-API-Key` or Bearer header no longer authenticates a remote client; only direct loopback clients are accepted until `auth_validator` is set. ([#73](https://github.com/rcrsr/fastapi-mcp-router/pull/73))
- **Callback sessions failed open without an owner:** A callback-created session that is not bound to its creator is now refused with HTTP 500, an unbound session serves only anonymous callers, and `McpSessionData.owner` is derived from the ids so it cannot be forgotten. ([#73](https://github.com/rcrsr/fastapi-mcp-router/pull/73))

### Fixed

- **Non-owner requests no longer refresh another caller's session:** GET, POST, DELETE, and client replies now look the session up with `peek()` and refresh it only after the owner check passes, so a different caller can no longer keep a session alive while receiving 404. ([#68](https://github.com/rcrsr/fastapi-mcp-router/pull/68))
- **Empty port in Origin:** An `Origin` or `allowed_origins` entry ending in `:` (for example `http://localhost:`) is now rejected as malformed instead of being treated as the default port, and the rejection log truncates the value. ([#68](https://github.com/rcrsr/fastapi-mcp-router/pull/68))
- **Open legacy stream keeps its session alive:** An open legacy GET stream now refreshes its session at least every `min(30 s, ttl_seconds/2)`, for both stores, so the `create()` sweep or Redis key TTL no longer expires an idle-but-connected session. The stream ends when its session is gone. A streamed `tools/call` POST refreshes its session the same way while it runs. ([#68](https://github.com/rcrsr/fastapi-mcp-router/pull/68))
- **Expired sessions in `InMemorySessionStore`:** The store no longer keeps expired sessions that are never read again; `create()` sweeps them at most once per `ttl_seconds`. ([#68](https://github.com/rcrsr/fastapi-mcp-router/pull/68))

## [0.5.0] - 2026-12-03

### Added

- **`TASKS_EXTENSION`:** The identifier of the tasks extension (`"io.modelcontextprotocol/tasks"`) is exported from the top-level package; use it as the `extensions` key instead of the raw string. ([#55](https://github.com/rcrsr/fastapi-mcp-router/pull/55))
- **Python 3.15:** Python 3.15 is supported and tested in CI. ([#46](https://github.com/rcrsr/fastapi-mcp-router/pull/46))
- **URL-mode elicitation:** `ToolContext.elicit_url(message, url)` asks the client to send the user to a URL on `2026-07-28` requests. It returns an `action` without `content`; `accept` means consent, not completion. ([#43](https://github.com/rcrsr/fastapi-mcp-router/pull/43))
- **Tasks extension (`io.modelcontextprotocol/tasks`):** Tools opt in with `task_support`, and `ctx.start_task()` turns a call into a task that clients manage with `tasks/get`, `tasks/update`, and `tasks/cancel`, or follow through `subscriptions/listen` `taskIds`. Each caller holds at most `TaskConfig.max_per_caller` (default 100) active tasks. `MCPRouter.shutdown()` cancels running task handlers. ([#42](https://github.com/rcrsr/fastapi-mcp-router/pull/42))
- **`MCPRouter.tool` `output_schema`, `title`, and `icons`:** The router-level decorator accepts the same `output_schema`, `title`, and `icons` options as `MCPToolRegistry.tool`. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **`extensions` capability:** `create_mcp_router()` and `MCPRouter` accept `extensions`, a mapping of extension identifier to a settings dict, advertised as `capabilities.extensions` in `initialize` and `server/discover`. Invalid values raise `ValueError`. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **Inbound trace context on `tools/call`:** With telemetry enabled, `traceparent` and `tracestate` in `params._meta` become the parent of the `tools/call` span. The values are client-controlled; `TelemetryConfig(extract_trace_context=False)` ignores them. `baggage` needs `extract_baggage=True`. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **`subscriptions/listen`:** On `2026-07-28` requests with a `session_store`, `subscriptions/listen` opens an SSE stream for list-changed, resource-updated, and (with the tasks extension) task notifications. See the [Protocol Reference](docs/protocol.md#subscriptionslisten). ([#40](https://github.com/rcrsr/fastapi-mcp-router/pull/40))
- **`StatelessConfig.max_listen_streams_per_caller`:** Caps open `subscriptions/listen` streams per caller (default 10, `None` for unlimited, counted per process). Over the limit the request returns `-32000` at HTTP 429. ([#40](https://github.com/rcrsr/fastapi-mcp-router/pull/40))
- **`MCPRouter` `completion_handler`:** `MCPRouter` accepts `completion_handler`, forwarded to `create_mcp_router()`, to serve `completion/complete`. ([#40](https://github.com/rcrsr/fastapi-mcp-router/pull/40))
- **Multi round-trip requests (MRTR, SEP-2322):** On `2026-07-28` requests, `ToolContext.sample()`, `elicit()`, and the new `list_roots()` return an `input_required` result; the client retries with its answers and the handler re-runs. Available in `tools/call` and `prompts/get`. Set `StatelessConfig.request_state_secret` for multi-worker and Lambda deployments. ([#38](https://github.com/rcrsr/fastapi-mcp-router/pull/38))
- **Stateless 2026-07-28 core:** Requests naming `2026-07-28` or later are served without `initialize` or `Mcp-Session-Id`. Adds `server/discover`, per-request `_meta` and `Mcp-*` header validation, `resultType` on every result, and `x-mcp-header` tool arguments. See [Request Modes](docs/router.md#request-modes). ([#34](https://github.com/rcrsr/fastapi-mcp-router/pull/34))
- **`EmbeddedResource` content block:** Tools can return `EmbeddedResource` (a `resource` content block carrying inline `text` or `blob` contents), exported from the top-level package. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **`ToolContext`:** A single injectable per-request handle exposing `report_progress()`, `log()`, `sample()`, and `elicit()`. Declare a `ctx: ToolContext` parameter on a tool; it is excluded from the generated schema. `ProgressCallback` and `SamplingManager` injection keep working. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Per-request SSE stream delivery:** For `tools/call` POSTs with `Accept: text/event-stream` and a configured session store, progress, log, sampling, and elicitation messages are sent on the POST's own SSE stream before the final response. JSON-mode POSTs still use the session message queue. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **`TaskStore`, `InMemoryTaskStore`, `TaskRecord`, and `TaskConfig.store`:** Task records live in a pluggable `TaskStore`; pass `tasks=TaskConfig(store=...)` to share them across workers. Only task state is shared: the running handler stays in its worker. ([#45](https://github.com/rcrsr/fastapi-mcp-router/pull/45))

### Changed

- **Development status is Beta:** The PyPI classifier moves from Alpha to Beta. Breaking changes remain possible before 1.0 and are marked BREAKING in this changelog.
- **BREAKING: unhandled tool exceptions return a generic message:** A tool handler that raises anything other than `ToolError` or `MCPError` now returns `-32603` with the fixed message `Tool execution failed`; 0.4.0 appended the exception text. The text is logged server-side instead. To show the client a message, raise `ToolError` or `MCPError`. ([#34](https://github.com/rcrsr/fastapi-mcp-router/pull/34))
- **Docs reorganized:** `docs/guide.md` is split into topic pages behind an index at `docs/README.md`, and wire behavior moved from `docs/reference.md` to `docs/protocol.md`. `examples/` adds `stateless_input.py` and `tasks.py`. ([#61](https://github.com/rcrsr/fastapi-mcp-router/pull/61))
- **Module split:** `router.py` and `session.py` are split into smaller modules. The public API and wire behavior are unchanged. BREAKING (submodule imports only): private helpers are no longer importable from `fastapi_mcp_router.router` or `fastapi_mcp_router.session`. The store classes and `Session` still import from `fastapi_mcp_router.session`. ([#60](https://github.com/rcrsr/fastapi-mcp-router/pull/60))
- **BREAKING: `MCPRouter.tool` rejects `task_support` without the tasks extension:** `MCPRouter.tool` raises `ValueError` when `task_support` is not `"forbidden"` and `TASKS_EXTENSION` is not in `extensions`. Migration: add `TASKS_EXTENSION` to `extensions`, or use `task_support="forbidden"`. `create_mcp_router` logs a warning instead. ([#55](https://github.com/rcrsr/fastapi-mcp-router/pull/55))
- **OpenTelemetry floor:** The `otel` extra requires `opentelemetry-api>=1.16`. ([#46](https://github.com/rcrsr/fastapi-mcp-router/pull/46))
- **Cross-worker `tasks/update`/`tasks/cancel`:** Any worker sharing the `TaskStore` serves them without sticky routing. The worker running a task reads its record about once per second, so size custom stores for that load. ([#57](https://github.com/rcrsr/fastapi-mcp-router/pull/57))
- **Idle `event_subscriber` no longer closes the SSE stream:** A legacy SSE `event_subscriber` that stays idle keeps its stream open and delivers later events. ([#45](https://github.com/rcrsr/fastapi-mcp-router/pull/45))
- **BREAKING for custom task stores:** `TaskStore.create` must raise the new `TaskExistsError` for a duplicate id; any other exception cancels the record. `TaskStatus` is exported. A warning is logged once when a task is created for an anonymous caller. ([#45](https://github.com/rcrsr/fastapi-mcp-router/pull/45))
- **`outputSchema` and `structuredContent` omitted on `2025-03-26`:** Neither is emitted on `2025-03-26`, including requests with no session and no version header; a tool with `output_schema` still returns its result as text content. ([#44](https://github.com/rcrsr/fastapi-mcp-router/issues/44))
- **Stateless form elicitation checks the declared mode:** `ctx.elicit()` on a `2026-07-28` request now raises `-32021` with `{"elicitation": {"form": {}}}` when the client declared only `url`. ([#43](https://github.com/rcrsr/fastapi-mcp-router/pull/43))
- **Unknown tool returns `-32602`:** `tools/call` for an unknown tool now returns `-32602` (was `-32601`). Tools excluded by `tool_filter` match. The HTTP status is unchanged. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **NaN and non-JSON results are `isError`:** NaN and other non-JSON results from any tool produce an `isError` result. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **Argument validation for generated-schema tools:** Tools without an explicit `input_schema` have arguments validated and coerced against the function signature in Pydantic lax mode. On `2025-11-25` and later, invalid arguments return an `isError` result instead of a `-32602` protocol error. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **Handlers receive validated types:** For generated-schema tools, handlers now receive validated values (`BaseModel` instances, `Enum` members, tuples) instead of the raw dicts, strings, and lists from the request. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **`structuredContent` may be any JSON value on 2026-07-28 and later:** On `2026-07-28` a tool's `output_schema` and structured result may be any JSON value. Earlier versions require objects: a non-object `outputSchema` is omitted from `tools/list`, and a non-object result returns text only. Output schemas are never generated from return annotations. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **Capabilities advertise notifications with a session store:** With a `session_store`, `server/discover` advertises `listChanged` on tools, prompts, and resources, and `subscribe` on resources. `initialize` is unchanged. ([#40](https://github.com/rcrsr/fastapi-mcp-router/pull/40))
- **`notify_*` reach listen streams:** `notify_tools_list_changed()`, `notify_resources_list_changed()`, `notify_prompts_list_changed()`, and `notify_resource_updated(uri)` also reach `subscriptions/listen` streams whose filter selected them. ([#40](https://github.com/rcrsr/fastapi-mcp-router/pull/40))
- **Listen streams register a session:** Each listen stream appears in `list_sessions()` as a `2026-07-28` session until the stream ends; tell it apart by `protocol_version`. ([#40](https://github.com/rcrsr/fastapi-mcp-router/pull/40))
- **Stateless sampling and elicitation now answer through MRTR:** On `2026-07-28` requests with the capability declared, `ctx.sample()` and `ctx.elicit()` return an input-required result instead of raising `-32601`. Unbound `ctx.list_roots()` raises `-32601`. ([#38](https://github.com/rcrsr/fastapi-mcp-router/pull/38))
- **Non-object elicitation replies rejected:** On legacy sessions, a client reply to `elicitation/create` that is not a JSON object makes `ctx.elicit()` raise `-32602` instead of resolving as `cancel`. ([#38](https://github.com/rcrsr/fastapi-mcp-router/pull/38))
- **Versions at or above 2026-07-28 are no longer clamped:** A `MCP-Protocol-Version` header of `2026-07-28` or later is served on the stateless path, and an unsupported one is rejected with `-32022` instead of being clamped down to `2025-11-25`. 2025 versions behave as before. ([#34](https://github.com/rcrsr/fastapi-mcp-router/pull/34))
- **Resource not-found errors carry `data.uri`:** The `-32602` error for an unknown or unreadable resource now includes `data: {"uri": ...}`. ([#34](https://github.com/rcrsr/fastapi-mcp-router/pull/34))
- **Progress requires a `progressToken`:** Progress notifications are sent only when the client supplies a `progressToken`, accepted only as a string or integer. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Cancellation keyed on request id:** `notifications/cancelled` is matched on the request id within the session. A cancel for a request that is not in flight is ignored. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Content-shaped dict results become content blocks:** A tool result dict whose `type` is `text`, `image`, `audio`, `resource_link`, or `resource`, and that validates as a content block, is emitted as a content block (also inside lists). Other dicts and lists are still serialized as JSON text. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Content models gain `annotations` and `_meta`:** The five content models have optional `annotations` and `meta` (wire key `_meta`) fields. Wire output is unchanged when they are unset; a direct `model_dump()` now includes them as `None`. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Stricter request validation:** A request with an id but a missing or non-string method returns `-32600` (was `-32601`). Client replies are matched only to the session that issued the request. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Elicitation and client error handling:** An elicitation `action` must be `accept`, `decline`, or `cancel`, and `accept` with required fields needs `content`. Client error messages are sanitized and truncated. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Streaming delivery fallback:** Streaming notifications fall back to the session queue after a 30 s send timeout. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **`SamplingManager` omits null params:** Optional sampling parameters that are `None` are no longer sent in `sampling/createMessage` requests. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **BREAKING: 404 for terminated or unknown sessions:** Requests carrying an `Mcp-Session-Id` for a session that was terminated, expired, or never existed now return HTTP 404 instead of 410. This is a client-visible status change; clients should treat 404 as the signal to send a fresh `initialize`. ([#32](https://github.com/rcrsr/fastapi-mcp-router/pull/32))
- **BREAKING: Static resources and templates listed separately:** `ResourceRegistry.list_resources()` now returns only function-based resources with static URIs (plus provider resources), and `list_templates()` returns only handlers whose URI contains `{param}` placeholders. Previously templated handlers appeared in both lists, with the raw template as a `uri` in `list_resources()`. This changes the public return values of both methods. ([#32](https://github.com/rcrsr/fastapi-mcp-router/pull/32))
- **BREAKING: Invalid resource URI templates rejected at registration:** Decorator URIs (`@registry.resource` / `@mcp.resource`) containing anything other than simple `{name}` placeholders (e.g. `{+path}`, `{?q}`, `{a,b}`) now raise `ValueError` at registration, instead of being listed as a concrete resource with an invalid URI that could never be read. ([#32](https://github.com/rcrsr/fastapi-mcp-router/pull/32))
- **BREAKING: `resources/list` no longer returns `resourceTemplates`:** The result now carries only `resources` and `nextCursor`, matching the MCP `ListResourcesResult` schema. Clients fetch templates via `resources/templates/list`. ([#32](https://github.com/rcrsr/fastapi-mcp-router/pull/32))
- **BREAKING: telemetry switch replaced by `TelemetryConfig`:** `enable_telemetry=` is removed with no deprecation shim. Migration: pass `telemetry=TelemetryConfig(enabled=...)` instead. `StatelessConfig`, `TelemetryConfig`, and `TaskConfig` group the settings added in this release and are passed as `stateless=`, `telemetry=`, and `tasks=`. Invalid or inconsistent settings raise `ValueError`. ([#56](https://github.com/rcrsr/fastapi-mcp-router/pull/56))
- **BREAKING: `sampling_enabled=True` requires `session_store`:** It previously required `stateful=True`; without a `session_store` it raises `ValueError`. ([#54](https://github.com/rcrsr/fastapi-mcp-router/pull/54))
- **BREAKING: `create_mcp_router()` options after `registry` are keyword-only:** Positional arguments after `registry` now raise `TypeError`. ([#54](https://github.com/rcrsr/fastapi-mcp-router/pull/54))
- **Development tooling:** Dev dependency and CI action bumps, tests on `httpx2`, stricter lint (docstrings, `print()`, import boundaries, complexity, module length, `typing.Any`), and conformance-suite guards. Runtime dependency floors are unchanged. ([#23](https://github.com/rcrsr/fastapi-mcp-router/pull/23), [#46](https://github.com/rcrsr/fastapi-mcp-router/pull/46), [#53](https://github.com/rcrsr/fastapi-mcp-router/pull/53), [#58](https://github.com/rcrsr/fastapi-mcp-router/pull/58), [#59](https://github.com/rcrsr/fastapi-mcp-router/pull/59))
- **BREAKING: `TaskConfig.max_per_caller` is counted per task store:** The cap is per process with the default store, and shared by every router using the same custom store. ([#45](https://github.com/rcrsr/fastapi-mcp-router/pull/45))
- **BREAKING: expired tasks no longer send `cancelled`:** A task that reaches the end of its lifetime while running is dropped from the store and its handler cancelled, but no `notifications/tasks` `cancelled` update is sent for it. ([#45](https://github.com/rcrsr/fastapi-mcp-router/pull/45))
- **`AuthValidator` result type:** Validator results are typed `object` instead of `Any`; indexing them needs a cast. ([#59](https://github.com/rcrsr/fastapi-mcp-router/pull/59))

### Fixed

- **Quickstart 401:** The quickstart curl requests and MCP Inspector setup send an `X-API-Key` header. Without an `auth_validator` the router requires an `X-API-Key` or Bearer header, which the quickstart omitted. ([#61](https://github.com/rcrsr/fastapi-mcp-router/pull/61))
- **Caller-owned `shutdown_event` cancels tasks:** Setting a `shutdown_event` you passed in now cancels running task handlers on any event loop. ([#44](https://github.com/rcrsr/fastapi-mcp-router/issues/44))
- **Tasks deployment caveat documented:** The docs state that the default in-process task store needs sticky routing for `tasks/*` and loses tasks on restart; see [Task Stores](docs/tasks.md#task-stores). ([#44](https://github.com/rcrsr/fastapi-mcp-router/issues/44))
- **Interrupted task creation:** An interrupted task creation now marks the record `cancelled` instead of leaving a `working` record that holds a `TaskConfig.max_per_caller` slot until expiry. ([#44](https://github.com/rcrsr/fastapi-mcp-router/issues/44))
- **Generator tools with `output_schema`:** Generator tools now honor `output_schema`, returning the collected items as `structuredContent`. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **Non-serializable tool results:** Any tool result that is not JSON-serializable, including from stateful generators and SSE streams, now produces an `isError` result instead of an internal error. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **`TypeError` inside a tool body:** A `TypeError` raised inside a tool body is an internal error (`-32603`), not invalid arguments. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **`$defs` kept in input schemas:** Generated tool input schemas keep their `$defs` so `$ref` references resolve. ([#41](https://github.com/rcrsr/fastapi-mcp-router/pull/41))
- **Session ownership and authenticated DELETE:** Sessions are bound to the caller that created them. POST, GET, or DELETE from a different caller returns 404, and DELETE without valid credentials returns 401. Custom session stores must persist `Session.owner`, and `session_creator` callbacks must persist `McpSessionData.owner`. Set `connection_id` in `auth_validator` so a token refresh keeps the session. See [Session Ownership](docs/sessions.md#session-ownership). ([#37](https://github.com/rcrsr/fastapi-mcp-router/pull/37))
- **`tool_filter` enforced on `tools/call`:** A tool excluded by `tool_filter` can no longer be called; it is rejected like an unknown tool (`-32602`). ([#37](https://github.com/rcrsr/fastapi-mcp-router/pull/37))
- **Optional injection annotations:** `ToolContext | None` and `SamplingManager | None` annotations are recognized for injection and excluded from the schema. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **202 for responses and notifications:** POSTed client responses and notifications return HTTP 202 with an empty body. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Elicitation enum validation:** Elicitation results are validated against enum constraints, with booleans and numbers kept distinct (`true` never matches `1`). ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Deterministic stream closure on disconnect:** Per-request SSE streams close deterministically when the client disconnects. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **Client error replies matched to requests:** A JSON-RPC error reply from the client to a server-initiated sampling or elicitation request is matched to the waiting request and raised as `MCPError` inside the tool, instead of being ignored until timeout. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **`progressToken` keeps its type:** An explicit `progressToken` is echoed in progress notifications with its original JSON type (string or integer). ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **`shutdown_event` across event loops:** A caller-supplied `shutdown_event` is no longer bound to the event loop of the first request. ([#45](https://github.com/rcrsr/fastapi-mcp-router/pull/45))

### Removed

- **BREAKING: `stateful` removed from `create_mcp_router()` and `MCPRouter`:** Passing `session_store` selects stateful mode. Migration: delete `stateful=True` from the call. ([#54](https://github.com/rcrsr/fastapi-mcp-router/pull/54))
- **BREAKING: Client-to-server `elicitation/create` branch and `SamplingRequest`, `SamplingResponse`, `ElicitationRequest`, `ElicitationResponse`:** The inbound `elicitation/create` dispatch and these four types in `fastapi_mcp_router.types` are removed. Submodule imports of them break. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))
- **BREAKING (submodule imports only):** `LogLevel`, `CompletionRef`, `CompletionArgument`, `CompletionResult` removed from `fastapi_mcp_router.types`. They were never exported or used; `completion/complete` handlers return plain dicts. ([#33](https://github.com/rcrsr/fastapi-mcp-router/pull/33))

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
