---
paths:
  - "fastapi_mcp_router/router.py"
  - "fastapi_mcp_router/runtime_*.py"
  - "fastapi_mcp_router/streams.py"
  - "fastapi_mcp_router/session_store.py"
  - "fastapi_mcp_router/stateless.py"
  - "fastapi_mcp_router/methods.py"
  - "fastapi_mcp_router/session.py"
  - "fastapi_mcp_router/tasks.py"
  - "fastapi_mcp_router/telemetry.py"
  - "tests/test_stateless_2026.py"
  - "tests/test_mrtr.py"
  - "tests/test_subscriptions_listen.py"
  - "tests/test_tasks.py"
  - "tests/test_task_store.py"
  - "tests/test_telemetry.py"
  - "tests/test_capabilities.py"
---

# Stateless 2026-07-28 core, MRTR, listen, tasks, telemetry, output schema

## Request handling

- No `initialize` or session. Requests are classified per request in `_is_stateless_request` (>= 2026-07-28, or a non-date version with `_meta` protocolVersion).
- `_stateless_rejection` validates: 400 for validation errors, 404 `-32601` for unroutable methods, `-32021` is 400 before any SSE frame, other errors 200. GET and DELETE return 405.
- `server/discover` is an entry in the method-to-handler table that `_dispatch_method` routes through. Results carry `resultType`, plus `ttlMs`/`cacheScope` on cacheable methods.
- `x-mcp-header` is validated at registration and checked against `Mcp-Param-*` headers.

## ToolContext and MRTR (SEP-2322)

- `ToolContext` is bound per request: progress and log go on the POST's SSE stream; sample, elicit, and list_roots raise `-32021` for undeclared capabilities.
- On `tools/call` and `prompts/get`, `sample/elicit/elicit_url/list_roots` return `input_required` with an HMAC-signed `requestState` (`StatelessConfig.request_state_secret`), and the handler re-runs from the start on retry.
- `elicit_url` exists on stateless requests only (`-32601` on legacy): no `content`, `accept` means consent only. It is checked against declared `elicitation` modes; `{}` is form only, a missing mode is `-32021` with `requiredCapabilities`.

## subscriptions/listen

- Needs `session_store` and `Accept: text/event-stream`; served by `_serve_subscriptions_listen`.
- Creates an owner-bound 2026-07-28 session in the store (visible in `list_sessions()`), deleted when the stream ends.
- Acks honored filter keys: `toolsListChanged`, `promptsListChanged`, `resourcesListChanged`, `resourceSubscriptions`, and `taskIds` (owner-checked; a snapshot, then changes through an in-process feed).
- Tags frames with `_meta` `subscriptionId`, polls the session queue, caps open streams per caller (`StatelessConfig.max_listen_streams_per_caller`, per process, 429; explicitly set without session_store raises ValueError in create_mcp_router), and ends with a JSON-RPC error frame on a store error. `notify_*` reach it through the store.

## Tasks extension (`io.modelcontextprotocol/tasks`)

- Enabled by `TASKS_EXTENSION` as a key in `extensions`. `MCPRouter.tool` raises `ValueError` for a non-`forbidden` `task_support` without it; `create_mcp_router` logs one warning per tool per router, at construction for tools already registered and on the first `tools/call` for tools registered later. `required` does not auto-escalate. A tool with `task_support` other than `forbidden` becomes a task when its handler calls `await ctx.start_task()`.
- `tasks/get`, `tasks/update`, `tasks/cancel` are routable only when enabled; `tasks/result` and `tasks/list` return `-32601`.
- `extensions` is advertised in `server/discover` and `initialize` (the tasks key is omitted from `initialize`); validated and deep-copied at construction (`ValueError` on bad input).
- `tasks=` (`TaskConfig`) requires the tasks key in `extensions` (`ValueError` otherwise). `TaskConfig.max_per_caller` is counted per store.
- With a shared store, any worker can serve `tasks/update` and `tasks/cancel`; the handler's worker picks the change up within about 1 s. The handler's worker also pushes the remote cancels and answers its watcher picks up; `notifications/tasks` reach only streams on the worker that wrote or observed the change.
- Store `get`/`update` treat `now >= expires_at` as absent; `update` is a compare-and-set on `TaskRecord.revision` and never changes a terminal record.

## Telemetry

- `TelemetryConfig.enabled=True` (default) emits spans when `opentelemetry-api` is installed (`fastapi-mcp-router[otel]`).
- `tools/call` uses `traceparent`/`tracestate` from `params._meta` as the span parent (`TelemetryConfig.extract_trace_context=False` disables). `baggage` needs `extract_baggage=True`, which also needs `extract_trace_context` and `enabled` (ValueError at TelemetryConfig construction otherwise).

## Output schema

- Legacy versions omit an `outputSchema` whose top-level `type` is not `object` (typeless schemas are kept) and return text-only results for non-object values.
