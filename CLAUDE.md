# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

fastapi-mcp-router is a lightweight FastAPI integration for the Model Context Protocol (MCP). It exposes MCP tools, resources, and prompts through FastAPI endpoints using decorator-based registration and JSON-RPC 2.0 transport. Supports stateless HTTP (Lambda-compatible) and Streamable HTTP with SSE streaming.

## Commands

```bash
# Run all tests (includes coverage, enforces 80% minimum)
uv run pytest

# Run a single test
uv run pytest tests/test_registry.py::test_register_tool_default_name -v

# Run tests by marker
uv run pytest -m unit
uv run pytest -m integration

# Run tests without coverage (faster iteration)
uv run pytest --no-cov

# Build package
uv run python -m build

# Lint, format, type check (same commands CI runs)
uv run ruff check . && uv run ruff format --check . && uv run ty check .

# MCP conformance suite: spec 2025-11-25 and 2025-06-18, plus the 2026-07-28 requirements run (needs Node.js)
bash conformance/run.sh

# Install git hooks (once per clone)
uv run lefthook install
```

No Makefile exists. The venv is managed by `uv` — use `uv run` to execute commands.

Git hooks live in `lefthook.yml`: pre-commit runs ruff on staged files, commit-msg enforces a conventional prefix (`feat:`, `fix:`, `docs:`, `ci:`, ...), pre-push runs ty, pytest, and the conformance suite.

## Architecture

The package modules follow this dependency flow:

```
router.py → registry.py → exceptions.py
    ↓            ↓
protocol.py   types.py
    ↓
telemetry.py (leaf, zero internal imports)
    ↓
session.py, resources.py, prompts.py
tasks.py (imports exceptions only; router.py imports it)
```

**router.py** — `create_mcp_router()` factory and `MCPRouter` class. Dispatches inbound MCP methods (plus outbound `sampling/createMessage` and `elicitation/create`). Streamable HTTP POST returns `JSONResponse` or `StreamingResponse` based on `Accept` header. `legacy_sse=True` registers GET endpoint for backward compatibility. OTel instrumentation via `telemetry.py`.

**registry.py** — `MCPToolRegistry` stores tool definitions registered via `@registry.tool()` decorator. Auto-generates JSON schemas from function signatures using Pydantic `TypeAdapter`. Filters out FastAPI `Depends()`, `Request`, and `BackgroundTasks` parameters from schemas. Validates and coerces arguments for generated-schema tools (not `input_schema` tools).

**telemetry.py** — Leaf module with zero internal imports. Wraps optional `opentelemetry-api` behind try/except ImportError. Exports `get_tracer()` and `get_meter()`.

**protocol.py** — Pure functions for formatting JSON-RPC 2.0 responses and errors.

**types.py** — Pydantic models: `TextContent`, `ImageContent`, `AudioContent`, `ResourceLinkContent`, `EmbeddedResource`, `ToolResponse`, `ServerInfo`, `ServerIcon`, `McpSessionData`.

**exceptions.py** — `MCPError` (protocol-level, JSON-RPC error codes -32700 to -32603) vs `ToolError` (business logic, returns `isError: true` so LLM can recover). `TaskExistsError` (a `ValueError`) is raised by `TaskStore.create` for a duplicate task id.

**tasks.py** — `TaskRecord`, `TaskStore` ABC (`create`, `get`, `update` with compare-and-set on `revision`), `InMemoryTaskStore`, the elicitation/sampling/roots answer validators, and `_TaskSupervisor`: applies `tasks/*` operations to the store and keeps process-local runner handles, pending input futures, and a per-task watcher that cancels on shutdown or expiry. Bound to the caller, capped by `max_tasks_per_caller` per store.

**session.py** — `SessionStore` ABC, `InMemorySessionStore`, `RedisSessionStore`, `SamplingManager`, `ToolContext` (injected per-request handle for progress, log, sample, elicit, elicit_url, list_roots, start_task).

**resources.py** — `ResourceRegistry`, `ResourceProvider` ABC, `FileResourceProvider`.

**prompts.py** — `PromptRegistry` with auto-generated argument metadata.

## Key Patterns

- `tools/call` POST with `Accept: text/event-stream` and a session store streams multiple SSE frames (progress, log, sampling, elicitation, then the final response); JSON-mode POSTs use the session queue.
- Streamable HTTP: POST with `Accept: text/event-stream` returns `StreamingResponse`; without returns `JSONResponse`.
- `legacy_sse=True` registers SSE GET endpoint alongside Streamable HTTP POST. Default is `False`.
- JSON-RPC responses use HTTP 200. Errors are at the protocol level, not HTTP status codes. Client responses and notifications POSTed to the server return 202 with an empty body.
- Invalid tool arguments: `MCPError` `-32602` from the registry; the router returns it as `isError: true` on 2025-11-25+ and as a JSON-RPC error on earlier versions.
- Unknown tool (or one excluded by `tool_filter`) on `tools/call` is a `-32602` protocol error; a tool result that is not strict JSON (NaN, non-serializable) becomes an `isError` result.
- Tool handlers can be sync or async. Registry detects and handles both.
- `ToolFilter` callback enables per-connection tool filtering (e.g., OAuth vs API key scopes).
- Auth validation uses `auth_validator` callback passed to `create_mcp_router()`.
- Protocol versions supported: `2026-07-28` (stateless core), `2025-11-25`, `2025-06-18`, `2025-03-26`. Legacy requests clamp to the highest legacy version <= the request; stateless versions (>= 2026-07-28, or non-date version with `_meta` protocolVersion) are never clamped and unsupported ones return -32022.
- Stateless 2026-07-28 core: no `initialize` or session; classified per request in `_is_stateless_request`, validated by `_stateless_rejection` (400 for validation errors, 404 `-32601` for unroutable methods, -32021 is 400 before any SSE frame, other errors 200), `server/discover` branch in `_dispatch_method`, results stamped with `resultType` (plus `ttlMs`/`cacheScope` on cacheable methods), GET/DELETE return 405, `x-mcp-header` validated at registration and checked against `Mcp-Param-*` headers. `ToolContext` is bound per request (progress/log on the POST's SSE stream, sample/elicit/list_roots raise -32021 for undeclared capabilities, otherwise return an input-required result). MRTR (SEP-2322) is supported for `tools/call` and `prompts/get`: `ToolContext.sample/elicit/elicit_url/list_roots` return an `input_required` result with an HMAC-signed `requestState` (`request_state_secret`) and the handler re-runs on retry. `elicit_url` (URL-mode elicitation, no `content`, `accept` is consent only) exists on stateless requests only, is checked against the declared `elicitation` modes (`{}` is form only; a missing mode is -32021 `requiredCapabilities`), and raises -32601 on legacy requests. `subscriptions/listen` (needs `session_store` and `Accept: text/event-stream`) is served by `_serve_subscriptions_listen`: it creates an owner-bound 2026-07-28 session in the store (visible in `list_sessions()`), acks the honored filter keys (`toolsListChanged`, `promptsListChanged`, `resourcesListChanged`, `resourceSubscriptions`, and `taskIds` for the tasks extension: owner-checked, a snapshot then changes through an in-process feed), tags frames with `_meta` `subscriptionId`, polls the session queue, and deletes the session when the stream ends, caps open streams per caller (`max_listen_streams_per_caller`, per process, 429), and ends with a JSON-RPC error frame on a store error; `notify_*` reach it through the store. Tasks (extension `io.modelcontextprotocol/tasks`) are enabled by putting that key in `extensions`; a tool with `task_support` other than `forbidden` becomes a task when its handler calls `await ctx.start_task()` (task records live in the `TaskStore`, per process with the default `InMemoryTaskStore`; the running handler, pending input, and notifications stay per process), `tasks/get`, `tasks/update`, and `tasks/cancel` are routable only then, and `tasks/result` and `tasks/list` return `-32601`.
- Sessions are bound to the caller that initialized them (`Session.owner`); a different caller gets 404, and legacy DELETE requires authentication (401 otherwise).
- Public API is defined in `__init__.py` via `__all__`.
- OTel tracing is optional: `enable_telemetry=True` (default) emits spans when `opentelemetry-api` is installed. Install via `pip install fastapi-mcp-router[otel]`. `tools/call` extracts inbound `traceparent`/`tracestate` from `params._meta` as the span's parent context (`extract_trace_context=False` disables; `baggage` only with `extract_baggage=True`, which also needs `extract_trace_context` and `enable_telemetry`). Neither `outputSchema` nor `structuredContent` is emitted below 2025-06-18. Non-object `outputSchema`/`structuredContent` are emitted only on 2026-07-28+; legacy versions omit an `outputSchema` whose top-level `type` is not `object` (typeless schemas are kept) and return text-only results for non-object values.
- `extensions` kwarg (`create_mcp_router()`/`MCPRouter`) advertises `capabilities.extensions` in `server/discover` and in `initialize` (the tasks key is omitted from `initialize`); validated and deep-copied at construction (`ValueError` on bad input).
- `task_store` kwarg (`create_mcp_router()`/`MCPRouter`) swaps the `TaskStore` holding task records (default `InMemoryTaskStore`); it requires the `io.modelcontextprotocol/tasks` key in `extensions` (`ValueError` otherwise). `max_tasks_per_caller` is counted per store. Only task state is shared: the running handler, pending input, cancellation delivery, and `notifications/tasks` stay per process, so with a shared custom store `tasks/update` and `tasks/cancel` must reach the worker running the handler. Store `get`/`update` treat `now >= expires_at` as absent, and `update` is a compare-and-set on `TaskRecord.revision` that never changes a terminal record.

## Testing

- Tests use pytest + pytest-asyncio.
- Integration tests use `httpx2.AsyncClient` with FastAPI `TestClient`.
- Tests use `@pytest.mark.unit` and `@pytest.mark.integration` markers.
- Async test functions use explicit `@pytest.mark.asyncio` decorator (`asyncio_mode = "auto"` is NOT configured).
- Key test files: `test_streamable_http.py` (Streamable HTTP transport), `test_telemetry.py` (OTel), `test_sse_streaming.py` (legacy SSE).
- `conformance/` runs the official MCP conformance suite against a public-API fixture server. `conformance/baseline.yml` (spec runs) and `conformance/baseline.2026-07-28.yml` (requirements run) list known-failing scenarios with the library gap behind each; remove an entry when the gap closes or the suite fails.
