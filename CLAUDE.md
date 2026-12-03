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

# Lint, format, type check, import boundaries, module length (same commands CI runs)
uv run ruff check . && uv run ruff format --check . && uv run ty check . \
  && uv run tach check --exact && bash scripts/check-module-length.sh

# MCP conformance suite: spec 2025-11-25 and 2025-06-18, plus the 2026-07-28 requirements run (needs Node.js)
bash conformance/run.sh

# Install git hooks (once per clone)
uv run lefthook install
```

No Makefile exists. The venv is managed by `uv` — use `uv run` to execute commands.

Git hooks live in `lefthook.yml`: pre-commit runs ruff on staged files plus tach and the module length check when package modules change, commit-msg enforces a conventional prefix (`feat:`, `fix:`, `docs:`, `ci:`, ...), pre-push runs ty, pytest, and the conformance suite.

## Architecture

Dependency flow is downward from `router.py`; leaf modules (`protocol.py`, `types.py`, `exceptions.py`, `telemetry.py`) import no internal modules; never import upward at module top level. `tach.toml` lists each module's allowed internal imports, deferred ones included; `tach check --exact` enforces it.

Ruff caps complexity at 10 (C901, PLR0911/0912/0915); never silence it with `# noqa`; split the function instead. `scripts/check-module-length.sh` caps modules at 1500 lines; its baseline ceilings only go down.

Keep `fastapi_mcp_router/` flat: no sub-packages and no `utils`/`helpers` modules; add code to the module that owns the concern.

**router.py** — `create_mcp_router()` factory (builds the private `_McpRuntime`, which validates options and whose methods are the endpoints and helpers sharing per-router state; inbound methods go through a method-to-handler table) and `MCPRouter` class. Dispatches inbound MCP methods (plus outbound `sampling/createMessage` and `elicitation/create`). Streamable HTTP POST returns `JSONResponse` or `StreamingResponse` based on `Accept` header. `legacy_sse=True` registers GET endpoint for backward compatibility. OTel instrumentation via `telemetry.py`.

**registry.py** — `MCPToolRegistry` stores tool definitions registered via `@registry.tool()` decorator. Auto-generates JSON schemas from function signatures using Pydantic `TypeAdapter`. Filters out FastAPI `Depends()`, `Request`, and `BackgroundTasks` parameters from schemas. Validates and coerces arguments for generated-schema tools (not `input_schema` tools).

**telemetry.py** — Leaf module with zero internal imports. Wraps optional `opentelemetry-api` behind try/except ImportError. Exports `get_tracer()` and `get_meter()`.

**protocol.py** — Pure functions for formatting JSON-RPC 2.0 responses and errors.

**stateless.py** — Protocol version constants and negotiation, stateless 2026-07-28 request classification and validation (`_stateless_rejection`), and signed `requestState` helpers.

**methods.py** — Pure method handlers (`handle_initialize`, `handle_server_discover`, `handle_tools_list`, `handle_tools_call`), content-block building, and resource/pagination shaping.

**types.py** — Pydantic models: `TextContent`, `ImageContent`, `AudioContent`, `ResourceLinkContent`, `EmbeddedResource`, `ToolResponse`, `ServerInfo`, `ServerIcon`, `McpSessionData`, plus the frozen `StatelessConfig` and `TelemetryConfig` dataclasses.

**exceptions.py** — `MCPError` (protocol-level, JSON-RPC error codes -32700 to -32603) vs `ToolError` (business logic, returns `isError: true` so LLM can recover). `TaskExistsError` (a `ValueError`) is raised by `TaskStore.create` for a duplicate task id.

**tasks.py** — `TASKS_EXTENSION`, `TaskConfig`, `TaskRecord`, `TaskStore` ABC (`create`, `get`, `update` with compare-and-set on `revision`), `InMemoryTaskStore`, the elicitation/sampling/roots answer validators, and `_TaskSupervisor`: applies `tasks/*` operations to the store and keeps process-local runner handles, pending input futures, and a per-task watcher that polls the store about once per second: it cancels on shutdown or expiry, stops the runner when the record is gone or cancelled elsewhere, and wakes input waits answered by another worker, reporting those remote cancels and answers through `on_change` so streams on the handler's worker see them. Bound to the caller, capped by `TaskConfig.max_per_caller` per store.

**session.py** — `SessionStore` ABC, `InMemorySessionStore`, `RedisSessionStore`, `SamplingManager`, `ToolContext` (injected per-request handle for progress, log, sample, elicit, elicit_url, list_roots, start_task).

**resources.py** — `ResourceRegistry`, `ResourceProvider` ABC, `FileResourceProvider`.

**prompts.py** — `PromptRegistry` with auto-generated argument metadata.

## Key Patterns

- Tool handlers must be `async def`; sync handlers raise `TypeError` at registration.
- New opt-in features take one argument, derive other settings, raise `ValueError` on bad config, export typed identifier strings as constants, and leave the quickstart unchanged.
- JSON-RPC errors return HTTP 200; client responses and notifications return 202. Stateless 2026-07-28 requests use 400/404/405 instead (see `.claude/rules/stateless-2026.md`).
- Invalid tool arguments are `-32602`: an `isError` result on 2025-11-25+, a JSON-RPC error earlier. An unknown or `tool_filter`-excluded tool is a `-32602` protocol error. A non-strict-JSON tool result (NaN, non-serializable) becomes an `isError` result.
- Versions: `2026-07-28` (stateless), `2025-11-25`, `2025-06-18`, `2025-03-26`. Legacy requests clamp down to the highest legacy version <= the request; stateless versions never clamp (unsupported is `-32022`).
- Sessions and tasks are bound to the creating caller; another caller gets 404, and legacy DELETE without auth gets 401.
- A shared `TaskStore` shares task records; any worker serves `tasks/*`, and the handler's worker picks up cancels and answers by polling `get` (about 1 s). The handler and `notifications/tasks` stay in that worker.
- `outputSchema`/`structuredContent` are omitted below 2025-06-18; non-object ones only on 2026-07-28+.
- A setting of a multi-setting feature goes in its config object; top-level kwargs appear in both create_mcp_router and MCPRouter, enforced by the parity test.
- No `typing.Any` in package code (ruff TID251): use `object`, a Protocol, or a TypeVar. Tests, conformance, and examples are exempt.

## Testing

- Tests use pytest + pytest-asyncio.
- Integration tests use `httpx2.AsyncClient` with FastAPI `TestClient`.
- Tests use `@pytest.mark.unit` and `@pytest.mark.integration` markers.
- Async test functions use explicit `@pytest.mark.asyncio` decorator (`asyncio_mode = "auto"` is NOT configured).
- Write flat `test_verb_noun_scenario` functions (no test classes) and name fixtures with `@pytest.fixture(name=...)`.
- Bug fixes start with a failing regression test: a unit test in `tests/test_registry.py` for `registry.py`, an integration test for `router.py`.
- Key test files: `test_streamable_http.py` (Streamable HTTP transport), `test_telemetry.py` (OTel), `test_sse_streaming.py` (legacy SSE).
- `conformance/` runs the official MCP conformance suite against a public-API fixture server. `conformance/baseline.yml` (spec runs) and `conformance/baseline.2026-07-28.yml` (requirements run) list known-failing scenarios with the library gap behind each; remove an entry when the gap closes or the suite fails.
