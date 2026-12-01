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

# MCP conformance suite, spec 2025-11-25 and 2025-06-18 (needs Node.js; ~45s)
bash conformance/run.sh

# Install git hooks (once per clone)
uv run lefthook install
```

No Makefile exists. The venv is managed by `uv` — use `uv run` to execute commands.

Git hooks live in `lefthook.yml`: pre-commit runs ruff on staged files, commit-msg enforces a conventional prefix (`feat:`, `fix:`, `docs:`, `ci:`, ...), pre-push runs ty, pytest, and the conformance suite.

## Architecture

The package has 10 modules across 8,195 LOC with this dependency flow:

```
router.py → registry.py → exceptions.py
    ↓            ↓
protocol.py   types.py
    ↓
telemetry.py (leaf, zero internal imports)
    ↓
session.py, resources.py, prompts.py
```

**router.py** — `create_mcp_router()` factory and `MCPRouter` class. Handles 15 inbound MCP methods (plus outbound `sampling/createMessage` and `elicitation/create`). Streamable HTTP POST returns `JSONResponse` or `StreamingResponse` based on `Accept` header. `legacy_sse=True` registers GET endpoint for backward compatibility. OTel instrumentation via `telemetry.py`.

**registry.py** — `MCPToolRegistry` stores tool definitions registered via `@registry.tool()` decorator. Auto-generates JSON schemas from function signatures using Pydantic `TypeAdapter`. Filters out FastAPI `Depends()`, `Request`, and `BackgroundTasks` parameters from schemas.

**telemetry.py** — Leaf module with zero internal imports. Wraps optional `opentelemetry-api` behind try/except ImportError. Exports `get_tracer()` and `get_meter()`.

**protocol.py** — Pure functions for formatting JSON-RPC 2.0 responses and errors.

**types.py** — Pydantic models: `TextContent`, `ImageContent`, `AudioContent`, `ResourceLinkContent`, `EmbeddedResource`, `ToolResponse`, `ServerInfo`, `ServerIcon`, `McpSessionData`.

**exceptions.py** — `MCPError` (protocol-level, JSON-RPC error codes -32700 to -32603) vs `ToolError` (business logic, returns `isError: true` so LLM can recover).

**session.py** — `SessionStore` ABC, `InMemorySessionStore`, `RedisSessionStore`, `SamplingManager`, `ToolContext` (injected per-request handle for progress, log, sample, elicit).

**resources.py** — `ResourceRegistry`, `ResourceProvider` ABC, `FileResourceProvider`.

**prompts.py** — `PromptRegistry` with auto-generated argument metadata.

## Key Patterns

- `tools/call` POST with `Accept: text/event-stream` and a session store streams multiple SSE frames (progress, log, sampling, elicitation, then the final response); JSON-mode POSTs use the session queue.
- Streamable HTTP: POST with `Accept: text/event-stream` returns `StreamingResponse`; without returns `JSONResponse`.
- `legacy_sse=True` registers SSE GET endpoint alongside Streamable HTTP POST. Default is `False`.
- JSON-RPC responses use HTTP 200. Errors are at the protocol level, not HTTP status codes. Client responses and notifications POSTed to the server return 202 with an empty body.
- Tool handlers can be sync or async. Registry detects and handles both.
- `ToolFilter` callback enables per-connection tool filtering (e.g., OAuth vs API key scopes).
- Auth validation uses `auth_validator` callback passed to `create_mcp_router()`.
- Protocol versions supported: `2025-11-25` (primary), `2025-06-18` and `2025-03-26` accepted; a requested version is clamped to the highest supported version <= the request.
- Public API is defined in `__init__.py` via `__all__` (27 exports).
- OTel tracing is optional: `enable_telemetry=True` (default) emits spans when `opentelemetry-api` is installed. Install via `pip install fastapi-mcp-router[otel]`.

## Testing

- 926 tests across 42 files using pytest + pytest-asyncio.
- Integration tests use `httpx.AsyncClient` with FastAPI `TestClient`.
- Tests use `@pytest.mark.unit` and `@pytest.mark.integration` markers.
- Async test functions use explicit `@pytest.mark.asyncio` decorator (`asyncio_mode = "auto"` is NOT configured).
- Key test files: `test_streamable_http.py` (Streamable HTTP transport), `test_telemetry.py` (OTel), `test_sse_streaming.py` (legacy SSE).
- `conformance/` runs the official MCP conformance suite against a public-API fixture server. `conformance/baseline.yml` lists known-failing scenarios with the library gap behind each; remove an entry when the gap closes or the suite fails.
