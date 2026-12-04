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

Git hooks in `lefthook.yml` run the same checks as CI: lint and boundaries on commit, a conventional commit prefix, and ty, tests, and conformance on push.

## Architecture

Imports flow downward from `router.py` to the leaf modules. `tach.toml` is the source of truth for allowed imports; change it in the same PR as the code. Keep `fastapi_mcp_router/` flat: no sub-packages, no `utils`/`helpers` modules; put code in the module that owns the concern. Complexity, module length, and `typing.Any` are capped by ruff and `scripts/check-module-length.sh`: split code instead of adding `# noqa` or raising a cap.

- **router.py**: entry points (`create_mcp_router()`, `MCPRouter`), `_McpRuntime(_PostRuntime)`, and `notify_*`.
- **runtime_*.py**: the private runtime, layered bottom to top: `runtime_base` -> `runtime_tasks` -> `runtime_methods` -> `runtime_stateless`; `runtime_sse` sits on the base; `runtime_post` combines stateless and SSE.
- **streams.py**: request streams and streaming responses.
- **auth.py**: caller identity and auth.
- **methods.py**: per-method handlers and result shaping.
- **stateless.py**: protocol version negotiation and 2026-07-28 stateless request validation.
- **registry.py**: tool registration, schema generation, argument validation, dependency injection.
- **session.py**: managers and `ToolContext`; re-exports the stores.
- **session_store.py**: `Session` and the stores.
- **tasks.py**: task stores and `_TaskSupervisor`, which runs tasks and syncs cancels and answers across workers through the store.
- **resources.py**, **prompts.py**: resource and prompt registries.
- **types.py**, **exceptions.py**, **protocol.py**, **telemetry.py**, **_version.py**: leaf modules for models, errors, JSON-RPC formatting, optional OTel, and the package version.

`MCPError` is a protocol error (JSON-RPC error codes); `ToolError` is a business error returned as `isError: true` so the LLM can recover.

## Key Patterns

- Tool handlers must be `async def`; sync handlers raise `TypeError` at registration.
- New opt-in features take one argument, derive other settings, raise `ValueError` on bad config, export typed identifier strings as constants, and leave the quickstart unchanged.
- Exception: spec-mandated security checks default on: Origin validation (MCP Streamable HTTP transport: servers MUST validate Origin, 403 if invalid; see docs/auth.md#origin-validation).
- Origin check first in the handler: 403 before the handler's 405 and 401, then the body limit's 413 after 401; route dependencies and Starlette's 405 for unregistered methods run earlier.
- JSON-RPC errors return HTTP 200 (except the Origin 403 above and the body 413); client responses and notifications return 202. Stateless 2026-07-28 requests use 400 for validation errors, 404 `-32601` for unroutable methods, and 405 for GET and DELETE instead.
- Invalid tool arguments are `-32602`: an `isError` result on 2025-11-25+, a JSON-RPC error earlier. An unknown or `tool_filter`-excluded tool is a `-32602` protocol error. A non-strict-JSON tool result (NaN, non-serializable) becomes an `isError` result.
- Versions: `2026-07-28` (stateless), `2025-11-25`, `2025-06-18`, `2025-03-26`. Legacy requests clamp down to the highest legacy version <= the request; stateless versions never clamp (unsupported is `-32022`).
- Sessions and tasks are bound to the creating caller; another caller gets 404, and legacy DELETE without auth gets 401. An unbound session serves only anonymous callers.
- Without `auth_validator`, only direct loopback peers (no `Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host`, `X-Forwarded-Proto`, `X-Real-IP`, `X-Client-IP`, `Via`, `CF-Connecting-IP`, or `True-Client-IP` header) with a credential header are accepted; everything else gets 401.
- Resource limits default on (POST body `max_body_bytes` 4 MiB, `max_sessions` 10,000 and `max_sessions_per_caller` `max(1, max_sessions // 10)` (1,000) for both stores); `None` opts out.
- A shared `TaskStore` shares task records; any worker serves `tasks/*`, and the handler's worker picks up cancels and answers by polling `get` (about 1 s). The handler and `notifications/tasks` stay in that worker.
- `outputSchema`/`structuredContent` are omitted below 2025-06-18; non-object ones only on 2026-07-28+.
- A setting of a multi-setting feature goes in its config object; top-level kwargs appear in both create_mcp_router and MCPRouter, enforced by the parity test.

## Testing

- Tests use pytest + pytest-asyncio.
- Integration tests use `httpx2.AsyncClient` with FastAPI `TestClient`.
- Tests use `@pytest.mark.unit` and `@pytest.mark.integration` markers.
- Async test functions use explicit `@pytest.mark.asyncio` decorator (`asyncio_mode = "auto"` is NOT configured).
- Write flat `test_verb_noun_scenario` functions (no test classes) and name fixtures with `@pytest.fixture(name=...)`.
- Bug fixes start with a failing regression test: a unit test in `tests/test_registry.py` for `registry.py`, an integration test for `router.py`.
- Key test files: `test_streamable_http.py` (Streamable HTTP transport), `test_telemetry.py` (OTel), `test_sse_streaming.py` (legacy SSE).
- `conformance/` runs the official MCP conformance suite against a public-API fixture server. `conformance/baseline.yml` (spec runs) and `conformance/baseline.2026-07-28.yml` (requirements run) list known-failing scenarios with the library gap behind each; remove an entry when the gap closes or the suite fails.
