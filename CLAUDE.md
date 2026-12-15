# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
# Run all tests (includes coverage; the floor is enforced)
uv run pytest

# Run tests without coverage (faster iteration)
uv run pytest --no-cov

# Redis store contract tests against a real Redis (DB 15 is flushed)
REDIS_URL=redis://localhost:6379/15 uv run pytest -m redis_live --no-cov

# Lint, format, type check, import boundaries, module length (same commands CI runs)
uv run ruff check . && uv run ruff format --check . && uv run ty check . \
  && uv run tach check --exact && bash scripts/check-module-length.sh

# MCP conformance suite: spec 2025-11-25 and 2025-06-18, plus the 2026-07-28 requirements run (needs Node.js)
bash conformance/run.sh

# Install git hooks (once per clone)
uv run lefthook install
```

## Architecture

- Keep `fastapi_mcp_router/` flat: no sub-packages, no `utils`/`helpers` modules; put code in the module that owns the concern.
- When ruff or `scripts/check-module-length.sh` flags complexity, module length, or `typing.Any`, split code instead of adding `# noqa` or raising a cap.

## Key Patterns

- New opt-in features take one argument, derive other settings, raise `ValueError` on bad config, export typed identifier strings as constants, and leave the quickstart unchanged.
- Spec-mandated security checks default on, e.g. Origin validation (see docs/auth.md#origin-validation).
- JSON-RPC errors return HTTP 200, except the Origin 403, the 403 `insufficient_scope` for a scoped tool (after `tool_filter`), the body 413, a legacy POST `MCP-Protocol-Version` header naming no supported version (400 `-32602`, never clamped), and `2026-07-28` request validation, missing capability, and `subscriptions/listen` checks (400), unroutable methods (404), and the listen stream cap (429) (see docs/protocol.md#stateless-request-validation-and-errors); client responses and notifications return 202; `AuthConfig.validator` exceptions are rendered by FastAPI (401 `HTTPException` becomes the challenge), not returned as JSON-RPC.
- Invalid tool arguments are `-32602`: an `isError` result on 2025-11-25+, a JSON-RPC error earlier.
- Sessions and tasks are bound to the creating caller; another caller gets 404 for a session and `-32602` "Unknown task" for a task; legacy DELETE without auth gets 401; callback-mode DELETE without a `SessionCallbacks.deleter`, and DELETE on a router with no session store or callbacks, get 405.
- Without `auth=AuthConfig(...)`, only direct loopback peers with no proxy-forwarding header and a credential header are accepted; others get 401.
- Resource limits (`max_body_bytes`, `max_sessions`, `max_sessions_per_caller`) default on for both session stores; `None` opts out.
- A setting of a multi-setting feature goes in its config object.
- Before 1.0, rename or remove API directly with no deprecation shim, and add a migration note to `CHANGELOG.md`.
- Catch most-specific exceptions first, re-raise `ToolError` and `MCPError` bare, and chain wrapped exceptions with `from e`.

## Testing

- Async test functions use explicit `@pytest.mark.asyncio` decorator (`asyncio_mode = "auto"` is NOT configured).
- Write flat `test_verb_noun_scenario` functions (no test classes) and name fixtures with `@pytest.fixture(name=...)`.
- Bug fixes start with a failing regression test: a unit test in `tests/test_registry.py` for `registry.py`, an integration test for `router.py`.
