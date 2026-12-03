# fastapi-mcp-router

[![CI](https://github.com/rcrsr/fastapi-mcp-router/actions/workflows/ci.yml/badge.svg)](https://github.com/rcrsr/fastapi-mcp-router/actions/workflows/ci.yml)
[![PyPI version](https://img.shields.io/pypi/v/fastapi-mcp-router)](https://pypi.org/project/fastapi-mcp-router/)
[![Python versions](https://img.shields.io/pypi/pyversions/fastapi-mcp-router)](https://pypi.org/project/fastapi-mcp-router/)
[![License](https://img.shields.io/pypi/l/fastapi-mcp-router)](https://github.com/rcrsr/fastapi-mcp-router/blob/main/LICENSE)

Add MCP to your existing FastAPI app. Register tools, resources, and prompts with decorators. Use `Depends()`, `Request`, and `BackgroundTasks` the same way you already do.

## Why fastapi-mcp-router

- **It's just an `APIRouter`.** Mount it like any other router. No separate framework, no new server process.
- **Your DI still works.** `Depends()`, `Request`, `BackgroundTasks` — same patterns, same middleware.
- **2 dependencies.** FastAPI and Pydantic. Nothing else.
- **No lock-in.** Tools are regular async functions. Call them from tests, CLI scripts, or other endpoints without MCP.
- **Lambda-ready.** Stateless mode + Mangum. No adapter layer.

**Use FastMCP instead** if you need STDIO transport, OpenAPI spec imports, or managed hosting.

## Install

```bash
pip install fastapi-mcp-router
```

## Quick Start

```python
from fastapi import FastAPI
from fastapi_mcp_router import MCPRouter

app = FastAPI()
mcp = MCPRouter()


@mcp.tool()
async def write_message(payload: str) -> dict:
    """Write coordination message."""
    return {"success": True, "message_id": "msg-123"}


@mcp.resource("project://{project_id}/config")
async def project_config(project_id: str) -> dict:
    return {"project_id": project_id, "env": "production"}


@mcp.prompt()
async def review_code(file_path: str, language: str = "python") -> list[dict]:
    return [{"role": "user", "content": f"Review {file_path} ({language})"}]


app.include_router(mcp, prefix="/mcp")
```

That's it. Your FastAPI app now speaks MCP over Streamable HTTP.

## What You Get

- **Protocol versions** `2026-07-28`, `2025-11-25`, `2025-06-18`, and `2025-03-26`. Legacy requests clamp down; see [Request modes](https://github.com/rcrsr/fastapi-mcp-router/blob/main/docs/router.md#request-modes).
- **Stateless `2026-07-28` core** with no `initialize` or session, plus `server/discover`. See [Request modes](https://github.com/rcrsr/fastapi-mcp-router/blob/main/docs/router.md#request-modes).
- **Multi round-trip input**: `ctx.elicit()`, `ctx.sample()`, and `ctx.list_roots()` work statelessly. See [Asking the client for input](https://github.com/rcrsr/fastapi-mcp-router/blob/main/docs/tool-context.md#asking-the-client-for-input-2026-07-28).
- **`subscriptions/listen`** streams list-changed and resource-updated notifications. See [Listening](https://github.com/rcrsr/fastapi-mcp-router/blob/main/docs/sessions.md#listening-for-notifications-2026-07-28).
- **Tasks extension** for long-running calls polled with `tasks/get`. See [Tasks](https://github.com/rcrsr/fastapi-mcp-router/blob/main/docs/tasks.md).
- **Pagination**: every `*/list` method, including `resources/templates/list`, takes a `cursor`.
- **Notifications**: `notify_tools_list_changed()` and siblings push list changes to sessions and listen streams.
- **Content blocks**: image, audio, resource link, and embedded resource results on `2025-11-25`+.
- **Icons**: validated `Icon` on tools (`title`/`icons`) and `ServerIcon` on `ServerInfo`.
- **Streamable HTTP**: JSON or SSE response based on the `Accept` header.
- **Generator tools**: return an `AsyncGenerator`; the router collects the yields into one result.
- **Sessions**: in-memory and Redis stores for stateful connections.
- **ToolContext**: one injected handle for progress, logging, sampling, elicitation, and tasks.
- **Auth**: `auth_validator` callback and OAuth 2.1 Protected Resource Metadata (RFC 9728).
- **OpenTelemetry**: spans and counters with `pip install fastapi-mcp-router[otel]`.

## Documentation

- [Quick Start](https://github.com/rcrsr/fastapi-mcp-router/blob/main/docs/quickstart.md) — install, first tool, stateful mode, Lambda
- [Documentation index](https://github.com/rcrsr/fastapi-mcp-router/blob/main/docs/README.md) — every page, grouped by task
- [Router Setup and Request Modes](https://github.com/rcrsr/fastapi-mcp-router/blob/main/docs/router.md) — the three request modes
- [API Reference](https://github.com/rcrsr/fastapi-mcp-router/blob/main/docs/reference.md) — all 36 exports
- [Protocol Reference](https://github.com/rcrsr/fastapi-mcp-router/blob/main/docs/protocol.md) — methods, validation, status and error codes
- [Examples](https://github.com/rcrsr/fastapi-mcp-router/blob/main/examples/README.md) — runnable servers for stateful, stateless input, and tasks
- [Changelog](https://github.com/rcrsr/fastapi-mcp-router/blob/main/CHANGELOG.md) — release notes and breaking changes, including the 0.4.0 Roots removal

## License

MIT
