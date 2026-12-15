# fastapi-mcp-router

[![CI](https://github.com/rcrsr/fastapi-mcp-router/actions/workflows/ci.yml/badge.svg)](https://github.com/rcrsr/fastapi-mcp-router/actions/workflows/ci.yml)
[![MCP conformance](https://github.com/rcrsr/fastapi-mcp-router/actions/workflows/conformance.yml/badge.svg)](https://github.com/rcrsr/fastapi-mcp-router/actions/workflows/conformance.yml)
[![PyPI version](https://img.shields.io/pypi/v/fastapi-mcp-router)](https://pypi.org/project/fastapi-mcp-router/)
[![Python versions](https://img.shields.io/pypi/pyversions/fastapi-mcp-router)](https://pypi.org/project/fastapi-mcp-router/)
[![License](https://img.shields.io/pypi/l/fastapi-mcp-router)](LICENSE)
[![Author of Record](https://authorofrecord.org/version/0/1/badge.svg)](AUTHOR-OF-RECORD.txt)

Add MCP to the FastAPI app you already run. The MCP endpoint is an `APIRouter`: mount it with `include_router()`, and tools use the same `Depends()`, `Request`, and `BackgroundTasks` as your routes.

## Why fastapi-mcp-router

- **It is an `APIRouter`, not a second app.** One `include_router()` call. No mounted sub-app, no lifespan wiring, no separate server process. Your middleware and route dependencies apply to MCP requests.
- **FastAPI dependency injection works in tools.** Reuse the `Depends()` functions that already give your routes a database session or the current user. See [Dependencies](docs/tools.md#dependencies).
- **Nothing new to install.** The only requirements are FastAPI and Pydantic, which your app already has. Redis and OpenTelemetry are opt-in extras.
- **Current spec, verified.** Serves `2026-07-28` (stateless) down to `2025-03-26` from one endpoint. Passes every server scenario of the [official MCP conformance suite](https://github.com/modelcontextprotocol/conformance) for `2025-06-18`, `2025-11-25`, and `2026-07-28` with zero expected failures. Each run's job summary on the [Conformance workflow](https://github.com/rcrsr/fastapi-mcp-router/actions/workflows/conformance.yml) shows the per-version scenario and check counts. Reproduce it with `bash conformance/run.sh`.
- **Runs on AWS Lambda.** Stateless, so no sticky routing. Wrap the app with Mangum and pass an `AuthConfig` ([AWS Lambda](docs/operations.md#aws-lambda)).
- **Safe defaults.** `Origin` validation is on by default, sessions and tasks are bound to the caller that created them, only loopback clients connect without an `AuthConfig`, POST bodies are capped at 4 MiB and sessions at 10,000, and unhandled exception text is logged instead of returned to clients.
- **No lock-in.** Tools are regular async functions. Call them from tests, scripts, or other endpoints without MCP.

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

- **Protocol versions** `2026-07-28`, `2025-11-25`, `2025-06-18`, and `2025-03-26`. Legacy `initialize` clamps down, and a legacy header must match a version exactly; see [Request modes](docs/router.md#request-modes). Lowest version `2025-03-26`; `2024-11-05` is not served ([details](docs/protocol.md#protocol-version-negotiation)).
- **Stateless `2026-07-28` core** with no `initialize` or session, plus `server/discover`. See [Request modes](docs/router.md#request-modes).
- **Multi round-trip input**: `ctx.elicit()`, `ctx.sample()`, and `ctx.list_roots()` work statelessly. See [Asking the client for input](docs/tool-context.md#asking-the-client-for-input-2026-07-28).
- **`subscriptions/listen`** streams list-changed and resource-updated notifications. See [Listening](docs/sessions.md#listening-for-notifications-2026-07-28).
- **Tasks extension** for long-running calls polled with `tasks/get`, with an in-memory or Redis task store. See [Tasks](docs/tasks.md).
- **Pagination**: every `*/list` method, including `resources/templates/list`, takes a `cursor`.
- **Notifications**: `notify_tools_list_changed()` and siblings push list changes to sessions and listen streams.
- **Content blocks**: image, audio, and embedded resource results on every protocol version; resource links degrade to text on `2025-03-26`.
- **Icons**: validated `Icon` on tools (`title`/`icons`) and `ServerIcon` on `ServerInfo`.
- **Streamable HTTP**: JSON or SSE response based on the `Accept` header.
- **Generator tools**: write the tool as an async generator (`async def` with `yield`); the router collects the yields into one result.
- **Sessions**: in-memory and Redis stores for stateful connections.
- **ToolContext**: one injected handle for progress, logging, sampling, elicitation, and tasks.
- **Auth**: `auth=AuthConfig(validator=...)` callback and OAuth 2.1 Protected Resource Metadata (RFC 9728).
- **Origin validation**: on by default; allow browser origins with `allowed_origins`. See [Origin Validation](docs/auth.md#origin-validation).
- **OpenTelemetry**: spans and counters with `pip install fastapi-mcp-router[otel]`.

## How It Compares

For a team adding MCP to an existing FastAPI app. Facts are from each project's documentation, package metadata, and conformance baseline on 2026-12-03.

| | fastapi-mcp-router | [FastMCP](https://github.com/PrefectHQ/fastmcp) 4.2.6 | [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk) 2.3.0 |
|---|---|---|---|
| Integration with a FastAPI app | `include_router()` | Mounted ASGI app; host app must adopt its lifespan | Mounted ASGI app; host app must run its session manager |
| FastAPI `Depends()` in tools | Yes: FastAPI's own solver, including `yield`, nested `Depends()`, and `dependency_overrides` ([#82](https://github.com/rcrsr/fastapi-mcp-router/issues/82)) | No, its own `Depends` | No |
| Required packages beyond FastAPI and Pydantic | 0 | Installs 61 packages in a clean environment | 13 required packages |
| Tasks extension (`io.modelcontextprotocol/tasks`) | Yes | Yes, in the separate `fastmcp-tasks` package | Not implemented |
| `Origin` validation | On by default | Off by default | On by default |
| Server conformance expected failures | 0 | 3 | 0 |

**Choose something else when you need:**

- **STDIO transport or an MCP client library.** This library is an HTTP server only. FastMCP and the SDK ship both.
- **A built-in OAuth server, OAuth proxy, or identity-provider integrations.** This library validates credentials through your `AuthConfig.validator` and serves Protected Resource Metadata; it does not issue tokens or register clients. FastMCP has these built in.
- **Tools generated from an OpenAPI spec or from existing endpoints.** Tools here are written by hand, by design: a tool serves a model and an endpoint serves a developer. See [Designing Tools](docs/tool-design.md). FastMCP imports OpenAPI specs.
- **Server composition, proxying, or managed hosting.** FastMCP provides them.

**Status:** Beta. Breaking changes are possible before 1.0 and are marked BREAKING in the [changelog](CHANGELOG.md).

## Documentation

- [Concepts](docs/concepts.md) — MCP in 5 minutes for FastAPI developers
- [Quick Start](docs/quickstart.md) — install, first tool, stateful mode, Lambda
- [Documentation index](docs/README.md) — every page, grouped by task
- [Router Setup and Request Modes](docs/router.md) — the three request modes
- [Designing Tools](docs/tool-design.md) — why tools are not endpoints, with a worked example
- [Testing Your Tools](docs/testing.md) — call a tool from a test with `tool_call_request()`
- [API Reference](docs/reference.md) — every public export
- [Stability](docs/stability.md) — what 1.0 promises and how deprecation works
- [Protocol Reference](docs/protocol.md) — methods, validation, status and error codes
- [Examples](examples/README.md) — runnable servers for stateful, stateless input, and tasks
- [Contributing](docs/contributing.md) — development setup and checks
- [Changelog](CHANGELOG.md) — release notes and breaking changes, including the 0.4.0 Roots removal

## License

MIT

This project has an [author of record](AUTHOR-OF-RECORD.txt).
