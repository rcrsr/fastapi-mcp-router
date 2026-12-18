# Documentation

fastapi-mcp-router adds the Model Context Protocol (MCP) to a FastAPI app. Start with the Quick Start, then open the page for the feature you need.

## Start here

| Page | Read it when you want to |
|------|--------------------------|
| [Concepts](concepts.md) | Learn the MCP terms the other pages use: tools, resources, prompts, and legacy versus stateless versions |
| [Quick Start](quickstart.md) | Install the package and serve your first tool in 5 minutes |
| [Router Setup and Request Modes](router.md) | Create a router and understand legacy stateless, legacy stateful, and `2026-07-28` requests |

## Build features

| Page | Read it when you want to |
|------|--------------------------|
| [Designing Tools](tool-design.md) | Decide what to expose as a tool before wrapping an existing REST API |
| [Tools](tools.md) | Register tools, shape schemas and results, and raise errors |
| [Resources, Prompts, and Completions](resources-prompts.md) | Expose data, prompt templates, and argument completion |
| [ToolContext](tool-context.md) | Report progress, log, sample, or ask the user for input from a tool |
| [Tasks](tasks.md) | Run a long tool call in the background and let the client poll it |
| [Sessions, Streams, and Notifications](sessions.md) | Keep stateful sessions, stream over SSE, or push list-changed notifications |

## Run in production

| Page | Read it when you want to |
|------|--------------------------|
| [Authentication and Access Control](auth.md) | Validate credentials, hide tools per request, and rate limit |
| [Testing Your Tools](testing.md) | Call a tool from a test with `tool_call_request()` on any protocol version, and check a custom session or task store against the contract suite |
| [Deployment and Operations](operations.md) | Deploy to Lambda or several workers, shut down cleanly, and trace with OpenTelemetry |

## Look things up

| Page | Contents |
|------|----------|
| [API Reference](reference.md) | Every public class, function, and type alias |
| [Protocol Reference](protocol.md) | Methods, version negotiation, request validation, HTTP status codes, and error codes |
| [Stability](stability.md) | What the 1.0 versioning promises cover, deprecation, and supported Python versions |
| [Design Decisions](design-decisions.md) | Deliberate behavior that can look like a bug or a gap, with the reason for each |
| [Examples](../examples/README.md) | Runnable servers with curl requests |
| [Changelog](../CHANGELOG.md) | Release notes and breaking changes |

## Features

- **Protocol versions** `2026-07-28`, `2025-11-25`, `2025-06-18`, and `2025-03-26`; `2024-11-05` is not served. An `initialize` request negotiates down to the nearest supported version. An unsupported `MCP-Protocol-Version` header gets HTTP 400. See [Version negotiation](protocol.md#protocol-version-negotiation).
- **Stateless `2026-07-28` core** with no `initialize` or session, plus `server/discover`. See [Request modes](router.md#request-modes).
- **Multi round-trip input**: `ctx.elicit()`, `ctx.sample()`, and `ctx.list_roots()` work statelessly. See [Asking the client for input](tool-context.md#asking-the-client-for-input-2026-07-28).
- **`subscriptions/listen`** streams list-changed and resource-updated notifications. See [Listening](sessions.md#listening-for-notifications-2026-07-28).
- **Tasks extension** for long-running calls polled with `tasks/get`, with an in-memory or Redis task store. See [Tasks](tasks.md).
- **Pagination**: every `*/list` method, including `resources/templates/list`, takes a `cursor`.
- **Notifications**: `notify_tools_list_changed()` and its resource and prompt counterparts push list changes to sessions and listen streams.
- **Content blocks**: image, audio, and embedded resource results on every protocol version; resource links degrade to text on `2025-03-26`.
- **Icons**: validated `Icon` on tools (`title`/`icons`) and `ServerIcon` on `ServerInfo`.
- **Streamable HTTP**: each POST gets a JSON response or a Server-Sent Events (SSE) stream. SSE needs `Accept: text/event-stream`, plus a session store on legacy versions. See [Request modes](router.md#request-modes).
- **Generator tools**: write the tool as an async generator (`async def` with `yield`); the router collects the yields into one result.
- **Sessions**: in-memory and Redis stores for stateful connections.
- **ToolContext**: one injected handle for progress, logging, sampling, elicitation, and tasks.
- **Auth**: `auth=AuthConfig(validator=...)` callback and OAuth 2.1 Protected Resource Metadata (RFC 9728).
- **Origin validation**: on by default; allow browser origins with `allowed_origins`. See [Origin Validation](auth.md#origin-validation).
- **OpenTelemetry**: spans and counters with `uv add 'fastapi-mcp-router[otel]'` or `pip install 'fastapi-mcp-router[otel]'`.

## Contributing

Setup, checks, and the pull request flow are in [Contributing](contributing.md).
