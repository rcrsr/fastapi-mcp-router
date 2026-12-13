# Concepts

Read this page first if you know FastAPI but are new to the Model Context Protocol (MCP). It defines the terms every other page uses. It takes about 5 minutes.

## What MCP Is

MCP is a JSON-RPC 2.0 protocol that lets an AI application, the **client**, use capabilities your app exposes, the **server**. Clients include Claude Desktop, Claude Code, IDE assistants, and agent frameworks. The client connects to your server, asks what it offers, and calls it when the model decides to.

fastapi-mcp-router makes your FastAPI app an MCP server. It adds one endpoint, usually `/mcp`, that answers JSON-RPC requests over HTTP POST. MCP calls this transport **Streamable HTTP**: each POST gets a JSON response, or a Server-Sent Events (SSE) stream when the server has several messages to send.

## What a Server Offers

| Primitive | Who decides to use it | What it is | Decorator |
|-----------|----------------------|------------|-----------|
| **Tool** | The model | A function the model calls to act or look something up, such as `search_orders` | `@mcp.tool()` |
| **Resource** | The application or user | Read-only data addressed by a URI, such as `project://42/config` | `@mcp.resource()` |
| **Prompt** | The user | A reusable message template, such as a code review prompt | `@mcp.prompt()` |

Most servers start with tools. A tool is not a REST endpoint with a new name: it is written for a model, not a developer. [Designing Tools](tool-design.md) explains the difference.

## Protocol Versions: Legacy and Stateless

MCP versions are dates. The router serves two generations from the same endpoint, and picks one per request from the version the client sends.

| Generation | Versions | How a client connects |
|------------|----------|-----------------------|
| **Legacy** | `2025-03-26`, `2025-06-18`, `2025-11-25` | Sends `initialize` first. The server can keep a session between requests. |
| **Stateless** | `2026-07-28` | No `initialize` and no session. Every request carries what the server needs. |

"Legacy" here means "the session-based design", not "deprecated". The router supports both generations fully, and many clients still send a `2025-*` version. You write tools once; the same tool code runs on both generations.

## Stateless and Stateful Servers

A legacy request runs stateless unless you pass `sessions=SessionConfig(store=...)`:

- **Stateless (the default):** Every request stands alone. This runs on AWS Lambda and behind any load balancer.
- **Stateful:** `sessions=SessionConfig(store=...)` keeps a session per client. The server can then push notifications and ask the client questions mid-call. See [Sessions](sessions.md).

A `2026-07-28` request is always stateless, but it can still ask the client for input through a retry loop. See [Asking the client for input](tool-context.md#asking-the-client-for-input-2026-07-28).

[Request Modes](router.md#request-modes) has the exact rules in one table. Other pages link to it.

## ToolContext

A tool that needs to talk to the client while it runs declares a `ToolContext` parameter. Through it the tool reports progress, sends log messages, asks the client's model a question (**sampling**), or asks the user for input (**elicitation**). What works depends on the request mode. See [ToolContext](tool-context.md).

## Security Defaults

The router is safe to run before you configure anything, which means some requests fail until you do:

- **Authentication:** Without an `AuthConfig`, the router accepts only clients on the same machine that send an `X-API-Key` or `Authorization: Bearer` header. Any value works locally. Everyone else gets HTTP 401. Pass `auth=AuthConfig(validator=...)` before you deploy. See [Authentication](auth.md).
- **Origin validation:** Browser requests from an origin other than `localhost` get HTTP 403 until you list it in `allowed_origins`. Requests without an `Origin` header, such as curl, pass. See [Origin Validation](auth.md#origin-validation).
- **Ownership:** Sessions and tasks belong to the caller that created them. See [Session Ownership](sessions.md#session-ownership).

## Next Steps

- [Quick Start](quickstart.md) serves your first tool.
- [Tools](tools.md) covers schemas, dependencies, results, and errors.
- The [documentation index](README.md) lists every page.
