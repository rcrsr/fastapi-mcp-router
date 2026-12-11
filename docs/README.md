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

## Contributing

Setup, checks, and the pull request flow are in [Contributing](contributing.md).
