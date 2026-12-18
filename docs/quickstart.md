# Quick Start

Install the package, register a tool, and serve it over HTTP in under 5 minutes. New to MCP? Read [Concepts](concepts.md) first; it defines tools, resources, prompts, and the protocol versions in about 5 minutes.

## Prerequisites

- Python 3.11+
- FastAPI 0.121.0+
- An ASGI server (uvicorn recommended)

## Install

With [uv](https://docs.astral.sh/uv/):

```bash
uv add fastapi-mcp-router uvicorn

# With OpenTelemetry support
uv add 'fastapi-mcp-router[otel]' uvicorn
```

With pip:

```bash
pip install fastapi-mcp-router uvicorn

# With OpenTelemetry support
pip install 'fastapi-mcp-router[otel]' uvicorn
```

## Minimal Server

Create `server.py`:

```python
from fastapi import FastAPI
from fastapi_mcp_router import MCPRouter

app = FastAPI()
mcp = MCPRouter()


@mcp.tool()
async def greet(name: str) -> str:
    """Greet a user by name."""
    return f"Hello, {name}!"


app.include_router(mcp, prefix="/mcp")
```

Start the server:

```bash
uv run uvicorn server:app --reload

# Without uv
uvicorn server:app --reload
```

The MCP endpoint is now at `http://localhost:8000/mcp`.

## Send a Credential Header

Every request in this guide sends `X-API-Key: dev`. Without it the server answers HTTP 401.

The router is locked down by default. With no `auth=` configured, it accepts only clients on the same machine that send an `X-API-Key` or `Authorization: Bearer` header. The value is not checked, so any string works for local development. Remote clients, proxied requests, and AWS Lambda always get 401 until you add `auth=AuthConfig(validator=...)`; see [Authentication](auth.md).

## Test with MCP Inspector

```bash
npx @modelcontextprotocol/inspector
```

1. Set transport to **Streamable HTTP**.
2. Set URL to `http://localhost:8000/mcp`.
3. Under the authentication settings, add a custom header `X-API-Key` with value `dev`.
4. Click **Connect**, then open the **Tools** tab and run `greet`.

## Test with curl

Initialize the connection. This step is optional without a session store, but it shows what the server offers:

```bash
curl -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "MCP-Protocol-Version: 2025-06-18" \
  -H "X-API-Key: dev" \
  -d '{
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
      "protocolVersion": "2025-06-18",
      "clientInfo": {"name": "curl-test", "version": "1.0"},
      "capabilities": {}
    }
  }'
```

Call the tool. Without `sessions=` the server is stateless, so no session header is needed. The response is `{"jsonrpc":"2.0","id":2,"result":{"content":[{"type":"text","text":"Hello, World!"}]}}`:

```bash
curl -X POST http://localhost:8000/mcp \
  -H "Content-Type: application/json" \
  -H "MCP-Protocol-Version: 2025-06-18" \
  -H "X-API-Key: dev" \
  -d '{
    "jsonrpc": "2.0",
    "id": 2,
    "method": "tools/call",
    "params": {
      "name": "greet",
      "arguments": {"name": "World"}
    }
  }'
```

## Add a Resource

Add this to `server.py` from [Minimal Server](#minimal-server), after the `greet` tool and before `app.include_router(...)`; `--reload` picks it up.

```python
@mcp.resource("config://{key}")
async def get_config(key: str) -> str:
    """Read a configuration value."""
    store = {"debug": "true", "version": "1.0"}
    return store.get(key, "unknown")
```

## Add a Prompt

Add this to `server.py` from [Minimal Server](#minimal-server), after the `greet` tool and before `app.include_router(...)`; `--reload` picks it up.

```python
@mcp.prompt()
async def review_code(language: str, style: str = "concise") -> list[dict]:
    """Generate a code review prompt."""
    return [{"role": "user", "content": f"Review this {language} code. Be {style}."}]
```

## Enable Stateful Mode

You need stateful mode only when the server pushes notifications to clients or asks a `2025-*` client for input mid-call. It adds sessions, and progress notifications for `2025-*` clients, and it rules out AWS Lambda.

In `server.py` from [Minimal Server](#minimal-server), this replaces `mcp = MCPRouter()` and its import line.

```python
from fastapi_mcp_router import InMemorySessionStore, MCPRouter, SessionConfig

mcp = MCPRouter(
    sessions=SessionConfig(store=InMemorySessionStore(ttl_seconds=3600)),
)
```

POST requests with `Accept: text/event-stream` return SSE responses. Without that header, POST returns JSON. To also register a legacy GET SSE endpoint, set `legacy_sse=True` on the `SessionConfig`. See [Sessions, Streams, and Notifications](sessions.md).

`2025-*` requests now need a session: send the `initialize` request above first, then add its `Mcp-Session-Id` response header to later calls.

## Deploy to AWS Lambda

Install Mangum with `uv add mangum` or `pip install mangum`, then wrap the app for Lambda. Lambda needs a stateless mode, so do not pass `sessions=`. Lambda never sees a loopback client, so without an `AuthConfig` every request gets 401; see [Authentication](auth.md).

```python
import os
import secrets

from fastapi import Request
from mangum import Mangum

from fastapi_mcp_router import AuthConfig, MCPRouter

API_KEY = os.environ["MCP_API_KEY"]


async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
    # Compare bytes: compare_digest raises TypeError on non-ASCII str.
    return api_key is not None and secrets.compare_digest(api_key.encode(), API_KEY.encode())


# Replaces `mcp = MCPRouter()` above.
mcp = MCPRouter(auth=AuthConfig(validator=auth_validator))

handler = Mangum(app, lifespan="off")
```

See [Deployment and Operations](operations.md) before you run more than one container.

## Next Steps

- [Concepts](concepts.md) defines the terms the other pages use.
- [Router Setup and Request Modes](router.md) explains the three request modes every other page refers to.
- [Tools](tools.md) covers schemas, injection, result types, and errors.
- [Authentication](auth.md) replaces the loopback-only header-presence check with real validation.
- [Examples](../examples/README.md) has runnable servers for stateful sessions, stateless input, and tasks.
- The [documentation index](README.md) lists every page.
