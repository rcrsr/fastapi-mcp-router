"""Stateless 2026-07-28 server that asks the client for input (multi round-trip).

Start with: uvicorn examples.stateless_input:app --reload

The `greet` tool asks the user for a name. The first `tools/call` returns an
`input_required` result; the client retries with `inputResponses` and the echoed
`requestState`. See examples/README.md for the curl requests.
"""

import os

from fastapi import FastAPI

from fastapi_mcp_router import MCPRouter, ServerInfo, StatelessConfig, ToolContext

app = FastAPI(title="MCP Stateless Input Example")

# Every worker must share this secret, or a retry that lands on another worker fails.
# The fallback is for local demos only.
_SECRET = os.environ.get("MCP_REQUEST_STATE_SECRET", "demo-secret-change-me-0123456789abcdef")

mcp = MCPRouter(
    server_info=ServerInfo(name="stateless-input-example", version="0.1.0"),
    stateless=StatelessConfig(request_state_secret=_SECRET),
)

NAME_SCHEMA: dict[str, object] = {
    "type": "object",
    "properties": {"name": {"type": "string"}},
    "required": ["name"],
}


@mcp.tool()
async def greet(ctx: ToolContext) -> str:
    """Ask the user for their name, then greet them."""
    answer = await ctx.elicit("What is your name?", NAME_SCHEMA, key="user_name")
    if answer["action"] != "accept":
        return "No name given."
    return f"Hello, {answer['content']['name']}!"


app.include_router(mcp, prefix="/mcp")
