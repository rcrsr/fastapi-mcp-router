"""Stateless 2026-07-28 server with the tasks extension.

Start with: uvicorn examples.tasks:app --reload

`build_report` calls `ctx.start_task()`, so `tools/call` returns a task id at once.
The client polls `tasks/get` until the status is `completed`. Tasks live in process
memory here; run one worker or pass `tasks=TaskConfig(store=...)` with a shared store.
"""

import asyncio

from fastapi import FastAPI

from fastapi_mcp_router import TASKS_EXTENSION, MCPRouter, ServerInfo, ToolContext

app = FastAPI(title="MCP Tasks Example")

mcp = MCPRouter(
    server_info=ServerInfo(name="tasks-example", version="0.1.0"),
    extensions={TASKS_EXTENSION: {}},
)


@mcp.tool(task_support="optional")
async def build_report(ctx: ToolContext, topic: str, seconds: int = 2) -> str:
    """Build a report in the background and return it when done."""
    await ctx.start_task()
    await asyncio.sleep(seconds)
    return f"Report on {topic}"


app.include_router(mcp, prefix="/mcp")
