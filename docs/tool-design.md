# Designing Tools: Why Tools Are Not Endpoints

This page states a design principle of fastapi-mcp-router and the reasons behind it. Read it before you expose an existing REST API over MCP.

## The principle

**A tool is written for a model. An endpoint is written for a developer. Write tools by hand.**

fastapi-mcp-router does not generate tools from your routes or from an OpenAPI document. That is intentional. The library gives a tool the same building blocks as a route (`Depends()`, `Request`, your service layer), so writing one costs a few lines. What it leaves to you is the part that cannot be generated: deciding what the model should be able to do.

## Where the principle comes from

The principle follows Anthropic's published guidance, [Writing effective tools for agents](https://www.anthropic.com/engineering/writing-tools-for-agents) (2025-09-11). The post makes five points that apply directly here:

1. **Choose the right tools.** Tools that only wrap existing API endpoints perform poorly. Build a small number of tools around the workflows that matter, and let one tool carry out several operations.
2. **Namespace tools.** Group related tools under a shared prefix so the model can tell them apart.
3. **Return meaningful context.** Return the fields the model needs, with names a person would recognise, in place of internal identifiers.
4. **Keep responses token-efficient.** Paginate, filter, or truncate with sensible defaults, and write errors that say how to fix the call.
5. **Write descriptions with care.** Describe the tool as you would to a new team member, and name parameters unambiguously.

The MCP specification itself is neutral. It defines a tool as a function the model chooses to call and does not mention REST. This page describes recommended practice, not a protocol rule.

## How an endpoint and a tool differ

| | REST endpoint | MCP tool |
|---|---|---|
| Caller | Code written by a developer | A model choosing at run time |
| Documentation is read | Once, by a person | On every request, by the model |
| Unit of work | One resource and one verb | One task the user wants done |
| Response | The complete record | The fields needed for the next step |
| Failure | A status code for a program | A message the model can act on |
| Cost of a large response | Bandwidth | Context tokens, on every call |

A one-to-one mapping carries the left column into a setting that needs the right column. The model receives many low-level tools, must chain them in the correct order, and spends context on fields it never uses.

## Worked example

An existing API exposes three endpoints:

```
GET /customers/{customer_id}
GET /customers/{customer_id}/orders
GET /customers/{customer_id}/tickets
```

A generated mapping produces three tools. To answer "what is going on with this customer?", the model must find the customer's ID, call all three, and read every field of every record.

A hand-written tool answers the question in one call. It reuses the functions and dependencies the routes already use:

```python
from fastapi import Depends, FastAPI

from fastapi_mcp_router import MCPRouter, ToolError

app = FastAPI()
mcp = MCPRouter()


# Existing route: unchanged.
@app.get("/customers/{customer_id}/orders")
async def list_orders(customer_id: str, db=Depends(get_db)) -> list[dict]:
    return await orders_for(db, customer_id)


# New tool: one task, same service layer, same dependency.
@mcp.tool(
    annotations={"readOnlyHint": True},
    input_schema={
        "type": "object",
        "properties": {
            "email": {
                "type": "string",
                "description": "The customer's email address, for example ana@example.com.",
            },
            "recent_limit": {
                "type": "integer",
                "description": "How many recent orders and open tickets to include.",
                "default": 5,
            },
        },
        "required": ["email"],
    },
)
async def customer_summary(email: str, recent_limit: int = 5, db=Depends(get_db)) -> dict:
    """Summarise one customer: who they are, their recent orders, and their open support tickets.

    Use this first for any question about a specific customer.
    """
    customer = await customer_by_email(db, email)
    if customer is None:
        raise ToolError(
            message=f"No customer has the email {email}. Check the spelling, or ask the user for the address on the account.",
        )
    orders = await orders_for(db, customer["id"])
    tickets = await open_tickets_for(db, customer["id"])
    return {
        "name": customer["name"],
        "plan": customer["plan"],
        "recent_orders": [
            {"placed": o["created_at"], "total": o["total"], "status": o["status"]} for o in orders[:recent_limit]
        ],
        "open_tickets": [{"subject": t["subject"], "opened": t["created_at"]} for t in tickets[:recent_limit]],
    }


app.include_router(mcp, prefix="/mcp")
```

`get_db`, `orders_for`, `customer_by_email`, and `open_tickets_for` stand for code your app already has.

What changed between the endpoints and the tool:

- **One task.** Three calls become one, and the model no longer needs to sequence them.
- **Natural input.** The tool takes an email address. The endpoints take an internal ID the model would first have to look up.
- **Trimmed output.** The tool returns 2 customer fields and at most `recent_limit` rows per list, not three full records.
- **Actionable error.** `ToolError` returns `isError: true` with text that tells the model what to do next. See [Error Handling](tools.md#error-handling).
- **Declared intent.** `readOnlyHint` tells the client the tool changes nothing. See [Tool Annotations](tools.md#tool-annotations).

The explicit `input_schema` is optional: the router generates a schema from the signature and leaves `Depends()` parameters out of it. It is written out here because it is where parameter descriptions for the model belong. See [Explicit Schemas](tools.md#explicit-schemas).

## Checklist for a new tool

1. **Name the task.** Write the user request the tool answers. If you can only name a resource and a verb, keep looking.
2. **Count the calls.** If the model needs several tools in a fixed order to finish one task, merge them.
3. **Take inputs a person would give.** Prefer an email, a name, or a date over a database ID.
4. **Return what the next step needs.** Drop internal IDs, audit columns, and nested records nobody asked for. Cap list lengths.
5. **Make errors instructive.** Raise `ToolError` with the reason and the fix.

## When an endpoint is not a tool at all

- **Read-only data addressed by a stable identifier** often fits a resource. A resource is selected by the client application, not called by the model. See [Resources](resources-prompts.md#resources).
- **Administrative and internal endpoints** usually should not be exposed. Leaving them out is the simplest access control.

## When a direct mapping is reasonable

A direct mapping loses little when the API is small and its endpoints already match tasks, for example `POST /search` or `POST /reports/run`. Register those as tools that call the same service function as the route, and still write the description and parameter names for a model.

## What this means for migration

If you come from a library that exposes routes as tools automatically, you do not port the tool list. You choose the tasks worth supporting and write a tool for each, reusing your dependencies and service functions as shown above. Expect fewer tools than you had endpoints.
