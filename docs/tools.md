# Tools

Read this page when you write a tool. A tool is an async function the model can call; the decorator turns its signature into the JSON Schema the model sees. This page covers registration, schemas, `Depends()` injection, result types, and errors. Before you wrap an existing endpoint, read [Designing Tools](tool-design.md).

## Registration

Decorate any async function with `@mcp.tool()`. The decorator:

1. Extracts the function name as the tool name (override with `name=`)
2. Uses the docstring as the description (override with `description=`)
3. Auto-generates a JSON Schema from the function signature using Pydantic `TypeAdapter`

Registration rules, each raising at registration:

- **Parentheses:** Write `@mcp.tool()`. A bare `@mcp.tool` raises `TypeError`.
- **Name:** A tool name is 1-128 ASCII characters from `A-Z a-z 0-9 _ - .`. A function name or `name=` outside that set, including `name=""`, raises `ValueError`; pass `name=` to rename.
- **Unique:** A name already registered raises `ValueError`; the first registration is kept and the second does not replace it.

```python
@mcp.tool()
async def create_task(
    title: str,
    priority: int = 1,
    tags: list[str] | None = None,
) -> dict:
    """Create a task with optional priority and tags."""
    return {"title": title, "priority": priority, "tags": tags or []}
```

The generated input schema:

```json
{
  "type": "object",
  "properties": {
    "title": {
      "title": "Title",
      "type": "string"
    },
    "priority": {
      "default": 1,
      "title": "Priority",
      "type": "integer"
    },
    "tags": {
      "anyOf": [
        {
          "items": {
            "type": "string"
          },
          "type": "array"
        },
        {
          "type": "null"
        }
      ],
      "default": null,
      "title": "Tags"
    }
  },
  "required": [
    "title"
  ],
  "additionalProperties": false
}
```

Pydantic adds a `title` to each property, except one that is only a `$ref` to a nested model; the generated root has no `title` or `$schema`.

## Supported Type Hints

Schema generation supports all standard Python types:

- `str`, `int`, `bool`, `float`
- `list[T]`, `dict[K, V]`, `tuple[T, ...]`
- `Optional[T]` / `T | None`
- `Literal["a", "b"]` (produces `enum`)
- `Union[str, int]`
- Pydantic `BaseModel` subclasses (nested objects)

## Tool Annotations

Tool annotations give clients hints about a tool's behavior. Clients must not treat them as security guarantees. See [ToolAnnotations](reference.md#toolannotations) for the fields.

```python
from fastapi_mcp_router import ToolAnnotations


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True))
async def get_status() -> dict:
    """Read-only status check."""
    return {"healthy": True}
```

## Titles and Icons

`title=` is a display label, separate from `name` and from `ToolAnnotations.title`; it is sent in `tools/list` on every protocol version. `icons=` takes a list of [`Icon`](reference.md#icon) and is sent only on `2025-11-25` and later; a dict raises `ValueError`. Only [`MCPRouter.tool()`](reference.md#tool) takes `title=`; `resource()` and `prompt()` take `icons=` only.

```python
from fastapi_mcp_router import Icon


@mcp.tool(title="Server Status", icons=[Icon(src="https://example.com/status.png")])
async def get_status() -> dict:
    """Read-only status check."""
    return {"healthy": True}
```

## Output Schemas

Structured content enables typed tool results. Pass a Pydantic model class as `output_schema`; a `RootModel` subclass describes a result that is not an object:

```python
from pydantic import BaseModel


class Score(BaseModel):
    score: float


@mcp.tool(output_schema=Score)
async def analyze(text: str) -> dict:
    """Analyze text and return a score."""
    return {"score": 0.95}
```

When `output_schema` is set, `tools/call` returns both `structuredContent` and backward-compatible text `content`. Without it, results are text content only.

- **`2026-07-28`:** `structuredContent` may be any JSON value (object, array, or scalar).
- **`2025-11-25` and `2025-06-18`:** structured content must be an object. An `outputSchema` whose top-level `type` is not `object` is omitted from `tools/list`, and a non-object result is text only. A schema without `type` (`$ref`, `oneOf`) is kept. A tool-supplied raw dict whose `structuredContent` is not an object has that key dropped.
- **`2025-03-26`:** `outputSchema` and `structuredContent` are omitted, including on requests with no session and no version header. A tool-supplied raw dict has its `structuredContent` dropped whatever the value's type.
- **Dropped `structuredContent`:** On every version that drops a tool-supplied `structuredContent`, a dict whose `content` is missing or an empty list gets one text block holding the value (a string as-is, anything else as JSON). Any other `content` is returned unchanged.
- **Returned instances:** A model instance the tool returns (an instance of the `output_schema` model or a subclass) is not validated again, so validators never rerun and a value is never transformed twice. It is only dumped through the declared model, and a value of the wrong type at any depth returns `-32603` "Tool result does not match its output schema". So does an instance that holds a type Pydantic cannot serialize, a self-referential value, or nesting past the recursion limit. An instance built with `model_construct()` or changed later is therefore checked for types, not for constraints such as `ge`, `pattern` or `min_length`, at any depth. A required field that `model_construct()` left unset is omitted from `structuredContent` and the text block. Return a dict or plain value if you want the router to validate it. A model instance nested inside a dict result is serialized as it is, and a nested type mismatch there gives the `Tool result is not JSON-serializable` error below. The same applies to a dict or plain value the router validates itself: if dumping it through the model raises a serializer warning, the result is the `Tool result is not JSON-serializable` tool error (`isError: true`), not `-32603`; only an instance the tool returns maps that condition to `-32603`.
- **Structured content without `content`:** A raw dict result that has `structuredContent` and no `content` key gets one JSON text block, also on versions that keep `structuredContent`. An explicit `content: []` is kept as given on those versions.
- **No `ToolResponse`:** A tool with `output_schema` cannot return a `ToolResponse` (see [Content Blocks](#content-blocks)). A `ToolResponse` return annotation raises `ValueError` at registration, and a `ToolResponse` returned at call time is a `-32603` error. Return the structured value, and report errors with `ToolError`.
- **Explicit only:** The schema is never inferred from the return annotation; only `output_schema=Model` produces one. The advertised `outputSchema` is `Model.model_json_schema(mode="serialization")`, computed once at registration, so computed fields and serialized types such as `Decimal` match what the tool sends. A dict, an instance, or any non-model value raises `ValueError` at registration, as does a model that cannot produce a JSON schema, and a model that declares no fields (a bare `BaseModel`, a bare `RootModel`, or a model with neither fields nor computed fields). A generator tool needs a model whose root schema is an array, such as `RootModel[list[Item]]`.
- **JSON conversion:** Results are converted as a FastAPI route converts its return value, with `pydantic_core.to_jsonable_python`. A Pydantic model becomes its by-alias JSON dump, and dataclasses, `datetime`, `UUID`, `Enum`, `Decimal`, sets and tuples become JSON, at any depth. This includes a wire-format dict the tool returns itself (one with a `structuredContent` key). `NaN`, `Infinity`, a self-referential value, and a type Pydantic cannot serialize give an `isError: true` result on every protocol version. The message is the fixed `Tool result is not JSON-serializable`; the exception type goes to the server log. This does not cover an `output_schema` instance the tool returns: one that holds a type Pydantic cannot serialize, a self-referential value, or nesting past the recursion limit gives `-32603` (see Returned instances). `NaN` or infinity in a field typed `float` gives the `Tool result is not JSON-serializable` result. In a field typed `Any` with an `output_schema`, Pydantic writes `null` instead.
- **Validation:** Each structured result that is not an instance of the model is validated against the model before it is sent. `structuredContent` is the by-alias JSON dump of the validated value, so a key the model does not declare is dropped (kept with `extra="allow"`, a failure with `extra="forbid"`), and the text block holds that same value (a string as-is, anything else as JSON). A result that fails validation is a server fault: the call returns a JSON-RPC `-32603` error with the fixed message `Tool result does not match its output schema` and nothing else is sent. Neither the message nor the log carries result values; the log holds only the exception type. This applies to a generator tool's collected yields too.

## Dependency Injection

The router auto-injects several FastAPI and MCP types when they appear in a tool signature:

| Type | Source | Behavior |
|------|--------|----------|
| `Request` | FastAPI | Injected from the HTTP request object |
| `BackgroundTasks` | FastAPI | Injected for post-response task scheduling |
| `ProgressCallback` | MCP types | Injected for progress reporting, also as `ProgressCallback \| None` or `Annotated[ProgressCallback, ...]`; see [ToolContext by mode](tool-context.md#toolcontext-by-mode) for when it does nothing |
| `ToolContext` | MCP request | Injected handle for progress, logging, sampling, and elicitation |
| `Depends(fn)` / `Annotated[T, Depends(fn)]` | FastAPI | Solved by FastAPI's dependency solver at call time (see [Dependencies](#dependencies)) |

These parameters are excluded from the generated JSON Schema. The LLM client never sees them.

How the decorator finds dependencies:

- **Markers:** A `Depends` marker is found as a default, in `Annotated` metadata, or in `Annotated[T, Depends(fn)] | None` (also `Optional[...]`). `Security(fn)` counts as `Depends`.
- **Bare `Depends()`:** Calls the annotated class, as FastAPI does. With no callable annotation the decorator raises `ValueError`.
- **Client values:** A client value for a `Depends` parameter, or any other injected parameter, is rejected as an invalid argument (an `isError` result on `2025-11-25` and later, `-32602` earlier). Under `**kwargs` it is dropped, and the dependency result replaces it. A resource URI variable with the same name is overwritten.

```python
from fastapi import Request, BackgroundTasks
from fastapi_mcp_router import ProgressCallback


@mcp.tool()
async def process(
    data: str,
    request: Request,
    tasks: BackgroundTasks,
    progress: ProgressCallback,
) -> dict:
    """Process data with full injection."""
    api_key = request.headers.get("x-api-key")
    await progress(0, 1, "Processing")
    tasks.add_task(log_usage, api_key)
    return {"result": data.upper()}
```

### Dependencies

The router builds each tool's `Depends()` graph at registration and solves it with FastAPI's own solver on every call. FastAPI 0.121.0 or later is required.

**Supported:**

- **Sync and async dependencies:** A sync dependency runs in the threadpool.
- **`yield` dependencies:** Teardown runs after the call (see lifetime below).
- **Nested `Depends()`:** A dependency can depend on others; one call solves a shared dependency once.
- **`app.dependency_overrides`:** Overrides on the app that serves the request apply.
- **Dependency parameters:** A dependency can take `Request`, `HTTPConnection`, `BackgroundTasks`, `SecurityScopes`, `Header()`, `Cookie()`, `Security()`, and nested `Depends()`.

**Lifetime:** Each call owns one exit stack, and `yield` dependencies are torn down when it closes. `Depends(scope="function")` and `Depends(scope="request")` both mean "this call".

| Call | The stack closes |
|------|------------------|
| Plain tool | When the handler returns or raises |
| Generator tool, collected | After the router collects the items |
| Generator tool in a stateful session | When the router has collected the items and closed the generator: it is exhausted, raises, or is closed. The generator exit exception reaches the dependency |
| Task | When the detached handler ends, after the HTTP response (the stack lives in the task's runner) |
| `2026-07-28` input rounds | Once per round; see [Rules on 2026-07-28 requests](tool-context.md#rules-on-2026-07-28-requests) |

A `yield` dependency sees the handler's own exception, as in a FastAPI route. If it suppresses that exception instead of re-raising, the call still fails: `-32603` "Tool execution failed", "Resource handler failed", or "Prompt handler failed". A generator tool in a stateful session follows the same rule. Without a session, a generator tool's dependency sees `ToolError("Generator raised an exception")` in place of an unexpected exception. A `ToolError` or `MCPError` arrives unchanged.

**Errors while solving:** The mapping is the same for tools, resources, and prompts. Except for a `ToolError` on `tools/call`, which is an `isError` result, it is a JSON-RPC error on every protocol version.

| Failure | Result |
|---------|--------|
| Solver validation error, such as a missing `Header()` | `-32602` "Dependency validation failed: `<loc>: <msg>`; ...", at most 10 entries of 200 characters each, then "... and N more" |
| `HTTPException` with status below 500 | `-32602` with `data={"status": <code>}`; the message is `detail` when it is a string, cut to 200 characters |
| `HTTPException` with status 500 or above, or any other exception | `-32603` "Dependency failed"; the details go to the server log only |
| `ToolError`, `MCPError`, or a `BaseException` such as cancellation | Passed through unchanged |

Errors from dependencies and teardown, by handler kind:

- **Tools:** A passed-through dependency `ToolError` is an `isError` result on `tools/call`. Errors from the handler and from `yield` teardown keep their usual handling.
- **Resources and prompts:** A `ToolError` from a dependency, the handler, or a `yield` teardown is a JSON-RPC `-32603` on `resources/read` and `prompts/get` that keeps the `ToolError` message, with `data.details` set when `details` is not `None`. Any other exception from the handler or a teardown is `-32603` "Resource handler failed" or "Prompt handler failed", with the details in the server log.
- **Pass-through:** On resources and prompts, an `MCPError` or `BaseException` from the handler or a teardown passes through.

**Limits:**

- **No request data in dependencies:** A parameter in a dependency with no marker is a query parameter to FastAPI. Registration raises `ValueError` for a dependency that reads query, path, body, form, file, `Response`, or `WebSocket` data. A default does not help, because a plain parameter with a default is still a query parameter and is rejected; take the value from a nested `Depends()`, `Header()` or `Cookie()`, or use a constant or closure inside the dependency.
- **`Header()` on the handler:** A `Header()` directly on a handler parameter is not read from the request and stays unsupported. Registration does not reject it: the parameter is advertised as a normal tool argument, so the model can set its value. Never use it for identity or authorization. Put it in a dependency, or read `request.headers`.
- **Request:** The router passes the incoming Starlette `Request` to dependencies for `tools/call`, `resources/read`, and `prompts/get`, so they see its headers, app, and overrides.
- **`BackgroundTasks`:** For `tools/call`, `resources/read`, and `prompts/get`, the router passes the request's `BackgroundTasks` to dependencies, which Starlette runs after the response stream ends. A task added after the response is sent never runs. Tasks added from a `yield` teardown, which runs before the response stream ends, do run.

For a database session, use a `yield` dependency:

```python
from fastapi import Depends


async def get_db():
    async with session_factory() as db:
        yield db


@mcp.tool()
async def get_order(order_id: int, db=Depends(get_db)) -> dict:
    """Fetch one order."""
    order = await db.get(Order, order_id)
    return {"id": order.id, "status": order.status}
```

## Content Blocks

Tools may return `TextContent`, `ImageContent`, `AudioContent`, `ResourceLinkContent`, or `EmbeddedResource` (inline `text` or `blob` resource contents), or a list mixing them. A dict is also treated as a content block when its `type` is `text`, `image`, `audio`, `resource_link`, or `resource`. It must have that block's required fields, and no keys that the block does not define. The same holds for a list of only such dicts and content models. Any other dict or list, including a block with an undefined key or a missing required one, is serialized as JSON text. A `resource_link` block reaches a `2025-03-26` client as a text block (`name: uri`).

```python
from fastapi_mcp_router import EmbeddedResource


@mcp.tool()
async def read_note() -> EmbeddedResource:
    return EmbeddedResource(resource={"uri": "note://1", "mimeType": "text/plain", "text": "hello"})
```

### Returning a ToolResponse

A returned `ToolResponse` is the result: its blocks are built as above, and the result carries `isError: true` only when `is_error` is set. Use it to return content blocks with an error flag. It cannot be combined with `output_schema` (see [Output Schemas](#output-schemas)).

```python
from fastapi_mcp_router import TextContent, ToolResponse


@mcp.tool()
async def lookup(key: str) -> ToolResponse:
    """Look up a key."""
    return ToolResponse(content=[TextContent(text=f"{key} not found")], is_error=True)
```

## Generator Tools

Write the tool as an async generator (`async def` with `yield`) for incremental results. The router detects it from the function, so the return annotation may be `AsyncGenerator[dict, None]`, `AsyncGenerator[dict[str, object]]`, `AsyncIterator[dict]`, or absent:

```python
from collections.abc import AsyncGenerator


@mcp.tool()
async def process_batch(items: list[str]) -> AsyncGenerator[dict, None]:
    """Process items one at a time."""
    for item in items:
        yield {"item": item, "status": "done"}
```

In every mode the router collects all yields into one result and handles it like a returned list; yields are not streamed as individual SSE events. When every yield is a content-block dict, the yields are the `content`. Otherwise the list (including an empty list) becomes one JSON text block, so the example above gives one JSON text block in every mode. With `output_schema` set, `structuredContent` is the array of yielded items on `2026-07-28`; earlier versions get only the text block, since the array is not an object (see [Output Schemas](#output-schemas)).

Every yield must be a dict: any other yield, including a Pydantic model, content-block instance, or `ToolResponse` yielded directly, produces a `ToolError` with `isError: true`. Models inside a yielded dict are converted as for a returned value. A generator that raises an exception other than `ToolError` or `MCPError` produces an `isError: true` result with the fixed message `Generator raised an exception`; the details go to the server log. Raise `ToolError` to show text to the client. An `MCPError` raised in the generator, such as the `-32021` that `ctx.elicit()` raises when the client did not declare elicitation, passes through unchanged, as it does from a plain tool.

## Explicit Schemas

The router generates the input schema from the handler signature and validates every call against it. To describe or constrain a parameter, put `Field` in `Annotated`:

```python
from typing import Annotated

from fastapi import Depends
from pydantic import Field


@mcp.tool()
async def send(
    message: Annotated[str, Field(description="Text to send.", pattern=r"^\S", max_length=500)],
    db=Depends(get_db),
) -> dict:
    """Send a message."""
    await db.insert(message)
    return {"sent": True}
```

To declare the parameters as a model, pass a `BaseModel` subclass as `input_schema`. The advertised `inputSchema` is `Model.model_json_schema()`, plus `additionalProperties: false` when unknown arguments are rejected, and arguments are validated against the model:

```python
from fastapi import Depends
from pydantic import BaseModel, Field


class Args(BaseModel):
    message: str = Field(description="Text to send.", max_length=500)
    urgent: bool = False


@mcp.tool(input_schema=Args)
async def send(message: str, urgent: bool = False, db=Depends(get_db)) -> dict:
    """Send a message."""
    await db.insert(message)
    return {"sent": True}
```

For tools built at runtime, for example from a proxied API, build the model with `pydantic.create_model` and take `**kwargs`:

```python
from pydantic import create_model

Args = create_model("Args", city=(str, ...), days=(int, 3))


@mcp.tool(name="forecast", input_schema=Args)
async def forecast(**kwargs: object) -> dict:
    """Fetch a forecast."""
    return await upstream.get(kwargs["city"], days=kwargs.get("days", 3))
```

Rules:

- **Handler gets validated values.** The handler receives validated types (`BaseModel` instances, `Enum` members) for the fields the client supplied or a `model_validator` set. An omitted field is absent, so the handler's own default applies; under `**kwargs`, use `kwargs.get`. Model defaults are advertised, never injected.
- **Unknown arguments** are rejected as invalid arguments (see [Error Flow](#error-flow)) unless the handler takes `**kwargs` and the model does not set `extra="forbid"`; then the raw value reaches `**kwargs`. The advertised schema carries `additionalProperties: false` exactly when they are rejected, at the root only; a model with `extra="allow"` and no `**kwargs` is advertised with `false`.
- **Registration checks.** `ValueError` is raised when the model and handler disagree: a model field that is not a handler parameter (unless the handler takes `**kwargs`), a field named like an injected or `Depends` parameter, a handler parameter that is not a model field, a handler parameter without a default that is not a required field, a model that cannot produce a JSON schema, or a field with an alias different from its name. The root schema must have `"type": "object"`.
- **Only a model class is accepted.** A `dict` raises `ValueError` naming this migration, as do a `RootModel` subclass, a model instance, and any other value.
- **Advertised, not enforced.** Keys added only through `json_schema_extra` (`allOf`, `if`/`then`/`else`) appear in `tools/list` but are not checked. Enforce them with a `model_validator`.

## x-mcp-header Tools

On `2026-07-28`, a client mirrors selected tool arguments into `Mcp-Param-<Name>` request headers so gateways can route on them without parsing the body. Mark a property with `x-mcp-header`:

```python
from typing import Annotated

from pydantic import Field


@mcp.tool()
async def query(
    sql: str,
    region: Annotated[str, Field(json_schema_extra={"x-mcp-header": "Region"})],
) -> dict:
    """Run a query in a region."""
    return {"region": region}
```

The property needs a plain `string`, `integer` or `boolean` type; an optional `T | None` field has no `type` and raises `ValueError`. Or set it on a field of an `input_schema` model: `region: str = Field(json_schema_extra={"x-mcp-header": "Region"})`.

- **Registration:** The header name must be a valid HTTP token (letters, digits and ``!#$%&'*+-.^_`|~``), unique per tool ignoring case. The property must be a `string`, `integer`, or `boolean`; `number` is not allowed. It must be a top-level property of the tool input. An annotation in a nested object, `$defs`, `items`, `anyOf`, or at the schema root raises `ValueError` that names the JSON pointer, or "the schema root" for the root. An invalid annotation raises `ValueError`.
- **Wire format:** For `{"region": "eu"}` the client sends `Mcp-Param-Region: eu`. Strings compare raw. Booleans compare as `true`/`false`. Integers compare by exact decimal value, so `42.0` matches `42`, and an integer or integral float argument beyond +/-(2^53-1) gets 400 with `-32020`.
- **Tool name:** `Mcp-Name` must equal the tool name. A registered tool name only has characters from `A-Z a-z 0-9 _ - .`, so it is always header-safe and never needs wrapping; the decode rule still applies to resource URIs and prompt names. A name is sent wrapped as `=?base64?<data>?=` when it has any character outside 0x20-0x7E, leading or trailing whitespace, or starts with `=?base64?` and ends with `?=`; the router decodes before comparing.
- **Mismatch:** The router returns HTTP 400 with `-32020` when `Mcp-Name` or an `Mcp-Param-*` header differs from the body, is missing, is sent for an argument with no value, or carries a malformed `=?base64?...?=` value; the message names the header and says "malformed base64 value".
- **Secrets:** Proxies see mirrored values, so do not mirror secrets. The `Mcp-Param-*` redaction covers the header log only; the DEBUG request-body log still contains the arguments (see [Logging](operations.md#logging)).

See the [reference](protocol.md#x-mcp-header-rules) for the full rules.

## List-Change Notifications

Call `notify_tools_list_changed()` when the set of tools changes after clients may have listed them, such as a tool registered at runtime. It does nothing without `SessionConfig(store=...)`. Legacy stateful sessions get the notification on the next queue drain; `2026-07-28` `subscriptions/listen` streams that enabled `toolsListChanged` get it through the store. Resource and prompt variants exist; see [Notification Triggers](reference.md#notification-triggers), [Resources and Prompts](resources-prompts.md), and [Listening for Notifications](sessions.md#listening-for-notifications-2026-07-28).

## Error Handling

The library defines two exception types for different error scenarios.

### MCPError — Protocol Errors

`MCPError` represents unrecoverable JSON-RPC protocol failures. The error terminates request processing and returns a JSON-RPC error response.

```python
from fastapi_mcp_router import MCPError

raise MCPError(code=-32602, message="Missing required parameter: name")
```

Standard JSON-RPC error codes:

| Code | Meaning |
|------|---------|
| -32700 | Parse error (invalid JSON) |
| -32600 | Invalid request (malformed JSON-RPC) |
| -32601 | Method not found |
| -32602 | Invalid params |
| -32603 | Internal error |
| -32000 to -32019 | Server-defined errors |
| -32020 to -32099 | Reserved for protocol-defined errors |

The codes this library defines are listed under [Error Codes](protocol.md#error-codes).

### ToolError — Business Logic Errors

`ToolError` represents recoverable business logic failures. The tool returns a result with `isError: true`, letting the LLM see the error and potentially recover.

```python
from fastapi_mcp_router import ToolError

raise ToolError(
    message="File not found: /path/to/file.txt",
    details={"path": "/path/to/file.txt"},
)
```

The result's first text block is the message. When `details` is not `None`, a second text block holds the JSON of `details` (converted to JSON values, so a `datetime` becomes an ISO string), so the example above returns:

```json
{
  "content": [
    {"type": "text", "text": "File not found: /path/to/file.txt"},
    {"type": "text", "text": "{\"path\": \"/path/to/file.txt\"}"}
  ],
  "isError": true
}
```

`details` that cannot be converted, hold NaN or infinity, or exceed 64 KiB of JSON are dropped with one ERROR log, leaving only the message block. The message and details reach the client, so they must not hold secrets or PII.

Use `ToolError` for: a record a tool looked up does not exist, validation failures, external API errors, permission denied.

To return content blocks (an image, a resource) together with `isError: true`, return a `ToolResponse` with `is_error=True` instead of raising; see [Content Blocks](#content-blocks).

### Error Flow

```
Tool raises ToolError  -->  isError: true response  -->  LLM sees error, can retry
Tool raises MCPError   -->  JSON-RPC error response  -->  Request terminates
Plain tool raises Exception  -->  Wrapped as MCPError -32603  -->  Request terminates
Generator tool raises Exception  -->  isError: true response, fixed text  -->  LLM sees error, can retry
```

An unhandled exception from a plain tool reaches the client as `-32603` with the fixed message `Tool execution failed`. From a generator tool, it becomes an `isError: true` result with the fixed message `Generator raised an exception`; see [Generator Tools](#generator-tools). In both cases the exception text and traceback go to the server log only, so internal details do not leak to clients. To show the client a message, raise `ToolError` (recoverable) or `MCPError` (protocol error) with the text you want.

Invalid arguments:

- **Validation:** Every tool validates arguments in Pydantic lax mode (`True` passes for an `int`, `"yes"` for a `bool`), against the generated model or the `input_schema` model. The handler receives validated types (`BaseModel` instances, `Enum` members, tuples).
- **Result:** On `2025-11-25` and later, invalid arguments return an `isError: true` result. Earlier versions return JSON-RPC `-32602`.
- **Error text:** At most 10 problems, each cut to 200 characters.
