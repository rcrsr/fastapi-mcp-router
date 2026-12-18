# ToolContext: Progress, Logging, and Client Input

Read this page when a tool needs to talk to the client while it runs: report progress, send log messages, ask the client's model a question, or ask the user for input. Declare a `ToolContext` parameter to get one handle for all of it. The parameter is hidden from the input schema, so the model never sees it.

```python
from fastapi_mcp_router import ToolContext


@mcp.tool()
async def summarize(url: str, ctx: ToolContext) -> str:
    await ctx.log("info", f"fetching {url}")
    await ctx.report_progress(1, 2, "fetched")
    return "summary"
```

| Method | Purpose | Section |
|--------|---------|---------|
| `report_progress()` | Progress notifications | [Progress](#progress-notifications) |
| `log()` | Log messages | [Logging](#logging) |
| `sample()` | Ask the client's LLM | [Sampling](#sampling) |
| `elicit()`, `elicit_url()` | Ask the user | [Elicitation](#elicitation) |
| `list_roots()` | Ask for the client's roots (`2026-07-28` only) | [Asking the client for input](#asking-the-client-for-input-2026-07-28) |
| `start_task()` | Turn the call into a task | [Tasks](tasks.md) |

## ToolContext by Mode

What a method does depends on the [request mode](router.md#request-modes). Code written for one mode runs in every mode; unavailable calls are no-ops or raise `MCPError`.

| Mode | progress / log | sample / elicit | elicit_url / list_roots | start_task |
|------|----------------|-----------------|-------------------------|------------|
| Legacy stateful | Sent | Sends a request to the client and waits | `-32601` | No-op |
| Legacy stateless | No-op | `-32601` | `-32601` | No-op |
| `2026-07-28` | Sent when the client asks for it | Returns `input_required`; the client retries with the answer | Same as sample / elicit | Starts a task, when enabled |
| Inside a task | No-op | Parks the task in `input_required` until `tasks/update` | Same as sample / elicit | No-op on a second call |

- **Legacy stateful sample / elicit:** Needs the client capability, and `SessionConfig.sampling_enabled` for `sample`, else `-32601`. Times out after 60 s (sample) or 30 s (elicit). Progress and log go through the session or the POST stream.
- **`2026-07-28` progress / log:** Sent on the POST's SSE stream only with a `progressToken` / `logLevel`. See [Rules on 2026-07-28 requests](#rules-on-2026-07-28-requests).
- **`2026-07-28` client input:** `-32021` when the client did not declare the capability.
- **`2026-07-28` start_task:** Bound only when tasks are enabled, the tool is not `forbidden`, and the client declared the extension.
- **Callback sessions:** On legacy requests, a Bearer caller's `SessionConfig(callbacks=...)` session follows the Legacy stateless row, because there is no session store. `2026-07-28` requests follow the `2026-07-28` row, with or without a store.
- **Router `notify_*` helpers:** `notify_tools_list_changed()`, `notify_resources_list_changed()`, `notify_prompts_list_changed()`, and `notify_resource_updated()` enqueue onto session-store queues. Without `SessionConfig(store=...)`, including with `SessionConfig(callbacks=...)`, they do nothing and raise nothing. With a store they reach legacy stateful sessions and `2026-07-28` `subscriptions/listen` streams. See [Notification Triggers](reference.md#notification-triggers).

**How many times the handler runs:**

- Legacy modes: once.
- `2026-07-28`: k+1 runs for k sequential rounds of asks, each run tearing down its `yield` dependencies. Asks batched with `asyncio.gather` count as one round.
- Inside a task: once from escalation on, with `yield` dependencies torn down when the handler ends. Code before the `start_task()` call re-runs each round.

In legacy stateful mode, a POST with `Accept: text/event-stream` carries its own messages; see [Per-request streams](sessions.md#per-request-streams-and-delivery-notes).

## Rules on 2026-07-28 Requests

There is no session, so `ToolContext` is bound from the request itself. The class is the same.

- **Progress:** `ctx.report_progress()` and an injected `ProgressCallback` need `Accept: text/event-stream` and a `progressToken` in `_meta`. Each call emits `notifications/progress` on the POST's SSE stream. Otherwise it is a no-op.
- **Log:** `ctx.log()` needs `Accept: text/event-stream` and a valid level in `_meta["io.modelcontextprotocol/logLevel"]`. Messages at or above that level go on the same stream.
- **SSE commit:** The first progress or log message commits the response to SSE (HTTP 200). A call that finishes before any message gets a plain JSON response.
- **Client input:** `ctx.sample()`, `ctx.elicit()`, `ctx.elicit_url()`, and `ctx.list_roots()` never send a server-to-client request. See [Asking the client for input](#asking-the-client-for-input-2026-07-28).
- **Undeclared capability:** Those calls raise `MCPError` `-32021` with `data.requiredCapabilities` (for example `{"sampling": {}}`). It is HTTP 400 when no SSE frame was sent yet.
- **Cancellation:** After the first progress or log frame, a client disconnect cancels the tool and nothing is flushed. A disconnect before the first frame is not observed: the tool finishes and its result is discarded.
- **Re-runs:** Code before an ask re-runs on every round, including `Depends()` resolution, and `yield` dependencies are torn down at the end of every run. The handler cannot tell which run it is on: there is no `ctx.is_retry` or `ctx.round`.
- **Avoiding repeated side effects:** Put side effects after the last ask, or call `ctx.start_task()` before them. `start_task()` works only when tasks are enabled, the tool is not `task_support="forbidden"`, and the client declared the extension.

## Progress Notifications

Add `ProgressCallback` to a tool signature for long-running operations:

```python
from fastapi_mcp_router import ProgressCallback


@mcp.tool()
async def train_model(dataset: str, progress: ProgressCallback) -> dict:
    """Train with progress reporting."""
    for i in range(100):
        await progress(i, 100, f"Processing batch {i}")
    return {"status": "complete"}
```

`ProgressCallback` takes three arguments:

| Argument | Type | Description |
|----------|------|-------------|
| `current` | `int` | Units completed |
| `total` | `int` | Total units |
| `message` | `str \| None` | Optional status text |

Each call emits `notifications/progress` only when the client supplied a `progressToken` in the request `_meta`; otherwise it is a no-op. Legacy stateless mode always injects a no-op callback. In a legacy stateful session, the first progress call after the client sends `notifications/cancelled` raises `asyncio.CancelledError`, with or without a `progressToken`. That notification does not cancel a tool that never reports progress. See [ToolContext by mode](#toolcontext-by-mode).

## Logging

Tools can send log messages through `ToolContext`; the level is validated and an invalid level raises `MCPError` (-32602):

```python
@mcp.tool()
async def work(ctx: ToolContext) -> str:
    await ctx.log("info", "starting", logger="work")
    return "ok"
```

On legacy stateful sessions, the router sends `notifications/message` events, and clients set the minimum level with `logging/setLevel`. Until they do it is `info`, so `debug` messages are dropped. On `2026-07-28` the level comes from `_meta`. See [ToolContext by mode](#toolcontext-by-mode).

Data that JSON cannot encode (an unsupported type, `NaN`, a circular value, or a value nested past the JSON encoder's recursion limit, which depends on the Python version) is dropped, and the server logs a warning that names only the exception type. The tool call still succeeds.

Log levels follow the MCP specification (ascending priority): `debug`, `info`, `notice`, `warning`, `error`, `critical`, `alert`, `emergency`.

## Sampling

Server-to-client LLM sampling lets a tool ask the connected client to perform an LLM request. Inject a `ToolContext` and call `ctx.sample()`:

```python
from fastapi_mcp_router import ToolContext


@mcp.tool()
async def ask_llm(question: str, ctx: ToolContext) -> dict:
    """Ask the client's LLM a question."""
    result = await ctx.sample(
        messages=[{"role": "user", "content": {"type": "text", "text": question}}],
        max_tokens=256,
    )
    return {"answer": result["content"], "model": result["model"]}
```

`ctx.sample()` returns the raw `CreateMessageResult` dict. Optional parameters (`system_prompt`, `temperature`, `stop_sequences`, `model_preferences`) that are `None` are omitted from the request. On legacy stateful sessions, a JSON-RPC error reply from the client is raised as `MCPError` in the tool.

On legacy versions, sampling requires `SessionConfig(store=..., sampling_enabled=True)`. On `2026-07-28` it uses [multi round-trip input](#asking-the-client-for-input-2026-07-28) and needs neither. See [ToolContext by mode](#toolcontext-by-mode).

```python
mcp = MCPRouter(
    sessions=SessionConfig(store=InMemorySessionStore(), sampling_enabled=True),
)
```

## Elicitation

Structured user input requests. The server sends a schema to the client, the user fills it in, and the response comes back. Legacy versions need a session store; `2026-07-28` uses [multi round-trip input](#asking-the-client-for-input-2026-07-28). See [ToolContext by mode](#toolcontext-by-mode).

```python
from fastapi_mcp_router import ToolContext


@mcp.tool()
async def book_table(ctx: ToolContext) -> str:
    """Ask the user for booking details."""
    result = await ctx.elicit(
        "Party size?",
        {"type": "object", "properties": {"size": {"type": "integer"}}, "required": ["size"]},
    )
    if result["action"] != "accept":
        return "Booking cancelled"
    return f"Booked for {result['content']['size']}"
```

The client responds with `{"action": "accept", "content": {...}}`, `{"action": "decline"}`, or `{"action": "cancel"}`.

The router validates the answer against the requested schema and rejects an invalid answer with `-32602`. Error messages name the field, never the submitted value. Legacy elicitation times out after 30 s.

For each declared property the router checks:

- **`type`:** A boolean is never a number or integer, and numbers must be finite.
- **Allowed values:** `enum`, and `oneOf`/`anyOf` `const` values.
- **Lengths:** `minLength`/`maxLength` (counted in code points) and `minItems`/`maxItems`.
- **`pattern`:** An unanchored search in an ASCII-mode Python regex whose `$` matches only at the end of the value. ECMA-262-only syntax such as `\p{L}` is not supported. A `pattern` that is not a valid Python regular expression fails with `-32603`.
- **Ranges:** `minimum`/`maximum`, inclusive.
- **Arrays:** The JSON type of `items`.
- **Formats:** `email`, `uri`, `date`, and `date-time`. Other formats are ignored.

What your handler receives:

- Keys that the schema neither declares in `properties` nor lists in `required` are dropped, unless `additionalProperties` is `true` or a schema.
- Values are not coerced, and defaults are not filled in.

URL-mode elicitation (`ctx.elicit_url()`) exists only on `2026-07-28` requests; see [Asking the client for input](#asking-the-client-for-input-2026-07-28).

## Asking the Client for Input (2026-07-28)

On a `2026-07-28` request, `ctx.sample()`, `ctx.elicit()`, `ctx.elicit_url()`, and `ctx.list_roots()` (also available to prompt handlers) work through a retry loop. A runnable server is in [`examples/stateless_input.py`](../examples/stateless_input.py). When the client has not answered yet, the router returns `{"resultType": "input_required", "inputRequests": {...}, "requestState": "..."}`. The client collects the answers and repeats the same `tools/call` (or `prompts/get`) with `inputResponses` and the echoed `requestState` beside `name` and `arguments`.

```python
@mcp.tool()
async def greet(ctx: ToolContext) -> str:
    answer = await ctx.elicit(
        "What is your name?",
        {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
        key="user_name",
    )
    if answer["action"] != "accept":
        return "No name given."
    return f"Hello, {answer['content']['name']}!"
```

- **`key=`:** Each call takes an optional keyword-only `key` that names the request in `inputRequests` and `inputResponses`. Without it the key is `"<method>#<n>"`, counted from 1 per method on each run (for example `elicitation/create#1`). Use explicit keys when call order can change.
- **Batching:** Calls made together with `asyncio.gather` are all recorded in one run, so they come back as one result with several `inputRequests`.
- **Re-run semantics:** The handler re-runs from the start on every retry, including `Depends()` (its `yield` teardown runs per run) and `BackgroundTasks`. `k` sequential asks run it `k+1` times. See [Rules on 2026-07-28 requests](#rules-on-2026-07-28-requests).
- **Deterministic asks:** Ask before any side effect or background task, and keep questions deterministic for the given arguments and answers.
- **Answer lookup:** Earlier answers come back immediately from the signed `requestState` or the current `inputResponses`. The current `inputResponses` wins on a key clash.
- **Answer binding:** Each answer applies only to the request (method and params) it was given for. If the handler asks a different question under the same key on a retry, the stale answer is ignored and the request is issued again. Asking one key twice with different params in one run raises `-32602`; after `start_task()`, only while the earlier request is still pending.
- **Size limit:** A `requestState` longer than 64 KiB is rejected with `-32602`; a new one that would exceed it fails with `-32603`.
- **Validation:** Every answer is validated each time it is consumed (elicitation answers against the requested schema). Invalid `inputResponses` or `requestState` return `-32602`; a `requestState` that fails its signature, was issued for a different method, tool, arguments, or caller, or is older than `StatelessConfig.request_state_ttl_seconds` (default 300) returns `-32602` "Invalid or expired requestState".
- **Capabilities:** Requests are only emitted for capabilities declared in `_meta` `clientCapabilities`; otherwise the call raises `MCPError` `-32021`.
- **URL elicitation:** `await ctx.elicit_url(message, url, *, key=None)` asks the client to send the user to a URL for an out-of-band interaction, and returns `{"action": "accept" | "decline" | "cancel"}` with no `content`. `accept` means the user consented to open the URL, not that the interaction completed. There is no `elicitationId` and no completion notification, so the handler cannot observe the outcome; check it by other means. The request params are `{"mode": "url", "url": ..., "message": ...}`. An invalid answer raises `-32602` on a stateless run. After `start_task()`, an invalid `tasks/update` answer is rejected with `-32602` and the call keeps waiting.
- **Elicitation modes:** `clientCapabilities.elicitation` selects modes: `{}` or `{"form": {}}` is form only, `{"url": {}}` is URL only, and `{"form": {}, "url": {}}` is both. `ctx.elicit()` needs form and `ctx.elicit_url()` needs `url`, else `-32021`.
- **Reported capability:** `ctx.elicit()` reports `{"elicitation": {}}` when no `elicitation` capability was declared, and `{"elicitation": {"form": {}}}` when only `url` was. `ctx.elicit_url()` always reports `{"elicitation": {"url": {}}}`.
- **URL rules:** `url` must be an absolute `http` or `https` URL with a host, no userinfo, no whitespace, and no control characters; anything else raises `ValueError`. Use HTTPS in production. Do not put credentials or personal information in the URL, and do not send pre-authenticated URLs.
- **Secret:** `requestState` is signed with HMAC-SHA256. Pass `stateless=StatelessConfig(request_state_secret=...)`, a `str` or `bytes` of at least 32 bytes. There is no key rotation.
- **Multi-worker and Lambda:** Without a secret, each router generates a random one and logs a warning. A retry then fails on another worker, a new Lambda container, or after a restart. Set the same secret everywhere.
- **Signed, not encrypted:** `requestState` carries the consumed answers in readable form, so elicited content is visible to anything that sees the token. Tokens are not single-use: a token can be replayed until it expires, so handlers must treat replayed answers as possibly stale. Set `StatelessConfig.request_state_ttl_seconds` to shorten or lengthen the lifetime.
- **Legacy:** `ctx.list_roots()` and `ctx.elicit_url()` raise `-32601` outside a `2026-07-28` request. In tools, sampling and elicitation on earlier versions behave as before. In a prompt handler they raise `-32601` on earlier versions, even in a stateful session.
