# Tasks

The tasks extension (`io.modelcontextprotocol/tasks`) lets a tool turn a long-running call into a task that the client polls or subscribes to instead of holding the POST open. Tasks exist only on `2026-07-28` requests. A runnable server is in [`examples/tasks.py`](../examples/tasks.py).

**Provisional.** The tasks extension follows non-final spec text, so its API may change in a minor release. See [Stability](stability.md#provisional-features).

## Enabling Tasks

Pass `tasks=TaskConfig()` and mark the tool with `task_support`:

```python
from fastapi_mcp_router import MCPRouter, TaskConfig, ToolContext

mcp = MCPRouter(tasks=TaskConfig())


@mcp.tool(task_support="optional")
async def build_report(ctx: ToolContext, topic: str) -> str:
    await ctx.start_task()
    ...  # long-running work now continues after the POST ends
    return f"Report on {topic}"
```

- **`task_support`:** `"forbidden"` (default), `"optional"`, or `"required"`. Any other value, or a non-`"forbidden"` value on a tool without a `ToolContext` parameter, raises `ValueError` at registration. `tools/list` shows `execution: {"taskSupport": ...}` only on `2026-07-28` requests, with tasks enabled, for tools that are not `"forbidden"`.
- **`"required"` is a client-declaration check only:** It does not force the handler to call `start_task()`. A `"required"` handler that never calls it returns a plain result, and on a legacy protocol version the tool runs synchronously.
- **Misconfiguration fails early:** `MCPRouter.tool` raises `ValueError` when `task_support` is not `"forbidden"` and the router has no `tasks=TaskConfig()`. `tasks=` is the only way to enable tasks: listing `TASKS_EXTENSION` in `extensions` raises `ValueError`.
- **`"required"` does not auto-escalate:** Code before `start_task()` can use multi round-trip retries (`sample()`, `elicit()`), so the router cannot know up front that a call should become a task; the handler decides by calling `start_task()`.
- **Client declaration:** The client declares support with `_meta` `clientCapabilities.extensions` containing `TASKS_EXTENSION` (`io.modelcontextprotocol/tasks`). Calling a `"required"` tool without it returns `-32021` (HTTP 400) with `data.requiredCapabilities`; `tasks/*` calls without it do the same.
- **Not advertised as `capabilities.tasks`:** The extension appears only under `capabilities.extensions`; `server/discover` lists `TASKS_EXTENSION` with value `{}` when `tasks=` is set, and `initialize` never lists it. `tasks/get`, `tasks/update`, and `tasks/cancel` exist only on stateless versions and only when `tasks=` is given; otherwise they return `-32601` (HTTP 404 on `2026-07-28`, HTTP 200 on a legacy version).

## start_task Semantics

A handler becomes a task only by calling `await ctx.start_task()`. A handler that never calls it returns a normal result. The call does nothing when tasks are not enabled, the client did not declare the extension, the tool is `"forbidden"`, or it was already called.

- **Before `start_task()`:** `ctx.elicit()`, `ctx.elicit_url()`, `ctx.sample()`, and `ctx.list_roots()` use the multi round-trip flow (`input_required` plus `requestState`).
- **Re-run caveat:** Code before `start_task()` re-runs from the start on every multi round-trip retry, so call it early, ahead of side effects. Once it is called, the handler runs once and no `requestState` is issued.
- **After `start_task()`:** The POST returns a `resultType: "task"` result with `taskId`, `status: "working"`, `createdAt`, `lastUpdatedAt`, and `ttlMs`. The handler keeps running in the background, detached from the POST; a client disconnect does not stop it. `ctx.report_progress()` and `ctx.log()` become no-ops, and `BackgroundTasks` are not guaranteed to run. `ctx.elicit()`, `ctx.elicit_url()`, `ctx.sample()`, and `ctx.list_roots()` park the task in `input_required` until `tasks/update` answers them.
- **Before escalation:** A client disconnect is handled as for any call: it cancels the handler only after the first progress or log frame. See [Rules on 2026-07-28 requests](tool-context.md#rules-on-2026-07-28-requests).

## Polling and Ending a Task

- **`tasks/get`** returns `taskId`, `status` (`working`, `input_required`, `completed`, `failed`, `cancelled`), `createdAt`, `lastUpdatedAt`, `ttlMs`, plus `inputRequests` (`input_required`), `result` (`completed`, the normal `tools/call` result), or `error` (`failed`, with `code`, `message`, and optional `data`). It has no side effects.
- **`tasks/update`** takes `inputResponses` keyed like `inputRequests`.
  - Unknown or already-answered keys are ignored. A partial answer keeps the task in `input_required` until every key is answered.
  - An answer that fails validation for its request is rejected with `-32602`, for example an elicitation action that is not `accept`, `decline`, or `cancel`. Every request stays pending so the client can answer again.
  - Elicitation content is checked against the requested schema with the same rules as [Elicitation](tool-context.md#elicitation), before the answer is stored or reaches the handler.
- **`tasks/cancel`** cancels the handler. On a finished task both calls succeed and change nothing. Both return `{"resultType": "complete"}`.
- **Outcomes:** `MCPError` from the handler fails the task with that error. A `message` that is not strict JSON is replaced by "Internal error", and `data` that is not strict JSON is dropped; both are logged. `ctx.elicit()` and `ctx.sample()` raise `TypeError` or `ValueError` in the handler for a value that is not strict JSON, so an uncaught one fails the task with `-32603`. `ToolError`, a result that is not strict JSON, or a returned `ToolResponse` with `is_error=True` complete the task with `result.isError` true. Invalid arguments never create a task: the POST returns the `isError` result directly. Any other exception from the handler fails the task with `-32603` "Tool execution failed". The server log names the tool and the exception type, with the traceback. The first terminal write wins: whichever of completion, failure, or cancellation is recorded first is the final state.
- **`tool_filter`:** The filter runs only at `tools/call`. Tasks stay bound to their creating caller, so `tasks/get`, `tasks/update`, and `tasks/cancel` still work for that caller after the filter starts hiding the tool. See [Tool Filtering](auth.md#tool-filtering).
- **Headers:** `tasks/get`, `tasks/update`, and `tasks/cancel` need `Mcp-Name` equal to `taskId` (a `=?base64?…?=` value is decoded first), otherwise `-32020` (HTTP 400).

### Polling Example

Headers: `MCP-Protocol-Version: 2026-07-28`, `Mcp-Method: tasks/get`, `Mcp-Name: <taskId>`, plus a credential header (`X-API-Key: demo` in the `examples/README.md` curl commands; without `auth=`, a loopback peer passes with any non-empty value).

**Request:**

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "method": "tasks/get",
  "params": {
    "taskId": "16af146c-03b1-4407-a53b-d941e4e8ed2c",
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientCapabilities": {
        "extensions": {"io.modelcontextprotocol/tasks": {}}
      }
    }
  }
}
```

**Response (completed):**

```json
{
  "jsonrpc": "2.0",
  "id": 2,
  "result": {
    "resultType": "complete",
    "taskId": "16af146c-03b1-4407-a53b-d941e4e8ed2c",
    "status": "completed",
    "createdAt": "2026-12-15T07:06:01.820Z",
    "lastUpdatedAt": "2026-12-15T07:06:02.821Z",
    "ttlMs": 3600000,
    "result": {
      "content": [{"type": "text", "text": "Report on sales"}],
      "resultType": "complete"
    }
  }
}
```

## Limits

- **Lifetime:** A task lives one hour (`ttlMs` is `3600000`; there is no setting). A finished task keeps its result for that hour unless the retention bound evicts it.
- **Expiry:** An expired task is cancelled if still running and dropped; its id becomes unknown. No `cancelled` notification is sent.
- **Deployment:** The default store is per process. Multi-worker and Lambda deployments need sticky routing or a shared store such as `RedisTaskStore`; see [Task stores](#task-stores). A shared store does not keep a handler running: a handler runs only while its container serves a request, and tasks of a reclaimed container stay `working` until a client cancels them or they expire after one hour. This describes Lambda freezing containers between invocations and is not verified against AWS documentation. For wiring, see [AWS Lambda](operations.md#aws-lambda).
- **Task cap:** Each caller may hold `TaskConfig.max_tasks_per_caller` non-terminal tasks (default 100; `None` is unlimited). Past the cap `ctx.start_task()` raises `MCPError` `-32000` "Too many active tasks".
- **Retention bound:** One caller keeps at most twice `max_tasks_per_caller` records. A new task past that evicts the caller's oldest finished records first.
- **Caller binding:** An unknown, expired, or other caller's `taskId` returns `-32602` "Unknown task". See the ownership rules under [Task stores](#task-stores).
- **Shutdown:** `MCPRouter.shutdown()` cancels running task handlers. It does so on any event loop.
- **Unsupported methods:** `tasks/result` and `tasks/list` return `-32601`.
- **Notifications:** Clients poll `tasks/get`, or pass `notifications.taskIds` to `subscriptions/listen` for `notifications/tasks` pushes. Pushes need a session store (`SessionConfig(store=...)`) and are best effort at shutdown. Frame order, not `lastUpdatedAt`, is authoritative. Multi-worker delivery is under [Task stores](#task-stores).

## Task Stores

Task records live in a `TaskStore`. Each router creates an `InMemoryTaskStore` by default. Pass `tasks=TaskConfig(store=...)` to keep records elsewhere; `tasks=` alone enables the extension; do not also list `TASKS_EXTENSION` in `extensions` (`ValueError`).

A store implements `create`, `get`, and `update` (compare-and-set on `TaskRecord.revision`); see the [reference](reference.md#taskstore). `create` returns `None`; the router raises `TypeError` if it returns a value, after cancelling any record it stored. It raises `TaskExistsError` for a live duplicate `task_id` and leaves the stored record unchanged, and `TaskLimitError` (nothing stored) when the owner already holds `max_active` non-terminal records; the router turns the latter into `-32000` "Too many active tasks". `TaskStatus` is exported for typing records.

**Default in-memory store:**

- Tasks live in process memory. A restart loses every task.
- With several workers or Lambda containers, route every `tasks/*` call to the process that created the task (sticky routing). Otherwise it returns `-32602` "Unknown task".
- `TaskConfig.max_tasks_per_caller` is counted per router in each process.

**Shared custom store:**

- Any worker can serve `tasks/get`, `tasks/update`, and `tasks/cancel`.
- The worker running the handler polls the store and picks up remote cancels and answers within about 1 s. The handler and its pending input stay on that worker.
- `notifications/tasks` frames reach only streams on the worker that wrote or observed the change. The handler's worker also pushes the remote cancels and answers it picks up.
- `TaskConfig.max_tasks_per_caller` is enforced across workers.

**Redis store:** `RedisTaskStore(redis_client=client)` takes a `redis.asyncio.Redis` and is the shared store the library provides. Install it with the `redis` extra. It needs standalone Redis 4.0 or later; Cluster is not supported. It keeps the cap and retention bound across workers, and Redis errors propagate unchanged. Pass `key_prefix` (default `mcp:`) to give each app or environment that shares a Redis database its own keys. Key patterns and ACL commands are under [Redis ACL](operations.md#redis-acl). The store rejects a Redis client that retries failed commands; see [Retrying clients](operations.md#retrying-clients).

```python
import redis.asyncio as aioredis

from fastapi_mcp_router import MCPRouter, RedisTaskStore, TaskConfig

client = aioredis.Redis.from_url("rediss://user:password@my-redis:6379")  # placeholder credentials
router = MCPRouter(tasks=TaskConfig(store=RedisTaskStore(redis_client=client)))
```

The store holds owner identity, task inputs, and tool results in plaintext until `expires_at` plus 60 s, so Redis needs TLS (`rediss://`) and authentication or ACLs. The keyspace is shared per `key_prefix`, so give each app or environment its own `key_prefix` (or Redis database); see [Redis ACL](operations.md#redis-acl). Task `result` and `error` values must be JSON-strict (`NaN` and infinity raise `ValueError` from `update`, unlike `InMemoryTaskStore`). With `max_tasks_per_caller=None`, only the TTL bounds retention, and `create` purges all of an owner's expired records in one uncapped script run, so the cost grows with the number of expired records the owner still holds. The purge is uncapped because the cap accounting needs it complete.

**Ownership:** A task is bound to its caller, using the [Session Ownership](sessions.md#session-ownership) identity rules. Custom stores persist the owner, which may be a token digest, so treat it as sensitive. Anonymous callers share one owner and can read and cancel each other's tasks. The router logs a warning once per process, at the first anonymous call that can become a task. Set `request.state.connection_id` or `request.state.oauth_client_id` in the `AuthConfig.validator` to isolate them (see [Session Ownership](sessions.md#session-ownership)).

For session persistence, see [Session Stores](sessions.md#session-stores).
