# Deployment and Operations

Read this page when you move from one local process to production. It covers AWS Lambda, running several workers, browser clients, reverse proxies, Redis permissions, graceful shutdown, logging, and OpenTelemetry.

## AWS Lambda

Wrap the app with Mangum. Lambda never sees a loopback client, so without an `AuthConfig` every request gets 401; see [Authentication](auth.md).

```python
import os
import secrets

from fastapi import FastAPI, Request
from mangum import Mangum

from fastapi_mcp_router import AuthConfig, MCPRouter

API_KEY = os.environ["MCP_API_KEY"]


async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
    # Compare bytes: compare_digest raises TypeError on non-ASCII str.
    return api_key is not None and secrets.compare_digest(api_key.encode(), API_KEY.encode())


app = FastAPI()
mcp = MCPRouter(auth=AuthConfig(validator=auth_validator))
app.include_router(mcp, prefix="/mcp")

handler = Mangum(app, lifespan="off")
```

Lambda serves the two stateless [request modes](router.md#request-modes): legacy stateless and `2026-07-28`. Legacy stateful sessions hold SSE streams and do not run on Lambda. Every container is a separate worker, so the checklist below applies.

To make task records visible to every container, create the Redis client once at module scope, pass it to `RedisTaskStore`, and set the same `StatelessConfig.request_state_secret` on every container:

```python
import os

import redis.asyncio as aioredis

from fastapi_mcp_router import AuthConfig, MCPRouter, RedisTaskStore, StatelessConfig, TaskConfig

client = aioredis.Redis.from_url(os.environ["REDIS_URL"])  # e.g. rediss://user:password@my-redis:6379

# Replaces the `mcp = MCPRouter(...)` line in the block above.
mcp = MCPRouter(
    auth=AuthConfig(validator=auth_validator),  # the validator from the block above
    tasks=TaskConfig(store=RedisTaskStore(redis_client=client)),
    # Every container must read the same secret.
    stateless=StatelessConfig(request_state_secret=os.environ["MCP_REQUEST_STATE_SECRET"]),
)
```

Redis needs TLS (`rediss://`) and authentication or ACLs because the store keeps task data in plaintext; see [Task stores](tasks.md#task-stores).

A Redis store shares task state but does not keep handlers running in a reclaimed container; see [Limits](tasks.md#limits).

## Multiple Workers

Each feature below keeps some state in one process by default. Configure it before you run more than one worker or Lambda container.

| Feature | Default | What to do | Details |
|---------|---------|------------|---------|
| Multi round-trip input | Random signing secret per router | Set the same `StatelessConfig.request_state_secret` on every worker | [Asking the client for input](tool-context.md#asking-the-client-for-input-2026-07-28) |
| Legacy sessions | `InMemorySessionStore` is per process | Use `RedisSessionStore` or a custom `SessionStore` | [Session Stores](sessions.md#session-stores) |
| Legacy sampling and elicitation | The client's reply must reach the worker that asked | Use sticky routing per session | [Per-request streams](sessions.md#per-request-streams-and-delivery-notes) |
| Tasks | `InMemoryTaskStore` is per process | Pass a shared `TaskConfig(store=RedisTaskStore(redis_client=client))`, or use sticky routing for `tasks/*` | [Task stores](tasks.md#task-stores) |
| `subscriptions/listen` | The stream cap counts per worker | Use a shared `SessionStore` so `notify_*` on one worker reaches streams on another | [Listening for notifications](sessions.md#listening-for-notifications-2026-07-28) |

## Browser Clients

The router checks the `Origin` header and returns 403 for origins other than loopback and `allowed_origins` (see [Origin Validation](auth.md#origin-validation)). Set `allowed_origins` to the origins your browser clients use, or `"*"` when a proxy or gateway already validates `Origin`. The router does not validate the `Host` header; add Starlette's `TrustedHostMiddleware` to the app for that.

## Reverse Proxies and Body Limits

The router rejects a POST body over `max_body_bytes` (default 4 MiB) with HTTP 413 and `-32600`, after the Origin and authentication checks. It checks `Content-Length` first, then counts bytes while streaming. Keep any proxy limit (for example nginx `client_max_body_size`) at or above `max_body_bytes` so the client gets the JSON-RPC error. Set `max_body_bytes=None` only when the proxy enforces a limit.

Without `auth=`, the router accepts only direct loopback peers, and any request with a `Forwarded`, `X-Forwarded-For`, `X-Forwarded-Host`, `X-Forwarded-Proto`, `X-Real-IP`, `X-Client-IP`, `Via`, `CF-Connecting-IP`, or `True-Client-IP` header counts as remote and gets 401. A proxy on the same host connects from loopback and a proxy that sends none of those headers looks local, so behind any proxy pass `auth=AuthConfig(validator=...)` (see [Authentication](auth.md#auth-validator)).

Both session stores cap live sessions; size the caps for your traffic. The full rules are in [Expiry and Limits](sessions.md#expiry-and-limits).

- **`max_sessions`:** 10,000 by default. `RedisSessionStore` enforces it with sorted-set commands, and sends those commands even when both limits are `None`; see [Redis ACL](#redis-acl) for the commands to allow.
- **`max_sessions_per_caller`:** `max(1, max_sessions // 10)` by default, so 1,000. `None` opts out. An explicit value that is not below `max_sessions` raises `ValueError` at construction in both stores.
- **Rolling deploy:** Mixed old and new workers can briefly over-count a caller or omit a session from `find_subscribers()` and `list_sessions()`; see [How RedisSessionStore Keeps Sessions](sessions.md#how-redissessionstore-keeps-sessions).

## Redis ACL

`RedisSessionStore` uses these keys; an ACL that restricts key patterns must allow each:

- `{prefix}session:*`: session records.
- `{prefix}queue:*`: message queues.
- `{prefix}session-index`: sorted set of sessions, which `list_sessions()` reads and `max_sessions` counts.
- `{prefix}session-subscribers:*`: one sorted set per subscribed URI, named by the SHA-256 digest of the URI, which `find_subscribers()` reads.
- `{prefix}session-owner:*`: one sorted set per owner, used when `max_sessions_per_caller` is not `None`.

`{prefix}` is `mcp:` unless you pass `key_prefix`.

It sends these commands: `GET`, `SET` (with `EX`), `EXPIRE`, `DEL`, `EXISTS`, `LRANGE`, `ZADD`, `ZCARD`, `ZCOUNT`, `ZRANGEBYSCORE`, `ZREM`, `ZREMRANGEBYSCORE`, `MULTI`/`EXEC`, and `EVAL` (the `@scripting` category). `ZADD`, `ZRANGEBYSCORE`, `ZREM`, and `ZREMRANGEBYSCORE` are always sent; `ZCOUNT` only with `max_sessions` set; `ZCARD` only with a per-caller limit. Allow all six whatever the limits, because the index and the subscriber sets are always written. The store never runs `SCAN` or `KEYS`.

Redis checks the commands a script runs against the user's ACL. The queue script runs `LLEN`, `LPUSH`, and `EXPIRE` only, on its one key `{prefix}queue:{id}`. The subscription compare-and-set script runs `GET` and `SET` on its one key `{prefix}session:{id}`. The `update()` script also runs `GET` and `SET` (with the TTL) on that key, and returns the old record. When the owner changed and a per-caller limit is set, `update()` also sends `ZREM` on the old owner's sorted set. With no per-caller limit, no owner sets are kept and `update()` sends no `ZREM`, but still allow `ZREM`, because other calls send it.

For `RedisSessionStore`, a denied command raises `MCPError(-32603)` from the store method. `initialize` fails when `create()` or `update()` is denied. `update()` runs a script, so without `EVAL` in the ACL `initialize` fails, as `enqueue_message` does.

`RedisTaskStore` uses these keys, on standalone Redis only (it is not Cluster-safe):

- `{prefix}task:*`: one hash per task record.
- `{prefix}task-owner:*`: one sorted set per owner, named by the SHA-256 digest of the owner (`anonymous` for no owner).
- `{prefix}task-finished:*`: one list per owner of finished task ids.

It sends `EVAL` and `HGETALL` itself, and the update script also runs `HGETALL`. Its scripts run `ZRANGEBYSCORE`, `ZREVRANGE`, `ZADD`, `ZREM`, `ZCARD`, `HGET`, `HMGET`, `HSET`, `DEL`, `LREM`, `LLEN`, `LPOP`, `RPUSH`, `EXISTS`, and `PEXPIRE`. Scripts need Redis 4.0 or later (multi-field `HSET`). A denied command propagates the redis-py exception from the store method; the store does not wrap it. The router turns it into a generic `-32603` error without the exception text ("Tool execution failed" inside a tool call, "Internal error" on `tasks/*`), so the client never sees the Redis host.

The Lua scripts read and delete keys that are not declared in `KEYS`: `create` reads and deletes other `{prefix}task:*` records when it purges expired records and evicts finished ones. The Redis user therefore needs read, write, and delete on all three key patterns (`{prefix}task:*`, `{prefix}task-owner:*`, `{prefix}task-finished:*`), not only the keys of one task. While the tasks extension is Provisional, a minor release may change these key names; see [Provisional features](stability.md#provisional-features).

Both stores take `key_prefix` (default `mcp:`), the start of every key name. Stores with different prefixes on one Redis share no keys, caps, or retention, so give each app or environment that shares a Redis database its own prefix and match it in the ACL key patterns. Prefixes that share a Redis database must not be prefixes of one another: keys are `{key_prefix}session:{id}` with a client-supplied id, so `mcp:` and `mcp:session:` can alias. A prefix must be a non-empty string without whitespace, a backslash, or any of `*?[]`, or the constructor raises `ValueError`. Changing `key_prefix` on a live deployment abandons the existing sessions and tasks, which are unreachable under the new prefix until they expire.

Example: with `key_prefix="billing:mcp:"` on a Redis shared with other apps, this user can reach only that app's keys and only the commands both stores send or run in their scripts:

```text
ACL SETUSER billing-mcp on >change-me ~billing:mcp:* +get +set +expire +pexpire +del +exists +lrange +llen +lpush +lpop +lrem +rpush +zadd +zcard +zcount +zrangebyscore +zrevrange +zrem +zremrangebyscore +hget +hmget +hset +hgetall +multi +exec +eval
```

Add `+select` when the client connects to a database other than 0, for example `redis://host/1`: redis-py sends `SELECT` on connect.

`RedisTaskStore` has JSON-strictness and retention-purge behaviours that affect sizing; see [Task stores](tasks.md#task-stores).

### Retrying clients

`RedisSessionStore` and `RedisTaskStore` raise `ValueError` at construction for a Redis client that retries failed commands. redis-py re-runs a whole `MULTI`/`EXEC` pipeline or `EVAL` script after a lost reply, so a retried command can apply twice or lose its reply. Build the client with `redis.asyncio.Redis.from_url(url)`, or pass `retry=Retry(NoBackoff(), 0)` (from `redis.asyncio.retry` and `redis.backoff`) when you construct it with `Redis(host=...)`. Without an explicit `retry`, setting `retry_on_error` or `retry_on_timeout` also counts as retrying; an explicit `retry` takes precedence. A `retry` whose count cannot be read is rejected too. The check reads the client's connection pool, so a client without one, such as `redis.asyncio.cluster.RedisCluster` (which retries by default), is not checked; pass it `retry=Retry(NoBackoff(), 0)` yourself.

## Graceful Shutdown

Call `MCPRouter.shutdown()` from the FastAPI lifespan handler:

```python
from contextlib import asynccontextmanager

from fastapi import FastAPI


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    await mcp.shutdown()


app = FastAPI(lifespan=lifespan)
```

- **SSE streams:** Active streams exit; `subscriptions/listen` streams end with a `complete` result.
- **Tasks:** Running task handlers are cancelled.
- **Streamed `tools/call`:** In-flight SSE `tools/call` handlers are cancelled and awaited for up to 5 s before `shutdown()` returns (a handler still running after that is left running and logged), and their streams end without a response frame. `shutdown()` does not wait for a client that has stopped reading; its stream ends once the client reads the frames already queued. JSON-mode calls, including a `2026-07-28` call that has sent no notification yet, are left to the ASGI server's drain; a streamed call that starts or commits after `shutdown()` begins is not cancelled.
- **uvicorn:** Lifespan shutdown runs after connections drain. Set `--timeout-graceful-shutdown` so long-lived streams close promptly.

## Logging

All loggers live under `fastapi_mcp_router.*`, so one handler or level on that name controls the library.

- **Client values:** Values a client controls (the method, the tool name, error messages that embed them) appear as quoted reprs cut to 80 characters, so a newline cannot forge a log line.
- **Session and task IDs:** IDs in log messages appear as 8-hex tags, not in full. Compute a tag with `hashlib.sha256(id.encode(errors="surrogatepass")).hexdigest()[:8]` to correlate lines. A low-entropy ID from `SessionCallbacks.creator` can still be guessed from its tag.
- **DEBUG:** `fastapi_mcp_router.router` at DEBUG logs each full request body as one escaped repr, uncut, so a newline in the body cannot forge a line; it may hold tool arguments with secrets. Request headers are logged too: `Authorization`, `Proxy-Authorization`, `X-API-Key`, `X-Auth-Token`, `X-Access-Token`, `Cookie`, `X-CSRF-Token`, and `Mcp-Param-*` are redacted, and `Mcp-Session-Id` is shown as its 8-hex tag. Do not enable DEBUG in production, or send it only to a restricted sink.
- **Exceptions:** An exception logged without a traceback appears as its repr cut to 80 characters, so a newline in its message cannot forge a line. An exception logged with a traceback shows only its type name in the message line; the traceback itself is not escaped. Use a JSON formatter if your handlers put client input in exception messages.

## OpenTelemetry

Install the optional dependency to enable tracing and metrics:

```bash
uv add 'fastapi-mcp-router[otel]'

# Or with pip
pip install 'fastapi-mcp-router[otel]'
```

The library emits one span per `tools/call` invocation and increments a `mcp.server.request.count` counter for each JSON-RPC request that passes protocol validation, and for legacy `notifications/initialized` and `notifications/cancelled`. The counter's only attribute is `rpc.method`: the method name, or `unknown` for a method name the router does not know or, on `2026-07-28`, does not route. Span attributes follow OTel RPC semantic conventions:

| Attribute | Value |
|-----------|-------|
| `rpc.system.name` | `jsonrpc` |
| `rpc.method` | `tools/call` |
| `rpc.jsonrpc.version` | `2.0` |
| `mcp.tool.name` | Tool name if registered and at most 128 characters, otherwise `unknown`; the span name `mcp tools/call <name>` follows the same rule |
| `error.type` | Name of the first class in the exception's MRO whose name does not start with `_`, so a private subclass of `MCPError` reports `MCPError`. It is the exception that ends the call with a JSON-RPC error. The tool handler and its dependencies end a call only with `MCPError` or a subclass: an unexpected exception there is wrapped as `MCPError` (`-32603`) first, so it reports `MCPError`. An exception raised outside the tool handler is not wrapped and reports its own class: a `tool_filter` result that is not a list of tool names or `None` reports `TypeError`, and an exception the filter raises reports that exception's class. A scope rejection (HTTP 403) reports `MCPError`. A scope reader result that is not an iterable of strings reports `TypeError`, and an exception the scope reader raises reports that exception's class. A `ToolError` or other `isError` result, and a cancelled call, set neither `error.type` nor an ERROR status |

On error the span status is ERROR with no description and no exception event, so exception text does not reach a trace backend. The server log has the failure instead. An `MCPError` that ends the call, whether the tool raised it or argument checking did, is logged at WARNING as `MCP protocol error` with its code and at most 80 characters of its message, without a traceback. An unexpected tool exception is also logged at ERROR with its traceback and chained causes before it is wrapped. Any other exception that ends the call is logged at ERROR with its class name and traceback, and the client gets `-32603` `Internal error`. On `2026-07-28` requests `tool_filter` runs before the span starts, so a filter failure there creates no span. A tool that becomes a task ends its span when the `CreateTaskResult` is returned; a later failure is written to the task record, not the span.

With `TelemetryConfig(extract_trace_context=True)`, a `tools/call` request that carries `traceparent` or `tracestate` string values in `params._meta` has that trace context extracted and used as the parent of the tool span, so client traces continue through the server. Missing or non-string values are ignored. Extraction is a no-op when `opentelemetry-api` is not installed.

These values come from the client, so extraction is off by default: with the default, a client cannot choose the trace id or sampling flag of your spans. Pass `telemetry=TelemetryConfig(extract_trace_context=True)` to continue client traces for trusted clients. `baggage` is not extracted unless you also set `extract_baggage=True` in `TelemetryConfig`, because it propagates to downstream services. `TelemetryConfig` raises `ValueError` if `extract_trace_context=True` is combined with `enabled=False`, or if `extract_baggage=True` is combined with `extract_trace_context=False` (the default) or `enabled=False`.

When `opentelemetry-instrumentation-fastapi` creates an HTTP span, MCP spans nest under it automatically via OTel context propagation.

Disable telemetry explicitly:

```python
mcp = MCPRouter(telemetry=TelemetryConfig(enabled=False))
```

Without `opentelemetry-api` installed, all tracing is a silent no-op. The library imports and runs without error.
