# Sessions, Streams, and Notifications

Read this page when your server needs state that lasts across requests: pushing notifications to clients, resource subscriptions, or sampling and elicitation on `2025-*` clients. Without `sessions=` the router is stateless. Stateless is the default, and it is what AWS Lambda needs.

Sessions apply to legacy requests, the `2025-*` protocol versions that start with `initialize`. A `2026-07-28` request is always stateless, but with a session store it can open a `subscriptions/listen` stream; see [Listening for notifications](#listening-for-notifications-2026-07-28). The full mode rules are in [Request Modes](router.md#request-modes).

## Enabling Stateful Mode

Pass a `SessionStore` through `SessionConfig`. A runnable server is in [`examples/server.py`](../examples/server.py).

```python
from fastapi_mcp_router import InMemorySessionStore, MCPRouter, SessionConfig

mcp = MCPRouter(
    sessions=SessionConfig(store=InMemorySessionStore(ttl_seconds=3600)),
)
```

Pick the store by where your server runs:

| Store | Use it when |
|-------|-------------|
| `InMemorySessionStore` | One process: local development, tests, or a single worker. Sessions are lost on restart. |
| `RedisSessionStore` | Several workers or containers, or sessions must survive a restart. Install with `uv add 'fastapi-mcp-router[redis]'` or `pip install 'fastapi-mcp-router[redis]'`. |
| A custom `SessionStore` | You keep session state in another database. See [Custom SessionStore](#custom-sessionstore). |
| `SessionCallbacks` | Your app already owns session records. See [Callback sessions](#callback-sessions). |

The router serves these HTTP endpoints at the mounted prefix. POST and DELETE exist on every router. GET needs `SessionConfig.legacy_sse=True`:

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/mcp` | Streamable HTTP. Legacy requests: JSON, or SSE based on the `Accept` header with a session store; always JSON with callback sessions. `2026-07-28` requests: see [Request Modes](router.md#request-modes) |
| DELETE | `/mcp` | Session termination (204 on success; requires authentication; 400 without the `Mcp-Session-Id` header; 404 for an unknown, expired, or other-caller session; 405 with callback sessions that have no `deleter` or on a router with no session store or callbacks; 405 with `Allow: POST` before authentication for a `2026-07-28` header; 400 `-32602` after authentication for an `MCP-Protocol-Version` header naming no supported legacy version, before the checks that follow) |
| GET | `/mcp` | Legacy SSE stream (only when `SessionConfig.legacy_sse=True`, without it every GET gets Starlette's 405; `SessionConfig` itself requires `store` or `callbacks`); counts toward `SessionConfig.max_listen_streams_per_caller` (HTTP 429 `too_many_streams` over the limit; 405 with `Allow: POST` for a caller without a Bearer token with callback sessions; 405 with `Allow: POST` before authentication for a `2026-07-28` header; 400 `-32602` after authentication for an unsupported legacy `MCP-Protocol-Version` header) |

On legacy requests, the `Mcp-Session-Id` header tracks the session. With a session store, a legacy client that sends `Accept: text/event-stream` on POST receives a `StreamingResponse` with the JSON-RPC result as an SSE data event. Without that header, or with callback sessions, a legacy POST returns a standard `JSONResponse`. A `2026-07-28` `tools/call` can stream without a store; see [Rules on 2026-07-28 requests](tool-context.md#rules-on-2026-07-28-requests).

## Session Lifecycle

These steps describe legacy requests. With callback sessions, only a caller with a Bearer token gets a session; see [Callback sessions](#callback-sessions).

1. Client sends `initialize` via POST (with or without `Accept: text/event-stream`)
2. Server creates a session, returns `Mcp-Session-Id` header
3. Client sends requests via POST with `Mcp-Session-Id`
4. For SSE streaming with a session store: client POSTs with `Accept: text/event-stream` to receive SSE responses
5. With `SessionConfig.legacy_sse=True`: client may also open GET SSE stream for server-push events
6. Client sends an authenticated DELETE to terminate, or session expires after TTL
7. A request with a terminated, expired, or unknown session ID returns HTTP 404; the client re-initializes to get a new session
8. With callback sessions and no `SessionCallbacks.deleter`, DELETE returns 405, so clients cannot end the session and it lasts until your storage drops it

## Session Stores

Both built-in stores share the same expiry and limits. The defaults suit most servers; change them only when a limit rejects real traffic.

### Expiry and Limits

| Setting | Default | What it limits |
|---------|---------|----------------|
| `ttl_seconds` | 3,600 (both stores) | Seconds of inactivity before a session expires; must be a positive `int`, or the store raises `ValueError`. An open legacy GET or listen stream keeps its session alive. |
| `max_sessions` | 10,000 | Live sessions from all callers, checked when the store creates a session |
| `max_sessions_per_caller` | `max(1, max_sessions // 10)`, so 1,000 | Live sessions of one caller, checked when the router binds the owner during `initialize` and `subscriptions/listen` |

- **Opting out:** `None` turns a limit off. `max_sessions_per_caller` defaults to `None` when `max_sessions` is `None`.
- **What counts:** Every live entry counts, including `subscriptions/listen` sessions, which count toward both limits.
- **Both apply:** The first limit reached rejects the request.
- **Rejection:** `initialize` or `subscriptions/listen` gets `-32000` at HTTP 200: "Too many active sessions" for `max_sessions`, "Too many active sessions for this caller" for `max_sessions_per_caller`. This is not the listen-stream cap, which returns HTTP 429.
- **Validation:** An explicit `max_sessions_per_caller` must be a positive `int` or `None` (a `bool` is rejected). Unless `max_sessions` is `None`, it must be strictly less than `max_sessions`. Otherwise the constructor raises `ValueError`.
- **Scope:** `InMemorySessionStore` counts per process. `RedisSessionStore` counts across workers.

**Who counts as one caller.** Each caller identity has its own count (see [Session Ownership](#session-ownership)). Without an `AuthConfig`, each distinct `X-API-Key` or Bearer token is a separate caller. Requests with no derivable identity share one anonymous count. That happens when the `AuthConfig.validator` accepts a request with no `oauth_client_id`, `connection_id`, Bearer token, or API key.

`max_sessions_per_caller` is a fairness control, not an abuse boundary. Without an `AuthConfig`, any non-empty `X-API-Key` or Bearer value is a new caller identity.

**Binding rules.** A session counts toward `max_sessions_per_caller` only once a store call binds it to its owner; a session that is created but not yet bound does not count. Later `update()` calls on an already-bound session never check the limit and never remove the session. An `update()` that changes the owner of a bound session moves it to the new owner without a limit check and frees the old owner's slot. Deleting or expiring a session unbinds it, so an `update()` that stores it again is a new binding, checked like a first `update()`.

**Subscribe races.** A `resources/subscribe` or `resources/unsubscribe` racing a `DELETE` or expiry returns `-32602` "Session not found" and never re-binds the session. Only a custom store whose `add_subscription()` or `remove_subscription()` call `update()` re-binds it, and at the limit that request gets `-32000`.

### InMemorySessionStore

Stores sessions in a dict guarded by an `asyncio.Lock`. State is not shared between workers and is lost on restart, so use `RedisSessionStore` in production.

- `get()` removes an expired session when it is read; the `create()` sweep keeps sessions that are never read again from accumulating.
- `create()` sweeps expired sessions at most once per `ttl_seconds`.
- A full store sweeps expired sessions at most once per `min(1 s, ttl_seconds)`, then rejects if it is still full.

### RedisSessionStore

Shares sessions across workers and containers. Requires the `redis` package. It is a reference implementation of the `SessionStore` guarantees, supported on standalone Redis. It is not tested on Redis Cluster: use it there at your own risk. To run on Redis Cluster or another backend with guarantees you control, implement your own store; see [Custom SessionStore](#custom-sessionstore) and [Testing a custom store](testing.md#testing-a-custom-store).

```python
import redis.asyncio as redis
from fastapi_mcp_router import RedisSessionStore

client = redis.Redis.from_url("redis://localhost")
store = RedisSessionStore(redis_client=client)
```

- **Keys:** `{prefix}session:{id}` (JSON) and `{prefix}queue:{id}` (list), plus the index sets described below. Every key starts with `key_prefix` (default `mcp:`); give each app or environment that shares a Redis database its own prefix, and no prefix may be a prefix of another.
- **Failed dequeue can lose messages:** If the connection drops after Redis applied the dequeue pipeline, `dequeue_messages` raises an `MCPError` although the batch it removed is already gone. The error does not mean the queue is intact. The store rejects a retrying standalone Redis client at construction, so the dequeue is never re-sent; it cannot check a cluster client, which retries by default. The router's streams retry on the next tick. See [Retrying clients](operations.md#retrying-clients).
- **`max_sessions` is soft:** The count and the insert are not atomic, so concurrent creates on several workers can overshoot slightly.
- **`max_sessions_per_caller` is strict on standalone Redis:** A binding never succeeds past the limit, though a concurrent binding can be refused even when it would have fit.
- **ACL:** A command the Redis ACL denies fails with `-32603`. The store always sends `ZADD`, `ZRANGEBYSCORE`, `ZREM`, and `ZREMRANGEBYSCORE`, plus `ZCOUNT` only with `max_sessions` set and `ZCARD` only with a per-caller limit; allow all six whatever the limits. Keys and commands are listed in [Redis ACL](operations.md#redis-acl).

#### How RedisSessionStore Keeps Sessions

You need this section only to operate or debug the Redis data.

- **Writes:** `create()` writes the session with `SET key value EX ttl`. `update()` runs a Lua `EVAL` that does `GET`, then `SET` with the TTL, and returns the old record, so the key always carries its TTL. `initialize` calls `update()`, so it needs `EVAL` in the ACL, as `enqueue_message` does.
- **Reads:** `get()` sends no `SET`. One pipeline refreshes the session TTL and the queue TTL with `EXPIRE`, which does not create a missing key (so a session with no queue gets none), so it does not overwrite a concurrent `update()` or recreate a deleted session. When `EXPIRE` finds the key gone, it removes the index and owner entries it just added and returns `None`.
- **`last_activity`:** `update()` sets it to the current time and ignores a value the caller set, so an update extends the session's life. The stored value is the time of the last `create()`, `update()`, or subscription change. `get()` returns a `Session` whose `last_activity` is the current time.
- **Session index:** The store always keeps a sorted set at `{prefix}session-index`, scored by each key's expiry time. These calls refresh the score: `get()`, `update()`, an `add_subscription()` that adds the URI or finds it already subscribed, and a `remove_subscription()` that removes a URI. `list_sessions()` reads it, so it never scans the keyspace. `create()` prunes entries past a 60 second grace window and, with `max_sessions` set, counts the unexpired entries and rejects a new session at the cap.
- **Subscriber index:** One sorted set per subscribed URI at `{prefix}session-subscribers:{sha256(uri)}`, scored the same way, backs `find_subscribers()`. It is written whether or not `max_sessions` is set.
- **Supersets:** The index sets are checked against the session records. `list_sessions()` and `find_subscribers()` return only sessions whose key still exists (and, for `find_subscribers()`, whose record lists the URI), so a stale entry is never returned.
- **Owner index:** `max_sessions_per_caller` keeps one sorted set per owner at `{prefix}session-owner:{sha256(owner)}` (`{prefix}session-owner:anonymous` for an anonymous caller), scored by key expiry. The first `update()` of a session binds it, and a new binding past the limit removes the session and fails with `-32000`. An `update()` that changes the owner of a bound session sends `ZREM` on the old owner's set and is never refused. The `ZREM` is a second round trip after the transaction commits, because the old owner is only known from the replaced record; if it fails or the process dies in between, the old owner's slot stays held until the entry expires (one session TTL).
- **Atomic binding:** On standalone Redis the prune, `ZADD`, and `ZCARD` run in one `MULTI`/`EXEC` transaction. A binding that takes the owner past the limit is removed and refused. The refused entry counts until it is removed.
- **Older sessions:** `get()` adds a session to its owner set, so sessions created before the limit existed are counted on first read. A `get()` before a session's first `update()` therefore binds it without the limit check, and that `update()` is not refused. The router always calls `update()` right after `create()`, so its own flows are not affected.
- **Rolling upgrades:** While old and new workers share one Redis, workers on 0.5.0 and earlier write no owner sets, so new workers can over-count or under-count a caller for up to one TTL. Workers on 0.9.0 and earlier never write the subscriber sets, and write the session index only when `max_sessions` is set (the default; 0.5.0 and earlier never). During a rolling upgrade, `find_subscribers()` can omit a session whose subscriptions only old workers changed, and `list_sessions()` can omit a session that only old workers running with `max_sessions=None` created or refreshed. Both last until an upgraded worker's `get()` or `update()` of that session, at most one session TTL after the last old worker stops. A `notify_*` call can miss that session during the window. This window is a temporary exception to the store contract checks `check_list_sessions_has_live_sessions` and `check_find_subscribers_matches_exact_uri`. Downgrading to 0.9.0 orphans only the subscriber sets, which expire within one TTL plus 60 s.
- **Deletes:** `delete()` always reads the session first to find its subscribed URIs and, with a per-caller limit, its owner; then deletes the session and queue keys and removes the owner, URI-set and session-index entries in one pipeline (one `MULTI`/`EXEC` transaction on standalone Redis), so a failure leaves the session and its entries together. A record whose owner cannot be read is still deleted.
- **Queue cleanup:** `dequeue_messages()` returns `[]` and deletes the queue once the session key is gone.

### Custom SessionStore

Implement the `SessionStore` ABC with its 11 abstract async methods: `create`, `get`, `peek`, `update`, `delete`, `enqueue_message`, `dequeue_messages`, `list_sessions`, `find_subscribers`, `add_subscription`, `remove_subscription`. See [SessionStore](reference.md#subscription-methods). The `SessionStore` docstring lists the guarantees, and `SESSION_STORE_CHECKS` runs one check for each; see [Testing a custom store](testing.md#testing-a-custom-store).

- **`ttl_seconds` and `max_sessions`:** Optional class or instance attributes, both `None` by default (unknown or unlimited). Set them when the store knows its inactivity TTL or session cap: the router reads them directly. Each must be `None` or a positive `int`, never a `bool`; `check_declared_limits_are_none_or_positive` checks this.
- **`peek()`:** Must return the session like `get()` (`None` when absent or expired) without refreshing its activity or extending its lifetime. The router uses it before the owner check, so a non-owner cannot keep another caller's session alive.
- **`update()`:** Must persist `Session.owner`. A store that drops it fails `initialize` with `-32603`.
- **Size check:** `initialize` rejects `clientInfo` plus `capabilities` over 16,384 bytes of compact JSON with `-32602` before the store is called.
- **`wait_for_messages()`:** Optional. The router calls it on every stream tick to wait for the next queued message, in place of `dequeue_messages()`. The default returns queued messages at once, then polls `dequeue_messages()` once a second until `timeout_seconds` elapses; a `timeout_seconds` of zero or less checks once without blocking. Override it only if the backend can wake a waiter sooner. It must not return an empty list before `timeout_seconds` elapses, and a message enqueued during the wait must be returned by that call, the next wait, or a `dequeue_messages()` call; it is lost only if the call is cancelled, or raises, after it has taken messages off the queue. The router cancels a pending wait only when the stream ends. If the store raises, both stream kinds log a warning, with the traceback for any exception other than `MCPError`, and retry on the next tick, and five consecutive failures end the stream: a legacy SSE stream ends with an `event: error` frame; a `subscriptions/listen` stream ends with a JSON-RPC error frame carrying an `MCPError`'s code and message, and its data when set, or `-32603` "Internal error" for any other exception.
- **Subscriptions:** `add_subscription()` and `remove_subscription()` are abstract and must each be one atomic step (a compare-and-set, Lua script, or transaction), or concurrent `resources/subscribe` calls can lose a uri and overshoot the 100-subscription limit. The contract suite checks that concurrent changes are kept.

**Task records** are not session data. The tasks extension keeps them in a separate `TaskStore`; see [Task stores](tasks.md#task-stores).

## Session Ownership

A session belongs to the caller that created it, so one user cannot read or end another user's session. The router binds the session at `initialize` to the caller's identity (`Session.owner`). Legacy POST, GET, and DELETE requests that carry the session ID must come from the same caller. A different caller receives HTTP 404, the same as an unknown session, so session IDs cannot be probed. With callback sessions, requests without a Bearer token follow [Callback sessions](#callback-sessions). A legacy DELETE without valid credentials returns 401 before any session lookup. A `2026-07-28` POST ignores the session ID, and a `2026-07-28` GET or DELETE returns 405.

The identity is the first available of:

1. `oauth+conn:{n}:{oauth_client_id}:{connection_id}` when both `request.state.oauth_client_id` and `request.state.connection_id` are set (`n` is the length of `oauth_client_id` in characters, so the pair is unambiguous)
2. `oauth:{request.state.oauth_client_id}` when only `oauth_client_id` is set
3. `conn:{request.state.connection_id}` when only `connection_id` is set
4. `sha256:` plus the SHA-256 digest of `bearer:<token>` for the Bearer token
5. `sha256:` plus the SHA-256 digest of `api_key:<key>` for the `X-API-Key` value

Bearer and API-key identities both start with `sha256:` and differ by the hashed input, so the same string sent as a Bearer token and as an API key yields different identities.

### Setting a Stable Per-User Identity

Most servers should set `request.state.connection_id` to a stable per-user value, such as the token's `sub` claim. Do it in the `AuthConfig.validator`, which receives the request:

```python
async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> object:
    if bearer_token is None:
        return False
    claims = await verify_token(bearer_token)  # returns None if invalid
    if claims is None:
        return False
    request.state.connection_id = claims["sub"]
    return claims
```

FastAPI middleware that runs before the router also works.

Set `connection_id` only from a credential the validator has verified. An unverified claim lets any caller take over another user's sessions and tasks.

- **Token refresh:** Without `connection_id` or `oauth_client_id`, the identity is the token digest. A client that refreshes its Bearer token mid-session gets a new digest, receives 404, and must re-initialize. With `oauth_client_id` alone, the identity is `oauth:{id}`, stable across token refresh. With both set, the identity is the pair, so `connection_id` must be stable across token refresh.
- **`oauth_client_id` is the app, not the user:** With only `oauth_client_id` set, all users of that client share one owner. They can use each other's sessions and tasks given the id, and share one `max_sessions_per_caller` count (1,000 by default). To separate users, set a per-user `connection_id` alongside it. Otherwise accept the shared identity and size `max_sessions_per_caller` for the client's whole user base, or pass `None`.
- **No raw credentials:** The router stores only the digest. It is unsalted SHA-256, so API keys must be high-entropy.
- **Empty values:** Empty-string `oauth_client_id` and `connection_id` count as unset when the identity is derived. `SessionCallbacks.creator` receives both values as the validator set them, so one can be an empty string.
- **Anonymous sessions:** A session has no owner when the validator accepts a request with no Bearer token or `X-API-Key` and sets neither identifier. Only an anonymous caller can use it; an authenticated caller gets 404, the same as for another caller's session.
- **Per-caller limits:** Each identity has its own `max_sessions_per_caller` count; see [Expiry and Limits](#expiry-and-limits).
- **Store contract:** A session store must return `Session.owner` from `get()` after `update()`. If the owner does not round-trip, the router deletes the new session and `initialize` fails with `-32603`. This is the second guarantee in the `SessionStore` docstring, and `check_update_persists_every_field` tests it.
- **Client replies:** JSON-RPC replies from a different caller than the session owner (store or callback sessions) are ignored (the response is still 202).

### Callback Sessions

Use `SessionConfig(callbacks=...)` instead of `SessionConfig(store=...)` when your app already stores session records. Your `creator` builds `MCPSessionData`, your `getter` loads it, and an optional `deleter` removes it.

```python
mcp = MCPRouter(
    sessions=SessionConfig(callbacks=SessionCallbacks(get_session, create_session, deleter=delete_session)),
)
```

The rules in this list cover legacy requests. A `2026-07-28` request never calls `creator`, `getter`, or `deleter`.

- **Bearer callers only:** Only a request with a Bearer token can create or resume a callback session. A JSON-RPC request without one, such as an API-key caller's, is served as [legacy stateless](router.md#request-modes). The router calls neither `creator` nor `getter` for it, returns no `Mcp-Session-Id`, and ignores one it sends.
- **Lookups without a Bearer token:** A client reply with a session ID still calls `getter` to check the owner. So does a DELETE with a session ID when a `deleter` is set.
- **Owner:** `MCPSessionData.owner` is a read-only property derived from `oauth_client_id` and `connection_id` (`oauth+conn:{n}:{oauth_client_id}:{connection_id}` when both are set, else `oauth:{oauth_client_id}`, else `conn:{connection_id}`, else `None`). There is no `owner=` argument. Persist both ids in `creator` and return them from `getter`. A GET or POST with a Bearer token and a session ID from a different caller then gets 404.
- **No identity:** A Bearer request that would create a session gets 401 when both ids are unset or empty, and `creator` is not called. Such requests are `initialize` and, with `legacy_sse=True`, a GET without `Mcp-Session-Id`.
- **Creation fails closed:** When the session that `getter` returns is not bound to the creating caller, the router logs an error, refuses the session, and the request gets HTTP 500 (`internal_error`, "Failed to create session"). With a `deleter`, the router deletes the refused session (a failing `deleter` is logged) and the client still gets the 500. Without one, the refused session stays in your store, so the creator must bind the ids it receives. A `getter` that returns `None` does not trigger the `deleter`.
- **GET:** With `legacy_sse=True`, a legacy GET from a caller without a Bearer token, such as an API-key caller, returns 405 with `Allow: POST`. An unsupported `MCP-Protocol-Version` header gets 400 before this 405 (see [HTTP Status Codes](router.md#http-status-codes)).
- **DELETE:** With a `deleter`, DELETE with a session ID calls it for the owner and returns 204. Without one, DELETE returns 405. An unsupported `MCP-Protocol-Version` header gets 400 before this 405 (see [HTTP Status Codes](router.md#http-status-codes)).

Callback sessions have no message queue. On legacy requests, `resources/subscribe`, sampling, elicitation, progress, and logging need `SessionConfig(store=...)`. On `2026-07-28` requests, sampling, elicitation, progress, and logging work without a store; see [ToolContext by Mode](tool-context.md#toolcontext-by-mode). `subscriptions/listen` exists only on `2026-07-28` and needs a store: without one it returns `-32601` at HTTP 404. The `notify_*` helpers need a store on every version and do nothing without one. Only `event_subscriber` events reach a callback-mode GET stream.

## Message Queue

Each session has a bounded message queue (1,000 messages max). Enqueue silently drops messages when the queue is full. Dequeue returns all messages and clears the queue atomically, and under concurrent dequeues each message is returned exactly once. Any store must keep these guarantees; the contract suite checks them.

`RedisSessionStore` is one implementation: `enqueue_message` runs one `EVAL` script on `{prefix}queue:{id}`. Below 1,000 messages it runs `LPUSH` and `EXPIRE` and returns 1; otherwise it pushes nothing, returns 0, and the store logs the drop. It needs `EVAL` in the ACL; see [Redis ACL](operations.md#redis-acl).

## Application Events over Legacy SSE

Supply an `EventSubscriber` callback for application-driven server-to-client events (`SessionConfig.event_subscriber` requires `legacy_sse=True`; without it `SessionConfig` raises `ValueError`):

```python
from fastapi_mcp_router import EventSubscriber, InMemorySessionStore, MCPRouter, SessionConfig


async def my_events(session_id: str, last_event_id: int | None):
    """Yield (event_id, json_rpc_notification) tuples."""
    event_id = (last_event_id or 0) + 1
    yield (
        event_id,
        {
            "jsonrpc": "2.0",
            "method": "notifications/message",
            "params": {"level": "info", "data": "heartbeat"},
        },
    )


mcp = MCPRouter(
    sessions=SessionConfig(
        store=InMemorySessionStore(),
        legacy_sse=True,
        event_subscriber=my_events,
    ),
)
```

The SSE stream merges application events with protocol messages (progress, sampling, logs). Application events carry an `id:` line; queued protocol messages carry none and are not replayed. The `Last-Event-ID` header enables stream resumption after disconnection. An `event_subscriber` that raises ends a store-backed or callback stream with an `event: error` frame (JSON-RPC `-32603`, "Internal stream error") after logging the error.

## Per-Request Streams and Delivery Notes

This section covers legacy stateful mode. When a `tools/call` POST sends `Accept: text/event-stream` and a session store is configured, progress, log, sampling, and elicitation messages for that request are delivered on the POST's own SSE stream, followed by the final response. A client disconnect does not cancel the tool; later messages go to the session queue and the dropped final response is logged.

- **JSON-mode POSTs:** Without `text/event-stream` in `Accept`, messages still go to the session queue, so the client needs a GET stream to receive them.
- **One worker per exchange:** Request correlation for sampling and elicitation replies is in-process only: the client's reply must reach the same worker that issued the request.
- **GET stream cap:** A legacy `GET /mcp` stream (store or callbacks) counts toward `SessionConfig.max_listen_streams_per_caller` (default 10, per worker). Over the limit it returns HTTP 429 `too_many_streams`, and a store session is not extended. In callback mode a GET with an unknown session id at the cap gets 429, not 404, because the slot is checked before the session lookup.
- **`2026-07-28`:** These requests follow different rules; see [Rules on 2026-07-28 requests](tool-context.md#rules-on-2026-07-28-requests).

## Listening for Notifications (2026-07-28)

A `2026-07-28` client has no session, so it opens a `subscriptions/listen` stream to receive notifications. The stream is a long-lived SSE response to a POST with `Accept: text/event-stream`, and it requires a session store. `params.notifications` selects what to receive:

```json
{"jsonrpc": "2.0", "id": 7, "method": "subscriptions/listen",
 "params": {"notifications": {"toolsListChanged": true, "resourceSubscriptions": ["file:///data/report.txt"]}}}
```

- **Filter keys:** `toolsListChanged`, `promptsListChanged`, `resourcesListChanged` (booleans) and `resourceSubscriptions` (up to 100 URIs). With `tasks=`, also `taskIds` (up to 100); see [Tasks](tasks.md#limits).
- **Ack:** The first frame is `notifications/subscriptions/acknowledged`, listing what the server honors. A feature the server does not offer is dropped from the ack.
- **Tagging:** Every frame carries `_meta["io.modelcontextprotocol/subscriptionId"]` equal to the request id. The one exception is the JSON-RPC error frame that ends a stream after a store error.
- **Triggering:** `notify_tools_list_changed()`, `notify_resources_list_changed()`, `notify_prompts_list_changed()`, and `notify_resource_updated(uri)` reach matching streams.
- **Polling latency:** The stream waits on its session queue with `SessionStore.wait_for_messages()`. Both bundled stores use the default, which polls once a second, so notifications can arrive about a second after the `notify_*` call. A custom store can override the method to wake sooner.
- **Stream cap:** Each caller may hold `SessionConfig.max_listen_streams_per_caller` streams (default 10, per worker; `None` is unlimited); beyond that the request returns HTTP 429. Legacy GET streams (store-backed or callback-mode) share the same per-caller count; over the limit a legacy GET returns 429 with `{"error": "too_many_streams"}`. A cap other than the default 10, including `None`, with callbacks and `legacy_sse=False` raises `ValueError`: no stream exists to cap.
- **Shutdown:** When the router's shutdown event is set the stream ends with a `complete` result. A disconnect or an expired session also ends it, and the internal session is deleted. Under uvicorn, lifespan shutdown runs after connections drain, so set `--timeout-graceful-shutdown` (or signal shutdown before the drain) for listen streams to close promptly.
- **Sessions:** Each stream appears in `list_sessions()` with `protocol_version` `2026-07-28`.
