# Sessions, Streams, and Notifications

This page covers legacy stateful sessions, SSE delivery, and `subscriptions/listen` streams on `2026-07-28`.

## Enabling Stateful Mode

Pass a `SessionStore`. A runnable server is in [`examples/server.py`](../examples/server.py).

```python
from fastapi_mcp_router import MCPRouter, InMemorySessionStore

mcp = MCPRouter(
    session_store=InMemorySessionStore(ttl_seconds=3600),
)
```

Stateful mode adds HTTP endpoints at the mounted prefix:

| Method | Path | Purpose |
|--------|------|---------|
| POST | `/mcp` | Streamable HTTP: JSON or SSE response based on `Accept` header |
| DELETE | `/mcp` | Session termination (204 on success; requires authentication; 405 with callback sessions that have no `deleter`) |
| GET | `/mcp` | Legacy SSE stream (only when `legacy_sse=True`); counts toward `StatelessConfig.max_listen_streams_per_caller` (HTTP 429 `too_many_streams` over the limit) |

The `Mcp-Session-Id` header tracks sessions across requests. Clients requesting `Accept: text/event-stream` on POST receive a `StreamingResponse` with the JSON-RPC result as an SSE data event. Without that header (or with `Accept: application/json`), POST returns a standard `JSONResponse`.

## Session Stores

**InMemorySessionStore** stores sessions in a dict with asyncio.Lock protection. Single-process only: state is not shared between workers and is lost on restart, so use `RedisSessionStore` for production. Sessions expire after `ttl_seconds` of inactivity; `create()` sweeps expired sessions at most once per `ttl_seconds`. `max_sessions` caps live sessions and defaults to 10,000 (`None` is unlimited): a full store sweeps expired sessions at most once per `min(1 s, ttl_seconds)`, then rejects `initialize`, and a `subscriptions/listen` request, with `-32000` ("Too many active sessions") at HTTP 200 if still full. This is not the listen-stream cap, which returns HTTP 429. Every live entry counts, including `subscriptions/listen` sessions. `max_sessions_per_caller` limits one caller's live sessions and defaults to `max(1, max_sessions // 10)` (1,000 at the default `max_sessions`), or `None` when `max_sessions` is `None`; pass `None` to opt out. The two limits differ: `max_sessions` counts every live entry from all callers and is checked when the store creates a session; `max_sessions_per_caller` counts one caller's live sessions and is checked when the router binds the owner during `initialize` and `subscriptions/listen`. A `resources/subscribe` or `resources/unsubscribe` racing a `DELETE` or expiry returns `-32602` "Session not found" and never re-binds the session; only a custom store using the default `SessionStore` subscription methods re-binds it through `update()`, and at the limit the request gets `-32000`. Both apply, and the first one reached rejects. Each caller identity has its own count (see [Session Ownership](#session-ownership)). Without an `auth_validator`, each distinct `X-API-Key` or Bearer token is a separate caller. Only requests with no derivable identity (no `oauth_client_id`, `connection_id`, Bearer token, or API key, which happens when an `auth_validator` accepts a request without credentials) share one anonymous count. `subscriptions/listen` sessions count toward both. `InMemorySessionStore` counts per process; `RedisSessionStore` counts across workers (see below). A rejection is `-32000` ("Too many active sessions for this caller") at HTTP 200, not the HTTP 429 of the listen-stream cap. An explicit `max_sessions_per_caller` must be a positive `int` or `None` (a `bool` is rejected) and, unless `max_sessions` is `None`, strictly less than it; otherwise the constructor raises `ValueError`. `max_sessions_per_caller` is a fairness control, not an abuse boundary: without an `auth_validator` any non-empty `X-API-Key` or Bearer value is a new caller identity, and callers with no identity share one anonymous bucket. An open legacy GET or listen stream keeps its session alive.

**RedisSessionStore** uses Redis for multi-instance deployments:

```python
import redis.asyncio as redis
from fastapi_mcp_router import RedisSessionStore

client = redis.Redis(host="localhost")
store = RedisSessionStore(redis_client=client, ttl_seconds=7200)
```

Keys follow the pattern `mcp:session:{id}` (JSON) and `mcp:queue:{id}` (list). Requires the `redis` package.

`max_sessions` (default 10,000, `None` is unlimited) caps live sessions. The store keeps a sorted set at `mcp:session-index`, scored by its key's expiry time. `create()` and `update()` write the session with `SET key value EX ttl`, so the key always carries its TTL. `get()` sends no `SET`: one pipeline refreshes the TTL with `EXPIRE`, which does not create a missing key, so it does not overwrite a concurrent `update()` or recreate a deleted session; when `EXPIRE` finds the key gone, it removes the index and owner entries it just added and returns `None`. With `max_sessions` set, the same pipeline refreshes the index score. The stored `last_activity` is the time of the last `create()` or `update()`; `get()` returns a `Session` whose `last_activity` is the current time. `None` for `max_sessions` skips the index. `create()` prunes expired entries, counts the rest, and rejects a new session at the cap with `-32000` ("Too many active sessions"). The cap is soft: the count and the insert are not atomic, so concurrent creates on several workers can overshoot slightly. `max_sessions_per_caller` (same default, opt-out, and `ValueError` rules as `InMemorySessionStore`) keeps one sorted set per owner at `mcp:session-owner:{sha256(owner)}` (`mcp:session-owner:anonymous` for an anonymous caller), scored by key expiry. The first `update()` of a session binds it, with the same binding semantics as above, and a new binding past the limit removes the session and fails with `-32000`. On standalone Redis the prune, `ZADD`, and `ZCARD` run in one `MULTI`/`EXEC` transaction, so concurrent bindings cannot overshoot: a binding that takes the owner past the limit is removed and refused with `-32000`, and a binding never succeeds past the limit. The refused entry counts until it is removed (one more round trip), so a concurrent binding in that window can be refused even though it would have fit. On Redis Cluster the pipelines are not transactional, so the per-owner limit is soft there and concurrent bindings can overshoot slightly. `get()` adds a session to its owner set, so sessions created before the limit existed are counted on first read. A `get()` before a session's first `update()` therefore binds it without the limit check, and that `update()` is not refused; the router always calls `update()` right after `create()`, so its own flows are not affected. `delete()` first reads the session to find its owner and removes the owner entry before deleting the key, two extra round trips; a record whose owner cannot be read is still deleted. A command the Redis ACL denies fails with `-32603`, and an ACL that blocks the sorted-set commands needs both `max_sessions` and `max_sessions_per_caller` set to `None` (the default `max_sessions_per_caller` is already `None` when `max_sessions` is `None`); keys and commands are listed in [Redis ACL](operations.md#redis-acl).

**Custom SessionStore** — implement the `SessionStore` ABC with its 9 abstract async methods: `create`, `get`, `peek`, `update`, `delete`, `enqueue_message`, `dequeue_messages`, `list_sessions`, `find_subscribers`. `peek()` must return the session like `get()` (`None` when absent or expired) without refreshing its activity or TTL; the router uses it before the owner check, so a non-owner cannot keep another caller's session alive. `update()` must persist `Session.owner`; a store that drops it fails `initialize` with `-32603`. `initialize` rejects `clientInfo` plus `capabilities` over 16,384 bytes of compact JSON with `-32602` before the store is called. `add_subscription()` and `remove_subscription()` are optional: their defaults use `get()` and `update()`, so a store shared across workers should override both with an atomic step (a compare-and-set, Lua script, or transaction) or concurrent `resources/subscribe` calls can lose a uri and overshoot the 100-subscription limit. See [SessionStore](reference.md#optional-methods).

**Task records** are not session data. The tasks extension keeps them in a separate `TaskStore`; see [Task stores](tasks.md#task-stores).

## Session Lifecycle

1. Client sends `initialize` via POST (with or without `Accept: text/event-stream`)
2. Server creates a session, returns `Mcp-Session-Id` header
3. Client sends requests via POST with `Mcp-Session-Id`
4. For SSE streaming: client POSTs with `Accept: text/event-stream` to receive SSE responses
5. With `legacy_sse=True`: client may also open GET SSE stream for server-push events
6. Client sends an authenticated DELETE to terminate, or session expires after TTL
7. A request with a terminated, expired, or unknown session ID returns HTTP 404; the client re-initializes to get a new session
8. With callback sessions and no `SessionCallbacks.deleter`, DELETE returns 405, so clients cannot end the session and it lasts until your storage drops it

## Session Ownership

A session is bound at `initialize` to the identity of the caller that created it (`Session.owner`). POST, GET, and DELETE that carry the session ID must come from the same caller. A different caller receives HTTP 404, the same as an unknown session, so session IDs cannot be probed. DELETE without valid credentials returns 401 before any session lookup.

The identity is the first available of:

1. `oauth+conn:{n}:{oauth_client_id}:{connection_id}` when both `request.state.oauth_client_id` and `request.state.connection_id` are set (`n` is the length of `oauth_client_id` in characters, so the pair is unambiguous)
2. `oauth:{request.state.oauth_client_id}` when only `oauth_client_id` is set
3. `conn:{request.state.connection_id}` when only `connection_id` is set
4. `sha256:` plus the SHA-256 digest of the Bearer token
5. `sha256:` plus the SHA-256 digest of the `X-API-Key` value

- **No raw credentials:** The router stores only the digest. It is unsalted SHA-256, so API keys must be high-entropy.
- **Per-user identity:** `oauth_client_id` names the client application, not the end user. With only `oauth_client_id` set, all users of that client share one owner, so they can use each other's sessions and tasks given the id, and share one `max_sessions_per_caller` count (1,000 by default). To separate users, set a per-user `connection_id` (for example the token's `sub` claim) in the `auth_validator` alongside it (see below); the owner is then the pair, which separates sessions, tasks, and per-caller counts. Otherwise accept the shared identity and size `max_sessions_per_caller` for the client's whole user base, or pass `None`.
- **Empty values:** Empty-string `oauth_client_id` and `connection_id` count as unset, here and for the identifier passed to `SessionCallbacks.creator`.
- **Anonymous sessions:** A session has no owner when the validator accepts a request with no Bearer token or `X-API-Key` and sets neither identifier. Only an anonymous caller can use it; an authenticated caller gets 404, the same as for another caller's session.
- **Per-caller limits:** `max_sessions_per_caller` (derived default `max(1, max_sessions // 10)`) counts each identity separately in both stores. Without an `auth_validator`, every distinct `X-API-Key` or Bearer value is a new caller, so the limit is a fairness control, not an abuse boundary. With `RedisSessionStore`, the per-caller limit is strict on standalone Redis (a binding never succeeds past it, though a concurrent binding can be refused even when it would have fit) and soft on Redis Cluster (concurrent bindings can overshoot slightly), and the `max_sessions` cap is soft on Redis in both deployments (see [Session Stores](#session-stores)).

When `oauth_client_id` is unset, set `request.state.connection_id` to a stable per-user value (for example the token's `sub` claim). Without it, a client that refreshes its Bearer token mid-session gets a new digest, receives 404, and must re-initialize. When `oauth_client_id` is set, the identity is `oauth:{id}`, stable across token refresh, unless `connection_id` is also set: the identity is then the pair, so `connection_id` must be stable across token refresh.

Set the identity in the `auth_validator`, which receives the request:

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

A `session_store` must return `Session.owner` from `get()` after `update()`. If the owner does not round-trip, the router deletes the new session and `initialize` fails with `-32603`. JSON-RPC replies from a different caller than the session owner (`session_store` or callback sessions) are ignored (the response is still 202).

With `session_callbacks=SessionCallbacks(getter, creator, deleter=None)`, your `creator` builds `McpSessionData`. `McpSessionData.owner` is a read-only property derived from `oauth_client_id` and `connection_id` (`oauth+conn:{n}:{oauth_client_id}:{connection_id}` when both are set, else `oauth:{oauth_client_id}`, else `conn:{connection_id}`, else `None`); there is no `owner=` argument. Persist both ids in `creator` and return them from `getter`. GET and POST with a session ID from a different caller then get 404. Creation fails closed: when the session that `getter` returns is not bound to the creating caller, the router logs an error, refuses the session, and the request gets HTTP 500 (`internal_error`, "Failed to create session"). When a `deleter` is set, the router deletes the refused session (a failing `deleter` is logged) and the client still gets the 500; without one the refused session stays in your store, so the creator must bind the ids it receives. A `getter` that returns `None` does not trigger the `deleter`. DELETE with a session ID calls the `deleter` for the owner and returns 204; without a `deleter` it returns 405. `creator` is not called when both ids are unset or empty; the request gets 401.

```python
router = MCPRouter(
    registry,
    session_callbacks=SessionCallbacks(get_session, create_session, deleter=delete_session),
)
```

## Message Queue

Each session has a bounded message queue (1000 messages max). Enqueue silently drops messages when the queue is full. With `RedisSessionStore`, `enqueue_message` runs one `EVAL` script on `mcp:queue:{id}`: below 1,000 messages it runs `LPUSH` and `EXPIRE` and returns 1; otherwise it pushes nothing, returns 0, and the store logs the drop. It needs `EVAL` in the ACL; see [Redis ACL](operations.md#redis-acl). Dequeue returns all messages and clears the queue atomically.

## Application Events over Legacy SSE

Supply an `EventSubscriber` callback for application-driven server-to-client events (requires `legacy_sse=True`):

```python
from fastapi_mcp_router import EventSubscriber, MCPRouter, InMemorySessionStore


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
    session_store=InMemorySessionStore(),
    event_subscriber=my_events,
)
```

## Per-Request Streams and Delivery Notes

This section covers legacy stateful mode. When a `tools/call` POST sends `Accept: text/event-stream` and a session store is configured, progress, log, sampling, and elicitation messages for that request are delivered on the POST's own SSE stream, followed by the final response. A client disconnect does not cancel the tool; later messages go to the session queue and the dropped final response is logged.

- A legacy `GET /mcp` stream, with a `session_store` or `session_callbacks`, counts toward `StatelessConfig.max_listen_streams_per_caller` (default 10, per worker); over the limit it returns HTTP 429 `too_many_streams`, and a store session is not extended. In callback mode a GET with an unknown session id at the cap gets 429, not 404, because the slot is checked before the session lookup.
- JSON-mode POSTs (no `text/event-stream` in `Accept`) still use the session queue, so the client needs a GET stream to receive those messages.
- Request correlation for sampling and elicitation replies is in-process only: the client's reply must reach the same worker that issued the request.
- `2026-07-28` requests follow different rules; see [Rules on 2026-07-28 requests](tool-context.md#rules-on-2026-07-28-requests).

The SSE stream merges application events with protocol messages (progress, sampling, logs). The `Last-Event-ID` header enables stream resumption after disconnection.

## Listening for Notifications (2026-07-28)

With a `session_store`, a `2026-07-28` client opens `subscriptions/listen` to receive notifications on a long-lived SSE stream (POST with `Accept: text/event-stream`). `params.notifications` selects what to receive:

```json
{"jsonrpc": "2.0", "id": 7, "method": "subscriptions/listen",
 "params": {"notifications": {"toolsListChanged": true, "resourceSubscriptions": ["file:///data/report.txt"]}}}
```

- **Filter keys:** `toolsListChanged`, `promptsListChanged`, `resourcesListChanged` (booleans) and `resourceSubscriptions` (up to 100 URIs).
- **Ack:** The first frame is `notifications/subscriptions/acknowledged`, listing what the server honors. A feature the server does not offer is dropped from the ack.
- **Tagging:** Every frame carries `_meta["io.modelcontextprotocol/subscriptionId"]` equal to the request id.
- **Triggering:** `notify_tools_list_changed()`, `notify_resources_list_changed()`, `notify_prompts_list_changed()`, and `notify_resource_updated(uri)` reach matching streams.
- **Shutdown:** When the router's shutdown event is set the stream ends with a `complete` result. A disconnect or an expired session also ends it, and the internal session is deleted. Under uvicorn, lifespan shutdown runs after connections drain, so set `--timeout-graceful-shutdown` (or signal shutdown before the drain) for listen streams to close promptly.
- **Stream cap:** Each caller may hold `StatelessConfig.max_listen_streams_per_caller` streams (default 10, per worker); beyond that the request returns HTTP 429. Legacy GET streams (store-backed or callback-mode) share the same per-caller count; over the limit a legacy GET returns 429 with `{"error": "too_many_streams"}`. Requires `session_store` or `session_callbacks`; an explicitly set value with neither raises `ValueError`.
- **Polling latency:** The stream polls its session queue once per second, so notifications can arrive about a second after the `notify_*` call.
- **Sessions:** Each stream appears in `list_sessions()` with `protocol_version` `2026-07-28`.
