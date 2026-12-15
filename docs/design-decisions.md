# Design Decisions

This page lists behavior that is deliberate, not a bug or a gap. Each entry gives the choice, the reason, and a link to the page with the full rules. This page is a summary; the linked pages are authoritative.

## Request modes

- **Stateless by default; `sessions=SessionConfig(store=...)` turns on stateful mode.** There is no `stateful` flag: passing a store is the switch, and every stateful feature (streams, notifications, subscriptions) needs one. `2026-07-28` requests are always stateless. Tool code is the same in every mode, so an app moves to or from Lambda without edits. See [Request Modes](router.md#request-modes).
- **Only `initialize` negotiates the protocol version; the `MCP-Protocol-Version` header is checked.** On `initialize`, an unknown body `protocolVersion` is answered with the highest supported version at or below it, as the lifecycle spec allows. A legacy header must name `2025-11-25`, `2025-06-18`, or `2025-03-26` exactly. Any other header gets HTTP 400 with `-32602`, because the transport spec requires 400 for an invalid or unsupported header. A clamped header would serve a version the client never negotiated. A missing header still means `2025-03-26`, and a notification or client reply with a bad header gets 202. See [Legacy Negotiation](protocol.md#legacy-negotiation-2025-03-26-to-2025-11-25).

## Tools and dependencies

- **No tools generated from routes or OpenAPI.** A tool is written for a model, an endpoint for a developer, so you write tools by hand. See [Designing Tools](tool-design.md).
- **FastAPI's own dependency solver runs `Depends()`.** Tools, resources, and prompts get the same behavior as routes: nested dependencies, `yield` teardown, `dependency_overrides`, `Header()`, `Security()`. The solver is FastAPI internal API, so the floor is FastAPI 0.121.0, and CI tests both the floor and the newest release. See [Dependencies](tools.md#dependencies).
- **Input schemas are Pydantic models, and every call is validated.** `input_schema` takes a model class, not a JSON Schema dict, so the schema clients see is the schema the server enforces. The library adds no JSON Schema validator; Pydantic, already a FastAPI dependency, is the only engine. See [Explicit Schemas](tools.md#explicit-schemas).
- **Plain parameters in a dependency are rejected at registration.** FastAPI treats `def get_db(readonly: bool = False)` as a query parameter, even with a default. An MCP call has no query string, so registration raises `ValueError` instead of failing at call time. Use a nested `Depends()`, `Header()`, `Cookie()`, or a closure. See [Dependencies](tools.md#dependencies).
- **`Header()` on a handler parameter is not read.** Put it in a dependency or read `request.headers`. See [Dependencies](tools.md#dependencies).
- **Resource handlers do not get a bare `Request` parameter.** Tool and prompt handlers do. A resource handler reads the request through a dependency that takes `Request`. See [Depends() and Request](resources-prompts.md#depends-and-request).

## Errors and HTTP status

- **JSON-RPC errors return HTTP 200.** The exceptions are a disallowed Origin (403), failed authentication (401), an oversized body (413), and a legacy POST `MCP-Protocol-Version` header naming no supported version (400). On `2026-07-28`, failed request validation, a missing client capability, and failed `subscriptions/listen` checks return 400; an unroutable method returns 404; and a caller over the listen stream cap gets 429. Notifications and client responses return 202. See [Protocol Reference](protocol.md#stateless-request-validation-and-errors) and [subscriptions/listen](protocol.md#subscriptionslisten).
- **Invalid tool arguments are `-32602`.** On `2025-11-25` and later they are an `isError` result the model can read; on earlier versions a JSON-RPC error. See [Error Handling](tools.md#error-handling).
- **Two exception types pick the error channel.** `ToolError` returns an `isError` result the model can read and act on; `MCPError` returns a JSON-RPC error. See [Error Handling](tools.md#error-handling).
- **Internal error text stays on the server.** An unhandled exception reaches the client as `-32603` with a fixed message, and `tools/call` trace spans record only the exception class, never its text. The server log has the details. See [Error Flow](tools.md#error-flow) and [OpenTelemetry](operations.md#opentelemetry).
- **JSON-RPC batches are not supported.** MCP removed batching in `2025-06-18`.

## Security defaults

- **Origin validation is on by default.** The MCP spec requires it to stop DNS rebinding. Set `allowed_origins=["*"]` to turn it off. See [Origin Validation](auth.md#origin-validation).
- **Without an `AuthConfig`, only local callers get in.** The router accepts only a direct loopback peer with no proxy-forwarding header and a non-empty credential; everything else gets 401. This keeps the quickstart from becoming an open server once deployed. See [Auth Validator](auth.md#auth-validator).
- **Sessions and tasks belong to the caller that created them.** Another caller gets 404 for a session and `-32602` "Unknown task" for a task, the same as an unknown ID, so IDs cannot be probed. See [Session Ownership](sessions.md#session-ownership).
- **Resource limits are on by default.** `max_body_bytes` is 4 MiB, `max_sessions` is 10,000, and `max_sessions_per_caller` is 1,000. Pass `None` to opt out. `FileResourceProvider` reads are capped at 10 MB with no opt-out. See [Reverse Proxies and Body Limits](operations.md#reverse-proxies-and-body-limits) and [Provider-Based Resources](resources-prompts.md#provider-based-resources).
- **The Redis stores target standalone Redis.** `RedisSessionStore` is a reference implementation, untested on Redis Cluster, so Cluster use is at your own risk, and a deployment that needs Cluster can implement its own `SessionStore` and verify it with [the store contract suite](testing.md#testing-a-custom-store); `RedisTaskStore` needs standalone Redis. Keys are not hash-tagged, since that would rename every key. On standalone Redis the per-caller limit is strict and `max_sessions` is soft. The session and subscriber indexes are supersets that the store checks against the session records, so a stale index entry never lists a session that is gone. See [Session Stores](sessions.md#session-stores).

## Stores

- **Store interfaces state guarantees, never mechanisms.** `SessionStore` and `TaskStore` say what a method must do, such as "a terminal record never changes" or "each queued message is returned exactly once". They do not say how: locks, scripts, and indexes belong to the backend. Every bullet in a `Guarantees` list has a contract check, and a guarantee no check covers is not part of the interface. A guarantee that depends on the backend's clock, such as `peek()` not extending a session's lifetime, is checked through an optional harness hook (`SessionStoreHarness.elapse`) and skipped without it. See [Custom SessionStore](sessions.md#custom-sessionstore) and [Task stores](tasks.md#task-stores).
- **The Redis stores are reference implementations.** `RedisSessionStore` and `RedisTaskStore` are one way to meet the guarantees, not the definition of them. A custom store on another backend meets the same guarantees.
- **The bundled stores get you started; they do not cover every deployment.** They work out of the box for one app on one Redis, and the library does not grow them to cover every use case. For anything beyond them, implement `SessionStore` or `TaskStore` yourself, which is why both are abstract interfaces with a public contract suite. Examples include another backend, push-based waits, tuned index writes, or refusing `update()` for a session that was deleted or expired (both bundled stores write it again). See [Custom SessionStore](sessions.md#custom-sessionstore).
- **A public contract suite checks every store.** `SESSION_STORE_CHECKS` and `TASK_STORE_CHECKS` run the guarantees against any store you build, with a harness that makes the store. The built-in stores pass the same checks. See [Testing a custom store](testing.md#testing-a-custom-store).
- **Optional hooks have defaults.** `wait_for_messages()` has a default that is correct on any store. A backend with a push channel can override it. The default polls the queue once a second, and both bundled stores still use it, so a `notify_*` call can reach a stream about a second later. `add_subscription()` and `remove_subscription()` have no default: a get-then-update default loses concurrent changes on a store whose `update()` replaces the whole record, so each store supplies an atomic step. See [Subscription Methods](reference.md#subscription-methods).
- **`TaskStore` has no wait hook.** The worker that runs a task polls `get()` about once per second to pick up remote cancels and answers. See [Task stores](tasks.md#task-stores).
- **Backend-only settings live on the backend constructor.** `key_prefix` is an argument of `RedisSessionStore` and `RedisTaskStore`, not of the router or `TaskConfig`, because only a Redis store has keys. See [Redis ACL](operations.md#redis-acl).

## API and versioning

- **New features are opt-in behind one argument.** Related settings are derived, bad configuration raises `ValueError` at construction, and the quickstart stays the same.
- **Before 1.0, breaking changes ship without deprecation shims.** Each one has a migration note in the [Changelog](../CHANGELOG.md).
- **`tasks/result` and `tasks/list` return `-32601`.** Clients poll `tasks/get` or subscribe instead. See [Tasks](tasks.md#limits).
