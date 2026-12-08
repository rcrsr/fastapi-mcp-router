# Design Decisions

This page lists behavior that is deliberate, not a bug or a gap. Each entry gives the choice, the reason, and a link to the page with the full rules. This page is a summary; the linked pages are authoritative.

## Tools and dependencies

- **No tools generated from routes or OpenAPI.** A tool is written for a model, an endpoint for a developer, so you write tools by hand. See [Designing Tools](tool-design.md).
- **FastAPI's own dependency solver runs `Depends()`.** Tools, resources, and prompts get the same behavior as routes: nested dependencies, `yield` teardown, `dependency_overrides`, `Header()`, `Security()`. The solver is FastAPI internal API, so the floor is FastAPI 0.121.0, and CI tests both the floor and the newest release. See [Dependencies](tools.md#dependencies).
- **Plain parameters in a dependency are rejected at registration.** FastAPI treats `def get_db(readonly: bool = False)` as a query parameter, even with a default. An MCP call has no query string, so registration raises `ValueError` instead of failing at call time. Use a nested `Depends()`, `Header()`, `Cookie()`, or a closure. See [Dependencies](tools.md#dependencies).
- **`Header()` on a handler parameter is not read.** Put it in a dependency or read `request.headers`. See [Dependencies](tools.md#dependencies).
- **Resource handlers do not get a bare `Request` parameter.** Tool and prompt handlers do. A resource handler reads the request through a dependency that takes `Request`. See [Depends() and Request](resources-prompts.md#depends-and-request).

## Errors and HTTP status

- **JSON-RPC errors return HTTP 200.** The exceptions are a disallowed Origin (403) and an oversized body (413). On `2026-07-28`, failed request validation, a missing client capability, and failed `subscriptions/listen` checks return 400; an unroutable method returns 404; and a caller over the listen stream cap gets 429. Notifications and client responses return 202. See [Protocol Reference](protocol.md#stateless-request-validation-and-errors) and [subscriptions/listen](protocol.md#subscriptionslisten).
- **Invalid tool arguments are `-32602`.** On `2025-11-25` and later they are an `isError` result the model can read; on earlier versions a JSON-RPC error. See [Error Handling](tools.md#error-handling).
- **JSON-RPC batches are not supported.** MCP removed batching in `2025-06-18`.

## Security defaults

- **Origin validation is on by default.** The MCP spec requires it to stop DNS rebinding. Set `allowed_origins=["*"]` to turn it off. See [Origin Validation](auth.md#origin-validation).
- **Without `auth_validator`, only local callers get in.** The router accepts only a direct loopback peer with no proxy-forwarding header and a non-empty credential; everything else gets 401. This keeps the quickstart from becoming an open server once deployed. See [Auth Validator](auth.md#auth-validator).
- **Sessions and tasks belong to the caller that created them.** Another caller gets 404 for a session and `-32602` "Unknown task" for a task, the same as an unknown ID, so IDs cannot be probed. See [Session Ownership](sessions.md#session-ownership).
- **Resource limits are on by default.** `max_body_bytes` is 4 MiB, `max_sessions` is 10,000, and `max_sessions_per_caller` is 1,000. Pass `None` to opt out. See [Reverse Proxies and Body Limits](operations.md#reverse-proxies-and-body-limits).

## API and versioning

- **New features are opt-in behind one argument.** Related settings are derived, bad configuration raises `ValueError` at construction, and the quickstart stays the same.
- **Before 1.0, breaking changes ship without deprecation shims.** Each one has a migration note in the [Changelog](../CHANGELOG.md).
- **`tasks/result` and `tasks/list` return `-32601`.** Clients poll `tasks/get` or subscribe instead. See [Tasks](tasks.md#limits).
