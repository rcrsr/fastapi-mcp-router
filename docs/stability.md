# Stability

Before 1.0, any minor release may break things. Each break is marked BREAKING in the [Changelog](../CHANGELOG.md). The promises below apply from 1.0.

The project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## Public API

The public API is the set of names in `fastapi_mcp_router.__all__`. For those names it covers the documented parameters, defaults, attributes, methods, return types, and raised exception types.

Not covered:

- Imports from submodules. Import from `fastapi_mcp_router`.
- Names that start with an underscore.
- Parameters the [API Reference](reference.md) does not document.
- The text of exception messages and log messages.

Widening an annotation (accepting more input, returning a subtype) is a minor change. Narrowing it is breaking.

## Wire behavior

Wire behavior is covered per protocol version: the HTTP statuses and JSON-RPC codes in [Protocol](protocol.md), the result and notification shapes, the header names, and the binding of sessions and tasks to the caller who created them.

A response that does not conform to the spec is a bug. The fix ships in a minor. It is marked BREAKING if clients can see the change.

## Protocol versions

- Adding a protocol version is a minor change.
- Removing one is breaking. It is deprecated first and removed in a major.
- Changing a negotiation rule is breaking and happens only in a major. The rules are clamping the `initialize` body version, rejecting an unsupported legacy version header with HTTP 400 on every legacy request, including GET and DELETE (a POST notification or client reply gets 202 and the notification is not dispatched), the default when the version header is missing, and rejecting unknown stateless versions.

## Deprecation

1. A minor release deprecates the feature. The docs and the Changelog `Deprecated` section name the replacement.
2. A deprecated Python API emits `DeprecationWarning`. Deprecated wire behavior logs one `WARNING` per process.
3. Removal happens only in the next major release. It comes at least one minor release and 90 days after the first warning.

To find uses early, run your tests with `-W error::DeprecationWarning`.

## Redis data

Redis key names and the way owner identity is derived and hashed are covered. Key names depend on `key_prefix`, and the default names (`mcp:` plus the key type) are the covered ones. The key list and the commands each store needs are in [Redis ACL](operations.md#redis-acl).

A minor may add fields to a stored record. Readers ignore fields they do not know. Removing, renaming, or retyping a field is breaking.

## Defaults

Documented defaults are covered.

A minor may tighten a security default, or add a default-on check, only to fix a vulnerability or to meet a spec MUST. It keeps an argument to opt out and is marked BREAKING. An urgent vulnerability fix may ship in a patch. Loosening a security default is breaking.

## Python and dependencies

- Supported Python versions are the CPython versions that have not reached end of life and that CI tests. A minor release may drop a version after its end of life.
- The FastAPI and Pydantic minimums are in `pyproject.toml`. A minor may raise them. A patch never does.
- Dropping support for a Pydantic major version is breaking.
- Optional extras follow the same rules.
- The package sets no upper bounds on dependencies.

## Provisional features

Some features are built on spec text that is not final (draft). They are marked Provisional in the [API Reference](reference.md) and listed here.

A minor release may change a provisional feature. The change is marked BREAKING and has a migration note. There is no runtime warning. A feature becomes stable in the first minor release after its spec text is final.

Provisional at 1.0 is the tasks extension:

- `TASKS_EXTENSION`
- `TaskConfig`
- `TaskStore`
- `TaskRecord`
- `TaskStatus`
- `InMemoryTaskStore`
- `RedisTaskStore`
- `TaskExistsError`
- `TaskLimitError`
- `TaskStoreHarness`
- `TASK_STORE_CHECKS`
- `ToolContext.start_task()`
- `task_support`

The Provisional rule wins over the wire behavior rules and the [Redis data](#redis-data) rules for the tasks extension. Task record fields, task Redis key names (`{prefix}task:*`, `{prefix}task-owner:*`, `{prefix}task-finished:*`) and tasks wire behavior may change in a minor release while the extension is Provisional. Each change is marked BREAKING. Once the extension is stable, the [Redis data](#redis-data) rule covers the task keys.

See [Tasks](tasks.md).

## Extension base classes

`SessionStore`, `TaskStore`, and `ResourceProvider` are meant to be subclassed. A minor release may add a method to them only with a default implementation; `SessionStore.wait_for_messages()` has one. A new abstract method or a stricter contract is breaking.

The task suite (`TaskStoreHarness`, `TASK_STORE_CHECKS`) is Provisional; see [Provisional features](#provisional-features). `SessionStoreHarness` and `SESSION_STORE_CHECKS` are stable. A minor release may add a check to a tuple only for a guarantee the store docstring already states. Check function names are test ids, so renaming one can change your test report but not the guarantee.

## Telemetry

The `rpc.*` span attributes follow the OpenTelemetry RPC conventions. Span names, metric names, and attributes may change in a minor release, with a Changelog entry. Logger names, log text, and log levels are not covered.

## Supported releases

Fixes go to the latest minor release only. After a new major release, the last minor of the previous major gets security fixes for 6 months.
