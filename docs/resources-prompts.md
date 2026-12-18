# Resources, Prompts, and Completions

Read this page when the client needs data or templates, not actions. A resource is read-only data at a URI that the application or user chooses to load. A prompt is a message template the user picks. This page covers both, plus argument completion.

## Resources

### Decorator-Based Resources

Register resources with URI templates using simple `{name}` placeholders:

```python
@mcp.resource("config://{env}/settings")
async def env_settings(env: str) -> dict:
    """Return environment configuration."""
    return {"env": env, "debug": False}
```

Parameters in `{braces}` map to function arguments by name. Resources without parameters are static. Static URIs are listed in `resources/list`; parameterized ones appear only as templates in `resources/templates/list`.

- **Placeholders and parameters match:** Registration raises `ValueError` when a placeholder names a parameter that is not regular or keyword-only (positional-only, `*args`, or `**kwargs` itself), when a placeholder names no parameter and the handler has no `**kwargs`, or when a required parameter is neither a placeholder nor a `Depends()` parameter. Give such a parameter a default or add it to the template.
- **Unique templates:** Registering a URI template twice raises `ValueError`. The second registration does not replace the first.
- **Parentheses:** The decorator takes the template string, so a bare `@mcp.resource` raises `TypeError`.
- **One segment per placeholder:** A placeholder matches exactly one path segment and never matches `/`. For multi-segment needs, use one placeholder per segment or a `ResourceProvider`.
- **Rejected at registration with `ValueError`:** More than one placeholder in a segment (`{a}-{b}`, `{a}{b}`, `{host}:{port}`), operator expressions (`{+path}`, `{?q}`, `{a,b}`), and template names that are not unique valid identifiers.
- **Validate values yourself:** Values are passed undecoded and `..` is a valid segment, so check them before using them in paths, URLs, or keys.
- **URI length:** `resources/read`, `resources/subscribe`, `resources/unsubscribe`, and `subscriptions/listen` `resourceSubscriptions` reject URIs over 2,048 characters with `-32602`. `resources/read`, `resources/subscribe`, and `resources/unsubscribe` also return `-32602` for a missing, null or empty `uri` ("Missing uri parameter") and for a non-string `uri` ("Invalid params: uri must be a string"), on every protocol version.

A static resource:

```python
@mcp.resource("time://now", name="Current Time")
async def current_time() -> str:
    """Return UTC timestamp."""
    from datetime import UTC, datetime

    return datetime.now(UTC).isoformat()
```

### Provider-Based Resources

For dynamic resource collections (filesystems, databases), implement `ResourceProvider` or use the built-in `FileResourceProvider`:

```python
from fastapi_mcp_router import FileResourceProvider

mcp.register_provider(
    "file:///",
    provider=FileResourceProvider(
        root_path="/var/data/docs",
        allowed_extensions={".txt", ".md", ".json"},
    ),
)
```

`FileResourceProvider` enforces:

- Path traversal protection (rejects `..`)
- 10 MiB file size limit, enforced on the bytes read, so a file that grows after the size check is rejected
- Extension allowlist (default: `.txt`, `.md`, `.json`, `.yaml`), checked on the resolved path
- Root-relative URIs: listing returns `file:///<path relative to root_path>`, never the absolute root, and lists only paths a read accepts (no symlink that leaves the root or points to a disallowed extension); a file over 10 MiB is still listed and its read returns `-32602`; calling the provider directly accepts `file:///a.md`, `file://a.md` and `a.md` alike (over MCP the registered prefix routes the URI), and absolute filesystem paths are not accepted
- One not-found error: a path outside the root (including a symlink escape), a missing file, a directory, or a disallowed extension all return `-32602` `Resource not found: <uri>`
- Threaded reads: path resolution, the size check, the read, and the decoding or base64 encoding run in one worker thread, off the event loop, and listing walks the tree in a worker thread
- Trust boundary: the root must not be writable by untrusted parties; a symlink or file swapped in between the checks and the open is followed; a hard link to a file outside the root is not rejected
- Optional listing cache: pass `list_cache_ttl_seconds=<seconds>` to reuse one directory walk; it is off by default, staleness is bounded by the TTL, and concurrent `resources/list` calls share one walk, with or without a TTL (a joined call's listing can predate it by up to one walk); anything but a positive, finite number or `None` (including `bool`) raises `ValueError`; listed `Resource` objects are shared across cached and concurrent calls, so treat them as read-only
- Prefix: registering a `FileResourceProvider` under any prefix other than `file://` or `file:///` raises `ValueError`
- One root per prefix: register a provider under `file:///` (or `file://`) to receive every URI it lists; several `FileResourceProvider` roots under one prefix are unsupported because the first matching prefix wins

Templates are matched before providers and a placeholder never matches `/`, so a multi-segment URI under a shared prefix goes to the `ResourceProvider`; a resource template and a provider that share a URI prefix therefore need the same authorization.

### Custom Providers

Implement the `ResourceProvider` ABC:

```python
import json

from fastapi_mcp_router import Resource, ResourceContents, ResourceProvider


class DatabaseProvider(ResourceProvider):
    async def list_resources(self) -> list[Resource]:
        return [Resource(uri="db://users", name="Users", description="User table")]

    async def read_resource(self, uri: str) -> ResourceContents:
        data = await fetch_from_db(uri)
        return ResourceContents(uri=uri, text=json.dumps(data))  # exactly one of text or blob
```

### Resource Subscriptions

Call `await mcp.notify_resource_updated(uri)` when the content behind a URI changes. How clients subscribe depends on the [request mode](router.md#request-modes):

- **Legacy stateful with a session store:** Clients call `resources/subscribe`. Subscriptions are per session, with a maximum of 100 per session. With callback sessions it returns `-32601`.
- **`2026-07-28`:** Clients pass `resourceSubscriptions` to `subscriptions/listen`; see [Listening for Notifications](sessions.md#listening-for-notifications-2026-07-28).
- **Legacy stateless:** Subscriptions are not available.

## Prompts

Register prompt templates with auto-generated argument metadata:

```python
@mcp.prompt()
async def summarize(text: str, max_length: int = 500) -> list[dict]:
    """Summarize text to a target length."""
    return [{"role": "user", "content": f"Summarize in {max_length} chars:\n{text}"}]
```

Prompt names are unique: a second prompt with the same name raises `ValueError`. Write `@mcp.prompt()` with parentheses; a bare `@mcp.prompt` raises `TypeError`. The decorator takes no `arguments=` parameter.

The registry inspects the function signature:

- Parameters without defaults become **required** arguments
- Parameters with defaults become **optional** arguments
- The `self` parameter is filtered out
- An argument the prompt does not declare gets `-32602` "Invalid arguments: <key>: Extra inputs are not permitted" (keys sorted), and the handler does not run. A handler with `**kwargs` accepts any argument. A `TypeError` raised inside the handler stays `-32603`
- A parameter typed `BackgroundTasks`, `ProgressCallback`, or `SamplingManager` raises `ValueError` at registration: prompts do not inject them. Take `BackgroundTasks` in a `Depends()` dependency, and use a `ToolContext` for progress or sampling
- An argument named after an injected parameter (a `Request`, `ToolContext`, or `Depends()` parameter) is ignored, and the handler gets the injected value. These parameters are not listed as prompt arguments
- Argument values are passed as the client sent them, without validation or conversion. MCP clients send strings, so an `int` parameter such as `max_length` receives a `str`; convert it in the handler

Both sync and async handlers are supported. The handler must return `list[dict]` where each dict has `role` ("user" or "assistant") and `content` keys. A `str` content is wrapped as a `{"type": "text", "text": ...}` block on the wire. A `dict` content (text, image, audio, or embedded resource block) is forwarded unchanged, so a prompt can return an image or an embedded resource directly.

## Depends() and Request

Resource and prompt handlers both take `Depends()` parameters. The same FastAPI solver, `yield` teardown (after the handler returns), and dependency error mapping apply as for tools; see [Dependencies](tools.md#dependencies). `BackgroundTasks` in a dependency receives the request's tasks.

Only prompt handlers get `Request` injected. A prompt handler's `Request` parameter receives the request of its `prompts/get` call. A resource handler gets the request through a dependency that takes `Request`; a `Request` parameter on the resource handler itself is not injected. The argument rules are listed once, above.

A `ToolError` from a dependency, a resource or prompt handler, a resource provider, or a `yield` teardown reaches the client as a JSON-RPC `-32603` that keeps the message, with `data.details` set when `details` is not `None`. To reject an unknown resource, raise `MCPError(INVALID_PARAMS, ...)` instead. Any other exception from a handler or teardown is `-32603` "Resource handler failed" or "Prompt handler failed", with the details in the server log.

## Completions

Argument completion suggestions help clients auto-complete prompt or resource arguments. Provide a `completion_handler` callback. Its presence advertises the `completions` capability:

```python
from fastapi_mcp_router import MCPRouter


async def complete(ref: dict, argument: dict) -> dict:
    if argument["name"] == "language":
        prefix = argument["value"]
        matches = [l for l in ["python", "rust", "go"] if l.startswith(prefix)]
        return {"values": matches, "hasMore": False}
    return {"values": []}


mcp = MCPRouter(completion_handler=complete)
```

A `completion_handler` that is not `async def` raises `ValueError` when you construct the router. The router cuts a `values` list to its first 100 entries and sets `hasMore` to `true` when it cuts. A `hasMore` the handler returns is kept when the list is within the cap.

A `ToolError` from the completion handler returns a JSON-RPC `-32603` that keeps its message, with `data.details` set when `details` is not `None`, matching [resource and prompt handlers](#depends-and-request) and [Protocol](protocol.md).
