# Resources, Prompts, and Completions

This page covers resource registration and providers, prompt templates, and argument completion.

## Resources

### Decorator-Based Resources

Register resources with URI templates using simple `{name}` placeholders:

```python
@mcp.resource("config://{env}/settings")
async def env_settings(env: str) -> dict:
    """Return environment configuration."""
    return {"env": env, "debug": False}
```

Parameters in `{braces}` map to function arguments. Operator expressions such as `{+path}`, `{?q}`, or `{a,b}` are rejected with `ValueError` at registration. Static URIs are listed in `resources/list`; parameterized ones appear only as templates in `resources/templates/list`. Resources without parameters are static:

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
from fastapi_mcp_router.resources import FileResourceProvider

mcp.add_resource_provider(
    "file://docs/",
    FileResourceProvider(
        root_path="/var/data/docs",
        allowed_extensions={".txt", ".md", ".json"},
    ),
)
```

`FileResourceProvider` enforces:

- Path traversal protection (rejects `..`)
- 10 MB file size limit
- Extension allowlist (default: `.txt`, `.md`, `.json`, `.yaml`)

### Custom Providers

Implement the `ResourceProvider` ABC:

```python
from fastapi_mcp_router.resources import ResourceProvider, Resource, ResourceContents


class DatabaseProvider(ResourceProvider):
    def list_resources(self) -> list[Resource]:
        return [Resource(uri="db://users", name="Users", description="User table")]

    async def read_resource(self, uri: str) -> ResourceContents:
        data = await fetch_from_db(uri)
        return ResourceContents(uri=uri, text=json.dumps(data))

    def subscribe(self, uri: str) -> bool:
        return False  # Subscriptions not supported

    def unsubscribe(self, uri: str) -> bool:
        return False

    async def watch(self):
        raise NotImplementedError
```

### Resource Subscriptions

Call `await mcp.notify_resource_updated(uri)` when the content behind a URI changes. How clients subscribe depends on the [request mode](router.md#request-modes):

- **Legacy stateful:** Clients call `resources/subscribe`. Subscriptions are per session, with a maximum of 100 per session.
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

The registry inspects the function signature:

- Parameters without defaults become **required** arguments
- Parameters with defaults become **optional** arguments
- The `self` parameter is filtered out

Both sync and async handlers are supported. The handler must return `list[dict]` where each dict has `role` ("user" or "assistant") and `content` keys. A `str` content is wrapped as a `{"type": "text", "text": ...}` block on the wire. A `dict` content (text, image, audio, or embedded resource block) is forwarded unchanged, so a prompt can return an image or an embedded resource directly.

## Completions

Argument completion suggestions help clients auto-complete prompt or resource arguments. Provide a `completion_handler` callback. Its presence advertises the `completions` capability:

```python
async def complete(ref: dict, argument: dict) -> dict:
    if argument["name"] == "language":
        prefix = argument["value"]
        matches = [l for l in ["python", "rust", "go"] if l.startswith(prefix)]
        return {"values": matches, "hasMore": False}
    return {"values": []}


mcp = MCPRouter(completion_handler=complete)
```
