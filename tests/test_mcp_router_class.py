"""Tests for MCPRouter class — decorator API and FastAPI mounting.

Covers the decorator API, FastAPI mounting, and the MCPRouter parameter surface.
"""

import asyncio
import inspect
from collections.abc import AsyncGenerator, Awaitable, Callable
from datetime import UTC, datetime
from typing import cast
from unittest.mock import MagicMock, patch
from uuid import UUID, uuid4

import httpx2
import pydantic
import pytest
from fastapi import FastAPI, Request, Response
from fastapi.routing import APIRoute
from pydantic import BaseModel

from fastapi_mcp_router import (
    TASKS_EXTENSION,
    AuthConfig,
    EventSubscriber,
    Icon,
    InMemorySessionStore,
    MCPRouter,
    OAuthConfig,
    Resource,
    ResourceContents,
    ResourceProvider,
    SessionCallbacks,
    SessionConfig,
    SessionStore,
    TaskConfig,
    TelemetryConfig,
    ToolContext,
    create_prm_router,
)
from fastapi_mcp_router.prompts import PromptRegistry
from fastapi_mcp_router.registry import ToolRegistry
from fastapi_mcp_router.resources import ResourceRegistry
from fastapi_mcp_router.types import MCPSessionData
from tests.conftest import asgi_client, mount_mcp

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_MCP_HEADERS = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}


def _rpc(method: str, params: dict | None = None, rpc_id: int = 1) -> dict:
    """Build a minimal JSON-RPC 2.0 request body.

    Args:
        method: JSON-RPC method name
        params: Optional parameters dict
        rpc_id: Request identifier

    Returns:
        JSON-RPC 2.0 request dict
    """
    body: dict = {"jsonrpc": "2.0", "id": rpc_id, "method": method}
    if params is not None:
        body["params"] = params
    return body


# ---------------------------------------------------------------------------
# @mcp.tool() decorator registers tools callable via HTTP
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_tool_decorator_callable_via_http() -> None:
    """@mcp.tool() registers a tool; POST /mcp tools/call returns the result."""
    mcp = MCPRouter()

    @mcp.tool()
    async def echo(message: str) -> str:
        """Echo the message back."""
        return f"echo: {message}"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_rpc("tools/call", {"name": "echo", "arguments": {"message": "hello"}}),
            headers=_MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    content = body["result"]["content"]
    assert len(content) == 1
    assert "echo: hello" in content[0]["text"]


@pytest.mark.unit
def test_mcp_tool_decorator_without_parentheses_raises_type_error() -> None:
    mcp = MCPRouter()

    async def echo() -> str:
        return "x"

    with pytest.raises(TypeError, match=r"@tool\(\)"):
        mcp.tool(echo)  # ty: ignore[invalid-argument-type]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_tool_duplicate_name_raises_and_first_tool_stays_callable() -> None:
    mcp = MCPRouter()

    @mcp.tool(name="dup")
    async def first() -> str:
        return "first"

    with pytest.raises(ValueError, match="dup"):

        @mcp.tool(name="dup")
        async def second() -> str:
            return "second"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp", json=_rpc("tools/call", {"name": "dup", "arguments": {}}), headers=_MCP_HEADERS
        )

    assert resp.json()["result"]["content"][0]["text"] == "first"


_LIST_HEADERS = {"MCP-Protocol-Version": "2025-11-25", "X-API-Key": "test-key"}


class _Echoed(BaseModel):
    echoed: str


_OUTPUT_SCHEMA = _Echoed.model_json_schema(mode="serialization")
_ICON = Icon(src="https://example.com/icon.png", mime_type="image/png")


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_tool_decorator_forwards_output_schema_title_and_icons() -> None:
    """@mcp.tool() forwards output_schema, title and icons to tools/list and call."""
    mcp = MCPRouter()

    @mcp.tool(output_schema=_Echoed, title="Echo Tool", icons=[_ICON])
    async def echo(message: str) -> dict:
        """Echo the message back."""
        return {"echoed": message}

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        listed = await client.post("/mcp", json=_rpc("tools/list"), headers=_LIST_HEADERS)
        called = await client.post(
            "/mcp",
            json=_rpc("tools/call", {"name": "echo", "arguments": {"message": "hi"}}),
            headers=_LIST_HEADERS,
        )

    tool = listed.json()["result"]["tools"][0]
    assert tool["outputSchema"] == _OUTPUT_SCHEMA
    assert tool["title"] == "Echo Tool"
    assert tool["icons"] == [{"src": "https://example.com/icon.png", "mimeType": "image/png"}]
    assert called.json()["result"]["structuredContent"] == {"echoed": "hi"}


@pytest.mark.unit
def test_mcp_tool_icon_with_disallowed_scheme_rejected_at_icon_construction() -> None:
    """Icon(src=...) raises ValidationError at construction for a disallowed src."""
    mcp = MCPRouter()

    with pytest.raises(pydantic.ValidationError):

        @mcp.tool(icons=[Icon(src="javascript:alert(1)")])
        async def bad_icon() -> str:
            """Tool with a disallowed icon scheme."""
            return "ok"


def _router_tool(mcp: MCPRouter, icons: list) -> None:
    @mcp.tool(icons=icons)
    async def tool_fn() -> str:
        """Tool."""
        return "ok"


def _router_prompt(mcp: MCPRouter, icons: list) -> None:
    @mcp.prompt(icons=icons)
    async def prompt_fn() -> list[dict]:
        """Prompt."""
        return []


def _router_resource(mcp: MCPRouter, icons: list) -> None:
    @mcp.resource("res://{id}", icons=icons)
    async def resource_fn(id: str) -> str:
        """Resource."""
        return id


@pytest.mark.unit
@pytest.mark.parametrize("register", [_router_tool, _router_prompt, _router_resource])
def test_router_decorators_reject_dict_icons(register) -> None:
    """MCPRouter tool, prompt and resource raise ValueError naming Icon for a dict icon."""
    with pytest.raises(ValueError, match="Icon"):
        register(MCPRouter(), [{"src": "https://example.com/icon.png"}])


@pytest.mark.unit
def test_router_tool_rejects_dict_annotations() -> None:
    """MCPRouter.tool raises ValueError naming ToolAnnotations for a dict."""
    mcp = MCPRouter()

    with pytest.raises(ValueError, match="ToolAnnotations"):

        @mcp.tool(annotations={"readOnlyHint": True})  # ty: ignore[invalid-argument-type]
        async def annotated() -> str:
            """Tool."""
            return "ok"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_tool_decorator_bare_omits_optional_metadata() -> None:
    """Bare @mcp.tool() emits no title, outputSchema or icons keys in tools/list."""
    mcp = MCPRouter()

    @mcp.tool()
    async def plain() -> str:
        """Plain tool."""
        return "ok"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        listed = await client.post("/mcp", json=_rpc("tools/list"), headers=_LIST_HEADERS)

    tool = listed.json()["result"]["tools"][0]
    assert "title" not in tool
    assert "outputSchema" not in tool
    assert "icons" not in tool


# ---------------------------------------------------------------------------
# @mcp.resource() decorator registers resources callable via HTTP
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_resource_decorator_callable_via_http() -> None:
    """@mcp.resource() registers a resource handler; POST /mcp resources/read returns content."""
    mcp = MCPRouter()

    @mcp.resource("docs://{slug}", name="Doc", description="A document")
    async def get_doc(slug: str) -> str:
        """Return document content."""
        return f"content:{slug}"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_rpc("resources/read", {"uri": "docs://intro"}),
            headers=_MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    contents = body["result"]["contents"]
    assert len(contents) == 1
    assert contents[0]["text"] == "content:intro"


# ---------------------------------------------------------------------------
# @mcp.prompt() decorator registers prompts callable via HTTP
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_prompt_decorator_callable_via_http() -> None:
    """@mcp.prompt() registers a prompt; POST /mcp prompts/get returns messages."""
    mcp = MCPRouter()

    @mcp.prompt()
    async def greet(username: str) -> list[dict]:
        """Greet a user."""
        return [{"role": "user", "content": f"Hello {username}"}]

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_rpc("prompts/get", {"name": "greet", "arguments": {"username": "Alice"}}),
            headers=_MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    messages = body["result"]["messages"]
    assert len(messages) == 1
    assert messages[0]["content"] == {"type": "text", "text": "Hello Alice"}


# ---------------------------------------------------------------------------
# mcp.register_provider() registers providers
# ---------------------------------------------------------------------------


class _StubProvider(ResourceProvider):
    """Minimal ResourceProvider stub returning one fixed resource."""

    async def list_resources(self) -> list[Resource]:
        """Return one stub resource."""
        return [Resource(uri="stub://item1", name="Item1", description="A stub item")]

    async def read_resource(self, uri: str) -> ResourceContents:
        """Return stub text content."""
        return ResourceContents(uri=uri, text="stub-content")

    async def subscribe(self, uri: str) -> bool:
        """Subscriptions not supported."""
        return False

    async def unsubscribe(self, uri: str) -> bool:
        """Unsubscription not supported."""
        return False

    async def watch(self):
        """No-op watch."""
        return
        yield  # pragma: no cover


@pytest.mark.integration
@pytest.mark.asyncio
async def test_register_provider_included_in_resources_list() -> None:
    """register_provider() registers a provider; resources/list includes its resources."""
    mcp = MCPRouter()
    provider = _StubProvider()
    mcp.register_provider("stub://", provider=provider)

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_rpc("resources/list"),
            headers=_MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    uris = [r["uri"] for r in body["result"]["resources"]]
    assert "stub://item1" in uris


# ---------------------------------------------------------------------------
# MCPRouter is the only construction path and has one parameter surface
# ---------------------------------------------------------------------------


def _public_params(func: Callable[..., object]) -> dict[str, tuple[object, object]]:
    """Map parameter name to (default, resolved annotation), skipping self."""
    signature = inspect.signature(func, eval_str=True)
    return {name: (param.default, param.annotation) for name, param in signature.parameters.items() if name != "self"}


@pytest.mark.unit
def test_mcp_router_signature_lists_exact_parameters() -> None:
    """MCPRouter.__init__ accepts exactly these keyword-only parameters, in this order."""
    parameters = inspect.signature(MCPRouter.__init__).parameters

    assert list(_public_params(MCPRouter.__init__)) == [
        "auth",
        "oauth",
        "sessions",
        "tool_filter",
        "server_info",
        "extensions",
        "rate_limit_dependency",
        "completion_handler",
        "stateless",
        "tasks",
        "telemetry",
        "allowed_origins",
        "max_body_bytes",
    ]
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for name, p in parameters.items() if name != "self")
    defaults = {name: default for name, (default, _) in _public_params(MCPRouter.__init__).items()}
    assert defaults == {
        "auth": None,
        "oauth": None,
        "sessions": None,
        "tool_filter": None,
        "server_info": None,
        "extensions": None,
        "rate_limit_dependency": None,
        "completion_handler": None,
        "stateless": None,
        "tasks": None,
        "telemetry": None,
        "allowed_origins": None,
        "max_body_bytes": 4_194_304,
    }


# ---------------------------------------------------------------------------
# The removed flat kwargs are rejected
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    [
        "enable_telemetry",
        "extract_trace_context",
        "extract_baggage",
        "request_state_secret",
        "request_state_ttl_seconds",
        "max_listen_streams_per_caller",
        "max_tasks_per_caller",
        "task_store",
        "auth_validator",
        "granted_scopes",
        "base_url",
        "oauth_resource_metadata",
        "session_store",
        "session_callbacks",
        "legacy_sse",
        "event_subscriber",
        "sampling_enabled",
        "registry",
        "resource_registry",
        "prompt_registry",
        "shutdown_event",
    ],
)
def test_removed_flat_kwarg_raises_type_error(name: str) -> None:
    """Each removed flat kwarg raises TypeError naming it."""
    kwargs: dict[str, object] = {name: None}
    with pytest.raises(TypeError, match=name):
        MCPRouter(**kwargs)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "value"),
    [("auth", object()), ("oauth", {"resource": "x"}), ("sessions", InMemorySessionStore())],
)
def test_mcp_router_rejects_config_of_wrong_type(name: str, value: object) -> None:
    """auth, oauth, and sessions must be their config instances."""
    kwargs: dict[str, object] = {name: value}
    with pytest.raises(ValueError, match=name):
        MCPRouter(**kwargs)  # ty: ignore[invalid-argument-type]


# ---------------------------------------------------------------------------
# Config objects reach the router
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_mcp_router_telemetry_disabled_creates_no_spans() -> None:
    """MCPRouter(telemetry=TelemetryConfig(enabled=False)) never asks for a tracer or starts a span."""
    mock_trace_module = MagicMock()
    mock_tracer = MagicMock()
    mock_trace_module.get_tracer = MagicMock(return_value=mock_tracer)

    with patch("fastapi_mcp_router.telemetry._otel_trace", mock_trace_module):
        mcp = MCPRouter(telemetry=TelemetryConfig(enabled=False))

        @mcp.tool()
        async def echo(message: str) -> str:
            """Echo the message."""
            return message

        app = FastAPI()
        app.include_router(mcp, prefix="/mcp")
        async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post(
                "/mcp",
                json=_rpc("tools/call", {"name": "echo", "arguments": {"message": "hi"}}),
                headers=_MCP_HEADERS,
            )

    assert response.status_code == 200
    mock_trace_module.get_tracer.assert_not_called()
    mock_tracer.start_as_current_span.assert_not_called()


@pytest.mark.unit
def test_task_config_cap_alone_enables_tasks() -> None:
    """A TaskConfig enables tasks without any extensions entry; without it a task tool is rejected."""

    async def work(ctx: ToolContext) -> str:
        return "ok"

    MCPRouter(tasks=TaskConfig(max_tasks_per_caller=1)).tool(task_support="optional")(work)
    with pytest.raises(ValueError, match="tasks"):
        MCPRouter().tool(task_support="optional")(work)


@pytest.mark.unit
@pytest.mark.parametrize("cap", [1, 10, None])
def test_listen_stream_cap_with_session_callbacks_builds_no_get_route(cap: int | None) -> None:
    """A cap that has no effect (callbacks, legacy_sse False) is accepted and builds no GET route."""
    router = MCPRouter(sessions=SessionConfig(callbacks=_callbacks(), max_listen_streams_per_caller=cap))

    assert not any("GET" in getattr(route, "methods", ()) for route in router.routes)


@pytest.mark.unit
@pytest.mark.parametrize("cap", [1, 10, None])
def test_listen_stream_cap_with_callbacks_and_legacy_sse_builds_get_route(cap: int | None) -> None:
    """Callback-mode GET streams are counted, so an explicit cap is valid and the GET stream route is built."""
    router = MCPRouter(
        sessions=SessionConfig(callbacks=_callbacks(), legacy_sse=True, max_listen_streams_per_caller=cap)
    )

    assert any("GET" in getattr(route, "methods", ()) for route in router.routes)


@pytest.mark.asyncio
@pytest.mark.integration
async def test_routers_built_from_one_task_config_do_not_share_the_cap() -> None:
    """Each router gets its own default store, so one shared TaskConfig cap counts per router."""
    config = TaskConfig(max_tasks_per_caller=1)
    gate = asyncio.Event()
    meta = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {"extensions": {TASKS_EXTENSION: {}}},
    }
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "work", "arguments": {}, "_meta": meta},
    }
    headers = {
        "MCP-Protocol-Version": "2026-07-28",
        "Mcp-Method": "tools/call",
        "Mcp-Name": "work",
        "X-API-Key": "same-caller",
    }

    def build_client() -> httpx2.AsyncClient:
        mcp = MCPRouter(tasks=config)

        @mcp.tool(task_support="optional")
        async def work(ctx: ToolContext) -> str:
            """Start a task and wait."""
            await ctx.start_task()
            await gate.wait()
            return "done"

        app = FastAPI()
        app.include_router(mcp, prefix="/mcp")
        return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test")

    async with build_client() as first, build_client() as second:
        first_response = await first.post("/mcp", json=body, headers=headers)
        second_response = await second.post("/mcp", json=body, headers=headers)
        gate.set()

    assert first_response.json()["result"]["resultType"] == "task"
    assert second_response.json()["result"]["resultType"] == "task"


# ---------------------------------------------------------------------------
# The removed stateful kwarg is rejected
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_mcp_router_stateful_kwarg_raises_type_error() -> None:
    """MCPRouter(stateful=True) raises TypeError because the kwarg was removed."""
    with pytest.raises(TypeError, match="stateful"):
        MCPRouter(stateful=True)  # ty: ignore[unknown-argument]


@pytest.mark.unit
def test_mcp_router_bare_prompt_decorator_raises_type_error() -> None:
    """Bare @mcp.prompt raises TypeError at decoration."""
    mcp = MCPRouter()

    async def handler() -> list[dict]:
        """Handler."""
        return []

    with pytest.raises(TypeError, match=r"@prompt\(\)"):
        mcp.prompt(handler)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_mcp_router_bare_resource_decorator_raises_type_error() -> None:
    """Bare @mcp.resource raises TypeError at decoration."""
    mcp = MCPRouter()

    async def handler() -> str:
        """Handler."""
        return "x"

    with pytest.raises(TypeError, match=r"@resource\('scheme://\{param\}'\)"):
        mcp.resource(handler)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_mcp_router_prompt_rejects_arguments_keyword() -> None:
    """MCPRouter.prompt no longer accepts an arguments keyword."""
    mcp = MCPRouter()

    with pytest.raises(TypeError, match="arguments"):
        mcp.prompt(arguments=[])  # ty: ignore[unknown-argument]
    assert "arguments" not in inspect.signature(MCPRouter.prompt).parameters


_REGISTRATION_METHODS = [
    MCPRouter.tool,
    MCPRouter.prompt,
    MCPRouter.resource,
    MCPRouter.register_provider,
    ToolRegistry.tool,
    PromptRegistry.prompt,
    ResourceRegistry.resource,
    ResourceRegistry.register_provider,
]


@pytest.mark.unit
@pytest.mark.parametrize("method", _REGISTRATION_METHODS, ids=lambda m: m.__qualname__)
def test_registration_method_only_first_parameter_is_positional(method: Callable) -> None:
    """Only the first registration parameter may be passed positionally."""
    params = list(inspect.signature(method).parameters.values())[1:]  # skip self

    assert params[0].kind is inspect.Parameter.POSITIONAL_OR_KEYWORD
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in params[1:])


@pytest.mark.unit
@pytest.mark.parametrize(
    ("router_method", "registry_method"),
    [
        (MCPRouter.tool, ToolRegistry.tool),
        (MCPRouter.prompt, PromptRegistry.prompt),
        (MCPRouter.resource, ResourceRegistry.resource),
        (MCPRouter.register_provider, ResourceRegistry.register_provider),
    ],
    ids=["tool", "prompt", "resource", "register_provider"],
)
def test_router_registration_parameters_match_registry(router_method: Callable, registry_method: Callable) -> None:
    """Each MCPRouter registration method exposes the same parameter names as its registry."""
    assert list(inspect.signature(router_method).parameters) == list(inspect.signature(registry_method).parameters)


@pytest.mark.unit
def test_router_has_no_add_resource_provider() -> None:
    """add_resource_provider was removed in favour of register_provider."""
    assert not hasattr(MCPRouter, "add_resource_provider")


@pytest.mark.unit
def test_router_resource_rejects_uri_keyword() -> None:
    """MCPRouter.resource takes uri_template; the old uri keyword is rejected."""
    mcp = MCPRouter()

    with pytest.raises(TypeError, match="uri"):
        mcp.resource(uri="x://y")  # ty: ignore[unknown-argument, missing-argument]


@pytest.mark.unit
def test_router_register_provider_rejects_positional_provider() -> None:
    """MCPRouter.register_provider takes provider by keyword only."""
    mcp = MCPRouter()

    with pytest.raises(TypeError):
        mcp.register_provider("p://", _StubProvider())  # ty: ignore[too-many-positional-arguments, missing-argument]


async def _stub_session_getter(session_id: str) -> None:
    return None


async def _stub_session_creator(oauth_client_id: object, connection_id: object) -> str:
    return "session"


async def _stub_event_subscriber(session_id: str, last_event_id: int | None) -> AsyncGenerator[tuple[int, dict]]:
    yield 1, {}


def _callbacks() -> SessionCallbacks:
    return SessionCallbacks(_stub_session_getter, _stub_session_creator)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_router_accepts_session_store_mock_with_spec() -> None:
    """A spec'd mock of SessionStore passes the instance check and selects the store capabilities."""
    mcp = MCPRouter(sessions=SessionConfig(store=MagicMock(spec=SessionStore)))
    version = "2026-07-28"
    meta = {
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientCapabilities": {},
    }

    async with asgi_client(mount_mcp(mcp)) as client:
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "server/discover", "params": {"_meta": meta}},
            headers={"MCP-Protocol-Version": version, "Mcp-Method": "server/discover", "X-API-Key": "test-key"},
        )

    assert response.status_code == 200
    assert response.json()["result"]["capabilities"]["tools"] == {"listChanged": True}


def _get_route_methods(mcp: MCPRouter) -> list[set[str]]:
    """Return the HTTP methods of every route registered at the router root."""
    return [set(route.methods or ()) for route in mcp.routes if isinstance(route, APIRoute) and route.path == ""]


@pytest.mark.unit
def test_mcp_router_accepts_legacy_sse_with_session_source() -> None:
    """legacy_sse works with a store, with callbacks, and with an event_subscriber, each adding a GET route."""
    routers = [
        MCPRouter(sessions=SessionConfig(store=InMemorySessionStore(), legacy_sse=True)),
        MCPRouter(sessions=SessionConfig(callbacks=_callbacks(), legacy_sse=True)),
        MCPRouter(
            sessions=SessionConfig(
                store=InMemorySessionStore(),
                legacy_sse=True,
                event_subscriber=cast(EventSubscriber, _stub_event_subscriber),
            )
        ),
    ]

    for mcp in routers:
        assert any("GET" in methods for methods in _get_route_methods(mcp))


@pytest.mark.unit
def test_construct_auth_config_with_bad_validator_does_not_echo_value() -> None:
    """The validator error names the callable's type or qualname, never its value."""

    def sync_validator(request: object, api_key: object, bearer_token: object) -> bool:
        return True

    with pytest.raises(ValueError, match="sync_validator") as named:
        AuthConfig(validator=sync_validator)  # ty: ignore[invalid-argument-type]
    with pytest.raises(ValueError, match="got str") as not_callable:
        AuthConfig(validator="s3cret-token")  # ty: ignore[invalid-argument-type]

    assert "0x" not in str(named.value)
    assert "s3cret-token" not in str(not_callable.value)


# ---------------------------------------------------------------------------
# Provenance: each config object reaches the running router
# ---------------------------------------------------------------------------


_INITIALIZE = _rpc(
    "initialize",
    {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}},
)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_auth_config_validator_rejecting_all_answers_401() -> None:
    """The validator inside AuthConfig is called: rejecting everything gives 401 even to a loopback client."""

    async def reject_all(request: object, api_key: str | None, bearer_token: str | None) -> bool:
        return False

    app = mount_mcp(MCPRouter(auth=AuthConfig(validator=reject_all)))

    async with asgi_client(app) as client:
        response = await client.post("/mcp", json=_rpc("tools/list"), headers=_MCP_HEADERS)

    assert response.status_code == 401


@pytest.mark.integration
@pytest.mark.asyncio
async def test_session_config_store_receives_created_session() -> None:
    """initialize creates its session in the store passed through SessionConfig."""
    store = InMemorySessionStore()
    app = mount_mcp(MCPRouter(sessions=SessionConfig(store=store)))

    async with asgi_client(app) as client:
        response = await client.post("/mcp", json=_INITIALIZE, headers=_MCP_HEADERS)

    session_id = response.headers["mcp-session-id"]
    assert session_id in await store.list_sessions()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_session_config_callbacks_creator_is_called_on_initialize() -> None:
    """initialize creates its session through the creator in SessionConfig.callbacks."""
    created: list[tuple[object, object]] = []
    data: dict[str, MCPSessionData] = {}

    async def getter(session_id: str) -> MCPSessionData | None:
        return data.get(session_id)

    async def creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
        created.append((oauth_client_id, connection_id))
        data["created-session"] = MCPSessionData(
            session_id="created-session",
            oauth_client_id=oauth_client_id,
            connection_id=connection_id,
            last_event_id=0,
            created_at=datetime.now(UTC),
        )
        return "created-session"

    async def accept_bearer(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return bearer_token is not None

    app = mount_mcp(
        MCPRouter(
            auth=AuthConfig(validator=accept_bearer),
            sessions=SessionConfig(callbacks=SessionCallbacks(getter, creator)),
        )
    )

    @app.middleware("http")
    async def set_caller_identity(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        request.state.oauth_client_id = uuid4()
        request.state.connection_id = uuid4()
        return await call_next(request)

    async with asgi_client(app) as client:
        response = await client.post(
            "/mcp", json=_INITIALIZE, headers={**_MCP_HEADERS, "Authorization": "Bearer test-token"}
        )

    assert len(created) == 1
    assert response.headers["mcp-session-id"] == "created-session"


_OAUTH = OAuthConfig(
    base_url="https://api.example.com/",
    resource="https://api.example.com/mcp",
    authorization_servers=["https://auth.example.com"],
    scopes_supported=["read", "write"],
)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_oauth_config_builds_401_challenge_with_resource_metadata_and_scope() -> None:
    """The 401 challenge carries resource_metadata (base_url plus inserted resource path) and scope."""

    async def reject_all(request: object, api_key: str | None, bearer_token: str | None) -> bool:
        return False

    app = mount_mcp(MCPRouter(auth=AuthConfig(validator=reject_all), oauth=_OAUTH))

    async with asgi_client(app) as client:
        response = await client.post("/mcp", json=_rpc("tools/list"), headers={**_MCP_HEADERS, "Host": "evil.example"})

    challenge = response.headers["www-authenticate"]
    assert response.status_code == 401
    assert 'resource_metadata="https://api.example.com/.well-known/oauth-protected-resource/mcp"' in challenge
    assert 'scope="read write"' in challenge


@pytest.mark.integration
@pytest.mark.asyncio
async def test_create_prm_router_serves_the_challenge_path_and_oauth_body() -> None:
    """create_prm_router(oauth) serves the path the challenge points at, with the OAuthConfig fields."""
    app = FastAPI()
    app.include_router(create_prm_router(_OAUTH))

    async with asgi_client(app) as client:
        response = await client.get("/.well-known/oauth-protected-resource/mcp")

    assert response.status_code == 200
    assert response.json() == {
        "resource": "https://api.example.com/mcp",
        "authorization_servers": ["https://auth.example.com"],
        "scopes_supported": ["read", "write"],
    }


@pytest.mark.unit
def test_create_prm_router_rejects_non_oauth_config() -> None:
    """A dict instead of an OAuthConfig raises ValueError naming the type."""
    with pytest.raises(ValueError, match=r"create_prm_router requires an OAuthConfig, got dict\."):
        create_prm_router({"resource": "https://api.example.com/mcp"})  # ty: ignore[invalid-argument-type]
