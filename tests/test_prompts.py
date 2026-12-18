"""Tests for PromptRegistry and prompts MCP protocol methods.

- @prompt() decorator registers handler with auto-generated arguments
- prompts/list returns name, description, arguments
- prompts/get calls handler with validated args and returns messages
- initialize includes prompts capability when prompts registered
- No prompts -> no prompts capability
- No prompts registered -> MCPError -32601 from prompts/list and prompts/get
- Missing required argument -> MCPError -32602
- Prompt not found -> MCPError -32602
- Handler raises -> MCPError -32603
"""

from collections.abc import AsyncGenerator
from typing import Annotated, cast

import httpx2
import pytest
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Request
from pydantic import ValidationError

from fastapi_mcp_router import (
    Icon,
    MCPRouter,
    ProgressCallback,
    ToolContext,
    ToolError,
    injection,
)
from fastapi_mcp_router.exceptions import MCPError, _InputRequired
from fastapi_mcp_router.prompts import PromptRegistry
from fastapi_mcp_router.session import SamplingManager
from tests.conftest import mount_mcp

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_jsonrpc(
    method: str,
    params: dict[str, object] | None = None,
    request_id: int = 1,
) -> dict[str, object]:
    """Build a minimal JSON-RPC 2.0 request body.

    Args:
        method: JSON-RPC method name
        params: Optional parameters dict
        request_id: Request identifier

    Returns:
        JSON-RPC 2.0 request dict
    """
    body: dict[str, object] = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        body["params"] = params
    return body


MCP_HEADERS = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}


# ---------------------------------------------------------------------------
# @prompt() decorator registers handler with auto-generated arguments
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_prompt_decorator_registers_handler_with_auto_arguments() -> None:
    """@prompt() registers handler; arguments derived from signature."""
    registry = PromptRegistry()

    @registry.prompt()
    async def greet_user(username: str, lang: str = "en") -> list[dict]:
        """Greet a user."""
        return [{"role": "user", "content": f"Hello {username}"}]

    assert registry._has_prompts()
    prompts = registry.list_prompts()
    assert len(prompts) == 1
    assert prompts[0]["name"] == "greet_user"

    args: list[dict[str, object]] = list(cast("list[dict[str, object]]", prompts[0]["arguments"]))
    req_args = [a for a in args if a["required"] is True]
    opt_args = [a for a in args if a["required"] is not True]

    assert len(req_args) == 1
    assert req_args[0]["name"] == "username"
    assert len(opt_args) == 1
    assert opt_args[0]["name"] == "lang"


@pytest.mark.unit
def test_prompt_decorator_with_custom_name_and_description() -> None:
    """name and description override decorator params."""
    registry = PromptRegistry()

    @registry.prompt(name="custom_name", description="Custom description")
    async def my_prompt(topic: str) -> list[dict]:
        """Original docstring."""
        return [{"role": "user", "content": topic}]

    prompts = registry.list_prompts()
    assert len(prompts) == 1
    assert prompts[0]["name"] == "custom_name"
    assert prompts[0]["description"] == "Custom description"


@pytest.mark.unit
def test_prompt_decorator_uses_docstring_as_default_description() -> None:
    """When no description provided, docstring is used."""
    registry = PromptRegistry()

    @registry.prompt()
    async def my_prompt(topic: str) -> list[dict]:
        """Summarize a topic."""
        return [{"role": "user", "content": topic}]

    prompts = registry.list_prompts()
    assert prompts[0]["description"] == "Summarize a topic."


# ---------------------------------------------------------------------------
# prompts/list returns name, description, arguments
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_list_returns_name_description_arguments() -> None:
    """prompts/list response includes name, description, arguments fields."""
    mcp = MCPRouter()

    @mcp.prompt()
    async def greet_user(username: str, lang: str = "en") -> list[dict]:
        """Greet a user."""
        return [{"role": "user", "content": f"Hello {username}"}]

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=make_jsonrpc("prompts/list"),
            headers=MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    prompts = body["result"]["prompts"]
    assert len(prompts) == 1
    p = prompts[0]
    assert p["name"] == "greet_user"
    assert "description" in p
    assert "arguments" in p


# ---------------------------------------------------------------------------
# prompts/get calls handler with validated args, returns messages
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_get_calls_handler_and_returns_messages() -> None:
    """prompts/get returns messages list with role and content."""
    mcp = MCPRouter()

    @mcp.prompt()
    async def greet_user(username: str) -> list[dict]:
        """Greet a user."""
        return [{"role": "user", "content": f"Hello {username}"}]

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=make_jsonrpc(
                "prompts/get",
                params={"name": "greet_user", "arguments": {"username": "Alice"}},
            ),
            headers=MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    messages = body["result"]["messages"]
    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    assert messages[0]["content"] == {"type": "text", "text": "Hello Alice"}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2025-03-26", "2025-06-18", "2025-11-25"])
@pytest.mark.parametrize("value", [[], "x", 1, True, None], ids=["array", "string", "int", "bool", "null"])
async def test_prompts_get_non_object_arguments_returns_32602(version: str, value: object) -> None:
    """prompts/get with present non-object arguments is -32602 at HTTP 200 and skips the handler."""
    mcp = MCPRouter()
    calls: list[str] = []

    @mcp.prompt()
    async def greet() -> list[dict]:
        """Greet."""
        calls.append("called")
        return [{"role": "user", "content": "hi"}]

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "prompts/get",
                "params": {"name": "greet", "arguments": value},
            },
            headers={**MCP_HEADERS, "MCP-Protocol-Version": version},
        )

    assert resp.status_code == 200
    assert resp.json()["error"] == {"code": -32602, "message": "Invalid params: arguments must be an object"}
    assert calls == []


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_get_omitted_arguments_reaches_handler() -> None:
    """prompts/get without an arguments key runs the handler with no arguments."""
    mcp = MCPRouter()

    @mcp.prompt()
    async def greet() -> list[dict]:
        """Greet."""
        return [{"role": "user", "content": "hi"}]

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=make_jsonrpc("prompts/get", params={"name": "greet"}),
            headers=MCP_HEADERS,
        )

    assert resp.status_code == 200
    assert resp.json()["result"]["messages"][0]["content"] == {"type": "text", "text": "hi"}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_get_sync_handler_works() -> None:
    """Sync handler works the same as async handler."""
    mcp = MCPRouter()

    @mcp.prompt()
    def sync_prompt(topic: str) -> list[dict]:
        """A sync prompt handler."""
        return [{"role": "assistant", "content": f"Topic: {topic}"}]

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=make_jsonrpc(
                "prompts/get",
                params={"name": "sync_prompt", "arguments": {"topic": "AI"}},
            ),
            headers=MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    messages = body["result"]["messages"]
    assert messages[0]["role"] == "assistant"
    assert messages[0]["content"] == {"type": "text", "text": "Topic: AI"}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_get_dict_content_passed_through() -> None:
    """Dict content blocks (image, resource) are forwarded unchanged."""
    mcp = MCPRouter()
    image_block = {"type": "image", "data": "aGk=", "mimeType": "image/png"}

    @mcp.prompt()
    async def image_prompt() -> list[dict]:
        """Prompt with an image block."""
        return [{"role": "user", "content": image_block}]

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=make_jsonrpc("prompts/get", params={"name": "image_prompt"}),
            headers=MCP_HEADERS,
        )

    messages = resp.json()["result"]["messages"]
    assert messages[0]["content"] == image_block


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_non_iterable_result_wraps_as_mcp_error_32603() -> None:
    """A handler returning a non-iterable result raises MCPError -32603."""
    registry = PromptRegistry()

    @registry.prompt()
    async def bad_prompt() -> object:
        """A prompt that returns a non-iterable result."""
        return 42

    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("bad_prompt", {})

    assert exc_info.value.code == -32603
    assert "Prompt handler failed" in exc_info.value.message


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_get_message_not_dict_returns_32603() -> None:
    """prompts/get returns -32603 when a returned message isn't a dict."""
    mcp = MCPRouter()

    @mcp.prompt()
    async def malformed_prompt() -> list:
        """A prompt that returns a message that isn't a dict."""
        return ["not a dict"]

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=make_jsonrpc("prompts/get", params={"name": "malformed_prompt"}),
            headers=MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["error"]["code"] == -32603
    assert "Prompt handler failed" in body["error"]["message"]


# ---------------------------------------------------------------------------
# initialize includes prompts capability when prompts registered
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_includes_prompts_capability_when_registry_has_prompts() -> None:
    """initialize result.capabilities.prompts exists when prompts registered."""
    mcp = MCPRouter()

    @mcp.prompt()
    async def example_prompt(text: str) -> list[dict]:
        """Example prompt."""
        return [{"role": "user", "content": text}]

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=make_jsonrpc(
                "initialize",
                params={"protocolVersion": "2025-06-18", "clientInfo": {}, "capabilities": {}},
            ),
            headers=MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    capabilities = body["result"]["capabilities"]
    assert "prompts" in capabilities


# ---------------------------------------------------------------------------
# No prompts -> no prompts capability in initialize
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_omits_prompts_capability_when_none_registered() -> None:
    """initialize omits capabilities.prompts when no prompts are registered."""
    app = mount_mcp(MCPRouter())
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=make_jsonrpc(
                "initialize",
                params={"protocolVersion": "2025-06-18", "clientInfo": {}, "capabilities": {}},
            ),
            headers=MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    capabilities = body["result"]["capabilities"]
    assert "prompts" not in capabilities


# ---------------------------------------------------------------------------
# Prompts methods return -32601 when no prompts are registered
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_list_returns_32601_when_none_registered() -> None:
    """prompts/list returns -32601 when no prompts are registered."""
    app = mount_mcp(MCPRouter())
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=make_jsonrpc("prompts/list"),
            headers=MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["error"]["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_get_returns_32601_when_none_registered() -> None:
    """prompts/get returns -32601 when no prompts are registered."""
    app = mount_mcp(MCPRouter())
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=make_jsonrpc(
                "prompts/get",
                params={"name": "any_prompt", "arguments": {}},
            ),
            headers=MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["error"]["code"] == -32601


# ---------------------------------------------------------------------------
# Missing required argument -> -32602
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_without_an_optional_arg_uses_the_handler_default() -> None:
    """An omitted optional argument is not an error."""
    registry = PromptRegistry()

    @registry.prompt()
    async def greet(name: str = "you") -> list[dict]:
        return [{"role": "user", "content": {"type": "text", "text": f"hi {name}"}}]

    assert "hi you" in str(await registry._get_prompt("greet", {}))


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_missing_required_arg_raises_mcp_error_32602() -> None:
    """Missing required argument raises MCPError -32602."""
    registry = PromptRegistry()

    @registry.prompt()
    async def greet_user(username: str) -> list[dict]:
        """Greet a user."""
        return [{"role": "user", "content": f"Hello {username}"}]

    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("greet_user", {})

    assert exc_info.value.code == -32602
    assert "username" in exc_info.value.message


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_get_missing_required_arg_returns_32602() -> None:
    """prompts/get returns -32602 when required arg is absent."""
    mcp = MCPRouter()

    @mcp.prompt()
    async def greet_user(username: str) -> list[dict]:
        """Greet a user."""
        return [{"role": "user", "content": f"Hello {username}"}]

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=make_jsonrpc(
                "prompts/get",
                params={"name": "greet_user", "arguments": {}},
            ),
            headers=MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["error"]["code"] == -32602


# ---------------------------------------------------------------------------
# Prompt not found -> -32602
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_not_found_raises_mcp_error_32602() -> None:
    """_get_prompt with unknown name raises MCPError -32602."""
    registry = PromptRegistry()

    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("nonexistent", {})

    assert exc_info.value.code == -32602
    assert "nonexistent" in exc_info.value.message


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_get_unknown_prompt_returns_32602() -> None:
    """prompts/get with unknown name returns -32602."""
    mcp = MCPRouter()

    @mcp.prompt()
    async def known_prompt(text: str) -> list[dict]:
        """A known prompt."""
        return [{"role": "user", "content": text}]

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=make_jsonrpc(
                "prompts/get",
                params={"name": "nonexistent_prompt", "arguments": {}},
            ),
            headers=MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["error"]["code"] == -32602


# ---------------------------------------------------------------------------
# Handler raises -> -32603
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_handler_raises_wraps_as_mcp_error_32603() -> None:
    """When handler raises a non-MCPError exception, MCPError -32603 is raised."""
    registry = PromptRegistry()

    @registry.prompt()
    async def error_prompt(arg: str) -> list[dict]:
        """A prompt that always fails."""
        raise ValueError("internal failure")

    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("error_prompt", {"arg": "val"})

    assert exc_info.value.code == -32603
    assert isinstance(exc_info.value.__cause__, ValueError)
    assert str(exc_info.value.__cause__) == "internal failure"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_get_handler_exception_returns_32603(caplog: pytest.LogCaptureFixture) -> None:
    """prompts/get returns a generic -32603 and logs the traceback server-side."""
    mcp = MCPRouter()

    @mcp.prompt()
    async def error_prompt(arg: str) -> list[dict]:
        """A prompt that always fails."""
        raise RuntimeError("secret path /srv/app/keys/prod.pem")

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    with caplog.at_level("ERROR", logger="fastapi_mcp_router.prompts"):
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/mcp",
                json=make_jsonrpc(
                    "prompts/get",
                    params={"name": "error_prompt", "arguments": {"arg": "val"}},
                ),
                headers=MCP_HEADERS,
            )

    assert resp.status_code == 200
    body = resp.json()
    assert body["error"]["code"] == -32603
    assert body["error"]["message"] == "Prompt handler failed"
    assert "prod.pem" not in resp.text
    records = [r for r in caplog.records if r.name == "fastapi_mcp_router.prompts"]
    assert any(r.exc_info for r in records)


# ---------------------------------------------------------------------------
# No prompts registered, prompts/list called -> -32601
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_has_prompts_returns_false_for_empty_registry() -> None:
    """PromptRegistry._has_prompts() returns False when no prompts registered."""
    registry = PromptRegistry()
    assert registry._has_prompts() is False


# ---------------------------------------------------------------------------
# Icons: version-gated emission on prompts/list
# ---------------------------------------------------------------------------


def _register_prompt_with_icon(registry: PromptRegistry | MCPRouter) -> None:
    @registry.prompt(icons=[Icon(src="https://example.com/icon.png")])
    async def icon_prompt(topic: str) -> list[dict]:
        """Prompt with an icon."""
        return [{"role": "user", "content": topic}]


@pytest.mark.unit
def test_list_prompts_emits_icons_when_negotiated_version_supports_them() -> None:
    """Icons appear in prompts/list when negotiated version is 2025-11-25."""
    registry = PromptRegistry()
    _register_prompt_with_icon(registry)

    prompts = registry.list_prompts(protocol_version="2025-11-25")

    assert prompts[0]["icons"] == [{"src": "https://example.com/icon.png"}]


@pytest.mark.unit
@pytest.mark.parametrize("protocol_version", [None, "2025-06-18"])
def test_list_prompts_omits_icons_below_negotiated_version(protocol_version: str | None) -> None:
    """Icons are omitted from prompts/list when negotiated version is below 2025-11-25."""
    registry = PromptRegistry()
    _register_prompt_with_icon(registry)

    prompts = registry.list_prompts(protocol_version=protocol_version)

    assert "icons" not in prompts[0]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_list_endpoint_emits_icons_when_negotiated_version_supports_them() -> None:
    """prompts/list over HTTP emits icons at negotiated version 2025-11-25."""
    mcp = MCPRouter()
    _register_prompt_with_icon(mcp)

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    headers = {**MCP_HEADERS, "MCP-Protocol-Version": "2025-11-25"}
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=make_jsonrpc("prompts/list"), headers=headers)

    body = resp.json()
    assert body["result"]["prompts"][0]["icons"] == [{"src": "https://example.com/icon.png"}]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_list_endpoint_omits_icons_below_negotiated_version() -> None:
    """prompts/list over HTTP omits icons when negotiated version is below 2025-11-25."""
    mcp = MCPRouter()
    _register_prompt_with_icon(mcp)

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=make_jsonrpc("prompts/list"), headers=MCP_HEADERS)

    body = resp.json()
    assert "icons" not in body["result"]["prompts"][0]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_list_endpoint_omits_icons_when_no_protocol_version_header_sent() -> None:
    """prompts/list over HTTP omits icons when the MCP-Protocol-Version header is absent entirely.

    Distinct from test_prompts_list_endpoint_omits_icons_below_negotiated_version,
    which always sends an explicit (pre-2025-11-25) header value; this
    exercises the default-negotiation path used when a client sends no
    header at all.
    """
    mcp = MCPRouter()
    _register_prompt_with_icon(mcp)

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    headers = {k: v for k, v in MCP_HEADERS.items() if k != "MCP-Protocol-Version"}
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=make_jsonrpc("prompts/list"), headers=headers)

    body = resp.json()
    assert "icons" not in body["result"]["prompts"][0]


@pytest.mark.unit
def test_prompt_icon_with_disallowed_scheme_rejected_at_icon_construction() -> None:
    """Icon(src=...) rejects a non-HTTPS/data: src before it reaches the prompt decorator."""
    registry = PromptRegistry()

    with pytest.raises(ValidationError, match="not allowed"):

        @registry.prompt(icons=[Icon(src="http://example.com/icon.png")])
        async def bad_icon_prompt(topic: str) -> list[dict]:
            """Prompt with a disallowed icon scheme."""
            return [{"role": "user", "content": topic}]


@pytest.mark.unit
def test_prompt_rejects_dict_icons() -> None:
    """A dict icons entry raises ValueError naming Icon."""
    registry = PromptRegistry()

    with pytest.raises(ValueError, match="Icon"):

        @registry.prompt(icons=[{"src": "https://example.com/icon.png"}])  # ty: ignore[invalid-argument-type]
        async def dict_icon_prompt(topic: str) -> list[dict]:
            """Prompt with a dict icon."""
            return [{"role": "user", "content": topic}]


# ---------------------------------------------------------------------------
# ToolContext injection
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_context_param_is_not_listed_or_required_in_prompt_arguments() -> None:
    # Arrange
    registry = PromptRegistry()

    @registry.prompt()
    async def ask(topic: str, ctx: ToolContext, other: ToolContext | None = None) -> list[dict]:
        return []

    # Act
    arguments = registry._get_raw_prompts()[0].arguments

    # Assert
    assert [a.name for a in arguments] == ["topic"]
    assert all(a.required for a in arguments)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_injects_detached_context_when_none_passed() -> None:
    # Arrange
    registry = PromptRegistry()
    seen: list[object] = []

    @registry.prompt()
    async def ask(topic: str, ctx: ToolContext) -> list[dict]:
        seen.append(ctx)
        return [{"role": "user", "content": topic}]

    # Act
    await registry._get_prompt("ask", {"topic": "x"})

    # Assert
    assert isinstance(seen[0], ToolContext)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_injects_provided_context() -> None:
    # Arrange
    registry = PromptRegistry()
    seen: list[object] = []
    provided = ToolContext()

    @registry.prompt()
    def ask(ctx: ToolContext | None = None) -> list[dict]:
        seen.append(ctx)
        return []

    # Act
    await registry._get_prompt("ask", context=provided)

    # Assert
    assert seen[0] is provided


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_input_required_signal_passes_through_unwrapped() -> None:
    # Arrange
    registry = PromptRegistry()

    @registry.prompt()
    async def ask(ctx: ToolContext) -> list[dict]:
        raise _InputRequired

    # Act / Assert
    with pytest.raises(_InputRequired):
        await registry._get_prompt("ask")


# ---------------------------------------------------------------------------
# Dependency injection
# ---------------------------------------------------------------------------


async def _get_prompt_rpc(app: FastAPI, name: str, arguments: dict[str, object], headers: dict[str, str] | None = None):
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post(
            "/mcp",
            json=make_jsonrpc("prompts/get", {"name": name, "arguments": arguments}),
            headers={**MCP_HEADERS, **(headers or {})},
        )


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_runs_yield_dependency_teardown_after_handler() -> None:
    # Arrange
    registry = PromptRegistry()
    events: list[str] = []

    async def resource() -> AsyncGenerator[str]:
        events.append("setup")
        try:
            yield "db"
        finally:
            events.append("teardown")

    @registry.prompt()
    async def ask(topic: str, db: Annotated[str, Depends(resource)]) -> list[dict]:
        events.append("handler")
        return [{"role": "user", "content": f"{topic}:{db}"}]

    # Act
    result = await registry._get_prompt("ask", {"topic": "x"})

    # Assert
    assert result[0]["content"] == {"type": "text", "text": "x:db"}
    assert events == ["setup", "handler", "teardown"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_runs_teardown_when_handler_raises() -> None:
    # Arrange
    registry = PromptRegistry()
    events: list[str] = []

    async def resource() -> AsyncGenerator[str]:
        try:
            yield "db"
        finally:
            events.append("teardown")

    @registry.prompt()
    async def ask(db: Annotated[str, Depends(resource)]) -> list[dict]:
        raise RuntimeError("boom")

    # Act / Assert
    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("ask")
    assert exc_info.value.code == -32603
    assert events == ["teardown"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_solves_nested_dependencies() -> None:
    # Arrange
    registry = PromptRegistry()

    def inner() -> str:
        return "inner"

    def outer(value: Annotated[str, Depends(inner)]) -> str:
        return f"outer-{value}"

    @registry.prompt()
    async def ask(dep: Annotated[str, Depends(outer)]) -> list[dict]:
        return [{"role": "user", "content": dep}]

    # Act
    result = await registry._get_prompt("ask")

    # Assert
    assert cast(dict, result[0]["content"])["text"] == "outer-inner"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_get_prompt_honors_dependency_overrides() -> None:
    # Arrange
    mcp = MCPRouter()

    def real() -> str:
        return "real"

    def fake() -> str:
        return "fake"

    @mcp.prompt()
    async def ask(dep: Annotated[str, Depends(real)]) -> list[dict]:
        return [{"role": "user", "content": dep}]

    app = mount_mcp(mcp)
    app.dependency_overrides[real] = fake

    # Act
    response = await _get_prompt_rpc(app, "ask", {})

    # Assert
    assert response.json()["result"]["messages"][0]["content"]["text"] == "fake"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_get_prompt_reads_header_dependency_from_request() -> None:
    # Arrange
    mcp = MCPRouter()

    def tenant(x_tenant: Annotated[str, Header()]) -> str:
        return x_tenant

    @mcp.prompt()
    async def ask(t: Annotated[str, Depends(tenant)]) -> list[dict]:
        return [{"role": "user", "content": t}]

    # Act
    response = await _get_prompt_rpc(mount_mcp(mcp), "ask", {}, {"X-Tenant": "acme"})

    # Assert
    assert response.json()["result"]["messages"][0]["content"]["text"] == "acme"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_get_prompt_injects_request() -> None:
    # Arrange
    mcp = MCPRouter()

    @mcp.prompt()
    async def ask(request: Request) -> list[dict]:
        return [{"role": "user", "content": request.url.path}]

    # Act
    response = await _get_prompt_rpc(mount_mcp(mcp), "ask", {})

    # Assert
    assert response.json()["result"]["messages"][0]["content"]["text"] == "/mcp"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_raises_internal_error_when_request_required_but_none() -> None:
    # Arrange
    registry = PromptRegistry()

    @registry.prompt()
    async def ask(request: Request) -> list[dict]:
        return [{"role": "user", "content": request.url.path}]

    # Act
    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("ask")

    # Assert
    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Prompt ask requires Request but none provided"


@pytest.mark.unit
def test_depends_and_request_params_are_absent_from_prompts_list_arguments() -> None:
    # Arrange
    registry = PromptRegistry()

    def dep() -> str:
        return "x"

    @registry.prompt()
    async def ask(
        topic: str,
        request: Request,
        a: Annotated[str, Depends(dep)],
        b: str = Depends(dep),
    ) -> list[dict]:
        return []

    # Act
    listed = cast(list[dict[str, object]], registry.list_prompts()[0]["arguments"])

    # Assert
    assert [arg["name"] for arg in listed] == ["topic"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_injected_parameters_override_client_arguments_of_same_name() -> None:
    # Arrange
    registry = PromptRegistry()
    request = Request({"type": "http", "method": "POST", "path": "/mcp", "query_string": b"", "headers": []})
    provided = ToolContext()
    seen: list[object] = []

    def dep() -> str:
        return "solved"

    @registry.prompt()
    async def ask(a: Annotated[str, Depends(dep)], req: Request, ctx: ToolContext) -> list[dict]:
        seen.extend([req, ctx])
        return [{"role": "user", "content": a}]

    # Act
    result = await registry._get_prompt(
        "ask", {"a": "client", "req": "client", "ctx": "client"}, request=request, context=provided
    )

    # Assert
    assert cast(dict, result[0]["content"])["text"] == "solved"
    assert seen[0] is request
    assert seen[1] is provided


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("raised", "code", "message", "data"),
    [
        pytest.param(
            HTTPException(status_code=403, detail="forbidden"), -32602, "forbidden", {"status": 403}, id="4xx"
        ),
        pytest.param(HTTPException(status_code=503, detail="down"), -32603, "Dependency failed", None, id="5xx"),
        pytest.param(RuntimeError("secret"), -32603, "Dependency failed", None, id="other"),
    ],
)
async def test_get_prompt_maps_dependency_errors_to_mcp_error(
    raised: Exception, code: int, message: str, data: dict[str, object] | None
) -> None:
    # Arrange
    registry = PromptRegistry()

    def dep() -> str:
        raise raised

    @registry.prompt()
    async def ask(a: Annotated[str, Depends(dep)]) -> list[dict]:
        return []

    # Act
    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("ask")

    # Assert
    assert exc_info.value.code == code
    assert exc_info.value.message == message
    assert exc_info.value.data == data


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_maps_dependency_validation_error_to_invalid_params() -> None:
    # Arrange
    registry = PromptRegistry()

    def dep(x_count: Annotated[int, Header()]) -> int:
        return x_count

    @registry.prompt()
    async def ask(a: Annotated[int, Depends(dep)]) -> list[dict]:
        return []

    # Act
    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("ask")

    # Assert
    assert exc_info.value.code == -32602
    assert exc_info.value.message.startswith("Dependency validation failed:")


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["dependency", "handler", "teardown"])
async def test_get_prompt_tool_error_by_phase(phase: str) -> None:
    # Arrange
    registry = PromptRegistry()
    boom = ToolError("boom")

    async def dep() -> AsyncGenerator[str]:
        if phase == "dependency":
            raise boom
        try:
            yield "x"
        finally:
            if phase == "teardown":
                raise boom

    @registry.prompt()
    async def ask(a: Annotated[str, Depends(dep)]) -> list[dict]:
        if phase == "handler":
            raise boom
        return []

    # Act
    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("ask")

    # Assert
    assert exc_info.value.code == -32603
    assert exc_info.value.message == "boom"
    assert exc_info.value.__cause__ is boom
    assert exc_info.value.data is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_drops_client_value_for_optional_request_param_without_request() -> None:
    # Arrange
    registry = PromptRegistry()
    seen: list[object] = []

    @registry.prompt()
    async def ask(request: Request | None = None) -> list[dict]:
        seen.append(request)
        return []

    # Act
    await registry._get_prompt("ask", {"request": "client"})

    # Assert
    assert seen == [None]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_passes_background_tasks_to_dependencies() -> None:
    # Arrange
    registry = PromptRegistry()
    seen: list[object] = []
    tasks = BackgroundTasks()

    def dep(bg: BackgroundTasks) -> str:
        seen.append(bg)
        return "d"

    @registry.prompt()
    async def ask(a: Annotated[str, Depends(dep)]) -> list[dict]:
        return []

    # Act
    await registry._get_prompt("ask", background_tasks=tasks)

    # Assert
    assert len(seen) == 1
    assert seen[0] is tasks


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(("with_depends", "expected_calls"), [(True, 1), (False, 0)])
async def test_prompts_get_calls_dependency_solver_only_with_depends(
    monkeypatch: pytest.MonkeyPatch, with_depends: bool, expected_calls: int
) -> None:
    # Arrange
    real = injection.solve_dependencies
    paths: list[str] = []

    async def spy(**kwargs):
        paths.append(kwargs["request"].url.path)
        return await real(**kwargs)

    monkeypatch.setattr(injection, "solve_dependencies", spy)
    mcp = MCPRouter()

    def dep() -> str:
        return "d"

    if with_depends:

        @mcp.prompt()
        async def ask(a: Annotated[str, Depends(dep)]) -> list[dict]:
            return []

    else:

        @mcp.prompt()
        async def ask() -> list[dict]:
            return []

    # Act
    response = await _get_prompt_rpc(mount_mcp(mcp), "ask", {})

    # Assert
    assert "error" not in response.json()
    assert len(paths) == expected_calls
    assert all(path == "/mcp" for path in paths)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_get_dependency_tool_error_returns_internal_error() -> None:
    # Arrange
    mcp = MCPRouter()

    def dep() -> str:
        raise ToolError("boom")

    @mcp.prompt()
    async def ask(a: Annotated[str, Depends(dep)]) -> list[dict]:
        return []

    # Act
    response = await _get_prompt_rpc(mount_mcp(mcp), "ask", {})

    # Assert
    assert response.json()["error"]["code"] == -32603
    assert response.json()["error"]["message"] == "boom"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_non_request_object_returns_dependency_failed() -> None:
    # Arrange
    registry = PromptRegistry()

    def dep() -> str:
        return "d"

    @registry.prompt()
    async def ask(a: Annotated[str, Depends(dep)]) -> list[dict]:
        return []

    # Act
    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("ask", request=cast(Request, object()))

    # Assert
    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Dependency failed"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_handler_error_swallowed_by_yield_dependency_is_internal_error() -> None:
    # Arrange
    registry = PromptRegistry()
    swallowed: list[str] = []

    async def swallowing() -> AsyncGenerator[str]:
        try:
            yield "db"
        except RuntimeError as e:
            swallowed.append(str(e))

    @registry.prompt()
    async def ask(db: Annotated[str, Depends(swallowing)]) -> list[dict]:
        raise RuntimeError("boom")

    # Act / Assert
    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("ask")
    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Prompt handler failed"
    assert swallowed == ["boom"]


@pytest.mark.unit
def test_register_duplicate_prompt_name_raises() -> None:
    """A second prompt with the same name raises and leaves the first stored."""
    registry = PromptRegistry()

    @registry.prompt(name="dup")
    async def first() -> list[dict]:
        """First."""
        return []

    with pytest.raises(ValueError, match="'dup'"):

        @registry.prompt(name="dup")
        async def second() -> list[dict]:
            """Second."""
            return []

    assert registry._prompts["dup"].handler is first


@pytest.mark.unit
def test_prompt_decorator_without_parentheses_raises_type_error() -> None:
    """Using @registry.prompt on a function without calling it raises TypeError at once."""
    registry = PromptRegistry()

    async def handler() -> list[dict]:
        """Handler."""
        return []

    with pytest.raises(TypeError, match="prompt"):
        registry.prompt(handler)  # ty: ignore[invalid-argument-type]

    assert registry._prompts == {}


@pytest.mark.unit
def test_registry_exposes_no_plumbing_methods() -> None:
    for name in ("get_prompt", "get_raw_prompts", "shape_prompt", "has_prompts"):
        assert not hasattr(PromptRegistry, name)


@pytest.mark.unit
def test_prompt_rejects_positional_description() -> None:
    """A positional description after name raises TypeError."""
    registry = PromptRegistry()

    with pytest.raises(TypeError):
        registry.prompt("n", "d")  # ty: ignore[too-many-positional-arguments]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
async def test_get_prompt_tool_error_non_finite_details_are_dropped(bad: float) -> None:
    """NaN and infinity in details are dropped so the JSON-RPC error stays renderable."""
    registry = PromptRegistry()

    @registry.prompt()
    async def ask() -> list[dict]:
        raise ToolError("boom", details={"v": bad})

    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("ask")

    assert exc_info.value.data is None


# ---------------------------------------------------------------------------
# Undeclared arguments and unsupported injected parameter types
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_undeclared_argument_raises_32602_naming_the_key() -> None:
    registry = PromptRegistry()
    calls: list[str] = []

    @registry.prompt()
    async def greet(name: str) -> list[dict]:
        """Greet."""
        calls.append(name)
        return [{"role": "user", "content": name}]

    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("greet", {"name": "a", "zeta": 1, "alpha": 2})

    assert exc_info.value.code == -32602
    assert exc_info.value.message == (
        "Invalid arguments: alpha: Extra inputs are not permitted; zeta: Extra inputs are not permitted"
    )
    assert calls == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_kwargs_handler_accepts_undeclared_argument() -> None:
    registry = PromptRegistry()

    @registry.prompt()
    async def open_prompt(name: str, **extra: object) -> list[dict]:
        """Accept anything."""
        return [{"role": "user", "content": f"{name}:{extra['more']}"}]

    messages = await registry._get_prompt("open_prompt", {"name": "a", "more": "b"})

    assert messages[0]["content"] == {"type": "text", "text": "a:b"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_get_prompt_type_error_inside_handler_stays_32603() -> None:
    registry = PromptRegistry()

    @registry.prompt()
    async def broken(name: str) -> list[dict]:
        """Raise a TypeError in the body."""
        raise TypeError("boom")

    with pytest.raises(MCPError) as exc_info:
        await registry._get_prompt("broken", {"name": "a"})

    assert exc_info.value.code == -32603


@pytest.mark.unit
@pytest.mark.parametrize(
    ("annotation", "kind"),
    [
        (BackgroundTasks, "BackgroundTasks"),
        (ProgressCallback, "ProgressCallback"),
        (SamplingManager, "SamplingManager"),
        (ProgressCallback | None, "ProgressCallback"),
        (SamplingManager | None, "SamplingManager"),
    ],
)
def test_prompt_decorator_rejects_parameter_prompts_do_not_inject(annotation: object, kind: str) -> None:
    registry = PromptRegistry()

    def handler(topic: str, extra) -> list[dict]:
        return []

    handler.__annotations__["extra"] = annotation

    with pytest.raises(ValueError, match=kind) as exc_info:
        registry.prompt(name="p")(handler)

    assert "'p'" in str(exc_info.value)
    assert "'extra'" in str(exc_info.value)
    assert ("Depends()" in str(exc_info.value)) == (kind == "BackgroundTasks")
