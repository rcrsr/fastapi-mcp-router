"""
Unit and integration tests for the content-block builder in fastapi_mcp_router.methods.

Unit tests cover build_content_block: wire shapes for text/image/audio/resource_link
(emitted regardless of negotiated protocol version, since none of these types
are 2025-11-25-only additions), and invalid data-scheme rejection. Also
cover handle_tools_call routing content-block tool results through the
builder, including mixed-content ordering.

Integration tests cover the same behavior through a real HTTP round trip
(httpx2.AsyncClient against a mounted FastAPI app), per the unit/integration
split pattern established by the removed tests/test_roots.py.
"""

import json
from typing import cast

import httpx2
import pytest
from fastapi import BackgroundTasks, FastAPI, Request
from pydantic import ValidationError

from fastapi_mcp_router import MCPRouter
from fastapi_mcp_router.exceptions import MCPError
from fastapi_mcp_router.methods import _gate_resource_links, build_content_block, handle_tools_call
from fastapi_mcp_router.registry import ToolRegistry
from fastapi_mcp_router.types import (
    AudioContent,
    EmbeddedResource,
    Icon,
    ImageContent,
    ResourceLinkContent,
    TextContent,
    ToolResponse,
)


@pytest.mark.unit
def test_build_content_block_text_flat_shape():
    # Arrange
    block = TextContent(text="hello")

    # Act
    result = build_content_block(block)

    # Assert
    assert result == {"type": "text", "text": "hello"}


@pytest.mark.unit
def test_build_content_block_image_flat_shape():
    # Arrange
    block = ImageContent(data="aGVsbG8=", mime_type="image/png")

    # Act
    result = build_content_block(block)

    # Assert
    assert result == {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"}


@pytest.mark.unit
def test_build_content_block_audio_flat_shape():
    # Arrange
    block = AudioContent(data="ZmFrZQ==", mime_type="audio/wav")

    # Act
    result = build_content_block(block)

    # Assert
    assert result == {"type": "audio", "data": "ZmFrZQ==", "mimeType": "audio/wav"}


@pytest.mark.unit
def test_build_content_block_resource_link_minimum_shape_omits_unset_fields():
    # Arrange
    block = ResourceLinkContent(uri="file:///tmp/report.csv", name="report.csv")

    # Act
    result = build_content_block(block)

    # Assert
    assert result == {"type": "resource_link", "uri": "file:///tmp/report.csv", "name": "report.csv"}


@pytest.mark.unit
def test_build_content_block_resource_link_full_shape_with_all_optional_fields_set():
    # Arrange
    block = ResourceLinkContent(
        uri="file:///tmp/report.csv",
        name="report.csv",
        title="Quarterly Report",
        description="A CSV export of quarterly figures",
        mime_type="text/csv",
        icons=[Icon(src="https://example.com/icon.png")],
        size=2048,
    )

    # Act
    result = build_content_block(block)

    # Assert
    assert result == {
        "type": "resource_link",
        "uri": "file:///tmp/report.csv",
        "name": "report.csv",
        "title": "Quarterly Report",
        "description": "A CSV export of quarterly figures",
        "mimeType": "text/csv",
        "icons": [{"src": "https://example.com/icon.png"}],
        "size": 2048,
    }


@pytest.mark.unit
def test_build_content_block_image_invalid_data_scheme_raises_mcp_error_naming_scheme():
    # Arrange
    block = ImageContent(data="https://example.com/evil.png", mime_type="image/png")

    # Act / Assert
    with pytest.raises(MCPError) as exc_info:
        build_content_block(block)

    assert exc_info.value.code == -32602
    assert "https" in exc_info.value.message


@pytest.mark.unit
def test_build_content_block_audio_invalid_data_scheme_raises_mcp_error_naming_scheme():
    # Arrange
    block = AudioContent(data="ftp://example.com/evil.wav", mime_type="audio/wav")

    # Act / Assert
    with pytest.raises(MCPError) as exc_info:
        build_content_block(block)

    assert exc_info.value.code == -32602
    assert "ftp" in exc_info.value.message


@pytest.mark.unit
def test_build_content_block_audio_data_uri_scheme_raises_mcp_error():
    # Arrange
    block = AudioContent(data="data:audio/wav;base64,ZmFrZQ==", mime_type="audio/wav")

    # Act / Assert
    with pytest.raises(MCPError) as exc_info:
        build_content_block(block)

    assert exc_info.value.code == -32602


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("negotiated_version", "link_block"),
    [
        ("2025-11-25", {"type": "resource_link", "uri": "file:///tmp/report.csv", "name": "report.csv"}),
        ("2025-06-18", {"type": "resource_link", "uri": "file:///tmp/report.csv", "name": "report.csv"}),
        ("2025-03-26", {"type": "text", "text": "report.csv: file:///tmp/report.csv"}),
    ],
)
async def test_handle_tools_call_emits_all_content_types_in_order(negotiated_version, link_block):
    """Content blocks keep their order; a resource_link degrades to text below 2025-06-18."""
    # Arrange
    registry = ToolRegistry()

    @registry.tool()
    async def all_types_tool() -> list[TextContent | ImageContent | AudioContent | ResourceLinkContent]:
        return [
            TextContent(text="caption"),
            ImageContent(data="aGVsbG8=", mime_type="image/png"),
            AudioContent(data="ZmFrZQ==", mime_type="audio/wav"),
            ResourceLinkContent(uri="file:///tmp/report.csv", name="report.csv"),
        ]

    # Act
    result = await handle_tools_call(
        registry,
        {"name": "all_types_tool", "arguments": {}},
        request=cast(Request, None),
        background_tasks=cast(BackgroundTasks, None),
        negotiated_version=negotiated_version,
    )

    # Assert
    assert result["content"] == [
        {"type": "text", "text": "caption"},
        {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"},
        {"type": "audio", "data": "ZmFrZQ==", "mimeType": "audio/wav"},
        link_block,
    ]
    assert "isError" not in result or result["isError"] is False


@pytest.mark.unit
def test_build_content_block_unknown_type_raises_mcp_error():
    # Arrange
    block: dict[str, object] = {"type": "video", "data": "x"}

    # Act / Assert
    with pytest.raises(MCPError) as exc_info:
        build_content_block(block)

    assert exc_info.value.code == -32602


# ---------------------------------------------------------------------------
# Integration tests: HTTP round trip through a mounted FastAPI app
# ---------------------------------------------------------------------------


def _rpc_call_body(name: str) -> dict[str, object]:
    """Build a JSON-RPC tools/call request body for the given tool name.

    Args:
        name: Registered tool name to invoke.

    Returns:
        JSON-RPC 2.0 request body dict.
    """
    return {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": {}},
    }


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_call_resource_link_content_with_icon_over_http_flat_shape():
    """Integration: a typed Icon instance attached to ResourceLinkContent.icons round-trips over HTTP."""
    # Arrange
    mcp = MCPRouter()

    @mcp.tool()
    async def export_tool_with_icon() -> list[ResourceLinkContent]:
        return [
            ResourceLinkContent(
                uri="file:///tmp/report.csv",
                name="report.csv",
                icons=[Icon(src="https://example.com/icon.png")],
            )
        ]

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"X-API-Key": "test-key", "MCP-Protocol-Version": "2025-11-25"},
    ) as client:
        # Act
        response = await client.post("/mcp", json=_rpc_call_body("export_tool_with_icon"))

    # Assert
    body = response.json()
    assert body["result"]["content"] == [
        {
            "type": "resource_link",
            "uri": "file:///tmp/report.csv",
            "name": "report.csv",
            "icons": [{"src": "https://example.com/icon.png"}],
        }
    ]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("protocol_version", ["2025-11-25", "2025-06-18", "2025-03-26"])
async def test_tools_call_all_content_blocks_emitted_over_http(protocol_version: str):
    """Integration: flat image/audio/resource_link blocks are emitted; the link is text on 2025-03-26."""
    # Arrange
    mcp = MCPRouter()

    @mcp.tool()
    async def all_types_tool() -> list[TextContent | ImageContent | AudioContent | ResourceLinkContent]:
        return [
            TextContent(text="caption"),
            ImageContent(data="aGVsbG8=", mime_type="image/png"),
            AudioContent(data="ZmFrZQ==", mime_type="audio/wav"),
            ResourceLinkContent(uri="file:///tmp/report.csv", name="report.csv"),
        ]

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(
        transport=transport,
        base_url="http://test",
        headers={"X-API-Key": "test-key", "MCP-Protocol-Version": protocol_version},
    ) as client:
        # Act
        response = await client.post("/mcp", json=_rpc_call_body("all_types_tool"))

    # Assert
    body = response.json()
    assert "error" not in body
    assert body["result"]["content"] == [
        {"type": "text", "text": "caption"},
        {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"},
        {"type": "audio", "data": "ZmFrZQ==", "mimeType": "audio/wav"},
        {"type": "text", "text": "report.csv: file:///tmp/report.csv"}
        if protocol_version == "2025-03-26"
        else {"type": "resource_link", "uri": "file:///tmp/report.csv", "name": "report.csv"},
    ]
    assert body["result"].get("isError", False) is False


async def _call_tool(registry: ToolRegistry, name: str, version: str = "2025-11-25") -> dict[str, object]:
    return await handle_tools_call(
        registry,
        {"name": name, "arguments": {}},
        request=cast(Request, None),
        background_tasks=cast(BackgroundTasks, None),
        negotiated_version=version,
    )


@pytest.mark.unit
def test_build_content_block_embedded_resource_text_wire_shape():
    # Arrange
    block = EmbeddedResource(resource={"uri": "file:///a.txt", "mimeType": "text/plain", "text": "hi"})  # type: ignore[arg-type]

    # Act
    result = build_content_block(block)

    # Assert
    assert result == {
        "type": "resource",
        "resource": {"uri": "file:///a.txt", "mimeType": "text/plain", "text": "hi"},
    }


@pytest.mark.unit
def test_build_content_block_embedded_resource_blob_wire_shape():
    # Arrange
    block: dict[str, object] = {"type": "resource", "resource": {"uri": "file:///a.bin", "blob": "aGVsbG8="}}

    # Act
    result = build_content_block(block)

    # Assert
    assert result == {"type": "resource", "resource": {"uri": "file:///a.bin", "blob": "aGVsbG8="}}


@pytest.mark.unit
@pytest.mark.parametrize(
    "contents",
    [{"uri": "file:///a"}, {"uri": "file:///a", "text": "t", "blob": "aGVsbG8="}],
)
def test_embedded_resource_rejects_neither_or_both_text_and_blob(contents: dict[str, str]):
    # Act / Assert
    with pytest.raises(ValidationError):
        EmbeddedResource(resource=contents)  # type: ignore[arg-type]


@pytest.mark.unit
def test_build_content_block_embedded_resource_blob_scheme_raises_invalid_params():
    # Arrange
    block = EmbeddedResource(resource={"uri": "file:///a.bin", "blob": "data:text/plain;base64,aGk="})  # type: ignore[arg-type]

    # Act / Assert
    with pytest.raises(MCPError) as exc_info:
        build_content_block(block)
    assert exc_info.value.code == -32602


_CONTENT_SHAPED_DICTS = [
    {"type": "text", "text": "hi"},
    {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png"},
    {"type": "audio", "data": "aGVsbG8=", "mimeType": "audio/mpeg"},
    {"type": "resource_link", "uri": "file:///a", "name": "a"},
    {"type": "resource", "resource": {"uri": "file:///a", "text": "t"}},
]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("content", _CONTENT_SHAPED_DICTS, ids=lambda c: str(c["type"]))
async def test_handle_tools_call_content_shaped_dict_yields_block_of_that_type(content: dict[str, object]):
    # Arrange
    registry = ToolRegistry()

    @registry.tool()
    async def dict_tool() -> dict[str, object]:
        return content

    # Act
    result = await _call_tool(registry, "dict_tool")

    # Assert
    assert result["content"] == [content]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_handle_tools_call_plain_data_dict_stays_json_text():
    # Arrange
    registry = ToolRegistry()

    @registry.tool()
    async def data_tool() -> dict[str, int]:
        return {"count": 3}

    # Act
    result = await _call_tool(registry, "data_tool")

    # Assert
    assert result["content"] == [{"type": "text", "text": json.dumps({"count": 3})}]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_handle_tools_call_mixed_models_and_embedded_resource_keep_order():
    # Arrange
    registry = ToolRegistry()

    @registry.tool()
    async def mixed_tool() -> list[object]:
        return [
            TextContent(text="t"),
            ImageContent(data="aGVsbG8=", mime_type="image/png"),
            EmbeddedResource(resource={"uri": "file:///a", "text": "x"}),  # type: ignore[arg-type]
        ]

    # Act
    result = await _call_tool(registry, "mixed_tool")

    # Assert
    blocks = cast(list[dict[str, object]], result["content"])
    assert [b["type"] for b in blocks] == ["text", "image", "resource"]


_NON_BLOCK_DICTS = [
    pytest.param({"type": "image", "data": "aGVsbG8="}, id="missing_required_field"),
    pytest.param({"type": "image", "url": "http://x/y.png", "alt": "pic"}, id="plain_data_image"),
    pytest.param({"type": "text", "body": "hi"}, id="plain_data_text"),
    pytest.param({"type": "text", "text": "hi", "extra": 1}, id="valid_block_with_extra_key"),
]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("data", _NON_BLOCK_DICTS)
async def test_handle_tools_call_non_block_dict_with_content_type_falls_back_to_json_text(data: dict[str, object]):
    # Arrange
    registry = ToolRegistry()

    @registry.tool()
    async def data_tool() -> dict[str, object]:
        return data

    # Act
    result = await _call_tool(registry, "data_tool")

    # Assert
    assert result["content"] == [{"type": "text", "text": json.dumps(data)}]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_handle_tools_call_list_with_non_block_dict_falls_back_to_json_text():
    # Arrange
    registry = ToolRegistry()
    items: list[object] = [{"type": "text", "text": "ok"}, {"type": "image", "url": "u"}]

    @registry.tool()
    async def list_tool() -> list[object]:
        return items

    # Act
    result = await _call_tool(registry, "list_tool")

    # Assert
    assert result["content"] == [{"type": "text", "text": json.dumps(items)}]


_BLOCKS_WITH_OPTIONAL_KEYS = [
    pytest.param({"type": "text", "text": "a", "annotations": {"priority": 1}}, id="text_annotations"),
    pytest.param({"type": "text", "text": "a", "_meta": {"k": "v"}}, id="text_meta"),
    pytest.param(
        {"type": "image", "data": "aGVsbG8=", "mimeType": "image/png", "annotations": {"audience": ["user"]}},
        id="image_annotations",
    ),
    pytest.param(
        {"type": "audio", "data": "aGVsbG8=", "mimeType": "audio/mpeg", "_meta": {"k": 1}},
        id="audio_meta",
    ),
    pytest.param(
        {"type": "resource_link", "uri": "file:///a", "name": "a", "annotations": {"priority": 0.5}, "_meta": {"x": 1}},
        id="resource_link_both",
    ),
    pytest.param(
        {"type": "resource", "resource": {"uri": "file:///a", "text": "t", "_meta": {"r": 1}}, "annotations": {"a": 1}},
        id="resource_annotations_and_nested_meta",
    ),
]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("content", _BLOCKS_WITH_OPTIONAL_KEYS)
async def test_handle_tools_call_block_with_annotations_or_meta_keeps_keys_on_wire(content: dict[str, object]):
    # Arrange
    registry = ToolRegistry()

    @registry.tool()
    async def dict_tool() -> dict[str, object]:
        return content

    # Act
    result = await _call_tool(registry, "dict_tool")

    # Assert
    assert result["content"] == [content]


_LINK = {"type": "resource_link", "uri": "file:///a", "name": "a"}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("wire", "version", "expected"),
    [
        ({"content": [{**_LINK, "name": ""}]}, "2025-03-26", [{"type": "text", "text": "file:///a"}]),
        ({"content": [_LINK]}, "2025-03-26", [{"type": "text", "text": "a: file:///a"}]),
        ({"content": [_LINK]}, "2025-06-18", [_LINK]),
        ({"content": [{"type": "resource_link", "name": "a"}]}, "2025-03-26", [{"type": "resource_link", "name": "a"}]),
        ({"content": [{"type": "resource_link", "uri": 5}]}, "2025-03-26", [{"type": "resource_link", "uri": 5}]),
    ],
)
def test_gate_resource_links_rewrites_only_well_formed_links_before_2025_06_18(
    wire: dict[str, object], version: str, expected: list[object]
):
    """Links with a string uri become text below 2025-06-18; malformed or newer-version wires are untouched."""
    assert _gate_resource_links(wire, version)["content"] == expected


@pytest.mark.unit
def test_gate_resource_links_keeps_structured_content_for_supplied_wire():
    """A supplied wire's structuredContent is untouched while its resource_link content degrades."""
    wire: dict[str, object] = {"structuredContent": {"k": 1}, "content": [_LINK]}

    result = _gate_resource_links(wire, "2025-03-26")

    assert result == {"structuredContent": {"k": 1}, "content": [{"type": "text", "text": "a: file:///a"}]}


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("2025-06-18", {"type": "resource_link", "uri": "file:///a", "name": "a"}),
        ("2025-03-26", {"type": "text", "text": "a: file:///a"}),
    ],
)
async def test_handle_tools_call_tool_response_resource_link_follows_negotiated_version(
    version: str, expected: dict[str, object]
):
    """A ResourceLinkContent in a ToolResponse is a link block from 2025-06-18 and text before it."""
    registry = ToolRegistry()

    @registry.tool()
    async def link_tool() -> ToolResponse:
        return ToolResponse(content=[ResourceLinkContent(uri="file:///a", name="a")])

    result = await _call_tool(registry, "link_tool", version)

    assert result["content"] == [expected]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_handle_tools_call_tool_response_invalid_image_data_raises_invalid_params():
    """An ImageContent with a data: URL inside a ToolResponse is rejected with -32602."""
    registry = ToolRegistry()

    @registry.tool()
    async def bad_image_tool() -> ToolResponse:
        return ToolResponse(content=[ImageContent(data="data:image/png;base64,aGVsbG8=", mimeType="image/png")])

    with pytest.raises(MCPError) as exc_info:
        await _call_tool(registry, "bad_image_tool")

    assert exc_info.value.code == -32602


@pytest.mark.unit
@pytest.mark.asyncio
async def test_handle_tools_call_tool_response_text_omits_unset_optional_keys():
    """A TextContent with unset annotations and _meta serializes with no None keys."""
    registry = ToolRegistry()

    @registry.tool()
    async def text_tool() -> ToolResponse:
        return ToolResponse(content=[TextContent(text="hi")])

    result = await _call_tool(registry, "text_tool")

    assert result["content"] == [{"type": "text", "text": "hi"}]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("is_error", "expected"),
    [(False, {"content": []}), (True, {"content": [], "isError": True})],
)
async def test_handle_tools_call_tool_response_empty_content_keeps_empty_list(
    is_error: bool, expected: dict[str, object]
):
    """An empty ToolResponse yields an empty content list, with isError only when set."""
    registry = ToolRegistry()

    @registry.tool()
    async def empty_tool() -> ToolResponse:
        return ToolResponse(content=[], is_error=is_error)

    result = await _call_tool(registry, "empty_tool")

    assert result == expected


@pytest.mark.unit
@pytest.mark.asyncio
async def test_handle_tools_call_list_of_tool_responses_stays_json_text():
    """A list holding ToolResponse values is ordinary data and is not unwrapped."""
    registry = ToolRegistry()

    @registry.tool()
    async def list_tool() -> list[ToolResponse]:
        return [ToolResponse(content=[TextContent(text="x")])]

    result = await _call_tool(registry, "list_tool")

    content = cast(list[dict[str, object]], result["content"])
    assert len(content) == 1
    assert content[0]["type"] == "text"
    assert json.loads(cast(str, content[0]["text"]))[0]["content"][0]["text"] == "x"


@pytest.mark.unit
def test_build_tool_response_audio_dict_gives_audio_content():
    # Arrange
    block = {"type": "audio", "data": "aGVsbG8=", "mimeType": "audio/mpeg"}

    # Act
    response = ToolResponse(content=[block])

    # Assert
    assert isinstance(response.content[0], AudioContent)


@pytest.mark.unit
@pytest.mark.parametrize("block", [{"type": "video", "data": "x"}, {"text": "no type"}], ids=["unknown", "missing"])
def test_build_tool_response_unknown_or_missing_type_raises(block):
    with pytest.raises(ValidationError):
        ToolResponse(content=[block])


@pytest.mark.unit
@pytest.mark.asyncio
async def test_call_tool_audio_dict_response_sends_audio_type():
    # Arrange
    registry = ToolRegistry()

    @registry.tool()
    async def speak() -> ToolResponse:
        """Return an audio block given as a dict."""
        return ToolResponse(content=[{"type": "audio", "data": "aGk=", "mimeType": "audio/mpeg"}])

    # Act
    result = await handle_tools_call(
        registry,
        {"name": "speak", "arguments": {}},
        request=cast(Request, None),
        background_tasks=cast(BackgroundTasks, None),
    )

    # Assert
    assert result["content"] == [{"type": "audio", "data": "aGk=", "mimeType": "audio/mpeg"}]
