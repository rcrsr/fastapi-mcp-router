"""Tests for ResourceRegistry, FileResourceProvider, and resource HTTP endpoints."""

import asyncio
import base64
import errno
import inspect
import logging
import os
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime
from pathlib import Path
from typing import Annotated, BinaryIO, cast

import httpx2
import pytest
from fastapi import BackgroundTasks, Depends, Header, Request
from pydantic import ValidationError

from fastapi_mcp_router import (
    FileResourceProvider,
    MCPRouter,
    Resource,
    ResourceContents,
    ResourceProvider,
)
from fastapi_mcp_router import resources as resources_module
from fastapi_mcp_router.exceptions import MCPError, ToolError
from fastapi_mcp_router.methods import _shape_resource, _shape_resource_template
from fastapi_mcp_router.resources import ResourceRegistry, ResourceTemplate, _compile_uri_template
from fastapi_mcp_router.types import Icon
from tests.conftest import mount_mcp

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

_MCP_HEADERS = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}


def _rpc(method: str, params: dict | None = None, rpc_id: int = 1) -> dict:
    """Build a JSON-RPC 2.0 request body."""
    body: dict = {"jsonrpc": "2.0", "id": rpc_id, "method": method}
    if params is not None:
        body["params"] = params
    return body


# ---------------------------------------------------------------------------
# @resource() decorator registers handler with URI template
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_resource_decorator_registers_handler() -> None:
    """@resource() decorator registers handler; _has_resources() returns True."""
    registry = ResourceRegistry()

    @registry.resource("file://{path}", name="MyFile", description="A file")
    async def get_file(path: str) -> str:
        """Return file content."""
        return "content"

    assert registry._has_resources()


@pytest.mark.unit
def test_resource_decorator_preserves_function() -> None:
    """@resource() decorator returns the original function unchanged."""
    registry = ResourceRegistry()

    async def get_doc(slug: str) -> str:
        """Return document content."""
        return f"doc:{slug}"

    result = registry.resource("docs://{slug}")(get_doc)
    assert result is get_doc


@pytest.mark.unit
def test_resource_decorator_sync_handler_raises_type_error() -> None:
    """Registering a sync function raises TypeError."""
    registry = ResourceRegistry()

    with pytest.raises(TypeError):

        @registry.resource("file://{path}")
        def sync_handler(path: str) -> str:
            return path


@pytest.mark.unit
def test_empty_registry_has_no_resources() -> None:
    """Empty ResourceRegistry reports _has_resources() == False."""
    registry = ResourceRegistry()
    assert not registry._has_resources()


# ---------------------------------------------------------------------------
# resources/list returns correct structure via HTTP
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_list_returns_correct_structure() -> None:
    """resources/list returns uri, name, description, mimeType per resource."""
    mcp = MCPRouter()

    @mcp.resource(
        "notes://all",
        name="Note",
        description="A user note",
        mime_type="text/plain",
    )
    async def get_note() -> str:
        """Return note text."""
        return "note"

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/list"), headers=_MCP_HEADERS)

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    resources = body["result"]["resources"]
    assert len(resources) == 1
    r = resources[0]
    assert r["uri"] == "notes://all"
    assert r["name"] == "Note"
    assert r["description"] == "A user note"
    assert r["mimeType"] == "text/plain"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_list_omits_mime_type_when_unset() -> None:
    """A resource registered without mime_type omits the mimeType key on the wire."""
    mcp = MCPRouter()

    @mcp.resource(
        "notes://all",
        name="Note",
        description="A user note",
    )
    async def get_note() -> str:
        """Return note text."""
        return "note"

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/list"), headers=_MCP_HEADERS)

    assert resp.status_code == 200
    body = resp.json()
    resources = body["result"]["resources"]
    assert len(resources) == 1
    assert "mimeType" not in resources[0]


# ---------------------------------------------------------------------------
# resources/read matches URI and returns contents
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_read_returns_text_content() -> None:
    """resources/read matches URI template and returns contents[0].text."""
    mcp = MCPRouter()

    @mcp.resource("data://{key}", name="Data", description="Data by key")
    async def get_data(key: str) -> str:
        """Return data for key."""
        return f"value:{key}"

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_rpc("resources/read", {"uri": "data://hello"}),
            headers=_MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    contents = body["result"]["contents"]
    assert len(contents) == 1
    assert contents[0]["text"] == "value:hello"


class _TextOnlyProvider(ResourceProvider):
    """Provider returning text contents without a mime type."""

    async def list_resources(self) -> list[Resource]:
        return []

    async def read_resource(self, uri: str) -> ResourceContents:
        return ResourceContents(uri=uri, text="plain")

    def subscribe(self, uri: str) -> bool:
        return False

    def unsubscribe(self, uri: str) -> bool:
        return False


async def _read_contents_entry(mcp: MCPRouter, version: str, uri: str) -> dict:
    """Post resources/read at the given protocol version and return contents[0]."""
    params: dict[str, object] = {"uri": uri}
    headers = {"MCP-Protocol-Version": version, "X-API-Key": "test-key"}
    if version == "2026-07-28":
        params["_meta"] = {
            "io.modelcontextprotocol/protocolVersion": version,
            "io.modelcontextprotocol/clientCapabilities": {},
        }
        headers["Mcp-Method"] = "resources/read"
        headers["Mcp-Name"] = uri
    transport = httpx2.ASGITransport(app=mount_mcp(mcp))
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/read", params), headers=headers)
    assert resp.status_code == 200
    contents = resp.json()["result"]["contents"]
    assert len(contents) == 1
    return contents[0]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2025-06-18", "2026-07-28"])
async def test_resources_read_provider_text_without_mime_type_omits_null_keys(version: str) -> None:
    """A provider text entry without a mime type has exactly the uri and text keys."""
    mcp = MCPRouter()
    mcp.register_provider("mem://", provider=_TextOnlyProvider())

    entry = await _read_contents_entry(mcp, version, "mem://note")

    assert set(entry) == {"uri", "text"}
    assert entry["text"] == "plain"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2025-06-18", "2026-07-28"])
async def test_resources_read_bytes_handler_emits_blob_without_text(version: str) -> None:
    """A handler returning bytes yields exactly the uri, mimeType and blob keys."""
    mcp = MCPRouter()

    @mcp.resource("bin://{key}", name="Bin", description="Binary by key")
    async def get_bin(key: str) -> bytes:
        """Return bytes for key."""
        return b"\x00\x01"

    entry = await _read_contents_entry(mcp, version, "bin://a")

    assert set(entry) == {"uri", "mimeType", "blob"}
    assert base64.b64decode(entry["blob"]) == b"\x00\x01"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2025-06-18", "2026-07-28"])
async def test_resources_read_str_handler_omits_blob(version: str) -> None:
    """A handler returning str yields exactly the uri, mimeType and text keys."""
    mcp = MCPRouter()

    @mcp.resource("txt://{key}", name="Txt", description="Text by key")
    async def get_txt(key: str) -> str:
        """Return text for key."""
        return key

    entry = await _read_contents_entry(mcp, version, "txt://a")

    assert set(entry) == {"uri", "mimeType", "text"}
    assert "blob" not in entry


# ---------------------------------------------------------------------------
# initialize includes resources capability when resources are registered
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_includes_resources_capability_when_registered() -> None:
    """initialize response includes capabilities.resources when registry has resources."""
    mcp = MCPRouter()

    @mcp.resource("cfg://{key}", name="Config", description="Config entry")
    async def get_cfg(key: str) -> str:
        """Return config value."""
        return f"cfg:{key}"

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_rpc(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "clientInfo": {},
                    "capabilities": {},
                },
            ),
            headers=_MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    capabilities = body["result"]["capabilities"]
    assert "resources" in capabilities


# ---------------------------------------------------------------------------
# No resources -> no resources capability; resource methods return -32601
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_initialize_omits_resources_capability_when_none_registered() -> None:
    """initialize response omits capabilities.resources when no resources are registered."""
    app = mount_mcp(MCPRouter())
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_rpc(
                "initialize",
                {
                    "protocolVersion": "2025-06-18",
                    "clientInfo": {},
                    "capabilities": {},
                },
            ),
            headers=_MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    capabilities = body["result"]["capabilities"]
    assert "resources" not in capabilities


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_list_returns_32601_when_none_registered() -> None:
    """resources/list returns error code -32601 when no resources are registered."""
    app = mount_mcp(MCPRouter())
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/list"), headers=_MCP_HEADERS)

    assert resp.status_code == 200
    body = resp.json()
    assert body["error"]["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_read_returns_32601_when_none_registered() -> None:
    """resources/read returns error code -32601 when no resources are registered."""
    app = mount_mcp(MCPRouter())
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_rpc("resources/read", {"uri": "file://test.txt"}),
            headers=_MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert body["error"]["code"] == -32601


# ---------------------------------------------------------------------------
# ResourceProvider interface has exactly 4 abstract methods; watch is optional
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_resource_provider_has_four_abstract_methods() -> None:
    """ResourceProvider ABC defines exactly 4 abstract methods; watch is optional."""
    required_abstract = {"list_resources", "read_resource", "subscribe", "unsubscribe"}
    for method_name in required_abstract:
        assert hasattr(ResourceProvider, method_name), f"ResourceProvider missing method: {method_name}"
        static_method = inspect.getattr_static(ResourceProvider, method_name)
        is_abstract = getattr(static_method, "__isabstractmethod__", False)
        assert is_abstract, f"ResourceProvider.{method_name} must be abstract"
    assert inspect.iscoroutinefunction(ResourceProvider.list_resources)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_resource_provider_watch_default_is_empty_async_generator() -> None:
    """ResourceProvider.watch() default implementation yields nothing."""

    class MinimalProvider(ResourceProvider):
        async def list_resources(self) -> list:
            return []

        async def read_resource(self, uri: str) -> ResourceContents:
            return ResourceContents(uri=uri, text="")

        def subscribe(self, uri: str) -> bool:
            return False

        def unsubscribe(self, uri: str) -> bool:
            return False

    provider = MinimalProvider()
    results = [r async for r in provider.watch()]
    assert results == []


# ---------------------------------------------------------------------------
# FileResourceProvider sandboxed access and extension whitelist
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_returns_root_relative_uris(tmp_path) -> None:
    """FileResourceProvider lists allowed files as file:/// URIs relative to root, with no absolute path."""
    (tmp_path / "readme.md").write_text("hello")
    (tmp_path / "data.json").write_text("{}")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.md").write_text("nested")
    (tmp_path / "script.py").write_text("pass")  # not in default whitelist

    resources = await FileResourceProvider(root_path=tmp_path).list_resources()

    assert {r.uri for r in resources} == {"file:///readme.md", "file:///data.json", "file:///sub/nested.md"}
    for resource in resources:
        assert str(tmp_path) not in resource.uri
        assert str(tmp_path) not in (resource.description or "")
        assert str(tmp_path) not in (resource.name or "")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_omits_symlinks_that_read_as_not_found(tmp_path) -> None:
    """FileResourceProvider lists only files it can read: no symlink leaving the root or onto a blocked extension."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "readme.md").write_text("hello")
    (root / "secret.env").write_text("KEY=1")
    (tmp_path / "outside.md").write_text("outside")
    (root / "escape.md").symlink_to(tmp_path / "outside.md")
    (root / "alias.md").symlink_to(root / "secret.env")
    provider = FileResourceProvider(root_path=root)

    resources = await provider.list_resources()

    assert {r.uri for r in resources} == {"file:///readme.md"}
    for resource in resources:
        assert (await provider.read_resource(resource.uri)).text == "hello"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("uri", ["file:///note.txt", "file://note.txt", "note.txt", "file:///sub/nested.md"])
async def test_read_resource_reads_root_relative_uri(tmp_path, uri: str) -> None:
    """FileResourceProvider reads root-relative URIs with or without the file scheme and leading slashes."""
    (tmp_path / "note.txt").write_text("hello world")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.md").write_text("nested body")

    contents = await FileResourceProvider(root_path=tmp_path).read_resource(uri)

    assert contents.text == ("nested body" if uri.endswith("nested.md") else "hello world")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_rejects_absolute_path_uri(tmp_path) -> None:
    """The old absolute-path URI shape is no longer accepted."""
    target = tmp_path / "note.txt"
    target.write_text("hello world")
    uri = f"file://{target}"

    with pytest.raises(MCPError) as exc_info:
        await FileResourceProvider(root_path=tmp_path).read_resource(uri)

    assert exc_info.value.code == -32602
    assert exc_info.value.message == f"Resource not found: {uri}"


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "name",
    [
        "secret.env",
        "absent.env",
        "absent.md",
        "sub",
        "d.md",
        "link.txt",
        pytest.param("a\x00.md", id="nul-byte"),
        pytest.param("a" * 300 + ".md", id="name-too-long"),
        pytest.param("loop.md", id="symlink-loop"),
    ],
)
async def test_read_resource_unreadable_target_gives_identical_not_found(tmp_path, name: str) -> None:
    """Disallowed, missing, directory, symlink-escape and unresolvable targets all give one not-found error."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "secret.env").write_text("sensitive")
    (root / "sub").mkdir()
    (root / "d.md").mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("sensitive")
    (root / "link.txt").symlink_to(outside)
    (root / "loop.md").symlink_to(root / "loop.md")
    uri = f"file:///{name}"

    with pytest.raises(MCPError) as exc_info:
        await FileResourceProvider(root_path=root).read_resource(uri)

    assert exc_info.value.code == -32602
    assert exc_info.value.message == f"Resource not found: {uri}"
    assert exc_info.value.data == {"uri": uri}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_unresolvable_path_chains_os_error(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An ENAMETOOLONG from resolve maps to not-found and keeps the OSError as the cause."""
    provider = FileResourceProvider(root_path=tmp_path)
    uri = "file:///a.md"

    def raise_name_too_long(self: Path, strict: bool = False) -> Path:
        raise OSError(errno.ENAMETOOLONG, "File name too long")

    monkeypatch.setattr(Path, "resolve", raise_name_too_long)

    with pytest.raises(MCPError) as exc_info:
        await provider.read_resource(uri)

    assert exc_info.value.code == -32602
    assert exc_info.value.message == f"Resource not found: {uri}"
    assert isinstance(exc_info.value.__cause__, OSError)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_permission_error_propagates_unmapped(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A PermissionError from the file probe is not mapped to not-found; the registry returns -32603."""
    (tmp_path / "a.md").write_text("hello")
    provider = FileResourceProvider(root_path=tmp_path)
    registry = ResourceRegistry()
    registry.register_provider("file:///", provider=provider)

    def raise_permission_error(self: Path) -> bool:
        raise PermissionError(errno.EACCES, "Permission denied")

    monkeypatch.setattr(Path, "is_file", raise_permission_error)

    with pytest.raises(PermissionError):
        await provider.read_resource("file:///a.md")
    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("file:///a.md")

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Resource read failed"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_checks_extension_on_resolved_symlink_target(tmp_path) -> None:
    """A symlink with an allowed name pointing at a disallowed file inside root is not readable."""
    (tmp_path / "secret.env").write_text("sensitive")
    (tmp_path / "a.md").symlink_to(tmp_path / "secret.env")
    uri = "file:///a.md"

    with pytest.raises(MCPError) as exc_info:
        await FileResourceProvider(root_path=tmp_path).read_resource(uri)

    assert exc_info.value.message == f"Resource not found: {uri}"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_checks_and_reads_off_event_loop_thread(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FileResourceProvider resolves, checks, sizes and reads in a worker thread, not on the event loop thread."""
    (tmp_path / "note.txt").write_text("hello")
    provider = FileResourceProvider(root_path=tmp_path)
    seen: dict[str, list[int]] = {"resolve": [], "is_file": [], "size": []}
    real_resolve = Path.resolve
    real_is_file = Path.is_file
    real_validate = resources_module._validate_file_size

    def spy_resolve(self: Path, strict: bool = False) -> Path:
        seen["resolve"].append(threading.get_ident())
        return real_resolve(self, strict=strict)

    def spy_is_file(self: Path, **kwargs: bool) -> bool:
        seen["is_file"].append(threading.get_ident())
        return real_is_file(self, **kwargs)

    def spy_validate(file_size: int, uri: str) -> None:
        seen["size"].append(threading.get_ident())
        real_validate(file_size, uri)

    monkeypatch.setattr(Path, "resolve", spy_resolve)
    monkeypatch.setattr(Path, "is_file", spy_is_file)
    monkeypatch.setattr(resources_module, "_validate_file_size", spy_validate)

    await provider.read_resource("file:///note.txt")

    for name, idents in seen.items():
        assert len(idents) >= 1, name
        assert all(ident != threading.get_ident() for ident in idents), name


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("filename", "payload", "mime_type", "is_text"),
    [
        ("note.txt", b"hello \xff world", "text/plain", True),
        ("data.json", b'{"k": 1}', "application/json", True),
        ("img.png", b"\x89PNG\x00\x01", "image/png", False),
    ],
)
async def test_read_resource_builds_contents_off_event_loop_thread(
    tmp_path, monkeypatch: pytest.MonkeyPatch, filename: str, payload: bytes, mime_type: str, is_text: bool
) -> None:
    """FileResourceProvider builds ResourceContents (decode or base64) in a worker thread."""
    (tmp_path / filename).write_bytes(payload)
    provider = FileResourceProvider(root_path=tmp_path, allowed_extensions={".txt", ".json", ".png"})
    idents: list[int] = []
    real_contents = resources_module.ResourceContents

    def recording_contents(**kwargs: str) -> ResourceContents:
        idents.append(threading.get_ident())
        return real_contents(**kwargs)

    monkeypatch.setattr(resources_module, "ResourceContents", recording_contents)
    uri = f"file:///{filename}"

    contents = await provider.read_resource(uri)

    assert len(idents) == 1
    assert idents[0] != threading.get_ident()
    assert contents.uri == uri
    assert contents.mime_type == mime_type
    if is_text:
        assert contents.text == payload.decode("utf-8", errors="replace")
        assert contents.blob is None
    else:
        assert contents.blob is not None
        assert base64.b64decode(contents.blob) == payload
        assert contents.text is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_rejects_file_grown_after_size_check(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A file that grows past 10 MB after the size check is rejected after reading only limit + 1 bytes."""
    limit = 10 * 1024 * 1024
    target = tmp_path / "grown.txt"
    target.write_bytes(b"x" * limit)
    real_validate = resources_module._validate_file_size
    real_fdopen = os.fdopen
    read_sizes: list[int] = []
    bytes_returned: list[int] = []

    def grow_after_validate(file_size: int, uri: str) -> None:
        real_validate(file_size, uri)
        with target.open("ab") as handle:
            handle.write(b"y" * limit)

    class _SpyHandle:
        def __init__(self, inner: BinaryIO) -> None:
            self._inner = inner

        def read(self, size: int = -1) -> bytes:
            read_sizes.append(size)
            data = self._inner.read(size)
            bytes_returned.append(len(data))
            return data

        def __getattr__(self, name: str) -> object:
            return getattr(self._inner, name)

        def __enter__(self) -> "_SpyHandle":
            return self

        def __exit__(self, *exc_info: object) -> None:
            self._inner.close()

    def spy_fdopen(fd: int, mode: str) -> _SpyHandle:
        return _SpyHandle(cast(BinaryIO, real_fdopen(fd, mode)))

    monkeypatch.setattr(resources_module, "_validate_file_size", grow_after_validate)
    monkeypatch.setattr(resources_module.os, "fdopen", spy_fdopen)

    with pytest.raises(MCPError) as exc_info:
        await FileResourceProvider(root_path=tmp_path).read_resource("file:///grown.txt")

    assert exc_info.value.code == -32602
    assert exc_info.value.message == "File exceeds 10 MB limit: file:///grown.txt"
    assert read_sizes == [limit + 1]
    assert bytes_returned == [limit + 1]


@pytest.mark.unit
@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="os.mkfifo is unavailable on this platform")
def test_read_file_within_limit_rejects_fifo_without_blocking(tmp_path) -> None:
    """A non-regular file swapped in after the is_file check is rejected and the open does not block."""
    fifo = tmp_path / "pipe.txt"
    os.mkfifo(fifo)
    outcome: list[BaseException | bytes] = []

    def read() -> None:
        try:
            outcome.append(resources_module._read_file_within_limit(fifo, "file:///pipe.txt"))
        except MCPError as e:
            outcome.append(e)

    worker = threading.Thread(target=read, daemon=True)
    worker.start()
    worker.join(timeout=5)

    assert not worker.is_alive()
    assert len(outcome) == 1
    error = outcome[0]
    assert isinstance(error, MCPError)
    assert error.code == -32602
    assert error.message == "Resource not found: file:///pipe.txt"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_walks_tree_off_event_loop_thread(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """FileResourceProvider walks and resolves the tree in a worker thread, not on the event loop thread."""
    (tmp_path / "a.md").write_text("ok")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.md").write_text("ok")
    provider = FileResourceProvider(root_path=tmp_path)
    seen: list[int] = []
    real_resolve = Path.resolve
    real_exists = Path.exists

    def spy_resolve(self: Path, strict: bool = False) -> Path:
        seen.append(threading.get_ident())
        return real_resolve(self, strict=strict)

    def spy_exists(self: Path, **kwargs: bool) -> bool:
        seen.append(threading.get_ident())
        return real_exists(self, **kwargs)

    monkeypatch.setattr(Path, "resolve", spy_resolve)
    monkeypatch.setattr(Path, "exists", spy_exists)

    resources = await provider.list_resources()

    assert len(resources) == 2
    assert len(seen) >= 1
    assert all(ident != threading.get_ident() for ident in seen)


def _spy_on_walk(provider: FileResourceProvider, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Count calls to the provider's blocking directory walk."""
    calls: list[int] = []
    real_walk = provider._list_resources_sync

    def spy_walk() -> list[Resource]:
        calls.append(1)
        time.sleep(0.02)
        return real_walk()

    monkeypatch.setattr(provider, "_list_resources_sync", spy_walk)
    return calls


def _block_walk(provider: FileResourceProvider, monkeypatch: pytest.MonkeyPatch) -> tuple[list[int], threading.Event]:
    """Count walks and hold each one open until the returned event is set."""
    calls: list[int] = []
    release = threading.Event()
    real_walk = provider._list_resources_sync

    def blocking_walk() -> list[Resource]:
        calls.append(1)
        release.wait(timeout=5)
        return real_walk()

    monkeypatch.setattr(provider, "_list_resources_sync", blocking_walk)
    return calls, release


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_serves_cache_within_ttl(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With list_cache_ttl set, a second call inside the TTL does not re-walk and misses new files."""
    (tmp_path / "a.md").write_text("ok")
    provider = FileResourceProvider(root_path=tmp_path, list_cache_ttl=60.0)
    walks = _spy_on_walk(provider, monkeypatch)

    first = await provider.list_resources()
    (tmp_path / "b.md").write_text("ok")
    second = await provider.list_resources()

    assert len(walks) == 1
    assert [r.name for r in first] == ["a.md"]
    assert [r.name for r in second] == ["a.md"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_rewalks_after_ttl_expires(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With list_cache_ttl set, a call after the TTL has elapsed re-walks and lists new files."""
    (tmp_path / "a.md").write_text("ok")
    now = [100.0]
    monkeypatch.setattr("fastapi_mcp_router.resources.monotonic", lambda: now[0])
    provider = FileResourceProvider(root_path=tmp_path, list_cache_ttl=5.0)
    walks = _spy_on_walk(provider, monkeypatch)

    await provider.list_resources()
    (tmp_path / "b.md").write_text("ok")
    now[0] = 104.9
    still_cached = await provider.list_resources()
    now[0] = 105.0
    refreshed = await provider.list_resources()

    assert len(walks) == 2
    assert [r.name for r in still_cached] == ["a.md"]
    assert sorted(r.name for r in refreshed) == ["a.md", "b.md"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_retries_walk_after_failure_without_poisoning_cache(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A walk that raises leaves the cache empty, so the next call walks again and succeeds."""
    (tmp_path / "a.md").write_text("ok")
    provider = FileResourceProvider(root_path=tmp_path, list_cache_ttl=60.0)
    real_walk = provider._list_resources_sync
    calls: list[int] = []

    def flaky_walk() -> list[Resource]:
        calls.append(1)
        if len(calls) == 1:
            raise OSError("transient walk failure")
        return real_walk()

    monkeypatch.setattr(provider, "_list_resources_sync", flaky_walk)

    with pytest.raises(OSError, match="transient"):
        await provider.list_resources()
    retried = await provider.list_resources()

    assert len(calls) == 2
    assert [r.name for r in retried] == ["a.md"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_shares_one_walk_across_concurrent_callers(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent list_resources calls on a cold cache share a single directory walk."""
    (tmp_path / "a.md").write_text("ok")
    provider = FileResourceProvider(root_path=tmp_path, list_cache_ttl=60.0)
    walks = _spy_on_walk(provider, monkeypatch)

    results = await asyncio.gather(*(provider.list_resources() for _ in range(8)))

    assert len(walks) == 1
    assert all([r.name for r in result] == ["a.md"] for result in results)


@pytest.mark.unit
@pytest.mark.parametrize("ttl", [0, 0.0, -1.0, float("inf"), float("nan"), True, "60"])
def test_file_resource_provider_rejects_invalid_list_cache_ttl(tmp_path, ttl: object) -> None:
    """FileResourceProvider raises ValueError for a list_cache_ttl that is not a positive finite number."""
    with pytest.raises(ValueError, match="list_cache_ttl"):
        FileResourceProvider(root_path=tmp_path, list_cache_ttl=ttl)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_never_caches_by_default(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without list_cache_ttl, every call walks the tree and lists files added since the last call."""
    (tmp_path / "a.md").write_text("ok")
    provider = FileResourceProvider(root_path=tmp_path)
    walks = _spy_on_walk(provider, monkeypatch)

    await provider.list_resources()
    (tmp_path / "b.md").write_text("ok")
    second = await provider.list_resources()

    assert len(walks) == 2
    assert sorted(r.name for r in second) == ["a.md", "b.md"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_shares_one_walk_without_ttl(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without list_cache_ttl, concurrent calls on one loop share a single directory walk."""
    (tmp_path / "a.md").write_text("ok")
    provider = FileResourceProvider(root_path=tmp_path)
    walks = _spy_on_walk(provider, monkeypatch)

    results = await asyncio.gather(*(provider.list_resources() for _ in range(8)))

    assert len(walks) == 1
    assert all([r.name for r in result] == ["a.md"] for result in results)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_walk_survives_cancelled_caller_without_ttl(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cancelling one joined caller mid-walk neither cancels the walk nor fails the other caller."""
    (tmp_path / "a.md").write_text("ok")
    provider = FileResourceProvider(root_path=tmp_path)
    walks, release = _block_walk(provider, monkeypatch)
    try:
        async with asyncio.timeout(5):
            first = asyncio.create_task(provider.list_resources())
            second = asyncio.create_task(provider.list_resources())
            while not walks:
                await asyncio.sleep(0.005)

            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
            release.set()
            result = await second
    finally:
        release.set()

    assert first.cancelled()
    assert len(walks) == 1
    assert [r.name for r in result] == ["a.md"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_releases_finished_walk_without_ttl(tmp_path) -> None:
    """Without list_cache_ttl, the provider drops its walk task once the walk finishes."""
    (tmp_path / "a.md").write_text("ok")
    provider = FileResourceProvider(root_path=tmp_path)

    await provider.list_resources()

    assert provider._inflight_walks == {}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_retries_walk_after_failure_without_ttl(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without list_cache_ttl, a failed walk is not reused: the next call walks again and succeeds."""
    (tmp_path / "a.md").write_text("ok")
    provider = FileResourceProvider(root_path=tmp_path)
    real_walk = provider._list_resources_sync
    calls: list[int] = []

    def flaky_walk() -> list[Resource]:
        calls.append(1)
        if len(calls) == 1:
            raise OSError("transient walk failure")
        return real_walk()

    monkeypatch.setattr(provider, "_list_resources_sync", flaky_walk)

    with pytest.raises(OSError, match="transient"):
        await provider.list_resources()
    retried = await provider.list_resources()

    assert len(calls) == 2
    assert [r.name for r in retried] == ["a.md"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_walks_separately_on_another_event_loop(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A call on a different running loop walks on its own and never awaits another loop's walk."""
    (tmp_path / "a.md").write_text("ok")
    provider = FileResourceProvider(root_path=tmp_path)
    walks, release = _block_walk(provider, monkeypatch)
    outcome: dict[str, list[Resource] | BaseException] = {}

    def other_loop() -> None:
        try:
            outcome["result"] = asyncio.run(provider.list_resources())
        except BaseException as e:
            outcome["result"] = e

    thread = threading.Thread(target=other_loop)
    try:
        async with asyncio.timeout(5):
            first = asyncio.create_task(provider.list_resources())
            while len(walks) < 1:
                await asyncio.sleep(0.005)
            thread.start()
            while len(walks) < 2:
                await asyncio.sleep(0.005)
            release.set()
            first_result = await first
    finally:
        release.set()
        if thread.is_alive():
            await asyncio.to_thread(thread.join, 5)

    assert len(walks) == 2
    assert [r.name for r in first_result] == ["a.md"]
    other = outcome["result"]
    assert not isinstance(other, BaseException)
    assert [r.name for r in other] == ["a.md"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_returns_copy_that_cannot_mutate_cache(tmp_path) -> None:
    """Mutating the list returned from a cached call does not change later results."""
    (tmp_path / "a.md").write_text("ok")
    provider = FileResourceProvider(root_path=tmp_path, list_cache_ttl=60.0)

    first = await provider.list_resources()
    first.clear()
    second = await provider.list_resources()
    second.clear()
    third = await provider.list_resources()

    assert [r.name for r in third] == ["a.md"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_round_trips_through_registry(tmp_path) -> None:
    """Every URI listed by a provider registered under file:/// reads back through the registry."""
    (tmp_path / "readme.md").write_text("hello")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.md").write_text("nested")
    provider = FileResourceProvider(root_path=tmp_path)
    registry = ResourceRegistry()
    registry.register_provider("file:///", provider=provider)

    resources = await registry.list_resources()

    assert len(resources) == 2
    for resource in resources:
        contents = await registry.read_resource(resource.uri)
        assert contents.uri == resource.uri
        assert contents.text


@pytest.mark.integration
@pytest.mark.asyncio
async def test_list_resources_round_trips_over_http(tmp_path) -> None:
    """resources/list then resources/read succeeds for each listed file URI over HTTP."""
    (tmp_path / "readme.md").write_text("hello")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "nested.md").write_text("nested")
    mcp = MCPRouter()
    mcp.register_provider("file:///", provider=FileResourceProvider(root_path=tmp_path))
    app = mount_mcp(mcp)

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        listed = await client.post("/mcp", json=_rpc("resources/list"), headers=_MCP_HEADERS)
        uris = [r["uri"] for r in listed.json()["result"]["resources"]]
        assert sorted(uris) == ["file:///readme.md", "file:///sub/nested.md"]
        for uri in uris:
            read = await client.post("/mcp", json=_rpc("resources/read", {"uri": uri}), headers=_MCP_HEADERS)
            assert read.json()["result"]["contents"][0]["uri"] == uri


# ---------------------------------------------------------------------------
# Path traversal -> MCPError -32602
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_file_resource_provider_rejects_path_traversal(tmp_path) -> None:
    """FileResourceProvider rejects URIs containing path traversal sequences."""
    provider = FileResourceProvider(root_path=tmp_path)

    with pytest.raises(MCPError) as exc_info:
        await provider.read_resource("file://../secret.txt")

    assert exc_info.value.code == -32602


# ---------------------------------------------------------------------------
# File size boundary tests
# ---------------------------------------------------------------------------

_10_MB = 10 * 1024 * 1024  # 10485760 bytes


@pytest.mark.unit
@pytest.mark.asyncio
async def test_file_resource_provider_accepts_file_at_exactly_10mb(tmp_path) -> None:
    """FileResourceProvider succeeds for a file at exactly 10 MB."""
    exact_file = tmp_path / "exact.txt"
    exact_file.write_bytes(b"x" * _10_MB)

    provider = FileResourceProvider(root_path=tmp_path)
    contents = await provider.read_resource("file:///exact.txt")
    assert contents.text is not None
    assert len(contents.text) == _10_MB


@pytest.mark.unit
@pytest.mark.asyncio
async def test_file_resource_provider_rejects_file_at_10mb_plus_one(tmp_path) -> None:
    """FileResourceProvider raises MCPError -32602 for files at 10 MB + 1 byte."""
    over_file = tmp_path / "over.txt"
    over_file.write_bytes(b"x" * (_10_MB + 1))

    provider = FileResourceProvider(root_path=tmp_path)

    with pytest.raises(MCPError) as exc_info:
        await provider.read_resource("file:///over.txt")

    assert exc_info.value.code == -32602


# ---------------------------------------------------------------------------
# URI matches nothing -> MCPError -32602 (unit via registry)
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_unmatched_uri_raises_32602() -> None:
    """registry.read_resource() raises MCPError -32602 when no handler matches."""
    registry = ResourceRegistry()

    @registry.resource("known://{id}", name="Known", description="Known resource")
    async def get_known(id: str) -> str:
        """Return known content."""
        return f"known:{id}"

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("unknown://anything")

    assert exc_info.value.code == -32602


# ---------------------------------------------------------------------------
# Handler raises -> MCPError -32603
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_handler_exception_raises_32603() -> None:
    """When the handler raises an unexpected exception, registry raises MCPError -32603."""
    registry = ResourceRegistry()

    @registry.resource("fail://{id}", name="Fail", description="Always fails")
    async def failing_handler(id: str) -> str:
        """Raise ValueError unconditionally."""
        raise ValueError("something went wrong")

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("fail://test")

    assert exc_info.value.code == -32603


# ---------------------------------------------------------------------------
# Handler returns unsupported type -> MCPError -32603
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_unsupported_return_type_raises_32603() -> None:
    """Handler returning an unsupported type causes registry to raise MCPError -32603."""
    registry = ResourceRegistry()

    @registry.resource("bad://{id}", name="Bad", description="Returns int")
    async def bad_handler(id: str) -> int:  # type: ignore[return]
        """Return an integer, which is not a supported return type."""
        return 42

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("bad://anything")

    assert exc_info.value.code == -32603


# ---------------------------------------------------------------------------
# No resources registered -> MCPError -32601
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_raises_32601_when_empty() -> None:
    """Calling list_resources() on an empty ResourceRegistry raises MCPError -32601."""
    registry = ResourceRegistry()

    with pytest.raises(MCPError) as exc_info:
        await registry.list_resources()

    assert exc_info.value.code == -32601


# ---------------------------------------------------------------------------
# Resource handler with Depends() -> dependency injected, schema excludes param
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_resource_depends_dependency_is_injected() -> None:
    """Depends() param is resolved and injected into the handler at call time."""
    registry = ResourceRegistry()

    def get_db() -> str:
        """Return a fake database connection string."""
        return "db://test"

    @registry.resource("item://{id}", name="Item", description="Item by id")
    async def get_item(id: str, db: str = Depends(get_db)) -> str:
        """Return item using injected db connection."""
        return f"{db}:{id}"

    contents = await registry.read_resource("item://42")

    assert contents.text == "db://test:42"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_resource_depends_async_dependency_is_injected() -> None:
    """Async Depends() is awaited and injected into the handler."""
    registry = ResourceRegistry()

    async def get_service() -> str:
        """Async dependency returning a service name."""
        return "svc://live"

    @registry.resource("svc://{name}", name="Service", description="Service by name")
    async def get_svc(name: str, service: str = Depends(get_service)) -> str:
        """Return service info."""
        return f"{service}/{name}"

    contents = await registry.read_resource("svc://payments")

    assert contents.text == "svc://live/payments"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resource_depends_injected_via_http_endpoint() -> None:
    """Depends() dependency is resolved when resource is read through the HTTP endpoint."""
    mcp = MCPRouter()

    def get_tenant() -> str:
        """Return a fixed tenant identifier."""
        return "tenant-abc"

    @mcp.resource("tenant://{key}", name="Tenant", description="Tenant value")
    async def get_tenant_value(key: str, tenant: str = Depends(get_tenant)) -> str:
        """Return tenant-scoped value."""
        return f"{tenant}:{key}"

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_rpc("resources/read", {"uri": "tenant://config"}),
            headers=_MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    contents = body["result"]["contents"]
    assert contents[0]["text"] == "tenant-abc:config"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_resource_annotated_depends_dependency_is_injected() -> None:
    """Annotated[T, Depends(fn)] param is resolved and injected into the handler."""
    registry = ResourceRegistry()

    def get_db() -> str:
        """Return a fake database connection string."""
        return "db://test"

    @registry.resource("item://{id}", name="Item", description="Item by id")
    async def get_item(id: str, db: Annotated[str, Depends(get_db)]) -> str:
        """Return item using injected db connection."""
        return f"{db}:{id}"

    contents = await registry.read_resource("item://42")

    assert contents.text == "db://test:42"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resource_annotated_depends_receives_request_via_http_endpoint() -> None:
    """An Annotated Depends dependency typed as Request receives the live request."""
    mcp = MCPRouter()

    def get_api_key(request: Request) -> str:
        """Return the API key header from the request."""
        return request.headers["x-api-key"]

    @mcp.resource("key://{name}", name="Key", description="Key echo")
    async def get_key(name: str, api_key: Annotated[str, Depends(get_api_key)]) -> str:
        """Return the header value injected through the dependency."""
        return f"{api_key}:{name}"

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_rpc("resources/read", {"uri": "key://abc"}),
            headers=_MCP_HEADERS,
        )

    assert resp.status_code == 200
    assert resp.json()["result"]["contents"][0]["text"] == "test-key:abc"


class _ResourceService:
    """Class used as an implicit Depends() dependency."""


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["default", "annotated", "optional_annotated"])
async def test_resource_depends_without_function_instantiates_annotated_type(form: str) -> None:
    """Depends() with no function calls the annotated class, as FastAPI does."""
    registry = ResourceRegistry()

    if form == "default":

        @registry.resource("svc://{name}", name="Svc", description="Service by name")
        async def get_default(name: str, svc: _ResourceService = Depends()) -> str:
            """Report the type the handler received."""
            return f"{name}:{type(svc).__name__}"

    elif form == "annotated":

        @registry.resource("svc://{name}", name="Svc", description="Service by name")
        async def get_annotated(name: str, svc: Annotated[_ResourceService, Depends()]) -> str:
            """Report the type the handler received."""
            return f"{name}:{type(svc).__name__}"

    else:

        @registry.resource("svc://{name}", name="Svc", description="Service by name")
        async def get_optional(name: str, svc: Annotated[_ResourceService, Depends()] | None = None) -> str:
            """Report the type the handler received."""
            return f"{name}:{type(svc).__name__}"

    contents = await registry.read_resource("svc://x")

    assert contents.text == "x:_ResourceService"


@pytest.mark.unit
def test_resource_decorator_rejects_depends_without_function_or_type() -> None:
    """Depends() with no function and no annotation to derive one from fails at decoration."""
    registry = ResourceRegistry()

    async def handler(name: str, svc=Depends()) -> str:
        return name

    with pytest.raises(ValueError, match="handler: Parameter 'svc' uses Depends\\(\\) without a function"):
        registry.resource("svc://{name}", name="Svc", description="Service by name")(handler)


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["default", "annotated"])
async def test_resource_depends_value_overwrites_uri_variable(form: str) -> None:
    """A resolved dependency value replaces a URI variable of the same name."""
    registry = ResourceRegistry()

    def get_user() -> str:
        """Return a fixed user."""
        return "alice"

    if form == "default":

        @registry.resource("acct://{user}", name="Acct", description="Account")
        async def get_default(user: str = Depends(get_user)) -> str:
            """Return the user the handler received."""
            return user

    else:

        @registry.resource("acct://{user}", name="Acct", description="Account")
        async def get_annotated(user: Annotated[str, Depends(get_user)]) -> str:
            """Return the user the handler received."""
            return user

    contents = await registry.read_resource("acct://mallory")

    assert contents.text == "alice"


# ---------------------------------------------------------------------------
# Resource handler without Depends() -> existing behavior unchanged
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_resource_without_depends_list_resources_unchanged() -> None:
    """list_resources() returns correct metadata for handlers without Depends()."""
    registry = ResourceRegistry()

    @registry.resource("doc://{id}", name="Doc", description="A document", mime_type="text/markdown")
    async def get_doc(id: str) -> str:
        """Return document content."""
        return f"doc:{id}"

    templates = registry.list_templates()

    assert len(templates) == 1
    assert templates[0].uri_template == "doc://{id}"
    assert templates[0].name == "Doc"
    assert templates[0].mime_type == "text/markdown"


# ---------------------------------------------------------------------------
# Dependency raises exception -> error propagates to JSON-RPC response
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_raising_dependency_returns_dependency_failed() -> None:
    """A dependency that raises surfaces as MCPError -32603 "Dependency failed"."""
    registry = ResourceRegistry()

    def failing_dep() -> str:
        """Dependency that always fails."""
        raise RuntimeError("dependency unavailable")

    @registry.resource("dep://{id}", name="Dep", description="Dep resource")
    async def get_dep(id: str, conn: str = Depends(failing_dep)) -> str:
        """Return dep content."""
        return f"dep:{id}"

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("dep://test")

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Dependency failed"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_yield_dependency_tears_down_after_handler() -> None:
    """A generator dependency is closed after the handler returns."""
    registry = ResourceRegistry()
    events: list[str] = []

    async def get_conn():
        events.append("open")
        yield "conn"
        events.append("close")

    @registry.resource("conn://{id}", name="Conn", description="Conn resource")
    async def get_item(id: str, conn: Annotated[str, Depends(get_conn)]) -> str:
        """Return the connection."""
        events.append("handler")
        return f"{conn}:{id}"

    contents = await registry.read_resource("conn://1")

    assert contents.text == "conn:1"
    assert events == ["open", "handler", "close"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_nested_dependency_is_solved() -> None:
    """A dependency that depends on another dependency receives the inner value."""
    registry = ResourceRegistry()

    def inner() -> str:
        """Return the inner value."""
        return "inner"

    def outer(value: Annotated[str, Depends(inner)]) -> str:
        """Wrap the inner value."""
        return f"outer({value})"

    @registry.resource("nest://{id}", name="Nest", description="Nested resource")
    async def get_item(id: str, dep: Annotated[str, Depends(outer)]) -> str:
        """Return the nested value."""
        return dep

    contents = await registry.read_resource("nest://1")

    assert contents.text == "outer(inner)"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_read_resource_dependency_override_is_applied() -> None:
    """app.dependency_overrides replaces a resource dependency."""
    mcp = MCPRouter()

    def real_dep() -> str:
        """Return the real value."""
        return "real"

    @mcp.resource("ovr://{id}", name="Ovr", description="Override resource")
    async def get_item(id: str, dep: Annotated[str, Depends(real_dep)]) -> str:
        """Return the dependency value."""
        return dep

    app = mount_mcp(mcp)
    app.dependency_overrides[real_dep] = lambda: "fake"
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/read", {"uri": "ovr://1"}), headers=_MCP_HEADERS)

    assert resp.json()["result"]["contents"][0]["text"] == "fake"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_read_resource_header_dependency_reads_request_header() -> None:
    """A dependency declaring Header() receives the header; a missing one is -32602."""
    mcp = MCPRouter()

    def get_tenant(x_tenant: Annotated[str, Header()]) -> str:
        """Return the tenant header."""
        return x_tenant

    @mcp.resource("hdr://{id}", name="Hdr", description="Header resource")
    async def get_item(id: str, tenant: Annotated[str, Depends(get_tenant)]) -> str:
        """Return the tenant."""
        return f"{tenant}:{id}"

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        ok = await client.post(
            "/mcp",
            json=_rpc("resources/read", {"uri": "hdr://1"}),
            headers={**_MCP_HEADERS, "X-Tenant": "acme"},
        )
        missing = await client.post("/mcp", json=_rpc("resources/read", {"uri": "hdr://1"}), headers=_MCP_HEADERS)

    assert ok.json()["result"]["contents"][0]["text"] == "acme:1"
    assert missing.status_code == 200
    assert missing.json()["error"]["code"] == -32602
    assert missing.json()["error"]["message"].startswith("Dependency validation failed:")
    assert missing.json()["error"]["message"] == "Dependency validation failed: header.x-tenant: Field required"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resource_depends_exception_returns_error_via_http() -> None:
    """Dependency exception during resources/read returns JSON-RPC error -32603."""
    mcp = MCPRouter()

    def broken_dep() -> str:
        """Dependency that raises unconditionally."""
        raise ValueError("service unreachable")

    @mcp.resource("broken://{id}", name="Broken", description="Broken resource")
    async def get_broken(id: str, svc: str = Depends(broken_dep)) -> str:
        """Return broken content."""
        return f"broken:{id}"

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_rpc("resources/read", {"uri": "broken://anything"}),
            headers=_MCP_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "error" in body
    assert body["error"]["code"] == -32603


# ---------------------------------------------------------------------------
# resources/templates/list dispatch branch
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_templates_list_returns_correct_structure() -> None:
    """With registered templates, resources/templates/list returns resourceTemplates."""
    mcp = MCPRouter()

    @mcp.resource(
        "notes://{id}",
        name="Note",
        description="A user note",
        mime_type="text/plain",
    )
    async def get_note(id: str) -> str:
        """Return note text."""
        return f"note:{id}"

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/templates/list"), headers=_MCP_HEADERS)

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body
    templates = body["result"]["resourceTemplates"]
    assert len(templates) == 1
    t = templates[0]
    assert t["uriTemplate"] == "notes://{id}"
    assert t["name"] == "Note"
    assert t["description"] == "A user note"
    assert t["mimeType"] == "text/plain"
    assert "nextCursor" not in body["result"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_templates_list_returns_32601_when_none_registered() -> None:
    """No resources registered returns -32601 naming resources/templates/list."""
    app = mount_mcp(MCPRouter())
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/templates/list"), headers=_MCP_HEADERS)

    assert resp.status_code == 200
    body = resp.json()
    assert "error" in body
    assert body["error"]["code"] == -32601
    assert "resources/templates/list" in body["error"]["message"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_templates_list_paginates_beyond_default_page_size() -> None:
    """More than 100 templates paginate per the shared list-method default."""
    mcp = MCPRouter()

    def _register(index: int) -> None:
        @mcp.resource(f"item://{index:03d}/{{id}}", name=f"item_{index:03d}")
        async def handler(id: str) -> str:
            """Test resource handler."""
            return id

    for i in range(105):
        _register(i)

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        first = await client.post("/mcp", json=_rpc("resources/templates/list"), headers=_MCP_HEADERS)
        first_result = first.json()["result"]
        assert len(first_result["resourceTemplates"]) == 100
        next_cursor = first_result["nextCursor"]

        second = await client.post(
            "/mcp",
            json=_rpc("resources/templates/list", {"cursor": next_cursor}),
            headers=_MCP_HEADERS,
        )
        second_result = second.json()["result"]
        assert len(second_result["resourceTemplates"]) == 5
        assert "nextCursor" not in second_result


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_templates_list_omits_mime_type_when_unset() -> None:
    """A template registered without mime_type omits mimeType instead of emitting null."""
    mcp = MCPRouter()

    @mcp.resource("plain://{id}", name="Plain", description="No mime type")
    async def get_plain(id: str) -> str:
        """Return plain content."""
        return f"plain:{id}"

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        templates_resp = await client.post("/mcp", json=_rpc("resources/templates/list"), headers=_MCP_HEADERS)

    templates_template = templates_resp.json()["result"]["resourceTemplates"][0]

    assert "mimeType" not in templates_template


# ---------------------------------------------------------------------------
# Icons: version-gated emission on resources/list and resources/templates/list
# ---------------------------------------------------------------------------


def _register_resource_with_icon(registry: ResourceRegistry | MCPRouter) -> None:
    @registry.resource(
        "icon://{id}",
        name="IconResource",
        description="A resource with an icon",
        icons=[Icon(src="https://example.com/icon.png")],
    )
    async def get_icon_resource(id: str) -> str:
        """Return content for an icon-bearing resource."""
        return f"content:{id}"

    @registry.resource(
        "icon://static",
        name="StaticIconResource",
        description="A static resource with an icon",
        icons=[Icon(src="https://example.com/icon.png")],
    )
    async def get_static_icon_resource() -> str:
        """Return content for a static icon-bearing resource."""
        return "content"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_list_emits_icons_when_negotiated_version_supports_them() -> None:
    """Icons appear in resources/list resources at 2025-11-25."""
    mcp = MCPRouter()
    _register_resource_with_icon(mcp)

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    headers = {**_MCP_HEADERS, "MCP-Protocol-Version": "2025-11-25"}
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/list"), headers=headers)

    result = resp.json()["result"]
    assert result["resources"][0]["icons"] == [{"src": "https://example.com/icon.png"}]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("protocol_version", ["2025-06-18", "2025-03-26"])
async def test_resources_list_omits_icons_below_negotiated_version(protocol_version: str) -> None:
    """Icons are omitted from resources/list when negotiated version is below 2025-11-25."""
    mcp = MCPRouter()
    _register_resource_with_icon(mcp)

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    headers = {**_MCP_HEADERS, "MCP-Protocol-Version": protocol_version}
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/list"), headers=headers)

    result = resp.json()["result"]
    assert "icons" not in result["resources"][0]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_templates_list_emits_icons_when_negotiated_version_supports_them() -> None:
    """Icons appear in resources/templates/list at 2025-11-25."""
    mcp = MCPRouter()
    _register_resource_with_icon(mcp)

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    headers = {**_MCP_HEADERS, "MCP-Protocol-Version": "2025-11-25"}
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/templates/list"), headers=headers)

    result = resp.json()["result"]
    assert result["resourceTemplates"][0]["icons"] == [{"src": "https://example.com/icon.png"}]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("protocol_version", ["2025-06-18", "2025-03-26"])
async def test_resources_templates_list_omits_icons_below_negotiated_version(protocol_version: str) -> None:
    """Icons are omitted from resources/templates/list when negotiated version is below 2025-11-25."""
    mcp = MCPRouter()
    _register_resource_with_icon(mcp)

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    headers = {**_MCP_HEADERS, "MCP-Protocol-Version": protocol_version}
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/templates/list"), headers=headers)

    result = resp.json()["result"]
    assert "icons" not in result["resourceTemplates"][0]


@pytest.mark.unit
def test_shape_resource_omits_icons_when_protocol_version_is_none() -> None:
    """_shape_resource() omits icons when called with the default protocol_version=None.

    Mirrors MCPToolRegistry.list_tools(protocol_version=None) unit-level
    coverage for tools/list: exercises the gating helper directly rather
    than only through the HTTP layer.
    """
    resource = Resource(
        uri="icon://direct",
        name="IconResource",
        description="A resource with an icon",
        icons=[Icon(src="https://example.com/icon.png")],
    )

    shaped = _shape_resource(resource)

    assert "icons" not in shaped


@pytest.mark.unit
def test_shape_resource_template_omits_icons_when_protocol_version_is_none() -> None:
    """_shape_resource_template() omits icons when called with the default protocol_version=None."""
    template = ResourceTemplate(
        uri_template="icon://{id}",
        name="IconResource",
        description="A resource template with an icon",
        icons=[Icon(src="https://example.com/icon.png")],
    )

    shaped = _shape_resource_template(template)

    assert "icons" not in shaped


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_list_omits_icons_when_no_protocol_version_header_sent() -> None:
    """resources/list omits icons when the MCP-Protocol-Version header is absent entirely.

    Distinct from test_resources_list_omits_icons_below_negotiated_version,
    which always sends an explicit (pre-2025-11-25) header value; this
    exercises the default-negotiation path used when a client sends no
    header at all.
    """
    mcp = MCPRouter()
    _register_resource_with_icon(mcp)

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    headers = {k: v for k, v in _MCP_HEADERS.items() if k != "MCP-Protocol-Version"}
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/list"), headers=headers)

    result = resp.json()["result"]
    assert "icons" not in result["resources"][0]


@pytest.mark.unit
def test_resource_icon_with_disallowed_scheme_rejected_at_icon_construction() -> None:
    """Icon(src=...) rejects a non-HTTPS/data: src before it reaches the resource decorator."""
    registry = ResourceRegistry()

    with pytest.raises(ValidationError, match="not allowed"):

        @registry.resource(
            "bad-icon://{id}",
            name="BadIconResource",
            icons=[Icon(src="http://example.com/icon.png")],
        )
        async def get_bad_icon_resource(id: str) -> str:
            """Resource with a disallowed icon scheme."""
            return f"content:{id}"


@pytest.mark.unit
def test_resource_rejects_dict_icons() -> None:
    """A dict icons entry raises ValueError naming Icon."""
    registry = ResourceRegistry()

    with pytest.raises(ValueError, match="Icon"):

        @registry.resource("dict-icon://{id}", icons=[{"src": "https://example.com/icon.png"}])  # ty: ignore[invalid-argument-type]
        async def get_dict_icon_resource(id: str) -> str:
            """Resource with a dict icon."""
            return id


@pytest.mark.unit
@pytest.mark.parametrize(
    "uri_template",
    [
        "x://{+path}",
        "x://{#frag}",
        "x://{?q}",
        "x://{a,b}",
        "x://{path*}",
        "x://{a:3}",
        "x://{}",
        "x://{id",
        "x://id}",
    ],
)
def test_resource_unsupported_uri_template_rejected_at_registration(uri_template: str) -> None:
    """Templates with anything but simple {name} placeholders raise ValueError and register nothing."""
    registry = ResourceRegistry()

    with pytest.raises(ValueError, match="simple") as exc_info:

        @registry.resource(uri_template, name="Bad")
        async def get_bad() -> str:
            """Resource with an unsupported template."""
            return "content"

    assert uri_template in str(exc_info.value)
    assert registry._has_resources() is False


@pytest.mark.unit
def test_mcp_router_resource_unsupported_uri_template_raises_value_error() -> None:
    """MCPRouter.resource() surfaces the ValueError for an unsupported template."""
    mcp = MCPRouter()

    with pytest.raises(ValueError, match=r"x://\{\+path\}"):

        @mcp.resource("x://{+path}", name="Bad")
        async def get_bad() -> str:
            """Resource with an unsupported template."""
            return "content"


@pytest.mark.unit
def test_resource_multiple_simple_placeholders_register_and_list() -> None:
    """A template with several simple placeholders still registers and lists both params."""
    registry = ResourceRegistry()

    @registry.resource("x://{a}/{b}", name="Pair")
    async def get_pair(a: str, b: str) -> str:
        """Resource with two placeholders."""
        return f"{a}{b}"

    templates = registry.list_templates()

    assert [t.uri_template for t in templates] == ["x://{a}/{b}"]
    assert registry._handlers[0].param_names == ["a", "b"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_and_templates_split_static_templated_and_provider() -> None:
    """Templated handlers appear only in list_templates; static and provider items only in list_resources."""
    registry = ResourceRegistry()

    @registry.resource("a://static", name="Static")
    async def get_static() -> str:
        """Return static content."""
        return "static"

    @registry.resource("a://{id}/data", name="Templated")
    async def get_templated(id: str) -> str:
        """Return templated content."""
        return id

    class _StubProvider(ResourceProvider):
        async def list_resources(self) -> list[Resource]:
            return [
                Resource(uri="p://one", name="ProviderOne", description="Provider item", mime_type=None, icons=None)
            ]

        async def read_resource(self, uri: str) -> ResourceContents:
            return ResourceContents(uri=uri, text="p")

        def subscribe(self, uri: str) -> bool:
            return False

        def unsubscribe(self, uri: str) -> bool:
            return False

    registry.register_provider("p://", provider=_StubProvider())

    uris = [r.uri for r in await registry.list_resources()]
    template_uris = [t.uri_template for t in registry.list_templates()]

    assert not any("{" in u for u in uris)
    assert sorted(uris) == ["a://static", "p://one"]
    assert template_uris == ["a://{id}/data"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_list_wire_excludes_templated_uris_from_resources() -> None:
    """resources/list keeps templated URIs out of resources; templates/list omits static URIs."""
    mcp = MCPRouter()

    @mcp.resource("a://static", name="Static")
    async def get_static() -> str:
        """Return static content."""
        return "static"

    @mcp.resource("a://{id}/data", name="Templated")
    async def get_templated(id: str) -> str:
        """Return templated content."""
        return id

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        listed = await client.post("/mcp", json=_rpc("resources/list"), headers=_MCP_HEADERS)
        templates = await client.post("/mcp", json=_rpc("resources/templates/list"), headers=_MCP_HEADERS)

    result = listed.json()["result"]
    assert [r["uri"] for r in result["resources"]] == ["a://static"]
    assert "resourceTemplates" not in result
    assert [t["uriTemplate"] for t in templates.json()["result"]["resourceTemplates"]] == ["a://{id}/data"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_read_unknown_uri_includes_uri_in_error_data() -> None:
    """Unknown resource URI returns -32602 with the URI in error data."""
    mcp = MCPRouter()

    @mcp.resource("known://{id}", name="Known", description="Known resource")
    async def get_known(id: str) -> str:
        """Return known content."""
        return f"known:{id}"

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_rpc("resources/read", {"uri": "unknown://missing"}),
            headers=_MCP_HEADERS,
        )

    error = resp.json()["error"]
    assert error["code"] == -32602
    assert error["data"] == {"uri": "unknown://missing"}


# ---------------------------------------------------------------------------
# URI template segment rule, URI length cap, and sanitized failures
# ---------------------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("template", ["x://{a}-{b}", "x://{a}{b}", "db://{host}:{port}/x", "d://{y}-{m}-{d}"])
def test_register_resource_rejects_two_placeholders_in_one_segment(template: str) -> None:
    registry = ResourceRegistry()

    async def handler(**kwargs: str) -> str:
        return "x"

    with pytest.raises(ValueError, match="at most one placeholder per path segment") as exc_info:
        registry.resource(template)(handler)

    assert repr(template) in str(exc_info.value)


@pytest.mark.unit
@pytest.mark.parametrize("template", ["x://{a}/{b}/{c}", "x://pre{a}suf/{b}"])
def test_register_resource_accepts_one_placeholder_per_segment(template: str) -> None:
    registry = ResourceRegistry()

    async def handler(**kwargs: str) -> str:
        return "x"

    registry.resource(template)(handler)

    assert registry._has_resources()


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("uri", ["a://" + "/" * 2040 + "\n", "a://" + "b/" * 1020 + "\n"])
async def test_read_resource_under_cap_adversarial_uri_is_fast(uri: str) -> None:
    registry = ResourceRegistry()

    @registry.resource("a://{x}/{y}/{z}")
    async def handler(x: str, y: str, z: str) -> str:
        return "ok"

    start = time.perf_counter()
    try:
        await registry.read_resource(uri)
    except MCPError as e:
        assert e.code == -32602
    elapsed = time.perf_counter() - start

    assert elapsed < 1


@pytest.mark.unit
def test_compile_uri_template_uses_bounded_class_without_dot_plus() -> None:
    _, pattern = _compile_uri_template("a://{x}/{y}")

    assert "[^/\\n]+" in pattern.pattern
    assert ".+" not in pattern.pattern
    assert pattern.fullmatch("a://b\n/c") is None


@pytest.mark.unit
@pytest.mark.parametrize("template", ["a://{x}/{x}", "a://{1abc}"])
def test_compile_uri_template_invalid_or_duplicate_name_raises_value_error(template: str) -> None:
    with pytest.raises(ValueError, match="placeholder name"):
        _compile_uri_template(template)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_dotdot_matches_single_placeholder() -> None:
    registry = ResourceRegistry()

    @registry.resource("docs://{slug}")
    async def handler(slug: str) -> str:
        return slug

    contents = await registry.read_resource("docs://..")

    assert contents.text == ".."


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_accepts_uri_at_cap_and_rejects_above() -> None:
    registry = ResourceRegistry()
    calls: list[str] = []

    @registry.resource("a://{x}")
    async def handler(x: str) -> str:
        calls.append(x)
        return "ok"

    await registry.read_resource("a://" + "b" * (2048 - 4))
    assert len(calls) == 1

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("a://" + "b" * (2049 - 4))

    assert exc_info.value.code == -32602
    assert len(calls) == 1


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_read_oversized_uri_rejected_without_echo() -> None:
    mcp = MCPRouter()

    @mcp.resource("a://{x}")
    async def handler(x: str) -> str:
        return "ok"

    uri = "a://" + "Z" * 20000
    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/read", {"uri": uri}), headers=_MCP_HEADERS)

    error = resp.json()["error"]
    assert error["code"] == -32602
    assert "data" not in error
    assert "ZZZZZZZZ" not in resp.text


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_traversal_value_does_not_match_single_placeholder() -> None:
    registry = ResourceRegistry()
    calls: list[str] = []

    @registry.resource("docs://{slug}")
    async def handler(slug: str) -> str:
        calls.append(slug)
        return "ok"

    @registry.resource("x://{a}/{b}")
    async def pair(a: str, b: str) -> str:
        return f"{a}|{b}"

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("docs://../../etc/passwd")
    contents = await registry.read_resource("x://foo/bar")

    assert exc_info.value.code == -32602
    assert calls == []
    assert contents.text == "foo|bar"


_SECRET_ERROR = "connect to postgres://admin:hunter2@10.0.0.5/db failed"


class _FailingProvider(ResourceProvider):
    async def list_resources(self) -> list[Resource]:
        raise RuntimeError(_SECRET_ERROR)

    async def read_resource(self, uri: str) -> ResourceContents:
        raise RuntimeError(_SECRET_ERROR)

    def subscribe(self, uri: str) -> bool:
        return False

    def unsubscribe(self, uri: str) -> bool:
        return False


def _handler_failing_router() -> MCPRouter:
    mcp = MCPRouter()

    @mcp.resource("fail://{id}")
    async def handler(id: str) -> str:
        raise RuntimeError(_SECRET_ERROR)

    return mcp


def _provider_failing_router() -> MCPRouter:
    mcp = MCPRouter()
    mcp.register_provider("prov://", provider=_FailingProvider())
    return mcp


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("factory", "method", "params", "message"),
    [
        (_handler_failing_router, "resources/read", {"uri": "fail://1"}, "Resource handler failed"),
        (_provider_failing_router, "resources/read", {"uri": "prov://1"}, "Resource read failed"),
        (_provider_failing_router, "resources/list", None, "Provider list_resources failed"),
    ],
)
async def test_resource_failure_hides_exception_text_and_logs_traceback(
    factory: Callable[[], MCPRouter],
    method: str,
    params: dict | None,
    message: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = mount_mcp(factory())
    transport = httpx2.ASGITransport(app=app)
    with caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.resources"):
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/mcp", json=_rpc(method, params), headers=_MCP_HEADERS)

    assert resp.json()["error"]["message"] == message
    assert "hunter2" not in resp.text
    records = [r for r in caplog.records if r.name == "fastapi_mcp_router.resources" and r.exc_info]
    assert records
    assert "fail://1" not in caplog.text
    assert "prov://1" not in caplog.text


@pytest.mark.unit
@pytest.mark.asyncio
async def test_resource_failure_chains_original_exception() -> None:
    registry = _handler_failing_router()._resource_registry

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("fail://1")

    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert str(exc_info.value.__cause__) == _SECRET_ERROR


class _ListToolErrorProvider(ResourceProvider):
    def __init__(self, error: ToolError) -> None:
        self.error = error

    async def list_resources(self) -> list[Resource]:
        raise self.error

    async def read_resource(self, uri: str) -> ResourceContents:
        raise self.error

    def subscribe(self, uri: str) -> bool:
        return False

    def unsubscribe(self, uri: str) -> bool:
        return False


@pytest.mark.integration
@pytest.mark.asyncio
async def test_list_resources_provider_tool_error_returns_internal_error_with_details() -> None:
    mcp = MCPRouter()
    mcp.register_provider("prov://", provider=_ListToolErrorProvider(ToolError("nope", details={"tenant": "acme"})))
    transport = httpx2.ASGITransport(app=mount_mcp(mcp))

    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/list", None), headers=_MCP_HEADERS)

    error = resp.json()["error"]
    assert error["code"] == -32603
    assert error["message"] == "nope"
    assert error["data"] == {"details": {"tenant": "acme"}}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "blob"),
    [(None, None), ("hello", "aGVsbG8=")],
    ids=["neither", "both"],
)
def test_resource_contents_requires_exactly_one_of_text_or_blob(text: str | None, blob: str | None) -> None:
    """ResourceContents rejects neither or both of text and blob at construction."""
    with pytest.raises(ValueError, match="exactly one of text or blob"):
        ResourceContents(uri="prov://x", text=text, blob=blob)


@pytest.mark.unit
@pytest.mark.parametrize(("text", "blob"), [("", None), (None, "")], ids=["empty_text", "empty_blob"])
def test_resource_contents_accepts_empty_string_content(text: str | None, blob: str | None) -> None:
    """An empty string counts as set, so empty resources stay valid."""
    contents = ResourceContents(uri="prov://x", text=text, blob=blob)

    assert (contents.text, contents.blob) == (text, blob)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_provider_tool_error_chains_original() -> None:
    boom = ToolError("nope", details={"tenant": "acme"})
    registry = ResourceRegistry()
    registry.register_provider("prov://", provider=_ListToolErrorProvider(boom))

    with pytest.raises(MCPError) as exc_info:
        await registry.list_resources()

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "nope"
    assert exc_info.value.data == {"details": {"tenant": "acme"}}
    assert exc_info.value.__cause__ is boom


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("phase", ["dependency", "handler", "teardown"])
async def test_read_resource_tool_error_maps_to_internal_error_in_every_phase(phase: str) -> None:
    """A ToolError in any phase becomes -32603 carrying its message, chained from it, with no data."""
    registry = ResourceRegistry()
    boom = ToolError("tenant disabled")

    def denied() -> str:
        """Dependency that raises a ToolError."""
        if phase == "dependency":
            raise boom
        return "svc"

    async def torn_down() -> AsyncIterator[str]:
        """Yield a value, then raise a ToolError on teardown when requested."""
        yield denied()
        if phase == "teardown":
            raise boom

    @registry.resource("tool://{id}", name="Tool", description="Tool error resource")
    async def get_item(id: str, svc: Annotated[str, Depends(torn_down)]) -> str:
        """Return the item."""
        if phase == "handler":
            raise boom
        return f"{svc}:{id}"

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("tool://1")

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "tenant disabled"
    assert exc_info.value.__cause__ is boom
    assert exc_info.value.data is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_tool_error_details_become_data_details() -> None:
    """ToolError details are carried as data.details, including an empty dict."""
    registry = ResourceRegistry()

    @registry.resource("det://{id}", name="Det", description="Details resource")
    async def get_item(id: str) -> str:
        """Fail with details."""
        if id == "empty":
            raise ToolError("no rows", details={})
        raise ToolError("denied", details={"tenant": "acme", "limit": 3})

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("det://1")
    with pytest.raises(MCPError) as empty_info:
        await registry.read_resource("det://empty")

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "denied"
    assert exc_info.value.data == {"details": {"tenant": "acme", "limit": 3}}
    assert empty_info.value.data == {"details": {}}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_tool_error_details_are_converted_to_json_values() -> None:
    """Non-JSON details such as a datetime become their JSON form."""
    registry = ResourceRegistry()

    @registry.resource("det://{id}", name="Det", description="Details resource")
    async def get_item(id: str) -> str:
        """Fail with a datetime detail."""
        raise ToolError("expired", details={"at": datetime(2024, 1, 2, 3, 4, 5)})

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("det://1")

    assert exc_info.value.data == {"details": {"at": "2024-01-02T03:04:05"}}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_unserializable_tool_error_details_are_dropped_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Details that cannot be converted keep code and message, drop data, and log one ERROR naming the type."""
    registry = ResourceRegistry()

    @registry.resource("det://{id}", name="Det", description="Details resource")
    async def get_item(id: str) -> str:
        """Fail with unserializable details."""
        raise ToolError("denied", details={"obj": object()})

    with caplog.at_level(logging.ERROR, logger="fastapi_mcp_router.injection"), pytest.raises(MCPError) as exc_info:
        await registry.read_resource("det://1")

    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert exc_info.value.code == -32603
    assert exc_info.value.message == "denied"
    assert exc_info.value.data is None
    assert len(errors) == 1
    assert "PydanticSerializationError" in errors[0].getMessage()
    assert "object object at" not in caplog.text


class _ToolErrorProvider(ResourceProvider):
    async def list_resources(self) -> list[Resource]:
        return []

    async def read_resource(self, uri: str) -> ResourceContents:
        raise ToolError("provider denied", details={"tenant": "acme"})

    def subscribe(self, uri: str) -> bool:
        return False

    def unsubscribe(self, uri: str) -> bool:
        return False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_provider_tool_error_maps_to_internal_error_with_details() -> None:
    """A provider ToolError becomes -32603 with its message and details, chained from it."""
    registry = ResourceRegistry()
    registry.register_provider("prov://", provider=_ToolErrorProvider())

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("prov://1")

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "provider denied"
    assert exc_info.value.data == {"details": {"tenant": "acme"}}
    assert isinstance(exc_info.value.__cause__, ToolError)


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_provider_tool_error_logs_provider_label(caplog: pytest.LogCaptureFixture) -> None:
    """A provider ToolError logs a warning labelled as coming from the resource provider."""
    registry = ResourceRegistry()
    registry.register_provider("prov://", provider=_ToolErrorProvider())

    with caplog.at_level(logging.WARNING, logger="fastapi_mcp_router.injection"), pytest.raises(MCPError):
        await registry.read_resource("prov://1")

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "from resource provider mapped" in warnings[0].getMessage()
    assert "acme" not in caplog.text


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_dependency_teardown_failure_returns_internal_error() -> None:
    """An exception raised while a generator dependency tears down maps to -32603."""
    registry = ResourceRegistry()

    async def broken_teardown() -> AsyncIterator[str]:
        """Yield a value, then fail during teardown."""
        yield "value"
        raise RuntimeError("teardown boom")

    @registry.resource("td://{id}", name="Td", description="Teardown resource")
    async def get_item(id: str, svc: Annotated[str, Depends(broken_teardown)]) -> str:
        """Return the item."""
        return f"{svc}:{id}"

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("td://1")

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Resource handler failed"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_rejects_non_request_with_dependencies() -> None:
    """A handler with Depends fails with -32603 when the request is not a Starlette Request."""
    registry = ResourceRegistry()

    def dep() -> str:
        """Return a value."""
        return "value"

    @registry.resource("dep://{id}", name="Dep", description="Dep resource")
    async def get_item(id: str, v: Annotated[str, Depends(dep)]) -> str:
        """Return the item."""
        return v

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("dep://1", request=cast(Request, object()))

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Dependency failed"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_passes_background_tasks_to_dependency() -> None:
    """The BackgroundTasks given to read_resource is the object a dependency receives."""
    registry = ResourceRegistry()
    received: list[object] = []

    def dep(tasks: BackgroundTasks) -> str:
        """Record the injected tasks object."""
        received.append(tasks)
        return "ok"

    @registry.resource("bg://{id}", name="Bg", description="Bg resource")
    async def get_item(id: str, v: Annotated[str, Depends(dep)]) -> str:
        """Return the item."""
        return v

    tasks = BackgroundTasks()
    scope = {"type": "http", "method": "POST", "path": "/mcp", "headers": [], "query_string": b""}
    await registry.read_resource("bg://1", request=Request(scope), background_tasks=tasks)

    assert received == [tasks]
    assert received[0] is tasks


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_handler_request_parameter_is_not_injected() -> None:
    """A Request parameter on a resource handler keeps its default; only dependencies get the request."""
    registry = ResourceRegistry()
    seen: list[Request | None] = []

    @registry.resource("req://{id}", name="Req", description="Req resource")
    async def get_item(id: str, request: Request | None = None) -> str:
        """Record the request parameter."""
        seen.append(request)
        return id

    scope = {"type": "http", "method": "POST", "path": "/mcp", "headers": [], "query_string": b""}
    await registry.read_resource("req://1", request=Request(scope))

    assert seen == [None]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(("with_depends", "expected_calls"), [(True, 1), (False, 0)])
async def test_resources_read_http_solves_dependencies_only_with_depends(
    monkeypatch: pytest.MonkeyPatch, with_depends: bool, expected_calls: int
) -> None:
    """resources/read runs the FastAPI solver once for a Depends handler and never otherwise."""
    from fastapi_mcp_router import injection

    paths: list[str] = []
    real_solve = injection.solve_dependencies

    async def spy(*args: object, **kwargs: object) -> object:
        paths.append(cast(Request, kwargs["request"]).url.path)
        return await cast(Callable[..., Awaitable[object]], real_solve)(*args, **kwargs)

    monkeypatch.setattr(injection, "solve_dependencies", spy)
    mcp = MCPRouter()

    def dep() -> str:
        """Return a value."""
        return "v"

    if with_depends:

        @mcp.resource("spy://{id}", name="Spy", description="Spy resource")
        async def with_dep(id: str, v: Annotated[str, Depends(dep)]) -> str:
            """Return the item."""
            return f"{v}:{id}"

    else:

        @mcp.resource("spy://{id}", name="Spy", description="Spy resource")
        async def without_dep(id: str) -> str:
            """Return the item."""
            return id

    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/read", {"uri": "spy://1"}), headers=_MCP_HEADERS)

    assert "result" in resp.json()
    assert len(paths) == expected_calls
    assert paths == ["/mcp"] * expected_calls


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2025-06-18", "2026-07-28"])
async def test_resources_read_http_tool_error_carries_message_and_details(version: str) -> None:
    """A ToolError over resources/read reaches the client as -32603 with its message and data.details."""
    mcp = MCPRouter()

    def denied() -> str:
        """Dependency that raises a ToolError."""
        raise ToolError("tenant disabled", details={"tenant": "acme"})

    @mcp.resource("tool://{id}", name="Tool", description="Tool error resource")
    async def get_item(id: str, svc: Annotated[str, Depends(denied)]) -> str:
        """Return the item."""
        return svc

    params: dict[str, object] = {"uri": "tool://1"}
    headers = {"MCP-Protocol-Version": version, "X-API-Key": "test-key"}
    if version == "2026-07-28":
        params["_meta"] = {
            "io.modelcontextprotocol/protocolVersion": version,
            "io.modelcontextprotocol/clientCapabilities": {},
        }
        headers["Mcp-Method"] = "resources/read"
        headers["Mcp-Name"] = "tool://1"
    app = mount_mcp(mcp)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post("/mcp", json=_rpc("resources/read", params), headers=headers)

    error = resp.json()["error"]
    assert error["code"] == -32603
    assert error["message"] == "tenant disabled"
    assert error["data"] == {"details": {"tenant": "acme"}}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_handler_error_swallowed_by_yield_dependency_is_internal_error() -> None:
    """A yield dependency that swallows the handler's exception still yields -32603."""
    registry = ResourceRegistry()
    swallowed: list[str] = []

    async def swallowing():
        try:
            yield "conn"
        except RuntimeError as e:
            swallowed.append(str(e))

    @registry.resource("conn://{id}", name="Conn", description="Conn resource")
    async def get_item(id: str, conn: Annotated[str, Depends(swallowing)]) -> str:
        """Fail."""
        raise RuntimeError("boom")

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("conn://1")

    assert exc_info.value.code == -32603
    assert exc_info.value.message == "Resource handler failed"
    assert swallowed == ["boom"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_skips_entries_that_raise_os_error(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """One entry whose resolution raises OSError is skipped instead of aborting the listing."""
    (tmp_path / "good.md").write_text("ok")
    (tmp_path / "bad.md").write_text("no")
    real_resolve = Path.resolve

    def fake_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "bad.md":
            raise PermissionError(errno.EACCES, "denied")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", fake_resolve)

    resources = await FileResourceProvider(root_path=tmp_path).list_resources()

    assert {r.uri for r in resources} == {"file:///good.md"}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_list_resources_skips_directories_and_disallowed_extensions_without_resolving(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Entries with a disallowed suffix are skipped before any path resolution."""
    (tmp_path / "a.md").write_text("ok")
    (tmp_path / "sub").mkdir()
    (tmp_path / "x.env").write_text("k")
    resolved: list[str] = []
    real_resolve = Path.resolve

    def spy_resolve(self: Path, strict: bool = False) -> Path:
        resolved.append(self.name)
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", spy_resolve)

    await FileResourceProvider(root_path=tmp_path).list_resources()

    assert "sub" not in resolved
    assert "x.env" not in resolved


@pytest.mark.unit
def test_register_provider_rejects_sync_list_resources() -> None:
    """A provider whose list_resources is not async is rejected at registration."""

    class _SyncProvider(ResourceProvider):
        def list_resources(self) -> list[Resource]:  # ty: ignore[incompatible-method-override]
            return []

        async def read_resource(self, uri: str) -> ResourceContents:
            return ResourceContents(uri=uri, text="")

        def subscribe(self, uri: str) -> bool:
            return False

        def unsubscribe(self, uri: str) -> bool:
            return False

    with pytest.raises(TypeError, match="must be async"):
        ResourceRegistry().register_provider("sync://", provider=_SyncProvider())
    with pytest.raises(TypeError, match="must be async"):
        MCPRouter().register_provider("sync://", provider=_SyncProvider())


@pytest.mark.unit
@pytest.mark.parametrize("prefix", ["file:///data", "mem://", ""])
def test_register_provider_rejects_file_provider_under_other_prefix(tmp_path, prefix: str) -> None:
    """A FileResourceProvider under a prefix that cannot route its file:/// URIs raises ValueError."""
    registry = ResourceRegistry()

    with pytest.raises(ValueError, match="FileResourceProvider must be registered under"):
        registry.register_provider(prefix, provider=FileResourceProvider(root_path=tmp_path))


@pytest.mark.unit
@pytest.mark.parametrize("prefix", ["file://", "file:///"])
def test_register_provider_accepts_file_provider_under_file_prefix(tmp_path, prefix: str) -> None:
    """A FileResourceProvider registers under file:// and file:///."""
    registry = ResourceRegistry()

    registry.register_provider(prefix, provider=FileResourceProvider(root_path=tmp_path))

    assert registry._has_resources()


@pytest.mark.unit
@pytest.mark.parametrize("name", ["ResourceProvider", "FileResourceProvider", "Resource", "ResourceContents"])
def test_package_exports_resource_provider_types(name: str) -> None:
    import fastapi_mcp_router
    from fastapi_mcp_router import resources

    assert name in fastapi_mcp_router.__all__
    assert getattr(fastapi_mcp_router, name) is getattr(resources, name)


@pytest.mark.unit
def test_register_resource_duplicate_template_raises() -> None:
    """A second handler on an identical uri_template raises and leaves the first stored."""
    registry = ResourceRegistry()

    @registry.resource("dup://{key}", name="First")
    async def first(key: str) -> str:
        """First handler."""
        return key

    with pytest.raises(ValueError, match=r"dup://\{key\}"):

        @registry.resource("dup://{key}", name="Second")
        async def second(key: str) -> str:
            """Second handler."""
            return key

    assert [h.handler for h in registry._handlers] == [first]


@pytest.mark.unit
def test_resource_decorator_without_parentheses_raises_type_error() -> None:
    """Using @registry.resource on a function without calling it raises TypeError at once."""
    registry = ResourceRegistry()

    async def handler() -> str:
        """Handler."""
        return "x"

    with pytest.raises(TypeError, match=r"@resource\('scheme://\{param\}'\)"):
        registry.resource(handler)  # ty: ignore[invalid-argument-type]

    assert registry._has_resources() is False


@pytest.mark.unit
def test_register_resource_placeholder_without_parameter_raises() -> None:
    """A placeholder naming no handler parameter raises, naming both the placeholder and the parameter."""
    registry = ResourceRegistry()

    with pytest.raises(ValueError, match="'key'") as exc_info:

        @registry.resource("cfg://{key}", name="Cfg")
        async def get_cfg(name: str) -> str:
            """Handler."""
            return name

    assert "'name'" in str(exc_info.value)
    assert registry._has_resources() is False


@pytest.mark.unit
def test_register_resource_required_parameter_not_in_template_raises() -> None:
    """A required parameter that is no placeholder and has no Depends marker raises."""
    registry = ResourceRegistry()

    with pytest.raises(ValueError, match="'extra'"):

        @registry.resource("cfg://{key}", name="Cfg")
        async def get_cfg(key: str, extra: str) -> str:
            """Handler."""
            return key

    assert registry._has_resources() is False


@pytest.mark.unit
def test_register_resource_required_request_parameter_raises() -> None:
    """A required Request parameter raises and the message points at dependencies."""
    registry = ResourceRegistry()

    with pytest.raises(ValueError, match="dependency") as exc_info:

        @registry.resource("cfg://{key}", name="Cfg")
        async def get_cfg(key: str, request: Request) -> str:
            """Handler."""
            return key

    assert "'request'" in str(exc_info.value)
    assert registry._has_resources() is False


@pytest.mark.unit
def test_register_resource_positional_only_placeholder_raises() -> None:
    """A placeholder matching a positional-only parameter raises."""
    registry = ResourceRegistry()

    with pytest.raises(ValueError, match="'key'"):

        @registry.resource("cfg://{key}", name="Cfg")
        async def get_cfg(key: str, /) -> str:
            """Handler."""
            return key

    assert registry._has_resources() is False


async def _pos_only_with_kwargs(id: str, /, **kw: str) -> str:
    """Handler."""
    return id


async def _pos_only_default_with_kwargs(id: str | None = None, /, **kw: str) -> str:
    """Handler."""
    return str(id)


async def _var_positional_with_kwargs(*id: str, **kw: str) -> str:
    """Handler."""
    return "".join(id)


async def _var_keyword_only(**id: str) -> str:
    """Handler."""
    return str(id)


@pytest.mark.unit
@pytest.mark.parametrize(
    "handler",
    [_pos_only_with_kwargs, _pos_only_default_with_kwargs, _var_positional_with_kwargs, _var_keyword_only],
)
def test_register_resource_positional_only_placeholder_with_kwargs_raises(handler: Callable) -> None:
    """A placeholder naming a non-keyword-capable parameter raises even when the handler has **kwargs."""
    registry = ResourceRegistry()

    with pytest.raises(ValueError, match="'id'"):
        registry.resource("a://{id}", name="A")(handler)

    assert registry._has_resources() is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_register_resource_accepts_kwargs_default_and_depends_extras() -> None:
    """A **kwargs handler, a defaulted extra parameter and a Depends extra parameter register."""
    registry = ResourceRegistry()

    def get_user() -> str:
        """Return a user."""
        return "alice"

    @registry.resource("kw://{key}", name="Kw")
    async def with_kwargs(**kwargs: str) -> str:
        """Handler."""
        return kwargs["key"]

    @registry.resource("df://{key}", name="Df")
    async def with_default(key: str, flag: bool = False) -> str:
        """Handler."""
        return f"{key}{flag}"

    @registry.resource("dp://{key}", name="Dp")
    async def with_depends(key: str, user: Annotated[str, Depends(get_user)]) -> str:
        """Handler."""
        return f"{key}{user}"

    assert len(registry._handlers) == 3
    contents = await registry.read_resource("dp://k")
    assert contents.text == "kalice"


@pytest.mark.unit
def test_register_resource_duplicate_template_with_renamed_placeholder_raises() -> None:
    """Templates that differ only in placeholder names are duplicates: the second would be shadowed."""
    registry = ResourceRegistry()

    @registry.resource("docs://{a}", name="First")
    async def first(a: str) -> str:
        """First handler."""
        return a

    with pytest.raises(ValueError, match=r"docs://\{b\}"):

        @registry.resource("docs://{b}", name="Second")
        async def second(b: str) -> str:
            """Second handler."""
            return b

    assert [h.handler for h in registry._handlers] == [first]


@pytest.mark.unit
def test_register_provider_duplicate_uri_prefix_raises() -> None:
    """A second provider under an already-registered uri_prefix raises and leaves the first stored."""
    registry = ResourceRegistry()
    first = FileResourceProvider("/tmp")
    registry.register_provider("file:///", provider=first)

    with pytest.raises(ValueError, match="file:///"):
        registry.register_provider("file:///", provider=FileResourceProvider("/var"))

    assert [provider for _, provider in registry._providers] == [first]


@pytest.mark.unit
def test_resource_rejects_positional_name() -> None:
    """A positional name after uri_template raises TypeError."""
    registry = ResourceRegistry()

    with pytest.raises(TypeError):
        registry.resource("a://x", "Name")  # ty: ignore[too-many-positional-arguments]


@pytest.mark.unit
def test_register_provider_rejects_positional_provider() -> None:
    """A positional provider after uri_prefix raises TypeError."""
    registry = ResourceRegistry()

    with pytest.raises(TypeError):
        registry.register_provider("p://", FileResourceProvider("/tmp"))  # ty: ignore[missing-argument, too-many-positional-arguments]


@pytest.mark.unit
@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
async def test_read_resource_tool_error_non_finite_details_are_dropped(bad: float) -> None:
    """NaN and infinity in details are dropped so the JSON-RPC error stays renderable."""
    registry = ResourceRegistry()

    @registry.resource("nan://{id}", name="Nan", description="Non-finite details")
    async def get_item(id: str) -> str:
        """Fail with non-finite details."""
        raise ToolError("denied", details={"v": bad})

    with pytest.raises(MCPError) as exc_info:
        await registry.read_resource("nan://1")

    assert exc_info.value.data is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_read_resource_tool_error_logs_warning_without_message_or_details(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A ToolError mapped to -32603 logs a warning naming only the type."""
    registry = ResourceRegistry()

    @registry.resource("warn://{id}", name="Warn", description="Warns")
    async def get_item(id: str) -> str:
        """Fail with a ToolError."""
        raise ToolError("private-message", details={"k": "private-detail"})

    with caplog.at_level(logging.WARNING, logger="fastapi_mcp_router.injection"), pytest.raises(MCPError):
        await registry.read_resource("warn://1")

    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "ToolError" in warnings[0].getMessage()
    assert "from resource mapped" in warnings[0].getMessage()
    assert "private" not in caplog.text
