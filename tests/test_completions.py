"""Tests for completion/complete MCP method dispatch.

Covers AC-60, AC-61, AC-62, AC-92, EC-26:
AC-60: completion/complete returns suggestion list (max 100)
AC-61: Completions work for both prompt and resource ref types
AC-62: Empty result when no completions available
AC-92: completion/complete with no matches returns values=[], hasMore=False
EC-26: No completion handler registered -> MCPError -32601
"""

import httpx2
import pytest
from fastapi import FastAPI

from fastapi_mcp_router import MCPRouter, ToolError
from tests.conftest import mount_mcp

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_HEADERS = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_app(completion_handler=None) -> FastAPI:
    """Create a minimal FastAPI app with optional completion_handler.

    Args:
        completion_handler: Async callable for completion/complete requests.
            If None, the router has no completion support.

    Returns:
        FastAPI app with MCP router mounted at /mcp.
    """
    return mount_mcp(MCPRouter(completion_handler=completion_handler))


def _completion_request(
    ref: dict[str, object],
    argument: dict[str, object],
    request_id: int = 1,
) -> dict[str, object]:
    """Build a JSON-RPC 2.0 completion/complete request body.

    Args:
        ref: Reference dict with "type" and "name" keys.
        argument: Argument dict with "name" and "value" keys.
        request_id: JSON-RPC request identifier.

    Returns:
        JSON-RPC 2.0 request dict for completion/complete.
    """
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "completion/complete",
        "params": {"ref": ref, "argument": argument},
    }


# ---------------------------------------------------------------------------
# AC-60: completion/complete returns suggestion list (max 100)
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_completion_complete_returns_values() -> None:
    """AC-60: completion/complete returns the values list from the handler."""
    expected_values = ["apple", "banana", "cherry", "date", "elderberry"]

    async def handler(ref: dict, argument: dict) -> dict:
        """Return 5 fixed completion values."""
        return {"values": expected_values, "total": 5, "hasMore": False}

    app = _make_app(completion_handler=handler)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_completion_request(
                ref={"type": "ref/prompt", "name": "my_prompt"},
                argument={"name": "fruit", "value": "a"},
            ),
            headers=_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body, f"Expected result, got: {body}"
    completion = body["result"]["completion"]
    assert completion["values"] == expected_values
    assert len(completion["values"]) == 5


@pytest.mark.integration
@pytest.mark.asyncio
async def test_completion_complete_caps_values_at_100() -> None:
    """AC-60: Handler returning 150 values is capped to exactly 100."""
    all_values = [f"item_{i}" for i in range(150)]

    async def handler(ref: dict, argument: dict) -> dict:
        """Return 150 completion values."""
        return {"values": all_values, "total": 150, "hasMore": True}

    app = _make_app(completion_handler=handler)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_completion_request(
                ref={"type": "ref/prompt", "name": "my_prompt"},
                argument={"name": "item", "value": "item_"},
            ),
            headers=_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body, f"Expected result, got: {body}"
    completion = body["result"]["completion"]
    assert len(completion["values"]) == 100
    assert completion["values"] == all_values[:100]


# ---------------------------------------------------------------------------
# AC-61: Completions work for both prompt and resource ref types
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_completion_complete_with_resource_ref() -> None:
    """AC-61: completion/complete works with ref.type = ref/resource."""
    received_refs: list[dict] = []

    async def handler(ref: dict, argument: dict) -> dict:
        """Capture ref and return fixed values."""
        received_refs.append(ref)
        return {"values": ["res_a", "res_b"], "total": 2, "hasMore": False}

    app = _make_app(completion_handler=handler)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_completion_request(
                ref={"type": "ref/resource", "uri": "file:///data/"},
                argument={"name": "path", "value": "file:///"},
            ),
            headers=_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body, f"Expected result, got: {body}"
    assert body["result"]["completion"]["values"] == ["res_a", "res_b"]
    assert len(received_refs) == 1
    assert received_refs[0]["type"] == "ref/resource"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_completion_complete_handler_receives_correct_ref_and_argument() -> None:
    """AC-61: Handler receives the exact ref and argument sent in the request."""
    captured: list[tuple[dict, dict]] = []

    async def handler(ref: dict, argument: dict) -> dict:
        """Capture ref and argument for assertion."""
        captured.append((ref, argument))
        return {"values": [], "total": 0, "hasMore": False}

    app = _make_app(completion_handler=handler)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        await client.post(
            "/mcp",
            json=_completion_request(
                ref={"type": "ref/prompt", "name": "code_review"},
                argument={"name": "language", "value": "py"},
            ),
            headers=_HEADERS,
        )

    assert len(captured) == 1
    received_ref, received_argument = captured[0]
    assert received_ref == {"type": "ref/prompt", "name": "code_review"}
    assert received_argument == {"name": "language", "value": "py"}


# ---------------------------------------------------------------------------
# AC-62 / AC-92: Empty result when no completions available
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_completion_complete_empty_values() -> None:
    """AC-62/AC-92: Handler returning empty values yields values=[], hasMore=False."""

    async def handler(ref: dict, argument: dict) -> dict:
        """Return empty completion result."""
        return {"values": [], "total": 0, "hasMore": False}

    app = _make_app(completion_handler=handler)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_completion_request(
                ref={"type": "ref/prompt", "name": "my_prompt"},
                argument={"name": "q", "value": "zzz"},
            ),
            headers=_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "result" in body, f"Expected result, got: {body}"
    completion = body["result"]["completion"]
    assert completion["values"] == []
    assert completion["hasMore"] is False


# ---------------------------------------------------------------------------
# EC-26: No completion handler registered -> MCPError -32601
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_completion_complete_no_handler_returns_32601() -> None:
    """EC-26: completion/complete with no handler registered returns JSON-RPC -32601."""
    app = _make_app(completion_handler=None)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_completion_request(
                ref={"type": "ref/prompt", "name": "any"},
                argument={"name": "q", "value": "x"},
            ),
            headers=_HEADERS,
        )

    assert resp.status_code == 200
    body = resp.json()
    assert "error" in body, f"Expected error, got: {body}"
    assert body["error"]["code"] == -32601


@pytest.mark.unit
def test_construct_router_with_sync_completion_handler_raises() -> None:
    """A sync completion_handler is rejected at construction, not on the first completion request."""

    def sync_handler(ref: dict, argument: dict) -> dict:
        return {}

    with pytest.raises(ValueError, match=r"completion_handler must be an `async def` callable, got .*sync_handler"):
        MCPRouter(completion_handler=sync_handler)  # ty: ignore[invalid-argument-type]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_completion_complete_tool_error_keeps_message_and_details() -> None:
    """A ToolError from the completion handler is -32603 with its message and data.details."""
    boom = ToolError("no completions for tenant", details={"tenant": "acme"})

    async def handler(ref: dict, argument: dict) -> dict:
        """Raise a ToolError."""
        raise boom

    app = _make_app(completion_handler=handler)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_completion_request(
                ref={"type": "ref/prompt", "name": "my_prompt"},
                argument={"name": "fruit", "value": "a"},
            ),
            headers=_HEADERS,
        )

    error = resp.json()["error"]
    assert error["code"] == -32603
    assert error["message"] == "no completions for tenant"
    assert error["data"] == {"details": {"tenant": "acme"}}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_completion_complete_tool_error_nan_details_drops_data() -> None:
    """NaN in the details is dropped: -32603 with the message and no data."""

    async def handler(ref: dict, argument: dict) -> dict:
        """Raise a ToolError with non-finite details."""
        raise ToolError("no completions for tenant", details={"v": float("nan")})

    app = _make_app(completion_handler=handler)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_completion_request(
                ref={"type": "ref/prompt", "name": "my_prompt"},
                argument={"name": "fruit", "value": "a"},
            ),
            headers=_HEADERS,
        )

    error = resp.json()["error"]
    assert error["code"] == -32603
    assert error["message"] == "no completions for tenant"
    assert "data" not in error


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ref", "argument"),
    [("str", {"name": "fruit", "value": "a"}), ({"type": "ref/prompt", "name": "p"}, 5)],
)
async def test_completion_complete_non_object_ref_or_argument_returns_32602(ref: object, argument: object) -> None:
    async def handler(ref: dict, argument: dict) -> dict:
        """Fail the test if reached with invalid params."""
        raise AssertionError("handler must not be called")

    app = _make_app(completion_handler=handler)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "completion/complete",
                "params": {"ref": ref, "argument": argument},
            },
            headers=_HEADERS,
        )

    assert resp.json()["error"]["code"] == -32602


@pytest.mark.integration
@pytest.mark.asyncio
async def test_completion_complete_omitted_ref_and_argument_reach_handler_as_empty_dicts() -> None:
    received: list[tuple[dict, dict]] = []

    async def handler(ref: dict, argument: dict) -> dict:
        """Record the arguments the router passes."""
        received.append((ref, argument))
        return {"values": []}

    app = _make_app(completion_handler=handler)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "completion/complete", "params": {}},
            headers=_HEADERS,
        )

    assert "result" in resp.json()
    assert received == [({}, {})]


async def _initialize_capabilities(app: FastAPI, version: str) -> dict:
    """Post a legacy initialize request and return the advertised capabilities."""
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "protocolVersion": version,
                    "capabilities": {},
                    "clientInfo": {"name": "t", "version": "1"},
                },
            },
            headers={"MCP-Protocol-Version": version, "X-API-Key": "test-key"},
        )
    return resp.json()["result"]["capabilities"]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2025-03-26", "2025-06-18", "2025-11-25"])
async def test_initialize_lists_completions_with_handler(version: str) -> None:
    async def handler(ref: dict, argument: dict) -> dict:
        """Return no completions."""
        return {"values": []}

    capabilities = await _initialize_capabilities(_make_app(completion_handler=handler), version)

    assert capabilities["completions"] == {}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("version", ["2025-03-26", "2025-06-18", "2025-11-25"])
async def test_initialize_omits_completions_without_handler(version: str) -> None:
    capabilities = await _initialize_capabilities(_make_app(), version)

    assert "completions" not in capabilities


async def _complete_with(values: list[str], extra: dict) -> dict:
    async def handler(ref: dict, argument: dict) -> dict:
        """Return the given values."""
        return {"values": values, **extra}

    app = _make_app(completion_handler=handler)
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        resp = await client.post(
            "/mcp",
            json=_completion_request(
                ref={"type": "ref/prompt", "name": "my_prompt"}, argument={"name": "item", "value": "i"}
            ),
            headers=_HEADERS,
        )
    return resp.json()["result"]["completion"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_completion_complete_sets_has_more_when_truncating() -> None:
    completion = await _complete_with([f"i{n}" for n in range(150)], {})

    assert len(completion["values"]) == 100
    assert completion["hasMore"] is True


@pytest.mark.integration
@pytest.mark.asyncio
async def test_completion_complete_keeps_has_more_false_under_cap() -> None:
    completion = await _complete_with([f"i{n}" for n in range(50)], {"hasMore": False})

    assert len(completion["values"]) == 50
    assert completion["hasMore"] is False
