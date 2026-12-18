"""Tests for the stateless 2026-07-28 core of the MCP router.

Covers per-request validation, server/discover, result stamping, session
isolation, GET/DELETE rejection, tool ordering, and capability/routing
consistency, through the MCPRouter class.
"""

import asyncio
import base64
import json
from collections.abc import AsyncGenerator, Mapping, MutableMapping
from typing import Annotated, Any

import httpx2
import pytest
import pytest_asyncio
from fastapi import Depends, FastAPI, Request
from pydantic import Field

from fastapi_mcp_router import (
    AuthConfig,
    InMemorySessionStore,
    MCPRouter,
    ProgressCallback,
    SessionConfig,
    TelemetryConfig,
    ToolContext,
)
from fastapi_mcp_router.registry import ToolRegistry
from fastapi_mcp_router.stateless import _numeric_header_matches, _param_header_mismatch
from tests.conftest import asgi_client, mount_mcp

AUTH = {"X-API-Key": "test-key"}
VERSION = "2026-07-28"
META_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CAPS = "io.modelcontextprotocol/clientCapabilities"
META_LOG = "io.modelcontextprotocol/logLevel"

_STORE_METHODS = frozenset(
    {"create", "get", "update", "delete", "enqueue_message", "dequeue_messages", "list_sessions", "find_subscribers"}
)


class _SpyStore(InMemorySessionStore):
    """In-memory store that records every public store method accessed."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[str] = []

    def __getattribute__(self, name: str) -> object:
        attr = super().__getattribute__(name)
        if name in _STORE_METHODS:
            super().__getattribute__("calls").append(name)
        return attr


def _meta(**extra: object) -> dict[str, object]:
    return {META_VERSION: VERSION, META_CAPS: {}, **extra}


def _params(**fields: object) -> dict[str, object]:
    return {"_meta": _meta(), **fields}


def _headers(method: str, name: str | None = None, **extra: str) -> dict[str, str]:
    headers = {"MCP-Protocol-Version": VERSION, "Mcp-Method": method}
    if name is not None:
        headers["Mcp-Name"] = name
    headers.update(extra)
    return headers


def _body(method: str, params: object = None, request_id: object = 7) -> dict[str, object]:
    body: dict[str, object] = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        body["params"] = params
    return body


async def _post(
    client: httpx2.AsyncClient,
    method: str,
    params: object = None,
    headers: Mapping[str, str] | None = None,
    name: str | None = None,
) -> httpx2.Response:
    request_headers = {**AUTH, **(_headers(method, name) if headers is None else headers)}
    return await client.post(
        "/mcp", json=_body(method, _params() if params is None else params), headers=request_headers
    )


def _client(app: FastAPI) -> httpx2.AsyncClient:
    return asgi_client(app, headers=AUTH)


def _make_router(
    *,
    resources: bool = False,
    prompts: bool = False,
    completion: bool = False,
    session_store: InMemorySessionStore | None = None,
    legacy_sse: bool = False,
) -> MCPRouter:
    async def complete(ref: dict, argument: dict) -> dict[str, object]:
        return {"values": ["a"]}

    mcp = MCPRouter(
        completion_handler=complete if completion else None,
        sessions=(SessionConfig(store=session_store, legacy_sse=legacy_sse) if session_store is not None else None),
    )
    if resources:

        @mcp.resource("docs://readme", name="readme")
        async def readme() -> str:
            return "hello"

    if prompts:

        @mcp.prompt()
        async def greet(who: str) -> list[dict[str, object]]:
            """Greet someone."""
            return [{"role": "user", "content": {"type": "text", "text": f"hi {who}"}}]

    return mcp


def _register_tools(mcp: MCPRouter) -> None:
    @mcp.tool()
    async def echo(message: str) -> str:
        """Echo a message."""
        return message

    @mcp.tool()
    async def regional(
        region: Annotated[str, Field(json_schema_extra={"x-mcp-header": "Region"})],
        count: Annotated[int, Field(json_schema_extra={"x-mcp-header": "Count"})] = 0,
    ) -> str:
        """Tool whose arguments are mirrored into headers."""
        return f"{region}:{count}"


@pytest_asyncio.fixture(name="stateless_client")
async def stateless_client_fixture() -> AsyncGenerator[httpx2.AsyncClient]:
    mcp = _make_router(resources=True, prompts=True, completion=True)
    _register_tools(mcp)
    async with _client(mount_mcp(mcp)) as client:
        yield client


# --- validation error table -------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "params", "code"),
    [
        pytest.param({"Mcp-Method": "tools/list"}, _params(), -32020, id="missing-version-header"),
        pytest.param(_headers("tools/list"), {}, -32602, id="no-meta"),
        pytest.param(_headers("tools/list"), {"_meta": "x"}, -32602, id="meta-not-object"),
        pytest.param(_headers("tools/list"), {"_meta": {META_CAPS: {}}}, -32602, id="meta-missing-version"),
        pytest.param(_headers("tools/list"), {"_meta": {META_VERSION: VERSION}}, -32602, id="meta-missing-caps"),
        pytest.param(
            _headers("tools/list"),
            {"_meta": {META_VERSION: "2026-08-01", META_CAPS: {}}},
            -32020,
            id="version-mismatch",
        ),
        pytest.param(
            _headers("tools/list", **{"MCP-Protocol-Version": "2027-01-01"}),
            {"_meta": {META_VERSION: "2027-01-01", META_CAPS: {}}},
            -32022,
            id="unsupported-version",
        ),
        pytest.param(
            _headers("tools/list", **{"MCP-Protocol-Version": "next"}),
            {"_meta": {META_VERSION: "next", META_CAPS: {}}},
            -32022,
            id="non-date-version-with-meta",
        ),
        pytest.param({"MCP-Protocol-Version": VERSION}, _params(), -32020, id="missing-method-header"),
        pytest.param(_headers("tools/call"), _params(), -32020, id="different-method-header"),
        pytest.param(_headers("tools/list"), {"_meta": _meta(**{META_LOG: "loud"})}, -32602, id="invalid-log-level"),
    ],
)
async def test_validation_failure_is_400_with_code_and_echoed_id(
    stateless_client: httpx2.AsyncClient, headers: dict[str, str], params: dict[str, object], code: int
) -> None:
    response = await stateless_client.post(
        "/mcp", json=_body("tools/list", params, request_id="req-9"), headers=headers
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == code
    assert response.json()["id"] == "req-9"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_unsupported_version_without_meta_is_unsupported_version(
    stateless_client: httpx2.AsyncClient,
) -> None:
    headers = _headers("tools/list", **{"MCP-Protocol-Version": "2027-01-01"})

    response = await stateless_client.post("/mcp", json=_body("tools/list", {}), headers=headers)

    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == -32022
    assert error["data"]["requested"] == "2027-01-01"
    assert error["data"]["supported"] == [VERSION, "2025-11-25", "2025-06-18", "2025-03-26"]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("params", "expected"),
    [
        pytest.param(
            {},
            "Invalid params: _meta is required on protocol version 2026-07-28 and must carry "
            f"{META_VERSION} and {META_CAPS}",
            id="meta-missing",
        ),
        pytest.param(
            {"_meta": {META_CAPS: {}}},
            f"Invalid params: _meta {META_VERSION} is required on protocol version 2026-07-28",
            id="version-missing",
        ),
        pytest.param(
            {"_meta": {META_VERSION: VERSION}},
            f"Invalid params: _meta {META_CAPS} is required on protocol version 2026-07-28",
            id="capabilities-missing",
        ),
    ],
)
async def test_missing_meta_message_names_header_version_and_keys(
    stateless_client: httpx2.AsyncClient, params: dict[str, object], expected: str
) -> None:
    response = await stateless_client.post("/mcp", json=_body("tools/list", params), headers=_headers("tools/list"))

    assert response.status_code == 400
    assert response.json()["error"]["code"] == -32602
    assert response.json()["error"]["message"] == expected


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "params", "header_name"),
    [
        ("tools/call", {"name": "echo", "arguments": {"message": "x"}}, None),
        ("tools/call", {"name": "echo", "arguments": {"message": "x"}}, "other"),
        ("prompts/get", {"name": "greet", "arguments": {"who": "me"}}, None),
        ("prompts/get", {"name": "greet", "arguments": {"who": "me"}}, "other"),
        ("resources/read", {"uri": "docs://readme"}, None),
        ("resources/read", {"uri": "docs://readme"}, "docs://other"),
    ],
)
async def test_missing_or_different_mcp_name_is_header_mismatch(
    stateless_client: httpx2.AsyncClient, method: str, params: dict[str, object], header_name: str | None
) -> None:
    headers = _headers(method, header_name)

    response = await _post(stateless_client, method, _params(**params), headers)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == -32020
    assert response.json()["id"] == 7


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("arguments", "extra_headers"),
    [
        pytest.param({"region": "eu"}, {}, id="header-omitted"),
        pytest.param({"region": "eu"}, {"Mcp-Param-Region": "EU"}, id="value-case-sensitive"),
        pytest.param({"region": "eu", "count": 3}, {"Mcp-Param-Region": "eu"}, id="number-header-omitted"),
        pytest.param(
            {"region": "eu", "count": 3}, {"Mcp-Param-Region": "eu", "Mcp-Param-Count": "4"}, id="number-mismatch"
        ),
        pytest.param({"region": "eu"}, {"Mcp-Param-Region": "=?base64?ZXU?="}, id="base64-bad-padding"),
        pytest.param({"region": "eu"}, {"Mcp-Param-Region": "=?base64?***?="}, id="base64-bad-characters"),
        pytest.param(
            {"region": "eu"}, {"Mcp-Param-Region": "eu", "Mcp-Param-Count": "1"}, id="header-without-body-value"
        ),
    ],
)
async def test_mcp_param_header_failures_are_header_mismatch(
    stateless_client: httpx2.AsyncClient, arguments: dict[str, object], extra_headers: dict[str, str]
) -> None:
    headers = _headers("tools/call", "regional", **extra_headers)

    response = await _post(stateless_client, "tools/call", _params(name="regional", arguments=arguments), headers)

    assert response.status_code == 400
    assert response.json()["error"]["code"] == -32020


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_param_headers_match_raw_json_and_base64_values(stateless_client: httpx2.AsyncClient) -> None:
    encoded = base64.b64encode("zürich".encode()).decode()
    headers = _headers(
        "tools/call", "regional", **{"mcp-param-region": f"=?base64?{encoded}?=", "MCP-PARAM-COUNT": " 3 "}
    )

    response = await _post(
        stateless_client, "tools/call", _params(name="regional", arguments={"region": "zürich", "count": 3}), headers
    )

    assert response.status_code == 200
    assert response.json()["result"]["content"][0]["text"] == "zürich:3"


# --- success shape ----------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_request_without_client_info_succeeds(stateless_client: httpx2.AsyncClient) -> None:
    response = await _post(stateless_client, "tools/list")

    assert response.status_code == 200
    assert "clientInfo" not in response.request.content.decode()
    assert [tool["name"] for tool in response.json()["result"]["tools"]] == ["echo", "regional"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_server_discover_reports_versions_capabilities_and_server_info(
    stateless_client: httpx2.AsyncClient,
) -> None:
    response = await _post(stateless_client, "server/discover")

    result = response.json()["result"]
    assert response.status_code == 200
    assert result["supportedVersions"] == [VERSION, "2025-11-25", "2025-06-18", "2025-03-26"]
    assert result["capabilities"] == {"tools": {}, "logging": {}, "resources": {}, "prompts": {}, "completions": {}}
    assert result["resultType"] == "complete"
    assert result["ttlMs"] == 0
    assert result["cacheScope"] == "private"
    assert result["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "fastapi-mcp-router"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("method", "params", "name", "cacheable"),
    [
        ("tools/list", {}, None, True),
        ("tools/call", {"name": "echo", "arguments": {"message": "x"}}, "echo", False),
        ("prompts/list", {}, None, True),
        ("prompts/get", {"name": "greet", "arguments": {"who": "me"}}, "greet", False),
        ("resources/list", {}, None, True),
        ("resources/templates/list", {}, None, True),
        ("resources/read", {"uri": "docs://readme"}, "docs://readme", True),
        (
            "completion/complete",
            {"ref": {"type": "ref/prompt", "name": "greet"}, "argument": {"name": "who", "value": ""}},
            None,
            False,
        ),
    ],
)
async def test_results_carry_result_type_and_cacheable_ones_carry_ttl(
    stateless_client: httpx2.AsyncClient, method: str, params: dict[str, object], name: str | None, cacheable: bool
) -> None:
    response = await _post(stateless_client, method, _params(**params), _headers(method, name))

    result = response.json()["result"]
    assert response.status_code == 200
    assert result["resultType"] == "complete"
    assert ("ttlMs" in result) is cacheable
    assert ("cacheScope" in result) is cacheable


@pytest.mark.integration
@pytest.mark.asyncio
async def test_legacy_tools_list_result_has_no_stateless_fields(stateless_client: httpx2.AsyncClient) -> None:
    response = await stateless_client.post(
        "/mcp", json=_body("tools/list"), headers={"MCP-Protocol-Version": "2025-11-25"}
    )

    result = response.json()["result"]
    assert "resultType" not in result
    assert "ttlMs" not in result
    assert "cacheScope" not in result


@pytest.mark.integration
@pytest.mark.asyncio
async def test_legacy_server_discover_is_method_not_found_at_http_200(stateless_client: httpx2.AsyncClient) -> None:
    response = await stateless_client.post(
        "/mcp", json=_body("server/discover"), headers={"MCP-Protocol-Version": "2025-11-25"}
    )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
async def test_unknown_tool_name_is_invalid_params_at_http_200(stateless_client: httpx2.AsyncClient) -> None:
    response = await _post(
        stateless_client, "tools/call", _params(name="missing", arguments={}), _headers("tools/call", "missing")
    )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32602


@pytest.mark.integration
@pytest.mark.asyncio
async def test_resources_list_without_resources_registered_is_http_404(client: httpx2.AsyncClient) -> None:
    response = await _post(client, "resources/list")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == -32601
    assert response.json()["id"] == 7


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "method", ["initialize", "ping", "logging/setLevel", "resources/subscribe", "resources/unsubscribe"]
)
async def test_non_stateless_methods_are_http_404(stateless_client: httpx2.AsyncClient, method: str) -> None:
    response = await _post(stateless_client, method)

    assert response.status_code == 404
    assert response.json()["error"]["code"] == -32601


@pytest.mark.integration
@pytest.mark.asyncio
async def test_notification_is_accepted_with_202(stateless_client: httpx2.AsyncClient) -> None:
    body = {"jsonrpc": "2.0", "method": "notifications/initialized", "params": _params()}

    response = await stateless_client.post("/mcp", json=body, headers=_headers("notifications/initialized"))

    assert response.status_code == 202


# --- header handling --------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_method_header_value_is_case_sensitive(stateless_client: httpx2.AsyncClient) -> None:
    response = await _post(stateless_client, "tools/list", None, _headers("TOOLS/LIST"))

    assert response.status_code == 400
    assert response.json()["error"]["code"] == -32020


@pytest.mark.integration
@pytest.mark.asyncio
async def test_surrounding_whitespace_in_header_values_is_accepted(stateless_client: httpx2.AsyncClient) -> None:
    headers = {"MCP-Protocol-Version": f" {VERSION} ", "Mcp-Method": " tools/list "}

    response = await _post(stateless_client, "tools/list", None, headers)

    assert response.status_code == 200


# --- sessions ---------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_stateless_request_never_touches_session_store_or_returns_session_id() -> None:
    store = _SpyStore()
    session = await store.create("2025-06-18", {}, {})
    store.calls.clear()
    mcp = _make_router(session_store=store)
    _register_tools(mcp)
    app = mount_mcp(mcp)
    headers = _headers("tools/call", "echo", **{"Mcp-Session-Id": session.session_id})
    sse_headers = {**headers, "Accept": "text/event-stream"}

    async with _client(app) as client:
        call = await _post(client, "tools/call", _params(name="echo", arguments={"message": "x"}), headers)
        listing = await _post(client, "tools/list", None, {**sse_headers, "Mcp-Method": "tools/list"})
        rejected = await _post(client, "tools/list", None, {"Mcp-Method": "tools/list"})

    assert call.status_code == 200
    assert listing.status_code == 200
    assert rejected.status_code == 400
    assert store.calls == []
    assert "mcp-session-id" not in call.headers
    assert "mcp-session-id" not in listing.headers


# --- GET and DELETE ---------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_get_and_delete_with_stateless_header_are_405_allow_post() -> None:
    mcp = _make_router(session_store=InMemorySessionStore(), legacy_sse=True)
    _register_tools(mcp)
    app = mount_mcp(mcp)

    async with _client(app) as client:
        get_response = await client.get("/mcp", headers={"MCP-Protocol-Version": VERSION})
        delete_response = await client.delete("/mcp", headers={"MCP-Protocol-Version": VERSION})

    assert get_response.status_code == 405
    assert get_response.headers["allow"] == "POST"
    assert delete_response.status_code == 405
    assert delete_response.headers["allow"] == "POST"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_get_without_legacy_sse_is_405(client: httpx2.AsyncClient) -> None:
    response = await client.get("/mcp", headers={"MCP-Protocol-Version": VERSION})

    assert response.status_code == 405


@pytest.mark.integration
@pytest.mark.asyncio
async def test_legacy_delete_still_returns_204() -> None:
    store = InMemorySessionStore()
    mcp = _make_router(session_store=store)
    _register_tools(mcp)
    app = mount_mcp(mcp)
    headers = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}
    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}}

    async with _client(app) as client:
        created = await client.post("/mcp", json=init, headers=headers)
        response = await client.delete("/mcp", headers={**headers, "Mcp-Session-Id": created.headers["Mcp-Session-Id"]})

    assert response.status_code == 204


# --- ordering and capability consistency -----------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_tools_list_keeps_registration_order_across_calls(client: httpx2.AsyncClient, mcp: MCPRouter) -> None:
    @mcp.tool()
    async def zeta() -> str:
        """Last alphabetically, registered first."""
        return "z"

    @mcp.tool()
    async def alpha() -> str:
        """First alphabetically, registered second."""
        return "a"

    names = []
    for _ in range(3):
        response = await _post(client, "tools/list")
        names.append([tool["name"] for tool in response.json()["result"]["tools"]])

    assert names == [["zeta", "alpha"]] * 3


_FEATURE_REQUESTS: dict[str, list[tuple[str, dict[str, object], str | None]]] = {
    "resources": [
        ("resources/list", {}, None),
        ("resources/templates/list", {}, None),
        ("resources/read", {"uri": "docs://readme"}, "docs://readme"),
    ],
    "prompts": [
        ("prompts/list", {}, None),
        ("prompts/get", {"name": "greet", "arguments": {"who": "me"}}, "greet"),
    ],
    "completions": [
        (
            "completion/complete",
            {"ref": {"type": "ref/prompt", "name": "greet"}, "argument": {"name": "who", "value": ""}},
            None,
        ),
    ],
}


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("resources", [False, True])
@pytest.mark.parametrize("prompts", [False, True])
@pytest.mark.parametrize("completion", [False, True])
async def test_advertised_capabilities_are_routable_and_others_are_404(
    resources: bool, prompts: bool, completion: bool
) -> None:
    enabled = {"resources": resources, "prompts": prompts, "completions": completion}
    app = mount_mcp(_make_router(resources=resources, prompts=prompts, completion=completion))

    async with _client(app) as client:
        discover = await _post(client, "server/discover")
        capabilities = discover.json()["result"]["capabilities"]
        statuses = {
            method: (await _post(client, method, _params(**params), _headers(method, name))).status_code
            for requests in _FEATURE_REQUESTS.values()
            for method, params, name in requests
        }

    assert set(capabilities) == {"tools", "logging", *(cap for cap, on in enabled.items() if on)}
    for feature, requests in _FEATURE_REQUESTS.items():
        for method, _, _ in requests:
            assert statuses[method] == (200 if feature in capabilities else 404)


# --- MCPRouter class --------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_router_class_serves_stateless_flow() -> None:
    mcp = MCPRouter()

    @mcp.tool()
    async def echo(message: str) -> str:
        """Echo a message."""
        return message

    @mcp.resource("docs://readme", name="readme")
    async def readme() -> str:
        return "hello"

    app = mount_mcp(mcp)

    async with _client(app) as client:
        discover = await _post(client, "server/discover")
        call = await _post(
            client, "tools/call", _params(name="echo", arguments={"message": "hi"}), _headers("tools/call", "echo")
        )
        missing_meta = await client.post("/mcp", json=_body("tools/list", {}), headers=_headers("tools/list"))
        no_prompts = await _post(client, "prompts/list")
        get_response = await client.get("/mcp", headers={"MCP-Protocol-Version": VERSION})

    assert discover.json()["result"]["capabilities"] == {"tools": {}, "logging": {}, "resources": {}}
    assert call.json()["result"]["content"][0]["text"] == "hi"
    assert call.json()["result"]["resultType"] == "complete"
    assert missing_meta.status_code == 400
    assert no_prompts.status_code == 404
    assert get_response.status_code == 405
    assert get_response.headers["allow"] == "DELETE"


# --- tools/call context binding, SSE selection, cancellation ----------------

SSE_ACCEPT = "application/json, text/event-stream"
JSON_ACCEPT = "application/json"
META_TOKEN = "progressToken"


def _call_params(name: str, meta: dict[str, object] | None = None) -> dict[str, object]:
    return {"name": name, "arguments": {}, "_meta": {**_meta(), **(meta or {})}}


async def _call_tool(
    client: httpx2.AsyncClient, name: str, accept: str, meta: dict[str, object] | None = None
) -> httpx2.Response:
    headers = {**_headers("tools/call", name), "Accept": accept}
    return await client.post("/mcp", json=_body("tools/call", _call_params(name, meta)), headers=headers)


def _frames(response: httpx2.Response) -> list[dict[str, Any]]:
    return [json.loads(line[len("data: ") :]) for line in response.text.splitlines() if line.startswith("data: ")]


def _register_context_tools(mcp: MCPRouter) -> None:
    @mcp.tool()
    async def work(ctx: ToolContext) -> str:
        """Report two progress steps."""
        await ctx.report_progress(1, 2, "half")
        await ctx.report_progress(2, 2)
        return "finished"

    @mcp.tool()
    async def callback_work(progress: ProgressCallback) -> str:
        """Report progress through the injected callback."""
        await progress(1, 1, "via callback")
        return "finished"

    @mcp.tool()
    async def chatty(ctx: ToolContext) -> str:
        """Log at three levels."""
        await ctx.log("info", "one")
        await ctx.log("warning", "two")
        await ctx.log("error", "three")
        return "finished"

    @mcp.tool()
    async def sampler(ctx: ToolContext) -> str:
        """Ask the client for a sample."""
        await ctx.sample([{"role": "user", "content": {"type": "text", "text": "hi"}}], max_tokens=5)
        return "unreachable"

    @mcp.tool()
    async def asker(ctx: ToolContext) -> str:
        """Ask the user for input."""
        await ctx.elicit("name?", {"type": "object", "properties": {}})
        return "unreachable"


@pytest_asyncio.fixture(name="context_client")
async def context_client_fixture() -> AsyncGenerator[httpx2.AsyncClient]:
    mcp = MCPRouter()
    _register_context_tools(mcp)
    async with _client(mount_mcp(mcp)) as client:
        yield client


@pytest.mark.integration
@pytest.mark.asyncio
async def test_progress_with_token_and_sse_streams_notifications_then_result(
    context_client: httpx2.AsyncClient,
) -> None:
    response = await _call_tool(context_client, "work", SSE_ACCEPT, {META_TOKEN: "tok-1"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    frames = _frames(response)
    assert [f["method"] for f in frames[:-1]] == ["notifications/progress"] * 2
    assert frames[0]["params"] == {"progressToken": "tok-1", "progress": 1, "total": 2, "message": "half"}
    assert frames[1]["params"] == {"progressToken": "tok-1", "progress": 2, "total": 2}
    assert frames[-1]["id"] == 7
    assert frames[-1]["result"]["resultType"] == "complete"
    assert frames[-1]["result"]["content"][0]["text"] == "finished"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_progress_with_json_only_accept_emits_no_frames_and_tool_completes(
    context_client: httpx2.AsyncClient,
) -> None:
    response = await _call_tool(context_client, "work", JSON_ACCEPT, {META_TOKEN: "tok-1"})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    result = response.json()["result"]
    assert result["content"][0]["text"] == "finished"
    assert result["resultType"] == "complete"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_progress_without_token_is_a_json_response_even_with_sse_accept(
    context_client: httpx2.AsyncClient,
) -> None:
    response = await _call_tool(context_client, "work", SSE_ACCEPT)

    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["result"]["content"][0]["text"] == "finished"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_progress_callback_parameter_receives_progress(context_client: httpx2.AsyncClient) -> None:
    response = await _call_tool(context_client, "callback_work", SSE_ACCEPT, {META_TOKEN: 5})

    frames = _frames(response)
    assert frames[0]["method"] == "notifications/progress"
    assert frames[0]["params"] == {"progressToken": 5, "progress": 1, "total": 1, "message": "via callback"}
    assert frames[-1]["result"]["resultType"] == "complete"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("log_level", "expected_levels"),
    [
        pytest.param("info", ["info", "warning", "error"], id="info"),
        pytest.param("error", ["error"], id="error"),
    ],
)
async def test_log_notifications_are_emitted_at_or_above_log_level(
    context_client: httpx2.AsyncClient, log_level: str, expected_levels: list[str]
) -> None:
    response = await _call_tool(context_client, "chatty", SSE_ACCEPT, {META_LOG: log_level})

    frames = _frames(response)
    messages = [f for f in frames if f.get("method") == "notifications/message"]
    assert [m["params"]["level"] for m in messages] == expected_levels
    assert messages[0]["params"]["logger"] == "chatty"
    assert frames[-1]["result"]["content"][0]["text"] == "finished"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_log_notification_carries_the_logger_name_the_tool_gave() -> None:
    mcp = MCPRouter()

    @mcp.tool()
    async def named(ctx: ToolContext) -> str:
        """Log under its own logger name."""
        await ctx.log("error", "x", logger="db")
        return "finished"

    async with asgi_client(mount_mcp(mcp), headers=AUTH) as client:
        response = await _call_tool(client, "named", SSE_ACCEPT, {META_LOG: "info"})

    assert _frames(response)[0]["params"]["logger"] == "db"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_log_notifications_are_dropped_when_log_level_is_absent(context_client: httpx2.AsyncClient) -> None:
    response = await _call_tool(context_client, "chatty", SSE_ACCEPT)

    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["result"]["content"][0]["text"] == "finished"


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("accept", [SSE_ACCEPT, JSON_ACCEPT])
async def test_undeclared_sampling_is_missing_capability_error_with_http_400(
    context_client: httpx2.AsyncClient, accept: str
) -> None:
    response = await _call_tool(context_client, "sampler", accept)

    assert response.status_code == 400
    assert response.headers["content-type"].startswith("application/json")
    error = response.json()["error"]
    assert error["code"] == -32021
    assert error["data"] == {"requiredCapabilities": {"sampling": {}}}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_declared_elicitation_is_input_required_and_no_request_frame_is_written(
    context_client: httpx2.AsyncClient,
) -> None:
    meta: dict[str, object] = {META_CAPS: {"elicitation": {}}, META_TOKEN: "tok"}
    response = await _call_tool(context_client, "asker", SSE_ACCEPT, meta)

    assert response.status_code == 200
    frames: list[dict[str, Any]] = (
        _frames(response) if "text/event-stream" in response.headers["content-type"] else [response.json()]
    )
    assert not any(str(f.get("method", "")).endswith("/create") for f in frames)
    assert frames[-1]["result"]["resultType"] == "input_required"
    assert frames[-1]["result"]["inputRequests"]["elicitation/create#1"]["method"] == "elicitation/create"


@pytest.mark.integration
@pytest.mark.asyncio
async def test_disconnect_mid_call_cancels_the_tool_without_running_later_steps() -> None:
    gate = asyncio.Event()
    started = asyncio.Event()
    outcome: dict[str, bool] = {"cancelled": False, "post_gate": False}
    mcp = MCPRouter()

    @mcp.tool()
    async def blocker(ctx: ToolContext) -> str:
        """Report progress, then wait on a gate that never opens."""
        await ctx.report_progress(1, 2)
        started.set()
        try:
            await gate.wait()
        except asyncio.CancelledError:
            outcome["cancelled"] = True
            raise
        outcome["post_gate"] = True
        return "unreachable"

    app = mount_mcp(mcp)
    body = json.dumps(_body("tools/call", _call_params("blocker", {META_TOKEN: "t"}))).encode()
    header_map = {**AUTH, **_headers("tools/call", "blocker"), "Accept": SSE_ACCEPT, "content-type": "application/json"}
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/mcp",
        "raw_path": b"/mcp",
        "root_path": "",
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in header_map.items()],
        "server": ("test", 80),
        "client": ("127.0.0.1", 1234),
    }
    disconnect = asyncio.Event()
    frames: list[dict[str, Any]] = []
    sent_request = False

    async def receive() -> dict[str, object]:
        nonlocal sent_request
        if not sent_request:
            sent_request = True
            return {"type": "http.request", "body": body, "more_body": False}
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message: MutableMapping[str, Any]) -> None:
        chunk = message.get("body", b"")
        if message["type"] == "http.response.body" and isinstance(chunk, bytes):
            frames.extend(
                json.loads(part[len("data: ") :]) for part in chunk.decode().split("\n\n") if part.startswith("data: ")
            )

    server = asyncio.ensure_future(app(scope, receive, send))
    await asyncio.wait_for(started.wait(), timeout=5.0)
    disconnect.set()
    await asyncio.wait_for(server, timeout=5.0)
    for _ in range(100):
        if outcome["cancelled"]:
            break
        await asyncio.sleep(0.01)

    assert frames[0]["method"] == "notifications/progress"
    assert outcome == {"cancelled": True, "post_gate": False}
    assert not any("result" in f or "error" in f for f in frames)


# --- review follow-ups ------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["tools/list", "tools/call", "server/discover"])
async def test_stateless_request_without_credentials_is_401(method: str) -> None:
    mcp = MCPRouter()
    _register_tools(mcp)
    params = _params(name="echo", arguments={"message": "hi"}) if method == "tools/call" else _params()
    name = "echo" if method == "tools/call" else None
    transport = httpx2.ASGITransport(app=mount_mcp(mcp))
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/mcp", json=_body(method, params), headers=_headers(method, name))

    assert response.status_code == 401
    assert "result" not in response.json()


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["tools/list", "tools/call", "server/discover"])
async def test_stateless_request_rejected_by_auth_validator_is_401(method: str) -> None:
    async def reject(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return False

    mcp = MCPRouter(auth=AuthConfig(validator=reject))
    _register_tools(mcp)
    app = mount_mcp(mcp)
    params = _params(name="echo", arguments={"message": "hi"}) if method == "tools/call" else _params()
    name = "echo" if method == "tools/call" else None
    async with _client(app) as client:
        response = await _post(client, method, params, name=name)

    assert response.status_code == 401
    assert "result" not in response.json()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_unroutable_method_is_counted_under_a_fixed_label() -> None:
    from unittest.mock import MagicMock, patch

    counter = MagicMock()
    meter = MagicMock()
    meter.create_counter = MagicMock(return_value=counter)
    with (
        patch("fastapi_mcp_router.router.get_tracer", return_value=None),
        patch("fastapi_mcp_router.router.get_meter", return_value=meter),
    ):
        mcp = MCPRouter(telemetry=TelemetryConfig(enabled=True))
        _register_tools(mcp)
        app = mount_mcp(mcp)
        async with _client(app) as client:
            unroutable = await _post(client, "attacker/chosen-1")
            routable = await _post(client, "tools/list")

    assert unroutable.status_code == 404
    assert routable.status_code == 200
    labels = [call.args[1]["rpc.method"] for call in counter.add.call_args_list]
    assert labels == ["unknown", "tools/list"]


@pytest.mark.integration
@pytest.mark.asyncio
async def test_unexpected_error_does_not_echo_exception_text() -> None:
    from unittest.mock import patch

    mcp = MCPRouter()
    _register_tools(mcp)
    app = mount_mcp(mcp)
    with patch.object(mcp._tool_registry, "_call_tool", side_effect=RuntimeError("db password=hunter2")):
        async with _client(app) as client:
            response = await _post(client, "tools/call", _params(name="echo", arguments={"message": "x"}), name="echo")

    error = response.json()["error"]
    assert error["code"] == -32603
    assert error["message"] == "Internal error"
    assert "hunter2" not in response.text


@pytest.mark.unit
def test_non_ascii_digit_version_is_not_stateless() -> None:
    from fastapi_mcp_router.stateless import _is_stateless_request

    fullwidth = "-".join("".join(chr(0xFF10 + int(d)) for d in part) for part in VERSION.split("-"))
    assert _is_stateless_request(fullwidth, None) is False
    assert _is_stateless_request(VERSION, None) is True


@pytest.mark.unit
@pytest.mark.parametrize(
    ("header", "params", "expected"),
    [
        ("2025-06-18", {"_meta": {META_VERSION: VERSION}}, False),
        (" ", {"_meta": {META_VERSION: VERSION}}, True),
        (None, {"_meta": {META_VERSION: None}}, False),
        (None, {"_meta": {META_VERSION: ""}}, False),
        (None, {"_meta": {}}, False),
        (None, {"_meta": [META_VERSION]}, False),
        (None, {"_meta": {META_VERSION: 5}}, True),
        ("draft", {"_meta": {}}, False),
        ("draft", {"_meta": {META_VERSION: VERSION}}, True),
    ],
    ids=[
        "legacy-header-wins-over-meta",
        "blank-header-falls-back-to-meta",
        "null-meta-version",
        "empty-meta-version",
        "no-version",
        "meta-not-an-object",
        "meta-version-not-a-string",
        "undated-header-without-meta-version",
        "undated-header-with-meta-version",
    ],
)
def test_request_is_classified_by_header_then_meta_version(header: str | None, params: object, expected: bool) -> None:
    from fastapi_mcp_router.stateless import _is_stateless_request

    assert _is_stateless_request(header, params) is expected


@pytest.mark.unit
@pytest.mark.parametrize(
    "value", ["=?base64?ZXU=", "ZXU=?=", "=?base64?="], ids=["no-suffix", "no-prefix", "too-short"]
)
def test_partial_base64_wrapper_in_a_header_is_a_literal_value(value: str) -> None:
    from fastapi_mcp_router.stateless import _decode_header_value

    assert _decode_header_value(value) == value


@pytest.mark.integration
@pytest.mark.asyncio
async def test_debug_header_log_redacts_mcp_param_values(
    stateless_client: httpx2.AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level("DEBUG", logger="fastapi_mcp_router.router")
    params = _params(name="regional", arguments={"region": "zz-secret"})
    headers = _headers("tools/call", "regional", **{"Mcp-Param-Region": "zz-secret"})
    response = await _post(stateless_client, "tools/call", params, headers=headers)

    assert response.status_code == 200
    header_logs = [r.getMessage() for r in caplog.records if r.getMessage().startswith("Request headers")]
    assert header_logs
    assert all("zz-secret" not in message for message in header_logs)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prompts_get_with_one_input_request_runs_dependency_teardown_twice() -> None:
    events: list[str] = []

    async def resource() -> AsyncGenerator[str]:
        events.append("setup")
        try:
            yield "db"
        finally:
            events.append("teardown")

    mcp = MCPRouter()

    @mcp.prompt()
    async def intro(ctx: ToolContext, db: Annotated[str, Depends(resource)]) -> list[dict[str, object]]:
        answer = await ctx.elicit("Who?", {"type": "object", "properties": {}}, key="who")
        return [{"role": "user", "content": {"type": "text", "text": f"{db} {answer['action']}"}}]

    app = mount_mcp(mcp)
    meta = {**_meta(), META_CAPS: {"elicitation": {}}}

    async with _client(app) as client:
        headers = _headers("prompts/get", "intro")
        first = await client.post("/mcp", json=_body("prompts/get", {"name": "intro", "_meta": meta}), headers=headers)
        state = first.json()["result"]["requestState"]
        retry = await client.post(
            "/mcp",
            json=_body(
                "prompts/get",
                {
                    "name": "intro",
                    "_meta": meta,
                    "inputResponses": {"who": {"action": "accept", "content": {}}},
                    "requestState": state,
                },
            ),
            headers=headers,
        )

    assert first.json()["result"]["resultType"] == "input_required"
    assert retry.json()["result"]["resultType"] == "complete"
    assert events == ["setup", "teardown", "setup", "teardown"]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("value", [[], "x", None], ids=["array", "string", "null"])
async def test_prompts_get_non_object_arguments_returns_32602(
    stateless_client: httpx2.AsyncClient, value: object
) -> None:
    response = await _post(stateless_client, "prompts/get", _params(name="greet", arguments=value), name="greet")

    assert response.status_code == 200
    assert response.json()["error"] == {"code": -32602, "message": "Invalid params: arguments must be an object"}


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_param_header_numeric_equal_forms_match(stateless_client: httpx2.AsyncClient) -> None:
    headers = _headers("tools/call", "regional", **{"Mcp-Param-Region": "eu", "Mcp-Param-Count": "42.0"})

    response = await _post(
        stateless_client, "tools/call", _params(name="regional", arguments={"region": "eu", "count": 42}), headers
    )

    assert response.status_code == 200


def _regional_registry() -> ToolRegistry:
    registry = ToolRegistry()

    @registry.tool()
    async def regional(count: Annotated[int, Field(json_schema_extra={"x-mcp-header": "Count"})]) -> str:
        """Tool whose number argument is mirrored into a header."""
        return str(count)

    return registry


@pytest.mark.unit
def test_param_header_mismatch_compares_in_range_float_exactly() -> None:
    params = {"name": "regional", "arguments": {"count": 9007199254740991.0}}

    assert _param_header_mismatch({"Mcp-Param-Count": "9007199254740991"}, params, _regional_registry()) is None
    assert _param_header_mismatch({"Mcp-Param-Count": "9007199254740990"}, params, _regional_registry()) is not None


@pytest.mark.unit
@pytest.mark.parametrize("value", [9007199254740992.0, -9007199254740992.0])
def test_param_header_mismatch_rejects_float_beyond_safe_range(value: float) -> None:
    params = {"name": "regional", "arguments": {"count": value}}

    mismatch = _param_header_mismatch({"Mcp-Param-Count": str(int(value))}, params, _regional_registry())

    assert mismatch is not None
    assert "9007199254740991" in mismatch


@pytest.mark.unit
@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")])
def test_param_header_mismatch_survives_non_finite_float(value: float) -> None:
    params = {"name": "regional", "arguments": {"count": value}}

    mismatch = _param_header_mismatch({"Mcp-Param-Count": "5"}, params, _regional_registry())

    assert mismatch is not None
    assert "safe integer range" not in mismatch


@pytest.mark.unit
def test_numeric_header_matches_bounds_hostile_exponent() -> None:
    assert _numeric_header_matches("5e999999999", 5) is None


@pytest.mark.unit
def test_param_header_mismatch_survives_very_long_exponent() -> None:
    params = {"name": "regional", "arguments": {"count": 5}}

    mismatch = _param_header_mismatch({"Mcp-Param-Count": "5e" + "9" * 5000}, params, _regional_registry())

    assert mismatch is not None


@pytest.mark.unit
def test_param_header_mismatch_accepts_fractional_float_text() -> None:
    params = {"name": "regional", "arguments": {"count": 0.1}}

    assert _param_header_mismatch({"Mcp-Param-Count": "0.1"}, params, _regional_registry()) is None
    assert _param_header_mismatch({"Mcp-Param-Count": "0.2"}, params, _regional_registry()) is not None


@pytest.mark.unit
def test_param_header_mismatch_leaves_booleans_as_text() -> None:
    params = {"name": "regional", "arguments": {"count": True}}

    assert _param_header_mismatch({"Mcp-Param-Count": "true"}, params, _regional_registry()) is None
    assert _param_header_mismatch({"Mcp-Param-Count": "1"}, params, _regional_registry()) is not None


@pytest.mark.integration
@pytest.mark.asyncio
async def test_mcp_param_header_integer_beyond_safe_range_is_header_mismatch(
    stateless_client: httpx2.AsyncClient,
) -> None:
    headers = _headers("tools/call", "regional", **{"Mcp-Param-Region": "eu", "Mcp-Param-Count": str(2**53)})

    response = await _post(
        stateless_client, "tools/call", _params(name="regional", arguments={"region": "eu", "count": 2**53}), headers
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == -32020
    assert "9007199254740991" in response.json()["error"]["message"]
