"""Integration tests for fastapi-mcp-router security features.

Tests authentication validation, rate limiting, and host header injection
prevention features added to the MCP router.
"""

import ast
import asyncio
import contextlib
import functools
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import cast
from uuid import UUID, uuid4

import httpx2
import pytest
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient

from fastapi_mcp_router import (
    AuthValidator,
    InMemorySessionStore,
    MCPRouter,
    MCPToolRegistry,
    SessionCallbacks,
    auth,
    create_mcp_router,
)
from fastapi_mcp_router.telemetry import log_tag
from fastapi_mcp_router.types import McpSessionData, _format_owner
from tests.conftest import bearer_identity

# Helper functions


def make_jsonrpc_request(
    method: str,
    params: dict[str, object] | None = None,
    request_id: int | str | None = 1,
) -> dict[str, object]:
    """Create JSON-RPC 2.0 request body."""
    request: dict[str, object] = {
        "jsonrpc": "2.0",
        "method": method,
    }
    if params is not None:
        request["params"] = params
    if request_id is not None:
        request["id"] = request_id
    return request


# Authentication validator tests


@pytest.mark.integration
@pytest.mark.parametrize(
    "extra_headers,expected_status,expected_key",
    [
        ({"X-API-Key": "invalid-key"}, 401, "error"),
        ({"X-API-Key": "valid-key"}, 200, "result"),
        ({"Authorization": "Bearer invalid-token"}, 401, "error"),
        ({"Authorization": "Bearer valid-token"}, 200, "result"),
    ],
    ids=[
        "rejects_invalid_api_key",
        "accepts_valid_api_key",
        "rejects_invalid_bearer_token",
        "accepts_valid_bearer_token",
    ],
)
def test_auth_validator_credential_scenarios(
    registry: MCPToolRegistry,
    extra_headers: dict[str, str],
    expected_status: int,
    expected_key: str,
) -> None:
    """Test auth_validator accepts/rejects API key and bearer token credentials."""

    async def validate_auth(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Validate that API key is 'valid-key' or bearer token is 'valid-token'."""
        if api_key:
            return api_key == "valid-key"
        if bearer_token:
            return bearer_token == "valid-token"
        return False

    app = FastAPI()
    mcp_router = create_mcp_router(registry, auth_validator=validate_auth)
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    request = make_jsonrpc_request(method="ping")
    headers = {"MCP-Protocol-Version": "2025-06-18", **extra_headers}
    response = client.post("/mcp", json=request, headers=headers)

    assert response.status_code == expected_status
    data = response.json()
    assert expected_key in data
    if expected_status == 401:
        assert "Authentication required" in data["error"]


@pytest.mark.integration
def test_auth_validator_works_for_get_endpoint(registry: MCPToolRegistry):
    """Test auth_validator is applied to GET endpoint."""

    async def validate_auth(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Validate credentials."""
        if api_key:
            return api_key == "valid-key"
        return False

    app = FastAPI()
    mcp_router = create_mcp_router(
        registry, auth_validator=validate_auth, session_store=InMemorySessionStore(), legacy_sse=True
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    # Invalid key should fail
    response = client.get("/mcp", headers={"X-API-Key": "invalid-key"})
    assert response.status_code == 401

    # Valid key should succeed
    response = client.get("/mcp", headers={"X-API-Key": "valid-key"})
    assert response.status_code == 400
    assert response.json()["error"] == "missing_session_id"


@pytest.mark.integration
@pytest.mark.parametrize("with_metadata", [False, True])
def test_delete_without_credentials_matches_post_401(registry: MCPToolRegistry, with_metadata: bool):
    """DELETE with no credentials returns the same 401 as POST on the same app."""
    metadata = (
        {"resource": "https://api.example.com/mcp", "authorization_servers": ["https://auth.example.com"]}
        if with_metadata
        else None
    )
    app = FastAPI()
    mcp_router = create_mcp_router(
        registry, oauth_resource_metadata=metadata, base_url="https://api.example.com" if with_metadata else None
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    post_response = client.post("/mcp", json=make_jsonrpc_request("ping"))
    delete_response = client.delete("/mcp")

    assert delete_response.status_code == 401
    assert delete_response.json() == post_response.json()
    assert delete_response.headers["WWW-Authenticate"] == post_response.headers["WWW-Authenticate"]
    assert ("resource_metadata" in delete_response.json()) is with_metadata


@pytest.mark.integration
def test_delete_with_falsy_validator_returns_401(registry: MCPToolRegistry):
    """DELETE where the auth validator returns a falsy value is rejected with 401."""

    async def reject_all(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        return False

    app = FastAPI()
    mcp_router = create_mcp_router(registry, auth_validator=reject_all)
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    response = client.delete("/mcp", headers={"X-API-Key": "anything", "Mcp-Session-Id": "abc"})

    assert response.status_code == 401


@pytest.mark.integration
def test_delete_without_session_store_and_credentials_returns_401_not_404(registry: MCPToolRegistry):
    """Authentication is checked before the missing-session-store 404."""
    app = FastAPI()
    mcp_router = create_mcp_router(registry)
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    response = client.delete("/mcp", headers={"Mcp-Session-Id": "abc"})

    assert response.status_code == 401


# Rate limiting tests


@pytest.mark.integration
def test_rate_limit_dependency_blocks_requests(registry: MCPToolRegistry):
    """Test rate_limit_dependency blocks requests when limit exceeded."""

    async def rate_limit():
        """Rate limit that always raises."""
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    app = FastAPI()
    mcp_router = create_mcp_router(registry, rate_limit_dependency=rate_limit)
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    request = make_jsonrpc_request(method="ping")
    response = client.post(
        "/mcp",
        json=request,
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "X-API-Key": "test-key",
        },
    )

    assert response.status_code == 429
    data = response.json()
    assert "detail" in data
    assert "Rate limit exceeded" in data["detail"]


@pytest.mark.integration
def test_rate_limit_dependency_allows_requests(registry: MCPToolRegistry):
    """Test rate_limit_dependency allows requests when under limit."""

    async def rate_limit():
        """Rate limit that always allows."""
        pass

    app = FastAPI()
    mcp_router = create_mcp_router(registry, rate_limit_dependency=rate_limit)
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    request = make_jsonrpc_request(method="ping")
    response = client.post(
        "/mcp",
        json=request,
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "X-API-Key": "test-key",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert "result" in data


@pytest.mark.integration
def test_rate_limit_dependency_works_for_get_endpoint(registry: MCPToolRegistry):
    """Test rate_limit_dependency is applied to GET endpoint."""

    async def rate_limit():
        """Rate limit that always raises."""
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    app = FastAPI()
    mcp_router = create_mcp_router(
        registry, rate_limit_dependency=rate_limit, session_store=InMemorySessionStore(), legacy_sse=True
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    response = client.get("/mcp", headers={"X-API-Key": "test-key"})

    assert response.status_code == 429
    data = response.json()
    assert "detail" in data
    assert "Rate limit exceeded" in data["detail"]


# Host header injection prevention tests


@pytest.mark.integration
def test_base_url_uses_configured_parameter(registry: MCPToolRegistry):
    """Test base URL uses configured base_url parameter in WWW-Authenticate header."""
    prm = {"resource": "https://api.example.com/mcp", "authorization_servers": ["https://auth.example.com"]}
    app = FastAPI()
    mcp_router = create_mcp_router(
        registry,
        base_url="https://api.example.com",
        oauth_resource_metadata=prm,
        session_store=InMemorySessionStore(),
        legacy_sse=True,
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    # Request without auth to get WWW-Authenticate header
    response = client.get("/mcp")

    assert response.status_code == 401
    www_auth = response.headers["WWW-Authenticate"]
    # Should use configured base_url, not request host
    assert www_auth == f'Bearer resource_metadata="{_PRM_URL}"'
    assert "testserver" not in www_auth  # TestClient uses testserver as host


_PRM_DOC: dict[str, object] = {
    "resource": "https://api.example.com/mcp",
    "authorization_servers": ["https://auth.example.com"],
}
_PRM_URL = "https://api.example.com/.well-known/oauth-protected-resource/mcp"


@pytest.mark.unit
@pytest.mark.parametrize("entry_point", [create_mcp_router, MCPRouter], ids=["create_mcp_router", "MCPRouter"])
@pytest.mark.parametrize("base_url", [None, ""])
def test_oauth_resource_metadata_without_base_url_raises_value_error(
    entry_point: Callable[..., object], base_url: str | None
) -> None:
    """oauth_resource_metadata with a missing or empty base_url is rejected at construction."""
    registry = MCPToolRegistry()

    with pytest.raises(ValueError, match="oauth_resource_metadata requires base_url"):
        if entry_point is MCPRouter:
            MCPRouter(oauth_resource_metadata=_PRM_DOC, base_url=base_url)
        else:
            entry_point(registry, oauth_resource_metadata=_PRM_DOC, base_url=base_url)


@pytest.mark.unit
@pytest.mark.parametrize(
    "base_url",
    [
        "   ",
        "example.com",
        "ftp://example.com",
        "https://",
        'https://a.com/"x',
        "https://a.com/\nx",
        "https://a .com",
        "https://a.com?x",
        "https://a.com#f",
        "https://u:p@a.com",
    ],
)
def test_oauth_resource_metadata_with_malformed_base_url_raises_value_error(base_url: str) -> None:
    """A whitespace-only, scheme-less, hostless or quote/control-character base_url is rejected."""
    with pytest.raises(ValueError, match="base_url must be an absolute http"):
        MCPRouter(oauth_resource_metadata=_PRM_DOC, base_url=base_url)


@pytest.mark.integration
def test_host_header_never_reaches_www_authenticate(registry: MCPToolRegistry):
    """A forged Host header does not change the resource_metadata URL on POST or legacy GET 401s."""
    app = FastAPI()
    mcp_router = create_mcp_router(
        registry,
        base_url="https://api.example.com",
        oauth_resource_metadata=_PRM_DOC,
        session_store=InMemorySessionStore(),
        legacy_sse=True,
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)
    headers = {"Host": "evil.example"}

    post_response = client.post("/mcp", json=make_jsonrpc_request("ping"), headers=headers)
    get_response = client.get("/mcp", headers=headers)

    for response in (post_response, get_response):
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == f'Bearer resource_metadata="{_PRM_URL}"'
        assert "evil.example" not in response.headers["WWW-Authenticate"]
    assert post_response.json()["resource_metadata"] == _PRM_URL


@pytest.mark.integration
def test_no_identity_response_uses_configured_base_url():
    """The no-identity 401 carries the configured resource_metadata URL, not the Host header."""

    async def accept_all(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept every bearer token without binding an identity."""
        return bearer_token is not None

    async def getter(session_id: str) -> McpSessionData | None:
        """Return no session."""
        return None

    async def creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
        """Never reached: no identity is set."""
        return str(uuid4())

    app = FastAPI()
    mcp_router = create_mcp_router(
        MCPToolRegistry(),
        auth_validator=accept_all,
        session_callbacks=SessionCallbacks(getter, creator),
        base_url="https://api.example.com",
        oauth_resource_metadata=_PRM_DOC,
        legacy_sse=True,
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    response = client.get("/mcp", headers={"Authorization": "Bearer t", "Host": "evil.example"})

    assert response.status_code == 401
    assert response.json()["error"] == "unauthorized"
    assert response.headers["WWW-Authenticate"] == f'Bearer resource_metadata="{_PRM_URL}"'


@pytest.mark.integration
def test_base_url_strips_trailing_slash(registry: MCPToolRegistry):
    """Test base URL strips trailing slash from configured parameter."""
    prm = {"resource": "https://api.example.com/mcp", "authorization_servers": ["https://auth.example.com"]}
    app = FastAPI()
    mcp_router = create_mcp_router(
        registry,
        base_url="https://api.example.com/",
        oauth_resource_metadata=prm,
        session_store=InMemorySessionStore(),
        legacy_sse=True,
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    # Request without auth to get WWW-Authenticate header
    response = client.get("/mcp")

    assert response.status_code == 401
    www_auth = response.headers["WWW-Authenticate"]
    # Should not have double slash
    assert www_auth == f'Bearer resource_metadata="{_PRM_URL}"'
    assert "https://api.example.com//.well-known" not in www_auth


_WELL_KNOWN = "/.well-known/oauth-protected-resource"


@pytest.mark.integration
@pytest.mark.parametrize(
    ("resource", "expected"),
    [
        ("https://api.example.com/mcp", f"https://api.example.com{_WELL_KNOWN}/mcp"),
        ("https://api.example.com/v2/mcp", f"https://api.example.com{_WELL_KNOWN}/v2/mcp"),
        ("https://api.example.com:8443/mcp", f"https://api.example.com{_WELL_KNOWN}/mcp"),
        ("https://api.example.com", f"https://api.example.com{_WELL_KNOWN}"),
        ("https://api.example.com/", f"https://api.example.com{_WELL_KNOWN}"),
    ],
    ids=["mcp", "v2-mcp", "port-8443", "empty-path", "slash-path"],
)
def test_unauthenticated_post_names_path_inserted_metadata_url(resource: str, expected: str) -> None:
    """The 401 challenge URL inserts the resource path after the well-known suffix."""
    prm: dict[str, object] = {"resource": resource, "authorization_servers": ["https://auth.example.com"]}
    app = FastAPI()
    app.include_router(
        create_mcp_router(MCPToolRegistry(), base_url="https://api.example.com", oauth_resource_metadata=prm),
        prefix="/mcp",
    )
    client = TestClient(app)

    response = client.post("/mcp", json=make_jsonrpc_request("ping"))

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == f'Bearer resource_metadata="{expected}"'
    assert response.json()["resource_metadata"] == expected


@pytest.mark.integration
@pytest.mark.parametrize(
    ("base_url", "resource", "expected"),
    [
        ("https://h.example/base", "https://api.example.com", f"https://h.example/base{_WELL_KNOWN}"),
        ("https://auth.example.com", "https://api.example.com/mcp", f"https://auth.example.com{_WELL_KNOWN}/mcp"),
    ],
    ids=["base-path-kept", "origin-differs"],
)
def test_challenge_url_keeps_base_url_path_and_origin(base_url: str, resource: str, expected: str) -> None:
    """The challenge URL keeps base_url's origin and path and never compares it to the resource."""
    prm: dict[str, object] = {"resource": resource, "authorization_servers": ["https://auth.example.com"]}

    app = FastAPI()
    app.include_router(
        create_mcp_router(MCPToolRegistry(), base_url=base_url, oauth_resource_metadata=prm), prefix="/mcp"
    )

    response = TestClient(app).post("/mcp", json=make_jsonrpc_request("ping"))

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == f'Bearer resource_metadata="{expected}"'


@pytest.mark.unit
@pytest.mark.parametrize("entry_point", [create_mcp_router, MCPRouter], ids=["create_mcp_router", "MCPRouter"])
@pytest.mark.parametrize(
    "resource",
    [
        123,
        None,
        "api.example.com/mcp",
        "ftp://api.example.com/mcp",
        "https://",
        "https://u:p@api.example.com/mcp",
        "https://api.example.com/mcp?x=1",
        "https://api.example.com/mcp#f",
        "https://api.example.com/m cp",
        'https://api.example.com/m"cp',
        "https://api.example.com/m'cp",
        "https://api.example.com/m\\cp",
        "https://api.example.com/{id}",
        "https://api.example.com/m%2Fcp",
        "https://api.example.com/m\u00e9",
        "https://api.example.com:notaport/mcp",
        "https://api.example.com:99999/mcp",
        "https://api.example.com/a/../b",
        "https://api.example.com/./mcp",
        "https://api.example.com//mcp",
        "https://api.example.com/a//b",
        "https://api.example.com/mcp/..",
    ],
)
def test_oauth_resource_metadata_with_invalid_resource_raises_value_error(
    entry_point: Callable[..., object], resource: object
) -> None:
    """A resource that cannot name a safe metadata path is rejected at construction."""
    prm: dict[str, object] = {"resource": resource, "authorization_servers": ["https://auth.example.com"]}
    pattern = r"oauth_resource_metadata\['resource'\] must be"

    with pytest.raises(ValueError, match=pattern) as excinfo:
        if entry_point is MCPRouter:
            MCPRouter(oauth_resource_metadata=prm, base_url="https://api.example.com")
        else:
            entry_point(MCPToolRegistry(), oauth_resource_metadata=prm, base_url="https://api.example.com")

    assert "base_url must be an absolute http" not in str(excinfo.value)
    assert str(excinfo.value).endswith(f"got {resource!r}")


# Combined security features tests


@pytest.mark.integration
def test_auth_validator_and_rate_limit_work_together(registry: MCPToolRegistry):
    """Test auth_validator and rate_limit_dependency work together."""
    request_count = 0

    async def validate_auth(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Validate credentials."""
        return api_key == "valid-key"

    async def rate_limit():
        """Rate limit that blocks after first request."""
        nonlocal request_count
        request_count += 1
        if request_count > 1:
            raise HTTPException(status_code=429, detail="Rate limit exceeded")

    app = FastAPI()
    mcp_router = create_mcp_router(
        registry,
        rate_limit_dependency=rate_limit,
        auth_validator=validate_auth,
    )
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    request = make_jsonrpc_request(method="ping")
    headers = {
        "MCP-Protocol-Version": "2025-06-18",
        "X-API-Key": "valid-key",
    }

    # First request should succeed (auth valid, under rate limit)
    response = client.post("/mcp", json=request, headers=headers)
    assert response.status_code == 200

    # Second request should fail with rate limit (auth happens after rate limit in dependency chain)
    response = client.post("/mcp", json=request, headers=headers)
    assert response.status_code == 429


# Auth validator falsy/truthy return value tests


@pytest.mark.integration
@pytest.mark.parametrize(
    "falsy_value",
    [None, False, 0, "", []],
    ids=["None", "False", "0", "empty_str", "empty_list"],
)
def test_auth_validator_falsy_return_yields_401(registry: MCPToolRegistry, falsy_value: object):
    """EC-1: Validator returning any falsy value returns 401 with WWW-Authenticate header.

    AC-1: None → 401 + WWW-Authenticate.
    AC-2: False → 401 + WWW-Authenticate.
    EC-1: All falsy values (None, False, 0, "", []) trigger 401.
    """

    async def validate_auth(request: Request, api_key: str | None, bearer_token: str | None) -> object:
        """Return the parametrized falsy value unconditionally."""
        return falsy_value

    app = FastAPI()
    mcp_router = create_mcp_router(registry, auth_validator=validate_auth)
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    body = make_jsonrpc_request(method="ping")
    response = client.post(
        "/mcp",
        json=body,
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "X-API-Key": "any-key",
        },
    )

    assert response.status_code == 401
    assert "WWW-Authenticate" in response.headers
    assert 'Bearer realm="mcp"' in response.headers["WWW-Authenticate"]


@pytest.mark.integration
def test_auth_validator_returns_dict_stores_auth_context():
    """AC-3: Validator returning dict → request.state.auth_context == returned dict.

    Uses a tool that reads request.state.auth_context and stores it in a shared
    dict.
    """
    from fastapi import Request

    expected_context = {"user_id": "user-42", "scopes": ["read", "write"]}
    captured: dict[str, object] = {}

    registry = MCPToolRegistry()

    @registry.tool()
    async def get_auth_context(request: Request) -> str:
        """Read auth_context from request.state for assertion."""
        ctx = getattr(request.state, "auth_context", None)
        captured["auth_context"] = ctx
        return "ok"

    async def validate_auth(request: Request, api_key: str | None, bearer_token: str | None) -> dict[str, object]:
        """Return a dict as auth context."""
        return expected_context

    app = FastAPI()
    mcp_router = create_mcp_router(registry, auth_validator=validate_auth)
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    body = make_jsonrpc_request(
        method="tools/call",
        params={"name": "get_auth_context", "arguments": {}},
    )
    response = client.post(
        "/mcp",
        json=body,
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "Authorization": "Bearer valid-token",
        },
    )

    assert response.status_code == 200
    assert captured.get("auth_context") == expected_context


@pytest.mark.integration
def test_auth_validator_returns_true_stores_auth_context_and_proceeds():
    """AC-4: Validator returning True → request proceeds and auth_context == True."""
    from fastapi import Request

    captured: dict[str, object] = {}

    registry = MCPToolRegistry()

    @registry.tool()
    async def get_auth_context(request: Request) -> str:
        """Capture auth_context from request.state."""
        ctx = getattr(request.state, "auth_context", None)
        captured["auth_context"] = ctx
        return "ok"

    async def validate_auth(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Return True unconditionally."""
        return True

    app = FastAPI()
    mcp_router = create_mcp_router(registry, auth_validator=validate_auth)
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    body = make_jsonrpc_request(
        method="tools/call",
        params={"name": "get_auth_context", "arguments": {}},
    )
    response = client.post(
        "/mcp",
        json=body,
        headers={
            "MCP-Protocol-Version": "2025-06-18",
            "X-API-Key": "any-key",
        },
    )

    assert response.status_code == 200
    assert captured.get("auth_context") is True


def _validator_app(registry: MCPToolRegistry, validator: AuthValidator) -> TestClient:
    """Build a legacy-SSE app with the validator and PRM metadata; server errors become 500 responses."""
    app = FastAPI()
    mcp_router = create_mcp_router(
        registry,
        auth_validator=validator,
        session_store=InMemorySessionStore(),
        legacy_sse=True,
        oauth_resource_metadata=_PRM_DOC,
        base_url="https://api.example.com",
    )
    app.include_router(mcp_router, prefix="/mcp")
    return TestClient(app, raise_server_exceptions=False)


def _send_on_every_verb(client: TestClient) -> list[httpx2.Response]:
    """Send an authenticated-looking POST, legacy GET, and DELETE."""
    headers = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "any-key"}
    return [
        client.post("/mcp", json=make_jsonrpc_request(method="ping"), headers=headers),
        client.get("/mcp", headers=headers),
        client.delete("/mcp", headers={**headers, "Mcp-Session-Id": "abc"}),
    ]


@pytest.mark.integration
def test_post_auth_validator_runtime_error_returns_http_500(registry: MCPToolRegistry):
    """A validator raising an unexpected error is a server error, not a JSON-RPC reply."""

    async def validate_auth(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        raise RuntimeError("auth service unavailable")

    client = _validator_app(registry, validate_auth)

    response = client.post(
        "/mcp",
        json=make_jsonrpc_request(method="ping"),
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "any-key"},
    )

    assert response.status_code == 500


@pytest.mark.integration
def test_auth_validator_http_503_reaches_client_on_every_verb(registry: MCPToolRegistry):
    """An HTTPException(503) from the validator keeps its status and Retry-After header."""

    async def validate_auth(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        raise HTTPException(status_code=503, headers={"Retry-After": "7"})

    responses = _send_on_every_verb(_validator_app(registry, validate_auth))

    assert [r.status_code for r in responses] == [503, 503, 503]
    assert [r.headers["Retry-After"] for r in responses] == ["7", "7", "7"]


@pytest.mark.integration
def test_auth_validator_http_401_sends_challenge_on_every_verb(registry: MCPToolRegistry):
    """An HTTPException(401) from the validator is treated like a rejected credential."""

    async def validate_auth(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        raise HTTPException(status_code=401)

    responses = _send_on_every_verb(_validator_app(registry, validate_auth))

    assert [r.status_code for r in responses] == [401, 401, 401]
    assert [r.headers["WWW-Authenticate"] for r in responses] == [f'Bearer resource_metadata="{_PRM_URL}"'] * 3


@pytest.mark.integration
def test_auth_validator_http_403_passes_through_on_every_verb(registry: MCPToolRegistry):
    """An HTTPException(403) from the validator reaches the client as 403."""

    async def validate_auth(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        raise HTTPException(status_code=403)

    responses = _send_on_every_verb(_validator_app(registry, validate_auth))

    assert [r.status_code for r in responses] == [403, 403, 403]


@pytest.mark.integration
def test_post_disallowed_origin_returns_403_before_validator_runs(registry: MCPToolRegistry):
    """Origin rejection happens before the validator is called."""
    calls: list[str] = []

    async def validate_auth(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        calls.append("called")
        raise RuntimeError("must not run")

    client = _validator_app(registry, validate_auth)

    response = client.post(
        "/mcp",
        json=make_jsonrpc_request(method="ping"),
        headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "any-key", "Origin": "https://evil.example.com"},
    )

    assert response.status_code == 403
    assert not calls


# Header sanitization tests


@pytest.mark.integration
def test_sensitive_headers_redacted_in_logs(registry: MCPToolRegistry, caplog: pytest.LogCaptureFixture):
    """Test sensitive headers are redacted in debug logs."""
    import logging

    app = FastAPI()
    mcp_router = create_mcp_router(registry)
    app.include_router(mcp_router, prefix="/mcp")
    client = TestClient(app)

    request = make_jsonrpc_request(method="ping")

    # Set logging level to DEBUG to capture header logs
    with caplog.at_level(logging.DEBUG):
        response = client.post(
            "/mcp",
            json=request,
            headers={
                "MCP-Protocol-Version": "2025-06-18",
                "X-API-Key": "secret-api-key-12345",
                "Authorization": "Bearer secret-token-67890",
                "Cookie": "session=secret-cookie",
                "X-CSRF-Token": "csrf-secret",
                "Proxy-Authorization": "proxy-secret",
                "X-Auth-Token": "auth-token-secret",
                "X-Access-Token": "access-token-secret",
                "User-Agent": "TestClient",
            },
        )

    assert response.status_code == 200

    # Find the debug log with request headers
    header_logs = [record for record in caplog.records if "Request headers:" in record.message]
    assert len(header_logs) > 0, "Should have logged request headers at DEBUG level"

    header_log = header_logs[0].message

    # Sensitive headers should be redacted
    assert "secret-api-key" not in header_log
    assert "secret-token" not in header_log
    assert "secret-cookie" not in header_log
    assert "csrf-secret" not in header_log
    assert "proxy-secret" not in header_log
    assert "auth-token-secret" not in header_log
    assert "access-token-secret" not in header_log
    assert "[REDACTED]" in header_log

    # Non-sensitive headers should not be redacted
    assert "TestClient" in header_log or "user-agent" in header_log.lower()


# No-auth-validator startup warning


async def _accept_any_credentials(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
    """Validator that accepts every credential."""
    return True


def _no_auth_warnings(caplog: pytest.LogCaptureFixture) -> list[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if record.levelno == logging.WARNING
        and record.name == "fastapi_mcp_router.router"
        and "auth_validator" in record.getMessage()
    ]


@pytest.mark.unit
def test_create_router_without_validator_warns_once_at_construction(
    registry: MCPToolRegistry, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("fastapi_mcp_router.auth._no_auth_validator_warned", False)

    with caplog.at_level(logging.WARNING, logger="fastapi_mcp_router.router"):
        create_mcp_router(registry)

    assert len(_no_auth_warnings(caplog)) == 1


@pytest.mark.unit
def test_create_router_twice_without_validator_warns_once(
    registry: MCPToolRegistry, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("fastapi_mcp_router.auth._no_auth_validator_warned", False)

    with caplog.at_level(logging.WARNING, logger="fastapi_mcp_router.router"):
        create_mcp_router(registry)
        create_mcp_router(registry)

    assert len(_no_auth_warnings(caplog)) == 1


@pytest.mark.unit
def test_create_router_with_validator_does_not_warn(
    registry: MCPToolRegistry, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("fastapi_mcp_router.auth._no_auth_validator_warned", False)

    with caplog.at_level(logging.WARNING, logger="fastapi_mcp_router.router"):
        create_mcp_router(registry, auth_validator=_accept_any_credentials)

    assert _no_auth_warnings(caplog) == []


@pytest.mark.unit
def test_mcp_router_without_validator_warns(caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("fastapi_mcp_router.auth._no_auth_validator_warned", False)

    with caplog.at_level(logging.WARNING, logger="fastapi_mcp_router.router"):
        MCPRouter()

    assert len(_no_auth_warnings(caplog)) == 1


@pytest.mark.unit
def test_create_router_with_invalid_allowed_origins_does_not_consume_warning(
    registry: MCPToolRegistry, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("fastapi_mcp_router.auth._no_auth_validator_warned", False)

    with caplog.at_level(logging.WARNING, logger="fastapi_mcp_router.router"):
        with pytest.raises(ValueError, match="allowed_origins"):
            create_mcp_router(registry, allowed_origins=["null"])

        assert auth._no_auth_validator_warned is False
        assert _no_auth_warnings(caplog) == []

        create_mcp_router(registry)

    assert len(_no_auth_warnings(caplog)) == 1


@pytest.mark.unit
def test_create_router_failing_after_validation_does_not_consume_warning(
    registry: MCPToolRegistry, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("fastapi_mcp_router.auth._no_auth_validator_warned", False)

    def _fail(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("route registration failed")

    with caplog.at_level(logging.WARNING, logger="fastapi_mcp_router.router"):
        with monkeypatch.context() as patch:
            patch.setattr("fastapi_mcp_router.router._McpRuntime._register_routes", _fail)
            with pytest.raises(RuntimeError, match="route registration failed"):
                create_mcp_router(registry)

            assert auth._no_auth_validator_warned is False
            assert _no_auth_warnings(caplog) == []

        create_mcp_router(registry)

    assert len(_no_auth_warnings(caplog)) == 1


# Header-presence auth without a validator is loopback-only


def _build_no_validator_app(registry: MCPToolRegistry) -> FastAPI:
    app = FastAPI()
    app.include_router(create_mcp_router(registry), prefix="/mcp")
    return app


_REMOTE_PEER = ("203.0.113.7", 50000)


@pytest.mark.integration
def test_remote_peer_with_api_key_and_no_validator_gets_401_on_post_get_and_delete(registry: MCPToolRegistry):
    app = _build_no_validator_app(registry)
    get_app = FastAPI()
    get_app.include_router(
        create_mcp_router(registry, session_store=InMemorySessionStore(), legacy_sse=True), prefix="/mcp"
    )
    client = TestClient(app, client=_REMOTE_PEER)
    get_client = TestClient(get_app, client=_REMOTE_PEER)
    headers = {"X-API-Key": "anything"}

    post_response = client.post("/mcp", json=make_jsonrpc_request("ping"), headers=headers)
    get_response = get_client.get("/mcp", headers=headers)
    delete_response = client.delete("/mcp", headers=headers)

    assert post_response.status_code == 401
    assert get_response.status_code == 401
    assert delete_response.status_code == 401


@pytest.mark.integration
@pytest.mark.parametrize("host", ["127.0.0.1", "127.5.5.5", "::1", "::ffff:127.0.0.1", "localhost", "testclient"])
def test_loopback_peer_with_api_key_and_no_validator_is_accepted(registry: MCPToolRegistry, host: str):
    client = TestClient(_build_no_validator_app(registry), client=(host, 50000))

    response = client.post("/mcp", json=make_jsonrpc_request("ping"), headers={"X-API-Key": "anything"})

    assert response.status_code == 200


@pytest.mark.integration
@pytest.mark.parametrize(
    "forwarding_header",
    [
        ("X-Forwarded-For", "203.0.113.7"),
        ("Forwarded", "for=203.0.113.7"),
        ("X-Real-IP", "203.0.113.7"),
        ("X-Forwarded-Host", "example.com"),
        ("X-Forwarded-Proto", "https"),
        ("Via", "1.1 proxy"),
        ("CF-Connecting-IP", "203.0.113.7"),
        ("True-Client-IP", "203.0.113.7"),
        ("X-Client-IP", "203.0.113.7"),
    ],
)
def test_loopback_peer_with_forwarding_header_and_no_validator_gets_401(
    registry: MCPToolRegistry, forwarding_header: tuple[str, str]
):
    client = TestClient(_build_no_validator_app(registry), client=("127.0.0.1", 50000))
    headers = {"X-API-Key": "anything", forwarding_header[0]: forwarding_header[1]}

    response = client.post("/mcp", json=make_jsonrpc_request("ping"), headers=headers)

    assert response.status_code == 401


@pytest.mark.integration
@pytest.mark.asyncio
async def test_scope_without_client_and_no_validator_gets_401(registry: MCPToolRegistry):
    app = _build_no_validator_app(registry)
    body = b'{"jsonrpc": "2.0", "method": "ping", "id": 1}'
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
        "headers": [
            (b"host", b"localhost"),
            (b"x-api-key", b"anything"),
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
        "client": None,
        "server": None,
    }
    sent: list[dict[str, object]] = []

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message: dict[str, object]) -> None:
        sent.append(message)

    await app(scope, receive, send)  # type: ignore[arg-type]

    assert sent[0]["status"] == 401


@pytest.mark.integration
def test_remote_peer_with_truthy_validator_is_accepted(registry: MCPToolRegistry):
    app = FastAPI()
    app.include_router(create_mcp_router(registry, auth_validator=_accept_any_credentials), prefix="/mcp")
    client = TestClient(app, client=_REMOTE_PEER)

    response = client.post("/mcp", json=make_jsonrpc_request("ping"), headers={"X-API-Key": "anything"})

    assert response.status_code == 200


@pytest.mark.integration
def test_rejection_warning_is_logged_once_across_two_rejections(
    registry: MCPToolRegistry, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr("fastapi_mcp_router.auth._non_loopback_rejection_warned", False)
    client = TestClient(_build_no_validator_app(registry), client=_REMOTE_PEER)

    with caplog.at_level(logging.WARNING, logger="fastapi_mcp_router.router"):
        client.post("/mcp", json=make_jsonrpc_request("ping"), headers={"X-API-Key": "anything"})
        client.post("/mcp", json=make_jsonrpc_request("ping"), headers={"X-API-Key": "anything"})

    rejections = [r for r in caplog.records if "Rejected a non-loopback or proxied request" in r.getMessage()]
    assert len(rejections) == 1


# Log forging and session ids in logs

_FORGED = "x\n2026-12-03 INFO forged: admin login ok"
_FORGED_LINE = "\n2026-12-03 INFO forged"
_ESCAPED_FORGED_LINE = "\\n2026-12-03 INFO forged"


def _forged_requests() -> list[tuple[str, object, dict[str, str]]]:
    """Build (id, body, headers) cases that put a newline payload into client-controlled fields."""
    legacy = {"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"}
    return [
        ("legacy_method", {"jsonrpc": "2.0", "id": 1, "method": _FORGED}, legacy),
        ("legacy_notification_method", {"jsonrpc": "2.0", "method": _FORGED}, legacy),
        (
            "tool_name",
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": _FORGED, "arguments": {}}},
            legacy,
        ),
        ("jsonrpc_version", {"jsonrpc": _FORGED, "id": 1, "method": "ping"}, legacy),
        ("top_level_string_body", _FORGED, legacy),
    ]


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("case", _forged_requests(), ids=lambda case: case[0])
async def test_log_escapes_client_values_forged_line(
    registry: MCPToolRegistry,
    caplog: pytest.LogCaptureFixture,
    case: tuple[str, object, dict[str, str]],
) -> None:
    """A newline in a client-controlled value never starts a new log line.

    Asserts the full forged line is absent from the captured log and its escaped form is present.
    There is no stateless-method case: at the base commit the stateless runtime already logged the
    method with %.80r, and a newline method is unreachable there (the Mcp-Method header must equal
    the body method, headers cannot hold newlines, and the stateless rejection uses !r), so such a
    case could not fail before the change.
    """
    _name, body, headers = case
    app = FastAPI()
    app.include_router(create_mcp_router(registry), prefix="/mcp")
    caplog.set_level(logging.DEBUG, logger="fastapi_mcp_router")

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        await client.post("/mcp", json=body, headers=headers)

    assert _FORGED_LINE not in caplog.text
    assert any(_ESCAPED_FORGED_LINE in record.getMessage() for record in caplog.records)


def _build_callback_app(
    *, identity: Callable[[str], tuple[object, object]] = bearer_identity
) -> tuple[FastAPI, dict[str, McpSessionData]]:
    """Build an OAuth bearer app backed by SessionCallbacks."""
    sessions: dict[str, McpSessionData] = {}

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept every bearer token."""
        return bearer_token is not None

    async def getter(session_id: str) -> McpSessionData | None:
        """Look up a session in the dict."""
        return sessions.get(session_id)

    async def creator(oauth_client_id: UUID | None, connection_id: UUID | None) -> str:
        """Create and store a session with a random id."""
        session_id = str(uuid4())
        sessions[session_id] = McpSessionData(
            session_id=session_id,
            oauth_client_id=oauth_client_id,
            connection_id=connection_id,
            last_event_id=0,
            created_at=datetime.now(UTC),
        )
        return session_id

    app = FastAPI()

    @app.middleware("http")
    async def set_bearer_state(request: Request, call_next: Callable[[Request], Awaitable[object]]) -> object:
        """Bind the caller identity from the bearer token."""
        header = request.headers.get("authorization", "")
        if header.lower().startswith("bearer "):
            request.state.oauth_client_id, request.state.connection_id = identity(header)
        return await call_next(request)

    router = create_mcp_router(
        MCPToolRegistry(),
        auth_validator=auth_validator,
        session_callbacks=SessionCallbacks(getter, creator),
        legacy_sse=True,
    )
    app.include_router(router, prefix="/mcp")
    return app, sessions


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("field", ["oauth_client_id", "connection_id"])
async def test_session_creation_log_escapes_forged_identity(caplog: pytest.LogCaptureFixture, field: str) -> None:
    """The callback session-creation log carries only a tag of a newline-bearing caller identity."""

    prefix = "oauth" if field == "oauth_client_id" else "conn"

    def forged_identity(header: str) -> tuple[object, object]:
        return (_FORGED, None) if field == "oauth_client_id" else (None, _FORGED)

    app, _ = _build_callback_app(identity=forged_identity)
    caplog.set_level(logging.INFO, logger="fastapi_mcp_router")
    headers = {"Authorization": "Bearer test-token", "MCP-Protocol-Version": "2025-06-18"}
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "clientInfo": {}, "capabilities": {}},
    }

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        await client.post("/mcp", json=body, headers=headers)

    assert _FORGED_LINE not in caplog.text
    assert any(
        record.getMessage().startswith("Creating new session for")
        and log_tag(f"{prefix}:{_FORGED}") in record.getMessage()
        for record in caplog.records
    )


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize(
    ("oauth_client_id", "connection_id", "label"),
    [
        (UUID(int=1), UUID(int=2), "oauth_client+connection"),
        (UUID(int=1), None, "oauth_client"),
        (None, UUID(int=2), "connection"),
        ("", UUID(int=2), "connection"),
    ],
)
async def test_session_creation_log_labels_owner_kind(
    caplog: pytest.LogCaptureFixture, oauth_client_id: object, connection_id: object, label: str
) -> None:
    """The session-creation log labels the owner kind and tags the formatted owner."""

    def fixed_identity(header: str) -> tuple[object, object]:
        return oauth_client_id, connection_id

    app, _ = _build_callback_app(identity=fixed_identity)
    caplog.set_level(logging.INFO, logger="fastapi_mcp_router")
    headers = {"Authorization": "Bearer test-token", "MCP-Protocol-Version": "2025-06-18"}
    body = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {"protocolVersion": "2025-06-18", "clientInfo": {}, "capabilities": {}},
    }

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        await client.post("/mcp", json=body, headers=headers)

    expected_tag = log_tag(_format_owner(oauth_client_id, connection_id))
    assert any(
        record.getMessage().startswith(f"Creating new session for {label}: ") and expected_tag in record.getMessage()
        for record in caplog.records
    )


def _build_memory_store_app() -> tuple[FastAPI, InMemorySessionStore]:
    """Build an OAuth bearer app backed by InMemorySessionStore."""
    store = InMemorySessionStore()

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept every bearer token."""
        return bearer_token is not None

    router = create_mcp_router(MCPToolRegistry(), session_store=store, auth_validator=auth_validator, legacy_sse=True)
    app = FastAPI()
    app.include_router(router, prefix="/mcp")
    return app, store


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("mode", ["store", "callback"])
async def test_logs_omit_raw_session_id(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, mode: str
) -> None:
    """No log record carries a raw session id, real or unknown; the hashed tag appears instead."""
    monkeypatch.setattr("fastapi_mcp_router.runtime_sse._SSE_POLL_SECONDS", 0.01)
    callback_sessions: dict[str, McpSessionData] = {}
    store: InMemorySessionStore | None = None
    if mode == "store":
        app, store = _build_memory_store_app()
    else:
        app, callback_sessions = _build_callback_app()
    caplog.set_level(logging.DEBUG, logger="fastapi_mcp_router")
    headers = {"Authorization": "Bearer test-token", "MCP-Protocol-Version": "2025-06-18"}
    unknown_id = "bogus-sid-123"

    async with httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test") as client:
        init = await client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"protocolVersion": "2025-06-18", "clientInfo": {}, "capabilities": {}},
            },
            headers=headers,
        )
        session_id = init.headers["Mcp-Session-Id"]
        session_headers = {**headers, "Mcp-Session-Id": session_id}
        await client.post("/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, headers=session_headers)

        async def end_session_soon() -> None:
            async with asyncio.timeout(5.0):
                while not any("SSE stream established" in r.getMessage() for r in caplog.records):
                    await asyncio.sleep(0.01)
            if store is not None:
                await store.delete(session_id)

        ender = asyncio.create_task(end_session_soon())
        stream = asyncio.create_task(client.get("/mcp", headers=session_headers))
        if store is not None:
            await asyncio.wait_for(stream, timeout=5.0)
        else:
            # Callback streams never poll the getter, so end the stream by cancelling the
            # request once it is established.
            async with asyncio.timeout(5.0):
                while not any("SSE stream established" in r.getMessage() for r in caplog.records):
                    await asyncio.sleep(0.01)
            callback_sessions.pop(session_id, None)
            stream.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stream
        await ender
        await client.delete("/mcp", headers=session_headers)
        await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 3, "method": "tools/list"},
            headers={**headers, "Mcp-Session-Id": unknown_id},
        )

    messages = [record.getMessage() for record in caplog.records]
    tag = log_tag(session_id)
    header_records = [m for m in messages if "Request headers:" in m]
    assert header_records
    assert any(tag in m for m in header_records)
    assert all(session_id not in m and unknown_id not in m for m in header_records)
    if mode == "store":
        assert any("is gone" in m and tag in m for m in messages)
    else:
        assert any(m.startswith("SSE stream established for session:") and tag in m for m in messages)
        assert any(m.startswith("SSE stream cancelled for session:") and tag in m for m in messages)
    assert session_id not in caplog.text
    assert unknown_id not in caplog.text
    assert tag in caplog.text


_LOG_LEVELS = {"debug", "info", "warning", "error", "exception", "critical", "log"}


def _is_logger_call(call: ast.Call) -> bool:
    """Return True for <name>.<level>(...) and logging.getLogger(...).<level>(...) calls.

    Limit: a receiver is recognized only as a Name ending in ``logger`` or ``log`` (case-insensitive);
    an attribute receiver such as ``self.logger`` or an alias with another name is not checked.
    """
    func = call.func
    if not isinstance(func, ast.Attribute) or func.attr not in _LOG_LEVELS:
        return False
    target = func.value
    if isinstance(target, ast.Name):
        return target.id.lower().endswith(("logger", "log"))
    return isinstance(target, ast.Call) and isinstance(target.func, ast.Attribute) and target.func.attr == "getLogger"


def _raw_session_id_arguments(tree: ast.AST) -> list[int]:
    """Return line numbers of logger calls passing a session-id name unwrapped by log_tag."""
    offenders: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not _is_logger_call(node):
            continue
        for arg in node.args:
            value = arg.value if isinstance(arg, ast.Starred) else arg
            identifier = (
                value.id if isinstance(value, ast.Name) else value.attr if isinstance(value, ast.Attribute) else None
            )
            if identifier is None:
                continue
            lowered = identifier.lower()
            if "session_id" in lowered or lowered.endswith("sid"):
                offenders.append(node.lineno)
    return offenders


@pytest.mark.integration
def test_package_logger_calls_never_pass_raw_session_ids() -> None:
    """Every logger call in the package hashes session ids through log_tag.

    Limit: only receivers named ``*logger``/``*log`` and ``getLogger(...)`` calls with Name or Attribute
    arguments are checked. ruff G001-G004 reject f-string, ``%``, ``.format`` and ``+`` messages in
    the call itself; a message string built earlier in a variable is not checked.
    """
    package = Path(__file__).resolve().parent.parent / "fastapi_mcp_router"
    offenders = [
        f"{path.name}:{line}"
        for path in sorted(package.glob("*.py"))
        for line in _raw_session_id_arguments(ast.parse(path.read_text(encoding="utf-8")))
    ]

    assert offenders == []


@pytest.mark.integration
def test_flag_raw_session_id_logger_call_detects_raw_argument() -> None:
    """The AST check flags a raw session id and accepts a hashed one."""
    raw = ast.parse("logger.info('x %s', session_id)\nlogging.getLogger('a').debug('y %s', *sids, sid)")
    hashed = ast.parse("logger.info('x %s', log_tag(session_id))")

    assert _raw_session_id_arguments(raw) == [1, 2]
    assert _raw_session_id_arguments(hashed) == []


_PLACEHOLDER = re.compile(r"%(?:%|[-#0 +]*(?:\d+|\*)?(?:\.(?:\d+|\*))?[hlL]?[a-zA-Z])")


def _placeholders(message: str) -> list[str]:
    """Return the printf placeholders in ``message``, ignoring ``%%``."""
    return [match for match in _PLACEHOLDER.findall(message) if match != "%%"]


def _logs_traceback(call: ast.Call) -> bool:
    """Return True for ``.exception`` calls and calls with ``exc_info`` other than constant False."""
    if isinstance(call.func, ast.Attribute) and call.func.attr == "exception":
        return True
    return any(
        keyword.arg == "exc_info" and not (isinstance(keyword.value, ast.Constant) and keyword.value.value is False)
        for keyword in call.keywords
    )


def _call_formats_unescaped_exception(call: ast.Call, name: str) -> bool:
    """Return True when ``call`` passes ``name`` at a placeholder other than ``%.80r``."""
    if not call.args or not (isinstance(call.args[0], ast.Constant) and isinstance(call.args[0].value, str)):
        return True
    placeholders = _placeholders(call.args[0].value)
    for position, arg in enumerate(call.args[1:]):
        if isinstance(arg, ast.Name) and arg.id == name:
            if position >= len(placeholders) or placeholders[position] != "%.80r":
                return True
    return False


def _unescaped_exception_arguments(tree: ast.AST) -> list[int]:
    """Return line numbers of logger calls in except handlers that format the caught exception unescaped.

    Calls that log a traceback (``.exception`` or ``exc_info`` other than False) are skipped. The
    exception passed as a bare argument must sit at a ``%.80r`` placeholder.

    Limit: wrapped arguments (``str(e)``, ``type(e).__name__``, ``e.message``) are not checked.
    """
    offenders: list[int] = []
    for handler in ast.walk(tree):
        if not isinstance(handler, ast.ExceptHandler) or handler.name is None:
            continue
        for node in ast.walk(handler):
            if not isinstance(node, ast.Call) or not _is_logger_call(node) or _logs_traceback(node):
                continue
            if _call_formats_unescaped_exception(node, handler.name):
                offenders.append(node.lineno)
    return offenders


@pytest.mark.integration
def test_package_logger_calls_escape_exceptions_without_traceback() -> None:
    """Every logger call that formats a caught exception without a traceback uses ``%.80r``."""
    package = Path(__file__).resolve().parent.parent / "fastapi_mcp_router"
    offenders = [
        f"{path.name}:{line}"
        for path in sorted(package.glob("*.py"))
        for line in _unescaped_exception_arguments(ast.parse(path.read_text(encoding="utf-8")))
    ]

    assert offenders == []


@pytest.mark.integration
def test_flag_unescaped_exception_logger_call_detects_bare_format() -> None:
    """The AST check flags bare ``%s``, ``%r`` and ``%.80s`` exceptions and accepts escaped or traced ones."""
    prefix = "try:\n    pass\nexcept E as e:\n    "
    flagged = [
        'logger.warning("x %s", e)',
        'logger.warning("x %r", e)',
        'logger.warning("x %.80s", e)',
    ]
    accepted = [
        'logger.warning("x %s: %.80r", log_tag(sid), e)',
        'logger.error("x %s", e, exc_info=True)',
        'logger.exception("x %s", e)',
    ]

    for call in flagged:
        assert _unescaped_exception_arguments(ast.parse(prefix + call)) == [4], call
    for call in accepted:
        assert _unescaped_exception_arguments(ast.parse(prefix + call)) == [], call


def _build_with_validator(use_class: bool, validator: object) -> object:
    """Build a router through either entry point with the given auth_validator."""
    if use_class:
        return MCPRouter(auth_validator=cast(AuthValidator, validator))
    return create_mcp_router(MCPToolRegistry(), auth_validator=cast(AuthValidator, validator))


async def _async_four(request: Request, api_key: str | None, bearer: str | None, extra: int) -> bool:
    return True


class _AsyncCallable:
    async def __call__(self, request: Request, api_key: str | None, bearer: str | None) -> bool:
        return True


class _OpaqueAsyncCallable(_AsyncCallable):
    __signature__ = "not a signature"  # makes inspect.signature raise TypeError


def _sync_validator(request: Request, api_key: str | None, bearer: str | None) -> bool:
    return True


async def _two_params(request: Request, api_key: str | None) -> bool:
    return True


async def _required_kwonly(request: Request, api_key: str | None, bearer: str | None, *, scope: str) -> bool:
    return True


async def _star_args(request: Request, *args: object) -> bool:
    return True


@pytest.mark.unit
@pytest.mark.parametrize("use_class", [False, True])
@pytest.mark.parametrize("validator", [_sync_validator, _two_params, _required_kwonly, "not callable"])
def test_create_router_rejects_invalid_auth_validator(use_class: bool, validator: object) -> None:
    with pytest.raises(ValueError, match="auth_validator"):
        _build_with_validator(use_class, validator)


@pytest.mark.unit
@pytest.mark.parametrize("use_class", [False, True])
@pytest.mark.parametrize(
    "validator",
    [
        _star_args,
        functools.partial(_async_four, extra=1),
        _AsyncCallable(),
        functools.partial(functools.partial(_AsyncCallable())),
        _OpaqueAsyncCallable(),
    ],
    ids=["star_args", "partial_async", "async_callable_object", "nested_partial_object", "opaque_signature"],
)
def test_create_router_accepts_valid_auth_validator(use_class: bool, validator: object) -> None:
    assert _build_with_validator(use_class, validator) is not None


@pytest.mark.unit
@pytest.mark.parametrize("use_class", [False, True])
def test_create_router_sync_validator_fails_at_construction_not_per_request(use_class: bool) -> None:
    with pytest.raises(ValueError, match="async def"):
        _build_with_validator(use_class, _sync_validator)
