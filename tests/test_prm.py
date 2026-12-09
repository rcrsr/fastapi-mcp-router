"""Integration and unit tests for OAuth Protected Resource Metadata (PRM) endpoint.

Tests AC-7, AC-8, AC-9, AC-10, AC-12, AC-13, AC-14, AC-73, AC-74,
EC-5, EC-6, EC-11, EC-12.
Covers PRM endpoint correctness, WWW-Authenticate header injection, and
TypeError/ValueError guards on create_prm_router() and create_mcp_router().
"""

from urllib.parse import urlsplit

import httpx2
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from fastapi_mcp_router import (
    InMemorySessionStore,
    MCPRouter,
    MCPToolRegistry,
    SessionCallbacks,
    create_mcp_router,
    create_prm_router,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(name="registry")
def registry_fixture() -> MCPToolRegistry:
    """Create tool registry with a single test tool.

    Returns:
        MCPToolRegistry with a ping tool registered.
    """
    reg = MCPToolRegistry()

    @reg.tool()
    async def ping() -> str:
        """Simple ping tool."""
        return "pong"

    return reg


# ---------------------------------------------------------------------------
# AC-7 / AC-8: PRM endpoint returns valid RFC 9728 JSON matching configured metadata
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prm_fields_match_configured_metadata() -> None:
    """AC-8: PRM response fields exactly match the oauth_resource_metadata dict."""
    metadata: dict[str, object] = {
        "resource": "https://api.example.io/mcp",
        "authorization_servers": ["https://auth.example.io"],
        "scopes_supported": ["mcp:read", "mcp:evaluate"],
    }
    app = FastAPI()
    prm_router = create_prm_router(metadata)
    app.include_router(prm_router)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/.well-known/oauth-protected-resource/mcp")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert body["resource"] == "https://api.example.io/mcp"
    assert body["authorization_servers"] == ["https://auth.example.io"]
    assert body["scopes_supported"] == ["mcp:read", "mcp:evaluate"]


@pytest.mark.unit
def test_create_prm_router_keeps_metadata_resource_with_trailing_slash_base_url() -> None:
    """create_prm_router(mcp=...) serves the configured resource even when base_url has a trailing slash."""
    prm_doc: dict[str, object] = {"resource": "https://api.example.io/mcp", "authorization_servers": ["https://a.io"]}
    mcp = MCPRouter(oauth_resource_metadata=prm_doc, base_url="https://api.example.io/")

    app = FastAPI()
    app.include_router(create_prm_router(mcp=mcp))
    response = TestClient(app).get("/.well-known/oauth-protected-resource/mcp")

    assert response.json()["resource"] == "https://api.example.io/mcp"


@pytest.mark.integration
def test_create_prm_router_from_mcp_takes_resource_from_metadata() -> None:
    """The served resource is the configured one, at the path-inserted URL only."""
    mcp = MCPRouter(
        base_url="https://api.example.com",
        oauth_resource_metadata={
            "resource": "https://api.example.com/v2/mcp",
            "authorization_servers": ["https://auth.example.com"],
        },
    )
    app = FastAPI()
    app.include_router(create_prm_router(mcp=mcp))
    client = TestClient(app)

    inserted = client.get("/.well-known/oauth-protected-resource/v2/mcp")
    root = client.get("/.well-known/oauth-protected-resource")

    assert inserted.status_code == 200
    assert inserted.json()["resource"] == "https://api.example.com/v2/mcp"
    assert root.status_code == 404


@pytest.mark.integration
@pytest.mark.parametrize("prefix", ["", "/mcp", "/v2/mcp"])
def test_challenge_url_resolves_to_served_metadata(prefix: str) -> None:
    """The URL in the 401 challenge resolves to the metadata served by create_prm_router."""
    resource = f"https://api.example.com{prefix}"

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Reject all requests to force 401."""
        return False

    mcp = MCPRouter(
        auth_validator=auth_validator,
        base_url="https://api.example.com",
        oauth_resource_metadata={"resource": resource, "authorization_servers": ["https://auth.example.com"]},
    )
    app = FastAPI()
    mount_prefix = prefix or "/mcp"
    app.include_router(mcp, prefix=mount_prefix)
    app.include_router(create_prm_router(mcp=mcp))
    client = TestClient(app)

    challenge = client.post(
        mount_prefix,
        json={"jsonrpc": "2.0", "method": "ping", "id": 1},
        headers={"MCP-Protocol-Version": "2025-06-18"},
    )
    url = challenge.headers["www-authenticate"].split('resource_metadata="')[1].rstrip('"')
    response = client.get(urlsplit(url).path)

    assert challenge.status_code == 401
    assert response.status_code == 200
    assert response.json()["resource"] == resource


@pytest.mark.integration
@pytest.mark.parametrize(
    ("resource", "served_path", "missing_path"),
    [
        (
            "https://api.example.io/mcp",
            "/.well-known/oauth-protected-resource/mcp",
            "/.well-known/oauth-protected-resource",
        ),
        ("https://api.example.io", "/.well-known/oauth-protected-resource", None),
    ],
)
def test_create_prm_router_dict_form_registers_single_route(
    resource: str, served_path: str, missing_path: str | None
) -> None:
    """The dict form serves the path-inserted URL for a resource with a path, the root URL otherwise."""
    app = FastAPI()
    app.include_router(create_prm_router({"resource": resource, "authorization_servers": ["https://a.io"]}))
    client = TestClient(app)

    served = client.get(served_path)

    assert served.status_code == 200
    assert served.json()["resource"] == resource
    if missing_path is not None:
        assert client.get(missing_path).status_code == 404


@pytest.mark.unit
@pytest.mark.parametrize(
    "resource",
    [
        "not a url",
        "ftp://api.example.io/mcp",
        "https://api.example.io/mcp?x=1",
        5,
        "https://api.example.io/a/../b",
        "https://api.example.io//mcp",
    ],
)
def test_create_prm_router_dict_form_rejects_invalid_resource(resource: object) -> None:
    """The dict form raises ValueError for an invalid resource."""
    with pytest.raises(ValueError, match="resource"):
        create_prm_router({"resource": resource, "authorization_servers": ["https://a.io"]})


@pytest.mark.unit
def test_create_prm_router_snapshots_metadata() -> None:
    """Mutating the dict after creation does not change the served body or path."""
    metadata: dict[str, object] = {
        "resource": "https://api.example.io/mcp",
        "authorization_servers": ["https://a.io"],
    }
    app = FastAPI()
    app.include_router(create_prm_router(metadata))
    metadata["resource"] = "https://api.example.io/other"

    response = TestClient(app).get("/.well-known/oauth-protected-resource/mcp")

    assert response.status_code == 200
    assert response.json()["resource"] == "https://api.example.io/mcp"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_create_prm_router_snapshots_nested_metadata_values() -> None:
    """Mutating a nested list after creation does not change the served body."""
    servers = ["https://a.io"]
    metadata: dict[str, object] = {"resource": "https://api.example.io/mcp", "authorization_servers": servers}
    app = FastAPI()
    app.include_router(create_prm_router(metadata))
    servers.append("https://evil.io")

    with TestClient(app) as client:
        response = client.get("/.well-known/oauth-protected-resource/mcp")

    assert response.json()["authorization_servers"] == ["https://a.io"]


# ---------------------------------------------------------------------------
# AC-9: 401 responses include WWW-Authenticate with PRM URL
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_401_includes_www_authenticate_with_prm_url(registry: MCPToolRegistry) -> None:
    """AC-9: Unauthenticated POST /mcp returns 401 with WWW-Authenticate pointing to PRM URL."""
    metadata: dict[str, object] = {
        "resource": "https://api.example.io/mcp",
        "authorization_servers": ["https://auth.example.io"],
    }

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Reject all requests to force 401."""
        return False

    app = FastAPI()
    mcp_router = create_mcp_router(
        registry,
        auth_validator=auth_validator,
        base_url="https://api.example.io",
        oauth_resource_metadata=metadata,
    )
    app.include_router(mcp_router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "method": "ping", "id": 1},
            headers={"MCP-Protocol-Version": "2025-06-18"},
        )

    assert response.status_code == 401
    www_auth = response.headers.get("www-authenticate", "")
    assert "Bearer" in www_auth
    assert "resource_metadata=" in www_auth
    assert www_auth.endswith('/.well-known/oauth-protected-resource/mcp"')


# ---------------------------------------------------------------------------
# AC-10: No oauth_resource_metadata → no PRM endpoint registered
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_no_prm_endpoint_when_not_configured(registry: MCPToolRegistry) -> None:
    """AC-10: Without oauth_resource_metadata, PRM endpoint does not exist (returns 404)."""
    app = FastAPI()
    mcp_router = create_mcp_router(registry)
    app.include_router(mcp_router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/.well-known/oauth-protected-resource")

    assert response.status_code == 404


# ---------------------------------------------------------------------------
# AC-73 / EC-12: Missing required keys raise ValueError
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_missing_resource_raises_value_error() -> None:
    """AC-73 / EC-12: create_prm_router raises ValueError when 'resource' key is absent."""
    with pytest.raises(ValueError, match="resource"):
        create_prm_router({"authorization_servers": ["https://auth.example.io"]})


@pytest.mark.unit
def test_missing_authorization_servers_raises_value_error() -> None:
    """EC-12: create_prm_router raises ValueError when 'authorization_servers' key is absent."""
    with pytest.raises(ValueError, match="authorization_servers"):
        create_prm_router({"resource": "https://api.example.io/mcp"})


# ---------------------------------------------------------------------------
# EC-5 / EC-6: TypeError guards on create_prm_router() mutual exclusion
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_neither_mcp_nor_metadata_raises_type_error() -> None:
    """EC-6: create_prm_router raises TypeError when neither mcp nor oauth_resource_metadata is given."""
    with pytest.raises(TypeError, match="one of mcp or oauth_resource_metadata is required"):
        create_prm_router()


# ---------------------------------------------------------------------------
# AC-12: create_prm_router(mcp=router) derives metadata from MCPRouter instance
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_create_prm_router_from_mcp_router_endpoint_returns_correct_metadata() -> None:
    """AC-12: PRM endpoint derived from MCPRouter returns resource == base_url + '/mcp'."""
    mcp = MCPRouter(
        base_url="https://example.com",
        oauth_resource_metadata={
            "resource": "https://example.com/mcp",
            "authorization_servers": ["https://auth.example.com"],
        },
    )

    app = FastAPI()
    prm_router = create_prm_router(mcp=mcp)
    app.include_router(prm_router)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/.well-known/oauth-protected-resource/mcp")

    assert response.status_code == 200
    body = response.json()
    assert body["resource"] == "https://example.com/mcp"
    assert body["authorization_servers"] == ["https://auth.example.com"]


# ---------------------------------------------------------------------------
# AC-13: create_prm_router(oauth_resource_metadata={...}) keyword form unchanged
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_create_prm_router_keyword_metadata_arg_returns_correct_endpoint() -> None:
    """AC-13: create_prm_router(oauth_resource_metadata={...}) keyword form works unchanged."""
    metadata: dict[str, object] = {
        "resource": "https://api.example.io/mcp",
        "authorization_servers": ["https://auth.example.io"],
        "scopes_supported": ["mcp:read"],
    }

    app = FastAPI()
    prm_router = create_prm_router(oauth_resource_metadata=metadata)
    app.include_router(prm_router)

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/.well-known/oauth-protected-resource/mcp")

    assert response.status_code == 200
    body = response.json()
    assert body["resource"] == "https://api.example.io/mcp"
    assert body["authorization_servers"] == ["https://auth.example.io"]
    assert body["scopes_supported"] == ["mcp:read"]


# ---------------------------------------------------------------------------
# AC-14: Both mcp= and oauth_resource_metadata= with real MCPRouter → TypeError
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_both_mcp_router_and_metadata_raises_type_error() -> None:
    """AC-14: create_prm_router with real MCPRouter and metadata raises TypeError."""
    mcp = MCPRouter(
        base_url="https://example.com",
        oauth_resource_metadata={
            "resource": "https://example.com/mcp",
            "authorization_servers": ["https://auth.example.com"],
        },
    )
    extra_metadata: dict[str, object] = {
        "resource": "https://other.example.com/mcp",
        "authorization_servers": ["https://auth.other.example.com"],
    }

    with pytest.raises(TypeError, match="mcp and oauth_resource_metadata are mutually exclusive"):
        create_prm_router(oauth_resource_metadata=extra_metadata, mcp=mcp)


# ---------------------------------------------------------------------------
# Both session_store and session_callbacks raises ValueError
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_both_session_store_and_callbacks_raises_value_error() -> None:
    """create_mcp_router raises ValueError when both session_store and session_callbacks are given."""
    registry = MCPToolRegistry()

    async def getter(session_id: str) -> None:
        """Stub session getter."""
        return None

    async def creator(oauth_client_id: object, connection_id: object) -> str:
        """Stub session creator."""
        return "session"

    with pytest.raises(ValueError, match="session_store"):
        create_mcp_router(
            registry,
            session_store=InMemorySessionStore(),
            session_callbacks=SessionCallbacks(getter, creator),
        )


# ---------------------------------------------------------------------------
# 401 challenge scope comes from scopes_supported
# ---------------------------------------------------------------------------


def _challenge_app(registry: MCPToolRegistry, scopes_supported: object | None) -> TestClient:
    """Build a client whose auth validator rejects every request.

    Args:
        registry: Tool registry to serve.
        scopes_supported: Value for the metadata scopes_supported key; None omits the key.

    Returns:
        TestClient for the app.
    """
    metadata: dict[str, object] = {
        "resource": "https://api.example.io/mcp",
        "authorization_servers": ["https://auth.example.io"],
    }
    if scopes_supported is not None:
        metadata["scopes_supported"] = scopes_supported

    async def reject_all(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Reject every request to force a 401."""
        return False

    app = FastAPI()
    app.include_router(
        create_mcp_router(
            registry,
            auth_validator=reject_all,
            base_url="https://api.example.io",
            oauth_resource_metadata=metadata,
        ),
        prefix="/mcp",
    )
    return TestClient(app)


@pytest.mark.integration
def test_401_challenge_carries_scope_from_scopes_supported(registry: MCPToolRegistry) -> None:
    """A non-empty scopes_supported list is advertised as the challenge scope."""
    client = _challenge_app(registry, ["a", "b"])

    response = client.post("/mcp", json={"jsonrpc": "2.0", "method": "ping", "id": 1})

    assert response.status_code == 401
    assert 'scope="a b"' in response.headers["www-authenticate"]


@pytest.mark.integration
@pytest.mark.parametrize("scopes_supported", [None, [], ()])
def test_401_challenge_omits_scope_without_scopes_supported(
    registry: MCPToolRegistry, scopes_supported: list[str] | tuple[()] | None
) -> None:
    """An absent or empty scopes_supported adds no scope parameter."""
    client = _challenge_app(registry, scopes_supported)

    response = client.post("/mcp", json={"jsonrpc": "2.0", "method": "ping", "id": 1})

    assert response.status_code == 401
    assert "scope=" not in response.headers["www-authenticate"]


@pytest.mark.unit
@pytest.mark.parametrize("bad", ["a b", [""], ["a b"], [1], "mcp:read", {"a"}])
def test_create_router_rejects_invalid_scopes_supported(registry: MCPToolRegistry, bad: object) -> None:
    """An invalid scopes_supported entry raises ValueError at construction."""
    with pytest.raises(ValueError, match="scopes_supported"):
        _challenge_app(registry, bad)


@pytest.mark.integration
def test_no_identity_401_carries_scope_from_scopes_supported(registry: MCPToolRegistry) -> None:
    """The no-identity session 401 advertises the same scope as the plain 401."""

    async def accept_all(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept every bearer token without binding an identity."""
        return bearer_token is not None

    async def getter(session_id: str) -> None:
        """Return no session."""
        return None

    async def creator(oauth_client_id: object, connection_id: object) -> str:
        """Never reached: no identity is set."""
        return "unused"

    app = FastAPI()
    app.include_router(
        create_mcp_router(
            registry,
            auth_validator=accept_all,
            session_callbacks=SessionCallbacks(getter, creator),
            base_url="https://api.example.io",
            oauth_resource_metadata={
                "resource": "https://api.example.io/mcp",
                "authorization_servers": ["https://auth.example.io"],
                "scopes_supported": ["a", "b"],
            },
            legacy_sse=True,
        ),
        prefix="/mcp",
    )

    response = TestClient(app).get("/mcp", headers={"Authorization": "Bearer t"})

    assert response.status_code == 401
    assert 'scope="a b"' in response.headers["www-authenticate"]


@pytest.mark.integration
def test_401_challenge_scope_ignores_tool_scopes() -> None:
    """A tool scoped "x" does not change the scope advertised on the 401."""
    scoped_registry = MCPToolRegistry()

    @scoped_registry.tool(scopes=["x"])
    async def scoped() -> str:
        """Scoped tool."""
        return "ok"

    async def reject_all(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Reject every request to force a 401."""
        return False

    app = FastAPI()
    app.include_router(
        create_mcp_router(
            scoped_registry,
            auth_validator=reject_all,
            granted_scopes=lambda _identity: ["x"],
            base_url="https://api.example.io",
            oauth_resource_metadata={
                "resource": "https://api.example.io/mcp",
                "authorization_servers": ["https://auth.example.io"],
                "scopes_supported": ["a", "b"],
            },
        ),
        prefix="/mcp",
    )

    response = TestClient(app).post("/mcp", json={"jsonrpc": "2.0", "method": "ping", "id": 1})

    assert response.status_code == 401
    assert 'scope="a b"' in response.headers["www-authenticate"]
    assert "x" not in response.headers["www-authenticate"].replace("example", "")
