"""Integration and unit tests for OAuth Protected Resource Metadata (PRM) endpoint.

Covers PRM endpoint correctness and WWW-Authenticate header injection.
"""

from typing import cast
from urllib.parse import urlsplit

import httpx2
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from fastapi_mcp_router import (
    AuthConfig,
    MCPRouter,
    OAuthConfig,
    SessionCallbacks,
    SessionConfig,
    create_prm_router,
)

_BASE_URL = "https://api.example.io"
_RESOURCE = "https://api.example.io/mcp"
_AUTH_SERVER = "https://auth.example.io"


async def _reject_all(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
    """Reject every request to force a 401."""
    return False


def _oauth(
    *,
    base_url: str = _BASE_URL,
    resource: str = _RESOURCE,
    authorization_servers: object = (_AUTH_SERVER,),
    scopes_supported: object = (),
) -> OAuthConfig:
    """Build an OAuthConfig, passing the loosely typed values through unchecked."""
    return OAuthConfig(
        base_url=base_url,
        resource=resource,
        authorization_servers=cast(list[str], authorization_servers),
        scopes_supported=cast(list[str], scopes_supported),
    )


def _register_ping(mcp: MCPRouter) -> None:
    """Register a single test tool."""

    @mcp.tool()
    async def ping() -> str:
        """Simple ping tool."""
        return "pong"


# ---------------------------------------------------------------------------
# PRM endpoint returns valid RFC 9728 JSON matching the configured OAuthConfig
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_prm_fields_match_configured_metadata() -> None:
    """PRM response fields exactly match the OAuthConfig."""
    oauth = _oauth(authorization_servers=[_AUTH_SERVER], scopes_supported=["mcp:read", "mcp:evaluate"])
    app = FastAPI()
    app.include_router(create_prm_router(oauth))

    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/.well-known/oauth-protected-resource/mcp")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    body = response.json()
    assert body["resource"] == _RESOURCE
    assert body["authorization_servers"] == [_AUTH_SERVER]
    assert body["scopes_supported"] == ["mcp:read", "mcp:evaluate"]


@pytest.mark.unit
def test_create_prm_router_omits_scopes_supported_when_empty() -> None:
    """An OAuthConfig without scopes serves no scopes_supported key."""
    app = FastAPI()
    app.include_router(create_prm_router(_oauth()))

    body = TestClient(app).get("/.well-known/oauth-protected-resource/mcp").json()

    assert "scopes_supported" not in body


@pytest.mark.integration
def test_create_prm_router_serves_resource_at_path_inserted_url_only() -> None:
    """The served resource is the configured one, at the path-inserted URL only."""
    oauth = _oauth(
        base_url="https://api.example.com",
        resource="https://api.example.com/v2/mcp",
        authorization_servers=["https://auth.example.com"],
    )
    app = FastAPI()
    app.include_router(create_prm_router(oauth))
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
    oauth = _oauth(
        base_url="https://api.example.com", resource=resource, authorization_servers=["https://auth.example.com"]
    )
    mcp = MCPRouter(auth=AuthConfig(validator=_reject_all), oauth=oauth)
    app = FastAPI()
    mount_prefix = prefix or "/mcp"
    app.include_router(mcp, prefix=mount_prefix)
    app.include_router(create_prm_router(oauth))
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
def test_create_prm_router_registers_single_route(resource: str, served_path: str, missing_path: str | None) -> None:
    """The router serves the path-inserted URL for a resource with a path, the root URL otherwise."""
    app = FastAPI()
    app.include_router(create_prm_router(_oauth(resource=resource, authorization_servers=["https://a.io"])))
    client = TestClient(app)

    served = client.get(served_path)

    assert served.status_code == 200
    assert served.json()["resource"] == resource
    if missing_path is not None:
        assert client.get(missing_path).status_code == 404


# ---------------------------------------------------------------------------
# 401 responses include WWW-Authenticate with the PRM URL
# ---------------------------------------------------------------------------


@pytest.mark.integration
@pytest.mark.asyncio
async def test_401_includes_www_authenticate_with_prm_url() -> None:
    """Unauthenticated POST /mcp returns 401 with WWW-Authenticate pointing to PRM URL."""
    mcp = MCPRouter(auth=AuthConfig(validator=_reject_all), oauth=_oauth())
    _register_ping(mcp)
    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")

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
# 401 challenge scope comes from scopes_supported
# ---------------------------------------------------------------------------


def _challenge_app(scopes_supported: object) -> TestClient:
    """Build a client whose auth validator rejects every request.

    Args:
        scopes_supported: Value for OAuthConfig.scopes_supported.

    Returns:
        TestClient for the app.
    """
    mcp = MCPRouter(auth=AuthConfig(validator=_reject_all), oauth=_oauth(scopes_supported=scopes_supported))
    _register_ping(mcp)
    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")
    return TestClient(app)


@pytest.mark.integration
def test_401_challenge_carries_scope_from_scopes_supported() -> None:
    """A non-empty scopes_supported list is advertised as the challenge scope."""
    client = _challenge_app(["a", "b"])

    response = client.post("/mcp", json={"jsonrpc": "2.0", "method": "ping", "id": 1})

    assert response.status_code == 401
    assert 'scope="a b"' in response.headers["www-authenticate"]


@pytest.mark.integration
@pytest.mark.parametrize("scopes_supported", [(), []])
def test_401_challenge_omits_scope_without_scopes_supported(scopes_supported: list[str] | tuple[()]) -> None:
    """An empty scopes_supported adds no scope parameter."""
    client = _challenge_app(scopes_supported)

    response = client.post("/mcp", json={"jsonrpc": "2.0", "method": "ping", "id": 1})

    assert response.status_code == 401
    assert "scope=" not in response.headers["www-authenticate"]


@pytest.mark.integration
def test_no_identity_401_carries_scope_from_scopes_supported() -> None:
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

    mcp = MCPRouter(
        auth=AuthConfig(validator=accept_all),
        oauth=_oauth(scopes_supported=["a", "b"]),
        sessions=SessionConfig(callbacks=SessionCallbacks(getter, creator), legacy_sse=True),
    )
    _register_ping(mcp)
    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")

    response = TestClient(app).get("/mcp", headers={"Authorization": "Bearer t"})

    assert response.status_code == 401
    assert 'scope="a b"' in response.headers["www-authenticate"]


@pytest.mark.integration
def test_401_challenge_scope_ignores_tool_scopes() -> None:
    """A tool scoped "x" does not change the scope advertised on the 401."""
    mcp = MCPRouter(
        auth=AuthConfig(validator=_reject_all, granted_scopes=lambda _identity: ["x"]),
        oauth=_oauth(scopes_supported=["a", "b"]),
    )

    @mcp.tool(scopes=["x"])
    async def scoped() -> str:
        """Scoped tool."""
        return "ok"

    app = FastAPI()
    app.include_router(mcp, prefix="/mcp")

    response = TestClient(app).post("/mcp", json={"jsonrpc": "2.0", "method": "ping", "id": 1})

    assert response.status_code == 401
    assert 'scope="a b"' in response.headers["www-authenticate"]
    assert "x" not in response.headers["www-authenticate"].replace("example", "")
