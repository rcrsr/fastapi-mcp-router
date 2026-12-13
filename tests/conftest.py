"""
Shared test fixtures and helper classes for fastapi-mcp-router test suite.

Provides pytest fixtures used across integration test files:
- mcp: empty MCPRouter per test
- app: stateless FastAPI app with the mcp router mounted at /mcp
- client: AsyncClient for the stateless app (no auth)
- auth_mcp: empty MCPRouter with an X-API-Key auth validator (stateless)
- auth_client: AsyncClient for an app that mounts auth_mcp

Also provides shared helpers:
- asgi_client: builds an httpx2.AsyncClient bound to a FastAPI app over ASGITransport, with optional default headers
- mount_mcp: mounts an MCPRouter at /mcp on a new FastAPI app
- accept_test_key: auth validator that accepts X-API-Key: test-key
- accept_any_credential: auth validator that accepts any API key or bearer token
- api_key_router: MCPRouter whose auth validator is accept_test_key
- bearer_identity: derives a distinct (oauth_client_id, connection_id) pair from an Authorization header value
- SseCapture: ASGI middleware that captures SSE response headers and body chunks
"""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx2
import pytest
import pytest_asyncio
from fastapi import FastAPI, Request

from fastapi_mcp_router import AuthConfig, MCPRouter


def bearer_identity(authorization: str) -> tuple[UUID, UUID]:
    """Derive a distinct (oauth_client_id, connection_id) pair from an Authorization header value.

    Different tokens map to different callers, so tests exercise per-caller ownership.
    """
    return uuid5(NAMESPACE_URL, f"oauth:{authorization}"), uuid5(NAMESPACE_URL, f"conn:{authorization}")


def asgi_client(app: FastAPI, *, headers: Mapping[str, str] | None = None) -> httpx2.AsyncClient:
    """Build an AsyncClient that talks to the app over ASGITransport with base_url http://test.

    `headers` are sent with every request from the client.
    """
    return httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app), base_url="http://test", headers=headers)


def mount_mcp(mcp: MCPRouter) -> FastAPI:
    """Mount the router at /mcp on a new FastAPI app."""
    fastapi_app = FastAPI()
    fastapi_app.include_router(mcp, prefix="/mcp")
    return fastapi_app


async def accept_test_key(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
    """Accept requests with X-API-Key: test-key."""
    return api_key == "test-key"


async def accept_any_credential(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
    """Accept any request that carries an API key or a bearer token."""
    return api_key is not None or bearer_token is not None


def api_key_router() -> MCPRouter:
    """Create an MCPRouter whose auth validator accepts X-API-Key: test-key."""
    return MCPRouter(auth=AuthConfig(validator=accept_test_key))


@pytest.fixture(name="mcp")
def mcp_fixture() -> MCPRouter:
    """Create an empty MCPRouter scoped to one test.

    Returns:
        A new MCPRouter with no tools registered.
    """
    return MCPRouter()


@pytest.fixture(name="app")
def app_fixture(mcp: MCPRouter) -> FastAPI:
    """Create a stateless FastAPI app with the mcp router mounted at /mcp.

    Args:
        mcp: Empty MCPRouter provided by the mcp fixture.

    Returns:
        FastAPI app with the router included at prefix /mcp.
    """
    return mount_mcp(mcp)


@pytest_asyncio.fixture(name="client")
async def client_fixture(app: FastAPI) -> AsyncGenerator[httpx2.AsyncClient]:
    """Create an AsyncClient for the stateless app with no auth headers.

    Args:
        app: FastAPI app provided by the app fixture.

    Yields:
        httpx2.AsyncClient configured with ASGITransport and base_url http://test.
    """
    async with asgi_client(app) as async_client:
        yield async_client


@pytest.fixture(name="auth_mcp")
def auth_mcp_fixture() -> MCPRouter:
    """Create an empty MCPRouter that accepts requests with X-API-Key: test-key (stateless).

    Returns:
        A new MCPRouter with an API-key auth validator and no tools registered.
    """
    return api_key_router()


@pytest_asyncio.fixture(name="auth_client")
async def auth_client_fixture(auth_mcp: MCPRouter) -> AsyncGenerator[httpx2.AsyncClient]:
    """Create an AsyncClient for an app that mounts auth_mcp at /mcp.

    Args:
        auth_mcp: MCPRouter with the API-key validator.

    Yields:
        httpx2.AsyncClient configured with ASGITransport and base_url http://test.
    """
    async with asgi_client(mount_mcp(auth_mcp)) as async_client:
        yield async_client


# ---------------------------------------------------------------------------
# Shared ASGI helper class
# ---------------------------------------------------------------------------


class SseCapture:
    """ASGI middleware that captures SSE response headers and body chunks.

    Intercepts http.response.start to record the status code and headers,
    then signals headers_received so tests can inspect them before the
    streaming body completes.

    Attributes:
        app: Inner ASGI application to wrap.
        status_code: HTTP status code from http.response.start, or None.
        headers: Response headers dict (lower-case keys), empty until set.
        chunks: Decoded body chunks received.
        headers_received: Event that fires when http.response.start arrives.
    """

    def __init__(self, app: Callable[..., Awaitable[None]]) -> None:
        self.app = app
        self.status_code: int | None = None
        self.headers: dict[str, str] = {}
        self.chunks: list[str] = []
        self.headers_received: asyncio.Event = asyncio.Event()

    async def __call__(
        self,
        scope: object,
        receive: object,
        send: Callable[..., Awaitable[None]],
    ) -> None:
        """Wrap the inner app, capturing response start and body messages.

        Args:
            scope: ASGI connection scope.
            receive: ASGI receive callable.
            send: ASGI send callable.
        """

        async def capturing_send(message: dict[str, object]) -> None:
            if message["type"] == "http.response.start":
                status = message["status"]
                assert isinstance(status, int)
                self.status_code = status
                raw_headers = message.get("headers", [])
                assert isinstance(raw_headers, list)
                self.headers = {
                    k.decode(): v.decode()
                    for k, v in raw_headers  # type: ignore[misc]
                }
                self.headers_received.set()
            elif message["type"] == "http.response.body":
                body = message.get("body", b"")
                assert isinstance(body, bytes)
                if body:
                    self.chunks.append(body.decode())
            await send(message)

        await self.app(scope, receive, capturing_send)
