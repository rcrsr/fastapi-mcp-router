"""
Shared test fixtures and helper classes for fastapi-mcp-router test suite.

Provides four pytest fixtures used across integration test files:
- registry: empty MCPToolRegistry per test
- app: stateless FastAPI app with MCP router mounted at /mcp
- client: AsyncClient for the stateless app (no auth)
- auth_client: AsyncClient for app with X-API-Key auth validator (stateless)

Also provides shared helpers:
- bearer_identity: derives a distinct (oauth_client_id, connection_id) pair from an Authorization header value
- SseCapture: ASGI middleware that captures SSE response headers and body chunks
"""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from uuid import NAMESPACE_URL, UUID, uuid5

import httpx2
import pytest
import pytest_asyncio
from fastapi import FastAPI, Request

from fastapi_mcp_router import MCPToolRegistry, create_mcp_router


def bearer_identity(authorization: str) -> tuple[UUID, UUID]:
    """Derive a distinct (oauth_client_id, connection_id) pair from an Authorization header value.

    Different tokens map to different callers, so tests exercise per-caller ownership.
    """
    return uuid5(NAMESPACE_URL, f"oauth:{authorization}"), uuid5(NAMESPACE_URL, f"conn:{authorization}")


@pytest.fixture(name="registry")
def registry_fixture() -> MCPToolRegistry:
    """Create an empty tool registry scoped to one test.

    Returns:
        A new MCPToolRegistry with no tools registered.
    """
    return MCPToolRegistry()


@pytest.fixture(name="app")
def app_fixture(registry: MCPToolRegistry) -> FastAPI:
    """Create a stateless FastAPI app with MCP router mounted at /mcp.

    Args:
        registry: Empty MCPToolRegistry provided by the registry fixture.

    Returns:
        FastAPI app with MCP router included at prefix /mcp.
    """
    fastapi_app = FastAPI()
    mcp_router = create_mcp_router(registry)
    fastapi_app.include_router(mcp_router, prefix="/mcp")
    return fastapi_app


@pytest_asyncio.fixture(name="client")
async def client_fixture(app: FastAPI) -> AsyncGenerator[httpx2.AsyncClient]:
    """Create an AsyncClient for the stateless app with no auth headers.

    Args:
        app: FastAPI app provided by the app fixture.

    Yields:
        httpx2.AsyncClient configured with ASGITransport and base_url http://test.
    """
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as async_client:
        yield async_client


@pytest_asyncio.fixture(name="auth_client")
async def auth_client_fixture(registry: MCPToolRegistry) -> AsyncGenerator[httpx2.AsyncClient]:
    """Create an AsyncClient for an app with X-API-Key auth validation (stateless).

    The app accepts requests with X-API-Key: test-key. No session callbacks
    are provided, keeping the app in stateless mode.

    Args:
        registry: Empty MCPToolRegistry provided by the registry fixture.

    Yields:
        httpx2.AsyncClient configured with ASGITransport and base_url http://test.
    """

    async def auth_validator(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
        """Accept requests with X-API-Key: test-key."""
        return api_key == "test-key"

    fastapi_app = FastAPI()
    mcp_router = create_mcp_router(registry, auth_validator=auth_validator)
    fastapi_app.include_router(mcp_router, prefix="/mcp")

    transport = httpx2.ASGITransport(app=fastapi_app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as async_client:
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
