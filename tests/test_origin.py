"""Integration tests for the Origin header check (DNS rebinding protection)."""

import logging
from collections.abc import Sequence
from typing import cast

import httpx2
import pytest
from fastapi import FastAPI, Request

from fastapi_mcp_router import MCPRouter, SessionCallbacks, create_mcp_router
from fastapi_mcp_router.registry import MCPToolRegistry

_ORIGIN = "https://app.example.com"
_VALID_CREDENTIALS = {"X-API-Key": "valid-key"}
_JSON_RPC_BODY = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
_ALLOWED_STATUS = {"POST": 200, "GET": 405, "DELETE": 405}


async def _stub_session_getter(session_id: str) -> None:
    """Report every session as unknown."""
    return None


async def _stub_session_creator(oauth_client_id: object, connection_id: object) -> str:
    """Create a fixed session id."""
    return "session"


def _stub_callbacks() -> SessionCallbacks:
    """Session callbacks that satisfy legacy_sse without storing anything."""
    return SessionCallbacks(_stub_session_getter, _stub_session_creator)


async def _validate_auth(request: Request, api_key: str | None, bearer_token: str | None) -> bool:
    """Accept one fixed API key."""
    return api_key == "valid-key"


def _build_app(allowed_origins: object = None, *, use_class: bool = False) -> FastAPI:
    """Mount an authenticated MCP router configured with ``allowed_origins``."""
    app = FastAPI()
    origins = cast(Sequence[str] | None, allowed_origins)
    if use_class:
        app.include_router(
            MCPRouter(
                auth_validator=_validate_auth,
                session_callbacks=_stub_callbacks(),
                legacy_sse=True,
                allowed_origins=origins,
            ),
            prefix="/mcp",
        )
    else:
        app.include_router(
            create_mcp_router(
                MCPToolRegistry(),
                auth_validator=_validate_auth,
                session_callbacks=_stub_callbacks(),
                legacy_sse=True,
                allowed_origins=origins,
            ),
            prefix="/mcp",
        )
    return app


async def _send(
    app: FastAPI, verb: str, headers: dict[str, str] | None = None, origin: str | None = None
) -> httpx2.Response:
    """Send one request to /mcp with an optional Origin header."""
    sent = dict(headers or {})
    if origin is not None:
        sent["Origin"] = origin
    transport = httpx2.ASGITransport(app=app)
    async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
        if verb == "POST":
            return await client.post("/mcp", json=_JSON_RPC_BODY, headers=sent)
        return await client.request(verb, "/mcp", headers=sent)


@pytest.fixture(name="origin_app")
def origin_app_fixture() -> FastAPI:
    """App allowing exactly https://app.example.com."""
    return _build_app([_ORIGIN])


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["POST", "GET", "DELETE"])
async def test_request_without_origin_succeeds_with_credentials(origin_app: FastAPI, verb: str) -> None:
    """A request with no Origin header passes the origin check."""
    resp = await _send(origin_app, verb, _VALID_CREDENTIALS)

    assert resp.status_code == _ALLOWED_STATUS[verb]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["POST", "GET", "DELETE"])
async def test_request_without_origin_or_credentials_is_unauthorized(origin_app: FastAPI, verb: str) -> None:
    """A request with no Origin and no credentials still gets 401."""
    resp = await _send(origin_app, verb)

    assert resp.status_code == 401


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["POST", "GET", "DELETE"])
@pytest.mark.parametrize(
    "origin",
    ["http://localhost:3000", "https://127.0.0.1", "http://[::1]:8080", "HTTP://LOCALHOST"],
)
async def test_request_from_loopback_origin_is_allowed(origin_app: FastAPI, verb: str, origin: str) -> None:
    """Loopback origins on any scheme and port are always allowed."""
    resp = await _send(origin_app, verb, _VALID_CREDENTIALS, origin)

    assert resp.status_code == _ALLOWED_STATUS[verb]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["POST", "GET", "DELETE"])
@pytest.mark.parametrize(
    "origin", ["https://app.example.com", "https://APP.example.com", "https://app.example.com:443"]
)
async def test_request_from_listed_origin_is_allowed(origin_app: FastAPI, verb: str, origin: str) -> None:
    """A listed origin matches after normalizing case and the default port."""
    resp = await _send(origin_app, verb, _VALID_CREDENTIALS, origin)

    assert resp.status_code == _ALLOWED_STATUS[verb]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["POST", "GET", "DELETE"])
async def test_listed_entry_with_default_port_matches_origin_without_port(verb: str) -> None:
    """A config entry carrying the default port matches an Origin without it."""
    app = _build_app(["https://app.example.com:443"])

    resp = await _send(app, verb, _VALID_CREDENTIALS, _ORIGIN)

    assert resp.status_code == _ALLOWED_STATUS[verb]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["POST", "GET", "DELETE"])
@pytest.mark.parametrize("allowed", ["*", ["*"]])
@pytest.mark.parametrize("origin", ["https://evil.example", "null"])
async def test_wildcard_disables_origin_check(verb: str, allowed: object, origin: str) -> None:
    """A "*" setting lets any origin, including null, through."""
    app = _build_app(allowed)

    resp = await _send(app, verb, _VALID_CREDENTIALS, origin)

    assert resp.status_code == _ALLOWED_STATUS[verb]


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["POST", "GET", "DELETE"])
async def test_mcp_router_forwards_allowed_origins(verb: str) -> None:
    """MCPRouter passes allowed_origins on: a listed origin is allowed, others are not."""
    app = _build_app([_ORIGIN], use_class=True)

    allowed = await _send(app, verb, _VALID_CREDENTIALS, _ORIGIN)
    denied = await _send(app, verb, _VALID_CREDENTIALS, "https://evil.example")

    assert allowed.status_code == _ALLOWED_STATUS[verb]
    assert denied.status_code == 403


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["POST", "GET", "DELETE"])
@pytest.mark.parametrize("headers", [_VALID_CREDENTIALS, {}], ids=["with_credentials", "without_credentials"])
async def test_foreign_origin_gets_json_rpc_forbidden(origin_app: FastAPI, verb: str, headers: dict[str, str]) -> None:
    """A foreign origin gets 403 with a JSON-RPC error, ahead of authentication."""
    resp = await _send(origin_app, verb, headers, "https://evil.example")

    body = resp.json()
    assert resp.status_code == 403
    assert body["id"] is None
    assert body["error"]["code"] == -32000
    assert "allowed_origins" in body["error"]["message"]
    assert "evil.example" not in resp.text


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["POST", "GET", "DELETE"])
async def test_foreign_origin_on_stateless_version_gets_403(origin_app: FastAPI, verb: str) -> None:
    """On 2026-07-28 the origin check comes before the 405 for GET and DELETE."""
    headers = {**_VALID_CREDENTIALS, "MCP-Protocol-Version": "2026-07-28"}

    resp = await _send(origin_app, verb, headers, "https://evil.example")

    assert resp.status_code == 403


@pytest.mark.integration
@pytest.mark.asyncio
@pytest.mark.parametrize("verb", ["POST", "GET", "DELETE"])
@pytest.mark.parametrize(
    "origin",
    [
        "http://localhost.evil.com",
        "http://127.0.0.1.nip.io",
        "https://app.example.com.evil.com",
        "http://app.example.com",
        "https://app.example.com:8443",
        "null",
        "http://evil.com@localhost",
        "https://localhost/path",
        "http://localhost.",
        "http://localhost:",
        "https://app.example.com?x",
        "https://app.example.com\\@evil.com",
    ],
)
async def test_lookalike_or_malformed_origin_is_forbidden(origin_app: FastAPI, verb: str, origin: str) -> None:
    """Lookalike hosts, other schemes or ports, null, and malformed origins get 403."""
    resp = await _send(origin_app, verb, _VALID_CREDENTIALS, origin)

    assert resp.status_code == 403


@pytest.mark.unit
@pytest.mark.parametrize("use_class", [False, True], ids=["create_mcp_router", "MCPRouter"])
@pytest.mark.parametrize(
    "bad",
    [
        "https://app.example.com",
        {"https://app.example.com"},
        [1],
        [""],
        ["https://app.example.com/"],
        ["https://app.example.com/mcp"],
        ["app.example.com"],
        ["null"],
        ["https://*.example.com"],
        ["*", "https://app.example.com"],
        ["https://app.example.com:"],
    ],
    ids=[
        "bare_string",
        "set",
        "non_string",
        "empty_entry",
        "trailing_slash",
        "path",
        "no_scheme",
        "null",
        "wildcard_host",
        "star_mixed",
        "empty_port",
    ],
)
def test_invalid_allowed_origins_raise_value_error(bad: object, use_class: bool) -> None:
    """A misconfigured allowed_origins raises ValueError naming it, from both entry points."""
    with pytest.raises(ValueError, match="allowed_origins") as exc_info:
        _build_app(bad, use_class=use_class)

    assert repr(bad) in str(exc_info.value)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_rejected_origin_log_truncates_long_value(origin_app: FastAPI, caplog: pytest.LogCaptureFixture) -> None:
    """A rejected oversized Origin is logged as a bounded repr, not in full."""
    origin = "https://" + "a" * 5000

    with caplog.at_level(logging.INFO):
        resp = await _send(origin_app, "POST", _VALID_CREDENTIALS, origin)

    records = [r for r in caplog.records if r.levelno == logging.INFO and "Origin" in r.msg]
    assert resp.status_code == 403
    assert len(records) == 1
    logged_repr = (
        records[0].getMessage().removeprefix("Rejected request with Origin ").removesuffix(" not in allowed_origins")
    )
    assert len(logged_repr) <= 80
    assert origin not in caplog.text
