"""
Unit tests for public API models in fastapi_mcp_router.types.

Covers Icon validation, server_info handling, and the config classes.
"""

import base64
import collections.abc
import dataclasses
import functools
import inspect
import json
import re
from importlib.metadata import PackageNotFoundError
from typing import TypeVar, cast, get_args, get_origin, get_type_hints
from unittest.mock import patch

import pytest

import fastapi_mcp_router
from fastapi_mcp_router import (
    AuthConfig,
    CompletionHandler,
    InMemorySessionStore,
    MCPRouter,
    OAuthConfig,
    ServerInfo,
    SessionCallbacks,
    SessionConfig,
    StatelessConfig,
    TelemetryConfig,
)
from fastapi_mcp_router.exceptions import MCPError
from fastapi_mcp_router.methods import handle_initialize, handle_server_discover
from fastapi_mcp_router.resources import ResourceRegistry
from fastapi_mcp_router.types import Icon


def _b64_svg(raw: bytes) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(raw).decode()


@pytest.mark.unit
@pytest.mark.parametrize(
    "src",
    [
        pytest.param(_b64_svg(b"<svg><script>alert(1)</script></svg>"), id="base64-script-tag"),
        # Lenient consumers decode the URL-safe alphabet that strict b64decode rejects.
        pytest.param(
            "data:image/svg+xml;base64,"
            + base64.urlsafe_b64encode(b"<svg><script>alert(1)</script></svg>" * 3).decode(),
            id="urlsafe-base64-script-tag",
        ),
        # Without ";base64," conformant consumers percent-decode the payload (RFC 2397).
        pytest.param("data:image/svg+xml,%3Cscript%3Ealert(1)%3C/script%3E", id="percent-encoded-script-tag"),
        pytest.param("data:image/svg+xml,<svg onload=alert(1)></svg>", id="onload"),
        pytest.param("data:image/svg+xml,<svg onpointerdown=alert(1)></svg>", id="onpointerdown"),
        pytest.param("data:image/svg+xml,<svg onbeforeinput=alert(1)></svg>", id="onbeforeinput"),
        pytest.param('data:image/svg+xml,<svg><a href="javascript:alert(1)"></a></svg>', id="javascript-uri"),
        pytest.param(
            'data:image/svg+xml,<svg><foreignObject><body xmlns="http://www.w3.org/1999/xhtml">'
            "hi</body></foreignObject></svg>",
            id="foreign-object",
        ),
        pytest.param(
            "data:image/svg+xml,%3Csvg%3E%3CforeignObject%3E%3C/foreignObject%3E%3C/svg%3E",
            id="percent-encoded-foreign-object",
        ),
        pytest.param(_b64_svg(b"<svg><foreignObject></foreignObject></svg>"), id="base64-foreign-object"),
        pytest.param(
            "data:image/svg+xml,<svg><style>rect{width:expression(alert(1))}</style></svg>", id="css-expression"
        ),
        pytest.param(_b64_svg(b"<style>width:expression(alert(1))</style>"), id="base64-css-expression"),
        pytest.param(
            "data:image/svg+xml,<svg><style>rect{-moz-binding:url(evil.xml#x)}</style></svg>", id="moz-binding"
        ),
        pytest.param(_b64_svg(b"<style>-moz-binding:url(evil.xml#x)</style>"), id="base64-moz-binding"),
        pytest.param(
            'data:image/svg+xml,<?xml version="1.0"?><!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]>'
            "<svg>&xxe;</svg>",
            id="xml-entity",
        ),
        pytest.param(
            "data:image/svg+xml,%3C!DOCTYPE%20svg%20%5B%3C!ENTITY%20xxe%20%22boom%22%3E%5D%3E",
            id="percent-encoded-xml-entity",
        ),
        pytest.param(_b64_svg(b'<!DOCTYPE svg [<!ENTITY xxe "boom">]><svg>&xxe;</svg>'), id="base64-xml-entity"),
    ],
)
def test_icon_rejects_executable_content(src: str) -> None:
    with pytest.raises(ValueError, match="executable content"):
        Icon(src=src)


@pytest.mark.unit
def test_icon_accepts_legitimate_svg_without_new_blocklist_vectors() -> None:
    # A plain, legitimate SVG icon must still pass despite the expanded
    # blocklist: no <foreignObject>, no CSS expression()/-moz-binding, and
    # no XML entity/DOCTYPE declarations.
    legitimate_svg = (
        'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        '<circle cx="12" cy="12" r="10" fill="blue"/></svg>'
    )
    icon = Icon(src=legitimate_svg)
    assert "circle" in icon.src


@pytest.mark.unit
def test_icon_rejects_svg_with_undecodable_base64_payload() -> None:
    # A payload that fails to decode under every known base64 variant
    # (standard and URL-safe) is itself treated as suspicious: a legitimate
    # encoder never emits an undecodable payload.
    malicious_svg = "data:image/svg+xml;base64,a"
    with pytest.raises(ValueError, match="could not be decoded"):
        Icon(src=malicious_svg)


@pytest.mark.unit
def test_icon_accepts_legitimate_binary_png_data_uri() -> None:
    # Unconditional scanning must not false-positive on real binary image
    # bytes decoded (with "replace" on invalid UTF-8) from a legitimate
    # data:image/png;base64, payload.
    png_bytes = bytes.fromhex("89504e470d0a1a0a0000000d4948445200000001000000010806000000") + bytes(range(256))
    payload = base64.b64encode(png_bytes).decode()
    icon = Icon(src="data:image/png;base64," + payload)
    assert icon.src.startswith("data:image/png;base64,")


@pytest.mark.unit
@pytest.mark.parametrize(
    "attribute",
    ["data-once='1'", "data-online='yes'", "data-only='true'"],
)
def test_icon_accepts_svg_with_legitimate_attributes_prefixed_by_on(attribute: str) -> None:
    # "\bon\w+\s*=" false-positives on legitimate words beginning with "on"
    # (once, online, only) because the preceding "-" already satisfies "\b".
    # Matching against an explicit event-handler allowlist avoids this.
    icon = Icon(src=f"data:image/svg+xml,<svg {attribute}></svg>")
    assert "data-on" in icon.src


@pytest.mark.unit
def test_icon_rejects_disallowed_mime_type() -> None:
    with pytest.raises(ValueError, match="text/html"):
        Icon(src="https://example.com/icon.png", mime_type="text/html")


@pytest.mark.unit
def test_icon_accepts_allowed_mime_types() -> None:
    icon = Icon(src="https://example.com/icon.webp", mime_type="image/webp")
    assert icon.mime_type == "image/webp"


@pytest.mark.unit
def test_handle_initialize_merges_valid_server_icons() -> None:
    server_info: ServerInfo = {
        "name": "my-server",
        "icons": [{"src": "https://example.com/icon.png", "mimeType": "image/png"}],
    }
    result = handle_initialize({}, "2025-06-18", server_info)
    merged_server_info = cast("dict[str, object]", result["serverInfo"])
    assert merged_server_info["icons"] == server_info["icons"]


@pytest.mark.unit
def test_handle_initialize_reports_package_version_without_dist_info() -> None:
    def _missing(_name: str) -> str:
        raise PackageNotFoundError(_name)

    with patch("importlib.metadata.version", _missing):
        result = handle_initialize({}, "2025-06-18")
    merged_server_info = cast("dict[str, object]", result["serverInfo"])
    assert merged_server_info["version"] == fastapi_mcp_router.__version__


@pytest.mark.unit
def test_handle_initialize_rejects_server_icon_with_disallowed_scheme() -> None:
    server_info: ServerInfo = {
        "name": "my-server",
        "icons": [{"src": "http://example.com/icon.png"}],
    }
    with pytest.raises(MCPError) as exc_info:
        handle_initialize({}, "2025-06-18", server_info)
    assert exc_info.value.code == -32602


@pytest.mark.unit
def test_server_info_icon_with_unknown_key_is_rejected() -> None:
    server_info = cast("ServerInfo", {"name": "s", "icons": [{"src": "https://example.com/icon.png", "vendor:x": 1}]})
    with pytest.raises(MCPError, match="Invalid server_info icon"):
        handle_initialize({}, "2025-06-18", server_info)


@pytest.mark.unit
def test_server_info_icon_with_snake_case_mime_type_key_is_rejected() -> None:
    server_info = cast(
        "ServerInfo",
        {"name": "s", "icons": [{"src": "https://example.com/icon.png", "mime_type": "image/png"}]},
    )
    with pytest.raises(MCPError, match="Invalid server_info icon"):
        handle_initialize({}, "2025-06-18", server_info)


@pytest.mark.unit
def test_mcp_router_rejects_server_info_icon_with_snake_case_mime_type_key() -> None:
    server_info = cast(
        "ServerInfo",
        {"name": "s", "icons": [{"src": "https://example.com/icon.png", "mime_type": "image/png"}]},
    )
    with pytest.raises(ValueError, match="Invalid server_info icon"):
        MCPRouter(server_info=server_info)


@pytest.mark.unit
def test_handle_initialize_rejects_server_icon_with_javascript_uri() -> None:
    server_info: ServerInfo = {
        "name": "my-server",
        "icons": [{"src": "javascript:alert(1)"}],
    }
    with pytest.raises(MCPError, match="Invalid server_info icon"):
        handle_initialize({}, "2025-06-18", server_info)


@pytest.mark.unit
def test_handle_initialize_rejects_server_icon_with_unsafe_svg_data_uri() -> None:
    server_info: ServerInfo = {
        "name": "my-server",
        "icons": [{"src": "data:image/svg+xml,<svg onload=alert(1)></svg>"}],
    }
    with pytest.raises(MCPError, match="Invalid server_info icon"):
        handle_initialize({}, "2025-06-18", server_info)


@pytest.mark.unit
def test_mcp_router_rejects_invalid_server_info_icon_at_construction() -> None:
    """MCPRouter validates server_info icons once, fails fast with ValueError."""
    server_info: ServerInfo = {
        "name": "my-server",
        "icons": [{"src": "http://example.com/icon.png"}],
    }
    with pytest.raises(ValueError, match="Invalid server_info icon"):
        MCPRouter(server_info=server_info)


@pytest.mark.unit
def test_embedded_resource_and_contents_are_in_public_all() -> None:
    import fastapi_mcp_router

    assert "EmbeddedResource" in fastapi_mcp_router.__all__
    assert "EmbeddedResourceContents" in fastapi_mcp_router.__all__


@pytest.mark.unit
def test_documented_session_and_template_types_are_in_public_all() -> None:
    names = ("RedisSessionStore", "Session", "MCPSessionData", "ResourceTemplate")
    for name in (*names, "SessionGetter", "SessionCreator", "SessionDeleter"):
        assert name in fastapi_mcp_router.__all__
        assert hasattr(fastapi_mcp_router, name)


@pytest.mark.unit
def test_handle_server_discover_rejects_invalid_server_icon() -> None:
    server_info = cast("ServerInfo", {"name": "s", "icons": [{"src": "javascript:alert(1)"}]})
    with pytest.raises(MCPError, match="Invalid server_info icon") as exc_info:
        handle_server_discover({}, server_info)
    assert exc_info.value.code == -32602


@pytest.mark.unit
def test_initialize_and_discover_share_merged_server_info() -> None:
    server_info: ServerInfo = {"name": "my", "title": "T"}
    meta_key = "io.modelcontextprotocol/serverInfo"

    init_info = handle_initialize({}, "2025-06-18", server_info)["serverInfo"]
    discover_meta = cast("dict[str, object]", handle_server_discover({}, server_info)["_meta"])

    assert init_info == discover_meta[meta_key]
    default_init = handle_initialize({}, "2025-06-18", None)["serverInfo"]
    default_discover = cast("dict[str, object]", handle_server_discover({}, None)["_meta"])[meta_key]
    expected = {"name": "fastapi-mcp-router", "version": fastapi_mcp_router.__version__}
    assert default_init == expected
    assert default_discover == expected


@pytest.mark.unit
def test_handle_initialize_output_shape_unchanged() -> None:
    result = handle_initialize({}, "2025-06-18", {"name": "my", "title": "T"})

    assert list(result) == ["protocolVersion", "capabilities", "serverInfo"]
    assert list(cast("dict[str, object]", result["serverInfo"])) == ["name", "version", "title"]
    expected = (
        '{"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, '
        f'"serverInfo": {{"name": "my", "version": "{fastapi_mcp_router.__version__}", "title": "T"}}}}'
    )
    assert json.dumps(result) == expected


@pytest.mark.unit
def test_config_defaults_match_documented_values() -> None:
    """Test the config classes default to the documented values."""
    stateless = StatelessConfig()
    telemetry = TelemetryConfig()

    assert (stateless.request_state_secret, stateless.request_state_ttl_seconds) == (None, 300)
    assert (telemetry.enabled, telemetry.extract_trace_context, telemetry.extract_baggage) == (True, False, False)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"request_state_secret": "short"}, "StatelessConfig.request_state_secret must be at least 32 bytes."),
        ({"request_state_secret": b"short"}, "StatelessConfig.request_state_secret must be at least 32 bytes."),
        ({"request_state_ttl_seconds": 0}, "StatelessConfig.request_state_ttl_seconds must be greater than 0."),
        ({"request_state_ttl_seconds": -1}, "StatelessConfig.request_state_ttl_seconds must be greater than 0."),
    ],
)
def test_stateless_config_rejects_invalid_value(kwargs: dict[str, object], message: str) -> None:
    """Test StatelessConfig raises ValueError with the field-qualified message."""
    with pytest.raises(ValueError, match=re.escape(message)):
        StatelessConfig(**kwargs)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
@pytest.mark.parametrize("field_name", ["enabled", "extract_trace_context", "extract_baggage"])
@pytest.mark.parametrize("value", ["false", 0, None])
def test_telemetry_config_rejects_non_bool_field(field_name: str, value: object) -> None:
    """Test TelemetryConfig raises ValueError for a non-bool flag."""
    with pytest.raises(ValueError, match=re.escape(f"TelemetryConfig.{field_name} must be a bool.")):
        TelemetryConfig(**{field_name: value})  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
@pytest.mark.parametrize("ttl", [True, 1.5, "300"])
def test_stateless_config_rejects_non_int_ttl(ttl: object) -> None:
    """Test StatelessConfig raises ValueError for a bool or non-int TTL."""
    with pytest.raises(ValueError, match="request_state_ttl_seconds must be an int"):
        StatelessConfig(request_state_ttl_seconds=ttl)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
@pytest.mark.parametrize("secret", [123, ["x" * 32]])
def test_stateless_config_rejects_non_text_secret(secret: object) -> None:
    """Test StatelessConfig raises ValueError, not TypeError, for a secret of the wrong type."""
    with pytest.raises(ValueError, match="request_state_secret must be str, bytes, bytearray, or None"):
        StatelessConfig(request_state_secret=secret)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_stateless_config_equality_ignores_secret() -> None:
    """Test two configs differing only in secret compare equal and hash alike."""
    first = StatelessConfig(request_state_secret="a" * 32)
    second = StatelessConfig(request_state_secret="b" * 32)

    assert first == second
    assert hash(first) == hash(second)


@pytest.mark.unit
@pytest.mark.parametrize("secret", ["k" * 32, b"k" * 32, bytearray(b"k" * 32)])
def test_stateless_config_normalizes_secret_to_bytes(secret: str | bytes | bytearray) -> None:
    """Test the secret reads back as immutable bytes whatever the input type."""
    config = StatelessConfig(request_state_secret=secret)

    assert config.request_state_secret == b"k" * 32
    assert type(config.request_state_secret) is bytes


@pytest.mark.unit
def test_stateless_config_has_no_listen_cap_field() -> None:
    """The listen-stream cap lives on SessionConfig, not StatelessConfig."""
    assert "max_listen_streams_per_caller" not in {f.name for f in dataclasses.fields(StatelessConfig)}
    with pytest.raises(TypeError, match="max_listen_streams_per_caller"):
        StatelessConfig(max_listen_streams_per_caller=1)  # ty: ignore[unknown-argument]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("enabled", "extract_trace_context"),
    [(False, True), (True, False), (False, False)],
)
def test_telemetry_config_rejects_baggage_without_prerequisites(enabled: bool, extract_trace_context: bool) -> None:
    """Test TelemetryConfig raises ValueError when baggage extraction lacks its prerequisites."""
    message = "TelemetryConfig.extract_baggage=True requires extract_trace_context=True and enabled=True."
    with pytest.raises(ValueError, match=re.escape(message)):
        TelemetryConfig(enabled=enabled, extract_trace_context=extract_trace_context, extract_baggage=True)


@pytest.mark.unit
def test_telemetry_config_rejects_trace_context_when_disabled() -> None:
    """Test TelemetryConfig raises ValueError when trace context extraction is set with telemetry off."""
    message = "TelemetryConfig.extract_trace_context=True requires enabled=True."
    with pytest.raises(ValueError, match=re.escape(message)):
        TelemetryConfig(enabled=False, extract_trace_context=True)


@pytest.mark.unit
def test_telemetry_config_rejects_baggage_with_default_trace_context() -> None:
    """Test TelemetryConfig raises ValueError for baggage alone, since trace context defaults off."""
    message = "TelemetryConfig.extract_baggage=True requires extract_trace_context=True and enabled=True."
    with pytest.raises(ValueError, match=re.escape(message)):
        TelemetryConfig(extract_baggage=True)


@pytest.mark.unit
@pytest.mark.parametrize(
    "kwargs",
    [
        {"enabled": False},
        {"extract_trace_context": True},
        {"extract_trace_context": True, "extract_baggage": True},
    ],
)
def test_telemetry_config_accepts_consistent_settings(kwargs: dict[str, bool]) -> None:
    """Test TelemetryConfig constructs and keeps its field values for consistent settings."""
    config = TelemetryConfig(**kwargs)

    assert config.enabled is kwargs.get("enabled", True)
    assert config.extract_trace_context is kwargs.get("extract_trace_context", False)
    assert config.extract_baggage is kwargs.get("extract_baggage", False)


@pytest.mark.unit
def test_stateless_config_repr_hides_secret() -> None:
    """Test the request state secret does not appear in repr."""
    assert "secret" not in repr(StatelessConfig(request_state_secret="x" * 32))


async def _validator(request: object, api_key: str | None, bearer_token: str | None) -> bool:
    return True


async def _callback(*args: object) -> None:
    return None


def _scopes(auth_context: object) -> list[str]:
    return ["read"]


def _oauth(**overrides: object) -> OAuthConfig:
    fields: dict[str, object] = {
        "base_url": "https://api.example.com",
        "resource": "https://api.example.com/mcp",
        "authorization_servers": ["https://auth.example.com"],
    }
    fields.update(overrides)
    return OAuthConfig(**fields)  # ty: ignore[invalid-argument-type]


def _callbacks() -> SessionCallbacks:
    return SessionCallbacks(getter=_callback, creator=_callback)  # ty: ignore[invalid-argument-type]


_FROZEN_CONFIG_FACTORIES = [
    pytest.param(TelemetryConfig, lambda: TelemetryConfig(), id="telemetry"),
    pytest.param(StatelessConfig, lambda: StatelessConfig(request_state_secret="x" * 32), id="stateless"),
    pytest.param(AuthConfig, lambda: AuthConfig(validator=_validator), id="auth"),
    pytest.param(OAuthConfig, lambda: _oauth(), id="oauth"),
    pytest.param(SessionConfig, lambda: SessionConfig(callbacks=_callbacks()), id="session"),
]


@pytest.mark.unit
@pytest.mark.parametrize(("config_class", "make"), _FROZEN_CONFIG_FACTORIES)
def test_config_is_frozen_and_keyword_only(config_class: type, make: collections.abc.Callable[[], object]) -> None:
    instance = make()
    field_name = dataclasses.fields(instance)[0].name  # ty: ignore[invalid-argument-type]

    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(instance, field_name, None)
    with pytest.raises(TypeError, match="takes 1 positional argument"):
        config_class(None)


@pytest.mark.unit
def test_accept_auth_config_with_validator_only() -> None:
    config = AuthConfig(validator=_validator)

    assert config.validator is _validator
    assert config.granted_scopes is None


@pytest.mark.unit
def test_accept_auth_config_with_granted_scopes() -> None:
    assert AuthConfig(validator=_validator, granted_scopes=_scopes).granted_scopes is _scopes


@pytest.mark.unit
def test_accept_auth_config_with_partial_of_async_validator() -> None:
    async def keyed_validator(key: str, request: object, api_key: str | None, bearer_token: str | None) -> bool:
        return True

    validator = functools.partial(keyed_validator, "k")

    assert AuthConfig(validator=validator).validator is validator


@pytest.mark.unit
def test_accept_auth_config_with_async_call_object() -> None:
    class CallableValidator:
        async def __call__(self, request: object, api_key: str | None, bearer_token: str | None) -> bool:
            return True

    validator = CallableValidator()

    assert AuthConfig(validator=validator).validator is validator


@pytest.mark.unit
def test_reject_auth_config_validator_partial_of_sync_function() -> None:
    def sync_keyed(key: str, request: object, api_key: object, bearer_token: object) -> bool:
        return True

    with pytest.raises(ValueError, match=r"AuthConfig\.validator must be an `async def` .* got partial"):
        AuthConfig(validator=functools.partial(sync_keyed, "k"))  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_reject_auth_config_validator_not_callable() -> None:
    with pytest.raises(ValueError, match=re.escape("AuthConfig.validator must be an async callable, got str.")):
        AuthConfig(validator="nope")  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_reject_auth_config_validator_missing_value() -> None:
    with pytest.raises(ValueError, match=re.escape("AuthConfig.validator must be an async callable, got NoneType.")):
        AuthConfig(validator=None)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_reject_auth_config_validator_sync() -> None:
    def sync_validator(request: object, api_key: object, bearer_token: object) -> bool:
        return True

    with pytest.raises(ValueError, match=r"AuthConfig\.validator must be an `async def` .* got .*sync_validator"):
        AuthConfig(validator=sync_validator)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_reject_auth_config_validator_wrong_arity() -> None:
    async def two_args(request: object, api_key: object) -> bool:
        return True

    with pytest.raises(
        ValueError, match=r"AuthConfig\.validator is called with .* cannot accept three positional"
    ) as e:
        AuthConfig(validator=two_args)  # ty: ignore[invalid-argument-type]
    assert isinstance(e.value.__cause__, TypeError)


@pytest.mark.unit
def test_reject_auth_config_granted_scopes_not_callable() -> None:
    with pytest.raises(ValueError, match=re.escape("AuthConfig.granted_scopes must be callable.")):
        AuthConfig(validator=_validator, granted_scopes="read")  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_reject_auth_config_granted_scopes_async() -> None:
    async def reader(auth_context: object) -> list[str]:
        return []

    with pytest.raises(
        ValueError, match=re.escape("AuthConfig.granted_scopes must be a synchronous callable, not an async def.")
    ):
        AuthConfig(validator=_validator, granted_scopes=reader)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_normalize_oauth_config_sequences_to_tuples() -> None:
    config = _oauth(authorization_servers=["https://auth.example.com"], scopes_supported=["read", "write", "read"])

    assert config.authorization_servers == ("https://auth.example.com",)
    assert config.scopes_supported == ("read", "write")


@pytest.mark.unit
def test_accept_oauth_config_without_scopes_supported() -> None:
    assert _oauth().scopes_supported == ()


@pytest.mark.unit
def test_hash_oauth_config() -> None:
    assert hash(_oauth()) == hash(_oauth())
    assert _oauth() == _oauth()


@pytest.mark.unit
@pytest.mark.parametrize(
    "base_url",
    ["api.example.com", "ftp://x.com", "https://", "https://a b.com", "https://u@x.com", "https://x.com?q=1", "x'y", 5],
)
def test_reject_oauth_config_base_url_invalid(base_url: object) -> None:
    expected = (
        "OAuthConfig.base_url must be an absolute http(s) URL with a host and no whitespace, quotes, backslash, "
        "control characters, userinfo, query, fragment or invalid port, got " + repr(base_url) + "."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        _oauth(base_url=base_url)


@pytest.mark.unit
@pytest.mark.parametrize(
    "resource",
    [
        "https://x.com/a/../b",
        "https://x.com/a%20b",
        "https://x.com/a?q",
        "ftp://x.com/a",
        "https://x.com//a/b",
        "https://x.com/a\\b",
        "https://x.com/{a}",
        "https://x.com/é",
        "https://x.com:abc/a",
        "not a url",
        "",
        5,
    ],
)
def test_reject_oauth_config_resource_invalid(resource: object) -> None:
    expected = (
        "OAuthConfig.resource must be an absolute http(s) URL with a host, no userinfo, query, fragment, dot or "
        "empty path segments, whitespace, quotes, backslash, braces, percent-encoding or non-ASCII characters, "
        "got " + repr(resource) + "."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        _oauth(resource=resource)


@pytest.mark.unit
@pytest.mark.parametrize(
    "resource", ["https://x.com/a/b", "https://x.com:8443/a", "https://x.com/a/", "https://x.com/"]
)
def test_accept_oauth_config_resource_with_path_port_or_trailing_slash(resource: str) -> None:
    assert _oauth(resource=resource).resource == resource


@pytest.mark.unit
@pytest.mark.parametrize("servers", [[], "https://auth.example.com", [""], [5], None])
def test_reject_oauth_config_authorization_servers_invalid(servers: object) -> None:
    expected = (
        "OAuthConfig.authorization_servers must be a non-empty sequence of non-empty strings, got "
        + repr(servers)
        + "."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        _oauth(authorization_servers=servers)


@pytest.mark.unit
@pytest.mark.parametrize("scopes", ["read", ["bad scope"], [5], [""], {"a"}])
def test_reject_oauth_config_scopes_supported_invalid(scopes: object) -> None:
    with pytest.raises(ValueError, match=r"OAuthConfig\.scopes_supported"):
        _oauth(scopes_supported=scopes)


@pytest.mark.unit
def test_accept_session_config_with_store() -> None:
    store = InMemorySessionStore()
    config = SessionConfig(store=store)

    assert config.store is store
    assert config.callbacks is None
    assert config.legacy_sse is False
    assert config.sampling_enabled is False
    assert config.max_listen_streams_per_caller == 10


@pytest.mark.unit
def test_accept_session_config_with_optional_settings() -> None:
    def subscriber(*args: object) -> None:
        return None

    store = InMemorySessionStore()
    legacy = SessionConfig(store=store, legacy_sse=True, event_subscriber=subscriber)  # ty: ignore[invalid-argument-type]
    sampling = SessionConfig(store=store, sampling_enabled=True)
    capped = SessionConfig(store=store, max_listen_streams_per_caller=5)

    assert legacy.event_subscriber is subscriber
    assert sampling.sampling_enabled is True
    assert capped.max_listen_streams_per_caller == 5


@pytest.mark.unit
@pytest.mark.parametrize("cap", [1, None])
def test_reject_session_config_listen_cap_with_callbacks_and_no_legacy_sse(cap: int | None) -> None:
    message = (
        "SessionConfig.max_listen_streams_per_caller requires store or legacy_sse=True; "
        "callback-managed sessions without legacy_sse open no streams to cap."
    )

    with pytest.raises(ValueError, match=re.escape(message)):
        SessionConfig(callbacks=_callbacks(), max_listen_streams_per_caller=cap)


@pytest.mark.unit
def test_accept_session_config_with_callbacks_and_default_cap() -> None:
    implicit = SessionConfig(callbacks=_callbacks())
    explicit = SessionConfig(callbacks=_callbacks(), max_listen_streams_per_caller=10)

    assert implicit.max_listen_streams_per_caller == 10
    assert explicit.max_listen_streams_per_caller == 10


@pytest.mark.unit
def test_reject_session_config_with_callbacks_and_zero_cap_names_positive_int() -> None:
    with pytest.raises(ValueError, match=re.escape("must be a positive int or None")):
        SessionConfig(callbacks=_callbacks(), max_listen_streams_per_caller=0)


@pytest.mark.unit
def test_reject_session_config_source_missing() -> None:
    with pytest.raises(ValueError, match=re.escape("SessionConfig requires store or callbacks; pass exactly one.")):
        SessionConfig()


@pytest.mark.unit
def test_reject_session_config_source_both() -> None:
    with pytest.raises(
        ValueError,
        match=re.escape("SessionConfig.store and SessionConfig.callbacks are mutually exclusive; pass one."),
    ):
        SessionConfig(store=InMemorySessionStore(), callbacks=_callbacks())


@pytest.mark.unit
def test_reject_session_config_store_class() -> None:
    expected = (
        "SessionConfig.store must be a SessionStore instance, got the class InMemorySessionStore. "
        "Pass an instance, e.g. store=InMemorySessionStore()."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        SessionConfig(store=InMemorySessionStore)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_reject_session_config_store_wrong_type() -> None:
    with pytest.raises(ValueError, match=re.escape("SessionConfig.store must be a SessionStore instance, got dict.")):
        SessionConfig(store={})  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_reject_session_config_callbacks_wrong_type() -> None:
    with pytest.raises(
        ValueError, match=re.escape("SessionConfig.callbacks must be a SessionCallbacks instance, got dict.")
    ):
        SessionConfig(callbacks={})  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_reject_session_config_legacy_sse_not_bool() -> None:
    with pytest.raises(ValueError, match=re.escape("SessionConfig.legacy_sse must be a bool.")):
        SessionConfig(store=InMemorySessionStore(), legacy_sse=1)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_reject_session_config_sampling_enabled_not_bool() -> None:
    with pytest.raises(ValueError, match=re.escape("SessionConfig.sampling_enabled must be a bool.")):
        SessionConfig(store=InMemorySessionStore(), sampling_enabled="yes")  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_reject_session_config_event_subscriber_without_legacy_sse() -> None:
    expected = (
        "SessionConfig.event_subscriber requires legacy_sse=True; "
        "its events are delivered only on the legacy GET stream."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        SessionConfig(store=InMemorySessionStore(), event_subscriber=lambda *a: None)  # ty: ignore[invalid-argument-type]


@pytest.mark.unit
def test_reject_session_config_sampling_enabled_with_callbacks() -> None:
    expected = (
        "SessionConfig.sampling_enabled=True requires store; callback-managed sessions cannot carry sampling requests."
    )
    with pytest.raises(ValueError, match=re.escape(expected)):
        SessionConfig(callbacks=_callbacks(), sampling_enabled=True)


@pytest.mark.unit
@pytest.mark.parametrize("cap", [0, -1, True, "5", 1.5])
def test_reject_session_config_max_listen_streams_invalid(cap: object) -> None:
    with pytest.raises(
        ValueError, match=re.escape("SessionConfig.max_listen_streams_per_caller must be a positive int or None.")
    ):
        SessionConfig(store=InMemorySessionStore(), max_listen_streams_per_caller=cap)  # ty: ignore[invalid-argument-type]


def _assert_identity_decorator_hint(factory: object) -> None:
    hints = get_type_hints(factory)["return"]
    assert get_origin(hints) is collections.abc.Callable
    (params, ret) = get_args(hints)
    assert isinstance(ret, TypeVar)
    assert params == [ret]


@pytest.mark.unit
def test_get_type_hints_decorator_factories_return_same_typevar_both_sides() -> None:
    from fastapi_mcp_router.prompts import PromptRegistry
    from fastapi_mcp_router.registry import ToolRegistry

    for factory in (
        MCPRouter.tool,
        MCPRouter.resource,
        MCPRouter.prompt,
        ToolRegistry.tool,
        ResourceRegistry.resource,
        PromptRegistry.prompt,
    ):
        _assert_identity_decorator_hint(factory)


@pytest.mark.unit
def test_decorators_return_original_function() -> None:
    mcp = MCPRouter()

    async def tool_fn() -> str:
        return "x"

    async def resource_fn() -> str:
        return "x"

    async def prompt_fn() -> str:
        return "x"

    assert mcp.tool()(tool_fn) is tool_fn
    assert mcp.resource("test://r")(resource_fn) is resource_fn
    assert mcp.prompt()(prompt_fn) is prompt_fn


@pytest.mark.unit
def test_get_type_hints_completion_handler_uses_alias() -> None:
    annotation = inspect.signature(MCPRouter.__init__).parameters["completion_handler"].annotation
    assert get_args(annotation)[0] is CompletionHandler
    assert "CompletionHandler" in fastapi_mcp_router.__all__


@pytest.mark.unit
def test_content_block_is_union_of_five_block_types() -> None:
    union, discriminator = get_args(fastapi_mcp_router.ContentBlock)
    assert discriminator.discriminator == "type"
    assert set(get_args(union)) == {
        fastapi_mcp_router.TextContent,
        fastapi_mcp_router.ImageContent,
        fastapi_mcp_router.AudioContent,
        fastapi_mcp_router.ResourceLinkContent,
        fastapi_mcp_router.EmbeddedResource,
    }
    assert "ContentBlock" in fastapi_mcp_router.__all__


@pytest.mark.unit
def test_models_accept_snake_case_construction_and_camel_case_validation() -> None:
    from fastapi_mcp_router.types import ImageContent, ToolResponse

    assert ImageContent(data="aGk=", mime_type="image/png").mime_type == "image/png"
    assert ImageContent.model_validate({"data": "aGk=", "mimeType": "image/png"}).mime_type == "image/png"
    assert Icon(src="https://example.com/i.png", mime_type="image/png").mime_type == "image/png"
    assert Icon.model_validate({"src": "https://example.com/i.png", "mimeType": "image/png"}).mime_type == "image/png"
    assert ToolResponse(content=[], is_error=True).is_error is True
    assert ToolResponse.model_validate({"content": [], "isError": True}).is_error is True


@pytest.mark.unit
def test_build_content_block_emits_camel_case_mime_type() -> None:
    from fastapi_mcp_router.methods import build_content_block
    from fastapi_mcp_router.types import ImageContent

    wire = build_content_block(ImageContent(data="aGk=", mime_type="image/png"))

    assert wire["mimeType"] == "image/png"
    assert "mime_type" not in wire


@pytest.mark.unit
def test_icon_dump_emits_camel_case_mime_type() -> None:
    icon = Icon(src="https://example.com/i.png", mime_type="image/png")

    wire = icon.model_dump(mode="json", by_alias=True, exclude_none=True)

    assert wire["mimeType"] == "image/png"
    assert "mime_type" not in wire


@pytest.mark.unit
@pytest.mark.parametrize(
    "src",
    [
        "data:image/svg+xml;BASE64," + base64.b64encode(b"<svg><script>x</script></svg>").decode(),
        "data:image/svg+xml; base64," + base64.b64encode(b"<svg><script>x</script></svg>").decode(),
        "data:image/svg+xml;base64," + "".join(f"%{b:02X}" for b in base64.b64encode(b"<svg><script>x</script></svg>")),
        "data:image/svg+xml;base64,"
        + base64.b64encode(b"<svg><script>x</script></svg>").decode()[:8]
        + " \n"
        + base64.b64encode(b"<svg><script>x</script></svg>").decode()[8:],
    ],
    ids=["upper-case-flag", "space-before-flag", "percent-encoded", "whitespace-in-payload"],
)
def test_icon_rejects_script_hidden_in_whatwg_base64_data_url(src: str) -> None:
    with pytest.raises(ValueError, match="executable content"):
        Icon(src=src)


@pytest.mark.unit
def test_icon_accepts_benign_upper_case_base64_png() -> None:
    payload = base64.b64encode(bytes.fromhex("89504e470d0a1a0a") + bytes(range(64))).decode()

    assert Icon(src="data:image/png;BASE64," + payload).src.endswith(payload)


@pytest.mark.unit
@pytest.mark.parametrize("base_url", ["https://a:abc", "https://a\\b", "https://a:99999"])
def test_is_valid_base_url_rejects_backslash_and_bad_port(base_url: str) -> None:
    from fastapi_mcp_router.types import _is_valid_base_url

    assert _is_valid_base_url(base_url) is False


@pytest.mark.unit
def test_collect_mcp_headers_rejects_number_type() -> None:
    from fastapi_mcp_router.types import _collect_mcp_headers

    schema = {"type": "object", "properties": {"a": {"type": "number", "x-mcp-header": "N"}}}
    with pytest.raises(ValueError, match=r"requires a string, integer or boolean property; number is not permitted"):
        _collect_mcp_headers("t", cast(dict[str, object], schema))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("schema", "pointer"),
    [
        (
            {"type": "object", "properties": {}, "$defs": {"D": {"properties": {"a": {"x-mcp-header": "H"}}}}},
            "/$defs/D/properties/a",
        ),
        (
            {
                "type": "object",
                "properties": {"l": {"type": "array", "items": {"type": "string", "x-mcp-header": "H"}}},
            },
            "/properties/l/items",
        ),
        (
            {
                "type": "object",
                "properties": {"a": {"anyOf": [{"type": "string", "x-mcp-header": "H"}, {"type": "null"}]}},
            },
            "/properties/a/anyOf/0",
        ),
        ({"type": "object", "x-mcp-header": "H", "properties": {}}, "the schema root"),
    ],
    ids=["defs", "items", "anyof", "root"],
)
def test_collect_mcp_headers_rejects_annotation_off_top_level_property(schema: dict[str, object], pointer: str) -> None:
    from fastapi_mcp_router.types import _collect_mcp_headers

    with pytest.raises(
        ValueError, match=r"only allowed on a top-level input property; found at " + re.escape(pointer) + "$"
    ):
        _collect_mcp_headers("t", schema)


@pytest.mark.unit
def test_collect_mcp_headers_accepts_property_named_like_annotation_and_ignores_data_keywords() -> None:
    from fastapi_mcp_router.types import _collect_mcp_headers

    schema: dict[str, object] = {
        "type": "object",
        "properties": {
            "x-mcp-header": {"type": "string"},
            "b": {
                "type": "string",
                "x-mcp-header": "B",
                "default": {"x-mcp-header": "bad"},
                "examples": [{"x-mcp-header": "bad"}],
                "const": {"x-mcp-header": "bad"},
                "enum": [{"x-mcp-header": "bad"}],
            },
        },
    }

    assert _collect_mcp_headers("t", schema) == {"b": "B"}
