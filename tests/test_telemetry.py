"""Unit and integration tests for the telemetry module.

Tests get_tracer() and get_meter() behavior under three conditions:
- enable=False: always returns None regardless of OTel availability
- opentelemetry cannot be imported (OTel not installed): returns None
- OTel available: returns a tracer/meter instance

Integration tests verify router telemetry behavior using mock tracers/meters
injected by patching get_tracer and get_meter before router creation.
"""

import hashlib
import importlib.util
import logging
import sys
from collections.abc import Callable
from contextvars import Token
from types import ModuleType
from unittest.mock import MagicMock, patch

import httpx2
import pytest
from fastapi import FastAPI, HTTPException
from opentelemetry import baggage, context, trace

from fastapi_mcp_router import AuthConfig, MCPRouter, TelemetryConfig, ToolError, telemetry
from fastapi_mcp_router.telemetry import log_tag, record_span_error, trace_context_from_meta

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_tracer() -> MagicMock:
    """Build a MagicMock tracer with a context-manager span.

    Returns:
        MagicMock tracer where start_as_current_span returns a context-manager
        that yields a MagicMock span with a set_attribute method.
    """
    mock_span = MagicMock()
    mock_span_cm = MagicMock()
    mock_span_cm.__enter__ = MagicMock(return_value=mock_span)
    mock_span_cm.__exit__ = MagicMock(return_value=False)
    mock_tracer = MagicMock()
    mock_tracer.start_as_current_span = MagicMock(return_value=mock_span_cm)
    return mock_tracer


def _make_mock_meter() -> MagicMock:
    """Build a MagicMock meter with a counter.

    Returns:
        MagicMock meter where create_counter returns a MagicMock counter
        with an add method.
    """
    mock_counter = MagicMock()
    mock_meter = MagicMock()
    mock_meter.create_counter = MagicMock(return_value=mock_counter)
    return mock_meter


def _tools_call_body(tool_name: str, args: dict) -> dict:
    """Build a JSON-RPC tools/call request body.

    Args:
        tool_name: Name of the MCP tool to call.
        args: Arguments dict to pass to the tool.

    Returns:
        Dict representing a valid JSON-RPC 2.0 tools/call request.
    """
    return {
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": args},
        "id": 1,
    }


@pytest.fixture(name="telemetry_without_otel")
def telemetry_without_otel_fixture(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load a separate copy of the telemetry module while opentelemetry cannot be imported."""
    monkeypatch.setitem(sys.modules, "opentelemetry", None)
    spec = importlib.util.spec_from_file_location("telemetry_without_otel", telemetry.__file__)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# Unit tests: get_tracer()
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_get_tracer_returns_none_when_disabled() -> None:
    """get_tracer(enable=False) returns None regardless of OTel availability.

    TelemetryConfig(enabled=False) suppresses all MCP spans.
    """
    from fastapi_mcp_router.telemetry import get_tracer

    mock_trace_module = MagicMock()
    with patch("fastapi_mcp_router.telemetry._otel_trace", mock_trace_module):
        result = get_tracer(enable=False)

    assert result is None
    mock_trace_module.get_tracer.assert_not_called()


@pytest.mark.unit
def test_get_tracer_returns_none_when_otel_not_installed(telemetry_without_otel: ModuleType) -> None:
    """get_tracer(enable=True) returns None when opentelemetry cannot be imported.

    Covers EC-3 and AC-10: opentelemetry-api not installed -> no errors, None returned.
    """
    assert telemetry_without_otel.get_tracer(enable=True) is None


@pytest.mark.unit
def test_get_tracer_returns_tracer_when_otel_available() -> None:
    """get_tracer(enable=True) calls get_tracer('fastapi-mcp-router') on the trace module.

    Covers IR-5 and AC-9: with OTel installed, a tracer is returned.
    """
    from fastapi_mcp_router.telemetry import get_tracer

    mock_tracer_instance = MagicMock()
    mock_trace_module = MagicMock()
    mock_trace_module.get_tracer = MagicMock(return_value=mock_tracer_instance)

    with patch("fastapi_mcp_router.telemetry._otel_trace", mock_trace_module):
        result = get_tracer(enable=True)

    assert result is mock_tracer_instance
    mock_trace_module.get_tracer.assert_called_once_with("fastapi-mcp-router")


# ---------------------------------------------------------------------------
# Unit tests: get_meter()
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_get_meter_returns_none_when_disabled() -> None:
    """get_meter(enable=False) returns None regardless of OTel availability.

    TelemetryConfig(enabled=False) suppresses all MCP metrics.
    """
    from fastapi_mcp_router.telemetry import get_meter

    mock_metrics_module = MagicMock()
    with patch("fastapi_mcp_router.telemetry._otel_metrics", mock_metrics_module):
        result = get_meter(enable=False)

    assert result is None
    mock_metrics_module.get_meter.assert_not_called()


@pytest.mark.unit
def test_get_meter_returns_none_when_otel_not_installed(telemetry_without_otel: ModuleType) -> None:
    """get_meter(enable=True) returns None when opentelemetry cannot be imported.

    Covers EC-3 and AC-16: opentelemetry-api not installed -> no errors, None returned.
    """
    assert telemetry_without_otel.get_meter(enable=True) is None


@pytest.mark.unit
def test_get_meter_returns_meter_when_otel_available() -> None:
    """get_meter(enable=True) calls get_meter('fastapi-mcp-router') on the metrics module.

    Covers IR-5 and AC-12: with OTel installed, a meter is returned.
    """
    from fastapi_mcp_router.telemetry import get_meter

    mock_meter_instance = MagicMock()
    mock_metrics_module = MagicMock()
    mock_metrics_module.get_meter = MagicMock(return_value=mock_meter_instance)

    with patch("fastapi_mcp_router.telemetry._otel_metrics", mock_metrics_module):
        result = get_meter(enable=True)

    assert result is mock_meter_instance
    mock_metrics_module.get_meter.assert_called_once_with("fastapi-mcp-router")


# ---------------------------------------------------------------------------
# Integration fixtures
# ---------------------------------------------------------------------------


def _register_echo(mcp: MCPRouter) -> None:
    """Register one echo tool for telemetry integration tests.

    Args:
        mcp: Router to register the 'echo' tool on.
    """

    @mcp.tool()
    async def echo(message: str) -> str:
        """Echo the message back."""
        return message


# ---------------------------------------------------------------------------
# Integration test: AC-9 -- tools/call span has correct attributes
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_span_has_correct_attributes() -> None:
    """tools/call request sets four span attributes per OTel RPC semantic conventions.

    Covers AC-9: rpc.system.name=jsonrpc, rpc.method=tools/call,
    rpc.jsonrpc.version=2.0, mcp.tool.name=<name>.
    Covers AC-18: span attributes use OTel RPC semantic convention string literals.
    """
    mock_tracer = _make_mock_tracer()
    mock_span = mock_tracer.start_as_current_span.return_value.__enter__.return_value

    with patch("fastapi_mcp_router.router.get_tracer", return_value=mock_tracer):
        fastapi_app = FastAPI()
        mcp_router = MCPRouter(telemetry=TelemetryConfig(enabled=True))
        _register_echo(mcp_router)
        fastapi_app.include_router(mcp_router, prefix="/mcp")

        transport = httpx2.ASGITransport(app=fastapi_app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/mcp",
                json=_tools_call_body("echo", {"message": "hello"}),
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )

    assert response.status_code == 200
    assert "result" in response.json()
    # Verify the span received all four required attributes.
    mock_span.set_attribute.assert_any_call("rpc.system.name", "jsonrpc")
    mock_span.set_attribute.assert_any_call("rpc.method", "tools/call")
    mock_span.set_attribute.assert_any_call("rpc.jsonrpc.version", "2.0")
    mock_span.set_attribute.assert_any_call("mcp.tool.name", "echo")


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("tool_name", ["no_such_tool\nforged", "x" * 500])
async def test_tools_call_span_name_omits_unknown_tool_name(tool_name: str) -> None:
    """An unregistered or oversized tool name never reaches the span name or attribute."""
    mock_tracer = _make_mock_tracer()
    mock_span = mock_tracer.start_as_current_span.return_value.__enter__.return_value

    with patch("fastapi_mcp_router.router.get_tracer", return_value=mock_tracer):
        fastapi_app = FastAPI()
        mcp_router = MCPRouter(telemetry=TelemetryConfig(enabled=True))
        _register_echo(mcp_router)
        fastapi_app.include_router(mcp_router, prefix="/mcp")

        transport = httpx2.ASGITransport(app=fastapi_app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post(
                "/mcp",
                json=_tools_call_body(tool_name, {}),
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )

    mock_tracer.start_as_current_span.assert_called_once_with("mcp tools/call unknown")
    mock_span.set_attribute.assert_any_call("mcp.tool.name", "unknown")


# ---------------------------------------------------------------------------
# Integration test: TelemetryConfig(enabled=False) suppresses spans
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_telemetry_config_disabled_suppresses_spans() -> None:
    """TelemetryConfig(enabled=False) means get_tracer returns None and no span is created.

    TelemetryConfig(enabled=False) suppresses all MCP spans even with
    opentelemetry-api conceptually available.
    """
    mock_trace_module = MagicMock()
    mock_tracer = MagicMock()
    mock_trace_module.get_tracer = MagicMock(return_value=mock_tracer)

    with patch("fastapi_mcp_router.telemetry._otel_trace", mock_trace_module):
        fastapi_app = FastAPI()
        # TelemetryConfig(enabled=False) must prevent get_tracer from calling trace.get_tracer.
        mcp_router = MCPRouter(telemetry=TelemetryConfig(enabled=False))
        _register_echo(mcp_router)
        fastapi_app.include_router(mcp_router, prefix="/mcp")

        transport = httpx2.ASGITransport(app=fastapi_app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/mcp",
                json=_tools_call_body("echo", {"message": "hello"}),
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )

    assert response.status_code == 200
    # _otel_trace.get_tracer must not have been called.
    mock_trace_module.get_tracer.assert_not_called()
    # The returned tracer mock must not have had start_as_current_span called.
    mock_tracer.start_as_current_span.assert_not_called()


# ---------------------------------------------------------------------------
# Integration test: AC-12 -- request counter incremented with rpc.method
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_request_counter_incremented_with_rpc_method() -> None:
    """Each JSON-RPC request increments mcp.server.request.count with rpc.method attribute.

    Covers AC-12: counter.add(1, {"rpc.method": method}) called for tools/call.
    """
    mock_meter = _make_mock_meter()
    mock_counter = mock_meter.create_counter.return_value

    with (
        patch("fastapi_mcp_router.router.get_tracer", return_value=None),
        patch("fastapi_mcp_router.router.get_meter", return_value=mock_meter),
    ):
        fastapi_app = FastAPI()
        mcp_router = MCPRouter(telemetry=TelemetryConfig(enabled=True))
        _register_echo(mcp_router)
        fastapi_app.include_router(mcp_router, prefix="/mcp")

        transport = httpx2.ASGITransport(app=fastapi_app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/mcp",
                json=_tools_call_body("echo", {"message": "world"}),
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )

    assert response.status_code == 200
    # Counter must have been created with the correct name.
    mock_meter.create_counter.assert_called_once_with("mcp.server.request.count")
    # Counter add must have been called with method="tools/call".
    mock_counter.add.assert_called_once_with(1, {"rpc.method": "tools/call"})


# ---------------------------------------------------------------------------
# Integration test: AC-12 -- counter incremented for each method
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_request_counter_incremented_for_initialize() -> None:
    """initialize request increments mcp.server.request.count with rpc.method=initialize.

    Covers AC-12: counter incremented for every JSON-RPC method, not just tools/call.
    """
    mock_meter = _make_mock_meter()
    mock_counter = mock_meter.create_counter.return_value

    with (
        patch("fastapi_mcp_router.router.get_tracer", return_value=None),
        patch("fastapi_mcp_router.router.get_meter", return_value=mock_meter),
    ):
        fastapi_app = FastAPI()
        mcp_router = MCPRouter(telemetry=TelemetryConfig(enabled=True))
        _register_echo(mcp_router)
        fastapi_app.include_router(mcp_router, prefix="/mcp")

        transport = httpx2.ASGITransport(app=fastapi_app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-06-18"},
                    "id": 1,
                },
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )

    assert response.status_code == 200
    mock_counter.add.assert_called_once_with(1, {"rpc.method": "initialize"})


# ---------------------------------------------------------------------------
# Integration test: legacy counter label cardinality is bounded
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_request_counter_labels_unknown_method_as_unknown_on_legacy_path() -> None:
    """A client-supplied unhandled method is labelled "unknown" on the legacy path.

    Using the raw method string as the label would make metric cardinality unbounded.
    """
    mock_meter = _make_mock_meter()
    mock_counter = mock_meter.create_counter.return_value

    with (
        patch("fastapi_mcp_router.router.get_tracer", return_value=None),
        patch("fastapi_mcp_router.router.get_meter", return_value=mock_meter),
    ):
        fastapi_app = FastAPI()
        mcp_router = MCPRouter(telemetry=TelemetryConfig(enabled=True))
        _register_echo(mcp_router)
        fastapi_app.include_router(mcp_router, prefix="/mcp")

        transport = httpx2.ASGITransport(app=fastapi_app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "method": "bogus/unique-7f3a", "id": 1},
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )

    assert response.status_code == 200
    mock_counter.add.assert_called_once_with(1, {"rpc.method": "unknown"})


# ---------------------------------------------------------------------------
# Integration test: AC-22 / EC-4 -- span creation failure does not break request
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_span_creation_failure_does_not_break_request() -> None:
    """Span creation raising an exception still delivers a valid JSON-RPC response.

    Covers AC-22 and EC-4: OTel span creation failure does not prevent
    JSON-RPC response delivery. The router catches and logs the exception.
    """
    broken_tracer = MagicMock()
    broken_tracer.start_as_current_span = MagicMock(side_effect=RuntimeError("otel broken"))

    with patch("fastapi_mcp_router.router.get_tracer", return_value=broken_tracer):
        fastapi_app = FastAPI()
        mcp_router = MCPRouter(telemetry=TelemetryConfig(enabled=True))
        _register_echo(mcp_router)
        fastapi_app.include_router(mcp_router, prefix="/mcp")

        transport = httpx2.ASGITransport(app=fastapi_app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/mcp",
                json=_tools_call_body("echo", {"message": "resilience"}),
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )

    assert response.status_code == 200
    body = response.json()
    # JSON-RPC response must still have a valid result (no error).
    assert "result" in body
    assert "error" not in body


@pytest.mark.asyncio
@pytest.mark.integration
async def test_span_creation_failure_log_escapes_forged_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A newline in the span creation error cannot forge a log line."""
    broken_tracer = MagicMock()
    broken_tracer.start_as_current_span = MagicMock(side_effect=RuntimeError("\n2026-12-03 INFO forged"))

    with (
        caplog.at_level(logging.WARNING, logger="fastapi_mcp_router"),
        patch("fastapi_mcp_router.router.get_tracer", return_value=broken_tracer),
    ):
        fastapi_app = FastAPI()
        mcp_router = MCPRouter(telemetry=TelemetryConfig(enabled=True))
        _register_echo(mcp_router)
        fastapi_app.include_router(mcp_router, prefix="/mcp")

        transport = httpx2.ASGITransport(app=fastapi_app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/mcp",
                json=_tools_call_body("echo", {"message": "resilience"}),
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )

    assert response.status_code == 200
    assert "\n2026-12-03 INFO forged" not in caplog.text
    assert any("\\n2026-12-03 INFO forged" in r.getMessage() for r in caplog.records)


# ---------------------------------------------------------------------------
# Integration test: AC-13 -- parent span context propagation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tracer_receives_start_as_current_span_call_per_tools_call() -> None:
    """Tracer's start_as_current_span is invoked for each tools/call request.

    Covers AC-13: the router calls start_as_current_span, which inherits
    whatever parent span context OTel propagation has established.
    Two sequential tools/call requests produce two start_as_current_span calls.
    """
    mock_tracer = _make_mock_tracer()

    with patch("fastapi_mcp_router.router.get_tracer", return_value=mock_tracer):
        fastapi_app = FastAPI()
        mcp_router = MCPRouter(telemetry=TelemetryConfig(enabled=True))
        _register_echo(mcp_router)
        fastapi_app.include_router(mcp_router, prefix="/mcp")

        transport = httpx2.ASGITransport(app=fastapi_app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post(
                "/mcp",
                json=_tools_call_body("echo", {"message": "first"}),
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )
            await client.post(
                "/mcp",
                json=_tools_call_body("echo", {"message": "second"}),
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )

    assert mock_tracer.start_as_current_span.call_count == 2


# ---------------------------------------------------------------------------
# Integration test: AC-17 -- non-tools/call methods do NOT create a span
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.integration
async def test_non_tools_call_methods_do_not_create_span() -> None:
    """initialize and tools/list do not invoke start_as_current_span.

    Covers AC-17: span creation is scoped to tools/call only; the tracer
    is available for application-level exporters but the library only
    creates spans for tools/call.
    """
    mock_tracer = _make_mock_tracer()

    with patch("fastapi_mcp_router.router.get_tracer", return_value=mock_tracer):
        fastapi_app = FastAPI()
        mcp_router = MCPRouter(telemetry=TelemetryConfig(enabled=True))
        _register_echo(mcp_router)
        fastapi_app.include_router(mcp_router, prefix="/mcp")

        transport = httpx2.ASGITransport(app=fastapi_app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "method": "initialize",
                    "params": {"protocolVersion": "2025-06-18"},
                    "id": 1,
                },
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )
            await client.post(
                "/mcp",
                json={"jsonrpc": "2.0", "method": "tools/list", "params": {}, "id": 2},
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )

    mock_tracer.start_as_current_span.assert_not_called()


# ---------------------------------------------------------------------------
# Inbound trace context from _meta
# ---------------------------------------------------------------------------

_TRACE_ID = "0af7651916cd43dd8448eb211c80319c"
_TRACEPARENT = f"00-{_TRACE_ID}-b7ad6b7169203331-01"


def _current_trace_id() -> int:
    """Return the trace id of the current span context (0 when none)."""
    return trace.get_current_span().get_span_context().trace_id


@pytest.mark.unit
def test_trace_context_from_meta_sets_trace_tracestate_and_baggage() -> None:
    """The extracted context is current inside the block; baggage only when opted in."""
    meta = {"traceparent": _TRACEPARENT, "tracestate": "vendor=abc", "baggage": "user=alice"}

    with trace_context_from_meta(meta, True, True):
        span_context = trace.get_current_span().get_span_context()
        assert span_context.trace_id == int(_TRACE_ID, 16)
        assert span_context.trace_state.get("vendor") == "abc"
        assert baggage.get_baggage("user") == "alice"


@pytest.mark.unit
def test_trace_context_from_meta_ignores_baggage_by_default() -> None:
    """Without the baggage opt-in only traceparent and tracestate are extracted."""
    meta = {"traceparent": _TRACEPARENT, "tracestate": "vendor=abc", "baggage": "user=alice"}

    with trace_context_from_meta(meta, True):
        assert _current_trace_id() == int(_TRACE_ID, 16)
        assert baggage.get_baggage("user") is None


@pytest.mark.unit
def test_trace_context_from_meta_detaches_after_block() -> None:
    """After the block the span context is invalid and the baggage is gone."""
    with trace_context_from_meta({"traceparent": _TRACEPARENT, "baggage": "user=alice"}, True, True):
        pass

    assert not trace.get_current_span().get_span_context().is_valid
    assert baggage.get_baggage("user") is None


@pytest.mark.unit
def test_trace_context_from_meta_detaches_when_the_block_raises() -> None:
    """An exception leaves the block unchanged and the request's context does not leak past it."""
    with pytest.raises(KeyError, match="boom"), trace_context_from_meta({"traceparent": _TRACEPARENT}, True):
        raise KeyError("boom")

    assert _current_trace_id() == 0


@pytest.mark.unit
def test_trace_context_from_meta_baggage_only_keeps_parent_span() -> None:
    """Baggage-only meta keeps the attached parent span and adds the baggage."""
    parent = trace.NonRecordingSpan(
        trace.SpanContext(trace_id=0xABC, span_id=0xDEF, is_remote=True, trace_flags=trace.TraceFlags(1))
    )
    token = context.attach(trace.set_span_in_context(parent))
    try:
        with trace_context_from_meta({"baggage": "user=alice"}, True, True):
            assert _current_trace_id() == 0xABC
            assert baggage.get_baggage("user") == "alice"
    finally:
        context.detach(token)


@pytest.mark.unit
@pytest.mark.parametrize("value", [5, {"a": "b"}, ["x"], "not-a-traceparent"])
def test_trace_context_from_meta_ignores_invalid_values(value: object, caplog: pytest.LogCaptureFixture) -> None:
    """Non-str and malformed values raise nothing, log nothing and change nothing."""
    with trace_context_from_meta({"traceparent": value, "tracestate": value, "baggage": value}, True):
        assert _current_trace_id() == 0
        assert baggage.get_baggage("user") is None

    assert caplog.records == []


@pytest.mark.unit
@pytest.mark.parametrize("meta", [None, "text", ["traceparent"]])
def test_trace_context_from_meta_ignores_non_dict_meta(meta: object) -> None:
    """A non-dict meta changes nothing."""
    with trace_context_from_meta(meta, True):
        assert _current_trace_id() == 0


@pytest.mark.unit
def test_trace_context_from_meta_disabled_changes_nothing() -> None:
    """enable=False leaves the context untouched."""
    with trace_context_from_meta({"traceparent": _TRACEPARENT}, False):
        assert _current_trace_id() == 0


@pytest.mark.unit
def test_trace_context_from_meta_without_otel_modules_changes_nothing(telemetry_without_otel: ModuleType) -> None:
    """Missing OTel modules make the helper a no-op."""
    with telemetry_without_otel.trace_context_from_meta({"traceparent": _TRACEPARENT}, True):
        assert _current_trace_id() == 0


@pytest.mark.unit
def test_trace_context_from_meta_extraction_failure_log_escapes_forged_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The extraction error is logged escaped and cut to 80 characters, so it cannot forge or flood the log."""
    propagate = MagicMock()
    propagate.extract = MagicMock(side_effect=ValueError("\n2026-12-03 INFO forged" + "x" * 200))

    with (
        caplog.at_level(logging.WARNING, logger="fastapi_mcp_router"),
        patch("fastapi_mcp_router.telemetry._otel_propagate", propagate),
        trace_context_from_meta({"traceparent": "x"}, True),
    ):
        pass

    logged = repr(ValueError("\n2026-12-03 INFO forged" + "x" * 200))[:80]
    assert [r.getMessage() for r in caplog.records] == [f"OTel trace context extraction failed: {logged}"]


@pytest.mark.unit
def test_trace_context_from_meta_detach_failure_is_logged_not_raised(caplog: pytest.LogCaptureFixture) -> None:
    """A detach error after the block becomes one warning, escaped and cut to 80 characters."""
    real_detach = context.detach

    def detach_then_raise(token: Token[context.Context]) -> None:
        real_detach(token)
        raise RuntimeError("\n2026-12-03 INFO forged" + "x" * 200)

    with (
        caplog.at_level(logging.WARNING, logger="fastapi_mcp_router"),
        patch("fastapi_mcp_router.telemetry._otel_context.detach", detach_then_raise),
        trace_context_from_meta({"traceparent": _TRACEPARENT}, True),
    ):
        pass

    logged = repr(RuntimeError("\n2026-12-03 INFO forged" + "x" * 200))[:80]
    assert [r.getMessage() for r in caplog.records] == [f"OTel trace context detach failed: {logged}"]


async def _post_trace_probe(
    *,
    meta: dict | None,
    version: str,
    telemetry: TelemetryConfig | None = None,
    tracer: MagicMock | None = None,
    second_without_meta: bool = False,
    seen_baggage: list[object] | None = None,
) -> list[int]:
    """Call a tool that reports the current trace id and return the reported ids."""

    def register_probe(mcp: MCPRouter) -> None:
        @mcp.tool()
        async def probe() -> str:
            """Return the current trace id."""
            if seen_baggage is not None:
                seen_baggage.append(baggage.get_baggage("user"))
            return str(_current_trace_id())

    params: dict = {"name": "probe", "arguments": {}}
    if meta is not None:
        params["_meta"] = meta
    if version == "2026-07-28":
        params["_meta"] = {
            **params.get("_meta", {}),
            "io.modelcontextprotocol/protocolVersion": version,
            "io.modelcontextprotocol/clientCapabilities": {},
        }
    body = {"jsonrpc": "2.0", "method": "tools/call", "params": params, "id": 1}
    headers = {"MCP-Protocol-Version": version, "X-API-Key": "test-key"}
    if version == "2026-07-28":
        headers.update({"Mcp-Method": "tools/call", "Mcp-Name": "probe"})

    ids: list[int] = []
    patcher = patch("fastapi_mcp_router.router.get_tracer", return_value=tracer) if tracer else None
    if patcher:
        patcher.start()
    try:
        mcp = MCPRouter(telemetry=telemetry)
        register_probe(mcp)
        app = FastAPI()
        app.include_router(mcp, prefix="/mcp")
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            bodies = [body]
            if second_without_meta:
                bodies.append({**body, "params": {"name": "probe", "arguments": {}}, "id": 2})
            for request_body in bodies:
                response = await client.post("/mcp", json=request_body, headers=headers)
                assert response.status_code == 200
                result = response.json()["result"]
                ids.append(int(result["content"][0]["text"]))
    finally:
        if patcher:
            patcher.stop()
    return ids


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("version", ["2025-06-18", "2026-07-28"])
async def test_tools_call_meta_traceparent_is_current_in_tool(version: str) -> None:
    """The tool sees the inbound trace id on legacy and stateless versions."""
    ids = await _post_trace_probe(
        meta={"traceparent": _TRACEPARENT}, version=version, telemetry=TelemetryConfig(extract_trace_context=True)
    )

    assert ids == [int(_TRACE_ID, 16)]


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_without_meta_after_meta_sees_no_trace() -> None:
    """A following request without _meta does not inherit the earlier trace id."""
    ids = await _post_trace_probe(
        meta={"traceparent": _TRACEPARENT},
        version="2025-06-18",
        telemetry=TelemetryConfig(extract_trace_context=True),
        second_without_meta=True,
    )

    assert ids == [int(_TRACE_ID, 16), 0]


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_meta_ignored_by_default() -> None:
    """The default TelemetryConfig leaves the tool with no client trace context."""
    ids = await _post_trace_probe(meta={"traceparent": _TRACEPARENT}, version="2025-06-18")

    assert ids == [0]


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_meta_ignored_when_telemetry_disabled() -> None:
    """TelemetryConfig(enabled=False) leaves the tool with no trace context."""
    ids = await _post_trace_probe(
        meta={"traceparent": _TRACEPARENT},
        version="2025-06-18",
        telemetry=TelemetryConfig(enabled=False),
    )

    assert ids == [0]


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_meta_ignored_when_extract_trace_context_disabled() -> None:
    """extract_trace_context=False leaves the tool with no trace context."""
    ids = await _post_trace_probe(
        meta={"traceparent": _TRACEPARENT},
        version="2025-06-18",
        telemetry=TelemetryConfig(extract_trace_context=False),
    )

    assert ids == [0]


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize(("extract_baggage", "expected"), [(False, None), (True, "alice")])
async def test_tools_call_meta_baggage_follows_extract_baggage_setting(
    extract_baggage: bool, expected: str | None
) -> None:
    """Baggage reaches the tool only when TelemetryConfig opts in."""
    seen: list[object] = []

    await _post_trace_probe(
        meta={"traceparent": _TRACEPARENT, "baggage": "user=alice"},
        version="2025-06-18",
        telemetry=TelemetryConfig(extract_trace_context=True, extract_baggage=extract_baggage),
        seen_baggage=seen,
    )

    assert seen == [expected]


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_span_is_parented_by_meta_context() -> None:
    """The library span starts after the _meta context is attached."""
    seen: list[int] = []
    tracer = _make_mock_tracer()

    def _record(*_args: object, **_kwargs: object) -> MagicMock:
        seen.append(_current_trace_id())
        return tracer.start_as_current_span.return_value

    tracer.start_as_current_span.side_effect = _record

    await _post_trace_probe(
        meta={"traceparent": _TRACEPARENT},
        version="2025-06-18",
        telemetry=TelemetryConfig(extract_trace_context=True),
        tracer=tracer,
    )

    assert seen == [int(_TRACE_ID, 16)]


@pytest.mark.unit
def test_log_tag_accepts_none() -> None:
    """A non-str identifier such as None is hashed as its text form instead of raising."""
    assert log_tag(None) == log_tag("None")


@pytest.mark.unit
@pytest.mark.parametrize("value", ["session-abc", "\ud800"])
def test_log_tag_matches_documented_formula(value: str) -> None:
    """The tag is the first 8 hex characters of the SHA-256 of the identifier encoded with surrogatepass."""
    assert log_tag(value) == hashlib.sha256(value.encode(errors="surrogatepass")).hexdigest()[:8]


async def _post_tools_call_with_real_use_span(
    register: Callable[[MCPRouter], None], tool_name: str, args: dict
) -> tuple:
    """Post a tools/call whose span is driven by the real OTel use_span; return (response, span).

    The router is built inside the patched tracer, so ``register`` adds the tools to it.
    """
    span = MagicMock(spec=trace.Span)
    tracer = MagicMock()
    tracer.start_as_current_span = MagicMock(side_effect=lambda name: trace.use_span(span, end_on_exit=True))

    with patch("fastapi_mcp_router.router.get_tracer", return_value=tracer):
        mcp = MCPRouter(telemetry=TelemetryConfig(enabled=True))
        register(mcp)
        fastapi_app = FastAPI()
        fastapi_app.include_router(mcp, prefix="/mcp")
        transport = httpx2.ASGITransport(app=fastapi_app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/mcp",
                json=_tools_call_body(tool_name, args),
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )
    return response, span


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_span_omits_exception_text_on_failure() -> None:
    """A failing tool marks the span ERROR without a description, event or exception text."""

    def register(mcp: MCPRouter) -> None:
        @mcp.tool()
        async def boom() -> str:
            """Raise an internal error."""
            raise RuntimeError("secret-token-123")

    response, span = await _post_tools_call_with_real_use_span(register, "boom", {})

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32603
    span.record_exception.assert_not_called()
    span.add_event.assert_not_called()
    span.set_status.assert_called_once()
    status = span.set_status.call_args.args[0]
    assert status.status_code == trace.StatusCode.ERROR
    assert status.description is None
    span.set_attribute.assert_any_call("error.type", "MCPError")
    assert "secret-token-123" not in repr(span.set_attribute.call_args_list)


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_span_records_no_error_on_success() -> None:
    """A successful tool call sets no status and records no exception."""
    response, span = await _post_tools_call_with_real_use_span(_register_echo, "echo", {"message": "hi"})

    assert "result" in response.json()
    span.set_status.assert_not_called()
    span.record_exception.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_span_reports_type_error_for_bad_tool_filter_result() -> None:
    """A tool_filter that returns a non-list marks the span ERROR with error.type TypeError."""
    span = MagicMock(spec=trace.Span)
    tracer = MagicMock()
    tracer.start_as_current_span = MagicMock(side_effect=lambda name: trace.use_span(span, end_on_exit=True))

    with patch("fastapi_mcp_router.router.get_tracer", return_value=tracer):
        mcp = MCPRouter(
            telemetry=TelemetryConfig(enabled=True),
            tool_filter=lambda request: "echo",  # ty: ignore[invalid-argument-type]
        )
        _register_echo(mcp)
        app = FastAPI()
        app.include_router(mcp, prefix="/mcp")
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post(
                "/mcp",
                json=_tools_call_body("echo", {"message": "hi"}),
                headers={"MCP-Protocol-Version": "2025-06-18", "X-API-Key": "test-key"},
            )

    span.set_attribute.assert_any_call("error.type", "TypeError")
    span.set_status.assert_called_once()
    assert span.set_status.call_args.args[0].status_code == trace.StatusCode.ERROR


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_span_leaves_status_unset_for_tool_error() -> None:
    """A ToolError is an isError result, not a failed span: status stays unset."""

    def register(mcp: MCPRouter) -> None:
        @mcp.tool()
        async def refuse() -> str:
            """Raise a recoverable tool error."""
            raise ToolError("nope")

    response, span = await _post_tools_call_with_real_use_span(register, "refuse", {})

    assert response.json()["result"]["isError"] is True
    span.set_status.assert_not_called()
    span.record_exception.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_span_marks_error_on_stateless_failure() -> None:
    """A 2026-07-28 tool failure marks the span ERROR with the wrapped error class name."""
    span = MagicMock(spec=trace.Span)
    tracer = MagicMock()
    tracer.start_as_current_span = MagicMock(side_effect=lambda name: trace.use_span(span, end_on_exit=True))
    body = _tools_call_body("boom", {})
    body["params"]["_meta"] = {
        "io.modelcontextprotocol/protocolVersion": "2026-07-28",
        "io.modelcontextprotocol/clientCapabilities": {},
    }
    headers = {
        "MCP-Protocol-Version": "2026-07-28",
        "X-API-Key": "test-key",
        "Mcp-Method": "tools/call",
        "Mcp-Name": "boom",
    }

    with patch("fastapi_mcp_router.router.get_tracer", return_value=tracer):
        mcp = MCPRouter(telemetry=TelemetryConfig(enabled=True))

        @mcp.tool()
        async def boom() -> str:
            """Raise an internal error."""
            raise RuntimeError("secret-token-123")

        app = FastAPI()
        app.include_router(mcp, prefix="/mcp")
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            await client.post("/mcp", json=body, headers=headers)

    span.set_attribute.assert_any_call("error.type", "MCPError")
    span.set_status.assert_called_once()
    assert span.set_status.call_args.args[0].status_code == trace.StatusCode.ERROR
    assert "secret-token-123" not in repr(span.set_attribute.call_args_list)


@pytest.mark.unit
def test_record_span_error_sets_error_status_when_set_attribute_raises() -> None:
    """The ERROR status is set before the attribute, so a failing set_attribute cannot skip it."""
    span = MagicMock(spec=trace.Span)
    span.set_attribute.side_effect = RuntimeError("tracer broke")

    with pytest.raises(RuntimeError):
        record_span_error(span, ValueError("x"))

    span.set_status.assert_called_once()
    assert span.set_status.call_args.args[0].status_code == trace.StatusCode.ERROR


_SCOPE_META = {
    "io.modelcontextprotocol/protocolVersion": "2026-07-28",
    "io.modelcontextprotocol/clientCapabilities": {},
}


async def _post_scoped_tools_call(
    version: str,
    *,
    reader: Callable[[object], object] | None = None,
    tool_filter: Callable[[object], object] | None = None,
    granted: list[str] | None = None,
) -> tuple[httpx2.Response, MagicMock, MagicMock]:
    """Post a tools/call for a scoped tool against a traced router.

    Returns:
        The response, the span mock, and the tracer mock.
    """

    async def validator(request: object, api_key: str | None, bearer_token: str | None) -> bool:
        return True

    span = MagicMock(spec=trace.Span)
    tracer = MagicMock()
    tracer.start_as_current_span = MagicMock(side_effect=lambda name: trace.use_span(span, end_on_exit=True))
    body = _tools_call_body("scoped", {})
    headers = {"MCP-Protocol-Version": version, "Authorization": "Bearer tok"}
    if version == "2026-07-28":
        body["params"]["_meta"] = _SCOPE_META
        headers.update({"Mcp-Method": "tools/call", "Mcp-Name": "scoped"})
    options: dict = {}
    if tool_filter is not None:
        options["tool_filter"] = tool_filter
    with patch("fastapi_mcp_router.router.get_tracer", return_value=tracer):
        mcp = MCPRouter(
            auth=AuthConfig(
                validator=validator,
                granted_scopes=reader if reader is not None else (lambda ctx: granted or []),  # ty: ignore[invalid-argument-type]
            ),
            telemetry=TelemetryConfig(enabled=True),
            **options,
        )

        @mcp.tool(scopes=["s"])
        async def scoped() -> str:
            """Scoped tool."""
            return "ok"

        app = FastAPI()
        app.include_router(mcp, prefix="/mcp")
        transport = httpx2.ASGITransport(app=app)
        async with httpx2.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/mcp", json=body, headers=headers)
    return response, span, tracer


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("version", ["2025-06-18", "2026-07-28"])
async def test_tools_call_span_marks_error_on_scope_rejection(version: str) -> None:
    """A scope-rejected tools/call emits exactly one span marked ERROR with error.type MCPError."""
    response, span, tracer = await _post_scoped_tools_call(version)

    assert response.status_code == 403
    tracer.start_as_current_span.assert_called_once_with("mcp tools/call scoped")
    span.set_status.assert_called_once()
    assert span.set_status.call_args.args[0].status_code == trace.StatusCode.ERROR
    span.set_attribute.assert_any_call("error.type", "MCPError")


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_span_single_and_clean_for_allowed_scoped_call() -> None:
    """A fully granted scoped call emits one span and records no error."""
    response, span, tracer = await _post_scoped_tools_call("2025-06-18", granted=["s"])

    assert "result" in response.json()
    tracer.start_as_current_span.assert_called_once_with("mcp tools/call scoped")
    span.set_status.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_span_reports_type_error_for_bad_scope_reader() -> None:
    """A scope reader returning a non-str item marks the single span ERROR with error.type TypeError."""
    _, span, tracer = await _post_scoped_tools_call("2025-06-18", reader=lambda ctx: [1])

    tracer.start_as_current_span.assert_called_once_with("mcp tools/call scoped")
    span.set_attribute.assert_any_call("error.type", "TypeError")
    span.set_status.assert_called_once()
    assert span.set_status.call_args.args[0].status_code == trace.StatusCode.ERROR


@pytest.mark.asyncio
@pytest.mark.integration
async def test_tools_call_span_reports_type_error_for_bad_tool_filter_on_scoped_call() -> None:
    """A tool_filter returning a str on a scoped call marks the single span ERROR with error.type TypeError."""
    _, span, tracer = await _post_scoped_tools_call("2025-06-18", tool_filter=lambda request: "scoped")

    tracer.start_as_current_span.assert_called_once_with("mcp tools/call scoped")
    span.set_attribute.assert_any_call("error.type", "TypeError")
    span.set_status.assert_called_once()
    assert span.set_status.call_args.args[0].status_code == trace.StatusCode.ERROR


@pytest.mark.asyncio
@pytest.mark.integration
@pytest.mark.parametrize("version", ["2025-06-18", "2026-07-28"])
@pytest.mark.parametrize(
    ("raised", "error_type"),
    [(KeyError("scopes"), "KeyError"), (HTTPException(status_code=401), "HTTPException")],
)
async def test_tools_call_span_reports_reader_exception_class(version: str, raised: Exception, error_type: str) -> None:
    """A scope reader that raises marks the single span ERROR with the exception class and answers -32603."""

    def reader(ctx: object) -> list[str]:
        raise raised

    response, span, tracer = await _post_scoped_tools_call(version, reader=reader)

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32603
    tracer.start_as_current_span.assert_called_once_with("mcp tools/call scoped")
    span.set_attribute.assert_any_call("error.type", error_type)
    span.set_status.assert_called_once()
    assert span.set_status.call_args.args[0].status_code == trace.StatusCode.ERROR


@pytest.mark.unit
def test_record_span_error_reports_first_public_class_in_mro() -> None:
    from fastapi_mcp_router.exceptions import _InvalidToolArguments

    span = MagicMock()

    record_span_error(span, _InvalidToolArguments("bad"))

    span.set_attribute.assert_called_with("error.type", "MCPError")


@pytest.mark.unit
def test_record_span_error_keeps_public_class_name() -> None:
    span = MagicMock()

    record_span_error(span, ValueError("x"))

    span.set_attribute.assert_called_with("error.type", "ValueError")
