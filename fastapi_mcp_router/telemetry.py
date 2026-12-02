"""OTel (OpenTelemetry) wrapper functions for optional tracing and metrics.

Returns None for all calls when opentelemetry-api is not installed or when
telemetry is explicitly disabled via enable=False.
"""

import contextlib
import logging
from collections.abc import Generator

try:
    from opentelemetry import trace as _otel_trace  # type: ignore[import-untyped]
except ImportError:
    _otel_trace = None

try:
    from opentelemetry import metrics as _otel_metrics  # type: ignore[import-untyped]
except ImportError:
    _otel_metrics = None

try:
    from opentelemetry import context as _otel_context  # type: ignore[import-untyped]
    from opentelemetry import propagate as _otel_propagate  # type: ignore[import-untyped]
except ImportError:
    _otel_context = None
    _otel_propagate = None

logger = logging.getLogger(__name__)

_TRACE_CONTEXT_KEYS = ("traceparent", "tracestate")


def _get_otel_provider(enable: bool, module: object, factory: str) -> object:
    """Return an OTel provider instance, or None when unavailable.

    Args:
        enable: When False, returns None immediately.
        module: The imported OTel module, or None if not installed.
        factory: Name of the factory method to call on the module.

    Returns:
        The OTel provider instance, or None if disabled or unavailable.
    """
    if not enable:
        return None
    if module is None:
        return None
    return getattr(module, factory)("fastapi-mcp-router")


def get_tracer(enable: bool) -> object:
    """Return an OpenTelemetry tracer, or None when tracing is unavailable.

    Args:
        enable: When False, tracing is disabled and None is returned.

    Returns:
        An OpenTelemetry Tracer instance, or None if enable is False or
        opentelemetry-api is not installed.

    Example:
        >>> tracer = get_tracer(enable=True)
        >>> if tracer is not None:
        ...     with tracer.start_as_current_span("my-span"):
        ...         pass
    """
    return _get_otel_provider(enable, _otel_trace, "get_tracer")


def get_meter(enable: bool) -> object:
    """Return an OpenTelemetry meter, or None when metrics are unavailable.

    Args:
        enable: When False, metrics are disabled and None is returned.

    Returns:
        An OpenTelemetry Meter instance, or None if enable is False or
        opentelemetry-api is not installed.

    Example:
        >>> meter = get_meter(enable=True)
        >>> if meter is not None:
        ...     counter = meter.create_counter("requests")
    """
    return _get_otel_provider(enable, _otel_metrics, "get_meter")


@contextlib.contextmanager
def trace_context_from_meta(meta: object, enable: bool, baggage: bool = False) -> Generator[None, None, None]:
    """Make the trace context carried in a request's ``_meta`` current for the block.

    Reads the ``traceparent`` and ``tracestate`` keys, plus ``baggage`` only when
    ``baggage`` is True (string values only), and attaches the extracted context
    on top of the current one. Does nothing when disabled, when OpenTelemetry is not installed, when ``meta`` is
    not a dict, or when none of the keys hold a string. Extraction or attach
    failures are logged as warnings and never raised.

    Args:
        meta: The ``params._meta`` value from an inbound request.
        enable: When False, the block runs without any context change.
        baggage: When True, the ``baggage`` key is extracted too. Off by default
            because client-supplied baggage is untrusted and propagates downstream.

    Yields:
        None. The extracted context is current inside the block and detached on exit.

    Example:
        >>> with trace_context_from_meta({"traceparent": "00-" + "1" * 32 + "-" + "2" * 16 + "-01"}, True):
        ...     pass
    """
    token: object = None
    if enable and _otel_context is not None and _otel_propagate is not None and isinstance(meta, dict):
        keys = (*_TRACE_CONTEXT_KEYS, "baggage") if baggage else _TRACE_CONTEXT_KEYS
        carrier = {key: meta[key] for key in keys if isinstance(meta.get(key), str)}
        if carrier:
            try:
                extracted = _otel_propagate.extract(carrier, context=_otel_context.get_current())
                token = _otel_context.attach(extracted)
            except Exception as exc:
                logger.warning("OTel trace context extraction failed: %s", exc)
    try:
        yield
    finally:
        if token is not None and _otel_context is not None:
            try:
                _otel_context.detach(token)
            except Exception as exc:
                logger.warning("OTel trace context detach failed: %s", exc)
