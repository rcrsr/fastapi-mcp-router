"""OTel (OpenTelemetry) wrapper functions for optional tracing and metrics, and log tags.

Returns None for all tracing and metrics calls when opentelemetry-api is not
installed or when telemetry is explicitly disabled via enable=False.

``log_tag`` produces the short hashed tag that log records use in place of a
session or task identifier.
"""

import contextlib
import hashlib
import logging
from collections.abc import Generator
from types import TracebackType
from typing import TYPE_CHECKING, Protocol, cast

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


def log_tag(identifier: object) -> str:
    """Return a short, non-reversible tag for logging an identifier without exposing it.

    Args:
        identifier: A session or task identifier, possibly client-controlled; lone
            surrogates are accepted and a non-str value is hashed as its `str()`.

    Returns:
        The first 8 lowercase hex characters of the SHA-256 of the identifier.
    """
    return hashlib.sha256(str(identifier).encode(errors="surrogatepass")).hexdigest()[:8]


AttributeValue = str | bool | int | float
"""Scalar attribute values; a subset of what every OpenTelemetry release accepts."""


class SpanLike(Protocol):
    """The span method this package calls; satisfied by an OpenTelemetry Span."""

    def set_attribute(self, key: str, value: AttributeValue) -> None:
        """Set one attribute on the span."""

    def set_status(self, status: "Status") -> None:
        """Set the span status."""


class SpanContextManagerLike(Protocol):
    """The span context manager this package drives by hand; satisfied by the one start_as_current_span returns."""

    def __enter__(self) -> SpanLike:
        """Make the span current and return it."""

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
        /,
    ) -> object:
        """End the span."""


Spans = tuple[SpanContextManagerLike | None, SpanLike | None]
"""The (span context manager, span) pair, or (None, None) when no span was started."""


class TracerLike(Protocol):
    """The tracer method this package calls; satisfied by an OpenTelemetry Tracer."""

    def start_as_current_span(self, name: str) -> SpanContextManagerLike:
        """Start a span named ``name`` as a context manager that makes it current."""


class CounterLike(Protocol):
    """The counter method this package calls; satisfied by an OpenTelemetry Counter."""

    def add(self, amount: int, attributes: dict[str, str]) -> object:
        """Add ``amount`` to the counter with the given attributes."""


class MeterLike(Protocol):
    """The meter method this package calls; satisfied by an OpenTelemetry Meter."""

    def create_counter(self, name: str) -> CounterLike:
        """Create a counter instrument named ``name``."""


_TRACE_CONTEXT_KEYS = ("traceparent", "tracestate")


if TYPE_CHECKING:  # pragma: no cover
    from opentelemetry.metrics import Counter, Meter
    from opentelemetry.trace import Span, Status, Tracer

    def _check_protocols_match_opentelemetry(tracer: Tracer, span: Span, meter: Meter, counter: Counter) -> None:
        """Fail type checking when a Protocol above drifts from the real OpenTelemetry classes."""
        _tracer: TracerLike = tracer
        _span: SpanLike = span
        _meter: MeterLike = meter
        _counter: CounterLike = counter


def record_span_error(span: SpanLike, exc: Exception) -> None:
    """Mark a span failed without recording exception text.

    Args:
        span: The span to mark.
        exc: The exception leaving the tools/call block; only a class name reaches the span: the first class in
            its MRO whose name does not start with ``_``, so a private subclass such as the invalid-arguments
            error reports its public base ``MCPError``. The registry wraps an unexpected tool exception as
            ``MCPError``, so such a failure reports ``MCPError``.
    """
    # Status first: a tracer whose set_attribute raises must not leave the span without ERROR.
    if _otel_trace is not None:
        span.set_status(_otel_trace.Status(_otel_trace.StatusCode.ERROR))
    public = next((cls for cls in type(exc).__mro__ if not cls.__name__.startswith("_")), type(exc))
    span.set_attribute("error.type", public.__name__)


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


def get_tracer(enable: bool) -> TracerLike | None:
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
    # cast: _get_otel_provider returns object (it reaches the factory by name through getattr).
    return cast("TracerLike | None", _get_otel_provider(enable, _otel_trace, "get_tracer"))


def get_meter(enable: bool) -> MeterLike | None:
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
    # cast: _get_otel_provider returns object (it reaches the factory by name through getattr).
    return cast("MeterLike | None", _get_otel_provider(enable, _otel_metrics, "get_meter"))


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
                logger.warning("OTel trace context extraction failed: %.80r", exc)
    try:
        yield
    finally:
        if token is not None and _otel_context is not None:
            try:
                _otel_context.detach(token)
            except Exception as exc:
                logger.warning("OTel trace context detach failed: %.80r", exc)
