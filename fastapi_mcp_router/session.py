"""Session-bound helpers for stateful MCP connections.

This module defines ProgressTracker (progress and cancellation for in-flight
requests), SamplingManager (server-to-client LLM sampling requests),
ElicitationManager (server-to-client elicitation requests), MCPLoggingHandler
(log messages to connected clients), and ToolContext (the per-request context
handed to tool handlers).

The session stores (Session, SessionStore, InMemorySessionStore) are defined in session_store.py
and re-exported here. RedisSessionStore lives in redis_session_store.py and is
exported from the package root only. See those modules for their API and usage.
"""

import asyncio
import logging
import uuid
from collections.abc import Awaitable, Callable
from urllib.parse import urlsplit
from uuid import uuid4

from fastapi_mcp_router.exceptions import INTERNAL_ERROR, INVALID_PARAMS, METHOD_NOT_FOUND, MCPError
from fastapi_mcp_router.protocol import _require_wire_json
from fastapi_mcp_router.session_store import _DEFAULT_MAX_SESSIONS
from fastapi_mcp_router.session_store import InMemorySessionStore as InMemorySessionStore
from fastapi_mcp_router.session_store import Session as Session
from fastapi_mcp_router.session_store import SessionStore as SessionStore
from fastapi_mcp_router.tasks import _validate_elicitation_response
from fastapi_mcp_router.telemetry import log_tag

logger = logging.getLogger(__name__)

# Delivers one JSON-RPC message to the client, replacing the session queue.
MessageSender = Callable[[dict], Awaitable[None]]


class ProgressTracker:
    """Progress and cancellation management for in-flight tool requests.

    Enqueues notifications/progress JSON-RPC notifications via a SessionStore
    and tracks cancelled request IDs so tool handlers can check and exit early.

    Attributes:
        _session_store: SessionStore used to enqueue progress notifications.
        _cancelled: Set of request IDs that have been requested for cancellation.
        _in_flight: Set of request IDs currently executing; only these can be
            marked cancelled.

    Example::

        tracker = ProgressTracker(session_store=store)
        tracker.track_request("req-1")
        await tracker.report_progress("sess-1", "req-1", 5, 10, "halfway")
        tracker.request_cancellation("req-1")
        assert tracker.is_cancelled("req-1")
        tracker.clear_cancellation("req-1")
    """

    def __init__(self, session_store: SessionStore) -> None:
        """Initialize with the SessionStore used for enqueuing notifications.

        Args:
            session_store: SessionStore instance for enqueueing progress messages.
        """
        self._session_store = session_store
        self._cancelled: set[str] = set()
        self._in_flight: set[str] = set()

    async def report_progress(
        self,
        session_id: str,
        request_id: str | int,
        current: int,
        total: int,
        message: str | None,
        *,
        send: MessageSender | None = None,
    ) -> None:
        """Enqueue a notifications/progress JSON-RPC notification.

        Builds the notification dict and enqueues it via the SessionStore.
        If the enqueue raises an exception, the error is logged and not
        propagated, so the calling tool continues execution.

        Args:
            session_id: UUID4 string identifying the target session.
            request_id: Progress token emitted unchanged (str or int).
            current: Number of units of work completed.
            total: Total units of work expected.
            message: Optional human-readable status message; omitted when None.
            send: Optional sender that replaces the session queue for this message.

        Returns:
            None
        """
        notification = _build_progress_notification(request_id, current, total, message)
        try:
            if send is not None:
                await send(notification)
            else:
                await self._session_store.enqueue_message(session_id, notification)
        except Exception:
            logger.exception(
                "Failed to enqueue progress notification for session %s request %.80r",
                log_tag(session_id),
                request_id,
            )

    def request_cancellation(self, request_id: str) -> bool:
        """Mark a request as cancelled if it is in flight.

        Delegates to ``cancel_in_flight`` so the cancelled set cannot grow
        without bound; requests that were never tracked are ignored.

        Args:
            request_id: JSON-RPC request ID to cancel.

        Returns:
            True if the request was in flight and is now marked cancelled.
        """
        return self.cancel_in_flight(request_id)

    def track_request(self, request_id: str) -> None:
        """Mark a request as in flight so a later cancellation can be recorded.

        Args:
            request_id: Key of the request that started executing.

        Returns:
            None
        """
        self._in_flight.add(request_id)

    def cancel_in_flight(self, request_id: str) -> bool:
        """Mark a request as cancelled only when it is currently in flight.

        Cancellations for finished, unknown, or never-started requests are
        dropped so the cancelled set cannot grow without bound.

        Args:
            request_id: Key of the request to cancel.

        Returns:
            True if the request was in flight and is now marked cancelled.
        """
        if request_id not in self._in_flight:
            return False
        self._cancelled.add(request_id)
        return True

    def is_cancelled(self, request_id: str) -> bool:
        """Return True if the request has been marked for cancellation.

        Args:
            request_id: JSON-RPC request ID to check.

        Returns:
            True if request_id is in the cancelled set, False otherwise.
        """
        return request_id in self._cancelled

    def clear_cancellation(self, request_id: str) -> None:
        """Remove a request ID from the cancelled and in-flight sets.

        Args:
            request_id: JSON-RPC request ID to remove.

        Returns:
            None
        """
        self._cancelled.discard(request_id)
        self._in_flight.discard(request_id)


_SAMPLING_TIMEOUT = 60.0

_LOG_LEVEL_PRIORITY: dict[str, int] = {
    "debug": 0,
    "info": 1,
    "notice": 2,
    "warning": 3,
    "error": 4,
    "critical": 5,
    "alert": 6,
    "emergency": 7,
}


def _normalise_log_level(level: object) -> str:
    """Lower-case a log level and check it against the known MCP levels.

    Args:
        level: Log level value (case-insensitive).

    Returns:
        Normalised (lowercase) log level string.

    Raises:
        MCPError: -32602 if level is not a recognised log level string.
    """
    normalised = level.lower() if isinstance(level, str) else str(level).lower()
    if normalised not in _LOG_LEVEL_PRIORITY:
        valid = ", ".join(_LOG_LEVEL_PRIORITY)
        raise MCPError(
            code=INVALID_PARAMS,
            message=f"Invalid log level: {level!r}. Valid levels: {valid}",
        )
    return normalised


def _log_level_enabled(level: str, min_level: str) -> bool:
    """Return True when a normalised level is at or above the minimum level.

    Args:
        level: Normalised (lowercase) level of the message.
        min_level: Normalised (lowercase) minimum level threshold.

    Returns:
        True if the message should be emitted.
    """
    return _LOG_LEVEL_PRIORITY[level] >= _LOG_LEVEL_PRIORITY[min_level]


def _build_progress_notification(
    progress_token: str | int,
    current: int,
    total: int,
    message: str | None = None,
) -> dict[str, object]:
    """Build a notifications/progress JSON-RPC notification.

    Args:
        progress_token: Progress token emitted unchanged.
        current: Units of work completed.
        total: Total units of work expected.
        message: Optional status message; omitted when None.

    Returns:
        JSON-RPC notification dict.
    """
    params: dict[str, object] = {
        "progressToken": progress_token,
        "progress": current,
        "total": total,
    }
    if message is not None:
        params["message"] = message
    return {
        "jsonrpc": "2.0",
        "method": "notifications/progress",
        "params": params,
    }


def _build_log_notification(level: str, logger_name: str, data: object) -> dict[str, object]:
    """Build a notifications/message JSON-RPC notification.

    Args:
        level: Normalised log level string.
        logger_name: Logger name identifying the source component.
        data: Serialisable log payload.

    Returns:
        JSON-RPC notification dict.
    """
    return {
        "jsonrpc": "2.0",
        "method": "notifications/message",
        "params": {
            "level": level,
            "logger": logger_name,
            "data": data,
        },
    }


_CLIENT_ERROR_MESSAGE_LIMIT = 200


def _client_error_to_mcp_error(error: object) -> MCPError:
    """Convert a client JSON-RPC error object into an MCPError.

    Args:
        error: Client error object; non-dict values yield the defaults.

    Returns:
        MCPError with the client's integer code and string message, falling
        back to -32603 and "Client returned an error". The message has control
        characters removed and is truncated so client text cannot inject log
        lines or inflate the JSON-RPC error.
    """
    code = INTERNAL_ERROR
    message = "Client returned an error"
    if isinstance(error, dict):
        raw_code = error.get("code")
        if isinstance(raw_code, int) and not isinstance(raw_code, bool):
            code = raw_code
        raw_message = error.get("message")
        if isinstance(raw_message, str):
            cleaned = "".join(ch for ch in raw_message if ch.isprintable())
            message = cleaned[:_CLIENT_ERROR_MESSAGE_LIMIT] or message
    return MCPError(code=code, message=message)


class SamplingManager:
    """Server-to-client LLM sampling request manager.

    Enqueues sampling/createMessage requests via a SessionStore and correlates
    client responses to waiting callers using asyncio.Future objects keyed by
    request ID.

    Attributes:
        _session_store: SessionStore used to enqueue sampling requests.
        _sampling_enabled: Whether sampling is permitted on this server.
        _pending: Map of request_id to asyncio.Future awaiting client response.

    Example::

        manager = SamplingManager(session_store=store, sampling_enabled=True)
        response = await manager.create_message(
            session_id="sess-1",
            messages=[{"role": "user", "content": {"type": "text", "text": "Hello"}}],
        )
        assert response["model"]
    """

    def __init__(
        self,
        session_store: SessionStore | None,
        sampling_enabled: bool = False,
    ) -> None:
        """Initialize with a SessionStore and sampling flag.

        Args:
            session_store: SessionStore instance for enqueueing requests. Must
                not be None when sampling is used.
            sampling_enabled: Whether sampling is permitted. Must be True when
                create_message is called.

        Raises:
            MCPError: -32601 if session_store is None (stateful mode required).
        """
        if session_store is None:
            raise MCPError(
                code=METHOD_NOT_FOUND,
                message="Sampling requires stateful mode (pass sessions=SessionConfig(store=...))",
            )
        self._session_store = session_store
        self._sampling_enabled = sampling_enabled
        self._pending: dict[str, asyncio.Future] = {}
        self._owners: dict[str, str] = {}

    async def create_message(
        self,
        session_id: str,
        messages: list[dict],
        model_preferences: dict | None = None,
        system_prompt: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        stop_sequences: list[str] | None = None,
        *,
        send: MessageSender | None = None,
    ) -> dict:
        """Send a sampling/createMessage request to the client and await the response.

        Generates a UUID4 request_id, enqueues the request via the SessionStore,
        registers a Future, and awaits it with a 60-second timeout.

        Args:
            session_id: UUID4 string identifying the target session.
            messages: List of message dicts for the sampling request.
            model_preferences: Optional model preference hints dict.
            system_prompt: Optional system prompt string.
            temperature: Optional sampling temperature float.
            max_tokens: Optional maximum tokens integer.
            stop_sequences: Optional list of stop sequence strings.
            send: Optional sender that replaces the session queue for the request.

        Returns:
            CreateMessageResult dict with model, role, content, and stopReason fields.

        Raises:
            MCPError: -32601 if sampling_enabled is False.
            MCPError: -32603 if the client does not respond within 60 seconds.
            MCPError: the client's error code if the client replies with an error.
        """
        if not self._sampling_enabled:
            raise MCPError(
                code=METHOD_NOT_FOUND,
                message="Sampling is not enabled on this server",
            )
        request_id = str(uuid.uuid4())
        params = _sampling_params(
            messages,
            model_preferences=model_preferences,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stop_sequences=stop_sequences,
        )
        message: dict[str, object] = {
            "jsonrpc": "2.0",
            "method": "sampling/createMessage",
            "id": request_id,
            "params": params,
        }
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        self._owners[request_id] = session_id
        try:
            if send is not None:
                await send(message)
            else:
                await self._session_store.enqueue_message(session_id, message)
            return await asyncio.wait_for(future, timeout=_SAMPLING_TIMEOUT)
        except TimeoutError as err:
            raise MCPError(
                code=INTERNAL_ERROR,
                message=f"Sampling request timed out after {_SAMPLING_TIMEOUT:.0f}s",
            ) from err
        finally:
            self._pending.pop(request_id, None)
            self._owners.pop(request_id, None)

    def _owned_future(self, request_id: str, session_id: str | None) -> asyncio.Future | None:
        """Return the pending future for request_id unless another session owns it."""
        if session_id is not None and self._owners.get(request_id) != session_id:
            logger.debug("Ignoring sampling reply for request %.80r from a non-owning session", request_id)
            return None
        return self._pending.get(request_id)

    def handle_response(self, request_id: str, response: dict, *, session_id: str | None = None) -> None:
        """Correlate a client sampling response to the waiting create_message call.

        Looks up the Future registered for request_id and sets its result,
        resolving the awaiting create_message call. Silently ignores unknown IDs.

        Args:
            request_id: Request ID matching the original sampling/createMessage.
            response: Response dict from the client containing model, role, content.
            session_id: Session that sent the reply. When given, the reply is
                ignored unless it matches the session that issued the request.

        Returns:
            None
        """
        future = self._owned_future(request_id, session_id)
        if future is not None and not future.done():
            future.set_result(response)

    def handle_error(self, request_id: str, error: dict, *, session_id: str | None = None) -> None:
        """Fail the waiting create_message call with the client's JSON-RPC error.

        Silently ignores unknown IDs.

        Args:
            request_id: Request ID matching the original sampling/createMessage.
            error: JSON-RPC error object with code and message.
            session_id: Session that sent the reply. When given, the reply is
                ignored unless it matches the session that issued the request.

        Returns:
            None
        """
        future = self._owned_future(request_id, session_id)
        if future is not None and not future.done():
            future.set_exception(_client_error_to_mcp_error(error))


_ELICITATION_TIMEOUT = 30.0


class ElicitationManager:
    """Server-to-client elicitation request manager.

    Enqueues elicitation/create requests via a SessionStore and correlates
    client responses to waiting callers using asyncio.Future objects keyed by
    request ID. Validates accept responses against requestedSchema.

    Attributes:
        _session_store: SessionStore used to enqueue elicitation requests.
        _pending: Map of request_id to asyncio.Future awaiting client response.

    Example::

        manager = ElicitationManager(session_store=store)
        response = await manager.create(
            session_id="sess-1",
            message="Please confirm",
            requested_schema={"type": "object", "properties": {}},
        )
        assert response["action"] in ("accept", "decline", "cancel")
    """

    def __init__(self, session_store: SessionStore) -> None:
        """Initialize with a SessionStore.

        Args:
            session_store: SessionStore instance for enqueueing requests.
        """
        self._session_store = session_store
        self._pending: dict[str, asyncio.Future] = {}
        self._owners: dict[str, str] = {}

    async def create(
        self,
        session_id: str,
        message: str,
        requested_schema: dict,
        *,
        send: MessageSender | None = None,
    ) -> dict[str, object]:
        """Send an elicitation/create request to the client and await the response.

        Generates a UUID4 request_id, enqueues the request via the SessionStore,
        registers a Future, and awaits it with a 30-second timeout. Validates
        accept responses against requestedSchema.

        Args:
            session_id: UUID4 string identifying the target session.
            message: Human-readable message to display to the user.
            requested_schema: JSON Schema dict describing the expected content.
            send: Optional sender that replaces the session queue for the request.

        Returns:
            Dict with action ("accept", "decline", "cancel") and optional content.

        Raises:
            MCPError: -32603 if the client does not respond within 30 seconds.
            MCPError: the client's error code if the client replies with an error.
        """
        request_id = str(uuid4())
        notification: dict[str, object] = {
            "jsonrpc": "2.0",
            "method": "elicitation/create",
            "id": request_id,
            "params": {
                "message": message,
                "requestedSchema": requested_schema,
            },
        }
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        self._owners[request_id] = session_id
        try:
            if send is not None:
                await send(notification)
            else:
                await self._session_store.enqueue_message(session_id, notification)
            client_response = await asyncio.wait_for(future, timeout=_ELICITATION_TIMEOUT)
            return _validate_elicitation_response(client_response, requested_schema)
        except TimeoutError as err:
            raise MCPError(
                code=INTERNAL_ERROR,
                message=f"Elicitation request timed out after {_ELICITATION_TIMEOUT:.0f}s",
            ) from err
        finally:
            self._pending.pop(request_id, None)
            self._owners.pop(request_id, None)

    def _owned_future(self, request_id: str, session_id: str | None) -> asyncio.Future | None:
        """Return the pending future for request_id unless another session owns it."""
        if session_id is not None and self._owners.get(request_id) != session_id:
            logger.debug("Ignoring elicitation reply for request %.80r from a non-owning session", request_id)
            return None
        return self._pending.get(request_id)

    def handle_response(self, request_id: str, response: object, *, session_id: str | None = None) -> None:
        """Correlate a client elicitation response to the waiting create call.

        Looks up the Future registered for request_id and sets its result.
        Silently ignores unknown IDs. The response is passed through unchanged;
        a non-object value makes the waiting create call raise MCPError -32602.

        Args:
            request_id: Request ID matching the original elicitation/create.
            response: Raw result from the client, normally a dict containing
                action and content.
            session_id: Session that sent the reply. When given, the reply is
                ignored unless it matches the session that issued the request.

        Returns:
            None
        """
        future = self._owned_future(request_id, session_id)
        if future is not None and not future.done():
            future.set_result(response)

    def handle_error(self, request_id: str, error: dict, *, session_id: str | None = None) -> None:
        """Fail the waiting create call with the client's JSON-RPC error.

        Silently ignores unknown IDs.

        Args:
            request_id: Request ID matching the original elicitation/create.
            error: JSON-RPC error object with code and message.
            session_id: Session that sent the reply. When given, the reply is
                ignored unless it matches the session that issued the request.

        Returns:
            None
        """
        future = self._owned_future(request_id, session_id)
        if future is not None and not future.done():
            future.set_exception(_client_error_to_mcp_error(error))


class MCPLoggingHandler:
    """MCP logging protocol handler for sending log messages to connected clients.

    Enqueues notifications/message JSON-RPC notifications via a SessionStore.
    Maintains per-session minimum log levels and filters messages below that level.

    Log levels in ascending priority: debug, info, notice, warning, error,
    critical, alert, emergency. Default minimum level is info.

    Levels are kept for at most ``_max_levels`` sessions; evicting a session's
    entry resets its minimum level to the default until the client sets it again.

    Attributes:
        _session_store: SessionStore used to enqueue log notifications.
        _levels: Per-session minimum log level strings, least recently used first.
        _max_levels: Most entries kept; the least recently used entry is evicted past it.

    Example::

        handler = MCPLoggingHandler(session_store=store)
        handler.set_level("sess-1", "warning")
        await handler.log_message("sess-1", "debug", "myapp", "verbose detail")  # no-op
        await handler.log_message("sess-1", "error", "myapp", "something failed")  # sent
    """

    _DEFAULT_LEVEL = "info"

    def __init__(self, session_store: SessionStore | None) -> None:
        """Initialize with a SessionStore.

        Args:
            session_store: SessionStore instance for enqueueing log notifications.
                Must not be None.

        Raises:
            MCPError: -32601 if session_store is None (stateful mode required).
        """
        if session_store is None:
            raise MCPError(
                code=METHOD_NOT_FOUND,
                message="Logging requires stateful mode (pass sessions=SessionConfig(store=...))",
            )
        self._session_store = session_store
        self._levels: dict[str, str] = {}
        store_cap = session_store.max_sessions
        valid_cap = isinstance(store_cap, int) and not isinstance(store_cap, bool) and store_cap > 0
        self._max_levels = store_cap if valid_cap else _DEFAULT_MAX_SESSIONS

    def forget(self, session_id: str) -> None:
        """Drop the stored log level for a session; does nothing when none is stored.

        Args:
            session_id: UUID4 string identifying the ended session.

        Returns:
            None
        """
        self._levels.pop(session_id, None)

    def set_level(self, session_id: str, level: str) -> None:
        """Set the minimum log level for a session.

        Args:
            session_id: UUID4 string identifying the target session.
            level: Log level string (debug, info, notice, warning, error,
                critical, alert, emergency).

        Returns:
            None

        Raises:
            MCPError: -32602 if level is not a recognised log level string.
        """
        normalised = _normalise_log_level(level)
        self._levels.pop(session_id, None)
        self._levels[session_id] = normalised
        while len(self._levels) > self._max_levels:
            evicted = next(iter(self._levels))
            del self._levels[evicted]
            logger.debug("Evicted log level, session reverts to default: %s", log_tag(evicted))

    async def log_message(
        self,
        session_id: str,
        level: str,
        logger: str,
        data: object,
        *,
        send: MessageSender | None = None,
    ) -> None:
        """Send a log notification to the client if level meets the session minimum.

        Builds a notifications/message notification and enqueues it via the
        SessionStore. Does nothing if the message level is below the session's
        configured minimum level.

        Args:
            session_id: UUID4 string identifying the target session.
            level: Log level string for this message.
            logger: Logger name string identifying the source component.
            data: Arbitrary log data payload (serialisable object).
            send: Optional sender that replaces the session queue for this message.

        Returns:
            None

        Raises:
            MCPError: -32602 if level is not a recognised log level string.
        """
        normalised = _normalise_log_level(level)
        min_level = self._levels.get(session_id)
        if min_level is None:
            min_level = self._DEFAULT_LEVEL
        else:
            self._levels[session_id] = self._levels.pop(session_id)
        if not _log_level_enabled(normalised, min_level):
            return
        notification = _build_log_notification(normalised, logger, data)
        try:
            if send is not None:
                await send(notification)
            else:
                await self._session_store.enqueue_message(session_id, notification)
        except Exception:
            logging.getLogger(__name__).exception(
                "Failed to enqueue log notification for session %s",
                log_tag(session_id),
            )


_UNBOUND_SAMPLING = (
    "Sampling is not available here: use it from a tool in a stateful session, or on a 2026-07-28 request"
)
_UNBOUND_ELICITATION = (
    "Elicitation is not available here: use it from a tool in a stateful session, or on a 2026-07-28 request"
)
_UNBOUND_ROOTS = "Roots listing requires a 2026-07-28 request"
_UNBOUND_URL_ELICITATION = "URL elicitation requires a 2026-07-28 request"


def _sampling_params(
    messages: list[dict],
    *,
    model_preferences: dict | None = None,
    system_prompt: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    stop_sequences: list[str] | None = None,
) -> dict[str, object]:
    """Build sampling/createMessage params, omitting options that are None."""
    optional_params: dict[str, object] = {
        "modelPreferences": model_preferences,
        "systemPrompt": system_prompt,
        "temperature": temperature,
        "maxTokens": max_tokens,
        "stopSequences": stop_sequences,
    }
    params: dict[str, object] = {"messages": messages}
    params.update({name: value for name, value in optional_params.items() if value is not None})
    return params


def _validate_key(key: str | None) -> None:
    if key is not None and (not isinstance(key, str) or not key):
        raise ValueError("key must be a non-empty string")


def _validate_elicitation_url(url: str) -> None:
    message = "url must be an absolute http or https URL without credentials"
    if not isinstance(url, str) or not url:
        raise ValueError(message)
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in url):
        raise ValueError(message)
    try:
        parts = urlsplit(url)
        # Accessing port validates it; an invalid port raises ValueError.
        _ = parts.port
    except ValueError as e:
        raise ValueError(message) from e
    if parts.scheme.lower() not in ("http", "https") or not parts.hostname or "@" in parts.netloc:
        raise ValueError(message)


class ToolContext:
    """Per-request handle a tool uses to report progress, log, sample, and elicit.

    The router binds each operation to the current request; operations left
    unbound degrade as documented on each method.

    Input requests (sample, elicit, elicit_url, list_roots) behave per mode:
    a legacy request with an active session answers sample and elicit over its
    stream, while elicit_url and list_roots are supported only on 2026-07-28
    requests; legacy session-less mode raises -32601; on 2026-07-28 the handler
    re-runs on each retry; after ``start_task()`` the call parks and the handler
    does not re-run.

    There is deliberately no retry flag or round counter: a handler that must
    be safe to re-run keeps its side effects after its last input request.

    Example::

        async def my_tool(ctx: ToolContext) -> str:
            await ctx.report_progress(1, 2, "halfway")
            await ctx.log("info", "working")
            return "done"
    """

    def __init__(
        self,
        *,
        progress: Callable[[int, int, str | None], Awaitable[None]] | None = None,
        log: Callable[[str, object, str | None], Awaitable[None]] | None = None,
        sample: Callable[..., Awaitable[dict]] | None = None,
        elicit: Callable[..., Awaitable[dict]] | None = None,
        list_roots: Callable[..., Awaitable[dict]] | None = None,
        elicit_url: Callable[..., Awaitable[dict]] | None = None,
        start_task: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        """Bind the context to request-scoped operations.

        Args:
            progress: Async function receiving (current, total, message), or None.
            log: Async function receiving (level, data, logger), or None.
            sample: Async function forwarding a sampling request, or None.
            elicit: Async function receiving (message, requested_schema), or None.
            list_roots: Async function listing client roots, or None.
            elicit_url: Async function receiving (message, url) for URL-mode elicitation, or None.
            start_task: Async function that turns the call into a task, or None.
        """
        self._progress = progress
        self._log = log
        self._sample = sample
        self._elicit = elicit
        self._list_roots = list_roots
        self._elicit_url = elicit_url
        self._start_task = start_task

    async def start_task(self) -> None:
        """Turn this call into a task; a no-op when unbound or ineligible.

        Code before the call re-runs on every multi round-trip retry. After
        the call, progress and log do nothing and BackgroundTasks are not
        guaranteed to run. A second call is a no-op.
        """
        if self._start_task is not None:
            await self._start_task()

    async def report_progress(self, current: int, total: int, message: str | None = None) -> None:
        """Report progress; a no-op when unbound.

        Args:
            current: Units of work completed.
            total: Total units of work expected.
            message: Optional human-readable status message.
        """
        if self._progress is not None:
            await self._progress(current, total, message)

    async def log(self, level: str, data: object, logger: str | None = None) -> None:
        """Send a log message to the client; the level is validated even when unbound.

        Data that JSON cannot encode (an unsupported type, NaN or infinity, a circular
        structure, or one nested past the JSON encoder's recursion limit, which depends
        on the Python version) never fails the call: the message is dropped and a
        server-side warning names only the exception type.

        Args:
            level: MCP log level name.
            data: Serialisable log payload.
            logger: Optional logger name.

        Raises:
            MCPError: -32602 if level is not a recognised log level.
        """
        normalised = _normalise_log_level(level)
        if self._log is None:
            return
        try:
            _require_wire_json(data)
        except (TypeError, ValueError, RecursionError) as e:
            # The ``logger`` parameter shadows the module logger, so look it up by name.
            logging.getLogger(__name__).warning(
                "Dropped log message with data JSON cannot encode: %s", type(e).__name__
            )
            return
        await self._log(normalised, data, logger)

    async def sample(
        self,
        messages: list[dict],
        *,
        max_tokens: int,
        system_prompt: str | None = None,
        temperature: float | None = None,
        stop_sequences: list[str] | None = None,
        model_preferences: dict | None = None,
        key: str | None = None,
    ) -> dict:
        """Request an LLM completion from the client.

        Behaviour by mode:

        - Legacy request with an active session: answered over the session's stream.
        - Legacy session-less mode: raises MCPError -32601.
        - 2026-07-28: the handler re-runs from the start on every retry (ask before any side effect;
          keep questions deterministic).
        - After ``start_task()``: the call parks until answered and the handler
          does not re-run.

        Args:
            messages: Sampling messages.
            max_tokens: Maximum tokens to generate.
            system_prompt: Optional system prompt.
            temperature: Optional sampling temperature.
            stop_sequences: Optional stop sequences.
            model_preferences: Optional model preference hints.
            key: Optional stable key identifying this request across stateless retries.

        Returns:
            The raw CreateMessageResult dict.

        Raises:
            ValueError: If key is given and is not a non-empty string.
            MCPError: -32601 when unbound (legacy request without a session); -32601 when the
                session's client did not declare the capability at initialize, or sampling is
                disabled; -32603 on a 60 s timeout; -32021 with ``data.requiredCapabilities``
                when the client did not declare the capability (stateless 2026-07-28); the
                client's code on a client error.
        """
        _validate_key(key)
        if self._sample is None:
            raise MCPError(code=METHOD_NOT_FOUND, message=_UNBOUND_SAMPLING)
        extra: dict[str, object] = {} if key is None else {"key": key}
        return await self._sample(
            messages,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            temperature=temperature,
            stop_sequences=stop_sequences,
            model_preferences=model_preferences,
            **extra,
        )

    async def elicit(self, message: str, requested_schema: dict, *, key: str | None = None) -> dict:
        """Ask the client for structured user input.

        Behaviour by mode:

        - Legacy request with an active session: answered over the session's stream.
        - Legacy session-less mode: raises MCPError -32601.
        - 2026-07-28: the handler re-runs from the start on every retry (ask before any side effect;
          keep questions deterministic).
        - After ``start_task()``: the call parks until answered and the handler
          does not re-run.

        Args:
            message: Prompt shown to the user.
            requested_schema: JSON schema forwarded unchanged.
            key: Optional stable key identifying this request across stateless retries.

        Returns:
            Dict with "action" and "content".

        Raises:
            ValueError: If key is given and is not a non-empty string.
            MCPError: -32601 when unbound; -32601 when the session's client did not declare the
                capability at initialize; -32603 on a 30 s timeout; -32021 when the client did not
                declare elicitation or declared only url mode (stateless 2026-07-28); the
                client's code on a client error.
        """
        _validate_key(key)
        if self._elicit is None:
            raise MCPError(code=METHOD_NOT_FOUND, message=_UNBOUND_ELICITATION)
        if key is None:
            return await self._elicit(message, requested_schema)
        return await self._elicit(message, requested_schema, key=key)

    async def elicit_url(self, message: str, url: str, *, key: str | None = None) -> dict:
        """Ask the client to send the user to a URL for an out-of-band interaction.

        Behaviour by mode:

        - Legacy request with an active session: not supported, raises MCPError -32601.
        - Legacy session-less mode: raises MCPError -32601.
        - 2026-07-28: the handler re-runs from the start on every retry (ask before any side effect;
          keep questions deterministic).
        - After ``start_task()``: the call parks until answered and the handler
          does not re-run.

        Args:
            message: Prompt explaining why the user is being sent to the URL.
            url: Absolute http or https URL without credentials.
            key: Optional stable key identifying this request across stateless retries.

        Returns:
            Dict with "action" ("accept", "decline" or "cancel") and no content.
            "accept" means the user consented to open the URL, not that the
            interaction completed.

        Raises:
            ValueError: If key is given and is not a non-empty string, or url is not
                an absolute http or https URL without credentials.
            MCPError: -32601 when unbound, including every legacy request; -32021 when the client
                did not declare elicitation or lacks url mode (stateless 2026-07-28); -32602 when
                the client's answer is invalid on a stateless run. After ``start_task()`` an invalid
                ``tasks/update`` answer is rejected with -32602 and the call keeps waiting.
        """
        _validate_key(key)
        _validate_elicitation_url(url)
        if self._elicit_url is None:
            raise MCPError(code=METHOD_NOT_FOUND, message=_UNBOUND_URL_ELICITATION)
        if key is None:
            return await self._elicit_url(message, url)
        return await self._elicit_url(message, url, key=key)

    async def list_roots(self, *, key: str | None = None) -> dict:
        """Ask the client for its filesystem roots.

        Behaviour by mode:

        - Legacy request with an active session: not supported, raises MCPError -32601.
        - Legacy session-less mode: raises MCPError -32601.
        - 2026-07-28: the handler re-runs from the start on every retry (ask before any side effect;
          keep questions deterministic).
        - After ``start_task()``: the call parks until answered and the handler
          does not re-run.

        Args:
            key: Optional stable key identifying this request across stateless retries.

        Returns:
            Dict with a "roots" list.

        Raises:
            ValueError: If key is given and is not a non-empty string.
            MCPError: -32601 when unbound, including every legacy request; -32021 when the client
                did not declare roots (stateless 2026-07-28).
        """
        _validate_key(key)
        if self._list_roots is None:
            raise MCPError(code=METHOD_NOT_FOUND, message=_UNBOUND_ROOTS)
        if key is None:
            return await self._list_roots()
        return await self._list_roots(key=key)
