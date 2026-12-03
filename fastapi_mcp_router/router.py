"""
FastAPI router factory for MCP JSON-RPC protocol.

This module provides the main router factory function that creates a configured
FastAPI APIRouter for handling MCP JSON-RPC requests over HTTP. The router
negotiates the protocol version against a three-entry whitelist —
`2025-11-25`, `2025-06-18`, `2025-03-26` — clamping any requested version
down to the highest whitelisted version that is less than or equal to it
(rejecting with a protocol error if none qualifies), rather than accepting
a single version strictly.

Requests that name protocol version `2026-07-28` or later are served
statelessly instead: the version, client capabilities, and routing headers
(`Mcp-Method`, `Mcp-Name`, `Mcp-Param-*`) arrive with every request, no
`initialize` handshake or `Mcp-Session-Id` exists, and an unsupported version
is rejected with -32022 rather than clamped. `server/discover` reports the
supported versions and capabilities. All other requests run the whitelist
negotiation described above, unchanged.

Key features:
- JSON-RPC 2.0 request/response handling
- MCP protocol version negotiation across 2025-11-25, 2025-06-18, and
  2025-03-26, with clamping to the highest mutually supported version
- Stateless 2026-07-28 serving with per-request validation and server/discover
- subscriptions/listen on 2026-07-28 (requires a session_store): a long-lived
  SSE stream delivering the subscribed list-changed and resource-updated
  notifications, backed by an internal session deleted when the stream ends
- Tool registration via MCPToolRegistry
- Comprehensive error handling for protocol and business logic errors

The router creates a single POST endpoint at route="" (empty string), designed to
be mounted with prefix="/mcp" to create the /mcp endpoint. All MCP communication
flows through this single endpoint using JSON-RPC method routing.
"""

import asyncio
import contextlib
import copy
import hashlib
import hmac
import json
import logging
import secrets
import sys
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Generator
from dataclasses import dataclass, field
from typing import Literal, cast
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError
from starlette.requests import ClientDisconnect
from starlette.responses import Response
from starlette.types import Receive, Scope, Send

from fastapi_mcp_router.exceptions import (
    _MISSING_REQUIRED_CLIENT_CAPABILITY,
    MCPError,
    _InputRequired,
)
from fastapi_mcp_router.methods import (
    _paginate_or_raise,
    _shape_resource,
    _shape_resource_template,
    _validate_icons,
    handle_initialize,
    handle_initialized,
    handle_server_discover,
    handle_tools_call,
    handle_tools_list,
)
from fastapi_mcp_router.prompts import PromptRegistry
from fastapi_mcp_router.protocol import (
    encode_request_state,
    json_rpc_error,
    json_rpc_response,
)
from fastapi_mcp_router.registry import (
    MCPToolRegistry,
    ToolDefinition,
)
from fastapi_mcp_router.resources import ResourceProvider, ResourceRegistry
from fastapi_mcp_router.session import (
    _QUEUE_MAX,
    _SUBSCRIPTIONS_MAX,
    MCPLoggingHandler,
    MessageSender,
    ProgressTracker,
    SamplingManager,
    Session,
    SessionStore,
    ToolContext,
    _build_log_notification,
    _build_progress_notification,
    _client_error_to_mcp_error,
    _log_level_enabled,
    _normalise_log_level,
    _sampling_params,
)
from fastapi_mcp_router.stateless import (
    _MAX_REQUEST_STATE_CHARS,
    _META_CLIENT_CAPABILITIES,
    _META_LOG_LEVEL,
    _META_PREFIX,
    _REQUEST_STATE_VERSION,
    _STATELESS_PROTOCOL_VERSIONS,
    _SUPPORTED_PROTOCOL_VERSIONS,
    _TASK_METHODS,
    _answers_from_request_state,
    _arguments_hash,
    _is_stateless_request,
    _negotiate_protocol_version,
    _principal_hash,
    _request_hash,
    _stateless_rejection,
)
from fastapi_mcp_router.tasks import (
    _TERMINAL_STATUSES,
    TASKS_EXTENSION,
    InMemoryTaskStore,
    TaskConfig,
    TaskRecord,
    TaskStatus,
    _create_task_result,
    _task_detail,
    _TaskSupervisor,
    _validate_elicitation_response,
    _validate_input,
    task_log_tag,
)
from fastapi_mcp_router.telemetry import CounterLike, Spans, TracerLike, get_meter, get_tracer, trace_context_from_meta
from fastapi_mcp_router.types import (
    _MIN_REQUEST_STATE_SECRET_BYTES,
    EventSubscriber,
    McpSessionData,
    ServerInfo,
    StatelessConfig,
    TelemetryConfig,
)

logger = logging.getLogger(__name__)

# Type alias for authentication validator callback
AuthValidator = Callable[[str | None, str | None], Awaitable[object]]

# Type aliases for session management callbacks
SessionGetter = Callable[[str], Awaitable[McpSessionData | None]]
SessionCreator = Callable[[UUID | None, UUID | None], Awaitable[str]]

# Type alias for tool filtering callback
# (is_oauth) -> excluded_tool_names or None
ToolFilter = Callable[[bool], list[str] | None]

# Type alias for completion handler callback
# (ref: dict, argument: dict) -> {"values": list[str], "total": int|None, "hasMore": bool}
CompletionHandler = Callable[[dict, dict], Awaitable[dict[str, object]]]

_ELICITATION_TIMEOUT = 30.0


# Notifications dispatched to a handler; every other notification is ignored.
_HANDLED_NOTIFICATIONS = frozenset({"notifications/initialized", "notifications/cancelled"})

# Upper bound on concurrent enqueue_message() calls during a notification
# fan-out (notify_resource_updated / _broadcast_list_changed). No numeric
# concurrency target is specified anywhere in the project; this value caps
# in-flight Redis/store operations to a conservative fraction of a typical
# connection pool size so a large subscriber/session count cannot open an
# unbounded number of simultaneous requests.
_MAX_CONCURRENT_ENQUEUES = 50


# subscriptions/listen notification filter keys -> the list_changed method each enables.
_LISTEN_LIST_CHANGED_KEYS: dict[str, str] = {
    "toolsListChanged": "notifications/tools/list_changed",
    "promptsListChanged": "notifications/prompts/list_changed",
    "resourcesListChanged": "notifications/resources/list_changed",
}
_LISTEN_ACK_METHOD = "notifications/subscriptions/acknowledged"
_META_SUBSCRIPTION_ID = f"{_META_PREFIX}subscriptionId"
_LISTEN_POLL_SECONDS = 1.0
# Attribute on the router from create_mcp_router() holding the callable that cancels running tasks.
_CANCEL_TASKS_ATTR = "_mcp_cancel_tasks"
"""Seconds between listen-session queue polls; module-level so tests can shorten it."""
_LISTEN_KEEPALIVE_SECONDS = 30.0
"""Seconds between listen keepalive comments, which also refresh the session TTL."""
_SSE_POLL_SECONDS = 1.0
"""Seconds per legacy SSE stream tick; shutdown is noticed within one tick. Module-level so tests can shorten it."""
_SSE_KEEPALIVE_TICKS = 30
"""Ticks of ``_SSE_POLL_SECONDS`` between legacy SSE keepalive comments."""

# Capability name -> stateless methods it makes routable. The single source for
# both the routable method set and the server/discover capabilities.
_STATELESS_FEATURE_METHODS: dict[str, tuple[str, ...]] = {
    "tools": ("tools/list", "tools/call"),
    "resources": ("resources/list", "resources/templates/list", "resources/read"),
    "prompts": ("prompts/list", "prompts/get"),
    "completions": ("completion/complete",),
    "logging": (),
}

# Stateless methods whose results are cacheable (get ttlMs / cacheScope).
_STATELESS_CACHEABLE_METHODS = frozenset(
    {
        "server/discover",
        "tools/list",
        "prompts/list",
        "resources/list",
        "resources/templates/list",
        "resources/read",
    }
)


_TASKS_NOTIFICATION_METHOD = "notifications/tasks"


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
                code=-32603,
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


def _is_wire_id(value: object) -> bool:
    """Return True for a JSON-RPC id or progress token: a str or a non-bool int."""
    return isinstance(value, str) or (isinstance(value, int) and not isinstance(value, bool))


def _cancel_key(session_id: str, request_id: object) -> str:
    """Build the per-session cancellation key, keeping 1 and "1" distinct."""
    return f"{session_id}\x1f{type(request_id).__name__}:{request_id}"


_STREAM_SEND_TIMEOUT = 30.0
"""Seconds a producer waits on a full request stream before falling back to the session queue."""


class _RequestStream:
    """Private per-request message channel backing a tools/call SSE response.

    Messages sent while the stream is open are framed onto the POST's own SSE
    response. A bounded queue makes a producer wait when the client reads
    slowly. ``None`` is the end-of-stream marker.
    """

    def __init__(self) -> None:
        """Create an open stream with a queue bounded at the session queue size."""
        self._queue: asyncio.Queue[tuple[dict, str] | None] = asyncio.Queue(maxsize=_QUEUE_MAX)
        self._closed = asyncio.Event()
        self._in_flight: dict | None = None
        self.flush: asyncio.Task[None] | None = None

    @property
    def is_open(self) -> bool:
        """Whether the stream can still accept messages."""
        return not self._closed.is_set()

    async def send(self, message: dict | None, *, timeout: float | None = None) -> bool:
        """Queue a message for the stream, waiting while the queue is full.

        The message is serialized here so an unserializable payload raises in
        the producing tool rather than inside the response body generator.

        Args:
            message: JSON-RPC message, or None to end the stream.
            timeout: Seconds to wait on a full queue before giving up; None
                waits until the message is queued or the stream closes. The
                final response and end marker must not use a timeout.

        Returns:
            True if queued, False if the stream closed or the queue stayed
            full for ``timeout`` seconds before it could be.
            A producer blocked on a full queue can, in rare cases, still have
            its put complete after ``drain`` freed a slot; that message then
            sits in the closed, never-read queue.

        Raises:
            TypeError: If ``message`` is not JSON serializable.
            ValueError: If ``message`` contains a circular reference or a
                NaN or infinite number.
        """
        if self._closed.is_set():
            return False
        item = None if message is None else (message, f"data: {json.dumps(message, allow_nan=False)}\n\n")
        try:
            self._queue.put_nowait(item)
        except asyncio.QueueFull:
            pass
        else:
            return True
        put = asyncio.ensure_future(self._queue.put(item))
        closed = asyncio.ensure_future(self._closed.wait())
        try:
            await asyncio.wait({put, closed}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
            return put.done() and not put.cancelled()
        finally:
            put.cancel()
            closed.cancel()

    def close(self) -> None:
        """Stop accepting messages and release producers waiting on a full queue."""
        self._closed.set()

    async def frames(self) -> AsyncGenerator[str]:
        r"""Yield SSE data frames until the end-of-stream marker.

        The message behind the last yielded frame stays recorded as in flight
        until the consumer asks for the next one, so a frame whose send failed
        or was cancelled can still be recovered by ``drain``.

        Yields:
            ``data: <json>\n\n`` frames.
        """
        while True:
            self._in_flight = None
            item = await self._queue.get()
            if item is None:
                return
            message, frame = item
            self._in_flight = message
            yield frame

    async def wait_flushed(self) -> None:
        """Wait for the post-close leftover flush so later messages queue behind it."""
        if self.flush is not None:
            await asyncio.shield(self.flush)

    def drain(self) -> list[dict]:
        """Remove and return messages that were queued but never delivered.

        Includes the frame that was being sent when the stream ended, since its
        delivery cannot be confirmed.
        """
        pending: list[dict] = []
        if self._in_flight is not None:
            pending.append(self._in_flight)
            self._in_flight = None
        while not self._queue.empty():
            item = self._queue.get_nowait()
            if item is not None:
                pending.append(item[0])
        return pending


class _CommitStream(_RequestStream):
    """Request stream that records when the first notification is queued.

    A stateless tools/call stays undecided between JSON and SSE until a
    notification exists; the first one commits the response to SSE.
    """

    def __init__(self) -> None:
        """Create an open stream that has not yet committed to SSE."""
        super().__init__()
        self.first_message = asyncio.Event()

    @property
    def committed(self) -> bool:
        """Whether a notification has been queued."""
        return self.first_message.is_set()

    async def send(self, message: dict | None, *, timeout: float | None = None) -> bool:
        """Queue a message, marking the stream committed when it is a notification.

        Args:
            message: JSON-RPC message, or None to end the stream.
            timeout: Seconds to wait on a full queue; see ``_RequestStream.send``.

        Returns:
            True if queued, False if the stream closed or the wait timed out.
        """
        if message is not None and "method" in message:
            self.first_message.set()
        return await super().send(message, timeout=timeout)


@dataclass
class _InputRound:
    """Answers available to, and input requests recorded by, one stateless handler run.

    Attributes:
        answers: Answers by key: those carried in requestState, overridden by inputResponses.
        consumed: Answers the handler actually asked for, each with the hash of the
            request it answered, carried into the next requestState.
        pending: Input requests the handler made that have no answer yet, by key.
        counts: Default-key counters per input-request method.
        expected: Request hash each answer was given for, by key; an answer whose
            current request hashes differently is treated as unanswered.
        asked: Request hash of each key asked so far in this run.
    """

    answers: dict[str, object]
    expected: dict[str, str] = field(default_factory=dict)
    asked: dict[str, str] = field(default_factory=dict)
    consumed: dict[str, object] = field(default_factory=dict)
    pending: dict[str, dict[str, object]] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def default_key(self, method: str) -> str:
        """Return the next default key ``"<method>#<n>"``, counting from 1 per method."""
        self.counts[method] = self.counts.get(method, 0) + 1
        return f"{method}#{self.counts[method]}"


@dataclass
class _TaskRun:
    """Escalation state of one stateless tools/call that may turn into a task.

    Attributes:
        supervisor: Task supervisor that owns the task created on escalation.
        owner: Caller identity the task is bound to.
        escalated: Set once the handler called ``ToolContext.start_task``.
        task_id: Identifier of the created task; None until the handler escalates.
        created: The record as created, kept to answer with when the store cannot be read back.
        start_lock: Serializes concurrent ``start_task`` calls so one task is created.
        runner: The asyncio task running the handler.
    """

    supervisor: _TaskSupervisor
    owner: str | None
    escalated: asyncio.Event = field(default_factory=asyncio.Event)
    task_id: str | None = None
    created: TaskRecord | None = None
    start_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    runner: asyncio.Task[dict[str, object]] | None = None


class _StatelessToolContext:
    """Builds the `ToolContext` of one stateless tools/call or prompts/get request.

    Progress and log are bound only when the call has an SSE stream (the
    client accepts text/event-stream) and the request carries what they
    need: a progressToken for progress, a logLevel for log. Both emit onto
    this POST's own stream. Sampling, elicitation, and roots listing never
    send a server-to-client request: they raise -32021 when the client did
    not declare the capability. Otherwise they return the answer found in
    ``input_round`` (after validating it) or record the request there and
    raise the internal input-required signal.
    """

    def __init__(
        self,
        params: dict,
        stream: _RequestStream | None,
        tool_name: str,
        input_round: _InputRound,
        task_run: _TaskRun | None,
        shutdown_event: asyncio.Event | None,
    ) -> None:
        """Capture what the bound callbacks need.

        Args:
            params: Validated request params, including _meta.
            stream: This POST's SSE stream, or None for JSON-only clients.
            tool_name: Tool or prompt name, used as the default log logger name.
            input_round: Answers available to this run; receives the recorded requests.
            task_run: Escalation state when the call may become a task, else None.
            shutdown_event: Event signalling server shutdown, or None.
        """
        self.meta = cast(dict[str, object], params["_meta"])
        self.client_caps = cast(dict[str, object], self.meta[_META_CLIENT_CAPABILITIES])
        self.stream = stream
        self.tool_name = tool_name
        self.input_round = input_round
        self.task_run = task_run
        self.shutdown_event = shutdown_event

    def build(self) -> tuple[ToolContext, Callable[[int, int, str | None], Awaitable[None]] | None]:
        """Bind the ToolContext.

        Returns:
            The bound ToolContext and the progress callable also injected into
            ProgressCallback parameters (None when progress is unbound).
        """
        progress_cb = self._progress_callback()
        context = ToolContext(
            progress=progress_cb,
            log=self._log_callback(),
            sample=self.sample,
            elicit=self.elicit,
            elicit_url=self.elicit_url,
            list_roots=self.list_roots,
            start_task=self._start_task_callback(),
        )
        return context, progress_cb

    async def _emit(self, message: dict) -> None:
        """Send a notification on the POST stream unless the call already became a task."""
        if self.task_run is not None and self.task_run.task_id is not None:
            return
        if self.stream is not None and not await self.stream.send(message, timeout=_STREAM_SEND_TIMEOUT):
            logger.warning("Stream closed or full; dropped %s for tools/call %s", message["method"], self.tool_name)

    def _progress_callback(self) -> Callable[[int, int, str | None], Awaitable[None]] | None:
        """Return the progress callable, or None without a stream or a valid progressToken."""
        raw_token = self.meta.get("progressToken")
        if self.stream is None or not _is_wire_id(raw_token):
            return None
        token = cast("str | int", raw_token)

        async def progress(current: int, total: int, message: str | None = None) -> None:
            await self._emit(_build_progress_notification(token, current, total, message))

        return progress

    def _log_callback(self) -> Callable[[str, object, str | None], Awaitable[None]] | None:
        """Return the log callable, or None without a stream or a _meta log level."""
        if self.stream is None or _META_LOG_LEVEL not in self.meta:
            return None
        min_level = _normalise_log_level(self.meta[_META_LOG_LEVEL])

        async def log(level: str, data: object, logger_name: str | None) -> None:
            if _log_level_enabled(level, min_level):
                await self._emit(_build_log_notification(level, logger_name or self.tool_name, data))

        return log

    def _start_task_callback(self) -> Callable[[], Awaitable[None]] | None:
        """Return ``start_task`` when the call may escalate into a task, else None."""
        run = self.task_run
        if run is None:
            return None

        async def start_task() -> None:
            async with run.start_lock:
                if run.task_id is not None:
                    return
                if self.shutdown_event is not None and self.shutdown_event.is_set():
                    raise MCPError(code=-32603, message="Server is shutting down")
                created = await run.supervisor.start(run.owner, cast(asyncio.Task[dict[str, object]], run.runner))
                run.created = created
                run.task_id = created.task_id
                run.escalated.set()

        return start_task

    def _check_capability(self, capability: str, mode: Literal["form", "url"] | None) -> None:
        """Raise -32021 when the client did not declare the capability (or elicitation mode).

        Args:
            capability: Client capability name.
            mode: Elicitation mode that must be declared, or None.

        Raises:
            MCPError: With the required capabilities in its data.
        """
        if capability not in self.client_caps:
            required: dict[str, object] = {capability: {mode: {}} if mode == "url" else {}}
            raise MCPError(
                code=_MISSING_REQUIRED_CLIENT_CAPABILITY,
                message=f"Client did not declare the {capability} capability",
                data={"requiredCapabilities": required},
            )
        declared = self.client_caps[capability]
        if mode is not None and isinstance(declared, dict):
            has_form, has_url = "form" in declared, "url" in declared
            allowed = has_url if mode == "url" else (has_form or not has_url)
            if not allowed:
                raise MCPError(
                    code=_MISSING_REQUIRED_CLIENT_CAPABILITY,
                    message=f"Client did not declare the {capability}.{mode} capability",
                    data={"requiredCapabilities": {capability: {mode: {}}}},
                )
        elif mode == "url":
            raise MCPError(
                code=_MISSING_REQUIRED_CLIENT_CAPABILITY,
                message=f"Client did not declare the {capability}.url capability",
                data={"requiredCapabilities": {capability: {"url": {}}}},
            )

    async def _answer_or_signal(
        self,
        capability: str,
        method: str,
        key: str | None,
        request_params: dict[str, object],
        *,
        mode: Literal["form", "url"] | None = None,
    ) -> dict[str, object]:
        """Return the answer to an input request, or signal that the client must supply one.

        Args:
            capability: Client capability the request needs.
            method: Server-to-client method the request stands for.
            key: Caller-chosen retry key, or None for the next default key.
            request_params: Params of the request.
            mode: Elicitation mode, or None.

        Returns:
            The validated answer.

        Raises:
            MCPError: When the capability is not declared or a key is reused for a different request.
            _InputRequired: When no answer is available yet.
        """
        self._check_capability(capability, mode)
        resolved = key if key is not None else self.input_round.default_key(method)
        run = self.task_run
        if run is not None and run.task_id is not None:
            answer = await run.supervisor.await_input(
                run.task_id, resolved, {"method": method, "params": request_params}
            )
            return cast(dict[str, object], answer)
        return self._answer_from_round(resolved, method, request_params)

    def _answer_from_round(self, resolved: str, method: str, request_params: dict[str, object]) -> dict[str, object]:
        """Look up an answer in the input round, or record the request as pending.

        Args:
            resolved: The request key.
            method: Server-to-client method the request stands for.
            request_params: Params of the request.

        Returns:
            The validated answer.

        Raises:
            MCPError: When the key was used for two different requests.
            _InputRequired: When no matching answer is available.
        """
        input_round = self.input_round
        request_hash = _request_hash(method, request_params)
        if input_round.asked.setdefault(resolved, request_hash) != request_hash:
            raise MCPError(
                code=-32602,
                message=f"Input request key {resolved!r} was used for two different requests",
            )
        if resolved in input_round.answers and input_round.expected.get(resolved, request_hash) == request_hash:
            answer = input_round.answers[resolved]
            validated = _validate_input({"method": method, "params": request_params}, answer)
            input_round.consumed[resolved] = {"hash": request_hash, "answer": answer}
            return cast(dict[str, object], validated)
        input_round.pending[resolved] = {"method": method, "params": request_params}
        raise _InputRequired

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
        """Ask the client for a sampling completion (``ToolContext.sample``)."""
        request_params = _sampling_params(
            messages,
            model_preferences=model_preferences,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            stop_sequences=stop_sequences,
        )
        return await self._answer_or_signal("sampling", "sampling/createMessage", key, request_params)

    async def elicit(self, message: str, requested_schema: dict, *, key: str | None = None) -> dict:
        """Ask the client for form input (``ToolContext.elicit``)."""
        request_params: dict[str, object] = {"message": message, "requestedSchema": requested_schema}
        return await self._answer_or_signal("elicitation", "elicitation/create", key, request_params, mode="form")

    async def elicit_url(self, message: str, url: str, *, key: str | None = None) -> dict:
        """Ask the client to visit a URL (``ToolContext.elicit_url``)."""
        request_params: dict[str, object] = {"mode": "url", "url": url, "message": message}
        return await self._answer_or_signal("elicitation", "elicitation/create", key, request_params, mode="url")

    async def list_roots(self, *, key: str | None = None) -> dict:
        """Ask the client for its roots (``ToolContext.list_roots``)."""
        return await self._answer_or_signal("roots", "roots/list", key, {})


def _caller_identity(request: Request, api_key: str | None, bearer_token: str | None) -> str | None:
    """Derive an opaque identity for the authenticated caller.

    Preference order: ``oauth:{request.state.oauth_client_id}``, then
    ``conn:{request.state.connection_id}`` (falsy values such as an empty
    string count as unset, matching the session creators), then ``sha256:`` plus an unsalted
    SHA-256 digest of the bearer token, then ``sha256:`` plus one of the API
    key. The prefixes keep the namespaces from colliding. Call only after
    ``_check_authentication`` so validators and middleware have set state.

    Args:
        request: FastAPI Request object.
        api_key: Value from the X-API-Key header, or None.
        bearer_token: Bearer token from the Authorization header, or None.

    Returns:
        Identity string, or None for an anonymous caller. Never a raw credential.
    """
    for attr, prefix in (("oauth_client_id", "oauth"), ("connection_id", "conn")):
        value = getattr(request.state, attr, None)
        if value:
            return f"{prefix}:{value}"
    if bearer_token:
        return "sha256:" + hashlib.sha256(f"bearer:{bearer_token}".encode()).hexdigest()
    if api_key:
        return "sha256:" + hashlib.sha256(f"api_key:{api_key}".encode()).hexdigest()
    return None


def _session_owner_mismatch(session: object, caller: str | None) -> bool:
    """Report whether a session is bound to a different caller.

    Args:
        session: Stored session object; an absent or None ``owner`` means unbound.
        caller: Identity from ``_caller_identity``, or None for anonymous.

    Returns:
        True when the session has an owner and the caller is not that owner.
    """
    stored = getattr(session, "owner", None)
    if stored is None:
        return False
    if caller is None:
        return True
    return not hmac.compare_digest(str(stored).encode(), caller.encode())


_anonymous_tasks_warned = False


async def _cancel_pending_next(pending: asyncio.Future[tuple[int, dict]] | None) -> None:
    """Cancel an outstanding subscriber ``__anext__`` and wait for it, so the generator can be closed.

    Args:
        pending: The in-flight ``__anext__`` future, or None.
    """
    if pending is not None:
        pending.cancel()
        await asyncio.gather(pending, return_exceptions=True)


class _EventFeed:
    """Wraps an `EventSubscriber` generator so one ``__anext__`` survives idle ticks.

    Cancelling an in-flight ``__anext__`` would close the generator, so a pending
    one is kept across ticks in which no event arrives. Without a subscriber, or
    after it is exhausted, `next_event` just sleeps one tick.
    """

    def __init__(self, gen: AsyncGenerator[tuple[int, dict]] | None) -> None:
        """Wrap a subscriber generator.

        Args:
            gen: The generator returned by the event subscriber, or None.
        """
        self.gen = gen
        self.pending: asyncio.Future[tuple[int, dict]] | None = None
        self.exhausted = False

    async def next_event(self, timeout: float) -> tuple[int, dict] | None:
        """Wait up to ``timeout`` seconds for the next event.

        Args:
            timeout: Seconds to wait; also the sleep length when there is no generator.

        Returns:
            The (event id, payload) pair, or None when the tick passed without one
            (or the generator is exhausted; see ``exhausted``).
        """
        if self.gen is None or self.exhausted:
            await asyncio.sleep(timeout)
            return None
        if self.pending is None:
            self.pending = asyncio.ensure_future(self.gen.__anext__())
        await asyncio.wait({self.pending}, timeout=timeout)
        if not self.pending.done():
            return None
        finished, self.pending = self.pending, None
        try:
            return finished.result()
        except StopAsyncIteration:
            self.exhausted = True
            return None

    async def cancel_pending(self) -> None:
        """Cancel the in-flight ``__anext__`` and wait for it."""
        pending, self.pending = self.pending, None
        await _cancel_pending_next(pending)

    async def close(self) -> None:
        """Cancel the in-flight ``__anext__`` and close the generator; safe to call again."""
        await self.cancel_pending()
        gen, self.gen = self.gen, None
        if gen is not None:
            await gen.aclose()


def _parse_last_event_id(header: str | None, *, log: bool = False) -> int | None:
    """Parse a Last-Event-ID header ("0" is 0, not None).

    Args:
        header: Raw header value, or None when absent.
        log: Whether to log the resumption or an invalid value.

    Returns:
        The integer id, or None when the header is absent or not an integer.
    """
    if header is None:
        return None
    try:
        value = int(header)
    except ValueError:
        if log:
            logger.warning("Invalid Last-Event-ID header: %s", header)
        return None
    if log:
        logger.info("Resuming from Last-Event-ID: %d", value)
    return value


async def _dequeue_or_retry(store: SessionStore, session_id: str) -> list[dict]:
    """Dequeue queued messages, treating a store error as an empty tick.

    Args:
        store: The session store.
        session_id: Session to dequeue from.

    Returns:
        The queued messages, or an empty list when the store raised MCPError.
    """
    try:
        return await store.dequeue_messages(session_id)
    except MCPError as e:
        logger.warning("dequeue_messages failed for session %s, retrying next tick: %s", session_id, e)
        return []


def _warn_if_tasks_anonymous(caller: str | None) -> None:
    """Warn once per process when a task is created for an anonymous caller.

    Anonymous callers share one owner, so they can read and cancel each other's tasks.

    Args:
        caller: Identity from ``_caller_identity``.
    """
    global _anonymous_tasks_warned
    if caller is None and not _anonymous_tasks_warned:
        _anonymous_tasks_warned = True
        logger.warning(
            "Task created for an anonymous caller; anonymous callers share one task owner. "
            "Set request.state.connection_id or request.state.oauth_client_id (for example in an "
            "auth_validator) to isolate tasks per caller"
        )


def _warn_if_owner_unset(session: McpSessionData, caller: str | None) -> None:
    """Warn when a freshly created callback session is not bound to the caller.

    The router never builds McpSessionData for callback sessions, so the
    user's ``session_creator`` and ``session_getter`` must persist the owner.

    Args:
        session: Session data returned by ``session_getter`` after creation.
        caller: Identity from ``_caller_identity``.
    """
    if session.owner != caller:
        logger.warning(
            "Callback session %s is not bound to its creator; "
            "session_creator must store McpSessionData.owner and session_getter must return it",
            session.session_id,
        )


async def _delete_session_quietly(store: SessionStore, session_id: str) -> None:
    """Delete a half-created session without masking the error being handled.

    Args:
        store: Session store holding the session.
        session_id: ID of the session to roll back.
    """
    try:
        await store.delete(session_id)
    except Exception:
        logger.exception("Failed to roll back session: %s", session_id)


async def _check_authentication(
    request: Request,
    auth_validator: AuthValidator | None = None,
) -> tuple[str | None, str | None, object]:
    """
    Check authentication headers and validate credentials.

    Extracts authentication credentials from request headers and optionally
    validates them using the provided auth_validator callback.

    Args:
        request: FastAPI Request object
        auth_validator: Optional callback to validate credentials

    Returns:
        Tuple of (api_key, bearer_token, auth_result) where:
        - api_key: Value from X-API-Key header or None
        - bearer_token: Token from Authorization Bearer header or None
        - auth_result: The raw validator return value when a validator is
          configured (truthy → authenticated; stored at
          request.state.auth_context), or a bool when no validator is
          configured (True if credentials are present, False otherwise)

    Note:
        Non-constant-time string comparison for "bearer " prefix is acceptable.
        This only leaks whether the 7-char prefix exists, not the actual token.
        Real token validation with constant-time comparison occurs in validator.
    """
    headers = request.headers
    api_key = headers.get("x-api-key")
    auth_header = headers.get("authorization", "")

    # Note: Non-constant-time string comparison for "bearer " prefix is acceptable here.
    # This only leaks whether the 7-char prefix exists, not the actual token value.
    # Real token validation with constant-time comparison occurs in auth_validator.
    has_bearer = auth_header.lower().startswith("bearer ")
    bearer_token = auth_header[7:].strip() if has_bearer else None

    # If validator provided, capture the full return value
    if auth_validator is not None:
        auth_result = await auth_validator(api_key, bearer_token)
        if auth_result:
            request.state.auth_context = auth_result
    else:
        # Default behavior: just check presence (no actual validation)
        auth_result = bool(api_key or has_bearer)

    return api_key, bearer_token, auth_result


def _snapshot_extensions(extensions: dict[str, dict[str, object]] | None) -> dict[str, dict[str, object]]:
    """Validate extensions and return a deep snapshot detached from the caller's dict.

    Args:
        extensions: Optional mapping of extension identifier to its settings object.

    Returns:
        A deep copy of ``extensions``, or an empty dict when ``extensions`` is None.

    Raises:
        ValueError: If ``extensions`` is not a dict, a key is not a non-empty str,
            a value is not a dict, or the mapping is not JSON-serializable.
    """
    if extensions is None:
        return {}
    if not isinstance(extensions, dict):
        raise ValueError("extensions must be a dict or None.")
    for key, value in extensions.items():
        if not isinstance(key, str) or not key:
            raise ValueError(f"extensions keys must be non-empty strings, got {key!r}.")
        if not isinstance(value, dict):
            raise ValueError(f"extensions[{key!r}] must be a dict.")
    try:
        return json.loads(json.dumps(extensions, allow_nan=False))
    except (TypeError, ValueError) as e:
        raise ValueError(f"extensions must be JSON-serializable: {e}") from e


class _CleanupStreamingResponse(StreamingResponse):
    """StreamingResponse that runs a cleanup callback however the response ends.

    Runs on both ASGI disconnect paths (cancellation and send errors)
    without relying on the body iterator being garbage-collected.
    """

    def __init__(self, content: AsyncGenerator[str], on_close: Callable[[], None], headers: dict[str, str]) -> None:
        """Create an SSE response whose ``on_close`` runs once the response ends.

        Args:
            content: The SSE frame generator.
            on_close: Synchronous cleanup run when the response ends; it must not raise.
            headers: Response headers.
        """
        super().__init__(content, media_type="text/event-stream", headers=headers)
        self._on_close = on_close

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Serve the response, then run the cleanup."""
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._on_close()


def _error_frame(request_id: object, code: int, message: str, data: dict[str, object] | None = None) -> dict:
    """Build a JSON-RPC error message as a dict, ready to send as an SSE frame.

    Args:
        request_id: JSON-RPC request ID.
        code: JSON-RPC error code.
        message: Error message.
        data: Optional error data.

    Returns:
        The decoded JSON-RPC error body.
    """
    response = json_rpc_error(request_id=request_id, code=code, message=message, data=data)
    raw_body = response.body
    return json.loads(bytes(raw_body).decode() if isinstance(raw_body, memoryview) else raw_body.decode())


@dataclass
class _ListenState:
    """State of one subscriptions/listen stream.

    Attributes:
        store: Session store holding the internal listen session.
        request_id: JSON-RPC request ID, echoed as the subscription ID.
        caller: Caller identity the stream and its session are bound to.
        honored: Filter keys the ack reports, each with what will be delivered.
        watched_uris: Resource uris whose updates are delivered.
        wanted_methods: List-changed notification methods that are delivered.
        requested_task_ids: Task ids the client asked about, without duplicates.
        task_feed: This stream's in-process task notification feed.
        agreed_task_ids: Requested task ids that are owned and unexpired.
        created_id: Id of the listen session once created, else None.
        listen_id: Id of the listen session the stream polls.
    """

    store: SessionStore
    request_id: object
    caller: str | None
    honored: dict[str, object]
    watched_uris: frozenset[str]
    wanted_methods: set[str]
    requested_task_ids: list[str]
    task_feed: list[dict] = field(default_factory=list)
    agreed_task_ids: list[str] = field(default_factory=list)
    created_id: str | None = None
    listen_id: str = ""

    @staticmethod
    def frame(message: dict) -> str:
        """Encode a message as one SSE data frame (strict JSON)."""
        return f"data: {json.dumps(message, allow_nan=False)}\n\n"

    def with_subscription_id(self, message: dict) -> dict:
        """Return the message with the subscription ID in ``params._meta``."""
        raw_params = message.get("params")
        raw_meta = raw_params.get("_meta") if isinstance(raw_params, dict) else None
        stamped_params = {
            **(raw_params if isinstance(raw_params, dict) else {}),
            "_meta": {**(raw_meta if isinstance(raw_meta, dict) else {}), _META_SUBSCRIPTION_ID: self.request_id},
        }
        return {**message, "params": stamped_params}

    def deliverable(self, message: dict) -> bool:
        """Return whether the message matches what the client subscribed to."""
        method = message.get("method")
        message_params = message.get("params")
        if method == "notifications/resources/updated":
            return isinstance(message_params, dict) and message_params.get("uri") in self.watched_uris
        if method == _TASKS_NOTIFICATION_METHOD:
            return isinstance(message_params, dict) and message_params.get("taskId") in self.agreed_task_ids
        return method in self.wanted_methods

    def frames_for(self, messages: list[dict]) -> list[str]:
        """Return the SSE frames for the deliverable messages, tagged with the subscription ID."""
        return [self.frame(self.with_subscription_id(m)) for m in messages if self.deliverable(m)]


def _listen_refresh_seconds(store: SessionStore) -> float:
    """Return how often a listen stream refreshes its session.

    At least twice per store TTL, so a short TTL cannot expire a live stream.

    Args:
        store: The session store.

    Returns:
        Seconds between keepalives and session checks.
    """
    store_ttl = getattr(store, "ttl_seconds", None)
    if isinstance(store_ttl, int | float) and store_ttl > 0:
        return min(_LISTEN_KEEPALIVE_SECONDS, store_ttl / 2)
    return _LISTEN_KEEPALIVE_SECONDS


def _listen_notifications_rejection(request_id: object, notifications: dict) -> Response | None:
    """Validate the list-changed flags and resourceSubscriptions of a subscriptions/listen request.

    Args:
        request_id: JSON-RPC request ID.
        notifications: The ``notifications`` object of the params.

    Returns:
        The JSON-RPC error response for the first problem found, or None when valid.
    """
    for key in _LISTEN_LIST_CHANGED_KEYS:
        if key in notifications and not isinstance(notifications[key], bool):
            return json_rpc_error(request_id, -32602, f"Invalid params: {key} must be a boolean")
    if "resourceSubscriptions" not in notifications:
        return None
    uris = notifications["resourceSubscriptions"]
    if not isinstance(uris, list) or not all(isinstance(uri, str) for uri in uris):
        return json_rpc_error(request_id, -32602, "Invalid params: resourceSubscriptions must be an array of strings")
    if len(uris) > _SUBSCRIPTIONS_MAX:
        return json_rpc_error(request_id, -32602, f"Subscription limit exceeded (max {_SUBSCRIPTIONS_MAX})")
    return None


async def _discard_listen_session(store: SessionStore, session_id: str) -> None:
    """Delete a listen session; a failure is logged without the session id.

    Args:
        store: The session store.
        session_id: Listen session to delete.
    """
    try:
        await store.delete(session_id)
    except Exception:
        logger.exception("Failed to delete listen session")


@dataclass
class _PostState:
    """What an error response needs to know about the POST being handled.

    Attributes:
        body: The parsed JSON-RPC body, or None until the body has been parsed.
    """

    body: dict | None = None

    @property
    def request_id(self) -> object:
        """The JSON-RPC id of the body, or None when there is no parsed body."""
        return self.body.get("id") if self.body and isinstance(self.body, dict) else None


@dataclass
class _MethodCall:
    """One inbound JSON-RPC call as routed to a method handler.

    Attributes:
        method: JSON-RPC method name, or None.
        params: Parsed params dict from the JSON-RPC body.
        request_id: JSON-RPC request ID.
        request: FastAPI Request object.
        background_tasks: FastAPI BackgroundTasks for async operations.
        is_oauth_connection: True when the connection uses Bearer token auth.
        active_session_id: Current session ID, or None in stateless mode.
        protocol_version: Negotiated MCP protocol version string.
        stream: Per-request SSE stream for tools/call, or None.
        excluded_tools: Tool names already resolved from ``tool_filter`` for this request, or None.
        caller: Identity from ``_caller_identity``; binds stateless requestState.
    """

    method: str | None
    params: dict
    request_id: object
    request: Request
    background_tasks: BackgroundTasks
    is_oauth_connection: bool
    active_session_id: str | None
    protocol_version: str
    stream: "_RequestStream | None" = None
    excluded_tools: Collection[str] | None = None
    caller: str | None = None


_MethodHandler = Callable[[_MethodCall], Awaitable["dict | Response"]]


def _cursor_param(params: dict) -> str | None:
    """Return the pagination cursor of a list request, or None when absent.

    Args:
        params: Parsed params dict.

    Returns:
        The cursor as a string, or None.
    """
    cursor = params.get("cursor") if params else None
    return str(cursor) if cursor is not None else None


class _McpRuntime:
    """State and request handlers behind one router built by `create_mcp_router`.

    The constructor takes the arguments of `create_mcp_router`, validates them,
    and registers the routes on `router`. Every endpoint and helper is a method
    reading the settings stored on the instance.
    """

    def __init__(
        self,
        registry: MCPToolRegistry,
        *,
        rate_limit_dependency: Callable[..., Awaitable[None]] | None,
        auth_validator: AuthValidator | None,
        base_url: str | None,
        session_getter: SessionGetter | None,
        session_creator: SessionCreator | None,
        tool_filter: ToolFilter | None,
        server_info: ServerInfo | None,
        extensions: dict[str, dict[str, object]] | None,
        event_subscriber: EventSubscriber | None,
        oauth_resource_metadata: dict[str, object] | None,
        session_store: SessionStore | None,
        resource_registry: ResourceRegistry | None,
        prompt_registry: PromptRegistry | None,
        sampling_enabled: bool,
        completion_handler: Callable[..., Awaitable[object]] | None,
        legacy_sse: bool,
        shutdown_event: asyncio.Event | None,
        stateless: StatelessConfig | None,
        tasks: TaskConfig | None,
        telemetry: TelemetryConfig | None,
    ) -> None:
        """Validate the options, build the per-router state, and register the routes.

        Args:
            registry: Tool registry served by tools/list and tools/call.
            rate_limit_dependency: Optional dependency applied to every route.
            auth_validator: Optional credential validator.
            base_url: Optional base URL for OAuth discovery metadata.
            session_getter: Optional session lookup callback.
            session_creator: Optional session creation callback.
            tool_filter: Optional per-connection tool exclusion callback.
            server_info: Optional server metadata merged into initialize.
            extensions: Optional extension settings keyed by identifier.
            event_subscriber: Optional legacy SSE event source.
            oauth_resource_metadata: Optional RFC 9728 metadata.
            session_store: Optional session store selecting stateful mode.
            resource_registry: Optional resource registry.
            prompt_registry: Optional prompt registry.
            sampling_enabled: Whether server-to-client sampling is enabled.
            completion_handler: Optional completion/complete handler.
            legacy_sse: Whether to register the legacy SSE GET endpoint.
            shutdown_event: Optional event signalling graceful shutdown.
            stateless: Stateless request settings; None uses the defaults.
            tasks: Tasks extension settings; None uses the defaults.
            telemetry: OpenTelemetry settings; None uses the defaults.

        Raises:
            ValueError: As `create_mcp_router`.
        """
        self.registry = registry
        self.auth_validator = auth_validator
        self.base_url = base_url
        self.session_getter = session_getter
        self.session_creator = session_creator
        self.tool_filter = tool_filter
        self.server_info = server_info
        self.event_subscriber = event_subscriber
        self.oauth_resource_metadata = oauth_resource_metadata
        self.session_store = session_store
        self.resource_registry = resource_registry
        self.prompt_registry = prompt_registry
        self.completion_handler = completion_handler
        self.shutdown_event = shutdown_event
        self.stateless = stateless if stateless is not None else StatelessConfig()
        self.telemetry = telemetry if telemetry is not None else TelemetryConfig()
        self._check_session_options(sampling_enabled)
        self._check_metadata_options(extensions, tasks)
        self._init_request_state()
        self._init_tasks(tasks)
        self._init_telemetry()
        self._init_stateful_helpers(sampling_enabled)
        self._init_method_handlers()
        self.router = APIRouter()
        self._register_routes(rate_limit_dependency, legacy_sse)
        if self._task_supervisor is not None:
            setattr(self.router, _CANCEL_TASKS_ATTR, self._task_supervisor.cancel_all)

    def _check_session_options(self, sampling_enabled: bool) -> None:
        """Reject session and sampling options that cannot work together.

        Args:
            sampling_enabled: Whether server-to-client sampling is enabled.

        Raises:
            ValueError: On a conflicting or unsupported combination.
        """
        if self.session_store is not None and self.session_getter is not None:
            raise ValueError(
                "session_store and session_getter are mutually exclusive. Provide one or the other, not both."
            )
        if sampling_enabled and self.session_store is None:
            raise ValueError("sampling_enabled=True requires session_store to be provided.")
        if self.session_store is None and self.stateless._max_listen_streams_explicit:
            raise ValueError(
                "StatelessConfig.max_listen_streams_per_caller requires session_store; "
                "subscriptions/listen is only served with a session store."
            )

    def _check_metadata_options(
        self, extensions: dict[str, dict[str, object]] | None, tasks: TaskConfig | None
    ) -> None:
        """Validate the metadata, icons, and extensions, and snapshot the extensions.

        Args:
            extensions: Extension settings as given to `create_mcp_router`.
            tasks: Tasks settings as given to `create_mcp_router`.

        Raises:
            ValueError: On missing metadata keys, an invalid icon, bad extensions, or tasks without its extension.
        """
        if self.oauth_resource_metadata is not None:
            missing = [key for key in ("resource", "authorization_servers") if key not in self.oauth_resource_metadata]
            if missing:
                raise ValueError(f"oauth_resource_metadata is missing required keys: {missing}")
        server_info_icons = (self.server_info or {}).get("icons")
        if server_info_icons:
            try:
                _validate_icons(server_info_icons)
            except ValidationError as e:
                raise ValueError(f"Invalid server_info icon: {e}") from e
        self.extensions_snapshot = _snapshot_extensions(extensions)
        if tasks is not None and TASKS_EXTENSION not in self.extensions_snapshot:
            raise ValueError(f"tasks requires the {TASKS_EXTENSION} extension.")

    def _init_request_state(self) -> None:
        """Pick the requestState signing secret and create the per-router bookkeeping."""
        configured_secret = self.stateless.request_state_secret
        if configured_secret is None:
            self.state_secret = secrets.token_bytes(_MIN_REQUEST_STATE_SECRET_BYTES)
        else:
            self.state_secret = cast(bytes, configured_secret)
        self._secret_warning_pending = configured_secret is None
        self._task_support_warned: set[str] = set()
        # Open listen streams per caller key; in-process only, so the cap applies per worker.
        self.open_listen_streams: dict[str | None, int] = {}
        # Strong references keep streaming tools/call tasks alive until they finish.
        self._running_calls: set[asyncio.Task[object]] = set()

    def _init_tasks(self, tasks: TaskConfig | None) -> None:
        """Create the task supervisor when the tasks extension is enabled and warn about mismatched tools.

        Args:
            tasks: Tasks settings; None uses the defaults.
        """
        tasks_config = tasks if tasks is not None else TaskConfig()
        # Per-stream task notification feeds, keyed by task id. In-process only: each stream feeds on this
        # router's own writes and on remote cancels and answers its task watcher observes.
        self.task_feeds: dict[str, list[list[dict]]] = {}
        self._task_supervisor: _TaskSupervisor | None = (
            _TaskSupervisor(
                tasks_config.store if tasks_config.store is not None else InMemoryTaskStore(),
                max_per_caller=tasks_config.max_per_caller,
                shutdown_event=self.shutdown_event,
                on_change=self._on_task_change,
            )
            if TASKS_EXTENSION in self.extensions_snapshot
            else None
        )
        # tool_filter depends on the connection, so it cannot be applied here: every tool already registered
        # is checked, excluded or not. Tools registered later are checked on their first tools/call.
        for registered in self.registry.get_raw_tools():
            self._warn_task_support_mismatch(registered.name, registered.task_support)

    def _init_telemetry(self) -> None:
        """Create the tracer and the request counter."""
        self._tracer: TracerLike | None = get_tracer(self.telemetry.enabled)
        meter = get_meter(self.telemetry.enabled)
        self._request_counter: CounterLike | None = None
        if meter is None:
            return
        try:
            self._request_counter = meter.create_counter("mcp.server.request.count")
        except Exception as meter_exc:
            logger.debug("OTel meter counter creation failed: %s", meter_exc)

    def _init_stateful_helpers(self, sampling_enabled: bool) -> None:
        """Create the progress, sampling, logging, and elicitation helpers; None without a session store.

        Args:
            sampling_enabled: Whether server-to-client sampling is enabled.
        """
        store = self.session_store
        self._progress_tracker = ProgressTracker(session_store=store) if store is not None else None
        self._sampling_manager = SamplingManager(store, sampling_enabled) if store is not None else None
        self._logging_handler = MCPLoggingHandler(store) if store is not None else None
        self._elicitation_manager = ElicitationManager(session_store=store) if store is not None else None

    def _register_routes(self, rate_limit_dependency: Callable[..., Awaitable[None]] | None, legacy_sse: bool) -> None:
        """Register the GET (legacy SSE only), DELETE, and POST endpoints.

        Args:
            rate_limit_dependency: Optional dependency applied to every route.
            legacy_sse: Whether to register the legacy SSE GET endpoint.
        """
        dependencies = []
        if rate_limit_dependency is not None:
            dependencies.append(Depends(rate_limit_dependency))
        if legacy_sse:
            self.router.add_api_route(
                "", self.handle_mcp_sse, methods=["GET"], dependencies=dependencies, response_model=None
            )
        self.router.add_api_route(
            "", self.delete_mcp_session, methods=["DELETE"], dependencies=dependencies, status_code=204
        )
        self.router.add_api_route(
            "", self.handle_mcp_request, methods=["POST"], dependencies=dependencies, response_model=None
        )

    def _task_notification(self, record: TaskRecord) -> dict | None:
        """Build the notifications/tasks message for a record, or None when it is not strict JSON."""
        params = {key: value for key, value in _task_detail(record).items() if key != "resultType"}
        message = {"jsonrpc": "2.0", "method": _TASKS_NOTIFICATION_METHOD, "params": params}
        try:
            json.dumps(message, allow_nan=False)
        except (TypeError, ValueError):
            logger.error("Task %s notification is not serializable; skipping", task_log_tag(record.task_id))
            return None
        return message

    def _push_to_feed(self, feed: list[dict], message: dict, task_id: str) -> None:
        # A terminal status must never be lost: a full feed sheds its oldest non-terminal message instead.
        if len(feed) >= _QUEUE_MAX:
            victim = next(
                (i for i, queued in enumerate(feed) if queued["params"]["status"] not in _TERMINAL_STATUSES), None
            )
            if victim is None and message["params"]["status"] not in _TERMINAL_STATUSES:
                logger.warning("Task notification feed full for task %s; dropping notification", task_log_tag(task_id))
                return
            if victim is not None:
                logger.warning("Task notification feed full for task %s; dropping oldest update", task_log_tag(task_id))
                del feed[victim]
        feed.append(message)

    def _on_task_change(self, record: TaskRecord) -> None:
        # Runs synchronously inside the supervisor after a successful store write; it must never raise.
        try:
            feeds = self.task_feeds.get(record.task_id)
            if not feeds:
                return
            message = self._task_notification(record)
            if message is None:
                return
            for feed in feeds:
                self._push_to_feed(feed, message, record.task_id)
        except Exception:
            logger.exception("Failed to queue task notification for task %s", task_log_tag(record.task_id))

    def _task_supervisor_ref(self) -> _TaskSupervisor:
        return cast(_TaskSupervisor, self._task_supervisor)

    def _warn_task_support_mismatch(self, tool_name: str, task_support: str) -> None:
        problem = _task_support_extension_problem(tool_name, task_support, self._task_supervisor is not None)
        if problem is not None and tool_name not in self._task_support_warned:
            self._task_support_warned.add(tool_name)
            logger.warning("%s; this tool runs synchronously", problem)

    def _get_base_url(self, request: Request) -> str:
        """
        Get base URL for OAuth discovery metadata.

        Uses configured base_url if provided, otherwise falls back to
        request.base_url for local development. This prevents host header
        injection attacks in production.

        Args:
            request: FastAPI Request object

        Returns:
            Base URL without trailing slash (e.g., "https://api.example.com")
        """
        if self.base_url:
            return self.base_url.rstrip("/")
        # Use Starlette's built-in base_url property as fallback
        return str(request.base_url).rstrip("/")

    def _unauthenticated_response(self, request: Request) -> JSONResponse:
        """Build the 401 response for missing or invalid credentials.

        Args:
            request: FastAPI Request object (used to derive the base URL).

        Returns:
            401 JSONResponse with a WWW-Authenticate challenge, pointing at the
            protected resource metadata when oauth_resource_metadata is configured.
        """
        headers: dict[str, str] = {"WWW-Authenticate": 'Bearer realm="mcp"'}
        content: dict[str, object] = {
            "error": "Authentication required",
            "error_description": "Bearer token missing or invalid. Re-authenticate.",
        }
        if self.oauth_resource_metadata is not None:
            resource_metadata_url = f"{self._get_base_url(request)}/.well-known/oauth-protected-resource"
            headers["WWW-Authenticate"] = f'Bearer resource_metadata="{resource_metadata_url}"'
            content["resource_metadata"] = resource_metadata_url
        return JSONResponse(status_code=401, headers=headers, content=content)

    def _sanitize_headers(self, headers: dict[str, str]) -> dict[str, str]:
        """
        Redact sensitive headers for safe logging.

        Args:
            headers: Request headers dictionary

        Returns:
            Dictionary with sensitive values redacted
        """
        sensitive = {"authorization", "x-api-key", "cookie", "x-csrf-token"}
        return {
            k: "[REDACTED]" if k.lower() in sensitive or k.lower().startswith("mcp-param-") else v
            for k, v in headers.items()
        }

    def _method_not_allowed(self) -> JSONResponse:
        """Build the 405 answer to GET/DELETE on a stateless protocol version.

        Returns:
            JSONResponse with status 405 and ``Allow: POST``.
        """
        return JSONResponse(
            status_code=405,
            headers={"Allow": "POST"},
            content={"error": "method_not_allowed"},
        )

    async def handle_mcp_sse(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> JSONResponse | StreamingResponse:
        """
        Handle GET requests to MCP endpoint for SSE streaming.

        Per MCP spec: "The client MAY issue an HTTP GET to the MCP endpoint.
        This can be used to open an SSE stream, allowing the server to
        communicate to the client."

        When session_getter/session_creator callbacks or session_store are
        provided, this endpoint returns an SSE stream for Streamable HTTP
        transport. Otherwise, returns server information for stateless mode.

        Args:
            request: FastAPI Request object
            background_tasks: FastAPI BackgroundTasks for async operations

        Returns:
            StreamingResponse with text/event-stream when session callbacks
            or session_store provided, otherwise JSONResponse with server info

        Raises:
            401 Unauthorized when authentication fails or identity not found
            404 Not Found when the session is terminated, expired, or unknown
            500 Internal Server Error when session creation fails
        """
        logger.info("Received GET request to MCP endpoint")

        if _is_stateless_request(request.headers.get("MCP-Protocol-Version"), None):
            return self._method_not_allowed()

        # Check authentication using helper function
        api_key, bearer_token, is_valid = await _check_authentication(request, self.auth_validator)

        # Require authentication: either X-API-Key or Authorization Bearer token
        if not is_valid:
            logger.warning("Unauthenticated GET request to MCP endpoint")
            return self._unauthenticated_response(request)

        # session_store path: require Mcp-Session-Id header, resume existing session
        if self.session_store is not None:
            return await self._open_store_stream(self.session_store, request, api_key, bearer_token)

        # Check if callback-based session mode is active
        if self.session_getter is None or self.session_creator is None:
            return self._stateless_info_response()

        # API key connections are stateless - SSE only available for OAuth
        # Per MCP spec: GET must return 405 Method Not Allowed when SSE not supported
        if bearer_token is None:
            logger.info("API key connection - SSE not available, returning 405")
            return JSONResponse(
                status_code=405,
                content={
                    "error": "method_not_allowed",
                    "error_description": "SSE streaming not available for API key connections. Use POST for requests.",
                },
            )

        return await self._open_callback_stream(
            self.session_getter, self.session_creator, request, api_key, bearer_token
        )

    def _stateless_info_response(self) -> JSONResponse:
        """Build the GET answer of a server without session support.

        Returns:
            200 JSONResponse describing the stateless endpoint.
        """
        logger.info("Session callbacks not provided - returning stateless mode info")
        return JSONResponse(
            status_code=200,
            content={
                "service": "MCP Server",
                "transport": "HTTP (stateless)",
                "supportedVersions": list(_SUPPORTED_PROTOCOL_VERSIONS),
                "info": (
                    "This is an MCP (Model Context Protocol) server endpoint. "
                    "Send POST requests with JSON-RPC 2.0 payloads."
                ),
                "sse": "Not supported (stateless server)",
                "headers": {
                    "MCP-Protocol-Version": (
                        "Optional. Defaults to 2025-03-26 if not provided. Use '2025-06-18' for latest version."
                    )
                },
                "methods": [
                    "initialize",
                    "tools/list",
                    "tools/call",
                    "ping",
                    "notifications/initialized",
                ],
            },
        )

    async def _open_store_stream(
        self,
        store: SessionStore,
        request: Request,
        api_key: str | None,
        bearer_token: str | None,
    ) -> JSONResponse | StreamingResponse:
        """Resume a session_store session and stream its events.

        Args:
            store: The session store.
            request: FastAPI Request object.
            api_key: Value from the X-API-Key header, or None.
            bearer_token: Bearer token from the Authorization header, or None.

        Returns:
            The SSE StreamingResponse, or a 400/404 JSONResponse.
        """
        logger.info("session_store mode - establishing SSE stream")
        session_id_hdr = request.headers.get("Mcp-Session-Id")
        if not session_id_hdr:
            logger.warning("Missing Mcp-Session-Id header for session_store GET")
            return JSONResponse(
                status_code=400,
                content={
                    "error": "missing_session_id",
                    "error_description": "Mcp-Session-Id header required. Call POST initialize first.",
                },
            )
        store_session = await store.get(session_id_hdr)
        if store_session is not None and _session_owner_mismatch(
            store_session, _caller_identity(request, api_key, bearer_token)
        ):
            logger.warning("Session owner mismatch on GET: %s", session_id_hdr)
            store_session = None
        if store_session is None:
            logger.warning("Session not found in store: %s", session_id_hdr)
            return JSONResponse(
                status_code=404,
                content={
                    "error": "session_not_found",
                    "error_description": f"Session {session_id_hdr} not found or expired",
                    "action": "reconnect",
                },
            )
        store_sid = store_session.session_id
        last_event_id = _parse_last_event_id(request.headers.get("Last-Event-ID"))
        return StreamingResponse(
            self._store_event_stream(store, store_sid, last_event_id),
            media_type="text/event-stream",
            headers={
                "Mcp-Session-Id": store_sid,
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    async def _store_event_stream(
        self, store: SessionStore, store_sid: str, last_event_id: int | None
    ) -> AsyncGenerator[str]:
        r"""
        Generate SSE events merging event_subscriber and dequeue_messages.

        Polls session_store.dequeue_messages() every tick (``_SSE_POLL_SECONDS``) and
        delivers application events from event_subscriber. Sends a
        keepalive comment every 30s when no events arrive.

        Args:
            store: The session store to dequeue from.
            store_sid: Session id the stream belongs to.
            last_event_id: Last-Event-ID the client resumes from, or None.

        Yields:
            SSE-formatted strings: events as ``id: N\nevent: message\n
            data: ...\n\n``, keepalives as ``: keepalive\n\n``.
        """
        logger.info("SSE stream established for session_store session: %s", store_sid)
        yield ": SSE stream established\n\n"

        feed = _EventFeed(
            self.event_subscriber(store_sid, last_event_id) if self.event_subscriber is not None else None
        )
        event_counter = 0
        keepalive_ticks = 0  # 1 tick = _SSE_POLL_SECONDS; keepalive every _SSE_KEEPALIVE_TICKS

        try:
            while self.shutdown_event is None or not self.shutdown_event.is_set():
                event = await feed.next_event(_SSE_POLL_SECONDS)
                if event is None:
                    keepalive_ticks += 1
                else:
                    yield f"id: {event[0]}\nevent: message\ndata: {json.dumps(event[1])}\n\n"
                    keepalive_ticks = 0

                # poll dequeue_messages every 1s
                messages = await _dequeue_or_retry(store, store_sid)
                for msg in messages:
                    event_counter += 1
                    yield f"id: {event_counter}\nevent: message\ndata: {json.dumps(msg)}\n\n"
                if messages:
                    keepalive_ticks = 0

                # Send keepalive every 30s
                if keepalive_ticks >= _SSE_KEEPALIVE_TICKS:
                    yield ": keepalive\n\n"
                    keepalive_ticks = 0

            # Shutdown requested — notify client and close stream.
            await feed.cancel_pending()
            yield ": server-shutdown\n\n"

        except asyncio.CancelledError:
            logger.info("SSE stream cancelled for session_store session: %s", store_sid)
            raise
        except Exception:
            logger.exception("SSE stream fatal error for session %s", store_sid)
            await feed.close()
            error_payload = json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32603, "message": "Internal stream error"},
                }
            )
            yield f"event: error\ndata: {error_payload}\n\n"
        finally:
            # Also runs on GeneratorExit when the stream is closed at a yield.
            await feed.close()

    async def _open_callback_stream(
        self,
        session_getter: SessionGetter,
        session_creator: SessionCreator,
        request: Request,
        api_key: str | None,
        bearer_token: str,
    ) -> JSONResponse | StreamingResponse:
        """Resume or create a callback-managed session for an OAuth caller and stream its events.

        Args:
            session_getter: Callback returning session data by id.
            session_creator: Callback creating a session for an identity.
            request: FastAPI Request object.
            api_key: Value from the X-API-Key header, or None.
            bearer_token: Bearer token from the Authorization header.

        Returns:
            The SSE StreamingResponse, or an error JSONResponse.
        """
        logger.info("OAuth connection - establishing SSE stream")
        caller = _caller_identity(request, api_key, bearer_token)
        session_id_header = request.headers.get("Mcp-Session-Id")
        if session_id_header:
            outcome = await self._resume_callback_session(session_getter, session_id_header, caller)
        else:
            created = await self._create_callback_session(
                session_getter, session_creator, request, caller, via_initialize=False
            )
            outcome = created if isinstance(created, JSONResponse) else created[1]
        if isinstance(outcome, JSONResponse):
            return outcome
        last_event_id = _parse_last_event_id(request.headers.get("Last-Event-ID"), log=True)
        return StreamingResponse(
            self._callback_event_stream(outcome.session_id, last_event_id),
            media_type="text/event-stream",
            headers={
                "Mcp-Session-Id": outcome.session_id,
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    async def _resume_callback_session(
        self,
        session_getter: SessionGetter,
        session_id_header: str,
        caller: str | None,
    ) -> McpSessionData | JSONResponse:
        """Look up the session a GET resumes.

        Args:
            session_getter: Callback returning session data by id.
            session_id_header: Mcp-Session-Id header value.
            caller: Caller identity checked against the session owner.

        Returns:
            The session data, or a 404 JSONResponse when it is unknown, expired, or owned by another caller.
        """
        logger.info("Attempting to resume session: %s", session_id_header)
        session_data = await session_getter(session_id_header)
        if session_data is not None and _session_owner_mismatch(session_data, caller):
            logger.warning("Session owner mismatch on GET: %s", session_id_header)
            session_data = None
        if session_data is None:
            logger.warning("Session not found or expired: %s", session_id_header)
            return JSONResponse(
                status_code=404,
                content={
                    "error": "session_expired",
                    "error_description": f"Session {session_id_header} expired or not found",
                    "action": "reconnect",
                },
            )
        logger.info("Session resumed: %s", session_id_header)
        return session_data

    def _no_identity_response(self, request: Request) -> JSONResponse:
        """Build the 401 answer for a session request whose auth validator set no identity.

        Args:
            request: FastAPI Request object (used to derive the base URL).

        Returns:
            401 JSONResponse, with a resource_metadata challenge when oauth_resource_metadata is configured.
        """
        logger.warning("Cannot create session: neither oauth_client_id nor connection_id found in request.state")
        logger.warning(
            "Auth validator must set request.state.oauth_client_id (OAuth) or request.state.connection_id (API key)"
        )
        headers: dict[str, str] = {}
        if self.oauth_resource_metadata is not None:
            resource_metadata_url = f"{self._get_base_url(request)}/.well-known/oauth-protected-resource"
            headers["WWW-Authenticate"] = f'Bearer resource_metadata="{resource_metadata_url}"'
        return JSONResponse(
            status_code=401,
            headers=headers,
            content={
                "error": "unauthorized",
                "error_description": "Authentication succeeded but no associated identity found",
            },
        )

    async def _create_callback_session(
        self,
        session_getter: SessionGetter,
        session_creator: SessionCreator,
        request: Request,
        caller: str | None,
        *,
        via_initialize: bool,
    ) -> tuple[str, McpSessionData] | JSONResponse:
        """Create a session for the identity the auth validator set on request.state.

        Args:
            session_getter: Callback returning session data by id.
            session_creator: Callback creating a session for an identity.
            request: FastAPI Request object.
            caller: Caller identity recorded as the owner check.
            via_initialize: Whether an initialize request (not a GET) triggers the creation; only changes log text.

        Returns:
            The id the creator returned with the new session data, or a 401 JSONResponse when no identity was set,
            or 500 when it cannot be read back.
        """
        suffix = " via initialize" if via_initialize else ""
        # Auth validator sets either oauth_client_id (OAuth) or connection_id (API key)
        oauth_client_id = getattr(request.state, "oauth_client_id", None)
        connection_id = getattr(request.state, "connection_id", None)
        identifier = oauth_client_id or connection_id
        if identifier is None:
            return self._no_identity_response(request)

        auth_type = "oauth_client" if oauth_client_id else "connection"
        logger.info("Creating new session for %s: %s%s", auth_type, identifier, suffix)
        session_id = await session_creator(oauth_client_id, connection_id)

        # Fetch newly created session data
        session_data = await session_getter(session_id)
        if session_data is None:
            logger.error("Failed to retrieve newly created session: %s", session_id)
            return JSONResponse(
                status_code=500,
                content={
                    "error": "internal_error",
                    "error_description": "Failed to create session",
                },
            )
        _warn_if_owner_unset(session_data, caller)
        logger.info("New session created%s: %s", suffix, session_id)
        return session_id, session_data

    async def _callback_event_stream(self, session_id: str, last_event_id: int | None) -> AsyncGenerator[str]:
        r"""
        Generate SSE events for the client.

        Delivers application events from event_subscriber alongside
        30-second keepalive comments. The keepalive timer resets each
        time an application event is delivered.

        Args:
            session_id: Id of the session the stream belongs to.
            last_event_id: Last-Event-ID the client resumes from, or None.

        Yields:
            SSE-formatted strings: application events as
            ``id: N\nevent: message\ndata: ...\n\n``, or keepalive
            comments as ``: keepalive\n\n``.
        """
        logger.info("SSE stream established for session: %s", session_id)
        yield ": SSE stream established\n\n"

        feed = _EventFeed(
            self.event_subscriber(session_id, last_event_id) if self.event_subscriber is not None else None
        )
        try:
            keepalive_ticks = 0
            while self.shutdown_event is None or not self.shutdown_event.is_set():
                event = await feed.next_event(_SSE_POLL_SECONDS)
                if event is not None:
                    yield f"id: {event[0]}\nevent: message\ndata: {json.dumps(event[1])}\n\n"
                    keepalive_ticks = 0
                    continue
                if feed.exhausted:
                    # empty or exhausted generator — close stream cleanly.
                    break
                keepalive_ticks += 1
                # 30s elapsed without an event — send keepalive.
                if keepalive_ticks >= _SSE_KEEPALIVE_TICKS:
                    yield ": keepalive\n\n"
                    keepalive_ticks = 0

            # Shutdown requested — notify client and close stream.
            if self.shutdown_event is not None and self.shutdown_event.is_set():
                await feed.cancel_pending()
                yield ": server-shutdown\n\n"
        except asyncio.CancelledError:
            # client disconnected — log session ID, do not crash.
            logger.info("SSE stream cancelled for session: %s", session_id)
            raise
        finally:
            # Also runs on GeneratorExit when the stream is closed at a yield.
            await feed.close()

    async def delete_mcp_session(self, request: Request) -> Response:
        """
        Delete an MCP session by session ID.

        Args:
            request: FastAPI Request object containing Mcp-Session-Id header

        Returns:
            204 No Content on successful deletion.
            404 Not Found when session_store absent or session not found.
            405 Method Not Allowed (Allow: POST) on a stateless protocol version.
            401 Unauthorized when authentication is missing or invalid.
        """
        if _is_stateless_request(request.headers.get("MCP-Protocol-Version"), None):
            return self._method_not_allowed()
        _api_key, _bearer_token, is_valid = await _check_authentication(request, self.auth_validator)
        if not is_valid:
            logger.warning("Unauthenticated DELETE request to MCP endpoint")
            return self._unauthenticated_response(request)
        if self.session_store is None:
            return JSONResponse(status_code=404, content={"error": "session_not_found"})
        session_id_hdr = request.headers.get("Mcp-Session-Id")
        if not session_id_hdr:
            return JSONResponse(status_code=404, content={"error": "session_not_found"})
        found = await self.session_store.get(session_id_hdr)
        if found is not None and _session_owner_mismatch(found, _caller_identity(request, _api_key, _bearer_token)):
            logger.warning("Session owner mismatch on DELETE: %s", session_id_hdr)
            found = None
        if found is None:
            return JSONResponse(status_code=404, content={"error": "session_not_found"})
        await self.session_store.delete(session_id_hdr)
        logger.info("Session deleted: %s", session_id_hdr)
        return Response(status_code=204)

    def _accepted_response(self) -> Response:
        """Build the 202 Accepted response with an empty body.

        MCP Streamable HTTP requires this for POSTed JSON-RPC responses and
        notifications. No body means no JSON content type is set.

        Returns:
            Response with status 202 and no body.
        """
        return Response(status_code=202)

    def _parse_and_validate(
        self,
        raw_body: bytes,
    ) -> tuple[dict, str | None, object, dict] | Response:
        """Parse raw bytes into JSON-RPC body and extract fields.

        Returns (body, method, request_id, params) on success.
        Returns a Response directly on validation failure, or the 202 accepted
        response for a client JSON-RPC response (after correlation).
        Caller: if isinstance(result, Response): return result

        Args:
            raw_body: Raw request body bytes to parse.

        Returns:
            Tuple (body, method, request_id, params) on success, or
            Response on parse/validation failure or for a client response.
        """
        if not raw_body or raw_body.strip() == b"":
            logger.info("Empty body received - returning server info")
            return JSONResponse(
                status_code=200,
                content={
                    "jsonrpc": "2.0",
                    "error": {
                        "code": -32700,
                        "message": "Parse error: Empty request body. Send JSON-RPC 2.0 formatted requests.",
                    },
                    "id": None,
                },
            )

        try:
            body = json.loads(raw_body)
        except ValueError as e:
            logger.error("JSON parse error: %s", e, exc_info=True)
            return json_rpc_error(
                request_id=None,
                code=-32700,
                message=f"Parse error: {e}",
            )

        logger.debug("Request body: %s", body)
        method = body.get("method")

        # A client reply (result or error) has "id" but no "method"; the caller
        # correlates it once the session is known.
        if method is None and "id" in body and ("result" in body or "error" in body):
            return (body, None, body["id"], {})

        if body.get("jsonrpc") != "2.0":
            logger.warning("Invalid JSON-RPC version: %s", body.get("jsonrpc"))
            return json_rpc_error(
                request_id=body.get("id"),
                code=-32600,
                message="Invalid JSON-RPC version",
            )

        if not isinstance(method, str):
            logger.warning("Invalid JSON-RPC request: method must be a string")
            return json_rpc_error(
                request_id=body.get("id"),
                code=-32600,
                message="Invalid Request: method must be a string",
            )

        request_id = body.get("id")
        params = body.get("params") or {}
        return (body, method, request_id, params)

    def _correlate_client_reply(self, body: dict, reply_session_id: str | None) -> Response:
        """Correlate a client JSON-RPC reply to the waiting server-initiated request.

        The reply only resolves a pending request issued to the same session.

        Args:
            body: Parsed JSON-RPC reply carrying "id" and "result" or "error".
            reply_session_id: Mcp-Session-Id the reply arrived on, or None.

        Returns:
            The 202 accepted response.
        """
        response_id = str(body["id"])
        if "result" in body:
            response_result: dict = body["result"] if isinstance(body["result"], dict) else {}
            if self._sampling_manager is not None:
                self._sampling_manager.handle_response(response_id, response_result, session_id=reply_session_id or "")
            if self._elicitation_manager is not None:
                self._elicitation_manager.handle_response(
                    response_id, body["result"], session_id=reply_session_id or ""
                )
        else:
            client_error: dict = body["error"] if isinstance(body["error"], dict) else {}
            if self._sampling_manager is not None:
                self._sampling_manager.handle_error(response_id, client_error, session_id=reply_session_id or "")
            if self._elicitation_manager is not None:
                self._elicitation_manager.handle_error(response_id, client_error, session_id=reply_session_id or "")
        return self._accepted_response()

    async def _validate_session_header(
        self,
        request: Request,
        method: str | None,
        lookup: Callable[[str], Awaitable[object | None]],
        context: str,
        missing_description: str,
        caller: str | None = None,
    ) -> tuple[str, str | None] | JSONResponse:
        """Validate Mcp-Session-Id header and resolve session.

        Args:
            request: FastAPI Request object.
            method: JSON-RPC method name, or None.
            lookup: Async callable to look up session data by session ID.
            context: Context label for log messages (e.g. "session_store").
            missing_description: Human-readable description when header is missing.
            caller: Caller identity; a session bound to a different owner is
                treated as not found.

        Returns:
            Tuple of (validated session ID, session's stored protocol_version
            or None if the looked-up session data has no such attribute) on
            success, or JSONResponse on failure.
        """
        sid = request.headers.get("Mcp-Session-Id")
        if not sid:
            logger.warning("Missing Mcp-Session-Id header for %s (method: %s)", context, method)
            return JSONResponse(
                status_code=400,
                content={
                    "error": "missing_session_id",
                    "error_description": missing_description,
                },
            )
        logger.info("Validating session for %s: %s", context, sid)
        data = await lookup(sid)
        if data is not None and _session_owner_mismatch(data, caller):
            logger.warning("Session owner mismatch for %s: %s", context, sid)
            data = None
        if data is None:
            logger.warning("Session not found or expired for %s: %s", context, sid)
            return JSONResponse(
                status_code=404,
                content={
                    "error": "session_expired",
                    "error_description": f"Session {sid} not found or expired",
                    "action": "reconnect",
                },
            )
        logger.info("Session validated for %s: %s", context, sid)
        return sid, getattr(data, "protocol_version", None)

    async def _resolve_session(
        self,
        method: str | None,
        request: Request,
        is_oauth_connection: bool,
        body: dict,
        protocol_version: str,
        caller: str | None = None,
    ) -> tuple[str | None, str | None, str] | JSONResponse:
        """Resolve session state across 3 mutually exclusive paths.

        Returns (active_session_id, session_id_to_return, effective_protocol_version)
        on success. Returns JSONResponse on auth/session failure.

        For Path 1 (`session_store`) on any method after `initialize`, the
        effective protocol version is read from the session's stored
        `protocol_version` (set once at `initialize` time via
        `SessionStore.create()`) rather than re-derived from the per-request
        `MCP-Protocol-Version` header. This prevents a session that
        negotiated a newer version at `initialize` from silently downgrading
        on a later request where the header is absent or older.

        Path 2 (callback-based `session_getter`/`session_creator`) does NOT
        get this protection today: `McpSessionData` (the type returned by
        `session_getter`) has no `protocol_version` field, and `SessionCreator`
        has no way to receive the negotiated version to store it, so Path 2
        always falls back to the header-derived `protocol_version` on every
        request, identical to pre-fix behavior. Closing this gap would
        require either a breaking `SessionCreator` signature change (passing
        the negotiated version to consumer code) or router-owned session
        state with its own lifecycle/eviction concerns that the router does
        not otherwise manage for Path 2; both are out of scope here. The
        header-derived `protocol_version` is also used as-is for
        `initialize` (nothing is stored yet) and for stateless connections
        (Path 3), where there is no session to consult.

        Args:
            method: JSON-RPC method name, or None.
            request: FastAPI Request object.
            is_oauth_connection: True when the connection uses Bearer token auth.
            body: Parsed JSON-RPC request body.
            protocol_version: Negotiated (already clamped) MCP protocol
                version string, derived from the request header. Used when
                creating a new session so the stored value matches what was
                actually negotiated, and as the fallback effective version
                when no session (or no stored version) is available.
            caller: Caller identity from ``_caller_identity``. Recorded as the
                session owner on initialize (session_store path) and checked
                on later requests. On the callback-based path the owner lives
                in ``McpSessionData.owner``, which the callbacks must persist.

        Returns:
            Tuple (active_session_id, session_id_to_return,
            effective_protocol_version) on success, or JSONResponse on
            auth/session failure.
        """
        if method == "initialize":
            self._log_new_connection(is_oauth_connection)

        # Path 1: session_store path — create session on initialize, validate on other methods
        if self.session_store is not None:
            return await self._resolve_store_session(
                self.session_store, method, request, body, protocol_version, caller
            )

        # Path 2: callback-based OAuth path
        if self.session_getter is not None and self.session_creator is not None and is_oauth_connection:
            return await self._resolve_callback_session(
                self.session_getter, self.session_creator, method, request, protocol_version, caller
            )

        # Path 3: stateless — no session to consult, use the header-derived version
        return (None, None, protocol_version)

    def _log_new_connection(self, is_oauth_connection: bool) -> None:
        """Log the authentication and session mode of a connection that sent initialize.

        Args:
            is_oauth_connection: True when the connection uses Bearer token auth.
        """
        sessions_enabled = self.session_getter is not None and self.session_creator is not None
        auth_method = "oauth" if is_oauth_connection else "api_key"
        if is_oauth_connection and sessions_enabled:
            connection_mode = "stateful"
        else:
            connection_mode = "stateless" if self.session_store is None else "stateful-store"
        logger.info(
            "New MCP connection: auth=%s mode=%s sessions_enabled=%s",
            auth_method,
            connection_mode,
            sessions_enabled,
        )

    async def _resolve_store_session(
        self,
        store: SessionStore,
        method: str | None,
        request: Request,
        body: dict,
        protocol_version: str,
        caller: str | None,
    ) -> tuple[str | None, str | None, str] | JSONResponse:
        """Create a session on initialize, otherwise validate the Mcp-Session-Id header.

        Args:
            store: The session store.
            method: JSON-RPC method name, or None.
            request: FastAPI Request object.
            body: Parsed JSON-RPC request body.
            protocol_version: Negotiated protocol version derived from the request header.
            caller: Caller identity recorded as, or checked against, the session owner.

        Returns:
            Tuple (active_session_id, session_id_to_return, effective_protocol_version), or a JSONResponse on failure.
        """
        if method == "initialize":
            new_session_id = await self._create_store_session(store, body, protocol_version, caller)
            return (new_session_id, new_session_id, protocol_version)
        result = await self._validate_session_header(
            request,
            method,
            store.get,
            "session_store",
            "Mcp-Session-Id header required. Call initialize first.",
            caller,
        )
        if isinstance(result, JSONResponse):
            return result
        active_session_id, session_protocol_version = result
        return (active_session_id, None, session_protocol_version or protocol_version)

    async def _create_store_session(
        self, store: SessionStore, body: dict, protocol_version: str, caller: str | None
    ) -> str:
        """Create a session for an initialize request and bind it to the caller.

        Args:
            store: The session store.
            body: Parsed initialize request body.
            protocol_version: Negotiated protocol version to store.
            caller: Caller identity to record as the owner, or None for an unbound session.

        Returns:
            The new session id.

        Raises:
            MCPError: When the store did not persist the owner.
        """
        init_params = body.get("params", {})
        store_new = await store.create(
            protocol_version=protocol_version,
            client_info=init_params.get("clientInfo", {}),
            capabilities=init_params.get("capabilities", {}),
        )
        if caller is None:
            logger.warning(
                "session_store: initialize without a caller identity; session %s is unbound",
                store_new.session_id,
            )
        else:
            store_new.owner = caller
            try:
                await store.update(store_new)
                persisted = await store.get(store_new.session_id)
            except Exception:
                await _delete_session_quietly(store, store_new.session_id)
                raise
            if persisted is None or persisted.owner != caller:
                await _delete_session_quietly(store, store_new.session_id)
                raise MCPError(
                    code=-32603,
                    message="Session store did not persist the session owner",
                )
        logger.info("session_store: new session created via initialize: %s", store_new.session_id)
        return store_new.session_id

    async def _resolve_callback_session(
        self,
        session_getter: SessionGetter,
        session_creator: SessionCreator,
        method: str | None,
        request: Request,
        protocol_version: str,
        caller: str | None,
    ) -> tuple[str | None, str | None, str] | JSONResponse:
        """Create a callback-managed session on initialize, otherwise validate the Mcp-Session-Id header.

        McpSessionData has no protocol_version field (unlike SessionStore's
        Session), so callback-based sessions cannot persist the negotiated
        version; the header-derived value is always used. The active session id
        is intentionally not tracked here.

        Args:
            session_getter: Callback returning session data by id.
            session_creator: Callback creating a session for an identity.
            method: JSON-RPC method name, or None.
            request: FastAPI Request object.
            protocol_version: Negotiated protocol version derived from the request header.
            caller: Caller identity checked against the session owner.

        Returns:
            Tuple (None, session_id_to_return, protocol_version), or a JSONResponse on failure.
        """
        if method == "initialize":
            created = await self._create_callback_session(
                session_getter, session_creator, request, caller, via_initialize=True
            )
            if isinstance(created, JSONResponse):
                return created
            return (None, created[0], protocol_version)
        result = await self._validate_session_header(
            request,
            method,
            session_getter,
            "OAuth connection",
            "Mcp-Session-Id header required for OAuth connections. Call initialize first.",
            caller,
        )
        if isinstance(result, JSONResponse):
            return result
        return (None, None, protocol_version)

    def _build_tool_context(
        self,
        sender: MessageSender | None,
        active_session_id: str | None,
        tool_name: str,
        progress_cb: object | None,
    ) -> ToolContext:
        """Bind a ToolContext to one tools/call request.

        Operations the connection cannot support (stateless mode) stay unbound
        and degrade as documented on ToolContext.

        Args:
            sender: Message sender for this request, or None when stateless.
            active_session_id: Current session ID, or None in stateless mode.
            tool_name: Tool name, used as the default log logger name.
            progress_cb: Progress closure for this request, or None.

        Returns:
            ToolContext bound to the request.
        """
        if sender is None or self.session_store is None or active_session_id is None:
            return ToolContext()
        store_ref = self.session_store
        sid = active_session_id
        send_ref = sender
        sampling_ref = self._sampling_manager
        elicitation_ref = self._elicitation_manager
        logging_ref = self._logging_handler

        async def _require_capability(capability: str, label: str) -> None:
            session = await store_ref.get(sid)
            client_caps = session.capabilities if session is not None else None
            if not isinstance(client_caps, dict) or capability not in client_caps:
                raise MCPError(code=-32601, message=f"Client does not support {label}")

        async def _log(level: str, data: object, logger_name: str | None) -> None:
            if logging_ref is not None:
                await logging_ref.log_message(sid, level, logger_name or tool_name, data, send=send_ref)

        async def _sample(
            messages: list[dict],
            *,
            max_tokens: int,
            system_prompt: str | None = None,
            temperature: float | None = None,
            stop_sequences: list[str] | None = None,
            model_preferences: dict | None = None,
            key: str | None = None,  # Stateless retry key; the session flow has no use for it.
        ) -> dict:
            await _require_capability("sampling", "sampling")
            if sampling_ref is None:
                raise MCPError(code=-32601, message="Sampling requires stateful mode")
            return await sampling_ref.create_message(
                sid,
                messages,
                model_preferences=model_preferences,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                stop_sequences=stop_sequences,
                send=send_ref,
            )

        async def _elicit(message: str, requested_schema: dict, key: str | None = None) -> dict:
            await _require_capability("elicitation", "elicitation")
            if elicitation_ref is None:
                raise MCPError(code=-32601, message="Elicitation requires stateful mode")
            return cast(dict, await elicitation_ref.create(sid, message, requested_schema, send=send_ref))

        return ToolContext(
            progress=cast("Callable[[int, int, str | None], Awaitable[None]] | None", progress_cb),
            log=_log,
            sample=_sample,
            elicit=_elicit,
        )

    def _build_stateless_tool_context(
        self,
        params: dict,
        stream: _RequestStream | None,
        tool_name: str,
        input_round: _InputRound,
        task_run: _TaskRun | None = None,
    ) -> tuple[ToolContext, object | None]:
        """Bind a ToolContext to one stateless tools/call or prompts/get request.

        Progress and log are bound only when the call has an SSE stream (the
        client accepts text/event-stream) and the request carries what they
        need: a progressToken for progress, a logLevel for log. Both emit onto
        this POST's own stream. Sampling, elicitation, and roots listing never
        send a server-to-client request: they raise -32021 when the client did
        not declare the capability. Otherwise they return the answer found in
        ``input_round`` (after validating it) or record the request there and
        raise the internal input-required signal.

        Args:
            params: Validated tools/call params, including _meta.
            stream: This POST's SSE stream, or None for JSON-only clients.
            tool_name: Tool or prompt name, used as the default log logger name.
            input_round: Answers available to this run; receives the recorded requests.
            task_run: Escalation state when the call may become a task, else None.
                ``ToolContext.start_task`` is bound only then. After escalation,
                input requests park the task in input_required instead of
                returning an input-required result, and progress and log do nothing.

        Returns:
            The bound ToolContext and the progress callable also injected into
            ProgressCallback parameters (None when progress is unbound).
        """
        return _StatelessToolContext(params, stream, tool_name, input_round, task_run, self.shutdown_event).build()

    def _stateless_features(self) -> dict[str, tuple[str, ...]]:
        """Return the features this server offers statelessly, with their methods.

        The single source for both the routable method set and the
        server/discover capabilities, so the two cannot drift.

        Returns:
            Mapping of capability name to the methods it makes routable.
        """
        offered = {
            "tools": True,
            "logging": True,
            "resources": self.resource_registry is not None and self.resource_registry.has_resources(),
            "prompts": self.prompt_registry is not None and self.prompt_registry.has_prompts(),
            "completions": self.completion_handler is not None,
        }
        return {cap: methods for cap, methods in _STATELESS_FEATURE_METHODS.items() if offered[cap]}

    def _offered_capabilities(self) -> dict[str, object]:
        """Return the capability objects for every offered feature.

        The single source for the initialize and server/discover capabilities.
        With a session store, tools, prompts, and resources advertise the
        list-changed notifications (and resource subscriptions) that
        subscriptions/listen and the stateful streams deliver.

        Returns:
            Mapping of capability name to its capability object.
        """
        with_store: dict[str, dict[str, object]] = {
            "tools": {"listChanged": True},
            "prompts": {"listChanged": True},
            "resources": {"subscribe": True, "listChanged": True},
        }
        offered: dict[str, object] = {
            cap: dict(with_store.get(cap, {})) if self.session_store is not None else {}
            for cap in self._stateless_features()
        }
        if self.extensions_snapshot:
            offered["extensions"] = copy.deepcopy(self.extensions_snapshot)
        return offered

    def _stateless_capabilities(self) -> dict[str, object]:
        """Return the capabilities advertised by server/discover."""
        return self._offered_capabilities()

    def _stateless_routable_methods(self) -> frozenset[str]:
        """Return every method a stateless request may be routed to."""
        methods = {"server/discover"} | {
            method for methods in self._stateless_features().values() for method in methods
        }
        if self.session_store is not None:
            methods.add("subscriptions/listen")
        if self._task_supervisor is not None:
            methods.update(_TASK_METHODS)
        return frozenset(methods)

    def _stamp_stateless_result(self, method: str, result: dict) -> dict:
        """Add resultType, and ttlMs/cacheScope for cacheable methods, to a stateless result.

        Every stateless result is built through here. Values the handler
        already set are kept.

        Args:
            method: JSON-RPC method the result answers.
            result: Result dict returned by the handler.

        Returns:
            A copy of the result with the stateless fields filled in.
        """
        stamped = dict(result)
        stamped.setdefault("resultType", "complete")
        if method in _STATELESS_CACHEABLE_METHODS:
            stamped.setdefault("ttlMs", 0)
            stamped.setdefault("cacheScope", "private")
        return stamped

    async def _run_task_handler(
        self, task_run: _TaskRun, handler_call: Callable[[], Awaitable[dict[str, object]]]
    ) -> dict[str, object]:
        """Run the handler and, once it escalated into a task, write the task's terminal state.

        The terminal write happens inside the runner, before it finishes, so a finished runner
        always means a terminal record (or an earlier terminal write won). Before escalation
        the handler's outcome passes straight through; afterwards no exception is left on the
        runner, because the task record is where the outcome goes.
        """
        try:
            result = await handler_call()
        except asyncio.CancelledError:
            if task_run.task_id is not None:
                await self._finish_task_guarded(task_run, "cancelled")
            raise
        except Exception as e:
            if task_run.task_id is None:
                raise
            await self._fail_task(task_run, e)
            return {}
        if task_run.task_id is None:
            return result
        stamped = self._stamp_stateless_result("tools/call", result)
        if not await self._finish_task_guarded(task_run, "completed", result=stamped):
            await self._finish_task_guarded(task_run, "failed", error={"code": -32603, "message": "Internal error"})
        return {}

    async def _fail_task(self, task_run: _TaskRun, exc: Exception) -> None:
        """Write the failed state for a task whose handler raised.

        Args:
            task_run: Escalation state of the task; its task_id is set.
            exc: What the handler raised; an MCPError is reported as is, anything else as an internal error.
        """
        error: dict[str, object]
        if isinstance(exc, MCPError):
            error = {"code": exc.code, "message": exc.message}
            if exc.data is not None:
                error["data"] = exc.data
        else:
            logger.error(
                "Task %s handler failed: %s",
                task_log_tag(cast(str, task_run.task_id)),
                type(exc).__name__,
                exc_info=exc,
            )
            error = {"code": -32603, "message": "Internal error"}
        await self._finish_task_guarded(task_run, "failed", error=error)

    async def _finish_task_guarded(
        self,
        task_run: _TaskRun,
        status: TaskStatus,
        *,
        result: dict[str, object] | None = None,
        error: dict[str, object] | None = None,
    ) -> bool:
        """Write the terminal state; a store error is logged, never left on the runner.

        The write runs on the runner itself and is not shielded: a second cancellation
        during it abandons the write, and the shutdown or expiry watcher, which runs its own
        terminal write, then records the cancellation.

        Args:
            task_run: Escalation state of the task; its task_id is set.
            status: Terminal status to write.
            result: Result to store with a completed status.
            error: Error to store with a failed status.

        Returns:
            True when the write succeeded.
        """
        try:
            await task_run.supervisor.finish(cast(str, task_run.task_id), status, result=result, error=error)
        except Exception as e:
            logger.error(
                "Task %s terminal write (%s) failed: %s",
                task_log_tag(cast(str, task_run.task_id)),
                status,
                type(e).__name__,
                exc_info=e,
            )
            return False
        return True

    async def _run_escalatable(
        self, task_run: _TaskRun, handler_call: Callable[[], Awaitable[dict[str, object]]]
    ) -> dict[str, object]:
        """Run a handler in its own task until it finishes or escalates into a task.

        Cancelling the caller before escalation cancels the handler. After
        escalation the handler is detached: it is held in ``_running_calls``
        and by the supervisor, and its runner writes the task's terminal state.

        Args:
            task_run: Escalation state shared with the bound ToolContext.
            handler_call: Starts the handler coroutine to run.

        Returns:
            The handler's result, or the CreateTaskResult after escalation.

        Raises:
            Exception: Whatever the handler raised, when it finished before escalating.
        """
        runner = asyncio.ensure_future(self._run_task_handler(task_run, handler_call))
        task_run.runner = runner
        self._hold_task(runner)
        escalated = asyncio.ensure_future(task_run.escalated.wait())
        try:
            await asyncio.wait({runner, escalated}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            # An already-escalated handler is detached and must survive the caller.
            if task_run.task_id is None:
                runner.cancel()
            raise
        finally:
            escalated.cancel()
        if task_run.task_id is None:
            return runner.result()
        record = cast(TaskRecord, task_run.created)
        try:
            record = await task_run.supervisor.get(task_run.task_id, task_run.owner)
        except Exception as e:
            logger.warning(
                "Task %s not readable after creation (%s); answering with the created record",
                task_log_tag(task_run.task_id),
                type(e).__name__,
            )
        # The handler may already have parked on input; the pinned wire shape is "working".
        return {**_create_task_result(record), "status": "working"}

    async def _run_with_input_requests(
        self,
        method: str,
        params: dict,
        caller: str | None,
        stream: _RequestStream | None,
        handler: Callable[[ToolContext, object | None], Awaitable[dict[str, object]]],
        task_run: _TaskRun | None = None,
    ) -> dict[str, object]:
        """Run a stateless tools/call or prompts/get handler, turning missing client input into a result.

        Validates the inputResponses and requestState params, verifies the state
        token's signature, binding and age, binds a ToolContext carrying the
        answers, and runs the handler. When the handler asks for input that has no
        answer yet it is stopped, and an ``input_required`` result is returned with
        the requests it made and a freshly signed requestState holding only the
        answers it consumed. An answer applies only to the request (method and
        params) it was given for; a changed question is asked again. An
        ``input_required`` result is also returned when the handler returns
        normally but swallowed the internal signal. The retry re-runs the handler from the start.

        Args:
            method: ``tools/call`` or ``prompts/get``.
            params: Validated request params, including ``_meta``.
            caller: Identity from ``_caller_identity``, or None for anonymous.
            stream: This POST's SSE stream, or None.
            handler: Runs the tool or prompt with the bound context and the
                progress callable, returning the result dict.
            task_run: Escalation state for a tools/call that may become a task, else None.
                With it the handler runs in its own asyncio task; if it calls
                ``ToolContext.start_task`` the CreateTaskResult is returned and the
                handler keeps running detached, with no requestState from then on.

        Returns:
            The handler's result, the CreateTaskResult, or the ``input_required`` result.

        Raises:
            MCPError: -32602 for bad inputResponses, requestState, a consumed
                answer that fails validation, or one key asked with two different
                requests; -32603 when the new requestState would be oversized; -32021 when a needed client
                capability was not declared; whatever the handler raises.
        """
        input_round, name, arguments = self._input_round_from_params(method, params, caller)
        context, progress = self._build_stateless_tool_context(params, stream, name, input_round, task_run)
        try:
            if task_run is None:
                result = await handler(context, progress)
            else:
                result = await self._run_escalatable(task_run, lambda: handler(context, progress))
        except _InputRequired:
            pass
        else:
            # A handler that swallowed the signal (e.g. gather(return_exceptions=True))
            # still leaves its requests pending; they must reach the client.
            # A task already created must be reported to the client, or it is orphaned.
            if not input_round.pending or (task_run is not None and task_run.task_id is not None):
                return result
        return self._input_required_result(method, name, arguments, caller, input_round)

    def _input_round_from_params(
        self, method: str, params: dict, caller: str | None
    ) -> tuple[_InputRound, str, object]:
        """Validate inputResponses and requestState and build the answers a handler run starts with.

        Args:
            method: ``tools/call`` or ``prompts/get``.
            params: Validated request params, including ``_meta``.
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            The input round, the tool or prompt name, and the raw arguments.

        Raises:
            MCPError: -32602 for bad inputResponses or requestState.
        """
        input_responses = params.get("inputResponses", {})
        if not isinstance(input_responses, dict):
            raise MCPError(code=-32602, message="Invalid params: inputResponses must be an object")
        state = params.get("requestState")
        if "requestState" in params and not isinstance(state, str):
            raise MCPError(code=-32602, message="Invalid params: requestState must be a string")
        name = str(params.get("name", ""))
        arguments = params.get("arguments")

        answers: dict[str, object] = {}
        expected: dict[str, str] = {}
        issued_pending: dict[str, str] = {}
        if isinstance(state, str):
            carried, issued_pending = _answers_from_request_state(
                state, self.state_secret, method, name, arguments, caller, self.stateless.request_state_ttl_seconds
            )
            for carried_key, entry in carried.items():
                answers[carried_key] = entry["answer"]
                expected[carried_key] = cast(str, entry["hash"])
        answers.update(input_responses)
        expected.update({k: h for k, h in issued_pending.items() if k in input_responses})
        return _InputRound(answers=answers, expected=expected), name, arguments

    def _input_required_result(
        self, method: str, name: str, arguments: object, caller: str | None, input_round: _InputRound
    ) -> dict[str, object]:
        """Build the ``input_required`` result carrying a freshly signed requestState.

        Args:
            method: ``tools/call`` or ``prompts/get``.
            name: Tool or prompt name.
            arguments: Raw arguments of the request.
            caller: Identity from ``_caller_identity``, or None for anonymous.
            input_round: The finished round; its pending requests and consumed answers go into the result.

        Returns:
            The ``input_required`` result.

        Raises:
            MCPError: -32603 when the new requestState would be oversized.
        """
        if self._secret_warning_pending:
            self._secret_warning_pending = False
            logger.warning(
                "Issuing requestState signed with a random per-process secret; "
                "set request_state_secret so retries succeed across workers and restarts"
            )
        new_state = encode_request_state(
            {
                "version": _REQUEST_STATE_VERSION,
                "method": method,
                "name": name,
                "argumentsHash": _arguments_hash(arguments),
                "principalHash": _principal_hash(caller, self.state_secret),
                "issuedAt": int(time.time()),
                "answers": input_round.consumed,
                "pending": {k: input_round.asked[k] for k in input_round.pending},
            },
            self.state_secret,
        )
        if len(new_state) > _MAX_REQUEST_STATE_CHARS:
            raise MCPError(code=-32603, message="requestState would exceed the maximum size")
        return {"resultType": "input_required", "inputRequests": input_round.pending, "requestState": new_state}

    def _client_declares_tasks(self, params: dict) -> bool:
        """Whether the request's _meta clientCapabilities declare the tasks extension."""
        client_extensions = params["_meta"][_META_CLIENT_CAPABILITIES].get("extensions")
        return isinstance(client_extensions, dict) and TASKS_EXTENSION in client_extensions

    def _require_tasks_declared(self, params: dict) -> None:
        """Raise -32021 unless the client declared the tasks extension."""
        if not self._client_declares_tasks(params):
            raise MCPError(
                code=_MISSING_REQUIRED_CLIENT_CAPABILITY,
                message=f"Client did not declare the {TASKS_EXTENSION} extension",
                data={"requiredCapabilities": {"extensions": {TASKS_EXTENSION: {}}}},
            )

    async def _handle_task_method(
        self, supervisor: _TaskSupervisor, method: str, params: dict, caller: str | None
    ) -> dict:
        """Serve tasks/get, tasks/update, or tasks/cancel for a stateless request.

        Checks run in order: the client declared the tasks extension, params are
        well formed, then the supervisor call.

        Args:
            supervisor: Task supervisor of this router.
            method: One of the tasks/* method names.
            params: Parsed params dict, including ``_meta``.
            caller: Identity from ``_caller_identity``; tasks are bound to it.

        Returns:
            The task detail for tasks/get, otherwise an empty result for the caller to stamp.

        Raises:
            MCPError: -32021 when the client did not declare the extension; -32602 for
                bad params or an unknown, expired, or foreign task.
        """
        self._require_tasks_declared(params)
        task_id = params.get("taskId")
        if not isinstance(task_id, str) or not task_id:
            raise MCPError(code=-32602, message="Invalid params: taskId must be a non-empty string")
        if method == "tasks/get":
            return _task_detail(await supervisor.get(task_id, caller))
        if method == "tasks/cancel":
            await supervisor.cancel(task_id, caller)
            return {}
        input_responses = params.get("inputResponses")
        if not isinstance(input_responses, dict):
            raise MCPError(code=-32602, message="Invalid params: inputResponses must be an object")
        await supervisor.answer(task_id, caller, input_responses)
        return {}

    async def _dispatch_method(
        self,
        method: str | None,
        params: dict,
        request_id: object,
        request: Request,
        background_tasks: BackgroundTasks,
        is_oauth_connection: bool,
        active_session_id: str | None,
        protocol_version: str,
        stream: _RequestStream | None = None,
        excluded_tools: Collection[str] | None = None,
        caller: str | None = None,
    ) -> dict | Response:
        """Route method to handler, return result dict or early-exit JSONResponse.

        Notifications return the shared 202 accepted response directly.
        Unknown method returns JSONResponse via json_rpc_error(-32601).
        All other methods return dict.

        Args:
            method: JSON-RPC method name, or None.
            params: Parsed params dict from JSON-RPC body.
            request_id: JSON-RPC request ID.
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks for async operations.
            is_oauth_connection: True when connection uses Bearer token auth.
            active_session_id: Current session ID, or None in stateless mode.
            protocol_version: Negotiated MCP protocol version string.
            stream: Per-request SSE stream for tools/call, or None. While open,
                messages emitted during the call go onto it; afterwards, and
                when None, they go to the session queue.
            excluded_tools: Tool names already resolved from ``tool_filter`` for
                this request. When None, ``tools/call`` calls ``tool_filter``.
            caller: Identity from ``_caller_identity``; binds stateless requestState.

        Returns:
            Result dict on success, or JSONResponse for notifications/errors.
        """
        call = _MethodCall(
            method,
            params,
            request_id,
            request,
            background_tasks,
            is_oauth_connection,
            active_session_id,
            protocol_version,
            stream,
            excluded_tools,
            caller,
        )
        handler = self._method_handler(call)
        if handler is None:
            raise MCPError(-32601, f"Method not found: {method}")
        return await handler(call)

    def _method_handler(self, call: _MethodCall) -> _MethodHandler | None:
        """Pick the handler for a call, or None when the method is not routable for it.

        Args:
            call: The routed call.

        Returns:
            The handler, or None when the method is unknown, needs a stateless protocol version
            the call does not use, needs the tasks extension, or is a notification carrying an id.
        """
        stateless_version = call.protocol_version in _STATELESS_PROTOCOL_VERSIONS
        if call.method in _TASK_METHODS and self._task_supervisor is not None and stateless_version:
            return self._handle_task_call
        if call.method == "server/discover" and not stateless_version:
            return None
        if call.method == "notifications/initialized" and call.request_id is not None:
            return None
        return self._method_handlers.get(call.method or "")

    def _init_method_handlers(self) -> None:
        """Build the table mapping method names to their handlers."""
        self._method_handlers: dict[str, _MethodHandler] = {
            "notifications/initialized": self._handle_notification_initialized,
            "notifications/cancelled": self._handle_notification_cancelled,
            "initialize": self._handle_initialize_call,
            "server/discover": self._handle_server_discover,
            "tools/list": self._handle_tools_list,
            "tools/call": self._handle_tools_call_method,
            "resources/subscribe": self._handle_resources_subscribe,
            "resources/unsubscribe": self._handle_resources_unsubscribe,
            "ping": self._handle_ping,
            "resources/list": self._handle_resources_list,
            "resources/templates/list": self._handle_resource_templates_list,
            "resources/read": self._handle_resources_read,
            "prompts/list": self._handle_prompts_list,
            "prompts/get": self._handle_prompts_get,
            "logging/setLevel": self._handle_logging_set_level,
            "completion/complete": self._handle_completion_complete,
        }

    async def _handle_notification_initialized(self, call: _MethodCall) -> dict | Response:
        """Acknowledge notifications/initialized with the shared 202 response."""
        logger.info("Handling notifications/initialized")
        handle_initialized()
        return self._accepted_response()

    async def _handle_notification_cancelled(self, call: _MethodCall) -> dict | Response:
        """Cancel the in-flight request a notifications/cancelled names; always answers 202."""
        request_id_to_cancel = None
        if call.params:
            request_id_to_cancel = call.params.get("requestId")
            if request_id_to_cancel is None:
                request_id_to_cancel = call.params.get("id")
        logger.debug(
            "Received notifications/cancelled for requestId: %.80r",
            request_id_to_cancel,
        )
        if (
            self._progress_tracker is not None
            and call.active_session_id is not None
            and _is_wire_id(request_id_to_cancel)
            and not self._progress_tracker.cancel_in_flight(_cancel_key(call.active_session_id, request_id_to_cancel))
        ):
            logger.debug("Ignoring cancellation for a request that is not in flight")
        return self._accepted_response()

    async def _handle_initialize_call(self, call: _MethodCall) -> dict | Response:
        """Answer initialize with the negotiated version and the capabilities this router offers."""
        logger.info(
            "Handling initialize request with protocol version: %s",
            call.protocol_version,
        )
        result = handle_initialize(call.params, call.protocol_version, self.server_info)
        capabilities = dict(cast(dict[str, object], result["capabilities"]))
        offered_capabilities = self._offered_capabilities()
        for cap in ("tools", "resources", "prompts", "extensions"):
            if cap in offered_capabilities:
                capabilities[cap] = offered_capabilities[cap]
        legacy_extensions = {
            key: value
            for key, value in cast(dict[str, object], capabilities.get("extensions", {})).items()
            if key != TASKS_EXTENSION
        }
        if legacy_extensions:
            capabilities["extensions"] = legacy_extensions
        else:
            capabilities.pop("extensions", None)
        if self.session_store is not None:
            capabilities["logging"] = {}
        return {**result, "capabilities": capabilities}

    async def _handle_server_discover(self, call: _MethodCall) -> dict | Response:
        """Answer server/discover with the stateless capabilities."""
        logger.info("Handling server/discover request")
        return handle_server_discover(self._stateless_capabilities(), self.server_info)

    async def _handle_tools_list(self, call: _MethodCall) -> dict | Response:
        """Answer tools/list, minus the tools the filter hides from this connection."""
        logger.info("Handling tools/list request")
        return handle_tools_list(
            self.registry,
            excluded_tools=self._excluded_by_filter(call),
            cursor=_cursor_param(call.params),
            protocol_version=call.protocol_version,
            tasks_enabled=self._task_supervisor is not None and call.protocol_version in _STATELESS_PROTOCOL_VERSIONS,
        )

    def _excluded_by_filter(self, call: _MethodCall) -> Collection[str] | None:
        """Return the tool names ``tool_filter`` hides from this connection, or None without a filter."""
        return self.tool_filter(call.is_oauth_connection) if self.tool_filter else None

    async def _handle_task_call(self, call: _MethodCall) -> dict | Response:
        """Serve tasks/get, tasks/update, or tasks/cancel (routed only when tasks are enabled)."""
        return await self._handle_task_method(
            cast(_TaskSupervisor, self._task_supervisor), cast(str, call.method), call.params, call.caller
        )

    async def _handle_tools_call_method(self, call: _MethodCall) -> dict | Response:
        """Run tools/call inside its trace context and span, tracking cancellation in stateful mode."""
        logger.info("Handling tools/call request: %s", call.params.get("name"))
        tool_name = call.params.get("name") if call.params else None
        excluded = call.excluded_tools if call.excluded_tools is not None else self._excluded_by_filter(call)
        with self._tools_call_telemetry(call.params, tool_name):
            cancel_key: str | None = None
            try:
                called_tool = self.registry.get_tool(tool_name) if isinstance(tool_name, str) else None
                if called_tool is not None and tool_name not in (excluded or ()):
                    self._warn_task_support_mismatch(called_tool.name, called_tool.task_support)
                if call.protocol_version in _STATELESS_PROTOCOL_VERSIONS:
                    return await self._call_tool_stateless(call, tool_name, called_tool, excluded)
                cancel_key = self._track_cancellation(call)
                return await self._call_tool_stateful(call, tool_name, excluded, cancel_key)
            finally:
                if self._progress_tracker is not None and cancel_key is not None:
                    self._progress_tracker.clear_cancellation(cancel_key)

    @contextlib.contextmanager
    def _tools_call_telemetry(self, params: dict, tool_name: object) -> Generator[None]:
        """Enter the inbound trace context and a tools/call span; both are exited when the block ends.

        Span creation failure must not break request handling. The inbound _meta trace
        context is entered first so the span is parented by it.

        Args:
            params: Parsed tools/call params.
            tool_name: Tool name from the params, used in the span name and attributes.

        Yields:
            None, while the span is current.
        """
        trace_ctx_cm = trace_context_from_meta(
            params.get("_meta") if params else None,
            self.telemetry.enabled and self.telemetry.extract_trace_context,
            self.telemetry.extract_baggage,
        )
        trace_ctx_cm.__enter__()
        span_cm, span = self._start_tools_call_span(tool_name)
        try:
            yield
        except Exception as exc:
            if span is not None:
                with contextlib.suppress(Exception):
                    span.set_attribute("error.type", type(exc).__name__)
            raise
        finally:
            if span_cm is not None:
                with contextlib.suppress(Exception):
                    exc_info = sys.exc_info()
                    span_cm.__exit__(exc_info[0], exc_info[1], exc_info[2])
            with contextlib.suppress(Exception):
                trace_ctx_cm.__exit__(None, None, None)

    def _start_tools_call_span(self, tool_name: object) -> Spans:
        """Start the tools/call span when a tracer is available.

        Args:
            tool_name: Tool name from the params.

        Returns:
            The span context manager and the span, or (None, None) without a tracer or when creation failed.
        """
        if self._tracer is None:
            return None, None
        try:
            span_cm = self._tracer.start_as_current_span(f"mcp tools/call {tool_name}")
            span = span_cm.__enter__()
            span.set_attribute("rpc.system.name", "jsonrpc")
            span.set_attribute("rpc.method", "tools/call")
            span.set_attribute("rpc.jsonrpc.version", "2.0")
            span.set_attribute("mcp.tool.name", (tool_name or "") if isinstance(tool_name, str | int | float) else "")
        except Exception as span_exc:
            logger.warning("OTel span creation failed for tools/call: %s", span_exc)
            return None, None
        return span_cm, span

    async def _call_tool_stateless(
        self,
        call: _MethodCall,
        tool_name: object,
        called_tool: ToolDefinition | None,
        excluded: Collection[str] | None,
    ) -> dict | Response:
        """Run tools/call without a session, through the input-request flow.

        No session: the store, sampling manager and cancellation tracker are never touched.
        A stream is present only for clients that accept SSE.

        Args:
            call: The routed call.
            tool_name: Tool name from the params.
            called_tool: The registered tool, or None.
            excluded: Tool names hidden from this connection.

        Returns:
            The tool result, the CreateTaskResult, or the input_required result.
        """

        async def _call_tool(context: ToolContext, progress: object | None) -> dict[str, object]:
            return await handle_tools_call(
                self.registry,
                call.params,
                call.request,
                call.background_tasks,
                session_store=None,
                session_id=None,
                progress_callback=progress,
                sampling_manager=None,
                negotiated_version=call.protocol_version,
                tool_context=context,
                excluded_tools=excluded,
            )

        task_run = self._task_run_for(call, tool_name, called_tool, excluded)
        return await self._run_with_input_requests(
            "tools/call", call.params, call.caller, call.stream, _call_tool, task_run
        )

    def _task_run_for(
        self,
        call: _MethodCall,
        tool_name: object,
        called_tool: ToolDefinition | None,
        excluded: Collection[str] | None,
    ) -> _TaskRun | None:
        """Return the escalation state when the tool may become a task for this call, else None.

        Args:
            call: The routed call.
            tool_name: Tool name from the params.
            called_tool: The registered tool, or None.
            excluded: Tool names hidden from this connection.

        Returns:
            A `_TaskRun`, or None when tasks are off, the tool is unknown or hidden, forbids tasks,
            or the client did not declare the tasks extension.

        Raises:
            MCPError: -32021 when the tool requires tasks and the client did not declare them.
        """
        if self._task_supervisor is None or called_tool is None or tool_name in (excluded or ()):
            return None
        if called_tool.task_support == "required":
            self._require_tasks_declared(call.params)
        if called_tool.task_support == "forbidden" or not self._client_declares_tasks(call.params):
            return None
        _warn_if_tasks_anonymous(call.caller)
        return _TaskRun(supervisor=self._task_supervisor, owner=call.caller)

    def _track_cancellation(self, call: _MethodCall) -> str | None:
        """Start tracking the request for cancellation in stateful mode.

        Cancellation is keyed on (session id, typed request id); the wire token
        is client-supplied only and keeps its JSON type.

        Args:
            call: The routed call.

        Returns:
            The cancellation key, or None without a session.
        """
        if self._progress_tracker is None or call.active_session_id is None:
            return None
        cancel_key = _cancel_key(call.active_session_id, call.request_id)
        self._progress_tracker.track_request(cancel_key)
        return cancel_key

    def _message_sender(self, call: _MethodCall) -> MessageSender | None:
        """Return the sender for messages emitted during a stateful call, or None without a session.

        While the request stream is open, messages go onto it; afterwards, and when
        there is none, they go to the session queue.

        Args:
            call: The routed call.
        """
        if self.session_store is None or call.active_session_id is None:
            return None
        store = self.session_store
        sid = call.active_session_id
        stream = call.stream

        async def _send(message: dict) -> None:
            if stream is not None:
                if await stream.send(message, timeout=_STREAM_SEND_TIMEOUT):
                    return
                await stream.wait_flushed()
            await store.enqueue_message(sid, message)

        return _send

    def _progress_callback(
        self, tracker: ProgressTracker, call: _MethodCall, sender: MessageSender, cancel_key: str, session_id: str
    ) -> object:
        """Build the progress callable injected into a stateful tool call.

        Args:
            tracker: The progress tracker.
            call: The routed call.
            sender: Sender the notifications go through.
            cancel_key: Key the request is tracked under.
            session_id: The active session id.

        Returns:
            An async callable reporting progress, raising CancelledError once the request is cancelled.
        """
        meta = call.params.get("_meta")
        raw_token = meta.get("progressToken") if isinstance(meta, dict) else None
        progress_token = raw_token if _is_wire_id(raw_token) else None

        async def _report(current: int, total: int, message: str | None = None) -> None:
            if tracker.is_cancelled(cancel_key):
                raise asyncio.CancelledError(f"Request {call.request_id} cancelled")
            if progress_token is not None:
                await tracker.report_progress(
                    session_id, cast("str | int", progress_token), current, total, message, send=sender
                )

        return _report

    async def _call_tool_stateful(
        self,
        call: _MethodCall,
        tool_name: object,
        excluded: Collection[str] | None,
        cancel_key: str | None,
    ) -> dict | Response:
        """Run tools/call inside a session.

        Args:
            call: The routed call.
            tool_name: Tool name from the params.
            excluded: Tool names hidden from this connection.
            cancel_key: Key the request is tracked under, or None without a session.

        Returns:
            The tool result.
        """
        sender = self._message_sender(call)
        progress_cb: object | None = None
        if (
            self._progress_tracker is not None
            and call.active_session_id is not None
            and sender is not None
            and cancel_key is not None
        ):
            progress_cb = self._progress_callback(
                self._progress_tracker, call, sender, cancel_key, call.active_session_id
            )
        tool_context = self._build_tool_context(sender, call.active_session_id, str(tool_name), progress_cb)
        return await handle_tools_call(
            self.registry,
            call.params,
            call.request,
            call.background_tasks,
            session_store=self.session_store,
            session_id=call.active_session_id,
            progress_callback=progress_cb,
            sampling_manager=self._sampling_manager,
            negotiated_version=call.protocol_version,
            tool_context=tool_context,
            excluded_tools=excluded,
        )

    async def _subscription_session(self, call: _MethodCall) -> tuple[SessionStore, Session, str]:
        """Load the session and uri a resources/subscribe or resources/unsubscribe call names.

        Args:
            call: The routed call.

        Returns:
            The session store, the caller's session, and the uri.

        Raises:
            MCPError: -32601 without a session store; -32602 for a missing uri or unknown session.
        """
        if self.session_store is None:
            raise MCPError(-32601, f"{call.method} requires stateful mode")
        uri = call.params.get("uri") if call.params else None
        if not uri:
            raise MCPError(-32602, "Missing uri parameter")
        session = await self.session_store.get(call.active_session_id or "")
        if session is None:
            raise MCPError(-32602, "Session not found")
        return self.session_store, session, str(uri)

    async def _handle_resources_subscribe(self, call: _MethodCall) -> dict | Response:
        """Add a resource uri to the session's subscriptions."""
        logger.info("Handling resources/subscribe request")
        store, session, uri = await self._subscription_session(call)
        if len(session.subscriptions) >= _SUBSCRIPTIONS_MAX:
            raise MCPError(-32602, "Subscription limit exceeded (max 100)")
        session.subscriptions.add(uri)
        await store.update(session)
        return {}

    async def _handle_resources_unsubscribe(self, call: _MethodCall) -> dict | Response:
        """Remove a resource uri from the session's subscriptions."""
        logger.info("Handling resources/unsubscribe request")
        store, session, uri = await self._subscription_session(call)
        session.subscriptions.discard(uri)
        await store.update(session)
        return {}

    async def _handle_ping(self, call: _MethodCall) -> dict | Response:
        """Answer ping with an empty result."""
        logger.info("Handling ping request")
        return {}

    def _require_resources(self, method: str | None) -> ResourceRegistry:
        """Return the resource registry, or raise -32601 when none with resources is configured.

        Args:
            method: Method name used in the error message.

        Raises:
            MCPError: -32601 Method not found.
        """
        if self.resource_registry is None or not self.resource_registry.has_resources():
            raise MCPError(-32601, f"Method not found: {method}")
        return self.resource_registry

    def _require_prompts(self, method: str | None) -> PromptRegistry:
        """Return the prompt registry, or raise -32601 when none with prompts is configured.

        Args:
            method: Method name used in the error message.

        Raises:
            MCPError: -32601 Method not found.
        """
        if self.prompt_registry is None or not self.prompt_registry.has_prompts():
            raise MCPError(-32601, f"Method not found: {method}")
        return self.prompt_registry

    async def _handle_resources_list(self, call: _MethodCall) -> dict | Response:
        """Answer resources/list with one page of resources."""
        logger.info("Handling resources/list request")
        resources = self._require_resources(call.method).list_resources()
        page_raw, next_cursor = _paginate_or_raise(resources, _cursor_param(call.params))
        result: dict[str, object] = {"resources": [_shape_resource(r, call.protocol_version) for r in page_raw]}
        if next_cursor is not None:
            result["nextCursor"] = next_cursor
        return result

    async def _handle_resource_templates_list(self, call: _MethodCall) -> dict | Response:
        """Answer resources/templates/list with one page of templates."""
        logger.info("Handling resources/templates/list request")
        registry = self._require_resources(call.method)
        page_raw, next_cursor = _paginate_or_raise(registry.list_templates(), _cursor_param(call.params))
        result: dict[str, object] = {
            "resourceTemplates": [_shape_resource_template(t, call.protocol_version) for t in page_raw]
        }
        if next_cursor is not None:
            result["nextCursor"] = next_cursor
        return result

    async def _handle_resources_read(self, call: _MethodCall) -> dict | Response:
        """Answer resources/read with the contents of the requested uri."""
        logger.info("Handling resources/read request")
        registry = self._require_resources(call.method)
        uri = call.params.get("uri", "") if call.params else ""
        contents = await registry.read_resource(str(uri), request=call.request)
        return {
            "contents": [
                {
                    "uri": contents.uri,
                    "mimeType": contents.mime_type,
                    "text": contents.text,
                    "blob": contents.blob,
                }
            ]
        }

    async def _handle_prompts_list(self, call: _MethodCall) -> dict | Response:
        """Answer prompts/list with one page of prompts."""
        logger.info("Handling prompts/list request")
        registry = self._require_prompts(call.method)
        page_raw, next_cursor = _paginate_or_raise(registry.get_raw_prompts(), _cursor_param(call.params))
        result: dict[str, object] = {"prompts": [registry.shape_prompt(p, call.protocol_version) for p in page_raw]}
        if next_cursor is not None:
            result["nextCursor"] = next_cursor
        return result

    async def _handle_prompts_get(self, call: _MethodCall) -> dict | Response:
        """Answer prompts/get; stateless versions run it through the input-request flow."""
        logger.info("Handling prompts/get request")
        registry = self._require_prompts(call.method)
        prompt_name = call.params.get("name", "") if call.params else ""
        prompt_arguments = call.params.get("arguments", {}) if call.params else {}
        prompt_args = dict(prompt_arguments) if isinstance(prompt_arguments, dict) else {}
        if call.protocol_version in _STATELESS_PROTOCOL_VERSIONS:

            async def _get_prompt(context: ToolContext, _progress: object | None) -> dict[str, object]:
                return {"messages": await registry.get_prompt(str(prompt_name), prompt_args, context=context)}

            return await self._run_with_input_requests("prompts/get", call.params, call.caller, None, _get_prompt)
        return {"messages": await registry.get_prompt(str(prompt_name), prompt_args)}

    async def _handle_logging_set_level(self, call: _MethodCall) -> dict | Response:
        """Set the session's log level (stateful mode only)."""
        logger.info("Handling logging/setLevel request")
        if self._logging_handler is None:
            raise MCPError(
                code=-32601,
                message="logging/setLevel requires stateful mode",
            )
        level = call.params.get("level") if call.params else None
        if not level or not isinstance(level, str):
            raise MCPError(
                code=-32602,
                message="Missing required parameter: level",
            )
        self._logging_handler.set_level(call.active_session_id or "", level)
        return {}

    async def _handle_completion_complete(self, call: _MethodCall) -> dict | Response:
        """Answer completion/complete through the configured completion handler, capping values at 100."""
        logger.info("Handling completion/complete request")
        if self.completion_handler is None:
            raise MCPError(
                code=-32601,
                message="completion/complete not supported",
            )
        ref = call.params.get("ref", {}) if call.params else {}
        argument = call.params.get("argument", {}) if call.params else {}
        completion_result = await self.completion_handler(ref, argument)
        completion_dict: dict[str, object] = {}
        if isinstance(completion_result, dict):
            for k, v in completion_result.items():
                completion_dict[str(k)] = v
        raw_values = completion_dict.get("values")
        if isinstance(raw_values, list):
            completion_dict["values"] = raw_values[:100]
        return {"completion": completion_dict}

    def _wants_sse(self, request: Request) -> bool:
        """Return True when the response should be SSE-framed.

        True when Accept includes text/event-stream AND a session_store is configured.
        """
        return "text/event-stream" in request.headers.get("Accept", "") and self.session_store is not None

    def _sse_headers(self, session_id_to_return: str | None) -> dict[str, str]:
        """Build SSE response headers, including Mcp-Session-Id when present."""
        headers: dict[str, str] = {"Cache-Control": "no-cache"}
        if session_id_to_return:
            headers["Mcp-Session-Id"] = session_id_to_return
            logger.info(
                "Including Mcp-Session-Id header in SSE response: %s",
                session_id_to_return,
            )
        return headers

    def _response_text(self, response: Response) -> str:
        """Decode a Response body to text for use in an SSE data frame."""
        raw_body = response.body
        return bytes(raw_body).decode() if isinstance(raw_body, memoryview) else raw_body.decode()

    def _hold_task(self, task: asyncio.Task[object]) -> None:
        """Keep a strong reference to a task until it finishes.

        Args:
            task: The asyncio task to hold.
        """
        self._running_calls.add(task)
        task.add_done_callback(self._running_calls.discard)

    def _stream_tools_call(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        method_params: dict,
        request_id: object,
        is_oauth_connection: bool,
        active_session_id: str | None,
        session_id_to_return: str | None,
        protocol_version: str,
    ) -> StreamingResponse:
        """Run tools/call as a task and stream its messages and final response.

        Messages the tool emits arrive as SSE frames on this POST's own stream,
        followed by exactly one response frame (none when the call is
        cancelled), after which the stream closes. If the client disconnects
        the tool keeps running: later messages go to the session queue and a
        final response that cannot be delivered is logged.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks, run after the stream ends.
            method_params: Parsed params of the tools/call request.
            request_id: JSON-RPC request ID.
            is_oauth_connection: True when connection uses Bearer token auth.
            active_session_id: Current session ID.
            session_id_to_return: Session ID for the response header, or None.
            protocol_version: Negotiated MCP protocol version string.

        Returns:
            StreamingResponse with text/event-stream media type.
        """
        stream = _RequestStream()
        call = _MethodCall(
            "tools/call",
            method_params,
            request_id,
            request,
            background_tasks,
            is_oauth_connection,
            active_session_id,
            protocol_version,
            stream,
        )
        self._hold_task(asyncio.ensure_future(self._run_streamed_tools_call(call, stream)))

        def _close() -> None:
            stream.close()
            flush = stream.flush = asyncio.ensure_future(self._flush_leftovers(stream, active_session_id, request_id))
            self._hold_task(flush)

        return _CleanupStreamingResponse(stream.frames(), _close, self._sse_headers(session_id_to_return))

    async def _run_streamed_tools_call(self, call: _MethodCall, stream: _RequestStream) -> None:
        """Run the call, put its final response on the stream, and close the stream.

        Args:
            call: The tools/call routed call.
            stream: The request stream the final frame goes onto.
        """
        final = await self._streamed_final_message(call, stream)
        if final is not None and not await stream.send(final):
            logger.warning("Client disconnected; response for request %.80r dropped before delivery", call.request_id)
        await stream.send(None)

    async def _streamed_final_message(self, call: _MethodCall, stream: _RequestStream) -> dict | None:
        """Dispatch the call and build the final JSON-RPC message.

        Args:
            call: The tools/call routed call.
            stream: The request stream; closed here when a server-side cancellation propagates.

        Returns:
            The result or error message, or None when the call was cancelled by the client.
        """
        request_id = call.request_id
        try:
            dispatched = await self._dispatch_method(
                "tools/call",
                call.params,
                request_id,
                call.request,
                call.background_tasks,
                call.is_oauth_connection,
                call.active_session_id,
                call.protocol_version,
                stream,
            )
            if isinstance(dispatched, Response):
                return json.loads(self._response_text(dispatched))
            return {"jsonrpc": "2.0", "id": request_id, "result": dispatched}
        except MCPError as e:
            logger.warning("MCP protocol error: %s (code: %s)", e.message, e.code)
            return _error_frame(request_id, e.code, e.message, e.data)
        except asyncio.CancelledError:
            logger.info("tools/call %.80r cancelled; closing stream without a response", request_id)
            current = asyncio.current_task()
            if current is not None and current.cancelling() > 0:
                await stream.send(None)
                raise
            return None
        except Exception as e:
            logger.error("Internal error: %s", e, exc_info=True)
            return _error_frame(request_id, -32603, "Internal error")

    async def _flush_leftovers(self, stream: _RequestStream, active_session_id: str | None, request_id: object) -> None:
        """Move messages left on a closed request stream to the session queue.

        Messages with a "method" only exist when a session sender is set,
        so a session id and store are present whenever one is queued.

        Args:
            stream: The closed request stream.
            active_session_id: Current session ID, or None.
            request_id: JSON-RPC request ID, for log messages.
        """
        for leftover in stream.drain():
            if "method" not in leftover:
                logger.warning("Client disconnected; response for request %.80r dropped before delivery", request_id)
                continue
            try:
                if active_session_id is None or self.session_store is None:
                    raise RuntimeError("no session to receive undelivered message")
                await self.session_store.enqueue_message(active_session_id, leftover)
            except Exception:
                logger.error(
                    "Failed to move undelivered message to the session queue for request %s",
                    request_id,
                    exc_info=True,
                )

    def _format_response(
        self,
        result: dict,
        request_id: object,
        request: Request,
        session_id_to_return: str | None,
    ) -> JSONResponse | StreamingResponse:
        """Wrap result dict in JSON-RPC envelope, select transport format.

        SSE when Accept contains text/event-stream AND session_store is not None.
        Adds Mcp-Session-Id header when session_id_to_return is not None.
        Paginated list methods stream the same single authoritative frame as
        every other method: the already-paginated page plus nextCursor (when
        present), never one frame per item.

        Args:
            result: Result dict to wrap in JSON-RPC response envelope.
            request_id: JSON-RPC request ID for the response envelope.
            request: FastAPI Request object for reading Accept header.
            session_id_to_return: Session ID to include in response header, or None.

        Returns:
            StreamingResponse for SSE clients, JSONResponse otherwise.
        """
        response = json_rpc_response(request_id, result)

        if self._wants_sse(request):
            sse_headers = self._sse_headers(session_id_to_return)
            result_body = self._response_text(response)

            async def _single_event() -> AsyncGenerator[str]:
                yield f"data: {result_body}\n\n"

            return StreamingResponse(
                _single_event(),
                media_type="text/event-stream",
                headers=sse_headers,
            )

        if session_id_to_return:
            response.headers["Mcp-Session-Id"] = session_id_to_return
            logger.info(
                "Including Mcp-Session-Id header in response: %s",
                session_id_to_return,
            )

        return response

    async def _stateless_call_outcome(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        params: dict,
        request_id: object,
        is_oauth_connection: bool,
        protocol_version: str,
        stream: _RequestStream | None,
        excluded_tools: Collection[str] | None,
        caller: str | None,
    ) -> Response:
        """Run a stateless tools/call and return its final JSON-RPC response.

        Missing client capability (-32021) maps to HTTP 400; every other
        JSON-RPC error stays HTTP 200. Cancellation propagates.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks for async operations.
            params: Validated tools/call params.
            request_id: JSON-RPC request ID.
            is_oauth_connection: True when the connection uses Bearer auth.
            protocol_version: Requested stateless protocol version.
            stream: This POST's SSE stream, or None for JSON-only clients.
            excluded_tools: Tool names ``tool_filter`` hid for this request.
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            The stamped result or error as a JSON response.
        """
        try:
            dispatched = await self._dispatch_method(
                "tools/call",
                params,
                request_id,
                request,
                background_tasks,
                is_oauth_connection,
                None,
                protocol_version,
                stream,
                excluded_tools,
                caller,
            )
        except MCPError as e:
            logger.warning("MCP protocol error: %s (code: %s)", e.message, e.code)
            status = 400 if e.code == _MISSING_REQUIRED_CLIENT_CAPABILITY else 200
            return json_rpc_error(request_id, e.code, e.message, e.data, status_code=status)
        except Exception as e:
            logger.error("Internal error: %s", e, exc_info=True)
            return json_rpc_error(request_id, -32603, "Internal error")
        if isinstance(dispatched, Response):
            return dispatched
        return json_rpc_response(request_id, self._stamp_stateless_result("tools/call", dispatched))

    async def _serve_stateless_tools_call(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        params: dict,
        request_id: object,
        is_oauth_connection: bool,
        protocol_version: str,
        excluded_tools: Collection[str] | None,
        caller: str | None,
    ) -> Response:
        """Serve a stateless tools/call as JSON or SSE.

        JSON-only clients run the call inline. Clients that accept SSE run it
        as a task: the first notification commits the response to SSE (HTTP
        200); a call that finishes before any notification gets a plain JSON
        response with its mapped status. If the client disconnects after the
        response commits to SSE and before the final frame, the task is
        cancelled and nothing is flushed. A disconnect before the first
        notification is not observed; the call runs to completion and its
        result is discarded.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks for async operations.
            params: Validated tools/call params.
            request_id: JSON-RPC request ID.
            is_oauth_connection: True when the connection uses Bearer auth.
            protocol_version: Requested stateless protocol version.
            excluded_tools: Tool names ``tool_filter`` hid for this request.
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            A JSONResponse, or a StreamingResponse once a notification exists.
        """
        if "text/event-stream" not in request.headers.get("Accept", ""):
            return await self._stateless_call_outcome(
                request,
                background_tasks,
                params,
                request_id,
                is_oauth_connection,
                protocol_version,
                None,
                excluded_tools,
                caller,
            )

        stream = _CommitStream()

        async def _call() -> Response:
            outcome = await self._stateless_call_outcome(
                request,
                background_tasks,
                params,
                request_id,
                is_oauth_connection,
                protocol_version,
                stream,
                excluded_tools,
                caller,
            )
            if stream.committed:
                if not await stream.send(json.loads(self._response_text(outcome))):
                    logger.warning(
                        "Client disconnected; response for request %.80r dropped before delivery", request_id
                    )
                await stream.send(None)
            return outcome

        task = asyncio.ensure_future(_call())
        self._hold_task(task)

        committed = asyncio.ensure_future(stream.first_message.wait())
        try:
            await asyncio.wait({task, committed}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            task.cancel()
            raise
        finally:
            committed.cancel()
        if not stream.committed:
            return task.result()

        def _close() -> None:
            stream.close()
            if not task.done():
                task.cancel()

        return _CleanupStreamingResponse(stream.frames(), _close, self._sse_headers(None))

    async def _serve_subscriptions_listen(
        self,
        request: Request,
        params: dict,
        request_id: object,
        caller: str | None,
    ) -> Response:
        """Serve a stateless subscriptions/listen request as a long-lived SSE stream.

        Persists an internal listen session, acknowledges the honored
        subscriptions, then relays matching notifications from that session's
        queue until the server shuts down, the client disconnects, or the
        session expires.

        When the tasks extension is enabled, ``notifications.taskIds`` opts in
        to ``notifications/tasks`` for the listed tasks: the ack echoes the
        agreed ids (owned, unexpired; others are silently omitted), a current
        state notification follows per agreed task, then one per status change.
        Task notifications travel an in-process per-stream feed, not the session
        store, so they are per-process: a worker pushes the changes it writes and, for tasks
        it runs, the remote cancels and answers its watcher picks up (within about 1 s).
        Delivery is best-effort. A full feed sheds
        its oldest non-terminal notification to make room, so a terminal status is
        never lost; only when every queued notification is terminal is a new
        non-terminal one dropped.

        Args:
            request: FastAPI Request object.
            params: Parsed params from the body.
            request_id: JSON-RPC request ID, echoed as the subscription ID.
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            A JSON-RPC error response for invalid requests, otherwise the SSE stream.
        """
        if self.session_store is None:
            raise MCPError(-32601, "Method not found: subscriptions/listen")
        store = self.session_store
        rejection = self._listen_rejection(request, params, request_id)
        if rejection is not None:
            return rejection
        state = self._listen_state(store, params, request_id, caller)

        if (
            self.stateless.max_listen_streams_per_caller is not None
            and self.open_listen_streams.get(caller, 0) >= self.stateless.max_listen_streams_per_caller
        ):
            return json_rpc_error(request_id, -32000, "Too many open subscriptions/listen streams", status_code=429)
        # Reserve the slot before the first await so concurrent opens cannot overshoot the cap.
        self.open_listen_streams[caller] = self.open_listen_streams.get(caller, 0) + 1
        # Register before the first await so no change made while ownership is being read is missed.
        for task_id in state.requested_task_ids:
            self.task_feeds.setdefault(task_id, []).append(state.task_feed)
        try:
            await self._open_listen_session(state, request, params)
        except MCPError as e:
            await self._abort_listen(state)
            logger.warning("MCP protocol error: %s (code: %s)", e.message, e.code)
            return json_rpc_error(request_id, e.code, e.message, e.data)
        except BaseException:
            await self._abort_listen(state)
            raise
        logger.debug("Opened listen stream")
        if state.agreed_task_ids:
            state.honored["taskIds"] = list(state.agreed_task_ids)

        def _close() -> None:
            # If the response is never invoked, the slot and session leak; the store TTL bounds the session.
            self._unregister_listen_feed(state)
            self._release_listen_slot(caller)
            self._hold_task(asyncio.ensure_future(_discard_listen_session(store, state.listen_id)))

        return _CleanupStreamingResponse(self._listen_frames(state), _close, self._sse_headers(None))

    def _listen_rejection(self, request: Request, params: dict, request_id: object) -> Response | None:
        """Validate a subscriptions/listen request, in the order the protocol defines.

        Args:
            request: FastAPI Request object.
            params: Parsed params from the body.
            request_id: JSON-RPC request ID.

        Returns:
            The JSON-RPC error response for the first problem found, or None when valid.
        """
        if not _is_wire_id(request_id):
            return json_rpc_error(None, -32600, "Invalid request: id must be a string or integer", status_code=400)
        notifications = params.get("notifications")
        if not isinstance(notifications, dict):
            return json_rpc_error(request_id, -32602, "Invalid params: notifications must be an object")
        rejection = _listen_notifications_rejection(request_id, notifications)
        if rejection is None:
            rejection = self._listen_task_ids_rejection(params, request_id, notifications)
        if rejection is None and "text/event-stream" not in request.headers.get("Accept", ""):
            rejection = json_rpc_error(
                request_id, -32600, "subscriptions/listen requires Accept: text/event-stream", status_code=400
            )
        return rejection

    def _listen_task_ids_rejection(self, params: dict, request_id: object, notifications: dict) -> Response | None:
        """Validate ``notifications.taskIds``, which only applies when the tasks extension is enabled.

        Args:
            params: Parsed params from the body.
            request_id: JSON-RPC request ID.
            notifications: The validated ``notifications`` object.

        Returns:
            The JSON-RPC error response for the first problem found, or None when valid or not applicable.
        """
        if self._task_supervisor is None or "taskIds" not in notifications:
            return None
        try:
            self._require_tasks_declared(params)
        except MCPError as e:
            return json_rpc_error(request_id, e.code, e.message, e.data, status_code=400)
        raw_task_ids = notifications["taskIds"]
        if not isinstance(raw_task_ids, list) or not all(isinstance(task_id, str) for task_id in raw_task_ids):
            return json_rpc_error(request_id, -32602, "Invalid params: taskIds must be an array of strings")
        if len(raw_task_ids) > _SUBSCRIPTIONS_MAX:
            return json_rpc_error(request_id, -32602, f"Subscription limit exceeded (max {_SUBSCRIPTIONS_MAX})")
        return None

    def _listen_state(self, store: SessionStore, params: dict, request_id: object, caller: str | None) -> _ListenState:
        """Work out what a validated subscriptions/listen request will be delivered.

        Only offered features are honored; the ack reports exactly what will be delivered.

        Args:
            store: The session store.
            params: Validated params from the body.
            request_id: JSON-RPC request ID.
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            The state of the new stream, before its session exists.
        """
        notifications = params["notifications"]
        honored: dict[str, object] = {key: True for key in _LISTEN_LIST_CHANGED_KEYS if notifications.get(key) is True}
        uris = notifications.get("resourceSubscriptions")
        requested_task_ids: list[str] = []
        if self._task_supervisor is not None and "taskIds" in notifications:
            requested_task_ids = list(dict.fromkeys(notifications["taskIds"]))
        features = self._stateless_features()
        for key, list_method in _LISTEN_LIST_CHANGED_KEYS.items():
            if list_method.split("/")[1] not in features:
                honored.pop(key, None)
        if "resources" in features and uris:
            honored["resourceSubscriptions"] = list(uris)
        return _ListenState(
            store=store,
            request_id=request_id,
            caller=caller,
            honored=honored,
            watched_uris=frozenset(cast(list[str], honored.get("resourceSubscriptions", ()))),
            wanted_methods={_LISTEN_LIST_CHANGED_KEYS[key] for key in honored if key in _LISTEN_LIST_CHANGED_KEYS},
            requested_task_ids=requested_task_ids,
        )

    async def _open_listen_session(self, state: _ListenState, request: Request, params: dict) -> None:
        """Persist the internal listen session and agree the task ids the stream follows.

        Args:
            state: The stream state; ``created_id``, ``listen_id`` and the task feed are filled in.
            request: FastAPI Request object.
            params: Validated params from the body.
        """
        meta = params["_meta"]
        client_info = meta.get(f"{_META_PREFIX}clientInfo")
        listen_session = await state.store.create(
            protocol_version=request.headers["MCP-Protocol-Version"].strip(),
            client_info=client_info if isinstance(client_info, dict) else {},
            capabilities=meta[_META_CLIENT_CAPABILITIES],
        )
        state.created_id = listen_session.session_id
        listen_session.owner = state.caller
        listen_session.subscriptions = set(state.watched_uris)
        await state.store.update(listen_session)
        owned_records = await self._owned_task_records(state)
        # No await from here to the first yield: agreement, purging and snapshots are atomic.
        state.agreed_task_ids.extend(owned_records)
        for task_id in state.requested_task_ids:
            if task_id not in owned_records:
                self._unregister_task_feed(task_id, state.task_feed)
        self._snapshot_task_feed(state, owned_records)
        state.listen_id = listen_session.session_id

    async def _owned_task_records(self, state: _ListenState) -> dict[str, TaskRecord]:
        """Read the requested tasks the caller owns; unknown, expired, and foreign ones are left out.

        Args:
            state: The stream state.

        Returns:
            The owned, unexpired records by task id.
        """
        owned_records: dict[str, TaskRecord] = {}
        for task_id in state.requested_task_ids:
            try:
                owned_records[task_id] = await self._task_supervisor_ref().get(task_id, state.caller)
            except MCPError:
                continue
        return owned_records

    def _snapshot_task_feed(self, state: _ListenState, owned_records: dict[str, TaskRecord]) -> None:
        """Purge changes queued for tasks that were not agreed and queue a snapshot for each agreed task.

        Args:
            state: The stream state.
            owned_records: The agreed records by task id.
        """
        feed = state.task_feed
        feed[:] = [m for m in feed if m["params"]["taskId"] in owned_records]
        # A change queued during the reads is at least as new as the snapshot, so it replaces it.
        changed = {m["params"]["taskId"] for m in feed}
        for task_id, record in owned_records.items():
            if task_id in changed:
                continue
            snapshot = self._task_notification(record)
            if snapshot is not None:
                self._push_to_feed(feed, snapshot, task_id)

    def _unregister_task_feed(self, task_id: str, task_feed: list[dict]) -> None:
        """Remove a stream's feed from the feeds listening to a task.

        Args:
            task_id: Task the feed listened to.
            task_feed: The stream's feed.
        """
        feeds = self.task_feeds.get(task_id)
        if feeds is None:
            return
        # Identity, not equality: idle feeds on the same task compare equal.
        feeds[:] = [feed for feed in feeds if feed is not task_feed]
        if not feeds:
            del self.task_feeds[task_id]

    def _unregister_listen_feed(self, state: _ListenState) -> None:
        """Remove a stream's feed from every task it requested."""
        for task_id in state.requested_task_ids:
            self._unregister_task_feed(task_id, state.task_feed)

    def _release_listen_slot(self, caller: str | None) -> None:
        """Give back the open-stream slot a listen stream reserved for its caller."""
        remaining = self.open_listen_streams[caller] - 1
        if remaining > 0:
            self.open_listen_streams[caller] = remaining
        else:
            self.open_listen_streams.pop(caller, None)

    async def _abort_listen(self, state: _ListenState) -> None:
        """Undo the registration of a listen stream that failed to open."""
        self._unregister_listen_feed(state)
        self._release_listen_slot(state.caller)
        if state.created_id is not None:
            await _discard_listen_session(state.store, state.created_id)

    async def _listen_frames(self, state: _ListenState) -> AsyncGenerator[str]:
        """Generate the SSE frames of a listen stream: the ack, relayed notifications, and keepalives.

        Args:
            state: The stream state, with its session created.

        Yields:
            SSE data frames and keepalive comments.
        """
        request_id = state.request_id
        yield state.frame(
            state.with_subscription_id(
                {"jsonrpc": "2.0", "method": _LISTEN_ACK_METHOD, "params": {"notifications": state.honored}}
            )
        )
        last_keepalive = time.monotonic()
        refresh_seconds = _listen_refresh_seconds(state.store)
        try:
            while self.shutdown_event is None or not self.shutdown_event.is_set():
                pending_tasks = state.task_feed[:]
                del state.task_feed[:]
                for frame in state.frames_for(pending_tasks):
                    yield frame
                for frame in state.frames_for(await state.store.dequeue_messages(state.listen_id)):
                    yield frame
                if time.monotonic() - last_keepalive >= refresh_seconds:
                    last_keepalive = time.monotonic()
                    if await state.store.get(state.listen_id) is None:
                        break
                    yield ": keepalive\n\n"
                await asyncio.sleep(_LISTEN_POLL_SECONDS)
        except MCPError as e:
            logger.warning("Listen stream ended by store error: %s (code: %s)", e.message, e.code)
            yield state.frame({"jsonrpc": "2.0", "id": request_id, "error": {"code": e.code, "message": e.message}})
            return
        yield state.frame(
            {
                "jsonrpc": "2.0",
                "id": request_id,
                "result": {"resultType": "complete", "_meta": {_META_SUBSCRIPTION_ID: request_id}},
            }
        )

    async def _handle_stateless(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        body: dict,
        method: str | None,
        request_id: object,
        params: dict,
        is_oauth_connection: bool,
        caller: str | None,
    ) -> Response:
        """Serve one stateless (2026-07-28 and later) request.

        Never returns Mcp-Session-Id. Only subscriptions/listen touches the
        session store, creating an internal session for the life of its
        stream. Validation failures are HTTP 400; a method outside the
        routable set is HTTP 404 with -32601.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks for async operations.
            body: Parsed JSON-RPC body.
            method: JSON-RPC method, or None for a client reply.
            request_id: JSON-RPC request ID, echoed in every error.
            params: Parsed params from the body.
            is_oauth_connection: True when the connection uses Bearer auth.
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            The 202 accepted response for replies and notifications, a JSON-RPC
            error response, or the stamped result in the negotiated transport.
        """
        if method is None or "id" not in body:
            return self._accepted_response()

        excluded = self._stateless_excluded(method, is_oauth_connection)
        rejection = _stateless_rejection(
            request.headers, method, params, self.registry, excluded, tasks_enabled=self._task_supervisor is not None
        )
        if rejection is not None:
            code, message, data = rejection
            logger.warning("Rejected stateless request: %s (code: %s)", message, code)
            return json_rpc_error(request_id, code, message, data, status_code=400)

        logger.info("Processing stateless method: %s (id: %.80r)", method, request_id)
        routable = method in self._stateless_routable_methods()
        self._count_stateless_request(method, routable)
        if not routable:
            return json_rpc_error(request_id, -32601, f"Method not found: {method}", status_code=404)

        stateless_version = request.headers["MCP-Protocol-Version"].strip()
        if method == "subscriptions/listen":
            return await self._serve_subscriptions_listen(request, params, request_id, caller)
        if method == "tools/call":
            return await self._serve_stateless_tools_call(
                request, background_tasks, params, request_id, is_oauth_connection, stateless_version, excluded, caller
            )
        return await self._dispatch_stateless(
            request, background_tasks, method, request_id, params, is_oauth_connection, stateless_version, caller
        )

    def _stateless_excluded(self, method: str, is_oauth_connection: bool) -> Collection[str] | None:
        """Resolve ``tool_filter`` once for a stateless tools/call.

        Args:
            method: JSON-RPC method of the request.
            is_oauth_connection: True when the connection uses Bearer auth.

        Returns:
            A frozenset (which keeps "no exclusions" distinct from "not resolved"), or None when
            the method is not tools/call or there is no filter.
        """
        if self.tool_filter and method == "tools/call":
            return frozenset(self.tool_filter(is_oauth_connection) or ())
        return None

    def _count_stateless_request(self, method: str, routable: bool) -> None:
        """Count a stateless request on the request counter, when there is one.

        Args:
            method: JSON-RPC method of the request.
            routable: Whether the method is routable; unroutable names are counted as "unknown".
        """
        if self._request_counter is not None:
            with contextlib.suppress(Exception):  # Meter failure must not break request handling
                # Unroutable names are client-chosen; a fixed label keeps metric cardinality bounded.
                self._request_counter.add(1, {"rpc.method": method if routable else "unknown"})

    async def _dispatch_stateless(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        method: str,
        request_id: object,
        params: dict,
        is_oauth_connection: bool,
        stateless_version: str,
        caller: str | None,
    ) -> Response:
        """Dispatch a stateless method other than tools/call and subscriptions/listen.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks for async operations.
            method: JSON-RPC method.
            request_id: JSON-RPC request ID.
            params: Parsed params from the body.
            is_oauth_connection: True when the connection uses Bearer auth.
            stateless_version: The request's stateless protocol version.
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            The stamped result in the negotiated transport, or a JSON-RPC error response.
        """
        try:
            dispatch_result = await self._dispatch_method(
                method,
                params,
                request_id,
                request,
                background_tasks,
                is_oauth_connection,
                None,
                stateless_version,
                caller=caller,
            )
        except MCPError as e:
            if e.code != _MISSING_REQUIRED_CLIENT_CAPABILITY:
                raise
            logger.warning("MCP protocol error: %s (code: %s)", e.message, e.code)
            return json_rpc_error(request_id, e.code, e.message, e.data, status_code=400)
        if isinstance(dispatch_result, Response):
            return dispatch_result
        return self._format_response(self._stamp_stateless_result(method, dispatch_result), request_id, request, None)

    def _validate_protocol_version(
        self,
        protocol_version: str | None,
    ) -> str:
        """Normalise and negotiate the MCP-Protocol-Version header value.

        Defaults a missing header to "2025-03-26" for backward compatibility,
        then clamps the requested version to the highest supported version at
        or below it via `_negotiate_protocol_version`.

        Args:
            protocol_version: Raw header value, or None when header is absent.

        Returns:
            The negotiated (possibly clamped) protocol version string.

        Raises:
            MCPError: If the requested version is below all supported versions.
        """
        logger.debug("MCP-Protocol-Version header: %s", protocol_version)
        if not protocol_version:
            logger.info("Missing MCP-Protocol-Version header, assuming 2025-03-26 for backwards compatibility")
            protocol_version = "2025-03-26"
        negotiated = _negotiate_protocol_version(protocol_version)
        if negotiated != protocol_version:
            logger.info(
                "Negotiated protocol version %s clamped from requested %s",
                negotiated,
                protocol_version,
            )
        return negotiated

    async def handle_mcp_request(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
    ) -> Response:
        """
        Handle MCP JSON-RPC request.

        Processes MCP JSON-RPC requests with protocol version validation,
        method routing, and comprehensive error handling. Supports the
        following MCP methods:

        - initialize: Return server capabilities and protocol version
        - notifications/initialized: Post-initialization notification
        - tools/list: Return available tools from registry
        - tools/call: Execute tool with arguments
        - ping: Health check

        Requests naming protocol version 2026-07-28 or later are served
        statelessly (see Stateless Requests below) and support server/discover,
        tools/list, tools/call, and the resources, prompts, and completion
        methods the server has configured.

        Args:
            request: FastAPI Request object containing headers and body
            background_tasks: FastAPI BackgroundTasks injected into tool handlers
                that declare a BackgroundTasks parameter.

        Returns:
            A Response: a JSONResponse with the JSON-RPC result or error, a
            StreamingResponse (text/event-stream) when the client sends
            ``Accept: text/event-stream``, or an empty 202 Response for a
            client reply, a notification, or a cancelled call. Success
            responses return HTTP 200 with result field. Protocol errors,
            including an unclampable protocol version, return HTTP 200 with
            error field (JSON-RPC convention).

        Status Codes:
            - 200: Successful JSON-RPC response or JSON-RPC error (including
              unsupported protocol version, -32602), as JSON or an SSE stream
            - 202: Accepted, empty body: a client JSON-RPC response or a
              notification (a message with a method and no id), or a
              JSON-mode call cancelled via notifications/cancelled
            - 400: Invalid request (missing session ID when required)
            - 401: Authentication required or identity not found
            - 404: Session terminated, expired, or unknown (stateful mode)
            - 500: Internal server error (session creation failures)

        Stateless Requests (2026-07-28 and later):
            - Classified after the body is parsed: a date-shaped version at or
              above 2026-07-28 in MCP-Protocol-Version (else
              params._meta["io.modelcontextprotocol/protocolVersion"]), or a
              non-date version when that _meta key is present
            - No session is read or created and Mcp-Session-Id is ignored and
              never returned
            - Every failure below is HTTP 400 and echoes the request id, in
              this order: missing MCP-Protocol-Version (-32020); missing or
              malformed params._meta, protocolVersion, or clientCapabilities
              (-32602); header differs from _meta version (-32020);
              unsupported version (-32022, data supported/requested);
              missing or different Mcp-Method (-32020); missing or different
              Mcp-Name for tools/call, prompts/get, resources/read, and (with
              the tasks extension enabled) tasks/get, tasks/update,
              tasks/cancel (-32020);
              Mcp-Param-* disagreeing with x-mcp-header arguments (-32020);
              invalid _meta logLevel (-32602)
            - A method outside the routable set (initialize, ping,
              logging/setLevel, subscriptions, unconfigured features) is
              HTTP 404 with -32601; notifications are 202
            - Results carry resultType, and cacheable ones ttlMs and cacheScope
            - GET and DELETE with such a version header are HTTP 405 with
              ``Allow: POST``

        Authentication:
            - Requires X-API-Key or Authorization: Bearer token
            - Unauthenticated requests return 401 with WWW-Authenticate header
            - Missing identity (oauth_client_id/connection_id) returns 401
            - This enables OAuth flow discovery per MCP spec

        Session Validation (when session callbacks provided):
            - OAuth connections require session management
            - "initialize" method creates new session and returns Mcp-Session-Id header
            - Other methods require Mcp-Session-Id header with valid session
            - Returns 404 Not Found when the session is terminated, expired, or unknown
            - API key connections remain stateless (no session requirement)

        Protocol Version Validation:
            - MCP-Protocol-Version header is negotiated on every request
            - Missing header defaults to "2025-03-26" for backward compatibility
            - The requested version is clamped to the highest version in the
              supported whitelist ("2025-11-25", "2025-06-18", "2025-03-26")
              that is less than or equal to the requested version
            - A requested version below all supported versions cannot be
              clamped and returns JSON-RPC error -32602 naming the version
            - For `session_store`-backed stateful sessions, methods after
              "initialize" use the protocol version stored on the session at
              initialize time rather than re-negotiating from the header on
              every request, preventing a session from silently downgrading
              if a later request omits or lowers the header. Stateless
              connections, and callback-based (`session_getter`/
              `session_creator`) sessions, always use the header-derived
              version (see `_resolve_session` docstring for why the latter
              is not yet covered).

        Error Handling:
            - MCPError: Returns JSON-RPC error response with error code
            - ToolError: Returns tool result with isError: true
            - Exception: Returns JSON-RPC error -32603 (Internal error)
            - Invalid JSON-RPC: Returns error -32600 (Invalid Request)
            - Method not found: Returns error -32601

        Example Requests:
            >>> # Initialize request
            >>> POST /mcp
            >>> Headers: {"MCP-Protocol-Version": "2025-06-18"}
            >>> Body: {
            ...     "jsonrpc": "2.0",
            ...     "id": 1,
            ...     "method": "initialize",
            ...     "params": {"protocolVersion": "2025-06-18"}
            ... }
            >>>
            >>> # Tools list request
            >>> POST /mcp
            >>> Headers: {"MCP-Protocol-Version": "2025-06-18"}
            >>> Body: {
            ...     "jsonrpc": "2.0",
            ...     "id": 2,
            ...     "method": "tools/list"
            ... }
            >>>
            >>> # Tool call request
            >>> POST /mcp
            >>> Headers: {"MCP-Protocol-Version": "2025-06-18"}
            >>> Body: {
            ...     "jsonrpc": "2.0",
            ...     "id": 3,
            ...     "method": "tools/call",
            ...     "params": {"name": "hello", "arguments": {"name": "World"}}
            ... }
        """
        state = _PostState()
        try:
            return await self._process_post(request, background_tasks, state)
        except ValueError as e:
            # ValueError should not occur here since we already parsed the body
            # This catch is for any other unexpected ValueError
            logger.error("Unexpected ValueError: %s", e, exc_info=True)
            return json_rpc_error(request_id=state.request_id, code=-32603, message="Internal error")
        except asyncio.CancelledError:
            # A cancelled call gets no JSON-RPC reply; a real server-task cancellation propagates.
            current = asyncio.current_task()
            if current is not None and current.cancelling() > 0:
                raise
            logger.info("Request cancelled; returning no response")
            return self._accepted_response()
        except ClientDisconnect:
            # Client disconnected before request completed - normal behavior
            logger.info("Client disconnected during request processing")
            return JSONResponse(status_code=499, content={})
        except MCPError as e:
            # Protocol-level errors return JSON-RPC error response
            logger.warning("MCP protocol error: %s (code: %s)", e.message, e.code)
            return json_rpc_error(request_id=state.request_id, code=e.code, message=e.message, data=e.data)
        except Exception as e:
            # Unexpected errors return Internal error
            logger.error("Internal error: %s", e, exc_info=True)
            return json_rpc_error(request_id=state.request_id, code=-32603, message="Internal error")

    async def _process_post(self, request: Request, background_tasks: BackgroundTasks, state: "_PostState") -> Response:
        """Authenticate and parse a POST, then route it to the stateless or the session-based flow.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks injected into tool handlers.
            state: Receives the parsed body for the caller's error responses.

        Returns:
            The response for the request.
        """
        logger.info("Received MCP request")
        logger.debug("Request headers: %s", self._sanitize_headers(dict(request.headers)))

        # 1. Auth
        api_key, bearer_token, is_valid = await _check_authentication(request, self.auth_validator)
        if not is_valid:
            logger.warning("Unauthenticated POST request to MCP endpoint")
            return self._unauthenticated_response(request)

        # 2. Parse
        raw_body = await request.body()
        parsed = self._parse_and_validate(raw_body)
        if isinstance(parsed, Response):
            return parsed
        body, method, request_id, params = parsed
        state.body = body

        # 3. Stateless protocol versions are served without a session
        if _is_stateless_request(request.headers.get("MCP-Protocol-Version"), params):
            return await self._handle_stateless(
                request,
                background_tasks,
                body,
                method,
                request_id,
                params,
                bearer_token is not None,
                _caller_identity(request, api_key, bearer_token),
            )

        # 3b. Protocol version
        protocol_version = self._validate_protocol_version(request.headers.get("MCP-Protocol-Version"))

        if method is None:
            return await self._handle_client_reply(request, body, api_key, bearer_token)
        return await self._handle_session_call(
            request, background_tasks, body, method, request_id, params, protocol_version, api_key, bearer_token
        )

    async def _handle_client_reply(
        self, request: Request, body: dict, api_key: str | None, bearer_token: str | None
    ) -> Response:
        """Match a client reply against the session that issued the request.

        Args:
            request: FastAPI Request object.
            body: Parsed JSON-RPC reply.
            api_key: Value from the X-API-Key header, or None.
            bearer_token: Bearer token from the Authorization header, or None.

        Returns:
            The 202 accepted response.
        """
        reply_sid = request.headers.get("Mcp-Session-Id")
        lookup = self.session_store.get if self.session_store is not None else self.session_getter
        if lookup is not None and reply_sid:
            reply_session = await lookup(reply_sid)
            if reply_session is not None and _session_owner_mismatch(
                reply_session, _caller_identity(request, api_key, bearer_token)
            ):
                logger.warning("Ignoring client reply from non-owner for session: %s", reply_sid)
                return self._accepted_response()
        return self._correlate_client_reply(body, reply_sid)

    async def _handle_session_call(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        body: dict,
        method: str,
        request_id: object,
        params: dict,
        protocol_version: str,
        api_key: str | None,
        bearer_token: str | None,
    ) -> Response:
        """Serve a request or notification on a legacy protocol version: resolve the session, dispatch, format.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks injected into tool handlers.
            body: Parsed JSON-RPC body.
            method: JSON-RPC method.
            request_id: JSON-RPC request ID.
            params: Parsed params from the body.
            protocol_version: Negotiated protocol version derived from the header.
            api_key: Value from the X-API-Key header, or None.
            bearer_token: Bearer token from the Authorization header, or None.

        Returns:
            The JSON-RPC response in the negotiated transport, or the 202 accepted response.
        """
        # Notifications (method, no id) never get a JSON-RPC reply. Known ones
        # are handled by dispatch once the session resolves; any other is
        # accepted and ignored without touching session state.
        if "id" not in body and method not in _HANDLED_NOTIFICATIONS:
            logger.debug("Ignoring unhandled notification: %s", method)
            return self._accepted_response()

        # 4. OTel counter
        logger.info("Processing method: %s (id: %.80r)", method, request_id)
        if self._request_counter is not None:
            with contextlib.suppress(Exception):  # Meter failure must not break request handling
                self._request_counter.add(1, {"rpc.method": method})

        # 5. Session
        is_oauth_connection = bearer_token is not None
        caller = _caller_identity(request, api_key, bearer_token)
        session_result = await self._resolve_session(
            method, request, is_oauth_connection, body, protocol_version, caller
        )
        if isinstance(session_result, Response):
            return session_result
        active_session_id, session_id_to_return, effective_protocol_version = session_result

        # 6. Dispatch
        if method == "tools/call" and self._wants_sse(request):
            return self._stream_tools_call(
                request,
                background_tasks,
                params,
                request_id,
                is_oauth_connection,
                active_session_id,
                session_id_to_return,
                effective_protocol_version,
            )
        dispatch_result = await self._dispatch_method(
            method,
            params,
            request_id,
            request,
            background_tasks,
            is_oauth_connection,
            active_session_id,
            effective_protocol_version,
        )
        if isinstance(dispatch_result, Response):
            return dispatch_result

        # 7. Format
        logger.info("Returning successful response for method: %s", method)
        return self._format_response(dispatch_result, request_id, request, session_id_to_return)


def create_mcp_router(
    registry: MCPToolRegistry,
    *,
    rate_limit_dependency: Callable[..., Awaitable[None]] | None = None,
    auth_validator: AuthValidator | None = None,
    base_url: str | None = None,
    session_getter: SessionGetter | None = None,
    session_creator: SessionCreator | None = None,
    tool_filter: ToolFilter | None = None,
    server_info: ServerInfo | None = None,
    extensions: dict[str, dict[str, object]] | None = None,
    event_subscriber: EventSubscriber | None = None,
    oauth_resource_metadata: dict[str, object] | None = None,
    session_store: SessionStore | None = None,
    resource_registry: ResourceRegistry | None = None,
    prompt_registry: PromptRegistry | None = None,
    sampling_enabled: bool = False,
    completion_handler: Callable[..., Awaitable[object]] | None = None,
    legacy_sse: bool = False,
    shutdown_event: asyncio.Event | None = None,
    stateless: StatelessConfig | None = None,
    tasks: TaskConfig | None = None,
    telemetry: TelemetryConfig | None = None,
) -> APIRouter:
    """
    Create FastAPI router for MCP protocol.

    Creates a configured APIRouter with a single POST endpoint for handling
    MCP JSON-RPC requests. The endpoint validates the MCP-Protocol-Version
    header, routes methods to appropriate handlers, and returns JSON-RPC
    formatted responses.

    The router is designed to be mounted with prefix="/mcp" in the main
    FastAPI application, creating the /mcp endpoint for MCP communication.

    Args:
        registry: Tool registry containing registered MCP tools and their
            handlers. Used for tool discovery (tools/list) and execution
            (tools/call) operations.
        rate_limit_dependency: Optional FastAPI dependency for rate limiting.
            If provided, will be applied to both GET and POST endpoints using
            Depends(). Should be an async callable that raises HTTPException
            when rate limit is exceeded. If None, no rate limiting is applied.
        auth_validator: Optional callback to validate authentication credentials.
            Takes (api_key, bearer_token) and returns True if valid. If None,
            only checks credential presence without validation. Should use
            constant-time comparison for tokens to prevent timing attacks.
        base_url: Optional base URL for OAuth discovery metadata. If provided,
            will be used in WWW-Authenticate header for resource_metadata URL.
            If None, falls back to request.base_url. This prevents host header
            injection attacks in production environments.
        session_getter: Optional callback to retrieve session data by session ID.
            Takes session_id (str) and returns session data dict or None if not
            found. Used for SSE streaming to restore session state.
        session_creator: Optional callback to create new session for user.
            Takes user_id (str) and returns new session_id (str). Used when
            initializing SSE streaming connection.
        tool_filter: Optional callback to filter tools based on connection type.
            Takes is_oauth (bool) and returns list of tool names to exclude,
            or None to include all tools. Used to hide tools from specific
            connection types (e.g., hide connection_info from OAuth connections).
            Excluded tools are hidden from tools/list and rejected on tools/call
            with -32602 "Tool not found", exactly like an unregistered tool.
        server_info: Optional server metadata for MCP initialize response.
            If provided, merges with default server info (name, version).
            Supports fields like title, description, icons, and websiteUrl
            for Claude Custom Connectors branding.
        extensions: Optional extension settings keyed by extension identifier,
            advertised as capabilities.extensions in server/discover (and in
            initialize, except the tasks key). Snapshotted at construction; None
            or empty omits the key. Including TASKS_EXTENSION
            enables tasks/get, tasks/update, and tasks/cancel on stateless
            versions; it is never advertised as capabilities.tasks, and legacy
            versions answer those methods with -32601. A registry tool whose
            task_support is not "forbidden" logs one warning per tool when
            TASKS_EXTENSION is absent: at construction for tools already
            registered, and on the first `tools/call` for tools registered later.
        event_subscriber: Optional callable that returns an async generator
            yielding (event_id, json_rpc_notification) tuples for a session.
            Takes (session_id, last_event_id) and returns AsyncGenerator. If
            None, SSE endpoint streams keepalives only (no regression).
        oauth_resource_metadata: Optional RFC 9728 Protected Resource Metadata
            dict. Must contain "resource" and "authorization_servers" keys. If
            None, no PRM endpoint is registered. Raises ValueError if provided
            without required keys.
        session_store: Optional SessionStore. Passing one selects stateful mode and
            provides session lifecycle (create/get/delete) and message queuing for
            streaming tool results. Cannot be combined with session_getter.
            Raises ValueError if both session_store and session_getter are
            provided.
        completion_handler: Optional async callable for completion/complete requests.
            Takes (ref, argument) and returns a dict with a "values" key (list).
            If None, completion/complete returns -32601 Method not found.
        resource_registry: Optional ResourceRegistry serving resources/list,
            resources/read, and resources/templates/list.
        prompt_registry: Optional PromptRegistry serving prompts/list and prompts/get.
        sampling_enabled: If True, enables server-to-client sampling. Requires
            session_store.
        legacy_sse: If True, also registers the legacy SSE GET endpoint.
        shutdown_event: Optional asyncio.Event that signals SSE generators to
            exit gracefully. When set, both legacy SSE generators
            (store_event_stream and event_stream) break their loops and yield
            a ``: server-shutdown`` comment before returning. Running
            tasks-extension tasks are cancelled within about one poll interval
            (1 second) of the event being set; the event may be set from, and
            tasks may run on, any event loop. If None (default), generators
            run until client disconnect. MCPRouter creates and manages this
            automatically via its shutdown() method.
        stateless: Stateless request handling settings. None uses StatelessConfig
            defaults; see StatelessConfig.
        tasks: Tasks extension settings. None uses TaskConfig defaults; see
            TaskConfig. Requires TASKS_EXTENSION in ``extensions``.
        telemetry: OpenTelemetry settings. None uses TelemetryConfig defaults;
            see TelemetryConfig.

    Returns:
        Configured APIRouter with POST endpoint at route "". When included
        in main app with prefix="/mcp", creates /mcp endpoint.

    Raises:
        ValueError: If both session_store and session_getter are provided.
        ValueError: If sampling_enabled=True and session_store is None.
        ValueError: If oauth_resource_metadata is missing "resource" or
            "authorization_servers" keys.
        ValueError: If tasks is given without the tasks extension.
        ValueError: If stateless.max_listen_streams_per_caller is explicitly set and session_store is None.

    Example:
        >>> from fastapi import FastAPI, HTTPException
        >>> from fastapi_mcp_router import MCPToolRegistry, create_mcp_router
        >>>
        >>> app = FastAPI()
        >>> registry = MCPToolRegistry()
        >>>
        >>> @registry.tool()
        >>> async def hello(name: str) -> str:
        ...     '''Say hello to someone.'''
        ...     return f"Hello, {name}!"
        >>>
        >>> # Optional: Add authentication validator
        >>> async def validate_auth(api_key: str | None, token: str | None) -> bool:
        ...     if api_key:
        ...         return api_key == "valid-key"  # Use secrets.compare_digest
        ...     if token:
        ...         return token == "valid-token"  # Use secrets.compare_digest
        ...     return False
        >>>
        >>> # Optional: Add rate limiting dependency
        >>> async def rate_limit():
        ...     # Your rate limiting logic here
        ...     pass
        >>>
        >>> mcp_router = create_mcp_router(
        ...     registry,
        ...     rate_limit_dependency=rate_limit,
        ...     auth_validator=validate_auth,
        ...     base_url="https://api.example.com",
        ... )
        >>> app.include_router(mcp_router, prefix="/mcp")
        >>>
        >>> # Creates POST /mcp endpoint for MCP JSON-RPC requests
    """
    return _McpRuntime(
        registry,
        rate_limit_dependency=rate_limit_dependency,
        auth_validator=auth_validator,
        base_url=base_url,
        session_getter=session_getter,
        session_creator=session_creator,
        tool_filter=tool_filter,
        server_info=server_info,
        extensions=extensions,
        event_subscriber=event_subscriber,
        oauth_resource_metadata=oauth_resource_metadata,
        session_store=session_store,
        resource_registry=resource_registry,
        prompt_registry=prompt_registry,
        sampling_enabled=sampling_enabled,
        completion_handler=completion_handler,
        legacy_sse=legacy_sse,
        shutdown_event=shutdown_event,
        stateless=stateless,
        tasks=tasks,
        telemetry=telemetry,
    ).router


def _task_support_extension_problem(tool_name: str, task_support: str, tasks_enabled: bool) -> str | None:
    """Describe a tool whose task_support needs the tasks extension that is not enabled.

    Args:
        tool_name: Registered tool name.
        task_support: The tool's task_support value.
        tasks_enabled: Whether TASKS_EXTENSION is among the router's extensions.

    Returns:
        An error message when task_support is "optional" or "required" and the
        tasks extension is not enabled, else None.
    """
    if tasks_enabled or task_support not in ("optional", "required"):
        return None
    return (
        f"Tool {tool_name}: task_support={task_support!r} requires the {TASKS_EXTENSION} extension; "
        f"add {TASKS_EXTENSION!r} to extensions, or use task_support='forbidden'"
    )


class MCPRouter(APIRouter):
    """Unified MCP router extending FastAPI APIRouter.

    Provides decorator-based tool, resource, and prompt registration alongside
    MCP JSON-RPC endpoint setup. All MCP endpoints (GET, POST, DELETE) are
    added automatically on construction.

    Use ``app.include_router(mcp, prefix="/mcp")`` to mount endpoints.

    Attributes:
        base_url: Base URL passed at construction (may be None).
        oauth_resource_metadata: RFC 9728 PRM fields passed at construction (may be None).
        _tool_registry: Internal MCPToolRegistry for tool registration
        _resource_registry: Internal ResourceRegistry for resource registration
        _prompt_registry: Internal PromptRegistry for prompt registration

    Example:
        >>> from fastapi import FastAPI
        >>> from fastapi_mcp_router import MCPRouter
        >>>
        >>> app = FastAPI()
        >>> mcp = MCPRouter()
        >>>
        >>> @mcp.tool()
        >>> async def hello(name: str) -> str:
        ...     '''Say hello.'''
        ...     return f"Hello, {name}!"
        >>>
        >>> app.include_router(mcp, prefix="/mcp")
    """

    def __init__(
        self,
        *,
        auth_validator: AuthValidator | None = None,
        session_store: SessionStore | None = None,
        session_getter: SessionGetter | None = None,
        session_creator: SessionCreator | None = None,
        event_subscriber: "EventSubscriber | None" = None,
        tool_filter: ToolFilter | None = None,
        server_info: "ServerInfo | None" = None,
        extensions: dict[str, dict[str, object]] | None = None,
        base_url: str | None = None,
        oauth_resource_metadata: dict[str, object] | None = None,
        rate_limit_dependency: Callable[..., Awaitable[None]] | None = None,
        sampling_enabled: bool = False,
        legacy_sse: bool = False,
        completion_handler: Callable[..., Awaitable[object]] | None = None,
        stateless: StatelessConfig | None = None,
        tasks: TaskConfig | None = None,
        telemetry: TelemetryConfig | None = None,
    ) -> None:
        """Initialize MCPRouter with MCP configuration.

        Creates internal MCPToolRegistry, ResourceRegistry, and PromptRegistry
        instances. Adds all MCP endpoints to the router by calling the internal
        create_mcp_router() factory and including its routes.

        Args:
            auth_validator: Optional callback to validate authentication credentials.
            session_store: Optional SessionStore. Passing one selects
                stateful mode.
            session_getter: Optional legacy callback to retrieve session data.
            session_creator: Optional legacy callback to create a new session.
            event_subscriber: Optional SSE event source callable.
            tool_filter: Optional per-connection tool filtering callback. Excluded
                tools are hidden from tools/list and not callable (-32602).
            server_info: Optional server metadata for MCP initialize response.
            extensions: Optional extension settings advertised as capabilities.extensions.
            base_url: Optional base URL to prevent host header injection.
            oauth_resource_metadata: Optional RFC 9728 PRM fields.
            rate_limit_dependency: Optional rate limiting dependency.
            sampling_enabled: If True, enables sampling. Requires session_store.
            legacy_sse: If True, enables legacy SSE transport compatibility mode.
            completion_handler: Optional async callable serving completion/complete
                requests; passed through to create_mcp_router.
            stateless: Stateless request handling settings. None uses StatelessConfig
                defaults; see StatelessConfig.
            tasks: Tasks extension settings. None uses TaskConfig defaults; see
                TaskConfig.
            telemetry: OpenTelemetry settings. None uses TelemetryConfig defaults;
                see TelemetryConfig.

        Raises:
            ValueError: As create_mcp_router; see its Raises section.
        """
        super().__init__()

        self.base_url = base_url
        self.oauth_resource_metadata = oauth_resource_metadata
        self._tool_registry = MCPToolRegistry()
        self._resource_registry = ResourceRegistry()
        self._prompt_registry = PromptRegistry()
        self._shutdown_event: asyncio.Event = asyncio.Event()
        self._session_store = session_store

        inner = create_mcp_router(
            registry=self._tool_registry,
            rate_limit_dependency=rate_limit_dependency,
            auth_validator=auth_validator,
            base_url=base_url,
            session_getter=session_getter,
            session_creator=session_creator,
            tool_filter=tool_filter,
            server_info=server_info,
            extensions=extensions,
            event_subscriber=event_subscriber,
            oauth_resource_metadata=oauth_resource_metadata,
            session_store=session_store,
            resource_registry=self._resource_registry,
            prompt_registry=self._prompt_registry,
            sampling_enabled=sampling_enabled,
            legacy_sse=legacy_sse,
            shutdown_event=self._shutdown_event,
            completion_handler=completion_handler,
            stateless=stateless,
            tasks=tasks,
            telemetry=telemetry,
        )
        # FastAPI blocks include_router when both prefix and route path are
        # empty strings. Since create_mcp_router() registers routes at ""
        # and MCPRouter has no inherent prefix, we extend routes directly.
        # The user-supplied prefix (e.g. prefix="/mcp") is applied later by
        # app.include_router(mcp, prefix="/mcp") as expected.
        self.routes.extend(inner.routes)
        self._cancel_tasks: Callable[[], Awaitable[None]] | None = getattr(inner, _CANCEL_TASKS_ATTR, None)
        # The inner router sets the cancel hook only when the tasks extension is enabled.
        self._tasks_enabled = self._cancel_tasks is not None

    async def shutdown(self) -> None:
        """Signal active SSE streams to close gracefully.

        Sets the internal shutdown event, causing all SSE generator loops to
        exit. Legacy SSE streams yield a ``: server-shutdown`` comment before
        returning; ``subscriptions/listen`` streams end with a ``complete``
        result frame. Running tasks of the tasks extension are marked cancelled
        in the task store and their runners cancelled before this returns, so
        each handler receives ``CancelledError`` on its next event-loop turn;
        the resulting ``notifications/tasks`` updates are best-effort because
        the streams are ending.

        Typical usage inside a FastAPI lifespan handler::

            @asynccontextmanager
            async def lifespan(app: FastAPI):
                yield
                await mcp.shutdown()
        """
        self._shutdown_event.set()
        if self._cancel_tasks is not None:
            await self._cancel_tasks()

    async def notify_tools_list_changed(self) -> None:
        """Notify all live sessions that the tool list has changed.

        Enqueues a ``notifications/tools/list_changed`` message onto every
        live session's message queue via the configured SessionStore. Each
        call enqueues exactly one notification per session; callers control
        call frequency. Also reaches 2026-07-28 subscriptions/listen streams
        that enabled ``toolsListChanged``. Silently does nothing if no session_store was
        configured.

        Example:
            >>> await mcp.notify_tools_list_changed()
        """
        await self._broadcast_list_changed("notifications/tools/list_changed")

    async def notify_resources_list_changed(self) -> None:
        """Notify all live sessions that the resource list has changed.

        Enqueues a ``notifications/resources/list_changed`` message onto
        every live session's message queue via the configured SessionStore.
        Also reaches 2026-07-28 subscriptions/listen streams that enabled
        ``resourcesListChanged``. Silently does nothing if no session_store
        was configured.

        Example:
            >>> await mcp.notify_resources_list_changed()
        """
        await self._broadcast_list_changed("notifications/resources/list_changed")

    async def notify_prompts_list_changed(self) -> None:
        """Notify all live sessions that the prompt list has changed.

        Enqueues a ``notifications/prompts/list_changed`` message onto every
        live session's message queue via the configured SessionStore.
        Also reaches 2026-07-28 subscriptions/listen streams that enabled
        ``promptsListChanged``. Silently does nothing if no session_store
        was configured.

        Example:
            >>> await mcp.notify_prompts_list_changed()
        """
        await self._broadcast_list_changed("notifications/prompts/list_changed")

    async def notify_resource_updated(self, uri: str) -> None:
        """Notify subscribed sessions that a resource has been updated.

        Enqueues a ``notifications/resources/updated`` message, including the
        updated ``uri`` in ``params``, onto the message queue of every session
        subscribed to that URI, including 2026-07-28 subscriptions/listen
        streams that listed it in ``resourceSubscriptions``. Sessions that
        never subscribed to ``uri`` receive nothing. Silently does nothing if no session_store was
        configured.

        Args:
            uri: URI of the resource that was updated.

        Raises:
            MCPError: -32603 if the subscriber lookup itself fails (e.g. a
                Redis-backed SessionStore is unreachable). Failures to
                enqueue onto an individual session's queue are logged and
                do not prevent delivery to the remaining subscribers.

        Example:
            >>> await mcp.notify_resource_updated("file:///data/report.txt")
        """
        if self._session_store is None:
            return
        notification: dict[str, object] = {
            "jsonrpc": "2.0",
            "method": "notifications/resources/updated",
            "params": {"uri": uri},
        }
        session_store = self._session_store
        subscriber_ids = await session_store.find_subscribers(uri)
        semaphore = asyncio.Semaphore(_MAX_CONCURRENT_ENQUEUES)
        await asyncio.gather(
            *(
                self._enqueue_with_semaphore(
                    session_store,
                    session_id,
                    notification,
                    semaphore,
                    "Failed to enqueue resource update notification for session %s",
                )
                for session_id in subscriber_ids
            )
        )

    async def _broadcast_list_changed(self, method: str) -> None:
        """Enqueue a list_changed notification for every live session.

        Args:
            method: Fully qualified notification method name, e.g.
                ``notifications/tools/list_changed``.

        Raises:
            MCPError: -32603 if the session lookup itself fails (e.g. a
                Redis-backed SessionStore is unreachable). Failures to
                enqueue onto an individual session's queue are logged and
                do not prevent delivery to the remaining sessions.
        """
        if self._session_store is None:
            return
        notification: dict[str, object] = {"jsonrpc": "2.0", "method": method}
        session_store = self._session_store
        session_ids = await session_store.list_sessions()
        semaphore = asyncio.Semaphore(_MAX_CONCURRENT_ENQUEUES)
        await asyncio.gather(
            *(
                self._enqueue_with_semaphore(
                    session_store,
                    session_id,
                    notification,
                    semaphore,
                    "Failed to enqueue %s notification for session %s",
                    method,
                )
                for session_id in session_ids
            )
        )

    async def _enqueue_with_semaphore(
        self,
        session_store: SessionStore,
        session_id: str,
        notification: dict[str, object],
        semaphore: asyncio.Semaphore,
        error_message: str,
        *error_args: object,
    ) -> None:
        """Enqueue one notification onto a session's queue, bounded by a semaphore.

        Runs as a fan-out task under ``asyncio.gather``. A failure on this
        session's enqueue is logged and swallowed so it does not cancel or
        block delivery to the other sessions running concurrently.

        Args:
            session_store: SessionStore to enqueue onto (caller has already
                confirmed it is not None).
            session_id: UUID4 string identifying the target session.
            notification: JSON-RPC notification dict to enqueue.
            semaphore: Shared semaphore bounding concurrent enqueue calls.
            error_message: printf-style log message; must accept the trailing
                session_id argument in addition to any error_args.
            error_args: Extra positional arguments interpolated before
                session_id in error_message.
        """
        async with semaphore:
            try:
                await session_store.enqueue_message(session_id, notification)
            except Exception:
                logger.exception(error_message, *error_args, session_id)

    def tool(
        self,
        name: str | None = None,
        description: str | None = None,
        input_schema: dict[str, object] | None = None,
        annotations: dict[str, object] | None = None,
        output_schema: dict[str, object] | None = None,
        title: str | None = None,
        icons: list[dict[str, object]] | None = None,
        task_support: Literal["forbidden", "optional", "required"] = "forbidden",
    ) -> Callable:
        """Decorator to register an async function as an MCP tool.

        Delegates to the internal MCPToolRegistry.

        Args:
            name: Tool name (defaults to function name)
            description: Tool description (defaults to function docstring)
            input_schema: JSON schema for parameters (auto-generated if not provided)
            annotations: MCP annotations for tool capabilities (e.g., {"readOnlyHint": True}).
                Validated via ToolAnnotations.model_validate() at registration
                time; unknown/vendor keys are preserved verbatim since
                ToolAnnotations allows extra fields.
            output_schema: JSON schema describing structured tool output. When set,
                outputSchema is included in tools/list and call_tool returns
                structuredContent alongside the backward-compatible text content,
                for protocol versions 2025-06-18 and later; earlier versions get
                text content only.
                The schema may describe any JSON value (object, array, string,
                number, boolean, null), and structuredContent is the tool's
                return value unchanged.
            title: Human-readable display label for the tool. Distinct from name;
                never defaults to it. Omitted from tools/list when not provided.
            icons: Optional list of icon descriptor dicts. Each entry is
                validated via Icon.model_validate() at registration time, then
                stored and re-emitted verbatim (preserving vendor-specific
                keys). Only emitted in tools/list for clients negotiating a
                protocol version that supports icons.
            task_support: Whether the tool may run as a task: "forbidden"
                (default), "optional", or "required". Advertised as
                execution.taskSupport in tools/list only on stateless versions
                with the tasks extension enabled. Anything but "forbidden"
                needs a ToolContext parameter. "required" is enforced only by
                the client-declaration check (-32021 when the client has not
                declared the tasks extension) on a stateless request with the
                extension enabled. It does not force the handler to call
                start_task(): a handler that never does returns a plain
                result, and on a legacy protocol version the tool runs
                synchronously. "required" does not escalate a plain call to a
                task; the handler decides.
                Anything but "forbidden" also needs TASKS_EXTENSION in the
                router's extensions; otherwise registration fails.

        Returns:
            Decorator that returns the original function unchanged

        Raises:
            TypeError: If decorated function is not async
            ValueError: If task_support is unknown, or is not "forbidden" and
                the function has no ToolContext parameter or the tasks
                extension is not enabled; nothing is registered
            pydantic.ValidationError: If an icon dict fails Icon validation
                (e.g. src uses a disallowed scheme), or if a known annotation
                field (e.g. readOnlyHint) fails ToolAnnotations validation

        Example:
            >>> @mcp.tool()
            >>> async def search(query: str) -> str:
            ...     '''Search for items.'''
            ...     return f"results for {query}"
        """
        registry_decorator = self._tool_registry.tool(
            name=name,
            description=description,
            input_schema=input_schema,
            annotations=annotations,
            output_schema=output_schema,
            title=title,
            icons=icons,
            task_support=task_support,
        )

        def decorator(func: Callable) -> Callable:
            problem = _task_support_extension_problem(
                name or getattr(func, "__name__", ""), task_support, self._tasks_enabled
            )
            if problem is not None:
                raise ValueError(problem)
            return registry_decorator(func)

        return decorator

    def resource(
        self,
        uri: str,
        name: str | None = None,
        description: str | None = None,
        mime_type: str | None = None,
        icons: list[dict[str, object]] | None = None,
    ) -> Callable:
        """Decorator to register an async function as an MCP resource handler.

        Delegates to the internal ResourceRegistry.

        Args:
            uri: URI template string with optional {param} placeholders
            name: Resource name (defaults to function name)
            description: Resource description (defaults to function docstring)
            mime_type: Optional MIME type override
            icons: Optional list of icon descriptor dicts. Each entry is
                validated via Icon.model_validate() at registration time.
                Only emitted in resources/list and resources/templates/list
                for clients negotiating a protocol version that supports
                icons.

        Returns:
            Decorator that returns the original function unchanged

        Raises:
            TypeError: If the decorated function is not async
            ValueError: If uri uses anything other than simple {name}
                placeholders (e.g. {+path} or an unbalanced brace)

        Example:
            >>> @mcp.resource(uri="docs://{slug}", name="Document")
            >>> async def get_doc(slug: str) -> str:
            ...     '''Fetch a document by slug.'''
            ...     return f"Content of {slug}"
        """
        return self._resource_registry.resource(
            uri_template=uri,
            name=name,
            description=description,
            mime_type=mime_type,
            icons=icons,
        )

    def prompt(
        self,
        name: str | None = None,
        description: str | None = None,
        arguments: list[dict[str, object]] | None = None,
        icons: list[dict[str, object]] | None = None,
    ) -> Callable:
        """Decorator to register a function as an MCP prompt.

        Delegates to the internal PromptRegistry. The ``arguments`` parameter
        is accepted for API symmetry with the spec but argument metadata is
        auto-generated from the function signature by the PromptRegistry.

        Args:
            name: Prompt name (defaults to function name)
            description: Prompt description (defaults to function docstring)
            arguments: Reserved for future use; arguments are auto-generated
                from the function signature
            icons: Optional list of icon descriptor dicts. Each entry is
                validated via Icon.model_validate() at registration time.
                Only emitted in prompts/list for clients negotiating a
                protocol version that supports icons.

        Returns:
            Decorator that returns the original function unchanged

        Example:
            >>> @mcp.prompt()
            >>> async def greet(username: str) -> list[dict]:
            ...     '''Greet a user.'''
            ...     return [{"role": "user", "content": f"Hello {username}"}]
        """
        return self._prompt_registry.prompt(
            name=name,
            description=description,
            icons=icons,
        )

    def add_resource_provider(self, uri_prefix: str, provider: "ResourceProvider") -> None:
        """Register a ResourceProvider for all URIs starting with uri_prefix.

        Delegates to the internal ResourceRegistry.

        Args:
            uri_prefix: URI prefix; all URIs starting with this value are
                dispatched to the given provider
            provider: ResourceProvider instance to handle matching URIs

        Example:
            >>> from fastapi_mcp_router.resources import FileResourceProvider
            >>> mcp.add_resource_provider("file:///data/docs",
            ...     FileResourceProvider("/data/docs"))
        """
        self._resource_registry.register_provider(uri_prefix, provider)


def create_prm_router(
    oauth_resource_metadata: dict[str, object] | None = None,
    *,
    mcp: "MCPRouter | None" = None,
) -> APIRouter:
    """
    Create a root-level FastAPI router for the OAuth PRM endpoint.

    Registers GET /.well-known/oauth-protected-resource per RFC 9728. Mount
    this router on the main FastAPI app with no prefix so the path is absolute.

    Exactly one of ``mcp`` or ``oauth_resource_metadata`` must be provided.
    When ``mcp`` is provided, the metadata is derived from the router's
    ``base_url`` and ``oauth_resource_metadata`` attributes.

    Args:
        mcp: MCPRouter instance. Derives ``resource`` from ``mcp.base_url + "/mcp"``
            and ``authorization_servers`` from ``mcp.oauth_resource_metadata``.
            Mutually exclusive with ``oauth_resource_metadata``.
        oauth_resource_metadata: RFC 9728 Protected Resource Metadata dict.
            Must contain "resource" and "authorization_servers" keys.
            Mutually exclusive with ``mcp``.

    Returns:
        APIRouter with GET /.well-known/oauth-protected-resource registered.

    Raises:
        TypeError: If both ``mcp`` and ``oauth_resource_metadata`` are provided.
        TypeError: If neither ``mcp`` nor ``oauth_resource_metadata`` is provided.
        ValueError: If the resolved metadata is missing "resource" or
            "authorization_servers" keys.

    Example:
        >>> from fastapi import FastAPI
        >>> from fastapi_mcp_router import MCPRouter, create_prm_router
        >>>
        >>> app = FastAPI()
        >>> mcp = MCPRouter(
        ...     base_url="https://api.example.io",
        ...     oauth_resource_metadata={
        ...         "resource": "https://api.example.io/mcp",
        ...         "authorization_servers": ["https://auth.example.io"],
        ...     },
        ... )
        >>> prm_router = create_prm_router(mcp=mcp)
        >>> app.include_router(prm_router)  # No prefix — path is absolute
        >>>
        >>> # Legacy call pattern still works:
        >>> prm_router = create_prm_router(oauth_resource_metadata={
        ...     "resource": "https://api.example.io/mcp",
        ...     "authorization_servers": ["https://auth.example.io"],
        ... })
        >>> app.include_router(prm_router)
    """
    if mcp is not None and oauth_resource_metadata is not None:
        raise TypeError("mcp and oauth_resource_metadata are mutually exclusive")
    if mcp is None and oauth_resource_metadata is None:
        raise TypeError("one of mcp or oauth_resource_metadata is required")

    if mcp is not None:
        resource = f"{mcp.base_url}/mcp" if mcp.base_url is not None else None
        mcp_metadata = mcp.oauth_resource_metadata or {}
        oauth_resource_metadata = dict(mcp_metadata)
        if resource is not None:
            oauth_resource_metadata["resource"] = resource

    assert oauth_resource_metadata is not None  # narrowing for type checker
    missing = [key for key in ("resource", "authorization_servers") if key not in oauth_resource_metadata]
    if missing:
        raise ValueError(f"oauth_resource_metadata is missing required keys: {missing}")

    prm_router = APIRouter()

    @prm_router.get("/.well-known/oauth-protected-resource", include_in_schema=False)
    async def get_prm() -> JSONResponse:
        """
        Return OAuth Protected Resource Metadata per RFC 9728.

        Returns:
            JSONResponse with Content-Type application/json and the
            configured resource metadata fields.
        """
        return JSONResponse(
            status_code=200,
            content=oauth_resource_metadata,
        )

    return prm_router
