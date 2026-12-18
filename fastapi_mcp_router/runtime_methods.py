"""Methods layer of the runtime: per-method dispatch and the MCP method handlers."""

import asyncio
import contextlib
import inspect
import logging
from collections.abc import Awaitable, Callable, Collection, Generator
from typing import cast

from fastapi import BackgroundTasks, Request
from starlette.responses import Response

import fastapi_mcp_router.session_store as session_store_module
import fastapi_mcp_router.streams as streams_module
from fastapi_mcp_router.exceptions import (
    INVALID_PARAMS,
    METHOD_NOT_FOUND,
    SERVER_ERROR,
    MCPError,
    ToolError,
)
from fastapi_mcp_router.injection import _tool_error_as_mcp_error
from fastapi_mcp_router.methods import (
    _paginate_or_raise,
    _shape_resource,
    _shape_resource_template,
    handle_initialize,
    handle_initialized,
    handle_server_discover,
    handle_tools_call,
    handle_tools_list,
)
from fastapi_mcp_router.prompts import PromptRegistry
from fastapi_mcp_router.protocol import (
    _is_wire_id,
)
from fastapi_mcp_router.registry import (
    ToolDefinition,
)
from fastapi_mcp_router.resources import ResourceRegistry, _check_uri_length
from fastapi_mcp_router.runtime_base import (
    _MethodCall,
    _MethodHandler,
)
from fastapi_mcp_router.runtime_tasks import _TasksRuntime
from fastapi_mcp_router.session import (
    MessageSender,
    ProgressTracker,
    ToolContext,
)
from fastapi_mcp_router.session_store import Session, SessionStore, SubscriptionResult
from fastapi_mcp_router.stateless import (
    _STATELESS_PROTOCOL_VERSIONS,
    _TASK_METHODS,
)
from fastapi_mcp_router.streams import (
    _RequestStream,
)
from fastapi_mcp_router.tasks import (
    TASKS_EXTENSION,
)
from fastapi_mcp_router.telemetry import Spans, record_span_error, trace_context_from_meta

# Keep the router logger name: caplog tests and operators filter on it.
logger = logging.getLogger("fastapi_mcp_router.router")

# Notifications dispatched to a handler (and rejected when they carry an id); every other notification is ignored.
_HANDLED_NOTIFICATIONS = frozenset({"notifications/initialized", "notifications/cancelled"})
_MAX_COMPLETION_VALUES = 100


def _cancel_key(session_id: str, request_id: object) -> str:
    """Build the per-session cancellation key, keeping 1 and "1" distinct."""
    return f"{session_id}\x1f{type(request_id).__name__}:{request_id}"


def _cursor_param(params: dict) -> str | None:
    """Return the pagination cursor of a list request, or None when absent.

    Args:
        params: Parsed params dict.

    Returns:
        The cursor as a string, or None.
    """
    cursor = params.get("cursor") if params else None
    return str(cursor) if cursor is not None else None


def _uri_param(call: _MethodCall) -> str:
    """Return the ``uri`` param of a resources/read, subscribe, or unsubscribe call.

    Args:
        call: The routed call.

    Returns:
        The non-empty uri string.

    Raises:
        MCPError: -32602 "Missing uri parameter" when uri is absent, null, or empty;
            -32602 "Invalid params: uri must be a string" when it is not a string.
    """
    uri = call.params.get("uri") if call.params else None
    if uri is None or uri == "":
        raise MCPError(INVALID_PARAMS, "Missing uri parameter")
    if not isinstance(uri, str):
        raise MCPError(INVALID_PARAMS, "Invalid params: uri must be a string")
    return uri


class _MethodsRuntime(_TasksRuntime):
    """Dispatch of one parsed JSON-RPC call to its handler, and the handlers themselves."""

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
        sampling_ref = self._sampling_manager
        elicitation_ref = self._elicitation_manager
        # Both managers exist exactly when a session store does.
        if (
            sender is None
            or self.session_store is None
            or active_session_id is None
            or sampling_ref is None
            or elicitation_ref is None
        ):
            return ToolContext()
        store_ref = self.session_store
        sid = active_session_id
        send_ref = sender
        logging_ref = self._logging_handler

        async def _require_capability(capability: str, label: str) -> None:
            session = await store_ref.get(sid)
            client_caps = session.capabilities if session is not None else None
            if not isinstance(client_caps, dict) or capability not in client_caps:
                raise MCPError(code=METHOD_NOT_FOUND, message=f"Client does not support {label}")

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
            return cast(dict, await elicitation_ref.create(sid, message, requested_schema, send=send_ref))

        return ToolContext(
            progress=cast("Callable[[int, int, str | None], Awaitable[None]] | None", progress_cb),
            log=_log,
            sample=_sample,
            elicit=_elicit,
        )

    async def _dispatch_method(
        self,
        method: str | None,
        params: dict,
        request_id: object,
        request: Request,
        background_tasks: BackgroundTasks,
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
            active_session_id,
            protocol_version,
            stream,
            excluded_tools,
            caller,
        )
        handler = self._method_handler(call)
        if handler is None:
            raise MCPError(METHOD_NOT_FOUND, f"Method not found: {method}")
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
        if call.method in _HANDLED_NOTIFICATIONS and call.request_id is not None:
            return None
        return self._method_handlers.get(call.method or "")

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
        for cap in ("tools", "resources", "prompts", "completions", "extensions"):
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
        return handle_server_discover(self._offered_capabilities(), self.server_info)

    async def _handle_tools_list(self, call: _MethodCall) -> dict | Response:
        """Answer tools/list, minus the tools the filter hides for this request."""
        logger.info("Handling tools/list request")
        return handle_tools_list(
            self.registry,
            excluded_tools=await self._excluded_by_filter(call.request),
            cursor=_cursor_param(call.params),
            protocol_version=call.protocol_version,
            tasks_enabled=self._task_supervisor is not None and call.protocol_version in _STATELESS_PROTOCOL_VERSIONS,
        )

    async def _excluded_by_filter(self, request: Request) -> frozenset[str] | None:
        """Return the tool names ``tool_filter`` hides for this request, or None without a filter.

        Args:
            request: The request the filter inspects; a sync or async filter is called once.

        Returns:
            A frozenset (which keeps "no exclusions" distinct from "not resolved"), or None.
        """
        if not self.tool_filter:
            return None
        result = self.tool_filter(request)
        if inspect.isawaitable(result):
            result = await result
        if result is None:
            return frozenset()
        if isinstance(result, str | bytes):
            raise TypeError("tool_filter must return a list of tool name strings or None")
        names = list(result)  # materialize once: a generator would be consumed by the validation
        if not all(isinstance(name, str) for name in names):
            raise TypeError("tool_filter must return a list of tool name strings or None")
        return frozenset(names)

    def _scope_rejection(
        self,
        request: Request,
        params: dict,
        request_id: object,
        excluded: Collection[str] | None,
    ) -> tuple[Response, MCPError] | None:
        """Reject a tools/call whose caller lacks a scope the called tool declares.

        Applies only to a registered tool that tool_filter does not hide and that
        declares scopes; any other call returns None without reading scopes.

        Args:
            request: The request carrying `state.auth_context`.
            params: Parsed tools/call params.
            request_id: JSON-RPC request id, echoed in the error.
            excluded: Tool names tool_filter hid for this request, or None.

        Returns:
            The 403 insufficient_scope response paired with the MCPError it encodes;
            None when the call may proceed.

        Raises:
            TypeError: When the scope reader returns a str, bytes, or a non-str item.
        """
        tool_name = params.get("name")
        tool = self.registry._get_tool(tool_name) if isinstance(tool_name, str) else None
        if tool is None or not tool.scopes or tool.name in (excluded or ()):
            return None
        # Registration rejects a scoped tool when no reader is configured, so one exists here.
        assert self.granted_scopes is not None, "scoped tool registered without a granted_scopes reader"
        reader = self.granted_scopes
        values = reader(request.state.auth_context)
        if isinstance(values, str | bytes):
            raise TypeError("granted_scopes must return an iterable of scope strings")
        granted = list(values)  # materialize once: a generator would be consumed by the validation
        if not all(isinstance(scope, str) for scope in granted):
            raise TypeError("granted_scopes must return an iterable of scope strings")
        if set(tool.scopes) <= set(granted):
            return None
        logger.info("Insufficient scope for tool %.80r", tool.name)
        return self._insufficient_scope_response(request_id, tool.scopes), MCPError(SERVER_ERROR, "Insufficient scope")

    def _record_failed_tools_call(self, params: dict, exc: Exception) -> None:
        """Emit the tools/call span for a call that failed before its handler ran.

        Goes through the same telemetry block as a handled call, so the trace parent,
        span name, attributes, and ERROR status match. Never raises.

        Args:
            params: Parsed tools/call params.
            exc: The failure to record on the span.
        """
        tool_name = params.get("name") if params else None
        with contextlib.suppress(Exception), self._tools_call_telemetry(params, tool_name):
            raise exc

    def _checked_scope(
        self,
        request: Request,
        params: dict,
        request_id: object,
        excluded: Collection[str] | None,
    ) -> Response | None:
        """Run the scope check and give a failed check its own tools/call span.

        Args:
            request: The request carrying `state.auth_context`.
            params: Parsed tools/call params.
            request_id: JSON-RPC request id, echoed in the error.
            excluded: Tool names tool_filter hid for this request, or None.

        Returns:
            The rejection response, or None when the call may proceed (no span emitted).

        Raises:
            Exception: Whatever the scope reader raised, or TypeError for a bad reader result, after the span
                records it.
        """
        try:
            rejection = self._scope_rejection(request, params, request_id, excluded)
        except Exception as e:
            self._record_failed_tools_call(params, e)
            raise
        if rejection is None:
            return None
        response, error = rejection
        self._record_failed_tools_call(params, error)
        return response

    async def _handle_tools_call_method(self, call: _MethodCall) -> dict | Response:
        """Run tools/call inside its trace context and span, tracking cancellation in stateful mode."""
        logger.info("Handling tools/call request: %.80r", call.params.get("name"))
        tool_name = call.params.get("name") if call.params else None
        cancel_key: str | None = None
        if call.protocol_version not in _STATELESS_PROTOCOL_VERSIONS:
            # Track before the filter runs so a cancel that arrives during a slow filter is honoured, and before
            # telemetry entry so the finally below covers a failure there. A scoped session call is already
            # tracked by the POST path before its early filter; tracking again is an idempotent set.add.
            cancel_key = self._track_cancellation(call.active_session_id, call.request_id)
        try:
            with self._tools_call_telemetry(call.params, tool_name):
                excluded = (
                    call.excluded_tools
                    if call.excluded_tools is not None
                    else await self._excluded_by_filter(call.request)
                )
                called_tool = self.registry._get_tool(tool_name) if isinstance(tool_name, str) else None
                if call.protocol_version in _STATELESS_PROTOCOL_VERSIONS:
                    return await self._call_tool_stateless(call, tool_name, called_tool, excluded)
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
            self.telemetry.extract_trace_context,
            self.telemetry.extract_baggage,
        )
        trace_ctx_cm.__enter__()
        span_cm, span = self._start_tools_call_span(tool_name)
        try:
            yield
        except Exception as exc:
            if span is not None:
                with contextlib.suppress(Exception):
                    record_span_error(span, exc)
            raise
        finally:
            if span_cm is not None:
                with contextlib.suppress(Exception):
                    # Never hand OTel the exception: it would record the message and chained causes.
                    span_cm.__exit__(None, None, None)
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
            # Only a registered tool name reaches the span; a client-supplied name is unbounded.
            span_name = "unknown"
            if isinstance(tool_name, str) and len(tool_name) <= 128 and self.registry._get_tool(tool_name) is not None:
                span_name = tool_name
            span_cm = self._tracer.start_as_current_span(f"mcp tools/call {span_name}")
            span = span_cm.__enter__()
            span.set_attribute("rpc.system.name", "jsonrpc")
            span.set_attribute("rpc.method", "tools/call")
            span.set_attribute("rpc.jsonrpc.version", "2.0")
            span.set_attribute("mcp.tool.name", span_name)
        except Exception as span_exc:
            logger.warning("OTel span creation failed for tools/call: %.80r", span_exc)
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
            excluded: Tool names ``tool_filter`` hid for this request.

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

    def _track_cancellation(self, active_session_id: str | None, request_id: object) -> str | None:
        """Start tracking the request for cancellation in stateful mode.

        Cancellation is keyed on (session id, typed request id); the wire token
        is client-supplied only and keeps its JSON type.

        Args:
            active_session_id: The session id, or None without a session.
            request_id: JSON-RPC request id of the call.

        Returns:
            The cancellation key, or None without a progress tracker or session.
        """
        if self._progress_tracker is None or active_session_id is None:
            return None
        cancel_key = _cancel_key(active_session_id, request_id)
        self._progress_tracker.track_request(cancel_key)
        return cancel_key

    def _clear_cancellation_when_done(
        self, task: asyncio.Task[None], active_session_id: str | None, request_id: object
    ) -> None:
        """Clear a call's cancellation key when its task is cancelled.

        A task cancelled before its first step never reaches the handler's finally, so a
        key tracked ahead of it would leak. A task that ran has already cleared its key,
        and clearing again could drop a fresh key if the client reused the request id.

        Args:
            task: The task running the call.
            active_session_id: The session id, or None without a session.
            request_id: JSON-RPC request id of the call.
        """
        tracker = self._progress_tracker
        if tracker is None or active_session_id is None:
            return
        cancel_key = _cancel_key(active_session_id, request_id)
        task.add_done_callback(lambda done: tracker.clear_cancellation(cancel_key) if done.cancelled() else None)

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
                if await stream.send(message, timeout=streams_module._STREAM_SEND_TIMEOUT):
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
            excluded: Tool names ``tool_filter`` hid for this request.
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
            MCPError: -32601 without a session store; -32602 for a missing, non-string, over-long, or
                unknown-session uri.
        """
        if self.session_store is None:
            raise MCPError(METHOD_NOT_FOUND, f"{call.method} requires stateful mode")
        uri = _uri_param(call)
        _check_uri_length(uri)
        session = await self.session_store.get(call.active_session_id or "")
        if session is None:
            raise MCPError(INVALID_PARAMS, "Session not found")
        return self.session_store, session, uri

    async def _handle_resources_subscribe(self, call: _MethodCall) -> dict | Response:
        """Add a resource uri to the session's subscriptions."""
        logger.info("Handling resources/subscribe request")
        store, session, uri = await self._subscription_session(call)
        max_subscriptions = session_store_module._SUBSCRIPTIONS_MAX
        result = await store.add_subscription(session.session_id, uri, max_subscriptions)
        if result is SubscriptionResult.LIMIT_REACHED:
            raise MCPError(INVALID_PARAMS, f"Subscription limit exceeded (max {max_subscriptions})")
        if result is SubscriptionResult.SESSION_NOT_FOUND:
            raise MCPError(INVALID_PARAMS, "Session not found")
        return {}

    async def _handle_resources_unsubscribe(self, call: _MethodCall) -> dict | Response:
        """Remove a resource uri from the session's subscriptions."""
        logger.info("Handling resources/unsubscribe request")
        store, session, uri = await self._subscription_session(call)
        if not await store.remove_subscription(session.session_id, uri):
            raise MCPError(INVALID_PARAMS, "Session not found")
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
        if not self.resource_registry._has_resources():
            raise MCPError(METHOD_NOT_FOUND, f"Method not found: {method}")
        return self.resource_registry

    def _require_prompts(self, method: str | None) -> PromptRegistry:
        """Return the prompt registry, or raise -32601 when none with prompts is configured.

        Args:
            method: Method name used in the error message.

        Raises:
            MCPError: -32601 Method not found.
        """
        if not self.prompt_registry._has_prompts():
            raise MCPError(METHOD_NOT_FOUND, f"Method not found: {method}")
        return self.prompt_registry

    async def _handle_resources_list(self, call: _MethodCall) -> dict | Response:
        """Answer resources/list with one page of resources."""
        logger.info("Handling resources/list request")
        resources = await self._require_resources(call.method).list_resources()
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
        uri = _uri_param(call)
        contents = await registry.read_resource(uri, request=call.request, background_tasks=call.background_tasks)
        entry: dict[str, object] = {"uri": contents.uri}
        if contents.mime_type is not None:
            entry["mimeType"] = contents.mime_type
        if contents.text is not None:
            entry["text"] = contents.text
        if contents.blob is not None:
            entry["blob"] = contents.blob
        return {"contents": [entry]}

    async def _handle_prompts_list(self, call: _MethodCall) -> dict | Response:
        """Answer prompts/list with one page of prompts."""
        logger.info("Handling prompts/list request")
        registry = self._require_prompts(call.method)
        page_raw, next_cursor = _paginate_or_raise(registry._get_raw_prompts(), _cursor_param(call.params))
        result: dict[str, object] = {"prompts": [registry._shape_prompt(p, call.protocol_version) for p in page_raw]}
        if next_cursor is not None:
            result["nextCursor"] = next_cursor
        return result

    async def _handle_prompts_get(self, call: _MethodCall) -> dict | Response:
        """Answer prompts/get; stateless versions run it through the input-request flow."""
        logger.info("Handling prompts/get request")
        registry = self._require_prompts(call.method)
        if call.params and "arguments" in call.params and not isinstance(call.params["arguments"], dict):
            raise MCPError(code=INVALID_PARAMS, message="Invalid params: arguments must be an object")
        prompt_name = call.params.get("name", "") if call.params else ""
        prompt_args = dict(call.params.get("arguments", {})) if call.params else {}
        if call.protocol_version in _STATELESS_PROTOCOL_VERSIONS:

            async def _get_prompt(context: ToolContext, _progress: object | None) -> dict[str, object]:
                return {
                    "messages": await registry._get_prompt(
                        str(prompt_name),
                        prompt_args,
                        context=context,
                        request=call.request,
                        background_tasks=call.background_tasks,
                    )
                }

            return await self._run_with_input_requests("prompts/get", call.params, call.caller, None, _get_prompt)
        return {
            "messages": await registry._get_prompt(
                str(prompt_name), prompt_args, request=call.request, background_tasks=call.background_tasks
            )
        }

    async def _handle_logging_set_level(self, call: _MethodCall) -> dict | Response:
        """Set the session's log level (stateful mode only)."""
        logger.info("Handling logging/setLevel request")
        if self._logging_handler is None:
            raise MCPError(
                code=METHOD_NOT_FOUND,
                message="logging/setLevel requires stateful mode",
            )
        level = call.params.get("level") if call.params else None
        if not level or not isinstance(level, str):
            raise MCPError(
                code=INVALID_PARAMS,
                message="Missing required parameter: level",
            )
        self._logging_handler.set_level(call.active_session_id or "", level)
        return {}

    async def _handle_completion_complete(self, call: _MethodCall) -> dict | Response:
        """Answer completion/complete through the configured completion handler, capping values at 100."""
        logger.info("Handling completion/complete request")
        if self.completion_handler is None:
            raise MCPError(
                code=METHOD_NOT_FOUND,
                message="completion/complete not supported",
            )
        ref = call.params.get("ref", {}) if call.params else {}
        argument = call.params.get("argument", {}) if call.params else {}
        if not isinstance(ref, dict) or not isinstance(argument, dict):
            raise MCPError(code=INVALID_PARAMS, message="completion/complete ref and argument must be objects")
        try:
            completion_result = await self.completion_handler(ref, argument)
        except ToolError as e:
            raise _tool_error_as_mcp_error(e) from e
        completion_dict: dict[str, object] = {}
        if isinstance(completion_result, dict):
            for k, v in completion_result.items():
                completion_dict[str(k)] = v
        raw_values = completion_dict.get("values")
        if isinstance(raw_values, list):
            if len(raw_values) > _MAX_COMPLETION_VALUES:
                completion_dict["hasMore"] = True
            completion_dict["values"] = raw_values[:_MAX_COMPLETION_VALUES]
        return {"completion": completion_dict}
