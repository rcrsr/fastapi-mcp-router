"""POST layer of the runtime: request parsing, session resolution, and the JSON-RPC POST endpoint."""

import asyncio
import contextlib
import json
import logging
from collections.abc import Awaitable, Callable, Collection
from dataclasses import dataclass

from fastapi import BackgroundTasks, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.requests import ClientDisconnect
from starlette.responses import Response

from fastapi_mcp_router.auth import (
    _caller_identity,
    _check_authentication,
    _missing_validator_hint,
    _session_owner_mismatch,
)
from fastapi_mcp_router.exceptions import INTERNAL_ERROR, INVALID_PARAMS, INVALID_REQUEST, PARSE_ERROR, MCPError
from fastapi_mcp_router.protocol import _nests_too_deep, json_rpc_error
from fastapi_mcp_router.runtime_base import _MethodCall
from fastapi_mcp_router.runtime_methods import _HANDLED_NOTIFICATIONS
from fastapi_mcp_router.runtime_sse import _delete_session_quietly, _keep_session_alive, _SseRuntime
from fastapi_mcp_router.runtime_stateless import _StatelessRuntime
from fastapi_mcp_router.session_store import SessionStore, _check_client_params_size
from fastapi_mcp_router.stateless import (
    _DATE_SHAPE,
    _SUPPORTED_PROTOCOL_VERSIONS,
    _is_stateless_request,
    _is_unsupported_legacy_header,
    _negotiate_protocol_version,
    _UnsupportedVersionHeader,
)
from fastapi_mcp_router.streams import _CleanupStreamingResponse, _error_frame, _RequestStream
from fastapi_mcp_router.telemetry import log_tag
from fastapi_mcp_router.types import SessionCallbacks

# Keep the router logger name: caplog tests and operators filter on it.
logger = logging.getLogger("fastapi_mcp_router.router")


_LOWEST_LEGACY_VERSION = _SUPPORTED_PROTOCOL_VERSIONS[-1]


def _negotiate_initialize_version(requested: str) -> str:
    """Negotiate `params.protocolVersion` from initialize without ever rejecting it.

    A date-shaped version at or above the lowest supported version is clamped
    by `_negotiate_protocol_version`; any other string (older or not a date)
    gets the lowest supported version, as the spec lets a server answer with
    a version it supports.
    """
    if _DATE_SHAPE.fullmatch(requested) and requested >= _LOWEST_LEGACY_VERSION:
        return _negotiate_protocol_version(requested)
    return _LOWEST_LEGACY_VERSION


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

    @property
    def is_notification_or_reply(self) -> bool:
        """Whether the parsed body is a notification or client reply, not a request (id and method)."""
        return isinstance(self.body, dict) and not ("id" in self.body and "method" in self.body)


def _failure_response(state: _PostState, code: int, message: str, data: dict[str, object] | None) -> JSONResponse:
    """Build the error response for a POST whose processing failed.

    A request gets a JSON-RPC error at HTTP 200. A notification or client reply has no id to
    echo, so the transport spec's HTTP error status applies: 500 for INTERNAL_ERROR (with the
    fixed text "Internal error"), 400 for any other code, and a body without an ``id`` member.

    Args:
        state: What is known about the POST.
        code: JSON-RPC error code.
        message: Error message.
        data: Optional error data; only a request's response carries it.

    Returns:
        The error response.
    """
    if not state.is_notification_or_reply:
        return json_rpc_error(request_id=state.request_id, code=code, message=message, data=data)
    is_internal = code == INTERNAL_ERROR
    return json_rpc_error(
        request_id=None,
        code=code,
        message="Internal error" if is_internal else message,
        status_code=500 if is_internal else 400,
        include_id=False,
    )


class _PostRuntime(_StatelessRuntime, _SseRuntime):
    """POST endpoint and session handling, inherited by the router runtime."""

    def _sanitize_headers(self, headers: dict[str, str]) -> dict[str, str]:
        """
        Redact sensitive headers and tag the session id for safe logging.

        Args:
            headers: Request headers dictionary

        Returns:
            Dictionary with sensitive values redacted and the Mcp-Session-Id
            value replaced by its log tag
        """
        sensitive = {
            "authorization",
            "proxy-authorization",
            "x-api-key",
            "x-auth-token",
            "x-access-token",
            "cookie",
            "x-csrf-token",
        }

        def _safe(name: str, value: str) -> str:
            lowered = name.lower()
            if lowered in sensitive or lowered.startswith("mcp-param-"):
                return "[REDACTED]"
            if lowered == "mcp-session-id":
                return log_tag(value)
            return value

        return {k: _safe(k, v) for k, v in headers.items()}

    def _parse_and_validate(
        self,
        raw_body: bytes,
    ) -> tuple[dict, str | None, object, object] | Response:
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
            logger.info("Empty body received - returning parse error (-32700)")
            return json_rpc_error(
                request_id=None,
                code=PARSE_ERROR,
                message="Parse error: Empty request body. Send JSON-RPC 2.0 formatted requests.",
            )

        parse_failure = None
        try:
            body = json.loads(raw_body)
            if _nests_too_deep(raw_body, body):
                raise RecursionError
        except ValueError as e:
            parse_failure = (type(e).__name__, f"Parse error: {e}")
        except RecursionError as e:
            parse_failure = (type(e).__name__, "Parse error: JSON nesting too deep")
        if parse_failure is not None:
            logger.warning("JSON parse error: %s", parse_failure[0])
            return json_rpc_error(request_id=None, code=PARSE_ERROR, message=parse_failure[1])

        logger.debug("Request body: %r", body)
        if not isinstance(body, dict):
            logger.warning("Invalid JSON-RPC request: body is a JSON %s, not an object", type(body).__name__)
            return json_rpc_error(
                request_id=None,
                code=INVALID_REQUEST,
                message="Invalid Request: body must be a JSON object",
            )
        method = body.get("method")

        # A client reply (result or error) has "id" but no "method"; the caller
        # correlates it once the session is known.
        if method is None and "id" in body and ("result" in body or "error" in body):
            return (body, None, body["id"], {})

        rejection = self._reject_invalid_request(body, method)
        if rejection is not None:
            return rejection

        request_id = body.get("id")
        params = body.get("params", {})
        return (body, method, request_id, params)

    @staticmethod
    def _reject_invalid_request(body: dict, method: object) -> Response | None:
        """Return a -32600 response when the JSON-RPC version or method is invalid, else None.

        Args:
            body: Parsed JSON-RPC request object.
            method: The body's "method" value.

        Returns:
            The -32600 error response, or None when the request is valid.
        """
        if body.get("jsonrpc") != "2.0":
            logger.warning("Invalid JSON-RPC version: %.80r", body.get("jsonrpc"))
            return json_rpc_error(
                request_id=body.get("id"),
                code=INVALID_REQUEST,
                message="Invalid JSON-RPC version",
            )

        if not isinstance(method, str):
            logger.warning("Invalid JSON-RPC request: method must be a string")
            return json_rpc_error(
                request_id=body.get("id"),
                code=INVALID_REQUEST,
                message="Invalid Request: method must be a string",
            )
        return None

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
            logger.warning("Missing Mcp-Session-Id header for %s (method: %.80r)", context, method)
            return self._missing_session_id_response(missing_description)
        sid_tag = log_tag(sid)
        logger.info("Validating session for %s: %s", context, sid_tag)
        data = await lookup(sid)
        if data is not None and _session_owner_mismatch(data, caller):
            logger.warning("Session owner mismatch for %s: %s", context, sid_tag)
            data = None
        if data is None:
            logger.warning("Session not found or expired for %s: %s", context, sid_tag)
            return self._session_not_found_response(sid)
        logger.info("Session validated for %s: %s", context, sid_tag)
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
        `protocol_version` (negotiated at `initialize` from
        `params.protocolVersion`, else the header, and stored via
        `SessionStore.create()`) rather than re-derived from the per-request
        `MCP-Protocol-Version` header. This prevents a session that
        negotiated a newer version at `initialize` from silently downgrading
        on a later request where the header is absent or older.

        Path 2 (callback-based `session_callbacks`) does NOT
        get this protection today: `MCPSessionData` (the type returned by
        the getter) has no `protocol_version` field, and
        `SessionCallbacks.creator` has no way to receive the negotiated
        version to store it, so Path 2
        always falls back to the re-negotiated `protocol_version` on every
        request, identical to pre-fix behavior. Closing this gap would
        require either a breaking change to the `SessionCallbacks.creator`
        signature (passing the negotiated version to consumer code) or router-owned session
        state with its own lifecycle/eviction concerns that the router does
        not otherwise manage for Path 2; both are out of scope here. The
        negotiated `protocol_version` is also used as-is for
        `initialize` (nothing is stored yet) and for stateless connections
        (Path 3), where there is no session to consult.

        Args:
            method: JSON-RPC method name, or None.
            request: FastAPI Request object.
            is_oauth_connection: True when the connection uses Bearer token auth.
            body: Parsed JSON-RPC request body.
            protocol_version: Negotiated (already clamped) MCP protocol
                version string (from `params.protocolVersion` at initialize,
                else the request header). Used when
                creating a new session so the stored value matches what was
                actually negotiated, and as the fallback effective version
                when no session (or no stored version) is available.
            caller: Caller identity from ``_caller_identity``. Recorded as the
                session owner on initialize (session_store path) and checked
                on later requests. On the callback-based path the owner is derived
                from the ids in ``MCPSessionData``, which the callbacks must persist.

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
        if self.session_callbacks is not None and is_oauth_connection:
            return await self._resolve_callback_session(
                self.session_callbacks, method, request, protocol_version, caller
            )

        # Path 3: stateless — no session to consult, use the header-derived version
        return (None, None, protocol_version)

    def _log_new_connection(self, is_oauth_connection: bool) -> None:
        """Log the authentication and session mode of a connection that sent initialize.

        Args:
            is_oauth_connection: True when the connection uses Bearer token auth.
        """
        sessions_enabled = self.session_callbacks is not None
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
            protocol_version: Negotiated protocol version (initialize params, else header).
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
            store.peek,
            "session_store",
            "Mcp-Session-Id header required. Call initialize first.",
            caller,
        )
        if isinstance(result, JSONResponse):
            return result
        active_session_id, session_protocol_version = result
        if await store.get(active_session_id) is None:
            logger.warning("Session expired before refresh: %s", log_tag(active_session_id))
            return self._session_not_found_response(active_session_id)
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
            MCPError: Code -32602 when clientInfo and capabilities are oversized. Also raised when the
                store did not persist the owner, or when update() refuses the
                session (for example a per-caller session limit, code -32000). The created
                session is deleted before the error propagates. Anonymous callers also go
                through update() so a per-caller limit applies, but skip the owner check.
        """
        init_params = body.get("params", {})
        client_info = init_params.get("clientInfo", {})
        capabilities = init_params.get("capabilities", {})
        _check_client_params_size(client_info, capabilities)
        store_new = await store.create(
            protocol_version=protocol_version,
            client_info=client_info,
            capabilities=capabilities,
        )
        if caller is None:
            logger.warning(
                "session_store: initialize without a caller identity; session %s is unbound",
                log_tag(store_new.session_id),
            )
        else:
            store_new.owner = caller
        try:
            await store.update(store_new)
            persisted = await store.get(store_new.session_id) if caller is not None else None
        except BaseException:
            await _delete_session_quietly(store.delete, store_new.session_id)
            raise
        if caller is not None and (persisted is None or persisted.owner != caller):
            await _delete_session_quietly(store.delete, store_new.session_id)
            raise MCPError(
                code=INTERNAL_ERROR,
                message="Session store did not persist the session owner",
            )
        logger.info("session_store: new session created via initialize: %s", log_tag(store_new.session_id))
        return store_new.session_id

    async def _resolve_callback_session(
        self,
        callbacks: SessionCallbacks,
        method: str | None,
        request: Request,
        protocol_version: str,
        caller: str | None,
    ) -> tuple[str | None, str | None, str] | JSONResponse:
        """Create a callback-managed session on initialize, otherwise validate the Mcp-Session-Id header.

        MCPSessionData has no protocol_version field (unlike SessionStore's
        Session), so callback-based sessions cannot persist the negotiated
        version; the version negotiated for the current request is always used. The active session id
        is intentionally not tracked here.

        Args:
            callbacks: Session callbacks of the router.
            method: JSON-RPC method name, or None.
            request: FastAPI Request object.
            protocol_version: Negotiated protocol version (initialize params, else header).
            caller: Caller identity checked against the session owner.

        Returns:
            Tuple (None, session_id_to_return, protocol_version), or a JSONResponse on failure.
        """
        if method == "initialize":
            created = await self._create_callback_session(callbacks, request, caller, via_initialize=True)
            if isinstance(created, JSONResponse):
                return created
            return (None, created[0], protocol_version)
        result = await self._validate_session_header(
            request,
            method,
            callbacks.getter,
            "OAuth connection",
            "Mcp-Session-Id header required for OAuth connections. Call initialize first.",
            caller,
        )
        if isinstance(result, JSONResponse):
            return result
        return (None, None, protocol_version)

    def _stream_tools_call(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        method_params: dict,
        request_id: object,
        active_session_id: str | None,
        session_id_to_return: str | None,
        protocol_version: str,
        excluded_tools: Collection[str] | None = None,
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
            active_session_id: Current session ID.
            session_id_to_return: Session ID for the response header, or None.
            protocol_version: Negotiated MCP protocol version string.
            excluded_tools: Tool names already resolved from tool_filter for this request, or None.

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
            active_session_id,
            protocol_version,
            stream,
            excluded_tools,
        )
        run = asyncio.ensure_future(self._run_streamed_tools_call(call, stream))
        self._hold_tool_call(run)
        self._clear_cancellation_when_done(run, active_session_id, request_id)

        def _close() -> None:
            stream.close()
            flush = stream.flush = asyncio.ensure_future(self._flush_leftovers(stream, active_session_id, request_id))
            self._hold_task(flush)

        return _CleanupStreamingResponse(stream.frames(), _close, self._sse_headers(session_id_to_return))

    async def _run_streamed_tools_call(self, call: _MethodCall, stream: _RequestStream) -> None:
        """Run the call, put its final response on the stream, and end the stream on every exit.

        Args:
            call: The tools/call routed call.
            stream: The request stream the final frame goes onto.
        """
        keepalive = None
        if self.session_store is not None and call.active_session_id is not None:
            keepalive = asyncio.ensure_future(_keep_session_alive(self.session_store, call.active_session_id))
        try:
            try:
                final = await self._streamed_final_message(call, stream)
            finally:
                if keepalive is not None:
                    keepalive.cancel()
                    await asyncio.gather(keepalive, return_exceptions=True)
            if final is not None and not await stream.send(final):
                logger.warning(
                    "Client disconnected; response for request %.80r dropped before delivery", call.request_id
                )
        finally:
            stream.end_nowait()

    async def _streamed_final_message(self, call: _MethodCall, stream: _RequestStream) -> dict | None:
        """Dispatch the call and build the final JSON-RPC message.

        Args:
            call: The tools/call routed call.
            stream: The request stream the call writes to; the runner ends it.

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
                call.active_session_id,
                call.protocol_version,
                stream,
                call.excluded_tools,
            )
            if isinstance(dispatched, Response):
                return json.loads(self._response_text(dispatched))
            return {"jsonrpc": "2.0", "id": request_id, "result": dispatched}
        except MCPError as e:
            logger.warning("MCP protocol error: %.80r (code: %s)", e.message, e.code)
            return _error_frame(request_id, e.code, e.message, e.data)
        except asyncio.CancelledError:
            logger.info("tools/call %.80r cancelled; ending stream without a response", request_id)
            current = asyncio.current_task()
            if current is not None and current.cancelling() > 0:
                raise
            return None
        except Exception as e:
            logger.error("Internal error: %s", type(e).__name__, exc_info=True)
            return _error_frame(request_id, INTERNAL_ERROR, "Internal error")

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
                    "Failed to move undelivered message to the session queue for request %.80r",
                    request_id,
                    exc_info=True,
                )

    def _validate_protocol_version(
        self,
        header_version: str | None,
        method: str | None,
        params: object,
    ) -> str:
        """Negotiate the protocol version for a legacy request.

        On `initialize`, a non-empty string `params.protocolVersion` wins over
        the header and never raises (see `_negotiate_initialize_version`).
        Otherwise a missing header defaults to "2025-03-26" for backward
        compatibility, and a present header must name a supported legacy
        version exactly: the transport spec requires 400 for an invalid or
        unsupported header, so it is never clamped.

        Args:
            header_version: Raw header value, or None when header is absent.
            method: JSON-RPC method name, or None.
            params: Parsed JSON-RPC params.

        Returns:
            The negotiated protocol version string.

        Raises:
            MCPError: -32602 if initialize `protocolVersion` is not a string.
            _UnsupportedVersionHeader: -32602 if the header names no supported legacy version.
        """
        if method == "initialize" and isinstance(params, dict) and "protocolVersion" in params:
            requested = params["protocolVersion"]
            if not isinstance(requested, str):
                raise MCPError(code=INVALID_PARAMS, message="Invalid params: protocolVersion must be a string")
            if requested:
                return _negotiate_initialize_version(requested)
        protocol_version = header_version
        logger.debug("MCP-Protocol-Version header: %.80r", protocol_version)
        if not protocol_version:
            logger.info(
                "Missing MCP-Protocol-Version header, assuming %s for backwards compatibility", _LOWEST_LEGACY_VERSION
            )
            return _LOWEST_LEGACY_VERSION
        if _is_unsupported_legacy_header(protocol_version):
            raise _UnsupportedVersionHeader(protocol_version)
        return protocol_version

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
            responses return HTTP 200 with result field. Protocol errors
            return HTTP 200 with error field (JSON-RPC convention), except an
            unsupported MCP-Protocol-Version header, which returns HTTP 400.

        Status Codes:
            - 200: Successful JSON-RPC response or JSON-RPC error, as JSON or an SSE stream
            - 202: Accepted, empty body: a client JSON-RPC response or a
              notification (a message with a method and no id), or a
              JSON-mode call cancelled via notifications/cancelled
            - 400: Invalid request (missing session ID when required), or an
              MCP-Protocol-Version header naming no supported version (-32602)
            - 401: Authentication required or identity not found
            - 403: Origin header not allowed (see allowed_origins)
            - 404: Session terminated, expired, or unknown (stateful mode)
            - 400/500: A notification or client reply whose handling fails gets HTTP 500 for an
              unexpected exception or INTERNAL_ERROR, HTTP 400 for any other MCPError, each with a
              JSON-RPC error body without an ``id``; a request keeps -32603 at HTTP 200
            - 500: Internal server error (session creation failures)

        Stateless Requests (2026-07-28 and later):
            - Classified after the body is parsed: a date-shaped version at or
              above 2026-07-28 in MCP-Protocol-Version (else
              params._meta["io.modelcontextprotocol/protocolVersion"]), or a
              non-date version when that _meta key is present
            - No session is read or created and Mcp-Session-Id is ignored and
              never returned
            - Every failure below is HTTP 400 and echoes the request id, in
              this order: missing MCP-Protocol-Version (-32020);
              unsupported version (-32022, data supported/requested);
              missing or malformed params._meta, protocolVersion, or
              clientCapabilities (-32602); header differs from _meta version
              (-32020); missing or different Mcp-Method (-32020); missing or different
              Mcp-Name for tools/call, prompts/get, resources/read, and (with
              a router built with ``tasks=``) tasks/get, tasks/update,
              tasks/cancel (-32020);
              Mcp-Param-* disagreeing with x-mcp-header arguments (-32020);
              invalid _meta logLevel (-32602)
            - A method outside the routable set (initialize, ping,
              logging/setLevel, subscriptions, unconfigured features) is
              HTTP 404 with -32601; notifications are 202
            - Results carry resultType, and cacheable ones ttlMs and cacheScope
            - DELETE with such a version header is HTTP 405 with ``Allow: POST``, before
              authentication; GET gets the same only with SessionConfig(legacy_sse=True).
              Without it no GET route exists and Starlette answers every GET with its own
              405 (``Allow: DELETE``)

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
            - The check runs only for requests (a body with `id` and `method`); a
              client reply always gets 202 and is correlated, and a notification
              whose header cannot be negotiated gets 202 and is not dispatched
            - On "initialize" a string `params.protocolVersion` is negotiated
              and wins over the header; a non-string value returns -32602
            - Otherwise the MCP-Protocol-Version header is checked on every request
            - Missing header defaults to "2025-03-26" for backward compatibility
            - A present header must name a supported version exactly
              ("2025-11-25", "2025-06-18", "2025-03-26"); any other value gets
              HTTP 400 with JSON-RPC error -32602 naming the version, as the
              transport spec requires for an invalid or unsupported header
            - For `session_store`-backed stateful sessions, methods after
              "initialize" use the protocol version stored on the session at
              initialize time (from `params.protocolVersion`, else the header)
              rather than re-negotiating on every request, preventing a session from silently downgrading
              if a later request omits or lowers the header. Stateless
              connections, and callback-based (`session_callbacks`)
              sessions, always use the header-derived
              version (see `_resolve_session` docstring for why the latter
              is not yet covered).

        Error Handling:
            - MCPError: Returns JSON-RPC error response with error code; for a notification or
              client reply, HTTP 500 (INTERNAL_ERROR) or 400 with an id-less error body
            - ToolError: Returns tool result with isError: true
            - Exception: Returns JSON-RPC error -32603 (Internal error); for a notification or
              client reply, HTTP 500 with an id-less "Internal error" body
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
        # Both checks run outside the error handling below: a validator exception is not
        # a JSON-RPC error, so it propagates to FastAPI.
        credentials = await self._authenticate_post(request)
        if isinstance(credentials, Response):
            return credentials
        api_key, bearer_token = credentials

        return await self._process_post_guarded(request, background_tasks, api_key, bearer_token)

    async def _process_post_guarded(
        self, request: Request, background_tasks: BackgroundTasks, api_key: str | None, bearer_token: str | None
    ) -> Response:
        """Process an authenticated POST, turning processing failures into JSON-RPC replies.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks injected into tool handlers.
            api_key: Value from the X-API-Key header, or None.
            bearer_token: Bearer token from the Authorization header, or None.

        Returns:
            The response for the request.
        """
        state = _PostState()
        try:
            return await self._process_post(request, background_tasks, state, api_key, bearer_token)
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
            logger.warning("MCP protocol error: %.80r (code: %s)", e.message, e.code)
            return _failure_response(state, e.code, e.message, e.data)
        except Exception as e:
            # Unexpected errors return Internal error
            logger.error("Internal error: %s", type(e).__name__, exc_info=True)
            return _failure_response(state, INTERNAL_ERROR, "Internal error", None)

    async def _authenticate_post(self, request: Request) -> tuple[str | None, str | None] | Response:
        """Check Origin, then credentials, for a POST.

        Origin comes before auth so a rebinding page learns nothing about credentials.

        Args:
            request: FastAPI Request object.

        Returns:
            Tuple (api_key, bearer_token) when authenticated, or the 403 or 401 response.
        """
        logger.info("Received MCP request")
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug("Request headers: %s", self._sanitize_headers(dict(request.headers)))

        forbidden = self._forbidden_origin_response(request)
        if forbidden is not None:
            return forbidden
        api_key, bearer_token, is_valid = await _check_authentication(request, self.auth_validator)
        if not is_valid:
            logger.warning("Unauthenticated POST request to MCP endpoint")
            return self._unauthenticated_response(_missing_validator_hint(request, self.auth_validator))
        return api_key, bearer_token

    async def _read_limited_body(self, request: Request) -> bytes | Response:
        """Read the request body, refusing one over ``max_body_bytes``.

        Rejects on Content-Length without reading; otherwise stops reading once the
        running total passes the limit. The bytes are cached on the request so a tool
        handler can still await ``request.body()``.

        Args:
            request: FastAPI Request object.

        Returns:
            The body bytes, or the 413 response.
        """
        limit = self._max_body_bytes
        if limit is None:
            return await request.body()
        declared = request.headers.get("content-length", "").lstrip("0") or "0"
        # A digit string longer than the limit's is over it; int() rejects strings past 4300 digits.
        if declared.isascii() and declared.isdigit() and (len(declared) > len(str(limit)) or int(declared) > limit):
            logger.info("Rejected POST with Content-Length %.20s over the body limit", declared)
            return self._body_too_large_response()
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > limit:
                logger.info("Rejected POST whose body passed the %d-byte limit", limit)
                return self._body_too_large_response()
            chunks.append(chunk)
        body = b"".join(chunks)
        # Starlette serves request.body() and request.stream() from this cache.
        request._body = body
        return body

    async def _read_and_parse(self, request: Request) -> tuple[dict, str | None, object, object] | Response:
        """Read the body within the size limit, then parse it.

        Args:
            request: FastAPI Request object.

        Returns:
            Tuple (body, method, request_id, params) on success, or a Response
            for a body over the limit, a parse failure, or a client response.
        """
        raw_body = await self._read_limited_body(request)
        if isinstance(raw_body, Response):
            return raw_body
        return self._parse_and_validate(raw_body)

    async def _process_post(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        state: "_PostState",
        api_key: str | None,
        bearer_token: str | None,
    ) -> Response:
        """Parse an authenticated POST, then route it to the stateless or the session-based flow.

        A legacy-version POST goes to _process_legacy_post, which runs the protocol version check
        only for a request or notification: a client reply is always accepted, and a notification
        with an unnegotiable header gets 202 without being dispatched.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks injected into tool handlers.
            state: Receives the parsed body for the caller's error responses.
            api_key: Value from the X-API-Key header, or None.
            bearer_token: Bearer token from the Authorization header, or None.

        Returns:
            The response for the request.
        """
        # 1. Size limit, then parse
        parsed = await self._read_and_parse(request)
        if isinstance(parsed, Response):
            return parsed
        body, method, request_id, params = parsed
        state.body = body

        # 2. Stateless protocol versions are served without a session
        if _is_stateless_request(request.headers.get("MCP-Protocol-Version"), params):
            return await self._handle_stateless(
                request,
                background_tasks,
                body,
                method,
                request_id,
                params if isinstance(params, dict) else {},
                _caller_identity(request, api_key, bearer_token),
            )

        # 3a. Legacy params must be an object; a notification (no `id` member) is dropped, not answered
        if not isinstance(params, dict):
            logger.warning("Invalid JSON-RPC request: params is a %s, not an object", type(params).__name__)
            if "id" not in body:
                return Response(status_code=202)
            return json_rpc_error(
                request_id=request_id,
                code=INVALID_PARAMS,
                message="Invalid params: params must be an object",
            )

        # 3b. Protocol version, then the reply or the session call
        return await self._process_legacy_post(
            request, background_tasks, body, method, request_id, params, api_key, bearer_token
        )

    async def _process_legacy_post(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        body: dict,
        method: str | None,
        request_id: object,
        params: dict,
        api_key: str | None,
        bearer_token: str | None,
    ) -> Response:
        """Serve a legacy-version POST: a client reply, or a version-checked request or notification.

        The protocol version check runs only for a request or notification. A client reply is
        always accepted and correlated. A notification whose header cannot be negotiated gets 202
        and is not dispatched; a request with an unsupported header gets HTTP 400 with -32602.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks injected into tool handlers.
            body: Parsed JSON-RPC body.
            method: JSON-RPC method, or None for a client reply.
            request_id: JSON-RPC request ID.
            params: Parsed params from the body.
            api_key: Value from the X-API-Key header, or None.
            bearer_token: Bearer token from the Authorization header, or None.

        Returns:
            The response for the reply, notification, or request.

        Raises:
            MCPError: -32602 for an initialize whose `params.protocolVersion` is not a string.
        """
        if method is None:
            return await self._handle_client_reply(request, body, api_key, bearer_token)
        try:
            protocol_version = self._validate_protocol_version(
                request.headers.get("MCP-Protocol-Version"), method, params
            )
        except _UnsupportedVersionHeader as e:
            if "id" not in body:
                logger.warning("Dropping notification %.80r: unsupported MCP-Protocol-Version header", method)
                return self._accepted_response()
            logger.warning("Rejected request: %.80r (code: %s)", e.message, e.code)
            return json_rpc_error(request_id, e.code, e.message, e.data, status_code=400)
        except MCPError:
            if "id" in body:
                raise
            logger.warning("Dropping notification %.80r: invalid protocol version", method)
            return self._accepted_response()
        return await self._handle_session_call(
            request, background_tasks, body, method, request_id, params, protocol_version, api_key, bearer_token
        )

    async def _scoped_call_gate(
        self, request: Request, params: dict, request_id: object, active_session_id: str | None
    ) -> tuple[Collection[str] | None, Response | None]:
        """Resolve tool_filter early and check scopes for a tools/call of a scoped tool.

        The call is tracked for cancellation before the filter is awaited. Every exit
        other than a pass clears the tracked key; on a pass the handler clears it.

        Args:
            request: The request passed to tool_filter and the scope reader.
            params: Parsed tools/call params.
            request_id: JSON-RPC request id.
            active_session_id: The session id, or None without a session.

        Returns:
            (None, None) for an unknown or unscoped tool, which the handler filters itself;
            (exclusions, None) when a scoped call passes; (None, response) when it is rejected.

        Raises:
            Exception: Whatever tool_filter or the scope reader raised, after the span records it.
        """
        tool_name = params.get("name")
        tool = self.registry._get_tool(tool_name) if isinstance(tool_name, str) else None
        if tool is None or not tool.scopes:
            return None, None
        cancel_key = self._track_cancellation(active_session_id, request_id)
        handed_off = False
        try:
            try:
                excluded = await self._excluded_by_filter(request)
            except Exception as e:
                self._record_failed_tools_call(params, e)
                raise
            rejection = self._checked_scope(request, params, request_id, excluded)
            if rejection is not None:
                return None, rejection
            handed_off = True
            return excluded, None
        finally:
            if not handed_off and cancel_key is not None and self._progress_tracker is not None:
                self._progress_tracker.clear_cancellation(cancel_key)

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
        lookup = (
            self.session_store.peek
            if self.session_store is not None
            else (self.session_callbacks.getter if self.session_callbacks is not None else None)
        )
        if lookup is not None and reply_sid:
            reply_session = await lookup(reply_sid)
            if reply_session is not None and _session_owner_mismatch(
                reply_session, _caller_identity(request, api_key, bearer_token)
            ):
                logger.warning("Ignoring client reply from non-owner for session: %s", log_tag(reply_sid))
                return self._accepted_response()
            if reply_session is not None and self.session_store is not None:
                await self.session_store.get(reply_sid)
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
            protocol_version: Negotiated protocol version (initialize params, else header).
            api_key: Value from the X-API-Key header, or None.
            bearer_token: Bearer token from the Authorization header, or None.

        Returns:
            The JSON-RPC response in the negotiated transport, or the 202 accepted response.
        """
        # Notifications (method, no id) never get a JSON-RPC reply. Known ones
        # are handled by dispatch once the session resolves; any other is
        # accepted and ignored without touching session state.
        if "id" not in body and method not in _HANDLED_NOTIFICATIONS:
            logger.debug("Ignoring unhandled notification: %.80r", method)
            return self._accepted_response()

        # 4. OTel counter
        logger.info("Processing method: %.80r (id: %.80r)", method, request_id)
        if self._request_counter is not None:
            with contextlib.suppress(Exception):  # Meter failure must not break request handling
                # Unroutable names are client-chosen; a fixed label keeps metric cardinality bounded.
                self._request_counter.add(1, {"rpc.method": method if method in self._method_handlers else "unknown"})

        # 5. Session
        is_oauth_connection = bearer_token is not None
        caller = _caller_identity(request, api_key, bearer_token)
        session_result = await self._resolve_session(
            method, request, is_oauth_connection, body, protocol_version, caller
        )
        if isinstance(session_result, Response):
            return session_result
        active_session_id, session_id_to_return, effective_protocol_version = session_result

        # 5b. Scope check: tool_filter runs first, once, and only for a scoped tool
        excluded: Collection[str] | None = None
        if method == "tools/call":
            excluded, rejection = await self._scoped_call_gate(request, params, request_id, active_session_id)
            if rejection is not None:
                return rejection

        # 6. Dispatch
        if method == "tools/call" and self._wants_sse(request):
            return self._stream_tools_call(
                request,
                background_tasks,
                params,
                request_id,
                active_session_id,
                session_id_to_return,
                effective_protocol_version,
                excluded,
            )
        dispatch_result = await self._dispatch_method(
            method,
            params,
            request_id,
            request,
            background_tasks,
            active_session_id,
            effective_protocol_version,
            excluded_tools=excluded,
        )
        if isinstance(dispatch_result, Response):
            return dispatch_result

        # 7. Format
        logger.info("Returning successful response for method: %.80r", method)
        return self._format_response(dispatch_result, request_id, request, session_id_to_return)
