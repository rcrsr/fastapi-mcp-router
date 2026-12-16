"""Stateless layer of the runtime: stateless dispatch, stateless tools/call, and subscriptions/listen."""

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncGenerator, Collection
from dataclasses import dataclass, field
from typing import cast

from fastapi import BackgroundTasks, Request
from starlette.responses import Response

import fastapi_mcp_router.session_store as session_store_module
from fastapi_mcp_router.exceptions import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    METHOD_NOT_FOUND,
    MISSING_REQUIRED_CLIENT_CAPABILITY,
    SERVER_ERROR,
    MCPError,
)
from fastapi_mcp_router.protocol import (
    _is_wire_id,
    json_rpc_error,
    json_rpc_response,
)
from fastapi_mcp_router.resources import _check_uri_length
from fastapi_mcp_router.runtime_methods import _MethodsRuntime
from fastapi_mcp_router.runtime_sse import _refresh_session, _StoreFailures
from fastapi_mcp_router.runtime_tasks import _TASKS_NOTIFICATION_METHOD
from fastapi_mcp_router.session_store import SessionStore, _check_client_params_size, _session_refresh_seconds
from fastapi_mcp_router.stateless import (
    _META_CLIENT_CAPABILITIES,
    _META_PREFIX,
    _stateless_rejection,
)
from fastapi_mcp_router.streams import (
    _CleanupStreamingResponse,
    _CommitStream,
    _error_frame,
    _RequestStream,
)
from fastapi_mcp_router.tasks import (
    TaskRecord,
    _TaskSupervisor,
)

# Keep the router logger name: caplog tests and operators filter on it.
logger = logging.getLogger("fastapi_mcp_router.router")


# subscriptions/listen notification filter keys -> the list_changed method each enables.
_LISTEN_LIST_CHANGED_KEYS: dict[str, str] = {
    "toolsListChanged": "notifications/tools/list_changed",
    "promptsListChanged": "notifications/prompts/list_changed",
    "resourcesListChanged": "notifications/resources/list_changed",
}
_LISTEN_ACK_METHOD = "notifications/subscriptions/acknowledged"
_META_SUBSCRIPTION_ID = f"{_META_PREFIX}subscriptionId"
_LISTEN_POLL_SECONDS = 1.0
"""Seconds between listen-session queue polls; module-level so tests can shorten it."""
_LISTEN_KEEPALIVE_SECONDS = 30.0
"""Seconds between listen keepalive comments, which also refresh the session TTL."""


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
        agreed_task_set: The agreed task ids as a set, for delivery checks.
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
    agreed_task_set: frozenset[str] = frozenset()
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
            return isinstance(message_params, dict) and message_params.get("taskId") in self.agreed_task_set
        return method in self.wanted_methods

    def frames_for(self, messages: list[dict]) -> list[str]:
        """Return the SSE frames for the deliverable messages, tagged with the subscription ID."""
        return [self.frame(self.with_subscription_id(m)) for m in messages if self.deliverable(m)]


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
            return json_rpc_error(
                request_id, INVALID_PARAMS, f"Invalid params: {key} must be a boolean", status_code=400
            )
    if "resourceSubscriptions" not in notifications:
        return None
    uris = notifications["resourceSubscriptions"]
    if not isinstance(uris, list) or not all(isinstance(uri, str) for uri in uris):
        return json_rpc_error(
            request_id,
            INVALID_PARAMS,
            "Invalid params: resourceSubscriptions must be an array of strings",
            status_code=400,
        )
    if len(uris) > session_store_module._SUBSCRIPTIONS_MAX:
        return json_rpc_error(
            request_id,
            INVALID_PARAMS,
            f"Subscription limit exceeded (max {session_store_module._SUBSCRIPTIONS_MAX})",
            status_code=400,
        )
    try:
        for uri in uris:
            _check_uri_length(uri)
    except MCPError as e:
        return json_rpc_error(request_id, e.code, e.message, e.data, status_code=400)
    return None


def _listen_client_params_rejection(request_id: object, meta: dict) -> Response | None:
    """Reject a subscriptions/listen request whose clientInfo and capabilities are too large to store.

    Args:
        request_id: JSON-RPC request ID.
        meta: The ``_meta`` object of the params.

    Returns:
        The JSON-RPC error response when the size cap is exceeded, or None when within it.
    """
    try:
        _check_client_params_size(meta.get(f"{_META_PREFIX}clientInfo"), meta[_META_CLIENT_CAPABILITIES])
    except MCPError as e:
        return json_rpc_error(request_id, e.code, e.message, e.data, status_code=400)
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


async def _wait_for_tick(store: SessionStore, session_id: str, failures: _StoreFailures) -> list[dict]:
    """Wait up to one listen tick for queued messages; an early return or failed wait sleeps out the tick.

    The sleep keeps a store whose wait returns at once, or keeps failing, from spinning the stream.
    As on the legacy GET stream, a failed wait is logged and retried next tick, and
    ``_SSE_MAX_STORE_FAILURES`` consecutive failures re-raise the last one.

    Args:
        store: The session store.
        session_id: Listen session to wait on.
        failures: Consecutive-failure counter, reset on success.

    Returns:
        The queued messages, or an empty list when the tick passed without any or the wait failed.
    """
    started = time.monotonic()
    try:
        messages = await store.wait_for_messages(session_id, _LISTEN_POLL_SECONDS)
    except Exception as e:
        if failures.record(e, "wait_for_messages", "next tick", session_id):
            raise
        messages = []
    else:
        failures.reset()
    if not messages:
        await asyncio.sleep(max(0.0, _LISTEN_POLL_SECONDS - (time.monotonic() - started)))
    return messages


class _StatelessRuntime(_MethodsRuntime):
    """Stateless layer: 2026-07-28 request handling and subscriptions/listen streams."""

    async def _stateless_call_outcome(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        params: dict,
        request_id: object,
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
                None,
                protocol_version,
                stream,
                excluded_tools,
                caller,
            )
        except MCPError as e:
            logger.warning("MCP protocol error: %.80r (code: %s)", e.message, e.code)
            status = 400 if e.code == MISSING_REQUIRED_CLIENT_CAPABILITY else 200
            return json_rpc_error(request_id, e.code, e.message, e.data, status_code=status)
        except Exception as e:
            logger.error("Internal error: %s", type(e).__name__, exc_info=True)
            return json_rpc_error(request_id, INTERNAL_ERROR, "Internal error")
        if isinstance(dispatched, Response):
            return dispatched
        return json_rpc_response(request_id, self._stamp_stateless_result("tools/call", dispatched))

    async def _serve_stateless_tools_call(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        params: dict,
        request_id: object,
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
        result is discarded. ``shutdown()`` cancels the task only after the
        first notification commits the response to SSE; an uncommitted call
        runs to completion and returns JSON.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks for async operations.
            params: Validated tools/call params.
            request_id: JSON-RPC request ID.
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
                protocol_version,
                None,
                excluded_tools,
                caller,
            )

        stream = _CommitStream()

        task = asyncio.ensure_future(
            self._run_committing_call(
                request, background_tasks, params, request_id, protocol_version, stream, excluded_tools, caller
            )
        )
        self._hold_task(task)
        stream.on_commit = lambda: self._track_tool_call(task)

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

    async def _run_committing_call(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        params: dict,
        request_id: object,
        protocol_version: str,
        stream: _CommitStream,
        excluded_tools: Collection[str] | None,
        caller: str | None,
    ) -> Response:
        """Run a stateless tools/call and finish its stream if the call committed it.

        A committed stream gets the final response frame and an end marker on every
        exit. When the task is cancelled (shutdown or disconnect) it gets only the
        end marker, queued without waiting, and the cancellation propagates.

        Args:
            request: FastAPI Request object.
            background_tasks: FastAPI BackgroundTasks for async operations.
            params: Validated tools/call params.
            request_id: JSON-RPC request ID.
            protocol_version: Requested stateless protocol version.
            stream: The commit-on-first-message stream the call writes to.
            excluded_tools: Tool names ``tool_filter`` hid for this request.
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            The call's outcome response.
        """
        try:
            outcome = await self._stateless_call_outcome(
                request, background_tasks, params, request_id, protocol_version, stream, excluded_tools, caller
            )
            if stream.committed and not await stream.send(json.loads(self._response_text(outcome))):
                logger.warning("Client disconnected; response for request %.80r dropped before delivery", request_id)
        finally:
            if stream.committed:
                stream.end_nowait()
        return outcome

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

        When the router was built with ``tasks=``, ``notifications.taskIds`` opts in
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
            raise MCPError(METHOD_NOT_FOUND, "Method not found: subscriptions/listen")
        store = self.session_store
        rejection = self._listen_rejection(request, params, request_id)
        if rejection is not None:
            return rejection
        state = self._listen_state(store, params, request_id, caller)

        # The slot is reserved before the first await so concurrent opens cannot overshoot the cap.
        if not self._reserve_listen_slot(caller):
            return json_rpc_error(
                request_id, SERVER_ERROR, "Too many open subscriptions/listen streams", status_code=429
            )
        # Register before the first await so no change made while ownership is being read is missed.
        for task_id in state.requested_task_ids:
            self.task_feeds.setdefault(task_id, []).append(state.task_feed)
        try:
            await self._open_listen_session(state, request, params)
        except MCPError as e:
            await self._abort_listen(state)
            logger.warning("MCP protocol error: %.80r (code: %s)", e.message, e.code)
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
            return json_rpc_error(
                None, INVALID_REQUEST, "Invalid request: id must be a string or integer", status_code=400
            )
        notifications = params.get("notifications")
        if not isinstance(notifications, dict):
            return json_rpc_error(
                request_id, INVALID_PARAMS, "Invalid params: notifications must be an object", status_code=400
            )
        rejection = _listen_notifications_rejection(request_id, notifications)
        if rejection is None:
            rejection = self._listen_task_ids_rejection(params, request_id, notifications)
        if rejection is None and "text/event-stream" not in request.headers.get("Accept", ""):
            rejection = json_rpc_error(
                request_id, INVALID_REQUEST, "subscriptions/listen requires Accept: text/event-stream", status_code=400
            )
        if rejection is None:
            rejection = _listen_client_params_rejection(request_id, params["_meta"])
        return rejection

    def _listen_task_ids_rejection(self, params: dict, request_id: object, notifications: dict) -> Response | None:
        """Validate ``notifications.taskIds``, which only applies when the router was built with ``tasks=``.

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
            return json_rpc_error(
                request_id, INVALID_PARAMS, "Invalid params: taskIds must be an array of strings", status_code=400
            )
        if len(raw_task_ids) > session_store_module._SUBSCRIPTIONS_MAX:
            return json_rpc_error(
                request_id,
                INVALID_PARAMS,
                f"Subscription limit exceeded (max {session_store_module._SUBSCRIPTIONS_MAX})",
                status_code=400,
            )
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
        state.agreed_task_set = frozenset(state.agreed_task_ids)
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
                owned_records[task_id] = await cast(_TaskSupervisor, self._task_supervisor).get(task_id, state.caller)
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
        wait_failures = _StoreFailures()
        refresh_failures = _StoreFailures()
        refresh_seconds = _session_refresh_seconds(state.store, _LISTEN_KEEPALIVE_SECONDS)
        try:
            while not self.shutdown_event.is_set():
                pending_tasks = state.task_feed[:]
                del state.task_feed[:]
                for frame in state.frames_for(pending_tasks):
                    yield frame
                for frame in state.frames_for(await _wait_for_tick(state.store, state.listen_id, wait_failures)):
                    yield frame
                if time.monotonic() - last_keepalive >= refresh_seconds:
                    last_keepalive = time.monotonic()
                    if not await _refresh_session(state.store, state.listen_id, refresh_failures):
                        break
                    yield ": keepalive\n\n"
        except MCPError as e:
            logger.warning("Listen stream ended by store error: %.80r (code: %s)", e.message, e.code)
            yield state.frame(_error_frame(request_id, e.code, e.message, e.data))
            return
        except Exception:
            logger.exception("Listen stream ended by unexpected store error")
            yield state.frame(_error_frame(request_id, INTERNAL_ERROR, "Internal error"))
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
            caller: Identity from ``_caller_identity``, or None for anonymous.

        Returns:
            The 202 accepted response for replies and notifications, a JSON-RPC
            error response, or the stamped result in the negotiated transport.
        """
        if method is None or "id" not in body:
            return self._accepted_response()

        excluded = await self._stateless_excluded(method, request)
        rejection = _stateless_rejection(
            request.headers, method, params, self.registry, excluded, tasks_enabled=self._task_supervisor is not None
        )
        if rejection is not None:
            code, message, data = rejection
            logger.warning("Rejected stateless request: %.80r (code: %s)", message, code)
            return json_rpc_error(request_id, code, message, data, status_code=400)

        logger.info("Processing stateless method: %.80r (id: %.80r)", method, request_id)
        routable = method in self._stateless_routable_methods()
        self._count_stateless_request(method, routable)
        early_rejection = (
            json_rpc_error(request_id, METHOD_NOT_FOUND, f"Method not found: {method}", status_code=404)
            if not routable
            else (self._checked_scope(request, params, request_id, excluded) if method == "tools/call" else None)
        )
        if early_rejection is not None:
            return early_rejection

        stateless_version = request.headers["MCP-Protocol-Version"].strip()
        if method == "subscriptions/listen":
            return await self._serve_subscriptions_listen(request, params, request_id, caller)
        if method == "tools/call":
            return await self._serve_stateless_tools_call(
                request, background_tasks, params, request_id, stateless_version, excluded, caller
            )
        return await self._dispatch_stateless(
            request, background_tasks, method, request_id, params, stateless_version, caller
        )

    async def _stateless_excluded(self, method: str, request: Request) -> Collection[str] | None:
        """Resolve ``tool_filter`` once for a stateless tools/call.

        Args:
            method: JSON-RPC method of the request.
            request: The request passed to ``tool_filter``.

        Returns:
            A frozenset (which keeps "no exclusions" distinct from "not resolved"), or None when
            the method is not tools/call or there is no filter.
        """
        if method == "tools/call":
            return await self._excluded_by_filter(request)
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
                None,
                stateless_version,
                caller=caller,
            )
        except MCPError as e:
            if e.code != MISSING_REQUIRED_CLIENT_CAPABILITY:
                raise
            logger.warning("MCP protocol error: %.80r (code: %s)", e.message, e.code)
            return json_rpc_error(request_id, e.code, e.message, e.data, status_code=400)
        if isinstance(dispatch_result, Response):
            return dispatch_result
        return self._format_response(self._stamp_stateless_result(method, dispatch_result), request_id, request, None)
