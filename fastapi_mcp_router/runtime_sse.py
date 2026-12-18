"""SSE layer of the runtime: the legacy GET stream, its event feed, and session DELETE."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import cast

from fastapi import BackgroundTasks, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.responses import Response

from fastapi_mcp_router.auth import (
    _caller_identity,
    _check_authentication,
    _missing_validator_hint,
    _session_owner_mismatch,
)
from fastapi_mcp_router.exceptions import INTERNAL_ERROR, MCPError
from fastapi_mcp_router.runtime_base import _RuntimeBase
from fastapi_mcp_router.session_store import SessionStore, _session_refresh_seconds
from fastapi_mcp_router.stateless import _is_stateless_request
from fastapi_mcp_router.streams import _CleanupStreamingResponse, _error_frame
from fastapi_mcp_router.telemetry import log_tag
from fastapi_mcp_router.types import MCPSessionData, SessionCallbacks, SessionGetter, _format_owner

# Keep the router logger name: caplog tests and operators filter on it.
logger = logging.getLogger("fastapi_mcp_router.router")


_SSE_POLL_SECONDS = 1.0
"""Seconds per legacy SSE stream tick; shutdown is noticed within one tick. Module-level so tests can shorten it."""
_SSE_KEEPALIVE_TICKS = 30
"""Ticks of ``_SSE_POLL_SECONDS`` between legacy SSE keepalive comments."""


_SSE_MAX_STORE_FAILURES = 5
"""Consecutive store failures a legacy SSE or subscriptions/listen stream retries before it ends with an error event."""

_STORE_WAIT_GRACE_SECONDS = 0.05
"""Most a tick waits past its length for a store wait started in that tick to finish."""

# error_description for a DELETE without an Mcp-Session-Id header.
_DELETE_MISSING_SESSION_ID = "Mcp-Session-Id header required to delete a session."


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
        pending = self.start()
        if pending is None:
            await asyncio.sleep(timeout)
            return None
        await asyncio.wait({pending}, timeout=timeout)
        return self.take()

    def start(self) -> asyncio.Future[tuple[int, dict]] | None:
        """Make sure an ``__anext__`` is in flight.

        Returns:
            The in-flight future, or None without a generator or after it is exhausted.
        """
        if self.gen is None or self.exhausted:
            return None
        if self.pending is None:
            self.pending = asyncio.ensure_future(self.gen.__anext__())
        return self.pending

    def take(self) -> tuple[int, dict] | None:
        """Collect the in-flight ``__anext__`` if it has finished.

        Returns:
            The (event id, payload) pair, or None when it is still pending or the generator ended.
        """
        if self.pending is None or not self.pending.done():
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


class _StoreFailures:
    """Counts consecutive store failures and logs each one that is retried."""

    def __init__(self) -> None:
        """Start with no failures."""
        self.count = 0

    def reset(self) -> None:
        """Clear the count after a success."""
        self.count = 0

    def record(self, e: Exception, what: str, retry: str, session_id: str, *, raise_at_cap: bool = True) -> bool:
        """Count a failure and log it unless it is to be re-raised.

        Args:
            e: The failure.
            what: Name of the failed operation, for the log line.
            retry: When the operation is retried, for the log line.
            session_id: Session the failure belongs to.
            raise_at_cap: Whether reaching ``_SSE_MAX_STORE_FAILURES`` asks the caller to re-raise.

        Returns:
            True when the caller must re-raise ``e``; False when the failure was logged.
        """
        self.count += 1
        if raise_at_cap and self.count >= _SSE_MAX_STORE_FAILURES:
            return True
        if isinstance(e, MCPError):
            logger.warning("%s failed for session %s, retrying %s: %.80r", what, log_tag(session_id), retry, e)
        else:
            logger.warning("%s failed for session %s, retrying %s", what, log_tag(session_id), retry, exc_info=True)
        return False


class _StoreFeed:
    """Waits on the store and an `_EventFeed` together, keeping one store wait pending across ticks.

    Cancelling an in-flight ``wait_for_messages`` could drop a message it already took off
    the queue, so a pending wait is kept across ticks and cancelled only at stream teardown.
    A wait that returns empty early, or raises any exception other than cancellation, is
    logged and followed by sleeping out the rest of the tick, so a store that does not block
    or keeps failing cannot spin the stream. A wait that has completed is delivered at
    shutdown; after a fatal stream error, messages it already took end with the stream.
    ``_SSE_MAX_STORE_FAILURES`` consecutive failures make ``next_tick`` re-raise the last one,
    which ends the stream with an error event; teardown only logs a failure.
    Cancelling a wait still in flight at shutdown can lose messages it had already removed
    from the queue (a small window).
    """

    def __init__(self, store: SessionStore, session_id: str, feed: _EventFeed) -> None:
        """Bind the store session and the subscriber feed.

        Args:
            store: The session store to wait on.
            session_id: Session the stream belongs to.
            feed: The subscriber feed to wait on alongside the store.
        """
        self.store = store
        self.session_id = session_id
        self.feed = feed
        self.pending: asyncio.Future[list[dict]] | None = None
        self.failures = _StoreFailures()

    async def next_tick(self, timeout: float) -> tuple[tuple[int, dict] | None, list[dict]]:
        """Wait up to one tick for a subscriber event or queued messages.

        Args:
            timeout: Tick length in seconds, also passed to the store wait.

        Returns:
            The subscriber event or None, and the queued messages (empty on timeout or store error).
        """
        started = time.monotonic()
        fresh = self.pending is None
        if self.pending is None:
            self.pending = asyncio.ensure_future(self.store.wait_for_messages(self.session_id, timeout))
        waiting: set[asyncio.Future] = {self.pending}
        subscriber = self.feed.start()
        if subscriber is not None:
            waiting.add(subscriber)
        await asyncio.wait(waiting, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        event = self.feed.take()
        if fresh and event is None and not self.pending.done():
            # The store wait's own timer started just after this tick's; let it finish so the
            # tick ends on that deadline instead of leaving an instant tick behind.
            await asyncio.wait({self.pending}, timeout=min(_STORE_WAIT_GRACE_SECONDS, timeout / 2))
        messages = self._collect()
        rest = timeout - (time.monotonic() - started)
        if fresh and not messages and event is None and self.pending is None and rest > 0:
            event = await self.feed.next_event(rest)
        return event, messages

    def _collect(self, *, raise_at_cap: bool = True) -> list[dict]:
        if self.pending is None or not self.pending.done():
            return []
        finished, self.pending = self.pending, None
        try:
            messages = finished.result()
        except Exception as e:
            if self.failures.record(e, "wait_for_messages", "next tick", self.session_id, raise_at_cap=raise_at_cap):
                raise
            return []
        self.failures.reset()
        return messages

    async def cancel_pending(self) -> list[dict]:
        """Take a completed store wait's messages, cancel the rest, and wait for them.

        Returns:
            The messages a completed wait already took off the queue; empty when the wait was
            unfinished (it is cancelled), failed, or absent.
        """
        messages = self._collect(raise_at_cap=False)
        pending, self.pending = self.pending, None
        if pending is not None:
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
        await self.feed.cancel_pending()
        return messages

    async def close(self) -> None:
        """Cancel the in-flight store wait, then close the subscriber feed; safe to call again.

        Messages a completed wait already took are discarded.
        """
        await self.cancel_pending()
        await self.feed.close()


def _message_frame(msg: dict) -> str:
    """Format a queued store message as an SSE ``message`` frame with no ``id:``.

    Queue messages are not replayed on resume, so they carry no event id.

    Args:
        msg: The JSON-RPC message.

    Returns:
        The SSE-formatted frame.
    """
    return f"event: message\ndata: {json.dumps(msg)}\n\n"


def _closer(feed: "_EventFeed | _StoreFeed | None") -> Callable[[], Awaitable[None]]:
    """Return the close coroutine function of a feed, or a no-op when no feed was built.

    Args:
        feed: The stream's feed, or None when building it raised.

    Returns:
        A coroutine function that closes the feed.
    """

    async def _noop() -> None:
        """Close nothing."""

    return _noop if feed is None else feed.close


async def _stream_failed(close: Callable[[], Awaitable[None]], session_id: str, exc: Exception) -> str:
    """Log a fatal stream error, close the feed, and build the closing error frame.

    Args:
        close: Coroutine function that closes the stream's feed.
        session_id: Id of the session the stream belongs to.
        exc: The exception that ended the stream.

    Returns:
        The SSE ``error`` frame to send as the stream's last event.
    """
    logger.error("SSE stream fatal error for session %s", log_tag(session_id), exc_info=exc)
    await close()
    error_payload = json.dumps(_error_frame(None, INTERNAL_ERROR, "Internal stream error"))
    return f"event: error\ndata: {error_payload}\n\n"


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
            logger.warning("Invalid Last-Event-ID header: %.80r", header)
        return None
    if log:
        logger.info("Resuming from Last-Event-ID: %d", value)
    return value


async def _refresh_session(store: SessionStore, session_id: str, failures: _StoreFailures) -> bool:
    """Refresh the session behind an open stream, treating a store error as a missed refresh.

    Args:
        store: The session store.
        session_id: Session the stream belongs to.
        failures: Consecutive-failure counter, reset on success; the error that reaches
            ``_SSE_MAX_STORE_FAILURES`` is re-raised.

    Returns:
        False when the session is gone, True otherwise (including a store error other than
        cancellation, which is logged and retried later).
    """
    try:
        found = await store.get(session_id) is not None
    except Exception as e:
        if failures.record(e, "Session refresh", "next interval", session_id):
            raise
        return True
    failures.reset()
    return found


async def _keep_session_alive(store: SessionStore, session_id: str) -> None:
    """Refresh a session at the stream interval until it is gone or the task is cancelled.

    Run beside a long tool call so the in-memory sweep or Redis key TTL does not expire the
    session while the call streams. ``_SSE_MAX_STORE_FAILURES`` consecutive refresh failures
    end the task with the last error; the caller collects it when the call finishes.

    Args:
        store: The session store.
        session_id: Session the streaming call belongs to.
    """
    refresh_seconds = _session_refresh_seconds(store, _SSE_POLL_SECONDS * _SSE_KEEPALIVE_TICKS)
    failures = _StoreFailures()
    while True:
        await asyncio.sleep(refresh_seconds)
        try:
            alive = await _refresh_session(store, session_id, failures)
        except Exception:
            logger.warning(
                "keepalive for session %s stopped after %d consecutive store failures",
                log_tag(session_id),
                failures.count,
                exc_info=True,
            )
            raise
        if not alive:
            return


def _auth_type_label(oauth_client_id: object, connection_id: object) -> str:
    """Label the owner kind for logs from the ids, using `_format_owner`'s rule that falsy ids count as unset."""
    if oauth_client_id and connection_id:
        return "oauth_client+connection"
    return "oauth_client" if oauth_client_id else "connection"


async def _delete_session_quietly(delete: Callable[[str], Awaitable[object]], session_id: str) -> None:
    """Delete a half-created session without masking the error being handled.

    Args:
        delete: Coroutine function deleting a session by id.
        session_id: ID of the session to roll back.
    """
    try:
        await delete(session_id)
    except Exception:
        logger.exception("Failed to roll back session: %s", log_tag(session_id))


class _SseRuntime(_RuntimeBase):
    """Legacy SSE GET endpoint and session DELETE, inherited by the router runtime."""

    def _method_not_allowed(self, allow: str = "POST") -> JSONResponse:
        """Build the 405 answer to an unsupported GET/DELETE.

        Args:
            allow: Value of the ``Allow`` header.

        Returns:
            JSONResponse with status 405 and the ``Allow`` header.
        """
        return JSONResponse(
            status_code=405,
            headers={"Allow": allow},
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

        When session_callbacks or session_store are
        provided, this endpoint returns an SSE stream for Streamable HTTP
        transport. The route exists only when legacy_sse is set, which requires one of them.

        Checks run in this order: Origin (403), stateless protocol version (405, Allow: POST),
        authentication (401), unsupported MCP-Protocol-Version header (400), then the session
        configuration checks below.

        Args:
            request: FastAPI Request object
            background_tasks: FastAPI BackgroundTasks for async operations

        Returns:
            StreamingResponse with text/event-stream when session callbacks
            or session_store provided, or a JSONResponse error

        Raises:
            403 Forbidden when the Origin header is not allowed (see allowed_origins)
            401 Unauthorized when authentication fails or identity not found
            400 Bad Request (-32602) when the MCP-Protocol-Version header names no supported version
            404 Not Found when the session is terminated, expired, or unknown
            405 Method Not Allowed (Allow: POST) for a stateless protocol version
            405 Method Not Allowed (Allow: POST) when callback sessions are configured
                and the caller sends no Bearer token
            500 Internal Server Error when session creation fails
        """
        logger.info("Received GET request to MCP endpoint")

        rejection = self._forbidden_origin_response(request)
        if rejection is None and _is_stateless_request(request.headers.get("MCP-Protocol-Version"), None):
            rejection = self._method_not_allowed()
        if rejection is not None:
            return rejection

        # Check authentication using helper function
        api_key, bearer_token, is_valid = await _check_authentication(request, self.auth_validator)

        # Require authentication: either X-API-Key or Authorization Bearer token
        if not is_valid:
            logger.warning("Unauthenticated GET request to MCP endpoint")
            return self._unauthenticated_response(_missing_validator_hint(request, self.auth_validator))

        rejection = self._unsupported_version_response(request)
        if rejection is not None:
            return rejection

        # session_store path: require Mcp-Session-Id header, resume existing session
        if self.session_store is not None:
            return await self._open_store_stream(self.session_store, request, api_key, bearer_token)

        # SessionConfig guarantees a session source on the GET route: a store was handled above, so callbacks are set.
        session_callbacks = cast(SessionCallbacks, self.session_callbacks)

        # API key connections are stateless - SSE only available for OAuth
        # Per MCP spec: GET must return 405 Method Not Allowed when SSE not supported
        if bearer_token is None:
            logger.info("API key connection - SSE not available, returning 405")
            return JSONResponse(
                status_code=405,
                headers={"Allow": "POST"},
                content={
                    "error": "method_not_allowed",
                    "error_description": "SSE streaming not available for API key connections. Use POST for requests.",
                },
            )

        return await self._open_callback_stream(session_callbacks, request, api_key, bearer_token)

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
            return self._missing_session_id_response("Mcp-Session-Id header required. Call POST initialize first.")
        caller = _caller_identity(request, api_key, bearer_token)
        store_session = await store.peek(session_id_hdr)
        if store_session is not None and _session_owner_mismatch(store_session, caller):
            logger.warning("Session owner mismatch on GET: %s", log_tag(session_id_hdr))
            store_session = None
        reserved = False
        if store_session is not None:
            # Refuse before store.get so a refused request does not extend the session.
            # No await between the check and the reservation, so concurrent opens cannot overshoot.
            if not self._reserve_listen_slot(caller):
                logger.warning("Too many open streams for caller on GET: %s", log_tag(session_id_hdr))
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "too_many_streams",
                        "error_description": "Too many open streams for this caller",
                    },
                )
            reserved = True
            try:
                store_session = await store.get(session_id_hdr)
            except BaseException:
                self._release_listen_slot(caller)
                raise
        if store_session is None:
            if reserved:
                self._release_listen_slot(caller)
            logger.warning("Session not found in store: %s", log_tag(session_id_hdr))
            return self._session_not_found_response(session_id_hdr)
        store_sid = store_session.session_id
        last_event_id = _parse_last_event_id(request.headers.get("Last-Event-ID"))
        return _CleanupStreamingResponse(
            self._store_event_stream(store, store_sid, last_event_id),
            on_close=lambda: self._release_listen_slot(caller),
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
        Generate SSE events merging event_subscriber and the store's queued messages.

        Waits on session_store.wait_for_messages() each tick (``_SSE_POLL_SECONDS``) and
        delivers application events from event_subscriber. Refreshes the session at least every
        min(30 s, ttl/2) and ends when it is gone. Sends a keepalive comment every 30s when
        no events arrive.

        Args:
            store: The session store to dequeue from.
            store_sid: Session id the stream belongs to.
            last_event_id: Last-Event-ID the client resumes from, or None.

        Yields:
            SSE-formatted strings: subscriber events as ``id: N\nevent: message\n
            data: ...\n\n``, queued messages as ``event: message\ndata: ...\n\n``
            (no id), keepalives as ``: keepalive\n\n``. When event_subscriber raises, when called or
            while iterating, the last event is ``event: error\ndata: ...\n\n`` carrying JSON-RPC error -32603
            "Internal stream error" with id null. On shutdown, ``: server-shutdown\n\n``
            is sent before the stream closes.
        """
        logger.info("SSE stream established for session_store session: %s", log_tag(store_sid))
        yield ": SSE stream established\n\n"

        feed: _StoreFeed | None = None
        keepalive_ticks = 0  # 1 tick = _SSE_POLL_SECONDS; keepalive every _SSE_KEEPALIVE_TICKS
        refresh_seconds = _session_refresh_seconds(store, _SSE_POLL_SECONDS * _SSE_KEEPALIVE_TICKS)
        last_refresh = time.monotonic()
        refresh_failures = _StoreFailures()

        try:
            feed = _StoreFeed(
                store,
                store_sid,
                _EventFeed(
                    self.event_subscriber(store_sid, last_event_id) if self.event_subscriber is not None else None
                ),
            )
            while not self.shutdown_event.is_set():
                event, messages = await feed.next_tick(_SSE_POLL_SECONDS)
                if event is None:
                    keepalive_ticks += 1
                else:
                    yield f"id: {event[0]}\nevent: message\ndata: {json.dumps(event[1])}\n\n"
                    keepalive_ticks = 0

                for msg in messages:
                    yield _message_frame(msg)
                keepalive_ticks = 0 if messages else keepalive_ticks

                # Refresh the session so an idle-but-connected stream is not expired
                if time.monotonic() - last_refresh >= refresh_seconds:
                    last_refresh = time.monotonic()
                    if not await _refresh_session(store, store_sid, refresh_failures):
                        logger.info("SSE stream ending, session %s is gone", log_tag(store_sid))
                        return

                # Send keepalive every 30s
                if keepalive_ticks >= _SSE_KEEPALIVE_TICKS:
                    yield ": keepalive\n\n"
                    keepalive_ticks = 0

            # Shutdown requested — notify client and close stream.
            for msg in await feed.cancel_pending():
                yield _message_frame(msg)
            yield ": server-shutdown\n\n"

        except asyncio.CancelledError:
            logger.info("SSE stream cancelled for session_store session: %s", log_tag(store_sid))
            raise
        except Exception as e:
            yield await _stream_failed(_closer(feed), store_sid, e)
        finally:
            # Also runs on GeneratorExit when the stream is closed at a yield.
            await _closer(feed)()

    async def _open_callback_stream(
        self,
        callbacks: SessionCallbacks,
        request: Request,
        api_key: str | None,
        bearer_token: str,
    ) -> JSONResponse | StreamingResponse:
        """Resume or create a callback-managed session for an OAuth caller and stream its events.

        Args:
            callbacks: Session callbacks of the router.
            request: FastAPI Request object.
            api_key: Value from the X-API-Key header, or None.
            bearer_token: Bearer token from the Authorization header.

        Returns:
            The SSE StreamingResponse, or an error JSONResponse.
        """
        logger.info("OAuth connection - establishing SSE stream")
        caller = _caller_identity(request, api_key, bearer_token)
        # Reserve before resolving the session so a refused request neither looks up nor creates one.
        # No await between the check and the reservation, so concurrent opens cannot overshoot.
        if not self._reserve_listen_slot(caller):
            logger.warning("Too many open streams for caller on callback GET")
            return JSONResponse(
                status_code=429,
                content={
                    "error": "too_many_streams",
                    "error_description": "Too many open streams for this caller",
                },
            )
        try:
            session_id_header = request.headers.get("Mcp-Session-Id")
            if session_id_header:
                outcome = await self._resume_callback_session(callbacks.getter, session_id_header, caller)
            else:
                created = await self._create_callback_session(callbacks, request, caller, via_initialize=False)
                outcome = created if isinstance(created, JSONResponse) else created[1]
        except BaseException:
            self._release_listen_slot(caller)
            raise
        if isinstance(outcome, JSONResponse):
            self._release_listen_slot(caller)
            return outcome
        last_event_id = _parse_last_event_id(request.headers.get("Last-Event-ID"), log=True)
        return _CleanupStreamingResponse(
            self._callback_event_stream(outcome.session_id, last_event_id),
            on_close=lambda: self._release_listen_slot(caller),
            headers={
                "Mcp-Session-Id": outcome.session_id,
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            },
        )

    async def _resume_callback_session(
        self,
        getter: SessionGetter,
        session_id_header: str,
        caller: str | None,
    ) -> MCPSessionData | JSONResponse:
        """Look up the session a GET resumes.

        Args:
            getter: Callback returning session data by id.
            session_id_header: Mcp-Session-Id header value.
            caller: Caller identity checked against the session owner.

        Returns:
            The session data, or a 404 JSONResponse when it is unknown, expired, or owned by another caller.
        """
        logger.info("Attempting to resume session: %s", log_tag(session_id_header))
        session_data = await getter(session_id_header)
        if session_data is not None and _session_owner_mismatch(session_data, caller):
            logger.warning("Session owner mismatch on GET: %s", log_tag(session_id_header))
            session_data = None
        if session_data is None:
            logger.warning("Session not found or expired: %s", log_tag(session_id_header))
            return self._session_not_found_response(session_id_header)
        logger.info("Session resumed: %s", log_tag(session_id_header))
        return session_data

    def _no_identity_response(self) -> JSONResponse:
        """Build the 401 answer for a session request whose auth validator set no identity.

        Returns:
            401 JSONResponse with a Bearer challenge: a resource_metadata one when oauth is configured,
            else `Bearer realm="mcp"`.
        """
        logger.warning("Cannot create session: neither oauth_client_id nor connection_id found in request.state")
        logger.warning(
            "Auth validator must set request.state.oauth_client_id (OAuth) or request.state.connection_id (API key)"
        )
        return JSONResponse(
            status_code=401,
            headers={"WWW-Authenticate": self._bearer_challenge(scope=self.challenge_scope)},
            content={
                "error": "unauthorized",
                "error_description": "Authentication succeeded but no associated identity found",
            },
        )

    async def _create_callback_session(
        self,
        callbacks: SessionCallbacks,
        request: Request,
        caller: str | None,
        *,
        via_initialize: bool,
    ) -> tuple[str, MCPSessionData] | JSONResponse:
        """Create a session for the identity the auth validator set on request.state.

        The creator is not called when both ids are unset or empty. The creator
        must bind the ids it receives to the session. A session that the getter returns bound to another
        caller is refused after creation and rolled back through the deleter when one is set; without a deleter
        it stays in the user's store. The creator must return a newly created session id, since the rollback
        deletes it. A getter that raises also rolls the created session back before the error propagates. A
        non-string id is never passed to the deleter. A session the getter cannot read back is not deleted.

        Args:
            callbacks: Session callbacks of the router.
            request: FastAPI Request object.
            caller: Caller identity the created session must be bound to.
            via_initialize: Whether an initialize request (not a GET) triggers the creation; only changes log text.

        Returns:
            The id the creator returned with the new session data, or a 401 JSONResponse when no identity was set,
            or 500 when it cannot be read back or is not bound to the caller.
        """
        suffix = " via initialize" if via_initialize else ""
        # Auth validator sets oauth_client_id, connection_id, or both; _format_owner combines them when both are set
        oauth_client_id = getattr(request.state, "oauth_client_id", None)
        connection_id = getattr(request.state, "connection_id", None)
        identifier = _format_owner(oauth_client_id, connection_id)
        if identifier is None:
            return self._no_identity_response()

        auth_type = _auth_type_label(oauth_client_id, connection_id)
        logger.info("Creating new session for %s: %s%s", auth_type, log_tag(identifier), suffix)
        session_id = await callbacks.creator(oauth_client_id, connection_id)
        # A misbehaving creator may return None; log_tag hashes its text form so logging cannot crash.
        session_tag = log_tag(session_id)

        # Fetch newly created session data
        try:
            session_data = await callbacks.getter(session_id)
        except BaseException:
            if callbacks.deleter is not None and isinstance(session_id, str):
                await _delete_session_quietly(callbacks.deleter, session_id)
            raise
        if session_data is None:
            logger.error("Failed to retrieve newly created session: %s", session_tag)
            return JSONResponse(
                status_code=500,
                content={
                    "error": "internal_error",
                    "error_description": "Failed to create session",
                },
            )
        if _session_owner_mismatch(session_data, caller):
            logger.error("Created session %s is not bound to its creator; refusing to serve it", session_tag)
            if callbacks.deleter is not None and isinstance(session_id, str):
                await _delete_session_quietly(callbacks.deleter, session_id)
            return JSONResponse(
                status_code=500,
                content={
                    "error": "internal_error",
                    "error_description": "Failed to create session",
                },
            )
        logger.info("New session created%s: %s", suffix, session_tag)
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
            comments as ``: keepalive\n\n``. When event_subscriber raises, when called or while
            iterating, the last event is ``event: error\ndata: ...\n\n`` carrying JSON-RPC error -32603
            "Internal stream error" with id null. On shutdown, ``: server-shutdown\n\n``
            is sent before the stream closes.
        """
        logger.info("SSE stream established for session: %s", log_tag(session_id))
        yield ": SSE stream established\n\n"

        feed: _EventFeed | None = None
        try:
            feed = _EventFeed(
                self.event_subscriber(session_id, last_event_id) if self.event_subscriber is not None else None
            )
            keepalive_ticks = 0
            while not self.shutdown_event.is_set():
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
            if self.shutdown_event.is_set():
                await feed.cancel_pending()
                yield ": server-shutdown\n\n"
        except asyncio.CancelledError:
            # client disconnected — log session ID, do not crash.
            logger.info("SSE stream cancelled for session: %s", log_tag(session_id))
            raise
        except Exception as e:
            yield await _stream_failed(_closer(feed), session_id, e)
        finally:
            # Also runs on GeneratorExit when the stream is closed at a yield.
            await _closer(feed)()

    async def delete_mcp_session(self, request: Request) -> Response:
        """
        Delete an MCP session by session ID.

        Checks run in this order: Origin (403), stateless protocol version (405, Allow: POST),
        authentication (401), unsupported MCP-Protocol-Version header (400), then the session
        configuration checks below.

        Args:
            request: FastAPI Request object containing Mcp-Session-Id header

        Returns:
            204 No Content on successful deletion.
            400 Bad Request (-32602) when the MCP-Protocol-Version header names no supported version.
            400 Bad Request when the Mcp-Session-Id header is missing.
            404 Not Found when the session is unknown, expired, or owned by another caller.
            405 Method Not Allowed on a stateless protocol version or when no session store or callbacks are
            configured (Allow: POST), or when session_callbacks has no deleter (Allow: GET, POST with
            legacy_sse and a Bearer token, else POST).
            403 Forbidden when the Origin header is not allowed (see allowed_origins).
            401 Unauthorized when authentication is missing or invalid.
        """
        rejection = self._forbidden_origin_response(request)
        if rejection is None and _is_stateless_request(request.headers.get("MCP-Protocol-Version"), None):
            rejection = self._method_not_allowed()
        if rejection is not None:
            return rejection
        api_key, bearer_token, is_valid = await _check_authentication(request, self.auth_validator)
        if not is_valid:
            logger.warning("Unauthenticated DELETE request to MCP endpoint")
            return self._unauthenticated_response(_missing_validator_hint(request, self.auth_validator))
        rejection = self._unsupported_version_response(request)
        if rejection is not None:
            return rejection
        caller = _caller_identity(request, api_key, bearer_token)
        if self.session_store is not None:
            return await self._delete_store_session(self.session_store, request, caller)
        if self.session_callbacks is not None:
            return await self._delete_callback_session(self.session_callbacks, request, caller, bearer_token)
        return self._method_not_allowed()

    async def _delete_store_session(self, store: SessionStore, request: Request, caller: str | None) -> Response:
        """Delete the caller's session from the session store.

        Args:
            store: Session store holding the session.
            request: FastAPI Request object containing the Mcp-Session-Id header.
            caller: Caller identity checked against the session owner.

        Returns:
            204 on deletion, 400 when the header is missing, 404 when the session is unknown or owned by
            another caller.
        """
        session_id_hdr = request.headers.get("Mcp-Session-Id")
        if not session_id_hdr:
            return self._missing_session_id_response(_DELETE_MISSING_SESSION_ID)
        found = await store.peek(session_id_hdr)
        if found is not None and _session_owner_mismatch(found, caller):
            logger.warning("Session owner mismatch on DELETE: %s", log_tag(session_id_hdr))
            found = None
        if found is None:
            return self._session_not_found_response(session_id_hdr)
        await store.delete(session_id_hdr)
        if self._logging_handler is not None:
            self._logging_handler.forget(session_id_hdr)
        logger.info("Session deleted: %s", log_tag(session_id_hdr))
        return Response(status_code=204)

    async def _delete_callback_session(
        self, callbacks: SessionCallbacks, request: Request, caller: str | None, bearer_token: str | None
    ) -> Response:
        """Delete the caller's session through the deleter callback.

        Args:
            callbacks: Session callbacks of the router.
            request: FastAPI Request object containing the Mcp-Session-Id header.
            caller: Caller identity checked against the session owner.
            bearer_token: Bearer token from the Authorization header, or None.

        Returns:
            204 on deletion, 405 when no deleter is set (Allow: GET, POST with legacy_sse and a Bearer token,
            else POST), 400 when the header is missing, 404 when the session is
            unknown or owned by another caller. Getter and deleter errors propagate.
        """
        if callbacks.deleter is None:
            return self._method_not_allowed("GET, POST" if self.legacy_sse and bearer_token is not None else "POST")
        session_id_hdr = request.headers.get("Mcp-Session-Id")
        if not session_id_hdr:
            return self._missing_session_id_response(_DELETE_MISSING_SESSION_ID)
        found = await callbacks.getter(session_id_hdr)
        if found is not None and _session_owner_mismatch(found, caller):
            logger.warning("Session owner mismatch on DELETE: %s", log_tag(session_id_hdr))
            found = None
        if found is None:
            return self._session_not_found_response(session_id_hdr)
        await callbacks.deleter(session_id_hdr)
        logger.info("Session deleted: %s", log_tag(session_id_hdr))
        return Response(status_code=204)
