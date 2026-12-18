"""Session storage for stateful MCP connections.

Defines the Session dataclass, the SessionStore ABC, and the InMemorySessionStore
implementation (RedisSessionStore lives in redis_session_store.py). Sessions track protocol negotiation state
and a bounded message queue for server-to-client notifications.
"""

import asyncio
import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import Enum

from fastapi_mcp_router.exceptions import INVALID_PARAMS, SERVER_ERROR, MCPError
from fastapi_mcp_router.telemetry import log_tag
from fastapi_mcp_router.types import EventSubscriber, SessionCallbacks

# Keep the logger name stable across the module split; operators and caplog tests rely on it.
logger = logging.getLogger("fastapi_mcp_router.session")


_QUEUE_MAX = 1000
_WAIT_POLL_SECONDS = 1.0
"""Seconds between dequeue checks in the default ``SessionStore.wait_for_messages``."""
_SUBSCRIPTIONS_MAX = 100


class SubscriptionResult(Enum):
    """Outcome of ``SessionStore.add_subscription``.

    Members:
        ADDED: The uri was added to the session's subscriptions.
        ALREADY_SUBSCRIBED: The uri was already subscribed; nothing changed.
        LIMIT_REACHED: The session already holds the maximum number of subscriptions.
        SESSION_NOT_FOUND: The session is absent or expired.
    """

    ADDED = "added"
    ALREADY_SUBSCRIBED = "already_subscribed"
    LIMIT_REACHED = "limit_reached"
    SESSION_NOT_FOUND = "session_not_found"


@dataclass
class Session:
    """MCP session state for a single connected client.

    Tracks protocol negotiation, client capabilities, and queued
    server-to-client messages for a single stateful connection.

    Attributes:
        session_id: UUID4 string, immutable after creation.
        created_at: UTC datetime when the session was created, immutable.
        last_activity: UTC datetime of the last access. A store's get() returns it set
            to the current time. When the stored value is written is up to the store.
        protocol_version: Negotiated MCP protocol version string.
        client_info: Client implementation info (clientInfo) from the initialize request.
        capabilities: Client capabilities from the initialize request.
        message_queue: Queued server-to-client messages, max 1000.
        subscriptions: Resource URIs with active subscriptions, at most the
            `max_subscriptions` cap the router passes to `add_subscription()`.
        owner: Opaque caller identity recorded at initialize. None means the
            session is not bound: an older session or an anonymous caller.
    """

    session_id: str
    created_at: datetime
    last_activity: datetime
    protocol_version: str
    client_info: dict
    capabilities: dict
    message_queue: list[dict] = field(default_factory=list)
    subscriptions: set[str] = field(default_factory=set)
    owner: str | None = None


class SessionStore(ABC):
    """Abstract base class for MCP session persistence.

    Implementations must be safe for concurrent async access. All methods
    are async to allow I/O-bound backends (Redis, database) without interface
    changes. Backend exceptions propagate to the caller.

    Guarantees:
        Every guarantee below is executable: ``fastapi_mcp_router.SESSION_STORE_CHECKS`` holds one
        check per bullet, named in it. Run them against a custom store (see ``SessionStoreHarness``).

        - ``check_create_returns_fresh_readable_session``: create returns a fresh UUID4 id, and the
          session is readable through get and peek with the same fields.
        - ``check_update_persists_every_field``: update persists protocol_version, client_info,
          capabilities, subscriptions and owner, and get and peek return them. The owner round trip
          is the router's security dependency.
        - ``check_absent_session_reads_and_writes``: for an absent id, get and peek return None,
          dequeue_messages returns [], enqueue_message drops the message without raising, delete
          does not raise, add_subscription returns SESSION_NOT_FOUND, and remove_subscription
          returns False.
        - ``check_delete_removes_session_everywhere``: after delete the session is absent from every
          read path and its queued messages are gone.
        - ``check_expired_session_is_absent``: after expiry the session is absent from every read path
          and the messages queued before it expired are gone.
        - ``check_queue_is_fifo_and_drained_once``: each queue is FIFO, dequeue_messages returns
          everything and empties the queue, and under concurrent dequeues each message is returned
          exactly once.
        - ``check_queue_drops_past_cap``: a queue holds 1,000 messages; later ones are dropped, the
          first 1,000 are kept, and enqueue raises nothing.
        - ``check_list_sessions_has_live_sessions``: list_sessions contains every live session.
        - ``check_find_subscribers_matches_exact_uri``: find_subscribers returns exactly the live
          sessions subscribed to the uri, by exact match and not by prefix.
        - ``check_add_subscription_outcomes_and_concurrency``: add_subscription returns the right
          outcome, enforces the cap against stored state, and under concurrency loses no uri and
          never exceeds max_subscriptions.
        - ``check_concurrent_subscription_changes_are_kept``: concurrent add_subscription and
          remove_subscription on one session keep each other's changes.
        - ``check_wait_for_messages_returns_queued_and_times_out``: wait_for_messages returns
          already-queued messages promptly; with nothing queued it returns [] only once timeout_seconds
          has elapsed, and not long after; a message enqueued during a wait is returned by that call or
          by the next wait or dequeue, and is never lost unless the call is cancelled, or raises, after it has
          taken messages off the queue; a timeout_seconds of zero or less checks once without
          blocking.
        - ``check_peek_does_not_extend_lifetime``: peek does not extend a session's lifetime: a
          session read only by peek is gone after two idle periods of 60% of ttl_seconds each.
          Skipped when the harness has no ``elapse`` or ttl_seconds is None.
        - ``check_get_extends_lifetime``: get extends a session's lifetime: a session read by get
          after 60% of ttl_seconds is still present after another 60%. Skipped like the check above.
        - ``check_declared_limits_are_none_or_positive``: the ttl_seconds and max_sessions attributes
          are each None (unknown or unlimited) or a positive int, and never a bool.

    Attributes:
        ttl_seconds: Seconds of inactivity before a session expires, or None when unknown.
        max_sessions: Maximum number of live sessions, or None when unknown or unlimited.

    Example::

        class MySessionStore(SessionStore):
            async def create(self, protocol_version, client_info, capabilities):
                ...

            async def peek(self, session_id):
                # read-only lookup: returns the session without counting as activity
                ...
    """

    ttl_seconds: int | None = None
    max_sessions: int | None = None

    @abstractmethod
    async def create(
        self,
        protocol_version: str,
        client_info: dict,
        capabilities: dict,
    ) -> Session:
        """Create a new session with a generated UUID4 session_id.

        Args:
            protocol_version: Negotiated MCP protocol version string.
            client_info: Client implementation info (clientInfo) from the initialize request.
            capabilities: Client capabilities from the initialize request.

        Returns:
            Newly created Session with generated session_id and UTC timestamps.

        Raises:
            MCPError: When a session cannot be created (for example a capacity limit).
        """
        ...

    @abstractmethod
    async def get(self, session_id: str) -> Session | None:
        """Retrieve a session by ID, returning None if expired or absent.

        Updates last_activity on the session when found and not expired, and extends its
        lifetime (``check_get_extends_lifetime``).

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            Session if found and not expired, None otherwise.
        """
        ...

    @abstractmethod
    async def peek(self, session_id: str) -> Session | None:
        """Return a session without counting the read as activity.

        The router calls ``peek()`` before checking the session owner so a non-owner
        cannot keep another caller's session alive. A store must not extend a session's
        lifetime on ``peek()``; ``check_peek_does_not_extend_lifetime`` verifies this when the
        harness supplies ``elapse``.

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            Session if found and not expired, None otherwise.
        """
        ...

    @abstractmethod
    async def update(self, session: Session) -> None:
        """Persist changes to an existing session.

        An update of a deleted or expired session writes it again; the stores do not refuse
        it, and the contract checks do not cover it.

        Args:
            session: Session object with updated fields to persist.

        Raises:
            MCPError: When the update is refused (for example a per-caller session limit).
        """
        ...

    @abstractmethod
    async def delete(self, session_id: str) -> None:
        """Remove a session from the store.

        Args:
            session_id: UUID4 string identifying the session to delete.
        """
        ...

    @abstractmethod
    async def enqueue_message(self, session_id: str, message: dict) -> None:
        """Append a message to the session's queue.

        Silently drops the message if the queue already holds 1000 messages, or if the
        session is absent or expired. A dropped message is never returned by a later read.

        Args:
            session_id: UUID4 string identifying the target session.
            message: JSON-RPC notification dict to enqueue.
        """
        ...

    @abstractmethod
    async def dequeue_messages(self, session_id: str) -> list[dict]:
        """Return all queued messages and clear the queue atomically.

        Args:
            session_id: UUID4 string identifying the target session.

        Returns:
            List of queued message dicts; empty list if nothing is queued or the session is
            absent or expired.

        Raises:
            Exception: An error raised after messages were removed may lose them.
        """
        ...

    async def wait_for_messages(self, session_id: str, timeout_seconds: float) -> list[dict]:
        """Return queued messages, waiting up to ``timeout_seconds`` seconds for one to arrive.

        The default dequeues at once, then polls ``dequeue_messages`` every
        ``_WAIT_POLL_SECONDS`` until the deadline. The final window (the last poll
        interval before the deadline) is not polled: a message arriving then stays queued
        and is returned by the next call, never lost. A store with a push channel may
        override it to wake sooner. Store errors propagate. A conforming store must
        not return [] before ``timeout_seconds`` elapses; the router tolerates early returns
        defensively but relies on this guarantee. A message enqueued during the wait is
        never lost unless the call is cancelled, or raises, after it has taken messages off the queue.

        Args:
            session_id: UUID4 string identifying the target session.
            timeout_seconds: Maximum seconds to wait; zero or less checks once without blocking.

        Returns:
            The queued messages, or an empty list when none arrived by the deadline.
        """
        messages = await self.dequeue_messages(session_id)
        if messages or timeout_seconds <= 0:
            return messages
        deadline = time.monotonic() + timeout_seconds
        while (remaining := deadline - time.monotonic()) > 0:
            step = min(_WAIT_POLL_SECONDS, remaining)
            await asyncio.sleep(step)
            if step < remaining:
                messages = await self.dequeue_messages(session_id)
                if messages:
                    return messages
        return []

    @abstractmethod
    async def list_sessions(self) -> list[str]:
        """Return the ids of all live (non-expired) sessions.

        Returns:
            List of session_id strings for sessions currently present and unexpired.
        """
        ...

    @abstractmethod
    async def find_subscribers(self, uri: str) -> list[str]:
        """Return the ids of sessions subscribed to the given resource URI.

        Args:
            uri: Resource URI to search subscriptions for.

        Returns:
            List of session_id strings whose subscriptions set contains uri.
        """
        ...

    @abstractmethod
    async def add_subscription(
        self, session_id: str, uri: str, max_subscriptions: int = _SUBSCRIPTIONS_MAX
    ) -> SubscriptionResult:
        """Add a resource URI to a session's subscriptions without losing concurrent changes.

        Must be one atomic step: a get-then-update loses a concurrent change on a store whose
        ``update()`` replaces the whole record.

        Args:
            session_id: UUID4 string identifying the session.
            uri: Resource URI to subscribe to.
            max_subscriptions: Largest number of subscriptions a session may hold.

        Returns:
            ADDED, ALREADY_SUBSCRIBED, LIMIT_REACHED, or SESSION_NOT_FOUND.
        """
        ...

    @abstractmethod
    async def remove_subscription(self, session_id: str, uri: str) -> bool:
        """Remove a resource URI from a session's subscriptions without losing concurrent changes.

        Must be one atomic step, like ``add_subscription()``.

        Args:
            session_id: UUID4 string identifying the session.
            uri: Resource URI to unsubscribe from.

        Returns:
            False when the session is absent or expired, True otherwise (including when
            the uri was not subscribed).
        """
        ...


def _session_refresh_seconds(store: SessionStore, ceiling: float) -> float:
    """Return how often an open stream refreshes its session.

    At least twice per store TTL, so a short TTL cannot expire a live stream.

    Args:
        store: The session store.
        ceiling: Longest interval allowed when the TTL is long or unknown.

    Returns:
        Seconds between session refreshes.
    """
    ttl = store.ttl_seconds
    if isinstance(ttl, bool) or not isinstance(ttl, int | float) or ttl <= 0:
        return ceiling
    return min(ceiling, ttl / 2)


# Shortest gap between sweeps of a full in-memory store, so a flood of creates cannot rescan it each time.
_FULL_STORE_SWEEP_SECONDS = 1.0


# Most compact-JSON UTF-8 bytes clientInfo and capabilities may add up to at session creation.
_MAX_CLIENT_PARAMS_BYTES = 16_384
_DEFAULT_MAX_SESSIONS = 10_000
_DEFAULT_MAX_LISTEN_STREAMS_PER_CALLER = 10
_DEFAULT_SESSION_TTL_SECONDS = 3600


def _check_client_params_size(client_info: object, capabilities: object) -> None:
    """Raise MCPError when clientInfo and capabilities are too large to store.

    Call before ``SessionStore.create`` so every store, custom ones included, is covered.
    A lone surrogate counts as 3 bytes (``surrogatepass`` encoding); all other text counts as UTF-8.

    Args:
        client_info: Raw clientInfo value from the request (any JSON type).
        capabilities: Raw capabilities value from the request (any JSON type).

    Raises:
        MCPError: Code -32602 when the combined compact JSON exceeds 16384 UTF-8 bytes.
    """
    compact = (json.dumps(v, separators=(",", ":"), ensure_ascii=False) for v in (client_info, capabilities))
    size = sum(len(text.encode(errors="surrogatepass")) for text in compact)
    if size > _MAX_CLIENT_PARAMS_BYTES:
        raise MCPError(
            code=INVALID_PARAMS,
            message=f"Invalid params: clientInfo and capabilities exceed {_MAX_CLIENT_PARAMS_BYTES} bytes",
        )


def _validate_positive_limit(class_name: str, name: str, value: object, *, allow_none: bool = True) -> None:
    """Raise ValueError unless ``value`` is a positive int (bool rejected) or, if allowed, None.

    Args:
        class_name: Class whose argument is validated, used in the error message.
        name: Argument name, used in the error message.
        value: The candidate limit.
        allow_none: Whether None is accepted (unlimited); False requires a positive int.

    Raises:
        ValueError: If value is not a positive int, or None when allow_none is True.
    """
    if value is None and allow_none:
        return
    if value is None or isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        suffix = " or None" if allow_none else ""
        raise ValueError(f"{class_name}.{name} must be a positive int{suffix}.")


def _check_listen_stream_cap(cap: int | None, *, has_store: bool, legacy_sse: bool) -> None:
    """Validate the listen-stream cap and reject one that no stream could ever use.

    Raises:
        ValueError: If the cap is not a positive int or None, or if it differs from the default
            while callbacks are set and legacy_sse is False.
    """
    _validate_positive_limit("SessionConfig", "max_listen_streams_per_caller", cap)
    if not has_store and not legacy_sse and cap != _DEFAULT_MAX_LISTEN_STREAMS_PER_CALLER:
        raise ValueError(
            "SessionConfig.max_listen_streams_per_caller requires store or legacy_sse=True; "
            "callback-managed sessions without legacy_sse open no streams to cap."
        )


@dataclass(frozen=True, kw_only=True)
class SessionConfig:
    """Session settings: where sessions live, plus the legacy stream and sampling options.

    Attributes:
        store: Session store instance. Exactly one of store and callbacks is required.
        callbacks: Callback-managed sessions. Exactly one of store and callbacks is required.
        legacy_sse: Serve the legacy GET SSE stream (default False).
        event_subscriber: Source of legacy GET stream events; requires legacy_sse=True.
        sampling_enabled: Allow sampling requests on sessions (default False); requires store.
        max_listen_streams_per_caller: Maximum concurrently open subscriptions/listen streams and
            legacy GET streams per caller, counted together (default 10); None means unlimited.
            The count is per process. A cap other than the default 10 (including None) raises
            ValueError when callbacks is set and legacy_sse is False, because a listen stream
            needs a store and a legacy GET stream needs legacy_sse; 10, passed or defaulted, is accepted.

    Raises:
        ValueError: If neither or both of store and callbacks are set, a field has the wrong
            type, event_subscriber is set without legacy_sse, sampling_enabled is set with
            callbacks, the stream cap is not a positive int or None, or the stream cap is set to a
            non-default value (including None) with callbacks and legacy_sse False.
    """

    store: SessionStore | None = None
    callbacks: SessionCallbacks | None = None
    legacy_sse: bool = False
    event_subscriber: EventSubscriber | None = None
    sampling_enabled: bool = False
    max_listen_streams_per_caller: int | None = _DEFAULT_MAX_LISTEN_STREAMS_PER_CALLER

    def __post_init__(self) -> None:
        """Validate fields, raising ValueError on bad configuration."""
        store, callbacks = self.store, self.callbacks
        if store is None and callbacks is None:
            raise ValueError("SessionConfig requires store or callbacks; pass exactly one.")
        if store is not None and callbacks is not None:
            raise ValueError("SessionConfig.store and SessionConfig.callbacks are mutually exclusive; pass one.")
        if store is not None and not isinstance(store, SessionStore):
            if isinstance(store, type):
                raise ValueError(
                    f"SessionConfig.store must be a SessionStore instance, got the class {store.__name__}. "
                    f"Pass an instance, e.g. store={store.__name__}()."
                )
            raise ValueError(f"SessionConfig.store must be a SessionStore instance, got {type(store).__name__}.")
        if callbacks is not None and not isinstance(callbacks, SessionCallbacks):
            raise ValueError(
                f"SessionConfig.callbacks must be a SessionCallbacks instance, got {type(callbacks).__name__}."
            )
        if not isinstance(self.legacy_sse, bool):
            raise ValueError("SessionConfig.legacy_sse must be a bool.")
        if not isinstance(self.sampling_enabled, bool):
            raise ValueError("SessionConfig.sampling_enabled must be a bool.")
        if self.event_subscriber is not None and not self.legacy_sse:
            raise ValueError(
                "SessionConfig.event_subscriber requires legacy_sse=True; "
                "its events are delivered only on the legacy GET stream."
            )
        if self.sampling_enabled and store is None:
            raise ValueError(
                "SessionConfig.sampling_enabled=True requires store; "
                "callback-managed sessions cannot carry sampling requests."
            )
        _check_listen_stream_cap(
            self.max_listen_streams_per_caller, has_store=store is not None, legacy_sse=self.legacy_sse
        )


class _Unset(Enum):
    """Single-member sentinel meaning max_sessions_per_caller was not passed."""

    UNSET = "unset"


_UNSET = _Unset.UNSET


def _resolve_max_sessions_per_caller(
    class_name: str,
    max_sessions: int | None,
    max_sessions_per_caller: int | _Unset | None,
) -> int | None:
    """Validate the session limits and resolve the effective per-caller limit.

    Unset resolves to max(1, max_sessions // 10) when max_sessions is an int,
    else None. An explicit value must be a positive int or None and, when both
    are ints, strictly below max_sessions.

    Args:
        class_name: Store class name, used in error messages.
        max_sessions: The store-wide session cap, or None for unlimited.
        max_sessions_per_caller: The explicit per-caller limit, or the unset sentinel.

    Returns:
        The effective per-caller limit, or None for unlimited.

    Raises:
        ValueError: If a limit is not a positive int or None, or an explicit
            max_sessions_per_caller is not less than max_sessions.
    """
    _validate_positive_limit(class_name, "max_sessions", max_sessions)
    if max_sessions_per_caller is _UNSET:
        return None if max_sessions is None else max(1, max_sessions // 10)
    _validate_positive_limit(class_name, "max_sessions_per_caller", max_sessions_per_caller)
    if max_sessions is not None and max_sessions_per_caller is not None and max_sessions_per_caller >= max_sessions:
        raise ValueError(
            f"{class_name}.max_sessions_per_caller must be less than max_sessions (default {_DEFAULT_MAX_SESSIONS})."
        )
    return max_sessions_per_caller


class InMemorySessionStore(SessionStore):
    """In-memory SessionStore with TTL-based expiration.

    Stores sessions in a dict protected by an asyncio.Lock. Single-process
    only: state is not shared between workers and is lost on restart. Use
    RedisSessionStore for production.

    Expired sessions are removed lazily by get(), peek(), enqueue_message() and
    dequeue_messages(). create() also sweeps every expired session, at most once
    per ttl_seconds, so sessions that are never read again do not accumulate.
    When the store is full (max_sessions, default 10000; None disables the
    cap), the sweep runs at most once per min(1 s, ttl_seconds), then create()
    raises MCPError (-32000) if the store is still full. Every live entry
    counts, including subscriptions/listen sessions.

    The first update() of a session binds it when max_sessions_per_caller is not None.
    The binding counts the other live bound sessions with the same owner (owner
    None is one shared anonymous caller); if that count has reached the limit,
    update() removes the session and raises MCPError (-32000). Later update()
    calls of a bound session are never refused, and sessions that were created
    but never updated do not count. Deleting or expiring a session unbinds it;
    an update() that stores it again is a new binding, checked like a first update().
    max_sessions_per_caller defaults to max(1, max_sessions // 10), which is 1,000
    at the default max_sessions, or None when max_sessions is None; pass None to
    opt out of the limit. An explicit limit must be strictly below max_sessions
    (default 10000) unless max_sessions is None, else ValueError. create() does
    not enforce it, since the owner is bound after creation.

    The per-caller limit is a fairness control, not an abuse boundary. Without
    `auth=AuthConfig(...)` any non-empty X-API-Key or Bearer value is a new caller identity,
    and callers with no identity share one anonymous bucket.

    Attributes:
        ttl_seconds: Seconds of inactivity before a session expires.
        max_sessions: Maximum number of live sessions (default 10000), or None for unlimited.
        max_sessions_per_caller: Maximum live sessions per owner (derived default
            max(1, max_sessions // 10)), or None for unlimited.

    Example::

        store = InMemorySessionStore(ttl_seconds=1800)
        session = await store.create("2025-06-18", {}, {})
        found = await store.get(session.session_id)
        assert found is not None
    """

    def _ttl(self) -> int:
        """Return the public ``ttl_seconds`` attribute as a validated positive int.

        Raises:
            ValueError: If ``ttl_seconds`` was reassigned to something other than a positive int.
        """
        value: int | None = self.ttl_seconds
        _validate_positive_limit("InMemorySessionStore", "ttl_seconds", value, allow_none=False)
        assert value is not None
        return value

    def __init__(
        self,
        *,
        ttl_seconds: int = _DEFAULT_SESSION_TTL_SECONDS,
        max_sessions: int | None = _DEFAULT_MAX_SESSIONS,
        max_sessions_per_caller: int | _Unset | None = _UNSET,
    ) -> None:
        """Initialize the store with a configurable TTL and optional capacity limits.

        Args:
            ttl_seconds: Inactivity TTL in seconds (default 3600).
            max_sessions: Maximum live sessions (default 10000); None is unlimited.
            max_sessions_per_caller: Maximum live sessions bound to one owner, enforced
                when update() first binds a session. Defaults to max(1, max_sessions // 10)
                (1,000 at the default max_sessions), or None when max_sessions is None;
                pass None for unlimited.

        Raises:
            ValueError: If ttl_seconds is not a positive int, if max_sessions or
                max_sessions_per_caller is not a positive int or None, or if
                max_sessions_per_caller is not less than max_sessions.
        """
        _validate_positive_limit("InMemorySessionStore", "ttl_seconds", ttl_seconds, allow_none=False)
        resolved = _resolve_max_sessions_per_caller("InMemorySessionStore", max_sessions, max_sessions_per_caller)
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self.max_sessions_per_caller = resolved
        self._sessions: dict[str, Session] = {}
        self._bound: dict[str, str | None] = {}
        self._bound_by_owner: dict[str | None, set[str]] = {}
        self._lock = asyncio.Lock()
        self._last_sweep = datetime.now(UTC)

    async def create(
        self,
        protocol_version: str,
        client_info: dict,
        capabilities: dict,
    ) -> Session:
        """Create and persist a new session, sweeping expired ones at most once per TTL.

        A full store (max_sessions) sweeps at most once per min(1 s, ttl_seconds).

        Args:
            protocol_version: Negotiated MCP protocol version string.
            client_info: Client implementation info (clientInfo) from the initialize request.
            capabilities: Client capabilities from the initialize request.

        Returns:
            Newly created Session stored in memory.

        Raises:
            MCPError: With code -32000 when the store is full after sweeping.
        """
        now = datetime.now(UTC)
        session = Session(
            session_id=str(uuid.uuid4()),
            created_at=now,
            last_activity=now,
            protocol_version=protocol_version,
            client_info=client_info,
            capabilities=capabilities,
        )
        async with self._lock:
            full = self.max_sessions is not None and len(self._sessions) >= self.max_sessions
            interval = min(_FULL_STORE_SWEEP_SECONDS, self._ttl()) if full else self._ttl()
            if now - self._last_sweep >= timedelta(seconds=interval):
                self._sweep_expired(now)
            if self.max_sessions is not None and len(self._sessions) >= self.max_sessions:
                raise MCPError(code=SERVER_ERROR, message="Too many active sessions")
            self._sessions[session.session_id] = session
        return session

    def _sweep_expired(self, now: datetime) -> None:
        """Remove every expired session and restart the sweep interval.

        Caller must hold the lock.

        Args:
            now: Current time used to judge expiry and stamp the sweep.
        """
        ttl = timedelta(seconds=self._ttl())
        expired = [sid for sid, s in self._sessions.items() if now - s.last_activity > ttl]
        for sid in expired:
            del self._sessions[sid]
            self._unbind(sid)
        self._last_sweep = now
        logger.debug("Session sweep removed %d expired sessions", len(expired))

    async def get(self, session_id: str) -> Session | None:
        """Retrieve a session, returning None if expired or absent.

        Updates last_activity when the session is found and still valid.

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            Session if present and not expired, None otherwise.
        """
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            now = datetime.now(UTC)
            if now - session.last_activity > timedelta(seconds=self._ttl()):
                del self._sessions[session_id]
                self._unbind(session_id)
                logger.debug("Session expired and removed: %s", log_tag(session_id))
                return None
            session.last_activity = now
            return session

    async def peek(self, session_id: str) -> Session | None:
        """Retrieve a session without updating last_activity, returning None if expired or absent.

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            Session if present and not expired, None otherwise.
        """
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return None
            if datetime.now(UTC) - session.last_activity > timedelta(seconds=self._ttl()):
                del self._sessions[session_id]
                self._unbind(session_id)
                logger.debug("Session expired and removed: %s", log_tag(session_id))
                return None
            return session

    async def update(self, session: Session) -> None:
        """Persist changes to an existing session.

        Sets ``last_activity`` to the current UTC time. A bound session whose owner changed
        moves to the new owner without a limit check.

        Args:
            session: Session object with updated fields.

        Raises:
            MCPError: With code -32000 when max_sessions_per_caller is not None, the session
                is not bound (its first update() after create(), or one after it was deleted
                or expired), and its owner already has that many live bound
                sessions; the session is removed first.
        """
        async with self._lock:
            now = datetime.now(UTC)
            session.last_activity = now
            self._sessions[session.session_id] = session
            if session.session_id in self._bound:
                if self._bound[session.session_id] != session.owner:
                    self._unbind(session.session_id)
                    self._bind(session)
                return
            limit = self.max_sessions_per_caller
            if limit is not None and self._bound_count(session, now) >= limit:
                del self._sessions[session.session_id]
                raise MCPError(code=SERVER_ERROR, message="Too many active sessions for this caller")
            self._bind(session)

    def _bind(self, session: Session) -> None:
        """Record the session in the per-caller binding index under its current owner.

        Caller must hold the lock.
        """
        self._bound[session.session_id] = session.owner
        self._bound_by_owner.setdefault(session.owner, set()).add(session.session_id)

    def _live_session(self, session_id: str) -> Session | None:
        """Return the live session, removing it when expired.

        Caller must hold the lock.

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            The session, or None when absent or expired.
        """
        session = self._sessions.get(session_id)
        if session is None:
            return None
        if datetime.now(UTC) - session.last_activity > timedelta(seconds=self._ttl()):
            del self._sessions[session_id]
            self._unbind(session_id)
            return None
        return session

    async def add_subscription(
        self, session_id: str, uri: str, max_subscriptions: int = _SUBSCRIPTIONS_MAX
    ) -> SubscriptionResult:
        """Add a resource URI under the store lock, never reviving a deleted or expired session.

        Args:
            session_id: UUID4 string identifying the session.
            uri: Resource URI to subscribe to.
            max_subscriptions: Largest number of subscriptions a session may hold.

        Returns:
            ADDED, ALREADY_SUBSCRIBED, LIMIT_REACHED, or SESSION_NOT_FOUND.
        """
        async with self._lock:
            session = self._live_session(session_id)
            if session is None:
                return SubscriptionResult.SESSION_NOT_FOUND
            if uri in session.subscriptions:
                return SubscriptionResult.ALREADY_SUBSCRIBED
            if len(session.subscriptions) >= max_subscriptions:
                return SubscriptionResult.LIMIT_REACHED
            session.subscriptions.add(uri)
            session.last_activity = datetime.now(UTC)
            return SubscriptionResult.ADDED

    async def remove_subscription(self, session_id: str, uri: str) -> bool:
        """Remove a resource URI under the store lock, never reviving a deleted or expired session.

        Args:
            session_id: UUID4 string identifying the session.
            uri: Resource URI to unsubscribe from.

        Returns:
            False when the session is absent or expired, True otherwise (including when
            the uri was not subscribed).
        """
        async with self._lock:
            session = self._live_session(session_id)
            if session is None:
                return False
            session.subscriptions.discard(uri)
            session.last_activity = datetime.now(UTC)
            return True

    def _bound_count(self, session: Session, now: datetime) -> int:
        """Count the live bound sessions, other than ``session``, with its owner.

        Caller must hold the lock.

        Args:
            session: Session whose owner bucket is counted.
            now: Current time used to judge expiry.

        Returns:
            Number of matching live sessions.
        """
        ttl = timedelta(seconds=self._ttl())
        others = (
            other
            for sid in self._bound_by_owner.get(session.owner, ())
            if sid != session.session_id and (other := self._sessions.get(sid)) is not None
        )
        return sum(1 for other in others if now - other.last_activity <= ttl)

    def _unbind(self, session_id: str) -> None:
        """Drop a session from the per-caller binding index.

        Caller must hold the lock.

        Args:
            session_id: UUID4 string identifying the session to unbind.
        """
        if session_id not in self._bound:
            return
        owner = self._bound.pop(session_id)
        bucket = self._bound_by_owner[owner]
        bucket.discard(session_id)
        if not bucket:
            del self._bound_by_owner[owner]

    async def delete(self, session_id: str) -> None:
        """Remove a session from the store.

        Args:
            session_id: UUID4 string identifying the session to delete.
        """
        async with self._lock:
            self._sessions.pop(session_id, None)
            self._unbind(session_id)

    async def enqueue_message(self, session_id: str, message: dict) -> None:
        """Append a message to the session's queue, dropping if full.

        Silently drops the message when the queue already holds 1000 messages, or when the
        session is absent or expired (an expired session is evicted).

        Args:
            session_id: UUID4 string identifying the target session.
            message: JSON-RPC notification dict to enqueue.
        """
        async with self._lock:
            session = self._live_session(session_id)
            if session is None:
                return
            if len(session.message_queue) >= _QUEUE_MAX:
                logger.warning("Message queue full for session %s; dropping message", log_tag(session_id))
                return
            session.message_queue.append(message)

    async def dequeue_messages(self, session_id: str) -> list[dict]:
        """Return all queued messages and clear the queue atomically.

        Args:
            session_id: UUID4 string identifying the target session.

        Returns:
            List of queued message dicts; empty list if nothing is queued or the session is
            absent or expired (an expired session is evicted).
        """
        async with self._lock:
            session = self._live_session(session_id)
            if session is None:
                return []
            messages = session.message_queue
            session.message_queue = []
            return messages

    async def list_sessions(self) -> list[str]:
        """Return the ids of all live (non-expired) sessions.

        Expiration is judged against the current time without changing or
        removing expired entries. create()'s sweep removes them, and so does any
        method that looks the session up by id, such as get() or peek(). update()
        does not check expiry.

        Returns:
            List of session_id strings for sessions currently present and unexpired.
        """
        async with self._lock:
            now = datetime.now(UTC)
            ttl = timedelta(seconds=self._ttl())
            return [session_id for session_id, session in self._sessions.items() if now - session.last_activity <= ttl]

    async def find_subscribers(self, uri: str) -> list[str]:
        """Return the ids of live sessions subscribed to the given resource URI.

        Args:
            uri: Resource URI to search subscriptions for.

        Returns:
            List of session_id strings whose subscriptions set contains uri.
        """
        async with self._lock:
            now = datetime.now(UTC)
            ttl = timedelta(seconds=self._ttl())
            return [
                session_id
                for session_id, session in self._sessions.items()
                if now - session.last_activity <= ttl and uri in session.subscriptions
            ]
