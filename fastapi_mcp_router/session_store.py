"""Session storage for stateful MCP connections.

Defines the Session dataclass, the SessionStore ABC, and the InMemorySessionStore
and RedisSessionStore implementations. Sessions track protocol negotiation state
and a bounded message queue for server-to-client notifications.
"""

import asyncio
import hashlib
import json
import logging
import random
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from enum import Enum
from typing import Protocol, runtime_checkable

from fastapi_mcp_router.exceptions import MCPError
from fastapi_mcp_router.telemetry import log_tag

try:
    import redis.asyncio as _aioredis_runtime  # type: ignore[import-untyped]
except ImportError:
    _aioredis_runtime = None


class _AsyncRedisPipeline(Protocol):
    """Structural protocol for the redis.asyncio pipeline object used by RedisSessionStore."""

    def lrange(self, name: str, start: int, end: int) -> object: ...
    def delete(self, *names: str) -> object: ...
    def set(self, name: str, value: str, ex: int | None = None) -> object: ...
    def expire(self, name: str, time: int) -> object: ...
    def zadd(self, name: str, mapping: dict[str, float]) -> object: ...
    def zremrangebyscore(self, name: str, min: float | str, max: float | str) -> object: ...
    def zcard(self, name: str) -> object: ...
    def zrem(self, name: str, *values: str) -> object: ...
    async def execute(self) -> list[object]: ...


@runtime_checkable
class _AsyncRedisClient(Protocol):
    """Structural protocol for the redis.asyncio.Redis interface used by RedisSessionStore."""

    def get(self, name: str) -> Awaitable[str | bytes | None]: ...
    def delete(self, *names: str) -> Awaitable[object]: ...
    def eval(self, script: str, numkeys: int, *keys_and_args: str | int) -> Awaitable[object]: ...
    def pipeline(self) -> _AsyncRedisPipeline: ...
    def scan_iter(self, match: str | None = None) -> AsyncIterator[str | bytes]: ...
    def mget(self, keys: list[str]) -> Awaitable[list[str | bytes | None]]: ...
    def zadd(self, name: str, mapping: dict[str, float]) -> Awaitable[object]: ...
    def zcard(self, name: str) -> Awaitable[int]: ...
    def zremrangebyscore(self, name: str, min: float | str, max: float | str) -> Awaitable[object]: ...
    def zrem(self, name: str, *values: str) -> Awaitable[object]: ...


# Keep the logger name stable across the module split; operators and caplog tests rely on it.
logger = logging.getLogger("fastapi_mcp_router.session")


_QUEUE_MAX = 1000
# Atomic capped push on one key: LPUSH + EXPIRE only below the cap, so the newest message is dropped at the cap.
_CAPPED_PUSH_SCRIPT = """
if redis.call('LLEN', KEYS[1]) < tonumber(ARGV[2]) then
    redis.call('LPUSH', KEYS[1], ARGV[1])
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[3]))
    return 1
end
return 0
"""
# Compare-and-set on the session record: SET with the TTL only while the stored value still equals the one read.
_COMPARE_AND_SET_SCRIPT = """
if redis.call('GET', KEYS[1]) == ARGV[1] then
    redis.call('SET', KEYS[1], ARGV[2], 'EX', tonumber(ARGV[3]))
    return 1
end
return 0
"""
_SUBSCRIPTIONS_MAX = 100
_SUBSCRIPTION_CAS_ATTEMPTS = 20
_SUBSCRIPTION_CAS_BACKOFF_STEP_SECONDS = 0.001
_SUBSCRIPTION_CAS_BACKOFF_MAX_SECONDS = 0.01
_SCAN_MGET_CHUNK_SIZE = 500


def _redis_error(operation: str, exc: BaseException) -> MCPError:
    """Log a Redis failure with its traceback and build a sanitized protocol error.

    The exception text can carry the Redis host and port, so it goes to the log
    only; the returned error names just the failed operation.

    Args:
        operation: Short description of the failed operation, such as ``"creating session"``.
        exc: The underlying Redis (or serialization) exception.

    Returns:
        MCPError with code -32603 and a message free of Redis connection details.
    """
    logger.error("Redis error %s", operation, exc_info=exc)
    return MCPError(code=-32603, message=f"Redis error {operation}")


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
        last_activity: UTC datetime of the last access. A store's get() sets it to the
            current time on the returned object; the Redis store persists it only on
            create() and update().
        protocol_version: Negotiated MCP protocol version string.
        client_info: Client implementation info (clientInfo) from the initialize request.
        capabilities: Client capabilities from the initialize request.
        message_queue: Queued server-to-client messages, max 1000.
        subscriptions: Resource URIs with active subscriptions, max 100.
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
    changes.

    Example::

        class RedisSessionStore(SessionStore):
            async def create(self, protocol_version, client_info, capabilities):
                ...

            async def peek(self, session_id):
                # read-only lookup: GET + deserialize, no write or TTL refresh
                ...
    """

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

        Updates last_activity on the session when found and not expired.

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            Session if found and not expired, None otherwise.
        """
        ...

    @abstractmethod
    async def peek(self, session_id: str) -> Session | None:
        """Return a session without refreshing its activity or TTL.

        The router calls ``peek()`` before checking the session owner so a non-owner
        cannot keep another caller's session alive.

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            Session if found and not expired, None otherwise.
        """
        ...

    @abstractmethod
    async def update(self, session: Session) -> None:
        """Persist changes to an existing session.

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

        Silently drops the message if the queue already holds 1000 messages.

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
            List of queued message dicts; empty list if none queued or session absent.
        """
        ...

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

    async def add_subscription(
        self, session_id: str, uri: str, max_subscriptions: int = _SUBSCRIPTIONS_MAX
    ) -> SubscriptionResult:
        """Add a resource URI to a session's subscriptions without losing concurrent changes.

        Not abstract: the default reads the session with ``get()``, adds the uri, and
        writes it back with ``update()``. That read-modify-write loses a concurrent
        change on a store whose ``update()`` replaces the whole record; override it
        with an atomic step when the store is shared across workers.

        Args:
            session_id: UUID4 string identifying the session.
            uri: Resource URI to subscribe to.
            max_subscriptions: Largest number of subscriptions a session may hold.

        Returns:
            ADDED, ALREADY_SUBSCRIBED, LIMIT_REACHED, or SESSION_NOT_FOUND.

        Note:
            A direct caller gets no index or owner refresh from the Redis override; call
            ``get()`` first, as the router does.
        """
        session = await self.get(session_id)
        if session is None:
            return SubscriptionResult.SESSION_NOT_FOUND
        if uri in session.subscriptions:
            return SubscriptionResult.ALREADY_SUBSCRIBED
        if len(session.subscriptions) >= max_subscriptions:
            return SubscriptionResult.LIMIT_REACHED
        session.subscriptions.add(uri)
        await self.update(session)
        return SubscriptionResult.ADDED

    async def remove_subscription(self, session_id: str, uri: str) -> bool:
        """Remove a resource URI from a session's subscriptions without losing concurrent changes.

        Not abstract: the default reads with ``get()`` and writes back with ``update()``.
        Override it with an atomic step when the store is shared across workers.

        Args:
            session_id: UUID4 string identifying the session.
            uri: Resource URI to unsubscribe from.

        Returns:
            False when the session is absent or expired, True otherwise (including when
            the uri was not subscribed).
        """
        session = await self.get(session_id)
        if session is None:
            return False
        session.subscriptions.discard(uri)
        await self.update(session)
        return True


def _session_refresh_seconds(store: SessionStore, ceiling: float) -> float:
    """Return how often an open stream refreshes its session.

    At least twice per store TTL, so a short TTL cannot expire a live stream.

    Args:
        store: The session store.
        ceiling: Longest interval allowed when the TTL is long or unknown.

    Returns:
        Seconds between session refreshes.
    """
    store_ttl = getattr(store, "ttl_seconds", None)
    if isinstance(store_ttl, int | float) and store_ttl > 0:
        return min(ceiling, store_ttl / 2)
    return ceiling


# Shortest gap between sweeps of a full in-memory store, so a flood of creates cannot rescan it each time.
_FULL_STORE_SWEEP_SECONDS = 1.0


# Most compact-JSON UTF-8 bytes clientInfo and capabilities may add up to at session creation.
_MAX_CLIENT_PARAMS_BYTES = 16_384
_DEFAULT_MAX_SESSIONS = 10_000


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
            code=-32602,
            message=f"Invalid params: clientInfo and capabilities exceed {_MAX_CLIENT_PARAMS_BYTES} bytes",
        )


def _validate_positive_limit(class_name: str, name: str, value: object) -> None:
    """Raise ValueError unless ``value`` is None or a positive int (bool rejected).

    Args:
        class_name: Class whose argument is validated, used in the error message.
        name: Argument name, used in the error message.
        value: The candidate limit.

    Raises:
        ValueError: If value is not a positive int or None.
    """
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value <= 0):
        raise ValueError(f"{class_name}.{name} must be a positive int or None.")


class _Unset(Enum):
    """Single-member sentinel meaning max_sessions_per_caller was not passed."""

    UNSET = "unset"


_UNSET = _Unset.UNSET


class _Unchanged(Enum):
    """Single-member sentinel for a subscription edit that has nothing to write."""

    UNCHANGED = "unchanged"


_UNCHANGED = _Unchanged.UNCHANGED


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


def _stored_owner(raw: str | bytes) -> str | _Unset | None:
    """Return the owner in a stored session record, or _UNSET when it cannot be read.

    Reads only the owner field, so a record that _deserialize would reject still
    yields its owner when that field is a str or None.

    Args:
        raw: The serialized session record from Redis.

    Returns:
        The owner string, None for an anonymous session, or _UNSET when the record
        is not JSON, not an object, or holds an owner that is not a str or None.
    """
    try:
        data = json.loads(raw)
    except ValueError:
        logger.warning("Unreadable session record; skipping owner cleanup")
        return _UNSET
    owner = data.get("owner") if isinstance(data, dict) else _UNSET
    return owner if owner is None or isinstance(owner, str) else _UNSET


class InMemorySessionStore(SessionStore):
    """In-memory SessionStore with TTL-based expiration.

    Stores sessions in a dict protected by an asyncio.Lock. Single-process
    only: state is not shared between workers and is lost on restart. Use
    RedisSessionStore for production.

    Expired sessions are removed lazily by get(). create() also sweeps every
    expired session, at most once per ttl_seconds, so sessions that are never
    read again do not accumulate. When the store is full (max_sessions,
    default 10000; None disables the cap), create() sweeps immediately regardless of the interval, then raises
    MCPError (-32000) if it is still full. Every live entry counts, including
    subscriptions/listen sessions.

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

    The per-caller limit is a fairness control, not an abuse boundary. Without an
    auth_validator any non-empty X-API-Key or Bearer value is a new caller identity,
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

    def __init__(
        self,
        ttl_seconds: int = 3600,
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
            ValueError: If max_sessions or max_sessions_per_caller is not a positive int
                or None, or if max_sessions_per_caller is not less than max_sessions.
        """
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
            interval = min(_FULL_STORE_SWEEP_SECONDS, self.ttl_seconds) if full else self.ttl_seconds
            if now - self._last_sweep >= timedelta(seconds=interval):
                self._sweep_expired(now)
            if self.max_sessions is not None and len(self._sessions) >= self.max_sessions:
                raise MCPError(code=-32000, message="Too many active sessions")
            self._sessions[session.session_id] = session
        return session

    def _sweep_expired(self, now: datetime) -> None:
        """Remove every expired session and restart the sweep interval.

        Caller must hold the lock.

        Args:
            now: Current time used to judge expiry and stamp the sweep.
        """
        ttl = timedelta(seconds=self.ttl_seconds)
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
            if now - session.last_activity > timedelta(seconds=self.ttl_seconds):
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
            if datetime.now(UTC) - session.last_activity > timedelta(seconds=self.ttl_seconds):
                del self._sessions[session_id]
                self._unbind(session_id)
                logger.debug("Session expired and removed: %s", log_tag(session_id))
                return None
            return session

    async def update(self, session: Session) -> None:
        """Persist changes to an existing session.

        Args:
            session: Session object with updated fields.

        Raises:
            MCPError: With code -32000 when max_sessions_per_caller is not None, the session
                is not bound (its first update() after create(), or one after it was deleted
                or expired), and its owner already has that many live bound
                sessions; the session is removed first.
        """
        async with self._lock:
            self._sessions[session.session_id] = session
            if session.session_id in self._bound:
                return
            limit = self.max_sessions_per_caller
            if limit is not None and self._bound_count(session, datetime.now(UTC)) >= limit:
                del self._sessions[session.session_id]
                raise MCPError(code=-32000, message="Too many active sessions for this caller")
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
        if datetime.now(UTC) - session.last_activity > timedelta(seconds=self.ttl_seconds):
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
        ttl = timedelta(seconds=self.ttl_seconds)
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

        Silently drops the message when the queue already holds 1000 messages.

        Args:
            session_id: UUID4 string identifying the target session.
            message: JSON-RPC notification dict to enqueue.
        """
        async with self._lock:
            session = self._sessions.get(session_id)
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
            List of queued message dicts; empty list if none queued or session absent.
        """
        async with self._lock:
            session = self._sessions.get(session_id)
            if session is None:
                return []
            messages = session.message_queue
            session.message_queue = []
            return messages

    async def list_sessions(self) -> list[str]:
        """Return the ids of all live (non-expired) sessions.

        Expiration is judged against the current time without mutating or
        removing expired entries; expired sessions are removed by get() and by
        create()'s sweep.

        Returns:
            List of session_id strings for sessions currently present and unexpired.
        """
        async with self._lock:
            now = datetime.now(UTC)
            return [
                session_id
                for session_id, session in self._sessions.items()
                if now - session.last_activity <= timedelta(seconds=self.ttl_seconds)
            ]

    async def find_subscribers(self, uri: str) -> list[str]:
        """Return the ids of live sessions subscribed to the given resource URI.

        Args:
            uri: Resource URI to search subscriptions for.

        Returns:
            List of session_id strings whose subscriptions set contains uri.
        """
        async with self._lock:
            now = datetime.now(UTC)
            return [
                session_id
                for session_id, session in self._sessions.items()
                if now - session.last_activity <= timedelta(seconds=self.ttl_seconds) and uri in session.subscriptions
            ]


class RedisSessionStore(SessionStore):
    """Redis-backed SessionStore with TTL-based expiration.

    Stores session data as a JSON string at key ``mcp:session:{session_id}``
    and the message queue as a Redis list at ``mcp:queue:{session_id}``.
    create() and update() write the session with ``SET key value EX ttl``. get()
    sends no ``SET``: it refreshes the TTL with ``EXPIRE``, which does not create a
    missing key, so it does not overwrite a concurrent update() or recreate a
    deleted session; when ``EXPIRE`` finds the key gone, it removes the index and
    owner entries it just added and returns None. The stored ``last_activity`` is
    the time of the last create() or update() (informational); get() returns a
    Session whose last_activity is the current time. enqueue_message runs one
    ``EVAL`` script on ``mcp:queue:{id}``: below 1,000 messages it runs ``LPUSH``
    and ``EXPIRE`` and returns 1; otherwise it pushes nothing, returns 0, and the
    store logs the drop.

    redis.asyncio is an optional dependency. Import this class only when
    redis-py is installed; constructing it without redis installed raises
    ``RuntimeError``.

    When max_sessions is set, a sorted set at ``mcp:session-index`` scores each
    session id by its key's expiry time; get() and update() refresh the score
    whenever they refresh the key TTL. If get()'s EXPIRE finds the key gone
    (concurrent delete or expiry), get() removes the index and owner entries it
    just added and returns None. create() prunes expired entries, counts
    the rest, and refuses a new session at the cap. The cap is soft: the count and
    the insert are not atomic, so concurrent creates can overshoot slightly.

    max_sessions_per_caller defaults to max(1, max_sessions // 10), which is 1,000
    at the default max_sessions, or None when max_sessions is None; pass None to
    opt out of the limit. When max_sessions_per_caller is not None, a sorted set per owner at
    ``mcp:session-owner:{sha256(owner)}`` (``mcp:session-owner:anonymous`` for
    owner None) scores each bound session id by its key's expiry time. create()
    binds nothing; the first update() of a session binds it and, if that makes
    the owner's live count exceed the limit, removes the session and raises
    MCPError (-32000). Later update() calls of a bound session are never refused.
    get() re-adds the session to its owner set so sessions created before the
    limit existed are counted on first read; a get() before the first update()
    therefore binds the session without the limit check, and that update() is
    not refused (the router always calls update() right after create()).
    delete() reads the session first to
    find its owner and removes the owner entry, two extra round trips. On standalone Redis the prune, ZADD and
    ZCARD run in one MULTI/EXEC transaction, so concurrent bindings cannot
    overshoot: a binding never succeeds past the limit. The refused entry counts
    until it is removed (one more round trip), so a concurrent binding in that
    window can be refused even though it would have fit. On Redis Cluster the
    pipelines are not transactional, so the per-owner limit is soft there and
    concurrent bindings can overshoot slightly.

    Attributes:
        ttl_seconds: Seconds until a session key expires in Redis.
        max_sessions: Maximum live sessions (default 10000), or None for unlimited.
        max_sessions_per_caller: Maximum live sessions per owner, or None for unlimited.

    Example::

        import redis.asyncio as aioredis
        client = aioredis.Redis.from_url("redis://localhost")
        store = RedisSessionStore(redis_client=client, ttl_seconds=7200)
        session = await store.create("2025-06-18", {}, {})
        found = await store.get(session.session_id)
        assert found is not None
    """

    def __init__(
        self,
        redis_client: object,
        ttl_seconds: int = 7200,
        max_sessions: int | None = _DEFAULT_MAX_SESSIONS,
        max_sessions_per_caller: int | _Unset | None = _UNSET,
    ) -> None:
        """Initialize with an existing async Redis connection.

        Args:
            redis_client: A ``redis.asyncio.Redis`` instance (already connected).
            ttl_seconds: Session key TTL in seconds (default 7200).
            max_sessions: Maximum live sessions (default 10000); None is unlimited.
            max_sessions_per_caller: Maximum live sessions bound to one owner. Defaults to
                max(1, max_sessions // 10), or None when max_sessions is None; pass None
                for unlimited.

        Raises:
            RuntimeError: If redis.asyncio is not installed.
            ValueError: If max_sessions or max_sessions_per_caller is not a positive int
                or None, or if max_sessions_per_caller is not less than max_sessions.
        """
        if _aioredis_runtime is None:
            raise RuntimeError("redis-py is required for RedisSessionStore. Install it with: pip install redis")
        resolved = _resolve_max_sessions_per_caller("RedisSessionStore", max_sessions, max_sessions_per_caller)
        self._redis: _AsyncRedisClient = redis_client  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self.max_sessions_per_caller = resolved

    def _session_key(self, session_id: str) -> str:
        return f"mcp:session:{session_id}"

    def _owner_key(self, owner: str | None) -> str:
        if owner is None:
            return "mcp:session-owner:anonymous"
        return "mcp:session-owner:" + hashlib.sha256(owner.encode(errors="surrogatepass")).hexdigest()

    def _queue_key(self, session_id: str) -> str:
        return f"mcp:queue:{session_id}"

    def _index_key(self) -> str:
        return "mcp:session-index"

    async def _write_session(self, session: Session, *, track_owner: bool = True, enforce_limit: bool = False) -> None:
        """Persist the session with its TTL and refresh its index score in one round trip.

        With a per-caller limit and track_owner, the same pipeline also adds the session to
        its owner set. With enforce_limit it first prunes expired owner entries and counts
        the set; a new binding past the limit is removed and refused.

        Raises:
            MCPError: -32000 when enforce_limit refuses a new binding; -32603 if cleanup fails.
        """
        session_key = self._session_key(session.session_id)
        expires_at = time.time() + self.ttl_seconds
        limit = self.max_sessions_per_caller
        owner_key = self._owner_key(session.owner)
        track = limit is not None and track_owner
        pipe = self._redis.pipeline()
        pipe.set(session_key, self._serialize(session), ex=self.ttl_seconds)
        if self.max_sessions is not None:
            pipe.zadd(self._index_key(), {session.session_id: expires_at})
        if track and enforce_limit:
            pipe.zremrangebyscore(owner_key, "-inf", time.time())
        if track:
            pipe.zadd(owner_key, {session.session_id: expires_at})
        if track and enforce_limit:
            pipe.zcard(owner_key)
        if track:
            pipe.expire(owner_key, self.ttl_seconds)
        results = await pipe.execute()
        if track and enforce_limit and limit is not None and results[-3] == 1 and int(results[-2]) > limit:  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
            await self._refuse_binding(session.session_id, owner_key)

    async def _refuse_binding(self, session_id: str, owner_key: str) -> None:
        """Remove a session that exceeded the per-caller limit, then raise -32000."""
        try:
            pipe = self._redis.pipeline()
            pipe.zrem(owner_key, session_id)
            pipe.delete(self._session_key(session_id), self._queue_key(session_id))
            if self.max_sessions is not None:
                pipe.zrem(self._index_key(), session_id)
            await pipe.execute()
        except Exception as e:
            raise _redis_error("updating session", e) from e
        raise MCPError(code=-32000, message="Too many active sessions for this caller")

    async def _reserve_slot(self) -> None:
        """Prune expired index entries and refuse a new session at the cap."""
        index_key = self._index_key()
        await self._redis.zremrangebyscore(index_key, "-inf", time.time())
        if await self._redis.zcard(index_key) >= (self.max_sessions or 0):
            raise MCPError(code=-32000, message="Too many active sessions")

    def _serialize(self, session: Session) -> str:
        return json.dumps(
            {
                "session_id": session.session_id,
                "created_at": session.created_at.isoformat(),
                "last_activity": session.last_activity.isoformat(),
                "protocol_version": session.protocol_version,
                "client_info": session.client_info,
                "capabilities": session.capabilities,
                "subscriptions": list(session.subscriptions),
                "owner": session.owner,
            }
        )

    def _deserialize(self, raw: str) -> Session:
        data = json.loads(raw)
        return Session(
            session_id=data["session_id"],
            created_at=datetime.fromisoformat(data["created_at"]),
            last_activity=datetime.fromisoformat(data["last_activity"]),
            protocol_version=data["protocol_version"],
            client_info=data["client_info"],
            capabilities=data["capabilities"],
            subscriptions=set(data.get("subscriptions", [])),
            owner=data.get("owner"),
        )

    async def create(
        self,
        protocol_version: str,
        client_info: dict,
        capabilities: dict,
    ) -> Session:
        """Create and persist a new session in Redis.

        Args:
            protocol_version: Negotiated MCP protocol version string.
            client_info: Client implementation info (clientInfo) from the initialize request.
            capabilities: Client capabilities from the initialize request.

        Returns:
            Newly created Session stored in Redis.

        Raises:
            MCPError: -32000 at the max_sessions cap; -32603 if the Redis operation fails.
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
        try:
            if self.max_sessions is not None:
                await self._reserve_slot()
            await self._write_session(session, track_owner=False)
        except MCPError:
            raise
        except Exception as e:
            raise _redis_error("creating session", e) from e
        return session

    async def get(self, session_id: str) -> Session | None:
        """Retrieve a session from Redis, returning None if absent or expired.

        Never rewrites the stored value: one pipeline refreshes the key TTL with
        EXPIRE and, with max_sessions set, the session's index score. With a
        per-caller limit it also adds the session to its owner set. The returned
        Session carries last_activity set to now; the stored value keeps the time of
        the last create() or update(). If EXPIRE finds the key gone (concurrent
        delete or expiry), the index and owner entries just added are removed and
        None is returned.

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            Session if present, None otherwise.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        try:
            raw = await self._redis.get(self._session_key(session_id))
        except Exception as e:
            raise _redis_error("fetching session", e) from e
        if raw is None:
            return None
        session = self._deserialize(raw if isinstance(raw, str) else raw.decode())
        session.last_activity = datetime.now(UTC)
        try:
            if not await self._touch_session(session):
                return None
        except Exception as e:
            raise _redis_error("updating session activity", e) from e
        return session

    async def _touch_session(self, session: Session) -> bool:
        """Refresh the key TTL, index score and owner entry without writing the session value.

        Returns:
            False when the key was gone, after removing the index and owner entries just added.
        """
        session_key = self._session_key(session.session_id)
        expires_at = time.time() + self.ttl_seconds
        owner_key = self._owner_key(session.owner)
        track = self.max_sessions_per_caller is not None
        pipe = self._redis.pipeline()
        pipe.expire(session_key, self.ttl_seconds)
        if self.max_sessions is not None:
            pipe.zadd(self._index_key(), {session.session_id: expires_at})
        if track:
            pipe.zadd(owner_key, {session.session_id: expires_at})
            pipe.expire(owner_key, self.ttl_seconds)
        results = await pipe.execute()
        if results[0]:
            return True
        cleanup = self._redis.pipeline()
        if self.max_sessions is not None:
            cleanup.zrem(self._index_key(), session.session_id)
        if track:
            cleanup.zrem(owner_key, session.session_id)
        if self.max_sessions is not None or track:
            await cleanup.execute()
        return False

    async def peek(self, session_id: str) -> Session | None:
        """Retrieve a session from Redis without refreshing last_activity or the TTL.

        Args:
            session_id: UUID4 string identifying the session.

        Returns:
            Session if present, None otherwise.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        try:
            raw = await self._redis.get(self._session_key(session_id))
        except Exception as e:
            raise _redis_error("fetching session", e) from e
        if raw is None:
            return None
        return self._deserialize(raw if isinstance(raw, str) else raw.decode())

    async def update(self, session: Session) -> None:
        """Persist changes to an existing session in Redis.

        Refreshes the key TTL and, with max_sessions set, the session's index score.
        With a per-caller limit, a new binding past the limit removes the session.

        Args:
            session: Session object with updated fields to persist.

        Raises:
            MCPError: -32000 when a new binding exceeds max_sessions_per_caller;
                -32603 if the Redis operation (or the refusal cleanup) fails.
        """
        try:
            await self._write_session(session, enforce_limit=True)
        except MCPError:
            raise
        except Exception as e:
            raise _redis_error("updating session", e) from e

    async def _swap_record(self, session_id: str, raw: str, record: dict) -> bool:
        """Write ``record`` over the stored value only while it still equals ``raw``.

        Returns:
            True when the write applied; False when another writer changed the record first.
        """
        applied = await self._redis.eval(
            _COMPARE_AND_SET_SCRIPT, 1, self._session_key(session_id), raw, json.dumps(record), self.ttl_seconds
        )
        return bool(applied)

    async def _edit_subscriptions(
        self, session_id: str, edit: Callable[[list[str]], SubscriptionResult | _Unchanged | None]
    ) -> SubscriptionResult | _Unchanged:
        """Edit the stored subscription list with an atomic compare-and-set, retrying on contention.

        Makes at most ``_SUBSCRIPTION_CAS_ATTEMPTS`` (20) attempts, sleeping a randomized
        backoff (up to 1 ms times the attempt number, capped at 10 ms) between them, then raises.

        Args:
            session_id: UUID4 string identifying the session.
            edit: Changes the list in place; returns a result or ``_UNCHANGED`` to stop without
                writing, or None to write.

        Returns:
            The result ``edit`` returned, ADDED after a write, or SESSION_NOT_FOUND.

        Raises:
            MCPError: -32603 if Redis fails or the record keeps changing under the retries.
        """
        try:
            for attempt in range(1, _SUBSCRIPTION_CAS_ATTEMPTS + 1):
                raw = await self._redis.get(self._session_key(session_id))
                if raw is None:
                    return SubscriptionResult.SESSION_NOT_FOUND
                text = raw if isinstance(raw, str) else raw.decode()
                record = json.loads(text)
                subscriptions = list(record.get("subscriptions", []))
                stop = edit(subscriptions)
                if stop is not None:
                    return stop
                record["subscriptions"] = subscriptions
                record["last_activity"] = datetime.now(UTC).isoformat()
                if await self._swap_record(session_id, text, record):
                    return SubscriptionResult.ADDED
                backoff = min(_SUBSCRIPTION_CAS_BACKOFF_STEP_SECONDS * attempt, _SUBSCRIPTION_CAS_BACKOFF_MAX_SECONDS)
                await asyncio.sleep(random.uniform(0, backoff))
        except Exception as e:
            raise _redis_error("updating subscriptions", e) from e
        raise _redis_error("updating subscriptions", RuntimeError("session record kept changing"))

    async def add_subscription(
        self, session_id: str, uri: str, max_subscriptions: int = _SUBSCRIPTIONS_MAX
    ) -> SubscriptionResult:
        """Add a resource URI atomically, enforcing the cap against the stored record.

        Reads the record and writes it back with a compare-and-set Lua script, retrying
        when another writer changed it, so concurrent subscribes keep every uri and
        cannot exceed ``max_subscriptions``. Refreshes the key TTL; the owner and
        index entries are untouched (``get()`` refreshed them).

        Args:
            session_id: UUID4 string identifying the session.
            uri: Resource URI to subscribe to.
            max_subscriptions: Largest number of subscriptions a session may hold.

        Returns:
            ADDED, ALREADY_SUBSCRIBED, LIMIT_REACHED, or SESSION_NOT_FOUND.

        Raises:
            MCPError: -32603 if the Redis operation fails or contention outlasts 20 attempts.
        """

        def edit(subscriptions: list[str]) -> SubscriptionResult | _Unchanged | None:
            if uri in subscriptions:
                return SubscriptionResult.ALREADY_SUBSCRIBED
            if len(subscriptions) >= max_subscriptions:
                return SubscriptionResult.LIMIT_REACHED
            subscriptions.append(uri)
            return None

        result = await self._edit_subscriptions(session_id, edit)
        assert isinstance(result, SubscriptionResult)  # edit never returns _UNCHANGED
        return result

    async def remove_subscription(self, session_id: str, uri: str) -> bool:
        """Remove a resource URI atomically, keeping concurrent subscription changes.

        Args:
            session_id: UUID4 string identifying the session.
            uri: Resource URI to unsubscribe from.

        Returns:
            False when the session is absent or expired, True otherwise.

        Raises:
            MCPError: -32603 if the Redis operation fails or contention outlasts the retries.
        """

        def edit(subscriptions: list[str]) -> SubscriptionResult | _Unchanged | None:
            if uri not in subscriptions:
                return _UNCHANGED
            subscriptions.remove(uri)
            return None

        result = await self._edit_subscriptions(session_id, edit)
        return result is not SubscriptionResult.SESSION_NOT_FOUND

    async def delete(self, session_id: str) -> None:
        """Remove a session and its message queue from Redis.

        With a per-caller limit it first reads the session to find its owner and
        removes it from the owner set before deleting the key, so a failure leaves
        the session intact for a retry. An absent session, or a record whose owner
        cannot be read, skips that step and is still deleted.

        Args:
            session_id: UUID4 string identifying the session to delete.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        try:
            if self.max_sessions_per_caller is not None:
                raw = await self._redis.get(self._session_key(session_id))
                owner = _UNSET if raw is None else _stored_owner(raw)
                if owner is not _UNSET:
                    await self._redis.zrem(self._owner_key(owner), session_id)
            await self._redis.delete(
                self._session_key(session_id),
                self._queue_key(session_id),
            )
            if self.max_sessions is not None:
                await self._redis.zrem(self._index_key(), session_id)
        except Exception as e:
            raise _redis_error("deleting session", e) from e

    async def enqueue_message(self, session_id: str, message: dict) -> None:
        """Append a message to the session's Redis list queue, dropping if full.

        Silently drops the message when the queue already holds 1000 messages.

        Args:
            session_id: UUID4 string identifying the target session.
            message: JSON-RPC notification dict to enqueue.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        queue_key = self._queue_key(session_id)
        try:
            pushed = await self._redis.eval(
                _CAPPED_PUSH_SCRIPT, 1, queue_key, json.dumps(message), _QUEUE_MAX, self.ttl_seconds
            )
            if not pushed:
                logger.warning("Message queue full for session %s; dropping message", log_tag(session_id))
        except Exception as e:
            raise _redis_error("enqueuing message", e) from e

    async def dequeue_messages(self, session_id: str) -> list[dict]:
        """Return all queued messages and clear the queue atomically.

        Uses a Redis pipeline to issue LRANGE and DEL in a single round-trip,
        preventing a concurrent reader from observing the same messages between
        the two commands.

        Args:
            session_id: UUID4 string identifying the target session.

        Returns:
            List of queued message dicts; empty list if none queued or session absent.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        queue_key = self._queue_key(session_id)
        for attempt in range(2):
            try:
                pipe = self._redis.pipeline()
                pipe.lrange(queue_key, 0, -1)
                pipe.delete(queue_key)
                results = await pipe.execute()
                raw_messages: list[str | bytes] = results[0]  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
                if not raw_messages:
                    return []
                raw_messages.reverse()
                return [json.loads(m if isinstance(m, str) else m.decode()) for m in raw_messages]
            except MCPError:
                raise
            except (ConnectionError, TimeoutError, OSError) as e:
                if attempt == 0:
                    logger.warning("dequeue_messages transient failure for %s, retrying: %.80r", log_tag(session_id), e)
                    await asyncio.sleep(0.5)
                    continue
                raise _redis_error("dequeuing messages", e) from e
            except Exception as e:
                raise _redis_error("dequeuing messages", e) from e
        return []  # unreachable but satisfies type checker

    async def _scan_key_chunks(self, prefix: str) -> AsyncIterator[list[str]]:
        """Yield session keys matching prefix in fixed-size chunks.

        Batches the non-blocking SCAN cursor into chunks of at most
        ``_SCAN_MGET_CHUNK_SIZE`` keys so callers can process (and, for
        ``find_subscribers``, MGET) the keyspace incrementally instead of
        buffering every matched key/value in memory at once. Peak memory is
        bounded by chunk size rather than by the number of live sessions.

        Args:
            prefix: Key prefix to match, e.g. ``self._session_key("")``.

        Yields:
            Lists of decoded key strings, each with at most
            ``_SCAN_MGET_CHUNK_SIZE`` entries.
        """
        chunk: list[str] = []
        async for key in self._redis.scan_iter(match=f"{prefix}*"):  # type: ignore[attr-defined]
            chunk.append(key if isinstance(key, str) else key.decode())
            if len(chunk) >= _SCAN_MGET_CHUNK_SIZE:
                yield chunk
                chunk = []
        if chunk:
            yield chunk

    async def list_sessions(self) -> list[str]:
        """Return the ids of all live session keys in Redis.

        Enumerates keys via non-blocking SCAN (not KEYS) over the
        ``mcp:session:*`` namespace, processed in fixed-size chunks so peak
        memory during enumeration is bounded rather than growing with the
        SCAN cursor. Only unexpired keys exist in Redis (TTL-based
        expiration removes them automatically), so every matched key
        represents a live session.

        Returns:
            List of session_id strings for sessions currently present in Redis.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        prefix = self._session_key("")
        try:
            session_ids: list[str] = []
            async for chunk in self._scan_key_chunks(prefix):
                session_ids.extend(key[len(prefix) :] for key in chunk)
            return session_ids
        except Exception as e:
            raise _redis_error("listing sessions", e) from e

    async def find_subscribers(self, uri: str) -> list[str]:
        """Return the ids of live sessions subscribed to the given resource URI.

        Scans session keys in fixed-size chunks, issuing one batched
        ``MGET`` per chunk (rather than one ``GET`` per key, or a single
        ``MGET`` across the entire keyspace) and filtering by subscription
        incrementally. Peak memory is bounded by chunk size rather than by
        the number of live sessions. A key that expires between its SCAN and
        MGET yields ``None`` for that slot and is skipped.

        Args:
            uri: Resource URI to search subscriptions for.

        Returns:
            List of session_id strings whose subscriptions set contains uri.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        prefix = self._session_key("")
        try:
            subscriber_ids: list[str] = []
            async for chunk in self._scan_key_chunks(prefix):
                raw_values = await self._redis.mget(chunk)
                for raw in raw_values:
                    if raw is None:
                        continue
                    session = self._deserialize(raw if isinstance(raw, str) else raw.decode())
                    if uri in session.subscriptions:
                        subscriber_ids.append(session.session_id)
            return subscriber_ids
        except Exception as e:
            raise _redis_error("finding subscribers", e) from e
