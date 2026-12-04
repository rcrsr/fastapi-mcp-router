"""Session storage for stateful MCP connections.

Defines the Session dataclass, the SessionStore ABC, and the InMemorySessionStore
and RedisSessionStore implementations. Sessions track protocol negotiation state
and a bounded message queue for server-to-client notifications.
"""

import asyncio
import json
import logging
import time
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable

from fastapi_mcp_router.exceptions import MCPError

try:
    import redis.asyncio as _aioredis_runtime  # type: ignore[import-untyped]
except ImportError:
    _aioredis_runtime = None


class _AsyncRedisPipeline(Protocol):
    """Structural protocol for the redis.asyncio pipeline object used by RedisSessionStore."""

    def lrange(self, name: str, start: int, end: int) -> object: ...
    def delete(self, *names: str) -> object: ...
    async def execute(self) -> list[object]: ...


@runtime_checkable
class _AsyncRedisClient(Protocol):
    """Structural protocol for the redis.asyncio.Redis interface used by RedisSessionStore."""

    def set(self, name: str, value: str) -> Awaitable[object]: ...
    def get(self, name: str) -> Awaitable[str | bytes | None]: ...
    def expire(self, name: str, time: int) -> Awaitable[object]: ...
    def delete(self, *names: str) -> Awaitable[object]: ...
    def llen(self, name: str) -> Awaitable[int]: ...
    def lpush(self, name: str, *values: str) -> Awaitable[object]: ...
    def lrange(self, name: str, start: int, end: int) -> Awaitable[list[str | bytes]]: ...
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
_SUBSCRIPTIONS_MAX = 100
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


@dataclass
class Session:
    """MCP session state for a single connected client.

    Tracks protocol negotiation, client capabilities, and queued
    server-to-client messages for a single stateful connection.

    Attributes:
        session_id: UUID4 string, immutable after creation.
        created_at: UTC datetime when the session was created, immutable.
        last_activity: UTC datetime of the last access; updated on each get().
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

    When max_sessions_per_caller is set, the first update() of a session binds it.
    The binding counts the other live bound sessions with the same owner (owner
    None is one shared anonymous caller); if that count has reached the limit,
    update() removes the session and raises MCPError (-32000). Later update()
    calls of a bound session are never refused, and sessions that were created
    but never updated do not count. Deleting or expiring a session unbinds it;
    an update() that stores it again is a new binding, checked like a first update().
    The limit must be strictly below max_sessions (default 10000) unless
    max_sessions is None; max_sessions_per_caller >= 10000 without max_sessions
    raises ValueError. create() does not enforce it, since the owner is bound
    after creation.

    The per-caller limit is a fairness control, not an abuse boundary. Without an
    auth_validator any non-empty X-API-Key or Bearer value is a new caller identity,
    and callers with no identity share one anonymous bucket.

    Attributes:
        ttl_seconds: Seconds of inactivity before a session expires.
        max_sessions: Maximum number of live sessions (default 10000), or None for unlimited.
        max_sessions_per_caller: Maximum live sessions per owner, or None for unlimited.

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
        max_sessions_per_caller: int | None = None,
    ) -> None:
        """Initialize the store with a configurable TTL and optional capacity limits.

        Args:
            ttl_seconds: Inactivity TTL in seconds (default 3600).
            max_sessions: Maximum live sessions (default 10000); None is unlimited.
            max_sessions_per_caller: Maximum live sessions bound to one owner, enforced
                when update() first binds a session; None (default) is unlimited.

        Raises:
            ValueError: If max_sessions or max_sessions_per_caller is not a positive int
                or None, or if max_sessions_per_caller is not less than max_sessions.
        """
        _validate_positive_limit("InMemorySessionStore", "max_sessions", max_sessions)
        _validate_positive_limit("InMemorySessionStore", "max_sessions_per_caller", max_sessions_per_caller)
        if max_sessions is not None and max_sessions_per_caller is not None and max_sessions_per_caller >= max_sessions:
            raise ValueError(
                "InMemorySessionStore.max_sessions_per_caller must be less than max_sessions "
                f"(default {_DEFAULT_MAX_SESSIONS})."
            )
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self.max_sessions_per_caller = max_sessions_per_caller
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
                logger.debug("Session expired and removed: %s", session_id)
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
                logger.debug("Session expired and removed: %s", session_id)
                return None
            return session

    async def update(self, session: Session) -> None:
        """Persist changes to an existing session.

        Args:
            session: Session object with updated fields.

        Raises:
            MCPError: With code -32000 when max_sessions_per_caller is set, the session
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
                logger.warning("Message queue full for session %s; dropping message", session_id)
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
    TTL is set on both keys after every create or update operation.

    redis.asyncio is an optional dependency. Import this class only when
    redis-py is installed; constructing it without redis installed raises
    ``RuntimeError``.

    When max_sessions is set, a sorted set at ``mcp:session-index`` scores each
    session id by its key's expiry time; get() and update() refresh the score
    whenever they refresh the key TTL. create() prunes expired entries, counts
    the rest, and refuses a new session at the cap. The cap is soft: the count and
    the insert are not atomic, so concurrent creates can overshoot slightly.

    Attributes:
        ttl_seconds: Seconds until a session key expires in Redis.
        max_sessions: Maximum live sessions (default 10000), or None for unlimited.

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
    ) -> None:
        """Initialize with an existing async Redis connection.

        Args:
            redis_client: A ``redis.asyncio.Redis`` instance (already connected).
            ttl_seconds: Session key TTL in seconds (default 7200).
            max_sessions: Maximum live sessions (default 10000); None is unlimited.

        Raises:
            RuntimeError: If redis.asyncio is not installed.
            ValueError: If max_sessions is not a positive int or None.
        """
        if _aioredis_runtime is None:
            raise RuntimeError("redis-py is required for RedisSessionStore. Install it with: pip install redis")
        _validate_positive_limit("RedisSessionStore", "max_sessions", max_sessions)
        self._redis: _AsyncRedisClient = redis_client  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions

    def _session_key(self, session_id: str) -> str:
        return f"mcp:session:{session_id}"

    def _queue_key(self, session_id: str) -> str:
        return f"mcp:queue:{session_id}"

    def _index_key(self) -> str:
        return "mcp:session-index"

    async def _refresh_index_score(self, session_id: str) -> None:
        """Score the session id by its key's new expiry time; no-op without a cap."""
        if self.max_sessions is None:
            return
        await self._redis.zadd(self._index_key(), {session_id: time.time() + self.ttl_seconds})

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
            session_key = self._session_key(session.session_id)
            await self._redis.set(session_key, self._serialize(session))
            await self._redis.expire(session_key, self.ttl_seconds)
            await self._refresh_index_score(session.session_id)
        except MCPError:
            raise
        except Exception as e:
            raise _redis_error("creating session", e) from e
        return session

    async def get(self, session_id: str) -> Session | None:
        """Retrieve a session from Redis, returning None if absent or expired.

        Updates last_activity when the session is found, refreshes the key TTL,
        and, with max_sessions set, refreshes the session's index score.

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
            session_key = self._session_key(session_id)
            await self._redis.set(session_key, self._serialize(session))
            await self._redis.expire(session_key, self.ttl_seconds)
            await self._refresh_index_score(session_id)
        except Exception as e:
            raise _redis_error("updating session activity", e) from e
        return session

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

        Args:
            session: Session object with updated fields to persist.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        try:
            session_key = self._session_key(session.session_id)
            await self._redis.set(session_key, self._serialize(session))
            await self._redis.expire(session_key, self.ttl_seconds)
            await self._refresh_index_score(session.session_id)
        except Exception as e:
            raise _redis_error("updating session", e) from e

    async def delete(self, session_id: str) -> None:
        """Remove a session and its message queue from Redis.

        Args:
            session_id: UUID4 string identifying the session to delete.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        try:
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
            current_len = await self._redis.llen(queue_key)
            if current_len >= _QUEUE_MAX:
                logger.warning("Message queue full for session %s; dropping message", session_id)
                return
            await self._redis.lpush(queue_key, json.dumps(message))
            await self._redis.expire(queue_key, self.ttl_seconds)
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
                    logger.warning("dequeue_messages transient failure for %s, retrying: %s", session_id, e)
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
