"""Session storage abstractions for stateful MCP connections.

This module defines the SessionStore ABC and InMemorySessionStore implementation
for managing MCP session lifecycle in stateful (SSE streaming) mode.

Sessions track protocol negotiation state and a bounded message queue for
server-to-client notifications. The InMemorySessionStore suits single-instance
deployments; multi-instance deployments must provide a custom SessionStore.

Also provides SamplingManager for server-to-client LLM sampling requests,
and MCPLoggingHandler for sending log messages to connected clients.

Example::

    store = InMemorySessionStore(ttl_seconds=3600)
    session = await store.create(
        protocol_version="2025-06-18",
        client_info={"name": "claude"},
        capabilities={},
    )
    await store.enqueue_message(session.session_id, {"method": "ping"})
    messages = await store.dequeue_messages(session.session_id)
"""

import asyncio
import json
import logging
import uuid
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable
from urllib.parse import urlsplit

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


logger = logging.getLogger(__name__)

# Delivers one JSON-RPC message to the client, replacing the session queue.
MessageSender = Callable[[dict], Awaitable[None]]

_QUEUE_MAX = 1000
_SUBSCRIPTIONS_MAX = 100
_SCAN_MGET_CHUNK_SIZE = 500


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
    async def update(self, session: Session) -> None:
        """Persist changes to an existing session.

        Args:
            session: Session object with updated fields to persist.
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


class InMemorySessionStore(SessionStore):
    """In-memory SessionStore with TTL-based expiration.

    Stores sessions in a dict protected by an asyncio.Lock. Suitable for
    single-instance deployments only; all state is lost on restart.

    Attributes:
        ttl_seconds: Seconds of inactivity before a session expires.

    Example::

        store = InMemorySessionStore(ttl_seconds=1800)
        session = await store.create("2025-06-18", {}, {})
        found = await store.get(session.session_id)
        assert found is not None
    """

    def __init__(self, ttl_seconds: int = 3600) -> None:
        """Initialize the store with a configurable TTL.

        Args:
            ttl_seconds: Inactivity TTL in seconds (default 3600).
        """
        self.ttl_seconds = ttl_seconds
        self._sessions: dict[str, Session] = {}
        self._lock = asyncio.Lock()

    async def create(
        self,
        protocol_version: str,
        client_info: dict,
        capabilities: dict,
    ) -> Session:
        """Create and persist a new session.

        Args:
            protocol_version: Negotiated MCP protocol version string.
            client_info: Client implementation info (clientInfo) from the initialize request.
            capabilities: Client capabilities from the initialize request.

        Returns:
            Newly created Session stored in memory.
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
            self._sessions[session.session_id] = session
        return session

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
                logger.debug("Session expired and removed: %s", session_id)
                return None
            session.last_activity = now
            return session

    async def update(self, session: Session) -> None:
        """Persist changes to an existing session.

        Args:
            session: Session object with updated fields.
        """
        async with self._lock:
            self._sessions[session.session_id] = session

    async def delete(self, session_id: str) -> None:
        """Remove a session from the store.

        Args:
            session_id: UUID4 string identifying the session to delete.
        """
        async with self._lock:
            self._sessions.pop(session_id, None)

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
        removing expired entries; expired sessions are naturally cleaned up
        on their next get() call.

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

    Attributes:
        ttl_seconds: Seconds until a session key expires in Redis.

    Example::

        import redis.asyncio as aioredis
        client = aioredis.Redis.from_url("redis://localhost")
        store = RedisSessionStore(redis_client=client, ttl_seconds=7200)
        session = await store.create("2025-06-18", {}, {})
        found = await store.get(session.session_id)
        assert found is not None
    """

    def __init__(self, redis_client: object, ttl_seconds: int = 7200) -> None:
        """Initialize with an existing async Redis connection.

        Args:
            redis_client: A ``redis.asyncio.Redis`` instance (already connected).
            ttl_seconds: Session key TTL in seconds (default 7200).

        Raises:
            RuntimeError: If redis.asyncio is not installed.
        """
        if _aioredis_runtime is None:
            raise RuntimeError("redis-py is required for RedisSessionStore. Install it with: pip install redis")
        self._redis: _AsyncRedisClient = redis_client  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
        self.ttl_seconds = ttl_seconds

    def _session_key(self, session_id: str) -> str:
        return f"mcp:session:{session_id}"

    def _queue_key(self, session_id: str) -> str:
        return f"mcp:queue:{session_id}"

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
            MCPError: -32603 if the Redis operation fails.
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
            session_key = self._session_key(session.session_id)
            await self._redis.set(session_key, self._serialize(session))
            await self._redis.expire(session_key, self.ttl_seconds)
        except Exception as e:
            raise MCPError(code=-32603, message=f"Redis error creating session: {e}") from e
        return session

    async def get(self, session_id: str) -> Session | None:
        """Retrieve a session from Redis, returning None if absent or expired.

        Updates last_activity when the session is found.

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
            raise MCPError(code=-32603, message=f"Redis error fetching session: {e}") from e
        if raw is None:
            return None
        session = self._deserialize(raw if isinstance(raw, str) else raw.decode())
        session.last_activity = datetime.now(UTC)
        try:
            session_key = self._session_key(session_id)
            await self._redis.set(session_key, self._serialize(session))
            await self._redis.expire(session_key, self.ttl_seconds)
        except Exception as e:
            raise MCPError(code=-32603, message=f"Redis error updating session activity: {e}") from e
        return session

    async def update(self, session: Session) -> None:
        """Persist changes to an existing session in Redis.

        Args:
            session: Session object with updated fields to persist.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        try:
            session_key = self._session_key(session.session_id)
            await self._redis.set(session_key, self._serialize(session))
            await self._redis.expire(session_key, self.ttl_seconds)
        except Exception as e:
            raise MCPError(code=-32603, message=f"Redis error updating session: {e}") from e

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
        except Exception as e:
            raise MCPError(code=-32603, message=f"Redis error deleting session: {e}") from e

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
            raise MCPError(code=-32603, message=f"Redis error enqueuing message: {e}") from e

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
                raise MCPError(code=-32603, message=f"Redis error dequeuing messages: {e}") from e
            except Exception as e:
                raise MCPError(code=-32603, message=f"Redis error dequeuing messages: {e}") from e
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
            raise MCPError(code=-32603, message=f"Redis error listing sessions: {e}") from e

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
            raise MCPError(code=-32603, message=f"Redis error finding subscribers: {e}") from e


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
                "Failed to enqueue progress notification for session %s request %s",
                session_id,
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
            code=-32602,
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
    code = -32603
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
                code=-32601,
                message="Sampling requires stateful mode (session_store must not be None)",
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
                code=-32601,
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
                code=-32603,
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


class MCPLoggingHandler:
    """MCP logging protocol handler for sending log messages to connected clients.

    Enqueues notifications/message JSON-RPC notifications via a SessionStore.
    Maintains per-session minimum log levels and filters messages below that level.

    Log levels in ascending priority: debug, info, notice, warning, error,
    critical, alert, emergency. Default minimum level is info.

    Attributes:
        _session_store: SessionStore used to enqueue log notifications.
        _levels: Per-session minimum log level strings.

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
                code=-32601,
                message="Logging requires stateful mode (session_store must not be None)",
            )
        self._session_store = session_store
        self._levels: dict[str, str] = {}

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
        self._levels[session_id] = normalised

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
        min_level = self._levels.get(session_id, self._DEFAULT_LEVEL)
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
                session_id,
            )


_UNBOUND_SAMPLING = "Sampling requires stateful mode"
_UNBOUND_ELICITATION = "Elicitation requires stateful mode"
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

        Args:
            level: MCP log level name.
            data: Serialisable log payload.
            logger: Optional logger name.

        Raises:
            MCPError: -32602 if level is not a recognised log level.
        """
        normalised = _normalise_log_level(level)
        if self._log is not None:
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
            raise MCPError(code=-32601, message=_UNBOUND_SAMPLING)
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
            raise MCPError(code=-32601, message=_UNBOUND_ELICITATION)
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
                did not declare elicitation or lacks url mode (stateless 2026-07-28); the client's
                code on a client error.
        """
        _validate_key(key)
        _validate_elicitation_url(url)
        if self._elicit_url is None:
            raise MCPError(code=-32601, message=_UNBOUND_URL_ELICITATION)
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
            raise MCPError(code=-32601, message=_UNBOUND_ROOTS)
        if key is None:
            return await self._list_roots()
        return await self._list_roots(key=key)
