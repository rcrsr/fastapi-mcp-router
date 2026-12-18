"""Redis-backed session store.

Defines RedisSessionStore, the Redis implementation of SessionStore, with the
Lua scripts and client protocols only it uses. redis.asyncio is an optional
dependency; constructing the store without it raises ``RuntimeError``.
"""

import asyncio
import hashlib
import json
import logging
import random
import time
import uuid
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from enum import Enum
from typing import cast

from fastapi_mcp_router.exceptions import INTERNAL_ERROR, SERVER_ERROR, MCPError
from fastapi_mcp_router.redis_keys import (
    RedisClient,
    RedisPipeline,
    _reject_retrying_client,
    _text,
    _validate_key_prefix,
)
from fastapi_mcp_router.session_store import (
    _DEFAULT_MAX_SESSIONS,
    _DEFAULT_SESSION_TTL_SECONDS,
    _QUEUE_MAX,
    _SUBSCRIPTIONS_MAX,
    _UNSET,
    Session,
    SessionStore,
    SubscriptionResult,
    _resolve_max_sessions_per_caller,
    _Unset,
    _validate_positive_limit,
)
from fastapi_mcp_router.telemetry import log_tag

try:
    import redis.asyncio as _aioredis_runtime  # type: ignore[import-untyped]
except ImportError:
    _aioredis_runtime = None


# Keep the logger name stable across the module split; operators and caplog tests rely on it.
logger = logging.getLogger("fastapi_mcp_router.session")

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
# Unconditional SET with the TTL that returns the replaced record (nil when absent),
# so update() learns the old owner atomically.
_SET_RETURNING_OLD_SCRIPT = """
local old = redis.call('GET', KEYS[1])
redis.call('SET', KEYS[1], ARGV[1], 'EX', tonumber(ARGV[2]))
return old
"""
_SUBSCRIPTION_CAS_ATTEMPTS = 20
_SUBSCRIPTION_CAS_BACKOFF_STEP_SECONDS = 0.001
_SUBSCRIPTION_CAS_BACKOFF_MAX_SECONDS = 0.01
# Index members stay readable this long past their score, so a clock skew or a late refresh never hides a live session.
_INDEX_GRACE_SECONDS = 60
# Candidates checked per pipeline round trip in list_sessions and find_subscribers.
_CANDIDATE_CHUNK_SIZE = 500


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
    return MCPError(code=INTERNAL_ERROR, message=f"Redis error {operation}")


class _Unchanged(Enum):
    """Single-member sentinel for a subscription edit that has nothing to write."""

    UNCHANGED = "unchanged"


_UNCHANGED = _Unchanged.UNCHANGED


class _UnreadableOwner(Enum):
    """Single-member sentinel meaning a stored session record has no readable owner."""

    UNREADABLE = "unreadable"


_UNREADABLE_OWNER = _UnreadableOwner.UNREADABLE


def _stored_owner(raw: str | bytes) -> str | _UnreadableOwner | None:
    """Return the owner in a stored session record, or _UNREADABLE_OWNER when it cannot be read.

    Reads only the owner field, so a record that _deserialize would reject still
    yields its owner when that field is a str or None.

    Args:
        raw: The serialized session record from Redis.

    Returns:
        The owner string, None for an anonymous session, or _UNREADABLE_OWNER when the record
        is not JSON, not an object, or holds an owner that is not a str or None.
    """
    try:
        data = json.loads(raw)
    except ValueError:
        logger.warning("Unreadable session record; skipping owner cleanup")
        return _UNREADABLE_OWNER
    owner = data.get("owner") if isinstance(data, dict) else _UNREADABLE_OWNER
    return owner if owner is None or isinstance(owner, str) else _UNREADABLE_OWNER


def _stored_subscriptions(raw: str | bytes) -> list[str]:
    """Return the subscription URIs in a stored session record, or [] when it cannot be read."""
    try:
        data = json.loads(raw)
    except ValueError:
        return []
    uris = data.get("subscriptions") if isinstance(data, dict) else None
    return [uri for uri in uris if isinstance(uri, str)] if isinstance(uris, list) else []


def _stored_record_subscriptions(session_id: str, raw: str | bytes) -> list[str]:
    """Return a candidate record's subscriptions, or [] with a warning when it is unreadable."""
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    uris = data.get("subscriptions", []) if isinstance(data, dict) else None
    if isinstance(uris, list) and all(isinstance(uri, str) for uri in uris):
        return uris
    logger.warning("Skipping unreadable session record for %s", log_tag(session_id))
    return []


class RedisSessionStore(SessionStore):
    """Redis-backed SessionStore with TTL-based expiration.

    A reference implementation of the SessionStore guarantees, supported on
    standalone Redis. It is not tested on Redis Cluster; use it there at your own risk.
    To run on Redis Cluster or another backend, implement your own SessionStore and
    verify it with fastapi_mcp_router.testing (SESSION_STORE_CHECKS).

    Every key name starts with ``key_prefix`` (default ``mcp:``). Stores session
    data as a JSON string at key ``{key_prefix}session:{session_id}`` and the message
    queue as a Redis list at ``{key_prefix}queue:{session_id}``.
    create() and update() write the session with ``SET key value EX ttl``. get()
    sends no ``SET``: it refreshes the TTL with ``EXPIRE``, which does not create a
    missing key, so it does not overwrite a concurrent update() or recreate a
    deleted session; when ``EXPIRE`` finds the key gone, it removes the index and
    owner entries it just added and returns None. The stored ``last_activity`` is
    the time of the last create(), update(), or a subscription change that alters the
    record (informational); get() returns a
    Session whose last_activity is the current time. get() also refreshes the queue's
    ``EXPIRE`` so a queue lives as long as the session read; update() does not. enqueue_message runs one
    ``EVAL`` script on ``{key_prefix}queue:{id}``: below 1,000 messages it runs ``LPUSH``
    and ``EXPIRE`` and returns 1; otherwise it pushes nothing, returns 0, and the
    store logs the drop.

    redis.asyncio is an optional dependency. Import this class only when
    redis-py is installed; constructing it without redis installed raises
    ``RuntimeError``.

    A sorted set at ``{key_prefix}session-index`` scores each session id by its key's
    expiry time, and one sorted set per subscribed URI at
    ``{key_prefix}session-subscribers:{sha256(uri)}`` does the same; both are written
    whether or not max_sessions is set, and their keys expire ``ttl_seconds`` plus 60
    seconds after the last add. get(), update() and add_subscription() refresh them.
    The sets are supersets checked against the session record: list_sessions() and
    find_subscribers() read candidates from them and return only sessions whose key
    still exists (and, for find_subscribers(), whose record lists the URI), so they
    never scan the keyspace. A subscription re-add to a session that vanished meanwhile
    removes the entries it wrote. Workers on 0.9.0 and earlier never write the subscriber
    sets, and write the session index only when max_sessions is set (the default; 0.5.0
    and earlier never). During a rolling upgrade, find_subscribers() can omit a session
    whose subscriptions only old workers changed, and list_sessions() can omit a session
    that only old workers running with max_sessions=None created or refreshed. Both last
    until an upgraded worker's get() or update() of that session, at most one session
    TTL after the last old worker stops. If get()'s
    EXPIRE finds the key gone (concurrent delete or expiry), get() removes the index and
    owner entries it just added and returns None. create() prunes entries older than
    the 60 second grace window and, when max_sessions is set, counts unexpired
    entries and refuses a new session at the cap. The cap is soft: the count and
    the insert are not atomic, so concurrent creates can overshoot slightly.

    Known limits: the rolling-upgrade window above is a temporary exception to
    check_list_sessions_has_live_sessions and check_find_subscribers_matches_exact_uri.

    max_sessions_per_caller defaults to max(1, max_sessions // 10), which is 1,000
    at the default max_sessions, or None when max_sessions is None; pass None to
    opt out of the limit. When max_sessions_per_caller is not None, a sorted set per owner at
    ``{key_prefix}session-owner:{sha256(owner)}`` (``{key_prefix}session-owner:anonymous`` for
    owner None) scores each bound session id by its key's expiry time. create()
    binds nothing; the first update() of a session binds it and, if that makes
    the owner's live count exceed the limit, removes the session and raises
    MCPError (-32000). Later update() calls of a bound session are never refused.
    get() re-adds the session to its owner set so sessions created before the
    limit existed are counted on first read; a get() before the first update()
    therefore binds the session without the limit check, and that update() is
    not refused (the router always calls update() right after create()).
    delete() always reads the session first to find its subscribed URIs (and its
    owner, with a per-caller limit) and removes those entries. On standalone Redis the prune, ZADD and
    ZCARD run in one MULTI/EXEC transaction, so concurrent bindings cannot
    overshoot: a binding never succeeds past the limit. The refused entry counts
    until it is removed (one more round trip), so a concurrent binding in that
    window can be refused even though it would have fit.

    Attributes:
        ttl_seconds: Seconds until a session key expires in Redis.
        max_sessions: Maximum live sessions (default 10000), or None for unlimited.
        max_sessions_per_caller: Maximum live sessions per owner, or None for unlimited.
        key_prefix: Prefix of every Redis key the store uses (default ``mcp:``).

    Example::

        import redis.asyncio as aioredis
        client = aioredis.Redis.from_url("redis://localhost")
        store = RedisSessionStore(redis_client=client)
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
        _validate_positive_limit("RedisSessionStore", "ttl_seconds", value, allow_none=False)
        assert value is not None
        return value

    def __init__(
        self,
        *,
        redis_client: RedisClient,
        ttl_seconds: int = _DEFAULT_SESSION_TTL_SECONDS,
        max_sessions: int | None = _DEFAULT_MAX_SESSIONS,
        max_sessions_per_caller: int | _Unset | None = _UNSET,
        key_prefix: str = "mcp:",
    ) -> None:
        """Initialize with an existing async Redis connection.

        Args:
            redis_client: A ``redis.asyncio.Redis`` instance (already connected).
            ttl_seconds: Session key TTL in seconds (default 3600).
            max_sessions: Maximum live sessions (default 10000); None is unlimited.
            max_sessions_per_caller: Maximum live sessions bound to one owner. Defaults to
                max(1, max_sessions // 10), or None when max_sessions is None; pass None
                for unlimited.
            key_prefix: Prefix of every key the store writes; stores with different
                prefixes on one Redis share nothing, provided no prefix is a prefix of
                another (``mcp:`` and ``mcp:session:`` alias). Must be a non-empty str
                with no whitespace, backslash, or any of ``*?[]``.

        Raises:
            RuntimeError: If redis.asyncio is not installed.
            ValueError: If ttl_seconds is not a positive int, if max_sessions or
                max_sessions_per_caller is not a positive int or None, if
                max_sessions_per_caller is not less than max_sessions, if
                key_prefix is not a valid prefix, or if redis_client retries failed
                commands.
        """
        if _aioredis_runtime is None:
            raise RuntimeError(
                "redis-py is required for RedisSessionStore. Install it with: pip install 'fastapi-mcp-router[redis]'"
            )
        _reject_retrying_client("RedisSessionStore", redis_client)
        _validate_positive_limit("RedisSessionStore", "ttl_seconds", ttl_seconds, allow_none=False)
        resolved = _resolve_max_sessions_per_caller("RedisSessionStore", max_sessions, max_sessions_per_caller)
        self._key_prefix = _validate_key_prefix("RedisSessionStore", key_prefix)
        self._redis = redis_client
        self.ttl_seconds = ttl_seconds
        self.max_sessions = max_sessions
        self.max_sessions_per_caller = resolved

    def _session_key(self, session_id: str) -> str:
        return f"{self._key_prefix}session:{session_id}"

    def _owner_key(self, owner: str | None) -> str:
        if owner is None:
            return f"{self._key_prefix}session-owner:anonymous"
        return f"{self._key_prefix}session-owner:" + hashlib.sha256(owner.encode(errors="surrogatepass")).hexdigest()

    def _queue_key(self, session_id: str) -> str:
        return f"{self._key_prefix}queue:{session_id}"

    def _index_key(self) -> str:
        return f"{self._key_prefix}session-index"

    def _subscriber_key(self, uri: str) -> str:
        return (
            f"{self._key_prefix}session-subscribers:" + hashlib.sha256(uri.encode(errors="surrogatepass")).hexdigest()
        )

    def _index_session(self, pipe: RedisPipeline, session_id: str, uris: Iterable[str], expires_at: float) -> None:
        """Queue adds of the session to the session index and each URI set, refreshing their key expiry.

        Each URI set also drops members scored before the grace window, so a rarely-notified URI
        does not accumulate sessions that expired without a delete.
        """
        key_ttl = self._ttl() + _INDEX_GRACE_SECONDS
        stale_before = time.time() - _INDEX_GRACE_SECONDS
        pipe.zadd(self._index_key(), {session_id: expires_at})
        pipe.expire(self._index_key(), key_ttl)
        for uri in uris:
            key = self._subscriber_key(uri)
            pipe.zremrangebyscore(key, "-inf", stale_before)
            pipe.zadd(key, {session_id: expires_at})
            pipe.expire(key, key_ttl)

    def _unindex_session(self, pipe: RedisPipeline, session_id: str, uris: Iterable[str]) -> None:
        """Queue removal of the session from the session index and each URI set."""
        for key in (self._index_key(), *(self._subscriber_key(uri) for uri in uris)):
            pipe.zrem(key, session_id)

    async def _write_session(
        self, session: Session, *, track_owner: bool = True, enforce_limit: bool = False, replace: bool = False
    ) -> None:
        """Persist the session with its TTL and refresh its index score in one round trip.

        With a per-caller limit and track_owner, the same pipeline also adds the session to
        its owner set. With enforce_limit it first prunes expired owner entries and counts
        the set; a new binding past the limit is removed and refused. With replace, the write is
        a Lua SET that returns the replaced record; a bound session whose owner changed leaves
        the old owner's set and is never refused.

        Raises:
            MCPError: -32000 when enforce_limit refuses a new binding; -32603 if cleanup fails.
        """
        session_key = self._session_key(session.session_id)
        expires_at = time.time() + self._ttl()
        limit = self.max_sessions_per_caller
        owner_key = self._owner_key(session.owner)
        track = limit is not None and track_owner
        pipe = self._redis.pipeline()
        if replace:
            pipe.eval(_SET_RETURNING_OLD_SCRIPT, 1, session_key, self._serialize(session), self._ttl())
        else:
            pipe.set(session_key, self._serialize(session), ex=self._ttl())
        self._index_session(pipe, session.session_id, session.subscriptions, expires_at)
        if track and enforce_limit:
            pipe.zremrangebyscore(owner_key, "-inf", time.time())
        if track:
            pipe.zadd(owner_key, {session.session_id: expires_at})
        if track and enforce_limit:
            pipe.zcard(owner_key)
        if track:
            pipe.expire(owner_key, self._ttl())
        results = await pipe.execute()
        moved = track and replace and await self._leave_old_owner(session, results[0])
        if track and enforce_limit and limit is not None and results[-3] == 1 and int(results[-2]) > limit:  # type: ignore[arg-type]  # ty:ignore[invalid-argument-type]
            if not moved:
                await self._refuse_binding(session, owner_key)

    async def _leave_old_owner(self, session: Session, old_record: object) -> bool:
        """Remove the session from the previous owner's set when the replaced record had another owner.

        This is a second round trip after the transaction commits, since the old owner is
        known only from the replaced record, so it cannot be a key of the same script. If it
        raises or the process dies first, the old owner's slot is held until its entry expires.

        Returns:
            True when the session was bound to a different previous owner, so its move is never refused.
        """
        if not isinstance(old_record, str | bytes):
            return False
        old_owner = _stored_owner(old_record)
        if old_owner is _UNREADABLE_OWNER or old_owner == session.owner:
            return False
        return bool(await self._redis.zrem(self._owner_key(old_owner), session.session_id))

    async def _refuse_binding(self, session: Session, owner_key: str) -> None:
        """Remove a session that exceeded the per-caller limit, then raise -32000."""
        try:
            pipe = self._redis.pipeline()
            pipe.zrem(owner_key, session.session_id)
            pipe.delete(self._session_key(session.session_id), self._queue_key(session.session_id))
            self._unindex_session(pipe, session.session_id, session.subscriptions)
            await pipe.execute()
        except Exception as e:
            raise _redis_error("updating session", e) from e
        raise MCPError(code=SERVER_ERROR, message="Too many active sessions for this caller")

    async def _reserve_slot(self) -> None:
        """Prune index entries older than the grace window and refuse a new session at the cap."""
        index_key = self._index_key()
        now = time.time()
        await self._redis.zremrangebyscore(index_key, "-inf", now - _INDEX_GRACE_SECONDS)
        if self.max_sessions is not None and await self._redis.zcount(index_key, now, "+inf") >= self.max_sessions:
            raise MCPError(code=SERVER_ERROR, message="Too many active sessions")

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
        EXPIRE, the message queue's TTL with EXPIRE (a no-op when no queue exists), and the
        session's index and URI-set scores. With a
        per-caller limit it also adds the session to its owner set. The returned
        Session carries last_activity set to now; the stored value keeps the time of
        the last create(), update(), or a subscription change that alters the record.
        If EXPIRE finds the key gone (concurrent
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
        try:
            session = self._deserialize(raw if isinstance(raw, str) else raw.decode())
        except (ValueError, KeyError, TypeError) as e:
            raise _redis_error("reading session", e) from e
        session.last_activity = datetime.now(UTC)
        try:
            if not await self._touch_session(session):
                return None
        except Exception as e:
            raise _redis_error("updating session activity", e) from e
        return session

    async def _touch_session(self, session: Session) -> bool:
        """Refresh the key TTL, queue TTL, index score and owner entry without writing the session value.

        Returns:
            False when the key was gone, after removing the index and owner entries just added.
        """
        session_key = self._session_key(session.session_id)
        expires_at = time.time() + self._ttl()
        owner_key = self._owner_key(session.owner)
        track = self.max_sessions_per_caller is not None
        pipe = self._redis.pipeline()
        pipe.expire(session_key, self._ttl())
        pipe.expire(self._queue_key(session.session_id), self._ttl())
        self._index_session(pipe, session.session_id, session.subscriptions, expires_at)
        if track:
            pipe.zadd(owner_key, {session.session_id: expires_at})
            pipe.expire(owner_key, self._ttl())
        results = await pipe.execute()
        if results[0]:
            return True
        cleanup = self._redis.pipeline()
        self._unindex_session(cleanup, session.session_id, session.subscriptions)
        if track:
            cleanup.zrem(owner_key, session.session_id)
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
        try:
            return self._deserialize(raw if isinstance(raw, str) else raw.decode())
        except (ValueError, KeyError, TypeError) as e:
            raise _redis_error("reading session", e) from e

    async def update(self, session: Session) -> None:
        """Persist changes to an existing session in Redis.

        Sets ``last_activity`` to the current UTC time and refreshes the key TTL and the session's
        index and URI-set scores. With a per-caller limit, a new binding past the limit removes
        the session; a bound session whose owner changed moves to the new owner and is never refused.

        Args:
            session: Session object with updated fields to persist.

        Raises:
            MCPError: -32000 when a new binding exceeds max_sessions_per_caller;
                -32603 if the Redis operation (or the refusal cleanup) fails.
        """
        session.last_activity = datetime.now(UTC)
        try:
            await self._write_session(session, enforce_limit=True, replace=True)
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
            _COMPARE_AND_SET_SCRIPT, 1, self._session_key(session_id), raw, json.dumps(record), self._ttl()
        )
        return bool(applied)

    async def _add_uri_entry(self, session_id: str, uri: str) -> None:
        """Index the session under ``uri``; the entry may precede the record write.

        The same pipeline checks the session key after the adds. When the key is gone (a concurrent
        delete or expiry), the entries just written are removed again, so a re-add to a vanished
        session leaves nothing behind.
        """
        pipe = self._redis.pipeline()
        self._index_session(pipe, session_id, (uri,), time.time() + self._ttl())
        pipe.exists(self._session_key(session_id))
        results = await pipe.execute()
        if results[-1]:
            return
        cleanup = self._redis.pipeline()
        self._unindex_session(cleanup, session_id, (uri,))
        await cleanup.execute()

    async def _settle_uri_entry(self, session_id: str, added_uri: str | None, removed_uri: str | None) -> None:
        """Bring the URI entry in line with the record after a compare-and-set applied.

        An added URI is indexed again, because a concurrent remove of the same URI may have dropped the
        entry written before the swap. A removed URI loses its entry, then the record is read once more
        and the entry is restored when a concurrent add of the same URI has since listed it.
        An add to a session that vanished meanwhile is undone by ``_add_uri_entry``.
        """
        if added_uri is not None:
            await self._add_uri_entry(session_id, added_uri)
        if removed_uri is None:
            return
        await self._redis.zrem(self._subscriber_key(removed_uri), session_id)
        raw = await self._redis.get(self._session_key(session_id))
        if raw is None:
            return
        if removed_uri in _stored_subscriptions(raw):
            await self._add_uri_entry(session_id, removed_uri)
            return
        pipe = self._redis.pipeline()
        pipe.zadd(self._index_key(), {session_id: time.time() + self._ttl()})
        pipe.exists(self._session_key(session_id))
        results = await pipe.execute()
        if not results[-1]:
            cleanup = self._redis.pipeline()
            self._unindex_session(cleanup, session_id, ())
            await cleanup.execute()

    async def _edit_subscriptions(
        self,
        session_id: str,
        edit: Callable[[list[str]], SubscriptionResult | _Unchanged | None],
        *,
        added_uri: str | None = None,
        removed_uri: str | None = None,
    ) -> SubscriptionResult | _Unchanged:
        """Edit the stored subscription list with an atomic compare-and-set, retrying on contention.

        Makes at most ``_SUBSCRIPTION_CAS_ATTEMPTS`` (20) attempts, sleeping a randomized
        backoff (up to 1 ms times the attempt number, capped at 10 ms) between them, then raises.

        Args:
            session_id: UUID4 string identifying the session.
            edit: Changes the list in place; returns a result or ``_UNCHANGED`` to stop without
                writing, or None to write.
            added_uri: URI the edit adds; its index entry is written before each compare-and-set
                and again after one applies.
            removed_uri: URI the edit removes; its index entry is removed after the compare-and-set
                applies, then restored if the record lists the URI again.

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
                    if stop is SubscriptionResult.ALREADY_SUBSCRIBED and added_uri is not None:
                        await self._add_uri_entry(session_id, added_uri)
                    return stop
                record["subscriptions"] = subscriptions
                record["last_activity"] = datetime.now(UTC).isoformat()
                if added_uri is not None:
                    await self._add_uri_entry(session_id, added_uri)
                if await self._swap_record(session_id, text, record):
                    await self._settle_uri_entry(session_id, added_uri, removed_uri)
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
        cannot exceed ``max_subscriptions``. Refreshes the key TTL and indexes the session under
        ``uri`` before the write and again after it applies, so it is found by ``find_subscribers``
        once ADDED returns, even when a concurrent ``remove_subscription`` of the same URI interleaves.
        ALREADY_SUBSCRIBED also indexes the session under ``uri`` again, so a retry after a failed
        call repairs a lost index entry. When the session is deleted or expires mid-call, the
        index entries the re-add wrote are removed again.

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

        result = await self._edit_subscriptions(session_id, edit, added_uri=uri)
        assert isinstance(result, SubscriptionResult)  # edit never returns _UNCHANGED
        return result

    async def remove_subscription(self, session_id: str, uri: str) -> bool:
        """Remove a resource URI atomically, keeping concurrent subscription changes.

        Removes the URI entry after the write applies, then re-reads the record and restores the
        entry if a concurrent ``add_subscription`` of the same URI has listed it. Also refreshes
        the session-index score, matching the key TTL the write renews.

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

        result = await self._edit_subscriptions(session_id, edit, removed_uri=uri)
        return result is not SubscriptionResult.SESSION_NOT_FOUND

    async def delete(self, session_id: str) -> None:
        """Remove a session, its message queue and its index entries from Redis.

        Reads the session once to find its owner and subscribed URIs, then deletes the session
        and queue keys and removes the owner, URI-set and session-index entries in one pipeline
        (one MULTI/EXEC transaction on standalone Redis), so a failure leaves the session
        and its entries together and a retry finishes the delete. An absent session, or a record
        whose owner cannot be read, skips the owner and URI entries and is still deleted.

        Args:
            session_id: UUID4 string identifying the session to delete.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        try:
            raw = await self._redis.get(self._session_key(session_id))
            pipe = self._redis.pipeline()
            pipe.delete(self._session_key(session_id), self._queue_key(session_id))
            if raw is not None:
                if self.max_sessions_per_caller is not None:
                    owner = _stored_owner(raw)
                    if owner is not _UNREADABLE_OWNER:
                        pipe.zrem(self._owner_key(owner), session_id)
                for uri in _stored_subscriptions(raw):
                    pipe.zrem(self._subscriber_key(uri), session_id)
            pipe.zrem(self._index_key(), session_id)
            await pipe.execute()
        except Exception as e:
            raise _redis_error("deleting session", e) from e

    async def enqueue_message(self, session_id: str, message: dict) -> None:
        """Append a message to the session's Redis list queue, dropping if full.

        Silently drops the message when the queue already holds 1000 messages. A push to
        an absent session lands in a queue no read returns, because dequeue_messages checks
        the session first, and that queue expires after ``ttl_seconds``.

        Args:
            session_id: UUID4 string identifying the target session.
            message: JSON-RPC notification dict to enqueue.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        queue_key = self._queue_key(session_id)
        try:
            pushed = await self._redis.eval(
                _CAPPED_PUSH_SCRIPT, 1, queue_key, json.dumps(message), _QUEUE_MAX, self._ttl()
            )
            if not pushed:
                logger.warning("Message queue full for session %s; dropping message", log_tag(session_id))
        except Exception as e:
            raise _redis_error("enqueuing message", e) from e

    async def dequeue_messages(self, session_id: str) -> list[dict]:
        """Return all queued messages and clear the queue atomically.

        Uses a Redis pipeline to issue LRANGE, DEL and EXISTS on the session key in a
        single round-trip, preventing a concurrent reader from observing the same
        messages between the commands. When the session key is gone the result is
        empty; the DEL has already removed any leftover queue.

        Args:
            session_id: UUID4 string identifying the target session.

        Returns:
            List of queued message dicts; empty list if nothing is queued or the session
            is absent or expired.

        Raises:
            MCPError: -32603 if the Redis operation fails. This does not mean nothing was
                dequeued: if the connection fails after Redis applied the pipeline, the
                messages are already removed and lost. The store rejects a retrying client
                whose connection pool it can inspect, so redis-py never re-sends the pipeline,
                which would return [] and hide the loss; a cluster client is not checked.
        """
        queue_key = self._queue_key(session_id)
        try:
            pipe = self._redis.pipeline()
            pipe.lrange(queue_key, 0, -1)
            pipe.delete(queue_key)
            pipe.exists(self._session_key(session_id))
            results = await pipe.execute()
            raw_messages: list[str | bytes] = results[0]  # type: ignore[assignment]  # ty:ignore[invalid-assignment]
            if not raw_messages or not results[2]:
                return []
            raw_messages.reverse()
            return [json.loads(m if isinstance(m, str) else m.decode()) for m in raw_messages]
        except MCPError:
            raise
        except Exception as e:
            raise _redis_error("dequeuing messages", e) from e

    async def _live_candidates(self, index_key: str) -> list[str]:
        """Return the ids in an index set scored within the grace window."""
        members = await self._redis.zrangebyscore(index_key, time.time() - _INDEX_GRACE_SECONDS, "+inf")
        # Without WITHSCORES every member is a str or bytes id.
        return [_text(cast("str | bytes", member)) for member in members]

    async def list_sessions(self) -> list[str]:
        """Return the ids of all live sessions.

        Reads the ``{key_prefix}session-index`` sorted set, then checks that each
        candidate's session key still exists with one pipelined ``EXISTS`` per key.
        Never scans the keyspace. Workers on 0.9.0 and earlier write the session index
        only when max_sessions is set (the default; 0.5.0 and earlier never), so during
        a rolling upgrade a session that only old workers running with
        max_sessions=None created or refreshed is missing until an upgraded worker's
        get() or update() of that session, at most one session TTL after the last old
        worker stops.

        Returns:
            List of session_id strings for sessions currently present in Redis.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        try:
            candidates = await self._live_candidates(self._index_key())
            if not candidates:
                return []
            live: list[str] = []
            for start in range(0, len(candidates), _CANDIDATE_CHUNK_SIZE):
                chunk = candidates[start : start + _CANDIDATE_CHUNK_SIZE]
                pipe = self._redis.pipeline()
                for session_id in chunk:
                    pipe.exists(self._session_key(session_id))
                present = await pipe.execute()
                live.extend(session_id for session_id, found in zip(chunk, present, strict=True) if found)
            return live
        except Exception as e:
            raise _redis_error("listing sessions", e) from e

    async def find_subscribers(self, uri: str) -> list[str]:
        """Return the ids of live sessions subscribed to the given resource URI.

        Takes candidates from the URI's index set and reads only their records; the
        record is authoritative, so a session is returned only when its live record
        lists ``uri``. Candidates whose record is gone are removed from the set. A
        candidate whose record no longer lists ``uri`` is skipped but left in place,
        because an in-flight ``add_subscription`` indexes before it writes the record.
        Members scored before the grace window are ignored, not pruned: this read issues no
        prune, and the write path trims them. A candidate whose record cannot be parsed is
        skipped with a warning.

        Args:
            uri: Resource URI to search subscriptions for.

        Returns:
            List of session_id strings whose subscriptions set contains uri.

        Raises:
            MCPError: -32603 if the Redis operation fails.
        """
        key = self._subscriber_key(uri)
        try:
            candidates = await self._live_candidates(key)
            if not candidates:
                return []
            subscribers: list[str] = []
            vanished: list[str] = []
            for start in range(0, len(candidates), _CANDIDATE_CHUNK_SIZE):
                chunk = candidates[start : start + _CANDIDATE_CHUNK_SIZE]
                pipe = self._redis.pipeline()
                for session_id in chunk:
                    pipe.get(self._session_key(session_id))
                records = await pipe.execute()
                for session_id, raw in zip(chunk, records, strict=True):
                    if raw is None:
                        vanished.append(session_id)
                    elif uri in _stored_record_subscriptions(session_id, raw):  # ty: ignore[invalid-argument-type]
                        subscribers.append(session_id)
            if vanished:
                await self._redis.zrem(key, *vanished)
            return subscribers
        except Exception as e:
            raise _redis_error("finding subscribers", e) from e
