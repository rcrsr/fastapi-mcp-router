"""Redis-backed task store for the MCP tasks extension."""

import hashlib
import json
import math
from dataclasses import replace
from datetime import UTC, datetime
from typing import Final, cast, get_args

from fastapi_mcp_router import tasks as tasks_module
from fastapi_mcp_router.exceptions import TaskExistsError, TaskLimitError
from fastapi_mcp_router.redis_keys import RedisClient, _reject_retrying_client, _text, _validate_key_prefix
from fastapi_mcp_router.tasks import TaskRecord, TaskStatus, TaskStore, _format_timestamp, _parse_timestamp

try:
    import redis.asyncio as _aioredis_runtime  # type: ignore[import-untyped]
except ImportError:
    _aioredis_runtime = None

_KEY_GRACE_SECONDS: Final = 60
"""Seconds a Redis key outlives its record's ``expires_at``; reads still treat the record as gone."""
_TASK_STATUSES: Final = frozenset(get_args(TaskStatus))

# Shared Lua helper: give the owner and finished keys a Redis expiry just past the latest
# record expiry in the owner set. Expects `now` (seconds) and `grace` (ms) as locals.
_REFRESH_LUA = """
local function refresh(owner_key, finished_key)
    local top = redis.call('ZREVRANGE', owner_key, 0, 0, 'WITHSCORES')
    if #top == 0 then return end
    local ttl = math.floor((tonumber(top[2]) - now) * 1000) + grace
    redis.call('PEXPIRE', owner_key, ttl)
    if redis.call('EXISTS', finished_key) == 1 then
        redis.call('PEXPIRE', finished_key, ttl)
    end
end
"""

# KEYS: task hash, owner zset, finished list.
# ARGV: now, max_active or "", grace ms, task id, expires_at, key prefix, then hash field/value pairs.
# Returns 1 stored, 0 owner at cap, -1 duplicate live id.
_CREATE_SCRIPT = (
    """
local now = tonumber(ARGV[1])
local max_active = tonumber(ARGV[2])
local grace = tonumber(ARGV[3])
local id = ARGV[4]
local expires_at = tonumber(ARGV[5])
local prefix = ARGV[6]
"""
    + _REFRESH_LUA
    + """
for _, old in ipairs(redis.call('ZRANGEBYSCORE', KEYS[2], '-inf', ARGV[1])) do
    local exp = redis.call('HGET', prefix .. old, 'expires_at')
    if not exp or tonumber(exp) <= now then
        redis.call('DEL', prefix .. old)
    end
    redis.call('ZREM', KEYS[2], old)
    redis.call('LREM', KEYS[3], 0, old)
end
local existing = redis.call('HGET', KEYS[1], 'expires_at')
if existing then
    if now < tonumber(existing) then return -1 end
    redis.call('DEL', KEYS[1])
end
if max_active and redis.call('ZCARD', KEYS[2]) - redis.call('LLEN', KEYS[3]) >= max_active then
    return 0
end
local fields = {}
for i = 7, #ARGV do fields[#fields + 1] = ARGV[i] end
redis.call('HSET', KEYS[1], unpack(fields))
redis.call('PEXPIRE', KEYS[1], math.floor((expires_at - now) * 1000) + grace)
redis.call('ZADD', KEYS[2], ARGV[5], id)
if redis.call('HGET', KEYS[1], 'terminal') == '1' then
    redis.call('RPUSH', KEYS[3], id)
end
if max_active then
    local held = redis.call('ZCARD', KEYS[2])
    while held > 2 * max_active and redis.call('LLEN', KEYS[3]) > 0 do
        local victim = redis.call('LPOP', KEYS[3])
        redis.call('DEL', prefix .. victim)
        redis.call('ZREM', KEYS[2], victim)
        held = held - 1
    end
end
refresh(KEYS[2], KEYS[3])
return 1
"""
)

# KEYS: task hash only; the owner zset and finished list names are built in the script from the
# stored owner_digest field, so a caller-supplied owner can never select them.
# ARGV: now, grace ms, expected revision, task id, owner key prefix, finished key prefix, then the
# six replaced fields and terminal flag as field/value pairs.
# Returns the stored hash (flat list) after the write, or 0 when absent, expired, terminal, or revision differs.
_UPDATE_SCRIPT = (
    """
local now = tonumber(ARGV[1])
local grace = tonumber(ARGV[2])
"""
    + _REFRESH_LUA
    + """
local cur = redis.call('HMGET', KEYS[1], 'terminal', 'revision', 'expires_at', 'owner_digest')
if not cur[1] or now >= tonumber(cur[3]) or cur[1] == '1' then return 0 end
if tonumber(cur[2]) ~= tonumber(ARGV[3]) then return 0 end
local owner_key = ARGV[5] .. cur[4]
local finished_key = ARGV[6] .. cur[4]
local fields = {'revision', tostring(tonumber(cur[2]) + 1)}
for i = 7, #ARGV do fields[#fields + 1] = ARGV[i] end
redis.call('HSET', KEYS[1], unpack(fields))
if redis.call('HGET', KEYS[1], 'terminal') == '1' then
    redis.call('RPUSH', finished_key, ARGV[4])
    refresh(owner_key, finished_key)
end
return redis.call('HGETALL', KEYS[1])
"""
)


def _owner_digest(owner: str | None) -> str:
    if owner is None:
        return "anonymous"
    return hashlib.sha256(owner.encode(errors="surrogatepass")).hexdigest()


def _dumps(value: object) -> str:
    return json.dumps(value, allow_nan=False)


def _to_record(raw: dict[str | bytes, str | bytes]) -> TaskRecord:
    """Build a record from a stored hash, raising ``ValueError`` when the hash is corrupt."""
    data = {_text(k): _text(v) for k, v in raw.items()}
    task_id = data.get("task_id", "<unknown>")
    try:
        status = data["status"]
        if status not in _TASK_STATUSES:
            raise ValueError("unknown status")
        expires_at = float(data["expires_at"])
        if not math.isfinite(expires_at):
            raise ValueError("non-finite expires_at")
        return TaskRecord(
            task_id=data["task_id"],
            owner=json.loads(data["owner"]),
            created_at=_parse_timestamp(data["created_at"]),
            last_updated_at=_parse_timestamp(data["last_updated_at"]),
            expires_at=datetime.fromtimestamp(expires_at, UTC),
            status=cast("TaskStatus", status),
            input_requests=json.loads(data["input_requests"]),
            input_responses=json.loads(data["input_responses"]),
            result=json.loads(data["result"]),
            error=json.loads(data["error"]),
            revision=int(data["revision"]),
        )
    except (KeyError, ValueError, TypeError, OverflowError, OSError) as e:
        raise ValueError(f"Stored task record {task_id!r} is corrupt.") from e


def _mutable_fields(record: TaskRecord) -> list[str]:
    """Return the hash field/value pairs that ``update`` replaces, plus the terminal flag."""
    return [
        "status",
        record.status,
        "last_updated_at",
        _format_timestamp(record.last_updated_at),
        "input_requests",
        _dumps(record.input_requests),
        "input_responses",
        _dumps(record.input_responses),
        "result",
        _dumps(record.result),
        "error",
        _dumps(record.error),
        "terminal",
        "1" if record.is_terminal else "0",
    ]


class RedisTaskStore(TaskStore):
    """Redis-backed TaskStore shared by every worker that uses the same Redis.

    Each record is a Redis hash at ``{key_prefix}task:{task_id}`` holding its fields as strings
    (JSON for owner, input_requests, input_responses, result, and error), plus an
    ``owner_digest`` field holding the digest that names the owner's keys. Two structures
    per owner, named by ``sha256(owner)`` (the literal ``anonymous`` for owner None, so
    anonymous callers share one set), hold the bookkeeping, and raw owner strings never
    appear in key names:

    - ``{key_prefix}task-owner:{digest}``: sorted set of the owner's task ids scored by
      ``expires_at``. Its size is the number of records the owner holds.
    - ``{key_prefix}task-finished:{digest}``: list of the owner's terminal task ids in finish
      order. Non-terminal count is the set size minus the list length.

    ``create`` is one ``EVAL``: it purges the owner's expired records, rejects a live
    duplicate id, enforces the cap, inserts, and evicts the oldest finished records above
    ``2 * max_active``. ``update`` is one ``EVAL`` that compares the revision, writes the
    mutable fields, and appends the id to the finish list on a terminal transition; it
    builds the owner and finish-list key names from the stored ``owner_digest``, so
    ``record.owner`` is ignored.
    ``get`` is one ``HGETALL``. Nothing is held in process, so two instances over the
    same Redis share the cap and the retention bound.

    Expiry uses the worker clock: a record is gone when ``now >= expires_at``. Every key
    also gets a Redis expiry a fixed grace margin past the latest record expiry, so
    abandoned keys cannot accumulate; ``update`` never changes the record key's expiry.

    Every key name starts with ``key_prefix`` (default ``mcp:``). Stores with different
    prefixes on one Redis share no keys, caps, or retention; stores with the same prefix
    share one keyspace, so give each app or environment that shares a Redis database its
    own prefix.

    With ``max_active=None`` nothing bounds retention except the TTL, and ``create``
    purges the owner's expired records in full on every call, so its cost grows with the
    number of expired records the owner still holds. The purge is deliberately not
    capped: the cap accounting depends on it being complete.

    Values must be JSON-strict: ``NaN`` and infinity in ``result`` or ``error`` raise
    ``ValueError`` from ``update`` (``InMemoryTaskStore`` accepts them). A stored hash
    that fails validation on read raises ``ValueError`` naming the task id.

    Requires standalone Redis: ``create`` deletes evicted records whose key names it
    builds inside the script, which Redis Cluster rejects. redis.asyncio is an optional
    dependency; constructing this class without it raises ``RuntimeError``. Redis errors
    propagate unchanged.

    Example::

        import redis.asyncio as aioredis
        from fastapi_mcp_router import RedisTaskStore, TaskConfig

        client = aioredis.Redis.from_url("redis://localhost")
        config = TaskConfig(store=RedisTaskStore(redis_client=client))
    """

    def __init__(self, *, redis_client: RedisClient, key_prefix: str = "mcp:") -> None:
        """Initialize with an existing async Redis connection.

        Args:
            redis_client: A ``redis.asyncio.Redis`` instance (already connected); either
                ``decode_responses`` setting works.
            key_prefix: Prefix of every key the store writes. Prefixes that share a Redis
                database must not be prefixes of one another (``mcp:`` and ``mcp:task:``
                alias). Must be a non-empty str with no whitespace, backslash, or any of
                ``*?[]``.

        Raises:
            RuntimeError: If redis.asyncio is not installed.
            ValueError: If key_prefix is not a valid prefix, or if redis_client retries
                failed commands.
        """
        if _aioredis_runtime is None:
            raise RuntimeError(
                "redis-py is required for RedisTaskStore. Install it with: pip install 'fastapi-mcp-router[redis]'"
            )
        _reject_retrying_client("RedisTaskStore", redis_client)
        validated = _validate_key_prefix("RedisTaskStore", key_prefix)
        self._redis = redis_client
        self._task_prefix = f"{validated}task:"
        self._owner_prefix = f"{validated}task-owner:"
        self._finished_prefix = f"{validated}task-finished:"

    def _keys(self, task_id: str, owner: str | None) -> tuple[str, str, str]:
        digest = _owner_digest(owner)
        return f"{self._task_prefix}{task_id}", f"{self._owner_prefix}{digest}", f"{self._finished_prefix}{digest}"

    async def create(self, record: TaskRecord, max_active: int | None) -> None:
        """Store the record at revision 0 in one script; see ``TaskStore.create``."""
        tasks_module._require_aware_timestamps(record, *tasks_module._RECORD_TIMESTAMPS)
        stored = replace(record, revision=0)
        fields = [
            "task_id",
            stored.task_id,
            "owner",
            _dumps(stored.owner),
            "owner_digest",
            _owner_digest(stored.owner),
            "created_at",
            _format_timestamp(stored.created_at),
            "expires_at",
            repr(stored.expires_at.timestamp()),
            "revision",
            "0",
            *_mutable_fields(stored),
        ]
        outcome = await self._redis.eval(
            _CREATE_SCRIPT,
            3,
            *self._keys(stored.task_id, stored.owner),
            repr(tasks_module._utc_now().timestamp()),
            "" if max_active is None else max_active,
            _KEY_GRACE_SECONDS * 1000,
            stored.task_id,
            repr(stored.expires_at.timestamp()),
            self._task_prefix,
            *fields,
        )
        if outcome == -1:
            raise TaskExistsError("A task with this id already exists.")
        if outcome == 0:
            raise TaskLimitError("The owner already holds the maximum number of active tasks.")

    async def get(self, task_id: str) -> TaskRecord | None:
        """Return the record with one read; see ``TaskStore.get``."""
        raw = await self._redis.hgetall(f"{self._task_prefix}{task_id}")
        if not raw:
            return None
        record = _to_record(raw)
        return None if tasks_module._utc_now() >= record.expires_at else record

    async def update(self, record: TaskRecord) -> TaskRecord | None:
        """Compare-and-set on revision in one script; see ``TaskStore.update``."""
        outcome = await self._redis.eval(
            _UPDATE_SCRIPT,
            1,
            f"{self._task_prefix}{record.task_id}",
            repr(tasks_module._utc_now().timestamp()),
            _KEY_GRACE_SECONDS * 1000,
            record.revision,
            record.task_id,
            self._owner_prefix,
            self._finished_prefix,
            *_mutable_fields(record),
        )
        if not isinstance(outcome, list):
            return None
        flat = [_text(item) for item in outcome]
        return _to_record(dict(zip(flat[::2], flat[1::2], strict=True)))
