"""The Redis client protocol and the key-name and text helpers shared by the Redis stores."""

from collections.abc import Awaitable, Sequence
from typing import Protocol

__all__ = ["RedisClient", "RedisPipeline"]


class RedisPipeline(Protocol):
    """Structural protocol for the ``redis.asyncio`` pipeline object the stores use.

    ``RedisClient.pipeline()`` must return an object implementing every method here;
    a ``redis.asyncio.Redis`` pipeline satisfies it.
    """

    def lrange(self, name: str, start: int, end: int) -> object:
        """Queue reading the list items from ``start`` to ``end``."""

    def get(self, name: str) -> object:
        """Queue reading the string value at ``name``."""

    def exists(self, *names: str) -> object:
        """Queue counting which of the keys exist."""

    def delete(self, *names: str) -> object:
        """Queue deleting the keys."""

    def set(self, name: str, value: str, ex: int | None = None) -> object:
        """Queue setting ``name`` to ``value`` with an optional expiry in seconds."""

    def expire(self, name: str, time: int) -> object:
        """Queue setting the key to expire in ``time`` seconds."""

    def zadd(self, name: str, mapping: dict[str, float]) -> object:
        """Queue adding members to a sorted set with scores."""

    def zremrangebyscore(self, name: str, min: float | str, max: float | str) -> object:
        """Queue removing sorted-set members with a score in the range."""

    def zcard(self, name: str) -> object:
        """Queue counting the members of a sorted set."""

    def zrem(self, name: str, *values: str) -> object:
        """Queue removing members from a sorted set."""

    async def execute(self) -> list[object]:
        """Send every queued command and return their replies in order."""


class RedisClient(Protocol):
    """Structural protocol for the ``redis.asyncio.Redis`` methods ``RedisSessionStore`` and ``RedisTaskStore`` call.

    A ``redis.asyncio.Redis`` instance satisfies it. A test double must implement every
    ``RedisClient`` method, and its ``pipeline()`` must return an object implementing every
    ``RedisPipeline`` method.
    """

    def get(self, name: str) -> Awaitable[str | bytes | None]:
        """Return the string value at ``name``, or None."""

    def delete(self, *names: str) -> Awaitable[object]:
        """Delete the keys."""

    def eval(self, script: str, numkeys: int, *keys_and_args: str | int) -> Awaitable[object]:
        """Run a Lua script."""

    def pipeline(self) -> RedisPipeline:
        """Return a pipeline that batches commands until ``execute``."""

    def hgetall(self, name: str) -> Awaitable[dict[str | bytes, str | bytes]]:
        """Return every field and value of the hash at ``name``."""

    def zadd(self, name: str, mapping: dict[str, float]) -> Awaitable[object]:
        """Add members to a sorted set with scores."""

    def zcount(self, name: str, min: float | str, max: float | str) -> Awaitable[int]:
        """Count sorted-set members with a score in the range."""

    def zrangebyscore(self, name: str, min: float | str, max: float | str) -> Awaitable[Sequence[object]]:
        """Return the ids of sorted-set members with a score in the range, as ``str`` or ``bytes``."""

    def zremrangebyscore(self, name: str, min: float | str, max: float | str) -> Awaitable[object]:
        """Remove sorted-set members with a score in the range."""

    def zrem(self, name: str, *values: str) -> Awaitable[object]:
        """Remove members from a sorted set."""


_KEY_PREFIX_FORBIDDEN = frozenset("*?[]\\")


def _validate_key_prefix(class_name: str, key_prefix: object) -> str:
    """Return ``key_prefix`` when it is a usable key namespace, else raise ``ValueError``.

    Args:
        class_name: Class whose argument is validated, used in the error message.
        key_prefix: The candidate key prefix.

    Returns:
        The validated prefix.

    Raises:
        ValueError: If the prefix is empty, not a str, or contains whitespace or any of ``*?[]``, or a backslash.
    """
    if (
        not isinstance(key_prefix, str)
        or not key_prefix
        or any(ch.isspace() or ch in _KEY_PREFIX_FORBIDDEN for ch in key_prefix)
    ):
        raise ValueError(
            f"{class_name}.key_prefix must be a non-empty str without whitespace or any of '*?[]' or a backslash."
        )
    return key_prefix


def _text(value: str | bytes) -> str:
    """Return a Redis reply as ``str``, decoding ``bytes``."""
    return value if isinstance(value, str) else value.decode()
