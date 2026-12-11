"""Key-name and text helpers shared by the Redis stores."""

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
