"""Caller identity, session ownership, and authentication helpers for the MCP router."""

import functools
import hashlib
import hmac
import inspect
import ipaddress
import logging

from fastapi import Request
from starlette.exceptions import HTTPException

from fastapi_mcp_router.types import (
    AuthValidator,
    _format_owner,
)

# Keep the router logger name: caplog tests and operators filter on it.
logger = logging.getLogger("fastapi_mcp_router.router")


def _caller_identity(request: Request, api_key: str | None, bearer_token: str | None) -> str | None:
    """Derive an opaque identity for the authenticated caller.

    Preference order:

    1. ``oauth+conn:...`` when both ``request.state.oauth_client_id`` and
       ``request.state.connection_id`` are set.
    2. ``oauth:{oauth_client_id}``.
    3. ``conn:{connection_id}``.
    4. ``sha256:`` plus an unsalted SHA-256 digest of the bearer token.
    5. ``sha256:`` plus an unsalted SHA-256 digest of the API key.

    Falsy ids such as an empty string count as unset, matching the session
    creators. The prefixes keep the namespaces from colliding. Call only after
    ``_check_authentication`` so validators and middleware have set state.

    Args:
        request: FastAPI Request object.
        api_key: Value from the X-API-Key header, or None.
        bearer_token: Bearer token from the Authorization header, or None.

    Returns:
        Identity string, or None for an anonymous caller. Never a raw credential.
    """
    state = request.state
    owner = _format_owner(getattr(state, "oauth_client_id", None), getattr(state, "connection_id", None))
    if owner is not None:
        return owner
    if bearer_token:
        return "sha256:" + hashlib.sha256(f"bearer:{bearer_token}".encode()).hexdigest()
    if api_key:
        return "sha256:" + hashlib.sha256(f"api_key:{api_key}".encode()).hexdigest()
    return None


def _session_owner_mismatch(session: object, caller: str | None) -> bool:
    """Report whether a session is bound to a different caller.

    Args:
        session: Stored session object; an absent or None ``owner`` means anonymous.
        caller: Identity from ``_caller_identity``, or None for anonymous.

    Returns:
        True when the owners differ: an anonymous session matches only an anonymous caller,
        and an owned session matches only its owner.
    """
    stored = getattr(session, "owner", None)
    if stored is None:
        return caller is not None
    if caller is None:
        return True
    return not hmac.compare_digest(str(stored).encode(), caller.encode())


_anonymous_tasks_warned = False


def _warn_if_tasks_anonymous(caller: str | None) -> None:
    """Warn once per process when a task is created for an anonymous caller.

    Anonymous callers share one owner, so they can read and cancel each other's tasks.

    Args:
        caller: Identity from ``_caller_identity``.
    """
    global _anonymous_tasks_warned
    if caller is None and not _anonymous_tasks_warned:
        _anonymous_tasks_warned = True
        logger.warning(
            "Task created for an anonymous caller; anonymous callers share one task owner. "
            "Set request.state.connection_id or request.state.oauth_client_id (for example in an "
            "auth_validator) to isolate tasks per caller"
        )


_no_auth_validator_warned = False


def _warn_if_no_auth_validator(auth_validator: AuthValidator | None) -> None:
    """Warn once per process when a router is built without an ``auth_validator``.

    Args:
        auth_validator: The validator passed to the router, or None.
    """
    global _no_auth_validator_warned
    if auth_validator is None and not _no_auth_validator_warned:
        _no_auth_validator_warned = True
        logger.warning(
            "No auth_validator configured: only direct loopback clients that send a non-empty "
            "X-API-Key or Authorization: Bearer header are accepted, without validation; all other "
            "requests get 401. Pass auth_validator to verify credentials and serve remote clients"
        )


_non_loopback_rejection_warned = False
_FORWARDING_HEADERS = (
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-proto",
    "x-real-ip",
    "x-client-ip",
    "via",
    "cf-connecting-ip",
    "true-client-ip",
)


def _is_loopback_peer(request: Request) -> bool:
    """Report whether the ASGI peer is a local client.

    A scope without a client (for example a Unix socket) is not local.

    Args:
        request: FastAPI Request object.

    Returns:
        True for a loopback IP (including IPv4-mapped IPv6), ``localhost``, or ``testclient``.
    """
    if request.client is None:
        return False
    host = request.client.host
    if host in ("localhost", "testclient"):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback


def _is_direct_loopback(request: Request) -> bool:
    """Report whether a request came from a loopback peer with no proxy forwarding headers.

    Args:
        request: FastAPI Request object.

    Returns:
        True when the peer is loopback and no forwarding header is present.
    """
    return _is_loopback_peer(request) and not any(name in request.headers for name in _FORWARDING_HEADERS)


def _missing_validator_hint(request: Request, auth_validator: AuthValidator | None) -> str | None:
    """Explain the header-presence auth rule to a direct loopback client.

    Args:
        request: FastAPI Request object.
        auth_validator: The configured validator, if any.

    Returns:
        A 401 error_description naming the missing auth_validator, or None when a
        validator is configured or the request is remote or proxied (so remote
        callers learn nothing about server configuration).
    """
    if auth_validator is not None or not _is_direct_loopback(request):
        return None
    return (
        "No auth_validator is configured: local clients must send an X-API-Key or "
        "Authorization: Bearer header (any value). Remote and proxied clients are "
        "rejected until auth_validator is set."
    )


def _accepts_header_presence_auth(request: Request) -> bool:
    """Decide whether header-presence auth may succeed without a validator.

    Requires a loopback peer and no proxy forwarding headers. Warns once per
    process on the first rejection.

    Args:
        request: FastAPI Request object.

    Returns:
        True when the request is a direct loopback request.
    """
    global _non_loopback_rejection_warned
    if _is_direct_loopback(request):
        return True
    if not _non_loopback_rejection_warned:
        _non_loopback_rejection_warned = True
        logger.warning(
            "Rejected a non-loopback or proxied request: no auth_validator is configured, so only "
            "direct loopback clients are accepted. Pass auth_validator to serve remote clients"
        )
    return False


async def _check_authentication(
    request: Request,
    auth_validator: AuthValidator | None = None,
) -> tuple[str | None, str | None, object]:
    """
    Check authentication headers and validate credentials.

    Extracts authentication credentials from request headers and optionally
    validates them using the provided auth_validator callback. The validator
    receives the request first and runs before any identity read, so it may set
    request.state.oauth_client_id and request.state.connection_id.

    Args:
        request: FastAPI Request object
        auth_validator: Optional callback to validate credentials

    Returns:
        Tuple of (api_key, bearer_token, auth_result) where:
        - api_key: Value from X-API-Key header or None
        - bearer_token: Token from Authorization Bearer header or None
        - auth_result: The raw validator return value (truthy means
          authenticated and is stored at request.state.auth_context); False
          when the validator raises HTTPException(401), whose detail and
          headers are dropped in favour of the router's own challenge; or a
          bool when no validator is configured (True if credentials are
          present on a direct loopback request, False otherwise)

    Note:
        Non-constant-time string comparison for "bearer " prefix is acceptable.
        This only leaks whether the 7-char prefix exists, not the actual token.
        Real token validation with constant-time comparison occurs in validator.
    """
    headers = request.headers
    api_key = headers.get("x-api-key")
    auth_header = headers.get("authorization", "")

    # Note: Non-constant-time string comparison for "bearer " prefix is acceptable here.
    # This only leaks whether the 7-char prefix exists, not the actual token value.
    # Real token validation with constant-time comparison occurs in auth_validator.
    has_bearer = auth_header.lower().startswith("bearer ")
    bearer_token = auth_header[7:].strip() if has_bearer else None

    # If validator provided, capture the full return value
    if auth_validator is not None:
        try:
            auth_result = await auth_validator(request, api_key, bearer_token)
        except HTTPException as e:
            # A 401 means rejected credentials, like a falsy return; anything else is the app's to render.
            if e.status_code != 401:
                raise
            auth_result = False
        if auth_result:
            request.state.auth_context = auth_result
    else:
        # Default behavior: presence only (no validation), and only for direct loopback clients
        auth_result = bool(api_key or has_bearer) and _accepts_header_presence_auth(request)

    return api_key, bearer_token, auth_result


def _reject_invalid_auth_validator(auth_validator: AuthValidator | None) -> None:
    """Fail at construction when ``auth_validator`` cannot be awaited with ``(request, api_key, bearer_token)``.

    Nested ``functools.partial`` wrappers are unwrapped first. A callable object passes when its
    ``__call__`` is ``async def``. Sync functions, async generators, and sync wrappers that return
    awaitables are rejected. Callables without an inspectable signature skip only the arity check.

    Args:
        auth_validator: The callback passed to the router, or None.

    Raises:
        ValueError: When the value is not callable, is not an ``async def``, or cannot be called
            positionally with three arguments.
    """
    if auth_validator is None:
        return
    if not callable(auth_validator):
        raise ValueError(f"auth_validator must be an async callable, got {auth_validator!r}")
    target: object = auth_validator
    while isinstance(target, functools.partial):
        target = target.func
    if not (inspect.iscoroutinefunction(target) or inspect.iscoroutinefunction(type(target).__call__)):
        raise ValueError(
            f"auth_validator must be an `async def` (request, api_key, bearer_token) callable, got {auth_validator!r}"
        )
    try:
        signature = inspect.signature(auth_validator)
    except (TypeError, ValueError):
        return
    try:
        signature.bind(None, None, None)
    except TypeError as e:
        raise ValueError(
            f"auth_validator is called with (request, api_key, bearer_token) but {auth_validator!r} "
            f"cannot accept three positional arguments: {e}"
        ) from e
